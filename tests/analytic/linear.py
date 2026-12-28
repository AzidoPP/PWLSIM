"""Linear transients, modal superposition and exact integrals. See THEORY.md."""
if __name__ == "__main__":
    from .run_all import main
    raise SystemExit(main("linear"))

import math
from functools import partial

import numpy as np
import pwlsim as P
from pwlx.analytic import beating

from pwlx.analytic.checks import Case
from pwlx.analytic.normal_modes import ladder_modes, winding_group
from pwlx.analytic.nonlinear_storage import charge_energy, discharge_arcs, storage_wave
from tests.support.core_kernels import exponential
from pwlx.analytic.reference import affine_map, scalar_response


def first_order(kind, source, initial, check):
    resistance, storage = 3.5, 0.017
    c = P.Circuit()
    c.V("E", "in", "0", source)
    c.R("R", "in", "x", resistance)
    if kind == "rc":
        c.C("C", "x", "0", storage, v0=initial)
        quantity, tau, final = "C.v", resistance * storage, source
    else:
        c.L("L", "x", "0", storage, i0=initial)
        quantity, tau, final = "L.i", storage / resistance, source / resistance
    span = 3.75 * tau
    res = P.Simulator(c, span, steps=17).transient(span, nsamp=53)
    t, y = res.wave(quantity)
    delta = initial - final
    check(quantity, y, final + delta * np.exp(-t / tau))
    q1 = -tau * math.expm1(-span / tau)
    q2 = -tau / 2 * math.expm1(-2 * span / tau)
    area = final * span + delta * q1
    square = final**2 * span + 2 * final * delta * q1 + delta**2 * q2
    check("first moment", res.integral(quantity), area)
    check("second moment", res.integral_sq(quantity), square)
    check("RMS", res.rms(quantity), math.sqrt(square / span))
    t, integ = res.integral_wave(quantity)
    check("cumulative integral", integ, final * t - delta * tau * np.expm1(-t / tau))
    if kind == "rc":
        current0 = -delta / resistance
        charge = current0 * q1
        joule = resistance * current0**2 * q2
        v_end = final + delta * math.exp(-span / tau)
        energy = storage * (v_end**2 - initial**2) / 2
        check("charge (C)", res.integral("C.i"), charge)
        check("capacitor vi (J)", res.integral_prod("C.v", "C.i"), energy)
    else:
        joule = resistance * square
        i_end = final + delta * math.exp(-span / tau)
        energy = storage * (i_end**2 - initial**2) / 2
        check("flux linkage (Wb)", res.integral("L.v"), storage * (i_end - initial))
        check("inductor vi (J)", res.integral_prod("L.v", "L.i"), energy)
    check("resistive energy (J)", res.energy("R"), joule)
    check("average resistive power (W)", res.power("R"), joule / span)


def rlc(connection, damping, check):
    inductance, capacitance = 0.25, 1 / 64
    omega2 = 1 / (inductance * capacitance)
    alpha = damping * math.sqrt(omega2)
    c = P.Circuit()
    v0, i0 = -0.7, 0.46
    if connection == "series":
        final = 2.3
        c.V("E", "in", "0", final)
        c.R("R", "in", "x", 2 * alpha * inductance)
        c.L("L", "x", "o", inductance, i0=i0)
        c.C("C", "o", "0", capacitance, v0=v0)
        slope = i0 / capacitance
    else:
        final = 0.0
        resistance = 1 / (2 * capacitance * alpha)
        c.R("R", "o", "0", resistance)
        c.L("L", "o", "0", inductance, i0=i0)
        c.C("C", "o", "0", capacitance, v0=v0)
        slope = -(i0 + v0 / resistance) / capacitance
    span = 5.3 / math.sqrt(omega2)
    res = P.Simulator(c, span, steps=19).transient(span, nsamp=67)
    t, actual = res.wave("C.v")
    v, dv = scalar_response(alpha, omega2, v0 - final, slope, t)
    v += final
    check("capacitor voltage", actual, v)
    current = capacitance * dv if connection == "series" else -capacitance * dv - v / resistance
    check("winding current", res.wave("L.i")[1], current)


def coupled(k, check):
    inductance, resistance, emf = 0.08, 2.0, 3.0
    c = P.Circuit()
    c.V("E", "p", "0", emf)
    c.R("Ra", "p", "a", resistance)
    c.R("Rb", "0", "b", resistance)
    c.L("A", "a", "0", inductance, i0=0.2)
    c.L("B", "b", "0", inductance, i0=-0.4)
    c.K("M", ["A", "B"], [[inductance, k * inductance], [k * inductance, inductance]])
    tau = inductance / resistance
    for window in (tau * (1 - k), 2 * tau):
        res = P.Simulator(c, window, steps=17).transient(window, nsamp=41)
        t, current = res.wave("A.i")
        dc = emf / (2 * resistance)
        common = dc + (-0.1 - dc) * np.exp(-t / (tau * (1 + k)))
        diff = dc + (0.3 - dc) * np.exp(-t / (tau * (1 - k)))
        check("primary current", current, common + diff)
        check("secondary current", res.wave("B.i")[1], common - diff)
        energy = inductance * ((1 + k) * common[-1]**2 + (1 - k) * diff[-1]**2)
        check("mutual stored energy", res.stored_energy(), energy)


def ladder(n, check):
    resistance, capacitance, drive = 2.1, 0.003, 1.9
    tau = resistance * capacitance
    c = P.Circuit()
    c.V("E", "s", "0", drive)
    initial = np.linspace(-0.3, 0.4, n)
    for j in range(n):
        c.R(f"R{j}", "s" if j == 0 else str(j), str(j + 1), resistance)
        c.C(f"C{j}", str(j + 1), "0", capacitance, v0=initial[j])
    span = n * tau
    res = P.Simulator(c, span, steps=25).transient(span, nsamp=39)
    angle = (2 * np.arange(n) + 1) * np.pi / (2 * n + 1)
    modes = np.sin(np.arange(1, n + 1)[:, None] * angle)
    coefficients = 4 / (2 * n + 1) * modes.T @ (initial - drive)
    rates = 4 / tau * np.sin(angle / 2)**2
    t = res.wave("C0.v")[0]
    reference = drive + modes @ (coefficients[:, None] * np.exp(-rates[:, None] * t))
    for j in range(n):
        check(f"ladder tap {j + 1}", res.wave(f"C{j}.v")[1], reference[j])


def stiff(window, check):
    fast, slow = 1e-9, 1e3
    c = P.Circuit()
    c.V("E", "s", "0", 1.0)
    for name, tau in (("fast", fast), ("slow", slow)):
        c.R(name + "R", "s", name, 1)
        c.C(name, name, "0", tau)
    span = 2.5 * (fast if window == "fast" else slow)
    res = P.Simulator(c, span, steps=20).transient(span, nsamp=31)
    for name, tau in (("fast", fast), ("slow", slow)):
        t, y = res.wave(name + ".v")
        check(name + " mode", y, -np.expm1(-t / tau))


def long_lc(cycles, check):
    c = P.Circuit()
    c.L("L", "x", "0", 1)
    c.C("C", "x", "0", 1, v0=1)
    fraction = 0.125
    span = (cycles + fraction) * (2 * math.pi)
    sim = P.Simulator(c, span, steps=24)
    raw = sim.transient(span, record=False)
    x = dict(zip(sim.state_names, raw["x"]))
    v, i = x["C.v"], x["L.i"]
    # A relative roundoff perturbation of the unit-frequency generator accumulates over span.
    phase_floor = 4*np.finfo(float).eps*span
    check("relative energy drift", v * v + i * i, 1.0,rtol_floor=2*phase_floor)
    phase = math.atan2(i, v)
    check("phase at supplied time (rad)", phase, math.atan2(math.sin(span), math.cos(span)), scale=1,atol_floor=phase_floor)
    check("phase at nominal turn count (rad)", phase, 2 * math.pi * fraction, scale=1,atol_floor=phase_floor+math.ulp(span))


def ramp(check):
    current, c1, c2, resistance = 0.35, 0.02, 0.035, 4.0
    c = P.Circuit()
    c.I("I", "0", "a", current)
    c.C("A", "a", "0", c1)
    c.R("R", "a", "b", resistance)
    c.C("B", "b", "0", c2)
    total = c1 + c2
    tau = resistance * c1 * c2 / total
    res = P.Simulator(c, 4 * tau, steps=11).transient(4 * tau, nsamp=43)
    t, y = res.wave("B.v")
    check("ramp particular plus transient", y, current / total * (t + tau * np.expm1(-t / tau)))
    check("ramp-source total charge", res.wave({"A.v": c1, "B.v": c2})[1], current * t)


def pwl_charge(check):
    capacitance = 0.125
    c = P.Circuit()
    c.C("C", "x", "0", capacitance, v0=-0.3)
    c.I("I", "0", "x", 0)
    sim = P.Simulator(c, 0.5, steps=7)
    start, expected, state = 0.0, -0.3, None
    for stop, current in ((0.08, 1.5), (0.31, -0.7), (0.43, 0), (0.5, 0.2)):
        c.set("I", current)
        res = sim.transient(stop, t0=start, x0=state, nsamp=37)
        t, v = res.wave("C.v")
        check("PWL voltage segment", v, expected + current / capacitance * (t - start))
        expected += current / capacitance * (stop - start)
        state, start = res.x1, stop


def sine_particular(phase, check):
    """Continuous forcing by phasor particular solution plus a zero-input transient."""
    resistance, cap, amplitude, omega, initial = 3., 0.07, 1.7, 5., -0.2
    tau = resistance*cap
    c = P.Circuit()
    c.V("E", "p", "0", 0.)
    c.R("R", "p", "o", resistance)
    c.C("C", "o", "0", cap)
    phasor = P.ac_analysis(c, [omega/(2*math.pi)], drive={"E": amplitude*np.exp(1j*phase)})
    particular = phasor.v("o")[0]
    span = 1.7*2*math.pi/omega
    res = P.Simulator(c, span, steps=17).transient(span, x0={"C": initial-particular.real}, nsamp=83)
    t, homogeneous = res.wave("C.v")
    actual = homogeneous + np.real(particular*np.exp(1j*omega*t))
    lag = math.atan(omega*tau)
    gain = amplitude/math.hypot(1, omega*tau)
    closed = gain*np.cos(omega*t+phase-lag) + (initial-gain*math.cos(phase-lag))*np.exp(-t/tau)
    check("continuous sine plus initial transient", actual, closed)
    check("capacitor AC branch current", phasor.i("C")[0],
          1j*omega*cap*gain*np.exp(1j*(phase-lag)))


def held_sine(check):
    """Native held source values, a discrete convolution and its continuous-sine limit."""
    tau, omega, amplitude, phase, bias, initial = 0.21, 2*math.pi, 1.4, 0.35, 0.2, -0.45
    reference_errors, measured_errors = [], []
    for n in (16, 32, 64, 128):
        c = P.Circuit()
        c.V("E", "p", "0", 0.)
        c.R("R", "p", "o", 1.)
        c.C("C", "o", "0", tau, v0=initial)
        dt = 1/n
        sim = P.Simulator(c, 1., h=dt)
        y = [initial]
        for j in range(n):
            c.set("E", bias+amplitude*math.sin(omega*(j+0.5)*dt+phase))
            end = sim.transient((j+1)*dt, t0=j*dt, x0=[y[-1]], record=False)
            y.append(end["x"][0])
        t = np.arange(n+1)*dt
        a = math.exp(-dt/tau)
        numerator = np.exp(1j*omega*t)-np.exp(-t/tau)
        sampled_gain = -math.expm1(-dt/tau)*np.exp(0.5j*omega*dt)/(np.exp(1j*omega*dt)-a)
        common = bias+(initial-bias)*np.exp(-t/tau)
        held = common+amplitude*np.imag(np.exp(1j*phase)*numerator*sampled_gain)
        continuous = common+amplitude*np.imag(np.exp(1j*phase)*numerator/(1+1j*omega*tau))
        check(f"discrete sine convolution N={n}", y, held)
        # Compare errors at identical times for all resolutions.
        stride = n//16
        measured_errors.append(np.max(abs(np.asarray(y)[::stride]-continuous[::stride])))
        reference_errors.append(np.max(abs(held[::stride]-continuous[::stride])))
    check("error against a continuous sine", measured_errors, reference_errors)
    check("midpoint hold convergence", np.diff(measured_errors) < 0, np.ones(3, dtype=int))


def driven_lc_resonance(cosine,check):
    cycles = 4
    for resolution in (24,96):
        c = P.Circuit()
        c.V("E","p","0",0.)
        c.L("L","p","x",1.)
        c.C("C","x","0",1.)
        h = 2*math.pi/resolution
        sim = P.Simulator(c,2*math.pi,h=h)
        x = np.zeros(2)
        actual = [0j]
        count = cycles*resolution
        for j in range(count):
            angle = (j+0.5)*h
            c.set("E",math.cos(angle) if cosine else math.sin(angle))
            x = sim.transient((j+1)*h,t0=j*h,x0=x,record=False)["x"]
            actual.append(x[1]+1j*x[0])
        n = np.arange(count+1)
        a = np.exp(-1j*h)
        positive = np.exp(0.5j*h)*(np.exp(1j*n*h)-np.exp(-1j*n*h))/(2j*math.sin(h))
        resonant = np.exp(-0.5j*h)*n*np.exp(-1j*(n-1)*h)
        forecast = -np.expm1(-1j*h)*((positive+resonant)/2 if cosine else (positive-resonant)/(2j))
        check(f"N={resolution} resonant sampled convolution",actual,forecast)
        continuous_endpoint = (1j if cosine else -1.)*cycles*math.pi
        check(f"N={resolution} secular-growth gain",actual[-1]/continuous_endpoint,np.sinc(h/(2*math.pi)))


def biased_discharge(bits, grounded, check):
    delta = 2.**(-bits)
    rail = 0. if grounded else 1.
    c = P.Circuit()
    c.V("E", "p", "0", rail)
    c.R("R", "p", "x", 1.)
    c.C("C", "x", "0", 0.5, v0=rail-delta)
    res = P.Simulator(c, 1., steps=17).transient(1., nsamp=35)
    charge = -0.5*delta*math.expm1(-2.)
    joule = -0.25*delta**2*math.expm1(-4.)
    t, i = res.wave("R.i")
    check("small-signal branch current", i, delta*np.exp(-2*t))
    check("charge on physical scale", res.integral("C.i"), charge)
    check("positive resistor energy", res.energy("R"), joule)
    check("squared-current integral", res.integral_sq("R.i"), joule)
    check("voltage-current product", res.integral_prod("R.v","R.i"), joule)
    check("branch RMS", res.rms("R.i"), math.sqrt(joule))


def distributed_ladder(count, critical_mode, check):
    inductance,cap,drive = 0.24,0.09,1.25
    angles,basis = ladder_modes(count)
    omega = 2*np.sin(angles/2)/math.sqrt(inductance*cap)
    alpha = 0. if critical_mode is None else omega[critical_mode]
    resistance = 2*alpha*inductance
    v0 = np.linspace(-0.2,0.35,count)
    i0 = 0.32*np.cos(0.71*np.arange(count))
    dv0 = (i0-np.r_[i0[1:],0.])/cap
    c = P.Circuit()
    c.V("E","p","0",drive)
    for j in range(count):
        c.L(f"L{j}","p" if j==0 else f"n{j-1}",f"r{j}",inductance,i0=i0[j])
        c.R(f"R{j}",f"r{j}",f"n{j}",resistance)
        c.C(f"C{j}",f"n{j}","0",cap,v0=v0[j])
    span = 3.6/omega[0]
    res = P.Simulator(c,span,steps=49).transient(span,nsamp=83)
    t = res.wave("C0.v")[0]
    coord,velocity = basis.T@(v0-drive),basis.T@dv0
    modes = [scalar_response(alpha,w*w,y,dy,t) for w,y,dy in zip(omega,coord,velocity)]
    v = drive+basis@np.array([m[0] for m in modes])
    dv = basis@np.array([m[1] for m in modes])
    currents = cap*np.cumsum(dv[::-1],axis=0)[::-1]
    for j in range(count):
        check(f"ladder voltage {j}",res.wave(f"C{j}.v")[1],v[j])
        check(f"ladder current {j}",res.wave(f"L{j}.i")[1],currents[j])
    initial_energy = (cap*(v0@v0)+inductance*(i0@i0))/2
    final_energy = (cap*(v[:,-1]@v[:,-1])+inductance*(currents[:,-1]@currents[:,-1]))/2
    input_work = drive*cap*sum(v[:,-1]-v0)
    check("distributed final energy",res.stored_energy(),final_energy)
    check("delivered input work",-res.energy("E"),input_work)
    check("distributed Joule loss",sum(res.energy(f"R{j}") for j in range(count)),
          input_work+initial_energy-final_energy,scale=max(initial_energy,abs(input_work),final_energy))


def winding_tolerance(n,k):
    """Accuracy bound of the winding currents: max(1e-9, 16 kappa eps), kappa = cond(L) = Lcommon/Ldiff or its inverse.

    The state equation solves L di/dt = v; a relative perturbation eps of the inductance matrix (its entries are
    rounded, and the solve rounds) moves the modal split by kappa eps, where kappa = max(1+(N-1)k, 1-k) /
    min(1+(N-1)k, 1-k) is the condition of L.  The response error is a few such terms (common and differential
    projection, the two exponentials): 16 kappa eps.  Measured near unity (k = 1-2^-20, kappa = 4.2e6) on 14 grids
    (steps 17..30): 0.25..2.3e-9 for the OpenBLAS C++ engine and the Python engine alike, 0.08..1.95e-9 with the
    inline C++ kernels; the bound is 7.4e-9.  Moderate couplings keep 1e-9 (kappa eps < 1e-14)."""
    common,differential = 1+(n-1)*k,1-k
    kappa = max(abs(common),abs(differential))/min(abs(common),abs(differential))
    return max(1e-9,16*kappa*np.finfo(float).eps)


def multiwinding(n,k,check):
    c,drive,initial,r,project,common,differential = winding_group(n,k)
    dc = drive/r
    a = project@(initial-dc)
    b = initial-dc-a
    for duration in (min(common,differential)/r, 2*max(common,differential)/r):
        res = P.Simulator(c,duration,steps=23).transient(duration,nsamp=49)
        t = res.wave("L0.i")[0]
        ref = dc[:,None] + a[:,None]*np.exp(-r*t/common)+b[:,None]*np.exp(-r*t/differential)
        for j in range(n):
            check(f"winding {j} current",res.wave(f"L{j}.i")[1],ref[j])
        cm = project@ref[:,-1]
        diff = ref[:,-1]-cm
        actual = np.array([res.value(f"L{j}.i","end") for j in range(n)])
        mc = project@actual
        md = actual-mc
        check("energy on measured currents",res.stored_energy(),(common*(mc@mc)+differential*(md@md))/2)
        # Propagate each winding's current tolerance through the exact quadratic energy.
        di = winding_tolerance(n,k)*np.max(abs(ref),axis=1)
        allowance = abs(common*cm+differential*diff)@di + max(common,differential)*(di@di)/2
        check("projected magnetic energy",res.stored_energy(),(common*(cm@cm)+differential*(diff@diff))/2,
              atol_floor=allowance if k > .999 else 0.)


def stiff_bridge(ratio,window,check):
    cap,slow = 1.,1000.
    shunt = slow/cap
    link = 2*shunt/(ratio-1)
    fast = cap/(1/shunt+2/link)
    common,difference = 1.,2.
    c = P.Circuit()
    for node,value in (("a",common+difference),("b",common-difference)):
        c.C("C"+node,node,"0",cap,v0=value)
        c.R("R"+node,node,"0",shunt)
    c.R("link","a","b",link)
    span = 2.5*(slow if window=="slow" else fast)
    res = P.Simulator(c,span,steps=23).transient(span,nsamp=41)
    t,va = res.wave("Ca.v")
    _,vb = res.wave("Cb.v")
    u,v = common*np.exp(-t/slow),difference*np.exp(-t/fast)
    # A dense matrix perturbation eps*||A|| adds exponent error eps*t/tau_fast.
    floor = np.finfo(float).eps*span/fast
    check("slow common voltage",(va+vb)/2,u,rtol_floor=floor)
    check("fast differential voltage",(va-vb)/2,v)
    jslow = -slow/2*math.expm1(-2*span/slow)
    jfast = -fast/2*math.expm1(-2*span/fast)
    check("bridge dissipation",res.energy("link"),4*difference**2*jfast/link,rtol_floor=2*floor)
    check("shunt dissipation sum",res.energy("Ra")+res.energy("Rb"),
          2*(common**2*jslow+difference**2*jfast)/shunt,rtol_floor=2*floor)
    check("capacitor energy after settling",res.stored_energy(),cap*(u[-1]**2+v[-1]**2),rtol_floor=2*floor)


def normalized_branch(bits,check):
    """The physical voltage is V=1+d*u, with u initialized to -1 at the capacitor."""
    delta = 2.**-bits
    c = P.Circuit()
    c.V("E","p","0",0.)
    c.R("R","p","x",1.)
    c.C("C","x","0",0.5,v0=-1.)
    res = P.Simulator(c,1.,steps=17).transient(1.,nsamp=35)
    exact = -delta**2*math.expm1(-4.)/4
    check("energy in original joules",delta**2*res.energy("R"),exact)
    check("current in original amperes",delta*res.rms("R.i"),math.sqrt(exact))


def jordan_kernel(duration,check):
    matrix = np.array([[-2.,-1.],[1.,0.]])
    nilpotent = matrix+np.eye(2)
    c = P.Circuit()
    c.L("L","0","a",1.)
    c.R("R","a","o",2.)
    c.C("C","o","0",1.,v0=1.)
    res = P.Simulator(c,duration,steps=11).transient(duration,nsamp=15)
    t,i = res.wave("L.i")
    check("Jordan circuit current",i,-t*np.exp(-t))
    k = np.array([0.,1.,17.,63.])
    shifts = -2j*np.pi*k
    stack = matrix[None,:,:] + shifts[:,None,None]*np.eye(2)
    for width in (duration,duration/13):
        actual = [exponential(m,width) for m in stack]
        exponent = (shifts-1)*width
        ref = np.expm1(exponent)[:,None,None]*np.eye(2) + (width*np.exp(exponent))[:,None,None]*nilpotent
        for j in range(len(k)):
            check(f"complex E-form harmonic {int(k[j])}",actual[j],ref[j])
    ladder = exponential(matrix,duration,levels=9)
    for j in (0,3,9):
        width = duration/2**j
        ref = np.expm1(-width)*np.eye(2)+width*np.exp(-width)*nilpotent
        check(f"dyadic Jordan level {j}",ladder[j],ref)


def stiff_kernel_basis(ratio,check):
    # The same two capacitor states are physically connected by a resistor, or expressed as ± modes.
    shunt,cap = 1000.,1.
    link = 2*shunt/(ratio-1)
    c = P.Circuit()
    for tag,initial in (("a",3.),("b",-1.)):
        c.C("C"+tag,tag,"0",cap,v0=initial)
        c.R("R"+tag,tag,"0",shunt)
    c.R("link","a","b",link)
    duration = shunt/8
    sim = P.Simulator(c,duration,steps=1)
    raw = sim.transient(duration,record=False)
    gm,gx = 1/(shunt*cap),1/(link*cap)
    mixed = np.array([[-(gm+gx),gx],[gx,-(gm+gx)]])
    decay_s, decay_f = math.exp(-duration*gm),math.exp(-duration*(gm+2*gx))
    expected = np.array([decay_s+2*decay_f,decay_s-2*decay_f])
    floor = np.finfo(float).eps*duration*(gm+2*gx)
    check("physical mixed endpoint",raw["x"],expected,rtol_floor=floor)
    start = np.array([3.,-1.])
    measured = start+exponential(mixed,duration)@start
    # The two physical conductances share one rounded diagonal entry in the dense matrix.
    encoded_common = mixed[0,0]+mixed[0,1]
    encoded_diff = mixed[0,0]-mixed[0,1]
    ec,ed = math.exp(encoded_common*duration),math.exp(encoded_diff*duration)
    check("kernel error on supplied dense matrix",measured,[ec+2*ed,ec-2*ed],rtol_floor=floor)
    modal = np.diag([-gm,-(gm+2*gx)])
    amplitudes = np.array([1.,2.])
    amp = amplitudes+exponential(modal,duration)@amplitudes
    check("kernel in physical eigenbasis",[amp[0]+amp[1],amp[0]-amp[1]],expected)


def nearby_modes(bits,check):
    span = 2.1
    c,l2 = beating.beat_circuit(bits)
    res = P.Simulator(c,span,steps=19).transient(span,nsamp=59)
    area,cross,square,_ = beating.moments(l2,span,0)
    t,y = res.wave("A.v - B.v")
    root = math.sqrt(l2)
    difference = (l2-1)/(root*(root+1))
    reference = -2*np.sin((1+1/root)*t/2)*np.sin(difference*t/2)
    check("near-degenerate difference waveform",y,reference)
    check("moment of mode difference",res.integral("A.v - B.v"),area)
    check("large coherent cross term",res.integral_prod("A.v","B.v"),cross)
    check("small positive differential energy",res.integral_sq("A.v - B.v"),square)
    check("RMS of beating waveform",res.rms("A.v - B.v"),math.sqrt(square/span))
    nodes,weights = np.polynomial.legendre.leggauss(32)
    time = span*(nodes+1)/2
    stable = -2*np.sin((1+1/root)*time/2)*np.sin(difference*time/2)
    check("decimal reference vs positive quadrature",square,span/2*(weights@(stable*stable)))


def rc_mesh(nx,ny,vertical_r,check):
    horizontal_r,cap = 1.,0.11
    c = P.Circuit()
    x,y = np.meshgrid(np.arange(1,nx+1),np.arange(1,ny+1),indexing="ij")
    initial = 0.7*np.cos(0.8*x+0.3*y)+0.23*np.sin(0.5*x*y)
    resistors = []
    def node(i,j):
        return f"n{i}_{j}"
    for i in range(nx):
        for j in range(ny):
            label = node(i,j)
            c.C("C"+label,label,"0",cap,v0=initial[i,j])
            neighbors = [("east",node(i+1,j) if i+1<nx else "0",horizontal_r),
                         ("north",node(i,j+1) if j+1<ny else "0",vertical_r)]
            if i==0:
                neighbors.append(("west","0",horizontal_r))
            if j==0:
                neighbors.append(("south","0",vertical_r))
            for direction,other,r in neighbors:
                resistors.append(c.R(direction+label,label,other,r))
    ax = np.pi*np.arange(1,nx+1)/(nx+1)
    ay = np.pi*np.arange(1,ny+1)/(ny+1)
    qx = np.sqrt(2/(nx+1))*np.sin(np.arange(1,nx+1)[:,None]*ax)
    qy = np.sqrt(2/(ny+1))*np.sin(np.arange(1,ny+1)[:,None]*ay)
    rates = (4*np.sin(ax[:,None]/2)**2/horizontal_r+4*np.sin(ay[None,:]/2)**2/vertical_r)/cap
    weights = qx.T@initial@qy
    span = 1.7/rates[0,0]
    res = P.Simulator(c,span,steps=23).transient(span,nsamp=37)
    t = res.wave("C"+node(0,0)+".v")[0]
    reference = np.array([qx@(weights*np.exp(-rates*dt))@qy.T for dt in t])
    for i in range(nx):
        for j in range(ny):
            check(f"mesh tap {i},{j}",res.wave("C"+node(i,j)+".v")[1],reference[:,i,j])
    energy = cap/2*np.sum(initial**2-reference[-1]**2)
    check("all mesh resistor losses",sum(res.energy(name) for name in resistors),energy)


def perfect_coupling_limit(check):
    lp,turns,r1,r2,drive = 0.24,1.5,1.3,3.4,2.2
    reflected = r2/turns**2
    rth = r1*reflected/(r1+reflected)
    tau = lp/rth
    span = 1.75*tau
    c = P.Circuit()
    c.V("E","p","0",drive)
    c.R("R1","p","a",r1)
    c.XF("X",[("a","0",1.),("b","0",turns)])
    c.L("M","a","0",lp)
    c.R("R2","b","0",r2)
    ideal = P.Simulator(c,span,steps=27).transient(span,nsamp=61)
    t,primary = ideal.wave("M.v")
    terminal = drive*reflected/(r1+reflected)*np.exp(-t/tau)
    check("ideal-transformer primary voltage",primary,terminal)
    check("ideal-transformer secondary current",ideal.wave("R2.i")[1],turns*terminal/r2)
    check("magnetizing current",ideal.wave("M.i")[1],drive/r1*(-np.expm1(-t/tau)))
    errors = []
    for deficit in (1e-2,1e-3,1e-4):
        coupled = P.Circuit()
        coupled.V("E","p","0",drive)
        coupled.R("R1","p","a",r1)
        coupled.R("R2","0","b",r2)
        ls,mutual = lp*turns**2,(1-deficit)*lp*turns
        coupled.L("A","a","0",lp)
        coupled.L("B","b","0",ls)
        coupled.K("K",["A","B"],[[lp,mutual],[mutual,ls]])
        result = P.Simulator(coupled,span,steps=27).transient(span,nsamp=61)
        lm = np.array([[lp,mutual],[mutual,ls]])
        matrix = np.linalg.solve(lm,-np.diag([r1,r2]))
        source = np.linalg.solve(lm,[drive,0.])
        _,add = affine_map(matrix,source,span)
        check(f"finite-coupling endpoint {deficit:g}",[result.value("A.i","end"),result.value("B.i","end")],add)
        current = -result.value("B.i","end")
        errors.append(abs(current-turns*terminal[-1]/r2))
    check("outer solution tends to ideal transformer",np.diff(errors)<0,np.ones(2,dtype=int))


def nonlinear_lc(peak,symmetric,check):
    inductance = 0.37
    table = ([(-2.,-0.65),(-1.,-0.20),(1.,0.20),(2.,0.65)] if symmetric else
             [(-2.5,-0.58),(-1.,-0.28),(0.,0.),(0.6,0.06),(1.4,0.30),(2.8,0.51)])
    arcs = discharge_arcs(table,inductance,peak)
    period = 2*arcs[-1].stop
    c = P.Circuit()
    c.CQ("C","x","0",table,v0=peak)
    c.L("L","x","0",inductance)
    res = P.Simulator(c,period,steps=47).transient(2.125*period,nsamp=91)
    t,v = res.wave("C.v")
    expected,current,q = storage_wave(table,arcs,t)
    check("nonlinear tank voltage",v,expected)
    check("nonlinear tank current",res.wave("L.i")[1],current)
    measured_q = res.wave("C.q")[1]
    check("nonlinear tank charge",measured_q,q)
    knots = np.array(table)
    check("instantaneous charge-voltage graph",v,np.interp(measured_q,knots[:,1],knots[:,0]))
    energy = charge_energy(table,peak)
    check("stored energy on nonlinear orbit",res.stored_energy(),energy)
    check("capacitor work over partial period",res.energy("C"),charge_energy(table,expected[-1])-energy,scale=energy)
    pk = res.peak("C.v")
    check("lower turning voltage",pk["min"],-arcs[-1].amplitude)
    check("upper turning voltage",pk["max"],peak)
    if len(arcs)>1:
        expected_edges = []
        for turn in (0,1,2):
            base = turn*period
            for arc in arcs[:-1]:
                for edge in (base+arc.stop,base+period-arc.stop):
                    if 0<edge<2.125*period:
                        expected_edges.append(edge)
        actual = [t for t,_,changes,_ in res.event_table() if any(n=="C" for n,_,_ in changes)]
        check("charge-segment arrival times",actual,sorted(expected_edges),scale=period)


def cases():
    for kind in ("rc", "rl"):
        for tag, source, initial in (("step", 2.75, 0), ("decay", 0, -1.2), ("reversal", -2.4, 0.8)):
            yield Case(f"{kind}-{tag}", "y = y∞ + (y₀ − y∞) exp(−t/τ), first and second moments",
                       partial(first_order, kind, source, initial))
    for connection in ("series", "parallel"):
        for tag, damping in (("underdamped", 0.125), ("critical", 1.0), ("overdamped", 3.0),
                             ("near-below", 1 - 2**-38), ("near-above", 1 + 2**-38)):
            yield Case(f"{connection}-rlc-{tag}", "two-pole response and derivative, including repeated root",
                       partial(rlc, connection, damping))
    for tag, k in (("moderate", 0.27), ("strong", 0.93), ("near-unity", 1 - 1e-6)):
        yield Case(f"coupling-{tag}", "τ± = L(1 ± k)/R, W = L[(1+k)i₊² + (1−k)i₋²]",
                   partial(coupled, k), 1e-9)
    for n in (2, 5, 16, 32):
        yield Case(f"rc-ladder-{n}", "λₘ = −4 sin²[(2m−1)π/(4N+2)]/(RC), all taps", partial(ladder, n))
    for window in ("fast", "slow"):
        yield Case(f"stiff-{window}-window", "τ₁ = 1 ns, τ₂ = 1000 s, vⱼ = 1 − exp(−t/τⱼ)",
                   partial(stiff, window), 1e-9)
    yield Case("ramp-particular", "v₂ = I[t − τ(1−exp(−t/τ))]/(C₁+C₂)", ramp)
    yield Case("pwl-charge", "v(t) = vⱼ + Iⱼ(t−tⱼ)/C", pwl_charge)
    for tag, phase in (("cosine", 0.), ("quadrature", -math.pi/2)):
        yield Case("sine-particular-"+tag, "Re{E exp(jωt)/(1+jωRC)} plus homogeneous transient",
                   partial(sine_particular, phase))
    yield Case("sine-midpoint-hold", "geometric ZOH convolution and exact error to a continuous sine",
               held_sine, 1e-9)
    for cosine in (False,True):
        yield Case("forced-lc-resonance-"+("cos" if cosine else "sin"),
                   "repeated-pole ZOH convolution, resonant growth attenuated by sin(h/2)/(h/2)",
                   partial(driven_lc_resonance,cosine),1e-9)
    for bits in (0, 8, 12, 16, 20, 24, 28, 32, 36, 40):
        yield Case(f"biased-rc-drop-2pow-{bits}", "i=2⁻ᵏ exp(−2t), Wᵣ=2⁻²ᵏ(1−exp(−4))/4",
                   partial(biased_discharge, bits, False), 1e-9)
    for bits in (16, 32, 40):
        yield Case(f"grounded-rc-drop-2pow-{bits}", "same resistor drop and dissipation with the source grounded",
                   partial(biased_discharge, bits, True), 1e-9)
    for n in (1, 1_000_000):
        yield Case(f"lc-{n}-periods", "2W = v²+i² = 1, phase = π/4 at N+⅛ turns",
                   partial(long_lc, n), 1e-9 if n > 1 else 1e-11)
    for tag,n,critical in (("lossless-8",8,None),("mixed-critical-8",8,3),("mixed-critical-16",16,7)):
        yield Case("distributed-lc-"+tag, "ωₘ=2 sin(θₘ/2)/√LC, common damping with all tap voltages and currents",
                   partial(distributed_ladder,n,critical),1e-9)
    for tag,n,k in (("four",4,0.62),("near-unity",4,1-2**-20),("near-negative-limit",4,-1/3+2**-20),
                    ("six-signed",6,0.76)):
        yield Case("winding-modes-"+tag,"Lcommon=L[1+(N−1)k], Ldiff=L(1−k) with signed modal projection",
                   partial(multiwinding,n,k),winding_tolerance(n,k))
    for ratio in (1e4,1e8,1e12):
        for window in ("fast","slow"):
            yield Case(f"mixed-stiff-{ratio:.0e}-{window}", "symmetric bridge eigenmodes RC and C/(1/R+2/Rlink)",
                       partial(stiff_bridge,ratio,window),1e-9)
    for bits in (16,32,40):
        yield Case(f"rc-branch-normalized-{bits}", "v=1+2⁻ᵏu, resistor energy scales by 2⁻²ᵏ",
                   partial(normalized_branch,bits),1e-9)
    for tag,duration in (("tiny",2.**-35),("unit",1.),("long",16.)):
        yield Case("jordan-kernel-"+tag,"E=expm1(λt)I+t exp(λt)N, N²=0, including complex shifts",
                   partial(jordan_kernel,duration),1e-10)
    for ratio in (1e8,1e12):
        yield Case(f"stiff-kernel-basis-{ratio:.0e}","separate dense-matrix rounding from eigenbasis propagation",
                   partial(stiff_kernel_basis,ratio),1e-9)
    for bits in (4,12,20,28,36):
        yield Case(f"beating-moments-{bits}", "∫cos(ω₁t)cos(ω₂t) and ∫(cos(ω₁t)−cos(ω₂t))² at 70 digits",
                   partial(nearby_modes,bits),1e-9)
    for tag,nx,ny,rv in (("degenerate",5,5,1.),("near-degenerate",5,5,1+2**-30),
                         ("anisotropic",4,7,2.3)):
        yield Case("rc-mesh-"+tag,"Dirichlet mesh sine-product eigenmodes and resistor energy conservation",
                   partial(rc_mesh,nx,ny,rv),1e-9)
    yield Case("coupling-to-ideal-transformer","finite coupled RL modes approach the XF/magnetizing Thevenin solution",
               perfect_coupling_limit,1e-9)
    for tag,amplitude,symmetric in (("asymmetric-small",0.42,False),("asymmetric-large",1.9,False),
                                    ("symmetric-multisegment",1.65,True),("turn-at-knee",1.,True)):
        yield Case("nonlinear-lc-"+tag,"piecewise circular LC arcs, ∫v dq+Li²/2 conserved, period twice the descent",
                   partial(nonlinear_lc,amplitude,symmetric),1e-9)
