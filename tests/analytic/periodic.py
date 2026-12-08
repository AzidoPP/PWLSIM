"""Period maps, saltation, Floquet multipliers, symmetry and period doubling."""
if __name__ == "__main__":
    from .run_all import main
    raise SystemExit(main("periodic"))

import cmath
import math
from dataclasses import replace
from functools import partial

import numpy as np
import pwlsim as P

from pwlx.analytic.checks import Case
from pwlx.analytic.converters import OperatingPoint, ccm_intervals, ccm_simulator
from pwlx.analytic.discontinuous import discontinuous_orbit
from pwlx.analytic.filtered_dcm import filtered_orbit
from pwlx.analytic.oscillators import resonant_relay
from pwlx.analytic.reference import affine_map, bisect_zero, fixed_point
from pwlx.analytic.resonant_filter import half_cycle


def floquet(check, actual, first, second):
    roots = np.linalg.eigvals(actual)
    target = np.array([first, second])
    if np.max(abs(roots[::-1]-target)) < np.max(abs(roots-target)):
        roots = roots[::-1]
    check("Floquet multipliers", roots, target)


def clocked(topology, check):
    p = replace(OperatingPoint(), winding_r=0.08, switch_r=0.05, diode_r=0.06, drop=0.21, esr=0.12)
    intervals, _ = ccm_intervals(topology, p)
    periodic, jac = fixed_point(intervals)
    initial = periodic * np.array([1.07, 0.96])
    ref = initial.copy()
    for matrix, source, duration in intervals:
        phi, offset = affine_map(matrix, source, duration)
        ref = phi @ ref + offset
    sim = ccm_simulator(topology, p, reduce=False)
    end, measured, _ = sim.period_map(dict(zip(("L.i", "C.v"), initial)))
    check("one-period endpoint", end, ref)
    check("clocked Jacobian", measured, jac)
    trace = np.trace(jac)
    determinant = math.exp(sum(np.trace(a)*t for a, _, t in intervals))
    root = cmath.sqrt(trace**2-4*determinant)
    floquet(check, measured, (trace+root)/2, (trace-root)/2)
    check("Liouville determinant", np.linalg.det(measured), determinant)


def peak_circuit(m1,m2,filter_tau=None):
    """T=L=1 so the rail voltages specify the two winding slopes directly."""
    c = P.Circuit()
    c.V("E", "p", "0", m1+m2)
    c.V("load", "o", "0", m2)
    c.SW("Q", "p", "s", 0., np.inf, gate="g")
    c.SW("B", "s", "0", np.inf, 0., gate="g")
    c.L("L", "s", "o", 1.)
    if filter_tau:
        c.R("Rf", "s", "f", 1.)
        c.C("F", "f", "0", filter_tau)
    return c


def peak_controller(m1, m2, maximum=0.9, filter_tau=None, phase=0., delay=0.):
    c = peak_circuit(m1,m2,filter_tau)
    sim = P.Simulator(c, 1., {"g": [(phase, phase+maximum)]}, steps=35)
    sim.add_trigger("peak", "L.i", "g", 0, direction=1, const=-3., delay=delay)
    return sim


def saltation(m2, event_time, check):
    m1, tau, v0, peak = 1., 0.37, 0.8, 3.
    supply = m1+m2
    sim = peak_controller(m1, m2, filter_tau=tau)
    start = np.array([peak-m1*event_time, v0])
    end, actual, _ = sim.period_map(start)
    a, b = math.exp(-event_time/tau), math.exp(-(1-event_time)/tau)
    target = np.array([peak-m2*(1-event_time), (supply+(v0-supply)*a)*b])
    salt = np.array([[-m2/m1, 0.], [-supply/(tau*m1), 1.]])
    jac = np.diag([1., b]) @ salt @ np.diag([1., a])
    check("event-timed endpoint", end, target)
    check("saltation Jacobian", actual, jac)
    floquet(check, actual, -m2/m1, math.exp(-1/tau))


def peak_orbit(order, cold, check):
    m1, m2, maximum, peak = 1., 1.5, 0.9, 3.
    sim = peak_controller(m1, m2, maximum=maximum)
    duty = m2/(m1+m2)
    increment = m1*maximum-m2*(1-maximum)
    valley1 = peak-m1*duty
    if order == 1:
        start = valley1
        durations = [duty]
    else:
        ratio = m2/m1
        start = ((1+ratio)*peak-m2-ratio*increment)/(1+ratio)
        durations = [maximum, (peak-start-increment)/m1]
    seed = None if cold else {"L": start + 0.031}
    res = sim.steady_state(orbit="any", x0=seed, n_init=3 if cold else 0, nper=order, tol=1e-11,
                           origin=0, nsamp=79, max_iter=45, max_transient=60)
    t, i = res.wave("L.i")
    # A period-two orbit admits either sample of the pair at its clock origin.
    if order == 2 and abs(res.value("L.i")-start-increment) < abs(res.value("L.i")-start):
        start += increment
        durations.reverse()
    check("starting clock current", res.value("L.i"), start)
    check("closing clock current", res.value("L.i", "end"), start)
    trace = np.empty_like(t)
    initial = start
    for j, duration in enumerate(durations):
        mask = (t >= j) & ((t <= j+1) if j == order-1 else (t < j+1))
        local = t[mask]-j
        trace[mask] = initial + m1*np.minimum(local, duration)-m2*np.maximum(0, local-duration)
        initial += m1*duration-m2*(1-duration)
    check("full clock-by-clock orbit", i, trace)
    if order == 2:
        _, j1, _ = sim.period_map({"L": start})
        mid = start + m1*durations[0]-m2*(1-durations[0])
        _, j2, _ = sim.period_map({"L": mid})
        check("genuine two-cycle clock separation", abs(mid-start), increment)
        check("two-cycle Floquet multiplier", float((j2@j1)[0,0]), -m2/m1)


def attracting_two_cycle(reverse_r, check):
    m1, m2, maximum, peak = 1., 1.5, 0.9, 1.
    tau = 1/reverse_r
    increment = m1*maximum-m2*(1-maximum)
    def idle_time(valley):
        return 1-(peak-valley-increment)/m1-peak/m2
    def closure(valley):
        return m2*tau*np.expm1(-idle_time(valley)/tau)-valley
    valley = bisect_zero(closure, -m2*tau, 0.)
    high = valley+increment
    on = (peak-high)/m1
    c = P.Circuit()
    c.V("E", "p", "0", m1+m2)
    c.V("out", "o", "0", m2)
    c.L("L", "s", "o", 1.)
    c.SW("Q", "p", "s", 0., np.inf, gate="g")
    c.D("D", "0", "s", 0., 0., reverse_r)
    sim = P.Simulator(c, 1., {"g": [(0.,maximum)]}, steps=37)
    sim.add_trigger("peak", "L.i", "g", 0, direction=1, const=-peak)
    res = sim.steady_state(nper=2, origin=0, tol=1e-11, nsamp=73, max_iter=40, max_transient=80)
    t, i = res.wave("L.i")
    first_saturates = abs(res.value("L.i")-valley) < abs(res.value("L.i")-high)
    saturates = np.where(t < 1., first_saturates, not first_saturates)
    local = t-np.where(t < 1., 0., 1.)
    first = valley+m1*np.minimum(local,maximum)-m2*np.maximum(local-maximum,0.)
    second = high+m1*np.minimum(local,on)-m2*np.maximum(local-on,0.)
    after = local-on-peak/m2
    second = np.where(after > 0., m2*tau*np.expm1(-np.maximum(after,0.)/tau), second)
    check("attracting two-period waveform", i, np.where(saturates, first, second))
    _, a, _ = sim.period_map({"L": valley})
    _, b, _ = sim.period_map({"L": high})
    mu = -m2/m1*math.exp(-idle_time(valley)/tau)
    check("clipped two-cycle multiplier", (b@a)[0,0], mu, scale=1.)
    check("clock-to-clock separation", abs(high-valley), increment)


def mirrored_sim(voltage=5.):
    c = P.Circuit()
    c.V("E", "p", "0", voltage)
    for leg, cap in (("a", "A"), ("b", "B")):
        c.SW(leg+"H", "p", leg, 0., np.inf, gate=leg+"H")
        c.SW(leg+"L", leg, "0", 0., np.inf, gate=leg+"L")
        c.R("R"+cap, leg, leg+"o", 2.)
        c.C(cap, leg+"o", "0", 0.3)
    gates = P.fullbridge(1., names=("aH", "aL", "bH", "bL"))
    return P.Simulator(c, 1., gates, steps=27)


def rc_orbit(t, voltage):
    tau = 0.6
    a = math.exp(-0.5/tau)
    high, low = voltage/(1+a), voltage*a/(1+a)
    phase = t % 1.
    return np.where(phase < 0.5, voltage+(low-voltage)*np.exp(-phase/tau),
                    high*np.exp(-(phase-0.5)/tau))


def symmetry(check):
    sim = mirrored_sim()
    sim.set_symmetry(pairs=[("aH","bH"), ("aL","bL"), ("A","B"), ("RA","RB")],
                     nodes=[("a","b"), ("ao","bo")])
    full = sim.steady_state(origin=0, tol=1e-12, nsamp=73)
    half = sim.steady_state(origin=0, tol=1e-12, nsamp=73, symmetry=True)
    for name, offset in (("A.v", 0.), ("B.v", 0.5)):
        t, v = full.samples(name)
        check("full-period "+name, v, rc_orbit(t+offset, 5.))
        th, vh = half.samples(name)
        check("half-period shooting "+name, vh, rc_orbit(th+offset, 5.))
        check("full vs symmetry state "+name, half.value(name), full.value(name))


def continuation(check):
    target = 8.
    sim = mirrored_sim(voltage=1.)
    marched = P.continuation(sim, "E", target, start=1., steps=4, scale="lin", tol=1e-12,
                             origin=0, nsamp=59)
    cold = mirrored_sim(voltage=target).steady_state(tol=1e-12, origin=0, nsamp=59)
    for name, offset in (("A.v", 0.), ("B.v", 0.5)):
        for label, result in (("continued", marched), ("cold", cold)):
            t, wave = result.wave(name)
            check(label + " "+ name, wave, rc_orbit(t+offset, target))
        check("matched start "+name, marched.value(name), cold.value(name))


def autonomous_map(half_time, check):
    sim,a,b,lower = resonant_relay(half_time)
    half,add = affine_map(a,b,half_time/2)
    full,_ = affine_map(a,b,half_time)
    start = half@lower+add
    n = np.array([1.,0.])
    high_salt = np.eye(2)+np.outer(-2*b,n)/(n@(a@(-lower)+b))
    low_salt = np.eye(2)+np.outer(2*b,n)/(n@(a@lower-b))
    reference = half@low_salt@full@high_salt@half
    end,jac,_ = sim.period_map(dict(zip(("L.i","C.v"),start)))
    check("periodic strobe state",end,start)
    check("two relay saltations",jac,reference)
    transverse = math.exp(2*half_time*np.trace(a))*high_salt[0,0]*low_salt[0,0]
    floquet(check,jac,1.,transverse)


def delayed_lifted_map(mode,check):
    m1,m2,phase,delay,tau,peak = 1.,1.5,0.48,0.12,0.37,3.
    supply = m1+m2
    duty = m2/supply
    rho = phase+duty-1
    sim = peak_controller(m1,m2,filter_tau=tau,phase=phase,delay=delay)
    current = peak+m1*(delay-duty+1-phase)
    a,b,c = (math.exp(-h/tau) for h in (rho,phase-rho,1-phase))
    voltage = supply*(c*b*(1-a)+1-c)/(1-a*b*c)
    start = np.array([current,voltage,rho])
    if mode != "derivative":
        options = {}
        if mode in ("seeded","exact-seed"):
            seed = start if mode == "exact-seed" else start+np.array([current*0.01,-voltage*0.03,0.003])
            options = dict(x0={"L":seed[0],"F":seed[1]},gv0={"g":1},pending0=[(seed[2],"g",0)],n_init=0)
            if mode == "seeded":
                # The comparator already fired to create this pending turn-off.
                options["suppress0"] = ["peak"]
        try:
            res = sim.steady_state(orbit="any", origin="auto" if mode == "auto" else 0.,tol=1e-11,nsamp=79,**options)
        except P.ConvergenceError as exc:
            if mode != "fixed-origin" or "cycles with period 2" not in str(exc):
                raise
            # The fixed origin samples a period-two discrete structure from rest.
            # An origin away from the pending edge still has to return the analytic orbit.
            res = sim.steady_state(orbit="any", origin="auto",tol=1e-11,nsamp=79)
        check("periodic current at pending boundary",res.value("L.i"),current)
        check("periodic filter at pending boundary",res.value("F.v"),voltage)
        check("pending-action structure",len(res.info["pending"]),1)
        if res.info["pending"]:
            check("pending turn-off time",res.info["pending"][0][0],rho)
        return
    def physical_endpoint(point):
        i0,v0,remaining = point
        first = supply+(v0-supply)*math.exp(-remaining/tau)
        second = first*math.exp(-(phase-remaining)/tau)
        iclock = i0+supply*remaining-m2*phase
        return np.array([iclock+m1*(1-phase),supply+(second-supply)*math.exp(-(1-phase)/tau),
                         phase+(peak-iclock)/m1+delay-1])
    def engine_endpoint(point):
        i,v,r = point
        out = sim.transient(1.,x0={"L":i,"F":v},gv0={"g":1},pending0=[(r,"g",0)],nsamp=11)
        return np.array([out.value("L.i","end"),out.value("F.v","end"),out.final_pending[0][0]])
    jac = np.zeros((3,3))
    for j,step in enumerate((0.007,0.013,0.004)):
        delta = np.eye(3)[j]*step
        plus,minus = engine_endpoint(start+delta),engine_endpoint(start-delta)
        check(f"positive perturbation {j}",plus,physical_endpoint(start+delta))
        check(f"negative perturbation {j}",minus,physical_endpoint(start-delta))
        jac[:,j] = (plus-minus)/(2*step)
        if j == 2:
            # The filter contains exp(rho/tau). Its exact symmetric secant factor is sinh(x)/x.
            jac[1,j] *= (step/tau)/math.sinh(step/tau)
    theory = np.array([[1.,0.,supply],[0.,math.exp(-1/tau),supply/tau*math.exp(-(1-rho)/tau)],
                       [-1/m1,0.,-supply/m1]])
    check("augmented current-filter-pending Jacobian",jac,theory)


def rectified_symmetry(check):
    drive,lr,cr,load,co = 2.,0.32,0.08,2.52,1.1
    period = 2*(2*math.pi/3)*math.sqrt(lr*cr)
    ref = half_cycle("NP",drive,lr,cr,None,load,co,period)
    c = P.Circuit()
    c.V("E","p","0",drive)
    for leg in ("a","b"):
        c.SW(leg+"H","p",leg,0.,np.inf,gate=leg+"H")
        c.SW(leg+"L",leg,"0",0.,np.inf,gate=leg+"L")
    c.L("Lr","a","x",lr)
    c.C("Cr","x","pri",cr)
    c.XF("X",[("pri","b",1.),("p1","0",1.),("0","p2",1.)])
    c.D("Dp","p1","o",0.,0.,np.inf)
    c.D("Dn","p2","o",0.,0.,np.inf)
    c.C("Co","o","0",co)
    c.R("R","o","0",load)
    sim = P.Simulator(c,period,P.fullbridge(period,names=("aH","aL","bH","bL")),steps=43,reduce=False)
    sim.set_symmetry(pairs=[("aH","bH"),("aL","bL"),("Dp","Dn")],nodes=[("a","b"),("p1","p2")],
                     negate=["Lr","Cr"],keep=["Co"])
    names = ("Cr.v","Lr.i","Co.v")
    for symmetric in (False,True):
        result = sim.steady_state(origin=0,symmetry=symmetric,tol=1e-11,nsamp=83)
        label = "half" if symmetric else "full"
        for j,name in enumerate(names):
            check(label+" shooting start "+name,result.value(name),ref.starts[0][j])
        t,measured = result.samples("Co.v")
        local = np.where(t>=period/2,t-period/2,t)
        wave = []
        for dt in local:
            j = int(dt >= ref.durations[0])
            m,d = affine_map(*ref.matrices[j],dt-j*ref.durations[0])
            wave.append((m@ref.starts[j]+d)[-1])
        check(label+" rectified waveform",measured,wave)


def mode_continuation(reverse,check):
    voltage,period,duty,light,heavy,cap,rb = 6.,0.16,0.36,3.1,0.85,0.11,150.
    le = discontinuous_orbit("buck",0.45,voltage,period,light,duty,rb).inductance
    start,target = (light,heavy) if reverse else (heavy,light)
    p = OperatingPoint(voltage=voltage,period=period,duty=duty,inductance=le,capacitance=cap,load=start)
    sim = ccm_simulator("buck",p,reverse_r=rb)
    result = P.continuation(sim,"load",target,start=start,scale="lin",steps=5,origin=0,tol=1e-11,nsamp=73)
    cold = ccm_simulator("buck",replace(p,load=target),reverse_r=rb).steady_state(origin=0,tol=1e-11,nsamp=73)
    if reverse:
        intervals,_ = ccm_intervals("buck",replace(p,load=target))
        initial,_ = fixed_point(intervals)
        duration = period*(1-duty)
    else:
        orbit = filtered_orbit("buck",voltage,target,le,cap,period,duty,rb)
        initial,duration = orbit.starts[0],orbit.durations[1]
    for tag,res in (("continued",result),("direct",cold)):
        check(tag+" absolute initial state",[res.value("L.i"),res.value("C.v")],initial)
        check(tag+" diode interval",res.split("D")["on"]["t"],duration)
    check("same target basin",result.x0,cold.x0)


def nearly_neutral(tau,check):
    voltage,duty = 3.2,0.375
    c = P.Circuit()
    c.V("E","p","0",voltage)
    c.SW("H","p","s",0.,np.inf,gate="g")
    c.SW("B","s","0",np.inf,0.,gate="g")
    c.R("R","s","o",1.)
    c.C("C","o","0",tau)
    sim = P.Simulator(c,1.,{"g":[(0.,duty)]},steps=16)
    up = -math.expm1(-duty/tau)
    down = -math.expm1(-(1-duty)/tau)
    denominator = -math.expm1(-1/tau)
    expected = voltage*math.exp(-(1-duty)/tau)*up/denominator
    delta = voltage*up*down/denominator
    res = sim.steady_state(tol=1e-11,origin=0,nsamp=37,max_iter=70,max_transient=90)
    check("slow-mode shooting start",res.value("C.v"),expected)
    check("DC charge balance",res.avg("C.v"),voltage*duty)
    _,jac,_ = sim.period_map({"C":expected})
    check("slow Floquet multiplier",jac[0,0],math.exp(-1/tau))
    lo,hi = res.extrema("C.v")
    # Reporting two binary64 endpoints limits the resolution of their difference.
    quantization = 4*math.ulp(expected)
    check("peak difference at representable precision",hi-lo,delta,scale=max(delta,quantization/1e-9))


def net_charge_drift(kind,balanced,check):
    c = P.Circuit()
    if kind=="capacitor":
        c.I("J","0","x",0.25)
        c.C("X","x","0",0.5)
        sim = P.Simulator(c,1.,steps=16)
        increment = 0.5
        quantity = "X.v"
    else:
        positive,negative = (3. if balanced else 3.25),-1.
        c.V("P","p","0",positive)
        c.V("N","n","0",negative)
        c.SW("H","p","x",0.,np.inf,gate="g")
        c.SW("B","n","x",np.inf,0.,gate="g")
        c.L("X","x","0",1.)
        sim = P.Simulator(c,1.,{"g":[(0.,0.25)]},steps=16)
        increment = 0.25*positive+0.75*negative
        quantity = "X.i"
    for seed in (-0.3,1.25):
        end,jac,_ = sim.period_map({"X":seed})
        check("state translation",end[0]-seed,increment,scale=1.)
        check("neutral multiplier",jac[0,0],1.)
    if balanced:
        res = sim.steady_state(x0={"X":1.25},n_init=0,origin=0,nsamp=35,tol=1e-11)
        check("supplied member of neutral family",res.value(quantity),1.25)
        check("zero net volt-seconds",res.integral("X.v"),0.,scale=3.)
    else:
        try:
            result = sim.steady_state(max_iter=18,max_transient=30,origin=0,nsamp=35,tol=1e-11)
        except P.ConvergenceError:
            check("nonzero translation rejects periodic closure",1,1)
            return
        check("nonzero translation rejects periodic closure",0,1)
        check("reported absolute period residual",result.value(quantity,"end")-result.value(quantity),0.,scale=1.)


def diode_voltage_saltation(loaded,check):
    ca,cb,drive,drop,va,vb,span = 0.23,0.48,0.7,0.16,0.1,1.05,0.8
    load = 4.1 if loaded else np.inf
    c = P.Circuit()
    c.I("J","0","a",drive)
    c.C("A","a","0",ca,v0=va)
    c.C("B","b","0",cb,v0=vb)
    c.D("D","a","b",drop,0.,np.inf)
    if loaded:
        c.R("R","b","0",load)
    sim = P.Simulator(c,span,steps=27)
    def gap(t):
        return va+drive*t/ca-drop-vb*math.exp(-t/(load*cb))
    edge = bisect_zero(gap,0.,span)
    at = vb*math.exp(-edge/(load*cb))
    remain = span-edge
    decay = math.exp(-remain/(load*(ca+cb)))
    final = drive*load+(at-drive*load)*decay if loaded else at+drive*remain/(ca+cb)
    projection = np.array([[ca,cb],[ca,cb]])/(ca+cb)
    reference = decay*projection@np.diag([1.,math.exp(-edge/(load*cb))])
    end,jac,_ = sim.period_map({"A":va,"B":vb})
    check("post-contact terminal state",end,[final+drop,final])
    check("charge-surface saltation",jac,reference)
    res = sim.transient(span,nsamp=61)
    check("true voltage-contact time",res.switching("D")[0]["t"],edge)
    check("zero normal perturbation",jac[0]-jac[1],np.zeros(2),scale=1.)


def recovery_saltation(prefill,check):
    tau,initial,inductance,reverse,drop,roff = 0.055,0.8,0.3,1.2,0.24,6.
    a = (reverse+drop)/inductance
    q0 = prefill*tau*initial
    def q(t):
        return tau*(initial-a*t+a*tau)+(q0-tau*(initial+a*tau))*math.exp(-t/tau)
    release = bisect_zero(q,initial/a,initial/a+2*tau)
    span = release+0.037
    c = P.Circuit()
    c.V("E","0","p",reverse)
    c.L("L","p","a",inductance,i0=initial)
    c.D("D","a","0",drop,0.,roff,tau=tau,q0=q0)
    sim = P.Simulator(c,span,steps=29)
    end,jac,_ = sim.period_map({"L":initial,"D":q0})
    i_release = initial-a*release
    exp_q = math.exp(-release/tau)
    dtime = -np.array([tau*(1-exp_q),exp_q])/i_release
    k = roff/inductance
    equilibrium = -reverse/roff
    decay = math.exp(-k*(span-release))
    ifinal = equilibrium+(i_release-equilibrium)*decay
    first = decay*(np.array([1.,0.])+(k*(i_release-equilibrium)-a)*dtime)
    check("reverse-recovery endpoint",end,[ifinal,0.])
    check("stored-charge release Jacobian",jac,np.stack([first,np.zeros(2)]))
    res = sim.transient(span,nsamp=51)
    check("stored-charge event time",res.switching("D")[-1]["t"],release)


def charge_knot_map(charging,check):
    table = np.array([[0.,0.],[0.5,0.12],[1.1,0.42],[2.,0.60]])
    v0,source = (0.1,2.4) if charging else (1.8,-0.3)
    r = 0.7
    q0 = np.interp(v0,table[:,0],table[:,1])
    slopes = np.diff(table[:,1])/np.diff(table[:,0])
    knots = [0.5,1.1] if charging else [1.1,0.5]
    caps = slopes if charging else slopes[::-1]
    time,voltage = 0.,v0
    edges = []
    for knot,cap in zip(knots,caps):
        time += r*cap*math.log((source-voltage)/(source-knot))
        edges.append(time)
        voltage = knot
    tail = 0.35*r*caps[-1]
    span = time+tail
    final = source+(voltage-source)*math.exp(-0.35)
    qfinal = np.interp(final,table[:,0],table[:,1])
    c = P.Circuit()
    c.V("E","p","0",source)
    c.R("R","p","x",r)
    c.CQ("C","x","0",table,v0=v0)
    sim = P.Simulator(c,span,steps=27)
    end,jac,_ = sim.period_map({"C.q":q0})
    check("charge endpoint past two knees",end[0],qfinal)
    check("autonomous scalar derivative f(qT)/f(q0)",jac[0,0],(source-final)/(source-v0))
    res = sim.transient(span,nsamp=49)
    actual = [e[0] for e in res.event_table() if any(n=="C" for n,_,_ in e[2])]
    check("both analytic knee times",actual,edges)


def compensated_peak(ramp,check):
    m1,m2,duty,peak = 1.,1.5,0.6,3.
    c = peak_circuit(m1,m2)
    c.V("up","up","0",ramp)
    c.V("down","dn","0",-7*ramp)
    c.SW("ur","up","r",0.,np.inf,gate="clock")
    c.SW("dr","dn","r",np.inf,0.,gate="clock")
    c.L("carrier","r","0",1.)
    sim = P.Simulator(c,1.,{"g":[(0.,0.875)],"clock":[(0.,0.875)]},steps=38)
    sim.add_trigger("peak-compensated","L.i + carrier.i","g",0,direction=1,const=-peak)
    start = np.array([peak-(m1+ramp)*duty,0.])
    end,jac,_ = sim.period_map(start)
    ratio = (m1+m2)/(m1+ramp)
    theory = np.array([[1-ratio,-ratio],[0.,1.]])
    check("compensated fixed point",end,start)
    check("current and carrier Jacobian",jac,theory)
    floquet(check,jac,1-ratio,1.)
    res = sim.transient(1.,x0=start,nsamp=79)
    event = [e for e in res.switching("Q") if e["new"]==0][0]
    check("compensated cutoff duty",event["t"],duty)
    check("clock-reset carrier",res.value("carrier.i","end"),0.,scale=max(1.,ramp))


def cases():
    for topology in ("buck", "boost", "inverting", "flyback"):
        yield Case(topology+"-clocked-map", "J=Φoff Φon, det J=exp(Σhⱼ tr Aⱼ)",
                   partial(clocked, topology), 1e-10)
    for tag, m2, time in (("stable", 0.7, 0.31), ("unstable", 1.5, 0.67),
                          ("near-clock", 1.25, 0.0001)):
        yield Case("peak-saltation-"+tag, "S=I+(f⁺−f⁻)nᵀ/(nᵀf⁻), multipliers −m₂/m₁ and exp(−T/τ)",
                   partial(saltation, m2, time), 1e-9)
    yield Case("current-control-period-1", "unstable CCM fixed point Ipk−m₁D, D=0.6",
               partial(peak_orbit, 1, False), 1e-9)
    for cold in (False, True):
        tag = "cold" if cold else "perturbed"
        yield Case("current-control-period-2-"+tag, "one saturated pulse and one peak crossing give multiplier −1.5",
                   partial(peak_orbit, 2, cold), 1e-9)
    for reverse_r in (50., 100.):
        yield Case(f"current-control-attracting-2cycle-{reverse_r:g}", "DCM idle tail stabilizes μ=−(m₂/m₁)exp(−tidle/τ)",
                   partial(attracting_two_cycle, reverse_r), 1e-9)
    yield Case("swapped-leg-symmetry", "RC half-cycle exchange, vhi=E/(1+exp(−T/2τ))", symmetry)
    yield Case("source-continuation", "periodic RC orbit scales linearly with input E", continuation)
    for half_time in (0.18,0.42):
        yield Case(f"self-oscillator-floquet-{half_time:g}", "two saltations and the neutral autonomous phase multiplier",
                   partial(autonomous_map,half_time),1e-9)
    for mode in ("derivative","auto","fixed-origin","seeded","exact-seed"):
        yield Case("delayed-action-"+mode,"pending-time state, clock boundary and exponential filter gain",
                   partial(delayed_lifted_map,mode),1e-9)
    yield Case("rectified-bridge-symmetry","two antisymmetric tank states, invariant rectified state and solved release time",
               rectified_symmetry,1e-9)
    for reverse in (False,True):
        tag = "dcm-to-ccm" if reverse else "ccm-to-dcm"
        yield Case("load-continuation-"+tag,"closed-orbit target across a change in the number of conducting intervals",
                   partial(mode_continuation,reverse),1e-9)
    for tau in (1e3,1e7,1e11):
        yield Case(f"slow-shooting-tau-{tau:.0e}","expm1-conditioned scalar fixed point and target gap 1−exp(−T/τ)",
                   partial(nearly_neutral,tau),1e-9)
    for kind,balanced in (("capacitor",False),("inductor",False),("inductor",True)):
        tag = "balanced" if balanced else "drift"
        yield Case(f"neutral-{kind}-{tag}","return map x↦x+Δ, periodic closure iff net charge or volt-seconds vanish",
                   partial(net_charge_drift,kind,balanced))
    for loaded in (False,True):
        tag = "loaded" if loaded else "unloaded"
        yield Case("diode-voltage-contact-"+tag,"capacitor contact S=1 [Ca,Cb]/(Ca+Cb) followed by loaded decay",
                   partial(diode_voltage_saltation,loaded),1e-9)
    for fill in (1.,0.3):
        yield Case(f"diode-charge-release-{fill:g}","dtq/dx=−(∂q/∂x)/irelease and direct post-release current derivative",
                   partial(recovery_saltation,fill),1e-9)
    for rising in (False,True):
        yield Case("charge-knot-map-"+("up" if rising else "down"),"continuous q′ gives J=f(qT)/f(q₀) through two knees",
                   partial(charge_knot_map,rising),1e-9)
    for tag,ramp in (("uncompensated",0.),("flip-boundary",0.25),("stable",0.65),("deadbeat",1.5)):
        yield Case("slope-compensation-"+tag,"μ=(ma−m₂)/(m₁+ma), neutral offset of an explicit carrier",
                   partial(compensated_peak,ramp),1e-9)
