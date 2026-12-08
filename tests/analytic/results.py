"""Fourier series, exact signal statistics, extrema and hand-solved AC networks."""
if __name__ == "__main__":
    from .run_all import main
    raise SystemExit(main("results"))

import math
from functools import partial

import numpy as np
import pwlsim as P
from pwlx.analytic import beating

from pwlx.analytic.checks import Case
from pwlx.analytic.normal_modes import winding_group
from pwlx.analytic.nonlinear_storage import charge_energy


def harmonics(res, name, coefficients, mean_square, check, method="auto"):
    n = len(coefficients)-1
    series = res.fourier(name, n, method=method)
    check("complex Fourier series", series, coefficients)
    rms = np.abs(coefficients)*math.sqrt(2)
    rms[0] = abs(coefficients[0])
    check("harmonic RMS", res.harmonic_rms(name, n, method=method), rms)
    check("mean", res.avg(name), coefficients[0].real, scale=math.sqrt(mean_square))
    check("RMS", res.rms(name), math.sqrt(mean_square))
    fundamental = math.sqrt(2)*abs(series[1])
    total = res.mean_square(name)
    residual = (total-res.avg(name)**2)/fundamental**2-1
    expected = (mean_square-coefficients[0].real**2)/rms[1]**2-1
    if expected > 1e-12:
        check("all-harmonic THD", math.sqrt(max(0., residual)), math.sqrt(expected))


def square_circuit(period, duty, phase, low, high):
    c = P.Circuit()
    c.V("top", "p", "0", high)
    c.V("bottom", "m", "0", low)
    c.SW("H", "p", "s", 0, np.inf, gate="g1")
    c.SW("B", "m", "s", 0, np.inf, gate="g2")
    return c, P.pwm(period, duty, phase=phase*period)


def square_coeff(duty, phase, low, high, n):
    k = np.arange(n+1)
    series = (high-low)*duty*np.sinc(k*duty)*np.exp(-2j*np.pi*k*(phase+duty/2))
    series[0] += low
    return series


def square(duty, phase, method, check):
    period, low, high = 0.8, -1.2, 2.8
    c, gates = square_circuit(period, duty, phase, low, high)
    c.R("R", "s", "0", 3.)
    res = P.Simulator(c, period, gates, steps=21).transient(period, nsamp=11)
    coefficients = square_coeff(duty, phase, low, high, 37)
    harmonics(res, "R.v", coefficients, duty*high**2+(1-duty)*low**2, check, method)
    check("two one-sided extrema", res.extrema("R.v"), [low, high])


def linear_edges(trapezoid, check):
    low, high, period, inductance = -0.8, 1.7, 1., 0.4
    t1, t2, t3 = (0.16, 0.51, 0.76) if trapezoid else (0.37, 0.37, 1.)
    rise, fall = (high-low)/t1, (low-high)/(t3-t2)
    c = P.Circuit()
    c.V("P", "p", "0", inductance*rise)
    c.V("N", "n", "0", inductance*fall)
    c.SW("H", "p", "x", 0., np.inf, gate="h")
    c.SW("D", "n", "x", 0., np.inf, gate="d")
    gates = {"h": [(0., t1)], "d": [(t2, t3)]}
    if trapezoid:
        c.SW("Z", "0", "x", 0., np.inf, gate="z")
        gates["z"] = [(t1,t2), (t3,period)]
    c.L("L", "x", "0", inductance, i0=low)
    res = P.Simulator(c, period, gates, steps=19).transient(period, nsamp=17)
    k = np.arange(1, 42)
    jw = 2j*np.pi*k
    jumps = np.array([rise, -rise, fall, -fall])
    edges = np.array([0.,t1,t2,t3])
    coefficients = np.empty(len(k)+1, complex)
    coefficients[1:] = (np.exp(-jw[:, None]*edges) @ jumps)/jw**2
    ramps = t1 + (t3-t2)
    coefficients[0] = ramps*(low+high)/2 + (t2-t1)*high + (1-t3)*low
    square = ramps*(low**2+low*high+high**2)/3 + (t2-t1)*high**2+(1-t3)*low**2
    harmonics(res, "L.i", coefficients, square, check)
    peak = res.peak("L.i")
    check("maximum current", peak["max"], high)
    if not trapezoid:
        check("time of unique maximum", peak["t_max"], t1)


def exponential_fourier(tau, method, check):
    period, duty, low, high = 1., 0.3125, -0.75, 2.25
    c, gates = square_circuit(period, duty, 0., low, high)
    c.R("R", "s", "o", 1.)
    c.C("C", "o", "0", tau)
    res = P.Simulator(c, period, gates, steps=23).steady_state(origin=0, tol=1e-12, nsamp=13)
    k = np.arange(33)
    coefficients = square_coeff(duty, 0., low, high, len(k)-1)/(1+2j*np.pi*k*tau)
    check("filtered Fourier series", res.fourier("C.v", len(k)-1, method=method), coefficients)
    a, b = math.exp(-duty/tau), math.exp(-(1-duty)/tau)
    vmin = (low*(1-b)+b*high*(1-a))/(1-a*b)
    vmax = high+(vmin-high)*a
    check("periodic extrema", res.extrema("C.v"), [vmin, vmax])
    data = res.split("H")["on"]
    q = (high-vmin)*tau*(1-a)
    i2 = (high-vmin)**2*tau/2*(1-a*a)
    check("switch charge integral", data["int_i"], q)
    check("switch squared-current integral", data["int_i2"], i2)


def ringing(method, check):
    alpha, omega0, cap, amplitude, span = 0.7, 5., 0.25, 1.3, 1.37
    inductance = 1/(omega0**2*cap)
    omega = math.sqrt(omega0**2-alpha**2)
    c = P.Circuit()
    c.L("L", "0", "r", inductance, i0=amplitude*omega*cap)
    c.R("R", "r", "o", 2*alpha*inductance)
    c.C("C", "o", "0", cap)
    res = P.Simulator(c, span, steps=17).transient(span, nsamp=41)
    jw = 2j*np.pi*np.arange(29)/span
    def integral(exponent):
        return np.expm1(exponent*span)/exponent
    cf = amplitude/(2j*span)*(integral(-alpha+1j*omega-jw)-integral(-alpha-1j*omega-jw))
    square = amplitude**2/(2*span)*(integral(-2*alpha)-integral(-2*alpha+2j*omega).real)
    harmonics(res, "C.v", cf, square, check, method)
    peak = res.peak("C.v")
    for key, theta in (("max", math.atan2(omega,alpha)), ("min", math.atan2(omega,alpha)+math.pi)):
        time = theta/omega
        check("ringing time of "+key, peak["t_"+key], time)
        check("ringing "+key, peak[key], amplitude*math.exp(-alpha*time)*math.sin(theta))


def sine_resonance(method, check):
    c = P.Circuit()
    c.L("L", "x", "0", 1.)
    c.C("C", "x", "0", 1., v0=1.)
    span = 2*math.pi
    res = P.Simulator(c, span, steps=35).transient(span, nsamp=15)
    target = np.zeros(18, complex)
    target[1] = 0.5
    check("cosine at a coincident natural pole", res.fourier("C.v", 17, method=method), target)
    target[1] = -0.5j
    check("quadrature current", res.fourier("L.i", 17, method=method), target)


def peak_alias(samples, check, *, cycles=12):
    phase = math.pi/3
    span = 2*math.pi*cycles
    c = P.Circuit()
    c.L("L", "x", "0", 1., i0=math.sin(phase))
    c.C("C", "x", "0", 1., v0=math.cos(phase))
    sim = P.Simulator(c,span)
    res = sim.transient(span) if samples is None else sim.transient(span,nsamp=samples)
    peak = res.peak("C.v")
    check("global minimum", peak["min"], -1.)
    check("global maximum", peak["max"], 1.)
    check("derivative at minimum", math.sin(peak["t_min"]+phase), 0., scale=1.)
    check("derivative at maximum", math.sin(peak["t_max"]+phase), 0., scale=1.)
    expected = np.zeros(cycles+1, complex)
    expected[cycles] = np.exp(1j*phase)/2
    check("full-period harmonic", res.fourier("C.v", cycles), expected)


def peak_alias_sampled(samples, low, high, check, *, cycles=12):
    """the sampled peak method (exact_peaks off, profile 'search'): extrema are searched between the recorded
    samples only, so samples commensurate with the oscillation (one per turn: stroboscopic, or the default 200 over 200
    turns) all read cos(pi/3) = 0.5 and the method reports 0.5 as minimum and maximum; with samples that resolve the
    turn it finds +-1.  A documented property of the option, not an error of the exact method (peak-stroboscopic)."""
    phase = math.pi/3
    span = 2*math.pi*cycles
    c = P.Circuit()
    c.L("L", "x", "0", 1., i0=math.sin(phase))
    c.C("C", "x", "0", 1., v0=math.cos(phase))
    sim = P.Simulator(c, span)
    sim.exact_peaks = False
    res = sim.transient(span) if samples is None else sim.transient(span, nsamp=samples)
    peak = res.peak("C.v")
    check("sampled minimum", peak["min"], low)
    check("sampled maximum", peak["max"], high)


def windowed_ramp(check):
    nominal, start, stop, initial, slope = 1.3, 0.17, 0.91, 0.7, -2.5
    c = P.Circuit()
    c.I("I", "0", "x", slope*0.2)
    c.C("C", "x", "0", 0.2, v0=initial)
    res = P.Simulator(c, nominal, steps=17).transient(stop, t0=start, nsamp=29)
    h = stop-start
    k = np.arange(1,27)
    freq = -2j*np.pi*k/nominal
    j0 = np.expm1(freq*h)/freq
    j1 = (h*np.exp(freq*h)-j0)/freq
    target = np.r_[(initial*h+slope*h**2/2)/nominal, (initial*j0+slope*j1)/nominal]
    check("partial record on a longer Fourier period", res.fourier("C.v", len(k), T=nominal), target)
    times, charge = res.integral_wave("C.v + 2")
    dt = times-start
    check("affine cumulative integral at nonzero t0", charge, (initial+2)*dt+slope*dt**2/2)
    prod = (initial+2)*(initial-1)*h + (2*initial+1)*slope*h**2/2 + slope**2*h**3/3
    check("mixed affine product", res.integral_prod("C.v + 2","C.v - 1"), prod)


def ac_one_pole(kind, highpass, check):
    r, storage = 2.5, 0.37
    freq = np.logspace(-3, 3, 23)
    s = 2j*np.pi*freq
    drive = (1+0.4j)*np.exp(0.03j*np.arange(len(freq)))
    c = P.Circuit()
    c.V("E", "p", "0", 23.)
    c.R("R", "p", "x", r)
    if kind == "rc":
        c.C("X", "x", "0", storage)
        impedance = 1/(s*storage)
    else:
        c.L("X", "x", "0", storage)
        impedance = s*storage
    res = P.ac_analysis(c, freq, drive={"E": drive})
    probe = "R" if (kind == "rc") == highpass else "X"
    z_part = r if probe == "R" else impedance
    check("complex transfer", res.transfer(probe+".v", "E"), z_part/(r+impedance))
    check("input impedance", res.zin("E"), r+impedance)
    check("source power", res.power("E"), -0.5*r*np.abs(drive/(r+impedance))**2)


def ac_resonator(parallel, quality, check):
    inductance, capacitance = 0.31, 0.19
    omega0 = 1/math.sqrt(inductance*capacitance)
    z = math.sqrt(inductance/capacitance)
    resistance = z*quality if parallel else z/quality
    alpha = omega0/(2*quality)
    lo, hi = math.hypot(omega0, alpha)-alpha, math.hypot(omega0, alpha)+alpha
    omega = np.array([lo, omega0, hi])
    c = P.Circuit()
    if parallel:
        c.I("E", "0", "p", 0.)
        c.R("R", "p", "0", resistance)
        c.C("C", "p", "0", capacitance)
        c.L("L", "p", "0", inductance)
        measured = P.ac_analysis(c, omega/(2*np.pi), drive={"E": 1.}).v("p")
        expected = 1/(1/resistance+1j*(omega*capacitance-1/(omega*inductance)))
        peak = resistance
    else:
        c.V("E", "p", "0", 0.)
        c.R("R", "p", "a", resistance)
        c.L("L", "a", "b", inductance)
        c.C("C", "b", "0", capacitance)
        measured = P.ac_analysis(c, omega/(2*np.pi), drive={"E": 1.}).i("L")
        expected = 1/(resistance+1j*(omega*inductance-1/(omega*capacitance)))
        peak = 1/resistance
    check("resonant phasor", measured, expected)
    check("two half-power points", np.abs(measured)/peak, [1/math.sqrt(2), 1, 1/math.sqrt(2)])


def ac_coupled(k, check):
    la, lb, ra, rb = 0.12, 0.29, 1.4, 0.85
    mutual = k*math.sqrt(la*lb)
    c = P.Circuit()
    c.V("E", "p", "0", 0.)
    c.R("Ra", "p", "a", ra)
    c.L("A", "a", "0", la)
    c.R("Rb", "0", "b", rb)
    c.L("B", "b", "0", lb)
    c.K("M", ["A","B"], [[la,mutual],[mutual,lb]])
    frequency = np.geomspace(0.1, 300, 17)
    s = 2j*np.pi*frequency
    drive = -0.5+1.2j
    res = P.ac_analysis(c, frequency, drive={"E": drive})
    zin = ra+s*la-(s*mutual)**2/(rb+s*lb)
    ip = drive/zin
    secondary = -s*mutual*ip/(rb+s*lb)
    check("reflected impedance", res.zin("E"), zin)
    check("secondary phasor", res.i("B"), secondary)
    check("secondary active power", res.power("Rb"), 0.5*rb*np.abs(secondary)**2)


def ac_floating(check):
    turns, resistance, drive = -2.25, 3.4, -1.+0.6j
    c = P.Circuit()
    c.XF("X", [("a", "b", 1.), ("c", "d", turns)])
    c.R("load", "c", "d", resistance)
    res = P.ac_analysis(c, [0.3, 700.], drive={("a","b"): drive})
    check("signed secondary phasor", res.value("X.w1.v"), np.full(2, turns*drive))
    check("differential input impedance", res.zin("Vac0"), np.full(2, resistance/turns**2))
    check("secondary heating", res.power("load"), np.full(2, abs(turns*drive)**2/(2*resistance)))


def ac_bias(voltage, expected_cap, check):
    c = P.Circuit()
    c.V("E", "p", "0", 2.)
    c.R("R", "p", "x", 3.)
    c.CQ("C", "x", "0", [(0.,0.), (1.,0.2), (3.,1.4)])
    frequency = np.geomspace(0.05, 30, 15)
    res = P.ac_analysis(c, frequency, drive={"E": 1.}, bias={"C": voltage})
    check("biased incremental-capacitance transfer", res.v("x"), 1/(1+2j*np.pi*frequency*3*expected_cap))


def winding_phasors(n,k,check):
    c,_,_,r,projection,common,differential = winding_group(n,k)
    f = np.geomspace(0.02,1000.,27)
    s = 2j*np.pi*f
    drive = np.exp(0.63j*np.arange(n))*np.linspace(0.6,2.1,n)
    res = P.ac_analysis(c,f,drive={f"E{j}":drive[j] for j in range(n)})
    cm = projection@drive
    ref = cm[:,None]/(r+s*common)+(drive-cm)[:,None]/(r+s*differential)
    for j in range(n):
        check(f"multiport current {j}",res.i(f"L{j}"),ref[j])
        check(f"multiport load power {j}",res.power(f"R{j}"),r*np.abs(ref[j])**2/2)


def capacitance_conventions(bias,check):
    v = np.array([-2.,-0.5,0.,1.,3.])
    q = np.array([-0.43,-0.25,0.,0.15,1.05])
    table = list(zip(v,q))
    c = P.Circuit()
    c.V("E","p","0",0.)
    c.R("R","p","x",1.3)
    c.CQ("C","x","0",table,v0=bias)
    spans = np.r_[0.,np.sort(v[(v > min(0.,bias)) & (v < max(0.,bias))]),bias]
    spans = np.sort(spans) if bias > 0 else np.sort(spans)[::-1]
    values = np.interp(spans,v,q)
    area = np.sum((spans[:-1]+spans[1:])*np.diff(values)/2)
    iq = np.interp(bias,v,q)
    slopes = np.diff(q)/np.diff(v)
    left = np.searchsorted(v,bias,side="left")-1
    right = np.searchsorted(v,bias,side="right")-1
    small = (slopes[left]+slopes[right])/2
    for mode,cap in (("small",small),("charge",iq/bias),("energy",2*area/bias**2)):
        check(mode+" equivalent capacitance",P.cq_capacitance(table,bias,kind=mode),cap)
        opt = {"bias":{"C":bias}} if mode=="small" else {"replace":{"C":("C",cap)}}
        f = np.array([0.27,1.1,5.3])
        res = P.ac_analysis(c,f,drive={"E":1+0.7j},**opt)
        check(mode+" RC phasor",res.v("x"),(1+0.7j)/(1+2j*np.pi*f*1.3*cap))


def differential_spectrum(bits,method,check):
    span = 2.1
    c,l2 = beating.beat_circuit(bits)
    res = P.Simulator(c,span,steps=19).transient(span,nsamp=59)
    _,_,_,series = beating.moments(l2,span,16)
    observed = res.fourier("A.v - B.v",16,method=method)
    # Each constituent waveform has unit amplitude. A componentwise absolute uncertainty
    # of eps per waveform contributes at most 2 eps to their normalized integral.
    floor = 2*np.finfo(float).eps
    check("differential DC term",observed[0],series[0],atol_floor=floor)
    check("differential AC spectrum",observed[1:],series[1:],atol_floor=floor)


def undamped_ac(detuning,check):
    c = P.Circuit()
    c.V("E","p","0",0.)
    c.L("L","p","x",1.)
    c.C("C","x","0",1.)
    frequency = (1+detuning)/(2*math.pi)
    omega = 2*math.pi*frequency
    if omega==1.:
        try:
            result = P.ac_analysis(c,frequency,drive={"E":1.})
        except P.PWLError as exc:
            check("unbounded resonant drive diagnosed",int("singular system" in str(exc)),1)
            return
        check("unbounded resonant drive diagnosed",0,1)
        check("finite KVL residual at resonance",result.vel("L")+result.vel("C"),np.ones(1))
    else:
        result = P.ac_analysis(c,frequency,drive={"E":1.})
        impedance = 1j*(omega-1)*(omega+1)/omega
        # Componentwise uncertainty of the cancelling series reactances is eps*(XL+XC).
        floor = np.finfo(float).eps*(omega+1/omega)
        check("rationalized near-pole impedance",result.zin("E")[0],impedance,atol_floor=floor)
        check("near-pole circulating phasor",result.i("L")[0],1/impedance,rtol_floor=floor/abs(impedance))


def retained_energy(kind,check):
    drive,r,storage,span = 2.,1.,0.5,1.
    c = P.Circuit()
    c.V("E","p","0",drive)
    c.R("R","p","x",r)
    if kind=="RC":
        c.C("X","x","0",storage)
        probe = "X.v"
    else:
        c.L("X","x","0",storage)
        probe = "X.i"
    sim = P.Simulator(c,span,steps=17)
    old = sim.transient(span)
    y0 = drive*(-math.expm1(-span/storage))
    old_energy = storage*y0**2/2
    check("initial recorded energy",old.stored_energy(),old_energy)
    c.set("X",4*storage)
    check("recorded energy after public parameter edit",old.stored_energy(),old_energy)
    new = sim.transient(span)
    y1 = drive*(-math.expm1(-span/(4*storage)))
    check("new state after edit",new.value(probe,"end"),y1)
    check("new material energy",new.stored_energy(),4*storage*y1**2/2)
    check("retained recorded state",old.value(probe,"end"),y0)
    check("retained element energy integral",old.energy("X"),old_energy)
    check("retained stored-energy change",old.balance()["P_store"]*span,old_energy)


def retained_topology(method,check):
    c = P.Circuit()
    c.V("E","p","0",2.)
    c.R("R","p","x",1.)
    c.C("C","x","0",0.5)
    sim = P.Simulator(c,1.,steps=17)
    old = sim.transient(1.)
    energy = (2*(-math.expm1(-2.)))**2/4
    c.R("bleed","x","0",2.)
    new = sim.transient(1.)
    check("new loaded voltage",new.value("C.v","end"),4/3*(-math.expm1(-3.)))
    check("retained integral",old.energy("C"),energy)
    if method=="balance":
        check("balance of recorded topology",old.balance()["P_store"],energy)
    else:
        check("resistor loss of recorded topology",old.losses()["R"],-math.expm1(-4.))


def retained_linear_controls(check):
    c = P.Circuit()
    c.V("E","p","0",2.)
    c.R("R","p","x",1.)
    c.C("C","x","0",0.5)
    sim = P.Simulator(c,1.,steps=17)
    old = sim.transient(1.,nsamp=73)
    expected = 2*(-math.expm1(-2.))
    for label,change in (("source",lambda:c.set("E",3.)),("resistance",lambda:c.set("R",2.)),
                         ("clock",lambda:sim.set_timing(0.75)),("cache",sim.clear_cache)):
        change()
        new = sim.transient(0.75)
        resistance = 1. if label=="source" else 2.
        check(label+" current model endpoint",new.value("C.v","end"),3*(-math.expm1(-0.75/(resistance*0.5))))
        t,v = old.wave("C.v")
        check(label+" retained waveform",v,-2*np.expm1(-2*t))
        check(label+" retained voltage peak",old.peak("C.v")["max"],expected)
        check(label+" retained material energy",old.stored_energy(),expected**2/4)


def retained_table_energy(check):
    first = np.array([[0.,0.],[1.,0.25],[2.,0.75]])
    second = np.array([[0.,0.],[1.,0.5],[2.,1.0]])
    c = P.Circuit()
    c.I("J","0","x",0.4)
    c.CQ("C","x","0",first)
    sim = P.Simulator(c,1.,steps=21)
    old = sim.transient(1.)
    energy = 0.25/2 + (0.4-0.25)*(1+1.3)/2
    check("energy on original charge table",old.stored_energy(),energy)
    c.set("C",second)
    new = sim.transient(1.)
    check("energy on new linear charge table",new.stored_energy(),0.4*0.8/2)
    check("retained charge-table energy",old.stored_energy(),energy)
    check("retained charge-table waveform endpoint",old.value("C.v","end"),1.3)


def retained_coupled_energy(check):
    c = P.Circuit()
    c.R("Ra","a","0",1.)
    c.R("Rb","b","0",1.)
    c.L("A","a","0",1.,i0=1.1)
    c.L("B","b","0",1.,i0=-0.3)
    c.K("K",["A","B"],[[1.,0.5],[0.5,1.]])
    sim = P.Simulator(c,0.4,steps=17)
    def energy(k):
        common = 0.4*math.exp(-0.4/(1+k))
        diff = 0.7*math.exp(-0.4/(1-k))
        return (1+k)*common**2+(1-k)*diff**2
    old = sim.transient(0.4)
    check("first coupled modal energy",old.stored_energy(),energy(0.5))
    c.set("K",[[1.,-0.2],[-0.2,1.]])
    new = sim.transient(0.4)
    check("replacement mutual energy",new.stored_energy(),energy(-0.2))
    check("retained mutual energy",old.stored_energy(),energy(0.5))


def signed_storage(v0,v1,source,check):
    table = np.array([[-2.,-0.64],[-0.7,-0.28],[0.5,0.2],[1.4,0.335],[2.3,0.695]])
    volts,q = table.T
    caps = np.diff(q)/np.diff(volts)
    r = 0.8
    between = volts[1:-1][(volts[1:-1]>min(v0,v1))&(volts[1:-1]<max(v0,v1))]
    path = np.r_[v0,between if v1>v0 else between[::-1],v1]
    spans = []
    for a,b in zip(path,path[1:]):
        j = int(np.clip(np.searchsorted(volts,(a+b)/2)-1,0,len(caps)-1))
        spans.append(r*caps[j]*math.log((a-source)/(b-source)))
    span = sum(spans)
    c = P.Circuit()
    c.V("E","p","0",source)
    c.R("R","p","x",r)
    c.CQ("C","x","0",table,v0=v0)
    res = P.Simulator(c,span,steps=31).transient(span,nsamp=59)
    initial,final = charge_energy(table,v0),charge_energy(table,v1)
    check("initial signed-branch stored energy",res.stored_energy(which="start"),initial)
    check("final signed-branch stored energy",res.stored_energy(),final)
    check("signed-branch endpoint",res.value("C.v","end"),v1)
    check("electrical work through charge knots",res.energy("C"),final-initial,scale=max(initial,final))
    def q_at(v):
        j = int(np.clip(np.searchsorted(volts,v)-1,0,len(caps)-1))
        return q[j]+caps[j]*(v-volts[j])
    charge = q_at(v1)-q_at(v0)
    check("charge on extrapolated segments",res.integral("C.i"),charge)
    check("resistive energy with signed initial charge",res.energy("R"),source*charge+initial-final)


def cases():
    for tag, duty, phase, method in (("symmetric", 0.5, 0., "auto"), ("wrapped", 0.31, 0.84, "eform"),
                                     ("offset", 0.365, 0.17, "resolvent")):
        yield Case("square-"+tag, "cₖ=(H−L)D sinc(kD) exp[−j2πk(φ+D/2)], exact THD",
                   partial(square, duty, phase, method))
    for trap in (False, True):
        yield Case("trapezoid" if trap else "triangle", "slope jumps divided by (jkω)²T, polynomial RMS",
                   partial(linear_edges, trap))
    for tag, tau, method in (("slow", 0.8, "auto"), ("fast", 0.007, "eform"), ("resolvent", 0.15, "resolvent")):
        yield Case("rc-fourier-"+tag, "cₖ(input)/(1+jkωRC), branch-charge and i² integrals",
                   partial(exponential_fourier, tau, method))
    for method in ("auto", "eform", "resolvent"):
        yield Case("ringing-"+method, "cₖ=A(J₊−J₋)/(2jT), extrema at tan(ωt)=ω/α",
                   partial(ringing, method))
    for method in ("auto", "eform"):
        yield Case("lossless-fundamental-"+method, "c₁(cos)=1/2, c₁(sin)=−j/2, remaining cₖ=0",
                   partial(sine_resonance, method))
    for tag, samples in (("stroboscopic", 12), ("resolved", 61)):
        yield Case("peak-"+tag, "cos(t+π/3) has extrema ±1 with vanishing derivatives",
                   partial(peak_alias, samples), 1e-9)
    yield Case("peak-default-grid-alias","200 free turns in the recording period with the public default 200 samples",
               partial(peak_alias,None,cycles=200),1e-9)
    for tag, samples, cycles, low, high in (("stroboscopic", 12, 12, .5, .5), ("default-grid", None, 200, .5, .5),
                                            ("resolved", 61, 12, -1., 1.)):
        yield Case("peak-sampled-"+tag, "sampled peaks (exact_peaks off) see only the samples: aliased to 0.5 when "
                   "one sample falls per turn, +-1 when resolved", partial(peak_alias_sampled, samples, low, high,
                                                                           cycles=cycles), 1e-9)
    yield Case("partial-span-ramp", "∫(v₀+mt)exp(−jkωt)/T over a partial span and affine products", windowed_ramp)
    for kind in ("rc", "rl"):
        for high in (False, True):
            yield Case("ac-"+kind+("-highpass" if high else "-lowpass"), "Zbranch/(R+Z), peak-phasor power",
                       partial(ac_one_pole, kind, high))
    for parallel in (False, True):
        for q in (0.7, 5000.):
            name = "parallel" if parallel else "series"
            yield Case(f"ac-{name}-q{q:g}", "ω±=sqrt(ω₀²+α²)±α, response magnitude 1/√2 of peak",
                       partial(ac_resonator, parallel, q), 1e-9)
    for tag, k in (("positive", 0.72), ("reversed", -0.64), ("near-unity", 0.999999)):
        yield Case("ac-coupling-"+tag, "Zin=R₁+sL₁−(sM)²/(R₂+sL₂)", partial(ac_coupled, k))
    yield Case("ac-floating-transformer", "differential transformer ratio and load reflected by 1/n²", ac_floating)
    for tag, voltage, cap in (("lower", 0.3, 0.2), ("upper", 1.4, 0.6), ("knot", 1., 0.4)):
        yield Case("ac-qv-"+tag, "incremental slope dq/dv with the mean of adjacent slopes at a knot",
                   partial(ac_bias, voltage, cap))
    for tag,n,k in (("signed",6,0.76),("anti-common",4,-1/3+2**-20)):
        yield Case("ac-winding-modes-"+tag,"complex drive projected on common and repeated differential impedance",
                   partial(winding_phasors,n,k),1e-9)
    for tag,bias in (("negative",-1.3),("negative-knot",-0.5),("positive",2.2)):
        yield Case("ac-charge-equivalents-"+tag,"dq/dv, q/v and 2∫v dq/v² from independent charge segments",
                   partial(capacitance_conventions,bias))
    for bits in (12,28,36):
        for method in ("auto","eform"):
            yield Case(f"beating-fourier-{bits}-{method}","four elementary complex integrals subtracted at 70 decimal digits",
                       partial(differential_spectrum,bits,method),1e-9)
    for tag,detuning in (("exact",0.),("below",-2**-26),("above",2**-26)):
        yield Case("ac-lossless-pole-"+tag,"Z=j(ω−1)(ω+1)/ω, incompatible nonzero drive at ω=1",
                   partial(undamped_ac,detuning),1e-9)
    for kind in ("RC","RL"):
        yield Case("retained-energy-"+kind.lower(),"stored C v²/2 or L i²/2 for a recorded one-pole trajectory after a public edit",
                   partial(retained_energy,kind),1e-10)
    for method in ("balance","losses"):
        yield Case("retained-topology-"+method,"the recorded three-element circuit obeys its own energy balance after a branch is added",
                   partial(retained_topology,method),1e-10)
    yield Case("retained-source-clock-cache","original voltage, peak and energy follow their recorded exponential through independent updates",
               retained_linear_controls,1e-10)
    yield Case("retained-charge-table","piecewise ∫v dq for separate public charge tables",retained_table_energy)
    yield Case("retained-mutual-matrix","stored common/differential energy for separate signed mutual matrices",retained_coupled_energy)
    for tag,values in (("negative",(-2.9,-0.25,0.)),("positive",(3.,0.2,0.)),
                       ("cross-zero",(-2.9,1.9,3.1))):
        yield Case("pwl-stored-energy-"+tag,"U=ΣCⱼ(vb²−va²)/2 on signed and extrapolated charge segments",
                   partial(signed_storage,*values),1e-9)
