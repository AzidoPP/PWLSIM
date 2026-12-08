"""Cold-start Poincare orbits of comparator-controlled oscillators."""
if __name__ == "__main__":
    from .run_all import main
    raise SystemExit(main("autonomous"))

import math
from functools import partial

import numpy as np
import pwlsim as P
from scipy.optimize import root

from pwlx.analytic.checks import Case
from pwlx.analytic.converters import OperatingPoint, ccm_intervals, ccm_simulator
from pwlx.analytic.oscillators import first_unreachable_edge, resonant_relay, shunt_relay
from pwlx.analytic.reference import affine_map, interval_coefficients, interval_moments, polynomial_range


def solve(sim, gate=0):
    return sim.steady_state_autonomous("upper", orbit="any", gv0={"g": gate}, t_max=8*sim.T,
                                       tol=1e-11, nsamp=109, max_iter=30, max_transient=60)


def current_shunt(check):
    low, high, capacitance = 1.25, 2.6, 0.35
    sim = shunt_relay(low, high, capacitance=capacitance, initial=0.)
    res = solve(sim)
    down = capacitance * math.log((high-1)/(low-1))
    up = capacitance*(high-low)
    t, v = res.wave("C.v")
    s = t - res.t0
    ref = np.where(s <= down, 1+(high-1)*np.exp(-s/capacitance), low+(s-down)/capacitance)
    check("self-selected period", res.span, up+down)
    check("voltage ripple", v, ref)
    check("mean voltage", res.avg("C.v"), (down+capacitance*(high-low)+up*(high+low)/2)/(up+down))


def rc_schmitt(delay, check):
    voltage, rup, rd, cap = 4., 2., 0.5, 0.23
    low, high = 1.15, 2.7
    bottom = voltage*rd/(rd+rup)
    tau_up, tau_down = rup*cap, rup*rd*cap/(rup+rd)
    c = P.Circuit()
    c.V("E", "p", "0", voltage)
    c.R("charge", "p", "x", rup)
    c.C("C", "x", "0", cap)
    c.SW("Q", "x", "r", 0., np.inf, gate="g")
    c.R("discharge", "r", "0", rd)
    sim = P.Simulator(c, 1., {"g": 0}, steps=35)
    sim.add_trigger("upper", "C.v", "g", 1, direction=1, const=-high, delay=delay)
    sim.add_trigger("lower", "C.v", "g", 0, direction=-1, const=-low, delay=delay/2)
    res = solve(sim)
    vhi = voltage+(high-voltage)*math.exp(-delay/tau_up)
    vlo = bottom+(low-bottom)*math.exp(-delay/(2*tau_down))
    down = tau_down*math.log((vhi-bottom)/(vlo-bottom))
    up = tau_up*math.log((voltage-vlo)/(voltage-vhi))
    check("logarithmic period", res.span, up+down)
    lo, hi = res.extrema("C.v")
    check("high turning voltage", hi, vhi)
    check("low turning voltage", lo, vlo)
    t, v = res.wave("C.v")
    s = t-res.t0
    ref = np.where(s <= delay, voltage+(high-voltage)*np.exp(-s/tau_up),
                   np.where(s <= delay+down, bottom+(vhi-bottom)*np.exp(-(s-delay)/tau_down),
                            voltage+(vlo-voltage)*np.exp(-(s-down-delay)/tau_up)))
    check("section-aligned waveform", v, ref)
    if delay:
        pending = res.info["pending"]
        check("pending comparator action", len(pending), 1)
        if pending:
            check("remaining comparator delay", pending[0][0], delay)


def hysteretic_buck(reverse_r, reduce, check):
    voltage, output, drop, inductance, low, high = 5., 2., 0.25, 0.3, 0.65, 1.4
    c = P.Circuit()
    c.V("E", "p", "0", voltage)
    c.V("load", "o", "0", output)
    c.SW("Q", "p", "s", 0., np.inf, gate="g")
    c.D("D", "0", "s", drop, 0., reverse_r)
    c.L("L", "s", "o", inductance)
    sim = P.Simulator(c, 0.4, {"g": 1}, steps=37, reduce=reduce)
    sim.add_trigger("upper", "L.i", "g", 0, direction=1, const=-high)
    sim.add_trigger("lower", "L.i", "g", 1, direction=-1, const=-low)
    res = solve(sim, gate=1)
    m1, m2 = (voltage-output)/inductance, (output+drop)/inductance
    up, down = (high-low)/m1, (high-low)/m2
    check("hysteretic period", res.span, up+down)
    t, i = res.wave("L.i")
    s = t-res.t0
    check("current ripple", i, np.where(s < down, high-m2*s, low+m1*(s-down)))
    check("load power", res.power("load"), output*(high+low)/2)
    check("winding RMS", res.rms("L.i"), math.sqrt((high**2+high*low+low**2)/3))
    check("diode conduction fraction", res.split("D")["on"]["t"]/res.span, down/(up+down))


def halfbridge(symmetric, filter_r, check):
    positive, negative = 3., 3. if symmetric else 2.
    low, high, resistance, inductance = -0.7, 0.7 if symmetric else 1.0, 1.2, 0.4
    c = P.Circuit()
    c.V("Ep", "p", "0", positive)
    c.V("En", "0", "n", negative)
    c.SW("H", "p", "s", 0., np.inf, gate="g")
    c.SW("B", "s", "n", np.inf, 0., gate="g")
    c.L("L", "s", "r", inductance)
    c.R("load", "r", "0", resistance)
    if filter_r:
        c.R("Rf", "s", "f", filter_r)
        c.C("Cf", "f", "0", 0.3)
    sim = P.Simulator(c, 0.7, {"g": 1}, steps=33)
    sim.add_trigger("upper", "L.i", "g", 0, direction=1, const=-high)
    sim.add_trigger("lower", "L.i", "g", 1, direction=-1, const=-low)
    res = solve(sim, gate=1)
    tau = inductance/resistance
    upper, lower = positive/resistance, -negative/resistance
    up = tau*math.log((upper-low)/(upper-high))
    down = tau*math.log((high-lower)/(low-lower))
    check("self-oscillation frequency", 1/res.span, 1/(down+up))
    t, i = res.wave("L.i")
    s = t-res.t0
    check("half-bridge current", i, np.where(s <= down, lower+(high-lower)*np.exp(-s/tau),
                                             upper+(low-upper)*np.exp(-(s-down)/tau)))
    if filter_r:
        tau_f = filter_r*0.3
        a, b = math.exp(-down/tau_f), math.exp(-up/tau_f)
        v0 = (positive*(-math.expm1(-up/tau_f)) - b*negative*(-math.expm1(-down/tau_f))) / (
            -math.expm1(-(up+down)/tau_f))
        vmid = -negative+(v0+negative)*a
        trace = np.where(s <= down, -negative+(v0+negative)*np.exp(-s/tau_f),
                         positive+(vmid-positive)*np.exp(-(s-down)/tau_f))
        check("passive filter Poincare state", res.value("Cf.v"), v0)
        check("passive filter trajectory", res.wave("Cf.v")[1], trace)


def filtered_buck(cap, check):
    p = OperatingPoint(voltage=6., inductance=0.35, capacitance=cap, load=3., period=0.35,
                       winding_r=0.06, switch_r=0.04, diode_r=0.03, drop=0.21, esr=0.07)
    low, high = 0.9, 1.3
    modes, outputs = ccm_intervals("buck", p)
    off, on = modes[1][:2], modes[0][:2]
    def propagate(mode, x, time):
        phi, offset = affine_map(*mode, time)
        return phi@x+offset
    def residual(unknown):
        voltage, down, up = unknown
        start = np.array([high, voltage])
        mid = propagate(off, start, down)
        end = propagate(on, mid, up)
        return [mid[0]-low, end[0]-high, end[1]-voltage]
    solution = root(residual, [p.load*(high+low)/2, 0.04, 0.05], tol=1e-12)
    v0, down, up = solution.x
    if min(down, up) <= 0 or max(abs(np.array(residual(solution.x)))) > 1e-12:
        raise ArithmeticError("independent finite-output hysteresis orbit did not close")
    sim = ccm_simulator("buck", p, reduce=False)
    sim.set_timing(p.period, {"g": 1})
    sim.add_trigger("upper", "L.i", "g", 0, direction=1, const=-high)
    sim.add_trigger("lower", "L.i", "g", 1, direction=-1, const=-low)
    res = solve(sim, gate=1)
    check("two-state hysteretic period", res.span, down+up)
    t, actual = res.wave("C.v")
    local = t-res.t0
    initial = np.array([high,v0])
    mid = propagate(off,initial,down)
    expected = np.array([propagate(off,initial,tt) if tt <= down else propagate(on,mid,tt-down) for tt in local])
    check("finite capacitor waveform", actual, expected[:,1])
    check("winding-current waveform", res.wave("L.i")[1], expected[:,0])
    values = []
    for mode, duration, x, out in ((off,down,initial,outputs[1]),(on,up,mid,outputs[0])):
        coeff = interval_coefficients(*mode, duration, x)
        values.extend(polynomial_range(coeff@out["load.v"]))
    lo, hi = res.extrema("load.v")
    check("load ripple including ESR", hi-lo, max(values)-min(values))


def resonant_halfbridge(half_time, excited, check, *, first_section=False):
    sim,matrix,source,lower = resonant_relay(half_time)
    if excited:
        phi,add = affine_map(matrix,source,half_time/2)
        seed = (phi@lower+add)*[1.02,0.97]
        res = sim.steady_state_autonomous("upper", orbit="any", x0=dict(zip(("L.i","C.v"),seed)),gv0={"g":1},
                                          n_init=1,t_max=8*sim.T,tol=1e-11,nsamp=109)
    else:
        try:
            if first_section:
                res = sim.steady_state_autonomous("upper", orbit="any", gv0={"g":1},n_init=0,t_max=8*sim.T,tol=1e-11,nsamp=109)
            else:
                res = solve(sim,gate=1)
        except P.PWLError as exc:
            if "section trigger 'upper' did not fire" not in str(exc):
                raise
            edges, maximum = first_unreachable_edge(matrix,source,-lower[0])
            # n_init=0 still needs two rising crossings to form a return.
            required = 2 if first_section else 6  # five bootstrap firings plus the return map
            if (len(edges)+1)//2 >= required or maximum >= -lower[0]:
                raise
            transient = sim.transient(8*sim.T,gv0={"g":1})
            measured = [e["t"] for e in transient.switching("H")]
            check("cold threshold times before extinction",measured,edges)
            return
    check("autonomous RLC period",res.span,2*half_time)
    t = res.wave("L.i")[0]-res.t0
    expected = []
    for time in t:
        if time < half_time:
            phi,add = affine_map(matrix,-source,time)
            expected.append(phi@(-lower)+add)
        else:
            phi,add = affine_map(matrix,source,time-half_time)
            expected.append(phi@lower+add)
    expected = np.array(expected)
    check("series resonant current",res.wave("L.i")[1],expected[:,0])
    check("resonant capacitor trajectory",res.wave("C.v")[1],expected[:,1])
    _,square = interval_moments(matrix,source,half_time,lower)
    check("RF winding RMS",res.rms("L.i"),math.sqrt(square[0,0]/half_time))


def unstartable_relay(half_time,check):
    sim,matrix,source,lower = resonant_relay(half_time)
    edges,maximum = first_unreachable_edge(matrix,source,-lower[0])
    transient = sim.transient(8*sim.T,gv0={"g":1},nsamp=113)
    measured = [event["t"] for event in transient.switching("H")]
    check("number of physical cold transitions",len(measured),len(edges),scale=1.)
    if edges:
        check("cold event times before extinction",measured,edges)
    else:
        check("largest possible cold-start current",transient.peak("L.i")["max"],maximum)
    check("threshold above remaining relaxation peak",int(-lower[0] > maximum),1)
    if not edges:
        try:
            solve(sim,gate=1)
        except P.PWLError as exc:
            check("unreachable section diagnosis",int("did not fire" in str(exc)),1)
            return
        check("unreachable section diagnosis",0,1)


def nonlinear_relaxation(low,high,check):
    knots = np.array([[0.,0.],[1.4,0.35],[2.0,0.47],[2.4,0.65],[3.2,0.73]])
    v,q = knots.T
    caps = np.diff(q)/np.diff(v)
    c = P.Circuit()
    c.I("J","0","x",1.)
    c.CQ("C","x","0",knots)
    c.R("R","r","0",1.)
    c.SW("Q","x","r",0.,np.inf,gate="g")
    sim = P.Simulator(c,1.,{"g":0},steps=43)
    sim.add_trigger("upper","C.v","g",1,direction=1,const=-high)
    sim.add_trigger("lower","C.v","g",0,direction=-1,const=-low)
    res = solve(sim)
    limits = [low,*v[(v>low)&(v<high)],high]
    durations = []
    for a,b in zip(limits,limits[1:]):
        seg = np.searchsorted(v,(a+b)/2)-1
        durations.append((caps[seg],caps[seg]*math.log((b-1)/(a-1)),caps[seg]*(b-a)))
    down = sum(row[1] for row in durations)
    up = sum(row[2] for row in durations)
    check("PWL-capacitance oscillator period",res.span,down+up)
    t,actual = res.samples("C.v")
    t=t-res.t0
    trace = np.empty_like(t)
    start = work = 0.
    for j in range(len(durations)-1,-1,-1):
        cap,h,_ = durations[j]
        delta = limits[j+1]-1
        mask = (t>=start)&(t<start+h)
        trace[mask] = 1+delta*np.exp(-(t[mask]-start)/cap)
        work += h-2*delta*cap*np.expm1(-h/cap)-delta**2*cap/2*np.expm1(-2*h/cap)
        start += h
    for j,(cap,_,h) in enumerate(durations):
        mask = (t>=start)&(t<start+h)
        trace[mask] = limits[j]+(t[mask]-start)/cap
        start += h
    check("piecewise exponential/linear section trace",actual,trace)
    check("periodic resistor energy",res.energy("R"),work)
    check("maximum storage charge",res.value("C.q"),np.interp(high,v,q))


def cases():
    yield Case("current-shunt-relaxation", "CΔv charge plus RC log-discharge from a cold capacitor", current_shunt, 1e-9)
    for delay in (0., 0.018):
        yield Case(f"rc-schmitt-delay-{delay:g}", "two Thevenin exponentials with threshold overshoot",
                   partial(rc_schmitt, delay), 1e-9)
    for tag, r, reduce in (("passive-ideal", np.inf, True), ("unreduced", np.inf, False),
                           ("finite-reverse", 240., True)):
        yield Case("hysteretic-buck-"+tag, "T=LΔI[(Vin−Vo)⁻¹+(Vo+Vf)⁻¹], triangular RMS",
                   partial(hysteretic_buck, r, reduce), 1e-9)
    for tag, sym, r in (("symmetric", True, 0.), ("asymmetric", False, 0.), ("slow-filter", False, 15.)):
        yield Case("self-oscillating-halfbridge-"+tag, "RL log-threshold times and passive-filter fixed point",
                   partial(halfbridge, sym, r), 1e-9)
    for cap in (0.07, 0.8):
        yield Case(f"hysteretic-buck-filter-{cap:g}", "two analytic arcs close at both thresholds and capacitor voltage",
                   partial(filtered_buck, cap), 1e-9)
    for half_time in (0.18,0.29,0.32):
        yield Case(f"resonant-halfbridge-{half_time:g}", "(I+Φ)x₀=−d at the current threshold, autonomous T=2h",
                   partial(resonant_halfbridge,half_time,False),1e-9)
        if half_time > 0.2:
            yield Case(f"resonant-halfbridge-first-section-{half_time:g}", "Newton from the first physical threshold return",
                       partial(resonant_halfbridge,half_time,False,first_section=True),1e-9)
            yield Case(f"resonant-relay-extinction-{half_time:g}", "successive damped current extrema bound the cold crossings",
                       partial(unstartable_relay,half_time),1e-9)
    yield Case("resonant-halfbridge-energized","energized orbit of a relay whose cold current misses its threshold",
               partial(resonant_halfbridge,0.42,True),1e-9)
    yield Case("resonant-halfbridge-no-start","cold RLC step reaches 1.39735 A below the 1.90509 A threshold",
               partial(unstartable_relay,0.42),1e-9)
    for tag,low,high in (("interior",1.25,2.7),("at-knees",1.4,2.4)):
        yield Case("nonlinear-rc-relay-"+tag,"charging Δq/I and segmentwise RC log discharge across comparator knees",
                   partial(nonlinear_relaxation,low,high),1e-9)
