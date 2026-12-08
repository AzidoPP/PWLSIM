"""Resonant state planes, bridge commutation and transferred power."""
if __name__ == "__main__":
    from .run_all import main
    raise SystemExit(main("resonant"))

import cmath
import math
from functools import partial

import numpy as np
import pwlsim as P

from pwlx.analytic.checks import Case
from pwlx.analytic import class_e
from pwlx.analytic.llc_orbits import three_mode_orbit, two_mode_orbit
from pwlx.analytic import resonant_filter
from pwlx.analytic.reference import (affine_map, bisect_zero, decimal_map, fixed_point, interval_coefficients,
                                     interval_moments, polynomial_range)


def bridge_leg(c, bus, node):
    c.SW(node+"H", bus, node, 0., np.inf, gate=node+"H")
    c.SW(node+"L", node, "0", 0., np.inf, gate=node+"L")


def bipolar_drive(c, voltage, period):
    c.V("Vp", "p", "0", voltage)
    c.V("Vm", "0", "m", voltage)
    c.SW("H", "p", "in", 0., np.inf, gate="g1")
    c.SW("B", "m", "in", 0., np.inf, gate="g2")
    return P.pwm(period, 0.5)


def rectifier_rails(c, node, output):
    c.V("Po", "op", "0", output)
    c.V("No", "0", "on", output)
    c.D("Dp", node, "op", 0., 0., np.inf)
    c.D("Dn", "on", node, 0., 0., np.inf)


def dab(phase, primary, referred, check):
    period, inductance, turns = 0.125, 0.18, 1.5
    secondary = referred / turns
    c = P.Circuit()
    c.V("E1", "v1", "0", primary)
    c.V("E2", "v2", "0", secondary)
    gates = {}
    for node, bus, offset in (("a", "v1", 0.), ("b", "v1", 0.5),
                              ("c", "v2", phase), ("d", "v2", phase+0.5)):
        bridge_leg(c, bus, node)
        gates.update(P.pwm(period, 0.5, phase=offset*period, hi=node+"H", lo=node+"L"))
    c.L("L", "a", "x", inductance)
    c.XF("X", [("x", "b", turns), ("c", "d", 1)])
    times = np.array(sorted({0., 0.5, phase % 1, (phase + 0.5) % 1, 1.})) * period
    mid = (times[1:] + times[:-1]) / (2*period)
    v1 = np.where(mid < 0.5, primary, -primary)
    v2 = np.where((mid - phase) % 1 < 0.5, referred, -referred)
    increments = (v1-v2) * np.diff(times) / inductance
    i0 = -increments[mid < 0.5].sum() / 2
    vertices = i0 + np.r_[0., np.cumsum(increments)]
    mean_square = np.sum(np.diff(times) * (vertices[:-1]**2 + vertices[:-1]*vertices[1:]
                                          + vertices[1:]**2)) / (3*period)
    sim = P.Simulator(c, period, gates, steps=32)
    res = sim.transient(period, x0={"L": i0}, nsamp=67)
    t, i = res.wave("L.i")
    current_scale = max(primary, referred) * period / inductance
    check("leakage current", i, np.interp(t, times, vertices), scale=current_scale)
    phi = 2 * math.pi * phase
    power_scale = primary * referred * period / inductance
    watts = power_scale * phi * (math.pi-abs(phi)) / (2*math.pi**2)
    check("secondary power", res.power("E2"), watts, scale=abs(watts) if watts else power_scale)
    check("primary power", -res.power("E1"), watts, scale=abs(watts) if watts else power_scale)
    for node in ("a", "b", "c", "d"):
        nominal = math.sqrt(mean_square/2) * (turns if node in ("c", "d") else 1)
        for side in ("H", "L"):
            check(f"RMS {node}{side}", res.rms(node+side+".i"), nominal, scale=current_scale)
    for name, edge in (("primary", 0.), ("secondary", phase % 1 * period)):
        index = np.argmin(abs(t - edge))
        check(name + " commutation instant", t[index], edge, scale=period)
        check(name + " ZVS boundary current", i[index], np.interp(edge, times, vertices), scale=current_scale)


def zvs(current, rail, bias, check):
    cap, inductance = 0.08, 0.32
    impedance = math.sqrt(inductance / cap)
    omega = 1 / math.sqrt(inductance*cap)
    radius = math.hypot(bias, impedance*current)
    angle = math.atan2(bias, impedance*current)
    reaches = rail < bias + radius
    if reaches:
        hit = (angle + math.asin((rail-bias)/radius)) / omega
        stop = hit + 0.15 / omega
    else:
        stop = (angle + 0.72*math.pi) / omega
    c = P.Circuit()
    c.V("E", "p", "0", rail)
    c.V("B", "b", "0", bias)
    c.L("L", "b", "x", inductance, i0=current)
    c.C("Cl", "x", "0", cap/2)
    c.C("Ch", "p", "x", cap/2, v0=rail)
    c.D("D", "x", "p", 0., 0., np.inf)
    c.D("Dl", "0", "x", 0., 0., np.inf)
    c.SW("H", "p", "x", 0.02, np.inf, gate="high")
    c.SW("low", "x", "0", 0.02, np.inf, gate="low")
    # The gate time is fixed independently of the diode locator.
    gate = ((angle + math.asin((rail-bias)/radius) + 0.08)/omega if reaches else stop*1.5)
    sim = P.Simulator(c, 2*stop, {"high": [(gate, 1.9*stop)], "low": 0}, steps=26)
    res = sim.transient(stop, nsamp=87)
    t, v = res.wave("Cl.v")
    free = bias*(1-np.cos(omega*t)) + impedance*current*np.sin(omega*t)
    check("resonant node voltage", v, np.where(t >= hit, rail, free) if reaches else free)
    events = [e for e in res.switching("D") if e["new"] == 1]
    check("rail contact count", len(events), int(reaches), scale=1)
    if reaches and events:
        check("first rail contact", events[0]["t"], hit)
        check("gate-edge blocking voltage", res.switching("H")[0]["v_before"], 0., scale=rail)
        i_hit = radius / impedance * math.cos(omega*hit-angle)
        check("dead-time current", res.value("L.i", "end"), i_hit + (bias-rail)*(stop-hit)/inductance)
    if not reaches:
        peak = res.peak("Cl.v")
        check("unclamped maximum", peak["max"], bias + radius)
        check("time of maximum", peak["t_max"], (angle + math.pi/2)/omega)


def dab_deadtime(tag, current, gate_time, check):
    # During a primary commutation the other active bridge holds the negative secondary rail.
    bus,reflected,turns,inductance,cd = 4.,-1.,2.,0.125,0.03125
    impedance = math.sqrt(inductance/cd)
    omega = 1/math.sqrt(inductance*cd)
    radius = math.hypot(-bus-reflected,-impedance*current)
    offset = math.atan2(bus+reflected,-impedance*current)
    crosses = radius > bus-reflected
    hit = (offset+math.asin((bus-reflected)/radius))/omega if crosses else np.inf
    c = P.Circuit()
    c.V("bus","p","0",bus)
    c.V("secondary","0","sec",-reflected/turns)
    for node,v0 in (("a",0.),("b",bus)):
        c.SW(node+"H","p",node,0.045,np.inf,gate=node+"H")
        c.SW(node+"L",node,"0",0.045,np.inf,gate=node+"L")
        c.D(node+"Dp",node,"p",0.,0.,np.inf)
        c.D(node+"Dn","0",node,0.,0.,np.inf)
        c.C(node+"Ch","p",node,cd,v0=bus-v0)
        c.C(node+"Cl",node,"0",cd,v0=v0)
    c.L("L","a","x",inductance,i0=current)
    c.XF("X",[("x","b",turns),("sec","0",1.)])
    end = gate_time+0.0003
    gates = {name:0 for name in ("aH","aL","bH","bL")}
    if tag != "grazing":
        gates["aH"] = gates["bL"] = [(gate_time,1.5*end)]
    res = P.Simulator(c,2*end,gates,steps=43).transient(end,nsamp=157)
    t,va = res.wave("aCl.v")
    vb = res.wave("bCl.v")[1]
    before = t <= gate_time if tag != "grazing" else t <= end
    free = reflected+(-bus-reflected)*np.cos(omega*t)-impedance*current*np.sin(omega*t)
    expected = np.where(t >= hit,bus,free)
    check("differential dead-time voltage",(va-vb)[before],expected[before])
    check("conserved rail common mode",(va+vb)[before],np.full(sum(before),bus))
    for diode in ("aDp","bDn"):
        events = [e["t"] for e in res.switching(diode) if e["new"] and e["t"] <= gate_time]
        check(diode+" pre-gate rail contacts",len(events),int(hit < gate_time),scale=1.)
        if events and hit < gate_time:
            check(diode+" first rail contact",events[0],hit)
    if tag != "grazing":
        vedge = (bus if hit <= gate_time else
                 reflected+(-bus-reflected)*math.cos(omega*gate_time)-impedance*current*math.sin(omega*gate_time))
        for switch in ("aH","bL"):
            event = [e for e in res.switching(switch) if e["new"]][0]
            check(switch+" gate-edge blocking voltage",event["v_before"],(bus-vedge)/2,scale=bus)


def psfb_simulator(shift):
    period, voltage, turns, inductance, load_i = 0.25, 8., 1.5, 0.035, 1.2
    c = P.Circuit()
    c.V("E", "p", "0", voltage)
    for node in ("a", "b"):
        bridge_leg(c, "p", node)
    c.L("L", "a", "x", inductance, i0=-turns*load_i)
    c.XF("X", [("x", "b", 1.), ("p1", "0", turns), ("0", "p2", turns)])
    c.D("A", "p1", "out", 0., 0., np.inf)
    c.D("B", "p2", "out", 0., 0., np.inf)
    c.I("load", "out", "0", load_i)
    gates = P.fullbridge(period, shift=shift*period, names=("aH", "aL", "bH", "bL"))
    return P.Simulator(c, period, gates, steps=36),period,voltage,turns,inductance,load_i


def overlap_key(sim,commutation):
    """Return an opaque public continuation key from a naturally overlapping diode pair."""
    orbit = sim.steady_state(tol=1e-11,origin=0,nsamp=31,max_iter=35,max_transient=60)
    middle = sim.transient(commutation/2,x0=orbit.x0,key0=orbit.key_start,gv0=orbit.gv0,nsamp=17)
    return middle.final_key


def psfb(shift, solve_periodic, check, *, carry_key=False):
    sim,period,voltage,turns,inductance,load_i = psfb_simulator(shift)
    commutation = 2 * inductance * turns * load_i / voltage
    if solve_periodic:
        res = sim.steady_state(tol=1e-11, origin=0, nsamp=111, max_iter=35, max_transient=60)
    else:
        key = overlap_key(sim,commutation) if carry_key else None
        res = sim.transient(period, key0=key, nsamp=111)
    check("effective active duty", res.avg("load.v")/(turns*voltage), 1-2*shift-2*commutation/period)
    t, winding = res.wave("L.i")
    phase = t % (period/2)
    half = np.where((t/period) % 1 < 0.5, 1., -1.)
    reference = half * np.minimum(turns*load_i, -turns*load_i + voltage/inductance*phase)
    check("leakage commutation ramps", winding, reference)
    for name in ("A", "B"):
        check("RMS diode " + name, res.rms(name+".i"), load_i * math.sqrt(0.5-commutation/(3*period)))


def incomplete_psfb(fraction,check):
    sim,period,voltage,turns,inductance,load_i = psfb_simulator(0.125)
    commutation = 2*inductance*turns*load_i/voltage
    key = overlap_key(sim,commutation)
    active = fraction*commutation
    shift = period/2-active
    gates = P.fullbridge(period,shift=shift,names=("aH","aL","bH","bL"))
    sim.set_timing(period,gates)
    swing = voltage*active/inductance
    res = sim.transient(period,x0={"L":-swing/2},key0=key,nsamp=97)
    t,actual = res.wave("L.i")
    second = t>=period/2
    local = t-second*period/2
    ref = np.where(second,-1.,1.)*(-swing/2+voltage/inductance*np.minimum(local,active))
    check("unsaturated commutation current",actual,ref)
    check("overlap maintains zero secondary voltage",res.rms("load.v"),0.,scale=turns*voltage)
    check("rectifier branch A",res.wave("A.i")[1],(load_i+ref/turns)/2)
    check("rectifier branch B",res.wave("B.i")[1],(load_i-ref/turns)/2)


def series_tank(regime, h, load_factor, check):
    voltage, inductance, capacitance = 2., 0.32, 0.08
    omega = 1/math.sqrt(inductance*capacitance)
    z = math.sqrt(inductance/capacitance)
    period = 2*h/omega
    load = load_factor * period / (4*capacitance)
    if regime == "idle":
        output, extreme, crossing = voltage, voltage/load_factor, math.pi
        v0, w0 = -extreme, 0.
    else:
        # Solve charge balance and the half-plane rotation for the output ratio.
        cs, sn = math.cos(h/2)**2, math.sin(h/2)**2
        leading = regime == "below"
        linear = (-1 if leading else 1) * cs / load_factor
        ratio = sn / (linear + math.sqrt(linear**2 + (cs/load_factor**2 + sn)*sn))
        output = ratio*voltage
        extreme = (1 if leading else -1)*output/load_factor
        first = voltage + (-output if leading else output)
        last = 2*voltage-first
        direction = -2*voltage / ((extreme-first) + (extreme-last)*cmath.exp(-1j*h))
        crossing = cmath.phase(direction) % (2*math.pi)
        initial = first + (extreme-first)*cmath.exp(1j*crossing)
        v0, w0 = initial.real, initial.imag
        if not (0 < crossing < h and crossing < math.pi and h-crossing < math.pi):
            raise ValueError("specified load is outside the two-conduction-mode region")
    c = P.Circuit()
    gates = bipolar_drive(c, voltage, period)
    c.L("L", "in", "k", inductance, i0=w0/z)
    c.C("C", "k", "out", capacitance, v0=v0)
    rectifier_rails(c, "out", output)
    sim = P.Simulator(c, period, gates, steps=52, reduce=(regime == "idle"))
    res = sim.transient(period, nsamp=127)
    t, measured = res.wave("L.i")
    sign = np.where(t < period/2, 1., -1.)
    angle = omega*(t - np.where(t < period/2, 0., period/2))
    if regime == "idle":
        volt = np.where(angle < math.pi, -extreme*np.cos(angle), extreme)
        amp = np.where(angle < math.pi, extreme*np.sin(angle), 0.)
    else:
        early = angle < crossing
        a = np.where(early, first, last)
        amp = (a-extreme)*np.sin(angle-crossing)
        volt = a + (extreme-a)*np.cos(angle-crossing)
    check("resonant current", measured, sign*amp/z)
    check("resonant capacitor voltage", res.wave("C.v")[1], sign*volt)
    delivered = res.avg("Dp.i") + res.avg("Dn.i")
    check("DC load balance", delivered, output/load)
    for name in ("Dp", "Dn"):
        times = [event["t"] for event in res.switching(name)]
        boundary = crossing/omega + (period/2 if regime == "idle" and name == "Dn" else 0.)
        check(name+" mode boundary", min(abs(time-boundary) for time in times),
              0., scale=period)


def parallel_tank(h, ratio, check):
    voltage, inductance, capacitance = 2., 0.32, 0.08
    omega, z = 1/math.sqrt(inductance*capacitance), math.sqrt(inductance/capacitance)
    period, output = 2*h/omega, ratio*voltage
    free = math.acos((voltage-output)/(voltage+output))
    w_peak = 2*math.sqrt(voltage*output)
    release = (w_peak + (voltage-output)*(h-free)) / (2*voltage)
    hold = h - free - release
    start_current = -(voltage+output)*release / z
    c = P.Circuit()
    gates = bipolar_drive(c, voltage, period)
    c.L("L", "in", "out", inductance, i0=start_current)
    c.C("C", "out", "0", capacitance, v0=-output)
    rectifier_rails(c, "out", output)
    res = P.Simulator(c, period, gates, steps=56).transient(period, nsamp=131)
    t, v = res.wave("C.v")
    sign = np.where(t < period/2, 1., -1.)
    angle = omega*(t - np.where(t < period/2, 0., period/2))
    free_time = np.clip(angle-release, 0., free)
    check("parallel tank voltage", v, sign*(voltage-(voltage+output)*np.cos(free_time)))
    w = np.where(angle < release, (voltage+output)*(angle-release),
                 np.where(angle < release+free, (voltage+output)*np.sin(free_time),
                          w_peak+(voltage-output)*(angle-release-free)))
    check("series feed current", res.wave("L.i")[1], sign*w/z)
    charge_half = capacitance*((voltage+output)*release**2 + (w_peak-start_current*z)*hold)/2
    check("rectified DC current", res.avg("Dp.i")+res.avg("Dn.i"), 2*charge_half/period)
    check("reverse-clamp release", res.switching("Dn")[0]["t"], release/omega)
    check("forward-clamp contact", res.switching("Dp")[0]["t"], (release+free)/omega)


def llc(load_i, turns, check):
    voltage, lr, cr, lm = 2., 0.32, 0.08, 1.4
    omega, z = 1/math.sqrt(lr*cr), math.sqrt(lr/cr)
    period, output = 2*math.pi/omega, turns*voltage
    imag = voltage*period/(4*lm)
    amplitude = math.pi*z*turns*load_i/2
    c = P.Circuit()
    gates = bipolar_drive(c, voltage, period)
    c.L("Lr", "in", "a", lr, i0=-imag)
    c.C("Cr", "a", "p1", cr, v0=-amplitude)
    c.L("Lm", "p1", "0", lm, i0=-imag)
    c.XF("X", [("p1", "0", 1.), ("sec", "0", turns)])
    rectifier_rails(c, "sec", output)
    res = P.Simulator(c, period, gates, steps=56).transient(period, nsamp=113)
    t, measured = res.wave("Lr.i")
    sign = np.where(t < period/2, 1., -1.)
    angle = omega*(t - np.where(t < period/2, 0., period/2))
    current = sign*(amplitude/z*np.sin(angle)-imag*np.cos(angle))
    magnetizing = sign*imag*(2*angle/math.pi-1)
    check("tank current", measured, current)
    check("magnetizing ramp", res.wave("Lm.i")[1], magnetizing)
    check("series capacitor voltage", res.wave("Cr.v")[1],
          sign*(-amplitude*np.cos(angle)-z*imag*np.sin(angle)))
    check("secondary average load current", res.avg("Dp.i")+res.avg("Dn.i"), load_i)
    check("delivered power at unity referred gain", res.power("Po")+res.power("No"), output*load_i)


def llc_modes(order, angles, reduce, check, *, bracket=None):
    voltage, lr, cr, lm, turns = 2., 0.32, 0.08, 1.4, 1.25
    if bracket is None:
        initial, clamp, durations, advance = two_mode_orbit(order, angles, voltage, lr, cr, lm)
    else:
        initial,clamp,durations,advance = three_mode_orbit(order,angles,bracket,voltage,lr,cr,lm)
    period = 2*sum(durations)
    c = P.Circuit()
    gates = bipolar_drive(c, voltage, period)
    c.L("Lr", "in", "a", lr, i0=initial[1])
    c.C("Cr", "a", "p1", cr, v0=initial[0])
    c.L("Lm", "p1", "0", lm, i0=initial[2])
    c.XF("X", [("p1", "0", 1.), ("sec", "0", turns)])
    rectifier_rails(c, "sec", turns*clamp)
    res = P.Simulator(c, period, gates, steps=56, reduce=reduce).transient(period, nsamp=137)
    t = res.wave("Cr.v")[0]
    second = t >= period/2
    local = t - np.where(second, period/2, 0.)
    wave = np.empty((3, len(t)))
    x, start, charge = initial, 0., 0.
    for j, (mode, dt) in enumerate(zip(order, durations)):
        mask = (local>=start) & ((local<start+dt) if j < len(durations)-1 else True)
        wave[:, mask] = advance(mode, x, clamp, local[mask]-start)
        end = advance(mode, x, clamp, dt)
        if mode != "O":
            sign = 1 if mode == "P" else -1
            charge += sign*(cr*(end[0]-x[0])-dt*(x[2]+end[2])/2)/turns
        x, start = end, start+dt
    wave[:, second] *= -1
    for row, name in zip(wave, ("Cr.v", "Lr.i", "Lm.i")):
        check(order+" "+name, res.wave(name)[1], row)
    check("charge at predicted gain", res.avg("Dp.i")+res.avg("Dn.i"), 2*charge/period)
    check("rectified power", res.power("Po")+res.power("No"), 2*charge/period*turns*clamp)
    for j,edge in enumerate(np.cumsum(durations)[:-1]):
        for mode,new in ((order[j],0),(order[j+1],1)):
            if mode=="O":
                continue
            diode = "Dp" if mode=="P" else "Dn"
            events = [e["t"] for e in res.switching(diode) if e["new"]==new]
            check(f"{diode} boundary {j}",min(abs(t-edge) for t in events),0.,scale=period)
    forward_time = sum(h for mode,h in zip(order,durations) if mode!="O")
    for name in ("Dp","Dn"):
        check("forward duration "+name,res.split(name)["on"]["t"],forward_time)


def finite_output_tank(family, order, half_angle, load, output_c, cold, check, *, at_series_resonance=False):
    supply, lr, cr = 2., 0.32, 0.08
    lm = 1.4 if family == "llc" else None
    period = 2*half_angle*math.sqrt(lr*cr)
    reference = resonant_filter.half_cycle(order,supply,lr,cr,lm,load,output_c,period)
    c = P.Circuit()
    gates = bipolar_drive(c,supply,period)
    c.L("Lr","in","x",lr)
    c.C("Cr","x","pri",cr)
    if lm is not None:
        c.L("Lm","pri","0",lm)
    c.XF("X",[("pri","0",1.),("s1","0",1.),("0","s2",1.)])
    c.D("Dp","s1","out",0.,0.,np.inf)
    c.D("Dn","s2","out",0.,0.,np.inf)
    c.C("Co","out","0",output_c)
    c.R("R","out","0",load)
    names = ("Cr.v","Lr.i","Lm.i","Co.v") if lm is not None else ("Cr.v","Lr.i","Co.v")
    seed = None if cold else {name:value*(1.03 if j%2 else 0.96)
                              for j,(name,value) in enumerate(zip(names,reference.starts[0]))}
    if at_series_resonance and not cold:
        magnetizing = supply*period/(4*lm)
        seed = {"Lr.i":-magnetizing,"Lm.i":-magnetizing,"Co.v":supply,
                "Cr.v":-math.pi*math.sqrt(lr/cr)*supply/(2*load)}
    sim = P.Simulator(c,period,gates,steps=47,reduce="O" in order)
    options = {"n_init":0} if at_series_resonance and not cold else {}
    settings = dict(origin=0,tol=1e-11,nsamp=109,max_iter=55,max_transient=90,**options)
    try:
        res = sim.steady_state(x0=seed,**settings)
    except P.SingularConfigError as exc:
        if (not cold or family != "llc" or order != "NP" or "cut-set" not in str(exc)
                or "diodes on: -" not in str(exc)):
            raise
        # The strict cold configuration can float between rectifiers. The independently
        # constructed two-conducting-mode orbit must still satisfy every trajectory check.
        res = sim.steady_state(x0=dict(zip(names,reference.starts[0])),**settings)
    t = res.samples("Co.v")[0]
    negative = t >= period/2
    local = t - negative*period/2
    wave = np.empty((len(t),len(names)))
    dc, energy, diode_sq = 0., 0., 0.
    extrema = []
    start = 0.
    for mode,stage,x,dt in zip(order,reference.matrices,reference.starts,reference.durations):
        for j in np.flatnonzero((local >= start) & (local < start+dt)):
            phi,add = affine_map(*stage,local[j]-start)
            wave[j] = phi@x+add
        first,second = interval_moments(*stage,dt,x)
        dc += first[-2]
        energy += second[-2,-2]/load
        if mode != "O":
            row = np.zeros(len(names)+1)
            row[1] = 1.
            if lm is not None:
                row[2] = -1.
            diode_sq += row@second@row
        coefficients = interval_coefficients(*stage,dt,x)
        extrema.extend(polynomial_range(coefficients[:,-2]))
        start += dt
    wave[negative,:-1] *= -1
    for j,name in enumerate(names):
        check("unclamped "+name, res.samples(name)[1], wave[:,j])
    check("unclamped DC gain", res.avg("Co.v")/supply, 2*dc/(period*supply))
    lo,hi = res.extrema("Co.v")
    check("unclamped ripple", hi-lo, max(extrema)-min(extrema))
    check("load heating", res.power("R"), 2*energy/period)
    for diode in ("Dp","Dn"):
        check("RMS "+diode, res.rms(diode+".i"), math.sqrt(diode_sq/period))
    if at_series_resonance:
        check("exact fundamental at series resonance",res.fourier("X.w0.v",1)[1],-2j*supply/math.pi)


def parallel_output_filter(output_c,cold,check):
    voltage,lr,cr,half_angle,ideal_output = 2.,0.32,0.08,3.6,3.
    omega = 1/math.sqrt(lr*cr)
    period = 2*half_angle/omega
    free = math.acos((voltage-ideal_output)/(voltage+ideal_output))
    peak_w = 2*math.sqrt(voltage*ideal_output)
    release = (peak_w+(voltage-ideal_output)*(half_angle-free))/(2*voltage)
    hold = half_angle-free-release
    charge = cr*((voltage+ideal_output)*release**2+(peak_w+(voltage+ideal_output)*release)*hold)/2
    load = ideal_output*period/(2*charge)
    ref = resonant_filter.parallel_half_cycle(voltage,lr,cr,load,output_c,period,[release/omega,free/omega])
    c = P.Circuit()
    gates = bipolar_drive(c,voltage,period)
    c.L("L","in","pri",lr)
    c.C("tank","pri","0",cr)
    c.XF("X",[("pri","0",1.),("s1","0",1.),("0","s2",1.)])
    c.D("Dp","s1","out",0.,0.,np.inf)
    c.D("Dn","s2","out",0.,0.,np.inf)
    c.C("Co","out","0",output_c)
    c.R("R","out","0",load)
    sim = P.Simulator(c,period,gates,steps=53)
    names = ("L.i","tank.v","Co.v")
    seed = None if cold else dict(zip(names,ref.starts[0]*[0.96,1.03,1.03]))
    res = sim.steady_state(x0=seed,origin=0,tol=1e-11,nsamp=127,max_iter=60,max_transient=80)
    t = res.samples("L.i")[0]
    negative = t>=period/2
    local = t-negative*period/2
    wave = np.empty((len(t),3))
    start = area = dissipated = diode_square = 0.
    limits = []
    for mode,stage,x,h in zip(ref.modes,ref.matrices,ref.starts,ref.durations):
        for k in np.flatnonzero((local>=start)&(local<start+h)):
            m,d = affine_map(*stage,local[k]-start)
            wave[k] = m@x+d
        first,second = interval_moments(*stage,h,x)
        area += first[2]
        dissipated += second[2,2]/load
        limits.extend(polynomial_range(interval_coefficients(*stage,h,x)[:,2]))
        if mode!="O":
            sign = -1 if mode=="N" else 1
            row = np.array([output_c*sign,0.,cr/load,0.])/(cr+output_c)
            diode_square += row@second@row
        start += h
    wave[negative,:2] *= -1
    for j,name in enumerate(names):
        check("parallel filter "+name,res.samples(name)[1],wave[:,j])
    check("self-consistent parallel gain",res.avg("Co.v")/voltage,2*area/(voltage*period))
    lo,hi = res.extrema("Co.v")
    check("parallel output ripple",hi-lo,max(limits)-min(limits))
    check("parallel load dissipation",res.power("R"),2*dissipated/period)
    for diode in ("Dp","Dn"):
        check("RMS "+diode,res.rms(diode+".i"),math.sqrt(diode_square/period))


def exact_series_resonance(amplitude,check):
    drive,lr,cr = 2.,0.32,0.08
    z,omega = math.sqrt(lr/cr),1/math.sqrt(lr*cr)
    period = 2*math.pi/omega
    c = P.Circuit()
    gates = bipolar_drive(c,drive,period)
    c.L("L","in","k",lr)
    c.C("C","k","out",cr,v0=-amplitude)
    rectifier_rails(c,"out",drive)
    res = P.Simulator(c,period,gates,steps=48).transient(period,nsamp=101)
    t,i = res.wave("L.i")
    check("sinusoidal resonance current",i,amplitude/z*np.sin(omega*t))
    check("sinusoidal capacitor voltage",res.wave("C.v")[1],-amplitude*np.cos(omega*t))
    dc = 2*amplitude/(math.pi*z)
    check("unity-gain transferred power",res.power("Po")+res.power("No"),drive*dc)
    for name in ("Dp","Dn"):
        check(name+" half-cycle duration",res.split(name)["on"]["t"],period/2)
        check(name+" half-sine RMS",res.rms(name+".i"),amplitude/(2*z))


def series_frequency_sweep(at_resonance,check):
    for ratio in (0.78,0.90,0.99,1.01,1.12,1.45):
        half_angle = math.pi/ratio
        load_factor = at_resonance*ratio
        mode = "above" if ratio>1 else ("idle" if load_factor>=0.5 else "below")
        def frequency_check(quantity,*args,**kwargs):
            check(f"f/fr={ratio:g} "+quantity,*args,**kwargs)
        series_tank(mode,half_angle,load_factor,frequency_check)


def class_e_optimum(quality, check):
    values = class_e.finite_q_design(quality)
    x, edge = class_e.ideal_orbit(values)
    res = class_e.circuit(values, 0., x).transient(2*math.pi, nsamp=127)
    t, v = res.wave("shunt.v")
    off = t < math.pi
    reference = np.empty((3, len(t)))
    reference[:, off] = class_e.ideal_interval(values, True, x, t[off])
    reference[:, ~off] = class_e.ideal_interval(values, False, edge[:2], t[~off]-math.pi)
    check("drain voltage trace", v, reference[2])
    check("RF current", res.wave("rf.i")[1], reference[0])
    check("series capacitor voltage", res.wave("series.v")[1], reference[1])
    turn_on = [event for event in res.switching("Q") if event["new"]][0]
    check("turn-on voltage", turn_on["v_before"], 0., scale=1.)
    check("turn-on dV/dt", turn_on["dvdt_before"], 0., scale=1/values[3])
    check("charge-closed current", res.value("rf.i", "end"), x[0])


def class_e_sokal(check):
    errors, predicted = [], []
    for quality in (12., 48., 192.):
        values = class_e.sokal_values(quality)
        switch_r = values[0] * 1e-4
        intervals = class_e.finite_switch_intervals(values, switch_r)
        x, _ = fixed_point(intervals, decimal_map)
        initial = x.copy()
        res = class_e.circuit(values, switch_r, [0., 0.]).steady_state(
            tol=1e-11, origin=0, nsamp=113, max_iter=35, max_transient=60)
        t, actual = res.wave("shunt.v")
        reference = np.zeros_like(t)
        edge = None
        for j, (matrix, drive, duration) in enumerate(intervals):
            mask = t <= math.pi if j == 0 else t > math.pi
            for k in np.flatnonzero(mask):
                phi, offset = decimal_map(matrix, drive, t[k]-j*math.pi)
                reference[k] = (phi @ x + offset)[2]
            phi, offset = decimal_map(matrix, drive, duration)
            x = phi @ x + offset
            if j == 0:
                edge = x.copy()
        check("finite-Q drain waveform", actual, reference)
        event = [e for e in res.switching("Q") if e["new"]][0]
        check("finite-Q turn-on voltage", event["v_before"], edge[2], scale=1.)
        check("finite-Q turn-on slope", event["dvdt_before"], (1-edge[0])/values[3], scale=1/values[3])
        theta = 2*math.atan(2/math.pi)
        limiting_peak = math.pi*(theta + math.pi/2*(math.cos(theta)-1)+math.sin(theta))
        def off_state(time):
            phi, offset = decimal_map(*intervals[0][:2], time)
            return phi @ initial + offset
        peak_time = bisect_zero(lambda time: 1-off_state(time)[0], 0.6, 1.7)
        errors.append(np.array([abs(event["v_before"]), abs(event["dvdt_before"])*values[3],
                                abs(res.peak("shunt.v")["max"]-limiting_peak)]))
        predicted.append(np.array([abs(edge[2]), abs(1-edge[0]), abs(off_state(peak_time)[2]-limiting_peak)]))
    for j in (1, 2):
        check("Q-sweep convergence ratios", errors[j]/errors[j-1], predicted[j]/predicted[j-1], scale=1.)
        check("Sokal voltage, slope and peak approach limit", (errors[j] < errors[j-1]).astype(int), np.ones(3))


def class_e_feed(quality,factor,feed_r,check):
    values,feed_l = class_e.finite_feed_design(quality,factor,feed_r)
    resistance,inductance,series,shunt = values
    initial,edge,stages = class_e.feed_orbit(values,feed_l,feed_r)
    c = P.Circuit()
    c.V("E","p","0",1.)
    c.L("feed","p","f",feed_l,i0=initial[2])
    c.R("copper","f","d",feed_r)
    c.SW("Q","d","0",0.,np.inf,gate="g")
    c.C("shunt","d","0",shunt)
    c.L("rf","d","r",inductance,i0=initial[0])
    c.R("load","r","o",resistance)
    c.C("series","o","0",series,v0=initial[1])
    span = 2*math.pi
    sim = P.Simulator(c,span,{"g":[(math.pi,span)]},steps=51)
    res = sim.transient(span,nsamp=117)
    names = ("rf.i","series.v","feed.i","shunt.v")
    t = res.samples("rf.i")[0]
    waveform = np.zeros((len(t),4))
    watts = joule = input_work = 0.
    for j,(stage,x) in enumerate(zip(stages,(np.r_[initial,0.],edge[:3]))):
        for k in np.flatnonzero((t>=j*math.pi) & (t<(j+1)*math.pi)):
            m,b = affine_map(*stage,t[k]-j*math.pi)
            waveform[k,:len(x)] = m@x+b
        first,second = interval_moments(*stage,math.pi,x)
        input_work += first[2]
        watts += resistance*second[0,0]/span
        joule += feed_r*second[2,2]
    for j,name in enumerate(names):
        check("finite-feed waveform "+name,res.samples(name)[1],waveform[:,j])
    check("DC input energy",-res.energy("E"),input_work)
    check("load power",res.power("load"),watts)
    check("feed copper energy",res.energy("copper"),joule,scale=joule or input_work)
    turn_on = [e for e in res.switching("Q") if e["new"]][0]
    check("soft turn-on voltage",turn_on["v_before"],0.,scale=1.)
    check("soft turn-on slope",turn_on["dvdt_before"],0.,scale=1/shunt)


def cases():
    for tag, phase, primary, referred in (("forward", 1/8, 8., 7.), ("reverse", -1/8, 8., 7.),
                                          ("zero", 0., 8., 7.), ("matched", 3/16, 8., 8.),
                                          ("primary-zvs-boundary", 1/16, 6., 8.),
                                          ("secondary-zvs-boundary", 1/16, 8., 6.)):
        yield Case("dab-"+tag, "P=nV₁V₂φ(π−abs(φ))/(2π²fL), leakage-current polygon",
                   partial(dab, phase, primary, referred), 1e-10)
    for tag, args in (("biased", (1.5, 3., 1.5)), ("unbiased", (2.5, 3., 0.)),
                      ("insufficient-energy", (0.7, 3., 0.))):
        yield Case("halfbridge-zvs-"+tag, "v=Vb(1−cos θ)+ZI₀ sin θ, first rail contact",
                   partial(zvs, *args), 1e-9)
    for tag,current,dt in (("soft",-3.,0.10),("time-limited",-3.,0.05),
                           ("energy-limited",-1.5,0.13),("grazing",-2.,0.16)):
        yield Case("dab-coss-"+tag,"vab=V₂′+(v₀−V₂′)cos θ−Zi₀ sin θ, physical rail-diode and gate voltages",
                   partial(dab_deadtime,tag,current,dt),1e-9)
    for shift in (0.125, 0.25):
        for periodic in (False, True):
            suffix = "-pss" if periodic else ""
            yield Case(f"psfb-duty-loss-{shift:g}{suffix}", "tcomm=2Lσ nIo/Vin, duty loss=2tcomm/T",
                       partial(psfb, shift, periodic), 1e-9)
    yield Case("psfb-overlap-start","physical −nIo start with a carried two-diode configuration",
               partial(psfb,0.125,False,carry_key=True),1e-9)
    for fraction in (0.6,1.):
        yield Case(f"psfb-commutation-threshold-{fraction:g}","two forward branches share Io while Δip≤2nIo, zero output",
                   partial(incomplete_psfb,fraction),1e-9)
    for tag, h, a in (("above", 2*math.pi/3, 1.2), ("below", 1.3*math.pi, 0.3),
                      ("idle", 1.35*math.pi, 1.4)):
        yield Case("series-resonant-"+tag, "two centered circular arcs or a half-sine with zero-current dwell",
                   partial(series_tank, tag, h, a), 1e-9)
    for h, gain in ((3.6, 1.5), (3.2, 1.2)):
        yield Case(f"parallel-resonant-gain-{gain:g}", "negative clamp, LC arc and positive clamp determine rectified charge",
                   partial(parallel_tank, h, gain), 1e-9)
    for tag, current, turns in (("light", 0.29, 1.), ("heavy", 1.1, 1.), ("nonunity-turns", 0.49, 1.6)):
        yield Case("llc-resonance-"+tag, "Vout=nVin, sinusoidal tank minus triangular magnetizing current",
                   partial(llc, current, turns), 1e-9)
    for tag, order, angles in (("above-np", "NP", (0.3, 2.1)), ("near-np", "NP", (0.15, 2.9)),
                               ("below-po", "PO", (3.08, 0.5)), ("long-idle-po", "PO", (3.08, 0.9))):
        yield Case("llc-"+tag, "two signed LC rotations, iᵣ=iₘ at release, x(T/2)=−x(0)",
                   partial(llc_modes, order, angles, True), 1e-9)
        if order == "NP":
            yield Case("llc-"+tag+"-unreduced", "signed clamp switches at iᵣ=iₘ with continuous tank states",
                       partial(llc_modes, order, angles, False), 1e-9)
    for family, order, h, load in (("src","NP",2*math.pi/3,2.52), ("src","PN",1.3*math.pi,1.23),
                                  ("src","PO",1.35*math.pi,5.94), ("llc","NP",2.4,3.),
                                  ("llc","PO",4.23,3.8)):
        for cold in (False,True):
            tag = "cold" if cold else "perturbed"
            yield Case(f"{family}-finite-output-{order.lower()}-{tag}", "resistive load, half-period closure and diode current zero",
                       partial(finite_output_tank, family, order, h, load, 1.1, cold), 1e-9)
    for order,outer,bracket in (("PON",(2.7,1.5),(0.3,0.7)),("OPO",(0.25,0.5),(3.,3.25)),
                                ("ONO",(1.9,1.5),(2.6,2.85)),("PNO",(3.,0.8),(3.2,3.5))):
        yield Case("llc-three-mode-"+order.lower(),"half-wave closure, iᵣ−iₘ=0 and open-port voltage reaching a rail",
                   partial(llc_modes,order,outer,True,bracket=bracket),1e-9)
    for co in (0.65,1.8):
        for cold in (False,True):
            tag = "cold" if cold else "perturbed"
            yield Case(f"parallel-output-filter-{co:g}-{tag}","two contact equations and half-wave closure, physical output C and R",
                       partial(parallel_output_filter,co,cold),1e-9)
    yield Case("class-e-sokal-limit", "50% Sokal values, finite-Q modal waveform and high-Q ZVS/ZVDS limit",
               class_e_sokal, 1e-9)
    for quality in (8., 30.):
        yield Case(f"class-e-exact-q{quality:g}", "exact finite-Q orbit with v = dv/dt = 0 at turn-on",
                   partial(class_e_optimum, quality), 1e-9)
    for tag,q,factor,r in (("lossless-feed",8.,6.,0.),("copper-loss",15.,12.,0.045)):
        yield Case("class-e-finite-choke-"+tag,"four-state off arc, three-state on arc, vdrain=0 and ifeed=iRF at turn-on",
                   partial(class_e_feed,q,factor,r),1e-9)
    for amplitude in (0.7,5.4):
        yield Case(f"series-at-resonance-{amplitude:g}","Vout=Vin, i=(A/Z)sin θ, rectified mean 2A/(πZ)",
                   partial(exact_series_resonance,amplitude),1e-9)
    for tag,loading in (("light",0.7),("heavy",0.32)):
        yield Case("series-frequency-sweep-"+tag,"fixed R through f/fr=0.78…1.45, clamped-charge state-plane gain",
                   partial(series_frequency_sweep,loading),1e-9)
    for load,co in ((2.,0.2),(2.,0.8),(2.,3.2),(2.,12.8),(4.,0.8)):
        yield Case(f"llc-fr-load-{load:g}-cap-{co:g}","fundamental port gain exactly one, DC and ripple from finite-Cₒ PO closure",
                   partial(finite_output_tank,"llc","PO",math.pi,load,co,False,at_series_resonance=True),1e-9)
