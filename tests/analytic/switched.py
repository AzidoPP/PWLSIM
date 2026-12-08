"""Periodic switched power stages and diode conduction. See THEORY.md."""
if __name__ == "__main__":
    from .run_all import main
    raise SystemExit(main("switched"))

import math
from dataclasses import replace
from functools import partial

import numpy as np
import pwlsim as P
from pwlx.analytic import forward as forward_stage, sine_doubler, transfer_stage

from pwlx.analytic.checks import Case
from pwlx.analytic.converters import OperatingPoint, ccm_intervals, ccm_simulator
from pwlx.analytic.discontinuous import discontinuous_orbit
from pwlx.analytic.filtered_dcm import filtered_orbit, release_orbit, transfer_orbit, transfer_stages, two_state_stages
from pwlx.analytic.reference import (affine_map, bisect_zero, fixed_point, interval_coefficients,
                                     interval_moments, modal_moments, polynomial_range, real_pole_moments)
from pwlx.analytic.rectification import (lossy_rectifier_wave, lossy_sine_angles, multiplier, packet_levels,
                                         rectifier_simulator, rectifier_wave, sine_angles)


def ccm(topology, p, reduce, check):
    intervals, outputs = ccm_intervals(topology, p)
    x, _ = fixed_point(intervals)
    sim = ccm_simulator(topology, p, reduce=reduce)
    res = sim.steady_state(tol=1e-12, origin=0, nsamp=71, max_iter=20, max_transient=60)
    for name, value in zip(("L.i", "C.v"), x):
        check("shooting start " + name, res.value(name), value)
    means = dict.fromkeys(outputs[0], 0.0)
    squares = dict.fromkeys(outputs[0], 0.0)
    extrema = {name: [] for name in ("L.i", "C.v", "load.v")}
    t, measured = res.samples("L.i")
    ref_wave = np.empty((len(t), 2))
    start = 0.0
    for (matrix, source, duration), rows in zip(intervals, outputs):
        def state(time):
            phi, offset = affine_map(matrix, source, time)
            return phi @ x + offset

        first, second = interval_moments(matrix, source, duration, x)
        for name, row in rows.items():
            means[name] += row @ first / p.period
            squares[name] += row @ second @ row / p.period
        mask = (start <= t) & (t < start + duration)
        ref_wave[mask] = [state(time - start) for time in t[mask]]
        end = state(duration)
        for name in extrema:
            row = rows[name]
            extrema[name].extend((row[:-1] @ x + row[-1], row[:-1] @ end + row[-1]))
            def derivative(time):
                return row[:-1] @ (matrix @ state(time) + source)
            if derivative(0.) * derivative(duration) < 0:
                root = bisect_zero(derivative, 0., duration)
                extrema[name].append(row[:-1] @ state(root) + row[-1])
        start += duration
        x = end
    check("inductor waveform", measured, ref_wave[:, 0])
    check("capacitor waveform", res.samples("C.v")[1], ref_wave[:, 1])
    check("output voltage ratio", res.avg("load.v") / p.voltage, means["load.v"] / p.voltage)
    for name, square in squares.items():
        if name.endswith(".i"):
            check("RMS " + name, res.rms(name), math.sqrt(square))
    for name, values in extrema.items():
        actual = res.peak(name)
        check("peak-to-peak " + name, actual["max"] - actual["min"], max(values) - min(values))
    efficiency = p.load * squares["load.i"] / (-p.voltage * means["E.i"])
    check("efficiency", res.power("load") / -res.power("E"), efficiency)
    peak_current = max(extrema["L.i"])
    power_scale = -p.voltage * means["E.i"]
    for element, watts in (("Q", p.switch_r * squares["Q.i"]),
                           ("D", p.diode_r * squares["D.i"] + p.drop * means["D.i"]),
                           ("Cu", p.winding_r * squares["Cu.i"]),
                           ("esr", p.esr * squares["esr.i"])):
        check("loss " + element, res.power(element), watts, scale=watts if watts else power_scale)
    check("CCM positive valley", int(min(extrema["L.i"]) > 0), 1)
    check("mean capacitor current", res.avg("C.i"), 0, scale=peak_current)


def clamped_stage(topology, voltage, output, resistance, inductance, reverse_r, *,
                  copper=0., switch_r=0., diode_r=0., drop=0., turns=1.):
    c = P.Circuit()
    c.V("E", "p", "0", voltage)
    if topology == "buck":
        winding, switch, diode = ("s", "o"), ("p", "s"), ("0", "s")
    elif topology == "boost":
        winding, switch, diode = ("p", "s"), ("s", "0"), ("s", "o")
    elif topology == "inverting":
        winding, switch, diode = ("s", "0"), ("p", "s"), ("o", "s")
    elif topology == "flyback":
        c.XF("X", [("p", "s", 1.), ("0", "a", turns)])
        winding, switch, diode = ("p", "s"), ("s", "0"), ("a", "o")
    else:
        raise ValueError(topology)
    out = ("0", "o") if topology == "inverting" else ("o", "0")
    c.V("clamp", *out, output)
    c.R("load", *out, resistance)
    c.L("L", winding[0], "cu" if copper else winding[1], inductance)
    if copper:
        c.R("Cu", "cu", winding[1], copper)
    c.SW("Q", *switch, switch_r, np.inf, gate="g")
    c.D("D", *diode, drop, diode_r, reverse_r)
    return c


def clamped_ccm(topology, lossy, check):
    p = OperatingPoint()
    if lossy:
        p = replace(p, winding_r=0.08, switch_r=0.03, diode_r=0.05, drop=0.24)
    turns = p.turns if topology == "flyback" else 1.
    on_out = float(topology == "buck")
    off_out = 1/turns
    feed_off = float(topology == "boost")
    times = (p.period*p.duty, p.period*(1-p.duty))
    ron, roff = p.winding_r+p.switch_r, p.winding_r+p.diode_r*off_out**2

    def model(output):
        stages = []
        for r, emf, duration in zip((ron,roff), (p.voltage-on_out*output,
                                    feed_off*p.voltage-off_out*(output+p.drop)), times):
            stages.append((np.array([[-r/p.inductance]]), np.array([emf/p.inductance]), duration))
        if lossy:
            x, _ = fixed_point(stages)
        else:
            avg = output/p.load/(p.duty*on_out+(1-p.duty)*off_out)
            x = np.array([avg-stages[0][1][0]*times[0]/2])
        first, second, endpoints = [], [], [x[0]]
        for matrix, drive, duration in stages:
            m, sq = interval_moments(matrix, drive, duration, x)
            first.append(m[0]/p.period)
            second.append(sq[0,0]/p.period)
            phi, offset = affine_map(matrix, drive, duration)
            x = phi@x+offset
            endpoints.append(x[0])
        return on_out*first[0]+off_out*first[1], first, second, endpoints

    if lossy:
        intercept = model(0.)[0]
        slope = (model(p.voltage)[0]-intercept)/p.voltage
        output = intercept/(1/p.load-slope)
    else:
        output = p.voltage*(p.duty+feed_off*(1-p.duty))/(p.duty*on_out+(1-p.duty)*off_out)
    delivered, avg, square, endpoints = model(output)
    c = clamped_stage(topology, p.voltage, output, p.load, p.inductance, np.inf, copper=p.winding_r,
                      switch_r=p.switch_r, diode_r=p.diode_r, drop=p.drop, turns=turns)
    sim = P.Simulator(c, p.period, {"g": [(0., times[0])]}, steps=29, reduce=False)
    if lossy:
        res = sim.steady_state(origin=0, tol=1e-12, nsamp=67, max_iter=30, max_transient=60)
    else:
        res = sim.transient(p.period, x0={"L": endpoints[0]}, nsamp=67)
    check("load-consistent DC ratio", res.avg("clamp.i"), 0., scale=output/p.load)
    check("periodic valley", res.value("L.i"), endpoints[0])
    peak = res.peak("L.i")
    check("winding ripple", peak["max"]-peak["min"], endpoints[1]-endpoints[0])
    clamp_square = on_out**2*square[0]+off_out**2*square[1]-2*output/p.load*delivered+(output/p.load)**2
    rms2 = {"Q.i": square[0], "D.i": off_out**2*square[1], "L.i": sum(square),
            "E.i": square[0]+feed_off*square[1], "load.i": (output/p.load)**2, "clamp.i": clamp_square}
    if lossy:
        rms2["Cu.i"] = sum(square)
    if topology == "flyback":
        rms2.update({"X.w0.i": square[1], "X.w1.i": off_out**2*square[1]})
    for name, value in rms2.items():
        check("RMS "+name, res.rms(name), math.sqrt(value))
    pin = p.voltage*(avg[0]+feed_off*avg[1])
    check("conversion efficiency", res.power("load")/-res.power("E"), output**2/(p.load*pin))
    if lossy:
        check("diode loss", res.power("D"), p.drop*off_out*avg[1]+p.diode_r*off_out**2*square[1])


def dcm(topology, fraction, reduce, check):
    voltage, period, resistance, duty = 9., 0.125, 3.2, 0.4
    kcrit = {"buck": 1 - duty, "boost": duty * (1 - duty)**2, "inverting": (1 - duty)**2}[topology]
    k = fraction * kcrit
    inductance = k * resistance * period / 2
    if topology == "buck":
        ratio = 2 / (1 + math.sqrt(1 + 4 * k / duty**2))
        discharge = duty * (1 - ratio) / ratio
    elif topology == "boost":
        ratio = (1 + math.sqrt(1 + 4 * duty**2 / k)) / 2
        discharge = duty / (ratio - 1)
    else:
        ratio = duty / math.sqrt(k)
        discharge = duty / ratio
    c = clamped_stage(topology, voltage, ratio * voltage, resistance, inductance, np.inf)
    sim = P.Simulator(c, period, {"g": [(0, duty * period)]}, steps=30, reduce=reduce)
    peak = voltage * (1 - ratio if topology == "buck" else 1) * duty * period / inductance
    try:
        res = sim.transient(period, nsamp=61)
    except P.SingularConfigError as exc:
        if reduce or fraction >= 1 or "cut-set" not in str(exc) or "diodes on: -" not in str(exc):
            raise
        # A positive-duration all-open idle interval has a floating switching node in strict mode.
        release = period*(duty+discharge)
        t = release-1e-6*period
        pre = sim.transient(t)
        check("strict pre-idle current",pre.value("L.i","end"),peak*(release-t)/(period*discharge),scale=peak)
        check("strict pre-idle peak",pre.peak("L.i")["max"],peak)
        return
    check("mean clamp current", res.avg("clamp.i"), 0, scale=ratio * voltage / resistance)
    check("diode duration / T", res.split("D")["on"]["t"] / period, discharge)
    check("peak current", res.peak("L.i")["max"], peak)
    check("closing current", res.value("L.i", "end"), 0, scale=peak)
    check("RMS inductor", res.rms("L.i"), peak * math.sqrt((duty + discharge) / 3))
    check("RMS switch", res.rms("Q.i"), peak * math.sqrt(duty / 3))
    check("RMS diode", res.rms("D.i"), peak * math.sqrt(discharge / 3))
    t, trace = res.wave("L.i")
    phase = t / period
    triangle = np.maximum(0., np.minimum(phase / duty, (duty + discharge - phase) / discharge))
    check("triangular current", trace, peak * triangle)


def finite_reverse_dcm(topology, fraction, check):
    voltage, period, resistance, duty, reverse_r = 9., 0.125, 3.2, 0.4, 320.
    model = discontinuous_orbit(topology, fraction, voltage, period, resistance, duty, reverse_r)
    c = clamped_stage(topology, voltage, model.output, resistance, model.inductance, reverse_r)
    sim = P.Simulator(c, period, {"g": [(0, model.on)]}, steps=32)
    res = sim.transient(period, x0={"L": model.valley}, nsamp=79)
    check("periodic current", res.value("L.i", "end"), model.valley, scale=model.peak)
    check("balanced clamp current", res.avg("clamp.i"), 0, scale=model.output/resistance)
    check("forward time", res.split("D")["on"]["t"], model.conducting)
    check("peak winding current", res.peak("L.i")["max"], model.peak)
    t, actual = res.wave("L.i")
    check("two ramps and idle exponential", actual, model.current(t))
    q_on, _, on_square, off_square = model.moments()
    leak = model.leakage
    check("RMS winding", res.rms("L.i"), math.sqrt((on_square+off_square)/period))
    check("RMS diode", res.rms("D.i"), math.sqrt((leak**2*model.on+off_square)/period))
    check("RMS switch", res.rms("Q.i"),
          math.sqrt((on_square+leak*(2*q_on+leak*model.on))/period))


def dcm_transfer_stage(topology, fraction, reverse_r, check):
    voltage, period, load, duty = 9., 0.125, 3.2, 0.4
    model = discontinuous_orbit("inverting", fraction, voltage, period, load, duty, reverse_r)
    q_on, q_off, sq_on, sq_off = model.moments()
    l1, l2 = model.inductance/0.65, model.inductance/0.35
    jdc = duty*model.leakage + (0.35*q_on-0.65*q_off)/period
    cuk = topology == "cuk"
    c = P.Circuit()
    c.V("E", "p", "0", voltage)
    c.L("A", "p", "a", l1, i0=jdc+0.65*model.valley)
    c.SW("Q", "a", "0", 0., np.inf, gate="g")
    c.V("transfer", "a", "b", voltage+model.output if cuk else voltage)
    c.L("B", "out" if cuk else "0", "b", l2, i0=-jdc+0.35*model.valley)
    c.D("D", "b", "0" if cuk else "out", 0., 0., reverse_r)
    out = ("0", "out") if cuk else ("out", "0")
    c.V("reservoir", *out, model.output)
    c.R("load", *out, load)
    sim = P.Simulator(c, period, {"g": [(0,model.on)]}, steps=35)
    res = sim.transient(period, nsamp=71)
    t, a = res.wave("A.i")
    summed = model.current(t)
    check("input current incl. circulating bias", a, jdc+0.65*summed)
    check("second current incl. circulating bias", res.wave("B.i")[1], -jdc+0.35*summed)
    check("transfer-capacitor charge balance", res.avg("transfer.i"), 0., scale=model.peak)
    check("output charge balance at predicted ratio", res.avg("reservoir.i"), 0., scale=model.output/load)
    check("diode time", res.split("D")["on"]["t"], model.conducting)
    check("rectifier RMS", res.rms("D.i"), math.sqrt((sq_off+model.on*model.leakage**2)/period))
    ref_q2 = sq_on + 2*model.leakage*q_on + model.leakage**2*model.on
    check("switch RMS", res.rms("Q.i"), math.sqrt(ref_q2/period))


def dcm_flyback(fraction, reverse_r, check):
    voltage, period, primary_load, duty, turns = 9., 0.125, 3.2, 0.4, 1.75
    mdl = discontinuous_orbit("inverting", fraction, voltage, period, primary_load, duty, reverse_r)
    sec_output, sec_load = mdl.output*turns, primary_load*turns**2
    c = clamped_stage("flyback", voltage, sec_output, sec_load, mdl.inductance, reverse_r*turns**2, turns=turns)
    sim = P.Simulator(c, period, {"g": [(0,mdl.on)]}, steps=32)
    res = sim.transient(period, x0={"L": mdl.valley}, nsamp=79)
    t, current = res.wave("L.i")
    check("primary magnetizing current", current, mdl.current(t))
    check("secondary load balance", res.avg("clamp.i"), 0., scale=sec_output/sec_load)
    check("secondary release", res.split("D")["on"]["t"], mdl.conducting)
    _, _, _, square = mdl.moments()
    check("secondary rectifier RMS", res.rms("D.i"), math.sqrt((square+mdl.on*mdl.leakage**2)/period)/turns)


def filtered_dcm(topology, blocking, check, *, initial="cold"):
    drive, load, cap, period, duty = 6., 3.1, 0.11, 0.16, 0.36
    turns = 1.4 if topology == "flyback" else 1.
    reverse_r = 150. if blocking == "finite" else np.inf
    family = "inverting" if topology == "flyback" else topology
    le = discontinuous_orbit(family, 0.45, drive, period, load, duty, reverse_r).inductance
    model = filtered_orbit(family, drive, load, le, cap, period, duty, reverse_r)
    p = OperatingPoint(voltage=drive, inductance=le, capacitance=cap/turns**2, load=load*turns**2,
                       period=period, duty=duty, turns=turns)
    sim = ccm_simulator(topology, p, reverse_r=reverse_r*turns**2,
                        zero_current_switch=(blocking == "zero-current-switch"))
    if initial == "perturbed":
        root = model.starts[0]
        options = dict(x0={"L": 1.03*root[0], "C": 0.96*turns*root[1]}, n_init=0)
    elif initial == "default-limits":
        options = {}
    else:
        options = dict(max_iter=40, max_transient=80)
    res = sim.steady_state(origin=0, tol=1e-11, nsamp=101, **options)
    t, measured = res.samples("L.i")
    wave = np.zeros((len(t),2))
    rms2, output_integral = {}, 0.
    limits = []
    start = 0.
    for j, ((a,b), h, x) in enumerate(zip(model.stages, model.durations, model.starts)):
        def state(local):
            phi, add = affine_map(a,b,local)
            return phi@x+add
        indices = np.flatnonzero((t >= start) & (t < start+h))
        for k in indices:
            wave[k] = state(t[k]-start)
        if j == 2 and np.isfinite(reverse_r):
            first, square = real_pole_moments(a,b,h,x)
        else:
            first, square = interval_moments(a,b,h,x)
        i, v, one = np.eye(3)
        leak = {"buck": drive*one, "boost": v, "inverting": drive*one+v}[family]/reverse_r
        diode = -leak if j == 0 else i
        delivered = i if family == "buck" else diode
        source = i if family == "boost" else (i+leak if j == 0 else 0*i)
        rows = {"L.i": i, "D.i": diode/turns, "Q.i": (i+leak) if j == 0 else 0*i,
                "E.i": -source, "load.i": v/(load*turns), "C.i": (delivered-v/load)/turns}
        for name, row in rows.items():
            rms2[name] = rms2.get(name,0.)+row@square@row/period
        output_integral += first[1]
        end = state(h)
        limits.extend((x[1],end[1]))
        def slope(local):
            return (a@state(local)+b)[1]
        if slope(0.)*slope(h) < 0:
            limits.append(state(bisect_zero(slope,0.,h))[1])
        start += h
    check("finite-output current waveform", measured, wave[:,0])
    check("finite-output capacitor waveform", res.samples("C.v")[1], turns*wave[:,1])
    check("unclamped DC ratio", res.avg("C.v")/drive, turns*output_integral/(drive*period))
    lo, hi = res.extrema("C.v")
    check("finite-output ripple", hi-lo, turns*(max(limits)-min(limits)))
    check("endogenous delivery duration", res.split("D")["on"]["t"], model.durations[1])
    for name, square in rms2.items():
        check("DCM RMS "+name, res.rms(name), math.sqrt(square))
    scaling = np.diag([1.,turns])
    x0 = scaling@model.starts[0]
    _, actual, _ = sim.period_map({"L": x0[0], "C": x0[1]})
    check("DCM monodromy incl. current zero", actual, scaling@model.jacobian@np.diag([1.,1/turns]))


def transfer_capacitor(topology, duty, check):
    voltage, period, l1, l2, cc, co, load = 6., 0.12, 0.55, 0.37, 0.27, 0.16, 2.6
    cuk = topology == "cuk"
    c = P.Circuit()
    c.V("E", "p", "0", voltage)
    c.L("L1", "p", "a", l1)
    c.SW("Q", "a", "0", 0., np.inf, gate="g")
    c.C("Ct", "a", "b", cc)
    c.L("L2", "out" if cuk else "0", "b", l2)
    c.D("D", "b", "0" if cuk else "out", 0., 0., np.inf)
    out = ("0", "out") if cuk else ("out", "0")
    c.C("Co", *out, co)
    c.R("load", *out, load)
    # x = [input current, second winding current, transfer voltage, output voltage].
    on = np.array([[0, 0, 0, 0], [0, 0, 1/l2, -1/l2 if cuk else 0],
                   [0, -1/cc, 0, 0], [0, 1/co if cuk else 0, 0, -1/(load*co)]])
    off = np.array([[0, 0, -1/l1, 0 if cuk else -1/l1], [0, 0, 0, -1/l2],
                    [1/cc, 0, 0, 0], [0 if cuk else 1/co, 1/co, 0, -1/(load*co)]])
    source = np.array([voltage / l1, 0., 0., 0.])
    intervals = [(on, source, duty * period), (off, source, (1-duty) * period)]
    x, _ = fixed_point(intervals)
    sim = P.Simulator(c, period, {"g": [(0, duty * period)]}, steps=24, reduce=False)
    res = sim.steady_state(origin=0, tol=1e-12, nsamp=59, max_iter=40, max_transient=80)
    names = ("L1.i", "L2.i", "Ct.v", "Co.v")
    t, _ = res.samples("L1.i")
    reference = np.zeros((len(t), 4))
    first = np.zeros(5)
    currents = {name: 0.0 for name in ("Q", "D", "Ct", "Co", "load", "E", "L1", "L2")}
    start = 0.
    for active, (matrix, drive, span) in zip((True, False), intervals):
        a, b = interval_moments(matrix, drive, span, x)
        first += a
        for j in np.flatnonzero((t >= start) & (t < start + span)):
            phi, offset = affine_map(matrix, drive, t[j] - start)
            reference[j] = phi @ x + offset
        i1, i2, _, u, _ = np.eye(5)
        rows = {"L1": i1, "L2": i2, "E": -i1, "Ct": -i2 if active else i1, "load": u/load,
                "Q": active*(i1+i2), "D": (not active)*(i1+i2),
                "Co": (i2 if cuk else (not active)*(i1+i2)) - u/load}
        for name, row in rows.items():
            currents[name] += row @ b @ row
        phi, offset = affine_map(matrix, drive, span)
        x = phi @ x + offset
        start += span
    for j, name in enumerate(names):
        check("waveform " + name, res.samples(name)[1], reference[:, j])
    for name, integral in currents.items():
        check("RMS " + name, res.rms(name + ".i"), math.sqrt(integral / period))
    check("DC ratio", res.avg("Co.v") / voltage, first[3] / (period * voltage))
    check("efficiency", res.power("load") / -res.power("E"), 1.)


def transfer_losses(cuk, esr, check):
    p = transfer_stage.TransferParts()
    if not esr:
        p = replace(p, output_esr=0., transfer_esr=0.)
    stages, observations = transfer_stage.intervals(cuk, p)
    x, _ = fixed_point(stages)
    res = transfer_stage.simulator(cuk, p).steady_state(tol=1e-12, origin=0, nsamp=83,
                                                        max_iter=40, max_transient=60)
    avgs, squares, extrema = {}, {}, {}
    for (matrix, source, duration), (currents, ripples) in zip(stages, observations):
        first, second = interval_moments(matrix, source, duration, x)
        polynomial = interval_coefficients(matrix, source, duration, x)
        for name, row in currents.items():
            avgs[name] = avgs.get(name, 0.)+row@first/p.period
            squares[name] = squares.get(name, 0.)+row@second@row/p.period
        for name, row in ripples.items():
            extrema.setdefault(name, []).extend(polynomial_range(polynomial@row))
        phi, offset = affine_map(matrix, source, duration)
        x = phi@x+offset
    for name, square in squares.items():
        check("RMS "+name, res.rms(name+".i"), math.sqrt(square))
    for name, values in extrema.items():
        low, high = res.extrema(name)
        check("physical ripple "+name, high-low, max(values)-min(values))
    pin = -p.supply*avgs["E"]
    check("DC conversion ratio", res.avg("load.v")/p.supply, p.load*avgs["load"]/p.supply)
    check("efficiency", res.power("load")/-res.power("E"), p.load*squares["load"]/pin)
    for name, r in (("Q",p.switch_r), ("D",p.diode_r), ("Rt",p.transfer_esr),
                    ("Ro",p.output_esr), ("Ra",p.r1), ("Rb",p.r2)):
        dissipation = r*squares[name] + (p.diode_drop*avgs[name] if name=="D" else 0.)
        check("loss "+name, res.power(name), dissipation, scale=dissipation or pin)


def four_state_dcm(cuk, reverse_r, check):
    duty, period, load = 0.38,0.14,3.
    le = discontinuous_orbit("inverting",0.45,6.,period,load,duty,reverse_r).inductance
    p = transfer_stage.TransferParts(duty=duty,period=period,load=load,l1=le/0.6,l2=le/0.4,
                                     r1=0.,r2=0.,transfer_esr=0.,output_esr=0.,switch_r=0.,diode_r=0.,diode_drop=0.)
    ref = transfer_orbit(cuk,p,reverse_r)
    sim = transfer_stage.simulator(cuk,p,reverse_r=reverse_r,zero_current_switch=np.isinf(reverse_r),reduce=True)
    names = ("A.i","B.i","Ct.v","Co.v")
    seed = dict(zip(names,ref.starts[0]*[0.97,1.02,0.96,1.04]))
    res = sim.steady_state(x0=seed,n_init=0,tol=1e-11,origin=0,nsamp=109,max_iter=60,max_transient=80)
    t = res.samples("Ct.v")[0]
    wave = np.zeros((len(t),4))
    total, square = 0.,{}
    i1,i2,vt,vo,_ = np.eye(5)
    start = 0.
    for j,(mode,h,x) in enumerate(zip(ref.stages,ref.durations,ref.starts)):
        for k in np.flatnonzero((t >= start) & (t < start+h)):
            transition,add = affine_map(*mode,t[k]-start)
            wave[k] = transition@x+add
        moment = modal_moments if j == 2 and np.isfinite(reverse_r) else interval_moments
        first,second = moment(*mode,h,x)
        total += first[3]
        diode = -(vt+(0 if cuk else vo))/reverse_r if j == 0 else i1+i2
        qs = i1+i2-diode if j == 0 else np.zeros(5)
        ct = diode-i2 if j == 0 else i1
        co = (i2 if cuk else diode)-vo/load
        rows = {"A":i1,"Ra":i1,"B":i2,"Rb":i2,"Ct":ct,"Rt":ct,"Co":co,"Ro":co,
                "Q":qs,"D":diode,"E":-i1,"load":vo/load}
        for name,row in rows.items():
            square[name] = square.get(name,0.) + row@second@row/period
        start += h
    for j,name in enumerate(names):
        check("four-state DCM "+name,res.samples(name)[1],wave[:,j])
    check("finite-capacitor DC ratio",res.avg("Co.v")/p.supply,total/(p.supply*period))
    check("sum-current zero duration",res.split("D")["on"]["t"],ref.durations[1])
    for name,iq in square.items():
        check("DCM RMS "+name,res.rms(name+".i"),math.sqrt(iq))
    _,jac,_ = sim.period_map(dict(zip(names,ref.starts[0])))
    indices = [sim.state_names.index(name) for name in names]
    check("four-state DCM monodromy",jac[np.ix_(indices,indices)],ref.jacobian)


def forward(check):
    p = OperatingPoint(turns=1.4)
    c = P.Circuit()
    c.V("E", "p", "0", p.voltage)
    c.V("reset", "0", "m", p.voltage)
    c.SW("Q", "p", "a", 0., np.inf, gate="g1")
    c.SW("resetQ", "m", "a", 0., np.inf, gate="g2")
    c.XF("X", [("a", "0", 1), ("sec", "0", p.turns)])
    c.D("forward", "sec", "s", 0., 0., np.inf)
    c.D("freewheel", "0", "s", 0., 0., np.inf)
    c.L("L", "s", "out", p.inductance)
    c.C("C", "out", "0", p.capacitance)
    c.R("load", "out", "0", p.load)
    sim = P.Simulator(c, p.period, P.pwm(p.period, p.duty), steps=32, reduce=False)
    res = sim.steady_state(origin=0, tol=1e-12, nsamp=63, max_iter=30, max_transient=80)
    intervals, _ = ccm_intervals("buck", replace(p, voltage=p.turns * p.voltage))
    x, _ = fixed_point(intervals)
    i2, v2 = [], []
    for matrix, drive, duration in intervals:
        _, second = interval_moments(matrix, drive, duration, x)
        i2.append(second[0, 0] / p.period)
        v2.append(second[1, 1] / p.period)
        phi, offset = affine_map(matrix, drive, duration)
        x = phi @ x + offset
    for name, square in (("E.i", p.turns**2 * i2[0]), ("Q.i", p.turns**2 * i2[0]),
                         ("X.w0.i", p.turns**2 * i2[0]), ("X.w1.i", i2[0]),
                         ("forward.i", i2[0]), ("freewheel.i", i2[1]), ("L.i", sum(i2)),
                         ("load.i", sum(v2) / p.load**2)):
        check("RMS " + name, res.rms(name), math.sqrt(square))
    check("mean output / input", res.avg("load.v") / p.voltage, p.turns * p.duty)
    check("reset source current", res.rms("reset.i"), 0., scale=math.sqrt(i2[0]))
    check("period closure voltage", res.value("C.v", "end"), x[1])


def passive_forward(mode, ideal, check, *, esr=0.):
    p = forward_stage.ForwardParts(output_esr=esr)
    rr, rg = (np.inf, np.inf) if ideal else (150., 100.)
    reset = forward_stage.reset_current(p, rr)
    drive = p.secondary*p.voltage-p.forward_drop
    on, period = reset.on, p.period
    leak = drive/rg
    if mode == "ccm":
        buck = OperatingPoint(voltage=drive, inductance=p.output_l, capacitance=p.output_c, load=p.load,
                              duty=p.duty, period=period,esr=esr)
        stages, rows = ccm_intervals("buck", buck)
        x, _ = fixed_point(stages)
        i0, v0 = x
        clamp = None
        integrals = []
        load_square = capacitor_square = 0.
        ext = []
        for (a, b, h), output in zip(stages, rows):
            first, square = interval_moments(a, b, h, x)
            ext.extend(polynomial_range(interval_coefficients(a,b,h,x)@output["load.v"]))
            integrals.append((first[0], square[0,0]))
            load_square += output["load.i"]@square@output["load.i"]
            capacitor_square += output["C.i"]@square@output["C.i"]
            phi, add = affine_map(a,b,h)
            x = phi@x+add
        (on_q, on_sq), (off_q, off_sq) = integrals
        ao, bo, _ = stages[0]
        average_output = drive*p.duty
    else:
        fraction = 1. if mode == "boundary" else 0.45
        orbit = discontinuous_orbit("buck", fraction, drive, period, p.load, p.duty, rg)
        p = replace(p, output_l=orbit.inductance)
        i0, v0 = orbit.valley, orbit.output
        clamp = average_output = v0
        on_q, off_q, on_sq, off_sq = orbit.moments()
        load_square = period*(v0/p.load)**2
        ao, bo = np.zeros((2,2)), np.array([orbit.rise, 0.])
    res = forward_stage.simulator(p, rr, rg, clamp, v0, i0, reset.valley).transient(period, nsamp=97)
    t, im = res.wave("M.i")
    check("reset winding magnetizing current", im, reset.current(t))
    check("reset diode forward duration", res.split("reset")["on"]["t"], reset.conducting)
    check("output conversion ratio", res.avg("load.v")/p.voltage, average_output/p.voltage)
    if clamp is None:
        check("output capacitance RMS", res.rms("C.i"), math.sqrt(capacitor_square/period))
        check("periodic output voltage", res.value("C.v","end"), v0)
        lo,hi = res.extrema("load.v")
        check("terminal voltage ripple",hi-lo,max(ext)-min(ext))
        if esr:
            check("capacitor ESR loss",res.power("ESR"),esr*capacitor_square/period)
    else:
        check("output-clamp charge balance", res.avg("clamp.i"), 0., scale=v0/p.load)
        check("discontinuous output current", res.wave("L.i")[1], orbit.current(t))
    check("load RMS", res.rms("load.i"), math.sqrt(load_square/period))
    # The switch carries the sum of reflected output and magnetizing current.
    a = np.zeros((3,3))
    a[:2,:2] = ao
    b = np.r_[bo, reset.rise]
    initial = np.array([i0, v0, reset.valley])
    first, square = interval_moments(a,b,on,initial)
    _, mag_off_q, _, mag_off_sq = reset.moments()
    primary = np.array([p.secondary, 0., 0., p.secondary*leak + p.reset*reset.leakage])
    switch = primary + np.array([0.,0.,1.,0.])
    supply = switch + np.array([0.,0.,0.,reset.leakage])
    dforward = on_sq+2*leak*on_q+on*leak**2
    r2 = {"Q": switch@square@switch, "X.w0": primary@square@primary+mag_off_sq,
          "X.w1": on*reset.leakage**2+mag_off_sq/p.reset**2, "X.w2": dforward,
          "D": dforward, "reset": on*reset.leakage**2+mag_off_sq/p.reset**2,
          "free": off_sq+on*leak**2, "L": on_sq+off_sq,
          "M": square[2,2]+mag_off_sq, "E": supply@square@supply+mag_off_sq/p.reset**2}
    for name, value in r2.items():
        check("RMS "+name, res.rms(name+".i"), math.sqrt(value/period))
    input_energy = p.voltage*(supply@first-mag_off_q/p.reset)
    check("efficiency incl. reset return", res.power("load")/-res.power("E"), p.load*load_square/input_energy)


def finite_critical_inductance(topology):
    """Find the zero valley of the finite-capacitance CCM orbit and return its physical fixtures."""
    drive,load,duty,period,cap,rb = 6.,3.1,0.36,0.16,0.11,150.
    four = topology in ("cuk","sepic")
    family = "inverting" if four or topology=="flyback" else topology
    turns = 1.4 if topology=="flyback" else 1.
    normal = np.array([1.,1.,0.,0.] if four else [1.,0.])
    def fixture(le,with_sim=False):
        if four:
            p = transfer_stage.TransferParts(supply=drive,load=load,duty=duty,period=period,output_c=cap,
                                            l1=le/0.6,l2=le/0.4,r1=0.,r2=0.,transfer_esr=0.,output_esr=0.,
                                            switch_r=0.,diode_r=0.,diode_drop=0.)
            modes,projection = transfer_stages(topology=="cuk",p,rb)
            sim = transfer_stage.simulator(topology=="cuk",p,reverse_r=rb,reduce=True) if with_sim else None
        else:
            modes,projection = two_state_stages(family,drive,load,le,cap,rb)
            p = OperatingPoint(voltage=drive,load=load*turns**2,duty=duty,period=period,
                               capacitance=cap/turns**2,inductance=le,turns=turns)
            sim = ccm_simulator(topology,p,reverse_r=rb*turns**2) if with_sim else None
        return modes,projection,sim
    def valley(le):
        modes,_,_ = fixture(le)
        x,_ = fixed_point([(*modes[0],duty*period),(*modes[1],(1-duty)*period)])
        return normal@x
    stiff = discontinuous_orbit(family,1.,drive,period,load,duty,rb).inductance
    critical = bisect_zero(valley,0.65*stiff,1.55*stiff)
    return critical,stiff,fixture,normal,drive,period,duty,turns


def true_dcm_boundary(topology,check):
    critical,_,build,normal,drive,period,duty,turns = finite_critical_inductance(topology)
    four = len(normal)==4
    names = ("A.i","B.i","Ct.v","Co.v") if four else ("L.i","C.v")
    for factor in (0.97,1.,1.03):
        tag = f"L/Lcrit={factor:g} "
        modes,projection,sim = build(factor*critical,True)
        if factor < 1:
            ref = release_orbit(modes,period,duty,normal,projection)
            x,delivery = ref.starts[0],ref.durations[1]
        else:
            x,_ = fixed_point([(*modes[0],duty*period),(*modes[1],(1-duty)*period)])
            delivery = (1-duty)*period
        phi,add = affine_map(*modes[0],duty*period)
        current_scale = abs(normal@(phi@x+add))
        x = x.copy()
        x[-1] *= turns
        res = sim.transient(period,x0=dict(zip(names,x)),nsamp=73)
        check(tag+"actual forward duration",res.split("D")["on"]["t"],delivery)
        check(tag+"all states close",[res.value(n,"end") for n in names],x)
        release = [e["t"] for e in res.switching("D") if e["new"]==0]
        if factor < 1:
            check(tag+"internal current zero",int(any(t < period-1e-8*period for t in release)),1)
        if factor > 1:
            check(tag+"no internal idle interval",len(release),0,scale=1.)
        boundary = sum(res.value(name) for name in names[:2]) if four else res.value(names[0])
        check(tag+"physical valley current",boundary,normal@x,scale=current_scale)


def reset_filtered_forward(esr,cold,check):
    p = forward_stage.ForwardParts(output_esr=esr)
    drive,rr,rg = p.secondary*p.voltage-p.forward_drop,150.,100.
    baseline = discontinuous_orbit("buck",0.43,drive,p.period,p.load,p.duty,rg)
    p = replace(p,output_l=baseline.inductance)
    reset = forward_stage.reset_current(p,rr)
    stages,voltage,cap_i = forward_stage.output_modes(p,rg)
    ref = release_orbit(stages,p.period,p.duty,np.array([1.,0.]),None)
    x = ref.starts[0]
    sim = forward_stage.simulator(p,rr,rg,None,0. if cold else x[1],0. if cold else x[0],
                                  0. if cold else reset.valley)
    if cold:
        res = sim.steady_state(origin=0,tol=1e-11,nsamp=109,max_iter=60,max_transient=100)
    else:
        res = sim.transient(p.period,nsamp=109)
    t = res.samples("L.i")[0]
    trace = np.empty((len(t),2))
    start = cap_square = load_work = on_charge = 0.
    for j,(mode,dt,initial) in enumerate(zip(stages,ref.durations,ref.starts)):
        for k in np.flatnonzero((t>=start)&(t<start+dt)):
            phi,add = affine_map(*mode,t[k]-start)
            trace[k] = phi@initial+add
        moment = real_pole_moments if j==2 else interval_moments
        first,second = moment(*mode,dt,initial)
        cap_square += cap_i@second[:2,:2]@cap_i
        load_work += voltage@second[:2,:2]@voltage/p.load
        if j==0:
            on_charge = first[0]
        start += dt
    check("finite-C DCM output current",res.samples("L.i")[1],trace[:,0])
    check("finite-C DCM terminal voltage",res.samples("load.v")[1],trace@voltage)
    check("magnetizing current during DCM",res.samples("M.i")[1],reset.current(t))
    check("physical rectifier release",res.split("free")["on"]["t"],ref.durations[1])
    check("magnetic reset duration",res.split("reset")["on"]["t"],reset.conducting)
    check("output ripple-current RMS",res.rms("C.i"),math.sqrt(cap_square/p.period))
    check("physical load energy",res.energy("load"),load_work)
    mag_on,mag_off,_,_ = reset.moments()
    charge = p.secondary*(on_charge+drive/rg*reset.on)+mag_on+(1+p.reset)*reset.leakage*reset.on-mag_off/p.reset
    check("net input energy after reset", -res.energy("E"), p.voltage*charge)


def output_capacitance_limit(topology,esr,check):
    base = replace(OperatingPoint(),esr=esr)
    duty,period,load,voltage = base.duty,base.period,base.load,base.voltage
    if topology=="buck":
        if esr:
            divider = load/(load+esr)
            effective_r = divider*esr
            a,b = (math.exp(-effective_r*h/base.inductance) for h in (duty*period,(1-duty)*period))
            high_eq = voltage*(1-divider*duty)/effective_r
            low_eq = -divider*duty*voltage/effective_r
            valley = (b*(1-a)*high_eq+(1-b)*low_eq)/(1-a*b)
            limit = effective_r*(1-a)*(high_eq-valley)
        else:
            ripple_i = voltage*(1-duty)*duty*period/base.inductance
            limit = ripple_i*period/8
    else:
        limit = {"boost":1/(1-duty),"inverting":duty/(1-duty),"flyback":base.turns*duty/(1-duty)}[topology]
    errors = []
    for multiplier in (1.,4.,16.):
        p = replace(base,capacitance=base.capacitance*multiplier)
        stages,outputs = ccm_intervals(topology,p)
        start,_ = fixed_point(stages)
        res = ccm_simulator(topology,p,reduce=False).steady_state(origin=0,tol=1e-12,nsamp=83)
        volt_time,ext = 0.,[]
        for (a,b,h),rows in zip(stages,outputs):
            first,_ = interval_moments(a,b,h,start)
            volt_time += rows["load.v"]@first
            ext.extend(polynomial_range(interval_coefficients(a,b,h,start)@rows["load.v"]))
            m,d = affine_map(a,b,h)
            start = m@start+d
        if topology=="buck":
            lo,hi = res.extrema("load.v")
            scale = 1. if esr else p.capacitance
            observed,expected = scale*(hi-lo),scale*(max(ext)-min(ext))
        else:
            observed,expected = res.avg("load.v")/voltage,volt_time/(period*voltage)
        check(f"C multiplier {multiplier:g} finite-C observable",observed,expected)
        errors.append(abs(observed-limit))
    check("approach to constant-capacitor-voltage limit",np.diff(errors)<0,np.ones(2,dtype=int))


def transfer_capacitance_limit(cuk,check):
    base = transfer_stage.TransferParts(r1=0.,r2=0.,transfer_esr=0.,output_esr=0.,
                                        switch_r=0.,diode_r=0.,diode_drop=0.)
    limit = base.duty/(1-base.duty)
    errors = []
    for multiplier in (1.,4.,16.):
        p = replace(base,transfer_c=base.transfer_c*multiplier,output_c=base.output_c*multiplier)
        stages,_ = transfer_stage.intervals(cuk,p)
        x,_ = fixed_point(stages)
        area = 0.
        for a,b,h in stages:
            first,_ = interval_moments(a,b,h,x)
            area += first[3]
            m,d = affine_map(a,b,h)
            x = m@x+d
        res = transfer_stage.simulator(cuk,p).steady_state(origin=0,tol=1e-12,nsamp=53)
        observed = res.avg("load.v")/p.supply
        check(f"both capacitors times {multiplier:g}",observed,area/(p.period*p.supply))
        errors.append(abs(observed-limit))
    check("approach to D/(1−D)",np.diff(errors)<0,np.ones(2,dtype=int))


def rectifier(bridge, tau, check):
    amplitude, load = 1.4, 5.
    capacitance = tau / load
    alpha, beta, fraction = sine_angles(bridge, load, capacitance)
    initial = fraction * amplitude
    phase_errors = []
    for impedance in (0.020, 0.005):
        sim = rectifier_simulator(bridge, impedance, load, capacitance, amplitude, initial)
        res = sim.transient(2 * math.pi, nsamp=151)
        t, bus = res.wave("Co.v")
        source, load_v, edges = rectifier_wave(t, bridge, impedance, load, capacitance, amplitude, initial)
        check("filter voltage", bus, load_v)
        check("generator voltage", res.wave("Cg.v")[1], source)
        for j, names in enumerate((("Ap", "Bn"), ("Bp", "An")) if bridge else (("Ap",),)):
            for name in names:
                events = res.switching(name)
                check(name + " transitions", len(events), 2)
                if len(events) == 2:
                    measured = np.array([e["t"] for e in events])
                    check(name + " conduction angles", measured, edges[j], scale=2 * math.pi)
                    check(name + " edge directions", [e["new"] for e in events], [1, 0])
                    if j == 0 and name == "Ap":
                        check("ideal-sine first onset", measured[0], alpha)
                        phase_errors.append(abs(measured[1] - beta))
    if len(phase_errors) == 2:
        check("stiff-source limit trend", int(phase_errors[1] < 0.30 * phase_errors[0]), 1)


def multiplier_no_load(n, check):
    amplitude, capacitance = 2., 0.1
    sim = multiplier(n, amplitude, capacitance, 0., "dc")
    # Starting from discharged capacitors selects the physically charged no-load equilibrium.
    horizon = 36. * n**2
    first = sim.transient(horizon, record=False)
    end = sim.transient(2*horizon, t0=horizon, x0=first["x"], record=False)
    states = dict(zip(sim.state_names, end["x"]))
    check("change over second observation window", end["x"] - first["x"],
          np.zeros_like(end["x"]), scale=2*amplitude)
    # At the no-load limit sum |row_k*x_k| is 4jA at the high rail and (4j-2)A
    # at the low rail. An unarmed diode switches at 100 times the event-value scale.
    def band(j, high):
        return 100*(1e-10*(4*j-(0 if high else 2))*amplitude+1e-12*2*amplitude)
    total = 0.
    for j in range(1, n + 1):
        storage = band(j,True)+band(j,False)
        pump = band(j,False)+(band(j-1,True) if j>1 else 0.)
        check(f"storage capacitor {j}", states[f"S{j}.v"], 2 * amplitude,atol_floor=storage)
        check(f"pump capacitor {j}", states[f"P{j}.v"], (1 if j == 1 else 2) * amplitude,atol_floor=pump)
        total += storage
    check("no-load output", sum(states[f"S{j}.v"] for j in range(1, n+1)), 2 * n * amplitude,atol_floor=total)
    last = sim.transient(1.,x0=end["x"],nsamp=160)
    resistance = 0.025/(1000*capacitance)
    for j in range(1,n+1):
        for prefix in ("transfer","clamp"):
            name = f"{prefix}{j}"
            _,v = last.wave(name+".v")
            _,i = last.wave(name+".i")
            check(name+" blocked forward overdrive",max(0.,np.max(v-resistance*i)),0.,scale=amplitude,
                  atol_floor=band(j,prefix=="transfer"))


def multiplier_packets(n, mode, seed_fraction, source_ratio, check, *, default_limits=False):
    amplitude, capacitance, charge = 2., 0.1, 0.001
    q = charge / capacitance
    sim = multiplier(n, amplitude, capacitance, charge, mode, source_ratio=source_ratio)
    seed = {f"{kind}{j}": (1 if kind == "P" and j == 1 else 2) * amplitude * seed_fraction
            for kind in ("P", "S") for j in range(1, n+1)}
    limits = {} if default_limits else dict(max_iter=40, max_transient=60)
    options = dict(x0=seed, origin=0, tol=1e-12 if source_ratio is None else 1e-10, nsamp=160)
    try:
        res = sim.steady_state(**options, **limits)
    except P.ConvergenceError as exc:
        if (default_limits or seed_fraction != 1. or source_ratio is not None
                or "after 40 iterations" not in str(exc) or "(iteration limit)" not in str(exc)
                or getattr(exc, "engine_errors", 0)):
            raise
        res = sim.steady_state(**options)
    fraction = 1. if mode == "early" else 0.5
    high, pre = packet_levels(n, amplitude, q, fraction)
    gaps = []
    for j in range(1, n+1):
        peak = res.peak(f"S{j}.v")
        check(f"stage {j} charge swing", peak["max"] - peak["min"], high[j-1] - pre[j-1])
        # Residual reverse biases at the two charge plateaus quantify incomplete clamping.
        th, vh = res.samples(f"transfer{j}.v")
        tl, vl = res.samples(f"clamp{j}.v")
        gap = -vh[np.argmin(abs(th-0.11875))] - vl[np.argmin(abs(tl-0.61875))]
        gaps.append(gap)
        check(f"stage {j} peak charge balance", peak["max"], high[j-1] + gap)
        for prefix in ("transfer", "clamp"):
            check(f"{prefix}{j} delivered charge", res.integral(f"{prefix}{j}.i"), charge)
    peak = res.peak(f"v(s{n})")
    classic = (2*n**3/3 + n**2/2 - n/6) * q
    sag = classic - (1-fraction) * n*(n-1)/2 * q
    actual_sag = 2*n*amplitude - peak["max"]
    check("peak droop with blocking gaps", actual_sag + sum(gaps), sag)
    check("output ripple", peak["max"] - peak["min"], n*(n+1)/2 * q)
    check("passive output within no-load limit", int(0 < peak["max"] <= 2*n*amplitude), 1)
    return abs(actual_sag - sag)


def multiplier_limit(n, check):
    errors = [multiplier_packets(n, "early", 0.9, ratio, check) for ratio in (10, 50)]
    check("droop approaches complete-clamping limit", int(errors[1] < 0.3 * errors[0]), 1)


def dc_doubler(width, check):
    amplitude, cap, current = 2., 0.1, 0.001
    sim = multiplier(1, amplitude, cap, current, "dc", width=width)
    res = sim.steady_state(origin=0, tol=1e-12, nsamp=181)
    resistance = width/(1000*cap)
    fast, slow = resistance*cap/2, resistance*cap
    pulse = current
    i0 = current/2 + (pulse-current*width/2)/(fast*(-math.expm1(-width/fast)))
    p0 = amplitude - math.exp(-width/slow)*pulse/(cap*(-math.expm1(-width/slow)))
    smin = amplitude+p0-resistance*i0
    t, measured = res.wave("S1.v")
    local = (t-0.1) % 1.
    elapsed = np.minimum(local, width)
    transferred = current*elapsed/2 +(i0-current/2)*fast*(-np.expm1(-elapsed/fast))
    reference = smin + (transferred-current*local)/cap
    check("DC-loaded output waveform", measured, reference)
    pump = p0-transferred/cap
    low = np.clip(local-0.5, 0., width)
    pump = np.where(local < 0.5, pump, amplitude+(p0-pulse/cap-amplitude)*np.exp(-low/slow))
    check("pump capacitor waveform", res.wave("P1.v")[1], pump)
    peak_time = fast*math.log((i0-current/2)/(current/2))
    peak_charge = current*peak_time/2+(i0-current/2)*fast*(-math.expm1(-peak_time/fast))
    peak = res.peak("S1.v")
    check("time of DC ripple crest", peak["t_max"], 0.1+peak_time, scale=1.)
    check("exact DC ripple", peak["max"]-peak["min"], (peak_charge-current*peak_time)/cap)
    q2 = (current/2)**2*width + current*(i0-current/2)*fast*(-math.expm1(-width/fast))
    q2 += (i0-current/2)**2*fast/2*(-math.expm1(-2*width/fast))
    check("transfer diode squared current", res.integral_sq("transfer1.i"), q2)
    check("diode energy dissipation", res.energy("transfer1"), resistance*q2)
    on,off = res.switching("transfer1")
    check("transfer pulse timing",[on["t"],off["t"]],[.1,.1+width])
    check("transfer pulse initial current",on["i_after"],i0)
    duration = off["t"]-on["t"]
    drop = on["i_after"]-current/2
    conditional = (current/2)**2*duration - current*drop*fast*math.expm1(-duration/fast)
    conditional -= drop**2*fast/2*math.expm1(-2*duration/fast)
    check("squared current on measured arc",res.integral_sq("transfer1.i"),conditional)


def dc_multiplier(n, check):
    amplitude, cap, current = 2., 0.1, 0.001
    q = current/cap
    deficits = []
    for width in (0.04, 0.01):
        sim = multiplier(n, amplitude, cap, current, "dc", width=width)
        seed = {f"{kind}{j}": 0.9*(1 if kind == "P" and j == 1 else 2)*amplitude
                for kind in ("P","S") for j in range(1,n+1)}
        res = sim.steady_state(x0=seed, origin=0, tol=1e-11, nsamp=167, max_iter=60, max_transient=80)
        high, _ = packet_levels(n, amplitude, q, 0.5)
        edges = res.event_table(kinds=["gate"])
        def before(time, name):
            edge = min(edges, key=lambda row: abs(row[0]-time))
            return edge[3][name][0]
        for j in range(1,n+1):
            name = f"S{j}.v"
            t, v = res.wave(name)
            pre = v[np.argmin(abs(t-0.1))]
            post = v[np.argmin(abs(t-(0.1+width)))]
            gap = -before(0.1+width,f"transfer{j}")-before(0.6+width,f"clamp{j}")
            check(f"stage {j} DC charge-window rise", post-pre, (n-j+1-width)*q)
            check(f"stage {j} plateau voltage", post, high[j-1]+gap)
            for prefix in ("transfer","clamp"):
                check(f"{prefix}{j} total DC charge", res.integral(f"{prefix}{j}.i"), current)
        lo, hi = res.extrema(f"v(s{n})")
        packet_ripple = n*(n+1)*q/2
        deficit = packet_ripple-(hi-lo)
        # Only the continuously drawn load can lower the output during the positive charge window.
        excess = max(0., -deficit, deficit-n*width*q)
        check("finite-window ripple bound", excess, 0., scale=packet_ripple)
        deficits.append(abs(deficit))
    check("DC ripple tends to the packet law", int(deficits[1] < deficits[0]), 1)


def charge_domain_comparison(ratio,check):
    from pwlx.analytic.charge_domain import pump_levels

    n = 3
    expected,crest = pump_levels(n,ratio)
    sim = multiplier(n,2.,0.1,0.001,"early",source_ratio=ratio)
    seed = {f"{kind}{j}":0.9*(2. if kind=="P" and j==1 else 4.) for kind in ("P","S") for j in range(1,n+1)}
    res = sim.steady_state(x0=seed,origin=0,tol=1e-10,nsamp=160,max_iter=40,max_transient=60)
    names = [f"P{j}.v" for j in range(1,n+1)]+[f"S{j}.v" for j in range(1,n+1)]+["Cdrive.v"]
    check("all capacitor levels at the clock edge",[res.value(name) for name in names],expected,scale=4.)
    measured = []
    for name in names:
        t,v = res.wave(name)
        measured.append(v[np.argmin(abs(t-0.125))])
    check("all positive-crest capacitor levels",measured,crest,scale=4.)
    check("independent DC output crest",sum(measured[n:2*n]),sum(crest[n:2*n]))
    check("periodic final diode charge",res.integral("transfer3.i"),0.001)


def sinusoidal_doubler(packet_voltage,check):
    amplitude,cap = 2.,0.2
    current = packet_voltage*cap/(2*math.pi)
    initial,_,_ = sine_doubler.sine_start(amplitude,cap,current)
    limit = sine_doubler.wave(np.array([0.]),0.,amplitude,cap,current)
    errors = []
    for impedance in (0.020,0.004):
        c = P.Circuit()
        c.C("Cg","g","0",1/impedance,v0=-amplitude)
        c.L("Lg","g","0",impedance)
        c.C("pump","p","g",cap,v0=amplitude)
        c.C("store","s","0",cap,v0=initial)
        c.D("low","0","p",0.,0.,np.inf)
        c.D("high","p","s",0.,0.,np.inf)
        c.I("load","s","0",current)
        span = 2*math.pi+0.06
        res = P.Simulator(c,span,steps=69).transient(span,nsamp=183)
        t = res.wave("Cg.v")[0]
        model,edges,peak,tpeak = sine_doubler.wave(t,impedance,amplitude,cap,current)
        for name,ref in zip(("Cg.v","pump.v","store.v"),model):
            check("sinusoidal doubler "+name,res.wave(name)[1],ref)
        for name,new,edge in zip(("high","high","low","low"),(1,0,1,0),edges):
            times = [e["t"] for e in res.switching(name) if e["new"]==new]
            check(f"{name} transition to {new}",min(abs(tm-edge) for tm in times),0.,scale=span)
        observed = res.peak("store.v")
        check("crest voltage",observed["max"],peak)
        check("crest time",observed["t_max"],tpeak)
        check("deviation from ideal sine crest",observed["max"]-limit[2],peak-limit[2],scale=amplitude)
        errors.append(abs(observed["max"]-limit[2]))
    check("continuous-source limit",int(errors[1] < errors[0]),1)


def lossy_rectifier(bridge,check):
    amplitude,load,cap,diode_r,drop = 2.4,3.6,0.48,0.12,0.17
    alpha,beta,initial = lossy_sine_angles(bridge,load,cap,amplitude,diode_r,drop)
    errors = []
    for impedance in (0.024,0.006):
        sim = rectifier_simulator(bridge,impedance,load,cap,amplitude,initial,drop=drop,diode_r=diode_r)
        res = sim.transient(2*math.pi,nsamp=149)
        t,v = res.wave("Co.v")
        gen,store,edges,energies = lossy_rectifier_wave(t,bridge,impedance,load,cap,amplitude,diode_r,drop)
        check("nonideal filter output",v,store)
        check("loaded source voltage",res.wave("Cg.v")[1],gen)
        for j,names in enumerate((("Ap","Bn"),("Bp","An")) if bridge else (("Ap",),)):
            for name in names:
                times = [e["t"] for e in res.switching(name)]
                check(name+" finite-slope angles",times,edges[j],scale=2*math.pi)
                check(name+" threshold and resistive energy",res.energy(name),energies[j])
        measured = [e["t"] for e in res.switching("Ap")]
        check("unloaded first contact",measured[0],alpha)
        errors.append(abs(measured[1]-beta))
    check("return to prescribed sine limit",int(errors[1] < errors[0]),1)


def sinusoidal_multiplier(n,packet_v,check):
    from pwlx.analytic.charge_domain import periodic_sine_levels, sine_cycle, storage_range

    amplitude,cap,rd,z = 2.,0.1,0.025,0.012
    current = packet_v*cap/(2*math.pi)
    initial,ideal = periodic_sine_levels(n,amplitude,cap,rd,current)
    cap_end,curve = sine_cycle(initial,amplitude,cap,rd,current,3e-12,impedance=z,dense=True)
    c = P.Circuit()
    c.C("Cg","g","0",1/z,v0=-amplitude)
    c.L("Lg","g","0",z)
    for j in range(1,n+1):
        pump,store = f"p{j}",f"s{j}"
        old_p,old_s = ("g","0") if j==1 else (f"p{j-1}",f"s{j-1}")
        c.C(f"P{j}",pump,old_p,cap,v0=initial[j-1])
        c.C(f"S{j}",store,old_s,cap,v0=initial[n+j-1])
        c.D(f"reset{j}",old_s,pump,0.,rd,np.inf)
        c.D(f"D{j}",pump,store,0.,rd,np.inf)
    c.I("load",f"s{n}","0",current)
    period = 2*math.pi
    res = P.Simulator(c,period,steps=97).transient(period,nsamp=179)
    t,vg = res.samples("Cg.v")
    reference = curve(t)
    check("finite-impedance sine generator",vg,reference[-2])
    for j,name in enumerate([f"P{k}.v" for k in range(1,n+1)]+[f"S{k}.v" for k in range(1,n+1)]):
        check("sinusoidal cascade "+name,res.samples(name)[1],reference[j])
    lo,hi = storage_range(curve,n)
    actual = res.extrema(f"v(s{n})")
    check("independent smooth-cascade extrema",actual,[lo,hi])
    check("top-diode charge accounting",res.integral(f"D{n}.i"),period*current+cap*(cap_end[2*n-1]-initial[2*n-1]))
    ilo,ihi = storage_range(ideal,n)
    ideal_ripple = packet_v*n*(n+1)/2
    # Load during a finite high charging window reduces the ideal impulsive ripple.
    check("finite pulse width reduces ideal-sine ripple",int(0<ihi-ilo<ideal_ripple),1)
    check("finite-source effect on crest",actual[1]-ihi,hi-ihi,scale=amplitude)


def cases():
    point = OperatingPoint()
    for topology in ("buck", "boost", "inverting", "flyback"):
        for lossy in (False, True):
            tag = "lossy" if lossy else "ideal"
            yield Case(f"{topology}-clamped-ccm-{tag}", "one-state affine fixed point and zero mean reservoir current",
                       partial(clamped_ccm, topology, lossy), 1e-9)
        for tag, p in (("ideal", point), ("esr", replace(point, esr=0.19)),
                       ("lossy", replace(point, winding_r=0.09, switch_r=0.073, diode_r=0.051,
                                         drop=0.43, esr=0.19))):
            for reduce in (True, False):
                suffix = "" if reduce else "-unreduced"
                yield Case(f"{topology}-ccm-{tag}{suffix}", "(I−Φ₂Φ₁)x₀=Φ₂d₁+d₂, branch moments and extrema",
                           partial(ccm, topology, p, reduce), 1e-9)
    for topology in ("buck", "boost", "inverting"):
        for tag, fraction in (("deep", 0.2), ("near-boundary", 0.97), ("boundary", 1.0)):
            for reduce in (True, False):
                suffix = "" if reduce else "-unreduced"
                formula = {"buck":"M=2/[1+√(1+4K/D²)]","boost":"M=[1+√(1+4D²/K)]/2",
                           "inverting":"M=D/√K"}[topology]
                yield Case(f"{topology}-dcm-{tag}{suffix}", formula+", triangular charge and RMS",
                           partial(dcm, topology, fraction, reduce), 1e-9)
            yield Case(f"{topology}-dcm-{tag}-finite-reverse", "two ramps plus the L/Roff idle tail, zero clamp charge",
                       partial(finite_reverse_dcm, topology, fraction), 1e-9)
        for fraction in (0.05,0.005):
            yield Case(f"{topology}-light-load-{fraction:g}","M bracketed by lossless charge balance, finite reverse leakage",
                       partial(finite_reverse_dcm,topology,fraction),1e-9)
    for topology in ("cuk", "sepic"):
        for duty in (0.35, 0.57):
            yield Case(f"{topology}-ccm-{int(100*duty+0.5)}pct", "Φⱼ=U exp(Λhⱼ)U⁻¹, q-transfer and load charge close",
                       partial(transfer_capacitor, topology, duty), 1e-9)
        for esr in (False, True):
            tag = "with-esr" if esr else "zero-esr"
            yield Case(f"{topology}-lossy-{tag}", "(I−Φ₂Φ₁)x₀=Φ₂d₁+d₂, Bernstein-bounded u=vC+ESR·iC",
                       partial(transfer_losses, topology == "cuk", esr), 1e-9)
        for tag,r in (("physical-leakage",150.),("zero-current-switch",np.inf)):
            yield Case(f"{topology}-four-state-dcm-{tag}", "signed four-state closure and sum-current release with circulating flux",
                       partial(four_state_dcm, topology=="cuk", r), 1e-9)
    for topology in ("cuk", "sepic", "flyback"):
        for tag, fraction, resistance in (("ideal", 0.45, np.inf), ("finite-reverse", 0.45, 320.),
                                         ("boundary-finite", 1., 320.)):
            measure = (partial(dcm_flyback, fraction, resistance) if topology == "flyback" else
                       partial(dcm_transfer_stage, topology, fraction, resistance))
            yield Case(f"{topology}-clamped-dcm-{tag}", "charge-balanced triangular sum current, M′=D/√K in ideal DCM",
                       measure, 1e-9)
    for topology in ("buck", "boost", "inverting", "flyback"):
        for blocking in ("finite", "zero-current-switch"):
            yield Case(f"{topology}-filter-dcm-{blocking}", "three affine interval maps, iL=0 at release, two-state closure",
                       partial(filtered_dcm, topology, blocking), 1e-9)
        if topology in ("inverting","flyback"):
            for start in ("perturbed","default-limits"):
                yield Case(f"{topology}-filter-dcm-{start}", "x(T)=x₀ with iL=0 at the endogenous diode release",
                           partial(filtered_dcm, topology, "finite", initial=start), 1e-9)
    yield Case("forward-bipolar-excitation", "rectified nVin pulse, M = nD, transformed RMS currents", forward, 1e-9)
    for mode in ("ccm","dcm","boundary"):
        for ideal in (True, False):
            tag = "ideal-blocking" if ideal else "finite-blocking"
            yield Case(f"forward-reset-{mode}-{tag}", "magnetizing reset ramp and reflected buck, balance on both ports",
                       partial(passive_forward, mode, ideal), 1e-9)
    yield Case("forward-reset-ccm-output-esr","coupled magnetizing reset, two-state output, terminal ripple and ESR heating",
               partial(passive_forward,"ccm",False,esr=0.12),1e-9)
    for topology in ("buck","boost","inverting","flyback","cuk","sepic"):
        yield Case(f"{topology}-finite-cap-critical-L","zero of the CCM valley at Lcrit, and closed orbits on each side",
                   partial(true_dcm_boundary,topology),1e-9)
    for esr in (0.,0.12):
        for cold in (False,True):
            tag = "cold" if cold else "orbit"
            yield Case(f"forward-dcm-filter-esr{esr:g}-{tag}","independent demagnetizing and output-current releases, true RC load",
                       partial(reset_filtered_forward,esr,cold),1e-9)
    for topology in ("buck","boost","inverting","flyback"):
        yield Case(topology+"-capacitor-limit","three finite-C orbits approach C·Δu=Δi·T/8 or the CCM conversion ratio",
                   partial(output_capacitance_limit,topology,0.),1e-9)
    yield Case("buck-esr-capacitor-limit","terminal ripple tends to (R∥ESR) times the exact limiting winding ripple",
               partial(output_capacitance_limit,"buck",0.19),1e-9)
    for cuk in (False,True):
        yield Case(("cuk" if cuk else "sepic")+"-capacitor-limit","two capacitor values scale together, M tends to D/(1−D)",
                   partial(transfer_capacitance_limit,cuk),1e-9)
    for bridge in (False, True):
        for tau in (1.5, 4.0):
            tag = "bridge" if bridge else "half-wave"
            yield Case(f"{tag}-filter-rc-{tau:g}", "sin α = v₀ exp(−α/RC)/Vpk, exact loaded-tank angles",
                       partial(rectifier, bridge, tau), 1e-9)
    for n in (1, 2, 3):
        yield Case(f"multiplier-{n}-no-load", "charged stage voltages 2Vpk, output 2NVpk",
                   partial(multiplier_no_load, n), 1e-9)
        for mode in ("early", "split"):
            yield Case(f"multiplier-{n}-{mode}-load", "charge-packet recurrence, ripple N(N+1)Q/(2C)",
                       partial(multiplier_packets, n, mode, 1., None), 1e-9)
            yield Case(f"multiplier-{n}-{mode}-packets", "per-diode Q, stage swings, peak droop with blocking gaps",
                       partial(multiplier_packets, n, mode, 0.9, None), 1e-9)
            yield Case(f"multiplier-{n}-{mode}-default-solver", "∫iD=Q and ΔV=N(N+1)Q/(2C), default solver budget",
                       partial(multiplier_packets, n, mode, 1., None, default_limits=True), 1e-9)
        if n > 1:
            yield Case(f"multiplier-{n}-slow-edges", "classic peak droop as diode/source resistance tends to zero",
                       partial(multiplier_limit, n), 1e-9)
    yield Case("multiplier-3-commutation", "each diode supplies Q and 0 < Vo,pk ≤ 2NVpk",
               partial(multiplier_packets, 3, "early", 0.9, 200), 1e-9)
    for width in (0.04, 0.01):
        yield Case(f"doubler-dc-width-{width:g}", "iD=I/2+(i₀−I/2)exp[−2t/(rC)], peak at iD=I",
                   partial(dc_doubler, width), 1e-9)
    for n in (2, 3):
        yield Case(f"multiplier-{n}-continuous-dc", "DC window rise ΔSj=(N−j+1−w/T)Q/C, bounded ripple deficit",
                   partial(dc_multiplier, n), 1e-9)
    for ratio in (50,200):
        yield Case(f"multiplier-charge-domain-ratio-{ratio}", "independent capacitor-coordinate orbit and charge Q per diode",
                   partial(charge_domain_comparison,ratio),1e-9)
    for packet_v in (0.32,0.08,0.02):
        yield Case(f"sine-doubler-dc-{packet_v:g}","sinusoidal load charge, four exact conduction edges and smooth ripple crest",
                   partial(sinusoidal_doubler,packet_v),1e-9)
    for bridge in (False,True):
        yield Case(("bridge" if bridge else "half-wave")+"-finite-drop","two bracketed sine angles, finite forward resistance and ∫(Vf i+r i²)",
                   partial(lossy_rectifier,bridge),1e-9)
    for n in (2,3):
        for packet_v in (0.04,0.01):
            yield Case(f"sine-cascade-{n}-packet-{packet_v:g}","capacitor-coordinate sine orbit, finite LC drive and Qload+CΔVtop",
                       partial(sinusoidal_multiplier,n,packet_v),1e-9)
