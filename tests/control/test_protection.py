"""Physical limit cycles for current limiting, retry, skipping, burst and duty constraints."""
from ._checks import main
import math
import numpy as np
import pwlsim as P
from pwlx.control import burst_enable, guarded_current_mode, guarded_voltage_pwm, hiccup, sampled_pwm
from .test_logic import rc_plant
from .test_modulation import resistive_buck, sink_plant
from ._bits import edges, orbit_map, watch


def test_cycle_current_limit(check):
    """A requested 80% interval is cut at the physical peak. In CCM volt-seconds
    force duty 0.4, valley Ipk-m1*0.4T and the valley multiplier -m2/m1."""
    t, d, peak = 12e-6, 0.4, 4
    c, m1, m2 = sink_plant(t, d)
    law = guarded_current_mode(c, "lim", t, "L.i", peak, "q", max_interval=0.8, blanking=0.04*t)
    sim = P.Simulator(c, t, {}, steps=48, tol_event=t*1e-13)
    ss = sim.steady_state(x0={"L.i": 3.4}, tol=1e-11, origin=0.0)
    trip, = [tt for tt, v in edges(ss, law["trip"]) if v == 1]
    check.near((trip-ss.t0)/t, d, tol=1e-9)
    check.near(ss.value("L.i", "start"), peak-d*m1*t, scale=peak, tol=1e-9)
    names, x, jz = orbit_map(sim, ss, t)
    i = names.index("L.i")
    check.near(jz[i, i], -m2/m1, tol=1e-10)


def test_hiccup_retry_orbit(check):
    """RL overload rises toward E/R. The fault trips at Ilim, decays for tr, and
    restarts at Ilim*exp(-tr/tau). The next trip time follows the on exponential."""
    e, r, l, limit, tr = 6, 2, 20e-6, 1.9, 9e-6
    c = resistive_buck(e, l, r, 0.9)
    c.Comparator("fault", "L.i", limit)
    law = hiccup(c, "protect", "fault", tr)
    c.Logic("q", "buf", [law["enable"]])
    sim = P.Simulator(c, 30e-6, {}, steps=40, tol_event=1e-18)
    ss = sim.steady_state_autonomous("fault.on", t_max=60e-6, tol=1e-11)
    valley = limit*math.exp(-tr*r/l)
    ton = l/r*math.log((e/r-valley)/(e/r-limit))
    check.near(ss.info["period"], tr+ton, scale=tr+ton, tol=1e-9)
    retry, = [tt for tt, v in edges(ss, law["enable"]) if v == 1]
    check.near(retry-ss.t0, tr, scale=tr, tol=1e-9)
    check.near(ss.value("L.i", "start"), limit, scale=limit, tol=1e-9)


def test_hiccup_counts_consecutive_faults(check):
    """Faults at 1, 3 and 4 s, a healthy cycle at 2 s, two trips to inhibit, 3 s retry: the healthy cycle clears the
    count, so the inhibit starts at the second consecutive fault (4 s) and ends at 7 s.  Without the healthy cycle
    it starts at 3 s."""
    for healthy, expected in ((True, [(4.0, 0), (7.0, 1)]), (False, [(3.0, 0), (6.0, 1)])):
        c = P.Circuit()
        watch(c, "enable")
        for k, start in enumerate((1.0, 3.0, 4.0)):
            c.Clock(f"f{k}", 10.0, offset=start, duty=0.01)
        c.Logic("fault", "or", ["f0", "f1", "f2"])
        c.Clock("healthy", 10.0, offset=2.0 if healthy else 9.0, duty=0.01)
        law = hiccup(c, "p", "fault", 3.0, trips=2, healthy="healthy")
        c.Logic("enable", "buf", [law["enable"]])
        tr = P.Simulator(c, 10.0, {}).transient(8.0, nsamp=4)
        check.near([tt for tt, v in edges(tr, "enable")], [tt for tt, v in expected], tol=1e-12)
        check.equal([v for tt, v in edges(tr, "enable")], [v for tt, v in expected])


def pulse_supply():
    """A constant current is steered into a loaded capacitor during each enabled pulse."""
    c = P.Circuit()
    c.I("charge", "0", "feed", 1)
    c.SW("pulse", "feed", "out", 0, math.inf, "hi")
    c.SW("bypass", "feed", "0", 0, math.inf, "lo")
    c.R("load", "out", "0", 1)
    c.C("C", "out", "0", 1)
    return c


def burst_case(check, bits):
    """v[n+1]=a*v[n]+b*bit[n]. Solve the exact affine word; thresholds lie midway
    between the two clock samples that must change burst enable."""
    t, width = 0.2, 0.08
    a, b = math.exp(-t), math.exp(-(t-width))-math.exp(-t)
    v = sum(a**(len(bits)-1-j)*b*u for j, u in enumerate(bits))/(1-a**len(bits))
    expected = []
    for bit in bits:
        expected.append(v)
        v = a*v+b*bit
    if sum(bits) == 1:
        lower = upper = (expected[0]+expected[-1])/2
    else:
        first_off = bits.index(0)
        lower = (expected[0]+expected[-1])/2
        upper = (expected[first_off]+expected[first_off-1])/2
    c = pulse_supply()
    watch(c, "burst")
    c.Clock("clk", t, duty=0.5)
    burst_enable(c, "burst", "C.v", lower, upper, "clk")
    c.OneShot("width", "clk", width)
    c.Logic("hi", "and", ["burst", "width"])
    c.Logic("lo", "not", ["hi"])
    sim = P.Simulator(c, t, {}, steps=40)
    n = len(bits)
    ss = sim.steady_state(x0={"C.v": 0.99*expected[0]}, nper=n, tol=1e-12, origin=0.0)
    ts, vs = ss.samples("C.v")
    tb, vb = ss.samples("v(burst)")
    samples = [vs[int(np.argmin(abs(ts-(ss.t0+k*t))))] for k in range(n)]
    enabled = [int(round(vb[int(np.argmin(abs(tb-(ss.t0+(k+0.5)*t))))])) for k in range(n)]
    check.equal(enabled, bits)
    check.near(samples, expected, tol=1e-9)
    check.near(ss.avg("load.i"), width/t*sum(bits)/n, tol=1e-9)
    names, x, jz = orbit_map(sim, ss, n*t)
    i = names.index("C.v")
    check.near(jz[i, i], a**n, tol=1e-8)


def test_light_load_pulse_skip(check):
    """One replenishing pulse followed by two skipped clocks closes the capacitor charge."""
    burst_case(check, [1, 0, 0])


def test_light_load_burst(check):
    """Two enabled pulses and three inhibited clocks form a hysteretic five-clock burst."""
    burst_case(check, [1, 1, 0, 0, 0])


def test_minimum_pulse_and_maximum_duty(check):
    """RC charge balance gives mean output equal to mean switched input. Below
    Tmin the pulse is either skipped or extended; the upper bound is 0.73T."""
    t = 0.1
    for edge in ("trailing", "leading", "double"):
        for duty, rule, expected in ((0.04, "skip", 0), (0.04, "extend", 0.15),
                                      (0.57, "skip", 0.57), (1.2, "skip", 0.73)):
            c = rc_plant(0.2)
            sampled_pwm(c, "p", t, {"1": duty}, "hi", edge=edge, min_on=0.15*t, max_duty=0.73, short_pulse=rule,
                        complement="lo")
            ss = P.Simulator(c, t, {}).steady_state(tol=1e-12)
            check.near(ss.avg("C.v"), expected, tol=1e-9)


def test_continuous_pwm_rail_saturation(check):
    """An input outside either rail gives exactly zero or full duty. For interior
    d the ideal pulse areas are d*T for trailing, leading and symmetrical placement."""
    t = 10e-6
    for edge in ("trailing", "leading", "double"):
        for command in (-0.4, 0., 0.23, 0.81, 1., 1.3):
            c = P.Circuit()
            watch(c, "q")
            guarded_voltage_pwm(c, "mod", t, command, "q", edge=edge)
            tr = P.Simulator(c, t, {}, steps=48).transient(2*t, nsamp=8)
            check.near(tr.avg("v(q)"), np.clip(command, 0, 1), tol=1e-9)
            if 0 < command < 1:
                expected = {"trailing": command, "leading": 1-command, "double": (1-command)/2}[edge]
                bit = 0 if edge == "trailing" else 1
                roots = [tt/t for tt, v in edges(tr, "q") if v == bit]
                check.near(roots, [expected, 1+expected], tol=1e-9)


def test_short_pwm_never_turns_the_high_side_on(check):
    """A 0.02T command is shorter than the 0.05T dead time: the high side never turns on.  The low side is off
    for the request only (the high side never conducted, so its return needs no interlock time)."""
    c = P.Circuit()
    watch(c, "hi", "lo")
    guarded_voltage_pwm(c, "m", 1, 0.02, "hi", complement="lo", dead_time=0.05)
    tr = P.Simulator(c, 1, {}).transient(2, nsamp=8)
    check.near(tr.avg("v(hi)"), 0, tol=1e-12)
    check.near(tr.avg("v(lo)"), 0.98, tol=1e-10)


if __name__ == "__main__":
    main(__name__)
