"""Clock, threshold, slope and timing laws checked with closed-form circuits."""
from ._checks import main
import math
import numpy as np
from scipy.optimize import brentq
import pwlsim as P
from pwlx.control import linear
from pwlx.control.compensator import Compensator
from pwlx.control.examples import buck_error_flux
from pwlx.control.modulation import (average_current_pwm, constant_time, current_mode, hysteresis, phase_shift_bridge,
                                     synchronous_rectifier, voltage_oscillator, voltage_pwm)


def monitor(c, *gates):
    c.V("logic", "logic", "0", 1)
    for g in gates:
        c.SW(g, "logic", g, 0, math.inf, g)
        c.R(g + ".load", g, "0", 1)


def test_voltage_pwm_and_pulse_latching(check):
    """Intersect the linear ramp with a constant command. Repeated comparator roots still
    produce one pulse. The first rising root for the sinusoidal command is bracketed directly."""
    period = 25e-6
    for edge in ("trailing", "leading", "double"):
        for duty in (0.07, 0.37, 0.87):
            c = P.Circuit()
            monitor(c, "q")
            ctl = voltage_pwm(c, "p", period, 0.3+2*duty, "q", edge=edge, low=0.3, high=2.3)
            s = ctl.simulator(c, period, steps=52)
            r = s.steady_state(tol=1e-11, nsamp=36)
            check.near(r.avg("v(q)"), duty, tol=1e-9)
            switches = r.switching("q")
            # One turn-on and one turn-off per clock, including an origin edge.
            check.equal(sorted(e["new"] for e in switches), [0, 1])
            expect = {"trailing": (0, duty), "leading": (1-duty, 0),
                      "double": ((1-duty)/2, (1+duty)/2)}[edge]
            for bit, frac in zip((1, 0), expect):
                tm = next(e["t"] for e in switches if e["new"] == bit)/period
                check.near(tm, frac, tol=1e-9)
    c = P.Circuit()
    monitor(c, "q")
    w = 14*math.pi
    c.C("C", "ac", "0", 1, v0=0)
    c.L("L", "ac", "0", 1/w**2, i0=-0.27*w)
    command = linear((1, "C.v"), offset=0.43)
    s = voltage_pwm(c, "p", 1, command, "q").simulator(c, 1, steps=100)
    r = s.transient(2)
    roots = []
    f = lambda t: t-0.43-0.27*math.sin(w*t)
    for a, b in zip(np.arange(100)/100, np.arange(1, 101)/100):
        if f(a) < 0 < f(b):
            roots.append(brentq(f, a, b))
    check.equal(len(roots) > 1, True)
    check.near([e["t"] for e in r.switching("q") if e["new"] == 0],
               [roots[0], 1+roots[0]], tol=1e-9)


def test_dynamic_pwm_and_dead_time(check):
    """d(t)=a+b*t/T. Solve each edge equation for phase. Two blank intervals of length td
    per period give high fraction d-td/T and low fraction 1-d-td/T."""
    a, b, t0 = 0.25, 0.2, 20e-6
    for edge in ("trailing", "leading", "double"):
        c = P.Circuit()
        monitor(c, "q")
        c.C("cmd", "x", "0", t0, v0=a)
        c.I("rate", "0", "x", b)
        s = voltage_pwm(c, "p", t0, "cmd.v", "q", edge=edge).simulator(c, t0, steps=48)
        r = s.transient(t0)
        exp = {"trailing": a/(1-b), "leading": 1-(1-a)/(1+b),
               "double": (1+a)/(2-b) - (1-a)/(2+b)}[edge]
        check.near(r.avg("v(q)"), exp, tol=1e-9)
    c = P.Circuit()
    monitor(c, "hi", "lo")
    d, dead = 0.38, 0.031*t0
    ctl = voltage_pwm(c, "p", t0, d, "hi", complement="lo", dead_time=dead)
    r = ctl.simulator(c, t0, steps=48).steady_state(tol=1e-11, nsamp=40)
    check.near(r.avg("v(hi)"), d-dead/t0, tol=1e-9)
    check.near(r.avg("v(lo)"), 1-d-dead/t0, tol=1e-9)
    check.near(r.integral_prod("v(hi)", "v(lo)")/t0, 0, tol=1e-12)


def sink_plant(period, duty, boost=False, valley=3.0):
    c = P.Circuit()
    vin = 3.0
    vo = vin/(1-duty) if boost else vin*duty
    c.V("E", "bus", "0", vin)
    c.V("B", "out", "0", vo)
    if boost:
        c.L("L", "bus", "sw", period, i0=valley)
        c.SW("S", "sw", "0", 0, 1e6, "q")
        c.D("D", "sw", "out", 0, 0, 1e6)
        return c, vin/period, (vo-vin)/period
    c.SW("S", "bus", "sw", 0, 1e6, "q")
    c.D("D", "0", "sw", 0, 0, 1e6)
    c.L("L", "sw", "out", period, i0=valley)
    return c, (vin-vo)/period, vo/period


def test_peak_buck_and_boost_boundary(check):
    """From d=(Ic-i0)/[(m1+ma)T], the valley map derivative is (ma-m2)/(m1+ma).
    Volt-seconds give D=m2/(m1+m2), and ma=m2 cancels the valley perturbation."""
    t = 10e-6
    for boost in (False, True):
        for d in (0.4, 0.5, 0.62):
            for compensated in (False, True):
                c, m1, m2 = sink_plant(t, d, boost)
                ma = m2 if compensated else 0
                ctrl = 3+(m1+ma)*d*t
                law = current_mode(c, "pcm", t, "L.i", ctrl, "q", max_interval=0.94, slope=ma)
                s = law.simulator(c, t, steps=64)
                r = s.steady_state(orbit="any", x0={"L.i": 3.06}, n_init=0, tol=1e-10, nsamp=24)
                idx = s.state_names.index("L.i")
                check.near(r.value("L.i"), 3, scale=3, tol=1e-9)
                off = [e["t"]/t for e in r.switching("S") if not e["new"]]
                check.near(off, [d], tol=1e-9)
                _, jac, _ = s.period_map(r.x0)
                check.near(jac[idx, idx], (ma-m2)/(m1+ma), tol=1e-9)
                xp = r.x0.copy()
                xp[idx] += 0.02
                rn = s.transient(t, x0=xp)
                check.near(rn.x1[idx], 3+0.02*(ma-m2)/(m1+ma), scale=3, tol=1e-9)


def test_valley_mode(check):
    """A clocked off interval ends after (i0-Ival)/(m2+ma). Peak-map mu=(ma-m1)/(m2+ma)."""
    t, d = 12e-6, 0.38
    c, m1, m2 = sink_plant(t, d)
    ma = 0.6*m1
    cmd = 3-(m2+ma)*(1-d)*t
    law = current_mode(c, "vcm", t, "L.i", cmd, "q", mode="valley", max_interval=0.94, slope=ma)
    s = law.simulator(c, t, steps=64)
    r = s.steady_state(x0={"L.i": 3.05}, n_init=0, tol=1e-11, nsamp=24)
    check.near(r.value("L.i"), 3, scale=3, tol=1e-9)
    check.near([e["t"]/t for e in r.switching("S") if e["new"]], [1-d], tol=1e-9)
    _, jac, _ = s.period_map(r.x0)
    i = s.state_names.index("L.i")
    check.near(jac[i, i], (ma-m1)/(m2+ma), tol=1e-9)


def test_period_two_and_slope_stabilization(check):
    """At D=2/3, Ipk=0.7*m1*T, the second pulse reaches discontinuous conduction.
    In the all-off interval i tends to G*Vin-Vo/Roff (boost) or Vin/Roff-G*Vo
    (buck), with time constant L*G and G=2/Roff. The idle time exceeds 20000
    time constants. Clock two starts at i1=Ipk-m2*(T-ton1)."""
    t, d, roff = 10e-6, 2/3, 1e6
    for boost in (False, True):
        c, m1, m2 = sink_plant(t, d, boost, valley=0)
        i_idle = -3/roff if boost else -1/roff
        peak = 0.7*m1*t
        law = current_mode(c, "p", t, "L.i", peak, "q", max_interval=0.93)
        s = law.simulator(c, t, steps=48, tol_event=t*1e-13)
        r = s.steady_state(nper=2, tol=1e-10, nsamp=24)
        d1 = (peak-i_idle)/(m1*t)
        i1 = peak - m2*(1-d1)*t
        d2 = (peak-i1)/(m1*t)
        check.near(r.x0[0], i_idle, tol=1e-11)
        check.near([e["t"]/t for e in r.switching("S") if not e["new"]],
                   [d1, 1+d2], tol=1e-10)
        check.equal(abs(d1-d2)>0.09, True)
        # Adjust the command by the artificial ramp at nominal duty to keep the
        # physical peak at the same current on the compensated one-clock orbit.
        c, _, _ = sink_plant(t, d, boost, valley=0)
        law = current_mode(c, "p", t, "L.i", peak+m2*d*t, "q", max_interval=0.93, slope=m2)
        s = law.simulator(c, t, steps=48, tol_event=t*1e-13)
        r = s.steady_state(tol=1e-10, nsamp=24)
        check.near(r.value("L.i"), peak-m1*d*t, tol=1e-10)
        check.near([e["t"]/t for e in r.switching("S") if not e["new"]], [d], tol=1e-10)


def test_average_current_loop(check):
    """The 2 ohm burden converts winding current to sense voltage. Integral balance
    requires mean I=Vref/2, while winding volt-seconds require D=Vref/Vin."""
    c = P.Circuit()
    c.V("line", "in", "0", 8)
    c.V("target", "ref", "0", 3)
    c.SW("high", "in", "sw", 0, math.inf, "hi")
    c.SW("low", "sw", "0", 0, math.inf, "lo")
    c.L("loadL", "sw", "sense", 60e-6)
    c.R("shunt", "sense", "0", 2)
    integ = buck_error_flux(c, "flux", "ref", "sw", "loadL", 60e-6, auxiliary=0.01)
    law = average_current_pwm(c, "acm", 10e-6, "ref", "sense", "hi", Compensator(500),
                              resistance=1e4, error_integral=integ, bias=0.35, complement="lo")
    s = law.simulator(c, 10e-6, steps=48, tol_event=1e-18)
    for target in (3, 3.7):
        c.set("target", target)
        r = s.steady_state(tol=1e-10, nsamp=24)
        check.near(r.avg("loadL.i"), target/2, scale=target/2, tol=1e-9)
        check.near([e["t"]/s.T for e in r.switching("high") if not e["new"]], [target/8], tol=1e-9)


def resistive_buck(vin, inductance, load, i0):
    c = P.Circuit()
    c.V("E", "bus", "0", vin)
    c.SW("S", "bus", "sw", 0, 1e6, "q")
    c.D("D", "0", "sw", 0, 0, 1e6)
    c.L("L", "sw", "out", inductance, i0=i0)
    c.R("load", "out", "0", load)
    return c


def test_hysteretic_buck_voltage_and_current(check):
    """A buck with L and R load has v=Ri. Ton=tau*ln((Vin-Vlo)/(Vin-Vhi)),
    Toff=tau*ln(Vhi/Vlo), and voltage ripple Vhi-Vlo. No output capacitor."""
    e, r, l, lo, hi = 12, 3.4, 80e-6, 4.7, 5.3
    for volts in (True, False):
        c = resistive_buck(e, l, r, (lo+hi)/(2*r))
        expr, k = ("v(out)", 1) if volts else ("L.i", 1/r)
        law = hysteresis("h", expr, lo*k, hi*k, "q")
        period = (math.log((e-lo)/(e-hi)) + math.log(hi/lo))*l/r
        s = law.simulator(c, 1.3*period, steps=48, tol_event=1e-13*period)
        ss = s.steady_state_autonomous("h.lower", tol=1e-11, nsamp=48)
        check.near(ss.info["period"], period, scale=period, tol=1e-9)
        check.near(ss.extrema("v(out)"), [lo, hi], scale=hi-lo, tol=1e-9)


def test_constant_on_and_off_times_against_load(check):
    """Ton fixed: Vhi=E+(Vlo-E)exp(-R Ton/L), Toff=(L/R)ln(Vhi/Vlo).
    Toff fixed: Vlo=Vhi exp(-R Toff/L); recover Ton from the on-state exponential."""
    e, l, width = 9, 48e-6, 3e-6
    for r in (1.7, 3.1, 6.2):
        for on in (True, False):
            target = 3.5 if on else 5
            c = resistive_buck(e, l, r, (target+(0.5 if on else -0.5))/r)
            width_kw = dict(on_time=width) if on else dict(off_time=width)
            law = constant_time("ct", "v(out)", target, "q", **width_kw)
            if on:
                hi = e+(target-e)*math.exp(-r*width/l)
                period = width+l/r*math.log(hi/target)
            else:
                lo = target*math.exp(-r*width/l)
                period = width+l/r*math.log((e-lo)/(e-target))
            s = law.simulator(c, period, steps=48, tol_event=1e-13*period)
            ss = s.steady_state_autonomous("ct.start", tol=1e-11, nsamp=48)
            check.near(ss.info["period"], period, scale=period, tol=1e-9)
            pending = ss.info["pending"]
            check.equal([p[1:] for p in pending], [("q", int(not on))])
            check.near(pending[0][0], width, scale=period, tol=1e-9)


def test_phase_shift_bridge(check):
    """Two 50% bridge legs displaced by d*T give two opposite pulses, each d*T long."""
    t, vin = 2e-5, 9
    gates = ("ah", "al", "bh", "bl")
    for d in (0.07, 0.21, 0.43):
        c = P.Circuit()
        c.V("bus", "bus", "0", vin)
        for leg in "ab":
            c.SW(leg+"h", "bus", leg, 0, math.inf, leg+"h")
            c.SW(leg+"l", leg, "0", 0, math.inf, leg+"l")
        c.R("load", "a", "b", 7)
        law = phase_shift_bridge(c, "ps", t, d, gates=gates)
        ss = law.simulator(c, t, steps=48).steady_state(tol=1e-11, nsamp=40)
        check.near(ss.avg("load.v"), 0, scale=vin, tol=1e-9)
        check.near(ss.rms("load.v"), vin*math.sqrt(2*d), scale=vin, tol=1e-9)
        check.near([e["t"]/t for e in ss.switching("bh")], [d, d+0.5], tol=1e-9)


def test_voltage_oscillator_phase_and_frequency(check):
    """di/dt=+/-2 Kv V across a 1 A band. A step changes the remaining time at fixed phase."""
    kv = 30e3
    c = P.Circuit()
    c.V("V", "p", "0", 1)
    law = voltage_oscillator(c, "osc", "p", "0", hz_per_volt=kv, gate="q")
    s = law.simulator(c, 1/kv, steps=48)
    for v in (0.6, 1, 2.7):
        c.set("V", v)
        r = s.steady_state_autonomous("osc.lower", tol=1e-11, nsamp=24)
        check.near(r.info["period"]*kv*v, 1, tol=1e-9)
        check.near(r.avg("osc.phase.i"), 0.5, tol=1e-9)
    c.set("V", 1)
    t = 1/kv
    before = s.transient(0.2*t)
    c.set("V", 2)
    after = s.transient(0.8*t, t0=before.t1, x0=before.x1, key0=before.final_key,
                        gv0=before.final_gv, pending0=before.final_pending,
                        suppress0=before.final_suppress)
    check.near([e["t"]/t for e in after.switching("osc.px")], [0.35, 0.6], tol=1e-9)


def test_rectifier_turnoff_delay(check):
    """The unloaded LC current is -cos(t) A, rising at pi/2 and falling at 3*pi/2."""
    c = P.Circuit()
    monitor(c, "g")
    c.L("sense", "x", "0", 1, i0=-1)
    c.C("C", "x", "0", 1)
    delay = 0.17
    s = synchronous_rectifier("sr", "sense.i", "g", turnoff_delay=delay).simulator(c, 2*math.pi)
    tr = s.transient(2*math.pi)
    check.near([e["t"] for e in tr.switching("g")], [math.pi/2, 1.5*math.pi+delay], tol=1e-9)
    check.near(tr.avg("v(g)"), (math.pi+delay)/(2*math.pi), tol=1e-9)


if __name__ == "__main__":
    main(__name__)
