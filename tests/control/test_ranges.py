"""Physical scale, phase, cancellation and carrier endpoint checks."""
from ._checks import main
from decimal import Decimal, localcontext
import math
import numpy as np
import pwlsim as P
from pwlx.control import (Compensator, Crossing, GateControl, compensate, current_mode, linear, voltage_pwm)
from .test_modulation import monitor, sink_plant


def test_pwm_frequency_phase_and_dc_baseline(check):
    """Across three decades of clock period, the area is (Vcmd-lo)/(hi-lo).
    Use the represented voltage difference, including the spacing of floats near a large DC baseline."""
    for j, t in enumerate((50e-9, 8e-6, 0.5e-3)):
        for i, edge in enumerate(("trailing", "leading", "double")):
            for k, nominal in enumerate((0.0023, 0.49, 0.9977)):
                phase = (-1.37, 0.287, 2.83)[(i+j+k) % 3]*t
                lo, hi = 1e9, 1e9+3.7
                command = lo+(hi-lo)*nominal
                c = P.Circuit()
                monitor(c, "q")
                ctl = voltage_pwm(c, "p", t, command, "q", low=lo, high=hi, edge=edge, phase=phase)
                ss = ctl.simulator(c, t, steps=40, tol_event=t*1e-13).steady_state(tol=1e-10, nsamp=19)
                d = (command-lo)/(hi-lo)
                check.near(ss.avg("v(q)"), d, tol=1e-9)
                ss_edges = ss.switching("q")
                check.equal(sorted(e["new"] for e in ss_edges), [0, 1])
                start, stop = {"trailing": (0, d), "leading": (1-d, 1),
                               "double": ((1-d)/2, (1+d)/2)}[edge]
                for bit, frac in ((0, stop), (1, start)):
                    tm, = [e["t"]/t for e in ss_edges if e["new"] == bit]
                    check.near(tm, (phase/t+frac) % 1, tol=1e-9)


def test_peak_and_valley_without_fallback_edge(check):
    """A clock-only assignment must reassert each cycle without fabricating a maximum-interval edge.
    Peak and valley sampled slopes remain (ma-mdown)/(ma+mup) and (ma-mup)/(ma+mdown)."""
    t, d = 9e-6, 0.41
    for mode in ("peak", "valley"):
        for artificial in (0., 0.5):
            c, m1, m2 = sink_plant(t, d)
            ma = artificial*m2
            cmd = 3+(m1+ma)*d*t if mode == "peak" else 3-(m2+ma)*(1-d)*t
            s = current_mode(c, "law", t, "L.i", cmd, "q", mode=mode, slope=ma).simulator(
                c, t, steps=48, tol_event=t*1e-13)
            op = s.steady_state(orbit="any", x0={"L.i": 3.03}, tol=1e-10, nsamp=25)
            check.near(op.value("L.i"), 3, tol=1e-9)
            trip = [e["t"]/t for e in op.switching("S") if e["new"] == int(mode == "valley")]
            check.near(trip, [d if mode == "peak" else 1-d], tol=1e-9)
            i = s.state_names.index("L.i")
            jac = s.period_map(op.x0)[1]
            mu = (ma-m2)/(m1+ma) if mode == "peak" else (ma-m1)/(m2+ma)
            check.near(jac[i, i], mu, tol=1e-9)
        c = P.Circuit()
        monitor(c, "q")
        ctl = current_mode(c, "p", t, 0., 2 if mode == "peak" else -2, "q", mode=mode)
        tr = ctl.simulator(c, t, steps=32).transient(3*t, nsamp=5)
        check.near(tr.avg("v(q)"), int(mode == "peak"), tol=1e-10)


def test_nearly_coincident_compensator_poles(check):
    """Compare highly cancelling step residues at poles separated by 1e-9 relative
    with 60-digit decimal arithmetic. Equal pole/zero pairs give a pure integrator."""
    t = 0.004
    for zeros, poles in (((65., 210.), (530., 530.*(1+1e-9))), ((90., 530.), (530., 90.))):
        spec = Compensator(120, zeros, poles)
        c = P.Circuit()
        c.V("in", "p", "0", 1)
        expr = compensate(c, "amp", "p", "0", spec, resistance=3700, integrator_inductance=3)
        ts, y = P.Simulator(c, t, steps=40).transient(t, nsamp=35).samples(expr)
        with localcontext() as ctx:
            ctx.prec = 60
            w = Decimal.from_float(2*math.pi)
            z = [1/(w*Decimal.from_float(f)) for f in zeros]
            p = [1/(w*Decimal.from_float(f)) for f in poles]
            expected = []
            for time in ts:
                h = Decimal.from_float(float(time))
                val = h+sum(z)-sum(p)
                for i, tau in enumerate(p):
                    res = tau*(1-z[0]/tau)*(1-z[1]/tau)/(1-p[1-i]/tau)
                    val += res*(-h/tau).exp()
                expected.append(float(120*val))
        check.near(y, expected, scale=max(abs(y)), tol=1e-10)


def test_signal_pairs_and_owned_gate_descriptions(check):
    """The specified weights yield (2+1)*v/2+2*3.5-0.5; the independently
    specified threshold at 1/4 stays attached to its own controller."""
    c = P.Circuit()
    c.C("C", "u", "0", 1)
    c.I("rate", "0", "u", 1)
    monitor(c, "q")
    source = {"C.v": 1, "1": -0.25}
    schedule = {"q": 0}
    ctl = GateControl(schedule, (Crossing("trip", source, "q", 1),))
    source["1"], schedule["q"] = -0.8, 1
    r = ctl.simulator(c, 1, steps=32).transient(0.75)
    check.near([e["t"] for e in r.switching("q")], [0.25], tol=1e-11)
    readout = linear((0.5, [("C.v", 2), ("C.v", 1), ("1", -1)]), (2, 3.5))
    check.near(r.value(readout, "end"), 1.5*0.75+6.5, tol=1e-12)
    c.R("p.carrier.b.return", "a", "0", 1)
    n = len(c.elements)
    for gate, dead in (("x", -0.1), ("p.carrier.a", 0), ("q", 0)):
        try:
            voltage_pwm(c, "p", 1., 0.4, gate, dead_time=dead)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid or colliding carrier accepted")
        check.equal(len(c.elements), n)


if __name__ == "__main__":
    main(__name__)
