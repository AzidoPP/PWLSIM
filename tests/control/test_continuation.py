"""Independent operating points and failure semantics for continuation with digital state (core continuation)."""
from ._checks import main
import math
import numpy as np
from scipy.optimize import brentq
import pwlsim as P
from pwlx.control import constant_time, sampled_pwm
from ._power_reference import affine, close_pulse
from .test_modulation import monitor, resistive_buck
from ._bits import watch


def test_sampled_buck_through_load_line_and_dropout(check):
    """At fixed duty close the LC affine map. The unsaturated digital integrator (DiscretePID with tracking
    anti-windup) fixes the clock sample to 5 V, and the cycle mean equals Vin*d. In dropout d=0.82
    and the tracking integrator equals d-Kp*(reference-vsample).  Each requested point is reached by core
    continuation in one parameter at a time from the previous orbit.  Above a load of about 4.8 Ohm at 16 V the
    period-1 orbit is unstable (a complex pair just outside the unit circle, |mu| 1.00008 .. 1.002: the loop
    oscillates slowly), so the orbits are asked for with orbit='any'."""
    t, l, cap, target, kp, ki = 10e-6, 47e-6, 33e-6, 5., 0.03, 500.
    c = P.Circuit()
    c.V("line", "in", "0", 12)
    c.V("ref", "ref", "0", target)
    c.SW("high", "in", "sw", 0, math.inf, "hi")
    c.SW("low", "sw", "0", 0, math.inf, "lo")
    c.L("L", "sw", "out", l)
    c.C("C", "out", "0", cap)
    c.R("load", "out", "0", 4)
    c.Clock("clock", t)
    c.DiscretePID("pi", {"ref.v": 1, "C.v": -1}, "clock", ts=t, kp=kp, ki=ki, lower=0, upper=0.82,
                  antiwindup="track")
    sampled_pwm(c, "p", t, "pi.y0", "hi", clock="clock", complement="lo")
    sim = P.Simulator(c, t, {}, steps=40, tol_event=t*1e-13)
    names = list(sim.net.x_names)
    il, vc, ii = names.index("L.i"), names.index("C.v"), names.index("pi.x0")
    op = sim.steady_state(tol=2e-10, orbit="any")
    requested = [{"load": 2.6}, {"line": 16.}, {"load": 6.5, "line": 8.7},
                 {"line": 5.4}, {"line": 11., "load": 3.0}]
    current = {"line": 12., "load": 4.}
    cases = [(12., 4., op)]
    for point in requested:
        for param, value in point.items():
            op = sim.steady_state_continuation(param, value, start=current[param], x0=op.x0, key0=op.key0, orbit="any",
                                               tol=2e-10)
            current[param] = value
        cases.append((current["line"], current["load"], op))
    for vin, load, op in cases:
        a = np.array([[0., -1/l], [1/cap, -1/(load*cap)]])

        def fixed(d):
            on = affine(a, np.array([vin/l, 0.]), d*t)
            off = affine(a, np.zeros(2), (1-d)*t)
            return close_pulse(on, off)[0]
        d = 0.82 if fixed(0.82)[1] <= target else brentq(lambda u: fixed(u)[1]-target, 0, 0.82, xtol=2e-15)
        x = fixed(d)
        check.near(op.x0[[il, vc]], x, scale=[3., 5.], tol=1e-9)
        check.near(op.avg("C.v"), vin*d, scale=target, tol=1e-9)
        check.near(op.x0[ii], d-kp*(target-x[1]), tol=1e-9)
    check.equal((c["line"].val, c["load"].val), (11., 3.))


def test_autonomous_load_continuation(check):
    """The free constant-on-time section is warm-started through R changes (core continuation of the autonomous
    orbit). Period follows the RL exponential from the fixed lower voltage and fixed on-time at each endpoint."""
    l, e, target, width = 50e-6, 8., 3.1, 2.8e-6
    c = resistive_buck(e, l, 3, 0)
    ctl = constant_time("ct", "v(out)", target, "q", on_time=width)
    sim = ctl.simulator(c, 7e-6, steps=40, tol_event=1e-18)
    orbit = sim.steady_state_autonomous("ct.start", x0={"L.i": 1.2}, t_max=120e-6, tol=1e-11)
    previous = 3.
    for r in (1.8, 4.5, 7.2):
        orbit = sim.steady_state_continuation("load", r, start=previous, x0=orbit.x0, section="ct.start",
                                              gv0=orbit.info["gv0"], pending0=orbit.info["pending"], tol=1e-11)
        previous = r
        hi = e+(target-e)*math.exp(-width*r/l)
        expected = width+l/r*math.log(hi/target)
        check.near(orbit.info["period"], expected, scale=expected, tol=1e-9)
        check.near(orbit.x0[0], target/r, tol=1e-9)


def test_failed_continuation_restores_start(check):
    """Below a brownout threshold the pulse-enable bit alternates each clock (a T flip-flop enabled by the
    brownout comparator, cleared above it).  The one-clock branch cannot close at the low line, and the
    continuation restores the starting line value."""
    c = P.Circuit()
    watch(c, "q")
    c.V("line", "bus", "0", 1.5)
    c.R("bleed", "bus", "0", 1)
    c.Clock("clk", 1)
    c.Comparator("low", 0.8, "line.v")
    c.Logic("high", "not", ["low"])
    c.FlipFlop("q", "t", "clk", t="low", reset="high")
    sim = P.Simulator(c, 1, {})
    initial = sim.steady_state()
    check.near(initial.avg("v(q)"), 0, tol=1e-12)
    try:
        sim.steady_state_continuation("line", 0.5, start=1.5, x0=initial.x0, max_halvings=1, max_iter=4)
    except (P.ConvergenceError, P.StructureError):
        pass
    else:
        raise AssertionError("accepted a one-clock solution in alternating brownout")
    check.equal(c["line"].val, 1.5)


if __name__ == "__main__":
    main(__name__)
