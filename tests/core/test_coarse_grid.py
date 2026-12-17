"""The coarse grid of an interval (integrate.choose_stride, C++ choose_stride): once the lightly damped fast mode that
sets the base step has decayed below the guards' event tolerances, a run that does not record steps on 2^j base steps.

A buck converter whose switch node rings with a parasitic loop (1 nH, 1 nF, 1 Ohm: 160 MHz, decaying in about 50 ns)
has a base step of 0.26 ns over a 10 us period.  The orbit's record (base grid) and the period map from its start
(coarse grid) give the same end state and the same events; the C++ core takes far fewer grid steps for the map."""
import math
import numpy as np
import pwlsim as P
from tests.support.bars import assert_agree


def converter(be):
    c = P.Circuit()
    c.V("vin", "in", 0, 24.)
    c.L("lp", "in", "a", 1e-9)
    c.SW("s", "a", "x", 1e-3, 1e6, "g")
    c.C("cp", "x", "m", 1e-9)
    c.R("rp", "m", 0, 1.)
    c.D("d", 0, "x", 0.7, 10e-3, math.inf)
    c.L("l", "x", "o", 22e-6)
    c.C("co", "o", 0, 47e-6)
    c.R("rl", "o", 0, 3.)
    return P.Simulator(c, 10e-6, {"g": [(0., 4e-6)]}, backend=be)


def test_coarse_grid(be):
    sim = converter(be)
    res = sim.steady_state(nsamp=50)
    assert res.info["floquet"]["stability"] == "stable"
    epp = res.info["events_per_period"]
    n0 = sim.stats["n_events"]
    if be == "cpp":
        import pwlsim._cpp_backend as CB
        CB.cpp_timers(enable=True, reset=True)
    x1 = sim.period_map(res.x0, key0=res.key0, jac=False)[0]
    events = sim.stats["n_events"] - n0
    assert events == epp, (events, epp)
    assert_agree(x1, res.x1, "end state of the period map (coarse grid) against the record (base grid)")
    assert_agree(x1, res.x0, "periodicity on the coarse grid")
    if be == "cpp":
        steps = CB.cpp_timers()["interval.base_steps"][0]
        CB.cpp_timers(enable=False, reset=True)
        base = 10e-6 / (math.pi / (12.0 * 2.0 * math.pi * 1.0 / (2.0 * math.pi * math.sqrt(1e-9 * 1e-9))))
        assert steps < base / 8, (steps, base)
    return epp


if __name__ == "__main__":
    for backend in ("python", "cpp"):
        e = test_coarse_grid(backend)
        print("PASS", backend, "coarse grid of a ringing switch node: %d events per period, record and map agree" % e)
