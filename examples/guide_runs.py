"""Runs: transient and continued transient, periodic steady state (cold and warm start, continuation in a parameter),
an autonomous orbit (free-running oscillator) and a subharmonic orbit (period-2 peak-current-mode buck).

usage: python -B guide_runs.py"""
import math

import pwlsim as P


def check(name, value, expected, rtol=1e-9):
    assert abs(value - expected) <= rtol * max(abs(expected), 1e-30), (name, value, expected)
    print("PASS %-26s %.9g (expected %.9g)" % (name, value, expected))


def transient_runs():
    c = P.Circuit("RC step")
    c.V("Vs", "in", "0", 5.0)
    c.R("R1", "in", "out", 1e3)
    c.C("C1", "out", "0", 1e-6, v0=1.0)              # initial voltage 1 V
    sim = P.Simulator(c, 1e-3, precision='required')  # T = 1 ms: the period only sets the sampling grid and the
    r = sim.transient(2e-3, nsamp=100)               # period of recorded gates; nsamp = samples per period T
    check("RC transient v(out)", r.value("v(out)", "end"), 5.0 - 4.0 * math.exp(-2.0))
    t, v = r.samples("v(out)")
    assert len(t) == 200 and t[0] == 0.0, len(t)             # k T / nsamp for k = 0 .. 199: the end instant is not a sample
    # x0 overrides the initial state: a dict {state name: value} or a vector in sim.state_names order
    r0 = sim.transient(1e-3, x0={"C1.v": 3.0})
    check("x0 as a dict", r0.value("v(out)", "end"), 5.0 - 2.0 * math.exp(-1.0))
    # a continued run: hand over the end state and the discrete state, get the same trajectory as one long run
    a = sim.transient(1e-3)
    b = sim.transient(2e-3, t0=1e-3, x0=a.x1, key0=a.final_key, gv0=a.final_gv, pending0=a.final_pending,
                      suppress0=a.final_suppress)
    check("continued run == one run", b.x1[0], r.x1[0], rtol=1e-12)


def buck(T=20e-6, D=0.4):
    c = P.Circuit("buck")
    c.V("Vin", "in", "0", 12.0)
    c.SW("Sh", "in", "sw", 0.01, P.INF, gate="hi")
    c.SW("Sl", "sw", "0", 0.01, P.INF, gate="lo")
    c.L("L1", "sw", "out", 100e-6)
    c.C("C1", "out", "0", 10e-6)
    c.R("RL", "out", "0", 4.0)
    return P.Simulator(c, T, {"hi": [(0.0, D * T)], "lo": [(D * T, T)]}, precision='required')


def steady_states():
    sim = buck()
    r = sim.steady_state()                           # cold start: n_init plain periods, then Newton on the period map
    exact = 0.4 * 12.0 * 4.0 / 4.01
    check("buck steady state", r.avg("v(out)"), exact)
    print("PASS %-26s iterations %d, stability %s, largest multiplier %.6f" % (
        "orbit information", r.info["iterations"], r.info["floquet"]["stability"], r.info["floquet"]["mu_max"]))
    assert r.info["floquet"]["stability"] == "stable"
    # warm start: the previous orbit's start state and configuration; a changed parameter moves the orbit a little
    sim.ckt.set("RL", 3.5)
    w = sim.steady_state(x0=r.x0, key0=r.key_start)
    check("warm start, RL = 3.5", w.avg("v(out)"), 0.4 * 12.0 * 3.5 / 3.51)
    # continuation in a circuit parameter: march from a start value to the target, every step from the last orbit
    sim.ckt.set("RL", 4.0)
    z = P.continuation(sim, "RL", 1.0, start=4.0, x0=r.x0, key0=r.key_start)
    check("continuation to RL = 1", z.avg("v(out)"), 0.4 * 12.0 * 1.0 / 1.01)
    assert sim.ckt["RL"].val == 1.0                  # the parameter stays at the target
    # steady_state(homotopy=name): the same march, started automatically when the direct solve fails
    sim.ckt.set("RL", 4.0)
    h = sim.steady_state(homotopy="RL")
    check("homotopy argument", h.avg("v(out)"), exact)


def autonomous_orbit():
    """an astable RC oscillator: no time-based gating, a trigger flips the charge and discharge switches"""
    c = P.Circuit("astable")
    c.V("Vdd", "dd", "0", 5.0)
    c.SW("Sc", "dd", "m", 0.0, P.INF, gate="gc")      # charge path through R1
    c.R("R1", "m", "a", 1e3)
    c.C("C1", "a", "0", 1e-6)
    c.R("R2", "a", "n", 1e3)
    c.SW("Sd", "n", "0", 0.0, P.INF, gate="gd")       # discharge path through R2
    # constant initial gate values; the triggers take over
    sim = P.Simulator(c, 1e-3, {"gc": 1, "gd": 0}, precision='required')
    sim.add_trigger("hi_c", "v(a)", "gc", 0, direction=+1, const=-3.0)   # v(a) rises through 3 V: charge off
    sim.add_trigger("hi_d", "v(a)", "gd", 1, direction=+1, const=-3.0)   #                          discharge on
    sim.add_trigger("lo_c", "v(a)", "gc", 1, direction=-1, const=-1.0)   # v(a) falls through 1 V: charge on
    sim.add_trigger("lo_d", "v(a)", "gd", 0, direction=-1, const=-1.0)   #                          discharge off
    # the orbit starts right after the 'hi_c' trigger fired and ends when it fires again
    r = sim.steady_state_autonomous("hi_c", x0={"C1.v": 3.0}, tol=1e-11)
    # charge 1 V -> 3 V toward 5 V takes RC ln 2, discharge 3 V -> 1 V toward 0 takes RC ln 3
    check("autonomous period", r.info["period"], 1e-3 * math.log(6.0), rtol=1e-9)
    check("period is the span", r.span, r.info["period"], rtol=1e-15)


def subharmonic_orbit():
    """peak-current-mode buck at duty > 1/2: the period-1 orbit is unstable, the circuit settles on period 2"""
    Vin, Vo, L, T, Ipk = 48.0, 30.0, 10e-6, 5e-6, 6.0
    c = P.Circuit("peak current mode")
    c.V("Vin", "in", "0", Vin)
    c.SW("S", "in", "sw", 0.0, P.INF, gate="g")
    c.D("D", "0", "sw", 0.5, 0.0, P.INF)
    c.L("L", "sw", "o", L)
    c.V("Vo", "o", "0", Vo)
    sim = P.Simulator(c, T, {"g": [(0.0, 0.95 * T)]}, precision='required')
    sim.add_trigger("peak", "L.i", "g", 0, direction=+1, const=-Ipk)
    r = sim.steady_state()                           # no nper: the attractor is returned
    check("attractor span", r.span, 2.0 * T, rtol=1e-12)
    assert r.info["attractor"]["kind"] == "period-2"
    u = sim.steady_state(orbit="any")                # the unstable period-1 orbit, whatever its stability
    m1, m2 = (Vin - Vo) / L, (Vo + 0.5) / L
    check("unstable multiplier", u.info["floquet"]["mu_max"], m2 / m1, rtol=1e-9)
    assert u.info["floquet"]["stability"] == "unstable"
    try:
        sim.steady_state(nper=1, attractor=False)     # asked for the stable period-1 orbit: there is none
    except P.UnstableOrbitError as err:
        print("PASS %-26s UnstableOrbitError, subharmonic = %s" % ("no stable period-1 orbit", err.subharmonic))
        assert err.subharmonic == 2
    else:
        raise AssertionError("expected UnstableOrbitError")


def main():
    transient_runs()
    steady_states()
    autonomous_orbit()
    subharmonic_orbit()


if __name__ == "__main__":
    main()
