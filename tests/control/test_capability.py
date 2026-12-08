"""Small public-API experiments for CAPABILITY.md. Times are in seconds."""
from ._checks import main
import math
import pwlsim as P


def probe(gates=None):
    c = P.Circuit()
    c.C("C", "r", "0", 1)
    c.I("I", "0", "r", 1)
    c.V("V", "s", "0", 1)
    c.SW("S", "s", "q", 0, float("inf"), "q")
    c.R("R", "q", "0", 1)
    return P.Simulator(c, 1, {"q": 0} if gates is None else gates, steps=32)


def edges(check, result, expected):
    actual = result.switching("S")
    check.equal([e["new"] for e in actual], [v for t, v in expected])
    check.near([e["t"] for e in actual], [t for t, v in expected], tol=1e-11)


def test_schedule_edges_and_gate_memory(check):
    """v(r)=t. A clock edge latches high. The comparator resets before the scheduled fall."""
    s = probe({"q": [(0.875, 1.5)]})
    s.add_trigger("reset", "C.v", "q", 0, const=-0.25)
    r = s.transient(2.125)
    edges(check, r, [(0.25, 0), (0.875, 1), (1.5, 0), (1.875, 1)])
    # A constant-high schedule supplies the initial value and has no periodic rising edge.
    s = probe({"q": 1})
    s.add_trigger("reset", "C.v", "q", 0, const=-0.25)
    edges(check, s.transient(2.125), [(0.25, 0)])


def test_native_priority_and_short_pulses(check):
    """Two equal directed roots occur at t=1/4. Two distinct roots give a 1 ms pulse."""
    for values in ((0, 1), (1, 0)):
        s = probe()
        for i, value in enumerate(values):
            s.add_trigger(str(i), "C.v", "q", value, const=-0.25)
        check.near(s.transient(0.5).value("v(q)", "end"), values[-1], tol=1e-12)
    s = probe()
    s.add_trigger("set", "C.v", "q", 1, const=-0.2)
    s.add_trigger("reset", "C.v", "q", 0, const=-0.201)
    edges(check, s.transient(0.5), [(0.2, 1), (0.201, 0)])
    s = probe({"q": [(0.25, 0.5)]})
    edges(check, s.transient(0.6, pending0=[(0.25, "q", 0)]), [])


def test_edge_arming_and_clock_sampling(check):
    """An initially true predicate stays true on a rising ramp. An edge samples no analog value."""
    s = probe({"q": [(0.25, 0.5)]})
    s.add_trigger("already_high", "C.v", "q", 0, const=0.1)
    r = s.transient(0.75)
    edges(check, r, [(0.25, 1), (0.5, 0)])
    check.equal(s.state_names, ["C.v"])
    for expr, gate in [("C.v*C.v", "q"), ("q", "q"), ("C.v", "counter")]:
        try:
            s.add_trigger("invalid", expr, gate, 1)
        except P.PWLError:
            continue
        raise AssertionError(f"unexpected acceptance of {expr!r}, {gate!r}")


def test_transport_delay_and_restart(check):
    """A rising crossing at 0.125 with delay 0.5 remains queued across a later reset."""
    s = probe({"q": [(0, 0.25)]})
    s.add_trigger("set", {"C.v": 2, "1": -0.25}, "q", 1, delay=0.5)
    s.add_trigger("reset", "C.v", "q", 0, const=-0.2)
    first = s.transient(0.375)
    edges(check, first, [(0.2, 0)])
    check.equal([p[1:] for p in first.final_pending], [("q", 1)])
    check.near([p[0] for p in first.final_pending], [0.25], tol=1e-11)
    second = s.transient(0.875, t0=first.t1, x0=first.x1, key0=first.final_key,
                         gv0=first.final_gv, pending0=first.final_pending,
                         suppress0=first.final_suppress)
    edges(check, second, [(0.625, 1)])
    check.near(second.value("C.v", "end"), 0.875, tol=1e-12)


def buck_sink(period, gates):
    c = P.Circuit()
    c.V("E", "bus", "0", 3)
    c.V("B", "out", "0", 1)
    c.SW("S", "bus", "sw", 0, 1e6, "q")
    c.D("D", "0", "sw", 0, 0, 1e6)
    c.L("L", "sw", "out", 1, i0=1)
    return P.Simulator(c, period, gates, steps=32)


def test_driven_closed_orbit_and_sensitivity(check):
    """On/off slopes are +2, -1 A/s. Volt-seconds give D=1/3, valley=peak-2/3.
    An initial current perturbation shortens the on-time by delta_i/2, so mu=-1/2."""
    s = buck_sink(1, {"q": [(0, 0.9)]})
    s.add_trigger("limit", "L.i", "q", 0, const=-2)
    r = s.steady_state(tol=1e-11, nsamp=24)
    check.near(r.value("L.i"), 4/3, tol=1e-10)
    edges(check, r, [(0, 1), (1/3, 0)])
    end, jac, _ = s.period_map(r.x0)
    check.near(end, [4/3], tol=1e-10)
    check.near(jac, [[-0.5]], tol=1e-10)


def test_autonomous_hysteresis_and_both_directions(check):
    """Thresholds 1 and 2 A give rise time 1/2 s, fall time 1 s, mean 1.5 A."""
    s = buck_sink(1, {"q": 0})
    s.add_trigger("upper", "L.i", "q", 0, const=-2)
    s.add_trigger("lower", "L.i", "q", 1, direction=-1, const=-1)
    orbit = s.steady_state_autonomous("lower", x0={"L.i": 1.25}, gv0={"q": 1},
                                      t_max=3, tol=1e-11, nsamp=24)
    check.near(orbit.info["period"], 1.5, tol=1e-10)
    check.near(orbit.avg("L.i"), 1.5, tol=1e-10)
    s.add_trigger("middle", "L.i", "q", 1, direction=0, const=-1.5, delay=3)
    tr = s.transient(1.3, x0={"L.i": 1.25}, gv0={"q": 1})
    # Middle crossed after 0.125 s and after 0.375 + 0.5 s.
    check.near([p[0] for p in tr.final_pending], [3.125-1.3, 3.875-1.3], tol=1e-10)


def test_public_elements_and_transformer_loading(check):
    """A 1:2 ideal transformer reflects a 4 ohm load as 1 ohm into a unit source."""
    c = P.Circuit()
    for name in ("E", "F", "G", "H"):
        check.equal(hasattr(c, name), True)            # core controlled sources since G1 (tests/core/test_controlled_core.py)
    try:
        c.V("time", "p", "0", lambda t: t)
    except (TypeError, ValueError):
        pass
    else:
        raise AssertionError("independent voltage source accepted a function")
    c.V("V", "p", "0", 1)
    c.XF("X", [("p", "0", 1), ("s", "0", 2)])
    c.R("R", "s", "0", 4)
    r = P.ac_analysis(c, [100], {"V": 1})
    check.near(r.v("s"), [2], tol=1e-12)
    check.near(r.i("V"), [-1], tol=1e-12)


def test_comparator_fanout_and_discontinuous_input(check):
    """A set at 0.25 makes an algebraic voltage jump: v(a) steps from 0 to 1 V across the
    0.5 V threshold of the comparator 'jumped', which therefore fires at the jump itself
    (0.25). A separate RC crosses half of its final value at 0.25+RC*ln(2), which
    provides a continuous second guard."""
    c = P.Circuit()
    c.C("C", "r", "0", 1)
    c.I("bias", "0", "r", 1)
    c.V("logic", "s", "0", 1)
    for name in ("a", "jump", "smooth", "fan"):
        c.SW(name, "s", name, 0, math.inf, name)
        c.R(name+"load", name, "0", 1)
    c.R("Rf", "a", "f", 0.12)
    c.C("Cf", "f", "0", 1)
    s = P.Simulator(c, 1, dict.fromkeys(("a", "jump", "smooth", "fan"), 0), steps=40)
    s.add_trigger("first", "C.v", "a", 1, const=-0.25)
    s.add_trigger("also", "C.v", "fan", 1, const=-0.25)
    s.add_trigger("jumped", "v(a)", "jump", 1, const=-0.5)
    s.add_trigger("filtered", "Cf.v", "smooth", 1, const=-0.5)
    tr = s.transient(0.8)
    check.near([tr.switching(n)[0]["t"] for n in ("a", "fan", "smooth")],
               [0.25, 0.25, 0.25+0.12*math.log(2)], tol=1e-10)
    jump = tr.switching("jump")
    check.equal(len(jump), 1)
    check.near(jump[0]["t"], 0.25, tol=1e-10)


def test_transport_dead_time_on_reversing_request(check):
    """Transport at 0.2+0.1 survives the opposite request at 0.24; the low side
    turns on at 0.34. The resulting overlap lasts 0.16 s in a 0.50 s observation."""
    c = P.Circuit()
    c.C("C", "r", "0", 1)
    c.I("bias", "0", "r", 1)
    c.V("V", "s", "0", 1)
    for g in ("hi", "lo"):
        c.SW(g, "s", g, 0, math.inf, g)
        c.R(g+"load", g, "0", 1)
    s = P.Simulator(c, 1, {"hi": 0, "lo": 1}, steps=32)
    for name, at, g, bit, delay in (("lo_off", 0.2, "lo", 0, 0), ("hi_on", 0.2, "hi", 1, 0.1),
                                    ("hi_off", 0.24, "hi", 0, 0), ("lo_on", 0.24, "lo", 1, 0.1)):
        s.add_trigger(name, "C.v", g, bit, const=-at, delay=delay)
    tr = s.transient(0.5)
    check.near(tr.integral_prod("v(hi)", "v(lo)"), 0.16, tol=1e-10)


def test_autonomous_clock_schedule_experiment(check):
    """Free-running section integration ignores a scheduled probe edge. Driven
    transient has the 0.1..0.3 s pulse each second; the autonomous current orbit is 1.5 s."""
    base = buck_sink(1, {"q": 0})
    c = base.ckt
    c.SW("mark", "out", "mark", 0, math.inf, "mark")
    c.R("measure", "mark", "0", 1)
    s = P.Simulator(c, 1, {"q": 0, "mark": [(0.1, 0.3)]}, steps=32)
    s.add_trigger("up", "L.i", "q", 1, direction=-1, const=-1)
    s.add_trigger("down", "L.i", "q", 0, const=-2)
    seed = {"L.i": 1.25}
    tr = s.transient(1, x0=seed, gv0={"q": 1})
    ss = s.steady_state_autonomous("up", x0=seed, gv0={"q": 1}, t_max=3, nsamp=24)
    check.near(tr.avg("v(mark)"), 0.2, tol=1e-11)
    check.near(ss.info["period"], 1.5, tol=1e-10)
    check.near(ss.avg("v(mark)"), 0, tol=1e-11)


def test_native_pending_time_at_shooting_section(check):
    """Move the clock so the peak comparison has fired but its action has 1/16 s
    remaining at t=0. The physical peak is threshold+2*delay, the valley is peak-2/3."""
    td = 0.125
    phi = 1-(1/3-td)-td/2
    s = buck_sink(1, {"q": [(phi, phi+0.9)]})
    s.add_trigger("peak", "L.i", "q", 0, const=-2, delay=td)
    valley = 2+2*td-2/3
    x0 = valley+2*(1-phi)
    op = s.steady_state(x0={"L.i": x0+0.015}, gv0={"q": 1}, pending0=[(0.058, "q", 0)],
                        suppress0=["peak"], tol=1e-10, nsamp=24)
    check.near(op.value("L.i"), x0, tol=1e-9)
    check.equal([v[1:] for v in op.info["pending"]], [("q", 0)])
    check.near(op.info["pending"][0][0], td/2, tol=1e-9)
    tr = s.transient(1, x0=op.x0, key0=op.key0, gv0=op.info["gv0"],
                     pending0=op.info["pending"], suppress0=op.info["suppress"])
    check.near(tr.x1, [x0], tol=1e-9)
    # Without the queued off action the gate stays on until the scheduled fallback.
    # It rises again at phi. Both on intervals have slope +2 and the gap has slope -1.
    fallback = (phi+0.9) % 1
    without = x0+2*fallback - (phi-fallback) + 2*(1-phi)
    check.near(s.period_map(op.x0, jac=False)[0], [without], tol=1e-9)


if __name__ == "__main__":
    main(__name__)
