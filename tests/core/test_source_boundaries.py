"""Source schedules, terminal events and extrema on one linear interval."""
import math

import numpy as np
import pwlsim as P


def test_delayed_pulse(be):
    # Exact RC response to a segment u(t) = u0 + slope*t.
    tau = 1e-4
    rise = 1e-6
    stop = 3.33333e-4
    drive = P.Pulse(0., 5., 1e-5, rise, rise, 3e-5, tau)
    gen = drive.gens[0]
    for k in range(4):
        edge = 1e-5 + k*tau
        assert gen.next_event(edge, 1e-13)[0] == edge + rise
    c = P.Circuit()
    c.V("v", "a", 0, drive)
    c.R("r", "a", "b", 1e3)
    c.C("c", "b", 0, 1e-7)
    r = P.Simulator(c, tau, backend=be).transient(stop)
    t, y = 1e-5, 0.
    while t < stop:
        for width, u, slope in ((rise, 0., 5./rise), (3e-5, 5., 0.), (rise, 5., -5./rise),
                                (tau - 3e-5 - 2*rise, 0., 0.)):
            dt = min(width, stop-t)
            y += slope*dt - (u-y-slope*tau)*math.expm1(-dt/tau)
            t += dt
            if t >= stop:
                break
    np.testing.assert_allclose(r.value("c.v", "end"), y, rtol=1e-12)


def test_terminal_knot(be):
    end = 1e-6 + 1e-15
    c = P.Circuit()
    c.V("v", "a", 0, P.PWL([0, 1e-6, end, 2e-6], [0, 1, 0, 0]))
    c.R("r", "a", "b", 1e3)
    c.C("c", "b", 0, 1e-9)
    r = P.Simulator(c, 2e-6, backend=be).transient(end)
    assert r.value("v.v", "end") == 0.
    # The two close knots form one scheduled instant at the first knot.
    y = math.exp(-1.) * math.exp(-(end-1e-6)/1e-6)
    np.testing.assert_allclose(r.value("c.v", "end"), y, rtol=1e-12)


def test_terminal_trigger(be):
    c = P.Circuit()
    c.V("v", "x", 0, 1.)
    c.SW("s", "x", 0, 0., math.inf, "g")
    c.I("j", 0, "y", 1.)
    c.C("c", "y", 0, 1.)
    s = P.Simulator(c, 2., {"g": 0}, backend=be)
    s.add_trigger("edge", "v(y)", "g", 1, const=-1.)
    before = s.transient(.5)
    assert not before.final_gv[0]
    np.testing.assert_allclose(before.value("v(y)", "end"), .5, rtol=1e-12)
    for end in (1., 1.5):
        with np.testing.assert_raises(P.SingularConfigError):
            s.transient(end)


def test_comparator_at_knot(be):
    c = P.Circuit()
    c.V("v", "p", 0, P.Steps([.5], [4.8], initial=1.))
    c.SW("s", "p", "x", 0., math.inf, "q")
    c.R("r", "x", 0, 1.)
    c.Comparator("pk", "s.i", 2.8)
    c.Logic("q", "not", ["pk"])
    s = P.Simulator(c, 1., backend=be)
    first = s.transient(.5)
    for kw in ({}, dict(t0=.5, x0=first.x1, key0=first.final_key,
                        gv0=first.final_gv, pending0=first.final_pending, suppress0=first.final_suppress)):
        with np.testing.assert_raises_regex(P.ChatteringError, "pk"):
            s.transient(.7, **kw)


def test_comparator_cycle(be):
    c = P.Circuit()
    c.V("v", "p", 0, 5.)
    for leg, other in ("12", "21"):
        c.SW("s"+leg, "p", "x"+leg, 0., math.inf, "q"+leg)
        c.R("r"+leg, "x"+leg, 0, 1.)
        c.Comparator("pk"+leg, "s"+other+".i", 2.8)
        c.Logic("inv"+leg, "not", ["pk"+leg])
        c.Logic("q"+leg, "and", ["en", "inv"+leg])
    sim = P.Simulator(c, 1., {"en": [(.1, .9)]}, backend=be)
    with np.testing.assert_raises_regex(P.ChatteringError, r"pk1.*pk2"):
        sim.transient(.2)


def test_armed_across_an_event(be):
    # A trigger that is armed before an instant and lands within rounding below its threshold stays armed: v(m) steps from 0
    # to 1 V - 2^-53 V and rises towards 1 V + 5e-8 V with .1 s, less than an unarmed trigger has to rise.  It crosses 1 V
    # .1 s ln(1 + 2^-53 / 5e-8) = 2e-10 s after the instant: a state event (v(x) = 2 - 1.8 e^(-2 t) reaches 1 V) or an edge.
    for event, gate in ((math.log(1.8) / 2., 0), (.25, [(.25, .9)])):
        c = P.Circuit()
        c.V("v1", "a", 0, 2.)
        c.R("r1", "a", "x", 1.)
        c.C("c1", "x", 0, .5, v0=.2)
        c.V("v2", "b", 0, 1. + 5e-8)
        c.SW("s2", "b", "d", 0., math.inf, "g")
        c.R("r2", "d", "y", 1.)
        c.C("c2", "y", 0, .1, v0=1. - 2.**-53)
        c.SW("s1", "y", "m", 0., math.inf, "g")
        c.R("rm", "m", 0, 1e20)
        c.SW("s3", "a", "n", 0., math.inf, "h")
        c.R("rn", "n", 0, 1.)
        s = P.Simulator(c, 1., {"g": gate, "h": 0}, backend=be)
        if not gate:
            s.add_trigger("start", "v(x)", "g", 1, const=-1.)
        s.add_trigger("up", "v(m)", "h", 1, const=-1.)
        times = [e["t"] for e in s.transient(.8).events if ("trigger", "up") in e["triggered"]]
        assert len(times) == 1
        np.testing.assert_allclose(times, event, rtol=0, atol=1e-9)


def test_armed_across_a_comparator_read_again(be):
    # The same landing at an instant at which a comparator is read again from its input: it limits the current of the switch
    # it opens (10 V on 1 H from 0 s: 2.5 A at .25 s), which is 0 after that.  The switches onto m close with the opening.
    c = P.Circuit()
    c.V("vin", "in", 0, 10.)
    c.SW("s1", "in", "sw", 0., math.inf, "q")
    c.D("d1", 0, "sw", 0., 0., math.inf)
    c.L("l1", "sw", 0, 1.)
    c.Clock("ck", 1., duty=.1)
    c.Comparator("pk", "s1.i", 2.5)
    c.Latch("q", "ck", "pk", dominant="reset")
    c.Logic("off", "not", ["q"])
    c.V("v2", "b", 0, 1. + 5e-8)
    c.SW("s2", "b", "d", 0., math.inf, "off")
    c.R("r2", "d", "y", 1.)
    c.C("c2", "y", 0, .1, v0=1. - 2.**-53)
    c.SW("s3", "y", "m", 0., math.inf, "off")
    c.R("rm", "m", 0, 1e20)
    c.SW("s4", "b", "n", 0., math.inf, "h")
    c.R("rn", "n", 0, 1.)
    s = P.Simulator(c, 1., {"h": 0}, backend=be)
    s.add_trigger("up", "v(m)", "h", 1, const=-1.)
    r = s.transient(.8)
    assert not dict(zip(s.net.gate_names, r.final_gv))["pk"]
    times = [e["t"] for e in r.events if ("trigger", "up") in e["triggered"]]
    assert len(times) == 1
    np.testing.assert_allclose(times, .25, rtol=0, atol=1e-9)


def test_crossing_by_a_comparator_read_again(be):
    # The limit pk of the current of the switch it opens is high for no time: s2 closes with "neither the switch nor the
    # limit", after pk is read again, and steps v(m) from 0 to 2 V over the threshold of the trigger.  It fires at that
    # instant, as it does 1 ns later where pk has a delay of 1 ns.
    for delay in (0., 1e-9):
        c = P.Circuit()
        c.V("vin", "in", 0, 10.)
        c.SW("s1", "in", "sw", 0., math.inf, "q")
        c.D("d1", 0, "sw", 0., 0., math.inf)
        c.L("l1", "sw", 0, 1.)
        c.Clock("ck", 1., duty=.1)
        c.Comparator("pk", "s1.i", 2.5, delay=delay)
        c.Latch("q", "ck", "pk", dominant="reset")
        c.Logic("off", "nor", ["q", "pk"])
        c.V("v2", "b", 0, 2.)
        c.SW("s2", "b", "m", 0., math.inf, "off")
        c.R("rm", "m", 0, 1.)
        c.SW("s3", "b", "n", 0., math.inf, "h")
        c.R("rn", "n", 0, 1.)
        s = P.Simulator(c, 1., {"h": 0}, backend=be)
        s.add_trigger("up", "v(m)", "h", 1, const=-1.)
        r = s.transient(.8, gv0={"ck": 1, "q": 1, "pk": 0, "off": 0, "h": 0})
        times = [e["t"] for e in r.events if ("trigger", "up") in e["triggered"]]
        assert len(times) == 1
        np.testing.assert_allclose(times, .25 + 2*delay, rtol=1e-12)
        assert dict(zip(s.net.gate_names, r.final_gv)) == {"ck": 0, "q": 0, "pk": 0, "off": 1, "h": 1}


def test_write_against_the_input(be):
    # a comparator with a delay of .2 s whose input is low throughout; the run is given its bit 0 and a write of 1 at .1 s.
    # The write acts, the input contradicts it, and the bit is back at the level of the input one delay later: C charges from
    # .1 s to .3 s through R2 and discharges through R + R2 before and after.
    c = P.Circuit()
    c.V("vi", "i", 0, 0.)
    c.Comparator("cp", "v(i)", .5, delay=.2)
    c.V("v", "a", 0, 1.)
    c.SW("s", "a", "y", 0., math.inf, "cp")
    c.R("r", "y", 0, 1.)
    c.R("r2", "y", "z", 1.)
    c.C("c", "z", 0, 1.)
    r = P.Simulator(c, 1., backend=be).transient(1., x0=[.5], gv0={"cp": 0}, pending0=[(.1, "cp", 1)])
    assert [round(e["t"], 12) for e in r.events if e["changes"]] == [.1, .3]
    y = .5*math.exp(-.05)
    y = (1. + (y - 1.)*math.exp(-.2)) * math.exp(-.35)
    np.testing.assert_allclose(r.value("c.v", "end"), y, rtol=1e-12)


def test_reset_released_by_the_clock_edge(be):
    # g closes s1, which pulls the input of the comparator cp from 5 V to 0, and clocks a flip-flop that cp holds in reset.  The
    # network has no delay: cp is low at the instant of the edge and the flip-flop, whose smallest delay is long against
    # that, takes its data.  With a capacitor at the input cp falls after the edge, and the edge is lost.  Neither depends on the
    # way g rises (an edge, a trigger) or on an unrelated source that steps at the same time.
    for kind in ("edge", "trigger"):
        for step in (False, True):
            for delay, cap, q in ((0., 0., 1), (1e-6, 0., 1), (0., 1e-12, 0)):
                c = P.Circuit()
                c.V("v", "in", 0, 5.)
                c.R("r1", "in", "x", 1e3)
                c.R("r2", "x", 0, 1e6)
                c.SW("s1", "x", 0, 1., math.inf, "g")
                if cap:
                    c.C("cx", "x", 0, cap)
                c.Comparator("cp", "v(x)", 2.5)
                c.FlipFlop("q", "d", "g", d="one", reset="cp", delay=delay)
                c.V("w", "b", 0, P.Steps([.5], [2.], initial=1.) if step else 1.)
                c.SW("s2", "b", "y", 0., math.inf, "q")
                c.R("ry", "y", 0, 1.)
                c.V("ramp", "ra", 0, P.PWL([0., 1.], [0., 1.]))
                c.R("rr", "ra", 0, 1.)
                s = P.Simulator(c, 1., {"one": 1, "g": [(.5, .9)] if kind == "edge" else 0}, backend=be)
                if kind == "trigger":
                    s.add_trigger("up", "v(ra)", "g", 1, const=-.5)
                bits = dict(zip(s.net.gate_names, s.transient(.7).final_gv))
                assert (bits["q"], bits["cp"]) == (q, 0), (kind, step, delay, cap, bits)


def test_change_over(be):
    # The load goes from 4 V to 10 V, or back, by two switches at one instant, the second driven by the inverse of the first
    # gate or by a node with a state.  Between them there is no network: both closed is a loop of the sources, both open
    # interrupts the inductor.  A register clocked there, or an unrelated source that steps, changes nothing.
    for inverse in (True, False):
        for rise in (True, False):
            ends = []
            for extra in (None, "register", "source"):
                c = P.Circuit()
                c.V("v1", "p", 0, 10.)
                c.V("v2", "q", 0, 4.)
                c.SW("s1", "p", "m", 0., math.inf, "g")
                c.SW("s2", "q", "m", 0., math.inf, "n")
                gates = {"g": [(.5, .75)] if rise else [(0., .5)]}
                if inverse:
                    c.Logic("n", "not", ["g"])
                elif rise:
                    c.Latch("n", "set", "g", init=1)
                    gates["set"] = 0
                else:
                    c.FlipFlop("n", "d", "g", d="one", edge="fall")
                    gates["one"] = 1
                c.L("l", "m", "o", .1)
                c.C("c", "o", 0, .1)
                c.R("r", "o", 0, 10.)
                c.Comparator("cc", "v(m)", 5.)
                c.Counter("count", "cc", 2, edge="both")
                if extra == "register":
                    c.ZOH("h", "v(o)", "g", edge="both")
                if extra == "source":
                    c.V("w", "w", 0, P.Steps([.5], [2.], initial=1.))
                    c.R("rw", "w", 0, 1.)
                s = P.Simulator(c, 1., gates, backend=be)
                r = s.transient(.7)
                bits = dict(zip(s.net.gate_names, r.final_gv))
                # cc changes once, at the change-over (and at the start where the first edge raises it)
                assert bits["count.b0"] + 2*bits["count.b1"] == (1 if rise else 2), (inverse, rise, extra, bits)
                ends.append([r.value("v(o)", "end"), r.value("l.i", "end")])
            np.testing.assert_allclose(ends[1:], [ends[0]]*2, rtol=1e-12)


def test_two_stationary_points(be):
    # y'(t) = (t - .1)(t - .9), positive at both ends.
    c = P.Circuit()
    c.V("v", "x", 0, P.PiecewisePoly([0.], [[0., .09, -1., 2.]]))
    c.R("r", "x", 0, 1.)
    pk = P.Simulator(c, 1., backend=be).transient(1., nsamp=2).peak("v(x)", exact=True)
    for label, t in (("max", .1), ("min", .9)):
        np.testing.assert_allclose(pk["t_"+label], t, rtol=1e-12)
        np.testing.assert_allclose(pk[label], .09*t - t*t/2 + t**3/3, rtol=1e-12)


def test_hidden_pair_of_a_rotation(be):
    # y = a t + sin(theta), theta = w t + theta0 over one eighth of a turn (one extrema-mesh cell): y' = a + w cos(theta)
    # is positive at both ends of the cell and negative between cos(theta) = -a / w on either side of pi.
    w = 2.0 * math.pi
    a = 0.97 * w
    theta0 = math.pi + 0.3 - math.pi / 4.0
    c = P.Circuit()
    c.V("ramp", "x", "y", P.PiecewisePoly([0.], [[0., a]]))
    c.V("turn", "y", 0, P.Sine(1.0, 1.0, phase=math.degrees(theta0)))
    c.R("r", "x", 0, 1.)
    pk = P.Simulator(c, 1., backend=be).transient((math.pi / 4.0) / w, nsamp=2).peak("v(x)", exact=True)
    for label, theta in (("max", math.pi - math.acos(a / w)), ("min", math.pi + math.acos(a / w))):
        t = (theta - theta0) / w
        np.testing.assert_allclose(pk["t_" + label], t, rtol=1e-12)
        np.testing.assert_allclose(pk[label], a * t + math.sin(theta), rtol=1e-12)


if __name__ == "__main__":
    for backend in ("python", "cpp"):
        for test in (test_delayed_pulse, test_terminal_knot, test_terminal_trigger,
                     test_comparator_at_knot, test_comparator_cycle, test_armed_across_an_event,
                     test_armed_across_a_comparator_read_again, test_crossing_by_a_comparator_read_again,
                     test_write_against_the_input, test_reset_released_by_the_clock_edge, test_change_over,
                     test_two_stationary_points, test_hidden_pair_of_a_rotation):
            test(backend)
            print("PASS", backend, test.__name__)
