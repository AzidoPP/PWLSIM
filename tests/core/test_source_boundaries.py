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
                     test_comparator_at_knot, test_comparator_cycle, test_write_against_the_input, test_two_stationary_points,
                     test_hidden_pair_of_a_rotation):
            test(backend)
            print("PASS", backend, test.__name__)
