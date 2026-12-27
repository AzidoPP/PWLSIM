"""Event boundaries, latches, counters, pending actions and return maps of control laws on the core logic layer."""
from ._checks import main
import math
import numpy as np
import pwlsim as P
from pwlx.control import guarded_current_mode, sampled_pwm, transient_steps
from pwlx.control.carrier import ramp_source
from pwlx.control.gates import Crossing, GateControl
from .test_modulation import sink_plant
from ._bits import edges, orbit_map, watch


def test_clock_guard_delay_collision_and_restart(check):
    """On a 1 V/s ramp the 0.25 V comparator, a delayed action (a clock at 0.125 s through a 0.125 s transport
    delay) and the setting clock coincide at 0.25 s.  The reset-dominant latch falls there; a run cut exactly at
    that instant leaves all three to the next one, which starts with them, and gives the same averages as the uncut run."""
    c = P.Circuit()
    watch(c, "q")
    c.C("C", "r", "0", 1)
    c.I("I", "0", "r", 1)
    c.Clock("clock", 1, offset=0.25)
    c.Clock("arm", 1, offset=0.125, duty=0.01)
    c.Logic("due", "buf", ["arm"], delay=0.125)
    c.Comparator("cross", "C.v", 0.25)
    c.Logic("stop", "or", ["cross", "due"])
    c.Latch("q", "clock", "stop", init=1)
    sim = P.Simulator(c, 1, {}, steps=32)
    a = sim.transient(0.25, nsamp=8)
    check.equal([p[1:] for p in a.final_pending], [("due", 1), ("due", 0)])
    check.near([p[0] for p in a.final_pending], [0, 0.01], tol=1e-12)
    check.equal(len(a.end_state.crossing), 1)
    b, = transient_steps(sim, [(0.6, {})], start=a, nsamp=8)
    full = sim.transient(0.6, nsamp=8)
    edges_of_q = edges(b, "q")
    check.equal([value for _, value in edges_of_q], [0])
    check.near(edges_of_q[0][0], 0.25, tol=1e-12)
    check.near(b.value("C.v", "start"), 0.25, tol=1e-11)
    check.near(a.avg("v(q)"), 1, tol=1e-12)
    check.near(b.avg("v(q)"), 0, tol=1e-12)
    check.near(full.avg("v(q)"), 0.25/0.6, tol=1e-11)


def test_one_shots_and_cancelled_dead_time(check):
    """Triggers at 0 and 0.1 s with a 0.3 s one-shot: ordinary expiry 0.3, retriggered 0.4.
    A leg request shorter than the 0.2 s dead time never energizes the high side; the low side, steady on before
    t = 0, is off for the 0.1 s request only (its turn-on delay starts from a turn-off of the high side)."""
    c = P.Circuit()
    watch(c, "p", "r", "leg.hi", "leg.lo")
    c.Clock("a", 1, duty=0.01)
    c.Clock("b", 1, offset=0.1, duty=0.01)
    c.Logic("trigger", "or", ["a", "b"])
    c.OneShot("p", "trigger", 0.3)
    c.OneShot("r", "trigger", 0.3, retrigger=True)
    c.Latch("request", "a", "b")
    c.DeadTime("leg", "request", 0.2)
    tr = P.Simulator(c, 1, {}).transient(1, nsamp=8)
    for g, d in (("p", 0.3), ("r", 0.4), ("leg.hi", 0), ("leg.lo", 0.9)):
        check.near(tr.avg(f"v({g})"), d, tol=1e-11)


def test_flip_flop_counter_and_period_rejection(check):
    """A divide-by-three counter closes only after three source clocks.  Its zero state is sampled into a flip-flop
    for one high clock interval in each group of three."""
    c = P.Circuit()
    watch(c, "q")
    c.Clock("tick", 1)
    c.Counter("count", "tick", 2, modulus=3)
    c.Logic("zero", "nor", ["count.b0", "count.b1"])
    c.FlipFlop("q", "d", "tick", d="zero")
    sim = P.Simulator(c, 1, {})
    try:
        sim.steady_state(nper=1, max_iter=8)
    except (P.StructureError, P.ConvergenceError):
        pass
    else:
        raise AssertionError("nonperiodic counter accepted as a one-clock orbit")
    ss = sim.steady_state(nper=3)
    check.near(ss.t1-ss.t0, 3, tol=1e-12)
    check.near(ss.avg("v(q)"), 1/3, tol=1e-11)


def rc_plant(tau):
    c = P.Circuit()
    c.V("E", "bus", "0", 1)
    c.SW("high", "bus", "sw", 0, math.inf, "hi")
    c.SW("low", "sw", "0", 0, math.inf, "lo")
    c.R("R", "sw", "out", 1)
    c.C("C", "out", "0", tau)
    return c


def test_sampled_pi_orbit_and_jacobian(check):
    """Clocked RC voltage v'=a*v+exp[-(1-d)T/tau]-a with d=I+(Kp+Ki*T)(r-v) from a sampled PI and one trailing
    pulse per clock (sampled_pwm on the PI register).  Integral closure gives v=r; the exact monodromy against
    [[a-b(Kp+Ki T), b], [-Ki T, 1]], b=(T/tau)exp[-(1-d)T/tau]."""
    t, tau, ref, kp, ki = 0.1, 0.4, 0.42, 0.7, 1.6
    c = rc_plant(tau)
    c.Clock("clk", t)
    c.DiscretePID("pi", f"{ref} - C.v", "clk", ts=t, kp=kp, ki=ki, lower=0, upper=1, antiwindup="track", i0=0.34)
    sampled_pwm(c, "p", t, "pi.y0", "hi", clock="clk", complement="lo")
    sim = P.Simulator(c, t, {})
    ss = sim.steady_state(x0={"C.v": 0.3}, tol=1e-11)
    a = math.exp(-t/tau)
    d = 1+tau/t*math.log(a+(1-a)*ref)
    b = t/tau*math.exp(-(1-d)*t/tau)
    names, x, jz = orbit_map(sim, ss, t)
    iv, ii = names.index("C.v"), names.index("pi.x0")
    check.near(x[[iv, ii]], [ref, d], tol=1e-9)
    check.near(ss.avg("C.v"), d, tol=1e-9)
    check.near(jz[np.ix_([iv, ii], [iv, ii])], [[a-b*(kp+ki*t), b], [-ki*t, 1]], tol=1e-10)


def test_pending_turn_off_across_the_section(check):
    """Pulse [0.8T, 1.2T) (a one-shot from a clock at 0.8T) straddles the orbit origin.  The pending turn-off is due
    0.2T after the origin; moving it later raises the end voltage by exp[-(T-0.2T)/tau]/tau per second."""
    t, tau = 0.1, 0.17
    c = rc_plant(tau)
    c.Clock("clk", t, offset=0.8*t, duty=0.1)
    c.OneShot("hi", "clk", 0.4*t)
    c.Logic("lo", "not", ["hi"])
    sim = P.Simulator(c, t, {})
    ss = sim.steady_state(tol=1e-11, origin=0.0)
    rise, fall = 0.8*t, 0.2*t
    a = math.exp(-t/tau)
    offset = 1-math.exp(-(t-rise)/tau)+math.exp(-(t-fall)/tau)-a
    names, x, jz = orbit_map(sim, ss, t)
    pending = [(float(p), g, v) for p, g, v in ss.info["origin_state"]["pending0"]]
    check.equal([p[1:] for p in pending], [("hi", 0)])
    check.near(pending[0][0]/t, 0.2, tol=1e-10)
    check.near(ss.value("C.v", "start"), offset/(1-a), tol=1e-9)
    check.near(jz[0, 0], a, tol=1e-10)
    h = 1e-6*t
    up, down = (orbit_map(sim, ss, t, pending_shift=(0, sign*h))[1][0] for sign in (1, -1))
    check.near((up-down)/(2*h), math.exp(-(t-fall)/tau)/tau, scale=1/tau, tol=2e-8)


def test_autonomous_hysteresis(check):
    """An RC charged from 1 V and discharged to 0 V between thresholds low and high (a comparator with hysteresis):
    the section-to-section period is tau*ln[(1-low)*high/((1-high)*low)]."""
    tau, low, high = 0.2, 0.22, 0.73
    c = rc_plant(tau)
    c.Comparator("top", "C.v", 0.5*(low+high), hysteresis=high-low)
    c.Logic("lo", "buf", ["top"])
    c.Logic("hi", "not", ["top"])
    sim = P.Simulator(c, 0.3, {}, steps=40)
    ss = sim.steady_state_autonomous("top.off", x0={"C.v": 0.4}, t_max=1.5, tol=5e-9)
    period = tau*math.log((1-low)*high/((1-high)*low))
    check.near(ss.info["period"], period, scale=period, tol=1e-9)
    check.near(ss.value("C.v", "start"), low, tol=1e-9)


def test_native_pending_action_in_the_orbit(check):
    """Native charge is on from 0.8T to 0.2T of the next clock (a comparator with a 0.5T transport delay ends it).
    The pending turn-off time is an unknown of the orbit.  At the trip f_on-f_off=1-vs, propagated through the
    remaining 0.6T off and 0.2T on intervals."""
    t = 0.1
    c = P.Circuit()
    c.V("supply", "p", "0", 1)
    c.SW("charge", "p", "v", 1, math.inf, "q")
    c.C("cap", "v", "0", 1)
    c.R("load", "v", "0", 1)
    ramp = ramp_source(c, "r", t)
    wave = GateControl({**ramp.gates, "q": [(0.8*t, 1.30*t)]},
                       (Crossing("native_trip", {**ramp.signal, "1": -0.7}, "q", 0, delay=0.5*t),))
    sim = wave.simulator(c, t, steps=40, tol_event=t*1e-13)
    ss = sim.steady_state(tol=1e-11, origin=0.0)
    left, middle = math.exp(-2*0.2*t), math.exp(-0.6*t)
    mult = left**2*middle
    v0 = 0.5*(1-left)*(1+left*middle)/(1-mult)
    vs = 0.5+(v0-0.5)*left
    names, x, jz = orbit_map(sim, ss, t)
    iv = names.index("cap.v")
    check.near(ss.value("cap.v", "start"), v0, tol=1e-9)
    pending = ss.info["origin_state"]["pending0"]
    check.equal([p[1:] for p in pending], [("q", 0)])
    check.near(pending[0][0]/t, 0.2, tol=1e-9)
    check.near(jz[iv, iv], mult, tol=1e-10)
    h = 1e-6*t
    up, down = (orbit_map(sim, ss, t, pending_shift=(0, sign*h))[1][iv] for sign in (1, -1))
    check.near((up-down)/(2*h), (1-vs)*middle*left, tol=2e-8)


def test_blanking_discards_early_spike_and_reads_release(check):
    """RC glitch, 3 V for 0.02T, starting at 0.01T. On the clocked rising interval
    i=i0+m1*t; glitch decays as exp[-(t-0.03T)/(0.005T)]. Its early crossing
    is discarded. If the real threshold is already exceeded at 0.12T it trips there."""
    from scipy.optimize import brentq
    t, d = 10e-6, 0.4
    for frac in (0.08, 0.42):
        c, m1, _ = sink_plant(t, d)
        c.V("spike", "spike", "0", 3)
        c.SW("inject", "spike", "src", 0, math.inf, "up")
        c.SW("ground", "src", "0", 0, math.inf, "down")
        c.R("Rg", "src", "noise", 1)
        c.C("noise", "noise", "0", 0.005*t)
        law = guarded_current_mode(c, "p", t, {"L.i": 1, "noise.v": 1}, 3+m1*frac*t, "q",
                                   blanking=0.12*t, max_interval=0.9)
        sim = P.Simulator(c, t, P.pwm(t, 0.02, phase=0.01*t, hi="up", lo="down"), steps=64, tol_event=t*1e-13)
        tr = sim.transient(0.8*t, nsamp=8)
        spike = 3*(1-math.exp(-4))

        def margin(u):
            return m1*t*(u-frac) + spike*math.exp(-(u-0.03)/0.005)
        expected = 0.12 if margin(0.12) >= 0 else brentq(margin, 0.12, 0.75)
        check.equal(any(v == 1 and tt < 0.04*t for tt, v in edges(tr, law["trip"])), True)
        off = [tt/t for tt, v in edges(tr, "q") if v == 0]
        check.near(off[0], expected, tol=1e-9)


def test_comparator_precedes_a_forced_short(check):
    """With the isolation gate held high, a scheduled short at 0.7 s would force a charged capacitor to zero. The
    comparator on a 1 V/s ramp opens that gate at 0.2 s. The stored voltage remains exp[-0.2/(10*1)] and there is
    no forced jump."""
    c = P.Circuit()
    c.C("store", "v", "0", 1, v0=1)
    c.R("load", "mid", "0", 10)
    c.SW("isolate", "v", "mid", 0, math.inf, "live")
    c.SW("short", "mid", "0", 0, math.inf, "short")
    c.C("clockC", "r", "0", 1)
    c.I("rate", "0", "r", 1)
    c.Comparator("open", "clockC.v", 0.2)
    c.Logic("live", "not", ["open"])
    sim = P.Simulator(c, 1, {"short": [(0.7, 0.85)]}, steps=40)
    tr = sim.transient(1, nsamp=8)
    check.near(tr.x1[sim.state_names.index("store.v")], math.exp(-0.02), tol=1e-10)
    check.near([tt for tt, v in edges(tr, "live")], [0.2], tol=1e-10)
    check.equal(bool(tr.info["start_jumps"]), False)


if __name__ == "__main__":
    main(__name__)
