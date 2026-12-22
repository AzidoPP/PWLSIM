"""Counterpart checks for clock phase, pulse expiry and autonomous frequency tuning."""
from ._checks import main
import math
import numpy as np
from scipy.linalg import expm
from scipy.optimize import brentq
import pwlsim as P
from tests.support import internals
from pwlx.control import phase_oscillator, phase_shift_bridge, sampled_phase_bridge, transient_steps, voltage_pwm
from ._power_reference import affine, close_pulse
from .test_modulation import monitor
from ._bits import edges, watch


def test_pwm_delayed_leg_across_origin(check):
    """A crossing just before the clock origin leaves its turn-on pending. Gate
    widths are dT-td and (1-d)T-td at every chosen absolute phase."""
    t, d, dead = 8e-6, 0.37, 0.08*8e-6
    for phase in (0.96*t, 0.23*t, 0.61*t):
        c = P.Circuit()
        monitor(c, "hi", "lo")
        ctl = voltage_pwm(c, "m", t, d, "hi", phase=phase, complement="lo", dead_time=dead)
        sim = ctl.simulator(c, t, steps=48, tol_event=t*1e-13)
        op = sim.steady_state(tol=1e-10, nsamp=32)
        check.near(op.avg("v(hi)"), d-dead/t, tol=1e-9)
        check.near(op.avg("v(lo)"), 1-d-dead/t, tol=1e-9)
        for g, delays in (("hi", (d*t, dead)), ("lo", (0., d*t+dead))):
            for bit, delay in enumerate(delays):
                observed, = [e["t"]/t for e in op.switching(g) if e["new"] == bit]
                check.near(observed, ((phase+delay)/t) % 1, tol=1e-9)
        if phase > 0.9*t:
            check.equal([row[1:] for row in op.info["pending"]], [("hi", 1)])
            check.near(op.info["pending"][0][0]/t, 0.04, tol=1e-9)


def bridge():
    c = P.Circuit()
    c.V("rail", "p", "0", 5)
    for leg in "ab":
        c.SW(leg+"h.sw", "p", leg, 0, math.inf, leg+"h")
        c.SW(leg+"l.sw", leg, "0", 0, math.inf, leg+"l")
    c.R("load", "a", "b", 2)
    return c


def test_phase_shift_with_slewing_command(check):
    """For delta=a+b*u, native B edges are a/(1-b) and (a+1/2)/(1-b).
    Sampling delta once per clock gives a half-clock high pulse and zero net bridge volt-seconds."""
    t, a, b = 20e-6, 0.14, 0.08
    gates = ("ah", "al", "bh", "bl")
    c = bridge()
    c.C("delta", "cmd", "0", t, v0=a)
    c.I("rate", "0", "cmd", b)
    ctl = phase_shift_bridge(c, "n", t, "delta.v", gates=gates)
    r = ctl.simulator(c, t, steps=40, tol_event=t*1e-13).transient(t, nsamp=16)
    check.near([e["t"]/t for e in r.switching("bh.sw")], [a/(1-b), (a+0.5)/(1-b)], tol=1e-9)
    check.near(r.avg("load.v"), 5*(0.5-0.5/(1-b)), scale=5, tol=1e-9)
    c = bridge()
    c.C("delta", "cmd", "0", t, v0=a)
    c.I("rate", "0", "cmd", b)
    sampled_phase_bridge(c, "p", t, "delta.v", gates=gates)
    sim = P.Simulator(c, t, {}, steps=40, tol_event=t*1e-13)
    previous = None
    for k in range(7):
        if previous is None:
            tr = sim.transient(t, nsamp=6)
        else:
            tr, = transient_steps(sim, [((k+1)*t, {})], start=previous, nsamp=6)
        previous = tr
        lag = min(0.5, a+k*b)
        rise = [tt/t-k for tt, v in edges(tr, "bh") if v == 1]
        # at the clipped lag 1/2 the rise coincides with the clock's falling edge: the comparator crosses at that
        # instant (its guard reaches zero there, armed by the propagation before it)
        check.near(rise, [lag], tol=1e-10)
        check.near(tr.avg("load.v"), 0, scale=5, tol=1e-9)


def test_unloaded_vco_frequency_ramp(check):
    """For f(t)=2+0.8*t, integral phase is 2*t+0.4*t^2 cycles. Rising and falling
    gate instants invert that quadratic at integer and half-integer phase."""
    c = P.Circuit()
    watch(c, "q")
    c.C("tune", "u", "0", 1)
    c.I("sweep", "0", "u", 0.8)
    phase_oscillator(c, "osc", {"tune.v": 1, "1": 2}, "q")
    sim = P.Simulator(c, 0.5, {}, steps=36)
    tr = sim.transient(1.35, nsamp=8)
    found = edges(tr, "q")
    phases = np.arange(1, 7)/2
    expected = (np.sqrt(4+1.6*phases)-2)/0.8
    check.near([x[0] for x in found], expected, tol=1e-9)
    check.equal([x[1] for x in found], [0, 1, 0, 1, 0, 1])
    check.near(tr.x1[sim.state_names.index("tune.v")], 0.8*1.35, tol=1e-10)


def test_current_tuned_resonant_oscillator(check):
    """A VCO drives a series RLC and tunes from its own winding current:
    phase=f0*t+k*C*(vc-vc0). Capacitor charge closure gives T=1/f0 exactly.
    The half-cycle phase fixes duty; the section on the cycle comparator (which restarts the phase) gives the
    autonomous map: the RLC propagation with the saltation at the half cycle, projected on phase=1."""
    f0, k, l, cap, r, v = 90e3, 8e3, 10e-6, 0.22e-6, 2.5, 3.
    t = 1/f0
    a = np.array([[-r/l, -1/l, 0.], [1/cap, 0., 0.], [k, 0., 0.]])
    high, low = np.array([v/l, 0, f0]), np.array([-v/l, 0, f0])

    def points(d):
        u = affine(a[:2, :2], high[:2], d*t)
        n = affine(a[:2, :2], low[:2], (1-d)*t)
        return close_pulse(u, n)

    def half(d):
        x, xs = points(d)
        return d+k*cap*(xs[1]-x[1])-0.5
    d = brentq(half, 0.1, 0.9, xtol=2e-15)
    x, xs = points(d)
    c = P.Circuit()
    c.V("plus", "p", "0", v)
    c.V("minus", "n", "0", -v)
    c.SW("high", "p", "sw", 0, math.inf, "hi")
    c.SW("low", "sw", "n", 0, math.inf, "lo")
    c.L("tankL", "sw", "lc", l)
    c.C("tankC", "lc", "out", cap)
    c.R("R", "out", "0", r)
    law = phase_oscillator(c, "osc", {"1": f0, "tankL.i": k}, "hi", complement="lo")
    sim = P.Simulator(c, t, {}, tol_event=t*2e-13, steps=36)
    ss = sim.steady_state_autonomous(law["cycle"] + ".on", t_max=1.5*t, tol=1e-11)
    check.near(ss.info["period"]/t, 1, tol=1e-9)
    names = list(sim.net.x_names)
    il, vc, ph = (names.index(nm) for nm in ("tankL.i", "tankC.v", "osc.phase.x0"))
    check.near(ss.x0[[il, vc]], x, scale=[v/r, 5*v], tol=1e-9)
    check.near(ss.x0[ph], 0, tol=1e-12)
    fall, = [tt for tt, b in edges(ss, "hi") if b == 0]
    check.near((fall-ss.t0)/t, d, tol=1e-9)
    norm = np.array([0., 0., 1.])
    fon, foff = a@np.r_[xs, 0.5]+high, a@np.r_[xs, 0.5]+low
    salt = np.eye(3)+np.outer(foff-fon, norm)/fon[2]
    end = a@np.r_[x, 1]+low
    section = np.eye(3)-np.outer(end, norm)/end[2]
    expected = section@expm(a*((1-d)*t))@salt@expm(a*(d*t))
    names_ = [tr.name for tr in sim.trigger_registry.items]
    o = sim.replay(ss.x0, 0.0, 1.5*t, key0=ss.key0, jac=True, gv0=internals.gate_vector(sim, ss.info["gv0"]),
                   pending0=sim.pending_actions(ss.info["pending"]), section=names_.index(law["cycle"] + ".on"))
    check.equal(bool(o["jac_bad"]), False)
    jz = o["Jz"][np.ix_([il, vc, ph], [il, vc, ph])]
    check.near(jz, expected, scale=np.maximum(1, abs(expected)), tol=2e-7)


def test_one_shot_rejects_repeated_demands(check):
    """cos(2*pi*t) falls through zero at 0.25+n. A non-retriggerable 1.6 s one-shot on that demand ignores the
    crossing at 1.25 s. The next pulse starts at 2.25 s."""
    c = P.Circuit()
    watch(c, "q")
    c.C("C", "x", "0", 1, v0=1)
    c.L("L", "x", "0", 1/(2*math.pi)**2)
    c.Comparator("demand", 0.0, "C.v")
    c.OneShot("q", "demand", 1.6)
    tr = P.Simulator(c, 1, {}, steps=60).transient(3, nsamp=8)
    check.near([tt for tt, b in edges(tr, "q")], [0.25, 1.85, 2.25], tol=1e-9)
    check.near(tr.avg("v(q)"), (1.6+0.75)/3, tol=1e-9)


if __name__ == "__main__":
    main(__name__)
