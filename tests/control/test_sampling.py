"""Physical sample/hold, soft-start and sensed-line volt-second modulation."""
from ._checks import main
import math
import numpy as np
from scipy.optimize import brentq
import pwlsim as P
from pwlx.control import (Compensator, compensator_block, line_feedforward_pwm, linear, soft_reference,
                          track_hold, transient_steps)
from ._bits import edges, orbit_map


def test_track_hold_aperture_and_droop(check):
    """During track V follows Vinf+(V0-Vinf)exp[-t/(C*(R||Rl))]. During hold it
    decays as exp[-t/(C*Rl)]. The exact sampled fixed point follows from both strokes."""
    t, aperture, r, cap, vin = 20e-6, 7e-6, 2000, 3e-9, 1.5
    for leak in (10e3, math.inf):
        c = P.Circuit()
        c.V("drive", "p", "0", vin)
        out = track_hold(c, "sh", "p", "0", "hold", "clk", resistance=r, capacitance=cap, leakage=leak)
        s = P.Simulator(c, t, {"clk": [(0, aperture)]}, steps=40)
        g = 1/r+1/leak
        tau, final = cap/g, vin/(r*g)
        a, b = math.exp(-aperture/tau), math.exp(-(t-aperture)/(cap*leak))
        cycle = s.transient(t, nsamp=43)
        times, v = cycle.samples(out)
        exact = np.where(times < aperture, final*(-np.expm1(-times/tau)),
                         final*(1-a)*np.exp(-(times-aperture)/(cap*leak)))
        check.near(v, exact, scale=vin, tol=1e-10)
        ss = s.steady_state(tol=1e-11, nsamp=24)
        check.near(ss.value(out), final*b*(1-a)/(1-a*b), scale=vin, tol=1e-10)
        f = np.geomspace(200, 1e6, 11)
        for on in (False, True):
            ac = P.ac_analysis(c, f, {"drive": 1}, states={"sh.sample": int(on)})
            h = (1/r)/(g+2j*np.pi*f*cap) if on else np.zeros(len(f))
            check.near(ac.value(out), h, tol=1e-10)


def test_clamped_soft_reference(check):
    """I=C*(final-start)/duration. The ideal clamp holds exactly at the target
    after the ramp. While moving, the AC current transimpedance is 1/(s C)."""
    t, cap = 32e-6, 5e-9
    for start, target in ((-0.4, 1.7), (1.7, -0.4), (1.1, 1.1)):
        c = P.Circuit()
        c.V("common", "n", "0", 0.8)
        sig = soft_reference(c, "r", "out", start, target, t, capacitance=cap, common="n")
        s = P.Simulator(c, t, steps=42, tol_event=t*1e-13)
        z = s.transient(1.7*t, nsamp=73)
        ts, v = z.samples(sig)
        check.near(v, start+(target-start)*np.minimum(1, ts/t), tol=1e-9)
        check.near(z.value(sig, "end"), target, tol=1e-10)
        if target != start:
            f = np.array([250., 19000.])
            for active in (False, True):
                ac = P.ac_analysis(c, f, {"r.charge": 1}, states={"r.limit": int(active)})
                h = np.zeros(2) if active else 1/(2j*np.pi*f*cap)
                check.near(ac.value(sig), h, scale=1/(2*np.pi*f*cap), tol=1e-10)


def ff_load(c, line, tau):
    c.SW("high", line, "sw", 0, math.inf, "hi")
    c.SW("low", "sw", "0", 0, math.inf, "lo")
    c.R("R", "sw", "out", 1)
    c.C("C", "out", "0", tau)


def test_line_feedforward_within_a_pulse(check):
    """For a line change at aT, reaching Vc*T volt-seconds gives
    d=a+(Vc-V1*a)/V2. In the periodic RC load mean Vo=mean Vsw=Vc."""
    t, a, vc = 20e-6, 0.18, 5.
    for v1, v2 in ((10., 18.), (18., 10.), (12., 12.)):
        c = P.Circuit()
        c.V("v1", "p1", "0", v1)
        c.V("v2", "p2", "0", v2)
        c.SW("a", "p1", "line", 0, math.inf, "a")
        c.SW("b", "p2", "line", 0, math.inf, "b")
        ff_load(c, "line", 1.7*t)
        law = line_feedforward_pwm(c, "ff", t, vc, "v(line)", "hi", complement="lo")
        sim = P.Simulator(c, t, P.pwm(t, a, hi="a", lo="b"), steps=40, tol_event=1e-13*t)
        op = sim.steady_state(tol=1e-11)
        trip, = [tt for tt, v in edges(op, law["trip"]) if v == 1]
        d = a+(vc-v1*a)/v2
        check.near((trip-op.t0)/t, d, tol=1e-9)
        check.near(op.avg("v(sw)"), vc, scale=vc, tol=1e-9)
        check.near(op.avg("C.v"), vc, scale=vc, tol=1e-9)


def test_closed_loop_continuous_soft_start(check):
    """For each gate stroke v=E+(v0-E)exp(-h/tau). The reference is r0+m*h and
    int(r-v)dt=(r0-E)*h+m*h^2/2-(v0-E)*tau*(1-exp(-h/tau)).
    Locate each PWM crossing on this integral controller, including the first skipped pulse."""
    t, tau, vin, target, n, ki, kp = 0.1, 0.32, 4., 2., 14, 1.7, 0.18
    c = P.Circuit()
    c.V("supply", "line", "0", vin)
    ref = soft_reference(c, "r", "ref", 0., target, n*t, capacitance=0.01)
    ff_load(c, "line", tau)
    err = linear((1, ref), (-1, "C.v"))
    amp = compensator_block(c, "pi", err, Compensator(ki, (ki/(2*math.pi*kp),)))
    cmd = linear((1, ref), (1, amp))
    line_feedforward_pwm(c, "ff", t, cmd, "supply.v", "hi", complement="lo")
    sim = P.Simulator(c, t, {}, steps=40, tol_event=t*1e-13)
    names = sim.state_names
    v, integ = 0., 0.
    previous = None
    for k in range(n+15):
        r0 = min(k/n, 1)*target
        m = target/(n*t) if k < n else 0.

        def stroke(v, z, r, e, h):
            gain = -math.expm1(-h/tau)
            return v+(e-v)*gain, z+ki*((r-e)*h+m*h*h/2-(v-e)*tau*gain)

        def guard(d):
            vs, zs = stroke(v, integ, r0, vin, t*d)
            rs = r0+m*t*d
            return vin*d-rs-kp*(rs-vs)-zs
        if guard(0) >= 0:
            d = 0.
        elif guard(1) <= 0:
            d = 1.
        else:
            d = brentq(guard, 0, 1, xtol=2e-15)
        v, integ = stroke(v, integ, r0, vin, d*t)
        v, integ = stroke(v, integ, r0+m*d*t, 0, (1-d)*t)
        if previous is None:
            tr = sim.transient(t, nsamp=1)
        else:
            tr, = transient_steps(sim, [((k+1)*t, {})], start=previous, nsamp=1)
        previous = tr
        check.near(tr.x1[names.index("C.v")], v, scale=target, tol=1e-9)
        check.near(tr.x1[names.index("pi.x0")], integ, tol=1e-9)
        check.near(tr.avg("v(sw)"), vin*d, scale=vin, tol=1e-9)
    check.near(previous.x1[names.index("r.C.v")], target, tol=1e-9)


def test_sampled_branch_current_and_derivative(check):
    """A 1 ohm sense branch, switched in for the second half of each clock, is sampled (ZOH) at 3/4 of the clock.
    The open half has v'=1-v and the closed half v'=1-2v; the held value is the branch current i=v there.  The
    stroboscopic map of (v, held): [[a, 0], [a1*exp(-T/2), 0]] (a = a1*a2, a1 = exp(-T/2), a2 = exp(-T))."""
    t = 0.4
    c = P.Circuit()
    c.V("source", "s", "0", 1)
    c.R("R", "s", "v", 1)
    c.C("cap", "v", "0", 1)
    c.SW("sense", "v", "0", 1, math.inf, "sample_gate")
    c.Clock("clock", t, offset=0.75*t)
    c.ZOH("held", "sense.i", "clock")
    sim = P.Simulator(c, t, {"sample_gate": [(t/2, t)]}, steps=32)
    a1, a2 = math.exp(-t/2), math.exp(-t)
    a = a1*a2
    v = (a2*(1-a1)+0.5*(1-a2))/(1-a)
    held = 0.5+(1+(v-1)*a1-0.5)*math.exp(-t/2)
    op = sim.steady_state(x0={"cap.v": 0.4}, tol=1e-12, origin=0.0)
    names, x, jz = orbit_map(sim, op, t)
    iv, ih = names.index("cap.v"), names.index("held.y0")
    check.near(x[[iv, ih]], [v, held], tol=1e-10)
    check.near(jz[np.ix_([iv, ih], [iv, ih])], [[a, 0], [a1*math.exp(-t/2), 0]], tol=1e-10)

def test_sampled_voltage_source_drives_load(check):
    """With a held source u, v'=a*v+k*(1-a)*u, k=RL/(Rs+RL). The sampled PI (DiscretePID, output u driving a
    controlled source) regulates v=r and supplies u=r/k. The exact map over a clock from the left limit of the
    sample: rows v, I, e_prev, u against the same coordinates."""
    t, rs, rl, cap, ref, kp, ki = 0.1, 2., 6., 0.16, 1.2, 0.5, 1.4
    c = P.Circuit()
    c.E("DAC", "p", "0", "pi.y0")
    c.R("Rs", "p", "v", rs)
    c.R("RL", "v", "0", rl)
    c.C("C", "v", "0", cap, v0=0.8)
    c.Clock("clock", t)
    c.DiscretePID("pi", f"{ref} - C.v", "clock", ts=t, kp=kp, ki=ki, lower=0, upper=5, antiwindup="track",
                  i0=1.4)
    sim = P.Simulator(c, t, {})
    op = sim.steady_state(tol=1e-12, origin=0.0)
    k = rl/(rs+rl)
    a = math.exp(-t/((rs*rl/(rs+rl))*cap))
    b, gain = k*(1-a), kp+ki*t
    check.near(op.avg("C.v"), ref, tol=1e-9)
    check.near(op.value("pi.y0", "end"), ref/k, tol=1e-9)
    check.near(op.avg("DAC.i"), -ref/rl, tol=1e-9)
    names, x, jz = orbit_map(sim, op, t)
    ids = [names.index(nm) for nm in ("C.v", "pi.x0", "pi.x1", "pi.y0")]
    check.near(jz[np.ix_(ids, ids)], [[a-b*gain, b, 0, 0], [-ki*t, 1, 0, 0], [-1, 0, 0, 0], [-gain, 1, 0, 0]],
               tol=1e-10)


def test_sampled_current_source_sequence(check):
    """A three-code current DAC (a circulating register: DiscreteLTI rotating the codes at each clock, its output
    driving a controlled current source) drives a parallel RC. In each interval v1=R*I+(v0-R*I)exp[-T/(RC)].
    Mean output current equals mean command."""
    t, r, cap = 0.12, 2., 0.15
    levels = (1.2, -0.3, 0.45)
    c = P.Circuit()
    c.Clock("edge", t)
    c.DiscreteLTI("code", [{"1": 0.0}], [[0, 1, 0], [0, 0, 1], [1, 0, 0]], [[0], [0], [0]], [[1, 0, 0]], [[0]],
                  clock="edge", x0=levels, y0=[levels[-1]])
    c.G("DAC", "0", "v", "code.y0")
    c.R("load", "v", "0", r)
    c.C("C", "v", "0", cap)
    sim = P.Simulator(c, t, {})
    a = math.exp(-t/(r*cap))
    v0 = r*(1-a)*sum(a**(2-j)*u for j, u in enumerate(levels))/(1-a**3)
    # every code word is periodic under the rotation (a family of orbits): the steady state over the three clock
    # periods of the rotation holds the circulating registers at the declared codes (reported as held quantities)
    tr = sim.steady_state(nper=3, tol=1e-12)
    check.near(tr.value("C.v", "start"), v0, tol=1e-12)
    check.near(tr.avg("load.i"), sum(levels)/3, tol=1e-12)
    ts, ys = tr.samples("code.y0")
    held = [ys[int(np.argmin(abs(ts-(j+0.5)*t)))] for j in range(3)]
    check.near(held, levels, tol=1e-12)
    check.near([v for k, v in tr.info["conserved"] if k.startswith("register")], levels, tol=0)

if __name__ == "__main__":
    main(__name__)
