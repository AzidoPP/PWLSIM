"""Clocks, sampled blocks and the logic network pushed to their limits, on both backends.

Every expected sequence is computed here from the stated difference equation, truth table or event rule in plain
Python (no engine code): sampled linear blocks of any order, FIR chains, quantiser / ADC codes at the range ends,
discrete PID forms with limits, counters with wrap and reset, flip-flops with data changing on the clock edge,
latches and one-shots with coincident or retriggered inputs, delays equal to / longer than the period, dead time
longer than the pulse, a zero-delay loop (LogicLoopError), a ring oscillator, clocks with coincident edges and
commensurate / incommensurate periods, Circuit.Reset, regular-sampled PWM.

A check that exposes an engine defect is an expected failure named after its STATUS row: it passes while the defect is
present and fails strictly once the engine behaves.

usage: python -B -m tests.elements.test_adversarial_discrete"""
from __future__ import annotations

from tests.support.numeric import finite_max, finite_min
import math
import random
import sys
from pathlib import Path

import numpy as np


import pwlsim as P  # noqa: E402

BACKENDS = ("python", "cpp")
TS = 1e-3


# ------------------------------------------------------------------------------------------------ helpers

def expected_failure(row):
    """Decorator: the check asserts the correct behaviour; it must fail (any exception) while STATUS row ``row``
    is open and raises AssertionError the moment it passes."""
    def wrap(check):
        def run():
            try:
                check()
            except Exception:
                print(f"PASS adversarial discrete xfail {row}: the defect is present (expected failure)")
                return
            raise AssertionError(f"{row}: the check passes now; delete the expected failure and the STATUS row")
        run.row = row
        return run
    return wrap


def sim_of(circuit, be, period=TS, gates=None):
    sim = P.Simulator(circuit, period, gates or {}, backend=be)
    return sim


def finish(sim, be):
    st = sim.backend_stats()
    other = "cpp" if be == "python" else "python"
    assert st[other] == 0 and not st["fallback"], (be, st)


def dc(c, value=2.0, name="Vu", node="u"):
    c.V(name, node, "0", value)
    c.R("R" + name, node, "0", 1.0)


def ramp_source(c, values, name="Vr", node="r", ts=TS):
    """a PWL voltage that takes the value values[k] at t = k ts (so a sample at tick k reads values[k])"""
    t = [k * ts for k in range(len(values))]
    c.V(name, node, "0", P.PWL(t, [float(v) for v in values]))
    c.R("R" + name, node, "0", 1.0)


def mid(r, expr, ts, k, shift=0.5):
    """values at (j + shift) ts, j = 0 .. k - 1, from the sample grid"""
    t, y = r.samples(expr)
    out = []
    for j in range(k):
        i = int(np.argmin(np.abs(t - (j + shift) * ts)))
        assert abs(t[i] - (j + shift) * ts) <= 1e-9 * ts, (expr, j, t[i])
        out.append(y[i])
    return np.array(out)


def probe(c, *bits):
    """a 0 / 1 V logic source on each bit: v(p.<bit>) reads the bit"""
    for b in bits:
        c.LogicSource("ls." + b, "p." + b, "0", b, 0.0, 1.0)
        c.R("rls." + b, "p." + b, "0", 1.0)


def bit_seq(r, bit, ts, k, shift=0.5):
    return mid(r, f"v(p.{bit})", ts, k, shift).round().astype(int).tolist()


def level(period, offset, duty, t, ts=TS):
    """left limit of a clock bit at t"""
    x = (t - 1e-9 * ts - offset) / period
    return int(x - math.floor(x) < duty)


def close(got, ref, scale=None, tol=1e-12, what=""):
    got, ref = np.asarray(got, float), np.asarray(ref, float)
    assert got.shape == ref.shape, (what, got.shape, ref.shape)
    s = float(np.max(np.abs(ref))) if scale is None else scale
    err = float(np.max(np.abs(got - ref))) / (s if s > 0 else 1.)
    assert err <= tol, (what, err, got.tolist(), ref.tolist())
    return err


def run_both(build, check, ts=TS, nsamp=4, period=None):
    """build(c) -> (K or t_end info); check(be, r, c); the circuit is built once per backend"""
    worst = 0.
    for be in BACKENDS:
        c = P.Circuit()
        info = build(c)
        sim = sim_of(c, be, period or ts)
        r = sim.transient(info["stop"], nsamp=nsamp)
        finish(sim, be)
        worst = finite_max(worst, check(be, r, c) or 0.)
    return worst


# ------------------------------------------------------------------------------------------------ sampled blocks

def dtf_ref(num, den, u):
    """y[n] of H(z) = num(z) / den(z) (descending powers, deg num <= deg den) from rest: the difference equation
    sum_k a_k y[n-k] = sum_k b_k u[n-k] in powers of z^-1 (a_0 = den[0])"""
    n = len(den)
    b = [0.] * (n - len(num)) + [float(x) for x in num]
    a = [float(x) for x in den]
    y = []
    for i in range(len(u)):
        acc = sum(b[k] * (u[i - k] if i - k >= 0 else 0.) for k in range(n))
        acc -= sum(a[k] * (y[i - k] if i - k >= 0 else 0.) for k in range(1, n))
        y.append(acc / a[0])
    return y


def check_transfer_functions():
    """Biproper, second-order, marginally stable (poles on the unit circle), unstable (pole at 1.1) and static
    transfer functions, a z^-1 form with a leading coefficient 2, against the difference equation."""
    rng = random.Random(7)
    K = 24
    u = [round(rng.uniform(-1, 1), 3) for _ in range(K)]
    w = 0.7
    cases = {"biproper": ([1., .5], [1., -.9]), "osc": ([1., 0.], [1., -2 * math.cos(w), 1.]),
             "unstable": ([1.], [1., -1.1]), "gain": ([3.], [2.]), "third": ([.2, .1, 0., .3], [1., -.5, .25, -.125])}

    def build(c):
        ramp_source(c, u)
        c.Clock("clk", TS)
        for name, (num, den) in cases.items():
            c.DiscreteTF(name, "v(r)", num, den, "clk")
        c.DiscreteTF("zinv", "v(r)", [1., .5], [2., -1.], "clk", variable="z^-1")
        return dict(stop=K * TS)

    def check(be, r, c):
        e = 0.
        for name, (num, den) in cases.items():
            scale = max(1., float(np.max(np.abs(dtf_ref(num, den, u)))))
            e = finite_max(e, close(mid(r, name + ".y0", TS, K), dtf_ref(num, den, u), scale, 1e-11, name))
        # z^-1 form: sum a_k y[n-k] = sum b_k u[n-k] with a = (2, -1), b = (1, .5)
        ref, y = [], 0.
        for i in range(K):
            y = (u[i] + .5 * (u[i - 1] if i else 0.) + y) / 2.
            ref.append(y)
        return finite_max(e, close(mid(r, "zinv.y0", TS, K), ref, 1., 1e-12, "zinv"))
    return run_both(build, check)


def check_discrete_lti_two_inputs_two_outputs():
    """A sampled state-space block with two inputs, two states, two outputs, a feed-through matrix, an initial state
    and initial outputs, against the recursion y = C x + D u, x+ = A x + B u written with numpy."""
    rng = np.random.default_rng(3)
    A = rng.uniform(-.6, .6, (2, 2))
    B, C, D = rng.uniform(-1, 1, (2, 2)), rng.uniform(-1, 1, (2, 2)), rng.uniform(-1, 1, (2, 2))
    x0, y0 = np.array([.3, -.2]), np.array([1., 2.])
    K = 20
    u1, u2 = np.round(rng.uniform(-1, 1, K), 3), np.round(rng.uniform(-1, 1, K), 3)

    def build(c):
        ramp_source(c, u1, "Vr", "r")
        ramp_source(c, u2, "Vs", "s")
        c.Clock("clk", TS)
        c.DiscreteLTI("F", ["v(r)", "v(s)"], A, B, C, D, clock="clk", x0=x0, y0=y0)
        return dict(stop=K * TS)

    def check(be, r, c):
        x, ref = x0.copy(), []
        for k in range(K):
            u = np.array([u1[k], u2[k]])
            ref.append(C @ x + D @ u)
            x = A @ x + B @ u
        ref = np.array(ref)
        e = close(mid(r, "F.y0", TS, K), ref[:, 0], 3., 1e-12, "y0")
        return finite_max(e, close(mid(r, "F.y1", TS, K), ref[:, 1], 3., 1e-12, "y1"))
    return run_both(build, check)


def check_fir_and_moving_average():
    """FIR of 1, 5 and 40 taps and moving averages of 1, 7 and 50 samples of a random sequence, a 120-sample
    UnitDelay and an 80-sample FIR delay line, against direct convolution."""
    rng = random.Random(11)
    K = 130
    u = [round(rng.uniform(-2, 2), 3) for _ in range(K)]
    taps = {"f1": [2.], "f5": [.5, -.25, .125, 0., 1.], "f40": [rng.uniform(-1, 1) for _ in range(40)]}
    delay_line = [0.] * 79 + [1.]

    def build(c):
        ramp_source(c, u)
        c.Clock("clk", TS)
        for name, t in taps.items():
            c.FIR(name, "v(r)", "clk", t)
        for n in (1, 7, 50):
            c.MovingAverage(f"ma{n}", "v(r)", "clk", n)
        c.UnitDelay("ud", "v(r)", "clk", k=120, y0=-3.)
        c.FIR("fd", "v(r)", "clk", delay_line)
        return dict(stop=K * TS)

    def check(be, r, c):
        e = 0.

        def conv(t):
            return [sum(t[k] * (u[i - k] if i >= k else 0.) for k in range(len(t))) for i in range(K)]
        for name, t in taps.items():
            e = finite_max(e, close(mid(r, name + ".y0", TS, K), conv(t), 3., 1e-11, name))
        for n in (1, 7, 50):
            e = finite_max(e, close(mid(r, f"ma{n}.y0", TS, K), conv([1. / n] * n), 2., 1e-11, f"ma{n}"))
        ref_ud = [-3. if i < 120 else u[i - 120] for i in range(K)]
        e = finite_max(e, close(mid(r, "ud.y0", TS, K), ref_ud, 3., 1e-11, "unit delay 120"))
        e = finite_max(e, close(mid(r, "fd.y0", TS, K), conv(delay_line), 2., 1e-11, "fir delay line"))
        return e
    return run_both(build, check)


def check_quantizer_and_adc_ends():
    """Round-half-up and floor quantisation of values on and between levels, saturation at both range ends, codes,
    a limit that lies exactly on a level; a 3-bit ADC over [0, 8) at 0, between levels, at the top (code 7) and
    outside the range; a 12-bit ADC over [-1, 1)."""
    step = .5
    u = [-2.25, -2.0, -1.25, -1.0, -.75, -.25, 0., .25, .5, .75, 1., 1.25, 1.5, 2.75, 1e6, -1e6]
    ua = [-3., -1e-9, 0., .5, 1., 2.9999999, 3., 7.5, 7.999999, 8., 8.0000001, 100.]
    ub = [-1., -.9999, 0., .9999, 1., 1.00001]

    def build(c):
        K = len(u)
        t = [k * TS for k in range(len(u))]
        c.V("Vr", "r", "0", P.PWL(t, u))
        c.R("Rr", "r", "0", 1.)
        c.V("Va", "a", "0", P.PWL([k * TS for k in range(len(ua))], ua))
        c.R("Ra", "a", "0", 1.)
        c.V("Vb", "b", "0", P.PWL([k * TS for k in range(len(ub))], ub))
        c.R("Rb", "b", "0", 1.)
        c.Clock("clk", TS)
        c.Quantizer("qr", "v(r)", "clk", step, lower=-1, upper=1)
        c.Quantizer("qc", "v(r)", "clk", step, lower=-1, upper=1, output="code")
        c.Quantizer("qf", "v(r)", "clk", step, lower=-1.25, upper=1.25, rounding="floor")
        c.Quantizer("qo", "v(r)", "clk", .3, offset=.1)
        c.ADC("adc", "v(a)", "clk", 3, 0., 8.)
        c.ADC("adv", "v(a)", "clk", 3, 0., 8., output="value")
        c.ADC("a12", "v(b)", "clk", 12, -1., 1.)
        return dict(stop=len(u) * TS)

    def check(be, r, c):
        K = len(u)
        e = 0.
        lev = lambda x, s, off=0.: math.floor((x - off) / s + .5)
        ref = [min(max(lev(x, step), -2), 2) for x in u]
        e = finite_max(e, close(mid(r, "qc.y0", TS, K), ref, 1., 0., "qc"))
        e = finite_max(e, close(mid(r, "qr.y0", TS, K), [step * k for k in ref], 1., 0., "qr"))
        reff = [min(max(math.floor(x / step), -2), 2) * step for x in u]       # limits -1.25 / 1.25 -> levels -2 .. 2
        e = finite_max(e, close(mid(r, "qf.y0", TS, K), reff, 1., 0., "qf floor"))
        e = finite_max(e, close(mid(r, "qo.y0", TS, K), [.1 + .3 * lev(x, .3, .1) for x in u], 1e6 + 1, 1e-14, "offset"))
        codes = [min(max(math.floor(x), 0), 7) for x in ua]
        e = finite_max(e, close(mid(r, "adc.y0", TS, len(ua)), codes, 1., 0., "adc code"))
        e = finite_max(e, close(mid(r, "adv.y0", TS, len(ua)), codes, 1., 0., "adc value"))
        q = 2. / 4096
        codes12 = [min(max(math.floor((x + 1) / q), 0), 4095) for x in ub]
        e = finite_max(e, close(mid(r, "a12.y0", TS, len(ub)), codes12, 4095., 0., "adc 12 bit"))
        return e
    return run_both(build, check)


def pid_ref(e_seq, ts, kp, ki, kd, lo, hi, aw, kt, form):
    """discrete PID recursion written from its definition (registers I, e_prev; first e_prev = 0)"""
    I, ep, out = 0., 0., []
    for e in e_seq:
        inc = {"backward": ki * ts * e, "forward": ki * ts * ep, "tustin": .5 * ki * ts * (e + ep)}[form]
        v = kp * e + I + inc + kd * (e - ep) / ts
        y = min(max(v, lo), hi)
        if aw == "clamp" and y != v and (v - y) * inc > 0:
            In = I
        elif aw == "track" and y != v:
            In = I + inc + kt * ts * (y - v)
        else:
            In = I + inc
        out.append(y)
        I, ep = In, e
    return out


def check_pid_forms():
    """All three integrator forms times three anti-windup modes, with derivative, one-sided and two-sided limits,
    a sample time that is not the clock period, ki = 0, kp = 0, against the recursion."""
    rng = random.Random(3)
    K = 40
    e_seq = [round(rng.uniform(-3, 3), 3) for _ in range(K)]
    variants = []
    for form in ("backward", "forward", "tustin"):
        for aw in ("none", "clamp", "track"):
            variants.append((f"{form[:2]}{aw[:2]}", dict(ts=TS, kp=.4, ki=30., kd=2e-4, lower=-.8, upper=1.1,
                                                         antiwindup=aw, kt=150., integrator=form)))
    variants.append(("ts", dict(ts=2.5e-3, kp=1., ki=10., kd=1e-3, antiwindup="none", integrator="backward")))
    variants.append(("ki0", dict(ts=TS, kp=1.5, ki=0., kd=0., lower=-1., upper=1.)))
    variants.append(("kp0", dict(ts=TS, kp=0., ki=50., lower=-.5, upper=.5, antiwindup="track", kt=1000.)))
    variants.append(("half", dict(ts=TS, kp=.3, ki=40., upper=.7, antiwindup="clamp")))

    def build(c):
        ramp_source(c, e_seq)
        c.Clock("clk", TS)
        for name, kw in variants:
            c.DiscretePID(name, "v(r)", "clk", **kw)
        return dict(stop=K * TS)

    def check(be, r, c):
        e = 0.
        for name, kw in variants:
            ref = pid_ref(e_seq, kw["ts"], kw["kp"], kw["ki"], kw.get("kd", 0.), kw.get("lower", -math.inf),
                          kw.get("upper", math.inf), kw.get("antiwindup", "clamp"),
                          kw.get("kt", 1. / kw["ts"]), kw.get("integrator", "backward"))
            sc = max(1., finite_max(abs(x) for x in ref))
            e = finite_max(e, close(mid(r, name + ".y0", TS, K), ref, sc, 1e-11, name))
        return e
    return run_both(build, check)


# ------------------------------------------------------------------------------------------------ logic sequences

def check_counters():
    """Up counter with wrap at 2^3, modulus 3 / 5 / 6 of a 3-bit counter, down counter with an initial value, a
    1-bit counter (modulus 2) and a modulus-1 counter; the reset level holds the counter at 0 meanwhile; falling
    and both-edge counting."""
    K = 26

    def build(c):
        dc(c)
        c.Clock("clk", TS, duty=.5)
        c.Clock("rst", 9 * TS, offset=3.25 * TS, duty=2 / 9)           # high on [3.25, 5.25) + 9 n  (ticks)
        c.Counter("up", "clk", 3)
        for m in (3, 5, 6):
            c.Counter(f"m{m}", "clk", 3, modulus=m)
        c.Counter("dn", "clk", 3, down=True, init=2)
        c.Counter("b1", "clk", 1)
        c.Counter("m1", "clk", 2, modulus=1)
        c.Counter("rs", "clk", 3, reset="rst")
        c.Counter("fe", "clk", 3, edge="fall")
        c.Counter("bo", "clk", 3, edge="both")
        for name, n in (("up", 3), ("m3", 3), ("m5", 3), ("m6", 3), ("dn", 3), ("b1", 1), ("m1", 2), ("rs", 3),
                        ("fe", 3), ("bo", 3)):
            probe(c, *(f"{name}.b{k}" for k in range(n)))
        return dict(stop=K * TS)

    def value(r, name, n):
        bits = [bit_seq(r, f"{name}.b{k}", TS, K, .125) for k in range(n)]
        return [sum(bits[k][j] << k for k in range(n)) for j in range(K)]

    def check(be, r, c):
        # rising edges at j Ts (the one at the start counts): the count after tick j is j + 1; sampled at (j + 1/8) Ts
        assert value(r, "up", 3) == [(j + 1) % 8 for j in range(K)], ("up", value(r, "up", 3))
        for m in (3, 5, 6):
            assert value(r, f"m{m}", 3) == [(j + 1) % m for j in range(K)], (m, value(r, f"m{m}", 3))
        assert value(r, "dn", 3) == [(2 - (j + 1)) % 8 for j in range(K)], ("down", value(r, "dn", 3))
        assert value(r, "b1", 1) == [(j + 1) % 2 for j in range(K)]
        assert value(r, "m1", 2) == [0] * K
        # reset level high on [3.25, 5.25) + 9 n ticks: the counter is 0 while it is high and its edges are ignored
        count, ref = 0, []
        for j in range(K):
            count = 0 if j % 9 in (4, 5) else (count + 1) % 8
            ref.append(count)
        assert value(r, "rs", 3) == ref, ("reset", value(r, "rs", 3), ref)
        # falling edges at (j + 1/2) Ts: j of them before (j + 1/8) Ts; both edges: 2 j + 1
        assert value(r, "fe", 3) == [j % 8 for j in range(K)], ("fall", value(r, "fe", 3))
        assert value(r, "bo", 3) == [(2 * j + 1) % 8 for j in range(K)], ("both", value(r, "bo", 3))
        return 0.
    return run_both(build, check, nsamp=8)



def compare_bit(r, bit, ref_fn, boundaries, ts=TS, what=""):
    """the probed bit at every sample not within 1e-6 ts of a boundary equals ref_fn(t) (an independent rule)"""
    t, y = r.samples(f"v(p.{bit})")
    bad = []
    for ti, yi in zip(t, y):
        if finite_min(abs(ti - b) for b in boundaries) <= 1e-6 * ts:
            continue
        if int(round(yi)) != ref_fn(ti):
            bad.append((round(ti / ts, 4), int(round(yi)), ref_fn(ti)))
    assert not bad, (what, bad[:6])


def check_flip_flops():
    """D / T / JK / SR flip-flops whose data inputs change at the clock edge (data is read at the left limit), with
    init 0 and 1; asynchronous set / reset levels (reset dominates, the clock is ignored while one is high)."""
    K = 30
    A = dict(period=2 * TS, offset=0., duty=.5)
    B = dict(period=3 * TS, offset=0., duty=1 / 3)
    lvl = lambda spec, t: level(spec["period"], spec["offset"], spec["duty"], t)

    def build(c):
        dc(c)
        c.Clock("clk", TS)
        c.Clock("a", **A)
        c.Clock("b", **B)
        c.FlipFlop("fd", "d", "clk", d="a")
        c.FlipFlop("fd1", "d", "clk", d="a", init=1)
        c.FlipFlop("ft", "t", "clk", t="b")
        c.FlipFlop("fj", "jk", "clk", j="a", k="b")
        c.FlipFlop("fs", "sr", "clk", s="a", r="b")
        c.FlipFlop("ff", "d", "clk", d="a", edge="fall")
        probe(c, "fd", "fd1", "ft", "fj", "fs", "ff")
        return dict(stop=K * TS)

    def check(be, r, c):
        seq = lambda name: bit_seq(r, name, TS, K, .25)
        refs = {"fd": [], "fd1": [], "ft": [], "fj": [], "fs": []}
        qt = qj = qs = 0
        for k in range(K):
            t = k * TS
            a, b = lvl(A, t), lvl(B, t)
            refs["fd"].append(a)
            refs["fd1"].append(a)
            qt = qt ^ b
            refs["ft"].append(qt)
            qj = {(0, 0): qj, (0, 1): 0, (1, 0): 1, (1, 1): 1 - qj}[(a, b)]
            refs["fj"].append(qj)
            qs = {(0, 0): qs, (0, 1): 0, (1, 0): 1, (1, 1): qs}[(a, b)]
            refs["fs"].append(qs)
        for name, ref in refs.items():
            assert seq(name) == ref, (name, seq(name), ref)
        # falling edges at (k + 1/2) Ts: the sample at (k + 1/4) Ts holds the value read at the previous fall
        fall = [0 if k == 0 else lvl(A, (k - .5) * TS) for k in range(K)]
        assert seq("ff") == fall, ("fall", seq("ff"), fall)
        return 0.
    return run_both(build, check, nsamp=8)


def check_async_set_reset():
    """Set and reset levels asserted at the same instant (reset wins), set alone, reset alone, set released while
    reset holds, the clock edge ignored while a level is high; against an event-by-event reference."""
    K = 40
    S = dict(period=7 * TS, offset=1.25 * TS, duty=3 / 7)       # high [1.25, 4.25) + 7 n
    R = dict(period=5 * TS, offset=1.25 * TS, duty=2 / 5)       # high [1.25, 3.25) + 5 n : rises with S
    Dd = dict(period=2 * TS, offset=0., duty=.5)

    def build(c):
        dc(c)
        c.Clock("clk", TS)
        c.Clock("s", **S)
        c.Clock("r", **R)
        c.Clock("dd", **Dd)
        c.FlipFlop("q", "d", "clk", d="dd", set="s", reset="r")
        probe(c, "q")
        return dict(stop=K * TS)

    def check(be, r, c):
        lvl = lambda spec, t: level(spec["period"], spec["offset"], spec["duty"], t)
        events = [(k * TS, "clk") for k in range(K)]
        for spec, tag in ((S, "s"), (R, "r")):
            n = 0
            while spec["offset"] + n * spec["period"] < K * TS:
                events.append((spec["offset"] + n * spec["period"], tag + "+"))
                events.append((spec["offset"] + n * spec["period"] + spec["duty"] * spec["period"], tag + "-"))
                n += 1
        events.sort(key=lambda e: (round(e[0], 12), e[1]))
        q, hist = 0, []
        for t, kind in events:
            rr, ss = lvl(R, t + 1e-6 * TS), lvl(S, t + 1e-6 * TS)       # levels just after the instant
            if kind == "clk":
                if not (rr or ss):
                    q = lvl(Dd, t)
            elif rr:
                q = 0
            elif ss:
                q = 1
            hist.append((t, q))

        def ref_fn(t):
            val = 0
            for te, qe in hist:
                if te <= t:
                    val = qe
            return val
        compare_bit(r, "q", ref_fn, [e[0] for e in events], what="async set / reset")
        return 0.
    return run_both(build, check, nsamp=20)


def check_latch_simultaneous():
    """Set and reset rising and falling at the same instants, overlapping windows, both dominances, init 1."""
    K = 24
    S = dict(period=4 * TS, offset=0., duty=.5)         # high [0, 2) + 4 n
    R = dict(period=4 * TS, offset=1. * TS, duty=.5)    # high [1, 3) + 4 n  (overlap [1, 2))
    E = dict(period=4 * TS, offset=0., duty=.5)         # same windows as S: both rise and fall together

    def build(c):
        dc(c)
        c.Clock("s", **S)
        c.Clock("r", **R)
        c.Clock("e", **E)
        for nm, dom, init in (("ld", "set", 0), ("lr", "reset", 0), ("li", "reset", 1)):
            c.Latch(nm, "s", "r", dominant=dom, init=init)
        c.Latch("lsame_s", "s", "e", dominant="set")
        c.Latch("lsame_r", "s", "e", dominant="reset", init=1)
        probe(c, "ld", "lr", "li", "lsame_s", "lsame_r")
        return dict(stop=K * TS)

    def check(be, r, c):
        lvl = lambda spec, t: level(spec["period"], spec["offset"], spec["duty"], t + 2e-9 * TS)
        bounds = [n * .5 * TS for n in range(2 * K + 1)]

        def make(dom, init, other):
            def fn(t):
                # scan intervals (n/2 Ts) in order, state holds when neither input is high
                q = init
                n = 0
                while n * .5 * TS <= t:
                    tm = (n + .5) * .5 * TS
                    s, rr = lvl(S, tm), lvl(other, tm)
                    q = (1 if dom == "set" else 0) if (s and rr) else 1 if s else 0 if rr else q
                    n += 1
                return q
            return fn
        # the latch writes its value at t = 0 from the levels present then
        for nm, dom, init, other in (("ld", "set", 0, R), ("lr", "reset", 0, R), ("li", "reset", 1, R),
                                     ("lsame_s", "set", 0, E), ("lsame_r", "reset", 1, E)):
            compare_bit(r, nm, make(dom, init, other), bounds, what=nm)
        return 0.
    return run_both(build, check, nsamp=8)


def check_one_shot():
    """A pulse of width w on a rising edge: edges inside the pulse ignored (or restarting it), width above and equal
    to the trigger period, a trigger exactly at the end of a pulse; reference: pulse intervals from the trigger list."""
    cases = [(.4 * TS, 1.0 * TS, False), (.4 * TS, 1.0 * TS, True), (1.0 * TS, 2.5 * TS, False),
             (1.0 * TS, 1.0 * TS, False), (1.0 * TS, .3 * TS, False), (.7 * TS, 1.6 * TS, True),
             (.7 * TS, 1.6 * TS, False)]
    stop = 10 * TS

    def build(c):
        dc(c)
        for i, (per, w, rt) in enumerate(cases):
            c.Clock(f"t{i}", per, duty=.25)
            c.OneShot(f"o{i}", f"t{i}", w, retrigger=rt)
        probe(c, *(f"o{i}" for i in range(len(cases))))
        return dict(stop=stop)

    def check(be, r, c):
        for i, (per, w, rt) in enumerate(cases):
            trig = [n * per for n in range(int(stop / per) + 2)]
            ivs, end = [], -1.
            for t in trig:
                if rt:
                    if t >= end:
                        ivs.append([t, t + w])
                    else:
                        ivs[-1][1] = t + w
                    end = t + w
                elif t >= end - 1e-12 * TS:
                    ivs.append([t, t + w])
                    end = t + w
            bounds = [x for iv in ivs for x in iv] + trig
            compare_bit(r, f"o{i}", lambda t: int(any(a <= t < b for a, b in ivs)), bounds, what=f"one-shot {i}")
        return 0.
    return run_both(build, check, nsamp=20)


def check_dead_time():
    """Dead time shorter than both phases: hi rises one delay after the input rises and falls with it, lo mirrored
    (never both high); dead time longer than the high pulse: hi never rises."""
    def build(c):
        dc(c)
        c.Clock("in", TS, duty=.7)
        c.DeadTime("dt", "in", .2 * TS)
        c.Clock("short", TS, duty=.3)
        c.DeadTime("ds", "short", .5 * TS)
        probe(c, "dt.hi", "dt.lo", "ds.hi", "ds.lo")
        return dict(stop=8 * TS)

    def check(be, r, c):
        d, per = .2 * TS, TS
        bounds = [k * per + x * per for k in range(10) for x in (0., .2, .7, .9)] + [k * per + x for k in range(10) for x in (.3 * per, .5 * per, .8 * per)]

        def hi(t):
            ph = (t % per) / per
            return int(.2 <= ph < .7)      # the rising edge at t = 0 is an edge of the run start: delayed as every other

        def lo(t):
            ph = (t % per) / per
            return int(.9 <= ph < 1.) if t < per else int(ph >= .9 or ph < 0.)
        compare_bit(r, "dt.hi", hi, bounds, what="hi")
        compare_bit(r, "dt.lo", lambda t: int((t % per) / per >= .9), [b for b in bounds], what="lo")
        t, y = r.samples("v(p.ds.hi)")
        assert all(v < .5 for ti, v in zip(t, y) if ti > .35 * TS), "hi rose although the pulse is shorter than the dead time"
        t1, y1 = r.samples("v(p.dt.hi)")
        t2, y2 = r.samples("v(p.dt.lo)")
        assert not any(a > .5 and b > .5 for a, b in zip(y1, y2)), "hi and lo overlap"
        return 0.
    return run_both(build, check, nsamp=20)


def check_gates_truth_tables():
    """Every combinational operator on 3 and 6 enumerated inputs (a random 64-entry lut included), with a zero
    delay and with a transport delay of 0.7 Ts that moves the output one interval."""
    rng = random.Random(5)
    table6 = [rng.randint(0, 1) for _ in range(64)]
    table3 = [0, 1, 1, 0, 1, 0, 0, 1]
    ops3 = ("and", "or", "nand", "nor", "xor", "xnor")
    K = 64

    def build(c):
        dc(c)
        for k in range(6):
            c.Clock(f"x{k}", 2 ** (k + 1) * TS, duty=.5)     # high on [0, 2^k Ts) + n 2^(k+1) Ts : bit k of the interval, inverted
        for op in ops3:
            c.Logic("g_" + op, op, ["x0", "x1", "x2"])
            c.Logic("d_" + op, op, ["x0", "x1", "x2"], delay=.7 * TS)
        c.Logic("mux", "mux", ["x0", "x1", "x2"])
        c.Logic("lut3", "lut", ["x0", "x1", "x2"], table=table3)
        c.Logic("lut6", "lut", [f"x{k}" for k in range(6)], table=table6)
        c.Logic("inv", "not", ["x3"])
        c.Logic("buf", "buf", ["x3"])
        probe(c, *(["g_" + o for o in ops3] + ["d_" + o for o in ops3] + ["mux", "lut3", "lut6", "inv", "buf"]))
        return dict(stop=K * TS)

    def check(be, r, c):
        def x(j, k):
            return 1 - ((j >> k) & 1)
        fns = {"and": lambda v: int(all(v)), "or": lambda v: int(any(v)), "nand": lambda v: 1 - int(all(v)),
               "nor": lambda v: 1 - int(any(v)), "xor": lambda v: sum(v) & 1, "xnor": lambda v: 1 - (sum(v) & 1)}
        for op, f in fns.items():
            assert bit_seq(r, "g_" + op, TS, K) == [f([x(j, k) for k in range(3)]) for j in range(K)], op
            got = bit_seq(r, "d_" + op, TS, K)
            assert got[1:] == [f([x(j - 1, k) for k in range(3)]) for j in range(1, K)], ("delayed " + op, got)
        assert bit_seq(r, "mux", TS, K) == [x(j, 1 + x(j, 0)) for j in range(K)], "mux"
        assert bit_seq(r, "lut3", TS, K) == [table3[sum(x(j, k) << k for k in range(3))] for j in range(K)], "lut3"
        assert bit_seq(r, "lut6", TS, K) == [table6[sum(x(j, k) << k for k in range(6))] for j in range(K)], "lut6"
        assert bit_seq(r, "inv", TS, K) == [1 - x(j, 3) for j in range(K)]
        assert bit_seq(r, "buf", TS, K) == [x(j, 3) for j in range(K)]
        return 0.
    return run_both(build, check)


def check_shift_register_chain():
    """200 flip-flops in a chain: the last output is the input pattern delayed by 199 clock periods; a chain of 500
    inverters inverts nothing (even) and one more inverts."""
    N = 200
    K = 230
    dat = dict(period=7 * TS, offset=.5 * TS, duty=3 / 7)

    def build(c):
        dc(c)
        c.Clock("clk", TS)
        c.Clock("dat", **dat)
        prev = "dat"
        for i in range(N):
            c.FlipFlop(f"f{i}", "d", "clk", d=prev)
            prev = f"f{i}"
        chain = "clk"
        for i in range(501):
            c.Logic(f"n{i}", "not", [chain])
            chain = f"n{i}"
        probe(c, "f0", f"f{N - 1}", "n499", "n500")
        return dict(stop=K * TS)

    def check(be, r, c):
        f0 = [level(dat["period"], dat["offset"], dat["duty"], k * TS) for k in range(K)]
        assert bit_seq(r, "f0", TS, K, .25) == f0
        assert bit_seq(r, f"f{N - 1}", TS, K, .25) == [0] * (N - 1) + f0[:K - N + 1]
        # n0 .. n499 are 500 inverters (even: the clock itself, high at j + 1/4), n500 makes it 501
        assert bit_seq(r, "n499", TS, K, .25) == [1] * K
        assert bit_seq(r, "n500", TS, K, .25) == [0] * K
        return 0.
    return run_both(build, check)



def check_logic_loops():
    """Zero-delay loops are refused with LogicLoopError naming the nodes: through a gate pair, a self-loop, the set
    input of a latch, the clock / asynchronous inputs of a flip-flop, the clock / reset of a counter, a one-shot's
    trigger, a mux; loops through a data input or through a delayed node are accepted."""
    refused = {
        "pair": lambda c: (c.Logic("a", "not", ["b"]), c.Logic("b", "buf", ["a"])),
        "self": lambda c: c.Logic("a", "not", ["a"]),
        "latch set": lambda c: c.Latch("l", "l", "clk"),
        "ff clock": lambda c: c.FlipFlop("f", "d", "f", d="clk"),
        "ff set": lambda c: c.FlipFlop("f", "d", "clk", d="clk", set="f"),
        "counter clock": lambda c: c.Counter("n", "n.b0", 2),
        "counter reset": lambda c: c.Counter("n", "clk", 2, reset="n.b1"),
        "one-shot": lambda c: c.OneShot("o", "o", 1e-4),
        "mux": lambda c: c.Logic("m", "mux", ["clk", "m", "clk"]),
        "nor latch": lambda c: (c.Logic("q", "nor", ["clk", "qb"]), c.Logic("qb", "nor", ["clk", "q"])),
    }
    accepted = {
        "ff data": lambda c: c.FlipFlop("f", "d", "clk", d="f"),
        "delayed loop": lambda c: (c.Logic("a", "not", ["b"], delay=1e-4), c.Logic("b", "buf", ["a"])),
        "inertial loop": lambda c: (c.Logic("a", "not", ["b"], delay=1e-4, inertial=True), c.Logic("b", "buf", ["a"])),
    }
    for be in BACKENDS:
        for name, build in refused.items():
            c = P.Circuit()
            dc(c)
            c.Clock("clk", TS)
            build(c)
            try:
                sim_of(c, be).transient(2 * TS, nsamp=4)
            except P.LogicLoopError as exc:
                assert exc.nodes and all(n in str(exc) for n in set(exc.nodes)), (name, exc)
                continue
            raise AssertionError(f"{be}: loop '{name}' was not refused")
        for name, build in accepted.items():
            c = P.Circuit()
            dc(c)
            c.Clock("clk", TS)
            build(c)
            sim_of(c, be).transient(2 * TS, nsamp=4)
    return 0.


def check_ring_oscillator_two_nodes():
    """A delayed inverter closed through a zero-delay buffer toggles every delay (transport), also with a delay that is
    not a multiple of the sampling grid; the loop is not a LogicLoopError."""
    d = .3 * TS

    def build(c):
        dc(c)
        c.Logic("a", "not", ["b"], delay=d)
        c.Logic("b", "buf", ["a"])
        probe(c, "a")
        return dict(stop=5 * TS)

    def check(be, r, c):
        ts = [e["t"] for e in r.events for ch in e["changes"] if ch[0] == "gate:a"]
        assert len(ts) >= 15 and np.allclose(ts[:15], [(k + 1) * d for k in range(15)], rtol=0, atol=1e-9 * TS), ts[:6]
        return 0.
    return run_both(build, check, nsamp=10)


def check_delayed_self_inverter():
    """n = not n with a transport delay toggles every delay (the closed ring of two nodes does).  Reference tools
    (deck `An NOT an DELAY=0.3m` through the writers): SIMPLIS toggles every 0.3 ms from its initial output 0 (0 on
    [0, 0.3) ms), ngspice gives no result; PLECS (NOT and its library Pulse Delay in a loop) toggles every 0.3 ms and
    holds the Pulse Delay's 'initial output' parameter on [0, 0.3) ms (0 or 1 as set); the engine starts from the
    fresh-start value not(init) = 1 (the node consistent with its inputs at t0, as after a constant history): the
    toggle instants agree in all three, the start level is a parameter in both tools, not a convention to follow."""
    d = .3 * TS

    def build(c):
        dc(c)
        c.Logic("n", "not", ["n"], delay=d)
        return dict(stop=5 * TS)

    def check(be, r, c):
        ts = [e["t"] for e in r.events for ch in e["changes"] if ch[0] == "gate:n"]
        assert len(ts) >= 15 and np.allclose(ts[:15], [(k + 1) * d for k in range(15)], rtol=0, atol=1e-9 * TS), ts
        return 0.
    return run_both(build, check, nsamp=10)



def check_delay_beyond_period():
    """A ZOH written 1.5, 2.5 and 3 clock periods after the sampling edge holds the sample of tick k from k + delay
    on (read at (j + 3/4) Ts, between the writes); the samples in flight stay in order.  PLECS on the 2.5-period case
    (a ramp u = t / Ts, native Zero Order Hold followed by the library Pulse Delay of 2.5 Ts, initial output -5; and the
    form its help prescribes for a sampled signal, Delay N = 2 with sample time [Ts, Ts / 2]): -5, -5, 0, 1, 2, 3, 4, 5
    at (j + 3/4) Ts, the engine's values; the SIMPLIS and ngspice writers refuse a delay of a clock period or more."""
    u = list(range(14))
    worst = 0.
    for d in (1.5, 2.5, 3.):
        def build(c):
            ramp_source(c, u)
            c.Clock("clk", TS)
            c.ZOH("z", "v(r)", "clk", delay=d * TS, y0=-5.)
            return dict(stop=10 * TS)

        def check(be, r, c):
            ref = [-5. if j + .75 - d < 0 else float(math.floor(j + .75 - d)) for j in range(10)]
            return close(mid(r, "z.y0", TS, 10, .75), ref, 5., 1e-12, "delay %g periods" % d)
        worst = finite_max(worst, run_both(build, check))
    return worst


def check_delays_up_to_one_period():
    """Computation delay of 0, 0.3, 0.75 and exactly one clock period on ZOH, DiscreteTF and DiscretePID (the delay of
    a full period gives the one-sample delay of the sampled value)."""
    u = [round(1 + 0.5 * k, 3) for k in range(16)]

    def build(c):
        ramp_source(c, u)
        c.Clock("clk", TS)
        for tag, d in (("d0", 0.), ("d3", .3), ("d75", .75), ("d1", 1.)):
            c.ZOH("z" + tag, "v(r)", "clk", delay=d * TS, y0=-5.)
            c.DiscreteTF("f" + tag, "v(r)", [1.], [1., -.5], "clk", delay=d * TS)
            c.DiscretePID("p" + tag, "v(r)", "clk", TS, kp=2., delay=d * TS)
        return dict(stop=12 * TS)

    def check(be, r, c):
        e = 0.
        for tag, d in (("d0", 0.), ("d3", .3), ("d75", .75), ("d1", 1.)):
            sh = lambda j: j + .5 - d       # time since tick 0 at the sample (j + 1/2) Ts
            zr = [-5. if sh(j) < 0 else u[math.floor(sh(j))] for j in range(12)]
            e = finite_max(e, close(mid(r, "z" + tag + ".y0", TS, 12), zr, 5., 1e-12, "zoh " + tag))
            fr = dtf_ref([1.], [1., -.5], u)
            fr = [0. if sh(j) < 0 else fr[math.floor(sh(j))] for j in range(12)]
            e = finite_max(e, close(mid(r, "f" + tag + ".y0", TS, 12), fr, 10., 1e-12, "tf " + tag))
            pr = [0. if sh(j) < 0 else 2. * u[math.floor(sh(j))] for j in range(12)]
            e = finite_max(e, close(mid(r, "p" + tag + ".y0", TS, 12), pr, 20., 1e-12, "pid " + tag))
        return e
    return run_both(build, check)


def check_coincident_clock_edges():
    """Clocks of equal period and offset, of periods T and T/2 whose edges coincide every period, and a clock edge at the
    same instant as a gate-schedule edge: blocks clocked at one instant all read the left limit (no read-after-write
    inside the instant)."""
    K = 14
    u = list(range(K + 2))

    def build(c):
        ramp_source(c, u)
        c.Clock("c1", TS)
        c.Clock("c1b", TS)
        c.Clock("c2", 2 * TS)
        c.ZOH("a", "v(r)", "c1")
        c.ZOH("b", "a.y0", "c1b")                       # equal clock: one-sample delay of a
        c.ZOH("slow", "v(r)", "c2")
        c.ZOH("fast", "slow.y0", "c1")                  # T / 2 reads T: reads the value before the coincident write
        # a capacitor charged through a switch whose schedule edge is at every second clock edge
        c.V("Vs", "s", "0", 5.)
        c.SW("S", "s", "x", .1, 1e12, "g")
        c.R("Rx", "x", "w", 100.)
        c.C("Cx", "w", "0", 1e-5)
        c.ZOH("cap", "v(w)", "c1")
        return dict(stop=K * TS)

    def check(be, r, c):
        e = 0.
        e = finite_max(e, close(mid(r, "a.y0", TS, K), u[:K], K, 1e-12, "a"))
        e = finite_max(e, close(mid(r, "b.y0", TS, K), [0.] + u[:K - 1], K, 1e-12, "b: one-sample delay"))
        e = finite_max(e, close(mid(r, "slow.y0", TS, K), [2 * (j // 2) for j in range(K)], K, 1e-12, "slow"))
        ref = [0.] + [2 * ((j - 1) // 2) for j in range(1, K)]
        e = finite_max(e, close(mid(r, "fast.y0", TS, K), ref, K, 1e-12, "fast reads slow's previous value"))
        # cap: charging while the switch is on, on at [0, 1), [2, 3) ... Ts: v(w) at the tick = left limit
        tau = (100. + .1) * 1e-5
        v, ref_cap = 0., []
        for j in range(K):
            ref_cap.append(v)                        # sampled at the tick (left limit)
            if j % 2 == 0:
                v = 5. + (v - 5.) * math.exp(-TS / tau)
        e = finite_max(e, close(mid(r, "cap.y0", TS, K), ref_cap, 5., 1e-9, "capacitor state at a coincident switch edge"))
        return e

    worst = 0.
    for be in BACKENDS:
        c = P.Circuit()
        build(c)
        sim = sim_of(c, be, 2 * TS, {"g": [(0., TS)]})
        r = sim.transient(K * TS, nsamp=4)
        finish(sim, be)
        worst = finite_max(worst, check(be, r, c))
    return worst


def check_rate_transitions_and_orbit():
    """Slow -> fast (3 : 1) and fast -> slow (1 : 2.5) transitions of a ramp; clocks of ratio 3 : 2 make an orbit of
    three periods; incommensurate clock periods are refused in a steady state with a QuasiPeriodicError that names the
    clock, but a transient runs and samples at the exact edges."""
    K = 18
    u = list(range(K + 1))

    def build(c):
        ramp_source(c, u)
        c.Clock("slow", 3 * TS)
        c.Clock("fast", TS)
        c.Clock("odd", 2.5 * TS, offset=.5 * TS)
        c.ZOH("zs", "v(r)", "slow")
        c.ZOH("zf", "zs.y0", "fast")
        c.ZOH("zo", "v(r)", "fast")
        c.ZOH("zq", "zo.y0", "odd")
        return dict(stop=K * TS)

    def check(be, r, c):
        e = 0.
        zs = [3 * (j // 3) for j in range(K)]
        e = finite_max(e, close(mid(r, "zs.y0", TS, K), zs, K, 1e-12, "slow"))
        zf = [0.] + [3. * ((j - 1) // 3) for j in range(1, K)]
        e = finite_max(e, close(mid(r, "zf.y0", TS, K), zf, K, 1e-12, "slow -> fast: left limit of the coincident edge"))
        # zq at the odd clock's edges 0.5 + 2.5 m: reads zo's value there = floor(t / Ts) (zo written at integer ticks)
        t, y = r.samples("zq.y0")
        ref = []
        for ti in t:
            m = math.floor((ti - .5 * TS) / (2.5 * TS) + 1e-12)
            ref.append(0. if m < 0 else float(max(0, math.floor(.5 + 2.5 * m - 1e-9))))
        # zo written at tick k holds u[k] = k; at the edge 0.5 + 2.5 m the value read is that of the last tick before it
        # (at an edge that coincides with a tick, the left limit: the value written at the previous tick)
        e = finite_max(e, close(y, ref, K, 1e-12, "fast -> slow"))
        return e
    worst = run_both(build, check, nsamp=4)

    for be in BACKENDS:
        c = P.Circuit()
        dc(c)
        c.Clock("c3", 1.5 * TS)
        c.ZOH("z", "v(u)", "c3")
        c.E("E1", "x", "0", "z.y0")
        c.R("Rx", "x", "o", 1.)
        c.C("Cx", "o", "0", 1e-4)
        sim = sim_of(c, be, TS)
        op = sim.steady_state(tol=1e-12)
        assert op.info["nper"] == 3 and abs(op.info["orbit_period"] - 3 * TS) <= 1e-15, op.info
        c = P.Circuit()
        dc(c)
        c.Clock("c3", TS / math.pi * 2.)
        c.ZOH("z", "v(u)", "c3")
        c.E("E1", "x", "0", "z.y0")
        c.R("Rx", "x", "o", 1.)
        c.C("Cx", "o", "0", 1e-4)
        try:
            sim_of(c, be, TS).steady_state()
        except P.QuasiPeriodicError as exc:
            assert "c3" in str(exc), str(exc)
        else:
            raise AssertionError("incommensurate clock accepted")
    return worst


def check_integrator_reset():
    """Reset of an integrator state to a value at rising and falling clock edges (the exact ramp restarts), of a TF
    state, and a reset coincident with the integrator's own clock edge."""
    def build(c):
        dc(c, 2.0)
        c.Integrator("I", "v(u)", x0=1.)
        c.Integrator("J", "v(u)", gain=-3.)
        c.Clock("ck", 3 * TS, offset=.5 * TS)
        c.Clock("cf", 3 * TS, duty=.5)
        c.Reset("rI", "I", "ck", value=-1.)
        c.Reset("rJ", "J", "cf", value=5., edge="fall")
        return dict(stop=10 * TS)

    def check(be, r, c):
        t, i = r.samples("I.y0")
        _, j = r.samples("J.y0")
        refI, refJ = [], []
        for ti in t:
            if ti < .5 * TS:
                refI.append(1. + 2. * ti)
            else:
                last = .5 * TS + 3 * TS * math.floor((ti - .5 * TS) / (3 * TS) + 1e-12)
                refI.append(-1. + 2. * (ti - last))
            if ti < 1.5 * TS:
                refJ.append(-3. * 2. * ti)
            else:
                last = 1.5 * TS + 3 * TS * math.floor((ti - 1.5 * TS) / (3 * TS) + 1e-12)
                refJ.append(5. - 6. * (ti - last))
        # the samples at a reset instant exist on both sides of the jump: compare away from the instants
        keep = [k for k, ti in enumerate(t) if finite_min(abs(ti - x) for x in (.5 * TS, 3.5 * TS, 6.5 * TS, 9.5 * TS,
                                                                         1.5 * TS, 4.5 * TS, 7.5 * TS)) > 1e-9 * TS]
        pick = lambda v: np.asarray(v, float)[keep]
        e = close(pick(i), pick(refI), 2., 1e-12, "reset on rise")
        return finite_max(e, close(pick(j), pick(refJ), 6., 1e-12, "reset on fall"))
    return run_both(build, check, nsamp=6)


def check_comparator_hysteresis_and_delay():
    """A triangle crossing a comparator with hysteresis and a propagation delay: the bit follows at the exact
    crossing instants plus the delay; init decides a bit that starts inside the hysteresis band."""
    def build(c):
        c.V("Vt", "r", "0", P.Triangle(0., 4., 8 * TS))
        c.R("Rr", "r", "0", 1.)
        c.Comparator("k", "v(r)", 2.0, hysteresis=1.0, delay=.25 * TS)
        dc(c, 2.0, "Vm", "m")
        c.Comparator("i0", "v(m)", 2.0, hysteresis=1.0, init=0)
        c.Comparator("i1", "v(m)", 2.0, hysteresis=1.0, init=1)
        return dict(stop=17 * TS)

    def check(be, r, c):
        # slope 1 V per Ts rising over [0, 4 Ts], falling over [4, 8]: rises through 2.5 at 2.5 Ts and falls through 1.5
        # at 6.5 Ts; the bit follows 0.25 Ts later
        ev = [(round(e["t"] / TS, 9), ch[2]) for e in r.events for ch in e["changes"] if ch[0] == "gate:k"]
        ref = [(2.75, 1), (6.75, 0), (10.75, 1), (14.75, 0)]
        assert len(ev) == len(ref) and all(abs(a - b) < 1e-7 and x == y for (a, x), (b, y) in zip(ev, ref)), ev
        return 0.
    return run_both(build, check, period=8 * TS, nsamp=8)


def check_regular_sampled_pwm():
    """Held (regular-sampled) duty against a sawtooth carrier: the comparator falls at k Ts + c(k Ts) Ts, with c
    sampled at the carrier start (duties strictly between 0 and 1)."""
    K = 12
    duty = [.1, .2, .35, .5, .65, .8, .95, .9, .1, .5, .3, .5]

    def build(c):
        ramp_source(c, duty)
        c.Clock("clk", TS)
        c.ZOH("z", "v(r)", "clk")
        c.Carrier("car", P.Sawtooth(0., 1., TS))
        c.Comparator("q", "z.y0", "car")
        return dict(stop=K * TS)

    def check(be, r, c):
        falls = [e["t"] / TS for e in r.events for ch in e["changes"] if ch[0] == "gate:q" and ch[2] == 0]
        ref = [k + d for k, d in enumerate(duty)]
        assert len(falls) == len(ref) and np.allclose(falls, ref, rtol=0, atol=1e-8), (falls, ref)
        return 0.
    return run_both(build, check, nsamp=8)


def check_regular_sampled_pwm_at_duty_zero_and_one():
    """A regular-sampled PWM whose held duty is 0 or 1 in some periods: the comparator bit has no pulse (or no gap)
    in those periods, so a counter on its rising edges counts the pulses (6) and one on the falling edges their ends (6).
    The carrier reset, the clock edge and the ZOH write it clocks are one instant: the comparator is judged once from
    the left limit (old duty, carrier at its top) to the right limit (new duty, carrier at 0), and a carrier that
    reaches a held duty of 1 exactly at its reset is judged with that instant, not as a crossing before it.
    Reference tools on the duties .5 0 .5 0 .5 1 .5 1 .5 (4-bit counter read after 9 periods): ngspice and SIMPLIS
    count 3 (they count glitch pulses of their own: their ZOH output follows the clock after an acquisition window);
    PLECS (native Zero Order Hold, a sawtooth Triangular Wave Generator, Comparator) has no glitch: q falls at 0.5, rises
    at 2, falls at 2.5, rises at 4, falls 4.5, rises 5, falls 6.5, rises 7, falls 8.5 ms - the ZOH update and the
    carrier reset of one instant are applied before the comparator is evaluated - and counts 5 rising edges with the
    start level (4 with a ripple counter of its library D flip-flops, which see no edge at t = 0)."""
    duty = [.5, 0., .5, 0., .5, 1., .5, 1., .5, 0., 0., .5]
    K = len(duty)

    def build(c):
        ramp_source(c, duty + [.5])
        c.Clock("clk", TS)
        c.ZOH("z", "v(r)", "clk")
        c.Carrier("car", P.Sawtooth(0., 1., TS))
        c.Comparator("q", "z.y0", "car")
        c.Counter("nr", "q", 4)
        c.Counter("nf", "q", 4, edge="fall")
        probe(c, *[f"nr.b{k}" for k in range(4)], *[f"nf.b{k}" for k in range(4)])
        return dict(stop=K * TS)

    def check(be, r, c):
        val = lambda name: [sum(bit_seq(r, f"{name}.b{k}", TS, K, .875)[j] << k for k in range(4)) for j in range(K)]
        # pulses of q: high on [k, k + d_k) of every period, merged with the next when d_k = 1
        starts, ends = [], []
        for k, d in enumerate(duty):
            if d > 0. and (k == 0 or duty[k - 1] < 1.):
                starts.append(k)
            if 0. < d < 1.:
                ends.append(k + d)
        rises = [sum(1 for t in starts if t <= j + .875) for j in range(K)]
        falls = [sum(1 for t in ends if t <= j + .875) for j in range(K)]
        assert val("nr") == rises, (val("nr"), rises)
        assert val("nf") == falls, (val("nf"), falls)
        return 0.
    return run_both(build, check, nsamp=8)




def check_discrete_in_steady_state():
    """Dead time, a one-shot and a counter-divided clock as the gate drive of a diode-clamped buck stage: the periodic
    orbit at the period start against the exact monodromy of the phase sequence (matrix exponentials)."""
    from scipy.linalg import expm

    def orbit(phases, L, C, R):
        Phi, g = np.eye(2), np.zeros(2)
        for ron, u, h in phases:
            a = np.array([[-ron / L, -1 / L], [1 / C, -1 / (R * C)]])
            m = np.zeros((3, 3))
            m[:2, :2] = a
            m[0, 2] = u / L
            e = expm(m * h)
            Phi, g = e[:2, :2] @ Phi, e[:2, :2] @ g + e[:2, 2]
        return np.linalg.solve(np.eye(2) - Phi, g)
    T, D, d, Vin, L, C, R = 20e-6, .4, 1.5e-6, 12., 100e-6, 10e-6, 4.
    rh, rl, vf, rd, W = .1, .1, .7, .05, .3 * 20e-6
    refs = {"deadtime": orbit([(rd, -vf, d), (rh, Vin, D * T - d), (rd, -vf, d), (rl, 0., T - D * T - d)], L, C, R),
            "oneshot": orbit([(rh, Vin, W), (rd, -vf, T - W)], L, C, R),
            "counter": orbit([(rh, Vin, T / 2), (rd, -vf, T / 2)], L, C, R)}
    worst = 0.
    for be in BACKENDS:
        for name, ref in refs.items():
            c = P.Circuit()
            c.V("Vin", "in", "0", Vin)
            if name == "deadtime":
                c.Clock("clk", T, duty=D)
                c.DeadTime("dt", "clk", d)
                c.SW("H", "in", "sw", rh, 1e9, gate="dt.hi")
                c.SW("Lw", "sw", "0", rl, 1e9, gate="dt.lo")
            elif name == "oneshot":
                c.Clock("clk", T, duty=.5)
                c.OneShot("os", "clk", W)
                c.SW("H", "in", "sw", rh, 1e9, gate="os")
            else:
                c.Clock("clk", T / 2, duty=.2)
                c.Counter("n", "clk", 1)
                c.SW("H", "in", "sw", rh, 1e9, gate="n.b0")
            c.D("Dfw", "0", "sw", vf, rd, 1e9)
            c.L("L1", "sw", "out", L)
            c.C("C1", "out", "0", C)
            c.R("RL", "out", "0", R)
            sim = P.Simulator(c, T, {}, backend=be)
            op = sim.steady_state(tol=1e-12)
            finish(sim, be)
            x = np.array([op.value("L1.i", "start"), op.value("v(out)", "start")])
            err = float(np.max(np.abs(x - ref)) / np.max(np.abs(ref)))
            assert err < 1e-8, (be, name, x, ref)
            worst = finite_max(worst, err)
    return worst


def check_first_edge_buffered_clock():
    """A buffer is transparent: a flip-flop on the clock edge at the start of the run reads the same data from `buf(x)`
    as from `x` (here x = the clock itself, left limit low)."""
    def build(c):
        dc(c)
        c.Clock("clk", TS, duty=.5)
        c.Logic("b", "buf", ["clk"])
        c.FlipFlop("direct", "d", "clk", d="clk")
        c.FlipFlop("buffered", "d", "clk", d="b")
        probe(c, "direct", "buffered")
        return dict(stop=4 * TS)

    def check(be, r, c):
        a, b = bit_seq(r, "direct", TS, 4, .25), bit_seq(r, "buffered", TS, 4, .25)
        assert a == b, (a, b)
    return run_both(build, check, nsamp=8)


# ------------------------------------------------------------------------------------------------ random networks

def _ref_network(spec, stop_ticks):
    """Event-driven evaluation of a random logic network (transport delays, left-limit flip-flop data) written from the
    documented rules; returns {node: [(t, value)]} change lists (values at t0 first)."""
    ops = {"and": lambda v: int(all(v)), "or": lambda v: int(any(v)), "xor": lambda v: sum(v) & 1,
           "nand": lambda v: 1 - int(all(v)), "nor": lambda v: 1 - int(any(v)), "not": lambda v: 1 - v[0],
           "buf": lambda v: v[0]}
    clocks, l1, ffs, cnts, l2 = spec["clocks"], spec["l1"], spec["ffs"], spec["cnts"], spec["l2"]
    q = 16                                                        # lattice: 1 / 16 Ts
    stop = stop_ticks * q
    val, func, pending = {}, {}, []

    def clock_level(name, k, left=False):
        per, off, duty = clocks[name]
        x = (k - (1e-6 if left else -1e-6)) / q
        x = (x - off) / per
        return int(x - math.floor(x) < duty)

    def evaluate(node, ins, op, delay, k, initial=False):
        f = ops[op]([val[i] for i in ins])
        if initial or delay == 0:
            val[node] = f
        elif f != func[node]:
            pending.append((k + int(round(delay * q)), node, f))
        func[node] = f

    history = {n: [] for n in list(clocks) + [n for n, *_ in l1] + [n for n, *_ in ffs] + [n for n, *_ in l2]
               + [f"{n}.b{b}" for n, *_ in cnts for b in range(2)]}

    def record(k):
        for n in history:
            if not history[n] or history[n][-1][1] != val[n]:
                history[n].append((k / q, val[n]))

    # the left limit at t0: clock levels just before t0, gates settled on them; the edges at t0 then act as at any
    # instant (start-inclusive run)
    for n in clocks:
        val[n] = clock_level(n, 0, left=True)
    for node, ins, op, delay in l1:
        evaluate(node, ins, op, delay, 0, initial=True)
    for node, *_ in ffs:
        val[node] = 0
    for node, *_ in cnts:
        val[node + ".b0"] = val[node + ".b1"] = 0
    for node, ins, op, delay in l2:
        evaluate(node, ins, op, delay, 0, initial=True)
    cnt_state = {n: 0 for n, *_ in cnts}
    for k in range(0, stop + 1):
        arrivals = [p for p in pending if p[0] == k]
        clk_change = any(clock_level(n, k) != clock_level(n, k, left=True) for n in clocks)
        if not arrivals and not clk_change:
            if k == 0:
                record(0)
            continue
        pending[:] = [p for p in pending if p[0] != k]
        prev = dict(val)
        for _, node, f in arrivals:
            val[node] = f
        for n in clocks:
            val[n] = clock_level(n, k)
        for node, ins, op, delay in l1:
            evaluate(node, ins, op, delay, k)
        for node, clk, d in ffs:
            if prev[clk] == 0 and val[clk] == 1:
                val[node] = prev[d]
        for node, clk in cnts:
            if prev[clk] == 0 and val[clk] == 1:
                cnt_state[node] = (cnt_state[node] + 1) % 4
                val[node + ".b0"], val[node + ".b1"] = cnt_state[node] & 1, cnt_state[node] >> 1
        for node, ins, op, delay in l2:
            evaluate(node, ins, op, delay, k)
        record(k)
    return history


def _random_network(seed):
    rng = random.Random(seed)
    clocks = {f"c{i}": (rng.choice([1., 2., 3., 4.]), rng.choice([.25, .5, .75]), rng.choice([.25, .5, .75]))
              for i in range(4)}
    gate_ops = ["and", "or", "xor", "nand", "nor", "not", "buf"]
    delays = [0., 0., 3 / 16, 7 / 16, 1.4375]

    def gate(name, pool):
        op = rng.choice(gate_ops)
        n = 1 if op in ("not", "buf") else rng.choice([2, 3])
        return (name, [rng.choice(pool) for _ in range(n)], op, rng.choice(delays))
    l1 = []
    for i in range(4):
        l1.append(gate(f"g{i}", list(clocks) + [g[0] for g in l1]))
    pool1 = list(clocks) + [g[0] for g in l1]
    ffs = [(f"f{i}", rng.choice(pool1), rng.choice(pool1)) for i in range(3)]
    cnts = [(f"n{i}", rng.choice(pool1)) for i in range(2)]
    pool2 = pool1 + [f[0] for f in ffs] + [f"{n}.b{b}" for n, _ in cnts for b in range(2)]
    l2 = []
    for i in range(4):
        l2.append(gate(f"h{i}", pool2 + [g[0] for g in l2]))
    return dict(clocks=clocks, l1=l1, ffs=ffs, cnts=cnts, l2=l2)


def check_random_logic_networks():
    """Fourteen random networks of clocks, gates with transport delays, flip-flops with data read at the left limit,
    counters and a second layer of gates, against an event-driven reference written from the documented rules."""
    K = 40
    for seed in range(14):
        spec = _random_network(seed)
        ref = _ref_network(spec, K)
        for be in BACKENDS:
            c = P.Circuit()
            dc(c)
            for n, (per, off, duty) in spec["clocks"].items():
                c.Clock(n, per * TS, offset=off * TS, duty=duty)
            for node, ins, op, delay in spec["l1"] + spec["l2"][:0]:
                c.Logic(node, op, ins, delay=delay * TS)
            for node, clk, d in spec["ffs"]:
                c.FlipFlop(node, "d", clk, d=d)
            for node, clk in spec["cnts"]:
                c.Counter(node, clk, 2)
            for node, ins, op, delay in spec["l2"]:
                c.Logic(node, op, ins, delay=delay * TS)
            probe(c, *ref)
            sim = sim_of(c, be)
            r = sim.transient(K * TS, nsamp=32)
            finish(sim, be)
            for name, hist in ref.items():
                def at(t):
                    v = hist[0][1]
                    for tt, vv in hist:
                        if tt <= t + 1e-12:
                            v = vv
                    return v
                t, y = r.samples(f"v(p.{name})")
                bad = [(round(ti / TS, 4), int(round(yi)), at(ti / TS)) for ti, yi in zip(t, y)
                       if abs((ti / TS * 16) % 1 - .5) < 1e-6 and int(round(yi)) != at(ti / TS)]
                assert not bad, (seed, be, name, bad[:4], spec)
    return 0.



def check_delayed_edge_with_coincident_data_change():
    """A flip-flop clocked by a delayed copy of a clock reads, at that edge, the data at the left limit even when the data
    changes at the same instant: the delayed edge b + 0.5 Ts and the fall of the data clock `a` coincide every second
    period (1, 3, 5, ... Ts); q = a at the left limit = 1 each time, q = not a = 0 each time.  Reference tools on the
    same deck (writers): SIMPLIS takes the new data (q = 0 at 1, 3, 5, 7 ms: its event order of two independent
    simultaneous edges), ngspice 0, 1, 0, 0 (its ramped edges decide); a data change at the clock edge is a hold
    violation in hardware, the engine keeps its documented, deterministic rule (left limit), as a shift register of
    flip-flops on one clock needs it.  PLECS documents the same rule for its D flip-flop (D of the previous simulation
    step is latched); its run (library D flip-flop, clock delayed by the library Pulse Delay) gives qa = 1 at 1 and 3
    ms and 0 at 5 and 7 ms: where the delayed edge lands a rounding step after the data change it latches the new
    data, so its result follows the floating-point order of the two edges."""
    K = 24

    def build(c):
        dc(c)
        c.Clock("a", 2 * TS, duty=.5)
        c.Clock("b", 2 * TS, offset=.5 * TS, duty=.25)
        c.Logic("bd", "buf", ["b"], delay=.5 * TS)
        c.Logic("na", "not", ["a"])
        c.FlipFlop("qa", "d", "bd", d="a")
        c.FlipFlop("qn", "d", "bd", d="na")
        probe(c, "qa", "qn")
        return dict(stop=K * TS)

    def check(be, r, c):
        qa, qn = bit_seq(r, "qa", TS, K, .25), bit_seq(r, "qn", TS, K, .25)
        assert qa[1:] == [1] * (K - 1), qa
        assert qn[1:] == [0] * (K - 1), qn
    return run_both(build, check, nsamp=8)



def main():
    import time
    checks = [v for k, v in sorted(globals().items()) if k.startswith("check_") and callable(v)]
    for chk in checks:
        t = time.time()
        if hasattr(chk, "row") or chk.__name__ == "run":
            chk()
            continue
        chk()
        name = chk.__name__[len("check_"):]
        print(f"PASS adversarial discrete {name}: both backends ({time.time() - t:.1f} s)")


if __name__ == "__main__":
    main()
