"""Analytic-suite cases (src/pwlx/analytic) run against the external tools with their closed forms.

mixed-stiff-<ratio>-slow  symmetric RC bridge, common mode exp(-t/1000 s), difference mode exp(-t/tau_fast)
beating-fourier-<bits>    two lossless LC tanks, L=1 and 1+2^-bits; c_k of A.v - B.v, 16 harmonics
multiplier-3-split-load   three-stage half-wave multiplier, split load packets; per-diode charge Q,
                          stage swings and output ripple N(N+1)Q/(2C)
The circuits are the suite's own (same builders, same values); the theory columns are the suite's
closed forms. Derived observables (Fourier coefficients, swings) are evaluated identically on the
engine result and on each tool's sampled window (metrics.DERIVED).
"""
import math
from dataclasses import replace

import numpy as np
import pwlsim as P

from .cases import Case, as_time_deck
from .metrics import DERIVED, phase_mesh


def _titled(deck, title):
    return replace(deck, title=title)


def mixed_stiff(ratio, window="slow"):
    cap, slow = 1., 1000.
    shunt = slow / cap
    link = 2 * shunt / (ratio - 1)
    fast = cap / (1 / shunt + 2 / link)
    common, difference = 1., 2.
    c = P.Circuit()
    for node, value in (("a", common + difference), ("b", common - difference)):
        c.C("C" + node, node, "0", cap, v0=value)
        c.R("R" + node, node, "0", shunt)
    c.R("link", "a", "b", link)
    span = 2.5 * (slow if window == "slow" else fast)
    sim = P.Simulator(c, span, steps=23)
    t = phase_mesh(span)
    u, v = common * np.exp(-t / slow), difference * np.exp(-t / fast)
    theory = {}
    # Exact window integrals of u, v, u^2, uv, v^2 over [0, span].
    iu = -slow * math.expm1(-span / slow)
    iv = -difference * fast * math.expm1(-span / fast)
    iuu = -slow / 2 * math.expm1(-2 * span / slow)
    rate = 1 / slow + 1 / fast
    iuv = -difference * math.expm1(-span * rate) / rate
    ivv = -difference**2 * fast / 2 * math.expm1(-2 * span / fast)
    for name, sign in (("Ca.v", 1.), ("Cb.v", -1.)):
        theory[name, "wave"] = u + sign * v
        theory[name, "avg"] = (iu + sign * iv) / span
        theory[name, "rms"] = math.sqrt((iuu + 2 * sign * iuv + ivv) / span)
        theory[name, "end"] = common * math.exp(-span / slow) + sign * difference * math.exp(-span / fast)
    deck = _titled(as_time_deck(sim, "tran"), f"suite mixed-stiff {ratio:.0e} {window}")
    return Case("suite", f"mixed-stiff-{ratio:.0e}-{window}", deck, "Ca.v", theory,
                lambda s=sim, T=span: s.transient(T, nsamp=41), names=("Ca.v", "Cb.v"))


def _segment_fourier(t, y, span, harmonics):
    """Exact c_k = (1/S) int y e^{-jkwt} dt of the linear interpolant of a sampled window."""
    out = np.empty(harmonics + 1, complex)
    dt = np.diff(t)
    keep = dt > 0
    t0, t1, y0, y1 = t[:-1][keep], t[1:][keep], y[:-1][keep], y[1:][keep]
    h = t1 - t0
    out[0] = np.sum(h * (y0 + y1) / 2) / span
    w0 = 2 * math.pi / span
    for k in range(1, harmonics + 1):
        w = k * w0
        e0, e1 = np.exp(-1j * w * t0), np.exp(-1j * w * t1)
        m = (y1 - y0) / h
        # int (y0 + m (t - t0)) e^{-jwt} = [ (y)/(-jw) e^{-jwt} ] - m/(-jw) int e^{-jwt}
        first = (y1 * e1 - y0 * e0) / (-1j * w)
        second = m * (e1 - e0) / (-1j * w) ** 2
        out[k] = np.sum(first - second) / span
    return out


def beating(bits, harmonics=16):
    from pwlx.analytic import beating as B
    span = 2.1
    c, l2 = B.beat_circuit(bits)
    sim = P.Simulator(c, span, steps=19)
    _, _, _, series = B.moments(l2, span, harmonics)
    title = f"suite beating-fourier {bits}"
    signal = "A.v-B.v"

    def from_window(t, y, T):
        coef = _segment_fourier(t, np.asarray(y["A.v"]) - np.asarray(y["B.v"]), T, harmonics)
        return {(signal, "fourier"): coef, (signal, "fourier-eform"): coef}, {signal: float(np.max(abs(coef)))}

    def from_engine(r):
        auto = np.asarray(r.fourier("A.v - B.v", harmonics))
        eform = np.asarray(r.fourier("A.v - B.v", harmonics, method="eform"))
        return {(signal, "fourier"): auto, (signal, "fourier-eform"): eform}, {signal: float(np.max(abs(auto)))}
    DERIVED[title] = (from_window, from_engine)
    deck = _titled(as_time_deck(sim, "tran"), title)
    theory = {(signal, "fourier"): series, (signal, "fourier-eform"): series}
    return Case("suite", f"beating-fourier-{bits}", deck, "A.v", theory,
                lambda s=sim: s.transient(span, nsamp=59), names=("A.v", "B.v"))


def multiplier_split_load(n=3):
    from pwlx.analytic.rectification import multiplier, packet_levels
    amplitude, capacitance, charge = 2., 0.1, 0.001
    q = charge / capacitance
    sim = multiplier(n, amplitude, capacitance, charge, "split")
    seed = {f"{k}{j}": (1 if k == "P" and j == 1 else 2) * amplitude for k in ("P", "S") for j in range(1, n+1)}
    high, pre = packet_levels(n, amplitude, q, 0.5)
    title = f"suite multiplier-{n}-split-load"
    swings = [f"S{j}.v" for j in range(1, n+1)] + [f"v(s{n})"]

    def from_window(t, y, T):
        vals = {(s, "swing"): float(np.max(y[s]) - np.min(y[s])) for s in swings if s in y}
        return vals, {}

    def from_engine(r):
        vals = {}
        for s in swings:
            peak = r.peak(s)
            vals[s, "swing"] = peak["max"] - peak["min"]
        return vals, {}
    DERIVED[title] = (from_window, from_engine)
    theory = {(f"S{j}.v", "swing"): high[j-1] - pre[j-1] for j in range(1, n+1)}
    theory[f"v(s{n})", "swing"] = n * (n + 1) / 2 * q
    for j in range(1, n+1):
        for prefix in ("transfer", "clamp"):
            theory[f"{prefix}{j}.i", "avg"] = charge / 1.
    deck = _titled(as_time_deck(sim, "steady"), title)
    names = (f"v(s{n})", *[f"{k}{j}.v" for k in ("P", "S") for j in range(1, n+1)],
             *[f"{p}{j}.{x}" for p in ("transfer", "clamp") for j in range(1, n+1) for x in ("i", "v")])
    def native():
        # The suite's own call sequence (tests/switched.py multiplier_packets, seed fraction 1): bounded
        # budget first, the default budget after an iteration-limit stop without engine errors.
        options = dict(x0=seed, origin=0, tol=1e-12, nsamp=160)
        try:
            return sim.steady_state(**options, max_iter=40, max_transient=60)
        except P.ConvergenceError as exc:
            if "after 40 iterations" not in str(exc) or getattr(exc, "engine_errors", 0):
                raise
            return sim.steady_state(**options)
    return Case("suite", f"multiplier-{n}-split-load", deck, f"v(s{n})", theory, native, names=names)


def suite():
    yield mixed_stiff(1e12)
    yield mixed_stiff(1e8)
    yield beating(28)
    yield beating(36)
    yield multiplier_split_load(3)
