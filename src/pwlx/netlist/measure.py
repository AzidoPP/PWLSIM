"""Full-span measurements, exact integrals and directed threshold crossing times."""
import math

import numpy as np
import pwlsim as P
from scipy.linalg import matrix_balance

from ._engine_access import signal_intervals
from .grids import integer
from .syntax import ElaborationError


def signal(probe):
    """Build an engine coefficient mapping, preserving literal punctuation in names."""
    if probe.kind == "v":
        coeffs = {}
        for n, sign in zip(probe.names, (1., -1.)):
            if n.lower() not in ("gnd", "0"):
                key = f"v({n})"
                coeffs[key] = coeffs.get(key, 0.) + sign
        return coeffs
    suffix = {"i": ".i", "vc": ".v", "q": ".q"}[probe.kind]
    return {probe.names[0] + suffix: 1.}


def _support(row, matrix):
    used = row != 0
    while used.any():
        affects = used | np.any(matrix[used, :] != 0, axis=0)
        if np.array_equal(used, affects):
            break
        used = affects
    return used


def _brackets(lo, hi, M, r, c, state, level):
    """Return endpoints separating crossings of one exact exponential trajectory.

    In balanced coordinates the dynamic derivative w satisfies w'=Bw and
    ||w(t+s)||2 <= exp(mu*s)||w(t)||2 for s>=0, mu=lambda_max((B+B.T)/2).
    Integrating this bound excludes a threshold or proves that y' retains its
    sign. A near-equilibrium state has small w even when its absolute bias is large.
    """
    offset = c - level
    support = _support(r, M)
    if not support.any():
        yield lo, offset, 0.
        yield hi, offset, 0.
        return
    r = r[support]
    matrix = M[np.ix_(support, support)]
    v1 = r @ matrix
    v2 = v1 @ matrix
    active = np.flatnonzero(v1)
    monotone = not len(active) or not v2.any()
    if not monotone:
        k = active[np.argmax(abs(v1[active]))]
        monotone = np.array_equal(v2, (v2[k] / v1[k]) * v1)
    eps = np.finfo(float).eps
    # A value propagated across the piece carries the rounding of the piece's start state (a source ramp from 1
    # to 0 ends at a few ulps of 1, not of 0): that magnitude belongs to the resolvable amplitude as well.
    base = float(abs(r) @ abs(state(lo)[support]))

    def point(t):
        z = state(t)[support]
        y = float(r @ z + offset)
        # Dot-product cancellation at the level sets the resolvable amplitude.
        tol = float((abs(r) @ abs(z) + base + abs(c) + abs(level)) * (8*eps))
        return z, y, tol

    z0, y0, tol0 = point(lo)
    _, y1, tol1 = point(hi)
    yield lo, y0, tol0
    if monotone:
        yield hi, y1, tol1
        return
    varying = np.any(matrix != 0., axis=1)
    D = matrix[varying, :]
    B, (scale, _) = matrix_balance(D[:, varying], permute=False, separate=True)
    mu = float(np.linalg.eigvalsh(.5*B+.5*B.T)[-1]) + 16*eps*np.linalg.norm(B, 1)
    output = r[varying] * scale
    out_norm = math.hypot(*output)
    deriv_norm = math.hypot(*(output @ B))
    todo = [(lo, hi, z0, y0, tol0, y1, tol1)]
    while todo:
        left, right, zl, yl, tl, yr, tr = todo.pop()
        mid = left + (right-left)*.5
        if mid == left or mid == right:
            yield right, yr, tr
            continue
        w = (D @ zl) / scale
        strength = math.hypot(*w)
        if strength == 0.:
            yield right, yr, tr
            continue
        dt = right-left
        exponent = dt*mu
        if exponent < 690:
            integral = (math.expm1(exponent)/mu if exponent != 0. else dt) * (1+32*eps)
            variation = integral * out_norm * strength
            if abs(yl) > variation+tl or abs(yl)+variation <= tl:
                yield right, yr, tr
                continue
            change = integral * min(deriv_norm*strength, out_norm*math.hypot(*(B @ w)))
            if abs(output @ w) > change + 8*eps*(abs(output) @ abs(w)):
                yield right, yr, tr
                continue
        zm, ym, tm = point(mid)
        todo.append((mid, right, zm, ym, tm, yr, tr))
        todo.append((left, mid, zl, yl, tl, ym, tm))


def _root(left, right, sign_left, value):
    for _ in range(100):
        mid = left + (right-left)*.5
        if mid in (left, right):
            break
        v = value(mid)
        if v == 0.:
            return mid
        if (v > 0) == (sign_left > 0):
            left = mid
        else:
            right = mid
    return left + (right-left)*.5


def _crossings(intervals, level, direction):
    last_sign = 0
    last_time = zero_time = None
    for lo, hi, M, r, c, state in intervals:
        for t, y, tol in _brackets(lo, hi, M, r, c, state, level):
            sign = 1 if y > tol else -1 if y < -tol else 0
            if not sign:
                if zero_time is None and last_sign:
                    zero_time = t
                continue
            if last_sign and sign != last_sign and (not direction or sign == direction):
                if zero_time is not None:
                    yield zero_time
                elif t == lo or last_time == t:
                    yield t
                else:
                    yield _root(last_time, t, last_sign, lambda u: float(r @ state(u) + (c-level)))
            last_sign, last_time, zero_time = sign, t, None


def crossings(result, expr, level, direction):
    """Yield strict directed crossings. A jump crosses at its event time."""
    parts = getattr(result, "parts", (result,))
    intervals = (interval for part in parts for interval in signal_intervals(part, expr))
    yield from _crossings(intervals, level, direction)


def exact_peak(result, expr):
    """Compare both sides of every event and all resolved stationary extrema."""
    low, high = math.inf, -math.inf
    t_low = t_high = None
    for part in getattr(result, "parts", (result,)):
        for a, b, matrix, row, const, state in signal_intervals(part, expr):
            derivative = (a, b, matrix, row @ matrix, 0., state)
            for t in (a, *_crossings((derivative,), 0., 0), b):
                y = float(row @ state(t) + const)
                if y < low:
                    low, t_low = y, t
                if y > high:
                    high, t_high = y, t
    return dict(min=low, t_min=t_low, max=high, t_max=t_high)


def measurements(deck, result):
    """Return {measure name: value} for one evaluated time-domain operating point."""
    if deck.measures and isinstance(result, P.ACResult):
        raise ElaborationError(deck.measures[0].pos, "time-domain measures require .tran or .steady")
    values = {}
    for m in deck.measures:
        try:
            if m.op == "efficiency":
                out, source = m.refs
                delivered = -result.power(source)
                if delivered <= 0:
                    raise ElaborationError(m.pos, f"{source!r} must deliver positive average power")
                value = result.power(out) / delivered
            else:
                expr = signal(m.probe)
                if m.op == "avg":
                    value = result.avg(expr)
                elif m.op == "rms":
                    value = result.rms(expr)
                elif m.op == "peak":
                    value = exact_peak(result, expr)["max"]
                else:
                    level = m.values[0]
                    if not math.isfinite(level):
                        raise ElaborationError(m.pos, "crossing level must be finite")
                    occurrence = integer(m.values[1], m.pos, "occurrence") if len(m.values)>1 else 1
                    events = crossings(result, expr, level, 1 if m.edge == "rise" else -1)
                    for _ in range(occurrence):
                        value = next(events)
                    if m.op == "period":
                        value = next(events) - value
            values[m.name] = float(value)
        except StopIteration:
            raise ElaborationError(m.pos, f"{m.name}: insufficient {m.edge} crossings inside the recorded span") from None
        except (P.PWLError, KeyError) as exc:
            raise ElaborationError(m.pos, f"{m.name}: {exc}") from None
    return values
