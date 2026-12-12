"""Generators of stiff configurations from the exact resistor stamps, their exponential tables, the choice of the
arithmetic a configuration is propagated in, and the extended-precision flow."""
from decimal import Decimal, DecimalException, localcontext
import math
import sys

import numpy as np

from .constants import (EV_DOFF, EV_DON, EV_IRR, EV_TRIG, MACHINE_EPSILON, EVENT_RELATIVE_TOLERANCE, PAIR_UNIT,
                        TAYLOR_NORM_LIMIT,
                        EXTENDED_DIGITS)
from .segments import RATE, tracking_states

# A pair (hi, lo) of binary64 arrays holds hi + lo with |lo| <= ulp(hi) / 2; its operations are built from the error-free
# transformations (Knuth's two-sum, Dekker's split product; C++ pair.hpp / precise_flow.cpp: the same operations in the
# same order, products by fused multiply-add).  Relative error of each operation on normalized pairs, u = 2^-53
# (Joldes, Muller, Popescu 2017, "JMP"):
#   pair_add / pair_plus / pair_minus  the accurate pair sum (JMP Algorithm 6): 3 u^2 + O(u^3), also under cancellation
#   pair_times / pair_scaled           pair times binary64 (JMP Algorithm 7): 1.5 u^2 + 4 u^3
#   pair_mul                           pair times pair, the low x low product dropped (JMP Algorithm 10): 7 u^2
#   pair_over                          pair over a positive integer (JMP Algorithm 13): 3.5 u^2
#   pair_divide                        pair over pair: q1 = RN(a_hi / b_hi), the remainder r1 = a - b q1 by pair_times
#                                      and pair_add (|r1| <= 3 u |a| + O(u^2), its error 1.5 u^2 |a| + O(u^3)), q2 and
#                                      r2 alike (error O(u^3) |a|), q3 = RN(r2_hi / b_hi) (|r2 - b q3| = O(u^3) |a|),
#                                      then q1 + q2 exact and the accurate sum with q3: 4.5 u^2 + O(u^3)
# so PAIR_UNIT = 2^-103 = 8 u^2 bounds each of them.  A row times a pair vector (_running_sums, C++ pair_dot) has the
# componentwise bound of Ogita, Rump and Oishi's Dot2 instead (no relative bound under cancellation).


def _decimal(values):
    return np.vectorize(Decimal.from_float, otypes=[object])(np.asarray(values, dtype=float))


# ---- pairs of binary64 arrays

def _two_sum(a, b):
    s = a + b
    v = s - a
    return s, (a - (s - v)) + (b - v)


def _quick_two_sum(a, b):
    s = a + b
    return s, b - (s - a)


def _split(a):
    c = 134217729.0 * a
    high = c - (c - a)
    return high, a - high


def _product_error(a, b, sa=None, sb=None):
    """Rounding error of the elementwise products a * b (Dekker's split, no fused multiply-add needed)."""
    p = a * b
    a1, a2 = _split(a) if sa is None else sa
    b1, b2 = _split(b) if sb is None else sb
    return ((a1 * b1 - p) + a1 * b2 + a2 * b1) + a2 * b2


def pair(hi):
    hi = np.asarray(hi, dtype=float)
    return hi, np.zeros_like(hi)


def pair_add(a, b):
    s, e = _two_sum(a[0], b[0])
    t, f = _two_sum(a[1], b[1])
    s, e = _quick_two_sum(s, e + t)
    return _quick_two_sum(s, e + f)


def pair_neg(a):
    return -a[0], -a[1]


def pair_mul(a, b):
    """Elementwise product (broadcasting)."""
    p = a[0] * b[0]
    e = _product_error(a[0], b[0]) + (a[0] * b[1] + a[1] * b[0])
    return _quick_two_sum(p, e)


def pair_times(a, factor):
    """a * factor for a binary64 factor."""
    p = a[0] * factor
    return _quick_two_sum(p, _product_error(a[0], factor) + a[1] * factor)


def pair_divide(a, b):
    """Elementwise quotient a / b of two pairs (broadcasting)."""
    q1 = a[0] / b[0]
    r = pair_add(a, pair_neg(pair_times(b, q1)))
    q2 = r[0] / b[0]
    r = pair_add(r, pair_neg(pair_times(b, q2)))
    q3 = r[0] / b[0]
    s, e = _quick_two_sum(q1, q2)
    return pair_add((s, e), (q3, np.zeros_like(q3)))


_CHUNK = 1 << 20                # elements of the product array formed at once


def pair_matmul(a, b):
    """(a_hi + a_lo) @ (b_hi + b_lo): every entry a row times a column by the operations of the C++ pair_matmul in
    its order (_running_sums: exact products a_hi b_hi, their running sum with the two-sum error of every step, the
    products with a low word in binary64)."""
    ah, al = np.asarray(a[0], dtype=float), np.asarray(a[1], dtype=float)
    bh, bl = np.asarray(b[0], dtype=float), np.asarray(b[1], dtype=float)
    m, K = ah.shape
    cols = bh.shape[1]
    hi = np.empty((m, cols))
    lo = np.empty((m, cols))
    sa, sb = _split(ah), _split(bh)
    skip = (ah == 0.0) & (al == 0.0)
    step = max(1, _CHUNK // max(1, (K + 1) * cols))
    for i0 in range(0, m, step):
        i1 = min(m, i0 + step)
        x = ah[i0:i1, :, None]
        y = bh[None, :, :]
        p = x * y
        e = _product_error(x, y, (sa[0][i0:i1, :, None], sa[1][i0:i1, :, None]), (sb[0][None], sb[1][None]))
        cross = x * bl[None] + al[i0:i1, :, None] * y
        out = _running_sums(p, e, cross, skip[i0:i1, :, None])
        hi[i0:i1], lo[i0:i1] = out[0], out[1]
    return hi, lo


def pair_solve(matrix, rhs):
    """Solve (matrix_hi + matrix_lo) w = rhs (rhs a pair) by Gaussian elimination with partial pivoting in pair
    arithmetic, the rows and then the columns scaled by powers of two to a largest entry in [1/2, 1) (exact).
    Returns w as a pair, or None for an exactly singular matrix."""
    n = matrix[0].shape[0]
    largest = np.max(np.abs(matrix[0]), axis=1)
    if not np.all(largest > 0):
        return None
    rows = np.ldexp(1.0, -np.frexp(largest)[1])[:, None]
    columns = np.ldexp(1.0, -np.frexp(np.max(np.abs(matrix[0] * rows), axis=0))[1])[None, :]
    a = (matrix[0] * rows * columns, matrix[1] * rows * columns)
    b = (rhs[0] * rows, rhs[1] * rows)
    for k in range(n):
        pivot = k + int(np.argmax(np.abs(a[0][k:, k])))
        if a[0][pivot, k] == 0.0:
            return None
        if pivot != k:
            for x in a + b:
                x[[k, pivot]] = x[[pivot, k]]
        if k + 1 == n:
            break
        factors = pair_divide((a[0][k + 1:, k], a[1][k + 1:, k]), (a[0][k, k], a[1][k, k]))
        f = (factors[0][:, None], factors[1][:, None])
        # a row with a zero factor is left as it is (the C++ pair_solve skips it)
        keep = ((factors[0] == 0.0) & (factors[1] == 0.0))[:, None]
        row = (a[0][k, k + 1:][None, :], a[1][k, k + 1:][None, :])
        old = (a[0][k + 1:, k + 1:], a[1][k + 1:, k + 1:])
        a0, a1 = pair_add(old, pair_neg(pair_mul(f, row)))
        a[0][k + 1:, k + 1:], a[1][k + 1:, k + 1:] = np.where(keep, old[0], a0), np.where(keep, old[1], a1)
        row = (b[0][k][None, :], b[1][k][None, :])
        old = (b[0][k + 1:], b[1][k + 1:])
        b0, b1 = pair_add(old, pair_neg(pair_mul(f, row)))
        b[0][k + 1:], b[1][k + 1:] = np.where(keep, old[0], b0), np.where(keep, old[1], b1)
    w = (np.zeros_like(b[0]), np.zeros_like(b[0]))
    for i in range(n - 1, -1, -1):
        r = (b[0][i:i + 1], b[1][i:i + 1])
        if i + 1 < n:
            known = pair_matmul((a[0][i:i + 1, i + 1:], a[1][i:i + 1, i + 1:]), (w[0][i + 1:], w[1][i + 1:]))
            r = pair_add(r, pair_neg(known))
        q = pair_divide(r, (a[0][i, i], a[1][i, i]))
        w[0][i], w[1][i] = q[0][0], q[1][0]
    return w[0] * columns.T, w[1] * columns.T


# ---- the physical generator of a configuration

def physical_rows(net, algebraic):
    """State rows of the generator and the output rows from the exact resistor stamps (the binary64 stamp sums
    G0 and their two-sum low words G0_tail), solved in pair arithmetic: (M, Y) as pairs of N x N and n_out x N
    arrays (rows n.. of M zero), or None for a configuration singular in that arithmetic."""
    key = algebraic.key
    n, N = net.n, net.N
    matrix, rhs, replaced, (selector, direct) = net.physical_system(key, algebraic.cons_x is not None)
    tail = getattr(net, 'G0_tail', None)
    tail = np.zeros_like(matrix) if tail is None else np.array(tail, dtype=float)
    tail[net.sw_rows] = 0
    tail[replaced] = 0
    w = pair_solve((np.asarray(matrix, dtype=float), tail), pair(rhs))
    if w is None:
        return None
    ab = pair_add(pair_matmul(pair(selector), w), pair(direct))
    if algebraic.cons_x is not None:
        normal = pair_matmul(pair(algebraic.cons_x), ab)
        ab = pair_add(ab, pair_neg(pair_matmul(pair(algebraic.cons_P), normal)))
    Y = pair_add(pair_matmul(pair(net.Ysel), w), pair(net.Ydir))
    tracking = tracking_states(net, key)
    if tracking:
        coefs = np.array([sb.coef for sb in net.seg if sb.kind == RATE and sb.x in tracking], dtype=float)
        rows = pair_matmul(pair(coefs), Y)
        rows = (rows[0][:, :n].copy(), rows[1][:, :n].copy())
        system = (np.eye(len(tracking)) - rows[0][:, tracking], -rows[1][:, tracking])
        rows[0][:, tracking] = 0.0
        rows[1][:, tracking] = 0.0
        solved = pair_solve(system, pair_matmul(rows, ab))
        if solved is None:
            return None
        ab[0][tracking], ab[1][tracking] = solved
    M = (np.zeros((N, N)), np.zeros((N, N)))
    M[0][:n], M[1][:n] = ab
    return M, Y


def physical_levels(generator, n, h, L):
    """E-form exponentials e^{M h 2^-j} - I, j = 0 .. L, of a generator pair in pair arithmetic: Taylor terms at
    level L (|M| h 2^-L <= TAYLOR_NORM_LIMIT / 4) to the pair unit, then doublings E <- 2 E + E E.  Rows :n."""
    x = pair_times((generator[0][:n], generator[1][:n]), math.ldexp(h, -L))
    e = term = x
    scale = np.max(np.abs(x[0])) if x[0].size else 0.0
    k = 1
    while scale > 0:
        k += 1
        term = pair_divide(pair_matmul((term[0][:, :n], term[1][:, :n]), x), (float(k), 0.0))
        e = pair_add(e, term)
        if np.max(np.abs(term[0])) <= PAIR_UNIT * np.max(np.abs(e[0])):
            break
    levels = [None] * (L + 1)
    levels[L] = e
    for j in range(L - 1, -1, -1):
        square = pair_matmul((e[0][:, :n], e[1][:, :n]), e)
        e = pair_add(pair_times(e, 2.0), square)
        levels[j] = e
    return levels


def _pair_transpose(a):
    return a[0].T, a[1].T


def pair_gramian(generator, start, duration):
    """Mean over [0, duration] of z z^T for z' = M z, z(0) = start (pairs): Taylor terms of W' = M W + W M^T on a
    step of norm <= 1/4 (duration 2^-depth), then equal halves joined, W <- (W + (I + E) W (I + E)^T) / 2 with
    E <- 2 E + E E (the recurrence of record._FactoredPiece, in pair arithmetic)."""
    M = generator
    mean = pair_mul((start[0][:, None], start[1][:, None]), (start[0][None, :], start[1][None, :]))
    if not duration:
        return mean
    magnitude = np.abs(M[0])
    norm = max(magnitude.sum(axis=0).max(), magnitude.sum(axis=1).max()) * duration
    depth = max(0, math.ceil(math.log2(max(1.0, norm * 4))))
    x = pair_times(M, math.ldexp(duration, -depth))
    step = (np.zeros_like(x[0]), np.zeros_like(x[0]))
    exponential, term = x, mean
    k = 0
    while True:
        k += 1
        left = pair_matmul(x, term)
        term = pair_divide(pair_add(left, _pair_transpose(left)), (float(k), 0.0))
        share = pair_divide(term, (float(k + 1), 0.0))
        mean = pair_add(mean, share)
        step = pair_add(step, exponential)
        if (np.max(np.abs(share[0])) <= PAIR_UNIT * np.max(np.abs(mean[0]))
                and np.max(np.abs(exponential[0])) <= PAIR_UNIT * max(np.max(np.abs(step[0])), 1.0)):
            break
        exponential = pair_divide(pair_matmul(exponential, x), (float(k + 1), 0.0))
    for _ in range(depth):
        left = pair_matmul(step, mean)
        cross = pair_matmul(left, _pair_transpose(step))
        joined = pair_add(pair_add(left, _pair_transpose(left)),
                          pair_times(pair_add(cross, _pair_transpose(cross)), 0.5))
        mean = pair_add(mean, pair_times(joined, 0.5))
        step = pair_add(pair_times(step, 2.0), pair_matmul(step, step))
    return mean


# ---- the arithmetic of a configuration

def current_guard_rate(net, algebraic):
    """Largest rate (1/s) at which a diode current reads capacitive states in this configuration: the current guard
    of a conducting diode, and the current an off diode of finite on-resistance r_on > 0 starts to carry when it turns
    on (its voltage guard over r_on: the node voltages are continuous at the turn-on), as the sum over capacitor
    voltages of |c_k| / C_k and over capacitor charges of |c_k|.  A binary64 state carries a voltage to eps |v|, so
    such a current is read to eps |v| |c|, which against the current C |v| / h that the capacitances carry over a
    base step h is eps h times this rate.  The off diodes count because the turn-on is located in the configuration
    before it: where the current after it cannot be read from a binary64 state, its start must not be one either."""
    n = net.n
    kinds = list(net.x_kind[:n])
    voltage = np.array([k == 'C' for k in kinds], dtype=bool)
    charge = np.array([k == 'CQ' for k in kinds], dtype=bool)
    if not (voltage.any() or charge.any()):
        return 0.0
    weights = np.where(voltage, np.asarray(net.w_diag[:n], dtype=float), 1.0)
    per_state = np.where(voltage, 1.0 / weights, np.where(charge, 1.0, 0.0))
    guard_kinds = np.asarray(algebraic.ev_kind)
    guards = np.abs(np.asarray(algebraic.Cev, dtype=float)[:, :n])
    conducting = np.flatnonzero((guard_kinds == EV_DOFF) | (guard_kinds == EV_IRR))
    rate = float(np.max(guards[conducting] @ per_state)) if len(conducting) else 0.0
    for i in np.flatnonzero(guard_kinds == EV_DON):
        ron = net.d_el[algebraic.ev_el[i]].p['ron']
        if 0.0 < ron < np.inf:
            rate = max(rate, float(guards[i] @ per_state) / ron)
    return rate


def state_measure(net, error, table):
    """Largest column of an error of a base-step table (E = Phi - I) in energy coordinates (sqrt of the
    stored-energy weight): per unit of the initial value for energy-weighted states, per unit of the column's
    own effect for inputs and states without an energy weight; rows of states without a weight are not read."""
    n, N = net.n, net.N
    weights = np.asarray(net.w_diag[:n], dtype=float)
    rows = np.flatnonzero(weights > 0)
    if not len(rows):
        return 0.0
    root = np.sqrt(weights[rows])
    numerator = root @ error[rows]
    effect = np.abs(np.asarray(table)[rows])
    effect[np.arange(len(rows)), rows] = np.abs(1.0 + np.asarray(table)[rows, rows])
    denominator = root @ effect
    own = np.zeros(N)
    own[rows] = root
    denominator = np.maximum(denominator, own)
    ok = denominator > 0
    return float(np.max(numerator[ok] / denominator[ok])) if ok.any() else 0.0


def slow_projector(net, M, h):
    """Spectral projector of M onto its invariant subspace of the eigenvalues whose own rounding per base step,
    eps |lambda| h, is within the event tolerance (the modes that a base step does not damp out of reach of the
    rounding).  The ordered real Schur form is taken in energy coordinates (sqrt of the stored-energy weights);
    the projector is returned in the coordinates of M.  None where M has no such eigenvalue."""
    from scipy.linalg import schur, solve_sylvester
    n, N = net.n, M.shape[0]
    w = np.ones(N)
    weights = np.asarray(net.w_diag[:n], dtype=float)
    w[:n] = np.sqrt(np.where(weights > 0, weights, 1.0))
    scaled = M * w[:, None] / w[None, :]
    limit = EVENT_RELATIVE_TOLERANCE / (MACHINE_EPSILON * h)
    T, Q, k = schur(scaled, output='real', sort=lambda re, im: math.hypot(re, im) <= limit)
    if k == 0:
        return None
    if k == N:
        return np.eye(N)
    X = solve_sylvester(T[:k, :k], -T[k:, k:], -T[:k, k:])
    projector = Q[:, :k] @ (np.hstack((np.eye(k), X)) @ Q.T)
    return projector / w[:, None] * w[None, :]


def structural_error(net, algebraic, h, table, doublings):
    """First-order relative error per base step of the binary64 tables of a configuration (energy coordinates,
    precise.state_measure).  The generator is rounded entrywise by eps |M|, and every level of the doubling chain
    rounds its table to eps of its entries, which near the finest level are those of |M| h 2^-j; propagated over
    the base step, each of these perturbs the modes that survive a base step (the slow projector P) by
    eps h |P| |M| |P|, while the damped modes forget it.  The doublings + 2 roundings (generator, Taylor base,
    one per doubling) are independent: they add like a random walk (probabilistic rounding-error analysis,
    Higham and Mary 2019), sqrt(doublings + 2) times one of them."""
    projector = slow_projector(net, algebraic.M, h)
    if projector is None:
        return 0.0
    magnitude = np.abs(projector)
    bound = magnitude @ (np.abs(algebraic.M) @ magnitude)
    return math.sqrt(doublings + 2) * state_measure(net, MACHINE_EPSILON * h * bound[:net.n], table)


# ---- certified inverse of a rejected binary64 factorization

def _solve(matrix, rhs):
    """Partial-pivoted elimination with all right-hand sides in the working precision."""
    matrix, rhs = matrix.copy(), rhs.copy()
    for col in range(len(matrix)):
        pivot = col + np.argmax(abs(matrix[col:, col]))
        if pivot != col:
            matrix[[col, pivot]] = matrix[[pivot, col]]
            rhs[[col, pivot]] = rhs[[pivot, col]]
        factors = matrix[col + 1:, col:col + 1] / matrix[col, col]
        matrix[col + 1:, col + 1:] -= factors * matrix[col, col + 1:]
        rhs[col + 1:] -= factors * rhs[col]
    for row in range(len(matrix) - 1, -1, -1):
        rhs[row] = (rhs[row] - matrix[row, row + 1:] @ rhs[row + 1:]) / matrix[row, row]
    return rhs


def _physical_matrix(net, matrix, replaced):
    g = _decimal(matrix)
    tail = getattr(net, 'G0_tail', None)
    if tail is not None:
        tail = tail.copy()
        tail[net.sw_rows] = 0
        tail[replaced] = 0
        g += _decimal(tail)
    return g


def _has_voltage_loop(net, matrix):
    """A cycle of ideal voltage equations sums to an exact zero row in the physical matrix."""
    nn = net.nn
    rows = matrix[nn:]
    candidates = ~np.any(rows[:, nn:], axis=1)
    tail = getattr(net, 'G0_tail', None)
    if tail is not None:
        candidates &= ~np.any(tail[nn:], axis=1)
    parent = list(range(nn + 1))

    def root(node):
        while parent[node] != node:
            node = parent[node]
        return node

    for row in rows[candidates, :nn]:
        ends = np.flatnonzero(row)
        if len(ends) > 2:
            continue
        if not len(ends):
            return True
        a = ends[0]
        b = ends[1] if len(ends) == 2 else nn
        if abs(row[a]) != 1 or (b != nn and row[b] != -row[a]):
            continue
        a, b = root(a), root(b)
        if a == b:
            return True
        parent[a] = b
    return False


def certified_solve(net, matrix, rhs, dr, dc):
    """Certify the inverse in the supplied row and column scales, then return the physical solution."""
    if _has_voltage_loop(net, matrix):
        return None, 0.0
    size = len(matrix)
    with localcontext() as context:
        context.prec = EXTENDED_DIGITS
        row, col = _decimal(dr)[:, None], _decimal(dc)
        a = _physical_matrix(net, matrix, []) * row * col
        identity = _decimal(np.eye(size))
        try:
            result = _solve(a, np.hstack((_decimal(rhs) * row, identity)))
        except DecimalException:
            return None, 0.0
        inv = result[:, rhs.shape[1]:]
        # Bound the residual of the stored inverse, including physical-stamp rounding,
        # dot products and row sums. A norm below one proves invertibility by the
        # Neumann series, independently of pivots produced by elimination.
        gamma = Decimal(4 * size + 8).scaleb(1 - context.prec)
        residual = abs(identity - a @ inv) + gamma * (abs(a) @ abs(inv) + identity)
        # Each nodal coefficient is a same-sign sum of positive resistor
        # conductances. The additions' TwoSum residuals are exact. Rounding
        # the reciprocal residuals costs at most eps² times that conductance
        # sum, and rounding their combined low word costs eps times |low|.
        nn = net.nn
        if nn:
            eps = Decimal.from_float(sys.float_info.epsilon)
            tail = getattr(net, 'G0_tail', None)
            low = _decimal(tail[:nn, :nn]) if tail is not None else Decimal(0)
            high = _decimal(matrix[:nn, :nn])
            subnormal = Decimal.from_float(math.ulp(0.0)) * (len(net.out_names) + 1)
            uncertainty = eps**2 * abs(high + low) + eps * abs(low)
            uncertainty += ((high != 0) | (low != 0)) * subnormal
            scaled = uncertainty * row[:nn] * col[:nn]
            residual[:nn] += (1 + gamma) * (scaled @ abs(inv[:nn]))
        if max(residual.sum(axis=1)) >= 1:
            return None, 0.0
        rcond = 1 / (max(abs(a).sum(axis=0)) * max(abs(inv).sum(axis=0)))
        w = np.asarray(result[:, :rhs.shape[1]] * col[:, None], dtype=float)
        return (w, float(rcond)) if np.isfinite(w).all() else (None, 0.0)


# ---- the precise flow: pair states on pair tables

# A pair state is an array (2, N): its binary64 value (hi) and the low word (lo) with |lo| <= ulp(hi) / 2.

def pair_state(z):
    """The pair state of a binary64 state (low word zero), or a copy of a pair state."""
    z = np.asarray(z, dtype=float)
    if z.ndim == 2:
        return z.copy()
    out = np.zeros((2,) + z.shape)
    out[0] = z
    return out


def _pair_out(hi, lo):
    out = np.empty((2,) + np.shape(hi))
    out[0], out[1] = _two_sum(hi, lo)
    return out


def pair_plus(a, b):
    """a + b for pair arrays (2, ...), the accurate pair sum (pair_add)."""
    out = np.empty((2,) + np.broadcast(a[0], b[0]).shape)
    out[0], out[1] = pair_add((a[0], a[1]), (b[0], b[1]))
    return out


def pair_minus(a, b):
    """a - b for pair arrays (2, ...), the accurate pair sum (pair_add)."""
    out = np.empty((2,) + np.broadcast(a[0], b[0]).shape)
    out[0], out[1] = pair_add((a[0], a[1]), (-b[0], -b[1]))
    return out


def pair_scaled(a, factor):
    """a * factor for a pair array and a binary64 factor."""
    p = a[0] * factor
    return _pair_out(p, _product_error(a[0], factor) + a[1] * factor)


def pair_over(a, k):
    """a / k for a pair array and a positive integer k (exact in binary64)."""
    q1 = a[0] / k
    p = q1 * k
    r = (a[0] - p) - _product_error(q1, float(k)) + a[1]
    return _pair_out(q1, r / k)


def _running_sums(p, e, cross, skip):
    """Pair sums over axis 1 of a row times a column, by the operations of the C++ pair_dot / pair_matmul in their
    order: s, the running binary64 sum from 0 of the exact products' high words p; c, the running binary64 sum from 0
    of ((the two-sum error of each step of s + the product's error e) + the cross term a_hi b_lo + a_lo b_hi); the
    result two_sum(s, c).  A term whose row entry is zero (skip) is skipped there, here added as -0.0, which leaves
    every binary64 sum unchanged.  Error (Ogita, Rump, Oishi 2005, Dot2): |result - exact| <= u |exact| + gamma_K^2
    sum |a_hi b_hi| + gamma_K sum (|a_hi b_lo| + |a_lo b_hi|) + |a_lo b_lo|, gamma_K = K u / (1 - K u), u = 2^-53
    (constants.PAIR_UNIT derives the unit of a pair product from it)."""
    shape = list(p.shape)
    shape[1] = 1
    zero = np.zeros(shape)
    p = np.where(skip, -0.0, p)
    s = np.add.accumulate(np.concatenate((zero, p), axis=1), axis=1)
    prev, nxt = s[:, :-1], s[:, 1:]
    v = nxt - prev
    terms = np.where(skip, -0.0, (((prev - (nxt - v)) + (p - v)) + e) + cross)
    c = np.add.accumulate(np.concatenate((zero, terms), axis=1), axis=1)[:, -1]
    return _pair_out(s[:, -1], c)


class PairRows:
    """Rows (hi, lo) of a pair matrix with the Dekker split of hi, applied to pair vectors (2, K) and pair column
    blocks (2, K, J): every product hi x hi exact, the sums by two-sums in the order of the C++ pair_dot
    (_running_sums), the products with a low word in binary64."""
    __slots__ = ('hi', 'lo', 'h1', 'h2', 'abs', 'skip')

    def __init__(self, hi, lo=None):
        self.hi = np.ascontiguousarray(hi, dtype=float)
        self.lo = np.zeros_like(self.hi) if lo is None else np.ascontiguousarray(lo, dtype=float)
        self.h1, self.h2 = _split(self.hi)
        self.abs = np.abs(self.hi)
        self.skip = (self.hi == 0.0) & (self.lo == 0.0)

    @property
    def nbytes(self):
        return 5 * self.hi.nbytes + self.skip.nbytes

    def __matmul__(self, x):
        xh, xl = x[0], x[1]
        b1, b2 = _split(xh)
        if xh.ndim == 1:
            p = self.hi * xh
            e = ((self.h1 * b1 - p) + self.h1 * b2 + self.h2 * b1) + self.h2 * b2
            return _running_sums(p, e, self.hi * xl + self.lo * xh, self.skip)
        h1, h2 = self.h1[:, :, None], self.h2[:, :, None]
        hi, lo = self.hi[:, :, None], self.lo[:, :, None]
        p = hi * xh[None]
        e = ((h1 * b1[None] - p) + h1 * b2[None] + h2 * b1[None]) + h2 * b2[None]
        return _running_sums(p, e, hi * xl[None] + lo * xh[None], self.skip[:, :, None])


def pair_decimal(p):
    """Decimal values of a pair array (exact to the extended digits)."""
    with localcontext() as context:
        context.prec = EXTENDED_DIGITS
        return _decimal(p[0]) + _decimal(p[1])


# Taylor terms of a tile at the Taylor level: |M|_1 w <= TAYLOR_NORM_LIMIT / 4 = 1/16, so the term k is at most
# 16^-k / k! of the state and the terms beyond SERIES_TERMS (16^-17 / 17! < 2^-110) are below the pair unit.
SERIES_TERMS = 16


class PreciseFlow:
    """Generator, output and guard rows of a configuration from its exact stamps (pairs), its pair tables (levels
    0 .. top, top = the Taylor level s + 2 where |M|_1 h 2^-top <= TAYLOR_NORM_LIMIT / 4) and the pair-state
    trajectories of the precise flow: steps on the tables down to the Taylor level, the Taylor series of the
    generator within a tile of that level."""

    def __init__(self, net, algebraic, rows, levels=None, h=None):
        self.state_count = net.n
        self.size = net.N
        self._algebraic = algebraic
        self._net = net
        self.rows = rows
        self.h = h
        self._levels = list(levels) if levels is not None else []
        self.top = len(self._levels) - 1
        self._tables = {}
        self._generator = self._guards = self._diodes = self._decimals = None
        # bytes of what the flow holds beyond the rows (the configuration's: config._Alg.pair_rows); what it builds
        # later is reported to charge (the cache's account of the configuration or of its propagator)
        self.charge = None
        self.nbytes = self._step_bytes = sum(2 * x[0].nbytes for x in self._levels)

    def _grow(self, nbytes, per_step=False):
        """Count bytes built (per_step: tables of the base step h, released when they are rebuilt for another)."""
        self.nbytes += nbytes
        if per_step:
            self._step_bytes += nbytes
        if self.charge is not None:
            self.charge(nbytes)

    def envelope(self, z):
        """Componentwise bound of the pair arithmetic's spread over a state (binary64 values z, (N,) or (N, J)): the step
        tables mix the components, so every energy-weighted state carries a few units of PAIR_UNIT of the largest
        energy-coordinate component sqrt(w_k) |z_k| over its own sqrt(w_i) (unit and scale invariant); inputs and
        states without an energy weight their own |z_i|."""
        root = self._tables.get('root')
        if root is None:
            n = self.state_count
            w = np.zeros(self.size)
            w[:n] = np.asarray(self._net.w_diag[:n], dtype=float)
            root = self._tables['root'] = np.sqrt(np.where(w > 0, w, 0.0))
        a = np.abs(z)
        weighted = root > 0
        if not weighted.any():
            return a
        largest = (a[weighted] * (root[weighted] if a.ndim == 1 else root[weighted, None])).max(axis=0)
        out = a.copy()
        if a.ndim == 1:
            out[weighted] = np.maximum(a[weighted], largest / root[weighted])
        else:
            out[weighted] = np.maximum(a[weighted], largest[None, :] / root[weighted, None])
        return out

    def ensure_tables(self, h):
        """The pair tables of the base step h, levels 0 .. s + 2 (built on first use for a flow that came without
        them: the decision flow of a configuration, or a recorded piece of the C++ backend)."""
        if self._levels and self.h == h:
            return
        n = self.state_count
        norm = np.abs(self.rows[0][0]).sum(axis=0).max() * h
        s = 0 if norm <= TAYLOR_NORM_LIMIT else int(math.ceil(math.log2(norm / TAYLOR_NORM_LIMIT)))
        released = self._step_bytes
        self._levels = physical_levels(self.rows[0], n, h, s + 2)
        self.top, self.h, self._tables, self._step_bytes = s + 2, h, {}, 0
        self._grow(-released)
        self._grow(sum(2 * x[0].nbytes for x in self._levels), per_step=True)

    @property
    def generator(self):
        """The generator's state rows as PairRows."""
        if self._generator is None:
            n = self.state_count
            self._generator = PairRows(self.rows[0][0][:n], self.rows[0][1][:n])
            self._grow(self._generator.nbytes)
        return self._generator

    def _projection(self):
        """(p, k) of the constraint manifold z -> z - p k z (binary64; None without constraints)."""
        if 'manifold' not in self._tables:
            manifold = self._algebraic.manifold()
            self._tables['manifold'] = None if manifold is None else tuple(np.asarray(m, dtype=float)
                                                                            for m in manifold)
        return self._tables['manifold']

    def _projected(self, table):
        """The table of a step between projections, Pi (I + E) Pi - I, Pi = I - p k, of a pair table E (state rows):
        E - p k E - E p k + p k E p k - p k."""
        projection = self._projection()
        if projection is None:
            return table
        n = self.state_count
        p, k = projection
        left = pair_matmul(pair(p[:n]), pair_matmul(pair(k[:, :n]), table))
        step = pair_add(table, pair_neg(left))
        right = pair_add(pair_matmul(step, pair(p)), pair(p[:n]))
        return pair_add(step, pair_neg(pair_matmul(right, pair(k))))

    def table(self, level):
        """PairRows of the step table of a tile, Pi e^{M h 2^-level} Pi - I (state rows), level 0 .. top: applied to
        any state it gives the stepped state on the constraint manifold."""
        rows = self._tables.get(level)
        if rows is None:
            rows = self._tables[level] = PairRows(*self._projected(self._levels[level]))
            self._grow(rows.nbytes, per_step=True)
        return rows

    def reader(self, level):
        """PairRows of the step table of a level stacked over the guard and guard-slope rows read after the step,
        [E; G (I + E)]: one product gives the increment and the guard values and slopes of the stepped state."""
        key = ('reader', level)
        rows = self._tables.get(key)
        if rows is None:
            n = self.state_count
            table = self.table(level)
            guards = self._guard_rows()[2]
            after = pair_add((guards.hi, guards.lo), pair_matmul((guards.hi[:, :n], guards.lo[:, :n]),
                                                                (table.hi, table.lo)))
            rows = self._tables[key] = PairRows(np.vstack((table.hi, after[0])), np.vstack((table.lo, after[1])))
            self._grow(rows.nbytes, per_step=True)
        return rows

    def stacked(self, levels):
        """The readers of several levels stacked (one product gives the stepped states and their guard readings at
        all of them)."""
        key = ('stacked',) + tuple(levels)
        rows = self._tables.get(key)
        if rows is None:
            parts = [self.reader(j) for j in levels]
            rows = self._tables[key] = PairRows(np.vstack([r.hi for r in parts]), np.vstack([r.lo for r in parts]))
            self._grow(rows.nbytes, per_step=True)
        return rows

    def _diode_rows(self):
        if self._diodes is None:
            net = self._net
            Y = self.rows[1]
            Ydi = np.array([Y[0][net.d_irow], Y[1][net.d_irow]])
            Ydv = np.array([Y[0][net.d_vrow], Y[1][net.d_vrow]])
            if net.nd:
                column = Ydv[:, :, net.n + net.ic]
                vf = np.zeros_like(column)
                vf[0] = -np.asarray(net.d_vf, dtype=float)
                Ydv[:, :, net.n + net.ic] = pair_plus(column, vf)
            self._diodes = Ydi, Ydv
        return self._diodes

    @property
    def Ydi(self):
        """Diode current rows (2, nd, N)."""
        return self._diode_rows()[0]

    @property
    def Ydv(self):
        """Diode voltage rows minus the forward voltage (2, nd, N)."""
        return self._diode_rows()[1]

    def output_row(self, coefficients, constant, column):
        """The pair row of an output expression sum_j c_j y_j + constant (constant in the given column)."""
        Y = self.rows[1]
        row = PairRows(Y[0].T, Y[1].T) @ pair_state(np.asarray(coefficients, dtype=float))
        add = np.zeros_like(row)
        add[0, column] = constant
        return pair_plus(row, add)

    def _guard_rows(self):
        """Oriented guard rows in the configuration's event order and their time derivatives (built on first use)."""
        if self._guards is None:
            net, algebraic = self._net, self._algebraic
            Cev = np.asarray(algebraic.Cev, dtype=float)
            guards = np.zeros((2,) + Cev.shape)
            guards[0] = Cev
            Ydi, Ydv = self._diode_rows()
            for i, (kind, element) in enumerate(zip(algebraic.ev_kind, algebraic.ev_el)):
                if kind in (EV_DOFF, EV_IRR):
                    guards[:, i] = -Ydi[:, element]
                elif kind == EV_DON:
                    guards[:, i] = Ydv[:, element]
                elif kind == EV_TRIG:
                    coef, const = algebraic.trigger_rows[element]
                    row = self.output_row(coef, float(const), net.n + net.ic)
                    guards[:, i] = row if algebraic.ev_id[i][2] > 0 else -row
            n = self.state_count
            slopes = np.zeros_like(guards)
            if len(guards[0]):
                M = self.rows[0]
                slopes[0], slopes[1] = pair_matmul((guards[0][:, :n], guards[1][:, :n]), (M[0][:n], M[1][:n]))
            both = PairRows(np.vstack((guards[0], slopes[0])), np.vstack((guards[1], slopes[1])))
            self._guards = PairRows(*guards), PairRows(*slopes), both
            self._grow(sum(x.nbytes for x in self._guards))
        return self._guards

    @property
    def guards(self):
        return self._guard_rows()[0]

    @property
    def guard_abs(self):
        return self._guard_rows()[0].abs

    @property
    def guard_slopes(self):
        return self._guard_rows()[1]

    def decimal_rows(self):
        """Generator and output rows in decimals (the record's moments; built on first use)."""
        if self._decimals is None:
            self._decimals = pair_decimal(self.rows[0]), pair_decimal(self.rows[1])
            self._grow(sum(x.nbytes + sum(map(sys.getsizeof, x.flat)) for x in self._decimals))
        return self._decimals

    def trajectory(self, state, algebraic):
        return _Trajectory(self, state, algebraic.manifold())

    def power(self, b):
        """The pair step table of 2^b base steps, (Pi (I + E_0) Pi)^(2^b) - I, by doublings (built on first use, kept
        with the flow)."""
        powers = self._tables.setdefault('powers', [])
        n = self.state_count
        if not powers:
            powers.append(self.table(0))
        while len(powers) <= b:
            last = powers[-1]
            square = pair_matmul((last.hi[:, :n], last.lo[:, :n]), (last.hi, last.lo))
            powers.append(PairRows(*pair_add(pair_times((last.hi, last.lo), 2.0), square)))
            self._grow(powers[-1].nbytes, per_step=True)
        return powers[b]

    def replay(self, z, algebraic, steps, path):
        """The pair state after `steps` base steps and the dyadic path from a binary64 state z (the state at a
        crossing of binary64 stepping on these tables, with the fast modes the binary64 rounding excited decayed on
        the pair trajectory)."""
        trajectory = self.trajectory(z, algebraic)
        state = trajectory.opening
        b = 0
        while steps:
            if steps & 1:
                state = trajectory.apply(state, self.power(b))
            steps >>= 1
            b += 1
        return trajectory.advance(state, path)


def lie_fields(generator, z, n):
    """The binary64 values of the Lie fields M^k z, k = 1, 2, ..., of a pair state z (2, N) on a pair generator
    (PairRows of the state rows n), each product in pair arithmetic."""
    f = z
    while True:
        nxt = np.zeros_like(f)
        nxt[:, :n] = generator @ f
        f = nxt
        yield f[0]


class _Trajectory:
    """Pair-state propagation of one configuration from a start state: tile steps on the pair step tables (each maps
    any state onto the constraint manifold), the Taylor series of the generator within a tile of the Taylor level
    from a state on the manifold (the generator's rows are tangent to it), guard observation."""

    def __init__(self, flow, state, manifold):
        self.flow = flow
        self.start = pair_state(state)
        projection = flow._projection()
        self.projection = None if projection is None else (PairRows(projection[0]), PairRows(projection[1]))
        self.opening = self.project(self.start)

    def project(self, z):
        if self.projection is None:
            return z
        p, k = self.projection
        return pair_minus(z, p @ (k @ z))

    def apply(self, z, table):
        n = self.flow.state_count
        out = z.copy()
        out[:, :n] = pair_plus(z[:, :n], table @ z)
        return out

    def step(self, z, level):
        return self.apply(z, self.flow.table(level))

    def step_observe(self, z, level):
        """The stepped state and its guard values and slopes (binary64 values of the pair results)."""
        n = self.flow.state_count
        read = self.flow.reader(level) @ z
        out = z.copy()
        out[:, :n] = pair_plus(z[:, :n], read[:, :n])
        count = (read.shape[1] - n) // 2
        return out, read[0][n:n + count], read[0][n + count:]

    def steps_observe(self, z, levels):
        """The states z + E_l z for each level of levels, as columns (2, N, len(levels)), and their guard values and
        slopes (nev, len(levels))."""
        n, count = self.flow.state_count, len(levels)
        read = (self.flow.stacked(levels) @ z).reshape(2, count, -1)
        out = np.repeat(z[:, :, None], count, axis=2)
        out[:, :n] = pair_plus(z[:, :n, None], read[:, :, :n].transpose(0, 2, 1))
        nev = (read.shape[2] - n) // 2
        return out, read[0][:, n:n + nev].T, read[0][:, n + nev:].T

    def advance(self, z, levels):
        """The state after the dyadic steps of levels (largest first): table steps down to the Taylor level, the
        steps below it as one point of the Taylor series of its tile."""
        top = self.flow.top
        fine = 0.0
        for level in levels:
            if level <= top:
                z = self.step(z, level)
            else:
                fine += math.ldexp(1.0, top - level)
        return self.at(z, top, fine) if fine else z

    def at(self, z, level, u):
        """The state at the time u w (0 <= u <= 1) from a state z on the manifold, w = h 2^-level."""
        return self.combine(self.series(z, level), u)

    @staticmethod
    def combine(terms, u):
        """sum_k T_k u^k of Taylor terms (series) in pair arithmetic."""
        hi, lo = 1.0, 0.0
        column = [[1.0], [0.0]]
        for _ in range(len(terms) - 1):
            p = hi * u
            e = float(_product_error(np.float64(hi), u)) + lo * u
            hi = p + e
            lo = e - (hi - p)
            column[0].append(hi)
            column[1].append(lo)
        rows = PairRows(terms[:, 0].T, terms[:, 1].T)
        return rows @ np.array(column)

    def observe(self, z):
        """Guard values and their time derivatives (binary64 values of the pair results) at a pair state or block."""
        flow = self.flow
        nev = len(flow.guard_abs)
        read = (flow._guard_rows()[2] @ z)[0]
        return read[:nev], read[nev:]

    def series(self, z, level):
        """Taylor terms T_k = (M w)^k z / k! of the tile of width w = h 2^-level from z (pairs (2, N)), so that the
        state at u w (0 <= u <= 1) is sum_k T_k u^k; level >= top, the terms beyond SERIES_TERMS are below the
        pair unit."""
        n = self.flow.state_count
        width = math.ldexp(self.flow.h, -level)
        terms = [z]
        generator = self.flow.generator
        for k in range(1, SERIES_TERMS + 1):
            term = np.zeros_like(z)
            term[:, :n] = pair_over(pair_scaled(generator @ terms[-1], width), k)
            terms.append(term)
        return np.array(terms)           # (K + 1, 2, N)
