"""Generators of stiff configurations from the exact resistor stamps, their exponential tables, the choice of the
arithmetic a configuration is propagated in, and the extended-precision flow."""
import math

import numpy as np

from .constants import (EV_DOFF, EV_DON, EV_IRR, EV_TRIG, MACHINE_EPSILON, EVENT_RELATIVE_TOLERANCE, PAIR_UNIT,
                        TAYLOR_NORM_LIMIT)
from .kernels import equilibrate_safe
from .segments import RATE, tracking_states

# A pair (hi, lo) of binary64 arrays holds hi + lo with |lo| <= ulp(hi) / 2; its operations are built from the error-free
# transformations (Knuth's two-sum, Dekker's split product; C++ pair.hpp / precise_flow.cpp: the same operations in the
# same order).  Relative error of each operation on normalized pairs, u = 2^-53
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


def _product_error(a, b, p, sa=None, sb=None):
    """Rounding error of the rounded products p = a * b by Dekker's split."""
    a1, a2 = _split(a) if sa is None else sa
    b1, b2 = _split(b) if sb is None else sb
    return ((a1 * b1 - p) + a1 * b2 + a2 * b1) + a2 * b2


def _scalar_product_error(a, b):
    """_product_error of two binary64 scalars as Python floats (the same operations in the same order: Python floats
    round as binary64, so the result is the same)."""
    p = a * b
    c = 134217729.0 * a
    a1 = c - (c - a)
    a2 = a - a1
    c = 134217729.0 * b
    b1 = c - (c - b)
    b2 = b - b1
    return ((a1 * b1 - p) + a1 * b2 + a2 * b1) + a2 * b2


def exact_product(a, b):
    """(p, e) for binary64 scalars: p = RN(a b) and its rounding error (Dekker's algorithm; C++ pair.hpp
    exact_product)."""
    a, b = float(a), float(b)
    return a * b, _scalar_product_error(a, b)


def pair(hi):
    hi = np.asarray(hi, dtype=float)
    return hi, np.zeros_like(hi)


def product_rounding(size, products=1):
    """Componentwise rounding of `products` successive rows-times-pair-vector products of size N (Ogita, Rump, Oishi's
    Dot2 bound of _running_sums: gamma_N^2 + 2 gamma_N u + u^2 <= (N + 1)^2 u^2 / (1 - N u)^2, u = 2^-53), in units of
    |row| |vector| (C++ pair.hpp pair_product_rounding, the same expression)."""
    u = 2.0 ** -53
    return products * (size + 1) ** 2 * u * u / (1.0 - size * u) ** 2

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
    e = _product_error(a[0], b[0], p) + (a[0] * b[1] + a[1] * b[0])
    return _quick_two_sum(p, e)


def pair_times(a, factor):
    """a * factor for a binary64 factor."""
    p = a[0] * factor
    return _quick_two_sum(p, _product_error(a[0], factor, p) + a[1] * factor)


def pair_divide(a, b):
    """Elementwise quotient a / b of two pairs (broadcasting)."""
    q1 = a[0] / b[0]
    r = pair_add(a, pair_neg(pair_times(b, q1)))
    q2 = r[0] / b[0]
    r = pair_add(r, pair_neg(pair_times(b, q2)))
    q3 = r[0] / b[0]
    s, e = _quick_two_sum(q1, q2)
    return pair_add((s, e), (q3, 0.0))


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
        e = _product_error(x, y, p, (sa[0][i0:i1, :, None], sa[1][i0:i1, :, None]), (sb[0][None], sb[1][None]))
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


# ---- the null spaces of a singular network matrix

def exact_stamps(net, matrix):
    """The matrix of a configuration with the low words of its stamp sums (net.G0_tail; zero in the rows of the switches, which
    hold no sum) as a pair."""
    matrix = np.asarray(matrix, dtype=float)
    tail = np.zeros_like(matrix) if net.G0_tail is None else np.array(net.G0_tail, dtype=float)
    tail[net.sw_rows] = 0.0
    return matrix, tail


def _pair_less(a, factor, b):
    """a - factor b of binary64 pairs as Python floats (pair_mul, pair_add: the same operations in the same order)"""
    p = factor[0] * b[0]
    e = _scalar_product_error(factor[0], b[0]) + (factor[0] * b[1] + factor[1] * b[0])
    ph = p + e
    pl = e - (ph - p)
    s = a[0] - ph
    v = s - a[0]
    e = (a[0] - (s - v)) + (-ph - v)
    t = a[1] - pl
    v = t - a[1]
    f = (a[1] - (t - v)) + (-pl - v)
    e += t
    h = s + e
    e = (e - (h - s)) + f
    s = h + e
    return s, e - (s - h)


def null_spaces(matrix, uncertainty):
    """(Y, V, X) of a singular square pair matrix A: bases (binary64 pairs, one vector per column) of its left null space,
    Y^T A = 0, and of its right one, A V = 0, and a generalized inverse (binary64): w = X b solves A w = b wherever that has
    a solution, with the unknowns that A leaves free at zero.  By Gauss-Jordan elimination with complete pivoting in pair arithmetic on
    [A | I], rows and columns scaled by powers of two, over the entries that are not zero.

    uncertainty: a bound of the error of every entry of A.  It is carried through the elimination with the rounding of each
    step (a running error bound), and an entry within its bound is zero: the elimination ends where nothing is left of the
    rows without a pivot, whatever the ratio of the conductances, and what cancels in a loop or a cut-set leaves no trace
    in the null vectors.  The matrix is known to be singular: the last pivot is not taken, however large it is."""
    n = matrix[0].shape[0]
    _, scale, column_scale = equilibrate_safe(matrix[0])
    high, low, bound = (x * scale[:, None] * column_scale[None, :] for x in (*matrix, uncertainty))
    rows = [{} for _ in range(n)]                       # per row {column: (value, low word, error bound)}, I in n .. 2 n - 1
    for i, c in zip(*np.nonzero(high)):
        rows[i][int(c)] = float(high[i, c]), float(low[i, c]), float(bound[i, c])
    for i, row in enumerate(rows):
        row[n + i] = 1.0, 0.0, 0.0
    open_rows, pivots = list(range(n)), []
    taken = set()
    for _ in range(n - 1):
        best = 0.0
        for i in open_rows:
            for c, (x, _, e) in rows[i].items():
                if c < n and abs(x) > e and (abs(x) > best or abs(x) == best and (i, c) < place):
                    best, place = abs(x), (i, c)
        if best == 0.0:
            break
        p, c = place
        pivots.append(place)
        taken.add(c)
        open_rows.remove(p)
        pivot = rows[p][c]
        others = [(k, x) for k, x in rows[p].items() if k != c]
        for i, row in enumerate(rows):
            if i == p or c not in row:
                continue
            lead = row.pop(c)
            factor = pair_divide(lead[:2], pivot[:2])
            size = abs(factor[0])
            relative = (lead[2] + size * pivot[2]) / abs(pivot[0])
            for k, x in others:
                old = row.get(k, (0.0, 0.0, 0.0))
                new = _pair_less(old, factor, x)
                error = (old[2] + size * x[2] + relative * abs(x[0])
                         + 2.0 * PAIR_UNIT * (abs(old[0]) + abs(factor[0] * x[0])))
                if abs(new[0]) > error:
                    row[k] = new[0], new[1], error
                else:
                    row.pop(k, None)                    # zero: nothing of it is known
    free = [c for c in range(n) if c not in taken]
    Y = np.zeros((n, len(open_rows))), np.zeros((n, len(open_rows)))
    for j, i in enumerate(open_rows):
        for c, (h, l, _) in rows[i].items():
            if c >= n:
                Y[0][c - n, j], Y[1][c - n, j] = h, l
    V, X = (np.zeros((n, len(free))), np.zeros((n, len(free)))), np.zeros((n, n))
    V[0][free, np.arange(len(free))] = 1.0
    for p, k in pivots:
        for c, x in rows[p].items():
            if c >= n:
                X[k, c - n] = x[0] / rows[p][k][0]
            elif c != k:
                j = free.index(c)
                h, l = pair_divide(x[:2], rows[p][k][:2])
                V[0][k, j], V[1][k, j] = -h, -l
    return (tuple(x * scale[:, None] for x in Y), tuple(x * column_scale[:, None] for x in V),
            X * column_scale[:, None] * scale[None, :])


def echelon(basis, rows):
    """The basis (pair, one vector per column) of the same space that is the identity on the given rows, as many as it has
    vectors."""
    solved = pair_solve(tuple(x[rows].T.copy() for x in basis), tuple(x.T.copy() for x in basis))
    return solved[0].T, solved[1].T


# ---- the physical generator of a configuration

def constraint_rows(net, algebraic):
    """K (k x N, a pair) of the constraints K z = 0 of a configuration that has some: y^T (Sx x + Su u) with the null vectors y
    as pairs.  A winding that its diodes block has a row of its own current alone, or that and what it feeds a resistance"""
    _, rhs, blocks, _, _ = net.physical_system(algebraic.key, True)
    parts = [pair_matmul((high.T, low.T), pair(rhs[rows])) for _, rows, high, _, _, _, low in blocks]
    return np.vstack([part[0] for part in parts]), np.vstack([part[1] for part in parts])


def exact_manifold(rows, directions):
    """(P, K) of the map z -> z - P (K z) onto the constraints K z = 0 (rows, a pair) along the directions (n x k, binary64): P
    spans them and K P = I, as pairs.  Rows rounded to binary64 leave eps of the other currents of a cut-set in a blocked
    winding, and that times 1e9 ohm is a voltage"""
    n = len(directions)
    inner = pair_matmul((rows[0][:, :n], rows[1][:, :n]), pair(directions))
    solved = pair_solve((inner[0].T.copy(), inner[1].T.copy()), pair(directions.T.copy()))
    return (solved[0].T.copy(), solved[1].T.copy()), rows


def physical_equations(net, algebraic):
    """(matrix, right-hand sides, flow selectors of the configuration): its network equations as pairs, from the exact resistor
    stamps, the redundant ones replaced by the rates of the constraints, (y^T Sx) x' = 0 with the null vectors y as pairs (cf.
    mna._reduce): the rate of a cut-set is then zero to the pair rounding, and what the current of a blocked winding would do
    when its diode turns on is told by the voltage that the diode has while it blocks, to its last digit."""
    matrix, rhs, blocks, (selector, direct), flow = net.physical_system(algebraic.key, algebraic.cons_x is not None)
    a, b, n = [x.copy() for x in exact_stamps(net, matrix)], pair(rhs.copy()), net.n
    for _, rows, high, _, _, dropped, low in blocks:
        states = pair_matmul((high.T, low.T), pair(rhs[rows, :n]))
        for x, rate in ((a, pair_matmul(states, pair(selector))), (b, pair_neg(pair_matmul(states, pair(direct))))):
            x[0][rows[dropped]], x[1][rows[dropped]] = rate
    return tuple(a), b, flow


def physical_rows(net, algebraic):
    """State rows of the generator and the output rows from the exact resistor stamps (the binary64 stamp sums
    G0 and their two-sum low words G0_tail), solved in pair arithmetic: (M, Y) as pairs of N x N and n_out x N
    arrays (rows n.. of M zero; Y one array (2, n_out, N)), or None for a configuration singular in that arithmetic."""
    key = algebraic.key
    n, N = net.n, net.N
    matrix, rhs, (selector, direct) = physical_equations(net, algebraic)
    w = pair_solve(matrix, rhs)
    if w is None:
        return None
    ab = pair_add(pair_matmul(pair(selector), w), pair(direct))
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
    return M, np.array(Y)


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


def _moment_depth(generator, duration, rate=0.0):
    """Halvings of the duration to a step of norm <= 1/4: the largest row or column sum of |M| (each sum in index
    order, C++ moment_depth) plus a rate, times the duration."""
    magnitude = np.abs(generator[0])
    norm = max(np.add.accumulate(magnitude, axis=0)[-1].max(), np.add.accumulate(magnitude, axis=1)[:, -1].max())
    return max(0, math.ceil(math.log2(max(1.0, (norm + rate) * duration * 4))))


def pair_mean(generator, start, duration):
    """Mean over [0, duration] of z for z' = M z, z(0) = start (pairs; M the N x N generator, its rows n.. zero): the
    Taylor terms x^k z / (k + 1)! of the mean on a step x = M duration 2^-depth of norm <= 1/4, then equal halves
    joined, m <- m + E m / 2 with E <- 2 E + E E (the state after the first half is (I + E) times the state, so the
    mean of the second half is (I + E) m); the same operations in the same order as C++ pair_mean.  Each term and each
    join is a pair operation, so the error is PAIR_UNIT per operation, propagated like the doubling chain's
    (PAIR_UNIT |M|_1 duration relative to |z|)."""
    M = generator
    mean = (start[0][:, None].copy(), start[1][:, None].copy())
    if not duration:
        return mean[0][:, 0], mean[1][:, 0]
    depth = _moment_depth(M, duration)
    x = pair_times(M, math.ldexp(duration, -depth))
    step = (np.zeros_like(x[0]), np.zeros_like(x[0]))
    exponential, term = x, mean
    k = 0
    while True:
        k += 1
        term = pair_divide(pair_matmul(x, term), (float(k), 0.0))
        share = pair_divide(term, (float(k + 1), 0.0))
        mean = pair_add(mean, share)
        step = pair_add(step, exponential)
        if (np.max(np.abs(share[0])) <= PAIR_UNIT * np.max(np.abs(mean[0]))
                and np.max(np.abs(exponential[0])) <= PAIR_UNIT * max(np.max(np.abs(step[0])), 1.0)):
            break
        exponential = pair_divide(pair_matmul(exponential, x), (float(k + 1), 0.0))
    for _ in range(depth):
        mean = pair_add(mean, pair_times(pair_matmul(step, mean), 0.5))
        step = pair_add(pair_times(step, 2.0), pair_matmul(step, step))
    return mean[0][:, 0], mean[1][:, 0]


def _pair_turned(factors, values):
    """values (pairs, m x 2 K: the real parts of K columns, then their imaginary parts) times the complex factors
    (1 x 2 K) of the columns"""
    K = values[0].shape[1] // 2
    ar, ai, br, bi = (tuple(word[:, part] for word in a) for a in (factors, values) for part in (slice(K), slice(K, None)))
    real = pair_add(pair_mul(ar, br), pair_neg(pair_mul(ai, bi)))
    imaginary = pair_add(pair_mul(ar, bi), pair_mul(ai, br))
    return tuple(np.concatenate(words, axis=1) for words in zip(real, imaginary))


def pair_transform(generator, start, duration, frequencies):
    """Mean over [0, duration] of e^{-j w s} z(s) for z' = M z, z(0) = start (pairs) at K angular frequencies w: a pair of
    N x 2 K, the real parts and then the imaginary parts.  The operations of pair_mean for the generators M - j w, whose
    exponentials share those of M: e^{(M - j w) h} = (I + E)(1 + f), E of M and the scalar f = e^{-j w h} - 1, so a
    frequency costs products with vectors only (C++ pair_transform: the same operations in the same order).  Nothing is
    solved, so a mode of M at j w is as good as any: the error is PAIR_UNIT (|M|_1 + |w|) duration relative to |z|."""
    M, w = generator, np.asarray(frequencies, dtype=float)
    N, K = len(M[0]), len(w)
    mean = tuple(np.concatenate((np.repeat(word[:, None], K, axis=1), np.zeros((N, K))), axis=1) for word in start)
    depth = _moment_depth(M, duration, float(np.max(np.abs(w))))
    h = math.ldexp(duration, -depth)
    x = pair_times(M, h)
    turn = pair_times((np.concatenate((np.zeros(K), -w))[None, :], np.zeros((1, 2 * K))), h)      # -j w h
    step, phase = (np.zeros((N, N)), np.zeros((N, N))), (np.zeros((1, 2 * K)), np.zeros((1, 2 * K)))
    exponential, power, term = x, turn, mean
    k = 0
    while True:
        k += 1
        term = pair_divide(pair_add(pair_matmul(x, term), _pair_turned(turn, term)), (float(k), 0.0))
        share = pair_divide(term, (float(k + 1), 0.0))
        mean = pair_add(mean, share)
        step, phase = pair_add(step, exponential), pair_add(phase, power)
        if (np.max(np.abs(share[0])) <= PAIR_UNIT * np.max(np.abs(mean[0]))
                and max(np.max(np.abs(exponential[0])), np.max(np.abs(power[0])))
                <= PAIR_UNIT * max(np.max(np.abs(step[0])), 1.0)):
            break
        exponential = pair_divide(pair_matmul(exponential, x), (float(k + 1), 0.0))
        power = pair_divide(_pair_turned(turn, power), (float(k + 1), 0.0))
    for _ in range(depth):
        moved = pair_matmul(step, mean)
        moved = pair_add(moved, _pair_turned(phase, pair_add(mean, moved)))
        mean = pair_add(mean, pair_times(moved, 0.5))
        step = pair_add(pair_times(step, 2.0), pair_matmul(step, step))
        phase = pair_add(pair_times(phase, 2.0), _pair_turned(phase, phase))
    return mean


class PairArray:
    """Rows of a pair array (hi, lo) indexed like one binary64 row array (Y[rows], Y[None, :] select from both words):
    the output rows of a configuration from the exact stamps where the record's moments take rows."""
    __slots__ = ('hi', 'lo')

    def __init__(self, hi, lo):
        self.hi, self.lo = np.asarray(hi, dtype=float), np.asarray(lo, dtype=float)

    def __getitem__(self, index):
        return PairArray(self.hi[index], self.lo[index])

    @property
    def ndim(self):
        return self.hi.ndim

    @property
    def shape(self):
        return self.hi.shape


def pair_rows_of(rows):
    """(hi, lo) of pair rows (a PairArray) or of binary64 rows (low words zero), at least 2-d."""
    if isinstance(rows, PairArray):
        return np.atleast_2d(rows.hi), np.atleast_2d(rows.lo)
    hi = np.atleast_2d(np.asarray(rows, dtype=float))
    return hi, np.zeros_like(hi)


def pair_row_dots(a, b):
    """pair_dot of every row of the pair array a (m, N) with the same row of b (m, N) (a zero entry of a skipped): the
    values as a pair of arrays (m,)."""
    ah, al = np.atleast_2d(a[0]), np.atleast_2d(a[1])
    bh, bl = np.broadcast_to(b[0], ah.shape), np.broadcast_to(b[1], ah.shape)
    p = ah * bh
    out = _running_sums(p, _product_error(ah, bh, p), ah * bl + al * bh, (ah == 0.0) & (al == 0.0))
    return out[0], out[1]


def pair_gramian(generator, start, duration):
    """Mean over [0, duration] of z z^T for z' = M z, z(0) = start (pairs): Taylor terms of W' = M W + W M^T on a
    step of norm <= 1/4 (duration 2^-depth), then equal halves joined, W <- (W + (I + E) W (I + E)^T) / 2 with
    E <- 2 E + E E, in pair arithmetic (C++ pair_gramian: the same operations in the same order)."""
    M = generator
    mean = pair_mul((start[0][:, None], start[1][:, None]), (start[0][None, :], start[1][None, :]))
    if not duration:
        return mean
    depth = _moment_depth(M, duration)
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

def guard_rate(net, algebraic):
    """Largest rate (1/s) at which a diode's guard reads the states of the other kind in this configuration: the current guard
    of a conducting diode, and the current an off diode of finite on-resistance r_on > 0 starts to carry when it turns on
    (its voltage guard over r_on: the node voltages are continuous at the turn-on), as the sum over capacitor voltages of
    |c_k| / C_k and over capacitor charges of |c_k|; the voltage guard of an off diode as the sum over inductor currents of
    |c_k| / L_k (a winding current through a resistance to ground of 1e10 ohm).  A binary64 state carries a voltage to
    eps |v|, so such a current is read to eps |v| |c|, which against the current C |v| / h that the capacitances carry over a
    base step h is eps h times this rate; a voltage read from currents likewise against L |i| / h.  The off diodes count for
    the currents because the turn-on is located in the configuration before it: where the current after it cannot be read from
    a binary64 state, its start must not be one either."""
    n = net.n
    kinds = np.asarray(net.x_kind[:n], dtype=str)
    weights = np.where((kinds == 'C') | (kinds == 'L'), np.asarray(net.w_diag[:n], dtype=float), 1.0)
    capacitive = np.where((kinds == 'C') | (kinds == 'CQ'), 1.0 / weights, 0.0)
    inductive = np.where(kinds == 'L', 1.0 / weights, 0.0)
    rate = 0.0
    for kind, el, row in zip(algebraic.ev_kind, algebraic.ev_el, np.abs(np.asarray(algebraic.Cev, dtype=float)[:, :n])):
        if kind == EV_DOFF or kind == EV_IRR:
            rate = max(rate, float(row @ capacitive))
        elif kind == EV_DON:
            ron = net.d_el[el].p['ron']
            rate = max(rate, float(row @ inductive), float(row @ capacitive) / ron if 0.0 < ron < np.inf else 0.0)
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


def slow_projector(net, M, h, moduli=None):
    """Spectral projector of M onto its invariant subspace of the eigenvalues whose own rounding per base step,
    eps |lambda| h, is within the event tolerance (the modes that a base step does not damp out of reach of the
    rounding).  The ordered real Schur form is taken in energy coordinates (sqrt of the stored-energy weights);
    the projector is returned in the coordinates of M.  None where M has no such eigenvalue, False where the ordered
    Schur form or the Sylvester equation fails (a LAPACK failure never aborts a run).  moduli: a list that receives
    the eigenvalue moduli of the Schur form."""
    from scipy.linalg import schur, solve_sylvester
    n, N = net.n, M.shape[0]
    w = np.ones(N)
    weights = np.asarray(net.w_diag[:n], dtype=float)
    w[:n] = np.sqrt(np.where(weights > 0, weights, 1.0))
    scaled = M * w[:, None] / w[None, :]
    limit = EVENT_RELATIVE_TOLERANCE / (MACHINE_EPSILON * h)
    try:
        T, Q, k = schur(scaled, output='real', sort=lambda re, im: math.hypot(re, im) <= limit)
    except (np.linalg.LinAlgError, ValueError):
        return False                # the reordering failed (an eigenvalue at the limit to rounding)
    if moduli is not None:
        moduli.extend(np.abs(schur_eigenvalues(T)))
    if k == 0:
        return None
    if k == N:
        return np.eye(N)
    try:
        X = solve_sylvester(T[:k, :k], -T[k:, k:], -T[:k, k:])
    except (np.linalg.LinAlgError, ValueError):
        return False
    if not np.isfinite(X).all():
        return False
    projector = Q[:, :k] @ (np.hstack((np.eye(k), X)) @ Q.T)
    return projector / w[:, None] * w[None, :]


def schur_eigenvalues(T):
    """the eigenvalues of a real Schur form in its order (a 2 x 2 block (a, b; c, a) standardized by LAPACK:
    a +- i sqrt(|b c|))"""
    n = T.shape[0]
    out = np.empty(n, dtype=complex)
    i = 0
    while i < n:
        if i + 1 < n and T[i + 1, i] != 0.0:
            a = T[i, i]
            w = math.sqrt(abs(T[i, i + 1])) * math.sqrt(abs(T[i + 1, i]))
            out[i], out[i + 1] = complex(a, w), complex(a, -w)
            i += 2
        else:
            out[i] = T[i, i]
            i += 1
    return out


def structural_error(net, algebraic, h, table, doublings):
    """First-order relative error per base step of the binary64 tables of a configuration (energy coordinates,
    precise.state_measure).  The generator is rounded entrywise by eps |M|, and every level of the doubling chain
    rounds its table to eps of its entries, which near the finest level are those of |M| h 2^-j; propagated over
    the base step, each of these perturbs the modes that survive a base step (the slow projector P) by
    eps h |P| |M| |P|, while the damped modes forget it.  The doublings + 2 roundings (generator, Taylor base,
    one per doubling) are independent: they add like a random walk (probabilistic rounding-error analysis,
    Higham and Mary 2019), sqrt(doublings + 2) times one of them."""
    # the slow subspaces met by this configuration (C++ SlowBounds): the eigenvalue moduli of its first Schur form and,
    # per count k of moduli within the limit, the bound of that selection; the selections are nested in the step, so a
    # step whose count is stored takes its bound
    limit = EVENT_RELATIVE_TOLERANCE / (MACHINE_EPSILON * h)
    cache = algebraic.slow_bounds
    if cache is None:
        cache = algebraic.slow_bounds = {'moduli': None, 'bound': {}}
    bound = None
    if cache['moduli'] is not None:
        count = int(np.sum(cache['moduli'] <= limit))
        bound = cache['bound'].get(count)
        if bound is False:
            return math.inf
    if bound is None:
        moduli = []
        projector = slow_projector(net, algebraic.M, h, moduli)
        if moduli:
            if cache['moduli'] is None:
                cache['moduli'] = np.array(moduli)
            count = int(np.sum(cache['moduli'] <= limit))
        if projector is None:
            bound = np.zeros((net.n, algebraic.M.shape[0]))
        elif projector is not False:
            magnitude = np.abs(projector)
            bound = (magnitude @ (np.abs(algebraic.M) @ magnitude))[:net.n]
        if moduli:
            cache['bound'][count] = bound if bound is not None else False
        if bound is None:
            # no projector (LAPACK could not separate the spectra): no estimate, the tables from the exact stamps
            return math.inf
    if not bound.any():
        return 0.0
    return math.sqrt(doublings + 2) * state_measure(net, MACHINE_EPSILON * h * bound, table)


# ---- certified inverse of a rejected binary64 factorization

def _has_voltage_loop(net, matrix):
    """A cycle of ideal voltage equations sums to an exact zero row in the physical matrix."""
    nn = net.nn
    rows = matrix[nn:]
    candidates = ~np.any(rows[:, nn:], axis=1)
    tail = net.G0_tail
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


def _sequential_products(a, b):
    """|a| @ |b| in binary64 with the sums over k taken in order (the C++ loops' order): a bound computed alike on both
    backends."""
    return np.add.accumulate(np.abs(a)[:, :, None] * np.abs(b)[None, :, :], axis=1)[:, -1]


def _sequential_row_sums(a):
    return np.add.accumulate(a, axis=1)[:, -1] if a.shape[1] else np.zeros(a.shape[0])


def _exact_residual(a, w, rhs):
    """rhs - a w for pairs a (n x n), w (n x m) and a binary64 rhs, computed exactly (every product split into two
    binary64 words, the terms summed by the correctly rounded exact sum math.fsum; C++: ExactSum) and rounded to a
    pair (hi = the rounded sum, lo = the rounded rest)."""
    n, m = rhs.shape
    out = (np.empty((n, m)), np.empty((n, m)))
    parts = []
    for x in (a[0], a[1]):
        for y in (w[0], w[1]):
            p = x[:, :, None] * y[None, :, :]
            parts += [p, _product_error(x[:, :, None], y[None, :, :], p)]
    terms = -np.concatenate(parts, axis=1)              # (n, 8 n, m)
    for i in range(n):
        for j in range(m):
            values = [float(rhs[i, j])] + terms[i, :, j].tolist()
            hi = math.fsum(values)
            values.append(-hi)
            out[0][i, j], out[1][i, j] = hi, math.fsum(values)
    return out


CERTIFIED_REFINEMENTS = 8           # (budget) refinements of the certified solution with exact residuals


def certified_solve(net, matrix, rhs, dr, dc):
    """A configuration whose binary64 factorization was rejected: certify that the physical matrix (the stamp sums
    G and their low words G0_tail, rows and columns scaled by the powers of two dr, dc) is invertible, then return
    its solution, in pair arithmetic on both backends (the same operations in the same order as
    precise_flow.cpp certified_solve).

    Certificate (Neumann series): X the pair inverse (pair_solve of the identity), R = I - A X in pair arithmetic;
    every entry of I - A X is bounded by |R_hi| + |R_lo| + (N + 1)^2 u^2 / (1 - N u)^2 (|A| |X|)_ij (the componentwise
    bound of the pair product, precise.product_rounding; the accurate sum's 3 u^2 |R| is below the rounding of the bound
    itself), plus the uncertainty of
    the physical matrix times |X|: per nodal coefficient u^2 |G + low| (rounding of the reciprocal remainders, one sign
    per entry) + u |low| (rounding of their sum) + (n_out + 1) 2^-1074 (each of at most n_out + 1 terms rounded in the
    subnormal range, by half of 2^-1074 at most; every resistor stamp has outputs, so n_out bounds the stamps of a
    coefficient).  The matrix is
    certified when every row sum of the bound is below 1/2: the bound itself is a binary64 sum of at most 2 N + 4
    rounded terms (relative error below (2 N + 4) u), so the true row sums are below 1 and the Neumann series
    converges.  Solution: pair_solve, then refined with residuals computed exactly (math.fsum of the split
    products) until every correction is within PAIR_UNIT of its column's largest entry; a refinement that does not settle within
    CERTIFIED_REFINEMENTS steps leaves the matrix uncertified.  Returns (binary64 solution, rcond) or (None, 0.0)."""
    if _has_voltage_loop(net, matrix):
        return None, 0.0
    n = len(matrix)
    u = 2.0 ** -53
    rows, columns = np.asarray(dr, dtype=float)[:, None], np.asarray(dc, dtype=float)[None, :]
    matrix, tail = exact_stamps(net, matrix)
    a = _two_sum(matrix * rows * columns, tail * rows * columns)
    inverse = pair_solve((a[0].copy(), a[1].copy()), pair(np.eye(n)))
    if inverse is None or not (np.isfinite(inverse[0]).all() and np.isfinite(inverse[1]).all()):
        return None, 0.0
    product = pair_matmul(a, inverse)
    residual = pair_add(pair(np.eye(n)), (-product[0], -product[1]))
    bound = np.abs(residual[0]) + np.abs(residual[1]) + product_rounding(n) * _sequential_products(a[0], inverse[0])
    nn = net.nn
    if nn:
        high, low = matrix[:nn, :nn], tail[:nn, :nn]
        uncertainty = u * u * np.abs(high + low) + u * np.abs(low)
        uncertainty = uncertainty + ((high != 0) | (low != 0)) * ((len(net.out_names) + 1) * 2.0 ** -1074)
        uncertainty = uncertainty * rows[:nn] * columns[:, :nn]
        bound[:nn] += _sequential_products(uncertainty, inverse[0][:nn])
    if not np.isfinite(bound).all() or not np.max(_sequential_row_sums(bound)) < 0.5:
        return None, 0.0
    scaled = np.asarray(rhs, dtype=float) * rows
    w = pair_solve((a[0].copy(), a[1].copy()), pair(scaled))
    if w is None:
        return None, 0.0
    for _ in range(CERTIFIED_REFINEMENTS):
        correction = pair_solve((a[0].copy(), a[1].copy()), _exact_residual(a, w, scaled))
        if correction is None:
            return None, 0.0
        w = pair_add(w, correction)
        # settled: every correction within PAIR_UNIT of its column's largest entry (an entry whose value is zero gets
        # corrections at the rounding level of the others)
        if np.all(np.abs(correction[0]) <= PAIR_UNIT * np.max(np.abs(w[0]), axis=0)[None, :]):
            break
    else:
        return None, 0.0
    out = w[0] * columns.T
    if not np.isfinite(out).all():
        return None, 0.0
    rcond = 1.0 / (np.max(_sequential_row_sums(np.abs(a[0]).T)) * np.max(_sequential_row_sums(np.abs(inverse[0]).T)))
    return out, float(rcond)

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
    return _pair_out(p, _product_error(a[0], factor, p) + a[1] * factor)


def pair_over(a, k):
    """a / k for a pair array and a positive integer k (exact in binary64)."""
    q1 = a[0] / k
    p = q1 * k
    r = (a[0] - p) - _product_error(q1, float(k), p) + a[1]
    return _pair_out(q1, r / k)


def _running_sums(p, e, cross, skip):
    """Pair sums over axis 1 of a row times a column, by the operations of the C++ pair_dot / pair_matmul in their
    order: s, the running binary64 sum from 0 of the exact products' high words p; c, the running binary64 sum from 0
    of ((the two-sum error of each step of s + the product's error e) + the cross term a_hi b_lo + a_lo b_hi); the
    result two_sum(s, c).  A term whose row entry is zero (skip) is skipped there, here added as -0.0, which leaves
    every binary64 sum unchanged.  Error (Ogita, Rump, Oishi 2005, Dot2): |result - exact| <= u |exact| + gamma_K^2
    sum |a_hi b_hi| + gamma_K sum (|a_hi b_lo| + |a_lo b_hi|) + |a_lo b_lo|, gamma_K = K u / (1 - K u), u = 2^-53
    (product_rounding)."""
    shape = list(p.shape)
    shape[1] += 1
    terms = np.empty(shape)
    terms[:, 0] = 0.
    terms[:, 1:] = np.where(skip, -0., p)
    s = np.add.accumulate(terms, axis=1)
    prev, nxt = s[:, :-1], s[:, 1:]
    v = nxt - prev
    # Reuse the zero-prefixed product buffer for the low-word summation.
    terms[:, 1:] = np.where(skip, -0., (((prev - (nxt - v)) + (p - v)) + e) + cross)
    c = np.add.accumulate(terms, axis=1, out=terms)[:, -1]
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
        self._generator = self._guards = self._diodes = self._active = None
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
        roots = self._tables.get('roots')
        if roots is None:
            n = self.state_count
            w = np.zeros(self.size)
            w[:n] = np.asarray(self._net.w_diag[:n], dtype=float)
            root = np.sqrt(np.where(w > 0, w, 0.0))
            weighted = np.flatnonzero(root > 0)
            roots = self._tables['roots'] = (weighted, root[weighted], root[weighted, None])
        weighted, root, column = roots
        a = np.abs(z)
        if not len(weighted):
            return a
        part = a[weighted]
        largest = (part * (root if a.ndim == 1 else column)).max(axis=0)
        out = a.copy()
        out[weighted] = np.maximum(part, largest / root if a.ndim == 1 else largest[None, :] / column)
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
        """(p, k) of the constraint manifold, x -> x - p k z (pairs; None without constraints), along the directions of the
        propagator (config._Alg.manifold)."""
        if 'manifold' not in self._tables:
            manifold = self._algebraic.manifold()
            self._tables['manifold'] = None if manifold is None else exact_manifold(
                self._algebraic.onto[1], manifold[0][:self.state_count])
        return self._tables['manifold']

    def _projected(self, table):
        """The table of a step between projections, Pi (I + E) Pi - I, Pi = I - p k, of a pair table E (state rows):
        E - p k E - E p k + p k E p k - p k."""
        projection = self._projection()
        if projection is None:
            return table
        n = self.state_count
        p, k = projection
        left = pair_matmul(p, pair_matmul((k[0][:, :n], k[1][:, :n]), table))
        step = pair_add(table, pair_neg(left))
        right = pair_add(pair_matmul((step[0][:, :n], step[1][:, :n]), p), p)
        return pair_add(step, pair_neg(pair_matmul(right, k)))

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

    @property
    def active(self):
        """The states whose rows of the generator are not zero (the others stay constant in this configuration)."""
        if self._active is None:
            n = self.state_count
            M = self.rows[0]
            self._active = np.flatnonzero(np.any(M[0][:n] != 0.0, axis=1) | np.any(M[1][:n] != 0.0, axis=1))
        return self._active

    def trajectory(self, state):
        """The pair trajectory from a state (binary64 or pair)."""
        return _Trajectory(self, state)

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
        trajectory = self.trajectory(z)
        state = trajectory.opening
        b = 0
        while steps:
            if steps & 1:
                state = trajectory.apply(state, self.power(b))
            steps >>= 1
            b += 1
        return trajectory.advance(state, path)


def pair_powers(u, count):
    """Pair powers u^0 .. u^count of a binary64 u, (2, count + 1): each the pair product of the previous by u (the C++
    pair_combine's powers)."""
    hi, lo, u = 1.0, 0.0, float(u)
    column = [[1.0], [0.0]]
    for _ in range(count):
        p = hi * u
        e = _scalar_product_error(hi, u) + lo * u
        hi = p + e
        lo = e - (hi - p)
        column[0].append(hi)
        column[1].append(lo)
    return np.array(column)


def lie_fields(generator, z, n):
    """The binary64 values of the Lie fields M^k z, k = 1, 2, ..., of a pair state z (2, N) on a pair generator
    (PairRows of the state rows n), each product in pair arithmetic."""
    f = z
    while True:
        nxt = np.zeros_like(f)
        nxt[:, :n] = generator @ f
        f = nxt
        yield f[0]


PASSAGE = 8.0           # event-time tolerances given to a transient to pass: 1e-3 is left of a mode whose time constant is the
                        # tolerance, nothing of a faster one
PASSAGE_ORDER = 4       # states extrapolated back from: a slow mode of rate s keeps 1 - (s PASSAGE tolerance)^4 of itself


class Passage:
    """A configuration behind its transients that are over within the time resolution, at the same time.

    The states z(w), z(2 w), z(3 w), z(4 w) on the trajectory from z, w = PASSAGE event-time tolerances, extrapolated back to
    its start: with E = e^{M w} - I this is z - E^4 z.  E is -1 on a mode that is over within w and s w on a slow one, so
    that E^4 z is what the transients hold of the state.  A quantity that the configuration conserves (y M = 0: a charge, a
    flux, an input) stays as it is.  All in pair arithmetic.
    held: E^4 (state rows); flow: the generator M (I - E^4) and the outputs Y (I - E^4) of the slow motion, which read a state
    as if its transients had passed; rows: its generator and diode rows in binary64 (config._Alg.diode_rows)."""
    __slots__ = ('held', 'flow', 'rows')

    def __init__(self, net, algebraic, rows, tolerance):
        n, width = net.n, PASSAGE * tolerance
        norm = np.abs(rows[0][0]).sum(axis=0).max() * width
        level = max(0, int(math.ceil(math.log2(norm / (TAYLOR_NORM_LIMIT / 4)))))
        step = held = physical_levels(rows[0], n, width, level)[0]
        for _ in range(PASSAGE_ORDER - 1):
            held = pair_matmul((held[0][:, :n], held[1][:, :n]), step)
        self.held = PairRows(*held)
        slow = [pair_add(x, pair_neg(pair_matmul((x[0][:, :n], x[1][:, :n]), held))) for x in rows]
        self.flow = PreciseFlow(net, algebraic, slow)
        current, voltage = self.flow.Ydi[0], self.flow.Ydv[0]
        self.rows = slow[0][0], current, voltage, np.abs(current), np.abs(voltage), algebraic.d_sens

    @property
    def nbytes(self):
        return self.held.nbytes + 2 * sum(x[0].nbytes for x in self.flow.rows) + 5 * self.rows[1].nbytes

    def behind(self, z, share=1.0):
        """the pair state z with this share of its transients passed"""
        out, n = z.copy(), self.held.hi.shape[0]
        out[:, :n] = pair_minus(out[:, :n], pair_scaled(self.held @ z, share))
        return out


class _Trajectory:
    """Pair-state propagation of one configuration from a start state: tile steps on the pair step tables (each maps
    any state onto the constraint manifold), the Taylor series of the generator within a tile of the Taylor level
    from a state on the manifold (the generator's rows are tangent to it), guard observation."""

    def __init__(self, flow, state):
        self.flow = flow
        self.start = pair_state(state)
        projection = flow._projection()
        self.projection = None if projection is None else (PairRows(*projection[0]), PairRows(*projection[1]))
        self.opening = self.project(self.start)

    def project(self, z):
        if self.projection is None:
            return z
        p, k = self.projection
        n, out = self.flow.state_count, z.copy()
        out[:, :n] = pair_minus(z[:, :n], p @ (k @ z))
        return out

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
        rows = PairRows(terms[:, 0].T, terms[:, 1].T)
        return rows @ pair_powers(u, len(terms) - 1)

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
