"""Generators of stiff configurations from the exact resistor stamps, their exponential tables, the choice of the
arithmetic a configuration is propagated in, and the extended-precision flow."""
from decimal import Decimal, DecimalException, localcontext
import math
import sys

import numpy as np

from .constants import (EV_DOFF, EV_DON, EV_IRR, EV_TRIG, MACHINE_EPSILON, EVENT_RELATIVE_TOLERANCE, PAIR_UNIT,
                        EXTENDED_DIGITS)
from .segments import RATE, tracking_states

# A pair (hi, lo) of binary64 arrays holds hi + lo with |lo| <= ulp(hi) / 2; its operations below are built from the
# error-free transformations (Knuth's two-sum, Dekker's split product) and are accurate to PAIR_UNIT (constants).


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
    """(a_hi + a_lo) @ (b_hi + b_lo): every product a_hi[i, k] b_hi[k, j] split exactly, their sums over k reduced
    pairwise by two-sums (error eps^2 log2(K) sum |a_hi b_hi|), the products with a low word added in binary64."""
    ah, al = np.asarray(a[0], dtype=float), np.asarray(a[1], dtype=float)
    bh, bl = np.asarray(b[0], dtype=float), np.asarray(b[1], dtype=float)
    m, K = ah.shape
    cols = bh.shape[1]
    cross = ah @ bl + al @ bh
    hi = np.empty((m, cols))
    lo = np.empty((m, cols))
    sa, sb = _split(ah), _split(bh)
    step = max(1, _CHUNK // max(1, K * cols))
    for i0 in range(0, m, step):
        i1 = min(m, i0 + step)
        x = ah[i0:i1, :, None]
        y = bh[None, :, :]
        p = x * y
        e = _product_error(x, y, (sa[0][i0:i1, :, None], sa[1][i0:i1, :, None]), (sb[0][None], sb[1][None]))
        while p.shape[1] > 1:
            if p.shape[1] % 2:
                p = np.concatenate((p, np.zeros_like(p[:, :1])), axis=1)
                e = np.concatenate((e, np.zeros_like(e[:, :1])), axis=1)
            s, err = _two_sum(p[:, 0::2], p[:, 1::2])
            e = e[:, 0::2] + e[:, 1::2] + err
            p = s
        hi[i0:i1], lo[i0:i1] = _two_sum(p[:, 0], e[:, 0] + cross[i0:i1])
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
        row = (a[0][k, k + 1:][None, :], a[1][k, k + 1:][None, :])
        a0, a1 = pair_add((a[0][k + 1:, k + 1:], a[1][k + 1:, k + 1:]), pair_neg(pair_mul(f, row)))
        a[0][k + 1:, k + 1:], a[1][k + 1:, k + 1:] = a0, a1
        row = (b[0][k][None, :], b[1][k][None, :])
        b0, b1 = pair_add((b[0][k + 1:], b[1][k + 1:]), pair_neg(pair_mul(f, row)))
        b[0][k + 1:], b[1][k + 1:] = b0, b1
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


# ---- extended-precision flow

def _state(values):
    """Preserve Decimal coordinates received from the previous interval."""
    values = np.asarray(values)
    if values.dtype != object:
        return _decimal(values)
    return np.array([value if isinstance(value, Decimal) else Decimal.from_float(float(value))
                     for value in values], dtype=object)


def _pair_decimal(p):
    return _decimal(p[0]) + _decimal(p[1])


def decimal_pair(values):
    """The nearest pairs (hi, lo) of decimal values (binary64 values: lo = 0)."""
    values = np.asarray(values)
    if values.dtype != object:
        return pair(values)
    hi = np.array([float(v) for v in values])
    with localcontext() as context:
        context.prec = EXTENDED_DIGITS
        lo = np.array([float(v - Decimal.from_float(x)) for v, x in zip(values, hi)])
    return hi, lo


def pair_decimal(p):
    """Decimal values of pairs (exact to the extended digits)."""
    with localcontext() as context:
        context.prec = EXTENDED_DIGITS
        return _pair_decimal(p)


class PreciseFlow:
    """Physical generator, output and guard rows of a configuration in decimals (from its pair rows), its dyadic
    exponentials and the unrounded trajectories of the extended flow."""

    def __init__(self, net, algebraic, rows, levels=None, h=None):
        self.state_count = net.n
        self.precision = EXTENDED_DIGITS
        self._algebraic = algebraic
        self._net = net
        self._pair_levels = (h, len(levels) - 1, levels) if levels is not None else None
        self.rows = rows
        self._step_key = self._steps = None
        self._guards = self._decimals = None
        self.nbytes = rows[0][0].nbytes * 2 + rows[1][0].nbytes * 2

    def _decimal_rows(self):
        """Generator, output and diode rows in decimals (built on first use)."""
        if self._decimals is None:
            net = self._net
            with localcontext() as context:
                context.prec = self.precision
                M = _pair_decimal(self.rows[0])
                Y = _pair_decimal(self.rows[1])
                Ydi = Y[net.d_irow].copy()
                Ydv = Y[net.d_vrow].copy()
                if net.nd:
                    Ydv[:, net.n + net.ic] -= _decimal(net.d_vf)
            self._decimals = M, Y, Ydi, Ydv
            self.nbytes += sum(x.nbytes + sum(map(sys.getsizeof, x.flat)) for x in self._decimals)
        return self._decimals

    @property
    def M(self):
        return self._decimal_rows()[0]

    @property
    def Y(self):
        return self._decimal_rows()[1]

    @property
    def Ydi(self):
        return self._decimal_rows()[2]

    @property
    def Ydv(self):
        return self._decimal_rows()[3]

    def _guard_rows(self):
        """Oriented guard rows in the configuration's event order and their time derivatives (built on first use)."""
        if self._guards is None:
            net, algebraic = self._net, self._algebraic
            with localcontext() as context:
                context.prec = self.precision
                guards = _decimal(algebraic.Cev)
                for i, (kind, diode) in enumerate(zip(algebraic.ev_kind, algebraic.ev_el)):
                    if kind in (EV_DOFF, EV_IRR):
                        guards[i] = -self.Ydi[diode]
                    elif kind == EV_DON:
                        guards[i] = self.Ydv[diode]
                    elif kind == EV_TRIG:
                        coef, const = algebraic.trigger_rows[diode]
                        row = _decimal(coef) @ self.Y
                        row[net.n + net.ic] += Decimal.from_float(float(const))
                        guards[i] = row if algebraic.ev_id[i][2] > 0 else -row
                slopes = guards @ self.M
            self._guards = guards, np.abs(np.asarray(guards, dtype=float)), slopes
            self.nbytes += sum(x.nbytes + sum(map(sys.getsizeof, x.flat)) for x in (guards, slopes))
        return self._guards

    @property
    def guards(self):
        return self._guard_rows()[0]

    @property
    def guard_abs(self):
        return self._guard_rows()[1]

    @property
    def guard_slopes(self):
        return self._guard_rows()[2]

    def _level_rows(self, h, depth):
        """State rows of each dyadic E, finest first, in the caller's Decimal context."""
        n = self.state_count
        x = self.M[:n] * (Decimal.from_float(h) / (2 ** depth))
        e = x.copy()
        term = x
        scale = max(abs(x).flat) * Decimal(1).scaleb(-self.precision)
        k = 1
        while True:
            k += 1
            term = (term[:, :n] @ x) / k
            e += term
            if max(abs(term).flat) <= scale:
                break
        yield depth, e
        for j in range(depth - 1, -1, -1):
            e = 2 * e + e[:, :n] @ e
            yield j, e

    def levels(self, h, depth):
        """E-form exponential at every dyadic level, rounded after each complete exponential."""
        with localcontext() as context:
            context.prec = self.precision
            result = np.zeros((depth + 1,) + self.M.shape)
            for j, e in enumerate(self._dyadic_rows(h, depth)):
                result[j, :self.state_count] = e
            return result

    def _dyadic_rows(self, h, depth):
        key = (h, depth)
        if self._step_key != key:
            stored = self._pair_levels
            if stored is not None and stored[0] == h and stored[1] >= depth:
                steps = [_pair_decimal(level) for level in stored[2][:depth + 1]]
            else:
                steps = [None] * (depth + 1)
                for j, e in self._level_rows(h, depth):
                    steps[j] = e
            self._steps, self._step_key = steps, key
            self._step_bytes = sum(x.nbytes + sum(map(sys.getsizeof, x.flat)) for x in steps)
        return self._steps

    def trajectory(self, state, algebraic, h, depth):
        with localcontext() as context:
            context.prec = self.precision
            return _Trajectory(self, state, algebraic.manifold(), self._dyadic_rows(h, depth))


class _Trajectory:
    """Dyadic propagation and guard observation without rounding the boundary state."""

    def __init__(self, flow, state, manifold, steps):
        self.flow = flow
        self.start = _state(state)
        self.steps = steps
        self.projection = tuple(map(_decimal, manifold)) if manifold is not None else None
        self.opening = self.start
        if self.projection is not None:
            p, k = self.projection
            self.opening = self.start - p @ (k @ self.start)

    def step(self, state, level):
        with localcontext() as context:
            context.prec = self.flow.precision
            z = state.copy()
            if self.projection is not None:
                p, k = self.projection
                z -= p @ (k @ z)
            delta = self.steps[level] @ z
            z[:self.flow.state_count] += delta
            if self.projection is not None:
                z -= p @ (k @ z)
            return z

    def observe(self, state):
        with localcontext() as context:
            context.prec = self.flow.precision
            return (np.asarray(self.flow.guards @ state, dtype=float),
                    np.asarray(self.flow.guard_slopes @ state, dtype=float))
