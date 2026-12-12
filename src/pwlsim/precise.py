"""Extended-precision finite-time flow of a stiff circuit configuration."""
from decimal import Decimal, DecimalException, localcontext
import math
import sys

import numpy as np

from .constants import EV_DOFF, EV_DON, EV_IRR, EV_TRIG
from .segments import RATE, tracking_states


def _decimal(values):
    return np.vectorize(Decimal.from_float, otypes=[object])(np.asarray(values, dtype=float))


# ---- pairs (hi, lo) of binary64 arrays: error-free sums and products split so that binary64 sums are exact

def _two_sum(a, b):
    s = a + b
    v = s - a
    return s, (a - (s - v)) + (b - v)


def _pair_add(a, b):
    s, e = _two_sum(a[0], b[0])
    return _two_sum(s, e + (a[1] + b[1]))


def _leading(x, axis, terms):
    """Part of x on a grid of the largest magnitude along axis: products of two such parts have at most
    53 - ceil(log2 terms) bits, so their sums over `terms` products are exact in binary64."""
    bits = (53 - max(0, math.ceil(math.log2(max(terms, 1))))) // 2
    largest = np.max(np.abs(x), axis=axis, keepdims=True)
    exponent = np.frexp(largest)[1]
    tau = np.ldexp(1.0, exponent + 53 - bits)
    lead = (x + tau) - tau
    return lead, x - lead


PAIR_FLOOR = 2.0 ** -75        # relative accuracy of the split products below
PAIR_ACCURACY = 2.0 ** -70     # a reference accepted within a margin of it
EXTENDED_UNIT = 2.0 ** -112    # unit of the extended arithmetic of the precise flow (bounds both backends' arithmetic)


def _pair_matmul(a, b):
    """(a_hi + a_lo) @ (b_hi + b_lo) with an exact leading product and a remainder in binary64: relative
    to |a| @ |b| the result is accurate to about 2^-75."""
    terms = a[0].shape[-1]
    a1, a2 = _leading(a[0], -1, terms)
    b1, b2 = _leading(b[0], 0, terms)
    # remainder [a1 a2] @ [b2; b_hi] as one product of inner dimension 2 terms
    return _two_sum(a1 @ b1, np.hstack((a1, a2 + a[1])) @ np.vstack((b2 + b[1], b[0])))


def _pair_scale(a, factor):
    """a * factor for a power-of-two factor (exact)."""
    return a[0] * factor, a[1] * factor


def _pair_divide(a, k):
    """a / k for a small integer k."""
    q = a[0] / k
    p = q * k
    return _two_sum(q, (((a[0] - p) - _product_error(q, k)) + a[1]) / k)


def _pair_times(a, factor):
    """a * factor for a binary64 factor."""
    p = a[0] * factor
    return _two_sum(p, _product_error(a[0], factor) + a[1] * factor)


def _refined_solve(g, rhs):
    """Solve (g_hi + g_lo) w = rhs by iterative refinement: binary64 LU, residuals from split products.
    Returns (w_hi, w_lo) and the size of the last correction relative to w."""
    import scipy.linalg as sl
    scale_r = np.ldexp(1.0, -np.frexp(np.max(np.abs(g[0]), axis=1))[1])[:, None]
    scale_c = np.ldexp(1.0, -np.frexp(np.max(np.abs(g[0] * scale_r), axis=0))[1])[None, :]
    lu = sl.lu_factor(g[0] * scale_r * scale_c, check_finite=False)

    def correction(residual):
        return sl.lu_solve(lu, residual * scale_r, check_finite=False) * scale_c.T

    w = (correction(rhs), np.zeros_like(rhs))
    previous = np.inf
    size = np.inf
    for _ in range(2 * 53):
        product = _pair_matmul(g, w)
        residual = _pair_add((rhs, np.zeros_like(rhs)), (-product[0], -product[1]))
        step = correction(residual[0] + residual[1])
        w = _pair_add(w, (step, np.zeros_like(step)))
        size = float(np.max(np.abs(step)) / max(np.max(np.abs(w[0])), np.finfo(float).tiny))
        if not np.isfinite(size) or size >= previous / 2 or size <= PAIR_FLOOR:
            break
        previous = size
    return w, size


def reference_generator(net, algebraic):
    """State rows of the generator from the exact resistor stamps, as (hi, lo) pairs, and the relative size
    of the last refinement step; None where rate-limiter tracking rows are involved."""
    key = algebraic.key
    if tracking_states(net, key):
        return None
    matrix, rhs, replaced, (selector, direct) = net.physical_system(key, algebraic.cons_x is not None)
    tail = getattr(net, 'G0_tail', None)
    tail = np.zeros_like(matrix) if tail is None else tail.copy()
    tail[net.sw_rows] = 0
    tail[replaced] = 0
    w, size = _refined_solve((matrix, tail), rhs)
    zero = np.zeros_like(selector, dtype=float)
    ab = _pair_matmul((np.asarray(selector, dtype=float), zero), w)
    ab = _pair_add(ab, (np.asarray(direct, dtype=float), np.zeros_like(direct, dtype=float)))
    if algebraic.cons_x is not None:
        cx = np.asarray(algebraic.cons_x, dtype=float)
        cp = np.asarray(algebraic.cons_P, dtype=float)
        normal = _pair_matmul((cx, np.zeros_like(cx)), ab)
        correction = _pair_matmul((cp, np.zeros_like(cp)), normal)
        ab = _pair_add(ab, (-correction[0], -correction[1]))
    return ab, size


def double_table_error(net, algebraic, h, table):
    """Error of the binary64 base-step table `table` (E = e^{M h} - I, projected) against a reference from
    the exact resistor stamps and split products, in energy coordinates: per unit of an energy-weighted initial
    state, and per unit of its own effect for every other column.  inf where no reference can be formed."""
    n, N = net.n, net.N
    reference = reference_generator(net, algebraic)
    if reference is None:
        return np.inf
    generator, size = reference
    if not size <= PAIR_ACCURACY:
        return np.inf
    norm = float(np.abs(generator[0]).sum(axis=0).max()) * h
    # a step of norm <= 2^-8 (ten Taylor terms reach the accuracy of the split products), then doublings to h
    depth = max(0, math.ceil(math.log2(norm) + 8)) if norm > 0 else 0
    x = _pair_times(generator, math.ldexp(h, -depth))
    e = x
    term = x
    for k in range(2, 40):
        term = _pair_matmul((term[0][:, :n], term[1][:, :n]), x)
        term = _pair_divide(term, k)
        e = _pair_add(e, term)
        if np.max(np.abs(term[0])) <= 2.0 ** -80 * max(np.max(np.abs(e[0])), np.finfo(float).tiny):
            break
    for _ in range(depth):
        square = _pair_matmul((e[0][:, :n], e[1][:, :n]), e)
        e = _pair_add(_pair_scale(e, 2.0), square)
    full = np.zeros((N, N))
    full[:n] = e[0] + e[1]
    from .kernels import project_propagator
    full = project_propagator(full, algebraic.manifold(), 1.0)
    return state_measure(net, np.abs(np.asarray(table)[:n] - full[:n]), full)


def _product_error(a, b):
    """Rounding error of the elementwise products a * b (Dekker's split, no fused multiply-add needed)."""
    p = a * b
    c = 134217729.0 * a
    a1 = c - (c - a)
    a2 = a - a1
    d = 134217729.0 * b
    b1 = d - (d - b)
    b2 = b - b1
    return ((a1 * b1 - p) + a1 * b2 + a2 * b1) + a2 * b2


def current_guard_rate(net, algebraic):
    """Largest rate (1/s) at which the current guard of a conducting diode reads capacitive states: the sum over
    capacitor voltages of |c_k| / C_k and over capacitor charges of |c_k|.  A binary64 state carries a voltage to
    eps |v|, so such a guard reads the diode current to eps |v| |c|, which against the current C |v| / h that the
    capacitances carry over a base step h is eps h times this rate."""
    n = net.n
    kinds = list(net.x_kind[:n])
    voltage = np.array([k == 'C' for k in kinds], dtype=bool)
    charge = np.array([k == 'CQ' for k in kinds], dtype=bool)
    if not (voltage.any() or charge.any()):
        return 0.0
    weights = np.where(voltage, np.asarray(net.w_diag[:n], dtype=float), 1.0)
    per_state = np.where(voltage, 1.0 / weights, np.where(charge, 1.0, 0.0))
    guard_kinds = np.asarray(algebraic.ev_kind)
    rows = np.flatnonzero((guard_kinds == EV_DOFF) | (guard_kinds == EV_IRR))
    if not len(rows):
        return 0.0
    return float(np.max(np.abs(np.asarray(algebraic.Cev, dtype=float)[rows, :n]) @ per_state))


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


def _state(values):
    """Preserve Decimal coordinates received from the previous interval."""
    values = np.asarray(values)
    if values.dtype != object:
        return _decimal(values)
    return np.array([value if isinstance(value, Decimal) else Decimal.from_float(float(value))
                     for value in values], dtype=object)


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
        context.prec = 40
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


class PreciseFlow:
    """Physical generator and output rows before rounding to binary64."""

    def __init__(self, net, algebraic, depth):
        self.state_count = net.n
        self._step_key = self._steps = None
        self.precision = max(40, 20 + math.ceil(depth * math.log10(2)))
        with localcontext() as context:
            context.prec = self.precision
            key = algebraic.key
            matrix, rhs, replaced, (selector, direct) = net.physical_system(key, algebraic.cons_x is not None)
            g = _physical_matrix(net, matrix, replaced)
            w = _solve(g, _decimal(rhs))
            ab = _decimal(selector) @ w + _decimal(direct)
            if algebraic.cons_x is not None:
                ab -= _decimal(algebraic.cons_P) @ (_decimal(algebraic.cons_x) @ ab)
            self.Y = _decimal(net.Ysel) @ w + _decimal(net.Ydir)
            tracking = tracking_states(net, key)
            if tracking:
                coefs = [sb.coef for sb in net.seg if sb.kind == RATE and sb.x in tracking]
                rows = (_decimal(coefs) @ self.Y)[:, :net.n]
                system = _decimal(np.eye(len(tracking))) - rows[:, tracking]
                rows[:, tracking] = Decimal(0)
                ab[tracking] = _solve(system, rows @ ab)
            self.M = np.full((net.N, net.N), Decimal(0), dtype=object)
            self.M[:net.n] = ab
            self.Ydi = self.Y[net.d_irow].copy()
            self.Ydv = self.Y[net.d_vrow].copy()
            if net.nd:
                self.Ydv[:, net.n + net.ic] -= _decimal(net.d_vf)
            self.guards = _decimal(algebraic.Cev)
            for i, (kind, diode) in enumerate(zip(algebraic.ev_kind, algebraic.ev_el)):
                if kind in (EV_DOFF, EV_IRR):
                    self.guards[i] = -self.Ydi[diode]
                elif kind == EV_DON:
                    self.guards[i] = self.Ydv[diode]
                elif kind == EV_TRIG:
                    coef, const = algebraic.trigger_rows[diode]
                    row = _decimal(coef) @ self.Y
                    row[net.n + net.ic] += Decimal.from_float(float(const))
                    self.guards[i] = row if algebraic.ev_id[i][2] > 0 else -row
            self.guard_abs = np.abs(np.asarray(self.guards, dtype=float))
            self.guard_slopes = self.guards @ self.M
            self.nbytes = self.guard_abs.nbytes + sum(x.nbytes + sum(map(sys.getsizeof, x.flat))
                              for x in (self.M, self.Y, self.Ydi, self.Ydv, self.guards, self.guard_slopes))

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
