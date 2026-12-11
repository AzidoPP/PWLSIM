"""Extended-precision finite-time flow of a stiff circuit configuration."""
from decimal import Decimal, DecimalException, localcontext
import math
import sys

import numpy as np

from .constants import EV_DOFF, EV_DON, EV_IRR, EV_TRIG
from .mna import _reduce, configuration_flow, configuration_matrices
from .kernels import equilibrate
from .segments import RATE, tracking_states


def _decimal(values):
    return np.vectorize(Decimal.from_float, otypes=[object])(np.asarray(values, dtype=float))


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


def certified_solve(net, matrix, rhs):
    """Solve a rejected LU system only if its physical MNA matrix has a certified inverse."""
    if _has_voltage_loop(net, matrix):
        return None, 0.0
    _, dr, dc = equilibrate(matrix)
    if dr is None:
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
            matrix, sx, su = configuration_matrices(net, key)
            rhs = np.hstack((sx, su))
            replaced = []
            if algebraic.cons_x is not None:
                switches = tuple(key[:net.nsw + net.nd])
                structure = net.sd_cache.get(switches, {}).get('struct')
                matrix, rhs, constraints = _reduce(net, matrix, rhs, key, structure)
                replaced = constraints[3]
            g = _physical_matrix(net, matrix, replaced)
            w = _solve(g, _decimal(rhs))
            selector, direct = configuration_flow(net, key)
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
