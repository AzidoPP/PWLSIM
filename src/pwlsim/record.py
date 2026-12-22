from functools import partial
from decimal import Decimal, localcontext
import math
import numpy as np
from .constants import EV_IRR, EV_QOFF, EVENT_NAMES, MACHINE_EPSILON
from .precise import (PairArray, PreciseFlow, exact_product, pair_gramian, pair_matmul, pair_mean, pair_mul,
                      pair_row_dots, pair_rows_of, pair_state, pair_times)
from .kernels import (balanced_flow, centered_gramian_chain, expm_e, gramian_chain, increment_flow,
                      increment_moments, refined_increment_mean)



def gramian_from_levels(matrix, h, levels, cutoff, Zg, ksteps, path, chain=None):
    """W = int z z^T dt over a piece (ksteps standard steps, then the dyadic path). chain: the Gramian chain
    to use (default: gramian_chain as bound at call time)."""
    if chain is None:
        chain = gramian_chain
    N = matrix.shape[0]
    W = np.zeros((N, N))
    if ksteps > 0:
        G = Zg[:ksteps]
        W += chain(matrix, levels, h, G.T @ G, cutoff, {0})[0]
    if path:
        zp = Zg[ksteps]
        S = np.outer(zp, zp)
        need = set(path)
        Wl = chain(matrix, levels, h, S, max(cutoff, max(need)), need)
        acc = Wl[path[-1]]
        for l in reversed(path[:-1]):
            El = levels[l]
            X = El @ acc
            acc = Wl[l] + acc + X + X.T + X @ El.T
        W += acc
    return W


def _gramian(a, d, Zg, ksteps, path):
    _, matrix = flow_operands(a)
    h, levels, cutoff = step_operands(d)
    return gramian_from_levels(matrix, h, levels, cutoff, Zg, ksteps, path)


class _Piece(object):
    """one configuration interval [ta, tb]: K standard steps of length h (start states Zg) and a
    dyadic remainder path from zP (length tP).  Stores what is needed for exact integrals of any
    output expression."""
    __slots__ = ('aid', 'ta', 'tb', 'za', 'zb', 'h', 'Zg', 'D1g', 'Vb', 'zP', 'tP', 'd1P', 'VP',
                 'Iz', 'W', 'SZ', 'CZ', 'SZa', 'CZa')

    def lin(self, r):
        """int (r.z) dt"""
        return r @ self.Iz

    def quad(self, ra, rb=None):
        """int (ra.z)(rb.z) dt"""
        Ya = ra[None, :]
        Yb = None if rb is None else rb[None, :]
        return float(self.quad_rows(Ya, Yb)[0])

    def quad_rows(self, Ya, Yb=None):
        """int (Ya z)_i (Yb z)_i dt for all rows i.  Two exact representations are evaluated:
        the Gramian W (precise when states change strongly within a step, e.g. stiff discharges)
        and the start-centred form (precise for small differences of large, slowly varying
        states, e.g. mOhm ESR currents on kV capacitors); per row the one with the smaller
        rounding bound (sum of absolute values of the summed terms) is returned."""
        same = Yb is None
        if same:
            Yb = Ya
        aYa, aYb = np.abs(Ya), np.abs(Yb)
        # Gramian form
        qW = np.einsum('ij,jk,ik->i', Ya, self.W, Yb)
        eW = np.einsum('ij,jk,ik->i', aYa, np.abs(self.W), aYb)
        # centred form
        qC = np.zeros(Ya.shape[0])
        eC = np.zeros(Ya.shape[0])
        if self.Zg is not None:
            A = self.Zg @ Ya.T
            B = A if same else self.Zg @ Yb.T
            DA = self.D1g @ Ya.T
            DB = DA if same else self.D1g @ Yb.T
            t1 = self.h * A * B
            t2 = A * DB + B * DA
            v = np.einsum('ij,jk,ik->i', Ya, self.Vb, Yb)
            qC += t1.sum(axis=0) + t2.sum(axis=0) + v
            aZ = np.abs(self.Zg)
            pa = aZ @ aYa.T
            pb = pa if same else aZ @ aYb.T
            eC += (np.abs(t1) + np.abs(A * DB) + np.abs(B * DA)
                   + self.h * (np.abs(A) * pb + np.abs(B) * pa)).sum(axis=0) \
                + np.einsum('ij,jk,ik->i', aYa, np.abs(self.Vb), aYb)
        elif getattr(self, 'SZ', None) is not None:
            # long piece stored by its step sums SZ = sum z z^T, CZ = sum z d1^T: the same centred-form
            # integral (sums rearranged); the rounding bound is an upper bound through |z| |z|^T, |z| |d1|^T sums
            v = np.einsum('ij,jk,ik->i', Ya, self.Vb, Yb)
            qC += self.h * np.einsum('ij,jk,ik->i', Ya, self.SZ, Yb) \
                + np.einsum('ij,jk,ik->i', Ya, self.CZ, Yb) + np.einsum('ij,jk,ik->i', Yb, self.CZ, Ya) + v
            eC += 3.0 * self.h * np.einsum('ij,jk,ik->i', aYa, self.SZa, aYb) \
                + np.einsum('ij,jk,ik->i', aYa, self.CZa, aYb) + np.einsum('ij,jk,ik->i', aYb, self.CZa, aYa) \
                + np.einsum('ij,jk,ik->i', aYa, np.abs(self.Vb), aYb)
        if self.zP is not None:
            a = Ya @ self.zP
            b = a if same else Yb @ self.zP
            da = Ya @ self.d1P
            db = da if same else Yb @ self.d1P
            v = np.einsum('ij,jk,ik->i', Ya, self.VP, Yb)
            qC += self.tP * a * b + a * db + b * da + v
            az = np.abs(self.zP)
            eC += self.tP * np.abs(a * b) + np.abs(a * db) + np.abs(b * da) \
                + self.tP * (np.abs(a) * (aYb @ az) + np.abs(b) * (aYa @ az)) \
                + np.einsum('ij,jk,ik->i', aYa, np.abs(self.VP), aYb)
        return np.where(eC < eW, qC, qW)


_ENGINE_QUAD_ROWS = _Piece.quad_rows       # compiled kernels replace only this evaluation, never a patched one


def observable_coordinates(flow, output):
    """Align an output and its independent derivative directions with state axes (the two constant
    coordinates of increment_flow stay fixed)."""
    free = np.ones(len(output), dtype=bool)
    free[-2:] = False
    row = output.copy()
    transforms = []
    while free.any():
        row[~free] = 0
        pivot = int(np.argmax(np.abs(row)))
        if row[pivot] == 0:
            break
        free[pivot] = False
        change = row / row[pivot]
        if np.count_nonzero(change) > 1:
            flow[pivot] = change @ flow
            change[pivot] = 0
            flow -= np.outer(flow[:, pivot], change)
            transforms.append((pivot, np.asarray(change, dtype=float)))
        row = flow[pivot].copy()
    return np.asarray(flow, dtype=float), transforms


class _FactoredPiece(_Piece):
    """Moments of a continuous interval in coordinates centered at its initial state."""
    __slots__ = ('_active', '_scale', '_flow', '_flow_norm', '_moments', '_first', '_storage_rows', '_matrix',
                 '_refined_mean', '_balanced', '_precise_start', '_precise_end', '_precise_gramian', '_precise_mean',
                 '_local_duration', '_precise_flow', '_precise_extended')

    def __init__(self, aid, matrix, ta, tb, za, zb, h, storage_rows, balanced=None):
        self.aid, self.ta, self.tb, self.h = aid, ta, tb, h
        self.za, self.zb = za.copy(), zb.copy()
        self._balanced = balanced_flow(matrix) if balanced is None else balanced
        self._active, self._scale = self._balanced[:2]
        self._flow = None                       # built at the first moment query
        self._moments = None
        self._first = None                      # the first moments alone, where the factor is not built
        self._storage_rows = storage_rows
        self._matrix = matrix
        self._refined_mean = None

    def _duration(self):
        return getattr(self, '_local_duration', self.tb - self.ta)

    def extend(self, tb, zb):
        """the piece continued to tb (end state zb): its moments are those of the longer interval (the increment flow
        depends on the start only)"""
        self.tb, self.zb = tb, zb.copy()
        self._moments = self._first = None
        self._refined_mean = None

    def bind_precise(self, flow):
        """The rows from the exact stamps of the piece's configuration: a precise.PreciseFlow shared by the pieces of the
        configuration, or a callable returning it (resolved at the piece's first query in pair arithmetic)."""
        self._precise_flow = flow

    def exact_flow(self):
        flow = self._precise_flow
        if not isinstance(flow, PreciseFlow):
            flow = self._precise_flow = flow()
        return flow

    @property
    def _precise_outputs(self):
        """Output rows of the generator from the exact stamps (a PairArray; pieces of precise configurations)."""
        if getattr(self, '_precise_flow', None) is None:
            raise AttributeError('_precise_outputs')
        Y = self.exact_flow().rows[1]
        return PairArray(Y[0], Y[1])

    def _observe(self, rows):
        dynamic = rows[..., self._active] * self._scale
        initial = np.expand_dims(rows @ self.za, axis=-1)
        return np.concatenate((dynamic, initial, np.zeros_like(initial)), axis=-1)

    def _increment(self):
        if self._flow is None:
            _, _, self._flow = increment_flow(self._matrix, self.za, self._balanced)
        return self._flow

    def _basis(self):
        if self._moments is None:
            self._moments = increment_moments(self._increment(), self._duration())
        return self._moments

    def _mean_moments(self):
        """the first moments (linear integrals need no second-moment factor; the same mean as _basis)"""
        if self._moments is not None:
            return self._moments[0]
        first = getattr(self, '_first', None)
        if first is None:
            first = self._first = increment_moments(self._increment(), self._duration(), square_root=False)[0]
        return first

    def _output_basis(self, output, refined=False):
        """Use an output and its independent derivative directions as state coordinates."""
        if not np.any(output[:-2]):
            return self._increment(), output, ()
        first = int(np.argmax(np.abs(output[:-2])))
        if refined and getattr(self, '_storage_rows', None):
            with localcontext() as precision:
                precision.prec = 38
                flow, transforms = self._refined_coordinates(output)
        else:
            flow, transforms = observable_coordinates(self._increment().copy(), output)
        aligned = np.zeros_like(output)
        aligned[first], aligned[-2:] = output[first], output[-2:]
        return flow, aligned, transforms

    def _refined_coordinates(self, output):
        decimal = np.vectorize(Decimal.from_float, otypes=[object])
        return observable_coordinates(self._decimal_flow(decimal), decimal(output))

    def _decimal_flow(self, decimal):
        # Retain physical C dv/dt = i and L di/dt = v quotients until
        # correlated coordinates have been subtracted.
        flow = decimal(self._increment())
        scale = decimal(self._scale)
        initial = decimal(self.za)
        count = len(self._active)
        for index, lump in enumerate(self._active):
            numerator, mass = self._storage_rows.get(lump, (self._matrix[lump], 1.0))
            row = decimal(numerator)
            denominator = Decimal.from_float(mass) * scale[index]
            flow[index, :count] = row[self._active] * scale / denominator
            flow[index, count] = (row @ initial) / denominator
            flow[index, count + 1] = Decimal(0)
        return flow

    def _mean(self, duration):
        """Mean of the pair state over [0, duration] from the pair start (precise.pair_mean; kept for the piece's own
        duration)."""
        full = duration == self._duration()
        mean = getattr(self, '_precise_mean', None) if full else None
        if mean is None:
            start = self._precise_start
            mean = pair_mean(self.exact_flow().rows[0], (start[0], start[1]), duration)
            if full:
                self._precise_mean = mean
        return mean

    def _precise_linear(self, rows, duration):
        """Integrals over [0, duration] of rows (a PairArray, or binary64 rows) on the pair trajectory: each row at the
        pair mean times the duration, in pair arithmetic (C++ FactoredPiece::precise_integral)."""
        mean = self._mean(duration)
        dots = pair_row_dots(pair_rows_of(rows), (mean[0][None, :], mean[1][None, :]))
        return pair_times(dots, duration)[0]

    def precise_row(self, coefficients, constant, column):
        """The pair row (2, N) of an output expression on the generator from the exact stamps."""
        return self.exact_flow().output_row(coefficients, constant, column)

    def precise_pair_row(self, coefficients, constant, column):
        """The same row as a PairArray (the record's moments)."""
        row = self.precise_row(coefficients, constant, column)
        return PairArray(row[0], row[1])

    def precise_expression(self, coefficients, constant, column, duration):
        return self._precise_linear(self.precise_pair_row(coefficients, constant, column), duration)[0]

    def precise_values(self, coefficients, constant, column, algebraic, durations):
        """Observe an output on the pair trajectory before rounding (nearly equal node voltages of a small
        resistance)."""
        row = self.precise_row(coefficients, constant, column)
        return self.precise_samples(row[:, None, :], algebraic, durations)[:, 0]

    def precise_samples(self, rows, algebraic, durations):
        """Observe pair output rows (2, m, N) on the pair trajectory at the local times durations: (len, m)."""
        from .precise import PairRows
        if not len(durations):
            return np.empty((0, rows.shape[1]))
        return (PairRows(rows[0], rows[1]) @ _PairSampler(self, algebraic).states(durations))[0].T

    def precise_observer(self, coefficients, constant, column, algebraic):
        """The values and local time derivatives of an output on the pair trajectory at local times (arrays), read
        through one sampler (its states kept between calls)."""
        from .precise import PairRows
        flow = self.exact_flow()
        sampler = _PairSampler(self, algebraic)
        row = self.precise_row(coefficients, constant, column)
        n = flow.state_count
        M = flow.rows[0]
        slope = np.zeros_like(row)
        slope[0], slope[1] = pair_matmul((row[0][None, :n], row[1][None, :n]), (M[0][:n], M[1][:n]))
        second = pair_matmul((slope[0][None, :n], slope[1][None, :n]), (M[0][:n], M[1][:n]))
        curved = bool(np.any(second[0] != 0) or np.any(second[1] != 0))
        reader = PairRows(np.array([row[0], slope[0]]), np.array([row[1], slope[1]]))

        def observe(durations):
            values = (reader @ sampler.states(durations))[0]
            return values[0], values[1]

        return observe, curved
    def _physical_products(self, Ya, Yb):
        """Integrals of (a z)(b z) over the piece on the pair trajectory: a^T W b times the duration, W the pair mean of
        z z^T (precise.pair_gramian, kept); a row that reads only states the configuration keeps constant (zero rows of
        the generator) multiplies the other row's first moment (its value at the pair start times that integral), in
        pair arithmetic (C++ FactoredPiece::precise_product, the same operations)."""
        duration = self._duration()
        flow = self.exact_flow()
        start = self._precise_start
        if getattr(self, '_precise_gramian', None) is None:
            self._precise_gramian = pair_gramian(flow.rows[0], (start[0], start[1]), duration)
        W = self._precise_gramian
        a = pair_rows_of(Ya)
        b = a if Yb is None else pair_rows_of(Yb)
        projected = pair_matmul(W, (b[0].T, b[1].T))
        products = pair_times(pair_row_dots(a, (projected[0].T, projected[1].T)), duration)[0]
        active = flow.active
        const_a = ~np.any((a[0][:, active] != 0) | (a[1][:, active] != 0), axis=1)
        const_b = ~np.any((b[0][:, active] != 0) | (b[1][:, active] != 0), axis=1)
        if np.any(const_a | const_b):
            mean = self._mean(duration)
            for constant, moving, selected in ((a, b, const_a), (b, a, const_b & ~const_a)):
                if selected.any():
                    values = pair_row_dots((constant[0][selected], constant[1][selected]), (start[0][None], start[1][None]))
                    linear = pair_row_dots((moving[0][selected], moving[1][selected]), (mean[0][None], mean[1][None]))
                    products[selected] = pair_times(pair_mul(values, linear), duration)[0]
        return products

    def lin(self, rows):
        if getattr(self, '_precise_flow', None) is not None:
            value = self._precise_linear(rows, self._duration())
            return value[0] if rows.ndim == 1 else value
        mean = self._mean_moments()
        single = rows.ndim == 1
        output = self._observe(np.atleast_2d(rows))
        averages = output @ mean
        scale = np.abs(output) @ np.abs(mean)
        duration = self._duration()
        norm = getattr(self, '_flow_norm', None)
        if norm is None:
            norm = self._flow_norm = np.linalg.norm(self._increment(), ord=1)
        amplification = max(1.0, norm * duration)
        sensitive = (scale > 32 * np.abs(averages)) & (
            amplification * MACHINE_EPSILON * scale > 1e-10 * np.abs(averages))
        if sensitive.any() and EXTRAS['refine_moments'] and getattr(self, '_matrix', None) is not None:
            rows = np.atleast_2d(rows)[sensitive]
            decimal = np.vectorize(Decimal.from_float, otypes=[object])
            with localcontext() as precision:
                precision.prec = 38
                if self._refined_mean is None:
                    self._refined_mean = refined_increment_mean(self._decimal_flow(decimal), duration)
                coeff = decimal(rows[..., self._active]) * decimal(self._scale)
                at_start = decimal(rows) @ decimal(self.za)
                averages[sensitive] = np.asarray(at_start + coeff @ self._refined_mean[:-2], dtype=float)
        result = duration * averages
        return result[0] if single else result

    def partial_integral(self, row, duration):
        if getattr(self, '_precise_flow', None) is not None:
            return self._precise_linear(row, duration)[0]
        mean, _ = increment_moments(self._increment(), duration, square_root=False)
        return duration * (self._observe(row) @ mean)

    def quad_rows(self, Ya, Yb=None):
        if getattr(self, '_precise_flow', None) is not None:
            return self._physical_products(Ya, Yb)
        return self._products(((Ya, Yb),))[0]

    def _products(self, batches):
        """One factorization per distinct sensitive output of the same piece."""
        pending = {}
        values = [self._project_rows(ya, yb, pending) for ya, yb in batches]
        duration = self._duration()
        for (refined, _), jobs in pending.items():
            first = jobs[0][0]
            flow, output, transforms = self._output_basis(first, refined)
            if not transforms:
                continue
            _, projection = increment_moments(flow, duration)
            left = output @ projection
            for _, second, result, i in jobs:
                if second is None:
                    right = left
                else:
                    other = second.copy()
                    for pivot, change in transforms:
                        other -= other[pivot] * change
                    right = other @ projection
                result[i] = left @ right
        return tuple(duration * value for value in values)

    def _project_rows(self, Ya, Yb, pending):
        duration = self._duration()
        _, factor = self._basis()
        a = self._observe(Ya)
        b = a if Yb is None else self._observe(Yb)
        left = a @ factor
        right = left if Yb is None else b @ factor
        result = np.einsum('ij,ij->i', left, right)
        # a factor that is constant over the interval (no dynamic coordinate: a DC source's voltage, a constant input)
        # multiplies the other row's first moment: int c y dt = c int y dt from the first moments themselves, not
        # through the second-moment factor (whose rounding in stiff intervals is not that of the first moments: the
        # source's v i would differ from v times its charge)
        const_a = ~np.any(a[:, :-2] != 0.0, axis=1)
        const_b = const_a if Yb is None else ~np.any(b[:, :-2] != 0.0, axis=1)
        exact = const_a | const_b
        if exact.any() and duration > 0:
            Ya2 = np.atleast_2d(Ya)
            Yb2 = Ya2 if Yb is None else np.atleast_2d(Yb)
            for i in np.flatnonzero(exact):
                # the same first moment as lin (with its refinement), per unit time
                if const_a[i]:
                    result[i] = a[i, -2] * self.lin(Yb2[i]) / duration
                else:
                    result[i] = b[i, -2] * self.lin(Ya2[i]) / duration
        # Re-express branch directions if projection substantially amplifies
        # rounding of the shared factor. The threshold is in bits of precision.
        left_scale = np.max(np.abs(a) @ np.abs(factor), axis=1)
        left_signal = np.max(np.abs(left), axis=1)
        right_scale = left_scale if Yb is None else np.max(np.abs(b) @ np.abs(factor), axis=1)
        right_signal = left_signal if Yb is None else np.max(np.abs(right), axis=1)
        refine = EXTRAS['refine_moments']
        for i in np.flatnonzero(((left_scale > 32 * left_signal) | (right_scale > 32 * right_signal)) & refine & ~exact):
            first, second = a[i], b[i]
            if Yb is not None and left_scale[i] * right_signal[i] < right_scale[i] * left_signal[i]:
                first, second = second, first
            refined = (left_scale[i] * math.sqrt(MACHINE_EPSILON) > left_signal[i]
                       or right_scale[i] * math.sqrt(MACHINE_EPSILON) > right_signal[i])
            pending.setdefault((refined, first.tobytes()), []).append(
                (first, None if Yb is None else second, result, i))
        return result

    def output_values(self, row, durations, states):
        """Evaluate a branch in increment coordinates where direct subtraction loses digits."""
        values = states @ row
        magnitudes = np.abs(states) @ np.abs(row)
        indices = np.flatnonzero(magnitudes > 32 * np.abs(values))
        if len(indices) and EXTRAS['refine_samples']:
            refined = np.any(magnitudes[indices] * math.sqrt(MACHINE_EPSILON) > np.abs(values[indices]))
            flow, coefficient, _ = self._output_basis(self._observe(row), refined)
            for i in range(0, len(indices), 64):
                batch = indices[i:i + 64]
                generators = flow[None] * durations[batch, None, None]
                increments = expm_e(generators, 1.0)[:, :, -2:].sum(axis=2)
                values[batch] = coefficient[-2] + increments @ coefficient
        return values


class _PairSampler:
    """Pair states of a piece of a configuration on tables from the exact stamps at local times, from its pair start
    (C++ FactoredPiece::PreciseSampler, the same operations): whole steps by the power tables of the base step, the
    fraction by table steps down to the Taylor level and one point of the Taylor series of its tile below it.  The
    states after the leading bits of every time read and the Taylor terms of every tile read are kept, and the times of
    one call are read together: the states missing for them are stepped level by level in the order of the levels (a
    state's leading levels come first), one pair product per level for all of them; the missing tiles are expanded
    together; the points of the tiles are summed together (each state is the one a single read gives, bit for bit)."""

    def __init__(self, piece, algebraic):
        self.piece, self.algebraic = piece, algebraic
        self.flow = flow = piece.exact_flow()
        flow.ensure_tables(piece.h)
        self.trajectory = None
        self.nodes = {}                 # leading levels -> pair state (2, N)
        self.tiles = {}                 # leading levels -> Taylor terms (K + 1, 2, N) of the tile from that state

    def _path(self, dt):
        """The levels of the leading bits of dt / h (powers of the base step first) and the fraction of the Taylor
        tile below them."""
        bits, denominator = (dt / self.piece.h).as_integer_ratio()
        levels, fine, top = [], 0.0, self.flow.top
        while bits:
            level = denominator.bit_length() - bits.bit_length()
            if level > top:
                fine = math.ldexp(float(bits), -(denominator.bit_length() - 1) + top)
                break
            levels.append(level)
            bits ^= 1 << (bits.bit_length() - 1)
        return tuple(levels), fine

    def states(self, durations):
        piece, flow = self.piece, self.flow
        full = piece._duration()
        end = getattr(piece, '_precise_end', None)
        out = np.empty((2, flow.size, len(durations)))
        leaves = []
        for i, dt in enumerate(durations):
            dt = float(dt)
            if dt == full and end is not None:
                out[:, :, i] = end
                continue
            if dt <= 0 and self.algebraic.cons_x is None:
                out[:, :, i] = piece._precise_start
                continue
            if self.trajectory is None:
                self.trajectory = flow.trajectory(piece._precise_start)
                self.nodes[()] = self.trajectory.opening
            if dt <= 0:
                out[:, :, i] = self.trajectory.opening
                continue
            levels, fine = self._path(dt)
            leaves.append((i, levels, fine))
        if not leaves:
            return out
        trajectory, nodes = self.trajectory, self.nodes
        missing = {}
        for _, levels, _ in leaves:
            for k in range(len(levels), 0, -1):
                if levels[:k] in nodes:
                    break
                missing.setdefault(levels[k - 1], {})[levels[:k]] = None
        for level in sorted(missing):
            children = list(missing[level])
            table = flow.table(level) if level > 0 else flow.power(-level)
            stepped = trajectory.apply(np.stack([nodes[c[:-1]] for c in children], axis=2), table)
            for j, child in enumerate(children):
                nodes[child] = stepped[:, :, j]
        expand = list(dict.fromkeys(levels for _, levels, fine in leaves if fine and levels not in self.tiles))
        if expand:
            terms = trajectory.series(np.stack([nodes[p] for p in expand], axis=2), flow.top)     # (K + 1, 2, N, J)
            for j, prefix in enumerate(expand):
                self.tiles[prefix] = terms[:, :, :, j]
        fines = [(i, levels, fine) for i, levels, fine in leaves if fine]
        if fines:
            used = list(dict.fromkeys(levels for _, levels, _ in fines))
            terms = np.stack([self.tiles[p] for p in used], axis=3)
            where = {p: j for j, p in enumerate(used)}
            out[:, :, [i for i, _, _ in fines]] = _combine_points(terms, [where[levels] for _, levels, _ in fines],
                                                                [fine for _, _, fine in fines])
        for i, levels, fine in leaves:
            if not fine:
                out[:, :, i] = nodes[levels]
        return out


def _combine_points(terms, tiles, fractions):
    """The points sum_k T_k u^k of the Taylor terms (K + 1, 2, N, J) of tiles, one per (tile, u): (2, N, len), each
    the running sums of precise._Trajectory.combine (the terms' entries of a component times the pair powers of u)."""
    from .precise import _product_error, _running_sums
    T = terms[:, :, :, tiles].transpose(3, 1, 2, 0)                     # (L, 2, N, K + 1)
    # the pair powers of every fraction (precise.pair_powers of each: the same operations, elementwise)
    u = np.asarray(fractions, dtype=float)
    ph, pl = np.empty((len(u), terms.shape[0])), np.empty((len(u), terms.shape[0]))
    ph[:, 0], pl[:, 0] = 1.0, 0.0
    for k in range(1, terms.shape[0]):
        p = ph[:, k - 1] * u
        e = _product_error(ph[:, k - 1], u, p) + pl[:, k - 1] * u
        ph[:, k] = p + e
        pl[:, k] = e - (ph[:, k] - p)
    hi, lo = T[:, 0], T[:, 1]
    ph, pl = ph[:, None, :], pl[:, None, :]
    L, N, K = hi.shape
    p = hi * ph
    sums = _running_sums(p.reshape(L * N, K), _product_error(hi, ph, p).reshape(L * N, K),
                         (hi * pl + lo * ph).reshape(L * N, K), ((hi == 0.0) & (lo == 0.0)).reshape(L * N, K))
    return sums.reshape(2, L, N).transpose(0, 2, 1)


def branch_products(piece, Y, rv, ri):
    """All squares and voltage-current products for one recorded interval."""
    if isinstance(piece, _FactoredPiece) and getattr(piece, '_precise_flow', None) is None:
        return piece._products(((Y, None), (Y[rv], Y[ri])))
    return quadratic_rows(piece, Y), quadratic_rows(piece, Y[rv], Y[ri])


def quadratic_rows(piece, Ya, Yb=None):
    """piece.quad_rows(Ya, Yb)"""
    return piece.quad_rows(Ya, Yb)


def quadratic_form(piece, ra, rb=None):
    """piece.quad(ra, rb) for single rows"""
    return piece.quad(ra, rb)


def _make_piece(context, a, d, t_a, t_b, z_a, z_b, Zg, ksteps, path):
    context = recorder_inputs(context)
    return _integrate_piece(a, d, context.offsets(a, d), context.options.piece_steps_full,
                            t_a, t_b, z_a, z_b, Zg, ksteps, path)


def moment_chains():
    """(gramian_chain, centered_gramian_chain) as bound now (an outside replacement is called)."""
    return gramian_chain, centered_gramian_chain


def flow_operands(flow):
    """An interval can supply its live configuration or its retained (identity, matrix) pair."""
    return flow if isinstance(flow, tuple) else (flow.id, flow.M)


def step_operands(steps):
    """Exact integration uses the step duration, exponential levels and doubling cutoff."""
    return steps if isinstance(steps, tuple) else (steps.h, steps.E, steps.jc)


def _integrate_piece(a, d, PT, full_steps, t_a, t_b, z_a, z_b, Zg, ksteps, path):
    identity, matrix = flow_operands(a)
    h, levels, cutoff = step_operands(d)
    gramian, centred = moment_chains()
    p = _Piece()
    p.aid, p.ta, p.tb = identity, t_a, t_b
    p.za, p.zb = z_a.copy(), z_b.copy()
    p.h = h
    N = matrix.shape[0]
    Iz = np.zeros(N)
    if ksteps > 0:
        G = np.array(Zg[:ksteps])
        p.Zg = G
        p.D1g = G @ PT[0].T
        S = G.T @ G
        p.Vb = centred(matrix, levels, PT, h, S, cutoff, {0})[0]
        Iz += h * G.sum(axis=0) + p.D1g.sum(axis=0)
    else:
        p.Zg = p.D1g = p.Vb = None
    if path:
        zp = Zg[ksteps].copy()
        S = np.outer(zp, zp)
        need = set(path)
        Vl = centred(matrix, levels, PT, h, S, max(cutoff, max(need)), need)
        lr = path[-1]
        accV = Vl[lr]
        accP = PT[lr].copy()
        acct = h * 2.0 ** (-lr)
        for l in reversed(path[:-1]):
            El = levels[l]
            ES = El @ S
            Y = accP @ S
            Z = (Y + El @ Y) @ El.T                     # Phi_a Pt_b S E_a^T
            X = El @ accV
            accV = Vl[l] + acct * (ES @ El.T) + Z + Z.T + accV + X + X.T + X @ El.T
            accP = PT[l] + acct * El + accP + El @ accP
            acct += h * 2.0 ** (-l)
        p.zP = zp
        p.tP = acct
        p.d1P = accP @ zp
        p.VP = accV
        Iz += acct * zp + p.d1P
    else:
        p.zP = p.d1P = p.VP = None
        p.tP = 0.0
    p.Iz = Iz
    p.W = gramian_from_levels(matrix, h, levels, cutoff, Zg, ksteps, path, gramian)
    p.SZ = None
    if p.Zg is not None and full_steps and ksteps > full_steps:
        G, D = p.Zg, p.D1g
        aG = np.abs(G)
        p.SZ, p.CZ = G.T @ G, G.T @ D
        p.SZa, p.CZa = aG.T @ aG, aG.T @ np.abs(D)
        p.Zg = p.D1g = None
    return p


class _RecordedBasis:
    """Private copies of the numerical inputs shared by recorded pieces of one configuration."""
    def __init__(self, a, d, pt, step_limit):
        identity, matrix = flow_operands(a)
        h, levels, cutoff = step_operands(d)
        self.flow = identity, matrix.copy(order='K')
        self.steps = h, levels.copy(order='K'), cutoff
        self.offsets = pt.copy(order='K')
        self.piece_steps_full = step_limit

    def __setstate__(self, state):
        if 'alg' in state:
            alg, dyn = state.pop('alg'), state.pop('dyn')
            state['flow'] = alg.id, alg.M
            state['steps'] = dyn.h, dyn.E, dyn.jc
            state['offsets'] = dyn.pst
        self.__dict__.update(state)


class _DeferredPiece(_Piece):
    def __init__(self, basis, ta, tb, za, zb, grid, steps, path):
        self.aid, self.h = basis.flow[0], basis.steps[0]
        self.ta, self.tb, self.za, self.zb = ta, tb, za.copy(), zb.copy()
        self._pending = (basis, grid.copy(order='K'), steps, tuple(path))

    def __getattr__(self, name):
        pending = self.__dict__.get('_pending')
        if pending is None or name not in _Piece.__slots__:
            raise AttributeError(name)
        basis, grid, steps, path = pending
        if name == 'Iz':
            # Reverse-charge audits and linear means need only the first moment.
            h, levels, _ = basis.steps
            pt = basis.offsets
            value = np.zeros(basis.flow[1].shape[0])
            if steps:
                G = grid[:steps]
                value += h * G.sum(axis=0) + (G @ pt[0].T).sum(axis=0)
            if path:
                last = path[-1]
                acc = pt[last].copy()
                duration = h * 2.0 ** (-last)
                for level in reversed(path[:-1]):
                    E = levels[level]
                    acc = pt[level] + duration * E + acc + E @ acc
                    duration += h * 2.0 ** (-level)
                value += duration * grid[steps] + acc @ grid[steps]
            self.Iz = value
            return value
        full = _integrate_piece(basis.flow, basis.steps, basis.offsets, basis.piece_steps_full,
                                self.ta, self.tb, self.za, self.zb, grid, steps, path)
        for field in _Piece.__slots__:
            if field not in ('aid', 'ta', 'tb', 'za', 'zb', 'h') and hasattr(full, field):
                setattr(self, field, getattr(full, field))
        del self._pending
        return getattr(self, name)


# Output extras in force for the current Result query (set by result.py around each query; options.py).
EXTRAS = {'refine_moments': True, 'refine_samples': True}


def recorded_audit(pieces):
    if hasattr(pieces, 'audit_scales'):
        return pieces.audit_scales, pieces.near_ideal
    return None


def recorded_span(rec):
    """Capture the named endpoint, sample and integral containers of a completed recorder."""
    return ((rec.t0, rec.t_end), (rec.z0, rec.z1), (rec.key0, rec.key1), rec.gv0,
            rec.pieces, rec.samples, rec.events, getattr(rec, 'lazy', False))


class RecordedCircuit:
    """Compiled output layout and configuration generation retained by an observation."""
    __slots__ = ('net', 'period', 'elements', 'configurations', 'rebuild', 'observations', 'event_ports')

    def __init__(self, net, period, elements, configurations, rebuild, observations, event_ports):
        self.net = net
        self.period = period
        self.elements = elements
        self.configurations = configurations
        self.rebuild = rebuild
        self.observations = observations
        self.event_ports = event_ports


class RecorderInputs:
    """Operations and policies used only while collecting an interval and its events."""
    __slots__ = ('circuit', 'lookup', 'first_integrals', 'offsets', 'event_name', 'audit_settings', 'options')

    def __init__(self, circuit, lookup, first_integrals, offsets, event_name, audit_settings, options):
        self.circuit = circuit
        self.lookup = lookup
        self.first_integrals = first_integrals
        self.offsets = offsets
        self.event_name = event_name
        self.audit_settings = audit_settings
        self.options = options


def recorder_inputs(value):
    """The recorder inputs of a Simulator recording adapter (RecorderInputs, or a client that provides them)."""
    return value if isinstance(value, RecorderInputs) else RecorderInputs.from_client(value)


class _MixScalar(object):
    """one entry of a _MixRow (every configuration's value)"""
    __slots__ = ('v',)

    def __init__(self, v):
        self.v = list(v)

    def __add__(self, x):
        return _MixScalar([v_ + x for v_ in self.v])

    __radd__ = __add__


class _MixRow(object):
    """an output row over the state of a sliding piece: the rows of its configurations (y = sum_b w_b r_b z);
    supports the row[ic] += c0 of the Result's expressions"""
    __slots__ = ('R',)

    def __init__(self, R):
        self.R = [np.array(r_, float) for r_ in R]

    def __getitem__(self, i):
        if isinstance(i, (int, np.integer)):
            return _MixScalar([r_[i] for r_ in self.R])
        return _MixRow([r_[i] for r_ in self.R])

    def __setitem__(self, i, v):
        if isinstance(v, _MixScalar):
            for r_, v_ in zip(self.R, v.v):
                r_[i] = v_
        else:
            for r_ in self.R:
                r_[i] = v


class _MixMatrix(object):
    """the output matrix of a sliding piece: c @ Y gives the rows of every configuration, Y[rows] selects rows of
    all"""
    __slots__ = ('Ys',)
    __array_ufunc__ = None          # numpy defers c @ Y to __rmatmul__

    def __init__(self, Ys):
        self.Ys = [np.asarray(Y_, float) for Y_ in Ys]

    def __rmatmul__(self, c):
        return _MixRow([c @ Y_ for Y_ in self.Ys])

    def __getitem__(self, i):
        return _MixMatrix([Y_[i] for Y_ in self.Ys])

    def copy(self, order='K'):
        return _MixMatrix([Y_.copy() for Y_ in self.Ys])

    @property
    def shape(self):
        return self.Ys[0].shape


class _SlidingAlg(object):
    """the configuration entry of a sliding piece in the Result (outputs of every configuration of the segment, bit i
    of the index: surface i on its second side)"""
    __slots__ = ('Y', 'aids', 'M')

    def __init__(self, Ys, aids, M):
        self.Y = _MixMatrix(Ys)
        self.aids = aids
        self.M = M


SLIDING_QUAD_INTERVALS = 32   # Gauss-Legendre sub-intervals of a sliding piece ...
SLIDING_QUAD_POINTS = 8       # ... and points per sub-interval (the states at the nodes from the segment's flow)
SLIDING_EXTREMUM_RTOL = 1e-13  # stationary points of a sliding piece's outputs located to this fraction of the piece


def _golden(f, lo, hi, tol):
    """the maximiser of a unimodal f on [lo, hi] (golden section to tol)"""
    g = 0.5 * (math.sqrt(5.0) - 1.0)
    a, b = lo, hi
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = f(c), f(d)
    while b - a > tol:
        if fc >= fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = f(d)
    t = 0.5 * (a + b)
    return t, f(t)


class _SlidingPiece(object):
    """a Filippov sliding segment [ta, tb] on k surfaces (pwlsim.sliding): states from the segment's flow (exact
    matrix exponential in the affine case, dense output of the numerical integration otherwise: numeric = True);
    outputs are the averages over the chattering configurations y = sum_b w_b y_b (w_b the shares of the 2^k
    configurations, (1 - lam, lam) for one surface), mean squares and products the averages of the squares /
    products, sum_b w_b y_b^2; integrals by composite Gauss-Legendre quadrature (SLIDING_QUAD_INTERVALS x
    SLIDING_QUAD_POINTS nodes); extrema at the ends and at the stationary points of the averaged output along the
    flow (bracketed on the nodes, located by golden section to SLIDING_EXTREMUM_RTOL of the piece)"""
    sliding = True

    def __init__(self, aid, mode, ta, tb, za, zb, flow):
        self.aid = aid
        self.mode = mode
        self.numeric = not mode.affine
        self.ta, self.tb = float(ta), float(tb)
        self.za, self.zb = np.asarray(za, float), np.asarray(zb, float)
        self.flow = flow
        tau = self.tb - self.ta
        x, w = np.polynomial.legendre.leggauss(SLIDING_QUAD_POINTS)
        edges = np.linspace(0.0, tau, SLIDING_QUAD_INTERVALS + 1)
        h = np.diff(edges)
        self.tq = (edges[:-1, None] + 0.5 * h[:, None] * (x[None, :] + 1.0)).ravel()
        self.wq = (0.5 * h[:, None] * w[None, :]).ravel()
        self.Zq = np.array([flow(t_) for t_ in self.tq]) if tau > 0 else np.zeros((0, len(za)))
        m = 1 << mode.k
        self.lq = np.array([mode.lam(z_) for z_ in self.Zq]).reshape(-1, mode.k)
        self.Wq = np.array([mode.weights(z_) for z_ in self.Zq]).reshape(-1, m)

    def _rows(self, r):
        if isinstance(r, _MixRow):
            return r.R
        if isinstance(r, _MixMatrix):
            return r.Ys
        return [r] * (1 << self.mode.k)

    def _mix(self, W, Z, R):
        """sum_b W[:, b] (Z @ R_b^T) (rows R_b: vectors or matrices)"""
        out = 0.0
        for b, r_ in enumerate(R):
            y = Z @ np.asarray(r_).T
            out = out + W[:, b].reshape((-1,) + (1,) * (y.ndim - 1)) * y
        return out

    def lin(self, r):
        y = self._mix(self.Wq, self.Zq, self._rows(r))
        return (self.wq.reshape((-1,) + (1,) * (np.ndim(y) - 1)) * y).sum(axis=0)

    def quad_rows(self, Ya, Yb=None):
        RA = self._rows(Ya)
        RB = RA if Yb is None else self._rows(Yb)
        out = 0.0
        for b, (ra, rb) in enumerate(zip(RA, RB)):
            p = (self.Zq @ np.atleast_2d(ra).T) * (self.Zq @ np.atleast_2d(rb).T)
            out = out + self.Wq[:, b][:, None] * p
        return (self.wq[:, None] * out).sum(axis=0)

    def quad(self, ra, rb=None):
        return float(self.quad_rows(ra, rb)[0])

    def output_values(self, r, durations, states):
        S = np.atleast_2d(states)
        W = np.array([self.mode.weights(z_) for z_ in S]).reshape(len(S), -1)
        return self._mix(W, S, self._rows(r))

    def state(self, tau):
        return np.asarray(self.flow(tau), float)

    def _nodes(self, t0, t1):
        """Gauss-Legendre nodes / weights on [t0, t1] (offsets in the segment), states and weights there"""
        x, w = np.polynomial.legendre.leggauss(SLIDING_QUAD_POINTS)
        m = max(1, int(math.ceil(SLIDING_QUAD_INTERVALS * (t1 - t0) / max(self.tb - self.ta, 1e-300))))
        edges = np.linspace(t0, t1, m + 1)
        h = np.diff(edges)
        tq = (edges[:-1, None] + 0.5 * h[:, None] * (x[None, :] + 1.0)).ravel()
        wq = (0.5 * h[:, None] * w[None, :]).ravel()
        Z = np.array([self.flow(t_) for t_ in tq]) if len(tq) else np.zeros((0, len(self.za)))
        return tq, wq, Z, np.array([self.mode.weights(z_) for z_ in Z]).reshape(len(Z), -1)

    def partial_integral(self, r, duration):
        """int_0^duration of the averaged output of row r"""
        if duration <= 0.0:
            return 0.0
        _, wq, Z, W = self._nodes(0.0, float(duration))
        return float(wq @ self._mix(W, Z, self._rows(r)))

    def fourier_terms(self, r, kw):
        """int_0^tau y e^{-j kw s} ds of the averaged output (rows of r) for every kw"""
        from scipy.special import spherical_jn
        # Integrate the Legendre interpolant of the output on each panel against
        # the exact exponential. On [-1,1] the integral of P_l exp(-iax) is 2 (-i)^l j_l(a).
        n = SLIDING_QUAD_POINTS
        x, w = np.polynomial.legendre.leggauss(n)
        y = self._mix(self.Wq, self.Zq, self._rows(r)).reshape(-1, n)
        order = np.arange(n)
        coeff = ((y * w) @ np.polynomial.legendre.legvander(x, n - 1)) * (order + .5)
        width = (self.tb - self.ta) / len(y)
        centres = (np.arange(len(y)) + .5) * width
        moments = spherical_jn(order, np.asarray(kw)[:, None] * (width / 2)) * (-1j)**order
        return width * np.sum((np.exp(-1j*np.outer(kw, centres)) @ coeff) * moments, axis=1)

    def share(self, which):
        """int w_which dt over the segment (the time share of configuration 'which')"""
        return float(self.wq @ self.Wq[:, which])

    def _extremes(self, f, rtol=SLIDING_EXTREMUM_RTOL, at_nodes=None):
        """(t_min, f_min, t_max, f_max) of a scalar function of the offset over [0, tau]: the ends, the quadrature
        nodes, and the stationary points bracketed by them (golden section); at_nodes: f at the quadrature nodes when
        the caller has them"""
        tau = self.tb - self.ta
        ts = np.concatenate([[0.0], self.tq, [tau]])
        if at_nodes is None:
            vs = np.array([f(t_) for t_ in ts])
        else:
            vs = np.concatenate([[f(0.0)], np.asarray(at_nodes, float), [f(tau)]])
        out = []
        for sgn in (-1.0, 1.0):
            g = sgn * vs
            i = int(np.argmax(g))
            t_best, v_best = float(ts[i]), float(vs[i])
            brackets = (g[1:-1] > g[:-2]) & (g[1:-1] >= g[2:])
            for i in np.flatnonzero(brackets) + 1:
                t_, v_ = _golden(lambda s: sgn * f(s), float(ts[i - 1]), float(ts[i + 1]), rtol * max(tau, 1e-300))
                if v_ > sgn * v_best:
                    t_best, v_best = t_, sgn * v_
            out.append((t_best, v_best))
        return out[0][0], out[0][1], out[1][0], out[1][1]

    def extrema(self, r):
        """(t_min, y_min, t_max, y_max) of the averaged output of row r (offsets in the segment)"""
        R = self._rows(r)

        def f(s):
            z = np.atleast_2d(self.flow(s))
            return float(self._mix(np.atleast_2d(self.mode.weights(z[0])), z, R)[0])
        return self._extremes(f)

    def lam_range(self):
        """(lam_min, lam_max) per surface over the whole segment, both ends included"""
        lo, hi = [], []
        for i in range(self.mode.k):
            tmin, vmin, tmax, vmax = self._extremes(lambda s: float(self.mode.lam(self.flow(s))[i]),
                                                    at_nodes=self.lq[:, i])
            lo.append(vmin)
            hi.append(vmax)
        return lo, hi


class RecordingSession:
    """Interval callbacks bound to the compiled circuit and its current recording policies."""
    __slots__ = ('begin', 'end', 'piece', 'event', 'sliding')

    def __init__(self, recorder, inputs):
        self.begin = partial(recorder.begin, inputs)
        self.end = partial(recorder.end, inputs)
        self.piece = partial(recorder.piece, inputs)
        self.event = partial(recorder.event, inputs)
        self.sliding = partial(recorder.sliding, inputs)


class _RecordedPeriod(list):
    """Ordered pieces with the diode audit tolerances of their integration."""
    def seal(self, scales, near_ideal):
        self.audit_scales = None if scales is None else tuple(scales)
        self.near_ideal = near_ideal


class _Rec(object):
    """recorder used by Simulator._run (pieces with exact Gramians, samples, event log)"""

    def __init__(self, ts, integrals=True):
        self.ts = np.asarray(ts, float)
        self.ip = 0
        self.integrals = integrals
        self.pieces = _RecordedPeriod()
        self.samples = []
        self.events = []
        self.irr = {}
        self.last_part = None        # (a, d, Zg, ksteps, path, integral to its start) of the last piece's last part
        self.lazy = False
        self.storage_rows = {}
        self.balanced = {}

    def begin(self, context, t0, t1, z, key, gv, key_prev):
        context = recorder_inputs(context)
        self.pieces.circuit = context.circuit
        self.t0, self.t1 = t0, t1
        self.z0 = z.copy()
        self.key0 = key
        self.gv0 = gv.copy()
        observations = context.circuit.observations
        # Reverse leakage in the blocking mode is not reverse recovery. A
        # periodic start can carry a rounding residual in the charge state.
        nsw = context.circuit.net.nsw
        for di, diode in enumerate(context.circuit.event_ports[2]):
            tau = diode.p.get('tau')
            if not key[nsw + di] or tau is None or tau <= 0:
                continue
            idx = observations.outputs.get(diode.name + '.q')
            if idx is not None and float(context.lookup(key).Y[idx] @ z) > 0.0:
                current = float(context.lookup(key).Ydi[di] @ z)
                if current < 0.0:
                    self.irr.setdefault(di, [t0, 0.0, 0.0])
        if key_prev is not None and tuple(key_prev) != tuple(key):
            a_old = context.lookup(tuple(key_prev))
            self.event(context, t0, 'gate', a_old, tuple(key_prev), key, z, None, gv, [])

    def end(self, context, t, z, key, gv):
        context = recorder_inputs(context)
        self.pieces.seal(*context.audit_settings())
        self.t_end = t
        self.z1 = z.copy()
        self.key1 = key
        self.gv1 = gv.copy()

    def piece(self, context, a, d, t_a, t_b, z_a, z_b, Zg, ksteps, path, precise_start=None, precise_end=None,
              base=None, continued=False):
        """one interval [t_a, t_b] stepped on d (Zg: its grid states); base: the configuration's base propagator (d
        itself, or the parent of a coarser grid d); continued: the same flow continues the previous interval on a
        coarser grid -- one piece, its moments and state queries those of the base propagator from its start (C++
        Recorder::on_piece)"""
        context = recorder_inputs(context)
        base = d if base is None else base
        aid, _, _, current_rows = a.recording_rows()
        h, levels, level_count, cutoff = d.recording_steps()
        precise = getattr(d, 'physical', None)
        last = self.pieces[-1] if self.pieces else None
        extend = (continued and precise is None and isinstance(last, _FactoredPiece)
                  and getattr(last, '_precise_flow', None) is None and last.aid == aid and last.tb == t_a)
        if extend:
            p = last
            p.extend(t_b, z_b)
        else:
            if context.options.canonical_peaks:
                # Freeze the reconstruction inputs of this configuration: state queries rebuild their basis with
                # the base chunk width, whatever the cache did to the live tables (R option).
                inputs = vars(self.pieces).setdefault('peak_inputs', {})
                if aid not in inputs:
                    base_h, base_levels, base_count, _ = base.recording_steps()
                    inputs[aid] = (a.M.copy(), base_h, base_count, context.options.chunk, a.manifold())
                    if getattr(base, 'physical', None) is not None:
                        inputs[aid] += (base_levels,)   # tables from the exact stamps, not from a.M
                    if context.options.canonical_peaks == 'per-query':
                        vars(self.pieces)['peak_basis'] = 'per-query'   # a fresh basis per query
            if aid not in self.storage_rows:
                layout = context.circuit.observations
                rows = {}
                if a.cons_x is None:
                    for index, element in enumerate(layout.state_elements):
                        if element.kind == 'C':
                            output = '.i'
                        elif element.kind == 'L' and element.name not in layout.coupled_inductors:
                            output = '.v'
                        else:
                            continue
                        rows[index] = (a.Y[layout.outputs[element.name + output]].copy(),
                                       float(layout.energy_weights[index]))
                self.storage_rows[aid] = rows
            if aid not in self.balanced:
                self.balanced[aid] = balanced_flow(a.M)
            p = _FactoredPiece(aid, a.M, t_a, t_b, z_a, z_b, base.h, self.storage_rows[aid], self.balanced[aid])
            if precise is not None:
                # moments, samples and audit of the piece from the generator of the exact stamps, from the pair start
                # of the precise flow or the binary64 start of binary64 stepping (whose later states, the end included,
                # are then read on the pair trajectory from it where an output cancels: a current through a small
                # resistance read from a rounded state would carry eps |v| / r)
                p.bind_precise(precise)
                p._precise_extended = getattr(d, 'precise', None) is not None
                p._precise_start = pair_state(precise_start if precise_start is not None else z_a)
                if precise_end is not None:
                    p._precise_end = precise_end.copy()
                # the local duration h ksteps + sum h 2^-l correctly rounded (C++ Recorder::on_piece, the same terms)
                p._local_duration = math.fsum([*exact_product(h, ksteps), *(math.ldexp(h, -l) for l in path)])
            self.pieces.append(p)
        # reverse-recovery charge: the piece's integral replaces the one of its earlier parts
        for j in list(self.irr.keys()):
            row = (PairArray(precise.rows[1][0][context.circuit.net.d_irow[j]], precise.rows[1][1][context.circuit.net.d_irow[j]])
                   if precise is not None else current_rows[j])
            share = p.lin(row)
            self.irr[j][1] += share - (self.irr[j][2] if extend else 0.0)
            self.irr[j][2] = share
        # the integral of the state from the piece's start to this part's start (the samples' integrals are the
        # piece's); this part is the start of a continuation
        offset = self._part_integral(context) if (extend and self.integrals) else 0.0
        self.last_part = (a, d, Zg, ksteps, tuple(path), offset) if self.integrals else None
        # ---- samples in [t_a, t_b)
        ts = self.ts
        i0 = self.ip
        # A positive local interval can be shorter than an ulp of the clock.
        # Its opening sample still belongs to this interval.
        same_tick = t_a == t_b and precise is not None and p._duration() > 0
        i1 = int(np.searchsorted(ts, t_b, side='right' if same_tick else 'left'))
        if i1 > i0:
            tt = ts[i0:i1]
            dl = tt - t_a
            k = np.minimum(np.floor(dl / h).astype(int), ksteps)
            k = np.maximum(k, 0)
            fr = (dl - k * h) / h
            fr = np.clip(fr, 0.0, 1.0 - 1e-16)
            Zs = Zg[k].copy()
            if self.integrals:
                ps = context.first_integrals(a, d)
                cs = np.cumsum(Zg, axis=0)
                Ic = np.zeros_like(Zs)
                m = k > 0
                if m.any():
                    Ic[m] = cs[k[m] - 1] @ ps[0].T
            for l in range(1, level_count + 1):
                fr = fr * 2.0
                msk = fr >= 1.0
                if msk.any():
                    fr[msk] -= 1.0
                    if self.integrals:
                        Ic[msk] += Zs[msk] @ ps[l].T
                    Zs[msk] += Zs[msk] @ levels[l].T
                if not fr.any():
                    break
            if self.integrals:
                Ic += offset
            self.samples.append((aid, tt, Zs, Ic if self.integrals else None, len(self.pieces) - 1))
            self.ip = i1

    def _part_integral(self, context):
        """the integral of the state from the last piece's start to the end of its last part: the first integral of
        that part's step applied to the running sum of its whole steps' start states, then its dyadic path (C++
        Recorder::PartStart::integral)"""
        a, d, Zg, ksteps, path, offset = self.last_part
        ps = context.first_integrals(a, d)
        levels = d.recording_steps()[1]
        end = np.cumsum(Zg[:ksteps], axis=0)[-1] @ ps[0].T if ksteps > 0 else np.zeros(Zg.shape[1])
        z = Zg[ksteps]
        for l in path:
            end = end + z @ ps[l].T
            z = z + z @ levels[l].T
        return offset + end

    def sliding(self, context, mode, configs, t_a, t_b, z_a, z_b, flow, surfaces=()):
        """a Filippov sliding segment on the configurations configs (2^k, bit i of the index: surface i on its second
        side): a _SlidingPiece, its Result entry (outputs of every configuration), the samples inside it, and an event
        entry 'sliding' with the surfaces (their trigger pairs) and the range of every lam over the whole segment"""
        context = recorder_inputs(context)
        # the segment starts at the first crossing of the alternation: the pieces and samples recorded after it and the
        # firings of its surfaces (the chattering reversals within the event resolution) are replaced by the segment;
        # what else happened meanwhile (another comparator's crossing, a scheduled instant) stays in the event list
        while self.pieces and self.pieces[-1].ta >= t_a:
            self.pieces.pop()
        np_ = len(self.pieces)
        while self.samples and self.samples[-1][4] >= np_:
            self.samples.pop()
        names = {name for pair in surfaces for name in pair}
        kept = [dict(e, piece=min(e['piece'], np_)) for e in self.events if e['t'] >= t_a and not (
            e['kind'] == 'sliding' or (e['kind'] == 'state' and e['triggered'] and e['triggered'][0][1] in names))]
        self.events = [e for e in self.events if e['t'] < t_a] + [e for e in kept if e['t'] == t_a]
        self.ip = int(np.searchsorted(self.ts, t_a, side='left'))
        algs = vars(self.pieces).setdefault('sliding_algs', {})
        aids = tuple(a_.recording_rows()[0] for a_ in configs)
        aid = ('sliding',) + aids
        if aid not in algs:
            algs[aid] = _SlidingAlg([a_.Y for a_ in configs], aids, mode.MS if mode.affine else None)
        p = _SlidingPiece(aid, mode, t_a, t_b, z_a, z_b, flow)
        self.pieces.append(p)
        lo, hi = p.lam_range()
        self.events.append(dict(t=t_a, kind='sliding', piece=len(self.pieces) - 1, changes=[], triggered=[],
                                t_end=t_b, surfaces=[tuple(s_) for s_ in surfaces], lam_min=lo, lam_max=hi,
                                numeric=bool(p.numeric)))
        self.events += [e for e in kept if e['t'] > t_a]
        ts = self.ts
        i0 = self.ip
        i1 = int(np.searchsorted(ts, t_b, side='left'))
        if i1 > i0:
            tt = ts[i0:i1]
            Zs = np.array([flow(t_ - t_a) for t_ in tt])
            self.samples.append((aid, tt, Zs, None, len(self.pieces) - 1))
            self.ip = i1

    def event(self, context, t, kind, a_old, key_old, key_new, z, gv_old, gv_new, evlist):
        context = recorder_inputs(context)
        switches, capacitors, diodes, gate_names, nsw, nd, vrows, irows = context.circuit.event_ports
        a_new = context.lookup(key_new)
        _, flow_matrix, before_rows, _ = a_old.recording_rows()
        _, _, after_rows, _ = a_new.recording_rows()
        ent = dict(t=t, kind=kind, piece=len(self.pieces))
        ch = []
        for j, e in enumerate(switches):
            if key_old[j] != key_new[j]:
                ch.append((e.name, int(key_old[j]), int(key_new[j])))
        for c, e in enumerate(capacitors):
            jj = nsw + nd + c
            if key_old[jj] != key_new[jj]:
                ch.append((e.name, int(key_old[jj]), int(key_new[jj])))
        net = context.circuit.net
        for j, sb in enumerate(getattr(net, 'seg', ())):
            jj = net.moff + j
            if key_old[jj] != key_new[jj]:
                ch.append((sb.name, int(key_old[jj]), int(key_new[jj])))
        if gv_old is not None:
            for gi, g in enumerate(gate_names):
                if gv_old[gi] != gv_new[gi]:
                    ch.append(('gate:' + g, int(gv_old[gi]), int(gv_new[gi])))
        ent['changes'] = ch
        ent['triggered'] = [(EVENT_NAMES[k_], context.event_name(k_, e_)) for (k_, e_) in evlist]
        yo = before_rows[vrows] @ z if len(switches) else np.zeros(0)
        io = before_rows[irows] @ z if len(switches) else np.zeros(0)
        ent['v_before'], ent['i_before'] = yo, io
        ent['v_after'] = after_rows[vrows] @ z if len(switches) else np.zeros(0)
        ent['i_after'] = after_rows[irows] @ z if len(switches) else np.zeros(0)
        fo = flow_matrix @ z
        ent['didt_before'] = before_rows[irows] @ fo if len(switches) else np.zeros(0)
        ent['dvdt_before'] = before_rows[vrows] @ fo if len(switches) else np.zeros(0)
        for di, diode in enumerate(diodes):
            tau = diode.p.get('tau')
            idx = context.circuit.observations.outputs.get(diode.name + '.q')
            if key_new[nsw + di] and tau is not None and tau > 0 and idx is not None:
                if float(a_new.Y[idx] @ z) > 0 and float(a_new.Ydi[di] @ z) < 0:
                    self.irr.setdefault(di, [t, 0.0, 0.0])
        qrr = {}
        for (k_, e_) in evlist:
            if k_ == EV_IRR:
                self.irr.setdefault(e_, [t, 0.0, 0.0])
            elif k_ == EV_QOFF:
                if e_ in self.irr:
                    t0_, acc, _ = self.irr.pop(e_)
                    qrr[diodes[e_].name] = dict(Qrr=-acc, t_rr=t - t0_)
                else:
                    qrr[diodes[e_].name] = dict(Qrr=0.0, t_rr=0.0)
        if qrr:
            ent['qrr'] = qrr
        self.events.append(ent)


Recorder = _Rec
