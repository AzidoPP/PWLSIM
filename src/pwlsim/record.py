from functools import cached_property, partial
from decimal import Decimal, localcontext
import math
import numpy as np
from .constants import EV_IRR, EV_QOFF, EVENT_NAMES, EVENT_RELATIVE_TOLERANCE, MACHINE_EPSILON, PAIR_UNIT
from .options import EXTRA_PROFILES
from .precise import (PairRows, PreciseFlow, _product_error, _running_sums, exact_product, pair_gramian, pair_matmul,
                      pair_mean, pair_mul, pair_row_dots, pair_state, pair_times, pair_transform)
from .kernels import balanced_flow, dyadic_bits, expm_e, increment_flow, increment_moments, refined_increment_mean
from .sliding import mix_weights

DECIMALS = np.vectorize(Decimal.from_float, otypes=[object])


def brentq(*args, **kwargs):
    """scipy.optimize.brentq, imported on first use (scipy.optimize costs ~0.25 s of import time)"""
    from scipy.optimize import brentq as _brentq
    return _brentq(*args, **kwargs)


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


# the bisection steps of a cancelling output's extremum whose midpoints are read together: the midpoints of every
# outcome of this many steps (a binary tree of 2^k - 1 of them), of which the steps then take their own path
BISECTION_READ_AHEAD = 5


def _bisect_extremum(observe, lo, hi, slope):
    """The bisection of the derivative's sign change in [lo, hi] to adjacent offsets (the midpoint lo + (hi - lo) / 2,
    stopped where it meets an end or the derivative is zero): (offset, value) at its last midpoint.  The midpoints of
    BISECTION_READ_AHEAD steps for every outcome are read in one call (each value is the one a single read gives), and
    the steps follow their own outcomes through them."""
    while True:
        mids, bounds = [], [(lo, hi)]
        for _ in range(BISECTION_READ_AHEAD):
            nxt = []
            for a, b in bounds:
                m = a + (b - a) * 0.5
                mids.append(m)
                nxt += [(m, b), (a, m)]          # the derivative keeps its sign at m / changes it
            bounds = nxt
        values, rates = observe(mids)
        node = 0
        for _ in range(BISECTION_READ_AHEAD):
            mid, candidate, rate = mids[node], float(values[node]), float(rates[node])
            if mid == lo or mid == hi or rate == 0:
                return mid, candidate
            if (rate > 0) == (slope > 0):
                lo, node = mid, 2 * node + 1
            else:
                hi, node = mid, 2 * node + 2


def _fourier_solve(Ms, rhs, r):
    """X_k = Ms_k^-1 rhs_k and the adjoint W_k = Ms_k^-T r (one stacked batched solve); a
    singular Ms_k (undamped mode at k w) gives non-finite rows instead of an exception"""
    nk, N = rhs.shape
    A = np.concatenate([Ms, np.transpose(Ms, (0, 2, 1))])
    B = np.concatenate([rhs, np.broadcast_to(r.astype(complex), (nk, N))])
    try:
        XW = np.linalg.solve(A, B[:, :, None])[:, :, 0]
    except np.linalg.LinAlgError:
        XW = np.full((2 * nk, N), np.nan, complex)
        for i in range(2 * nk):
            try:
                XW[i] = np.linalg.solve(A[i], B[i])
            except np.linalg.LinAlgError:
                pass
    return XW[:nk], XW[nk:]


def _fourier_eform(M, za, kw, tau):
    """int_0^tau e^{(M - j kw) s} ds z_a for every kw, by the complex E-form of the augmented
    matrix [[M - j kw, z_a / s], [0, 0]] (s = power of 2 near max |z_a|, so the column does not
    enlarge the scaling), batched over kw"""
    N = M.shape[0]
    sz = float(np.abs(za).max())
    sz = 2.0 ** round(math.log2(sz)) if sz > 0 else 1.0
    B = np.zeros((len(kw), N + 1, N + 1), complex)
    B[:, :N, :N] = M[None, :, :]
    B[:, np.arange(N), np.arange(N)] -= 1j * np.asarray(kw)[:, None]
    B[:, :N, N] = za / sz
    return expm_e(B, tau)[:, :N, N] * sz


class Expression:
    """An output expression y = c . Y z + c0 with the output extras of its query (options.EXTRA_SWITCHES), and its rows on the
    state z in the configurations the query meets, each formed once."""
    __slots__ = ('coefficients', 'constant', 'column', 'extras', '_rows', '_slopes', '_pairs', '_pair_slopes')

    def __init__(self, coefficients, constant, column, extras):
        self.coefficients, self.constant, self.column, self.extras = coefficients, constant, column, extras
        self._rows, self._slopes, self._pairs, self._pair_slopes = {}, {}, {}, {}

    def row(self, alg):
        """y = row . z in a configuration, from its binary64 output rows"""
        row = self._rows.get(alg)
        if row is None:
            row = self._rows[alg] = self.coefficients @ alg.Y
            row[self.column] += self.constant
        return row

    def slopes(self, alg):
        """the rows of y' and of y'' in a configuration"""
        rows = self._slopes.get(alg)
        if rows is None:
            slope = self.row(alg) @ alg.M
            rows = self._slopes[alg] = slope, slope @ alg.M
        return rows

    def pair_row(self, flow):
        """the row (2, N) on the generator from the exact stamps (a precise.PreciseFlow)"""
        row = self._pairs.get(flow)
        if row is None:
            row = self._pairs[flow] = flow.output_row(self.coefficients, self.constant, self.column)
        return row

    def pair_slopes(self, flow):
        """the rows (2, N) of y' and of y'' on that generator"""
        rows = self._pair_slopes.get(flow)
        if rows is None:
            n, M = flow.state_count, flow.rows[0]
            generator = M[0][:n], M[1][:n]
            slope = np.array(pair_matmul(self.pair_row(flow)[:, None, :n], generator))
            rows = self._pair_slopes[flow] = slope[:, 0], np.array(pair_matmul(slope[:, :, :n], generator))[:, 0]
        return rows


class PieceConfiguration:
    """What the pieces of one configuration of a record share: its index in the record, the cache's entry alg, the diodes
    that conduct in it, the row that reads each diode (its current where it conducts, else its voltage less the forward
    voltage), its balanced generator and the rows of the lumped storage currents and voltages (C dv/dt = i,
    L di/dt = v) with their C and L."""

    def __init__(self, aid, alg, layout):
        self.aid, self.alg = aid, alg
        self.conducting = np.asarray(alg.key[layout.switch_count:layout.switch_count + layout.diode_count], dtype=bool)
        self.reading = np.where(self.conducting[:, None], alg.Ydi, alg.Ydv)
        self.balanced = balanced_flow(alg.M)
        self.storage_rows = {}
        if alg.cons_x is None:
            for index, element in enumerate(layout.state_elements):
                if element.kind == 'C' or element.kind == 'L' and element.name not in layout.coupled_inductors:
                    rate = alg.Y[layout.outputs[element.name + ('.i' if element.kind == 'C' else '.v')]]
                    self.storage_rows[index] = rate.copy(), float(layout.energy_weights[index])

    @cached_property
    def eigenvalues(self):
        return np.linalg.eigvals(self.alg.A)


class RecordedPiece:
    """One recorded interval [ta, tb] with its end states za, zb, and what it answers.  y, ya, yb are Expressions, offsets are
    times from the start of the piece, extras the output extras in force:

    duration                         the length of the interval (that of a pulse shorter than an ulp of ta is not tb - ta)
    integrals(extras)                int y dt of every output
    products(rv, ri, extras)         int y^2 dt of every output, int y_v y_i dt of the pairs of outputs rv, ri
    linear(y), product(ya, yb)       int y dt, int ya yb dt (yb None: int ya^2 dt)
    partial(y, offsets)              int y dt from the start to each offset
    values(y, offsets, states)       y at recorded states of the interval
    value(y, at_end)                 y at one end
    state(offset, tables, memo)      the state; tables(piece): the propagator tables of its configuration (Result)
    extrema(y, search)               (offsets, values) that hold the least and the largest value of y (search: PeakSearch)
    sampled_extremum(y, sign, lo, hi, search)     (offset, value) where sign y' falls through zero in [lo, hi], or None
    magnitude(y), transform(y, fourier)           the scale of y in the interval, its Fourier integrals (FourierIntegrals)
    parts(rv, ri, extras)            per configuration it spends time in: (configuration, time, int y_i, int y_i^2, int y_v y_i)
    conduction(diodes)               per configuration: (configuration, int i dt of these diodes)
    diode_readings(offsets, states)  per configuration: (configuration, current of the conducting diodes, voltage less forward
                                     voltage of the others, a row per state)

    An OrdinaryPiece is one configuration in binary64, a PrecisePiece one whose tables come from the exact stamps, a
    SlidingPiece a segment on which 2^k configurations alternate."""
    __slots__ = ('ta', 'tb', 'za', 'zb')
    sliding = False

    @property
    def duration(self):
        return self.tb - self.ta


def _cancels(states, row, values):
    """where |terms| > 32 |value| in values = states @ row: the rounding of the state reaches the value by more than 32 eps"""
    return np.abs(states) @ np.abs(row) > 32 * np.abs(values)


class OrdinaryPiece(RecordedPiece):
    """One configuration (h: the base step of its propagator): its moments in coordinates centered at the initial state
    give the exact integrals of any output expression."""
    __slots__ = ('configuration', 'h', '_flow', '_flow_norm', '_moments', '_first', '_refined_mean')

    def __init__(self, configuration, ta, tb, za, zb, h):
        self.configuration, self.ta, self.h = configuration, ta, h
        self.za = za.copy()
        self._flow = self._flow_norm = None     # built at the first moment query
        self.extend(tb, zb)

    @property
    def aid(self):
        return self.configuration.aid

    @property
    def configurations(self):
        return self.configuration,

    def extend(self, tb, zb):
        """the piece ends at tb in the state zb: its moments are those of that interval (the increment flow depends on the
        start only)"""
        self.tb, self.zb = tb, zb.copy()
        self._moments = self._first = self._refined_mean = None      # _first: the first moments alone

    # ---------------------------------------------------------------- moments
    def _observe(self, rows):
        active, scale = self.configuration.balanced[:2]
        initial = np.expand_dims(rows @ self.za, axis=-1)
        return np.concatenate((rows[..., active] * scale, initial, np.zeros_like(initial)), axis=-1)

    def _increment(self):
        if self._flow is None:
            _, _, self._flow = increment_flow(self.configuration.alg.M, self.za, self.configuration.balanced)
            self._flow_norm = np.linalg.norm(self._flow, ord=1)
        return self._flow

    def _basis(self):
        if self._moments is None:
            self._moments = increment_moments(self._increment(), self.duration)
        return self._moments

    def _mean_moments(self):
        """the first moments (linear integrals need no second-moment factor; the same mean as _basis)"""
        if self._moments is not None:
            return self._moments[0]
        if self._first is None:
            self._first = increment_moments(self._increment(), self.duration, square_root=False)[0]
        return self._first

    def _output_basis(self, output, refined):
        """Use an output and its independent derivative directions as state coordinates."""
        if not np.any(output[:-2]):
            return self._increment(), output, ()
        if refined and self.configuration.storage_rows:
            with localcontext() as precision:
                precision.prec = 38
                flow, transforms = observable_coordinates(self._decimal_flow(), DECIMALS(output))
        else:
            flow, transforms = observable_coordinates(self._increment().copy(), output)
        first = int(np.argmax(np.abs(output[:-2])))
        aligned = np.zeros_like(output)
        aligned[first], aligned[-2:] = output[first], output[-2:]
        return flow, aligned, transforms

    def _decimal_flow(self):
        # Retain physical C dv/dt = i and L di/dt = v quotients until
        # correlated coordinates have been subtracted.
        flow = DECIMALS(self._increment())
        active, scale = self.configuration.balanced[:2]
        scale, initial, count = DECIMALS(scale), DECIMALS(self.za), len(active)
        for index, lump in enumerate(active):
            numerator, mass = self.configuration.storage_rows.get(lump, (self.configuration.alg.M[lump], 1.0))
            row = DECIMALS(numerator)
            denominator = Decimal.from_float(mass) * scale[index]
            flow[index, :count] = row[active] * scale / denominator
            flow[index, count] = (row @ initial) / denominator
            flow[index, count + 1] = Decimal(0)
        return flow

    def _linear(self, rows, extras):
        """int (rows z) dt of a matrix of rows"""
        mean, duration = self._mean_moments(), self.duration
        output = self._observe(rows)
        averages = output @ mean
        scale = np.abs(output) @ np.abs(mean)
        sensitive = (scale > 32 * np.abs(averages)) & (
            max(1.0, self._flow_norm * duration) * MACHINE_EPSILON * scale > 1e-10 * np.abs(averages))
        if sensitive.any() and extras['refine_moments']:
            active, scale = self.configuration.balanced[:2]
            with localcontext() as precision:
                precision.prec = 38
                if self._refined_mean is None:
                    self._refined_mean = refined_increment_mean(self._decimal_flow(), duration)
                rows = DECIMALS(rows[sensitive])
                averages[sensitive] = np.asarray(rows @ DECIMALS(self.za) + (rows[:, active] * DECIMALS(scale))
                                                 @ self._refined_mean[:-2], dtype=float)
        return duration * averages

    def _products(self, batches, extras):
        """int (Ya z)_i (Yb z)_i dt for all rows i of every batch (Ya, Yb) (Yb None: Ya): one factorization per distinct
        sensitive output"""
        pending = {}
        values = [self._project_rows(ya, yb, pending, extras) for ya, yb in batches]
        duration = self.duration
        for (refined, _), jobs in pending.items():
            flow, output, transforms = self._output_basis(jobs[0][0], refined)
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
        return [duration * value for value in values]

    def _project_rows(self, Ya, Yb, pending, extras):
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
        if self.duration > 0:
            for constant, selected, moving in ((a, const_a, Ya if Yb is None else Yb), (b, const_b & ~const_a, Ya)):
                if selected.any():
                    result[selected] = constant[selected, -2] * self._linear(moving[selected], extras) / self.duration
        # Re-express branch directions if projection substantially amplifies
        # rounding of the shared factor. The threshold is in bits of precision.
        left_scale = np.max(np.abs(a) @ np.abs(factor), axis=1)
        left_signal = np.max(np.abs(left), axis=1)
        right_scale = left_scale if Yb is None else np.max(np.abs(b) @ np.abs(factor), axis=1)
        right_signal = left_signal if Yb is None else np.max(np.abs(right), axis=1)
        refine = extras['refine_moments'] & ~exact
        for i in np.flatnonzero(((left_scale > 32 * left_signal) | (right_scale > 32 * right_signal)) & refine):
            first, second = a[i], b[i]
            if Yb is not None and left_scale[i] * right_signal[i] < right_scale[i] * left_signal[i]:
                first, second = second, first
            refined = (left_scale[i] * math.sqrt(MACHINE_EPSILON) > left_signal[i]
                       or right_scale[i] * math.sqrt(MACHINE_EPSILON) > right_signal[i])
            pending.setdefault((refined, first.tobytes()), []).append(
                (first, None if Yb is None else second, result, i))
        return result

    # ---------------------------------------------------------------- integrals
    def integrals(self, extras):
        return self._linear(self.configuration.alg.Y, extras)

    def products(self, rv, ri, extras):
        Y = self.configuration.alg.Y
        return self._products(((Y, None), (Y[rv], Y[ri])), extras)

    def linear(self, y):
        return self._linear(y.row(self.configuration.alg)[None], y.extras)[0]

    def product(self, ya, yb=None):
        a, b = (None if y is None else y.row(self.configuration.alg)[None] for y in (ya, yb))
        return self._products(((a, b),), ya.extras)[0][0]

    def partial(self, y, offsets):
        output, flow = self._observe(y.row(self.configuration.alg)), self._increment()
        return np.array([dt * (output @ increment_moments(flow, dt, square_root=False)[0]) for dt in offsets])

    def parts(self, rv, ri, extras):
        Y = self.configuration.alg.Y
        squares, energies = self._products(((Y[[ri]], None), (Y[[rv]], Y[[ri]])), extras)
        return (self.configuration, self.duration, self._linear(Y[[ri]], extras)[0], squares[0], energies[0]),

    def conduction(self, diodes=slice(None)):
        return (self.configuration, self._linear(self.configuration.alg.Ydi[diodes], EXTRA_PROFILES['full'])),

    # ---------------------------------------------------------------- values
    def values(self, y, offsets, states):
        row = y.row(self.configuration.alg)
        values = states @ row
        if y.extras['refine_samples']:
            # increment coordinates where direct subtraction loses digits
            indices = np.flatnonzero(_cancels(states, row, values))
            if len(indices):
                refined = np.any(np.abs(states[indices]) @ np.abs(row) * math.sqrt(MACHINE_EPSILON) > np.abs(values[indices]))
                flow, coefficient, _ = self._output_basis(self._observe(row), refined)
                for i in range(0, len(indices), 64):
                    batch = indices[i:i + 64]
                    generators = flow[None] * np.asarray(offsets)[batch, None, None]
                    increments = expm_e(generators, 1.0)[:, :, -2:].sum(axis=2)
                    values[batch] = coefficient[-2] + increments @ coefficient
        return values

    def value(self, y, at_end):
        return float(self.values(y, [self.duration if at_end else 0.0], (self.zb if at_end else self.za)[None])[0])

    def diode_readings(self, offsets, states):
        return (self.configuration, states @ self.configuration.reading.T),

    def state(self, tau, tables, memo=None):
        """The state by steps z <- z + P[k-1] z (chunks of the base step) and z <- z + E[l] z (binary sub-steps).  memo: a
        dict owned by the caller (one per query): two times share the state after the common prefix of their steps, kept
        in a trie; the array returned is shared, read-only."""
        d, width = tables(self)
        steps = int(tau / d.h)
        rest = tau - steps * d.h
        if rest < 0:
            steps -= 1
            rest += d.h
        P = d.powers(min(max(steps, 1), width))
        z, after = ({} if memo is None else memo).setdefault((self, d), (self.za, {}))
        chunks, last = divmod(max(steps, 0), width)
        for k in [width] * chunks + [last] * (last > 0) + [-l for l in (dyadic_bits(rest / d.h, d.L) if rest > 0 else ())]:
            if k not in after:
                after[k] = z + (P[k - 1] if k > 0 else d.E[-k]) @ z, {}
            z, after = after[k]
        return z

    # ---------------------------------------------------------------- extrema
    def _slopes(self, y):
        """the rows of y' and of y'' on the binary64 state"""
        return y.slopes(self.configuration.alg)

    def _slope_reader(self, y):
        """y' at offsets, in increment coordinates where it is a coordinate itself (_output_basis, formed in more digits:
        that coordinate is a difference of terms |M| times those of y)"""
        flow, output, _ = self._output_basis(self._observe(y.row(self.configuration.alg)), True)
        rate = output @ flow

        def read(offsets):
            increments = expm_e(flow[None] * np.asarray(offsets)[:, None, None], 1.0)[:, :, -2:].sum(axis=2)
            return increments @ rate + rate[-2:].sum()
        return read

    def _rough(self, y, slope, mesh, grid, rates):
        """the cells of the mesh in which the rounding of y' = slope . z matters: it reaches the sign of y' at an end or y'
        has a root there, and it moves the stationary value by more of y than binary64 is taken to hold (the criterion of a
        configuration's arithmetic).  An error d of a slope that goes from r0 to r1 in a cell of width h moves it by
        h d^2 / (|r0| + |r1|), at most h d"""
        noise, size, rising = MACHINE_EPSILON * (np.abs(grid) @ np.abs(slope)), np.abs(rates), rates > 0
        hidden = 32 * noise > size
        i = np.flatnonzero(hidden[:-1] | hidden[1:] | (rising[:-1] != rising[1:]))
        if not len(i):
            return i
        largest = np.maximum(noise[i], noise[i + 1])
        moved = (mesh[i + 1] - mesh[i]) * largest * (largest / (size[i] + size[i + 1] + largest + np.finfo(float).tiny))
        row = self._propagation(y)[1]
        return i[moved > EVENT_RELATIVE_TOLERANCE * np.maximum(np.abs(grid[i] @ row), np.abs(grid[i + 1] @ row))]

    def extrema(self, y, search):
        """both ends and the stationary points: the roots of y' between the points of a mesh that resolves the time scales
        of the flow"""
        slope, curvature = self._slopes(y)
        duration = self.duration
        if duration <= 0.0 or not np.any(curvature):
            times, states = np.array([0.0, duration]), np.stack([self.za, self.zb])
            return times, self.values(y, times, states)
        mesh, grid = search.grid(self)
        rates, read = grid @ slope, None
        rough = np.zeros(len(mesh) - 1, dtype=bool)
        cells = self._rough(y, slope, mesh, grid, rates) if y.extras['refine_samples'] else ()
        if len(cells):
            rough[cells] = True
            nodes = np.union1d(cells, cells + 1)
            read = self._slope_reader(y)
            rates[nodes] = read(mesh[nodes])
        # A turning point of the derivative can separate two
        # stationary points even when the end slopes agree.
        second = grid @ curvature
        minimum = (second[:-1] < 0.) & (second[1:] > 0.) & (rates[:-1] >= 0.) & (rates[1:] >= 0.)
        maximum = (second[:-1] > 0.) & (second[1:] < 0.) & (rates[:-1] <= 0.) & (rates[1:] <= 0.)
        split = []
        for i in np.flatnonzero(minimum | maximum):
            lo, hi = mesh[i:i + 2]
            offset, z = self._turning_point(grid[i], hi - lo, curvature, second[i] < 0.0, search)
            if lo < lo + offset < hi:
                split.append((i + 1, lo + offset, read([lo + offset])[0] if rough[i] else slope @ z, rough[i]))
        if split:
            indices, new_times, new_rates, new_rough = zip(*split)
            mesh = np.insert(mesh, indices, new_times)
            rates = np.insert(rates, indices, new_rates)
            rough = np.insert(rough, indices, new_rough)
        roots = list(mesh[1:-1][rates[1:-1] == 0.0])
        for i in np.flatnonzero(((rates[:-1] < 0.0) & (rates[1:] > 0.0)) | ((rates[:-1] > 0.0) & (rates[1:] < 0.0))):
            ends = {mesh[i]: rates[i], mesh[i + 1]: rates[i + 1]}
            rate = (lambda t: read([t])[0]) if rough[i] else (lambda t: slope @ search.state(self, t))
            search.roots += 1
            roots.append(brentq(lambda t: ends[t] if t in ends else rate(t), mesh[i], mesh[i + 1],
                                xtol=max(np.spacing(duration), np.finfo(float).tiny)))
        times = np.array([0.0, *sorted(roots), duration])
        return times, self.values(y, times, np.stack([self.za, *(search.state(self, t) for t in times[1:-1]), self.zb]))

    def _turning_point(self, z, cap, curvature, negative, search):
        """The turning point of an output's derivative in a cell [0, cap) (offsets from the cell's left mesh state z; C++
        OrdinaryPiece::extrema): steps of the propagator tables (h 2^-l, l = 0 .. L: the base
        step repeated, then each finer level once) are taken while the curvature row keeps the sign it has at z
        (negative: below zero) and the step stays inside the cell -- the last grid point of level L before its sign
        change, one table product per step.  (offset, state there)."""
        d, _ = search.tables(self)
        offset = 0.0
        for level in range(d.L + 1):
            step = math.ldexp(d.h, -level)
            while offset + step < cap:
                moved = z + d.E[level] @ z
                search.states += 1
                c = float(curvature @ moved)
                if not (c < 0.0 if negative else c > 0.0):
                    break
                z, offset = moved, offset + step
                if level:
                    break                    # a finer level is taken at most once
        return offset, z

    def sampled_extremum(self, y, sign, lo, hi, search):
        slope, _ = self._slopes(y)
        rising, falling = (sign * (slope @ search.state(self, t)) for t in (lo, hi))
        if not (rising > 0 and falling < 0):
            return None
        search.roots += 1
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if hi - lo <= 1e-15 * max(abs(self.ta + mid), 1e-300):
                break
            if sign * (slope @ search.state(self, mid)) > 0:
                lo = mid
            else:
                hi = mid
        mid = 0.5 * (lo + hi)
        return mid, float(self.values(y, [mid], search.state(self, mid)[None])[0])

    # ---------------------------------------------------------------- harmonics
    def magnitude(self, y):
        return self.duration * 0.5 * (np.abs(self._propagation(y)[1]) @ (np.abs(self.za) + np.abs(self.zb)))

    def _propagation(self, y):
        """the generator, and the row of y on its state"""
        return self.configuration.alg.M, y.row(self.configuration.alg)

    def _chain(self, y, kw):
        """the Fourier integrals of y by the doubling chain of the exponential, and the bounds of their errors"""
        M, row = self._propagation(y)
        return _fourier_eform(M, self.za, kw, self.duration) @ row, np.full(len(kw), self._chain_bound(y))

    def _chain_bound(self, y):
        """what an error bound of the resolvent must exceed for the chain to be the better one"""
        M, _ = self._propagation(y)
        return 0.1 * MACHINE_EPSILON * float(np.abs(M).sum(axis=0).max()) * self.duration * self.magnitude(y)

    def transform(self, y, fourier):
        """by the resolvent, or by the doubling chain where its error bound asks for it (Result.fourier)"""
        (M, row), za, zb, tau, kw = self._propagation(y), self.za, self.zb, self.duration, fourier.kw
        if fourier.method == 'eform':
            return *self._chain(y, kw), len(kw)
        shifted = M[None, :, :] - 1j * kw[:, None, None] * np.eye(len(M))[None, :, :]
        rhs = np.exp(-1j * kw * tau)[:, None] * zb[None, :] - za[None, :]
        X, W = _fourier_solve(shifted, rhs, row)
        terms = X @ row
        ok = np.all(np.isfinite(X), axis=1) & np.isfinite(terms)
        bound = np.zeros(len(kw))
        if fourier.method == 'auto':
            ok &= np.all(np.isfinite(W), axis=1)
            X, W = np.where(ok[:, None], X, 0.0), np.where(ok[:, None], W, 0.0)
            noise = np.abs(rhs - np.einsum('kij,kj->ki', shifted, X)) + (len(M) + 2) * MACHINE_EPSILON * (
                np.einsum('kij,kj->ki', np.abs(shifted), np.abs(X)) + np.abs(rhs) + (np.abs(za) + np.abs(zb))[None, :])
            bound = np.einsum('ki,ki->k', np.abs(W), noise) + (len(M) + 2) * MACHINE_EPSILON * (np.abs(X) @ np.abs(row))
            ok &= bound <= max(fourier.limit, self._chain_bound(y))
        if not ok.all():
            terms[~ok], bound[~ok] = self._chain(y, kw[~ok])
        return terms, bound, int(np.sum(~ok))


class PrecisePiece(OrdinaryPiece):
    """One configuration on tables from the exact stamps: its integrals, and its outputs where they cancel, on the pair
    trajectory from the pair start of the interval, in pair arithmetic (a current through a small resistance read from a
    rounded state carries eps |v| / r).  flow: the precise.PreciseFlow shared by the pieces of the configuration, or a
    callable that gives it (called at the first query that needs it).  end: the pair end of the precise flow; None for
    binary64 stepping, whose later states are read on the trajectory.  extended: the state was carried as a pair."""
    __slots__ = ('_source', 'start', 'end', 'extended', '_local', '_mean', '_gramian')

    def __init__(self, configuration, ta, tb, za, zb, h, flow, duration, start, end, extended):
        super().__init__(configuration, ta, tb, za, zb, h)
        self._source, self._local, self.extended = flow, duration, extended
        self.start = pair_state(za if start is None else start)
        self.end = None if end is None else end.copy()
        self._mean = self._gramian = None

    @property
    def duration(self):
        return self._local

    @property
    def flow(self):
        if not isinstance(self._source, PreciseFlow):
            self._source = self._source()
        return self._source

    # ---------------------------------------------------------------- integrals
    def _pair_mean(self):
        """the pair mean of the state over the piece"""
        if self._mean is None:
            self._mean = pair_mean(self.flow.rows[0], (self.start[0], self.start[1]), self.duration)
        return self._mean

    def _pair_linear(self, rows):
        """Integrals of pair rows (2, m, N): each row at the pair mean times the duration, in pair arithmetic (C++
        PrecisePiece::integral)"""
        return self._at_mean(rows, self._pair_mean(), self.duration)

    @staticmethod
    def _at_mean(rows, mean, duration):
        return pair_times(pair_row_dots(rows, (mean[0][None, :], mean[1][None, :])), duration)[0]

    def _pair_products(self, a, b):
        """Integrals of (a z)(b z) for pair rows (2, m, N): a^T W b times the duration, W the pair mean of
        z z^T (precise.pair_gramian, kept); a row that reads only states the configuration keeps constant (zero rows of
        the generator) multiplies the other row's first moment (its value at the pair start times that integral), in
        pair arithmetic (C++ PrecisePiece::pair_product, the same operations)."""
        duration, start = self.duration, self.start
        if self._gramian is None:
            self._gramian = pair_gramian(self.flow.rows[0], (start[0], start[1]), duration)
        projected = pair_matmul(self._gramian, (b[0].T, b[1].T))
        products = pair_times(pair_row_dots(a, (projected[0].T, projected[1].T)), duration)[0]
        const_a, const_b = (~np.any((rows[0][:, self.flow.active] != 0) | (rows[1][:, self.flow.active] != 0), axis=1)
                            for rows in (a, b))
        if np.any(const_a | const_b):
            mean = self._pair_mean()
            for constant, moving, selected in ((a, b, const_a), (b, a, const_b & ~const_a)):
                if selected.any():
                    values = pair_row_dots(constant[:, selected], (start[0][None], start[1][None]))
                    linear = pair_row_dots(moving[:, selected], (mean[0][None], mean[1][None]))
                    products[selected] = pair_times(pair_mul(values, linear), duration)[0]
        return products

    def integrals(self, extras):
        return self._pair_linear(self.flow.rows[1])

    def products(self, rv, ri, extras):
        Y = self.flow.rows[1]
        return self._pair_products(Y, Y), self._pair_products(Y[:, rv], Y[:, ri])

    def linear(self, y):
        return self._pair_linear(y.pair_row(self.flow)[:, None])[0]

    def product(self, ya, yb=None):
        return self._pair_products(*(y.pair_row(self.flow)[:, None] for y in (ya, ya if yb is None else yb)))[0]

    def partial(self, y, offsets):
        row, start = y.pair_row(self.flow)[:, None], (self.start[0], self.start[1])
        return np.array([self._at_mean(row, pair_mean(self.flow.rows[0], start, dt), dt)[0] for dt in offsets])

    def parts(self, rv, ri, extras):
        v, i = self.flow.rows[1][:, [rv]], self.flow.rows[1][:, [ri]]
        return (self.configuration, self.duration, self._pair_linear(i)[0], self._pair_products(i, i)[0],
                self._pair_products(v, i)[0]),

    def conduction(self, diodes=slice(None)):
        return (self.configuration, self._pair_linear(self.flow.Ydi[:, diodes])),

    # ---------------------------------------------------------------- harmonics
    def magnitude(self, y):
        """from y itself at the ends and its mean: the terms of an output that cancels are no scale of it"""
        ends = self.values(y, np.array([0.0, self.duration]), np.array([self.za, self.zb]))
        return self.duration * 0.5 * float(np.sum(np.abs(ends))) + abs(float(self.linear(y)))

    def _propagation(self, y):
        """those from the exact stamps, rounded once"""
        return self.flow.rows[0][0], y.pair_row(self.flow)[0]

    def _chain(self, y, kw):
        """in pair arithmetic, from the pair start: the errors are those of the pair chain on the terms of y (its states at the
        ends and in the integrals) and the rounding of the result"""
        row, duration, K = y.pair_row(self.flow), self.duration, len(kw)
        mean = pair_transform(self.flow.rows[0], (self.start[0], self.start[1]), duration, kw)
        parts = pair_times(pair_matmul((row[0][None], row[1][None]), mean), duration)[0][0]
        found = parts[:K] + 1j * parts[K:]
        states = 0.5 * (np.abs(self.za) + np.abs(self.zb)) + 2 * np.max(np.abs(mean[0]), axis=1)
        chain = len(row[0]) + (float(np.abs(self.flow.rows[0][0]).sum(axis=0).max()) + np.abs(kw)) * duration
        return found, PAIR_UNIT * chain * duration * (np.abs(row[0]) @ states) + MACHINE_EPSILON * np.abs(found)

    def _chain_bound(self, y):
        """the rounding of a solve in binary64 is never below that of the chain's result"""
        return 0.0

    # ---------------------------------------------------------------- values
    def _pair_values(self, rows, offsets):
        """pair rows (2, m, N) read on the pair trajectory before rounding: (len, m)"""
        if not len(offsets):
            return np.empty((0, rows.shape[1]))
        return (PairRows(rows[0], rows[1]) @ _PairSampler(self).states(offsets))[0].T

    def values(self, y, offsets, states):
        """from the recorded binary64 states where the output does not cancel there, on the pair trajectory where it does.
        The row is the one from the exact stamps (rounded once): the binary64 output rows of a stiff configuration carry
        the condition of its solve"""
        if not y.extras['refine_samples']:
            return states @ y.row(self.configuration.alg)
        row = y.pair_row(self.flow)
        values = states @ row[0]
        cancel = _cancels(states, row[0], values)
        if cancel.any():
            values[cancel] = self._pair_values(row[:, None, :], np.asarray(offsets, dtype=float)[cancel])[:, 0]
        return values

    def value(self, y, at_end):
        """on the pair trajectory (the binary64 state carries the rounding of the stepping)"""
        if not y.extras['refine_samples']:
            return super().value(y, at_end)
        return float(self._pair_values(y.pair_row(self.flow)[:, None, :], (self.duration if at_end else 0.,))[0, 0])

    def diode_readings(self, offsets, states):
        """The states of the precise flow on the pair trajectory; those of binary64 stepping (also on tables from the exact
        stamps) as they are: the criterion of the configuration holds its current readout within the event tolerance
        (config.ConfigurationCache.arithmetic)"""
        if not self.extended:
            return super().diode_readings(offsets, states)
        rows = np.where(self.configuration.conducting[None, :, None], self.flow.Ydi, self.flow.Ydv)
        return (self.configuration, self._pair_values(rows, offsets)),

    # ---------------------------------------------------------------- extrema
    def _slopes(self, y):
        """those from the exact stamps: the binary64 generator of a stiff configuration carries the condition of its solve"""
        if not y.extras['refine_samples']:
            return super()._slopes(y)
        slope, curvature = y.pair_slopes(self.flow)
        return slope[0], curvature[0]

    def _slope_reader(self, y):
        """on the pair trajectory"""
        return lambda offsets: self._pair_values(y.pair_slopes(self.flow)[0][:, None], offsets)[:, 0]

    def _hidden(self, y, search):
        """whether the output cancels at an end of the piece, or the rounding of the state reaches the sign of y' at a point of
        the mesh"""
        ends, row = np.array([self.za, self.zb]), y.pair_row(self.flow)[0]
        if _cancels(ends, row, ends @ row).any():
            return True
        slope, curvature = self._slopes(y)
        if self.duration <= 0.0 or not np.any(curvature):
            return False
        _, states = search.grid(self)
        return bool((np.abs(states) @ np.abs(slope) * 32 * MACHINE_EPSILON > np.abs(states @ slope)).any())

    def extrema(self, y, search):
        """On the pair trajectory where binary64 states hide the output or its slope: the points of the mesh, and the
        stationary points between them bisected in local time to adjacent offsets."""
        if not y.extras['refine_samples'] or not self._hidden(y, search):
            return super().extrema(y, search)
        rows, duration = np.stack((y.pair_row(self.flow), y.pair_slopes(self.flow)[0]), axis=1), self.duration
        reader, sampler, curved = PairRows(rows[0], rows[1]), _PairSampler(self), np.any(y.pair_slopes(self.flow)[1])

        def observe(offsets):
            return (reader @ sampler.states(offsets))[0]
        mesh = search.mesh(self) if curved and duration > 0 else np.array([0.0, duration])
        values, slopes = observe(mesh)
        times, found = list(mesh), values.tolist()
        if curved and duration > 0:
            for i in np.flatnonzero((slopes[:-1] < 0) & (slopes[1:] > 0) | (slopes[:-1] > 0) & (slopes[1:] < 0)):
                # The first extremum can be many orders of magnitude earlier
                # than the closing time. Resolve its local bracket to adjacent floats.
                offset, value = _bisect_extremum(observe, mesh[i], mesh[i + 1], slopes[i])
                times.append(offset)
                found.append(value)
        return np.array(times), np.array(found)


class _PairSampler:
    """Pair states of a piece of a configuration on tables from the exact stamps at local times, from its pair start
    (C++ PrecisePiece::Sampler, the same operations): whole steps by the power tables of the base step, the
    fraction by table steps down to the Taylor level and one point of the Taylor series of its tile below it.  The
    states after the leading bits of every time read and the Taylor terms of every tile read are kept, and the times of
    one call are read together: the states missing for them are stepped level by level in the order of the levels (a
    state's leading levels come first), one pair product per level for all of them; the missing tiles are expanded
    together; the points of the tiles are summed together (each state is the one a single read gives, bit for bit)."""

    def __init__(self, piece):
        self.piece = piece
        self.flow = flow = piece.flow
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
        full, end, free = piece.duration, piece.end, piece.configuration.alg.cons_x is None
        out = np.empty((2, flow.size, len(durations)))
        leaves = []
        for i, dt in enumerate(durations):
            dt = float(dt)
            if dt == full and end is not None:
                out[:, :, i] = end
                continue
            if dt <= 0 and free:
                out[:, :, i] = piece.start
                continue
            if self.trajectory is None:
                self.trajectory = flow.trajectory(piece.start)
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


SLIDING_QUAD_POINTS = 8       # Gauss-Legendre points per panel of a sliding piece (SlidingMode.panels)
SLIDING_EXTREMUM_RTOL = 1e-13  # stationary points of a sliding piece's outputs located to this fraction of the piece
PEAK_HEIGHT_MARGIN = 4.0         # height of a peak over its node, times that of the parabola through the three nodes
PEAK_END_STEP = 1e-4             # of the gap to the next node: offset at which the slope at an end is read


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


def _peak_brackets(ts, g, f):
    """the intervals between the nodes ts (values g of f there) in which a stationary point can exceed the largest of the
    values.  About an inner node that stands above its neighbours: the vertex of the parabola through the three, whose
    height over the node is taken PEAK_HEIGHT_MARGIN times.  Beside an end from which f rises although the next node is
    lower: at most the slope there times the distance to that node.  A rise by rounding only needs no search"""
    top, rounding = np.max(g), 16 * MACHINE_EPSILON * np.max(np.abs(g))
    h, d = np.diff(ts), np.diff(g)
    out = []
    for i in np.flatnonzero((d[:-1] > 0.0) & (d[1:] <= 0.0)) + 1:
        left, right = d[i - 1] / h[i - 1], -d[i] / h[i]
        curvature = (left + right) / (h[i - 1] + h[i])
        height = (left - curvature * h[i - 1]) ** 2 / (4.0 * curvature)
        if g[i] + PEAK_HEIGHT_MARGIN * height > top and max(d[i - 1], -d[i]) > rounding:
            out.append((float(ts[i - 1]), float(ts[i + 1])))
    for end, inner, gap in ((0, 1, h[0]), (-1, -2, h[-1])):
        if gap > 0.0 and g[end] >= g[inner]:
            step = PEAK_END_STEP * (ts[inner] - ts[end])
            rise = f(float(ts[end] + step)) - g[end]
            if rise > rounding and g[end] + rise / PEAK_END_STEP > top:
                out.append(tuple(sorted((float(ts[end]), float(ts[inner])))))
    return out


def smooth_extrema(f, ts, vs, tol):
    """(t_min, t_max), (f_min, f_max) of a smooth f with the values vs at the times ts, both ends among them: the largest and
    smallest of these and of the stationary points they bracket (golden section to tol)"""
    out = []
    for sgn in (-1.0, 1.0):
        i = int(np.argmax(sgn * vs))
        best = float(ts[i]), float(vs[i])
        for low, high in _peak_brackets(ts, sgn * vs, lambda s: sgn * f(s)):
            t, v = _golden(lambda s: sgn * f(s), low, high, tol)
            if v > sgn * best[1]:
                best = t, sgn * v
        out.append(best)
    return tuple(zip(*out))


class SlidingPiece(RecordedPiece):
    """a Filippov sliding segment on k surfaces (mode: pwlsim.sliding.SlidingMode): states from the segment's flow (exact
    matrix exponential in the affine case, dense output of the numerical integration otherwise); configurations: the 2^k,
    bit i of the index: surface i on its second side.  Outputs are the averages over the chattering configurations
    y = sum_b w_b y_b (w_b the shares of the configurations, (1 - lam, lam) for one surface), mean squares and products
    the averages of the squares / products, sum_b w_b y_b^2; integrals by composite Gauss-Legendre quadrature
    (SLIDING_QUAD_POINTS nodes on each of the segment's panels); extrema at the ends and at the stationary points of
    the averaged output along the flow (bracketed on the nodes, located by golden section to SLIDING_EXTREMUM_RTOL of
    the piece)"""
    sliding = True

    def __init__(self, configurations, mode, ta, tb, za, zb, flow=None):
        self.configurations, self.mode = tuple(configurations), mode
        if flow is not None:
            self.flow = flow
        self.ta, self.tb = float(ta), float(tb)
        self.za, self.zb = np.asarray(za, float), np.asarray(zb, float)
        self.aid = ('sliding',) + tuple(c.aid for c in self.configurations)

    @cached_property
    def flow(self):
        return self.mode.flow(self.za, self.duration)

    # ---------------------------------------------------------------- quadrature
    @cached_property
    def edges(self):
        return self.mode.panels(self.duration, self.za, self.flow)

    @cached_property
    def nodes(self):
        return self._on_panels(self.edges)

    def _on_panels(self, edges):
        """The Gauss-Legendre nodes of the panels between the edges: (offsets in the segment, weights, states, shares of the
        surfaces, time in every configuration at each node)"""
        x, w = np.polynomial.legendre.leggauss(SLIDING_QUAD_POINTS)
        h = np.diff(edges)[:, None]
        points = 0.5 * (x + 1.0)
        weights = (0.5 * h * w).ravel()
        states = self.mode.states(edges, points, self.za, self.flow) if len(h) else np.zeros((0, len(self.za)))
        shares = self.mode.shares(states)
        return (edges[:-1, None] + h * points).ravel(), weights, states, shares, weights[:, None] * mix_weights(shares)

    def _averaged(self, y, states, weights):
        return sum(weights[:, b] * (states @ y.row(c.alg)) for b, c in enumerate(self.configurations))

    def _integrated(self, rows, nodes=None):
        """int of sum_b w_b (rows(alg_b) z) dt, rows(alg) a matrix over z"""
        _, _, states, _, time = self.nodes if nodes is None else nodes
        return sum(time[:, b] @ (states @ rows(c.alg).T) for b, c in enumerate(self.configurations))

    def _integrated_products(self, first, second):
        _, _, states, _, time = self.nodes
        return sum(time[:, b] @ ((states @ first(c.alg).T) * (states @ second(c.alg).T))
                   for b, c in enumerate(self.configurations))

    # ---------------------------------------------------------------- integrals
    def integrals(self, extras):
        return self._integrated(lambda alg: alg.Y)

    def products(self, rv, ri, extras):
        return (self._integrated_products(lambda alg: alg.Y, lambda alg: alg.Y),
                self._integrated_products(lambda alg: alg.Y[rv], lambda alg: alg.Y[ri]))

    def linear(self, y):
        return self._integrated(y.row)

    def product(self, ya, yb=None):
        return self._integrated_products(ya.row, (ya if yb is None else yb).row)

    def partial(self, y, offsets):
        return np.array([self._integrated(y.row, self._on_panels(np.append(self.edges[self.edges < dt], dt)))
                         if dt > 0.0 else 0.0 for dt in offsets])

    def parts(self, rv, ri, extras):
        _, _, states, _, time = self.nodes
        out = []
        for b, c in enumerate(self.configurations):
            v, i = states @ c.alg.Y[rv], states @ c.alg.Y[ri]
            out.append((c, time[:, b].sum(), time[:, b] @ i, time[:, b] @ (i * i), time[:, b] @ (v * i)))
        return out

    def conduction(self, diodes=slice(None)):
        _, _, states, _, time = self.nodes
        return [(c, time[:, b] @ (states @ c.alg.Ydi[diodes].T)) for b, c in enumerate(self.configurations)]

    # ---------------------------------------------------------------- values
    def values(self, y, offsets, states):
        return self._averaged(y, states, mix_weights(self.mode.shares(states)))

    def value(self, y, at_end):
        return float(self.values(y, None, (self.zb if at_end else self.za)[None])[0])

    def diode_readings(self, offsets, states):
        return [(c, states @ c.reading.T) for c in self.configurations]

    def state(self, tau, tables=None, memo=None):
        return np.asarray(self.flow(tau), float)

    # ---------------------------------------------------------------- extrema
    def extrema(self, y, search=None):
        offsets, _, states, shares, _ = self.nodes
        values = self._averaged(y, states, mix_weights(shares))
        return self._extremes(lambda s: float(self.values(y, None, self.state(s)[None])[0]), values)

    def _extremes(self, f, at_nodes):
        tau = self.duration
        ts = np.concatenate([[0.0], self.nodes[0], [tau]])
        return smooth_extrema(f, ts, np.concatenate([[f(0.0)], at_nodes, [f(tau)]]), SLIDING_EXTREMUM_RTOL * max(tau, 1e-300))

    def lam_range(self):
        """(lam_min, lam_max) per surface over the whole segment, both ends included"""
        ranges = [self._extremes(lambda s: float(self.mode.lam(self.state(s))[i]), self.nodes[3][:, i])[1]
                  for i in range(self.mode.k)]
        return [low for low, _ in ranges], [high for _, high in ranges]

    def sampled_extremum(self, y, sign, lo, hi, search):
        return None                     # (its sampled values alone)

    # ---------------------------------------------------------------- harmonics
    def magnitude(self, y):
        _, weights, states, shares, _ = self.nodes
        return float(weights @ np.abs(self._averaged(y, states, mix_weights(shares))))

    def transform(self, y, fourier):
        """the Legendre interpolant of the averaged output on each panel integrated against the exact exponential: on
        [-1, 1] the integral of P_l exp(-iax) is 2 (-i)^l j_l(a)"""
        from scipy.special import spherical_jn
        kw, n = fourier.kw, SLIDING_QUAD_POINTS
        x, w = np.polynomial.legendre.leggauss(n)
        _, _, states, shares, _ = self.nodes
        values = self._averaged(y, states, mix_weights(shares)).reshape(-1, n)
        order = np.arange(n)
        coeff = ((values * w) @ np.polynomial.legendre.legvander(x, n - 1)) * (order + .5)
        width, centres = np.diff(self.edges), .5 * (self.edges[:-1] + self.edges[1:])
        out = 0.0
        for h in np.unique(width):
            same = width == h
            moments = spherical_jn(order, kw[:, None] * (h / 2)) * (-1j)**order
            out = out + h * np.sum((np.exp(-1j*np.outer(kw, centres[same])) @ coeff[same]) * moments, axis=1)
        return out, 0.0, 0


class RecordedCircuit:
    """The compiled circuit of a record: its output layout, and rebuild(configuration), its propagator tables."""
    __slots__ = ('net', 'period', 'elements', 'rebuild', 'observations', 'event_ports')

    def __init__(self, net, period, elements, rebuild, observations, event_ports):
        self.net = net
        self.period = period
        self.elements = elements
        self.rebuild = rebuild
        self.observations = observations
        self.event_ports = event_ports


class RecorderInputs:
    """Operations and policies used only while collecting an interval and its events."""
    __slots__ = ('circuit', 'lookup', 'event_name', 'audit_settings', 'options')

    def __init__(self, circuit, lookup, event_name, audit_settings, options):
        self.circuit = circuit
        self.lookup = lookup
        self.event_name = event_name
        self.audit_settings = audit_settings
        self.options = options


class RecordingSession:
    """Interval callbacks bound to the compiled circuit and its current recording policies."""
    __slots__ = ('begin', 'end', 'piece', 'event', 'sliding')

    def __init__(self, recorder, inputs):
        self.begin = partial(recorder.begin, inputs)
        self.end = partial(recorder.end, inputs)
        self.piece = partial(recorder.piece, inputs)
        self.event = partial(recorder.event, inputs)
        self.sliding = partial(recorder.sliding, inputs)


class RecordedPeriod(list):
    """Ordered pieces with the diode audit tolerances of their integration."""
    def seal(self, scales, near_ideal):
        self.audit_scales = None if scales is None else tuple(scales)
        self.near_ideal = near_ideal


class _Rec(object):
    """recorder of a run, integrate.run_core (pieces with their exact moments, samples, event log)"""

    def __init__(self, ts):
        self.ts = np.asarray(ts, float)
        self.ip = 0
        self.pieces = RecordedPeriod()
        self.samples = []
        self.events = []
        self.irr = {}
        self.configurations = {}        # index -> PieceConfiguration

    def begin(self, context, t0, t1, z, key, gv):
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

    def configuration(self, context, a):
        if a.id not in self.configurations:
            self.configurations[a.id] = PieceConfiguration(a.id, a, context.circuit.observations)
        return self.configurations[a.id]

    def end(self, context, t, z, key):
        self.pieces.seal(*context.audit_settings())
        self.t_end = t
        self.z1 = z.copy()
        self.key1 = key

    def piece(self, context, a, d, t_a, t_b, z_a, z_b, Zg, ksteps, path, precise_start=None, precise_end=None,
              base=None, continued=False):
        """one interval [t_a, t_b] stepped on d (Zg: its grid states); base: the configuration's base propagator (d
        itself, or the parent of a coarser grid d); continued: the same flow continues the previous interval on a
        coarser grid -- one piece, its moments and state queries those of the base propagator from its start (C++
        Recorder::on_piece)"""
        base = d if base is None else base
        h, levels, level_count = d.dyadic_steps()
        precise = d.physical
        last = self.pieces[-1] if self.pieces else None
        extend = (continued and precise is None and type(last) is OrdinaryPiece and last.configuration.alg is a
                  and last.tb == t_a)
        if extend:
            p = last
            p.extend(t_b, z_b)
        else:
            if context.options.canonical_peaks:
                # Freeze the reconstruction inputs of this configuration: state queries rebuild their basis with
                # the base chunk width, whatever the cache did to the live tables (R option).
                inputs = vars(self.pieces).setdefault('peak_inputs', {})
                if a.id not in inputs:
                    base_h, base_levels, base_count = base.dyadic_steps()
                    inputs[a.id] = (a.M.copy(), base_h, base_count, context.options.chunk, a.manifold())
                    if base.physical is not None:
                        inputs[a.id] += (base_levels,)   # tables from the exact stamps, not from a.M
                    if context.options.canonical_peaks == 'per-query':
                        vars(self.pieces)['peak_basis'] = 'per-query'   # a fresh basis per query
            interval = self.configuration(context, a), t_a, t_b, z_a, z_b, base.h
            if precise is None:
                p = OrdinaryPiece(*interval)
            else:
                # the local duration h ksteps + sum h 2^-l correctly rounded (C++ Recorder::on_piece, the same terms)
                p = PrecisePiece(*interval, precise, math.fsum([*exact_product(h, ksteps), *(math.ldexp(h, -l) for l in path)]),
                                 precise_start, precise_end, d.precise is not None)
            self.pieces.append(p)
        # reverse-recovery charge: the piece's integral replaces the one of its earlier parts
        for j, recovery in self.irr.items():
            (_, (share,)), = p.conduction([j])
            recovery[1] += share - (recovery[2] if extend else 0.0)
            recovery[2] = share
        # ---- samples in [t_a, t_b)
        ts = self.ts
        i0 = self.ip
        # A positive local interval can be shorter than an ulp of the clock.
        # Its opening sample still belongs to this interval.
        same_tick = t_a == t_b and precise is not None and p.duration > 0
        i1 = int(np.searchsorted(ts, t_b, side='right' if same_tick else 'left'))
        if i1 > i0:
            tt = ts[i0:i1]
            dl = tt - t_a
            k = np.minimum(np.floor(dl / h).astype(int), ksteps)
            k = np.maximum(k, 0)
            fr = (dl - k * h) / h
            fr = np.clip(fr, 0.0, 1.0 - 1e-16)
            Zs = Zg[k].copy()
            for l in range(1, level_count + 1):
                fr = fr * 2.0
                msk = fr >= 1.0
                if msk.any():
                    fr[msk] -= 1.0
                    Zs[msk] += Zs[msk] @ levels[l].T
                if not fr.any():
                    break
            self.samples.append((a.id, tt, Zs, len(self.pieces) - 1))
            self.ip = i1

    def sliding(self, context, mode, configs, t_a, t_b, z_a, z_b, flow, surfaces=()):
        """a Filippov sliding segment on the configurations configs (2^k, bit i of the index: surface i on its second
        side): a SlidingPiece, the samples inside it, and an event
        entry 'sliding' with the surfaces (their trigger pairs) and the range of every lam over the whole segment"""
        # the segment starts at the first crossing of the alternation: the pieces and samples recorded after it and the
        # firings of its surfaces (the chattering reversals within the event resolution) are replaced by the segment;
        # what else happened meanwhile (another comparator's crossing, a scheduled instant) stays in the event list
        while self.pieces and self.pieces[-1].ta >= t_a:
            self.pieces.pop()
        np_ = len(self.pieces)
        while self.samples and self.samples[-1][3] >= np_:
            self.samples.pop()
        names = {name for pair in surfaces for name in pair}
        kept = [dict(e, piece=min(e['piece'], np_)) for e in self.events if e['t'] >= t_a and not (
            e['kind'] == 'sliding' or (e['kind'] == 'state' and e['triggered'] and e['triggered'][0][1] in names))]
        self.events = [e for e in self.events if e['t'] < t_a] + [e for e in kept if e['t'] == t_a]
        self.ip = int(np.searchsorted(self.ts, t_a, side='left'))
        p = SlidingPiece([self.configuration(context, a) for a in configs], mode, t_a, t_b, z_a, z_b, flow)
        self.pieces.append(p)
        lo, hi = p.lam_range()
        self.events.append(dict(t=t_a, kind='sliding', piece=len(self.pieces) - 1, changes=[], triggered=[],
                                t_end=t_b, surfaces=[tuple(s_) for s_ in surfaces], lam_min=lo, lam_max=hi,
                                numeric=not mode.affine))
        self.events += [e for e in kept if e['t'] > t_a]
        ts = self.ts
        i0 = self.ip
        i1 = int(np.searchsorted(ts, t_b, side='left'))
        if i1 > i0:
            tt = ts[i0:i1]
            Zs = np.array([flow(t_ - t_a) for t_ in tt])
            self.samples.append((p.aid, tt, Zs, len(self.pieces) - 1))
            self.ip = i1

    def event(self, context, t, kind, a_old, key_old, key_new, z, gv_old, gv_new, evlist):
        switches, capacitors, diodes, gate_names, nsw, nd, vrows, irows = context.circuit.event_ports
        a_new = context.lookup(key_new)
        before_rows, after_rows = a_old.Y, a_new.Y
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
        for j, sb in enumerate(net.seg):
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
        fo = a_old.M @ z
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
