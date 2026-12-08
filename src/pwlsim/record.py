from functools import partial
from decimal import Decimal, localcontext
import math
import numpy as np
from .constants import EV_IRR, EV_QOFF, EVENT_NAMES, MACHINE_EPSILON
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
    __slots__ = ('_active', '_scale', '_flow', '_moments', '_storage_rows', '_matrix', '_refined_mean',
                 '_balanced')

    def __init__(self, aid, matrix, ta, tb, za, zb, h, storage_rows, balanced=None):
        self.aid, self.ta, self.tb, self.h = aid, ta, tb, h
        self.za, self.zb = za.copy(), zb.copy()
        self._balanced = balanced_flow(matrix) if balanced is None else balanced
        self._active, self._scale = self._balanced[:2]
        self._flow = None                       # built at the first moment query
        self._moments = None
        self._storage_rows = storage_rows
        self._matrix = matrix
        self._refined_mean = None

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
            self._moments = increment_moments(self._increment(), self.tb - self.ta)
        return self._moments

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

    def lin(self, rows):
        mean, _ = self._basis()
        single = rows.ndim == 1
        output = self._observe(np.atleast_2d(rows))
        averages = output @ mean
        scale = np.abs(output) @ np.abs(mean)
        duration = self.tb - self.ta
        amplification = max(1.0, np.linalg.norm(self._increment(), ord=1) * duration)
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
        result = (self.tb - self.ta) * averages
        return result[0] if single else result

    def partial_integral(self, row, duration):
        mean, _ = increment_moments(self._increment(), duration, square_root=False)
        return duration * (self._observe(row) @ mean)

    def quad_rows(self, Ya, Yb=None):
        mean, factor = self._basis()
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
        if exact.any() and self.tb > self.ta:
            Ya2 = np.atleast_2d(Ya)
            Yb2 = Ya2 if Yb is None else np.atleast_2d(Yb)
            for i in np.flatnonzero(exact):
                # the same first moment as lin (with its refinement), per unit time
                if const_a[i]:
                    result[i] = a[i, -2] * self.lin(Yb2[i]) / (self.tb - self.ta)
                else:
                    result[i] = b[i, -2] * self.lin(Ya2[i]) / (self.tb - self.ta)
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
            flow, output, transforms = self._output_basis(first, refined)
            if not transforms:
                continue
            other = output if Yb is None else second.copy()
            if Yb is not None:
                for pivot, change in transforms:
                    other -= other[pivot] * change
            _, projection = increment_moments(flow, self.tb - self.ta)
            result[i] = (output @ projection) @ (other @ projection)
        return (self.tb - self.ta) * result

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


class _PairScalar(object):
    """one entry of a _PairRow (both configurations' values)"""
    __slots__ = ('a', 'b')

    def __init__(self, a, b):
        self.a, self.b = a, b

    def __add__(self, v):
        return _PairScalar(self.a + v, self.b + v)

    __radd__ = __add__


class _PairRow(object):
    """an output row over the state of a sliding piece: the rows of configuration A and of B (y = (1 - lam) rA z +
    lam rB z); supports the row[ic] += c0 of the Result's expressions"""
    __slots__ = ('A', 'B')

    def __init__(self, A, B):
        self.A, self.B = np.array(A, float), np.array(B, float)

    def __getitem__(self, i):
        if isinstance(i, (int, np.integer)):
            return _PairScalar(self.A[i], self.B[i])
        return _PairRow(self.A[i], self.B[i])

    def __setitem__(self, i, v):
        if isinstance(v, _PairScalar):
            self.A[i], self.B[i] = v.a, v.b
        else:
            self.A[i] = self.B[i] = v


class _PairMatrix(object):
    """the output matrix of a sliding piece: c @ Y gives the pair of rows, Y[rows] selects rows of both"""
    __slots__ = ('A', 'B')
    __array_ufunc__ = None          # numpy defers c @ Y to __rmatmul__

    def __init__(self, A, B):
        self.A, self.B = np.asarray(A, float), np.asarray(B, float)

    def __rmatmul__(self, c):
        return _PairRow(c @ self.A, c @ self.B)

    def __getitem__(self, i):
        return _PairMatrix(self.A[i], self.B[i])

    def copy(self, order='K'):
        return _PairMatrix(self.A.copy(), self.B.copy())

    @property
    def shape(self):
        return self.A.shape


class _SlidingAlg(object):
    """the configuration entry of a sliding piece in the Result (outputs of both configurations of the pair)"""
    __slots__ = ('Y', 'aids', 'M')

    def __init__(self, YA, YB, aids, M):
        self.Y = _PairMatrix(YA, YB)
        self.aids = aids
        self.M = M


SLIDING_QUAD_INTERVALS = 32   # Gauss-Legendre sub-intervals of a sliding piece ...
SLIDING_QUAD_POINTS = 8       # ... and points per sub-interval (the states at the nodes from the segment's flow)


class _SlidingPiece(object):
    """a Filippov sliding segment [ta, tb] (pwlsim.sliding): states from the segment's flow (exact matrix exponential
    in the affine case, dense output of the numerical integration otherwise: numeric = True); outputs are the
    averages of the chattering pair y = (1 - lam) y_A + lam y_B, mean squares and products the averages of the
    squares / products, (1 - lam) y_A^2 + lam y_B^2; integrals by composite Gauss-Legendre quadrature
    (SLIDING_QUAD_INTERVALS x SLIDING_QUAD_POINTS nodes)"""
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
        self.lq = np.array([mode.lam(z_) for z_ in self.Zq])

    def _rows(self, r):
        if isinstance(r, (_PairRow, _PairMatrix)):
            return r.A, r.B
        return r, r

    def lin(self, r):
        rA, rB = self._rows(r)
        yA, yB = self.Zq @ np.asarray(rA).T, self.Zq @ np.asarray(rB).T
        l_ = self.lq.reshape((-1,) + (1,) * (yA.ndim - 1))
        return (self.wq.reshape(l_.shape) * ((1.0 - l_) * yA + l_ * yB)).sum(axis=0)

    def quad_rows(self, Ya, Yb=None):
        aA, aB = self._rows(Ya)
        bA, bB = (aA, aB) if Yb is None else self._rows(Yb)
        pA = (self.Zq @ np.atleast_2d(aA).T) * (self.Zq @ np.atleast_2d(bA).T)
        pB = (self.Zq @ np.atleast_2d(aB).T) * (self.Zq @ np.atleast_2d(bB).T)
        l_ = self.lq[:, None]
        return (self.wq[:, None] * ((1.0 - l_) * pA + l_ * pB)).sum(axis=0)

    def quad(self, ra, rb=None):
        return float(self.quad_rows(ra, rb)[0])

    def output_values(self, r, durations, states):
        rA, rB = self._rows(r)
        S = np.atleast_2d(states)
        lam = np.array([self.mode.lam(z_) for z_ in S])
        return (1.0 - lam) * (S @ rA) + lam * (S @ rB)

    def state(self, tau):
        return np.asarray(self.flow(tau), float)

    def _nodes(self, t0, t1):
        """Gauss-Legendre nodes / weights on [t0, t1] (offsets in the segment), states and lam there"""
        x, w = np.polynomial.legendre.leggauss(SLIDING_QUAD_POINTS)
        m = max(1, int(math.ceil(SLIDING_QUAD_INTERVALS * (t1 - t0) / max(self.tb - self.ta, 1e-300))))
        edges = np.linspace(t0, t1, m + 1)
        h = np.diff(edges)
        tq = (edges[:-1, None] + 0.5 * h[:, None] * (x[None, :] + 1.0)).ravel()
        wq = (0.5 * h[:, None] * w[None, :]).ravel()
        Z = np.array([self.flow(t_) for t_ in tq]) if len(tq) else np.zeros((0, len(self.za)))
        return tq, wq, Z, np.array([self.mode.lam(z_) for z_ in Z])

    def partial_integral(self, r, duration):
        """int_0^duration of the averaged output of row r"""
        if duration <= 0.0:
            return 0.0
        _, wq, Z, lq = self._nodes(0.0, float(duration))
        rA, rB = self._rows(r)
        return float(wq @ ((1.0 - lq) * (Z @ rA) + lq * (Z @ rB)))

    def fourier_terms(self, r, kw):
        """int_0^tau y e^{-j kw s} ds of the averaged output (rows of r) for every kw"""
        rA, rB = self._rows(r)
        y = (1.0 - self.lq) * (self.Zq @ rA) + self.lq * (self.Zq @ rB)
        return np.exp(-1j * np.outer(kw, self.tq)) @ (self.wq * y)

    def share(self, which):
        """int (1 - lam) dt (which 0: configuration A) or int lam dt (which 1: B) over the segment"""
        return float(self.wq @ (1.0 - self.lq if which == 0 else self.lq))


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
        for di, diode in enumerate(context.circuit.event_ports[2]):
            tau = diode.p.get('tau')
            if tau is None or tau <= 0:
                continue
            idx = observations.outputs.get(diode.name + '.q')
            if idx is not None and float(context.lookup(key).Y[idx] @ z) > 0.0:
                current = float(context.lookup(key).Ydi[di] @ z)
                if current < 0.0:
                    self.irr.setdefault(di, [t0, 0.0])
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

    def piece(self, context, a, d, t_a, t_b, z_a, z_b, Zg, ksteps, path):
        context = recorder_inputs(context)
        aid, _, _, current_rows = a.recording_rows()
        h, levels, level_count, cutoff = d.recording_steps()
        if context.options.canonical_peaks:
            # Freeze the reconstruction inputs of this configuration: state queries rebuild their basis with
            # the base chunk width, whatever the cache did to the live tables (B12, R option).
            inputs = vars(self.pieces).setdefault('peak_inputs', {})
            if aid not in inputs:
                inputs[aid] = (a.M.copy(), h, level_count, context.options.chunk, a.manifold())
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
        p = _FactoredPiece(aid, a.M, t_a, t_b, z_a, z_b, h, self.storage_rows[aid], self.balanced[aid])
        self.pieces.append(p)
        for j in list(self.irr.keys()):
            self.irr[j][1] += p.lin(current_rows[j])
        # ---- samples in [t_a, t_b)
        ts = self.ts
        i0 = self.ip
        i1 = int(np.searchsorted(ts, t_b, side='left'))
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
            self.samples.append((aid, tt, Zs, Ic if self.integrals else None, len(self.pieces) - 1))
            self.ip = i1

    def sliding(self, context, mode, a_A, a_B, t_a, t_b, z_a, z_b, flow):
        """a Filippov sliding segment of the pair (a_A, a_B): a _SlidingPiece, its Result entry (outputs of both
        configurations), the samples inside it, and an event entry 'sliding' with the range of lam"""
        context = recorder_inputs(context)
        # the segment starts at the first crossing of the alternation: the pieces, samples and events recorded after
        # it (the chattering reversals within the event resolution) are replaced by the segment
        while self.pieces and self.pieces[-1].ta >= t_a:
            self.pieces.pop()
        np_ = len(self.pieces)
        while self.samples and self.samples[-1][4] >= np_:
            self.samples.pop()
        self.events = [e for e in self.events if e['t'] < t_a]
        self.ip = int(np.searchsorted(self.ts, t_a, side='left'))
        algs = vars(self.pieces).setdefault('sliding_algs', {})
        aidA, aidB = a_A.recording_rows()[0], a_B.recording_rows()[0]
        aid = ('sliding', aidA, aidB)
        if aid not in algs:
            algs[aid] = _SlidingAlg(a_A.Y, a_B.Y, (aidA, aidB), mode.MS if mode.affine else None)
        p = _SlidingPiece(aid, mode, t_a, t_b, z_a, z_b, flow)
        self.pieces.append(p)
        lam = p.lq if len(p.lq) else np.array([mode.lam(z_a)])
        self.events.append(dict(t=t_a, kind='sliding', piece=len(self.pieces) - 1, changes=[], triggered=[],
                                t_end=t_b, lam_min=float(lam.min()), lam_max=float(lam.max()),
                                numeric=bool(p.numeric)))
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
            if tau is not None and tau > 0 and idx is not None:
                if float(a_new.Y[idx] @ z) > 0 and float(a_new.Ydi[di] @ z) < 0:
                    self.irr.setdefault(di, [t, 0.0])
        qrr = {}
        for (k_, e_) in evlist:
            if k_ == EV_IRR:
                self.irr.setdefault(e_, [t, 0.0])
            elif k_ == EV_QOFF:
                if e_ in self.irr:
                    t0_, acc = self.irr.pop(e_)
                    qrr[diodes[e_].name] = dict(Qrr=-acc, t_rr=t - t0_)
                else:
                    qrr[diodes[e_].name] = dict(Qrr=0.0, t_rr=0.0)
        if qrr:
            ent['qrr'] = qrr
        self.events.append(ent)


Recorder = _Rec
