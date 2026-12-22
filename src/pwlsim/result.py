from . import record as _record
from . import validate as _V
from .record import quadratic_form, quadratic_rows, recorded_audit, recorded_span
from .netlist import linear_coefficients
import math
from collections import ChainMap
import numpy as np


def brentq(*args, **kwargs):
    """scipy.optimize.brentq, imported on first use (scipy.optimize costs ~0.25 s of import time)"""
    from scipy.optimize import brentq as _brentq
    return _brentq(*args, **kwargs)
from .constants import INF, FOURIER_RELATIVE_TOLERANCE, NEAR_IDEAL_NOISE_FACTOR, NEAR_IDEAL_CURRENT_FRACTION, EVENT_RELATIVE_TOLERANCE, CIRCUIT_SCALE_FLOOR
from .errors import PWLError
from .kernels import near_ideal_knee
from .kernels import dyadic_bits, expm_e, project_propagator
from .precise import PairArray
from .config import ConfigurationView, _Dyn, fill_chunk_powers


def _extrema_mesh(duration, eigenvalues):
    """Resolve oscillations and the initial layer on the time scales of the flow."""
    omega = np.max(np.abs(eigenvalues.imag), initial=0.0)
    decay = np.max(-eigenvalues.real, initial=0.0)
    width = duration if omega == 0.0 else min(duration, math.pi / (4.0 * omega))
    step = width if decay == 0.0 else min(width, 0.25 / decay)
    times = [0.0]
    while times[-1] < duration:
        end = min(duration, times[-1] + step)
        if end <= times[-1]:
            end = min(duration, np.nextafter(times[-1], np.inf))
        times.append(end)
        step = min(width, 2.0 * step)
    return np.asarray(times)


def _precise_values(piece, algebraic, coefficients, constant, column, durations, states):
    """Output values of a piece of a precise configuration: from its recorded binary64 states where the output row
    does not cancel there (|terms| <= 32 |value|: the state's rounding reaches the value by at most 32 eps), on its
    pair trajectory where it does (e.g. a current read across a small resistance from nearly equal node voltages).  The
    row is the one from the exact stamps (rounded once): the binary64 output rows of a stiff configuration carry the
    condition of its solve."""
    row = piece.precise_row(coefficients, constant, column)[0]
    values = states @ row
    cancel = (np.abs(states) @ np.abs(row)) > 32 * np.abs(values)
    if cancel.any():
        values[cancel] = piece.precise_values(coefficients, constant, column, algebraic,
                                              np.asarray(durations, dtype=float)[cancel])
    return values


def _cancels(piece, algebraic, coefficients, constant, column):
    """Whether an output row cancels at either end of a piece (the test of _precise_values)."""
    row = piece.precise_row(coefficients, constant, column)[0]
    ends = np.array([piece.za, piece.zb])
    return bool(((np.abs(ends) @ np.abs(row)) > 32 * np.abs(ends @ row)).any())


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


def _precise_extrema(piece, algebraic, coefficients, constant, column, spectra):
    """Local mesh and stationary points of the physical finite-resistance flow (C++ result.cpp precise_extrema, the
    same points)."""
    observe, curved = piece.precise_observer(coefficients, constant, column, algebraic)
    duration = piece._duration()
    left = 0.
    values, slopes = observe([left])
    value, slope = float(values[0]), float(slopes[0])
    yield left, value
    if not curved or duration <= 0:
        yield duration, float(observe([duration])[0][0])
        return
    if piece.aid not in spectra:
        spectra[piece.aid] = np.linalg.eigvals(algebraic.A)
    mesh = _extrema_mesh(duration, spectra[piece.aid])[1:]
    values, slopes = observe(mesh)
    for right, value, next_slope in zip(mesh, values.tolist(), slopes.tolist()):
        if (slope < 0 < next_slope) or (slope > 0 > next_slope):
            # The first extremum can be many orders of magnitude earlier
            # than the closing time. Resolve its local bracket to adjacent floats.
            yield _bisect_extremum(observe, left, right, slope)
        yield right, value
        left, slope = right, next_slope

class MeshGrids(object):
    """The extrema meshes and their states per piece, kept for the peak queries of one Result (Result._mesh_grid);
    pickled empty"""

    def __init__(self):
        self.grids, self.nbytes = {}, 0

    def keep(self, index, entry, size, budget):
        old = self.grids.get(index)
        if old is not None:
            self.nbytes -= old[1].nbytes + old[0].nbytes
            del self.grids[index]
        if self.nbytes + size <= budget:
            self.grids[index] = entry
            self.nbytes += size

    def __reduce__(self):
        return (MeshGrids, ())


class ObservationLayout:
    """Read-only port and energy layout for one generation of recorded samples."""
    def __init__(self, ports, energy, devices):
        (self.outputs, self.output_names, self.output_count, self.dimension, self.state_count,
         self.constant_column, self.state_names) = ports
        (self.state_elements, self.state_kinds, self.energy_weights, self.coupled_groups,
         self.coupled_inductors, self.state_indices, self.charge_capacitors, self.charge_energy) = energy
        (self.switching_elements, self.diodes, self.switch_count, self.diode_count,
         self.charge_indices, self.near_ideal_diodes, self.element_kinds) = devices

    def coefficients(self, expression):
        return linear_coefficients(self.output_count, self.outputs, self.output_names, expression)


def canonical_basis(inputs, aid, memo):
    """Reconstruction basis of a configuration from its frozen inputs (PWLSIM_CANONICAL_PEAKS=1): fresh
    dyadic levels and ordered powers of the base chunk width, shared within one query's memo."""
    key = ('canonical_basis', aid)
    d = memo.get(key) if memo is not None else None
    if d is None:
        M, h, L, width = inputs[aid][:4]
        projection = inputs[aid][4] if len(inputs[aid]) > 4 else None
        d = _Dyn()
        d.h, d.L = h, L
        d.E = inputs[aid][5] if len(inputs[aid]) > 5 else project_propagator(expm_e(M, h, levels=L), projection, 1.0)
        d.P = np.empty((width,) + M.shape)
        d.P[0] = d.E[0]
        fill_chunk_powers(d.P, d.E[0], 1)
        if memo is not None:
            memo[key] = d
    return d


class CanonicalBases(dict):
    """Fresh canonical bases of one Result (PWLSIM_CANONICAL_PEAKS=1), by configuration id, least recently
    used first; bounded by `budget` bytes (the newest entry is always kept). A copy or pickle starts empty: the
    entries are a pure function of the frozen inputs and are rebuilt on demand."""

    def __init__(self, budget):
        super().__init__()
        self.budget = budget
        self.nbytes = 0

    def __reduce__(self):
        return (type(self), (self.budget,))

    def basis(self, inputs, aid):
        d = self.pop(aid, None)
        if d is None:
            d = canonical_basis(inputs, aid, None)
            self.nbytes += d.E.nbytes + d.P.nbytes
            while self and self.nbytes > self.budget:
                old = self.pop(next(iter(self)))
                self.nbytes -= old.E.nbytes + old.P.nbytes
        self[aid] = d
        return d


class Result(object):
    """simulation result over [t0, t1] (one period for steady_state).

    y-expressions: output names 'R1.i', 'C3.v', 'T1.w1.i', 'D2.q', 'v(node)' or linear
    combinations 'L1.i - 0.5*L2.i', dicts {name: coef}.
    Exact (Gramian) quantities: avg, rms, integral, mean_square, power, losses, balance, fourier.
    Sampled: wave (uniform samples plus both sides of every event), integral_wave."""

    __slots__ = ('observations', 'replay', 'diode_audit', 'canonical_store', '_peak_work', '_peak_grids', '__dict__',
                 '__weakref__')

    extras = None       # output extras of the recording simulator when not all on (options.py), else None ('full')

    def extras_in_force(self):
        """{switch: bool} under which this Result evaluates its quantities (recorded at recording time)."""
        return dict(self.extras) if self.extras else dict.fromkeys(_EXTRA_SWITCHES, True)

    def __init__(self, sim, rec, kind='transient', info=None):
        ex = _simulator_extras(sim)
        if not all(ex.values()):
            self.extras = ex
        with _extras_scope(ex):
            self._build(sim, rec, kind, info)

    def _build(self, sim, rec, kind, info):
        self.sim = sim
        times, states, keys, gate_values, pieces, samples, events, lazy = recorded_span(rec)
        circuit = getattr(pieces, 'circuit', None)
        if circuit is None:
            circuit = self.restore_circuit(sim, None, None, None)
        self.replay = circuit
        self.diode_audit = recorded_audit(pieces)
        self.net = circuit.net
        self.observations = layout = circuit.observations
        self.kind = kind
        self.info = info or {}
        self.t0, self.t1 = times
        self.span = self.t1 - self.t0
        self.T = circuit.period
        self.x0 = states[0][:layout.state_count].copy()
        self.x1 = states[1][:layout.state_count].copy()
        self.u = states[0][layout.state_count:].copy()
        self.key0, self.key1 = keys
        self.gv0 = gate_values
        self.pieces = pieces
        self.samples_raw = samples
        self.events = events
        sliding_algs = vars(pieces).get('sliding_algs') if hasattr(pieces, '__dict__') else None
        # the configurations of the pieces; a sliding piece's entry carries the outputs of both configurations
        self._algs = ChainMap(sliding_algs, circuit.configurations) if sliding_algs else circuit.configurations
        no = layout.output_count
        # the totals of a record with pieces on tables from the exact stamps are computed when first asked for (their
        # second moments are pair Gramians of the pieces, worth building only for a mean square or a power)
        lazy = lazy or any(getattr(p, '_precise_flow', None) is not None for p in self.pieces)
        # absorbed energy of every element: int v i dt (one vectorized pass per piece)
        self.el_names = [e.name for e in circuit.elements if e.kind != 'K']
        owner, rv, ri = [], [], []
        oi = layout.outputs
        for e in circuit.elements:
            if e.kind == 'K':
                continue
            if e.kind == 'XF':
                for j in range(len(e.val)):
                    owner.append(e.name)
                    rv.append(oi['%s.w%d.v' % (e.name, j)])
                    ri.append(oi['%s.w%d.i' % (e.name, j)])
            else:
                owner.append(e.name)
                rv.append(oi[e.name + '.v'])
                ri.append(oi[e.name + '.i'])
        rv, ri = np.array(rv, dtype=int), np.array(ri, dtype=int)
        if lazy:
            matrices = {j: self._algs[j].Y.copy(order='K') for j in {p.aid for p in self.pieces}}
            self._pending_totals = (tuple(self.pieces), matrices, owner, rv, ri)
            return
        I1 = np.zeros(no)
        I2 = np.zeros(no)
        acc = np.zeros(len(owner))
        for p in self.pieces:
            Y = getattr(p, '_precise_outputs', self._algs[p.aid].Y)
            I1 += p.lin(Y)
            squares, powers = _record.branch_products(p, Y, rv, ri)
            I2 += squares
            acc += powers
        self._I1, self._I2 = I1, I2
        vi = {}
        for nm, v in zip(owner, acc):
            vi[nm] = vi.get(nm, 0.0) + v
        self._vi = vi

    _stamp_backend = 'python'       # the backend that produces this class of Result (CppResult: 'cpp')

    def code_stamp(self):
        """Return the package and execution identity used to produce this Result."""
        from .options import EXTRA_PROFILES
        from .provenance import execution_stamp
        stamp = execution_stamp(self.sim, backend=self._stamp_backend,
                                extras=self.extras or EXTRA_PROFILES['full'])
        if self.extras:
            # a record evaluated without some output extras says so (how its peaks / rms were computed)
            off = ','.join(k for k, v in self.extras.items() if not v)
            stamp = (stamp + ';extras-off=' + off) if isinstance(stamp, str) else dict(stamp, extras=dict(self.extras))
        return stamp

    def __getattr__(self, name):
        if name == 'diode_audit' and 'pieces' in self.__dict__:
            self.diode_audit = recorded_audit(self.pieces)
            return self.diode_audit
        if name == 'replay' and 'net' in self.__dict__:
            self.replay = self.restore_circuit(self.sim, self.net, self.T, self._algs)
            return self.replay
        if name == 'observations' and 'net' in self.__dict__:
            # Records loaded from a flat pickle still carry the original compiled network.
            self.observations = self.replay.observations
            return self.observations
        if name not in ('_I1', '_I2', '_vi') or '_pending_totals' not in self.__dict__:
            raise AttributeError(name)
        pieces, matrices, owners, rv, ri = self._pending_totals
        if name == '_vi':
            acc = np.zeros(len(owners))
            for piece in pieces:
                Y = getattr(piece, '_precise_outputs', matrices[piece.aid])
                acc += quadratic_rows(piece, Y[rv], Y[ri])
            value = {}
            for owner, v in zip(owners, acc):
                value[owner] = value.get(owner, 0.0) + v
        else:
            value = np.zeros(self.observations.output_count)
            for piece in pieces:
                Y = getattr(piece, '_precise_outputs', matrices[piece.aid])
                value += piece.lin(Y) if name == '_I1' else quadratic_rows(piece, Y)
        setattr(self, name, value)
        if all(k in self.__dict__ for k in ('_I1', '_I2', '_vi')):
            del self._pending_totals
        return value

    # ------------------------------------------------------------------ exact integrals
    def _cross(self, a, b):
        ia, ib = self.observations.outputs[a], self.observations.outputs[b]
        s = 0.0
        for p in self.pieces:
            Y = getattr(p, '_precise_outputs', self._algs[p.aid].Y)
            s += quadratic_form(p, Y[ia], Y[ib])
        return s

    def output_coefficients(self, expr):
        """Output row of an expression over the recorded outputs: (coefficients, constant), y = c . Y z + c0.
        The coefficients are a new array."""
        c, c0 = self._coef(expr)
        return np.array(c, dtype=float), c0

    def piece_configuration(self, piece):
        """Read-only realization (ConfigurationView) of the configuration a recorded piece belongs to; of a sliding piece
        the one with every surface on its first side."""
        aid = piece.aid
        return ConfigurationView(self._algs[aid[1] if isinstance(aid, tuple) else aid])

    def state_at(self, piece, tau):
        """Exact state z = [x; u] at time piece.ta + tau inside a recorded piece (dyadic composition)."""
        tau = _V.real('Result.state_at', 'tau', tau, lo=0., hi=piece.tb - piece.ta)
        return self._state_at(piece, tau)

    def _coef(self, expr):
        if isinstance(expr, str) and expr in self.observations.outputs:
            c = np.zeros(self.observations.output_count)
            c[self.observations.outputs[expr]] = 1.0
            return c, 0.0
        return self.observations.coefficients(expr)

    def integral(self, expr):
        """exact int y dt over the span"""
        if isinstance(expr, str) and expr in self.observations.outputs:
            return self._I1[self.observations.outputs[expr]]
        c, c0 = self._coef(expr)
        ic = self.observations.constant_column
        terms = []
        for piece in self.pieces:
            row = c @ self._algs[piece.aid].Y
            row[ic] += c0
            terms.append(piece.precise_expression(c, c0, ic, piece._duration())
                         if hasattr(piece, '_precise_outputs') else piece.lin(row))
        return math.fsum(terms)

    def avg(self, expr):
        return self.integral(expr) / self.span

    def integral_sq(self, expr):
        """exact int y^2 dt"""
        if isinstance(expr, str) and expr in self.observations.outputs:
            return self._I2[self.observations.outputs[expr]]
        c, c0 = self._coef(expr)
        ic = self.observations.constant_column
        s = 0.0
        for p in self.pieces:
            if hasattr(p, '_precise_outputs'):
                r = p.precise_pair_row(c, c0, ic)
            else:
                r = c @ self._algs[p.aid].Y
                r[ic] += c0
            s += quadratic_form(p, r)
        return s

    def mean_square(self, expr):
        return self.integral_sq(expr) / self.span

    def rms(self, expr):
        return math.sqrt(max(self.mean_square(expr), 0.0))

    def integral_prod(self, ea, eb):
        """exact int ya*yb dt"""
        ca, a0 = self._coef(ea)
        cb, b0 = self._coef(eb)
        ic = self.observations.constant_column
        s = 0.0
        for p in self.pieces:
            Y = self._algs[p.aid].Y
            if hasattr(p, '_precise_outputs'):
                ra, rb = p.precise_pair_row(ca, a0, ic), p.precise_pair_row(cb, b0, ic)
            else:
                ra = ca @ Y
                ra[ic] += a0
                rb = cb @ Y
                rb[ic] += b0
            s += quadratic_form(p, ra, rb)
        return s

    def power(self, name):
        """average power absorbed by an element (passive sign convention), exact."""
        return self._vi[name] / self.span

    def energy(self, name):
        """energy absorbed by an element over the span (int v i dt), exact."""
        return self._vi[name]

    # ------------------------------------------------------------------ balance
    def stored_energy(self, z=None, which='end'):
        layout = self.observations
        x = (self.x1 if which == 'end' else self.x0) if z is None else z[:layout.state_count]
        E = 0.0
        for i, e in enumerate(layout.state_elements):
            k = layout.state_kinds[i]
            if k == 'C':
                E += 0.5 * layout.energy_weights[i] * x[i] ** 2
            elif k == 'CQ':
                E += layout.charge_energy(layout.charge_capacitors.index(e), x[i])
            elif k == 'L' and e.name not in layout.coupled_inductors:
                E += 0.5 * layout.energy_weights[i] * x[i] ** 2
        for (kn, lns, Lm) in layout.coupled_groups:
            iv = np.array([x[layout.state_indices[ln]] for ln in lns])
            E += 0.5 * iv @ Lm @ iv
        return E

    def losses(self):
        """average power dissipated in every R, SW and D element (exact)."""
        out = {}
        for name, kind in self.observations.element_kinds.items():
            if kind in ('R', 'SW', 'D'):
                out[name] = self._vi[name] / self.span
        return out

    def balance(self):
        """exact power balance over the span:
        P_in (sources delivering) = P_sink (sources absorbing) + P_diss (R, SW, D) + dE/T"""
        P_in = P_sink = P_diss = P_store_el = 0.0
        for name, kind in self.observations.element_kinds.items():
            if kind == 'K':
                continue
            p = self._vi[name] / self.span
            if kind in ('V', 'I'):
                if p < 0:
                    P_in += -p
                else:
                    P_sink += p
            elif kind in ('R', 'SW', 'D'):
                P_diss += p
            else:
                P_store_el += p
        dE = (self.stored_energy(which='end') - self.stored_energy(which='start')) / self.span
        res = P_in - P_sink - P_diss - dE
        ref = max(P_in, P_sink + P_diss, abs(dE), 1e-300)
        return dict(P_in=P_in, P_sink=P_sink, P_diss=P_diss, P_store=dE,
                    P_store_elements=P_store_el, residual=res, rel=abs(res) / ref,
                    tellegen=sum(self._vi.values()) / self.span,
                    storage_check=abs(P_store_el - dE) / ref)

    # ------------------------------------------------------------------ waveforms
    def wave(self, expr, events=True):
        """sampled waveform: uniform samples plus the values just before/after every event.
        Returns (t, y) sorted by time (events appear twice)."""
        c, c0 = self._coef(expr)
        ic = self.observations.constant_column
        ts, ys = [], []
        for (aid, tt, Zs, Ic, ip) in self.samples_raw:
            ts.append(tt)
            piece = self.pieces[ip]
            if hasattr(piece, '_precise_flow') and _record.EXTRAS['refine_samples']:
                ys.append(_precise_values(piece, self._algs[aid], c, c0, ic, tt - piece.ta, Zs))
                continue
            r = c @ self._algs[aid].Y
            r[ic] += c0
            evaluate = getattr(piece, 'output_values', None)
            ys.append(Zs @ r if evaluate is None else evaluate(r, tt - piece.ta, Zs))
        n_uniform = sum(len(x) for x in ts)
        if events:
            for p in self.pieces:
                ts.append(np.array([p.ta, p.tb]))
                if hasattr(p, '_precise_flow') and _record.EXTRAS['refine_samples']:
                    ys.append(_precise_values(p, self._algs[p.aid], c, c0, ic, (0., p._duration()),
                                              np.array([p.za, p.zb])))
                    continue
                r = c @ self._algs[p.aid].Y
                r[ic] += c0
                states = np.array([p.za, p.zb])
                evaluate = getattr(p, 'output_values', None)
                ys.append(states @ r if evaluate is None else evaluate(r, np.array([0.0, p.tb - p.ta]), states))
        t = np.concatenate(ts) if ts else np.zeros(0)
        y = np.concatenate(ys) if ys else np.zeros(0)
        # at equal times the piece boundary points (left limit, then right limit) come before a uniform sample (a
        # right limit): an output jump at a sample instant (a source step, a gate edge) stays a monotone pair
        prio = np.ones(len(t), dtype=np.int8)
        prio[n_uniform:] = 0
        o = np.lexsort((prio, t))
        return t[o], y[o]

    def samples(self, expr):
        """uniform samples only (t, y)"""
        return self.wave(expr, events=False)

    def integral_wave(self, expr):
        """exact cumulative integral int_t0^t y dt at the uniform sample times."""
        c, c0 = self._coef(expr)
        ic = self.observations.constant_column
        tot = np.zeros(len(self.pieces) + 1)
        for k, p in enumerate(self.pieces):
            r = c @ self._algs[p.aid].Y
            r[ic] += c0
            tot[k + 1] = tot[k] + (p.precise_expression(c, c0, ic, p._duration())
                                   if hasattr(p, '_precise_outputs') else p.lin(r))
        ts, ys = [], []
        for (aid, tt, Zs, Ic, ip) in self.samples_raw:
            if Ic is None and not getattr(self.pieces[ip], 'sliding', False):
                raise PWLError('run recorded without integrals')
            r = c @ self._algs[aid].Y
            piece = self.pieces[ip]
            durations = tt - piece.ta
            ts.append(tt)
            r[ic] += c0
            partial_integral = getattr(piece, 'partial_integral', None)
            if hasattr(piece, '_precise_outputs'):
                ys.append(tot[ip] + np.array([piece.precise_expression(c, c0, ic, dt) for dt in durations]))
            elif partial_integral is not None:
                integrated = np.array([partial_integral(r, dt) for dt in durations])
                ys.append(tot[ip] + integrated)
            else:
                ys.append(tot[ip] + Ic @ r)
        t = np.concatenate(ts) if ts else np.zeros(0)
        y = np.concatenate(ys) if ys else np.zeros(0)
        return t, y

    def split(self, name):
        """exact on-/off-state integrals of a switch or diode over the span:
        {'on': {t, int_i, int_i2, int_vi}, 'off': {...}} (int_vi = absorbed energy; for a diode
        on-state int_vi = vf int_i + ron int_i2).  Divide by res.span for averages."""
        layout = self.observations
        names = [e.name for e in layout.switching_elements]
        if name not in names:
            raise PWLError('%s is not a switch or diode' % name)
        j = names.index(name)
        rv, ri = layout.outputs[name + '.v'], layout.outputs[name + '.i']
        out = {s: dict(t=0.0, int_i=0.0, int_i2=0.0, int_vi=0.0) for s in ('on', 'off')}
        for p in self.pieces:
            if getattr(p, 'sliding', False):
                # a sliding segment: each of its configurations over its share of the time
                for which, sub in enumerate(self._algs[p.aid].aids):
                    a = self._algs[sub]
                    o = out['on' if a.key[j] else 'off']
                    wl = p.wq * p.Wq[:, which]
                    vi, ii = p.Zq @ a.Y[rv], p.Zq @ a.Y[ri]
                    o['t'] += float(wl.sum())
                    o['int_i'] += float(wl @ ii)
                    o['int_i2'] += float(wl @ (ii * ii))
                    o['int_vi'] += float(wl @ (vi * ii))
                continue
            a = self._algs[p.aid]
            o = out['on' if a.key[j] else 'off']
            Y = getattr(p, '_precise_outputs', a.Y)
            o['t'] += getattr(p, '_local_duration', p.tb - p.ta)
            o['int_i'] += p.lin(Y[ri])
            o['int_i2'] += quadratic_form(p, Y[ri])
            o['int_vi'] += quadratic_form(p, Y[rv], Y[ri])
        return out

    def flux(self, expr, turns=1.0, remove_mean=True):
        """flux linkage / turns of a winding voltage expression: (1/N) int v dt at the sample
        times (exact integration), mean removed by default -> peak flux, B = flux / A_e."""
        t, lam = self.integral_wave(expr)
        lam = lam / turns
        if remove_mean and len(t) > 1:
            # exact mean of the cumulative integral is not needed for B-peak work; use the
            # trapezoidal mean of the densely sampled (smooth) flux waveform
            lam = lam - np.trapz(lam, t) / (t[-1] - t[0])
        return t, lam

    def _canonical_basis(self, inputs, a, aid, memo):
        """Canonical basis of configuration a (PWLSIM_CANONICAL_PEAKS=1) and its chunk width. The live tables
        are used when they are the canonical ones by construction: same frozen M, step h and level count, at
        least the base width of ordered powers (rows 0..width-1 do not depend on later extension), built by the
        engine's own routines (no compiled kernels, the engine's power fill) - the same functions on the same
        operands as canonical_basis. Otherwise a fresh basis is built once and kept with this Result."""
        M, h, L, width = inputs[aid][:4]
        d = a.dyn
        if (d is not None and (len(inputs[aid]) <= 5 or d.E is inputs[aid][5])
                and d.h == h and d.L == L and d.power_width() >= width
                and self._engine_tables() and np.array_equal(a.M, M)):
            return d, width
        store = getattr(self, 'canonical_store', None)     # a slot: outside vars(result), pickled empty
        if store is None:
            try:
                budget = float(self.sim.options.cache_mb) * 2.0 ** 20
            except AttributeError:              # a client without solver options: per-query bases
                return canonical_basis(inputs, aid, memo), width
            store = self.canonical_store = CanonicalBases(budget)
        return store.basis(inputs, aid), width

    def _engine_tables(self):
        """True when the recording simulator builds its level and power tables with the routines that
        canonical_basis calls (the engine's own ordered power fill)."""
        try:
            options = self.sim.options
            return options.fill_chunk_powers is fill_chunk_powers and not options.block_dynamics
        except AttributeError:
            return False

    def _state_at(self, p, tau, memo=None):
        """exact state at time p.ta + tau inside piece p (dyadic composition).
        memo: a dict owned by the caller (one per peak() call); the composition is a
        sequence of steps z <- z + P[k-1] z (chunks of standard steps) and z <- z + E[l] z (binary sub-steps),
        and two times of the same piece share the state after their common prefix of that sequence.  Those
        prefix states are kept in a trie and reused: the same operations on the same operands in the same order,
        so the result is bit-identical to the plain composition (the returned array is shared: read-only).
        A sliding piece: its segment's flow."""
        if getattr(p, 'sliding', False):
            return p.state(tau)
        d, nP = self._piece_tables(p, memo)
        h = d.h
        K = int(tau / h)
        rem = tau - K * h
        if rem < 0:
            K -= 1
            rem += h
        P = d.standard_powers(min(max(K, 1), nP))
        if memo is None:
            z = p.za.copy()
            while K > 0:
                k = min(K, nP)
                z = z + P[k - 1] @ z
                K -= k
            for l in dyadic_bits(rem / h, d.L) if rem > 0 else []:
                z = z + d.E[l] @ z
            return z
        E = d.E
        rk = (id(p), id(P), id(E))
        node = memo.get(rk)
        if node is None or node[2] is not P or node[3] is not E:
            node = [p.za, {}, P, E]          # P, E held: the ids stay valid while the memo lives
            memo[rk] = node
        z, kids = node[0], node[1]
        while K > 0:
            k = min(K, nP)
            nx = kids.get(k)                 # chunk tokens k >= 1
            if nx is None:
                nx = [z + P[k - 1] @ z, {}]
                kids[k] = nx
            z, kids = nx
            K -= k
        for l in dyadic_bits(rem / h, d.L) if rem > 0 else []:
            nx = kids.get(-l)                # sub-step tokens -l <= -1
            if nx is None:
                nx = [z + E[l] @ z, {}]
                kids[-l] = nx
            z, kids = nx
        return z

    def _piece_tables(self, p, memo):
        """(propagator tables, power width) that the states of piece p are composed with (_state_at)"""
        a = self._algs[p.aid]
        inputs = getattr(self.pieces, 'peak_inputs', None)
        if inputs is not None:
            if getattr(self.pieces, 'peak_basis', True) == 'per-query':
                d = canonical_basis(inputs, p.aid, memo)
                return d, d.power_width()
            return self._canonical_basis(inputs, a, p.aid, memo)
        d = a.dyn
        if d is None:                       # dropped by the bounded cache: rebuild (identical)
            d = self.replay.rebuild(a)
        return d, d.power_width()

    def _turning_point(self, p, memo, z, cap, curvature, negative, work):
        """The turning point of an output's derivative in a cell [0, cap) of piece p (offsets from the cell's left
        mesh state z; C++ result.cpp turning_point): steps of the propagator tables (h 2^-l, l = 0 .. L: the base
        step repeated, then each finer level once) are taken while the curvature row keeps the sign it has at z
        (negative: below zero) and the step stays inside the cell -- the last grid point of level L before its sign
        change, one table product per step.  (offset, state there)."""
        d, _ = self._piece_tables(p, memo)
        offset = 0.0
        for level in range(d.L + 1):
            step = math.ldexp(d.h, -level)
            E = d.E[level]
            while offset + step < cap:
                moved = z + E @ z
                work[1] += 1
                c = float(curvature @ moved)
                if not (c < 0.0 if negative else c > 0.0):
                    break
                z, offset = moved, offset + step
                if level:
                    break                    # a finer level is taken at most once
        return offset, z

    def _mesh_grid(self, index, piece, duration, spectra, memo, state):
        """(mesh, states) of the extrema mesh of a piece, shared by the queries (C++ result.cpp mesh_grid): kept per
        piece while the grids of this Result stay within the propagation cache budget (cache_mb) of its simulator;
        under a canonical basis built per query each query composes its own"""
        d, _ = self._piece_tables(piece, memo)
        store = getattr(self, '_peak_grids', None)       # a slot: outside vars(result), pickled empty
        if store is None:
            store = self._peak_grids = MeshGrids()
        kept = store.grids.get(index)
        if kept is not None and kept[2] is d:
            return kept[0], kept[1]
        if piece.aid not in spectra:
            spectra[piece.aid] = np.linalg.eigvals(self._algs[piece.aid].A)
        mesh = _extrema_mesh(duration, spectra[piece.aid])
        grid = np.stack([piece.za, *(state(piece, t) for t in mesh[1:-1]), piece.zb])
        if getattr(self.pieces, 'peak_basis', True) != 'per-query':
            try:
                budget = float(self.sim.options.cache_mb) * 2.0 ** 20
            except AttributeError:
                budget = 0.0
            store.keep(index, (mesh, grid, d), grid.nbytes + mesh.nbytes, budget)
        return mesh, grid

    def _peak_counts(self):
        try:
            return self._peak_work
        except AttributeError:
            self._peak_work = counts = [0, 0]
            return counts

    def peak_work(self):
        """Work of the peak queries on this Result so far: {'roots': root solves (a bisection of the sampled method
        counts as one), 'states': states composed inside a piece}; deterministic counts for benchmarks."""
        roots, states = self._peak_counts()
        return {'roots': roots, 'states': states}

    def peak(self, expr, ncand=3, exact=None):
        """Extrema from one-sided endpoints and stationary points of each flow.  exact=False (or the
        simulator's exact_peaks switch off): the sampled method, _peak_sampled."""
        if exact is None:
            exact = self.extras_in_force()['exact_peaks']
        if not exact:
            return self._peak_sampled(expr, ncand)
        return self._peak_exact(expr, ncand)

    def _peak_sampled(self, expr, ncand=3):
        """sampled peak: the largest / smallest sampled values (uniform samples and both ends of every piece)
        are refined by bisection on the sign of the exact derivative between their neighbouring candidate
        times inside their pieces (ncand candidates per side).  Misses extrema between samples."""
        c, c0 = self._coef(expr)
        ic = self.observations.constant_column
        tt, yy, pp = [], [], []
        for (aid, ts, Zs, Ic, ip) in self.samples_raw:
            r = c @ self._algs[aid].Y
            tt.append(np.asarray(ts, dtype=float))
            sp_ = self.pieces[ip]
            yy.append((sp_.output_values(r, None, np.asarray(Zs)) if getattr(sp_, 'sliding', False) else
                       np.asarray(Zs) @ r) + c0)
            pp.append(np.full(len(ts), ip))
        for k, p in enumerate(self.pieces):
            r = c @ self._algs[p.aid].Y
            tt.append(np.array([p.ta, p.tb]))
            yy.append((p.output_values(r, None, np.stack([p.za, p.zb])) if getattr(p, 'sliding', False) else
                       np.array([p.za @ r, p.zb @ r])) + c0)
            pp.append(np.array([k, k]))
        t = np.concatenate(tt)
        y = np.concatenate(yy)
        pi = np.concatenate(pp).astype(int)
        out = {}
        memo = {}
        work = self._peak_counts()

        def state(p, tau):
            work[1] += 1
            return self._state_at(p, tau, memo)
        for sgn, key in ((1.0, 'max'), (-1.0, 'min')):
            order = np.argsort(-sgn * y, kind='stable')
            best_v, best_t = sgn * -INF, None
            seen = set()
            for j in order[:max(4 * ncand, 8)]:
                k = pi[j]
                tag = (k, round(t[j] / max(self.span, 1e-300), 6))
                if tag in seen:
                    continue
                seen.add(tag)
                if len(seen) > ncand:
                    break
                p = self.pieces[k]
                if getattr(p, 'sliding', False):
                    if sgn * float(y[j]) > sgn * best_v:
                        best_v, best_t = float(y[j]), float(t[j])
                    continue
                a = self._algs[p.aid]
                r = c @ a.Y
                r[ic] += c0
                rd = r @ a.M
                same = np.where(pi == k)[0]
                ts_k = np.unique(np.concatenate([t[same], [p.ta, p.tb]]))
                ts_k = ts_k[(ts_k >= p.ta) & (ts_k <= p.tb)]
                pos = np.searchsorted(ts_k, t[j])
                lo = ts_k[max(pos - 1, 0)]
                hi = ts_k[min(pos + 1, len(ts_k) - 1)]
                cands = [(float(y[j]), float(t[j]))]
                for (u0, u1) in ((lo, t[j]), (t[j], hi)):
                    if u1 <= u0:
                        continue
                    z0 = state(p, u0 - p.ta)
                    z1 = state(p, u1 - p.ta)
                    d0, d1 = sgn * (rd @ z0), sgn * (rd @ z1)
                    if d0 > 0 and d1 < 0:
                        work[0] += 1
                        a_, b_ = u0, u1
                        for _ in range(60):
                            m_ = 0.5 * (a_ + b_)
                            if b_ - a_ <= 1e-15 * max(abs(m_), 1e-300):
                                break
                            zm = state(p, m_ - p.ta)
                            if sgn * (rd @ zm) > 0:
                                a_ = m_
                            else:
                                b_ = m_
                        zm = state(p, 0.5 * (a_ + b_) - p.ta)
                        cands.append((float(r @ zm), 0.5 * (a_ + b_)))
                for v, tv in cands:
                    if sgn * v > sgn * best_v:
                        best_v, best_t = v, tv
            out[key] = best_v
            out['t_' + key] = best_t
        return out

    def _peak_exact(self, expr, ncand=3):
        """Extrema from one-sided endpoints and stationary points of each flow."""
        c, c0 = self._coef(expr)
        ic = self.observations.constant_column
        out = {'min': INF, 'max': -INF, 't_min': None, 't_max': None}
        spectra = {}
        work = self._peak_counts()

        def state(piece, t):
            work[1] += 1
            return self._state_at(piece, t, memo)
        for index, piece in enumerate(self.pieces):
            a = self._algs[piece.aid]
            if (hasattr(piece, '_precise_flow') and _record.EXTRAS['refine_samples']
                    and _cancels(piece, a, c, c0, ic)):
                for t, value in _precise_extrema(piece, a, c, c0, ic, spectra):
                    if value < out['min']:
                        out['min'], out['t_min'] = value, float(piece.ta + t)
                    if value > out['max']:
                        out['max'], out['t_max'] = value, float(piece.ta + t)
                continue
            r = c @ a.Y
            r[ic] += c0
            duration = piece.tb - piece.ta
            if getattr(piece, 'sliding', False):
                # the averaged output at the ends and at its stationary points along the segment's flow
                tmin, vmin, tmax, vmax = piece.extrema(r)
                if vmin < out['min']:
                    out['min'], out['t_min'] = vmin, float(piece.ta + tmin)
                if vmax > out['max']:
                    out['max'], out['t_max'] = vmax, float(piece.ta + tmax)
                continue
            rd = r @ a.M
            memo = {}
            curvature = rd @ a.M
            if duration <= 0.0 or not np.any(curvature):
                times = np.array([0.0, duration])
                states = np.stack([piece.za, piece.zb])
            else:
                mesh, grid = self._mesh_grid(index, piece, duration, spectra, memo, state)
                rates = grid @ rd
                # A turning point of the derivative can separate two
                # stationary points even when the end slopes agree.
                second = grid @ curvature
                minimum = (second[:-1] < 0.) & (second[1:] > 0.) & (rates[:-1] >= 0.) & (rates[1:] >= 0.)
                maximum = (second[:-1] > 0.) & (second[1:] < 0.) & (rates[:-1] <= 0.) & (rates[1:] <= 0.)
                split = []
                for i in np.flatnonzero(minimum | maximum):
                    lo, hi = mesh[i:i + 2]
                    # the derivative at its turning point in the cell (the sign change of the curvature row)
                    offset, z = self._turning_point(piece, memo, grid[i], hi - lo, curvature, second[i] < 0.0, work)
                    if lo < lo + offset < hi:
                        split.append((i + 1, lo + offset, rd @ z))
                if split:
                    indices, new_times, new_rates = zip(*split)
                    mesh = np.insert(mesh, indices, new_times)
                    rates = np.insert(rates, indices, new_rates)
                sides = ((rates[:-1] < 0.0) & (rates[1:] > 0.0)) | ((rates[:-1] > 0.0) & (rates[1:] < 0.0))
                roots = list(mesh[1:-1][rates[1:-1] == 0.0])
                for i in np.flatnonzero(sides):
                    lo, hi = mesh[i:i + 2]
                    def derivative(t):
                        if t == lo:
                            return rates[i]
                        if t == hi:
                            return rates[i + 1]
                        return rd @ state(piece, t)
                    work[0] += 1
                    root = brentq(derivative, lo, hi,
                                  xtol=max(np.spacing(duration), np.finfo(float).tiny))
                    roots.append(root)
                times = np.array([0.0, *sorted(roots), duration])
                states = np.stack([piece.za, *(state(piece, t) for t in times[1:-1]), piece.zb])
            evaluate = getattr(piece, 'output_values', None)
            values = states @ r if evaluate is None else evaluate(r, times, states)
            for key, i in (('min', int(values.argmin())), ('max', int(values.argmax()))):
                value = float(values[i])
                if (key == 'min' and value < out[key]) or (key == 'max' and value > out[key]):
                    out[key], out['t_' + key] = value, float(piece.ta + times[i])
        return out

    def audit(self, rtol=1e-6):
        """complementarity audit of the recorded solution on the uniform samples and at the start
        of every piece: off diodes must satisfy v_ak <= vf, conducting diodes (not in reverse
        recovery) i >= 0.  Allowed: rtol of the circuit voltage / current scale or 10x the
        engine's event-detection band (1e-7 of the sum of the absolute terms of the diode
        voltage / current expression; for the current of a conducting near-ideal diode 1e3 x
        the reduced event tolerance of the near-ideal knees (docs/reference.md, `_NI_KG`), with the diode's largest on-state current over
        the record as its scale), whichever is larger.  reverse_charge = largest charge conducted in
        the reverse direction by a conducting diode without stored charge (sum of the negative exact
        integrals of its current over its 'on' pieces), relative to the charge it conducts forward
        (an ideal PWL diode turns off at i = 0; above 1e-6 the audit fails: a turn-off was missed).
        Returns dict(ok, worst (violation / allowed), v_excess, v_diode, v_t, i_negative, i_diode,
        i_t, reverse_charge, reverse_diode)."""
        layout = self.observations
        nsw, nd = layout.switch_count, layout.diode_count
        out = dict(ok=True, worst=0.0, v_excess=0.0, v_diode=None, v_t=None, i_negative=0.0,
                   i_diode=None, i_t=None, reverse_charge=0.0, reverse_diode=None)
        if nd == 0:
            return out
        names = [e.name for e in layout.diodes]
        sel = layout.charge_indices >= 0
        sv, near_ideal = self.diode_audit if self.diode_audit is not None else self.restore_audit(self.sim)
        Vs = sv[0] if sv is not None else 1.0
        Is = sv[1] if sv is not None else 1.0
        # zero band of a stored charge: the absolute floor of the engine's q = 0 guard (QOFF rows,
        # CIRCUIT_SCALE_FLOOR of the charge scale).  A conducting charge-controlled diode whose q is zero
        # within it is charge-controlled (its turn-off is the q = 0 crossing, its current may be negative,
        # e.g. the first femtoseconds after a simultaneous turn-on); deciding that by the sign of a q of
        # +-1e-29 C (Newton / propagation round-off) made the verdict of the same record flip between builds
        Qs = sv[2] if sv is not None and len(sv) > 2 else 1.0
        tq = CIRCUIT_SCALE_FLOOR * Qs
        band = 1e3 * EVENT_RELATIVE_TOLERANCE
        # on-state current scale of every diode over the record, reverse / forward charge
        Ij = np.zeros(nd)
        rev = np.zeros(nd)
        fwd = np.zeros(nd)
        # Preserve the same physical current or off-state voltage for the scale
        # pass and the violation pass. Rounding the node voltages first loses IR.
        openings = {}
        sampled = {}

        def physical(p, a, on, durations):
            flow = p.exact_flow()
            rows = np.where(on[None, :, None], flow.Ydi, flow.Ydv)
            return p.precise_samples(rows, a, durations)

        for ip, p in enumerate(self.pieces):
            if getattr(p, 'sliding', False):
                # a sliding segment: each of its configurations over its share of the time
                parts = [(self._algs[x], p.Wq[:, b]) for b, x in enumerate(self._algs[p.aid].aids)]
            else:
                parts = [(self._algs[p.aid], None)]
            for a, share in parts:
                onall = np.asarray(a.key[nsw:nsw + nd], dtype=bool)
                precise = getattr(p, '_precise_flow', None)
                # the precise flow's pieces are read on their pair trajectory; binary64 stepping (also on tables from
                # the exact stamps) from its binary64 states, whose current readout its configuration's criterion
                # holds within the event tolerance (config.ConfigurationCache.arithmetic)
                unrounded = precise is not None and getattr(p, '_precise_extended', False)
                if unrounded:
                    ends = physical(p, a, onall, (0., p._duration()))
                    openings[ip] = ends[:1]
                if not onall.any():
                    continue
                on = onall & ~sel             # reverse charge: diodes without stored charge only
                if share is None:
                    q = p.lin(PairArray(*p.exact_flow().Ydi) if precise is not None else a.Ydi)
                else:
                    q = (p.wq * share) @ (p.Zq @ a.Ydi.T)
                rev = rev + np.where(on, np.maximum(-q, 0.0), 0.0)
                fwd = fwd + np.where(on, np.maximum(q, 0.0), 0.0)
                peak = ends.max(axis=0) if unrounded else np.maximum(a.Ydi @ p.za, a.Ydi @ p.zb)
                Ij = np.maximum(Ij, np.where(onall, peak, 0.0))
        for (aid, ts, Zs, Ic, ip) in self.samples_raw:
            if isinstance(aid, tuple) and aid and aid[0] == 'sliding':
                continue            # (the segment's on-state currents are in the pieces loop)
            a = self._algs[aid]
            on = np.asarray(a.key[nsw:nsw + nd], dtype=bool)
            if ip in openings:
                p = self.pieces[ip]
                sampled[ip] = physical(p, a, on, ts - p.ta)
            if on.any() and len(Zs):
                currents = sampled[ip] if ip in sampled else Zs @ a.Ydi.T
                Ij = np.maximum(Ij, np.where(on, currents.max(axis=0), 0.0))
        ni = layout.near_ideal_diodes & (Ij > 0.0) if near_ideal else np.zeros(nd, dtype=bool)
        ci = np.where(ni, NEAR_IDEAL_CURRENT_FRACTION * Ij, INF)

        def allow(S, c, scale):
            if c is None or not ni.any():
                return np.maximum(rtol * scale, band * S)
            return np.maximum(rtol * scale, 1e3 * near_ideal_knee(EVENT_RELATIVE_TOLERANCE * S, S, NEAR_IDEAL_NOISE_FACTOR, c))

        def chk(aid, ts, Z, measured=None):
            if isinstance(aid, tuple) and aid and aid[0] == 'sliding':
                # a sliding segment: its states in both configurations of the pair
                for sub in self._algs[aid].aids:
                    chk(sub, ts, Z)
                return
            a = self._algs[aid]
            on = np.asarray(a.key[nsw:nsw + nd], dtype=bool)
            if Z.ndim == 1:
                Z = Z[None, :]
            aZ = np.abs(Z)
            V = Z @ a.Ydv.T if measured is None else measured
            I = Z @ a.Ydi.T if measured is None else measured
            tv = allow(aZ @ a.Ydv_abs.T, None, Vs)        # off-diode voltages: classic allowance
            ti = allow(aZ @ a.Ydi_abs.T, ci, Is)
            rec = np.zeros_like(V, dtype=bool)
            if sel.any():
                q = np.zeros_like(V)
                q[:, sel] = Z[:, layout.charge_indices[sel]]
                rec = sel[None, :] & (q > -tq)
            v = np.where(on[None, :], -INF, V)
            i = np.where(on[None, :] & ~rec, -I, -INF)
            if v.size:
                k = np.unravel_index(int(np.argmax(v)), v.shape)
                if v[k] > out['v_excess']:
                    out.update(v_excess=float(v[k]), v_diode=names[k[1]], v_t=float(ts[k[0]]))
                k = np.unravel_index(int(np.argmax(i)), i.shape)
                if i[k] > out['i_negative']:
                    out.update(i_negative=float(i[k]), i_diode=names[k[1]], i_t=float(ts[k[0]]))
                out['worst'] = max(out['worst'], float(np.max(v / tv)), float(np.max(i / ti)))

        for (aid, ts, Zs, Ic, ip) in self.samples_raw:
            chk(aid, ts, Zs, sampled.get(ip))
        # start state of every piece (resolved configuration); the end state of a piece that ends
        # in a state event lies just after the crossing by construction and is not audited
        for ip, p in enumerate(self.pieces):
            chk(p.aid, np.array([p.ta]), p.za, openings.get(ip))
        with np.errstate(divide='ignore', invalid='ignore'):
            rr = np.where(rev > 0.0, rev / np.maximum(fwd, 1e-300), 0.0)
        if rr.size and rr.max() > 0.0:
            k = int(np.argmax(rr))
            out['reverse_charge'] = float(rr[k])
            out['reverse_diode'] = names[k]
        out['ok'] = out['worst'] <= 1.0 and out['reverse_charge'] <= 1e-6
        return out

    def extrema(self, expr):
        """exact (min, max) of an output expression (see peak())"""
        pk = self.peak(expr)
        return pk['min'], pk['max']

    def value(self, expr, which='start'):
        """value of an output at the start (t0+) or end (t1-) of the span; which: 'start' or 'end'"""
        if which not in ('start', 'end'):
            _V.refuse('Result.value', 'which', which, "must be 'start' or 'end'")
        c, c0 = self._coef(expr)
        piece = self.pieces[0] if which == 'start' else self.pieces[-1]
        if hasattr(piece, '_precise_flow') and _record.EXTRAS['refine_samples']:
            # a single value is read on the pair trajectory (the binary64 state carries the stepping's rounding)
            dt = 0. if which == 'start' else piece._duration()
            return float(piece.precise_values(c, c0, self.observations.constant_column,
                                              self._algs[piece.aid], (dt,))[0])
        row = c @ self._algs[piece.aid].Y
        row[self.observations.constant_column] += c0
        if which == 'start' and getattr(piece, 'sliding', False):
            return float(piece.output_values(row, np.array([0.0]), piece.za[None, :])[0])
        if which == 'start':
            return float(row @ piece.za)
        evaluate = getattr(piece, 'output_values', None)
        if evaluate is None:
            return float(row @ piece.zb)
        return float(evaluate(row, np.array([piece.tb - piece.ta]), piece.zb[None, :])[0])

    # ------------------------------------------------------------------ harmonics
    def _fourier_arguments(self, nmax, T, method):
        nmax = _V.integer('Result.fourier', 'nmax', nmax, lo=0, hi=_V.SAMPLE_COUNT_MAX - 1)
        period = _V.real('Result.fourier', 'T', self.span if T is None else T, lo=0., lo_open=True)
        if method not in ('auto', 'resolvent', 'eform'):
            _V.refuse('Result.fourier', 'method', method, "must be 'auto', 'resolvent' or 'eform'")
        return nmax, period

    def fourier(self, expr, nmax, T=None, method='auto', info=False):
        """exact complex Fourier coefficients c_k = (1/T) int y e^{-j k w t} dt, k = 0..nmax
        (w = 2 pi / T, T = span by default).  Per piece and harmonic two exact representations:
          resolvent  X = int_0^tau e^{(M - jkw) s} ds z_a = (M - jkw)^{-1} (e^{-jkw tau} z_b - z_a),
                     error bound e_R = |w| (|R| + g (|M - jkw| |X| + |rhs| + |z_a| + |z_b|)) with the
                     adjoint solution w = (M - jkw)^-T r of the output row r, the residual R and
                     g = (N + 2) eps (large near an undamped mode at k w, and in stiff circuits);
          E-form     the complex E-form of the augmented matrix [[M - jkw, z_a], [0, 0]] (expm_e),
                     error bound e_E = 0.1 eps |M|_1 tau S_piece (rounding of the doubling chain,
                     measured against 60-digit references; S_piece = tau |r| (|z_a| + |z_b|) / 2).
        The resolvent is used unless e_R > _FOURIER_RTOL S (S = sum of S_piece over the span: the
        coefficient scale) and e_E < e_R.
        method: 'auto' (default), 'resolvent' (no check, no fallback), 'eform' (every piece by the
        E-form; reference / verification).  info=True returns (c, info) with info: 'eform' (number
        of (piece, harmonic) evaluated by the E-form), 'evaluations' (all), 'error_bound' (max over
        k of the summed error bounds of the chosen representations, relative to S), 'scale' (S / T;
        the absolute bound of c_k is error_bound * scale), 'parseval' (sum_k 2 |c_k|^2 / AC mean
        square, <= 1 up to rounding; only for T = span)."""
        nmax, T = self._fourier_arguments(nmax, T, method)
        w = 2 * math.pi / T
        c, c0 = self._coef(expr)
        N = self.observations.dimension
        ic = self.observations.constant_column
        ks = np.arange(1, nmax + 1)
        kw = ks * w
        nk = len(ks)
        out = np.zeros(nmax + 1, complex)
        out[0] = self.avg(expr) if T == self.span else (self.integral(expr) / T)
        I = np.eye(N)
        eps = np.finfo(float).eps
        g = (N + 2) * eps
        rows, Sp = [], []
        for p in self.pieces:
            a = self._algs[p.aid]
            r = c @ a.Y
            r[ic] += c0
            tau = p.tb - p.ta
            rows.append(r)
            if getattr(p, 'sliding', False):
                Sp.append(float(p.wq @ np.abs(p.output_values(r, None, p.Zq))) if tau > 0 else 0.0)
                continue
            Sp.append(tau * 0.5 * (np.abs(r) @ (np.abs(p.za) + np.abs(p.zb))) if tau > 0 else 0.0)
        S = float(sum(Sp))
        lim = FOURIER_RELATIVE_TOLERANCE * S
        n_eform = n_eval = 0
        bound = np.zeros(nk)
        for p, r, s_p in zip(self.pieces, rows, Sp):
            tau = p.tb - p.ta
            if tau <= 0 or nk == 0:
                continue
            if getattr(p, 'sliding', False):
                # quadrature of the averaged output over the segment (its own error control)
                n_eval += nk
                out[1:] += np.exp(-1j * kw * (p.ta - self.t0)) * p.fourier_terms(r, kw)
                continue
            a = self._algs[p.aid]
            za, zb = p.za, p.zb
            n_eval += nk
            e_E = 0.1 * eps * float(np.abs(a.M).sum(axis=0).max()) * tau * s_p
            Ms = a.M[None, :, :] - 1j * kw[:, None, None] * I[None, :, :]
            fb = np.ones(nk, dtype=bool)
            y = np.zeros(nk, complex)
            if method != 'eform':
                rhs = np.exp(-1j * kw * tau)[:, None] * zb[None, :] - za[None, :]
                X, Wa = self._fourier_solve(Ms, rhs, r)
                yk = X @ r
                ok = np.all(np.isfinite(X), axis=1) & np.isfinite(yk)
                e_R = np.zeros(nk)
                if method == 'auto':
                    Xf = np.where(ok[:, None], X, 0.0)
                    Wf = np.where(ok[:, None], Wa, 0.0)
                    R = rhs - np.einsum('kij,kj->ki', Ms, Xf)
                    noise = np.abs(R) + g * (np.einsum('kij,kj->ki', np.abs(Ms), np.abs(Xf))
                                             + np.abs(rhs) + (np.abs(za) + np.abs(zb))[None, :])
                    e_R = np.einsum('ki,ki->k', np.abs(Wf), noise)
                    ok &= np.all(np.isfinite(Wf), axis=1)
                    e_R = np.where(ok, e_R, np.inf)
                    ok &= (e_R <= lim) | (e_R <= e_E)
                fb = ~ok
                y = np.where(ok, yk, 0.0)
                bound += np.where(ok, e_R, e_E)
            else:
                bound += e_E
            if fb.any():
                y[fb] = self._fourier_eform(a.M, za, kw[fb], tau) @ r
                n_eform += int(fb.sum())
            term = np.exp(-1j * kw * (p.ta - self.t0)) * y
            out[1:] += term
        out[1:] /= T
        if not info:
            return out
        inf = dict(eform=n_eform, evaluations=n_eval,
                   error_bound=(float(bound.max()) / S if nk and S > 0 and method != 'resolvent'
                                else None), scale=S / T, parseval=None)
        if T == self.span:
            ac = self.mean_square(expr) - self.avg(expr) ** 2
            inf['parseval'] = 2.0 * float(np.sum(np.abs(out[1:]) ** 2)) / ac if ac > 0 else None
        return out, inf

    @staticmethod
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

    @staticmethod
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

    def harmonic_rms(self, expr, nmax, method='auto'):
        """rms value of harmonic k (k = 1..nmax) and the dc value (index 0); method as fourier()"""
        cf = self.fourier(expr, nmax, method=method)
        out = np.abs(cf) * math.sqrt(2.0)
        out[0] = abs(cf[0].real)
        return out

    # ------------------------------------------------------------------ events / states
    @property
    def sw_names(self):
        return [e.name for e in self.observations.switching_elements]

    def state(self, which='start'):
        x = self.x0 if which == 'start' else self.x1
        return dict(zip(self.observations.state_names, x.tolist()))

    def event_table(self, elements=None, kinds=None):
        """list of (t, kind, changes, {element: (v_before, i_before, v_after, i_after, di/dt)})"""
        names = self.sw_names
        rows = []
        for ev in self.events:
            if kinds is not None and ev['kind'] not in kinds:
                continue
            vals = {}
            if 'v_before' in ev:            # (a 'sliding' entry has the segment's span and lam range instead)
                for j, nm in enumerate(names):
                    if elements is None or nm in elements:
                        vals[nm] = (ev['v_before'][j], ev['i_before'][j], ev['v_after'][j],
                                    ev['i_after'][j], ev['didt_before'][j])
            rows.append((ev['t'], ev['kind'], ev['changes'], vals))
        return rows

    def switching(self, element):
        """events at which 'element' changed state: list of dicts with time, new state and
        v/i before/after, di/dt before (ZVS / turn-off current checks)."""
        if element not in self.sw_names:
            raise PWLError('%r is not a switch or diode (switches / diodes: %s)'
                           % (element, self.sw_names))
        j = self.sw_names.index(element)
        out = []
        for ev in self.events:
            for (nm, old, new) in ev['changes']:
                if nm == element:
                    d = dict(t=ev['t'], old=old, new=new, kind=ev['kind'],
                             v_before=ev['v_before'][j], i_before=ev['i_before'][j],
                             v_after=ev['v_after'][j], i_after=ev['i_after'][j],
                             didt_before=ev['didt_before'][j], dvdt_before=ev['dvdt_before'][j])
                    if 'qrr' in ev and element in ev['qrr']:
                        d.update(ev['qrr'][element])
                    out.append(d)
        return out

    def summary(self, exprs=()):
        lines = ['%s result: span %.6g s, %d pieces, %d events' % (self.kind, self.span,
                                                                    len(self.pieces),
                                                                    len(self.events))]
        for k, v in self.info.items():
            lines.append('  %s: %s' % (k, v))
        b = self.balance()
        lines.append('  P_in %.6g W, P_sink %.6g W, P_diss %.6g W, dE/T %.3g W, rel. residual %.2e'
                     % (b['P_in'], b['P_sink'], b['P_diss'], b['P_store'], b['rel']))
        for ex in exprs:
            lines.append('  %-16s avg %.6g  rms %.6g' % (ex, self.avg(ex), self.rms(ex)))
        return '\n'.join(lines)


_ENGINE_FOURIER_SOLVE = Result._fourier_solve    # compiled kernels replace only this solve, never a patched one


_EXTRA_SWITCHES = ('exact_peaks', 'refine_moments', 'refine_samples')


def _simulator_extras(sim):
    """{switch: bool} of a simulator (all on for clients without the options)."""
    options = getattr(sim, 'options', None)
    get = getattr(options, 'extras', None)
    return get() if get is not None else dict.fromkeys(_EXTRA_SWITCHES, True)


class _extras_scope(object):
    """Make the refinement switches of one Result the policy of the piece evaluations (record.EXTRAS)."""
    __slots__ = ('values', 'saved')

    def __init__(self, values):
        self.values = values

    def __enter__(self):
        self.saved = dict(_record.EXTRAS)
        _record.EXTRAS['refine_moments'] = bool(self.values.get('refine_moments', True))
        _record.EXTRAS['refine_samples'] = bool(self.values.get('refine_samples', True))
        return self

    def __exit__(self, *exc):
        _record.EXTRAS.update(self.saved)
        return False


def _scoped(method):
    import functools

    @functools.wraps(method)
    def scoped(self, *args, **kw):
        ex = self.extras
        if not ex:
            return method(self, *args, **kw)
        with _extras_scope(ex):
            return method(self, *args, **kw)
    return scoped


# Result queries that evaluate piece moments or output values under the Result's switches (lazy totals included)
for _name in ('__getattr__', 'integral', 'avg', 'integral_sq', 'mean_square', 'rms', 'integral_prod', 'power',
              'energy', 'losses', 'balance', 'wave', 'samples', 'integral_wave', 'split', 'flux', 'extrema',
              'value', 'peak', 'harmonic_rms', 'summary'):
    if _name in Result.__dict__:
        setattr(Result, _name, _scoped(Result.__dict__[_name]))
del _name

