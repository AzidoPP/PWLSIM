"""What a recorded run answers: the queries of a Result are sums and extrema over its pieces (record.RecordedPiece)."""
import itertools
import math
from collections import namedtuple
from functools import cached_property

import numpy as np

from . import validate as _V
from .config import ConfigurationView, _Dyn
from .constants import (CIRCUIT_SCALE_FLOOR, EVENT_RELATIVE_TOLERANCE, FOURIER_RELATIVE_TOLERANCE, INF,
                        NEAR_IDEAL_CURRENT_FRACTION, NEAR_IDEAL_NOISE_FACTOR)
from .errors import InputError
from .kernels import expm_e, near_ideal_knee, project_propagator
from .netlist import linear_coefficients
from .options import EXTRA_PROFILES
from .record import Expression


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


class MeshGrids(object):
    """The extrema meshes and their states per piece, kept for the peak queries of one Result (PeakSearch.grid);
    pickled empty"""

    def __init__(self):
        self.grids, self.nbytes = {}, 0

    def keep(self, piece, entry, size, budget):
        old = self.grids.pop(piece, None)
        if old is not None:
            self.nbytes -= old[1].nbytes + old[0].nbytes
        if self.nbytes + size <= budget:
            self.grids[piece] = entry
            self.nbytes += size

    def __reduce__(self):
        return (MeshGrids, ())


class PeakSearch:
    """What the pieces take from their Result for the extrema of an output: the propagator tables and states of a
    configuration (the steps two states share are composed once), the extrema mesh; roots, states: the work done"""

    def __init__(self, result):
        self.result, self.memo, self.roots, self.states = result, {}, 0, 0

    def tables(self, piece):
        return self.result._piece_tables(piece, self.memo)

    def state(self, piece, offset):
        self.states += 1
        return piece.state(offset, self.tables, self.memo)

    @staticmethod
    def mesh(piece):
        return _extrema_mesh(piece.duration, piece.configuration.eigenvalues)

    def grid(self, piece):
        """(mesh, states) of the extrema mesh of a piece, shared by the queries (C++ result.cpp mesh_grid): kept per
        piece while the grids of the Result stay within the propagation cache budget (cache_mb) of its simulator;
        under a canonical basis built per query each query composes its own"""
        d, _ = self.tables(piece)
        store = self.result._peak_grids
        kept = store.grids.get(piece)
        if kept is not None and kept[2] is d:
            return kept[:2]
        mesh = self.mesh(piece)
        states = np.stack([piece.za, *(self.state(piece, t) for t in mesh[1:-1]), piece.zb])
        if getattr(self.result.pieces, 'peak_basis', True) != 'per-query':
            store.keep(piece, (mesh, states, d), states.nbytes + mesh.nbytes, self.result.sim.options.cache_mb * 2.0 ** 20)
        return mesh, states


# of a Fourier query: the angular frequencies, the method, the error bound a coefficient may have
FourierIntegrals = namedtuple('FourierIntegrals', 'kw method limit')


class ObservationLayout:
    """Read-only port and energy layout for one generation of recorded samples."""
    def __init__(self, ports, energy, devices):
        (self.outputs, self.output_names, self.output_count, self.dimension, self.state_count,
         self.constant_column, self.state_names) = ports
        (self.state_elements, self.state_kinds, self.energy_weights, self.coupled_groups,
         self.coupled_inductors, self.state_indices, self.charge_capacitors, self.charge_energy) = energy
        (self.switching_elements, self.diodes, self.switch_count, self.diode_count,
         self.charge_indices, self.near_ideal_diodes, self.element_kinds) = devices
        # the ports whose int v i dt is the energy of an element (its own, every winding of a transformer): owner, rows
        ports = [(name, port) for name, kind in self.element_kinds.items() if kind != 'K'
                 for port in (self._windings(name) if kind == 'XF' else (name,))]
        self.port_elements = [name for name, _ in ports]
        self.port_voltages = np.array([self.outputs[port + '.v'] for _, port in ports], dtype=int)
        self.port_currents = np.array([self.outputs[port + '.i'] for _, port in ports], dtype=int)

    def _windings(self, name):
        return itertools.takewhile(lambda port: port + '.v' in self.outputs,
                                   ('%s.w%d' % (name, j) for j in itertools.count()))

    def coefficients(self, expression):
        return linear_coefficients(self.output_count, self.outputs, self.output_names, expression)


def canonical_basis(inputs, aid, memo):
    """Reconstruction basis of a configuration from its frozen inputs (PWLSIM_CANONICAL_PEAKS=1): fresh
    dyadic levels and ordered powers of the base chunk width, shared within one query's memo."""
    key = ('canonical_basis', aid)
    d = memo.get(key) if memo is not None else None
    if d is None:
        M, h, L, width, projection = inputs[aid][:5]
        d = _Dyn()
        d.h, d.L = h, L
        d.E = inputs[aid][5] if len(inputs[aid]) > 5 else project_propagator(expm_e(M, h, levels=L), projection)
        d.start_powers(width)
        d.powers(width)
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

    __slots__ = ('observations', 'diode_audit', 'canonical_store', '_peak_grids', '_peak_work', '__dict__', '__weakref__')

    backend = 'python'  # whose queries answer, or answered where this is a copy of the result of the C++ core

    start_state = None  # the run_state.RunState an orbit, or a run with start=, began from
    extras = None       # output extras of the recording simulator when not all on (options.py), else None ('full')

    def extras_in_force(self):
        """{switch: bool} under which this Result evaluates its quantities (recorded at recording time)."""
        return dict(self.extras or EXTRA_PROFILES['full'])

    def __init__(self, sim, rec, kind='transient', info=None):
        ex = sim.extras()
        if not all(ex.values()):
            self.extras = ex
        self.sim = sim
        circuit = rec.pieces.circuit
        self.diode_audit = rec.pieces.audit_scales, rec.pieces.near_ideal
        self.net = circuit.net
        self.observations = layout = circuit.observations
        self.kind = kind
        self.info = info or {}
        self.t0, self.t1 = rec.t0, rec.t_end
        self.span = self.t1 - self.t0
        self.T = circuit.period
        self.x0 = rec.z0[:layout.state_count].copy()
        self.x1 = rec.z1[:layout.state_count].copy()
        self.u = rec.z0[layout.state_count:].copy()
        self.key0, self.key1 = rec.key0, rec.key1
        self.gv0 = rec.gv0
        self.pieces, self.samples_raw, self.events = rec.pieces, rec.samples, rec.events
        self._peak_grids, self._peak_work = MeshGrids(), (0, 0)
        self.el_names = [e.name for e in circuit.elements if e.kind != 'K']

    # The totals of a record are computed at their first use, each in one vectorized pass over the pieces: the first
    # moments alone, and the second moments of the outputs with the energies of the elements (one factor per piece).
    @cached_property
    def _I1(self):
        """int y dt of every output"""
        extras = self.extras_in_force()
        return sum((p.integrals(extras) for p in self.pieces), np.zeros(self.observations.output_count))

    @cached_property
    def _products(self):
        """(int y^2 dt of every output, {element: int v i dt}, the energy it absorbs)"""
        layout, extras = self.observations, self.extras_in_force()
        squares = np.zeros(layout.output_count)
        energies = np.zeros(len(layout.port_elements))
        for p in self.pieces:
            own, ports = p.products(layout.port_voltages, layout.port_currents, extras)
            squares += own
            energies += ports
        elements = {}
        for name, energy in zip(layout.port_elements, energies):
            elements[name] = elements.get(name, 0.0) + energy
        return squares, elements

    _I2 = property(lambda self: self._products[0])

    @cached_property
    def _vi(self):
        return self._products[1]

    def code_stamp(self):
        """Return the package and execution identity used to produce this Result."""
        from .provenance import execution_stamp
        stamp = execution_stamp(self.sim, backend=self.backend,
                                extras=self.extras or EXTRA_PROFILES['full'])
        if self.extras:
            # a record evaluated without some output extras says so (how its peaks / rms were computed)
            off = ','.join(k for k, v in self.extras.items() if not v)
            stamp = (stamp + ';extras-off=' + off) if isinstance(stamp, str) else dict(stamp, extras=dict(self.extras))
        return stamp

    # ------------------------------------------------------------------ exact integrals
    def output_coefficients(self, expr):
        """Output row of an expression over the recorded outputs: (coefficients, constant), y = c . Y z + c0.
        The coefficients are a new array."""
        c, c0 = self._coef(expr)
        return np.array(c, dtype=float), c0

    def piece_configuration(self, piece):
        """Read-only realization (ConfigurationView) of the configuration a recorded piece belongs to; of a sliding piece
        the one with every surface on its first side."""
        return ConfigurationView(piece.configurations[0].alg)

    def state_at(self, piece, tau):
        """Exact state z = [x; u] at time piece.ta + tau inside a recorded piece (dyadic composition)."""
        tau = _V.real('Result.state_at', 'tau', tau, lo=0., hi=piece.tb - piece.ta)
        return np.array(piece.state(tau, lambda p: self._piece_tables(p, None)))

    def _coef(self, expr):
        if isinstance(expr, str) and expr in self.observations.outputs:
            c = np.zeros(self.observations.output_count)
            c[self.observations.outputs[expr]] = 1.0
            return c, 0.0
        return self.observations.coefficients(expr)

    def expression(self, expr):
        """The output expression as the pieces take it (record.Expression), evaluated with the output extras of this result."""
        return Expression(*self._coef(expr), self.observations.constant_column, self.extras_in_force())

    def integral(self, expr):
        """exact int y dt over the span"""
        if isinstance(expr, str) and expr in self.observations.outputs:
            return self._I1[self.observations.outputs[expr]]
        y = self.expression(expr)
        return math.fsum(piece.linear(y) for piece in self.pieces)

    def avg(self, expr):
        return self.integral(expr) / self.span

    def integral_sq(self, expr):
        """exact int y^2 dt"""
        if isinstance(expr, str) and expr in self.observations.outputs:
            return self._I2[self.observations.outputs[expr]]
        y = self.expression(expr)
        return sum(p.product(y) for p in self.pieces)

    def mean_square(self, expr):
        return self.integral_sq(expr) / self.span

    def rms(self, expr):
        return math.sqrt(max(self.mean_square(expr), 0.0))

    def integral_prod(self, ea, eb):
        """exact int ya*yb dt"""
        ya, yb = self.expression(ea), self.expression(eb)
        return sum(p.product(ya, yb) for p in self.pieces)

    def power(self, name):
        """average power absorbed by an element (passive sign convention), exact."""
        return self.energy(name) / self.span

    def energy(self, name):
        """energy absorbed by an element over the span (int v i dt), exact."""
        return self._vi[name]

    # ------------------------------------------------------------------ balance
    @staticmethod
    def _at_end(method, which):
        """whether a query named method reads the end of the span (which = 'end') or its start ('start')"""
        if which not in ('start', 'end'):
            _V.refuse('Result.' + method, 'which', which, "must be 'start' or 'end'")
        return which == 'end'

    def _stored_state(self, z, which):
        """the states whose energy stored_energy(z, which) reads"""
        at_end = self._at_end('stored_energy', which)
        if z is None:
            return self.x1 if at_end else self.x0
        x = _V.array('Result.stored_energy', 'z', z, ndim=1)
        if len(x) < self.observations.state_count:
            _V.refuse('Result.stored_energy', 'z', z, 'must have the %d states' % self.observations.state_count)
        return x[:self.observations.state_count]

    def stored_energy(self, z=None, which='end'):
        layout = self.observations
        x = self._stored_state(z, which)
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
        y = self.expression(expr)
        ts, ys, n_uniform = [np.zeros(0)], [np.zeros(0)], 0
        for (_, tt, Zs, ip) in self.samples_raw:
            ts.append(tt)
            ys.append(self.pieces[ip].values(y, tt - self.pieces[ip].ta, Zs))
            n_uniform += len(tt)
        for p in self.pieces if events else ():
            ts.append(np.array([p.ta, p.tb]))
            ys.append(p.values(y, np.array([0.0, p.duration]), np.array([p.za, p.zb])))
        t, y = np.concatenate(ts), np.concatenate(ys)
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
        y = self.expression(expr)
        before = np.cumsum([0.0] + [p.linear(y) for p in self.pieces])
        ts, ys = [np.zeros(0)], [np.zeros(0)]
        for (_, tt, _, ip) in self.samples_raw:
            ts.append(tt)
            ys.append(before[ip] + self.pieces[ip].partial(y, tt - self.pieces[ip].ta))
        return np.concatenate(ts), np.concatenate(ys)

    def split(self, name):
        """exact on-/off-state integrals of a switch or diode over the span:
        {'on': {t, int_i, int_i2, int_vi}, 'off': {...}} (int_vi = absorbed energy; for a diode
        on-state int_vi = vf int_i + ron int_i2).  Divide by res.span for averages."""
        j, outputs = self._switch(name), self.observations.outputs
        rv, ri = outputs[name + '.v'], outputs[name + '.i']
        out = {s: dict(t=0.0, int_i=0.0, int_i2=0.0, int_vi=0.0) for s in ('on', 'off')}
        for p in self.pieces:
            for configuration, *integrals in p.parts(rv, ri, self.extras_in_force()):
                o = out['on' if configuration.alg.key[j] else 'off']
                for quantity, value in zip(o, integrals):
                    o[quantity] += float(value)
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

    def _canonical_basis(self, inputs, a, aid):
        """Canonical basis of configuration a (PWLSIM_CANONICAL_PEAKS=1) and its chunk width. The live tables
        are used when they are the canonical ones by construction: same frozen M, step h and level count, at
        least the base width of ordered powers (rows 0..width-1 do not depend on later extension) - the same
        functions on the same operands as canonical_basis. Otherwise a fresh basis is built once and kept with this
        Result."""
        M, h, L, width = inputs[aid][:4]
        d = a.dyn
        if (d is not None and (len(inputs[aid]) <= 5 or d.E is inputs[aid][5])
                and d.h == h and d.L == L and d.width >= width
                and np.array_equal(a.M, M)):
            return d, width
        store = getattr(self, 'canonical_store', None)     # a slot: outside vars(result), pickled empty
        if store is None:
            store = self.canonical_store = CanonicalBases(float(self.sim.options.cache_mb) * 2.0 ** 20)
        return store.basis(inputs, aid), width

    def _piece_tables(self, p, memo):
        """(propagator tables, power width) that the states of piece p are composed with (OrdinaryPiece.state)"""
        a = p.configuration.alg
        inputs = getattr(self.pieces, 'peak_inputs', None)
        if inputs is not None:
            if getattr(self.pieces, 'peak_basis', True) == 'per-query':
                d = canonical_basis(inputs, p.aid, memo)
                return d, d.width
            return self._canonical_basis(inputs, a, p.aid)
        d = a.dyn
        if d is None:                       # dropped by the bounded cache: rebuild (identical)
            d = self.pieces.circuit.rebuild(a)
        return d, d.width

    def peak_work(self):
        """Work of the peak queries on this Result so far: {'roots': root solves (a bisection of the sampled method
        counts as one), 'states': states composed inside a piece}; deterministic counts for benchmarks."""
        return dict(zip(('roots', 'states'), self._peak_work))

    def peak(self, expr, ncand=3, exact=None):
        """Extrema from one-sided endpoints and stationary points of each flow.  exact=False (or the
        simulator's exact_peaks switch off): the sampled method, _peak_sampled."""
        ncand = _V.integer('Result.peak', 'ncand', ncand, lo=1, hi=_V.SAMPLE_COUNT_MAX)
        if exact is None:
            exact = self.extras_in_force()['exact_peaks']
        y, search = self.expression(expr), PeakSearch(self)
        found = {'min': INF, 'max': -INF, 't_min': None, 't_max': None}
        for t, value in self._peak_exact(y, search) if exact else self._peak_sampled(y, search, ncand):
            if value < found['min']:
                found['min'], found['t_min'] = float(value), float(t)
            if value > found['max']:
                found['max'], found['t_max'] = float(value), float(t)
        self._peak_work = self._peak_work[0] + search.roots, self._peak_work[1] + search.states
        return found

    def _peak_exact(self, y, search):
        for piece in self.pieces:
            search.memo.clear()
            offsets, values = piece.extrema(y, search)
            for i in (np.argmin(values), np.argmax(values)):
                yield piece.ta + offsets[i], values[i]

    def _peak_sampled(self, y, search, ncand):
        """sampled peak: the largest / smallest sampled values (uniform samples and both ends of every piece)
        are refined by bisection on the sign of the exact derivative between their neighbouring candidate
        times inside their pieces (ncand candidates per side).  Misses extrema between samples."""
        t, values, index = [], [], []
        blocks = [(ip, ts, Zs) for _, ts, Zs, ip in self.samples_raw]
        blocks += [(k, np.array([p.ta, p.tb]), np.stack([p.za, p.zb])) for k, p in enumerate(self.pieces)]
        for k, ts, Zs in blocks:
            p = self.pieces[k]
            t.append(ts)
            values.append(p.values(y, np.minimum(ts - p.ta, p.duration), Zs))
            index.append(np.full(len(ts), k))
        t, values, index = map(np.concatenate, (t, values, index))
        for sign in (1.0, -1.0):
            seen = set()
            for j in np.argsort(-sign * values, kind='stable')[:max(4 * ncand, 8)]:
                k = index[j]
                tag = (k, round(t[j] / max(self.span, 1e-300), 6))
                if tag in seen:
                    continue
                seen.add(tag)
                if len(seen) > ncand:
                    break
                yield t[j], values[j]
                p = self.pieces[k]
                ts = np.unique(np.concatenate([t[index == k], [p.ta, p.tb]]))
                ts = ts[(ts >= p.ta) & (ts <= p.tb)]
                at = np.searchsorted(ts, t[j])
                for lo, hi in ((ts[max(at - 1, 0)], t[j]), (t[j], ts[min(at + 1, len(ts) - 1)])):
                    top = p.sampled_extremum(y, sign, lo - p.ta, hi - p.ta, search) if hi > lo else None
                    if top is not None:
                        yield p.ta + top[0], top[1]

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
        rtol = _V.real('Result.audit', 'rtol', rtol, lo=0.0)
        layout = self.observations
        nsw, nd = layout.switch_count, layout.diode_count
        out = dict(ok=True, worst=0.0, v_excess=0.0, v_diode=None, v_t=None, i_negative=0.0,
                   i_diode=None, i_t=None, reverse_charge=0.0, reverse_diode=None)
        if nd == 0:
            return out
        names = [e.name for e in layout.diodes]
        sel = layout.charge_indices >= 0
        sv, near_ideal = self.diode_audit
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
        Ij, rev, fwd = np.zeros(nd), np.zeros(nd), np.zeros(nd)
        # what is audited, (times, states, readings of the diodes per configuration): the uniform samples and the start of
        # every piece (resolved configuration); the end state of a piece that ends in a state event lies just after the
        # crossing by construction and is not audited
        audited = [(tt, Zs, self.pieces[ip].diode_readings(tt - self.pieces[ip].ta, Zs))
                   for (_, tt, Zs, ip) in self.samples_raw if len(tt)]
        ends = []
        for p in self.pieces:
            for configuration, q in p.conduction() if any(c.conducting.any() for c in p.configurations) else ():
                on = configuration.conducting & ~sel             # reverse charge: diodes without stored charge only
                rev += np.where(on, np.maximum(-q, 0.0), 0.0)
                fwd += np.where(on, np.maximum(q, 0.0), 0.0)
            ends.append(p.diode_readings((0., p.duration), np.array([p.za, p.zb])))
            audited.append((np.array([p.ta]), p.za[None], [(configuration, values[:1]) for configuration, values in ends[-1]]))
        for configuration, values in itertools.chain(*ends, *(readings for _, _, readings in audited)):
            Ij = np.maximum(Ij, np.where(configuration.conducting, values.max(axis=0), 0.0))
        ni = layout.near_ideal_diodes & (Ij > 0.0) if near_ideal else np.zeros(nd, dtype=bool)
        ci = np.where(ni, NEAR_IDEAL_CURRENT_FRACTION * Ij, INF)

        def allow(S, c, scale):
            if c is None or not ni.any():
                return np.maximum(rtol * scale, band * S)
            return np.maximum(rtol * scale, 1e3 * near_ideal_knee(EVENT_RELATIVE_TOLERANCE * S, S, NEAR_IDEAL_NOISE_FACTOR, c))

        for ts, Z, readings in audited:
            for configuration, values in readings:
                a, on = configuration.alg, configuration.conducting
                tv = allow(np.abs(Z) @ a.Ydv_abs.T, None, Vs)        # off-diode voltages: classic allowance
                ti = allow(np.abs(Z) @ a.Ydi_abs.T, ci, Is)
                rec = np.zeros_like(values, dtype=bool)
                rec[:, sel] = Z[:, layout.charge_indices[sel]] > -tq
                v = np.where(on, -INF, values)
                i = np.where(on & ~rec, -values, -INF)
                k = np.unravel_index(int(np.argmax(v)), v.shape)
                if v[k] > out['v_excess']:
                    out.update(v_excess=float(v[k]), v_diode=names[k[1]], v_t=float(ts[k[0]]))
                k = np.unravel_index(int(np.argmax(i)), i.shape)
                if i[k] > out['i_negative']:
                    out.update(i_negative=float(i[k]), i_diode=names[k[1]], i_t=float(ts[k[0]]))
                out['worst'] = max(out['worst'], float(np.max(v / tv)), float(np.max(i / ti)))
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
        at_end = self._at_end('value', which)
        return self.pieces[-1 if at_end else 0].value(self.expression(expr), at_end)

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
                     error bound e_R = |w| (|R| + g (|M - jkw| |X| + |rhs| + |z_a| + |z_b|)) + g |r| |X|
                     with the adjoint solution w = (M - jkw)^-T r of the output row r, the residual R
                     and g = (N + 2) eps (large near an undamped mode at k w, and in stiff circuits);
          E-form     the complex E-form of the augmented matrix [[M - jkw, z_a], [0, 0]] (expm_e),
                     error bound e_E = 0.1 eps |M|_1 tau S_piece (rounding of the doubling chain,
                     measured against 60-digit references; S_piece = tau |r| (|z_a| + |z_b|) / 2).
        A configuration on tables from the exact stamps takes M and r from them, S_piece from the output itself
        (tau (|y_a| + |y_b|) / 2 + |int y|), and the doubling chain in pair arithmetic (precise.pair_transform): e_E
        is PAIR_UNIT |M - jkw| tau on the terms |r| |z| and the rounding of the result.
        The resolvent is used unless e_R > _FOURIER_RTOL S (S = sum of S_piece over the span: the
        coefficient scale) and e_E < e_R.
        method: 'auto' (default), 'resolvent' (no check, no fallback), 'eform' (every piece by the
        E-form; reference / verification).  info=True returns (c, info) with info: 'eform' (number
        of (piece, harmonic) evaluated by the E-form), 'evaluations' (all), 'error_bound' (max over
        k of the summed error bounds of the chosen representations, relative to S), 'scale' (S / T;
        the absolute bound of c_k is error_bound * scale), 'parseval' (sum_k 2 |c_k|^2 / AC mean
        square, <= 1 up to rounding; only for T = span)."""
        nmax, T = self._fourier_arguments(nmax, T, method)
        kw = np.arange(1, nmax + 1) * (2 * math.pi / T)
        y = self.expression(expr)
        out = np.zeros(nmax + 1, complex)
        out[0] = self.integral(expr) / T
        pieces = [p for p in self.pieces if p.duration > 0]
        S = float(sum(p.magnitude(y) for p in pieces))
        fourier = FourierIntegrals(kw, method, FOURIER_RELATIVE_TOLERANCE * S)
        bound, n_eform = np.zeros(nmax), 0
        for p in pieces if nmax else ():
            terms, error, eform = p.transform(y, fourier)
            out[1:] += np.exp(-1j * kw * (p.ta - self.t0)) * terms
            bound += error
            n_eform += eform
        out[1:] /= T
        if not info:
            return out
        inf = dict(eform=n_eform, evaluations=len(pieces) * nmax,
                   error_bound=(float(bound.max()) / S if nmax and S > 0 and method != 'resolvent'
                                else None), scale=S / T, parseval=None)
        if T == self.span:
            ac = self.mean_square(expr) - self.avg(expr) ** 2
            inf['parseval'] = 2.0 * float(np.sum(np.abs(out[1:]) ** 2)) / ac if ac > 0 else None
        return out, inf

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

    def _switch(self, name):
        """the index of a switch or diode in event-row order"""
        if name not in self.sw_names:
            raise InputError('%r is not a switch or diode (switches / diodes: %s)' % (name, self.sw_names))
        return self.sw_names.index(name)

    def state(self, which='start'):
        x = self.x1 if self._at_end('state', which) else self.x0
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
        j = self._switch(element)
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

    def _count(self):
        return len(self.pieces), len(self.events)

    def summary(self, exprs=()):
        lines = ['%s result: span %.6g s, %d pieces, %d events' % (self.kind, self.span, *self._count())]
        for k, v in self.info.items():
            lines.append('  %s: %s' % (k, v))
        b = self.balance()
        lines.append('  P_in %.6g W, P_sink %.6g W, P_diss %.6g W, dE/T %.3g W, rel. residual %.2e'
                     % (b['P_in'], b['P_sink'], b['P_diss'], b['P_store'], b['rel']))
        for ex in exprs:
            lines.append('  %-16s avg %.6g  rms %.6g' % (ex, self.avg(ex), self.rms(ex)))
        return '\n'.join(lines)
