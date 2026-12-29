"""What a recorded run answers.  The core holds the record and answers every query about it; the pieces, samples and events are
read from it at their first use.  A record never changes, so copies of a Result share it; a pickle carries it as bytes, which
any process reads back into a record that gives the same answers."""
import ctypes
import json
import math
import threading
import warnings
import weakref
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from . import validate as _V
from ._core import Status, get_lib, number, pointer, raise_status
from .configuration import ConfigurationView
from .errors import InputError
from .netlist import linear_coefficients
from .options import EXTRA_SWITCHES
from .provenance import execution_stamp

PIECE_KINDS = 'ordinary', 'stepped', 'precise', 'sliding'       # c_api.h, pwl_result_pieces_meta


class CoreRecord:
    """A record in the C++ core, released with the last reference to it."""

    def __init__(self, handle):
        self._hold(handle)

    def _hold(self, handle):
        self.lib, self.handle = get_lib(), handle
        weakref.finalize(self, self.lib.pwl_result_destroy, handle)

    def __deepcopy__(self, memo):
        return self

    def __reduce__(self):
        size = ctypes.c_int64()
        self.call('save', None, ctypes.byref(size))
        saved = ctypes.create_string_buffer(size.value)
        self.call('save', saved, ctypes.byref(size))
        return SavedRecord, (saved.raw,)

    def call(self, query, *arguments):
        """pwl_result_<query> of the record, arrays handed over as pointers; an error it reports is raised"""
        status = getattr(self.lib, 'pwl_result_' + query)(
            self.handle, *(pointer(a) if isinstance(a, np.ndarray) else a for a in arguments))
        if status != Status.OK:
            raise_status(status, self.lib.pwl_result_last_error(self.handle).decode('utf-8', errors='replace'), {})

    def number(self, query, *arguments):
        value = ctypes.c_double()
        self.call(query, *arguments, ctypes.byref(value))
        return value.value

    def filled(self, query, *arguments, reals=0, integers=0):
        """the last arguments of a query, that many doubles and int32, as it fills them"""
        out = [ctypes.c_double() for _ in range(reals)] + [ctypes.c_int32() for _ in range(integers)]
        self.call(query, *arguments, *map(ctypes.byref, out))
        return [x.value for x in out]


class SavedRecord(CoreRecord):
    """A record from its bytes, read by the core at the first query."""

    def __init__(self, saved):
        self._saved = saved
        self._reading = threading.Lock()

    def __getattr__(self, name):
        if name not in ('lib', 'handle'):
            raise AttributeError(name)
        with self._reading:
            if self._saved is not None:             # else another thread has read it meanwhile
                lib, handle = get_lib(), ctypes.c_void_p()
                status = lib.pwl_result_load(self._saved, len(self._saved), ctypes.byref(handle))
                if status != Status.OK:
                    raise_status(status, lib.pwl_last_error_message().decode('utf-8', errors='replace'), {})
                self._hold(handle.value)
                self._saved = None
        return self.__dict__[name]

    def __reduce__(self):
        return super().__reduce__() if self._saved is None else (SavedRecord, (self._saved,))


@dataclass(frozen=True, eq=False)
class Piece:
    """One recorded interval [ta, tb]: a run of the circuit in one configuration, or a segment on which it slides along k
    switching surfaces and 2^k configurations alternate (bit i of the index: surface i on its second side).

    index     its place in Result.pieces
    kind      the arithmetic it was propagated in: 'ordinary' binary64, 'stepped' binary64 on tables from the exact resistor
              stamps, 'precise' the precise flow; 'sliding'
    keys      the configuration keys, one or 2^k; key: the first
    duration  its length (of a pulse shorter than the resolution of the clock more than tb - ta)
    za, zb    the state z = [x; u] at both ends"""
    index: int
    kind: str
    keys: tuple
    ta: float
    tb: float
    duration: float
    za: np.ndarray
    zb: np.ndarray

    @property
    def key(self):
        return self.keys[0]

    @property
    def sliding(self):
        return self.kind == 'sliding'


class ObservationLayout:
    """Names and indices of the outputs, states and devices of one compiled network."""
    def __init__(self, ports, energy, devices):
        self.outputs, self.output_names, self.output_count, self.dimension, self.state_count, self.state_names = ports
        (self.state_elements, self.state_kinds, self.energy_weights, self.coupled_groups,
         self.coupled_inductors, self.state_indices, self.charge_capacitors, self.charge_energy) = energy
        self.switching_elements, self.diodes, self.element_kinds = devices

    def coefficients(self, expression):
        return linear_coefficients(self.output_count, self.outputs, self.output_names, expression)


class Result:
    """simulation result over [t0, t1] (one period for steady_state).

    y-expressions: output names 'R1.i', 'C3.v', 'T1.w1.i', 'D2.q', 'v(node)' or linear
    combinations 'L1.i - 0.5*L2.i', dicts {name: coef}.
    Exact (Gramian) quantities: avg, rms, integral, mean_square, power, losses, balance, fourier.
    Sampled: wave (uniform samples plus both sides of every event), integral_wave."""

    start_state = None  # the run_state.RunState an orbit, or a run with start=, began from
    extras = None       # output extras of the recording simulator when not all on (options.py), else None ('full')

    def __init__(self, sim, handle, kind, info):
        self.sim = sim
        self.net = net = sim.net
        self.observations = sim.compiled.observations
        self.kind = kind
        self.info = info
        self._record = record = CoreRecord(handle)
        self._coefficients, self._views = {}, {}
        self.t0, self.t1, self.span, self.T, *self._sizes = record.filled('meta', reals=4, integers=4)
        self.x0, self.x1, self.u = np.empty(net.n), np.empty(net.n), np.empty(net.m)
        key0, key1, gv0 = (np.empty(n, dtype=np.int32) for n in (net.nkey, net.nkey, len(net.gate_names)))
        record.call('states', self.x0, self.x1, self.u, key0, key1, gv0)
        self.key0, self.key1 = tuple(key0.tolist()), tuple(key1.tolist())
        self.gv0 = gv0.astype(np.int8)
        self.el_names = [name for name, element in self.observations.element_kinds.items() if element != 'K']
        flags = record.lib.pwl_result_get_extras(record.handle)
        if flags != (1 << len(EXTRA_SWITCHES)) - 1:
            self.extras = {name: bool(flags >> bit & 1) for bit, name in enumerate(EXTRA_SWITCHES)}

    def __getstate__(self):
        """what is read from the record again is left out"""
        return dict({name: value for name, value in vars(self).items()
                     if name not in ('events', 'pieces', 'samples_raw', '_vi', '_joint')}, _coefficients={}, _views={})

    def extras_in_force(self):
        """{switch: bool} under which this Result evaluates its quantities (recorded at recording time)."""
        return dict(self.extras or dict.fromkeys(EXTRA_SWITCHES, True))

    def code_stamp(self):
        """Return the package and execution identity used to produce this Result."""
        return execution_stamp(self.sim, extras=self.extras_in_force())

    # ------------------------------------------------------------------ outputs
    def _coef(self, expr):
        """(coefficients, constant), those of a text kept"""
        known = self._coefficients.get(expr) if isinstance(expr, str) else None
        if known is None:
            c, c0 = self.observations.coefficients(expr)
            known = np.ascontiguousarray(c, dtype=np.float64), float(c0)
            if isinstance(expr, str):
                self._coefficients[expr] = known
        return known

    def output_coefficients(self, expr):
        """Output row of an expression over the recorded outputs: (coefficients, constant), y = c . Y z + c0.
        The coefficients are a new array."""
        c, c0 = self._coef(expr)
        return c.copy(), c0

    # ------------------------------------------------------------------ the record in Python
    @cached_property
    def pieces(self):
        """the recorded intervals in the order of time (Piece)"""
        call, count, N = self._record.call, self._sizes[0], self.observations.dimension
        kinds, keys = np.empty(count, dtype=np.int32), np.empty((count, self.net.nkey), dtype=np.int32)
        ta, tb, durations = np.empty((3, count))
        za, zb = np.empty((2, count, N))
        call('pieces_meta', kinds, ta, tb, durations, za, zb)
        call('piece_keys', keys)
        za.flags.writeable = zb.flags.writeable = False
        out = []
        for i, (kind, key) in enumerate(zip(kinds.tolist(), map(tuple, keys.tolist()))):
            sides = (key,)
            if PIECE_KINDS[kind] == 'sliding':
                k = ctypes.c_int32()
                call('sliding_keys', i, ctypes.byref(k), None)
                sides = np.empty((1 << k.value, self.net.nkey), dtype=np.int32)
                call('sliding_keys', i, ctypes.byref(k), sides)
                sides = tuple(map(tuple, sides.tolist()))
            out.append(Piece(i, PIECE_KINDS[kind], sides, float(ta[i]), float(tb[i]), float(durations[i]), za[i], zb[i]))
        return out

    @cached_property
    def samples_raw(self):
        """the uniform samples as recorded, [(index of the piece, times, states)]"""
        _, blocks, _, rows = self._sizes
        owner, counts = np.empty((2, blocks), dtype=np.int32)
        times, states = np.empty(rows), np.empty((rows, self.observations.dimension))
        self._record.call('sample_meta', owner, counts)
        self._record.call('sample_grid', times, states)
        return [(ip, times[stop - n:stop], states[stop - n:stop])
                for ip, n, stop in zip(owner.tolist(), counts.tolist(), np.cumsum(counts).tolist())]

    @cached_property
    def events(self):
        count, ports = self._sizes[2], len(self.observations.switching_elements)
        times, pieces = np.empty(count), np.empty(count, dtype=np.int32)
        names = ('v_before', 'i_before', 'v_after', 'i_after', 'didt_before', 'dvdt_before')
        values, text = np.empty((len(names), count, ports)), ctypes.c_char_p()
        self._record.call('events_data', times, pieces, *values, ctypes.byref(text))
        out = []
        for i, data in enumerate(json.loads(text.value.decode('utf-8'))):
            event = dict(t=float(times[i]), kind=data['k'], piece=int(pieces[i]),
                         changes=[(name, old, new) for name, old, new in data['c']], triggered=[tuple(x) for x in data['tr']])
            if data['k'] == 'sliding':
                # a sliding segment: its end, surfaces and range of every lam, no port values
                event.update(t_end=number(data['te']), surfaces=[tuple(x) for x in data['sf']],
                             lam_min=[number(x) for x in data['lmin']], lam_max=[number(x) for x in data['lmax']],
                             numeric=data['num'])
            else:
                event.update(zip(names, values[:, i]))
            if data['qrr']:
                event['qrr'] = {diode: dict(Qrr=number(charge), t_rr=number(time)) for diode, charge, time in data['qrr']}
            out.append(event)
        return out

    def piece_configuration(self, piece, side=0):
        """Read-only realization (ConfigurationView) of the configuration a recorded piece belongs to, as it was recorded; of a
        sliding piece that of keys[side]."""
        key = piece.keys[side]
        if key not in self._views:
            self._views[key] = ConfigurationView(
                self.net, key, lambda out: self._record.call('configuration', piece.index, side, out))
        return self._views[key]

    def state_at(self, piece, tau):
        """Exact state z = [x; u] at time piece.ta + tau inside a recorded piece, 0 <= tau <= piece.duration; of an array of
        times a row per time."""
        if np.ndim(tau) == 0:
            offsets = np.array([_V.real('Result.state_at', 'tau', tau, lo=0., hi=piece.duration)])
        else:
            offsets = _V.array('Result.state_at', 'tau', tau, ndim=1)
            if offsets.size and not (offsets.min() >= 0. and offsets.max() <= piece.duration):
                _V.refuse('Result.state_at', 'tau', tau, 'must lie in [0, %r]' % piece.duration)
        states = np.empty((len(offsets), self.observations.dimension))
        self._record.call('piece_states', piece.index, offsets, len(offsets), states)
        return states if np.ndim(tau) else states[0]

    def values_at(self, piece, expr, tau, states=None):
        """The output at an array of times piece.ta + tau inside a recorded piece.  states: state_at(piece, tau), where the
        caller has them (for several outputs at the same times)."""
        states = self.state_at(piece, np.atleast_1d(tau)) if states is None else np.ascontiguousarray(states, dtype=np.float64)
        offsets = np.ascontiguousarray(np.atleast_1d(tau), dtype=np.float64)
        out = np.empty(len(offsets))
        self._record.call('piece_values', piece.index, *self._coef(expr), offsets, states, len(offsets), out)
        return out

    # ------------------------------------------------------------------ exact integrals
    def integral(self, expr):
        """exact int y dt over the span"""
        return self._record.number('integral', *self._coef(expr))

    def avg(self, expr):
        return self.integral(expr) / self.span

    @cached_property
    def _joint(self):
        """[(piece, what its state gives of every output in the configuration of each side)] of the segments in which several
        comparators slide at once, at the start and the end of each"""
        if len(self.sim.triggers) < 4:                      # a comparator has two
            return []
        numbers = [e['piece'] for e in self.events if e['kind'] == 'sliding' and len(e['surfaces']) > 1]
        return [(piece, np.array([self.piece_configuration(piece, side).Y @ z for side in range(len(piece.keys))]))
                for piece in (self.pieces[n] for n in numbers) for z in (piece.za, piece.zb)]

    def _warn_joint(self, what, a, b):
        """warn where the integral of the product of the outputs with the coefficients a and b is not determined: two comparators
        slide at once and each switches one of the two outputs, whose product then depends on the phase between them"""
        for piece, sides in self._joint:
            ya, yb = sides @ a, sides @ b
            surfaces = [1 << i for i in range(len(sides).bit_length() - 1)]
            da, db = (np.array([y[s] - y[0] for s in surfaces]) for y in (ya, yb))
            joint = np.outer(da, db) + np.outer(db, da)
            np.fill_diagonal(joint, 0.0)
            if np.max(np.abs(joint)) > 1e-9 * np.max(np.abs(ya)) * np.max(np.abs(yb)):
                warnings.warn(
                    'Result: %s is switched by several comparators that slide at once (from t = %.6g s): its value depends on '
                    'the phase between their switchings, which the sliding limit does not determine, and is that of independent '
                    'switchings; states, averages and the power of constant sources do not depend on it' % (what, piece.ta),
                    stacklevel=4)
                return

    def integral_sq(self, expr):
        """exact int y^2 dt"""
        coefficients, constant = self._coef(expr)
        self._warn_joint('the mean square of %s' % (expr,), coefficients, coefficients)
        return self._record.number('integral_sq', coefficients, constant)

    def mean_square(self, expr):
        return self.integral_sq(expr) / self.span

    def rms(self, expr):
        return math.sqrt(max(self.mean_square(expr), 0.0))

    def integral_prod(self, ea, eb):
        """exact int ya*yb dt"""
        a, b = self._coef(ea), self._coef(eb)
        self._warn_joint('the product of %s and %s' % (ea, eb), a[0], b[0])
        return self._record.number('integral_prod', *a, *b)

    def power(self, name):
        """average power absorbed by an element (passive sign convention), exact."""
        return self.energy(name) / self.span

    def energy(self, name):
        """energy absorbed by an element over the span (int v i dt), exact."""
        if name not in self.el_names:
            raise KeyError(name)
        self._warn_energy(name)
        return self._record.number('energy_element', name.encode('utf-8'))

    def _warn_energy(self, name):
        if self._joint and self.observations.element_kinds[name] in ('R', 'SW', 'D', 'V', 'I'):
            self._warn_joint('the energy of %s' % name, self._coef(name + '.v')[0], self._coef(name + '.i')[0])

    @cached_property
    def _vi(self):
        """{element: int v i dt, the energy it absorbs}"""
        energies = np.empty(len(self.el_names))
        self._record.call('energies', energies)
        for name in self.el_names if self._joint else ():
            self._warn_energy(name)
        return dict(zip(self.el_names, energies.tolist()))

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
        pieces, _, _, rows = self._sizes
        t, y = np.empty((2, rows + (2 * pieces if events else 0)))
        self._record.call('wave', *self._coef(expr), int(events), t, y)
        return t, y

    def samples(self, expr):
        """uniform samples only (t, y)"""
        return self.wave(expr, events=False)

    def integral_wave(self, expr):
        """exact cumulative integral int_t0^t y dt at the uniform sample times."""
        t, y = np.empty((2, self._sizes[3]))
        self._record.call('integral_wave', *self._coef(expr), t, y)
        return t, y

    def split(self, name):
        """exact on-/off-state integrals of a switch or diode over the span:
        {'on': {t, int_i, int_i2, int_vi}, 'off': {...}} (int_vi = absorbed energy; for a diode
        on-state int_vi = vf int_i + ron int_i2).  Divide by res.span for averages."""
        out = np.empty((2, 4))
        self._record.call('split', self._switch(name), out)
        return {state: dict(zip(('t', 'int_i', 'int_i2', 'int_vi'), row)) for state, row in zip(('on', 'off'), out.tolist())}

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

    def value(self, expr, which='start'):
        """value of an output at the start (t0+) or end (t1-) of the span; which: 'start' or 'end'"""
        at_end = self._at_end('value', which)
        return self._record.number('value', *self._coef(expr), int(at_end))

    def peak(self, expr, ncand=3, exact=None):
        """Extrema from one-sided endpoints and stationary points of each flow.  exact=False (or the
        simulator's exact_peaks switch off): the largest and smallest sampled values (uniform samples and both ends of every
        piece), ncand candidates per side refined by bisection on the sign of the exact derivative between their neighbouring
        sample times; extrema between samples can be missed."""
        ncand = _V.integer('Result.peak', 'ncand', ncand, lo=1, hi=_V.SAMPLE_COUNT_MAX)
        low, high, t_low, t_high, has_low, has_high = self._record.filled(
            'peak', *self._coef(expr), -1 if exact is None else int(bool(exact)), ncand, reals=4, integers=2)
        return {'min': low, 'max': high, 't_min': t_low if has_low else None, 't_max': t_high if has_high else None}

    def extrema(self, expr):
        """exact (min, max) of an output expression (see peak())"""
        pk = self.peak(expr)
        return pk['min'], pk['max']

    def peak_work(self):
        """Work of the peak queries on this Result so far: {'roots': root solves (a bisection of the sampled method
        counts as one), 'states': states composed inside a piece}; deterministic counts for benchmarks."""
        counts = (ctypes.c_int64 * 2)()
        self._record.call('peak_work', counts)
        return dict(zip(('roots', 'states'), counts))

    def audit(self, rtol=1e-6):
        """complementarity audit of the recorded solution on the uniform samples and at the start
        of every piece: off diodes must satisfy v_ak <= vf, conducting diodes (not in reverse
        recovery) i >= 0.  Allowed: rtol of the circuit voltage / current scale or 10x the
        engine's event-detection band (1e-7 of the sum of the absolute terms of the diode
        voltage / current expression; for the current of a conducting near-ideal diode 1e3 x
        the reduced event tolerance of the near-ideal knees (docs/reference.md, `_NI_KG`), with the diode's largest on-state current over
        the record as its scale), whichever is larger.  reverse_charge = largest charge conducted in
        the reverse direction by a conducting diode without stored charge (sum of the negative exact
        integrals of its current over its 'on' pieces), relative to the charge it conducts forward; none where it is within
        what 1e-8 of the circuit's current scale carries over the record (a diode at rest)
        (an ideal PWL diode turns off at i = 0; above 1e-6 the audit fails: a turn-off was missed).
        Returns dict(ok, worst (violation / allowed), v_excess, v_diode, v_t, i_negative, i_diode,
        i_t, reverse_charge, reverse_diode)."""
        rtol = _V.real('Result.audit', 'rtol', rtol, lo=0.0)
        worst, v_excess, v_t, i_negative, i_t, reverse, ok, v_diode, i_diode, reverse_diode = self._record.filled(
            'audit', rtol, reals=6, integers=4)

        def name(j):
            return self.observations.diodes[j].name if j >= 0 else None
        return dict(ok=bool(ok), worst=worst, v_excess=v_excess, v_diode=name(v_diode), v_t=v_t if v_diode >= 0 else None,
                    i_negative=i_negative, i_diode=name(i_diode), i_t=i_t if i_diode >= 0 else None,
                    reverse_charge=reverse, reverse_diode=name(reverse_diode))

    # ------------------------------------------------------------------ harmonics
    def fourier(self, expr, nmax, T=None, method='auto', info=False):
        """exact complex Fourier coefficients c_k = (1/T) int y e^{-j k w t} dt, k = 0..nmax
        (w = 2 pi / T, T = span by default).  Per piece and harmonic two exact representations:
          resolvent  X = int_0^tau e^{(M - jkw) s} ds z_a = (M - jkw)^{-1} (e^{-jkw tau} z_b - z_a),
                     error bound e_R = |w| (|R| + g (|M - jkw| |X| + |rhs| + |z_a| + |z_b|) + p s) + g |r| |X|
                     with the adjoint solution w = (M - jkw)^-T r of the output row r, the residual R,
                     g = (N + 2) eps and the phase error p s of the end state (large near an undamped mode
                     at k w, and in stiff circuits);
          E-form     the complex E-form of the augmented matrix [[M - jkw, z_a], [0, 0]] (expm_e),
                     error bound e_E = (eps (0.1 (|M|_1 + k w) tau + N + 2) + p) S_piece (rounding of the
                     doubling chain, measured against 60-digit references, and of the sum over the states).
        s is the size of a state over the piece, the larger of (|z_a| + |z_b|) / 2 and its rms (a state can vanish at
        both ends), S_piece = tau |r| s, and p = 2 eps omega tau with the fastest oscillation omega: the rounding of
        the storage values in M turns the phase.
        A configuration on tables from the exact stamps takes M and r from them, S_piece from the output itself
        (tau times the larger of (|y_a| + |y_b|) / 2 and the rms of y), and the doubling chain in pair arithmetic: e_E
        is PAIR_UNIT |M - jkw| tau on the terms tau |r| s, and (eps + p) S_piece.
        The resolvent is used unless e_R > _FOURIER_RTOL S (S = sum of S_piece over the span: the
        coefficient scale) and e_E < e_R.
        method: 'auto' (default), 'resolvent' (no check, no fallback), 'eform' (every piece by the
        E-form; reference / verification).  info=True returns (c, info) with info: 'eform' (number
        of (piece, harmonic) evaluated by the E-form), 'evaluations' (all), 'error_bound' (max over
        k of the summed error bounds of the chosen representations, relative to S), 'scale' (S / T;
        the absolute bound of c_k is error_bound * scale), 'parseval' (sum_k 2 |c_k|^2 / AC mean
        square, <= 1 up to rounding; only for T = span)."""
        nmax = _V.integer('Result.fourier', 'nmax', nmax, lo=0, hi=_V.SAMPLE_COUNT_MAX - 1)
        period = _V.real('Result.fourier', 'T', self.span if T is None else T, lo=0., lo_open=True)
        if method not in ('auto', 'resolvent', 'eform'):
            _V.refuse('Result.fourier', 'method', method, "must be 'auto', 'resolvent' or 'eform'")
        out = np.empty(nmax + 1, dtype=complex)
        bound, scale, parseval, eform, evaluations, has_bound, has_parseval = self._record.filled(
            'fourier', *self._coef(expr), nmax, period, ('auto', 'resolvent', 'eform').index(method), out.view(np.float64),
            reals=3, integers=4)
        if not info:
            return out
        return out, dict(eform=eform, evaluations=evaluations, error_bound=bound if has_bound else None, scale=scale,
                         parseval=parseval if has_parseval else None)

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

    def summary(self, exprs=()):
        lines = ['%s result: span %.6g s, %d pieces, %d events' % (self.kind, self.span, self._sizes[0], self._sizes[2])]
        for k, v in self.info.items():
            lines.append('  %s: %s' % (k, v))
        b = self.balance()
        lines.append('  P_in %.6g W, P_sink %.6g W, P_diss %.6g W, dE/T %.3g W, rel. residual %.2e'
                     % (b['P_in'], b['P_sink'], b['P_diss'], b['P_store'], b['rel']))
        for ex in exprs:
            lines.append('  %-16s avg %.6g  rms %.6g' % (ex, self.avg(ex), self.rms(ex)))
        return '\n'.join(lines)
