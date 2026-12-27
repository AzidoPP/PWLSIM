"""The Result over a record that the C++ core holds: its queries are the core's; the events, pieces and samples are read from it
at their first use, and a copy or pickle is the plain Result over them."""
import ctypes
import functools
import json
import weakref

import numpy as np

from . import validate as _V
from ._core import Status, number, pointer, raise_status
from .record import OrdinaryPiece, PieceConfiguration, PrecisePiece, RecordedCircuit, RecordedPeriod, SlidingPiece
from .result import MeshGrids, Result
from .sliding import SlidingMode

ORDINARY, STEPPED_ON_EXACT, PRECISE, SLIDING = range(4)     # kinds of pieces (pwl_result_pieces_meta)


class CoreRecord:
    """A record in the C++ core, released with the last reference to it."""

    def __init__(self, lib, handle):
        self.lib, self.handle = lib, handle
        weakref.finalize(self, lib.pwl_result_destroy, handle)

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


def _itself(result):
    return result


class CppResult(Result):
    __slots__ = ('_record', '_sizes', '_coefficients', '_cache')
    backend = 'cpp'

    def __init__(self, sim, lib, handle, kind='transient', info=None):
        self.sim = sim
        # the Python configuration-cache generation of the recorded circuit: pieces materialized later describe the
        # circuit as recorded, not the simulator after later parameter edits
        self._cache = sim._cache
        self._record = record = CoreRecord(lib, handle)
        self._coefficients = {}
        self._peak_grids = MeshGrids()
        self.net = net = sim.net
        self.observations = sim.compiled.observations
        self.kind = kind
        self.info = info or {}
        self.diode_audit = sim.recorded_audit_settings()
        self.t0, self.t1, self.span, self.T, *self._sizes = record.filled('meta', reals=4, integers=4)
        self.x0, self.x1, self.u = np.empty(net.n), np.empty(net.n), np.empty(net.m)
        key0, key1, gv0 = (np.empty(n, dtype=np.int32) for n in (net.nkey, net.nkey, len(net.gate_names)))
        record.call('states', self.x0, self.x1, self.u, key0, key1, gv0)
        self.key0, self.key1 = tuple(key0.tolist()), tuple(key1.tolist())
        if kind != 'transient':
            # periodic results carry key_start / final_key (periodic.py); a transient gets final_key
            # from CppEngine.transient, as the Python transient does
            self.key_start, self.final_key = self.key0, self.key1
        self.gv0 = gv0.astype(np.int8, copy=False)
        self.el_names = [e.name for e in sim.ckt.elements if e.kind != 'K']
        flags = lib.pwl_result_get_extras(handle)
        if flags != 7:
            self.extras = {'exact_peaks': bool(flags & 1), 'refine_moments': bool(flags & 2),
                           'refine_samples': bool(flags & 4)}

    def _coef(self, expr):
        """(coefficients, constant), those of a text kept"""
        known = self._coefficients.get(expr) if isinstance(expr, str) else None
        if known is None:
            c, c0 = super()._coef(expr)
            known = np.ascontiguousarray(c, dtype=np.float64), float(c0)
            if isinstance(expr, str):
                self._coefficients[expr] = known
        return known

    # ---------------------------------------------------------------- queries
    def integral(self, expr):
        return self._record.number('integral', *self._coef(expr))

    def integral_sq(self, expr):
        return self._record.number('integral_sq', *self._coef(expr))

    def integral_prod(self, ea, eb):
        return self._record.number('integral_prod', *self._coef(ea), *self._coef(eb))

    def energy(self, name):
        if name not in self.el_names:
            raise KeyError(name)
        return self._record.number('energy_element', name.encode('utf-8'))

    @functools.cached_property
    def _vi(self):
        energies = np.empty(len(self.el_names))
        self._record.call('energies', energies)
        return dict(zip(self.el_names, energies.tolist()))

    def wave(self, expr, events=True):
        pieces, _, _, rows = self._sizes
        t, y = np.empty((2, rows + (2 * pieces if events else 0)))
        self._record.call('wave', *self._coef(expr), int(events), t, y)
        return t, y

    def integral_wave(self, expr):
        t, y = np.empty((2, self._sizes[3]))
        self._record.call('integral_wave', *self._coef(expr), t, y)
        return t, y

    def value(self, expr, which='start'):
        at_end = self._at_end('value', which)
        return self._record.number('value', *self._coef(expr), int(at_end))

    def peak(self, expr, ncand=3, exact=None):
        ncand = _V.integer('Result.peak', 'ncand', ncand, lo=1, hi=_V.SAMPLE_COUNT_MAX)
        low, high, t_low, t_high, has_low, has_high = self._record.filled(
            'peak', *self._coef(expr), -1 if exact is None else int(bool(exact)), ncand, reals=4, integers=2)
        return {'min': low, 'max': high, 't_min': t_low if has_low else None, 't_max': t_high if has_high else None}

    def peak_work(self):
        counts = (ctypes.c_int64 * 2)()
        self._record.call('peak_work', counts)
        return dict(zip(('roots', 'states'), counts))

    def fourier(self, expr, nmax, T=None, method='auto', info=False):
        nmax, T = self._fourier_arguments(nmax, T, method)
        out = np.empty(nmax + 1, dtype=complex)
        bound, scale, parseval, eform, evaluations, has_bound, has_parseval = self._record.filled(
            'fourier', *self._coef(expr), nmax, T, ('auto', 'resolvent', 'eform').index(method), out.view(np.float64),
            reals=3, integers=4)
        if not info:
            return out
        return out, dict(eform=eform, evaluations=evaluations, error_bound=bound if has_bound else None, scale=scale,
                         parseval=parseval if has_parseval else None)

    def audit(self, rtol=1e-6):
        rtol = _V.real('Result.audit', 'rtol', rtol, lo=0.0)
        worst, v_excess, v_t, i_negative, i_t, reverse, ok, v_diode, i_diode, reverse_diode = self._record.filled(
            'audit', rtol, reals=6, integers=4)

        def name(j):
            return self.observations.diodes[j].name if j >= 0 else None
        return dict(ok=bool(ok), worst=worst, v_excess=v_excess, v_diode=name(v_diode), v_t=v_t if v_diode >= 0 else None,
                    i_negative=i_negative, i_diode=name(i_diode), i_t=i_t if i_diode >= 0 else None,
                    reverse_charge=reverse, reverse_diode=name(reverse_diode))

    def split(self, name):
        out = np.empty((2, 4))
        self._record.call('split', self._switch(name), out)
        return {state: dict(zip(('t', 'int_i', 'int_i2', 'int_vi'), row)) for state, row in zip(('on', 'off'), out.tolist())}

    def _count(self):
        return self._sizes[0], self._sizes[2]

    # ---------------------------------------------------------------- the record in Python
    @functools.cached_property
    def events(self):
        count, ports = self._sizes[2], self.observations.switch_count + self.observations.diode_count
        times, pieces = np.empty(count), np.empty(count, dtype=np.int32)
        names = ('v_before', 'i_before', 'v_after', 'i_after', 'didt_before', 'dvdt_before')
        values, text = np.empty((len(names), count, ports)), ctypes.c_char_p()
        self._record.call('events_data', times, pieces, *values, ctypes.byref(text))
        out = []
        for i, data in enumerate(json.loads(text.value.decode('utf-8'))):
            event = dict(t=float(times[i]), kind=data['k'], piece=int(pieces[i]),
                         changes=[(name, old, new) for name, old, new in data['c']], triggered=[tuple(x) for x in data['tr']])
            if data['k'] == 'sliding':
                # a sliding segment (python record._Rec.sliding): its span, surfaces and range of
                # every lam, no port values
                event.update(t_end=number(data['te']), surfaces=[tuple(x) for x in data['sf']],
                             lam_min=[number(x) for x in data['lmin']], lam_max=[number(x) for x in data['lmax']],
                             numeric=data['num'])
            else:
                event.update(zip(names, values[:, i]))
            if data['qrr']:
                event['qrr'] = {diode: dict(Qrr=number(charge), t_rr=number(time)) for diode, charge, time in data['qrr']}
            out.append(event)
        return out

    @functools.cached_property
    def pieces(self):
        """The pieces with their rows and matrices from the Python cache (record.RecordedPiece)."""
        call, cache, N = self._record.call, self._cache, self.observations.dimension
        count = self._sizes[0]
        kinds, keys = np.empty(count, dtype=np.int32), np.empty((count, self.net.nkey), dtype=np.int32)
        ta, tb, durations = np.empty((3, count))
        za, zb = np.empty((2, count, N))
        call('pieces_meta', kinds, ta, tb, durations, za, zb)
        call('piece_keys', keys)
        configurations = {}

        def configuration(key):
            key = tuple(key.tolist())
            if key not in configurations:
                configurations[key] = PieceConfiguration(len(configurations), cache.lookup(key), self.observations)
            return configurations[key]

        def piece(i, kind):
            interval = float(ta[i]), float(tb[i]), za[i], zb[i]
            if kind == SLIDING:
                k, period = ctypes.c_int32(), ctypes.c_double()
                call('sliding_mode', i, ctypes.byref(k), None, None, None, None)
                sides, guards = np.empty((1 << k.value, self.net.nkey), dtype=np.int32), np.empty((k.value, N))
                scale = np.empty(N)
                call('sliding_mode', i, None, sides, guards, scale, ctypes.byref(period))
                sides = [configuration(key) for key in sides]
                return SlidingPiece(sides, SlidingMode([c.alg.M for c in sides], guards, za[i], scale, period.value), *interval)
            of = configuration(keys[i])
            # the piece only carries the standard step h; the level / power tables of the configuration are built
            # on demand (RecordedCircuit.rebuild) by the few Python paths that compose states: for every
            # configuration of a record they would be a second copy of the core's propagators in the Python cache
            step = float(cache.base_step(of.alg))
            if kind == ORDINARY:
                return OrdinaryPiece(of, *interval, step)
            start, end, has_end = np.empty((2, N)), np.empty((2, N)), ctypes.c_int32()
            call('precise_ends', i, start, end, ctypes.byref(has_end))
            # the rows from the exact stamps are solved when a piece of the configuration is first queried in
            # pair arithmetic (kept with the configuration, _Alg.precise_flow)
            return PrecisePiece(of, *interval, step, functools.partial(of.alg.precise_flow, self.net, cache),
                                float(durations[i]), start, end if has_end.value else None, kind == PRECISE)
        pieces = RecordedPeriod(piece(i, kind) for i, kind in enumerate(kinds.tolist()))
        pieces.circuit = RecordedCircuit(self.net, self.T, self.net.ckt.elements, cache.propagate, self.observations,
                                         self.net.event_log_inputs())
        return pieces

    @functools.cached_property
    def samples_raw(self):
        _, blocks, _, rows = self._sizes
        owner, counts = np.empty((2, blocks), dtype=np.int32)
        times, states = np.empty(rows), np.empty((rows, self.observations.dimension))
        self._record.call('sample_meta', owner, counts)
        self._record.call('sample_grid', times, states)
        return [(self.pieces[ip].aid, times[stop - n:stop], states[stop - n:stop], ip)
                for ip, n, stop in zip(owner.tolist(), counts.tolist(), np.cumsum(counts).tolist())]

    def __reduce_ex__(self, protocol):
        copy = Result.__new__(Result)
        vars(copy).update(vars(self), backend=self.backend, pieces=self.pieces, samples_raw=self.samples_raw, events=self.events)
        copy.observations, copy.diode_audit, copy._peak_grids = self.observations, self.diode_audit, MeshGrids()
        copy._peak_work = tuple(self.peak_work().values())
        return _itself, (copy,)
