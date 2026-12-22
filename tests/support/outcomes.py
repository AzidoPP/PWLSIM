"""The discrete outcome of a run or of a periodic solve, and its comparison.

Two computations of one problem (two backends, two code paths, a run and its replay, two builds) must give the same
discrete outcome exactly:

- a run: the events in order, each as its kind, what changed and what triggered it; the configuration of every recorded
  piece; the configuration, gate levels, pending gate actions and suppressed triggers at the end; the elements whose
  start values were moved onto a constraint
- a periodic orbit: all of the above for the recorded period, and the stability class with the class of each side, the
  number of periods, the attractor and the conserved families
- a refused problem: the class of the error and the circuit elements its message names

The order in which the changes of one instant are listed is not an outcome, nor is a piece without duration.
Continuous values (event times, states) are compared with a bar (`tests.support.bars`), work counters (iterations, runs,
configurations built) are reported by `work_of_orbit` and never judged here."""
import re

import numpy as np

from .bars import TOOL_RESOLUTION
from .numeric import finite_max


def _pairs(items):
    return tuple(sorted(tuple(str(v) for v in item) for item in items))


def _bits(values):
    return None if values is None else tuple(int(v) for v in values)


def event_signature(event):
    """(kind, sorted changes, sorted triggers) of one event"""
    return event['kind'], _pairs(event.get('changes', ())), _pairs(event.get('triggered', ()))


def events_signature(result):
    """the signatures of the events, in the order of the events"""
    return tuple(event_signature(e) for e in result.events)


def piece_keys(result):
    """the configuration key of every recorded piece that lasts, of a sliding segment its surfaces"""
    surfaces = {e['piece']: _pairs(e['surfaces']) for e in result.events if e['kind'] == 'sliding'}
    return tuple(surfaces[k] if getattr(p, 'sliding', False) else _bits(result.piece_configuration(p).key)
                 for k, p in enumerate(result.pieces) if p.tb > p.ta)


def end_signature(result):
    """(start key, end key, gate levels, pending (gate, level), suppressed triggers) of a recorded run"""
    return (_bits(result.key0), _bits(getattr(result, 'final_key', result.key1)),
            _bits(getattr(result, 'final_gv', None)),
            _pairs((gate, level) for _, gate, level in getattr(result, 'final_pending', ())),
            tuple(sorted(str(name) for name in getattr(result, 'final_suppress', ()))))


def orbit_signature(info):
    """stability class, class of each side, periods, attractor and conserved families of a periodic solve"""
    floquet = info.get('floquet') or {}
    attractor = info.get('attractor') or {}
    return (floquet.get('stability'), tuple(sorted(side['stability'] for side in floquet.get('sides', ()))),
            info.get('nper'), attractor.get('kind') if isinstance(attractor, dict) else str(attractor),
            floquet.get('held'), info.get('symmetry') not in (None, False))


def outcome(result):
    """the discrete outcome of a recorded run or orbit, as a dict of the parts compared"""
    info = getattr(result, 'info', None) or {}
    parts = dict(events=events_signature(result), pieces=piece_keys(result), end=end_signature(result))
    if 'floquet' in info:
        parts['orbit'] = orbit_signature(info)
    else:
        parts['start_jumps'] = tuple(sorted(str(name) for name, _ in info.get('start_jumps') or ()))
    return parts


def raw_outcome(raw, trigger_names, gate_names):
    """the discrete outcome of a run without a record (record=False, period_map, replay)"""
    return dict(key=_bits(raw['key']), start_key=_bits(raw.get('key_start')), gates=_bits(raw.get('gv')),
                events=int(raw.get('n_ev', 0)),
                pending=_pairs((gate_names[p[1]], p[2]) for p in raw.get('pending', ())),
                suppressed=tuple(sorted((trigger_names[f[1]], f[2]) for f in raw.get('suppress', ()))),
                start_jumps=tuple(sorted(str(name) for name, _ in raw.get('start_jumps') or ())),
                jac_bad=bool(raw.get('jac_bad')), jac_nonsmooth=bool(raw.get('jac_nonsmooth')))


def refusal(error, names=()):
    """the discrete outcome of a refused problem: the error class and which of `names` (elements, gates, triggers of
    the circuit) its message mentions, as such or as the element of a state or output ('<name>.<suffix>')"""
    words = set(re.findall(r"[^\s,;:()\[\]{}'\"=]+", str(error)))

    def mentioned(name):
        return name in words or any(word.startswith(name + '.') for word in words)
    return dict(error=type(error).__name__, names=tuple(sorted(str(n) for n in names if mentioned(str(n)))))


def times_of(result):
    return np.array([float(e['t']) for e in result.events])


def first_difference(a, b):
    """None when two outcomes are equal, otherwise one line naming the first part that differs, and for a sequence the
    first differing entry with the entry before it"""
    for part in list(a) + [k for k in b if k not in a]:
        x, y = a.get(part), b.get(part)
        if x == y:
            continue
        if part in ('events', 'pieces') and all(isinstance(v, (list, tuple)) for v in (x, y)):
            for k, (p, q) in enumerate(zip(x, y)):
                if p != q:
                    return '%s[%d]: %r against %r (after %r)' % (part, k, p, q, x[k - 1] if k else 'the start')
            k = min(len(x), len(y))
            return '%s: %d against %d entries, first extra one %r' % (part, len(x), len(y), (x if len(x) > k else y)[k])
        return '%s: %r against %r' % (part, x, y)
    return None


def assert_same_outcome(a, b, what='', rel=TOOL_RESOLUTION):
    """the discrete outcomes of two results are equal and their event times agree within rel of the span; returns the
    largest deviation of an event time relative to the span"""
    difference = first_difference(outcome(a), outcome(b))
    if difference:
        raise AssertionError('%s: %s' % (what, difference) if what else difference)
    if not a.events:
        return 0.0
    span = float(a.t1 - a.t0)
    worst = float(np.max(np.abs((times_of(a) - a.t0) - (times_of(b) - b.t0)))) / span
    if not worst <= rel:
        raise AssertionError('%s: event times differ by %.3g of the span > %.3g' % (what, worst, rel))
    return worst


def compare_backends(run, what='', rel=TOOL_RESOLUTION):
    """run(backend) -> result, or an error of the engine, on both backends: the same outcome or the same refusal.
    Returns {backend: result or error}."""
    import pwlsim
    got = {}
    for backend in ('python', 'cpp'):
        try:
            got[backend] = run(backend)
        except pwlsim.PWLError as error:
            got[backend] = error
    a, b = got['python'], got['cpp']
    if isinstance(a, Exception) or isinstance(b, Exception):
        if type(a) is not type(b):
            raise AssertionError('%s: python %s, cpp %s' % (what, _short(a), _short(b)))
        return got
    for backend, result in got.items():
        used = result.sim.backend_stats() if getattr(result, 'sim', None) is not None else None
        if used is not None and used.get('fallback'):
            raise AssertionError('%s: the %s run fell back: %r' % (what, backend, used['fallback']))
    assert_same_outcome(a, b, what, rel)
    return got


def assert_backends_kept(values, runs, rel):
    """For a suite that runs every case on one backend after the other: values {name: {backend: array}} agree within
    rel of the largest python magnitude, and runs {backend: [result, ...]}, both listed in one order, have the same
    outcome pair by pair with event times within rel of the span.  Returns (quantities compared, their largest
    relative difference)."""
    worst, count = 0.0, 0
    for name, by_backend in values.items():
        if len(by_backend) < 2:
            continue
        a, b = by_backend['python'], by_backend['cpp']
        difference = float(np.max(np.abs(a - b))) / max(float(np.max(np.abs(a))), 1e-300)
        assert difference <= rel, (name, difference, a, b)
        worst, count = finite_max(worst, difference), count + 1
    python, cpp = runs.get('python', []), runs.get('cpp', [])
    if python and cpp:
        assert len(python) == len(cpp), ('runs', len(python), len(cpp))
        for k, (a, b) in enumerate(zip(python, cpp)):
            assert_same_outcome(a, b, 'run %d' % k, rel)
    return count, worst


def _short(value):
    return '%s: %s' % (type(value).__name__, str(value)[:200]) if isinstance(value, Exception) else 'a result'


def work_of_orbit(info):
    """the path and the work of a periodic solve: compared between two builds as information, not as an outcome"""
    search = info.get('orbit_search') or {}
    return dict(iterations=info.get('iterations'), modes=tuple(info.get('modes', ())), route=search.get('route'),
                newton_steps=info.get('newton_steps'), fd_jacobians=info.get('fd_jacobians'),
                transient_periods=info.get('transient_periods'), configs=info.get('configs'),
                border=(search.get('border_candidates'), search.get('border_screened')))
