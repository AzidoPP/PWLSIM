"""Outcomes of a fixed set of cases of one engine build, and the comparison of another build with them.

  python -B -m tools.golden record [--out FILE]                       run every case, write the record
  python -B -m tools.golden check  [--against FILE] [--backend B]     run the cases again, compare with the record
  python -B -m tools.golden diff A B                                  compare two records
  python -B -m tools.golden list                                      the cases
  (record and check: --only PATTERN, --jobs N (default: by the free cores and memory, at most 6); check also
  --backend cpp|python|both)

This is a change detector between two builds, not a reference of correctness: the record holds what the recorded build
does, right or wrong, on one platform.  It is not part of the source tree: local/golden/<platform>.json.gz by default,
written by `record` alone.  Correctness is judged by the suites, which compare with closed forms and independent tools.

Per case (tests/support/golden_cases.py) and backend the record holds one entry per outermost engine call: the discrete
outcome (tests/support/outcomes.py: events, configurations, end data, orbit class, or the refusal with the elements it
names), the backend that ran and the reasons of a fallback, the event times relative to the span, the start and end
state, the mean and rms of every state, the balance, the energy of the state jumps, the due times of pending actions, the
Floquet multipliers, a Jacobian and its validity where the call returns one, and the work counters.

`check` and `diff` judge the outcome exactly and the times and values within tests/support/bars.TOOL_RESOLUTION of
their scale (a state: its largest value or rms, at least 1e-3 of the largest state of its kind and 1e-6 of the largest
of all).  The largest deviation of every case is printed: about 1e-12 is a change of rounding, 1e-7 a change of the
computation.  Work counters that change are printed, not judged.  The exit code is 1 on any difference, and on a case
whose process ends or that runs far longer than in the record.

Left out are cases whose outcome rounding decides: a contact that grazes its threshold (tests/repro/grazing_clamp.py),
the scan of states inside the band of a threshold, a crossing half a time tolerance after another instant and a loop of
two ideal diodes at zero current (test_instant_lcp band_gap, grazing_tank, window_cycle, inductor_diode_loop), a diode
current that decays to zero without crossing it (the pump of test_line_search_norm), a grazing orbit (the seeds of
test_orbit_border), the start on an unstable orbit (test_orbit_choice), and binary64 tables that miss the event tolerance
(bench stiff_doubler_esr_fast)."""
import os

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse  # noqa: E402
import contextlib  # noqa: E402
import fnmatch  # noqa: E402
import functools  # noqa: E402
import gzip  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402

from tests.support import outcomes  # noqa: E402
from tests.support.bars import TOOL_RESOLUTION  # noqa: E402
from tests.support.golden_cases import BOTH, CASES  # noqa: E402
from tests.support.machine import default_jobs  # noqa: E402
from tests.support.paths import REPO  # noqa: E402
from tests.support.workers import run_each  # noqa: E402

SCALE_FLOOR = 1e-3          # of the largest state of its kind: the scale of a state that stays near zero
ZERO_FLOOR = 1e-6           # of the largest state: the scale of a kind whose states are all zero up to rounding
LIMIT = 1800.0              # seconds of a case without a stored duration
SHORTEST_LIMIT = 180.0      # of one with it: at least this, 20 stored durations otherwise
STATS = ('n_runs', 'n_events', 'n_alg', 'n_dyn', 'near_ideal')
CALLS = ('transient', 'steady_state', 'steady_state_autonomous', 'period_map', 'replay')


def default_file():
    from tools.bench import platform_key
    return REPO / 'local' / 'golden' / (platform_key() + '.json.gz')


# ------------------------------------------------------------------------------------------------ entries of the record
def _plain(value):
    """value as JSON gives it back"""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _scales(sim, *magnitudes):
    top = np.max(np.abs(np.array(magnitudes, dtype=float)), axis=0)
    for kind in set(sim.state_kinds):
        same = np.array([k == kind for k in sim.state_kinds])
        top[same] = np.maximum(top[same], SCALE_FLOOR * top[same].max())
    return np.maximum(top, ZERO_FLOOR * top.max()) if len(top) else top


def _energies(sim, info, *states):
    """[energy of the jumps at source steps and register writes, of the jumps at the start] of a run, and its scale: the
    energy stored at the largest magnitude of every state"""
    top = np.max(np.abs(np.array(states, dtype=float)), axis=0)
    jumps = [sum(e for _, e in info.get('source_jumps') or ()), sum(e[1] for e in info.get('start_jump_energy') or ())]
    return jumps, max(0.5 * float(np.asarray(sim.net.w_diag) @ (top * top)), *np.abs(jumps))


def _pending(entry, actions, span, since=0.0):
    """the due times of the pending actions, and their time gradients where the run carried a Jacobian"""
    if actions and span:
        entry['values']['pending'] = ([a[0] - since for a in actions], span)
    gradients = [a[3] for a in actions if len(a) > 3 and a[3] is not None]
    if gradients:
        entry['values']['pending_gradient'] = (np.ravel(gradients), float(np.max(np.abs(gradients))))


def _orbit(entry, info, span):
    floquet = info.get('floquet') or {}
    mu = [floquet.get('mu_max')] + [side.get('mu_max') for side in floquet.get('sides', ())]
    mu = [m for m in mu if m is not None and np.isfinite(m)]
    if mu:
        entry['values']['mu_max'] = (mu, max(1.0, *np.abs(mu)))
    if 'period' in info:
        entry['values']['period'] = ([info['period']], info['period'])
    _pending(entry, info.get('pending') or (), span)
    entry['work'].update(outcomes.work_of_orbit(info))


def entry_of(call, result, sim):
    """the entry of what an engine call returned"""
    entry = dict(call=call, times=[], values={}, work={})
    values = entry['values']
    if hasattr(result, 'events'):                                                     # a recorded run or orbit
        entry['outcome'] = outcomes.outcome(result)
        entry['times'] = (outcomes.times_of(result) - result.t0) / result.span
        names = sim.state_names
        if names:
            avg, rms = [result.avg(n) for n in names], [result.rms(n) for n in names]
            scale = _scales(sim, result.x0, result.x1, rms)
            values.update(start=(result.x0, scale), end=(result.x1, scale), avg=(avg, scale), rms=(rms, scale))
            values['jump_energy'] = _energies(sim, result.info, result.x0, result.x1, rms)
        _pending(entry, getattr(result, 'final_pending', ()), result.span)
        power = result.balance()
        values['power'] = ([power['P_in'], power['P_diss']], max(abs(power['P_in']), abs(power['P_diss'])))
        if 'floquet' in result.info:
            _orbit(entry, result.info, result.span)
        return entry
    if isinstance(result, tuple) and isinstance(result[2], dict) and 'x' not in result[2]:   # an orbit not recorded
        x, _, info = result
        entry['outcome'] = dict(key=info.get('key', result[1]), orbit=outcomes.orbit_signature(info),
                                gates=info.get('gv0'))
        values['start'] = (x, _scales(sim, x))
        _orbit(entry, info, info.get('period') or sim.timing.period)
        return entry
    raw = result[2] if isinstance(result, tuple) else result                          # a run without a record
    entry['outcome'] = outcomes.raw_outcome(raw, [tr.name for tr in sim.triggers], sim.net.gate_names)
    x, period = np.asarray(raw['x'], float), sim.timing.period
    before = np.asarray(raw.get('x_start', x), float)
    scale = _scales(sim, x, before)
    values.update(start=(before, scale), end=(x, scale))
    if len(x):
        values['jump_energy'] = _energies(sim, raw, x, before)
    _pending(entry, raw.get('pending', ()), period, raw['t'])
    delayed = np.ravel(raw.get('delayed') or ())
    if len(delayed):
        values['delayed'] = (delayed - raw['t'], period)
    jacobian = result[1] if isinstance(result, tuple) else raw.get('Jz')
    if jacobian is not None and np.size(jacobian):
        jacobian = np.asarray(jacobian, float)[:len(x)]
        if np.all(scale > 0.0):                                                       # each entry in the scales of its states
            jacobian = np.hstack([jacobian[:, :len(x)] * scale, jacobian[:, len(x):] * period]) / scale[:, None]
        values['jacobian'] = (np.ravel(jacobian), float(np.max(np.abs(jacobian))))
    return entry


def refusal_of(call, error, ckt, sim=None):
    """the entry of a refused call"""
    names = [e.name for e in ckt.elements]
    if sim is not None:
        names += list(sim.net.gate_names) + [t.name for t in sim.triggers] + list(sim.state_names)
    return dict(call=call, outcome=outcomes.refusal(error, names), times=[], values={}, work={}, message=str(error)[:400])


class Recorder:
    """collects one entry per outermost engine call while installed on the package"""

    def __init__(self, P):
        self.P, self.entries, self.depth, self.saved = P, [], 0, []

    def __enter__(self):
        cls = self.P.Simulator
        for name in CALLS:
            self._replace(cls, name, self._method(name, getattr(cls, name)))
        self._replace(cls, '__init__', self._constructor(cls.__init__))
        self._replace(self.P, 'continuation', self._method('continuation', self.P.continuation))
        return self

    def __exit__(self, *exc):
        for owner, name, value in self.saved:
            setattr(owner, name, value)

    def _replace(self, owner, name, value):
        self.saved.append((owner, name, getattr(owner, name)))
        setattr(owner, name, value)

    def _constructor(self, fn):
        @functools.wraps(fn)
        def build(sim, ckt, *args, **kw):
            try:
                fn(sim, ckt, *args, **kw)
            except self.P.PWLError as error:
                self.entries.append(_plain(refusal_of('Simulator', error, ckt)))
                raise
        return build

    def _method(self, name, fn):
        @functools.wraps(fn)
        def call(sim, *args, **kw):
            if self.depth:
                return fn(sim, *args, **kw)
            before = dict(sim.stats)
            self.depth += 1
            try:
                try:
                    result = fn(sim, *args, **kw)
                    entry = entry_of(name, result, sim)
                except self.P.PWLError as error:
                    entry = refusal_of(name, error, sim.ckt, sim)
                    raise
                finally:
                    if 'entry' in locals():
                        ran = sim.backend_stats()
                        entry['outcome']['backend'] = [b for b in BOTH if ran[b]] + sorted(ran['fallback'])
                        entry['work'].update({k: sim.stats.get(k, 0) - before.get(k, 0) for k in STATS})
                        self.entries.append(_plain(entry))
            finally:
                self.depth -= 1
            return result
        return call


def run_case(name, backend):
    """(name, backend, {entries, wall_s}) of one case in this process"""
    import pwlsim as P
    started = time.perf_counter()
    previous = P.get_backend()
    P.set_backend(backend)
    try:
        with Recorder(P) as record, warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
            warnings.simplefilter('ignore')
            try:
                CASES[name][0](P)
            except Exception as error:  # noqa: BLE001  (how a case ends is part of its record)
                record.entries.append(dict(call='case', outcome=dict(error=type(error).__name__), times=[], values={},
                                           work={}, message=str(error)[:400]))
    finally:
        P.set_backend(previous)
    return name, backend, dict(entries=record.entries, wall_s=round(time.perf_counter() - started, 3))


# --------------------------------------------------------------------------------------------------------- comparison
def _deviation(a, b, scale):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape:
        return np.inf
    d = np.abs(a - b)
    with np.errstate(divide='ignore', invalid='ignore'):
        relative = np.where(d == 0.0, 0.0, d / np.asarray(scale, float))
    return float(np.max(np.where(np.isnan(relative), np.inf, relative))) if d.size else 0.0


def compare_entry(ref, cur):
    """(judged differences, largest deviation and its quantity, changed counters) of one engine call"""
    bad = []
    if ref['call'] != cur['call']:
        difference = 'call: %s against %s' % (ref['call'], cur['call'])
    else:
        difference = outcomes.first_difference(ref['outcome'], cur['outcome'])
    if difference:
        messages = [e['message'] for e in (ref, cur) if e.get('message')]
        bad.append(difference + ''.join('\n        ' + m for m in messages))
    deviations = [(0.0, '-')]
    if len(ref['times']) == len(cur['times']):
        deviations.append((_deviation(ref['times'], cur['times'], 1.0), 'event times'))
    for key in sorted(set(ref['values']) | set(cur['values'])):
        if key not in ref['values'] or key not in cur['values']:
            if not difference:
                bad.append('%s: in one of the two records only' % key)
            continue
        value, scale = ref['values'][key]
        deviations.append((_deviation(value, cur['values'][key][0], scale), key))
    worst = max(deviations, key=lambda item: item[0])
    if not difference:
        bad += ['%s: deviation %.3g of the scale > %.3g' % (key, d, TOOL_RESOLUTION) for d, key in deviations
                if not d <= TOOL_RESOLUTION]
    work = {k: (ref['work'].get(k), cur['work'].get(k)) for k in sorted(set(ref['work']) | set(cur['work']))
            if ref['work'].get(k) != cur['work'].get(k)}
    return bad, worst, work


def compare_case(ref, cur):
    """(judged differences, largest deviation and its place, changed counters) of the entries of one case"""
    bad, worst, work = [], (0.0, '-'), []
    if len(ref) != len(cur):
        bad.append('%d engine calls against %d' % (len(ref), len(cur)))
    for k, (a, b) in enumerate(zip(ref, cur)):
        where = 'call %d %s' % (k, a['call'])
        try:
            differences, deviation, counters = compare_entry(a, b)
        except Exception as error:  # noqa: BLE001  (entries that cannot be compared differ)
            differences, deviation, counters = ['not comparable, %s: %s' % (type(error).__name__, error)], (0.0, '-'), {}
        bad += ['%s: %s' % (where, d) for d in differences]
        if deviation[0] > worst[0]:
            worst = (deviation[0], '%s, %s' % (where, deviation[1]))
        if counters:
            work.append('%s: %s' % (where, ', '.join('%s %s -> %s' % (n, *v) for n, v in counters.items())))
    return bad, worst, work


def report(name, backend, ref, cur, wall=''):
    """print the comparison of one case; True when it differs"""
    bad, worst, work = compare_case(ref['entries'], cur['entries'])
    print('%-4s %-34s %-6s %s largest deviation %.1e%s' % (
        'FAIL' if bad else 'ok', name, backend, wall, worst[0], ' (%s)' % worst[1] if worst[0] else ''), flush=True)
    for line in bad:
        print('      ' + line)
    for line in work:
        print('      work, ' + line)
    return bool(bad)


# ----------------------------------------------------------------------------------------------------------- commands
def selected(only, backends):
    """[(case, backend)] whose name contains or matches the pattern"""
    return [(name, be) for name, (_, on) in CASES.items() for be in backends if be in on
            and (not only or only in name or fnmatch.fnmatch(name, only))]


def run(plan, jobs, durations=None):
    """yield (case, backend, what run_case recorded or None, why there is no record) of every (case, backend) of the plan,
    the longest first"""
    durations = durations or {}
    plan = sorted(plan, key=lambda item: -durations.get(item, 1e9))

    def limit(item):
        return max(SHORTEST_LIMIT, 20.0 * durations[item]) if item in durations else LIMIT
    for item, done, reason in run_each(run_case, plan, jobs or default_jobs(), limit):
        yield (*item, done and done[2], reason)


def identity():
    """what the record belongs to: platform, version, core and engine settings of the environment"""
    import pwlsim as P
    from pwlsim._core import core_identity
    from tools.bench import platform_key
    return dict(platform=platform_key(), version=P.PWLSIM_VERSION, core=core_identity()['sha256'],
                settings={k: v for k, v in sorted(os.environ.items())
                          if k.startswith('PWLSIM_') and k not in ('PWLSIM_CORE_LIB', 'PWLSIM_ENGINE_SOURCE')})


def load(path):
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        return json.load(f)


def cmd_record(a):
    path = Path(a.out) if a.out else default_file()
    cases, failed, started = {}, [], time.perf_counter()
    for name, be, got, reason in run(selected(a.only, BOTH), a.jobs):
        if reason:
            print('FAIL %s %s: %s' % (name, be, reason), flush=True)
            failed.append(name)
            continue
        cases.setdefault(name, {})[be] = got
        odd = [e for e in got['entries'] if e['call'] == 'case' or e['outcome'].get('backend', [be]) not in ([be], [])]
        print('%-34s %-6s %7.2f s %3d calls%s' % (name, be, got['wall_s'], len(got['entries']), ''.join(
            '\n      ended with %s: %s' % (e['outcome']['error'], e['message']) if e['call'] == 'case' else
            '\n      ran on %s' % e['outcome']['backend'] for e in odd)), flush=True)
    if failed or not cases:
        print('nothing written: %s' % (', '.join(failed) or 'no case'))
        return 1
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, 'wt', encoding='utf-8') as f:
        json.dump(dict(identity(), cases={name: cases[name] for name in CASES if name in cases}), f)
    print('%d cases, %d s, %d kB: %s' % (len(cases), time.perf_counter() - started, path.stat().st_size // 1024, path))
    return 0


def cmd_check(a):
    path = Path(a.against) if a.against else default_file()
    if not path.exists():
        print('no record %s: python -B -m tools.golden record' % path)
        return 1
    ref, own, started = load(path), identity(), time.perf_counter()
    for key in ('platform', 'settings'):
        if ref[key] != own[key]:
            print('%s of the record %s, of this run %s' % (key, ref[key], own[key]))
    plan = selected(a.only, BOTH if a.backend == 'both' else (a.backend,))
    stored = {(name, be) for name, by in ref['cases'].items() for be in by}
    missing = [item for item in plan if item not in stored]
    durations = {item: ref['cases'][item[0]][item[1]]['wall_s'] for item in plan if item in stored}
    failed = []
    for name, be, got, reason in run(list(durations), a.jobs, durations):
        if reason:
            print('FAIL %s %s: %s' % (name, be, reason), flush=True)
        if reason or report(name, be, ref['cases'][name][be], got, '%7.2f s' % got['wall_s']):
            failed.append('%s %s' % (name, be))
    for item in missing:
        print('FAIL %s %s: not in the record' % item)
        failed.append('%s %s' % item)
    print('%d of %d differ, %d s%s' % (len(failed), len(plan), time.perf_counter() - started,
                                       ': ' + ', '.join(sorted(failed)) if failed else ''))
    return int(bool(failed) or not plan)


def cmd_diff(a):
    ref, cur = load(a.a), load(a.b)
    failed = 0
    for name in sorted(set(ref['cases']) | set(cur['cases'])):
        x, y = ref['cases'].get(name, {}), cur['cases'].get(name, {})
        for be in sorted(set(x) | set(y)):
            if be in x and be in y:
                failed += report(name, be, x[be], y[be])
            else:
                failed += 1
                print('FAIL %s %s: in one of the two records only' % (name, be))
    print('%d differ' % failed)
    return int(failed > 0)


def main(argv=None):
    ap = argparse.ArgumentParser(prog='tools.golden', description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('record', 'check'):
        s = sub.add_parser(name)
        s.add_argument('--only', default='', help='part of a case name, or a pattern with * and ?')
        s.add_argument('--jobs', type=int, default=0, help='worker processes')
        if name == 'record':
            s.add_argument('--out')
        else:
            s.add_argument('--against')
            s.add_argument('--backend', default='both', choices=('cpp', 'python', 'both'))
    s = sub.add_parser('diff')
    s.add_argument('a')
    s.add_argument('b')
    sub.add_parser('list')
    a = ap.parse_args(argv)
    if a.cmd == 'list':
        for name, (fn, backends) in CASES.items():
            print('%-34s %-11s %s' % (name, ','.join(backends), (fn.__doc__ or '').split('\n')[0]))
        return 0
    return dict(record=cmd_record, check=cmd_check, diff=cmd_diff)[a.cmd](a)


if __name__ == '__main__':
    sys.exit(main())
