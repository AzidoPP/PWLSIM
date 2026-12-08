"""Soak campaign of the adversarial core tests (not a gate suite): seeded random circuits of randckt.py through the
invariant checks of test_properties.py, an ideal-device variant whose refusals are classified, and periodic steady
states with their exact monodromy against central differences.

Campaigns (fixed seed ranges; `python -B -m tests.adversarial.soak <campaign> [first count]`):
  transient   seeds 1000..1999, finite ron / roff: both backends (1e-9 of the peaks, event times 1e-9 T), energy
              balance (1e-9), impedance x 7.3, time x 1e3, renaming + reordering (1e-9)
  ideal       seeds 3000..3499, ron = 0 switches and diodes (roff finite): both backends must give the same outcome
              (the same error class or states within 1e-9); outcomes counted by class, seeds listed per class
  steady      seeds 5000..5199, finite ron / roff, no sine sources: test_properties.steady_case (steady state on both
              backends at tol 1e-11, starts within 1e-8, closure of a transient from the reported start 1e-9,
              monodromy of the cpp core against central differences 1e-5; scales floored at 1e-3 of the circuit
              scale); a ConvergenceError is counted as an outcome, not a mismatch
States are compared against max(their peak, 1e-3 x the circuit voltage / current scale) (test_properties.compare).

The campaign prints its outcomes per class with the seeds; the results belong to a run's log, not here.
"""
from __future__ import annotations

import collections
import sys
import time
import warnings

from . import _harness as H
from . import randckt as RC
from . import test_properties as TP

P = H.P
CAMPAIGNS = {'transient': (1000, 1000), 'ideal': (3000, 500), 'steady': (5000, 200)}


def transient_case(seed):
    spec = RC.generate(seed)
    _, ra, xa, pk = TP.run(spec, 'cpp')
    _, rb, xb, _ = TP.run(spec, 'python')
    TP.compare('backends', xa, xb, pk, spec, 1e-9)
    ta, tb = [e['t'] for e in ra.events], [e['t'] for e in rb.events]
    assert len(ta) == len(tb), ('event count', len(ta), len(tb))
    if ta:
        H.check('event times', ta, tb, scale=spec['T'], rtol=1e-9)
    b = ra.balance()
    assert b['rel'] <= 1e-9, ('balance', b['rel'])
    k = 7.3
    _, _, xz, _ = TP.run(RC.scale_impedance(spec, k), 'cpp')
    TP.compare('impedance', {n: v * (k if n.endswith('.i') else 1.0) for n, v in xz.items()}, xa, pk, spec, 1e-9)
    _, _, xs, _ = TP.run(RC.scale_time(spec, 1e3), 'cpp')
    TP.compare('time', xs, xa, pk, spec, 1e-9)
    spec2, _ = RC.relabel(spec, seed + 7)
    _, _, xr, _ = TP.run(spec2, 'cpp')
    TP.compare('relabel', xr, xa, pk, spec, 1e-9)
    return 'ok'


def ideal_case(seed):
    spec = RC.generate(seed, ideal=True)
    out = {}
    for be in ('cpp', 'python'):
        try:
            out[be] = ('ok',) + TP.run(spec, be)[2:]
        except P.PWLError as err:
            msg = str(err)
            kind = type(err).__name__
            if 'requires a state jump' in msg:
                kind += ' (jump)'
            elif 'loop of voltage-defined' in msg:
                kind += ' (voltage loop)'
            elif 'undecidable' in msg:
                kind += ' (undecidable)'
            elif 'every one is singular' in msg:
                kind += ' (all singular)'
            out[be] = (kind,)
    a, b = out['cpp'], out['python']
    assert a[0] == b[0], ('outcome differs', a[0], b[0])
    if a[0] == 'ok':
        TP.compare('backends', a[1], b[1], a[2], spec, 1e-9)
    return a[0]


def steady_case(seed):
    spec = RC.generate(seed, sine=False)
    if not any(e['kind'] in ('C', 'L') for e in spec['elements']):
        return 'no states'
    try:
        TP.steady_case(seed, ('cpp', 'python'))
    except P.ConvergenceError:
        # counted, not a mismatch: STATUS row 'Convergence scale of a state with a tiny excursion'
        return 'ConvergenceError'
    return 'ok'


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else 'transient'
    first, count = CAMPAIGNS[name]
    if len(sys.argv) > 3:
        first, count = int(sys.argv[2]), int(sys.argv[3])
    case = {'transient': transient_case, 'ideal': ideal_case, 'steady': steady_case}[name]
    outcomes = collections.Counter()
    seeds_of = collections.defaultdict(list)
    bad = []
    t0 = time.perf_counter()
    for seed in range(first, first + count):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                out = case(seed)
            outcomes[out] += 1
            if out not in ('ok', 'no states'):
                seeds_of[out].append(seed)
        except Exception as err:  # noqa: BLE001
            bad.append(seed)
            print('FAIL seed %d  %s: %s' % (seed, type(err).__name__, str(err)[:300]))
            sys.stdout.flush()
    print('# %s seeds %d..%d: %d cases, %d mismatches %s, outcomes %s, %.0f s' % (
        name, first, first + count - 1, count, len(bad), bad, dict(outcomes), time.perf_counter() - t0))
    for out, seeds in sorted(seeds_of.items()):
        print('#   %s: %s' % (out, seeds))
    return 1 if bad else 0


if __name__ == '__main__':
    raise SystemExit(main())
