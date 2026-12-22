"""Soak campaign of the adversarial core tests (not a gate suite): seeded random circuits of randckt.py through the
invariant checks of test_properties.py, an ideal-device variant whose refusals are classified, and periodic steady
states with their exact monodromy against central differences.

Campaigns (fixed seed ranges; `python -B -m tests.adversarial.soak <campaign> [first count]`):
  transient   seeds 1000..1999, finite ron / roff: both backends, impedance x 7.3, time x 1e3, renaming + reordering
              (states within TOOL_RESOLUTION of their peaks, the backends with one discrete outcome and event times
              within TOOL_RESOLUTION T: two computations of one result, tests/support/bars.py), energy balance (1e-9)
  ideal       seeds 3000..3499, ron = 0 switches and diodes (roff finite): both backends must give the same outcome
              (a verified switch loop or capacitor jump refused with the same elements named, or the same discrete
              outcome and states within TOOL_RESOLUTION); outcomes counted by class, seeds listed per class
  steady      seeds 5000..5199, finite ron / roff, no sine sources: test_properties.steady_case (steady state on both
              backends at tol 1e-11, starts within TOOL_RESOLUTION, closure of a transient from the reported start 1e-9,
              monodromy of the cpp core against central differences 1e-5; scales floored at 1e-3 of the circuit
              scale)
States are compared against max(their peak, 1e-3 x the circuit voltage / current scale) (test_properties.compare).

The campaign prints its outcomes per class with the seeds; the results belong to a run's log, not here.
"""
from __future__ import annotations

import collections
import math
import re
import sys
import time
import warnings

from . import _harness as H
from . import randckt as RC
from . import test_properties as TP
from tests.support.bars import TOOL_RESOLUTION
from tests.support.outcomes import refusal

P = H.P
CAMPAIGNS = {'transient': (1000, 1000), 'ideal': (3000, 500), 'steady': (5000, 200)}
# ideal seeds whose refusal names other elements on the two backends: one class and one verified reason at one instant,
# but the quoted diode configurations differ (and with them, where a conducting diode adds a loop, the constraint
# named).  Their conducting ideal diodes lie off the path of the capacitor impulse, so their impulse charge is zero up
# to a rounding residue; the sign of the residue, which is each backend's own, decides which of them stays on
REFUSAL_NAMES_DIFFER = {3171, 23356, 3367}


def transient_case(seed):
    spec = RC.generate(seed)
    _, ra, xa, pk = TP.run(spec, 'cpp')
    _, rb, xb, _ = TP.run(spec, 'python')
    TP.compare('backends', xa, xb, pk, spec, TOOL_RESOLUTION)
    TP.same_outcome(ra, rb, spec, 'backends')
    b = ra.balance()
    assert b['rel'] <= 1e-9, ('balance', b['rel'])
    k = 7.3
    _, _, xz, _ = TP.run(RC.scale_impedance(spec, k), 'cpp')
    TP.compare('impedance', {n: v * (k if n.endswith('.i') else 1.0) for n, v in xz.items()}, xa, pk, spec, TOOL_RESOLUTION)
    _, _, xs, _ = TP.run(RC.scale_time(spec, 1e3), 'cpp')
    TP.compare('time', xs, xa, pk, spec, TOOL_RESOLUTION)
    spec2, _ = RC.relabel(spec, seed + 7)
    _, _, xr, _ = TP.run(spec2, 'cpp')
    TP.compare('relabel', xr, xa, pk, spec, TOOL_RESOLUTION)
    return 'ok'


def _paths(edges, a, b):
    """Simple paths a to b. A diode bounds its forward voltage only."""
    graph = collections.defaultdict(list)
    for e in edges:
        u, v = e['nodes']
        graph[u].append((v, e, 1))
        if e['kind'] != 'D':
            graph[v].append((u, e, -1))
    todo = [(a, [], {a})]
    while todo:
        node, path, seen = todo.pop()
        if node == b:
            yield path
            continue
        for other, e, sign in graph[node]:
            if other not in seen:
                todo.append((other, path + [(e, sign)], seen | {other}))


def verify_refusal(spec, be, exc):
    """A scheduled short either closes a loop of shorts or violates KVL with continuous capacitor voltages."""
    msg = str(exc)
    switches = [e for e in spec['elements'] if e['kind'] == 'SW']
    storage = [e for e in spec['elements'] if e['kind'] in ('C', 'D')]
    gates = spec['gates']
    for sw in switches:
        gate = sw['gate']
        t = gates[gate][0][0]
        on = [e for e in switches if any(a < t < b for a, b in gates[e['gate']])]
        if any(_paths(on, *sw['nodes'])):
            if 'loop of voltage-defined' in msg:
                return 'voltage loop'
            continue
        match = re.search(r'at t = (\S+) requires a state jump: capacitor-loop', msg)
        if not match:
            continue
        period = spec['T']
        start = round((float(match[1]) - t) / period) * period
        if start < 0 or not math.isclose(float(match[1]), start + t, rel_tol=1e-12):
            continue
        # Keep every complete cycle. In the last cycle measure the capacitor
        # voltages just before this gate closes, with its edge excluded.
        initial = {}
        if start:
            prev = H.quiet(RC.simulator(spec, be).transient, start, nsamp=2)
            initial = dict(x0=prev.x1, key0=prev.final_key)
        before = dict(spec, gates={**gates, gate: []})
        sim = RC.simulator(before, be)
        left = H.quiet(sim.transient, start + t, t0=start, nsamp=2, **initial)
        # The sum of upper bounds around a loop cannot be negative. A diode
        # has v <= vf in either mode, independent of the chosen conducting set.
        a, b = sw['nodes']
        for u, v in ((a, b), (b, a)):
            for path in _paths(on + storage, u, v):
                bounds = [sign * left.value(e['name'] + '.v', 'end') if e['kind'] == 'C'
                          else e.get('vf', 0.) for e, sign in path]
                if math.fsum(bounds) < -1e-9 * sum(map(abs, bounds)):
                    return 'jump'
    raise AssertionError(f'{be}: no circuit evidence for {exc}')


def ideal_case(seed):
    spec = RC.generate(seed, ideal=True)
    names = [e['name'] for e in spec['elements']]
    out = {}
    for be in ('cpp', 'python'):
        try:
            out[be] = ('ok',) + TP.run(spec, be)[1:]
        except P.SingularConfigError as err:
            out[be] = (f'{type(err).__name__} ({verify_refusal(spec, be, err)})', refusal(err, names))
    a, b = out['cpp'], out['python']
    assert a[0] == b[0], ('outcome differs', a[0], b[0])
    if a[0] == 'ok':
        TP.compare('backends', a[2], b[2], a[3], spec, TOOL_RESOLUTION)
        TP.same_outcome(a[1], b[1], spec, 'backends')
    elif seed not in REFUSAL_NAMES_DIFFER:
        assert a[1] == b[1], ('refusal differs', a[1], b[1])
    return a[0]


def steady_case(seed):
    spec = RC.generate(seed, sine=False)
    if not any(e['kind'] in ('C', 'L') for e in spec['elements']):
        return 'no states'
    TP.steady_case(seed, ('cpp', 'python'))
    return 'ok'


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else 'transient'
    first, count = CAMPAIGNS[name]
    if len(sys.argv) > 3:
        first, count = int(sys.argv[2]), int(sys.argv[3])
    if count <= 0:
        raise ValueError('the campaign needs at least one seed')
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
