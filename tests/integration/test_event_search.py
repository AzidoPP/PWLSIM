"""Checks of the opt-in event search (PWLSIM_EVENT_SEARCH, B23) against the plain bisection.

    python -B -m tests.integration.test_event_search

Runs the same transients and steady states (Greinacher multiplier with 1 and 3 stages, full-bridge LCC) with
the default bisection, 'bisection' (counted only), 'verified' and 'interpolation'. Required: 'bisection' and
'verified' byte-identical to the default (event list, piece bounds, states, a peak), interpolation really taken
(hits > 0). Printed: per mode mat-vec counts of the bracket loop plus the probes, and the interpolation
result's deviation and event-sequence equality (it may differ when a guard re-crosses inside the bracket).
"""
import os
import sys
from pathlib import Path

for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'
for key in ('PWLX_NATIVE', 'PWLSIM_EVENT_SEARCH', 'PWLSIM_CANONICAL_PEAKS', 'PWLSIM_STORAGE'):
    os.environ.pop(key, None)

import numpy as np  # noqa: E402
os.environ['PWLSIM_BACKEND'] = 'python'   # the checks read the Python event search's modes
import pwlsim as P  # noqa: E402
from tests.support.circuits import greinacher, lcc_fb  # noqa: E402


def run(case, mode):
    if mode:
        os.environ['PWLSIM_EVENT_SEARCH'] = mode
    try:
        if case.startswith('greinacher'):
            circuit, gates, t, _ = greinacher(stages=int(case[-1]))
            sim = P.Simulator(circuit, t, gates, steps=80)
            res = sim.transient(6 * t, nsamp=60)
            probe = 'Ca1.v'
        else:
            circuit, gates, t, _ = lcc_fb()[:4]
            sim = P.Simulator(circuit, t, gates)
            res = sim.steady_state()
            probe = None
    finally:
        os.environ.pop('PWLSIM_EVENT_SEARCH', None)
    out = {'times': np.array([[p.ta, p.tb] for p in res.pieces]), 'states': np.array([p.zb for p in res.pieces]),
           'x1': np.asarray(res.x1), 'events': repr([(e.get('t'), e.get('triggered'), e.get('key'))
                                                     for e in res.events] if isinstance(res.events, list) else res.events)}
    if probe:
        out['peak'] = np.array(list(res.peak(probe).values()), dtype=float)
    counts = dict(sim.event_search_counts()) if mode else None
    return out, counts


def same(a, b):
    return all((x.tobytes() == y.tobytes()) if isinstance(x, np.ndarray) else x == y
               for x, y in ((a[k], b[k]) for k in a))


def main():
    hits = 0
    for case in ('greinacher1', 'greinacher3', 'lcc'):
        ref, _ = run(case, None)
        line = [case]
        for mode in ('bisection', 'verified', 'interpolation'):
            got, counts = run(case, mode)
            if mode != 'interpolation':
                assert same(got, ref), (case, mode)
                line.append(f"{mode} identical, matvecs {counts['matvecs']} (hits {counts['hits']}/{counts['trials']})")
            else:
                hits += counts['hits']
                ok = got['events'] == ref['events'] and got['times'].shape == ref['times'].shape
                dev = (float(np.max(np.abs(got['states'] - ref['states']))) if ok else float('nan'))
                line.append(f"interpolation matvecs {counts['matvecs']} (hits {counts['hits']}/{counts['trials']}, "
                            f"levels {counts['levels']}), events {'identical' if ok else 'DIFFERENT'}, "
                            f"bytes {'identical' if same(got, ref) else 'differ'}, max state dev {dev:.3e}")
        print(' | '.join(line))
    assert hits > 0, 'interpolation never taken'
    print('PASS event search: bisection and verified byte-identical to the default on 3 cases')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
