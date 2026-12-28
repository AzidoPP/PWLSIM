"""History independence of a solve: the same iteration and event counts, and an orbit, event times and
iteration history within bars.TOOL_RESOLUTION of their scale (tests/support/bars.py), whatever was queried or evicted
before (queries of both extras profiles, a 1 MB propagator budget that evicts and rebuilds inside the solve and the
queries).

usage: python -B -m tests.core.test_record_history_independence"""
from __future__ import annotations

import os
import sys


import numpy as np  # noqa: E402
import pwlsim as P  # noqa: E402
from tests.support import bars  # noqa: E402
from tests.support.circuits import lcc_fb  # noqa: E402


def _sim(budget=None, profile='full'):
    ckt, gates, T, _ = lcc_fb()
    sim = P.Simulator(ckt, T, gates, steps=100)
    sim.set_extras(profile)
    if budget is not None:
        sim.cpp_cache_mb = sim.cache_mb = float(budget)
    return sim


def _sig(r):
    return dict(x0=np.asarray(r.x0, dtype=float).copy(), iterations=r.info['iterations'],
                history=np.asarray(r.info['history'], dtype=float), events=len(r.events),
                times=np.array([float(e['t']) for e in r.events]))


def _same_solve(got, ref, period, what):
    # counts are discrete and exact; values of two solves (other cache histories) within bars.TOOL_RESOLUTION of
    # their scale (tests/support/bars.py): the state's magnitude, the period for event times, the first (largest)
    # residual of the iteration history
    assert got['iterations'] == ref['iterations'] and got['events'] == ref['events'], (what, got, ref)
    assert got['history'].shape == ref['history'].shape, what
    bars.assert_agree(got['x0'], ref['x0'], '%s x0' % (what,))
    bars.assert_agree(got['times'], ref['times'], '%s event times' % (what,), scale=period)
    bars.assert_agree(got['history'], ref['history'], '%s history' % (what,))


def _queries(r):
    for e in ('Lr.i', 'Cs.v', 'Lr.v'):
        r.peak(e)
        r.peak(e, exact=False)
        r.rms(e)
        r.avg(e)
        r.wave(e)
    r.fourier('Lr.i', 9)
    r.integral_wave('Lr.i')


def test_solve_history_independent():
    first = _sim()
    ref = _sig(first.steady_state(nsamp=400))
    period = first.T
    for profile in ('full', 'search'):
        for budget in (None, 1.0):
            sim = _sim(budget, profile)
            r1 = sim.steady_state(nsamp=400)
            _same_solve(_sig(r1), ref, period, ('first solve', profile, budget))
            _queries(r1)
            sim.set_extras('search' if profile == 'full' else 'full')
            _queries(r1)
            r2 = sim.steady_state(nsamp=400)
            _same_solve(_sig(r2), ref, period, ('after queries', profile, budget))
    print('[PASS] C++ solve unchanged by queries / evictions (both profiles, default and 1 MB budget)')


def main():
    test_solve_history_independent()
    print('ALL RECORD AND HISTORY-INDEPENDENCE TESTS PASSED.')


if __name__ == '__main__':
    main()
