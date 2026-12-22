"""Memory of materialised C++ records; history independence of a C++ solve.

test_materialised_pieces_no_python_tables: the first access to res.pieces / res._algs of a C++ record
(a caller evaluating turn-on energies from the pieces does it for every hard turn-on) materialises Python pieces.  The pieces carry h from
ConfigurationCache.base_step (same h as dynamics() builds) and no Python level / power table is built (a second copy
of the C++ propagators would take 322-379 MB on a hard-switched converter ladder); quad() of a materialised piece equals the C++ query.

test_solve_history_independent: a C++ solve gives the same iteration and event counts, and an orbit, event times and
iteration history within bars.TOOL_RESOLUTION of their scale (tests/support/bars.py), whatever was queried or evicted
before (queries of both extras profiles, a 1 MB propagator budget that evicts and rebuilds inside the solve and the
queries).

usage: python -B -m tests.core.test_record_history_independence"""
from __future__ import annotations

import os
import sys


import numpy as np  # noqa: E402
import pwlsim as P  # noqa: E402
from tests.support import bars, internals  # noqa: E402
from tests.support.circuits import lcc_fb  # noqa: E402


def _sim(budget=None, profile='full'):
    ckt, gates, T, _ = lcc_fb()
    sim = P.Simulator(ckt, T, gates, steps=100, backend='cpp')
    sim.set_extras(profile)
    if budget is not None:
        sim.cpp_cache_mb = sim.cache_mb = float(budget)
    return sim


def test_materialised_pieces_no_python_tables():
    sim = _sim()
    r = sim.steady_state(nsamp=400)
    pieces = r.pieces
    algs = internals.record_configurations(r)
    cache = internals.python_cache(sim)
    st = sim.instrument.cache_statistics(cache)
    assert st['dyn'] == 0 and st['dyn_mb'] == 0.0, st
    oi = sim.net.out_index
    Y = algs[pieces[0].aid].Y
    row_v, row_i = Y[oi['Lr.v']], Y[oi['Lr.i']]
    e_py = sum(p_.quad(algs[p_.aid].Y[oi['Lr.v']], algs[p_.aid].Y[oi['Lr.i']]) for p_ in pieces)
    e_cpp = r.integral_prod('Lr.v', 'Lr.i')
    scale = sum(abs(p_.quad(algs[p_.aid].Y[oi['Lr.v']], algs[p_.aid].Y[oi['Lr.v']])) for p_ in pieces) ** 0.5 * \
        sum(abs(p_.quad(algs[p_.aid].Y[oi['Lr.i']], algs[p_.aid].Y[oi['Lr.i']])) for p_ in pieces) ** 0.5
    assert abs(e_py - e_cpp) <= 1e-9 * scale, (e_py, e_cpp, scale)
    for p_ in pieces[:20]:
        a = algs[p_.aid]
        assert p_.h == cache.base_step(a), (p_.h, cache.base_step(a))
    # the tables are still available on demand (built then, identical h)
    d = cache.propagate(algs[pieces[0].aid])
    assert d.h == pieces[0].h
    del row_v, row_i
    print('[PASS] materialised pieces: no Python tables built (%d pieces, %d configurations)' % (
        len(pieces), len(algs)))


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
    test_materialised_pieces_no_python_tables()
    test_solve_history_independent()
    print('ALL RECORD AND HISTORY-INDEPENDENCE TESTS PASSED.')


if __name__ == '__main__':
    main()
