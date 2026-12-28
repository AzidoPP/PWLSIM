"""What a periodic solve does when it does not converge, or when a run beside its iteration is refused.

1. The search for a period-k pattern that a failed solve names in its error starts from the best iterate, the last one and
   (a driven orbit) the start of the solve, 48 maps each: an iterate that is both the best and the last is followed once.
2. A probe of the border test that meets more events than allowed ends the solve with EventDensityError, also when the orbit
   has converged and no recorded run follows.

usage: python -B -m tests.core.test_return_map"""
from __future__ import annotations

import pwlsim as P
from tests.core.test_orbit_border import edge_circuit
from tests.regression.test_continuation_triggers import hyst_buck
from tools.bench import _buck

SEARCH_MAPS = 48


def _failed(sim, solve):
    """(runs, error) of a solve that does not converge"""
    before = sim.stats['n_runs']
    try:
        solve()
    except P.ConvergenceError as err:
        return sim.stats['n_runs'] - before, err
    raise AssertionError('the solve converged')


def test_pattern_search_once():
    """the last iterate of each solve is its best one: residuals that fall, one search from it"""
    T = 1e-5
    sim = P.Simulator(_buck(P, 5.72), T, {'g': [(0.0, 0.3 * T)]})
    driven, err = _failed(sim, lambda: sim.steady_state(route='newton', n_init=0, max_iter=2, max_transient=0))
    assert err.subharmonic is None
    # at most 8 trials of each of the two Newton steps, the first evaluation, the searches from the iterate and the start
    assert driven <= 1 + 2 * 8 + 2 * SEARCH_MAPS, driven
    sim = hyst_buck(100e-6)
    start = sim.transient(3e-5, x0={'L.i': 2.0, 'Co.v': 20.0}, gv0={'g': 1}, nsamp=8)
    section, err = _failed(sim, lambda: sim.steady_state_autonomous(
        'lo', x0=start.x1, gv0=start.final_gv, pending0=start.final_pending, suppress0=start.final_suppress, t_max=1e-4,
        n_init=0, max_iter=1))
    assert err.subharmonic is None
    assert section <= 1 + 12 + SEARCH_MAPS, section
    print('[PASS] period-k search of a failed solve: %d runs driven, %d on a section' % (driven, section))


def test_event_limit_in_probe():
    """the comparator of the orbit does not fire (one event per period), that of the probe does (two)"""
    def solve(limit):
        sim = edge_circuit(1e-11)
        sim.max_events_period = limit
        return sim.steady_state(orbit='any', route='newton', tol=1e-10, record=False)
    info = solve(2)[2]
    assert info['events_per_period'] == 1 and len(info['floquet']['sides']) == 2
    try:
        solve(1)
    except P.EventDensityError as err:
        assert err.events == 2 and err.limit == 1, (err.events, err.limit)
    else:
        raise AssertionError('the probe beyond the event limit was passed over')
    print('[PASS] event limit exceeded by a border probe: EventDensityError')


def main():
    test_pattern_search_once()
    test_event_limit_in_probe()


if __name__ == '__main__':
    main()
