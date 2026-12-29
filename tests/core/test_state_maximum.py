"""The running maximum of the state magnitudes after a run (StateScales::maximum) and the class and energy scales taken
from it: the same with and without a record, at least the magnitude of the end state and at most the exact peak of each state (its given start value included).
Circuits whose configurations have guards (every base step is observed) and circuits without (the first steps and the 2^j-th
after them), one of them in the precise arithmetic.

A capacitor charged by a source of its own voltage grows as exp(t / 1 ns).  Its stored energy, from which the scales are formed,
leaves the binary64 numbers at exp(355), itself at exp(710): every run beyond is refused with the state and the time, also
where the state is inside a sliding segment; up to there the state and the crossing of an unrelated comparator are exact.

    python -B -m tests.core.test_state_maximum"""
import numpy as np

import pwlsim as P
from tests.core.test_run_state import full_bridge, multiplier, start_jump
from tests.support import internals
from tests.support.circuits import hysteretic_buck


def ringing(precision=None, r=1e-2):
    """a slow and a fast resonance on a step, no guard: thousands of base steps in one interval"""
    ckt = P.Circuit('Ringing')
    ckt.V('V1', 'p', '0', 10.0)
    ckt.R('R1', 'p', 'a', r)
    ckt.L('L1', 'a', 'b', 1e-5)
    ckt.C('C1', 'b', '0', 1e-6)
    ckt.R('R2', 'b', 'c', 5.0)
    ckt.L('L2', 'c', 'd', 1e-3)
    ckt.C('C2', 'd', '0', 1e-5)
    return P.Simulator(ckt, 2e-3, {}, steps=50, precision=precision)


def precise_ringing():
    return ringing('full')


def check(name, build, periods):
    seen = {}
    for record in (False, True):
        sim = build()
        run = sim.transient((periods + 0.37) * sim.T, record=record)
        maximum, viq, energy = internals.run_scales(sim)
        end = np.abs(run.x1 if record else run['x'])
        assert np.all(maximum >= end * (1 - 1e-12)), (name, record, 'below the end state', maximum, end)
        seen[record] = np.r_[maximum, viq, energy]
    off = np.max(np.abs(seen[True] - seen[False]) / np.maximum(seen[False], 1e-12))
    assert off < 1e-6, (name, off)
    peaks = np.array([max(np.abs(run.extrema(state))) for state in sim.state_names])
    assert np.all(maximum <= np.maximum(peaks, np.abs(sim.net.x0_default)) * (1 + 1e-9) + 1e-300), (name, maximum, peaks)
    print('[PASS] %s: scales with and without a record within %.1e, maxima %.3f .. %.3f of the peaks'
          % (name, off, np.min(maximum / np.maximum(peaks, 1e-300)), np.max(maximum / np.maximum(peaks, 1e-300))))
    return maximum


def growing(sliding=False):
    ckt = P.Circuit('Growing')
    ckt.C('C1', 'a', '0', 1.0, 1.0)
    ckt.G('G1', '0', 'a', {'v(a)': 1e9})
    ckt.V('V1', 'p', '0', 1.0)
    ckt.R('R1', 'p', 'b', 1.0)
    ckt.C('C2', 'b', '0', 1e-6, 0.0)
    ckt.Comparator('q', 'v(b)', 0.2)
    ckt.SW('S1', 'b', 'c', 0.01 if sliding else 1.0, P.INF, 'q')
    ckt.R('R2', 'c', '0', 0.04 if sliding else 1e3)
    return ckt


def overflow():
    T, crossing = 1e-6, 1e-6 * np.log(1 / 0.8)
    for precision in ('required', 'fast', 'full'):
        for sliding in (False, True):
            sim = P.Simulator(growing(sliding), T, {}, precision=precision)
            run = sim.transient(0.34 * T, nsamp=2)
            assert abs(run.x1[0] / np.exp(340.0) - 1) < 1e-9, run.x1
            first = run.events[0]
            assert abs(first['t'] - crossing) < 1e-9 * T and ('sliding' in {e['kind'] for e in run.events}) == sliding, run.events
            for call in (lambda: sim.transient(5 * T), lambda: sim.transient(0.36 * T), lambda: sim.transient(T, record=False),
                         lambda: sim.period_map(), lambda: sim.replay(np.array([1.0, 0.0]), 0.0, T, jac=True),
                         lambda: sim.steady_state(), lambda: sim.steady_state(route='newton', n_init=0)):
                try:
                    out = call()
                except P.PWLError as e:
                    words = str(e)                         # the numerical integration of the segment refuses by itself
                    assert 'overflow' in words or sliding and 'no step gives a finite state' in words, words
                    assert 'C1.v' in words and 'C2.v' not in words and 't = ' in words, words
                else:
                    raise AssertionError((precision, sliding, out))
            again = sim.transient(0.34 * T, nsamp=2)                  # the refused runs leave nothing behind
            assert np.array_equal(again.x1, run.x1), (again.x1, run.x1)
    print('[PASS] a state beyond the binary64 numbers is refused by its name and time')


def main():
    check('multiplier', multiplier, 3)
    check('full-bridge LCC', full_bridge, 2)
    check('hysteretic buck', hysteretic_buck, 3)
    check('start jump', start_jump, 2)
    want = check('two resonances', ringing, 1)
    assert want[1] > 15.0, 'the first swing of the fast capacitor is not observed: %g V' % want[1]
    check('two resonances, precise', precise_ringing, 1)
    overflow()
    print('ALL STATE-MAXIMUM TESTS PASSED.')


if __name__ == '__main__':
    main()
