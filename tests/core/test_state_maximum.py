"""The running maximum of the state magnitudes after a run (cpp StateScales::maximum) and the class and energy scales taken
from it: the same with and without a record, at least the magnitude of the end state and at most the exact peak of each state (its given start value included).
Circuits whose configurations have guards (every base step is observed) and circuits without (the first steps and the 2^j-th
after them), one of them in the precise arithmetic.

    python -B -m tests.core.test_state_maximum"""
import numpy as np

import pwlsim as P
from tests.core.test_run_state import full_bridge, multiplier, start_jump
from tests.support import internals
from tests.support.circuits import hysteretic_buck


def ringing(be, precision=None, r=1e-2):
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


def precise_ringing(be):
    return ringing(be, 'full')


def check(name, build, periods):
    seen = {}
    for record in (False, True):
        sim = build('cpp')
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


def main():
    check('multiplier', multiplier, 3)
    check('full-bridge LCC', full_bridge, 2)
    check('hysteretic buck', hysteretic_buck, 3)
    check('start jump', start_jump, 2)
    want = check('two resonances', ringing, 1)
    assert want[1] > 15.0, 'the first swing of the fast capacitor is not observed: %g V' % want[1]
    check('two resonances, precise', precise_ringing, 1)
    print('ALL STATE-MAXIMUM TESTS PASSED.')


if __name__ == '__main__':
    main()
