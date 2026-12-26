"""The running maximum of the state magnitudes after a run (StateScales.maximum) and the class and energy scales taken
from it: the same on both backends and with or without a record, and at least the magnitude of the end state.  Circuits
whose configurations have guards (every base step is observed) and circuits without (observed_steps), one of them in the
precise arithmetic.

    python -B -m tests.core.test_state_maximum"""
import numpy as np

import pwlsim as P
from pwlsim.integrate import OBSERVED_STEPS, observed_steps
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
    return P.Simulator(ckt, 2e-3, {}, steps=50, backend=be, precision=precision)


def precise_ringing(be):
    return ringing(be, 'full')


def observed(build, backend, record, periods):
    sim = build(backend)
    run = sim.transient((periods + 0.37) * sim.T, record=record)
    maximum = internals.state_maximum(sim).copy()
    if not record:
        assert np.all(maximum >= np.abs(run['x']) * (1 - 1e-12)), (backend, 'below the end state')
    return np.r_[maximum, np.asarray(sim.scales.viq, float), sim.scales.energy, sim.scales.signal]


def check(name, build, periods):
    want = observed(build, 'python', False, periods)
    for backend, record in (('python', True), ('cpp', False), ('cpp', True)):
        got = observed(build, backend, record, periods)
        off = np.max(np.abs(got - want) / np.maximum(want, 1e-12))
        assert off < 1e-6, (name, backend, record, off)
    print('[PASS] %s' % name)
    return want


def test_observed_steps():
    """the steps observed do not depend on how the interval is cut into chunks"""
    m = OBSERVED_STEPS
    whole = observed_steps(0, 700)
    assert whole.tolist() == [*range(m), *(m + 2 ** j - 1 for j in range(10) if m + 2 ** j <= 700)]
    parts = [k + observed_steps(k, 7) for k in range(0, 700, 7)]
    assert np.array_equal(np.concatenate(parts), whole)


def main():
    test_observed_steps()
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
