"""One run asked in different ways: the unrecorded run has the end state, end configuration and number of events of the recorded
one, its increment is the difference of its end states, and the state Jacobian of a period is the central difference of the
period map.  Multiplier, full-bridge LCC, coupled inductors with stored charge, comparator-driven buck with a delayed turn-on,
and a start that moves a capacitor onto its diode constraint.

States are compared relative to max(1, |state|) at the bar of each case.

    python -B -m tests.core.test_run_state"""
import numpy as np
import scipy.linalg as la

import pwlsim as P
from tests.support import internals
from tests.support.circuits import coupled_charge, greinacher, hysteretic_buck, lcc_fb


def near(got, want, bar, what):
    rel = la.norm(got - want) / max(1.0, la.norm(want))
    assert rel < bar, (what, rel, bar)


def check(name, build, periods, bar, jacobian=False):
    """build(backend) -> simulator"""
    sim = build('cpp')
    recorded, run = sim.transient(periods * sim.T), sim.transient(periods * sim.T, record=False)
    near(run['x'], recorded.x1, bar, name + ' end state')
    near(run['x_start'], recorded.x0, bar, name + ' start state')
    near(run['dx'], run['x'] - run['x_start'], bar, name + ' increment')
    assert run['key'] == recorded.final_key, (name, run['key'], recorded.final_key)
    assert run['n_ev'] == recorded.info['events'], (name, run['n_ev'], recorded.info['events'])
    if jacobian:
        x, n = np.asarray(recorded.x1, float), sim.net.n
        scale = np.maximum(1e-12, internals.state_maximum(sim))
        period = lambda x, **kw: sim.replay(x, 0.0, sim.T, **kw)
        run = period(x, jac=True)
        assert not run['jac_bad'], name
        differences = np.empty((n, n))
        for k in range(n):
            step = np.zeros(n)
            step[k] = 1e-6 * scale[k]
            differences[:, k] = (period(x + step)['x'] - period(x - step)['x']) / (2 * step[k])
        balance = scale[None, :] / scale[:, None]
        near(run['Jz'][:n, :n] * balance, differences * balance, 1e-5, name + ' Jacobian, scaled by the states')
    print('[PASS] %s: %d periods%s' % (name, periods, ' and the Jacobian of one' if jacobian else ''))


def multiplier(be):
    ckt, gates, T, _ = greinacher(stages=2)
    return P.Simulator(ckt, T, gates, steps=64)


def full_bridge(be):
    ckt, gates, T, _ = lcc_fb()
    return P.Simulator(ckt, T, gates, steps=80)


def coupled(be):
    return P.Simulator(coupled_charge(), 1e-5, {}, steps=50)


def start_jump(be):
    """C2 starts 10 V across an ideal diode that clamps at 0.7 V"""
    ckt = P.Circuit('StartJump')
    ckt.V('V1', 'p', '0', 10.0)
    ckt.C('C1', 'p', 'n1', 1e-6, v0=0.0)
    ckt.D('D1', 'n1', '0', vf=0.7, ron=0.0, roff=1e9)
    ckt.C('C2', 'n1', '0', 1e-6, v0=10.0)
    ckt.R('R1', 'n1', '0', 100.0)
    return P.Simulator(ckt, 1e-5, {}, steps=50)


def main():
    check('multiplier', multiplier, 10, 1e-8, jacobian=True)
    check('full-bridge LCC', full_bridge, 8, 1e-7, jacobian=True)
    check('coupled charge', coupled, 5, 1e-8, jacobian=True)
    check('hysteretic buck', hysteretic_buck, 10, 1e-8)
    check('start jump', start_jump, 2, 1e-9)
    print('ALL RUN-STATE TESTS PASSED.')


if __name__ == '__main__':
    main()
