"""Runs of the two backends: the recorded run has the same discrete outcome, the unrecorded run the same end state,
exact increment, end configuration and number of events, and one period the same state Jacobian.  Multiplier,
full-bridge LCC, coupled inductors with stored charge, comparator-driven buck with a delayed turn-on, and a start
that moves a capacitor onto its diode constraint.

States are compared relative to max(1, |python|) at the bar of each case.

    python -B -m tests.core.test_run_state"""
import numpy as np
import scipy.linalg as la

import pwlsim as P
from tests.support import internals
from tests.support.circuits import coupled_charge, greinacher, hysteretic_buck, lcc_fb
from tests.support.outcomes import compare_backends


def near(got, want, bar, what):
    rel = la.norm(got - want) / max(1.0, la.norm(want))
    assert rel < bar, (what, rel, bar)


def check(name, build, periods, bar, jacobian=False):
    """build(backend) -> simulator"""
    compare_backends(lambda be: build(be).transient(periods * build(be).T), name)
    py, cpp = build('python'), build('cpp')
    a, b = (sim.transient(periods * sim.T, record=False) for sim in (py, cpp))
    near(b['x'], a['x'], bar, name + ' end state')
    near(b['dx'], a['dx'], bar, name + ' increment')
    assert b['key'] == a['key'], (name, b['key'], a['key'])
    assert b['n_ev'] == a['n_ev'], (name, b['n_ev'], a['n_ev'])
    if jacobian:
        n = py.net.n
        a, b = (sim.replay(sim.net.x0_default.copy(), 0.0, sim.T, jac=True) for sim in (py, cpp))
        assert not a['jac_bad'] and not b['jac_bad'], name
        ja, jb = a['Jz'][:n, :n], b['Jz'][:n, :n]
        scale = np.maximum(1e-12, internals.state_maximum(py))
        balance = scale[None, :] / scale[:, None]
        near(jb * balance, ja * balance, 1e-10, name + ' Jacobian, scaled by the states')
        near(jb, ja, 1e-6, name + ' Jacobian')
    assert py.backend_stats()['cpp'] == 0 and cpp.backend_stats()['python'] == 0, name
    print('[PASS] %s: %d periods%s' % (name, periods, ' and the Jacobian of one' if jacobian else ''))


def multiplier(be):
    ckt, gates, T, _ = greinacher(stages=2)
    return P.Simulator(ckt, T, gates, steps=64, backend=be)


def full_bridge(be):
    ckt, gates, T, _ = lcc_fb()
    return P.Simulator(ckt, T, gates, steps=80, backend=be)


def coupled(be):
    return P.Simulator(coupled_charge(), 1e-5, {}, steps=50, backend=be)


def start_jump(be):
    """C2 starts 10 V across an ideal diode that clamps at 0.7 V"""
    ckt = P.Circuit('StartJump')
    ckt.V('V1', 'p', '0', 10.0)
    ckt.C('C1', 'p', 'n1', 1e-6, v0=0.0)
    ckt.D('D1', 'n1', '0', vf=0.7, ron=0.0, roff=1e9)
    ckt.C('C2', 'n1', '0', 1e-6, v0=10.0)
    ckt.R('R1', 'n1', '0', 100.0)
    return P.Simulator(ckt, 1e-5, {}, steps=50, backend=be)


def main():
    check('multiplier', multiplier, 10, 1e-8, jacobian=True)
    check('full-bridge LCC', full_bridge, 8, 1e-7, jacobian=True)
    check('coupled charge', coupled, 5, 1e-8, jacobian=True)
    check('hysteretic buck', hysteretic_buck, 10, 1e-8)
    check('start jump', start_jump, 2, 1e-9)
    print('ALL RUN-STATE TESTS PASSED.')


if __name__ == '__main__':
    main()
