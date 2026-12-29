"""The matrices of one configuration: the augmented dynamics and the outputs against the network equations G w = Sx x + Su u,
x' = Dsel w + Ddir z solved in 40 digits, a loop and a cut-set against their closed form, the first level table against the
matrix exponential, a singular configuration with the reduction off, and the factorizations an engine keeps when only storage
values change.

    python -B -m tests.core.test_configuration_matrices"""
import mpmath as mp
import numpy as np
import scipy.linalg as la

import pwlsim as P
from pwlsim import mna
from tests.support import bars, core_kernels, internals
from tests.support.circuits import coupled_charge, greinacher, lcc_fb


def near(a, b, bar, what):
    rel = la.norm(a - b) / max(1.0, la.norm(b))
    assert rel < bar, (what, rel, bar)


def exact_dynamics(net, key):
    """state rows of M of a regular configuration"""
    G, Sx, Su = mna.configuration_matrices(net, key)
    Dsel, Ddir = mna.configuration_flow(net, key)
    with mp.workdps(40):
        w = mp.matrix(G.tolist()) ** -1 * mp.matrix(np.hstack((Sx, Su)).tolist())
        M = mp.matrix(Dsel.tolist()) * w + mp.matrix(Ddir.tolist())
        return np.array(M.tolist(), dtype=float)


def check(name, sim, key):
    """configuration `key` of `sim`"""
    net = sim.net
    n, N = net.n, net.N
    view, d = sim.configuration(key), internals.dynamics(sim, key)
    at = lambda what: '%s %s %s' % (name, key, what)  # noqa: E731
    near(d['M'], view.M[:n], 1e-15, at('M of the view'))
    assert not np.any(view.M[n:]), at('inputs')
    if view.cons_x is None:
        near(view.M[:n], exact_dynamics(net, key), bars.TOOL_RESOLUTION, at('M'))
    else:
        assert la.norm(view.cons_x @ view.cons_P - np.eye(len(view.cons_x))) < 1e-12, at('cons_x cons_P')
    # the first level table is the propagator of a base step, on states that satisfy the constraints
    states = np.eye(N)
    px, pu = view.state_projection()
    states[:n] = np.hstack((px, pu))
    step = la.expm(view.M * d['h']) @ states - states
    near(d['E0'] @ states, step[:n], max(1e-12, 1e-15 * float(np.linalg.norm(view.M * d['h'], 1))), at('E0 against scipy'))
    return view


def ladder():
    ckt, gates, T, _ = lcc_fb()
    sim = P.Simulator(ckt, T, gates, steps=80)
    net = sim.net
    on = (1, 0, 0, 1)
    keys = [(0,) * (net.nsw + net.nd + net.ncq), on + (0,) * (net.nd + net.ncq),
            on + on + (0,) * (net.nd - 4 + net.ncq)]
    return sim, keys


def test_greinacher():
    ckt, gates, T, _ = greinacher(stages=2)
    sim = P.Simulator(ckt, T, gates, steps=64)
    net = sim.net
    off = (0,) * (net.nsw + net.nd + net.ncq)
    alternating = tuple(int(i % 2 == 0) for i in range(net.nsw + net.nd)) + (0,) * net.ncq
    for key in (off, alternating):
        check('greinacher', sim, key)
    print('[PASS] multiplier: matrices and level tables')


def test_full_bridge():
    sim, keys = ladder()
    for key in keys:
        check('lcc_fb', sim, key)
    print('[PASS] full-bridge LCC with an ideal transformer: matrices and level tables')


def test_coupled_charge():
    sim = P.Simulator(coupled_charge(), 1e-5, {}, steps=50)
    for key in ((0, 0), (1, 0), (0, 2), (1, 2)):
        check('coupled charge', sim, key)
    print('[PASS] coupled inductors, stored charge, PWL capacitor and transformer')


def test_ideal_loop_and_cut():
    """a capacitor loop with the source and an inductor cut-set: v1 = 10 V, one current i through L1 and L2,
    C2 v2' = (v1 - v2) / R1 - i, (L1 + L2) i' = v2; refused with the reduction off"""
    R1, C2, L1, L2 = 2.0, 2e-6, 1e-4, 2e-4
    ckt = P.Circuit('loop and cut')
    ckt.V('V1', 'n1', '0', 10.0)
    ckt.C('C1', 'n1', '0', 1e-6, v0=10.0)
    ckt.R('R1', 'n1', 'n2', R1)
    ckt.C('C2', 'n2', '0', C2)
    ckt.L('L1', 'n2', 'n3', L1)
    ckt.L('L2', 'n3', '0', L2)
    sim = P.Simulator(ckt, 1e-5, {}, steps=32)
    view = check('loop and cut', sim, ())
    assert sorted(view.constraint_kinds) == ['cut', 'loop'], view.constraint_kinds
    for v2, i in ((3.0, 0.0), (0.0, 0.5)):
        x = {'C1.v': 10.0, 'C2.v': v2, 'L1.i': i, 'L2.i': i}
        z = np.array([x[name] for name in sim.state_names] + [10.0, 1.0])
        assert np.max(np.abs(view.constraint_residual(z[:4], z[4:]))) < 1e-12
        rate = dict(zip(sim.state_names, view.M[:4] @ z))
        want = {'C1.v': 0.0, 'C2.v': ((10.0 - v2) / R1 - i) / C2, 'L1.i': v2 / (L1 + L2), 'L2.i': v2 / (L1 + L2)}
        for name, value in want.items():
            bars.assert_agree(rate[name], value, name, scale=max(abs(value), 1.0))
    # the source that moves at 1 V/s drives its rate into C1, and the current C1 through itself
    dx, dy = (rows[:, sim.net.ui['V1']] for rows in view.source_rate_rows())
    bars.assert_agree(dx, [float(name == 'C1.v') for name in sim.state_names], 'rates of the states', scale=1.0)
    current = dict(zip(sim.net.out_names, dy))
    for name, value in (('C1.i', 1e-6), ('V1.i', -1e-6), ('R1.i', 0.0), ('C2.i', 0.0), ('L1.i', 0.0)):
        bars.assert_agree(current[name], value, name, scale=1e-6)
    # a row over the states along the constraints: v1 stands, i1 and i2 move as one
    row, size = view.projected([1.0, 0.0, 1.0, -1.0])
    assert np.all(np.abs(row) <= 1e-12 * size), (row, size)
    try:
        P.Simulator(ckt, 1e-5, {}, steps=32, reduce=False).configuration(())
    except P.SingularConfigError:
        pass
    else:
        raise AssertionError('not refused without reduction')
    print('[PASS] ideal loop and cut-set: the reduced matrices, the refusal without reduction')


def test_factors_kept():
    """a change of C and L leaves the resistive matrix: the engine rebuilt for it keeps the three factorizations and
    builds no configuration ahead"""
    sim, keys = ladder()
    for key in keys:
        status, message, _ = core_kernels.lookup_configuration(core_kernels.engine_handle(sim), key, sim.net)
        assert status == 0, message
    assert sim.cache_stats()['lu'] == 3, sim.cache_stats()
    sim.ckt.set('Cs', 680e-9)
    sim.ckt.set('Lr', 15e-6)
    handle = core_kernels.engine_handle(sim)
    stats = sim.cache_stats()
    assert stats['lu'] == 3 and stats['configs'] == 0, stats
    for key in keys:
        status, message, found = core_kernels.lookup_configuration(handle, key, sim.net)
        assert status == 0, message
        fresh = P.Simulator(sim.ckt, sim.T, sim.gates, steps=80).configuration(key)
        near(found['M'], fresh.M[:sim.net.n], bars.TOOL_RESOLUTION, 'M after the change')
    print('[PASS] factorizations kept across a change of C and L')


def main():
    for test in (test_greinacher, test_full_bridge, test_coupled_charge, test_ideal_loop_and_cut, test_factors_kept):
        test()
    print('ALL CONFIGURATION-MATRIX TESTS PASSED.')


if __name__ == '__main__':
    main()
