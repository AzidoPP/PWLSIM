"""The matrices of one configuration, the two backends against each other: the augmented dynamics, outputs and guard
rows, the constraint projector, the base step and its level tables, a singular configuration with the reduction off,
and the factorizations an engine keeps when only storage values change.

Two computations: bars.TOOL_RESOLUTION of each matrix's scale (tests/support/bars.py).

    python -B -m tests.core.test_configuration_matrices"""
import numpy as np
import scipy.linalg as la

import pwlsim as P
from pwlsim.errors import SingularConfigError
from pwlsim.kernels import project_propagator
from tests.support import bars, core_kernels, internals
from tests.support.circuits import coupled_charge, greinacher, lcc_fb


def near(a, b, bar, what):
    rel = la.norm(a - b) / max(1.0, la.norm(b))
    assert rel < bar, (what, rel, bar)


def check(name, sim, key):
    """configuration `key` of `sim` on both backends, its exponentials also against scipy"""
    n, N = sim.net.n, sim.net.N
    try:
        view = sim.configuration(key)
        d = internals.dynamics(sim, key)
    except SingularConfigError:
        view = None
    status, message, cpp = core_kernels.lookup_configuration(core_kernels.engine_handle(sim), key, sim.net)
    if view is None:
        assert status == 2, '%s %s: expected a singular configuration, status %d %s' % (name, key, status, message)
        return
    assert status == 0, '%s %s: status %d %s' % (name, key, status, message)
    at = lambda what: '%s %s %s' % (name, key, what)  # noqa: E731
    near(cpp['M'], view.M[:n], bars.TOOL_RESOLUTION, at('M'))
    near(cpp['Y'], view.Y, bars.TOOL_RESOLUTION, at('Y'))
    near(cpp['Cev'], view.Cev, bars.TOOL_RESOLUTION, at('Cev'))
    if view.cons_x is None:
        assert cpp['n_cons'] == 0, at('constraints')
    else:
        # the constraint rows are a basis: compare their projector, and each backend's rows with its own
        assert cpp['n_cons'] == view.cons_x.shape[0], at('constraints')
        near(cpp['cons_P'] @ cpp['cons_x'], view.cons_P @ view.cons_x, bars.TOOL_RESOLUTION, at('projector'))
        assert la.norm(cpp['cons_x'] @ cpp['cons_P'] - np.eye(cpp['n_cons'])) < 1e-12, at('cons_x cons_P')
    rel_h = abs(cpp['h'] - d.h) / max(1e-30, d.h)
    assert rel_h < bars.TOOL_RESOLUTION, at('h %r against %r' % (cpp['h'], d.h))
    assert abs(cpp['L'] - d.L) <= 1, at('L %d against %d' % (cpp['L'], d.L))
    exact = max(1e-12, 1e-15 * float(np.linalg.norm(view.M * cpp['h'], 1)))
    # the level tables are those of the configuration's minimal coordinates: G - I with G = Pi Phi Pi (Pi the
    # W-orthogonal map onto its constraints; Phi itself without constraints)
    manifold = internals.manifold(sim, key)
    near(cpp['E0'], project_propagator(la.expm(view.M * cpp['h']) - np.eye(N), manifold, 1.0)[:n], exact,
         at('E0 against scipy'))
    near(cpp['E0'], d.E[0, :n], max(bars.TOOL_RESOLUTION, 10.0 * rel_h), at('E0'))
    augmented = np.zeros((2 * N, 2 * N))
    augmented[:N, :N], augmented[:N, N:] = view.M, np.eye(N)
    near(cpp['psi1'], project_propagator(la.expm(augmented * cpp['h'])[:N, N:], manifold)[:n], exact,
         at('psi1 against scipy'))


def ladder(backend='python'):
    ckt, gates, T, _ = lcc_fb()
    sim = P.Simulator(ckt, T, gates, steps=80, backend=backend)
    net = sim.net
    on = (1, 0, 0, 1)
    keys = [(0,) * (net.nsw + net.nd + net.ncq), on + (0,) * (net.nd + net.ncq),
            on + on + (0,) * (net.nd - 4 + net.ncq)]
    return sim, keys


def test_greinacher():
    ckt, gates, T, _ = greinacher(stages=2)
    sim = P.Simulator(ckt, T, gates, steps=64, backend='python')
    net = sim.net
    off = (0,) * (net.nsw + net.nd + net.ncq)
    alternating = tuple(int(i % 2 == 0) for i in range(net.nsw + net.nd)) + (0,) * net.ncq
    for key in (off, alternating):
        check('greinacher', sim, key)
    print('[PASS] multiplier: matrices, level tables and first integrals')


def test_full_bridge():
    sim, keys = ladder()
    for key in keys:
        check('lcc_fb', sim, key)
    print('[PASS] full-bridge LCC with an ideal transformer: matrices, level tables and first integrals')


def test_coupled_charge():
    sim = P.Simulator(coupled_charge(), 1e-5, {}, steps=50, backend='python')
    for key in ((0, 0), (1, 0), (0, 2), (1, 2)):
        check('coupled charge', sim, key)
    print('[PASS] coupled inductors, stored charge, PWL capacitor and transformer')


def test_ideal_loop_and_cut():
    """a capacitor loop with the source and an inductor cut-set: reduced, or refused by both with the reduction off"""
    ckt = P.Circuit('loop and cut')
    ckt.V('V1', 'n1', '0', 10.0)
    ckt.C('C1', 'n1', '0', 1e-6, v0=10.0)
    ckt.R('R1', 'n1', 'n2', 2.0)
    ckt.C('C2', 'n2', '0', 2e-6)
    ckt.L('L1', 'n2', 'n3', 1e-4)
    ckt.L('L2', 'n3', '0', 2e-4)
    for reduce in (True, False):
        check('loop and cut, reduce=%s' % reduce, P.Simulator(ckt, 1e-5, {}, steps=32, backend='python', reduce=reduce),
              ())
    print('[PASS] ideal loop and cut-set: the reduced matrices, the refusal without reduction')


def test_factors_kept():
    """a change of C and L leaves the resistive matrix: the engine rebuilt for it keeps the three factorizations and
    builds no configuration ahead"""
    sim, keys = ladder('cpp')
    for key in keys:
        status, message, _ = core_kernels.lookup_configuration(core_kernels.engine_handle(sim), key, sim.net)
        assert status == 0, message
    assert sim.cache_stats()['lu'] == 3, sim.cache_stats()
    sim.ckt.set('Cs', 680e-9)
    sim.ckt.set('Lr', 15e-6)
    handle = core_kernels.engine_handle(sim)
    stats = sim.cache_stats()
    assert stats['lu'] == 3 and stats['configs'] == 0, stats
    status, message, cpp = core_kernels.lookup_configuration(handle, keys[1], sim.net)
    assert status == 0, message
    near(cpp['M'], sim.configuration(keys[1]).M[:sim.net.n], bars.TOOL_RESOLUTION, 'M after the change')
    print('[PASS] factorizations kept across a change of C and L')


def main():
    for test in (test_greinacher, test_full_bridge, test_coupled_charge, test_ideal_loop_and_cut, test_factors_kept):
        test()
    print('ALL CONFIGURATION-MATRIX TESTS PASSED.')


if __name__ == '__main__':
    main()
