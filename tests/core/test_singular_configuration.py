"""A configuration whose MNA matrix is singular is reduced, whatever the condition estimator finds.

Circuit: the near-ideal series-resonant converter of tests/regression/test_near_ideal.py N4 (V_F 0.5 mV, r_on 50 uOhm).
In the configuration with Q1 and Q4 on and the body diodes of Q2 and Q3 conducting, the MNA matrix is singular in
exact arithmetic (smallest singular value of the equilibrated matrix ~1e-17 of the largest, an LU pivot ~1e-20).  The
regular / singular decision reads the reciprocal condition of the LU factors: LAPACK's estimate (dgecon) can miss the
direction of the vanishing pivot (on one platform it returned 3.9e-10), so the decision also takes the bound the factors
give, rcond <= n min|u_ii| / |A|_1 (kernels._lu_rcond, kernels.cpp factorize_lu).  Accepted as regular, the
configuration's generator has entries ~1e25 instead of ~1e8 and its tables overflow.

Checked, both backends: the configuration has its constraint row, its generator the size of the reduced one, the rcond
used is within the pivot bound."""
import math
import warnings

import numpy as np

import pwlsim as P
from pwlsim import kernels as K
from pwlsim import mna
from tests.regression import test_near_ideal as T
from tests.support import frozen as FX


def simulator(backend):
    st = FX.load('src_xf_vf1e-04')['states']
    period = 2 * math.pi / st['F']
    t_on = 1.02 * st['th_fw']
    gates = {'g1': [(0, t_on)], 'g4': [(0, t_on)], 'g2': [(period / 2, period / 2 + t_on)],
             'g3': [(period / 2, period / 2 + t_on)]}
    return P.Simulator(T.src_circ(P, st['k'], st['M'], 5e-4, 5e-5, 1e-4), period, gates, steps=400, backend=backend)


def shoot_through_key(net):
    key = [0] * (net.nsw + net.nd + net.ncq + getattr(net, 'nmode', 0))
    for j, e in enumerate(net.sw_el):
        key[j] = int(e.name in ('Q1', 'Q4'))
    for j, e in enumerate(net.d_el):
        key[net.nsw + j] = int(e.name in ('Q2.bd', 'Q3.bd', 'D1', 'D4'))
    return tuple(key)


def test_pivot_bound():
    sim = simulator('python')
    key = shoot_through_key(sim.net)
    G, _, _ = mna.configuration_matrices(sim.net, key)
    G2, _, _ = K._equilibrate_safe(G)
    from scipy.linalg import lapack
    lu, _, info = lapack.dgetrf(G2)
    anorm = np.abs(G2).sum(axis=0).max()
    bound = lu.shape[0] * np.min(np.abs(np.diagonal(lu))) / anorm
    rcond = K._lu_rcond(lu, anorm)
    print('  LU pivot bound %.2e, rcond used %.2e, dgecon %.2e' % (bound, rcond, lapack.dgecon(lu, anorm, norm='1')[0]))
    assert info == 0 and rcond <= bound < 1e-15


def cpp_configuration(sim, key):
    """(constraint rows, M_top) of the configuration built by the C++ core"""
    import ctypes
    from pwlsim import _cpp_backend as cb
    from tests.core.test_layer1 import _cpp_lookup, state_precision
    net = sim.net
    lib = cb.get_lib()
    desc, keep = cb.pack_net_desc(net, (), reduce=sim.reduce, h_base=sim.h_base, n_osc=sim.n_osc, levels=sim.levels,
                                  chunk=sim.chunk, chunk_max=sim.chunk_max, cache_mb=sim.cache_mb, alg_mb=sim.alg_mb,
                                  use_blocks=True, lazy_powers=False)
    engine = lib.pwl_engine_create(ctypes.byref(desc), None)
    state_precision(lib, engine, sim)
    try:
        rc, msg, out = _cpp_lookup(lib, engine, key, net.n, net.N, net.n_out)
        assert rc == 0, msg
        return out['n_cons'], out['M_top']
    finally:
        lib.pwl_engine_destroy(engine)


def test_reduced_on_both_backends():
    sim = simulator('python')
    key = shoot_through_key(sim.net)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        a = sim.configuration(key)
    built = {'python': (0 if a.cons_x is None else np.asarray(a.cons_x).shape[0], np.asarray(a.M)[:sim.net.n])}
    if P.cpp_available():
        built['cpp'] = cpp_configuration(sim, key)
    for backend, (rows, M) in built.items():
        size = float(np.abs(M).sum(axis=0).max())
        print('  %s: %d constraint row(s), |M_top|_1 %.2e' % (backend, rows, size))
        # the reduced generator is set by the smallest time constant r_on C_oss (5e-9 s): |M|_1 of order 1e9
        assert rows == 1 and size < 1e12, (backend, rows, size)


def main():
    test_pivot_bound()
    test_reduced_on_both_backends()
    print('ALL SINGULAR-CONFIGURATION TESTS PASSED.')


if __name__ == '__main__':
    main()
