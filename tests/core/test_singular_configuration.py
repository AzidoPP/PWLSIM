"""A configuration whose MNA matrix is singular is reduced, whatever the condition estimator finds.

Circuit: the near-ideal series-resonant converter of tests/regression/test_near_ideal.py N4 (V_F 0.5 mV, r_on 50 uOhm).
In the configuration with Q1 and Q4 on and the body diodes of Q2 and Q3 conducting, the MNA matrix is singular in
exact arithmetic (smallest singular value of the equilibrated matrix ~1e-17 of the largest, an LU pivot ~1e-20).  The
regular / singular decision reads the reciprocal condition of the LU factors: LAPACK's estimate (dgecon) can miss the
direction of the vanishing pivot (on one platform it returned 3.9e-10), so the decision also takes the bound the factors
give, rcond <= n min|u_ii| / |A|_1 (kernels.cpp factorize_lu).  Accepted as regular, the
configuration's generator has entries ~1e25 instead of ~1e8 and its tables overflow.

Checked: the configuration has its constraint row, its generator the size of the reduced one, and the solve of its matrix is
rejected."""
import math

import numpy as np
from scipy.linalg import lapack

import pwlsim as P
from pwlsim import mna
from pwlsim._core import pointer
from tests.regression import test_near_ideal as T
from tests.support import core_kernels
from tests.support import frozen as FX


def simulator(backend):
    st = FX.load('src_xf_vf1e-04')['states']
    period = 2 * math.pi / st['F']
    t_on = 1.02 * st['th_fw']
    gates = {'g1': [(0, t_on)], 'g4': [(0, t_on)], 'g2': [(period / 2, period / 2 + t_on)],
             'g3': [(period / 2, period / 2 + t_on)]}
    return P.Simulator(T.src_circ(P, st['k'], st['M'], 5e-4, 5e-5, 1e-4), period, gates, steps=400)


def shoot_through_key(net):
    key = [0] * (net.nsw + net.nd + net.ncq + getattr(net, 'nmode', 0))
    for j, e in enumerate(net.sw_el):
        key[j] = int(e.name in ('Q1', 'Q4'))
    for j, e in enumerate(net.d_el):
        key[net.nsw + j] = int(e.name in ('Q2.bd', 'Q3.bd', 'D1', 'D4'))
    return tuple(key)


def test_pivot_bound():
    sim = simulator('cpp')
    G, _, _ = mna.configuration_matrices(sim.net, shoot_through_key(sim.net))
    n = len(G)
    row = np.abs(G).max(axis=1)
    A = G / row[:, None]
    A /= np.abs(A).max(axis=0)
    lu, _, _ = lapack.dgetrf(A)
    bound = n * np.min(np.abs(np.diagonal(lu))) / np.abs(A).sum(axis=0).max()
    x, rcond, ok = np.empty((n, 1)), np.empty(1), np.ones(1, dtype=np.int32)
    status = core_kernels.library().pwl_test_lu_solve(*map(pointer, (np.ascontiguousarray(G),)), n, pointer(np.ones((n, 1))), 1,
                                                      *map(pointer, (x, rcond, ok)))
    print('  LU pivot bound %.2e, status %d, accepted %d, rcond %.2e' % (bound, status, ok[0], rcond[0]))
    assert bound < 1e-15 and not ok[0]


def test_reduced():
    sim = simulator('cpp')
    a = sim.configuration(shoot_through_key(sim.net))
    size = float(np.abs(a.M).sum(axis=0).max())
    print('  %d constraint row(s), |M|_1 %.2e' % (len(a.constraint_kinds), size))
    # the reduced generator is set by the smallest time constant r_on C_oss (5e-9 s): |M|_1 of order 1e9
    assert len(a.constraint_kinds) == 1 and size < 1e12, (a.constraint_kinds, size)


def main():
    test_pivot_bound()
    test_reduced()
    print('ALL SINGULAR-CONFIGURATION TESTS PASSED.')


if __name__ == '__main__':
    main()
