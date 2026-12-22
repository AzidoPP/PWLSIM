"""The powers of the standard step of the Python backend, filled on demand: every row against the matrix exponential, the
same rows whatever steps were asked for before, and their bytes in the account of the cache.

    python -B -m tests.core.test_power_table"""
import numpy as np
import scipy.linalg as la

import pwlsim as P
from tests.support import internals
from tests.support.circuits import greinacher


def _configurations(chunk):
    circuit, gates, period, _ = greinacher()
    sim = P.Simulator(circuit, period, gates, chunk=chunk, steps=80, backend='python')
    sim.transient(0.5 * period, nsamp=2)
    return sim, [a for a in internals.configurations(sim) if a.dyn is not None]


def test_rows():
    """rows P[k] = e^{M h (k + 1)} - I on the constraint manifold; a chunk beyond the width widens the table"""
    sim, built = _configurations(chunk=8)
    _, fresh = _configurations(chunk=8)
    worst = 0.0
    for a, b in zip(built, fresh):
        table = internals.power_table(a, 20)
        assert len(table) == 20 and a.dyn.width >= 20
        for steps in (3, 5, 20):                             # the same rows in several requests
            np.testing.assert_array_equal(internals.power_table(b, steps), table[:steps])
        for k in (0, 7, 19):
            state = np.ones(len(a.M))
            if a.manifold() is not None:
                Z, K = a.manifold()
                state = state - Z @ (K @ state)
            exact = la.expm(a.M * (a.dyn.h * (k + 1))) @ state
            worst = max(worst, float(np.max(np.abs(state + table[k] @ state - exact)) / np.max(np.abs(exact))))
    assert worst < 1e-10, worst
    print('PASS powers of %d configurations against the exponential: %.1e' % (len(built), worst))


def test_account():
    """the bytes the cache counts are those of the arrays it holds, after the tables have grown"""
    sim, built = _configurations(chunk=8)
    for a in built:
        internals.power_table(a, 30)
    held = sum(x.nbytes for a in built for d in (a.dyn, *a.dyn.strides.values()) for x in (d.E, d.Erev, d.P, d.psi1)
               if x is not None)
    stats = sim.cache_stats()
    assert stats['dyn_mb'] == round(held / 2 ** 20, 1) and internals.python_cache(sim).active_bytes == held, (held, stats)
    print('PASS %d bytes of %d propagators' % (held, len(built)))


if __name__ == '__main__':
    test_rows()
    test_account()
