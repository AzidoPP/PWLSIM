"""The pair arithmetic of stiff configurations (cpp/src/precise_flow.cpp) against exact rational and 80-digit arithmetic on random
pairs over 60 binades with exact zeros: products of pair matrices, the elimination, rows times a pair vector, a table step, the
exponential levels, the Taylor series and its sum, the record's moments of a piece (the mean of the state and of its outer
product), the null spaces and the generalized inverse of a singular network matrix; and the certified solve of a configuration
whose binary64 factorization is rejected.

The unit of the pair operations is 2^-100: each result is held against that unit times the number of operations and the sizes
that enter it.

    python -B -m tests.core.test_pair_arithmetic"""
import os

for _v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[_v] = '1'

import warnings  # noqa: E402
from fractions import Fraction  # noqa: E402

import mpmath as mp  # noqa: E402
import numpy as np  # noqa: E402

import pwlsim as P  # noqa: E402
from pwlsim import mna  # noqa: E402
from pwlsim._core import pointer  # noqa: E402
from tests.repro import mp_reference  # noqa: E402
from tests.support import core_kernels  # noqa: E402

UNIT, TERMS = 2.0 ** -100, 16
TILE = 1 / 16               # norm of the generator times the width of a tile: the series ends below 1e-32


def kernel(op, dims, inputs, size):
    lib = core_kernels.library()
    x = np.ascontiguousarray(np.concatenate([np.ravel(np.asarray(v, dtype=float)) for v in inputs]))
    out = np.empty(size)
    assert lib.pwl_test_pair_kernel(op, pointer(np.asarray(dims, dtype=np.int32)), pointer(x), pointer(out)) == 0, \
        lib.pwl_last_error_message()
    return out


def exact(pair):
    """the pair as an array of fractions"""
    return np.vectorize(lambda a, b: Fraction(float(a)) + Fraction(float(b)), otypes=[object])(*pair)


def read(out, shape):
    """a result of the core, its high words and then its low words, as fractions"""
    size = int(np.prod(shape))
    return exact((out[:size].reshape(shape), out[size:2 * size].reshape(shape)))


def within(got, want, size, what):
    error = np.max(np.abs((got - want).astype(object)).astype(float) / np.maximum(np.asarray(size, dtype=float), 1e-300))
    assert error <= UNIT, (what, error / UNIT)


def pairs(rng, shape, zeros=0.2, span=30):
    hi = rng.standard_normal(shape) * np.exp2(rng.integers(-span, span, shape))
    hi[rng.random(shape) < zeros] = 0.0
    lo = hi * rng.uniform(-1, 1, shape) * 2.0 ** -53
    total = hi + lo
    return total, lo - (total - hi)


def matrix(x):
    """fractions as an mpmath matrix"""
    return mp.matrix([[mp.mpf(v.numerator) / v.denominator for v in row] for row in np.atleast_2d(x)])


def near(got, want, scale, bar, what):
    """got (fractions) against an mpmath matrix"""
    error = max(abs(a - b) for a, b in zip(matrix(got), want)) / scale
    assert error <= bar, (what, float(error / bar))


def test_products():
    rng = np.random.default_rng(20261213)
    for _ in range(40):
        n, N, K = (int(v) for v in rng.integers(1, 12, 3))
        N = max(N, n)
        a, b, x, E, z = (pairs(rng, s) for s in ((n, K), (K, N), (K,), (n, N), (N,)))
        A, B, X, Q, Z = map(exact, (a, b, x, E, z))
        within(read(kernel(0, (n, K, N), (*a, *b), 2 * n * N), (n, N)), A.dot(B), 8 * K * np.abs(a[0]) @ np.abs(b[0]), 'product')
        within(read(kernel(3, (n, K), (*a, *x), 2 * n), (n,)), A.dot(X), 8 * K * np.abs(a[0]) @ np.abs(x[0]), 'rows times a vector')
        step = Z.copy()
        step[:n] += Q.dot(Z)
        size = np.abs(z[0]).copy()
        size[:n] += np.abs(E[0]) @ np.abs(z[0])
        within(read(kernel(5, (n, N), (*E, *z), 2 * N), (N,)), step, 8 * (N + 1) * size, 'step')
        # the elimination by its residual: the entries of a and of the solution, grown by the pivots
        g, rhs = pairs(rng, (n, n), zeros=0.0, span=8), pairs(rng, (n, 3))
        out = kernel(1, (n, 3), (*g, *rhs), 6 * n + 1)
        assert out[-1] == 1, 'solve: found singular'
        w = read(out[:-1], (n, 3))
        size = np.abs(g[0]) @ np.abs(w.astype(float)) + np.abs(rhs[0])
        within(exact(g).dot(w), exact(rhs), 8 * n * n * 2.0 ** 16 * np.max(size, axis=0), 'solve')
    singular = kernel(1, (2, 1), (np.ones((2, 2)), np.zeros((2, 2)), np.ones((2, 1)), np.zeros((2, 1))), 5)
    assert singular[-1] == 0, 'an exactly singular matrix is solved'
    print('[PASS] pair products, rows, steps and elimination against exact arithmetic')


def test_exponentials():
    rng = np.random.default_rng(7)
    with mp.workdps(80):
        for _ in range(12):
            n = int(rng.integers(1, 6))
            N = n + int(rng.integers(0, 3))
            m = pairs(rng, (N, N), zeros=0.4, span=6)
            m[0][n:], m[1][n:] = 0.0, 0.0
            z = np.array(pairs(rng, (N,), zeros=0.0, span=6))
            M, Z = matrix(exact(m)), matrix(exact(z)).T
            norm, big = float(np.abs(m[0]).sum(axis=0).max()) or 1.0, float(np.max(np.abs(z[0])))
            top = (m[0][:n], m[1][:n])
            # the levels e^(M h 2^-j) - 1 of a step of norm 1
            h, count = 1.0 / norm, 3
            out = kernel(2, (n, N, count), (*top, [h]), 2 * (count + 1) * n * N).reshape(count + 1, -1)
            for j, level in enumerate(out):
                want = (mp.expm(M * (mp.mpf(h) / 2 ** j)) - mp.eye(N))[:n, :]
                near(read(level, (n, N)), want, mp.mpf(2) ** -j, 2000 * UNIT * N, 'level')
            # the Taylor series over a tile and its sum at a point inside it
            width, u = TILE * h, float(rng.random())
            out = kernel(4, (n, N, TERMS), (*top, [width], *z, [u]), 2 * N)
            want = mp.expm(M * (mp.mpf(width) * mp.mpf(u))) * Z
            near(read(out, (1, N)), want.T, big, 2000 * UNIT * N, 'series')
            # means over up to 20 time scales: int e^(M t) z dt, and of the outer product by the blocks of [[M, z z^T], [0, -M^T]]
            duration = float(rng.uniform(0.1, 20.0)) / norm
            t = mp.mpf(duration)
            block = mp.zeros(N + 1)
            block[:N, :N], block[:N, N] = M * t, Z
            mean = mp.expm(block)[:N, N]
            size = max(abs(v) for v in mean) + big
            near(read(kernel(6, (N,), (*m, [duration], *z), 2 * N), (1, N)), mean.T, size, 2000 * UNIT * 20 * N, 'mean')
            block = mp.zeros(2 * N)
            block[:N, :N], block[:N, N:], block[N:, N:] = M * t, Z * Z.T, -M.T * t
            flow = mp.expm(block)
            second = flow[:N, N:] * mp.expm(M.T * t)
            size = max(abs(v) for v in second) + big * big
            near(read(kernel(7, (N,), (*m, [duration], *z), 2 * N * N), (N, N)), second, size, 2000 * UNIT * 20 * N, 'outer product')
    print('[PASS] exponential levels, series and moments in pair arithmetic against 80 digits')


def test_null_spaces():
    """floating islands of conductances over 20 decades: the potentials of an island are free, the currents into it sum to zero"""
    rng = np.random.default_rng(3)
    for islands in ((4,), (3, 2), (5, 1, 3)):
        n = sum(islands)
        G, first = np.full((n, n), Fraction(0), dtype=object), 0
        for size in islands:
            for a in range(first, first + size):
                for b in range(first, a):
                    g = Fraction(float(10.0 ** rng.uniform(-10, 10)))
                    G[a, a] += g
                    G[b, b] += g
                    G[a, b] -= g
                    G[b, a] -= g
            first += size
        high = G.astype(float)
        low = np.vectorize(lambda x, y: float(x - Fraction(float(y))), otypes=[float])(G, high)
        bound = np.abs(high) * np.finfo(float).eps ** 2
        out = kernel(8, (n,), (high, low, bound), 1 + 5 * n * n)
        k = int(out[0])
        assert k == len(islands), (islands, k)
        spaces = out[1:1 + 4 * n * k].reshape(4, n, k)
        inverse = out[1 + 4 * n * k:1 + 4 * n * k + n * n].reshape(n, n)
        for hi, lo, what in ((spaces[0], spaces[1], 'left'), (spaces[2], spaces[3], 'right')):
            basis, first = exact((hi, lo)), 0
            assert np.linalg.matrix_rank(hi) == k, (what, hi)
            for size in islands:                      # constant on an island
                part = basis[first:first + size]
                within(part, np.tile(part[:1], (size, 1)), np.maximum(np.abs(hi[first:first + size]), np.abs(hi).max() * 1e-3) * 2.0 ** 24,
                       what + ' null vector')
                first += size
        x = rng.standard_normal((n, 2))
        b = high @ x
        w = inverse @ b
        assert np.max(np.abs(high @ w - b)) <= 1e-9 * np.max(np.abs(high)) * np.max(np.abs(x)), islands
    print('[PASS] null spaces and generalized inverse of floating islands')


def certify(sim, key, G, rhs):
    """(solution or None, rcond) of the certified solve on the given matrix"""
    out, rcond, ok = np.empty_like(rhs), np.empty(1), np.empty(1, dtype=np.int32)
    k = np.asarray(key, dtype=np.int32)
    lib, handle = core_kernels.library(), core_kernels.engine_handle(sim)
    status = lib.pwl_test_certified_solve(handle, pointer(k), len(k), pointer(G), pointer(rhs), rhs.shape[1], pointer(out),
                                          pointer(rcond), pointer(ok))
    assert status == 0, lib.pwl_engine_last_error(handle)
    return (out if ok[0] else None), float(rcond[0])


def test_certified_solve():
    """a resistance r = 1e-12 .. 1e-18 ohm between two capacitor nodes, beside 10 kOhm to ground: the node voltages are the
    capacitor voltages, the capacitor currents follow by KCL.  With all three at 1 V no current flows through r, and the
    current of the last capacitor is that of the load, 1 / (r / Rl) times below the entries it is the difference of"""
    certified = []
    for r in (1e-12, 1e-15, 1e-18, 1e-21, 1e-24, 1e-27, 1e-30, 1e-33, 1e-36, 1e-40):
        elements = [('C', 'C1', 'a', '0', 1e-6, 10.0), ('SW', 'S', 'a', 'b', 1e-9, float('inf'), 'g'),
                    ('C', 'Cb', 'b', '0', 0.1e-6, 0.0), ('R', 'R2', 'b', 'c', r), ('C', 'Cc', 'c', '0', 1e-6, 0.0),
                    ('R', 'Rl', 'c', '0', 1e4)]
        sim = P.Simulator(mp_reference.to_pwlsim(P, elements), 1e-3, {'g': [(0.5e-3, 1e-3)]})
        net = sim.net
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            sim.transient(1e-3, nsamp=2)
        for on in (0, 1):
            G, Sx, Su = mna.configuration_matrices(net, (on,))
            va, vb, vc = 3.0, 2.0, 2.0
            states = np.array([[va], [vb], [vc]])[[('C1.v', 'Cb.v', 'Cc.v').index(name) for name in net.x_names]]
            w, _ = certify(sim, (on,), np.ascontiguousarray(G), np.ascontiguousarray(Sx @ states))
            if w is None:
                continue
            voltage = [w[net.nid[name], 0] for name in ('a', 'b', 'c')]
            np.testing.assert_allclose(voltage, [va, vb, vc], rtol=1e-15)
            switch = (va - vb) / 1e-9 if on else 0.0
            current = {name: w[net.nn + net.br[name], 0] for name in ('C1', 'Cb', 'Cc')}
            np.testing.assert_allclose([current['C1'], current['Cb']], [-switch, switch], rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(current['Cc'], -vc / 1e4, rtol=1e-12, atol=16 * UNIT * vc / r)
            certified.append((r, on))
    assert {(1e-18, 0), (1e-18, 1)} <= set(certified), certified
    print('[PASS] certified solve: node voltages and currents exact down to %.0e ohm beside 10 kOhm' % min(r for r, _ in certified))


def main():
    failed = False
    for test in (test_products, test_exponentials, test_null_spaces, test_certified_solve):
        try:
            test()
        except Exception as e:  # noqa: BLE001
            failed = True
            print('[FAIL] %s: %s: %s' % (test.__name__, type(e).__name__, e))
    if failed:
        raise SystemExit(1)
    print('ALL PAIR-ARITHMETIC TESTS PASSED.')


if __name__ == '__main__':
    main()
