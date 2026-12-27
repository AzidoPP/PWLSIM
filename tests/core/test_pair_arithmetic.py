"""The pair arithmetic of stiff configurations: one arithmetic on both backends.

- kernels: the pair operations of precise.py and precise_flow.cpp (products of pair matrices, the elimination, the
  null spaces of a singular matrix, the exponential levels, rows times a pair vector, the Taylor series and its sum,
  a table step, the record's moments of a piece: the mean of the state and of its outer product) give bit-identical results
  on the same inputs: random pairs over 60 binades with exact zeros, and the inputs of every configuration of the
  frozen fixtures, the near-ideal two-diode circuit of tests/repro and the P1 doubler with an ESR (precision='full':
  each configuration's matrix, stamp low words and right-hand sides of its solve from the exact stamps, its pair
  generator and base step for the levels, series and steps).  Both perform the same operations in the same order
  (exact products, running two-sums, the products with a low word in binary64, the accurate pair sum).
  The binary64 inputs themselves (the reduced equations, the constraint normals and projector of a constrained
  configuration, the base step from the eigenvalues) are each backend's own results and may differ by rounding."""
import os
import types
import warnings

for _v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[_v] = '1'

import ctypes  # noqa: E402

import numpy as np  # noqa: E402

import pwlsim as P  # noqa: E402
from pwlsim import _cpp_backend as cb  # noqa: E402
from pwlsim import mna, precise  # noqa: E402
from tests.repro import circuits, mp_reference  # noqa: E402
from tests.support import core_kernels, internals  # noqa: E402
from tests.support import frozen as FX  # noqa: E402


def _kernel(op, dims, inputs, size):
    lib = core_kernels.library()
    d = np.asarray(dims, dtype=np.int32)
    x = np.ascontiguousarray(np.concatenate([np.ravel(np.asarray(v, dtype=float)) for v in inputs]))
    out = np.empty(size)
    rc = lib.pwl_test_pair_kernel(op, d.ctypes.data_as(cb.c_i32p), x.ctypes.data_as(cb.c_dptr),
                                  out.ctypes.data_as(cb.c_dptr))
    assert rc == 0, lib.pwl_last_error_message()
    return out


def _same(label, ours, theirs):
    ours = np.ravel(np.asarray(ours, dtype=float))
    assert ours.shape == theirs.shape, (label, ours.shape, theirs.shape)
    assert np.array_equal(ours, theirs), (label, int(np.sum(ours != theirs)), np.max(np.abs(ours - theirs)))


def matmul(a, b):
    m, K = a[0].shape
    cols = b[0].shape[1]
    theirs = _kernel(0, (m, K, cols), (a[0], a[1], b[0], b[1]), 2 * m * cols)
    _same('matmul', precise.pair_matmul(a, b), theirs)


def solve(a, b):
    n, m = b[0].shape
    theirs = _kernel(1, (n, m), (a[0], a[1], b[0], b[1]), 2 * n * m + 1)
    ours = precise.pair_solve((a[0].copy(), a[1].copy()), (b[0].copy(), b[1].copy()))
    assert (ours is not None) == bool(theirs[-1]), 'solve: singular on one backend only'
    if ours is not None:
        _same('solve', ours, theirs[:-1])


def levels(M, n, h, top):
    N = M[0].shape[1]
    theirs = _kernel(2, (n, N, top), (M[0][:n], M[1][:n], [h]), 2 * (top + 1) * n * N)
    ours = precise.physical_levels(M, n, h, top)
    _same('levels', [x for level in ours for x in level], theirs)
    return ours


def _flow(M, n, h):
    return types.SimpleNamespace(state_count=n, h=h, generator=precise.PairRows(M[0][:n], M[1][:n]))


def rows_times(R, x):
    theirs = _kernel(3, R[0].shape, (R[0], R[1], x[0], x[1]), 2 * R[0].shape[0])
    _same('rows times a vector', precise.PairRows(R[0], R[1]) @ x, theirs)


def series(M, n, h, z, u):
    N = M[0].shape[1]
    theirs = _kernel(4, (n, N, precise.SERIES_TERMS), (M[0][:n], M[1][:n], [h], z[0], z[1], [u]), 2 * N)
    trajectory = types.SimpleNamespace(flow=_flow(M, n, h))
    terms = precise._Trajectory.series(trajectory, z, 0)
    _same('series and combine', precise._Trajectory.combine(terms, u), theirs)


def step(E, z):
    n, N = E[0].shape
    theirs = _kernel(5, (n, N), (E[0], E[1], z[0], z[1]), 2 * N)
    trajectory = types.SimpleNamespace(flow=types.SimpleNamespace(state_count=n))
    _same('step', precise._Trajectory.apply(trajectory, z, precise.PairRows(E[0], E[1])), theirs)


def moments(M, z, duration):
    N = M[0].shape[0]
    theirs = _kernel(6, (N,), (M[0], M[1], [duration], z[0], z[1]), 2 * N)
    _same('mean', precise.pair_mean(M, (z[0], z[1]), duration), theirs)
    theirs = _kernel(7, (N,), (M[0], M[1], [duration], z[0], z[1]), 2 * N * N)
    _same('gramian', precise.pair_gramian(M, (z[0], z[1]), duration), theirs)


def null_spaces(net, G):
    """the null spaces and the generalized inverse of a singular network matrix G, on both backends"""
    n, a, bound = len(G), precise.exact_stamps(net, G), mna.stamp_uncertainty(net, G)
    left, right, inverse = precise.null_spaces(a, bound)
    theirs = _kernel(8, (n,), (*a, bound), 1 + 5 * n * n)
    k = int(theirs[0])
    _same('null spaces', np.concatenate([np.ravel(x) for x in (*left, *right, inverse)]), theirs[1:1 + 4 * n * k + n * n])


def _pairs(rng, shape, zeros=0.2):
    hi = rng.standard_normal(shape) * np.exp2(rng.integers(-30, 30, shape))
    hi[rng.random(shape) < zeros] = 0.0
    lo = hi * rng.uniform(-1, 1, shape) * 2.0 ** -53
    return precise._two_sum(hi, lo)


def test_random_kernels():
    rng = np.random.default_rng(20261213)
    for _ in range(40):
        n, N, K = (int(v) for v in rng.integers(1, 12, 3))
        N = max(N, n)
        matmul(_pairs(rng, (n, K)), _pairs(rng, (K, N)))
        a = _pairs(rng, (n, n), zeros=0.0)
        solve(a, _pairs(rng, (n, 3)))
        rows_times(_pairs(rng, (n, K)), np.array(_pairs(rng, (K,))))
        M = _pairs(rng, (N, N), zeros=0.5)
        M = (M[0] * 1e-3, M[1] * 1e-3)
        norm = np.abs(M[0][:n]).sum(axis=0).max()
        h = 1.0 / max(norm, 1e-300)
        levels(M, n, h, 3)
        z = np.array(_pairs(rng, (N,)))
        series(M, n, P.constants.TAYLOR_NORM_LIMIT / 4 * h, z, float(rng.random()))
        step(_pairs(rng, (n, N)), z)
        # a generator (rows n.. zero) over up to 40 of its time scales
        G = (M[0].copy(), M[1].copy())
        G[0][n:], G[1][n:] = 0.0, 0.0
        moments(G, z, float(rng.uniform(0.1, 40.0)) / max(np.abs(G[0]).sum(axis=0).max(), 1e-300))
    print('[PASS] pair kernels bit-identical on both backends (random inputs)')


def _cases():
    for name in sorted(f[:-5] for f in os.listdir(FX.FIXDIR) if f.endswith('.json')):
        d = FX.load(name)
        yield name, (lambda d=d: FX.load_sim(d, P)), d['T']
    elements, gates, period = circuits.share2d(1e-9)
    yield 'share2d 1e-9', (lambda: P.Simulator(mp_reference.to_pwlsim(P, elements), period, gates)), period
    d = FX.with_esr(FX.load('doubler_jump_0p4171'), 'C1', 1e-6)
    yield 'P1 doubler, ESR 1e-6', (lambda d=d: FX.load_sim(d, P)), d['T']


def test_fixture_kernels():
    """The kernels on the inputs of every configuration the Python backend visits with precision='full'."""
    warnings.simplefilter('ignore')
    count = reduced = 0
    old = os.environ.get('PWLSIM_BACKEND')
    os.environ['PWLSIM_BACKEND'] = 'cpp'          # the run on C++, its configurations materialised in Python
    try:
        runs = []
        for name, make, period in _cases():
            sim = make()
            sim.precision = 'full'
            sim.transient(period, nsamp=4).pieces
            runs.append((name, sim))
    finally:
        if old is None:
            del os.environ['PWLSIM_BACKEND']
        else:
            os.environ['PWLSIM_BACKEND'] = old
    for name, sim in runs:
        net = sim.net
        n = net.n
        for a, d in internals.cached_dynamics(sim):
            flow = d.physical
            if flow is None:
                continue
            matrix, rhs, replaced, _ = net.physical_system(a.key, a.cons_x is not None)
            solve(precise.exact_stamps(net, matrix, replaced), precise.pair(rhs))
            if a.cons_x is not None:
                null_spaces(net, mna.configuration_matrices(net, a.key)[0])
                reduced += 1
            M = flow.rows[0]
            levels(M, n, flow.h, flow.top)
            rows_times((M[0][:n], M[1][:n]), np.array(precise.pair(a.M[0])))
            z = np.array(precise.pair(np.linspace(1.0, 2.0, net.N)))
            series(M, n, np.ldexp(flow.h, -flow.top), z, 0.6180339887498949)
            step(flow._levels[0], z)
            moments(M, z, 1.37 * flow.h)
            count += 1
        assert count, name
    assert reduced
    print('[PASS] pair kernels bit-identical on both backends on the inputs of %d configurations of the fixtures'
          % count)


def _certify(sim, key, matrix, rhs):
    """(solution or None, rcond) of the C++ certified solve on the given matrix."""
    lib = core_kernels.library()
    handle = core_kernels.engine_handle(sim)
    k = np.asarray(key, dtype=np.int32)
    G = np.ascontiguousarray(matrix, dtype=float)
    b = np.ascontiguousarray(rhs, dtype=float)
    out = np.empty_like(b)
    rcond, ok = ctypes.c_double(), ctypes.c_int32()
    rc = lib.pwl_test_certified_solve(handle, k.ctypes.data_as(cb.c_i32p), len(k),
                                             G.ctypes.data_as(cb.c_dptr), b.ctypes.data_as(cb.c_dptr), b.shape[1],
                                             out.ctypes.data_as(cb.c_dptr), ctypes.byref(rcond), ctypes.byref(ok))
    assert rc == 0, lib.pwl_engine_last_error(handle)
    return (out if ok.value else None), rcond.value


def test_certified_solve():
    """The certified solve of a rejected binary64 factorization, a resistance r between two capacitor nodes (the
    small-resistor circuit of test_precision_setting) for r = 1e-12 .. 1e-40 ohm: the same decision (certified or not)
    and the same solution bit for bit on both backends (the stamp low words carry the small conductance's share of a
    nodal coefficient exactly, so the pair matrix is resolved down to 1e-40 ohm beside 1 uF and 10 kOhm)."""
    from pwlsim.kernels import equilibrate
    from pwlsim.mna import configuration_matrices
    certified = []
    for r in (1e-12, 1e-15, 1e-18, 1e-21, 1e-24, 1e-27, 1e-30, 1e-33, 1e-36, 1e-40):
        elements = [('C', 'C1', 'a', '0', 1e-6, 10.0), ('SW', 'S', 'a', 'b', 1e-9, float('inf'), 'g'),
                    ('C', 'Cb', 'b', '0', 0.1e-6, 0.0), ('R', 'R2', 'b', 'c', r), ('C', 'Cc', 'c', '0', 1e-6, 0.0),
                    ('R', 'Rl', 'c', '0', 1e4)]
        sim = P.Simulator(mp_reference.to_pwlsim(P, elements), 1e-3, {'g': [(0.5e-3, 1e-3)]}, backend='cpp')
        net = sim.net
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            sim.transient(1e-3, nsamp=2).pieces
        for key in sorted(set(internals.cached_keys(sim))):
            G, Sx, Su = configuration_matrices(net, key)
            rhs = np.hstack([Sx, Su])
            _, dr, dc = equilibrate(G)
            if dr is None:
                continue
            ours, rcond = precise.certified_solve(net, G, rhs, dr, dc)
            theirs, rcond_cpp = _certify(sim, key, G, rhs)
            assert (ours is None) == (theirs is None), (r, key, 'certified on one backend only')
            if ours is not None:
                assert np.array_equal(ours, theirs) and rcond == rcond_cpp, (r, key, np.max(np.abs(ours - theirs)))
                certified.append(r)
    assert 1e-18 in certified, certified
    print('[PASS] certified solve: the same decision and solution on both backends for r = 1e-12 .. 1e-40 ohm '
          '(certified down to %.0e ohm)' % min(certified))


def main():
    failed = False
    for test in (test_random_kernels, test_fixture_kernels, test_certified_solve):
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
