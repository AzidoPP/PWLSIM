"""The core's linear-algebra and exponential kernels against closed forms, 60-digit references and SciPy.

    python -B -m tests.core.test_core_kernels"""
from __future__ import annotations

import ctypes
import os
from fractions import Fraction

# strip MinGW from PATH before numpy and the core are loaded: the library has no MinGW runtime dependency
os.environ["PATH"] = os.pathsep.join(p for p in os.environ.get("PATH", "").split(os.pathsep) if "mingw" not in p.lower())

import mpmath as mp  # noqa: E402
import numpy as np  # noqa: E402
import scipy.linalg as la  # noqa: E402

from pwlsim import _core  # noqa: E402
from tests.support import bars, core_kernels  # noqa: E402


def _dptr(arr: np.ndarray):
    arr = np.ascontiguousarray(arr, dtype=np.float64)
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), arr


def _assert_ok(lib, code: int):
    if code != 0:
        msg = lib.pwl_last_error_message().decode("utf-8", errors="replace")
        raise RuntimeError(f"C++ call failed ({code}): {msg}")


def test_increment_integrals(lib):
    """Independent decays, including a rectangular first QR block and a large binary scaling."""
    rates = np.geomspace(1., 32., 21)
    n = len(rates)
    flow = np.zeros((n+2, n+2))
    flow[:n, :n] = -np.diag(rates)
    flow[:n, -2] = rates

    def decay(k):
        return -np.expm1(-k)/k

    expected = np.r_[1 - decay(rates), 1., 1.]
    products = np.outer(expected, expected)
    products[:n, :n] = (1 - decay(rates)[:, None] - decay(rates)[None, :]
                          + decay(rates[:, None] + rates[None, :]))
    mean_cpp, root_cpp = np.empty(n+2), np.empty((n+2, n+2))
    _assert_ok(lib, lib.pwl_test_increment_moments(_dptr(flow)[0], n+2, 1., 1,
                                                   _dptr(mean_cpp)[0], _dptr(root_cpp)[0]))
    np.testing.assert_allclose(mean_cpp, expected, atol=2e-14, rtol=0.)
    np.testing.assert_allclose(root_cpp @ root_cpp.T, products, atol=2e-14, rtol=0.)
    matrix = np.array([[-1., 2.**80], [2.**-80, -1.]])
    count, active, scale, linear = balanced(lib, matrix)
    assert count == 2 and list(active) == [0, 1]
    np.testing.assert_array_equal(linear, matrix * scale / scale[:, None])
    assert np.abs(linear).max() <= 4., linear
    print('[PASS] exponential moment matrix and binary balance factors')


def balanced(lib, matrix):
    """(number of changing states, their indices, balance scales, balanced linear part)"""
    n = len(matrix)
    count, active = ctypes.c_int32(0), np.empty(n, dtype=np.int32)
    scale, linear = np.empty(n), np.empty(n * n)
    _assert_ok(lib, lib.pwl_test_balanced_flow(_dptr(matrix)[0], n, ctypes.byref(count),
                                               active.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), _dptr(scale)[0], _dptr(linear)[0]))
    k = count.value
    return k, active[:k], scale[:k], linear[:k * k].reshape(k, k)


def exact_moments(flow, duration):
    """(mean, second moment) over the duration of y' = flow y from [0; 1; 1], time-normalized, in 60 digits: with the linear part
    A = V diag(l) V^-1 and c = -A^-1 F [1; 1] the state is c - V diag(e^(l t)) V^-1 c"""
    n = len(flow) - 2
    with mp.workdps(60):
        A = mp.matrix(flow[:n, :n].tolist()) * mp.mpf(duration)
        F = mp.matrix([mp.mpf(float(a)) + mp.mpf(float(b)) for a, b in flow[:n, n:]]) * mp.mpf(duration)
        rates, V = mp.eig(A)
        c = -mp.lu_solve(A, F)
        g = mp.lu_solve(V, c)
        phi = lambda x: mp.expm1(x) / x
        m = [mp.fsum(V[i, k] * g[k] * phi(rates[k]) for k in range(n)) for i in range(n)]
        mean = [c[i] - m[i] for i in range(n)]
        second = [[c[i] * c[j] - c[i] * m[j] - m[i] * c[j]
                   + mp.fsum(V[i, k] * V[j, l] * g[k] * g[l] * phi(rates[k] + rates[l]) for k in range(n) for l in range(n))
                   for j in range(n)] for i in range(n)]
        real = lambda x: float(mp.re(x))
        W = np.ones((n + 2, n + 2))
        W[:n, :n] = [[real(x) for x in row] for row in second]
        W[:n, n:] = W[n:, :n].T[:] = np.array([[real(x)] * 2 for x in mean])
        return np.array([real(x) for x in mean] + [1.0, 1.0]), W


def main():
    lib = core_kernels.library()
    assert lib.pwl_abi_version() == _core._ABI
    print("Loaded the core" + (" without MinGW on PATH." if os.name == "nt" else "."))
    print(f"OpenBLAS: {lib.pwl_blas_loaded_path().decode()} (ILP64={lib.pwl_blas_is_ilp64()})")
    assert lib.pwl_blas_is_ilp64() == 1
    test_increment_integrals(lib)

    rng = np.random.default_rng(104729)

    # 1. expm_e: compact top rows, multi-level dyadic; dense matrices and one of decoupled and one-way coupled groups
    for (n_top, m) in [(4, 3), (10, 4), (22, 6)]:
        N = n_top + m
        M = np.zeros((N, N), dtype=np.float64)
        if n_top == 22:
            M[:6, :6] = -np.eye(6) * 15.0 + 0.5 * rng.standard_normal((6, 6))
            M[6:14, 6:14] = -np.eye(8) * 3.0 + rng.standard_normal((8, 8))
            M[6:14, :6] = 0.2 * rng.standard_normal((8, 6))
            M[14:22, 14:22] = -np.eye(8) * 1.2 + 0.3 * rng.standard_normal((8, 8))
            M[:n_top, n_top:] = rng.standard_normal((n_top, m))
        else:
            M[:n_top, :] = rng.standard_normal((n_top, N)) * 2.0
        tau = 0.37
        levels = 5
        out = np.empty((levels + 1, n_top, N), dtype=np.float64)
        pM, _M = _dptr(M)
        pOut, _ = _dptr(out)
        _assert_ok(lib, lib.pwl_test_expm_e(pM, N, n_top, tau, levels, pOut))

        for j in range(levels + 1):
            ref = la.expm(M * (tau * (2.0 ** -j)))[:n_top, :]
            got = out[j].copy()
            for r in range(n_top):
                got[r, r] += 1.0
            rel = la.norm(got - ref) / max(1.0, la.norm(ref))
            assert rel < 1e-13, f"expm_e mismatch N={N} lvl={j}: rel={rel}"
    print("[PASS] expm_e_top + multi-level dyadic")

    # 2. expm_e_complex
    Mc = rng.standard_normal((8, 8)) + 1j * rng.standard_normal((8, 8))
    Mc_inter = np.empty(8 * 8 * 2, dtype=np.float64)
    Mc_inter[0::2] = Mc.real.ravel()
    Mc_inter[1::2] = Mc.imag.ravel()
    Ec_inter = np.empty(8 * 8 * 2, dtype=np.float64)
    _assert_ok(lib, lib.pwl_test_expm_e_complex(_dptr(Mc_inter)[0], 8, 0.31, _dptr(Ec_inter)[0]))
    Ec = Ec_inter[0::2].reshape(8, 8) + 1j * Ec_inter[1::2].reshape(8, 8)
    Ec_ref = la.expm(Mc * 0.31) - np.eye(8)
    assert la.norm(Ec - Ec_ref) / la.norm(Ec_ref) < 1e-13
    print("[PASS] expm_e_complex")

    # 3. balanced_flow, increment_flow, increment_moments & __float128 refined_increment_mean
    # Stiff circuit generator spanning 1e10 eigenvalue ratio + constant forcing
    M_stiff = np.array([
        [-1e10,  1e3, 0.0, 1e10, 0.0],
        [ 1e-2, -2.0, 0.5, -1.0, 0.5],
        [ 0.0,  -0.5, -1.5, 0.3, 0.2],
        [ 0.0,   0.0,  0.0, 0.0, 0.0],
        [ 0.0,   0.0,  0.0, 0.0, 0.0],
    ], dtype=np.float64)
    init = np.array([1.2, -0.7, 0.4, 1.0, 0.5], dtype=np.float64)
    dur = 1e-4

    flow = np.empty(20 * 20, dtype=np.float64)
    fdim = ctypes.c_int32(0)
    _assert_ok(lib, lib.pwl_test_increment_flow(_dptr(M_stiff)[0], 5, _dptr(init)[0], 5, _dptr(flow)[0], ctypes.byref(fdim)))
    dim = fdim.value
    flow_sub = np.ascontiguousarray(flow[: dim * dim].reshape(dim, dim))

    mean_cpp = np.empty(dim, dtype=np.float64)
    fac_cpp = np.empty((dim, dim), dtype=np.float64)
    _assert_ok(lib, lib.pwl_test_increment_moments(_dptr(flow_sub)[0], dim, dur, 1, _dptr(mean_cpp)[0], _dptr(fac_cpp)[0]))

    # the flow: the balanced linear part, and the initial derivative as two words whose sum is exact beyond binary64
    count, active, scale, linear = balanced(lib, M_stiff)
    assert dim == count + 2 and list(active) == [0, 1, 2]
    np.testing.assert_array_equal(linear, M_stiff[:3, :3] * scale / scale[:, None])
    np.testing.assert_array_equal(flow_sub[:3, :3], linear)
    for i in range(3):
        exact = sum(Fraction(float(a)) * Fraction(float(b)) for a, b in zip(M_stiff[i], init))
        got = (Fraction(float(flow_sub[i, 3])) + Fraction(float(flow_sub[i, 4]))) * Fraction(float(scale[i]))
        size = sum(abs(Fraction(float(a)) * Fraction(float(b))) for a, b in zip(M_stiff[i], init))
        assert abs(got - exact) <= size * Fraction(2) ** -100, (i, float(got - exact))
    mean, second = exact_moments(flow_sub, dur)
    assert la.norm(mean_cpp - mean) / max(1.0, la.norm(mean)) < bars.TOOL_RESOLUTION
    assert la.norm(fac_cpp @ fac_cpp.T - second) / la.norm(second) < bars.TOOL_RESOLUTION
    print("[PASS] balanced_flow + increment_flow + increment_moments against 60 digits")

    # the mean in pair arithmetic, where the slow component is a difference of terms 1e10 larger
    qmean_cpp = np.empty(dim, dtype=np.float64)
    _assert_ok(lib, lib.pwl_test_refined_increment_mean(_dptr(flow_sub)[0], dim, dur, _dptr(qmean_cpp)[0]))
    rel_q = float(np.max(np.abs(qmean_cpp / mean - 1.0)))
    assert rel_q < 1e-14, f"refined_increment_mean rel={rel_q}"
    print(f"[PASS] refined_increment_mean, every component within {rel_q:.1e} of 60 digits")

    # 4. Linear algebra wrappers: LU, pivots_tiesafe, qr_pivoted, eigvals, sym_eigh, balance, lstsq, zlu
    G = rng.standard_normal((12, 12)) + 5.0 * np.diag(np.geomspace(1e-5, 1e5, 12))
    rhs = rng.standard_normal((12, 3))
    X = np.empty((12, 3), dtype=np.float64)
    rcond = ctypes.c_double(0.0)
    ok = ctypes.c_int32(0)
    _assert_ok(lib, lib.pwl_test_lu_solve(_dptr(G)[0], 12, _dptr(rhs)[0], 3, _dptr(X)[0], ctypes.byref(rcond), ctypes.byref(ok)))
    assert ok.value == 1 and la.norm(G @ X - rhs) / la.norm(rhs) < 1e-11

    A_rankdef = rng.standard_normal((6, 3)) @ rng.standard_normal((3, 8))

    # pivots_tiesafe (returns full column permutation of length n)
    B_tie = np.array([
        [1.0, 1.0, 0.0, 2.0],
        [0.0, 0.0, 1.0, 1.0],
    ], dtype=np.float64)
    pivs = np.empty(4, dtype=np.int32)
    rk = ctypes.c_int32(0)
    _assert_ok(lib, lib.pwl_test_pivots_tiesafe(_dptr(B_tie)[0], 2, 4, 1e-9, pivs.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), ctypes.byref(rk)))
    assert rk.value == 4 and np.linalg.matrix_rank(B_tie[:, pivs[:2]]) == 2
    # squared norms 1, 1, 1, 5: column 3; behind it 1/5, 1/5, 4/5: column 2; the tie of 0 and 1 to the first
    assert list(pivs) == [3, 2, 0, 1], list(pivs)

    # qr_pivoted
    Q = np.empty((6, 6), dtype=np.float64)
    R = np.empty((6, 8), dtype=np.float64)
    qpiv = np.empty(8, dtype=np.int32)
    _assert_ok(lib, lib.pwl_test_qr_pivoted(_dptr(A_rankdef)[0], 6, 8, _dptr(Q)[0], _dptr(R)[0], qpiv.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))))
    assert la.norm(A_rankdef[:, qpiv] - Q @ R) < 1e-12

    # eigvals
    evals_raw = np.empty(16, dtype=np.float64)
    Aeig = rng.standard_normal((8, 8))
    _assert_ok(lib, lib.pwl_test_eigvals(_dptr(Aeig)[0], 8, _dptr(evals_raw)[0]))
    w_cpp = np.sort_complex(evals_raw[0::2] + 1j * evals_raw[1::2])
    w_ref = np.sort_complex(la.eigvals(Aeig))
    assert la.norm(w_cpp - w_ref) < 1e-11

    # sym_eigh
    S = rng.standard_normal((7, 7))
    S = 0.5 * (S + S.T)
    sw = np.empty(7, dtype=np.float64)
    sQ = np.empty((7, 7), dtype=np.float64)
    _assert_ok(lib, lib.pwl_test_sym_eigh(_dptr(S)[0], 7, _dptr(sw)[0], _dptr(sQ)[0]))
    assert la.norm(sQ @ np.diag(sw) @ sQ.T - S) < 1e-12

    # balance_scale
    Bout = np.empty((5, 5), dtype=np.float64)
    bscale = np.empty(5, dtype=np.float64)
    _assert_ok(lib, lib.pwl_test_balance_scale(_dptr(M_stiff)[0], 5, _dptr(Bout)[0], _dptr(bscale)[0]))
    Dinv = np.diag(1.0 / bscale)
    Dmat = np.diag(bscale)
    assert la.norm(Bout - Dinv @ M_stiff @ Dmat) / max(1.0, la.norm(Bout)) < 1e-13

    # lstsq
    Alsq = rng.standard_normal((9, 4))
    Blsq = rng.standard_normal((9, 2))
    Xlsq = np.empty((4, 2), dtype=np.float64)
    _assert_ok(lib, lib.pwl_test_lstsq(_dptr(Alsq)[0], 9, 4, _dptr(Blsq)[0], 2, _dptr(Xlsq)[0]))
    assert la.norm(Xlsq - la.lstsq(Alsq, Blsq)[0]) < 1e-12

    # zlu_solve (both 'N' and transpose 'T' and conj-trans 'C')
    Az = rng.standard_normal((6, 6)) + 1j * rng.standard_normal((6, 6))
    Bz = rng.standard_normal((6, 2)) + 1j * rng.standard_normal((6, 2))
    Az_i = np.empty(6 * 6 * 2, dtype=np.float64)
    Az_i[0::2], Az_i[1::2] = Az.real.ravel(), Az.imag.ravel()
    Bz_i = np.empty(6 * 2 * 2, dtype=np.float64)
    Bz_i[0::2], Bz_i[1::2] = Bz.real.ravel(), Bz.imag.ravel()
    Xz_i = np.empty(6 * 2 * 2, dtype=np.float64)
    zok = ctypes.c_int32(0)
    for tmode, mat in [(0, Az), (1, Az.T), (2, Az.conj().T)]:
        _assert_ok(lib, lib.pwl_test_zlu_solve(_dptr(Az_i)[0], 6, _dptr(Bz_i)[0], 2, tmode, _dptr(Xz_i)[0], ctypes.byref(zok)))
        assert zok.value == 1
        Xz = Xz_i[0::2].reshape(6, 2) + 1j * Xz_i[1::2].reshape(6, 2)
        assert la.norm(mat @ Xz - Bz) < 1e-12
    print("[PASS] LU, pivots_tiesafe, qr_pivoted, eigvals, sym_eigh, balance_scale, lstsq, zlu (N/T/C)")
    print("ALL CORE-KERNEL TESTS PASSED.")


if __name__ == "__main__":
    main()
