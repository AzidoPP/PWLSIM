"""Verify Layer 0 C++ kernels in pwlsim_core.dll against Python pwlsim.kernels & SciPy."""
from __future__ import annotations

import ctypes
import glob
import os
import sys
import time

# Strip MinGW bin directory from PATH BEFORE importing numpy/loading DLL
# to verify pwlsim_core.dll has zero external MinGW runtime dependencies.
_path_parts = os.environ.get("PATH", "").split(os.pathsep)
_clean_parts = [p for p in _path_parts if "mingw" not in p.lower()]
os.environ["PATH"] = os.pathsep.join(_clean_parts)


import numpy as np
import scipy.linalg as la

from pwlsim import kernels as pk
from pwlsim import config as pcfg
from tests.support import bars


def _find_openblas_dll() -> str:
    # the same choice as the bridge (Windows numpy.libs/*.dll, Linux numpy.libs/*.so*)
    from pwlsim import _cpp_backend as cb
    return cb._find_openblas_dll()


def _load_core():
    from pwlsim import _cpp_backend as cb
    dll_path = cb._dll_path()
    if not os.path.exists(dll_path):
        raise FileNotFoundError(dll_path)
    lib = ctypes.CDLL(dll_path)

    c_dptr = ctypes.POINTER(ctypes.c_double)
    c_i32p = ctypes.POINTER(ctypes.c_int32)

    lib.pwl_abi_version.restype = ctypes.c_int32
    lib.pwl_last_error_message.restype = ctypes.c_char_p
    lib.pwl_init_blas.argtypes = [ctypes.c_char_p]
    lib.pwl_init_blas.restype = ctypes.c_int32
    lib.pwl_blas_is_ilp64.restype = ctypes.c_int32
    lib.pwl_blas_loaded_path.restype = ctypes.c_char_p

    lib.pwl_test_expm_e.argtypes = [
        c_dptr, ctypes.c_int32, ctypes.c_int32, ctypes.c_double,
        ctypes.c_int32, ctypes.c_int32, c_dptr,
    ]
    lib.pwl_test_expm_e.restype = ctypes.c_int32

    lib.pwl_test_psi1_taylor_top.argtypes = [
        c_dptr, ctypes.c_int32, ctypes.c_int32, ctypes.c_double, c_dptr,
    ]
    lib.pwl_test_psi1_taylor_top.restype = ctypes.c_int32

    lib.pwl_test_build_first_integrals_top.argtypes = [
        c_dptr, ctypes.c_int32, ctypes.c_int32, ctypes.c_double, ctypes.c_int32, c_dptr,
    ]
    lib.pwl_test_build_first_integrals_top.restype = ctypes.c_int32

    lib.pwl_test_expm_e_complex.argtypes = [c_dptr, ctypes.c_int32, ctypes.c_double, c_dptr]
    lib.pwl_test_expm_e_complex.restype = ctypes.c_int32

    lib.pwl_test_balanced_flow.argtypes = [c_dptr, ctypes.c_int32, c_i32p, c_i32p, c_dptr, c_dptr]
    lib.pwl_test_balanced_flow.restype = ctypes.c_int32

    lib.pwl_test_increment_flow.argtypes = [c_dptr, ctypes.c_int32, c_dptr, ctypes.c_int32, c_dptr, c_i32p]
    lib.pwl_test_increment_flow.restype = ctypes.c_int32

    lib.pwl_test_increment_moments.argtypes = [c_dptr, ctypes.c_int32, ctypes.c_double, ctypes.c_int32, c_dptr, c_dptr]
    lib.pwl_test_increment_moments.restype = ctypes.c_int32

    lib.pwl_test_refined_increment_mean.argtypes = [c_dptr, ctypes.c_int32, ctypes.c_double, c_dptr]
    lib.pwl_test_refined_increment_mean.restype = ctypes.c_int32

    lib.pwl_test_lu_solve.argtypes = [c_dptr, ctypes.c_int32, c_dptr, ctypes.c_int32, c_dptr, c_dptr, c_i32p]
    lib.pwl_test_lu_solve.restype = ctypes.c_int32

    lib.pwl_test_null_left.argtypes = [c_dptr, ctypes.c_int32, ctypes.c_int32, ctypes.c_double, c_dptr, c_i32p]
    lib.pwl_test_null_left.restype = ctypes.c_int32

    lib.pwl_test_null_right.argtypes = [c_dptr, ctypes.c_int32, ctypes.c_int32, ctypes.c_double, c_dptr, c_i32p]
    lib.pwl_test_null_right.restype = ctypes.c_int32

    lib.pwl_test_pivots_tiesafe.argtypes = [c_dptr, ctypes.c_int32, ctypes.c_int32, ctypes.c_double, c_i32p, c_i32p]
    lib.pwl_test_pivots_tiesafe.restype = ctypes.c_int32

    lib.pwl_test_qr_pivoted.argtypes = [c_dptr, ctypes.c_int32, ctypes.c_int32, c_dptr, c_dptr, c_i32p]
    lib.pwl_test_qr_pivoted.restype = ctypes.c_int32

    lib.pwl_test_eigvals.argtypes = [c_dptr, ctypes.c_int32, c_dptr]
    lib.pwl_test_eigvals.restype = ctypes.c_int32

    lib.pwl_test_sym_eigh.argtypes = [c_dptr, ctypes.c_int32, c_dptr, c_dptr]
    lib.pwl_test_sym_eigh.restype = ctypes.c_int32

    lib.pwl_test_balance_scale.argtypes = [c_dptr, ctypes.c_int32, c_dptr, c_dptr]
    lib.pwl_test_balance_scale.restype = ctypes.c_int32

    lib.pwl_test_lstsq.argtypes = [c_dptr, ctypes.c_int32, ctypes.c_int32, c_dptr, ctypes.c_int32, c_dptr]
    lib.pwl_test_lstsq.restype = ctypes.c_int32

    lib.pwl_test_zlu_solve.argtypes = [c_dptr, ctypes.c_int32, c_dptr, ctypes.c_int32, ctypes.c_int32, c_dptr, c_i32p]
    lib.pwl_test_zlu_solve.restype = ctypes.c_int32

    return lib


def _dptr(arr: np.ndarray):
    arr = np.ascontiguousarray(arr, dtype=np.float64)
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), arr


def _assert_ok(lib, code: int):
    if code != 0:
        msg = lib.pwl_last_error_message().decode("utf-8", errors="replace")
        raise RuntimeError(f"C++ call failed ({code}): {msg}")


def dll_path_used():
    from pwlsim import _cpp_backend as cb
    return cb._dll_path()


def test_increment_integrals(lib):
    """Independent decays, including a rectangular first QR block and a large binary scaling."""
    rates = np.geomspace(1., 32., 21)
    n = len(rates)
    flow = np.zeros((n+2, n+2))
    flow[:n, :n] = -np.diag(rates)
    flow[:n, -2] = rates
    mean, root = pk.increment_moments(flow, 1.)

    def decay(k):
        return -np.expm1(-k)/k

    expected = np.r_[1 - decay(rates), 1., 1.]
    products = np.outer(expected, expected)
    products[:n, :n] = (1 - decay(rates)[:, None] - decay(rates)[None, :]
                          + decay(rates[:, None] + rates[None, :]))
    np.testing.assert_allclose(mean, expected, atol=2e-14, rtol=0.)
    np.testing.assert_allclose(root @ root.T, products, atol=2e-14, rtol=0.)
    mean_cpp, root_cpp = np.empty_like(mean), np.empty_like(root, order="C")
    assert root.shape == (n+2, n+2)
    _assert_ok(lib, lib.pwl_test_increment_moments(_dptr(flow)[0], n+2, 1., 1,
                                                   _dptr(mean_cpp)[0], _dptr(root_cpp)[0]))
    np.testing.assert_allclose(mean_cpp, expected, atol=2e-14, rtol=0.)
    np.testing.assert_allclose(root_cpp @ root_cpp.T, products, atol=2e-14, rtol=0.)
    matrix = np.array([[-1., 2.**80], [2.**-80, -1.]])
    with np.errstate(invalid='raise'):
        _, scale, linear = pk.balanced_flow(matrix)
    np.testing.assert_array_equal(linear, matrix * scale / scale[:, None])
    print('[PASS] exponential moment matrix and binary balance factors')


def test_joint_products():
    """Two almost equal capacitor discharges measured differentially and against either voltage."""
    from pwlsim.record import _FactoredPiece, branch_products
    gap = 2.**-12
    rates = np.array([1., 1.+gap])
    piece = _FactoredPiece(0, -np.diag(rates), 0., 1., np.ones(2), np.exp(-rates), 1., {})
    rows = np.array([[1., -1.], [1., 0.], [0., 1.], [1., -1.]])
    a = np.array([0, 2, 0])
    b = np.array([1, 3, 3])
    squares, products = branch_products(piece, rows, a, b)
    nodes, weights = np.polynomial.legendre.leggauss(32)
    t = .5*(nodes + 1)
    dc = -np.exp(-t)*np.expm1(-gap*t)
    traces = np.array([dc, np.exp(-t), np.exp(-(1+gap)*t), dc])
    np.testing.assert_allclose(squares, traces**2 @ (.5*weights), rtol=1e-10, atol=0.)
    np.testing.assert_allclose(products, (traces[a]*traces[b]) @ (.5*weights), rtol=1e-10, atol=0.)
    print('[PASS] repeated differential readouts and cross products')


def main():
    test_joint_products()
    lib = _load_core()
    assert lib.pwl_abi_version() == 8      # the interface of c_api.h this tree binds
    blas_path = _find_openblas_dll()
    _assert_ok(lib, lib.pwl_init_blas(blas_path.encode("utf-8")))
    print(f"Loaded {os.path.basename(dll_path_used())} cleanly" + (" without MinGW on PATH." if os.name == "nt" else "."))
    print(f"OpenBLAS: {lib.pwl_blas_loaded_path().decode()} (ILP64={lib.pwl_blas_is_ilp64()})")
    assert lib.pwl_blas_is_ilp64() == 1
    test_increment_integrals(lib)

    rng = np.random.default_rng(104729)

    # 1. expm_e: compact top-rows, multi-level dyadic, and large SCC block-partitioned
    for (n_top, m, use_blk) in [(4, 3, 0), (10, 4, 1), (22, 6, 1)]:
        N = n_top + m
        M = np.zeros((N, N), dtype=np.float64)
        if n_top == 22:
            # Lower block-triangular + decoupled channels to exercise Tarjan SCC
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
        _assert_ok(lib, lib.pwl_test_expm_e(pM, N, n_top, tau, levels, use_blk, pOut))

        for j in range(levels + 1):
            ref = la.expm(M * (tau * (2.0 ** -j)))[:n_top, :]
            got = out[j].copy()
            for r in range(n_top):
                got[r, r] += 1.0
            rel = la.norm(got - ref) / max(1.0, la.norm(ref))
            assert rel < 1e-13, f"expm_e mismatch N={N} lvl={j}: rel={rel}"
    print("[PASS] expm_e_top + multi-level dyadic + Tarjan SCC block partition")

    # 2. psi1_taylor_top & build_first_integrals_top
    M = np.zeros((9, 9), dtype=np.float64)
    M[:6, :] = rng.standard_normal((6, 9)) * 0.4
    tau = 0.25
    psi1 = np.empty((6, 9), dtype=np.float64)
    _assert_ok(lib, lib.pwl_test_psi1_taylor_top(_dptr(M)[0], 9, 6, tau, _dptr(psi1)[0]))
    # Compare via block matrix expm integral identity: exp([[M, I],[0,0]]*tau) upper right = psi1
    aug = np.zeros((18, 18), dtype=np.float64)
    aug[:9, :9] = M
    aug[:9, 9:] = np.eye(9)
    psi1_ref = la.expm(aug * tau)[:6, 9:]
    rel_psi1 = la.norm(psi1 - psi1_ref) / max(1.0, la.norm(psi1_ref))
    assert rel_psi1 < 1e-13, f"psi1_taylor_top rel={rel_psi1}"

    levels = 6
    psi_all = np.empty((levels + 1, 6, 9), dtype=np.float64)
    _assert_ok(lib, lib.pwl_test_build_first_integrals_top(_dptr(M)[0], 9, 6, tau, levels, _dptr(psi_all)[0]))
    for j in range(levels + 1):
        tj = tau * (2.0 ** -j)
        ref_j = la.expm(aug * tj)[:6, 9:]
        rel_j = la.norm(psi_all[j] - ref_j) / max(1.0, la.norm(ref_j))
        assert rel_j < 1e-13, f"first_integrals lvl={j} rel={rel_j}"
    print("[PASS] psi1_taylor_top + build_first_integrals_top")

    # 3. expm_e_complex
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

    # 4. balanced_flow, increment_flow, increment_moments & __float128 refined_increment_mean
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

    # Compare against Python kernels
    bf_py = pk.balanced_flow(M_stiff)
    _act_py, _scl_py, flow_py = pk.increment_flow(M_stiff, init, bf_py)
    mean_py, fac_py = pk.increment_moments(flow_py, dur, square_root=True)
    # C++ vs Python kernels, two computations: bars.TOOL_RESOLUTION of the result's scale (tests/support/bars.py)
    assert la.norm(mean_cpp - mean_py) / max(1.0, la.norm(mean_py)) < bars.TOOL_RESOLUTION
    W_cpp = fac_cpp @ fac_cpp.T
    W_py = fac_py @ fac_py.T
    assert la.norm(W_cpp - W_py) / max(1e-30, la.norm(W_py)) < bars.TOOL_RESOLUTION
    print("[PASS] balanced_flow + increment_flow + increment_moments")

    # Quad-precision __float128 vs Python Decimal refined_increment_mean
    # Compare across stiff multi-scale step where double precision cancels
    from decimal import Decimal
    qmean_cpp = np.empty(dim, dtype=np.float64)
    t0 = time.perf_counter()
    for _ in range(200):
        _assert_ok(lib, lib.pwl_test_refined_increment_mean(_dptr(flow_sub)[0], dim, dur, _dptr(qmean_cpp)[0]))
    t_cpp_200 = time.perf_counter() - t0

    flow_dec = np.array([[Decimal.from_float(float(v)) for v in row] for row in flow_sub], dtype=object)
    t0 = time.perf_counter()
    for _ in range(20):
        qmean_py = np.array([float(v) for v in pk.refined_increment_mean(flow_dec, dur)], dtype=np.float64)
    t_py_200 = (time.perf_counter() - t0) * 10.0
    rel_q = la.norm(qmean_cpp - qmean_py) / max(1e-30, la.norm(qmean_py))
    assert rel_q < 1e-14, f"refined_increment_mean rel={rel_q}"
    print(f"[PASS] refined_increment_mean (__float128 vs Decimal rel={rel_q:.2e}, ~{t_py_200/t_cpp_200:.0f}x faster)")

    # 5. Linear algebra wrappers: LU, null spaces, pivots_tiesafe, qr_pivoted, eigvals, sym_eigh, balance, lstsq, zlu
    G = rng.standard_normal((12, 12)) + 5.0 * np.diag(np.geomspace(1e-5, 1e5, 12))
    rhs = rng.standard_normal((12, 3))
    X = np.empty((12, 3), dtype=np.float64)
    rcond = ctypes.c_double(0.0)
    ok = ctypes.c_int32(0)
    _assert_ok(lib, lib.pwl_test_lu_solve(_dptr(G)[0], 12, _dptr(rhs)[0], 3, _dptr(X)[0], ctypes.byref(rcond), ctypes.byref(ok)))
    assert ok.value == 1 and la.norm(G @ X - rhs) / la.norm(rhs) < 1e-11

    A_rankdef = rng.standard_normal((6, 3)) @ rng.standard_normal((3, 8))
    Nl = np.empty(6 * 6, dtype=np.float64)
    nl_dim = ctypes.c_int32(0)
    _assert_ok(lib, lib.pwl_test_null_left(_dptr(A_rankdef)[0], 6, 8, 1e-13, _dptr(Nl)[0], ctypes.byref(nl_dim)))
    Nl_mat = Nl[: 6 * nl_dim.value].reshape(6, nl_dim.value)
    assert nl_dim.value == 3 and la.norm(Nl_mat.T @ A_rankdef) < 1e-12

    Nr = np.empty((8, 8), dtype=np.float64)
    nr_dim = ctypes.c_int32(0)
    _assert_ok(lib, lib.pwl_test_null_right(_dptr(A_rankdef)[0], 6, 8, 1e-13, _dptr(Nr)[0], ctypes.byref(nr_dim)))
    Nr_mat = Nr.ravel()[: 8 * nr_dim.value].reshape(8, nr_dim.value)
    assert nr_dim.value == 5 and la.norm(A_rankdef @ Nr_mat) < 1e-12

    # pivots_tiesafe (returns full column permutation of length n)
    B_tie = np.array([
        [1.0, 1.0, 0.0, 2.0],
        [0.0, 0.0, 1.0, 1.0],
    ], dtype=np.float64)
    pivs = np.empty(4, dtype=np.int32)
    rk = ctypes.c_int32(0)
    _assert_ok(lib, lib.pwl_test_pivots_tiesafe(_dptr(B_tie)[0], 2, 4, 1e-9, pivs.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), ctypes.byref(rk)))
    assert rk.value == 4 and np.linalg.matrix_rank(B_tie[:, pivs[:2]]) == 2
    assert list(pivs) == list(pk.tied_pivots(B_tie))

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
    print("[PASS] LU, null_left/right, pivots_tiesafe, qr_pivoted, eigvals, sym_eigh, balance_scale, lstsq, zlu (N/T/C)")
    print("ALL LAYER 0 KERNEL TESTS PASSED.")


if __name__ == "__main__":
    main()
