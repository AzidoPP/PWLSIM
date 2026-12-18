"""Verify Layer 1 C++ (mna + config) in pwlsim_core.dll against Python pwlsim: the configurations' matrices agree within
bars.TOOL_RESOLUTION of their scale (tests/support/bars.py)."""
from __future__ import annotations

import ctypes
import os
import sys

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_k, "1")


import numpy as np
import scipy.linalg as la

import pwlsim as P
from pwlsim import _cpp_backend as cb
from pwlsim.errors import SingularConfigError
from pwlsim.kernels import project_propagator
from tests.support import bars
from tests.support.circuits import greinacher, lcc_fb


def state_precision(lib, eng, sim):
    """state the precision of `sim` on an engine made by pwl_engine_create (the core refuses a configuration's
    propagator until a precision is stated)"""
    options = cb.PwlRunOptions(*cb.CppEngine._run_opts_tuple(None, sim))
    assert lib.pwl_engine_set_run_options(eng, ctypes.byref(options)) == 0


def _cpp_lookup(lib, eng, key, n, N, n_out):
    k_arr = np.asarray(key, dtype=np.int32)
    alg_id = ctypes.c_int32(-1)
    rcond = ctypes.c_double(0.0)
    M_top = np.empty((n, N), dtype=np.float64)
    Y = np.empty((n_out, N), dtype=np.float64)
    n_cons = ctypes.c_int32(0)
    cons_x = np.empty((n, n), dtype=np.float64)
    cons_u = np.empty((n, max(1, N - n)), dtype=np.float64)
    cons_P = np.empty((n, n), dtype=np.float64)
    max_ev = len(key) * 2 + 16
    n_ev = ctypes.c_int32(0)
    Cev = np.empty((max_ev, N), dtype=np.float64)
    h = ctypes.c_double(0.0)
    L = ctypes.c_int32(0)
    rho = ctypes.c_double(0.0)
    E0_top = np.empty((n, N), dtype=np.float64)
    psi1_0_top = np.empty((n, N), dtype=np.float64)

    rc = lib.pwl_test_lookup_config(
        eng,
        k_arr.ctypes.data_as(cb.c_i32p) if k_arr.size else cb.c_i32p(),
        len(k_arr),
        ctypes.byref(alg_id),
        ctypes.byref(rcond),
        M_top.ctypes.data_as(cb.c_dptr) if M_top.size else cb.c_dptr(),
        Y.ctypes.data_as(cb.c_dptr) if Y.size else cb.c_dptr(),
        ctypes.byref(n_cons),
        cons_x.ctypes.data_as(cb.c_dptr) if cons_x.size else cb.c_dptr(),
        cons_u.ctypes.data_as(cb.c_dptr) if cons_u.size else cb.c_dptr(),
        cons_P.ctypes.data_as(cb.c_dptr) if cons_P.size else cb.c_dptr(),
        ctypes.byref(n_ev),
        Cev.ctypes.data_as(cb.c_dptr) if Cev.size else cb.c_dptr(),
        ctypes.byref(h),
        ctypes.byref(L),
        ctypes.byref(rho),
        E0_top.ctypes.data_as(cb.c_dptr) if E0_top.size else cb.c_dptr(),
        psi1_0_top.ctypes.data_as(cb.c_dptr) if psi1_0_top.size else cb.c_dptr(),
    )
    if rc != 0:
        msg = lib.pwl_engine_last_error(eng).decode("utf-8", errors="replace")
        return rc, msg, None

    r = n_cons.value
    m = N - n
    return 0, "", {
        "alg_id": alg_id.value,
        "rcond": rcond.value,
        "M_top": M_top,
        "Y": Y,
        "n_cons": r,
        "cons_x": cons_x.ravel()[: r * n].reshape(r, n) if r > 0 else None,
        "cons_u": cons_u.ravel()[: r * m].reshape(r, m) if r > 0 else None,
        "cons_P": cons_P.ravel()[: n * r].reshape(n, r) if r > 0 else None,
        "Cev": Cev.ravel()[: n_ev.value * N].reshape(n_ev.value, N) if n_ev.value > 0 else np.zeros((0, N)),
        "h": h.value,
        "L": L.value,
        "rho": rho.value,
        "E0_top": E0_top,
        "psi1_0_top": psi1_0_top,
    }


def _verify_sim_configs(lib, name, sim, keys, triggers=()):
    desc, _keep = cb.pack_net_desc(
        sim.net, triggers,
        reduce=sim.reduce,
        h_base=sim.h_base,
        n_osc=sim.n_osc,
        levels=sim.levels,
        chunk=sim.chunk,
        chunk_max=sim.chunk_max,
        cache_mb=sim.cache_mb,
        alg_mb=sim.alg_mb,
        use_blocks=True,
        lazy_powers=False,
    )
    eng = lib.pwl_engine_create(ctypes.byref(desc), None)
    assert eng, f"{name}: pwl_engine_create failed: {lib.pwl_last_error_message()}"
    state_precision(lib, eng, sim)
    try:
        net = sim.net
        n, N, n_out = net.n, net.N, net.n_out
        for key in keys:
            # Python reference
            py_err = None
            try:
                alg_py = sim._alg(key)
                dyn_py = sim._dyn(alg_py)
            except SingularConfigError as e:
                py_err = e

            rc, msg, cpp = _cpp_lookup(lib, eng, key, n, N, n_out)
            if py_err is not None:
                assert rc == 2, f"{name} key={key}: expected PWL_ERR_SINGULAR(2), got rc={rc} msg={msg}"
                continue
            assert rc == 0, f"{name} key={key}: unexpected C++ error rc={rc}: {msg}"

            # C++ vs Python configuration, two computations: bars.TOOL_RESOLUTION of the matrix's scale
            # (tests/support/bars.py)
            rel_M = la.norm(cpp["M_top"] - alg_py.M[:n, :]) / max(1.0, la.norm(alg_py.M[:n, :]))
            assert rel_M < bars.TOOL_RESOLUTION, f"{name} key={key}: M_top rel={rel_M}"
            rel_Y = la.norm(cpp["Y"] - alg_py.Y) / max(1.0, la.norm(alg_py.Y))
            assert rel_Y < bars.TOOL_RESOLUTION, f"{name} key={key}: Y rel={rel_Y}"
            rel_C = la.norm(cpp["Cev"] - alg_py.Cev) / max(1.0, la.norm(alg_py.Cev))
            assert rel_C < bars.TOOL_RESOLUTION, f"{name} key={key}: Cev rel={rel_C}"

            if alg_py.cons_x is not None:
                assert cpp["n_cons"] == alg_py.cons_x.shape[0]
                # Normalized constraints can have column/sign permutation up to QR basis;
                # check constraint subspace equivalence: cons_P @ cons_x and null space residual
                P_py = alg_py.cons_P @ alg_py.cons_x
                P_cpp = cpp["cons_P"] @ cpp["cons_x"]
                rel_proj = la.norm(P_cpp - P_py) / max(1.0, la.norm(P_py))
                assert rel_proj < bars.TOOL_RESOLUTION, f"{name} key={key}: cons projector rel={rel_proj}"
                I_r = cpp["cons_x"] @ cpp["cons_P"]
                assert la.norm(I_r - np.eye(cpp["n_cons"])) < 1e-12
            else:
                assert cpp["n_cons"] == 0

            rel_h = abs(cpp["h"] - dyn_py.h) / max(1e-30, dyn_py.h)
            assert rel_h < bars.TOOL_RESOLUTION, f"{name}: h mismatch {cpp['h']} vs {dyn_py.h}"
            assert abs(cpp["L"] - dyn_py.L) <= 1, f"{name}: L mismatch {cpp['L']} vs {dyn_py.L}"
            mh_norm = float(np.linalg.norm(alg_py.M * cpp["h"], 1))
            exp_tol = max(1e-12, 1e-15 * mh_norm)
            # the level tables are those of the configuration's minimal coordinates: G - I with
            # G = Pi Phi Pi (Pi the W-orthogonal map onto its constraints; Phi itself without constraints)
            E_ref = project_propagator(la.expm(alg_py.M * cpp["h"]) - np.eye(N), alg_py.manifold(), 1.0)[:n, :]
            rel_E_sc = la.norm(cpp["E0_top"] - E_ref) / max(1.0, la.norm(E_ref))
            assert rel_E_sc < exp_tol, f"{name} key={key}: E0_top vs scipy rel={rel_E_sc}"
            rel_E0 = la.norm(cpp["E0_top"] - dyn_py.E[0, :n, :]) / max(1.0, la.norm(dyn_py.E[0, :n, :]))
            # C++ vs Python level table: bars.TOOL_RESOLUTION (tests/support/bars.py), or the base steps' own deviation
            assert rel_E0 < max(bars.TOOL_RESOLUTION, 10.0 * rel_h), f"{name} key={key}: E0_top rel={rel_E0}"
            aug = np.zeros((2 * N, 2 * N), dtype=np.float64)
            aug[:N, :N] = alg_py.M
            aug[:N, N:] = np.eye(N)
            psi_ref = project_propagator(la.expm(aug * cpp["h"])[:N, N:], alg_py.manifold())[:n, :]   # Pi psi Pi
            rel_psi = la.norm(cpp["psi1_0_top"] - psi_ref) / max(1.0, la.norm(psi_ref))
            assert rel_psi < exp_tol, f"{name} key={key}: psi1_0_top vs scipy rel={rel_psi}"
    finally:
        lib.pwl_engine_destroy(eng)


def main():
    lib = cb.get_lib()
    print(f"Loaded pwlsim_core ABI v{lib.pwl_abi_version()}, ILP64={lib.pwl_blas_is_ilp64()}")

    # 1. Greinacher (diodes, transformers/rectifier, capacitors)
    ckt_g, gates_g, T_g, _ = greinacher(stages=2)
    sim_g = P.Simulator(ckt_g, T_g, gates_g, steps=64)
    ng = sim_g.net
    key0 = (0,) * (ng.nsw + ng.nd + ng.ncq)
    key1 = tuple([1 if i % 2 == 0 else 0 for i in range(ng.nsw + ng.nd)] + [0] * ng.ncq)
    _verify_sim_configs(lib, "greinacher", sim_g, [key0, key1])
    print("[PASS] greinacher Alg + Dyn + psi1 parity")

    # 2. Full-bridge LCC (switches + body diodes + XF + Cpar + rectifier)
    ckt_l, gates_l, T_l, _ = lcc_fb()
    sim_l = P.Simulator(ckt_l, T_l, gates_l, steps=80)
    nl = sim_l.net
    keys_l = [
        (0,) * (nl.nsw + nl.nd + nl.ncq),
        (1, 0, 0, 1) + tuple([0] * nl.nd) + tuple([0] * nl.ncq),
        (1, 0, 0, 1) + tuple([1, 0, 0, 1] + [0] * (nl.nd - 4)) + tuple([0] * nl.ncq),
    ]
    _verify_sim_configs(lib, "lcc_fb", sim_l, keys_l)
    print("[PASS] lcc_fb Alg + Dyn + XF parity")

    # 3. Coupled inductors K + piecewise nonlinear CQ + XF + ideal diode
    ckt_kcq = P.Circuit("K_CQ_XF")
    ckt_kcq.V("Vin", "in", "0", 12.0)
    ckt_kcq.R("Rin", "in", "p", 0.5)
    ckt_kcq.L("L1", "p", "0", 100e-6)
    ckt_kcq.L("L2", "s", "0", 400e-6)
    ckt_kcq.K("K12", ["L1", "L2"], np.array([[100e-6, 150e-6], [150e-6, 400e-6]]))
    ckt_kcq.XF("X1", [("p", "0", 1.0), ("x2", "0", 2.0)])
    ckt_kcq.D("D1", "s", "out", vf=0.7, ron=0.05, roff=1e7, tau=1e-7)
    cq_pts = np.array([[-10.0, -5e-9], [0.0, 0.0], [5.0, 5e-9], [20.0, 10e-9]])
    ckt_kcq.CQ("Cnl", "out", "0", cq_pts)
    ckt_kcq.R("Rload", "out", "x2", 10.0)
    sim_kcq = P.Simulator(ckt_kcq, 1e-5, {}, steps=50)
    _verify_sim_configs(
        lib, "K_CQ_XF", sim_kcq,
        [(0, 0), (1, 0), (0, 2), (1, 2)]
    )
    print("[PASS] K coupled inductors + CQ PWL capacitor + Dq reverse recovery + XF")

    # 4. Ideal singular topologies: C-loop + L-cutset (reduce=True AND reduce=False -> SingularConfigError)
    ckt_sing = P.Circuit("IdealLoopCut")
    ckt_sing.V("V1", "n1", "0", 10.0)
    ckt_sing.C("C1", "n1", "0", 1e-6, v0=10.0)   # parallel V-C loop!
    ckt_sing.R("R1", "n1", "n2", 2.0)
    ckt_sing.C("C2", "n2", "0", 2e-6)
    ckt_sing.L("L1", "n2", "n3", 1e-4)
    ckt_sing.L("L2", "n3", "0", 2e-4)            # pure L-L cutset at node n3!
    sim_red = P.Simulator(ckt_sing, 1e-5, {}, steps=32, reduce=True)
    _verify_sim_configs(lib, "IdealLoopCut(reduce=True)", sim_red, [()])
    sim_nored = P.Simulator(ckt_sing, 1e-5, {}, steps=32, reduce=False)
    _verify_sim_configs(lib, "IdealLoopCut(reduce=False)", sim_nored, [()])
    print("[PASS] Ideal singular index reduction (C-loop & L-cutset) + SingularConfigError")

    # 5. g_fingerprint factor preservation across C / L / K parameter sweep
    ckt1, gates1, T1, _ = lcc_fb({"Cs": 470e-9, "Lr": 10e-6})
    sim1 = P.Simulator(ckt1, T1, gates1, steps=80)
    d1, _k1 = cb.pack_net_desc(sim1.net, h_base=sim1.h_base)
    e1 = lib.pwl_engine_create(ctypes.byref(d1), None)
    assert e1
    state_precision(lib, e1, sim1)
    for k in keys_l:
        rc, msg, _ = _cpp_lookup(lib, e1, k, sim1.net.n, sim1.net.N, sim1.net.n_out)
        assert rc == 0, msg

    cfg1, fac1, dyn1, na1, nd1 = [ctypes.c_int64(0) for _ in range(5)]
    lib.pwl_engine_cache_stats(e1, ctypes.byref(cfg1), ctypes.byref(fac1), ctypes.byref(dyn1), ctypes.byref(na1), ctypes.byref(nd1))
    assert fac1.value == 3

    # Sweep Cs and Lr (G matrix invariant -> g_fingerprint MUST match & preserve factors!)
    ckt2, gates2, T2, _ = lcc_fb({"Cs": 680e-9, "Lr": 15e-6})
    sim2 = P.Simulator(ckt2, T2, gates2, steps=80)
    d2, _k2 = cb.pack_net_desc(sim2.net, h_base=sim2.h_base)
    e2 = lib.pwl_engine_create(ctypes.byref(d2), e1)
    assert e2
    state_precision(lib, e2, sim2)
    assert lib.pwl_engine_g_fingerprint(e1) == lib.pwl_engine_g_fingerprint(e2)
    cfg2, fac2, dyn2, na2, nd2 = [ctypes.c_int64(0) for _ in range(5)]
    lib.pwl_engine_cache_stats(e2, ctypes.byref(cfg2), ctypes.byref(fac2), ctypes.byref(dyn2), ctypes.byref(na2), ctypes.byref(nd2))
    assert fac2.value == 3 and cfg2.value == 0, f"Expected preserved 3 factors before lookup, got {fac2.value}"
    # Lookup still succeeds with preserved LU factors
    rc, msg, cpp2 = _cpp_lookup(lib, e2, keys_l[1], sim2.net.n, sim2.net.N, sim2.net.n_out)
    assert rc == 0, msg
    alg2_py = sim2._alg(keys_l[1])
    # C++ vs Python: bars.TOOL_RESOLUTION of the matrix's scale (tests/support/bars.py)
    assert la.norm(cpp2["M_top"] - alg2_py.M[: sim2.net.n, :]) / la.norm(alg2_py.M[: sim2.net.n, :]) < bars.TOOL_RESOLUTION
    lib.pwl_engine_destroy(e2)
    lib.pwl_engine_destroy(e1)
    print("[PASS] g_fingerprint factor preservation across C/L sweep")

    print("ALL LAYER 1 MNA & CONFIG TESTS PASSED.")


if __name__ == "__main__":
    main()
