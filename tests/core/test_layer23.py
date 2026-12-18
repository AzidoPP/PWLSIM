"""Verify Layer 2-3 C++ (events + integrate) in pwlsim_core.dll against Python pwlsim."""
from __future__ import annotations

import ctypes
import math
import os
import sys
import time


import numpy as np
import scipy.linalg as la

import pwlsim as P
from pwlsim import _cpp_backend as cb
from tests.support.circuits import greinacher, lcc_fb


def _build_engine(lib, sim, search_mode=0):
    desc, _keep = cb.pack_net_desc(
        sim.net, sim.triggers,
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
    assert eng, f"pwl_engine_create failed: {lib.pwl_last_error_message()}"

    # Set timing
    init_gv = np.asarray(sim.timing.initial, dtype=np.int32)
    edges = sim.timing.edges
    n_edges = len(edges)
    et = np.asarray([e[0] for e in edges], dtype=np.float64)
    eg = np.asarray([e[1] for e in edges], dtype=np.int32)
    ev = np.asarray([e[2] for e in edges], dtype=np.int32)
    rc = lib.pwl_engine_set_timing(
        eng, float(sim.T), float(sim.tol_t),
        init_gv.ctypes.data_as(cb.c_i32p) if init_gv.size else cb.c_i32p(), init_gv.size,
        et.ctypes.data_as(cb.c_dptr) if n_edges else cb.c_dptr(),
        eg.ctypes.data_as(cb.c_i32p) if n_edges else cb.c_i32p(),
        ev.ctypes.data_as(cb.c_i32p) if n_edges else cb.c_i32p(),
        n_edges,
    )
    assert rc == 0

    ro = cb.PwlRunOptions(
        reduce=1 if sim.reduce else 0,
        hump=1 if sim.hump else 0,
        scan=1 if sim.scan else 0,
        start_fire=1 if sim.start_fire else 0,
        near_ideal=1 if sim.near_ideal else 0,
        canonical_peaks=1 if sim.canonical_peaks else 0,
        max_same=int(sim.max_same),
        max_cascade=int(sim.max_cascade),
        max_events=int(sim.max_events),
        max_events_period=int(sim.max_events_period),
        rec_steps_max=int(sim.rec_steps_max),
        piece_steps_full=int(sim.piece_steps_full),
        loop_jump_rtol=float(sim.loop_jump_rtol),
        bisect_rtol=float(sim.bisect_rtol),
        search_mode=int(search_mode),
        precision=cb.precision_code(sim.options.arithmetic_setting()),
    )
    rc = lib.pwl_engine_set_run_options(eng, ctypes.byref(ro))
    assert rc == 0
    return eng


def _run_cpp(lib, eng, net, t1, x0=None, t0=0.0, jac=False):
    n, N = net.n, net.N
    nkey = net.nsw + net.nd + net.ncq
    ngates = len(net.gate_names)

    x0_arr = np.ascontiguousarray(x0 if x0 is not None else net.x0_default, dtype=np.float64)
    out_x = np.empty(n, dtype=np.float64)
    out_dx = np.empty(n, dtype=np.float64)
    out_key = np.empty(max(1, nkey), dtype=np.int32)
    out_gv = np.empty(max(1, ngates), dtype=np.int32)
    t_end = ctypes.c_double(0.0)
    n_ev = ctypes.c_int64(0)
    stiff = ctypes.c_double(0.0)
    out_Jz = np.empty((N, n), dtype=np.float64) if jac else np.zeros(0, dtype=np.float64)
    jbad = ctypes.c_int32(0)
    jns = ctypes.c_int32(0)

    rc = lib.pwl_engine_run_raw(
        eng,
        x0_arr.ctypes.data_as(cb.c_dptr) if n else cb.c_dptr(),
        float(t0), float(t1),
        cb.c_i32p(), 0, cb.c_i32p(), 1 if jac else 0,
        out_x.ctypes.data_as(cb.c_dptr) if n else cb.c_dptr(),
        out_dx.ctypes.data_as(cb.c_dptr) if n else cb.c_dptr(),
        out_key.ctypes.data_as(cb.c_i32p) if nkey else cb.c_i32p(),
        out_gv.ctypes.data_as(cb.c_i32p) if ngates else cb.c_i32p(),
        ctypes.byref(t_end),
        ctypes.byref(n_ev),
        ctypes.byref(stiff),
        out_Jz.ctypes.data_as(cb.c_dptr) if jac and out_Jz.size else cb.c_dptr(),
        ctypes.byref(jbad),
        ctypes.byref(jns),
    )
    if rc != 0:
        msg = lib.pwl_engine_last_error(eng).decode("utf-8", errors="replace")
        raise RuntimeError(f"pwl_engine_run_raw failed ({rc}): {msg}")

    return {
        "x": out_x,
        "dx": out_dx,
        "key": tuple(int(v) for v in out_key[:nkey]),
        "gv": out_gv[:ngates],
        "t": t_end.value,
        "n_ev": n_ev.value,
        "stiffness": stiff.value,
        "Jz": out_Jz if jac else None,
        "jac_bad": bool(jbad.value),
        "jac_nonsmooth": bool(jns.value),
    }


def _compare(lib, name, sim, periods, check_jac=False, rtol_x=1e-9):
    t1 = periods * sim.T
    py = sim.transient(t1, record=False)
    py_j = sim._run(sim.net.x0_default.copy(), 0.0, sim.T, jac=True) if check_jac else None
    assert sim.backend_stats()['cpp'] == 0, f"{name}: reference did not run on the Python backend"

    for smode in (0, 2): # Plain + Interpolation
        eng = _build_engine(lib, sim, search_mode=smode)
        try:
            cpp = _run_cpp(lib, eng, sim.net, t1)
            rel_x = la.norm(cpp["x"] - py["x"]) / max(1.0, la.norm(py["x"]))
            rel_dx = la.norm(cpp["dx"] - py["dx"]) / max(1.0, la.norm(py["dx"]))
            assert rel_x < rtol_x, f"{name} mode={smode}: rel_x={rel_x}"
            assert rel_dx < rtol_x, f"{name} mode={smode}: rel_dx={rel_dx}"
            assert cpp["key"] == py["key"], f"{name} mode={smode}: key {cpp['key']} != {py['key']}"
            assert abs(cpp["n_ev"] - py["n_ev"]) <= 1, f"{name}: n_ev {cpp['n_ev']} vs {py['n_ev']}"
            if check_jac and smode == 0:
                cpp_j = _run_cpp(lib, eng, sim.net, sim.T, jac=True)
                assert not cpp_j["jac_bad"] and not py_j["jac_bad"]
                n = sim.net.n
                sc = np.maximum(1e-12, sim.scales.maximum) if sim.scales.maximum is not None else np.ones(n)
                S = sc[None, :] / sc[:, None]
                rel_J_scaled = la.norm((cpp_j["Jz"][:n, :n] - py_j["Jz"][:n, :n]) * S) / max(
                    1.0, la.norm(py_j["Jz"][:n, :n] * S)
                )
                rel_J_raw = la.norm(cpp_j["Jz"][:n, :n] - py_j["Jz"][:n, :n]) / max(
                    1.0, la.norm(py_j["Jz"][:n, :n])
                )
                assert rel_J_scaled < 1e-10 and rel_J_raw < 1e-6, (
                    f"{name}: Jz scaled={rel_J_scaled}, raw={rel_J_raw}"
                )
        finally:
            lib.pwl_engine_destroy(eng)


def main():
    lib = cb.get_lib()

    # 1. Greinacher 10 periods + Jacobian
    ckt_g, gates_g, T_g, _ = greinacher(stages=2)
    sim_g = P.Simulator(ckt_g, T_g, gates_g, steps=64, backend="python")
    _compare(lib, "greinacher(10T)", sim_g, 10, check_jac=True, rtol_x=1e-8)
    print("[PASS] greinacher 10T transient + variational Jz parity")

    # 2. Full-bridge LCC 8 periods + Jacobian
    ckt_l, gates_l, T_l, _ = lcc_fb()
    sim_l = P.Simulator(ckt_l, T_l, gates_l, steps=80, backend="python")
    _compare(lib, "lcc_fb(8T)", sim_l, 8, check_jac=True, rtol_x=1e-7)
    print("[PASS] lcc_fb 8T transient + variational Jz parity")

    # 3. K + CQ + Dq + XF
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
    sim_kcq = P.Simulator(ckt_kcq, 1e-5, {}, steps=50, backend="python")
    _compare(lib, "K_CQ_XF(5T)", sim_kcq, 5, check_jac=True, rtol_x=1e-8)
    print("[PASS] K_CQ_XF 5T transient parity")

    # 4. Sensed-gate & hysteresis comparator triggers (direct zero-delay + delayed)
    ckt_trg = P.Circuit("HystBuck")
    ckt_trg.V("Vin", "in", "0", 24.0)
    ckt_trg.SW("S1", "in", "sw", gate="g1", ron=10e-3, roff=1e7)
    ckt_trg.D("D1", "0", "sw", vf=0.7, ron=10e-3, roff=1e7)
    ckt_trg.L("L1", "sw", "out", 50e-6)
    ckt_trg.C("Co", "out", "0", 10e-6, v0=10.0)
    ckt_trg.R("Rl", "out", "0", 5.0)
    sim_trg = P.Simulator(ckt_trg, 20e-6, {"g1": 1}, steps=100, backend="python")
    sim_trg.add_trigger("ov", "v(out) - 12.2", "g1", 0, direction=1, delay=0.0)
    sim_trg.add_trigger("uv", "v(out) - 11.8", "g1", 1, direction=-1, delay=200e-9)
    _compare(lib, "HystBuck_triggers(10T)", sim_trg, 10, check_jac=False, rtol_x=1e-8)
    print("[PASS] Comparator & delayed triggers transient parity")

    # 5. Impulsive consistent_start jump (C_oss above ideal diode Vf)
    ckt_jmp = P.Circuit("StartJump")
    ckt_jmp.V("V1", "p", "0", 10.0)
    ckt_jmp.C("C1", "p", "n1", 1e-6, v0=0.0)   # v(n1) = 10V initially
    ckt_jmp.D("D1", "n1", "0", vf=0.7, ron=0.0, roff=1e9)
    ckt_jmp.C("C2", "n1", "0", 1e-6, v0=10.0)  # v(n1) = 10V > 0.7V -> forces ideal jump!
    ckt_jmp.R("R1", "n1", "0", 100.0)
    sim_jmp = P.Simulator(ckt_jmp, 1e-5, {}, steps=50, backend="python")
    _compare(lib, "StartJump", sim_jmp, 2, check_jac=False, rtol_x=1e-9)
    print("[PASS] Impulsive consistent_start jump parity")

    # 6. lc-1000000-periods algorithmic binary-exponentiation test!
    L_val, C_val = 1e-6, 1e-6
    omega = 1.0 / math.sqrt(L_val * C_val)
    T_lc = 2.0 * math.pi / omega
    ckt_lc = P.Circuit("LC_1M")
    ckt_lc.C("C1", "n1", "0", C_val, v0=1.0)
    ckt_lc.L("L1", "n1", "0", L_val, i0=0.0)
    sim_lc = P.Simulator(ckt_lc, T_lc, {}, steps=16, backend="python")
    n_periods = 1_000_000
    t_lc_end = n_periods * T_lc

    eng_lc = _build_engine(lib, sim_lc)
    try:
        t0 = time.perf_counter()
        cpp_lc = _run_cpp(lib, eng_lc, sim_lc.net, t_lc_end)
        dt_cpp = time.perf_counter() - t0
    finally:
        lib.pwl_engine_destroy(eng_lc)

    # Analytic solution at exact t_lc_end = 1e6 * T_lc: x = [cos(w t), ...]
    # Note: 1e6 * 2pi steps accumulates matrix-power frequency discretization only ~O(1e-10)
    vc_ref = math.cos(omega * t_lc_end)
    rel_lc = abs(cpp_lc["x"][0] - vc_ref)
    assert rel_lc < 1e-6, f"lc-1000000-periods rel={rel_lc}, x={cpp_lc['x']}"
    print(f"[PASS] lc-1000000-periods (1,000,000 periods in {dt_cpp*1e3:.3f} ms!, err={rel_lc:.2e})")

    print("ALL LAYER 2-3 EVENTS & INTEGRATE TESTS PASSED.")


if __name__ == "__main__":
    main()
