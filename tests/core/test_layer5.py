"""Verify Layer 5 C++ periodic shooting & Poincare solvers against Python pwlsim."""
from __future__ import annotations

import ctypes
import json
import os
import sys


import numpy as np
import scipy.linalg as la

import pwlsim as P
from pwlsim import _cpp_backend as cb
from tests.support import bars
from tests.support.circuits import greinacher, lcc_fb


def _build_engine(lib, sim):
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

    init_gv = np.asarray(sim.timing.initial, dtype=np.int32)
    edges = sim.timing.edges
    n_edges = len(edges)
    et = np.asarray([e[0] for e in edges], dtype=np.float64)
    eg = np.asarray([e[1] for e in edges], dtype=np.int32)
    ev = np.asarray([e[2] for e in edges], dtype=np.int32)
    assert lib.pwl_engine_set_timing(
        eng, float(sim.T), float(sim.tol_t),
        init_gv.ctypes.data_as(cb.c_i32p) if init_gv.size else cb.c_i32p(), init_gv.size,
        et.ctypes.data_as(cb.c_dptr) if n_edges else cb.c_dptr(),
        eg.ctypes.data_as(cb.c_i32p) if n_edges else cb.c_i32p(),
        ev.ctypes.data_as(cb.c_i32p) if n_edges else cb.c_i32p(),
        n_edges,
    ) == 0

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
        search_mode=0,
        precision=cb.precision_code(sim.options.arithmetic_setting()),
    )
    assert lib.pwl_engine_set_run_options(eng, ctypes.byref(ro)) == 0
    return eng


def _default_popts(*, tol=1e-9, max_iter=300, n_init=3, nsamp=1000, record=True,
                   max_transient=3000, nper=1, symmetry_mode=0, origin_mode=0,
                   origin_s=0.0, shooting_mode=0, t_max=0.0, orbit_any=0):
    return cb.PwlPeriodicOptions(
        tol=float(tol),
        max_iter=int(max_iter),
        n_init=int(n_init),
        nsamp=int(nsamp),
        record=1 if record else 0,
        lazy_recording=0,
        jacobian_exact=1,
        max_transient=int(max_transient),
        nper=int(nper),
        symmetry_mode=int(symmetry_mode),
        origin_mode=int(origin_mode),
        origin_s=float(origin_s),
        shooting_mode=int(shooting_mode),
        diagnose_subharmonics=1,
        t_max=float(t_max),
        has_x0=0,
        x0=cb.c_dptr(),
        has_key0=0,
        key0=cb.c_i32p(),
        key0_len=0,
        has_gv0=0,
        gv0=cb.c_i32p(),
        num_pending0=0,
        pend0_t=cb.c_dptr(),
        pend0_gate=cb.c_i32p(),
        pend0_val=cb.c_i32p(),
        num_suppress0=0,
        supp0_trig_idx=cb.c_i32p(),
        n_settle=25,
        orbit_any=int(orbit_any),
    )


def _check_balance_and_avg(lib, res_h, sim, py_res, exprs, label):
    b9 = np.empty(9, dtype=np.float64)
    assert lib.pwl_result_balance(res_h, b9.ctypes.data_as(cb.c_dptr)) == 0
    py_b = py_res.balance()
    assert b9[6] < 1e-8, f"{label}: balance rel={b9[6]}"
    assert abs(b9[0] - py_b["P_in"]) <= 1e-7 * max(1.0, py_b["P_in"])
    assert abs(b9[2] - py_b["P_diss"]) <= 1e-7 * max(1.0, py_b["P_diss"])

    for expr in exprs:
        coef, c0 = sim.net.coefficients(expr)
        ca = np.ascontiguousarray(coef, dtype=np.float64)
        v = ctypes.c_double()
        assert lib.pwl_result_avg(res_h, ca.ctypes.data_as(cb.c_dptr), float(c0), ctypes.byref(v)) == 0
        py_v = py_res.avg(expr)
        assert abs(v.value - py_v) <= 1e-7 * max(1.0, abs(py_v)), f"{label} avg({expr}): {v.value} vs {py_v}"


def _run_steady_state(lib, eng, sim, **kw):
    n = sim.net.n
    klen = sim.net.nsw + sim.net.nd + sim.net.ncq
    popts = _default_popts(**kw)
    res_h = cb.c_voidp()
    x0_out = np.empty(n, dtype=np.float64)
    key_out = np.empty(klen, dtype=np.int32)
    info_json = ctypes.c_char_p()
    rc = lib.pwl_engine_steady_state(
        eng, ctypes.byref(popts),
        ctypes.byref(res_h),
        x0_out.ctypes.data_as(cb.c_dptr) if n else cb.c_dptr(),
        key_out.ctypes.data_as(cb.c_i32p) if klen else cb.c_i32p(),
        ctypes.byref(info_json),
    )
    assert rc == 0, f"steady_state failed ({rc}): {lib.pwl_engine_last_error(eng)}"
    info = json.loads(info_json.value.decode("utf-8"))
    return res_h, x0_out, tuple(int(v) for v in key_out), info


def main():
    lib = cb.get_lib()

    # 1. Greinacher period_map + steady_state (record=True and record=False)
    ckt_g, gates_g, T_g, _ = greinacher(stages=2)
    sim_g = P.Simulator(ckt_g, T_g, gates_g, steps=64, backend="python")
    py_pm_x, py_pm_J, _ = sim_g.period_map(np.zeros(sim_g.net.n), jac=True)
    py_g = sim_g.steady_state(nsamp=200)
    _, _, py_g_info_nr = sim_g.steady_state(record=False)

    eng_g = _build_engine(lib, sim_g)
    try:
        n = sim_g.net.n
        klen = sim_g.net.nsw + sim_g.net.nd + sim_g.net.ncq
        x_pm = np.empty(n, dtype=np.float64)
        J_pm = np.empty((n, n), dtype=np.float64)
        k_pm = np.empty(klen, dtype=np.int32)
        ks_pm = np.empty(klen, dtype=np.int32)
        gv_pm = np.empty(len(sim_g.net.gate_names), dtype=np.int32)
        dx_pm = np.empty(n, dtype=np.float64)
        nev_pm = ctypes.c_int64()
        stiff_pm = ctypes.c_double()
        jb_pm = ctypes.c_int32()
        raw_json = ctypes.c_char_p()
        xzero = np.zeros(n, dtype=np.float64)
        assert lib.pwl_engine_period_map(
            eng_g, xzero.ctypes.data_as(cb.c_dptr), cb.c_i32p(), 0, 1,
            x_pm.ctypes.data_as(cb.c_dptr), J_pm.ctypes.data_as(cb.c_dptr),
            k_pm.ctypes.data_as(cb.c_i32p), ks_pm.ctypes.data_as(cb.c_i32p),
            gv_pm.ctypes.data_as(cb.c_i32p), dx_pm.ctypes.data_as(cb.c_dptr),
            ctypes.byref(nev_pm), ctypes.byref(stiff_pm), ctypes.byref(jb_pm),
            ctypes.byref(raw_json),
        ) == 0
        assert la.norm(x_pm - py_pm_x) <= 1e-8 * max(1.0, la.norm(py_pm_x))
        assert la.norm(J_pm - py_pm_J) <= 1e-6 * max(1.0, la.norm(py_pm_J))

        res_g, x0_g, key_g, info_g = _run_steady_state(lib, eng_g, sim_g, nsamp=200, record=True)
        try:
            assert info_g["residual"] < 1e-9
            assert key_g == tuple(py_g.key_start)
            assert la.norm(x0_g - py_g.x0) <= 1e-7 * max(1.0, la.norm(py_g.x0))
            _check_balance_and_avg(lib, res_g, sim_g, py_g, ["Rload.v", "Vin.i"], "greinacher")
        finally:
            lib.pwl_result_destroy(res_g)

        res_g_nr, x0_g_nr, key_g_nr, info_g_nr = _run_steady_state(lib, eng_g, sim_g, record=False)
        assert not res_g_nr
        assert la.norm(x0_g_nr - py_g.x0) <= 1e-7 * max(1.0, la.norm(py_g.x0))
        assert info_g_nr["iterations"] <= py_g_info_nr["iterations"] + 2
        print(f"[PASS] greinacher period_map + steady_state (iters={info_g['iterations']}, res={info_g['residual']:.2e})")
    finally:
        lib.pwl_engine_destroy(eng_g)

    # 2. lcc_fb: full-period, symmetry=True, and symmetry='fallback'
    ckt_l, gates_l, T_l, _ = lcc_fb()
    sim_l = P.Simulator(ckt_l, T_l, gates_l, steps=80, backend="python")
    sym_pairs = [("Q1", "Q3"), ("Q2", "Q4"), ("D5", "D6"), ("D7", "D8"), ("Cj5", "Cj6"), ("Cj7", "Cj8")]
    sym_nodes = [("a", "b"), ("r1", "s0"), ("j5", "j6"), ("j7", "j8")]
    sym_neg = ["Lr", "Cs", "Lk1", "Lm", "Lk2", "Cpar"]
    sym_dict = sim_l.set_symmetry(pairs=sym_pairs, nodes=sym_nodes, negate=sym_neg, check=False)

    py_l_full = sim_l.steady_state(symmetry=False, tol=1e-10, nsamp=200)
    py_l_sym = sim_l.steady_state(symmetry=True, tol=1e-10, nsamp=200)

    eng_l = _build_engine(lib, sim_l)
    try:
        # Check trajectory parity in C++
        S_mat = np.ascontiguousarray(sym_dict["S"], dtype=np.float64)
        sw_p = np.ascontiguousarray(sym_dict["sw"], dtype=np.int32)
        d_p = np.ascontiguousarray(sym_dict["d"], dtype=np.int32)
        cq_p = np.ascontiguousarray(sym_dict["cq"], dtype=np.int32)
        gp = np.ascontiguousarray(sym_dict["gperm"], dtype=np.int32)
        gi = np.ascontiguousarray(sym_dict["ginv"], dtype=np.int32)
        assert lib.pwl_engine_set_symmetry(
            eng_l,
            S_mat.ctypes.data_as(cb.c_dptr),
            sw_p.ctypes.data_as(cb.c_i32p) if sw_p.size else cb.c_i32p(),
            d_p.ctypes.data_as(cb.c_i32p) if d_p.size else cb.c_i32p(),
            cq_p.ctypes.data_as(cb.c_i32p) if cq_p.size else cb.c_i32p(),
            gp.ctypes.data_as(cb.c_i32p) if gp.size else cb.c_i32p(),
            gi.ctypes.data_as(cb.c_i32p) if gi.size else cb.c_i32p(),
        ) == 0
        sym_chk_err = ctypes.c_double()
        sym_worst = ctypes.c_char_p()
        assert lib.pwl_engine_check_symmetry_trajectory(
            eng_l, cb.c_dptr(), 2, ctypes.byref(sym_chk_err), ctypes.byref(sym_worst),
        ) == 0
        assert sym_chk_err.value <= 1e-8, f"lcc_fb check_symmetry_trajectory={sym_chk_err.value} ({sym_worst.value})"

        res_lf, x0_lf, _, info_lf = _run_steady_state(lib, eng_l, sim_l, tol=1e-10, nsamp=200, symmetry_mode=0)
        res_ls, x0_ls, _, info_ls = _run_steady_state(lib, eng_l, sim_l, tol=1e-10, nsamp=200, symmetry_mode=1)
        try:
            assert info_ls["symmetry"] is True and info_ls["symmetry_error"] < 1e-7
            sc = np.maximum(1e-12, sim_l.scales.maximum) if sim_l.scales.maximum is not None else np.ones_like(x0_lf)
            assert np.max(np.abs(x0_lf - py_l_full.x0) / sc) < 1e-7
            assert np.max(np.abs(x0_ls - py_l_sym.x0) / sc) < 1e-7
            _check_balance_and_avg(lib, res_ls, sim_l, py_l_sym, ["Vo.i", "Lr.i", "Cs.v"], "lcc_fb_sym")
            print(f"[PASS] lcc_fb full & symmetry=True (sym_err={info_ls['symmetry_error']:.2e}, full_iters={info_lf['iterations']}, sym_iters={info_ls['iterations']})")
        finally:
            lib.pwl_result_destroy(res_lf)
            lib.pwl_result_destroy(res_ls)
    finally:
        lib.pwl_engine_destroy(eng_l)

    # 2b. lcc_fb broken symmetry -> symmetry=True raises SymmetryError (status 8) & symmetry='fallback' recovers
    ckt_l.set("D5", vf=25.0)
    sim_l._check()
    sim_l.set_symmetry(pairs=sym_pairs, nodes=sym_nodes, negate=sym_neg, check=False)
    py_l_fb = sim_l.steady_state(symmetry="fallback", tol=1e-10, nsamp=200)
    eng_l2 = _build_engine(lib, sim_l)
    try:
        assert lib.pwl_engine_set_symmetry(
            eng_l2, S_mat.ctypes.data_as(cb.c_dptr),
            sw_p.ctypes.data_as(cb.c_i32p), d_p.ctypes.data_as(cb.c_i32p),
            cq_p.ctypes.data_as(cb.c_i32p), gp.ctypes.data_as(cb.c_i32p), gi.ctypes.data_as(cb.c_i32p),
        ) == 0
        popts_sym = _default_popts(tol=1e-10, nsamp=200, symmetry_mode=1)
        rh = cb.c_voidp()
        ij = ctypes.c_char_p()
        rc = lib.pwl_engine_steady_state(eng_l2, ctypes.byref(popts_sym), ctypes.byref(rh), cb.c_dptr(), cb.c_i32p(), ctypes.byref(ij))
        assert rc == 8, f"Expected PWL_STATUS_ERR_SYMMETRY (8), got {rc}"

        res_fb, x0_fb, _, info_fb = _run_steady_state(lib, eng_l2, sim_l, tol=1e-10, nsamp=200, symmetry_mode=2)
        try:
            assert info_fb["symmetry"] is False and "symmetry_fallback" in info_fb
            _check_balance_and_avg(lib, res_fb, sim_l, py_l_fb, ["Vo.i"], "lcc_fb_fallback")
            print(f"[PASS] lcc_fb symmetry=True reject & symmetry='fallback' recovery (fb_err={info_fb['symmetry_fallback']['symmetry_error']:.2e})")
        finally:
            lib.pwl_result_destroy(res_fb)
    finally:
        lib.pwl_engine_destroy(eng_l2)

    # 3. K_CQ_XF driven steady_state
    ckt_kcq = P.Circuit("K_CQ_XF_SS")
    ckt_kcq.V("Vin", "in", "0", 12.0)
    ckt_kcq.R("Rin", "in", "p", 0.5)
    ckt_kcq.SW("S1", "p", "sw", gate="g1", ron=0.05, roff=1e6)
    ckt_kcq.L("L1", "sw", "0", 100e-6)
    ckt_kcq.L("L2", "s", "0", 400e-6)
    ckt_kcq.K("K12", ["L1", "L2"], np.array([[100e-6, 150e-6], [150e-6, 400e-6]]))
    ckt_kcq.XF("X1", [("sw", "0", 1.0), ("x2", "0", 2.0)])
    ckt_kcq.D("D1", "s", "out", vf=0.7, ron=0.05, roff=1e7, tau=1e-7)
    cq_pts = np.array([[-10.0, -5e-9], [0.0, 0.0], [5.0, 5e-9], [20.0, 10e-9]])
    ckt_kcq.CQ("Cnl", "out", "0", cq_pts)
    ckt_kcq.R("Rload", "out", "x2", 10.0)
    sim_kcq = P.Simulator(ckt_kcq, 20e-6, {"g1": [(0.0, 8e-6)]}, steps=64, backend="python")
    py_kcq = sim_kcq.steady_state(nsamp=120)
    eng_kcq = _build_engine(lib, sim_kcq)
    try:
        res_k, x0_k, _, info_k = _run_steady_state(lib, eng_kcq, sim_kcq, nsamp=120)
        try:
            sc = sim_kcq._scales()
            assert np.max(np.abs(x0_k - py_kcq.x0) / sc[:sim_kcq.net.n]) < 1e-7
            _check_balance_and_avg(lib, res_k, sim_kcq, py_kcq, ["Rload.v", "D1.i", "Cnl.q"], "K_CQ_XF")
            print(f"[PASS] K_CQ_XF steady_state parity (iters={info_k['iterations']})")
        finally:
            lib.pwl_result_destroy(res_k)
    finally:
        lib.pwl_engine_destroy(eng_kcq)

    # 4. Peak-current-mode buck with delayed turn-off straddling t = T -> origin='auto' shift & transfer to t = 0
    Vin_o, Vo_o, L_o, vf_o, f_o = 48.0, 30.0, 10e-6, 0.5, 200e3
    T_org = 1.0 / f_o
    Ipk_o, td_o = 6.0, 50e-9
    m1_o, m2_o = (Vin_o - Vo_o) / L_o, (Vo_o + vf_o) / L_o
    i0_o = (Ipk_o + m1_o * td_o - m2_o * T_org + m2_o * Ipk_o / m1_o + m2_o * td_o) / (1.0 + m2_o / m1_o)
    tc_o = (Ipk_o - i0_o) / m1_o
    phi_o = T_org - tc_o - 0.5 * td_o
    ckt_org = P.Circuit("OriginShiftPCM")
    ckt_org.V("Vin", "in", "0", Vin_o)
    ckt_org.SW("S", "in", "sw", gate="g", ron=0.0, roff=1e12)
    ckt_org.D("D", "0", "sw", vf=vf_o, ron=0.0, roff=1e12)
    ckt_org.L("L", "sw", "o", L_o)
    ckt_org.V("Vo", "o", "0", Vo_o)
    sim_org = P.Simulator(ckt_org, T_org, {"g": [(phi_o, phi_o + 0.95 * T_org)]}, steps=100, backend="python")
    sim_org.add_trigger("peak", "L.i", "g", 0, direction=1, const=-Ipk_o, delay=td_o)
    py_org = sim_org.steady_state(orbit="any", nsamp=120, origin="auto")
    eng_org = _build_engine(lib, sim_org)
    try:
        res_o, x0_o, _, info_o = _run_steady_state(lib, eng_org, sim_org, nsamp=120, origin_mode=0, orbit_any=1)
        try:
            # C++ vs Python instants, two computations: bars.TOOL_RESOLUTION of the period (tests/support/bars.py)
            assert info_o["origin"] != 0.0
            bars.assert_agree(info_o["origin"], py_org.info["origin"], 'origin', scale=T_org)
            assert len(info_o["pending"]) == 1 and tuple(info_o["pending"][0][1:]) == ("g", 0)
            bars.assert_agree(info_o["pending"][0][0], py_org.info["pending"][0][0], 'pending time', scale=T_org)
            sc = sim_org._scales()[:sim_org.net.n]
            assert np.max(np.abs(x0_o - py_org.x0) / sc) < 1e-9
            _check_balance_and_avg(lib, res_o, sim_org, py_org, ["L.i", "S.i"], "origin_auto")
            print(f"[PASS] origin='auto' shift + transfer to t=0 parity (origin={info_o['origin']:.6e} s, pending={info_o['pending']})")
        finally:
            lib.pwl_result_destroy(res_o)
    finally:
        lib.pwl_engine_destroy(eng_org)

    # 5. Autonomous hysteretic buck oscillator (steady_state_autonomous)
    ckt_aut = P.Circuit("AutoHystBuck")
    ckt_aut.V("Vin", "in", "0", 24.0)
    ckt_aut.SW("S1", "in", "sw", gate="g1", ron=20e-3, roff=1e7)
    ckt_aut.D("D1", "0", "sw", vf=0.7, ron=20e-3, roff=1e7)
    ckt_aut.L("L1", "sw", "out", 50e-6, i0=2.0)
    ckt_aut.C("Co", "out", "0", 10e-6, v0=11.9)
    ckt_aut.R("Rl", "out", "0", 5.0)
    sim_aut = P.Simulator(ckt_aut, 20e-6, {"g1": 1}, steps=100, backend="python")
    sim_aut.add_trigger("ov", "v(out) - 12.2", "g1", 0, direction=1, delay=0.0)
    sim_aut.add_trigger("uv", "v(out) - 11.8", "g1", 1, direction=-1, delay=200e-9)

    py_aut = sim_aut.steady_state_autonomous("uv", nsamp=200)
    py_aut_x, py_aut_Tp, py_aut_info = sim_aut.steady_state_autonomous("uv", record=False)

    eng_aut = _build_engine(lib, sim_aut)
    try:
        n = sim_aut.net.n
        klen = sim_aut.net.nsw + sim_aut.net.nd + sim_aut.net.ncq
        popts_a = _default_popts(max_iter=40, n_init=5, nsamp=200, record=True)
        res_a = cb.c_voidp()
        x0_a = np.empty(n, dtype=np.float64)
        key_a = np.empty(klen, dtype=np.int32)
        Tp_a = ctypes.c_double()
        ij_a = ctypes.c_char_p()
        rc = lib.pwl_engine_steady_state_autonomous(
            eng_aut, 1, b"uv", ctypes.byref(popts_a),
            ctypes.byref(res_a), x0_a.ctypes.data_as(cb.c_dptr), key_a.ctypes.data_as(cb.c_i32p),
            ctypes.byref(Tp_a), ctypes.byref(ij_a),
        )
        assert rc == 0, f"steady_state_autonomous failed ({rc}): {lib.pwl_engine_last_error(eng_aut)}"
        try:
            info_a = json.loads(ij_a.value.decode("utf-8"))
            assert abs(Tp_a.value - py_aut.T) <= 1e-8 * py_aut.T
            sc = sim_aut._scales()[:n]
            assert np.max(np.abs(x0_a - py_aut.x0) / sc) < 1e-7
            _check_balance_and_avg(lib, res_a, sim_aut, py_aut, ["v(out)", "L1.i"], "autonomous")
        finally:
            lib.pwl_result_destroy(res_a)

        popts_a_nr = _default_popts(max_iter=40, n_init=5, nsamp=200, record=False)
        res_anr = cb.c_voidp()
        Tp_anr = ctypes.c_double()
        rc2 = lib.pwl_engine_steady_state_autonomous(
            eng_aut, 1, b"uv", ctypes.byref(popts_a_nr),
            ctypes.byref(res_anr), x0_a.ctypes.data_as(cb.c_dptr), key_a.ctypes.data_as(cb.c_i32p),
            ctypes.byref(Tp_anr), ctypes.byref(ij_a),
        )
        assert rc2 == 0 and not res_anr
        assert abs(Tp_anr.value - py_aut_Tp) <= 1e-8 * py_aut_Tp
        print(f"[PASS] autonomous steady_state_autonomous parity (Tp={Tp_a.value:.6e} s, iters={info_a['iterations']})")
    finally:
        lib.pwl_engine_destroy(eng_aut)

    print("ALL LAYER 5 PERIODIC SHOOTING TESTS PASSED.")


if __name__ == "__main__":
    main()
