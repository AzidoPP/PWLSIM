"""Verify Layer 4 C++ (record + result) in pwlsim_core.dll against Python pwlsim."""
from __future__ import annotations

import ctypes
import json
import math
import os
import sys
import time


import numpy as np
import scipy.linalg as la

import pwlsim as P
from pwlsim import _cpp_backend as cb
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


def _run_recorded_cpp(lib, eng, sim, t1, nsamp=200, lazy_only=True, ts_override=None):
    ts = (
        np.ascontiguousarray(ts_override, dtype=np.float64)
        if ts_override is not None
        else np.ascontiguousarray(sim._sample_times(0.0, t1, nsamp), dtype=np.float64)
    )
    res_h = cb.c_voidp()
    n_ev = ctypes.c_int64(0)
    stiff = ctypes.c_double(0.0)
    warn_json = ctypes.c_char_p()
    rc = lib.pwl_engine_run_recorded(
        eng,
        cb.c_dptr(), 0.0, float(t1),
        cb.c_i32p(), 0,
        cb.c_i32p(),
        cb.c_i32p(), 0,
        ts.ctypes.data_as(cb.c_dptr) if ts.size else cb.c_dptr(),
        int(ts.size),
        1 if lazy_only else 0,
        1,
        b"transient",
        ctypes.byref(res_h),
        ctypes.byref(n_ev),
        ctypes.byref(stiff),
        ctypes.byref(warn_json),
    )
    assert rc == 0, f"pwl_engine_run_recorded failed ({rc}): {lib.pwl_engine_last_error(eng)}"
    return res_h


def _check_circuit(lib, name, sim, periods, exprs, prod_pair, split_el, nsamp=150, check_fourier_eform=True,
                   ref2=None):
    t1 = periods * sim.T
    py = sim.transient(t1, nsamp=nsamp, record=True)
    # di/dt just before an event is Y_i M z: in a stiff configuration |Y_i| |M| |z| >> |Y_i M z| and the value carries
    # the rounding of z amplified by that ratio.  Its scatter is measured on the reference itself: the
    # Python engine with one step more per period (same exact solution, another rounding path); the C++ value must
    # be within 8 x that scatter, or within 1e-2 relative where the scatter is smaller.
    didt_scatter = [0.0, 0.0]
    if ref2 is not None:
        py2 = ref2.transient(t1, nsamp=nsamp, record=True)
        if len(py2.events) == len(py.events) and len(py.events) > 0:
            didt_scatter = [float(la.norm(py2.events[k]["didt_before"] - py.events[k]["didt_before"])) for k in (0, -1)]
    assert sim.backend_stats()['cpp'] == 0, f"{name}: reference did not run on the Python backend"
    eng = _build_engine(lib, sim)
    res = _run_recorded_cpp(lib, eng, sim, t1, nsamp=nsamp, lazy_only=True)
    try:
        t0_c, t1_c, sp_c, T_c = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        np_c, nsm_c, nev_c, nsr_c = ctypes.c_int32(), ctypes.c_int32(), ctypes.c_int32(), ctypes.c_int32()
        assert lib.pwl_result_meta(
            res, ctypes.byref(t0_c), ctypes.byref(t1_c), ctypes.byref(sp_c), ctypes.byref(T_c),
            ctypes.byref(np_c), ctypes.byref(nsm_c), ctypes.byref(nev_c), ctypes.byref(nsr_c),
        ) == 0
        assert abs(sp_c.value - py.span) <= 1e-12
        assert nev_c.value == len(py.events), f"{name}: events {nev_c.value} != {len(py.events)}"

        # Check states
        n, m = sim.net.n, sim.net.m
        x0_c = np.empty(n, dtype=np.float64)
        x1_c = np.empty(n, dtype=np.float64)
        assert lib.pwl_result_states(
            res, x0_c.ctypes.data_as(cb.c_dptr), x1_c.ctypes.data_as(cb.c_dptr),
            cb.c_dptr(), cb.c_i32p(), cb.c_i32p(), cb.c_i32p(), cb.c_i32p(),
        ) == 0
        assert la.norm(x1_c - py.x1) / max(1.0, la.norm(py.x1)) < 1e-8

        # Single-output lazy queries BEFORE totals materialization
        for expr in exprs:
            coef, c0 = sim.net.coefficients(expr)
            coef_arr = np.ascontiguousarray(coef, dtype=np.float64)
            cp = coef_arr.ctypes.data_as(cb.c_dptr)
            v = ctypes.c_double()

            assert lib.pwl_result_avg(res, cp, float(c0), ctypes.byref(v)) == 0
            py_avg = py.avg(expr)
            assert abs(v.value - py_avg) <= 1e-9 * max(1.0, abs(py_avg)), f"{name} avg({expr}): {v.value} vs {py_avg}"

            assert lib.pwl_result_rms(res, cp, float(c0), ctypes.byref(v)) == 0
            py_rms = py.rms(expr)
            assert abs(v.value - py_rms) <= 1e-9 * max(1.0, abs(py_rms)), f"{name} rms({expr}): {v.value} vs {py_rms}"

            # peak
            mn, mx = ctypes.c_double(), ctypes.c_double()
            hmn, hmx = ctypes.c_int32(), ctypes.c_int32()
            tmn, tmx = ctypes.c_double(), ctypes.c_double()
            assert lib.pwl_result_peak(
                res, cp, float(c0), ctypes.byref(mn), ctypes.byref(mx),
                ctypes.byref(hmn), ctypes.byref(tmn), ctypes.byref(hmx), ctypes.byref(tmx),
            ) == 0
            py_pk = py.peak(expr)
            assert abs(mn.value - py_pk["min"]) <= 1e-7 * max(1.0, abs(py_pk["min"]))
            assert abs(mx.value - py_pk["max"]) <= 1e-7 * max(1.0, abs(py_pk["max"]))

            # wave & integral_wave & value
            wlen = ctypes.c_int32()
            assert lib.pwl_result_wave_len(res, 1, ctypes.byref(wlen)) == 0
            tw = np.empty(wlen.value, dtype=np.float64)
            yw = np.empty(wlen.value, dtype=np.float64)
            olen = ctypes.c_int32()
            assert lib.pwl_result_wave(res, cp, float(c0), 1, tw.ctypes.data_as(cb.c_dptr), yw.ctypes.data_as(cb.c_dptr), ctypes.byref(olen)) == 0
            py_t, py_y = py.wave(expr)
            assert len(tw) == len(py_t)
            assert la.norm(yw - py_y) <= 1e-7 * max(1.0, la.norm(py_y))

            assert lib.pwl_result_wave_len(res, 0, ctypes.byref(wlen)) == 0
            tiw = np.empty(wlen.value, dtype=np.float64)
            yiw = np.empty(wlen.value, dtype=np.float64)
            assert lib.pwl_result_integral_wave(res, cp, float(c0), tiw.ctypes.data_as(cb.c_dptr), yiw.ctypes.data_as(cb.c_dptr), ctypes.byref(olen)) == 0
            _, py_iy = py.integral_wave(expr)
            assert la.norm(yiw - py_iy) <= 1e-8 * max(1.0, la.norm(py_iy))

            # value at start (t0+) and end (t1-)
            assert lib.pwl_result_value(res, cp, float(c0), t0_c.value, ctypes.byref(v)) == 0
            py_v0 = py.value(expr, "start")
            assert abs(v.value - py_v0) <= 1e-8 * max(1.0, abs(py_v0))
            assert lib.pwl_result_value(res, cp, float(c0), t1_c.value, ctypes.byref(v)) == 0
            py_v1 = py.value(expr, "end")
            assert abs(v.value - py_v1) <= 1e-8 * max(1.0, abs(py_v1))

            # fourier auto (vs Python auto AND C++ eform)
            nmax = 8
            fbuf = np.empty((nmax + 1, 2), dtype=np.float64)
            ef, evc, heb, hpars = ctypes.c_int32(), ctypes.c_int32(), ctypes.c_int32(), ctypes.c_int32()
            eb, fsc, prs = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
            assert lib.pwl_result_fourier(
                res, cp, float(c0), nmax, 0.0, 0, fbuf.ctypes.data_as(cb.c_dptr),
                ctypes.byref(ef), ctypes.byref(evc), ctypes.byref(heb), ctypes.byref(eb),
                ctypes.byref(fsc), ctypes.byref(hpars), ctypes.byref(prs),
            ) == 0
            c_cpp = fbuf[:, 0] + 1j * fbuf[:, 1]
            c_py, inf_py = py.fourier(expr, nmax, info=True)
            assert la.norm(c_cpp - c_py) <= 1e-8 * max(1.0, la.norm(c_py)), f"{name} fourier({expr})"
            if inf_py["parseval"] is not None:
                assert hpars.value == 1 and abs(prs.value - inf_py["parseval"]) < 1e-8
            if check_fourier_eform:
                ebuf = np.empty((nmax + 1, 2), dtype=np.float64)
                assert lib.pwl_result_fourier(
                    res, cp, float(c0), nmax, 0.0, 2, ebuf.ctypes.data_as(cb.c_dptr),
                    ctypes.byref(ef), ctypes.byref(evc), ctypes.byref(heb), ctypes.byref(eb),
                    ctypes.byref(fsc), ctypes.byref(hpars), ctypes.byref(prs),
                ) == 0
                c_ef = ebuf[:, 0] + 1j * ebuf[:, 1]
                assert la.norm(c_cpp - c_ef) <= 1e-8 * max(1.0, la.norm(c_ef))

        # integral_prod
        ca, c0a = sim.net.coefficients(prod_pair[0])
        cb_, c0b = sim.net.coefficients(prod_pair[1])
        vp = ctypes.c_double()
        assert lib.pwl_result_integral_prod(
            res,
            np.ascontiguousarray(ca, dtype=np.float64).ctypes.data_as(cb.c_dptr), float(c0a),
            np.ascontiguousarray(cb_, dtype=np.float64).ctypes.data_as(cb.c_dptr), float(c0b),
            ctypes.byref(vp),
        ) == 0
        py_ip = py.integral_prod(prod_pair[0], prod_pair[1])
        assert abs(vp.value - py_ip) <= 1e-9 * max(1.0, abs(py_ip))

        # stored_energy, losses, balance
        se = ctypes.c_double()
        assert lib.pwl_result_stored_energy(res, cb.c_dptr(), 1, ctypes.byref(se)) == 0
        assert abs(se.value - py.stored_energy(which="end")) <= 1e-10 * max(1.0, py.stored_energy(which="end"))

        b9 = np.empty(9, dtype=np.float64)
        assert lib.pwl_result_balance(res, b9.ctypes.data_as(cb.c_dptr)) == 0
        py_b = py.balance()
        assert abs(b9[0] - py_b["P_in"]) <= 1e-8 * max(1.0, py_b["P_in"])
        assert abs(b9[2] - py_b["P_diss"]) <= 1e-8 * max(1.0, py_b["P_diss"])
        assert b9[6] < 1e-10, f"{name}: balance rel={b9[6]}"

        loss_names = [e.name for e in sim.ckt.elements if e.kind in ("R", "SW", "D")]
        larr = np.empty(len(loss_names), dtype=np.float64)
        assert lib.pwl_result_losses(res, larr.ctypes.data_as(cb.c_dptr)) == 0
        py_l = py.losses()
        for nm, val in zip(loss_names, larr):
            assert abs(val - py_l[nm]) <= 1e-8 * max(1.0, abs(py_l[nm]))

        # split
        on4 = np.empty(4, dtype=np.float64)
        off4 = np.empty(4, dtype=np.float64)
        assert lib.pwl_result_split(res, split_el.encode("utf-8"), on4.ctypes.data_as(cb.c_dptr), off4.ctypes.data_as(cb.c_dptr)) == 0
        py_sp = py.split(split_el)
        assert abs(on4[0] - py_sp["on"]["t"]) <= 1e-9 * max(1e-12, py_sp["on"]["t"])
        assert abs(on4[3] - py_sp["on"]["int_vi"]) <= 1e-8 * max(1.0, abs(py_sp["on"]["int_vi"]))

        # audit
        aok, vdi, hvt, idi, hit, rdi = (ctypes.c_int32() for _ in range(6))
        aw, avex, avt, ain, ait, arq = (ctypes.c_double() for _ in range(6))
        assert lib.pwl_result_audit(
            res, 1e-6, ctypes.byref(aok), ctypes.byref(aw),
            ctypes.byref(avex), ctypes.byref(vdi), ctypes.byref(hvt), ctypes.byref(avt),
            ctypes.byref(ain), ctypes.byref(idi), ctypes.byref(hit), ctypes.byref(ait),
            ctypes.byref(arq), ctypes.byref(rdi),
        ) == 0
        py_au = py.audit(1e-6)
        assert bool(aok.value) == py_au["ok"]

        # events data
        nev = nev_c.value
        ns = sim.net.nsw + sim.net.nd
        et_a = np.empty(nev, dtype=np.float64)
        eg_a = np.empty(nev, dtype=np.int32)
        ep_a = np.empty(nev, dtype=np.int32)
        vb = np.empty((nev, ns), dtype=np.float64)
        ib = np.empty((nev, ns), dtype=np.float64)
        va = np.empty((nev, ns), dtype=np.float64)
        ia = np.empty((nev, ns), dtype=np.float64)
        didt = np.empty((nev, ns), dtype=np.float64)
        dvdt = np.empty((nev, ns), dtype=np.float64)
        evj = ctypes.c_char_p()
        assert lib.pwl_result_events_data(
            res, et_a.ctypes.data_as(cb.c_dptr), eg_a.ctypes.data_as(cb.c_i32p), ep_a.ctypes.data_as(cb.c_i32p),
            vb.ctypes.data_as(cb.c_dptr), ib.ctypes.data_as(cb.c_dptr),
            va.ctypes.data_as(cb.c_dptr), ia.ctypes.data_as(cb.c_dptr),
            didt.ctypes.data_as(cb.c_dptr), dvdt.ctypes.data_as(cb.c_dptr),
            ctypes.byref(evj),
        ) == 0
        ev_parsed = json.loads(evj.value.decode("utf-8"))
        assert len(ev_parsed) == len(py.events)
        if nev > 0:
            assert abs(et_a[0] - py.events[0]["t"]) <= 1e-12
            assert la.norm(vb[0] - py.events[0]["v_before"]) <= 1e-8 * max(1.0, la.norm(py.events[0]["v_before"]))
            assert la.norm(ib[0] - py.events[0]["i_before"]) <= 1e-8 * max(1.0, la.norm(py.events[0]["i_before"]))
            assert la.norm(va[0] - py.events[0]["v_after"]) <= 1e-8 * max(1.0, la.norm(py.events[0]["v_after"]))
            assert la.norm(ia[0] - py.events[0]["i_after"]) <= 1e-8 * max(1.0, la.norm(py.events[0]["i_after"]))
            for k_, sc_ in zip((0, -1), didt_scatter):
                e_ = la.norm(didt[k_] - py.events[k_]["didt_before"])
                b_ = max(1e-2 * max(1.0, la.norm(py.events[k_]["didt_before"])), 8.0 * sc_)
                print(f"  {name}: didt event {k_}: |cpp-py| {e_:.3e}, reference scatter {sc_:.3e}")
                assert e_ <= b_, f"{name}: didt event {k_}: |cpp-py| {e_:.3e} > {b_:.3e} (reference scatter {sc_:.3e})"
            if "qrr" in py.events[-1]:
                assert abs(ev_parsed[-1]["qrr"]["D1"]["Qrr"] - py.events[-1]["qrr"]["D1"]["Qrr"]) < 1e-15
    finally:
        lib.pwl_result_destroy(res)
        lib.pwl_engine_destroy(eng)


def main():
    lib = cb.get_lib()

    # 1. Greinacher 10T
    ckt_g, gates_g, T_g, _ = greinacher(stages=2)
    sim_g = P.Simulator(ckt_g, T_g, gates_g, steps=64, backend="python")
    _check_circuit(lib, "greinacher(10T)", sim_g, 10, ["Rload.v", "Da1.i", "Vin.i"], ("Da1.v", "Da1.i"), "Da1",
                   ref2=P.Simulator(ckt_g, T_g, gates_g, steps=65, backend="python"))
    print("[PASS] greinacher Layer 4 result parity (avg/rms/peak/fourier/balance/audit/split/events)")

    # 2. Full-bridge LCC 8T
    ckt_l, gates_l, T_l, _ = lcc_fb()
    sim_l = P.Simulator(ckt_l, T_l, gates_l, steps=80, backend="python")
    _check_circuit(lib, "lcc_fb(8T)", sim_l, 8, ["Lr.i", "Cs.v", "Vo.i"], ("Q1.v", "Q1.i"), "Q1",
                   ref2=P.Simulator(ckt_l, T_l, gates_l, steps=81, backend="python"))
    print("[PASS] lcc_fb Layer 4 result parity")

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
    _check_circuit(lib, "K_CQ_XF(3T)", sim_kcq, 3, ["L1.i", "Cnl.v", "D1.i"], ("D1.v", "D1.i"), "D1")
    print("[PASS] K_CQ_XF Layer 4 result parity (incl. K energy, CQ energy, qrr, balance)")

    # 4. Stiff cancellation RC discharge with huge DC offset vs tiny decay
    ckt_stiff = P.Circuit("StiffCancel")
    ckt_stiff.V("Vin", "in", "0", 100.0)
    ckt_stiff.R("R1", "in", "n1", 1000.0)
    ckt_stiff.C("C1", "n1", "0", 100e-6, v0=99.999999)
    sim_stiff = P.Simulator(ckt_stiff, 1e-8, {}, steps=10, backend="python")
    py_st = sim_stiff.transient(1e-8, nsamp=20, record=True)
    eng_st = _build_engine(lib, sim_stiff)
    res_st = _run_recorded_cpp(lib, eng_st, sim_stiff, 1e-8, nsamp=20)
    try:
        coef, c0 = sim_stiff.net.coefficients("R1.v")
        v = ctypes.c_double()
        assert lib.pwl_result_avg(res_st, np.ascontiguousarray(coef, dtype=np.float64).ctypes.data_as(cb.c_dptr), float(c0), ctypes.byref(v)) == 0
        py_rv_avg = py_st.avg("R1.v")
        rel_st = abs(v.value - py_rv_avg) / max(1e-30, abs(py_rv_avg))
        assert rel_st < 1e-11, f"stiff cancellation avg(R1.v): {v.value} vs {py_rv_avg}, rel={rel_st}"
        b9 = np.empty(9, dtype=np.float64)
        assert lib.pwl_result_balance(res_st, b9.ctypes.data_as(cb.c_dptr)) == 0
        py_stb = py_st.balance()
        assert abs(b9[0] - py_stb["P_in"]) <= 1e-8 * abs(py_stb["P_in"])
        assert abs(b9[2] - py_stb["P_diss"]) <= 1e-8 * abs(py_stb["P_diss"])
        assert abs(b9[4] - py_stb["P_store_elements"]) <= 1e-8 * abs(py_stb["P_store_elements"])
        assert abs(b9[7]) / max(1e-30, b9[0]) < 1e-12, f"tellegen rel={abs(b9[7])/b9[0]}"
    finally:
        lib.pwl_result_destroy(res_st)
        lib.pwl_engine_destroy(eng_st)
    print("[PASS] Stiff __float128 cancellation & quad_rows balance parity")

    # 5. lc-1000000-periods recorded on sparse sample grid (Zg == nullptr fast path!)
    L_val, C_val = 1e-6, 1e-6
    omega = 1.0 / math.sqrt(L_val * C_val)
    T_lc = 2.0 * math.pi / omega
    ckt_lc = P.Circuit("LC_1M")
    ckt_lc.C("C1", "n1", "0", C_val, v0=1.0)
    ckt_lc.L("L1", "n1", "0", L_val, i0=0.0)
    sim_lc = P.Simulator(ckt_lc, T_lc, {}, steps=16, backend="python")
    t_lc_end = 1_000_000 * T_lc
    eng_lc = _build_engine(lib, sim_lc)
    ts_sparse = np.linspace(0.0, t_lc_end, 100, endpoint=False)
    t0 = time.perf_counter()
    res_lc = _run_recorded_cpp(lib, eng_lc, sim_lc, t_lc_end, lazy_only=True, ts_override=ts_sparse)
    coef_v, c0_v = sim_lc.net.coefficients("C1.v")
    cp_v = np.ascontiguousarray(coef_v, dtype=np.float64).ctypes.data_as(cb.c_dptr)
    tw = np.empty(100, dtype=np.float64)
    yw = np.empty(100, dtype=np.float64)
    olen = ctypes.c_int32()
    assert lib.pwl_result_wave(res_lc, cp_v, float(c0_v), 0, tw.ctypes.data_as(cb.c_dptr), yw.ctypes.data_as(cb.c_dptr), ctypes.byref(olen)) == 0
    rms_v = ctypes.c_double()
    assert lib.pwl_result_rms(res_lc, cp_v, float(c0_v), ctypes.byref(rms_v)) == 0
    dt_lc = time.perf_counter() - t0
    lib.pwl_result_destroy(res_lc)
    lib.pwl_engine_destroy(eng_lc)
    err_wave = float(np.max(np.abs(yw - np.cos(omega * tw))))
    err_rms = abs(rms_v.value - 1.0 / math.sqrt(2.0))
    assert err_wave < 1e-6 and err_rms < 1e-8
    print(f"[PASS] lc-1000000-periods recorded 100 samples + rms in {dt_lc*1e3:.3f} ms (wave_err={err_wave:.2e}, rms_err={err_rms:.2e})")

    print("ALL LAYER 4 RECORDING & RESULT TESTS PASSED.")


if __name__ == "__main__":
    main()
