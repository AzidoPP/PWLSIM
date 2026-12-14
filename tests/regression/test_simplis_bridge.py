# -*- coding: utf-8 -*-
"""tests of pwlx.simplis_bridge (plain script with asserts).

Part A runs without the solver (number formatting, VPWLR diode model, schedule reading against pwlsim, deck
structure, consistent start, modulator schedules, rational fit).  Part B needs the standalone SIMPLIS solver and is
skipped cleanly when simplis.exe is absent (SB.available() False): cross-check of a circuit with every element kind,
tau emulation, PWM / VCO small signal against pwlsim finite differences and the averaged model, step response,
the SIMPLIS transient sine response against the exact pwlsim reference, run() safety (non-empty directory refused,
solver errors parsed, timeout kills only the solver it started).  Part A also checks the export options
(project=False, POP options, print-variable limit).
Each solver run writes into a fresh directory under the system temp directory (or $SIMPLIS_RUN_ROOT).
run: python -B -m tests.regression.test_simplis_bridge"""
from tests.support.numeric import finite_max
import os
import sys
import math
import time
import tempfile
import warnings

for _k in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import numpy as np                   # noqa: E402
import pwlsim as P                   # noqa: E402
from pwlx import simplis_bridge as SB          # noqa: E402
from tests.support.util import check, check_true, RESULTS, skip, TP     # noqa: E402

warnings.simplefilter("ignore")
RUN_ROOT = tempfile.mkdtemp(prefix="test_simplis_")


def rd(tag):
    return os.path.join(RUN_ROOT, "%s_%d" % (tag, int(time.time() * 1e3) % 10 ** 9))


# ------------------------------------------------------------------------------------------------- circuits
def all_kinds(vo=60.0):
    """every element kind: V, I, R, C, CQ, L, K, XF (negative turns), SW, D (MOSFET cells, rectifier)"""
    T = 1 / 100e3
    ckt = P.Circuit("allkinds")
    ckt.V("Vin", "p", "0", 48.0)
    body = dict(vf=0.8, ron=20e-3, roff=1e7)
    ckt.mosfet("Q1", "p", "a", "g1", ron=10e-3, coss=1e-9, body=body, roff=1e7)
    ckt.mosfet("Q2", "a", "0", "g2", ron=10e-3, coss=P.qv_from_cv([0, 10, 30, 60], [3e-9, 1.5e-9, 0.8e-9, 0.6e-9]),
               body=body, roff=1e7)
    ckt.L("Lr", "a", "a1", 10e-6)
    ckt.C("Cr", "a1", "pm", 330e-9)
    ckt.L("Lp", "pm", "0", 200e-6)
    ckt.L("Ls", "s1", "s0", 200e-6 * 4)
    ckt.K("Kx", ["Lp", "Ls"], [[200e-6, 0.95 * 2 * 200e-6], [0.95 * 2 * 200e-6, 800e-6]])
    ckt.XF("T2", [("pm", "0", 1), ("t1", "t0", -2)])
    ckt.R("Rt", "t1", "t0", 1e3)
    ckt.R("Rt0", "t0", "0", 1e6)
    for d_, a_, k_ in (("D5", "s1", "op"), ("D6", "s0", "op"), ("D7", "on", "s1"), ("D8", "on", "s0")):
        ckt.D(d_, a_, k_, vf=1.0, ron=0.5, roff=1e8)
        ckt.C("Cj" + d_[1], a_, k_, 20e-12)
    ckt.V("Vo", "op", "on", vo)
    ckt.R("Rgo", "on", "0", 1e6)
    ckt.I("Ib", "p", "0", 0.01)
    return ckt, T, P.halfbridge(T, dead=100e-9)


def tau_bridge(tau=200e-9):
    T = 1 / 100e3
    ckt = P.Circuit("taubridge")
    ckt.V("Vin", "p", "0", 100.0)
    body = dict(vf=0.8, ron=5e-3, roff=1e8)
    ckt.mosfet("Q1", "p", "a", "g1", ron=10e-3, coss=200e-12, body=body, roff=1e8)
    ckt.mosfet("Q2", "a", "0", "g2", ron=10e-3, coss=200e-12, body=body, roff=1e8)
    ckt.L("Lx", "a", "x1", 20e-6)
    ckt.C("Cb", "x1", "x", 1e-6)
    for d_, a_, k_ in (("D1", "x", "op"), ("D2", "0", "op"), ("D3", "on", "x"), ("D4", "on", "0")):
        ckt.D(d_, a_, k_, vf=0.7, ron=0.05, roff=1e8, tau=tau)
        ckt.C("Cj" + d_[1], a_, k_, 50e-12)
    ckt.V("Vo", "op", "on", 30.0)
    return ckt, T, P.halfbridge(T, dead=50e-9)


def buck(dead=20e-9, D=0.4):
    Vin, L, C, R, rsw, rl, f = 24.0, 47e-6, 47e-6, 2.0, 10e-3, 20e-3, 100e3
    ckt = P.Circuit("buck")
    ckt.V("Vin", "p", "0", Vin)
    body = dict(vf=0.7, ron=10e-3, roff=1e8)
    ckt.mosfet("Q1", "p", "x", "g1", ron=rsw, coss=None, body=body, roff=1e8)
    ckt.mosfet("Q2", "x", "0", "g2", ron=rsw, coss=None, body=body, roff=1e8)
    ckt.L("L1", "x", "l", L)
    ckt.R("RL", "l", "o", rl)
    ckt.C("Co", "o", "0", C, v0=D * Vin)
    ckt.R("Rload", "o", "0", R)
    return ckt, dict(Vin=Vin, L=L, C=C, R=R, Rt=rsw + rl, T=1 / f, D=D)


# ------------------------------------------------------------------------------------------------- part A
def part_a():
    print("A1 fnum: exact round trip, <= 2 exponent digits, no leading '+'")
    for x in (1e-9, 1.5, -2.5e-12, 0.0, 123456789.123, 5.744478587953724e-06, 1e-99, 9.99e99, 0.1 + 0.2):
        s = SB.fnum(x)
        assert not s.startswith("+"), s
        if "e" in s:
            assert len(s.split("e")[1].lstrip("+-")) <= 2, s
        check("fnum(%r) round trip" % x, float(s), x, atol=0.0)
    for bad in (math.inf, math.nan, 1e100):
        try:
            SB.fnum(bad)
            raise AssertionError("fnum(%r) accepted" % bad)
        except SB.ExportError:
            pass
    check("fnum(1e-120) -> 0", float(SB.fnum(1e-120)), 0.0, atol=0.0)

    print("A2 VPWLR diode model reproduces both pwlsim branches")
    for vf, ron, roff in ((12.49, 11.29, 6e8), (0.85, 0.0, 1e9), (0.0, 1e-3, 1e9), (0.7, 0.05, 1e8)):
        m = SB.diode_vpwlr(vf, ron, roff)
        p = m["params"]
        r_on = max(ron, SB.R_MIN_DEFAULT)
        check("off branch through origin (vf %g)" % vf, p["Y0"] - p["X0"] / roff, 0.0, atol=1e-18)
        check("off slope (vf %g)" % vf, (p["Y1"] - p["Y0"]) / (p["X1"] - p["X0"]), 1 / roff, rtol=1e-12)
        check("on branch (v - vf)/ron at X2 (vf %g)" % vf, p["Y2"], (p["X2"] - vf) / r_on, rtol=1e-12)

    print("A3 schedule_intervals == pwlsim gate function")
    T = 1 / 87040.1
    for gates in (P.fullbridge(T, dead=150e-9), P.fullbridge(T, dead=150e-9, shift=0.3 * T / 2),
                  P.pwm(T, 0.7, 50e-9, 0.6 * T, "g1", "g2"), {"g1": 1, "g2": 0},
                  {"g1": [(0.1 * T, 0.2 * T), (0.5 * T, 1.3 * T)], "g2": 0}):
        names = sorted(gates)
        ckt = P.Circuit("g")
        ckt.V("V", "p", "0", 1.0)
        for g in names:
            ckt.SW("S" + g, "p", "x" + g, gate=g)
            ckt.R("R" + g, "x" + g, "0", 1.0)
        sim = P.Simulator(ckt, T, gates)
        iv = SB.schedule_intervals(gates, T, names)
        ts = (np.arange(997) + 0.5) / 997 * T
        bad = 0
        for t in ts:
            gv = sim._gates_at(t)
            for j, g in enumerate(names):
                ivg = iv[g]
                if isinstance(ivg, str):
                    v = 1 if ivg == "const1" else 0
                else:
                    v = int(any(((t - a) % T) < w for a, w in ivg))
                bad += int(v != gv[j])
        check("schedule %s mismatches" % list(gates.items())[0][0], bad, 0, atol=0)

    print("A4 deck structure of the all-kinds circuit")
    ckt, T, gates = all_kinds()
    d = SB.export(ckt, T, gates, "pop")
    lines = d.text.splitlines()
    assert lines[-1] == ".END"
    check_true("longest line <= 160", max(map(len, lines)) <= 160)
    txt = d.text
    for key in ("!TT2 N_WIND=2", "M-Lp-Ls 0.00038", "PWLC", "VPWLR", "VCSW", ".POP TRIG_GATE=!DPOPTRIG",
                "TRIG_COND=0_TO_1", ".PRINT ALL", "\nIb "):
        assert key in txt, key
    # inductor values of the K group are the matrix diagonal; negative turns swap the dotted terminal
    lsl = [ln for ln in lines if ln.startswith("Ls ")][0]
    assert lsl.endswith(" %s IC=0" % SB.fnum(800e-6)), lsl
    tl = [ln for ln in lines if ln.startswith("!TT2")][0].split()
    assert tl[5] == str(d.node_num["t0"]) and tl[7] == "N2=2", tl
    for e in ckt.elements:
        if e.kind != "K":
            assert e.name in d.dev, e.name
    assert len(set(a.lower() for a in d.alias.values())) == len(d.alias)
    for ln in lines:
        f = ln.split()
        if f and f[0][0] in "RCLVIS" and not f[0].startswith(("M-",)) and len(f) >= 3 and f[0] != "+":
            for nd in f[1:3]:
                assert nd.isdigit(), ln

    print("A5 consistent start: C_oss loop with Vin satisfies KVL")
    x0, names = SB.consistent_start(ckt, T, gates)
    q2 = x0[names.index("Q2.coss.q")]
    v2 = SB._cq_v_of_q(np.asarray(ckt["Q2.coss"].val, float), q2)
    check("v(Q1.coss) + v(Q2.coss) = Vin", x0[names.index("Q1.coss.v")] + v2, 48.0, rtol=1e-12)

    print("A6 modulator schedules == pwlsim schedule functions")
    T = 1e-5
    t_, g_ = SB.modulator_schedule(SB.PhaseShift(T, 0.3, dead=1e-7))
    assert g_ == P.fullbridge(T, 0.5, 1e-7, 0.3 * T / 2)
    t_, g_ = SB.modulator_schedule(SB.VCO(1e5, dead=1e-7))
    assert g_ == P.fullbridge(T, 0.5, 1e-7, 0.0)
    t_, g_ = SB.modulator_schedule(SB.PWM(T, 0.4, "g5", "g6", 5e-8, 0.25 * T))
    assert g_ == P.pwm(T, 0.4, 5e-8, 0.25 * T, "g5", "g6")

    print("A7 rational fit recovers a second-order transfer function")
    f = np.logspace(1, 5, 60)
    s = 2j * np.pi * f
    w0, z = 2 * np.pi * 3e3, 0.15
    H = 10 * w0 ** 2 / (s * s + 2 * z * w0 * s + w0 ** 2)
    ft = SB.rational_fit(f, H, 0, 2)
    p = sorted(ft["poles"], key=lambda q: q.imag)
    check("pole real part", p[1].real, -z * w0, rtol=1e-8)
    check("pole imag part", p[1].imag, w0 * math.sqrt(1 - z * z), rtol=1e-8)

    print("A8 export options: project=False, POP options, print-variable limit")
    ckt, p = buck(dead=0.0)
    T = p["T"]
    gates = P.pwm(T, p["D"], 0.0, 0.0, "g1", "g2")
    d = SB.export(ckt, T, gates, "pop", x0={"Co.v": 9.5, "L1.i": 4.75}, project=False)
    co = [ln for ln in d.text.splitlines() if ln.startswith("Co ")][0]
    l1 = [ln for ln in d.text.splitlines() if ln.startswith("L1 ")][0]
    check_true("project=False writes the given Co.v", co.endswith("IC=9.5"), co)
    check_true("project=False writes the given L1.i", l1.endswith("IC=4.75"), l1)
    d2 = SB.export(ckt, T, gates, "pop", project=False)
    co2 = [ln for ln in d2.text.splitlines() if ln.startswith("Co ")][0]
    check_true("project=False without x0: element initial value", co2.endswith("IC=%s" % SB.fnum(p["D"] * p["Vin"])),
               co2)
    # pop['convergence'] is written as CONVERGENCE= on the .POP line: SIMPLIS 8.40 accepts 1e-14 ... 1e-6 there, the
    # bridge refuses values outside
    dconv = SB.export(ckt, T, gates, "pop", pop=dict(convergence=1e-12))
    popl = [ln for ln in dconv.text.splitlines() if ln.startswith(".POP")][0]
    check_true("pop convergence 1e-12 written on the .POP line", popl.endswith("CONVERGENCE=1e-12"), popl)
    popd = [ln for ln in d2.text.splitlines() if ln.startswith(".POP")][0]
    check_true("default: no CONVERGENCE (SIMPLIS default 1e-14)", "CONVERGENCE" not in popd, popd)
    for kw, what in ((dict(x0=np.zeros(3), project=False), "vector x0 with project=False"),
                     (dict(project=False, cap_networks=[dict(caps={})]), "cap_networks with project=False"),
                     (dict(pop=dict(convergence=1e-15)), "pop convergence below 1e-14 (SIMPLIS error 1050)"),
                     (dict(pop=dict(convergence=2e-6)), "pop convergence above 1e-6 (SIMPLIS error 1050)"),
                     (dict(pop=dict(itrmax=300)), "POP_ITRMAX > 200")):
        try:
            SB.export(ckt, T, gates, "pop", **kw)
            ok = False
        except SB.ExportError:
            ok = True
        check_true("ExportError: " + what, ok)
    chain = P.Circuit("chain")
    chain.V("V1", "n0", "0", 1.0)
    for k in range(2001):
        chain.R("R%d" % k, "n%d" % k, "n%d" % (k + 1), 1.0)
    chain.C("C1", "n2001", "0", 1e-9)
    d3 = SB.export(chain, 1e-6, {}, "tran", tran=dict(t_stop=1e-6), prints=["R%d.i" % k for k in range(2000)],
                   project=False)
    check_true("2000 print variables accepted", d3.text.count("I(R") >= 2000)
    try:
        SB.export(chain, 1e-6, {}, "tran", tran=dict(t_stop=1e-6), prints=["R%d.i" % k for k in range(2001)],
                  project=False)
        ok = False
    except SB.ExportError:
        ok = True
    check_true("ExportError: 2001 print variables", ok)

    print("A9 sine response of a phase-shifted PWM: the same H as phase 0 (a time shift of a periodic system)")
    # the converter driven through a modulator delayed by phi T is the original one shifted by phi T: its response to
    # u(t) is the original response to u(t + phi T) delayed by phi T, so the fundamental coefficient over whole
    # modulation cycles of the settled response is the same
    ckt, p = buck(dead=0.0)
    hs = {}
    for ph in (0.0, 0.3, 0.85):
        mod = SB.PWM(p["T"], p["D"], hi="g1", lo="g2", dead=0.0, phase=ph * p["T"], ctrl="duty")
        Tm, gm = SB.modulator_schedule(mod)
        sim = P.Simulator(ckt, Tm, gm)
        hs[ph] = complex(SB.pwl_sine_response(sim, mod, "v(o)", 50, 1e-3, res0=sim.steady_state(), n_skip=6,
                                              n_meas=2)["H"])
    for ph in (0.3, 0.85):
        check("|H(phase %g T) / H(phase 0) - 1|" % ph, abs(hs[ph] / hs[0.0] - 1), 0.0, atol=1e-6)


# ------------------------------------------------------------------------------------------------- part B
def part_b():
    print("B1 cross-check, every element kind (pwlsim start and default start)")
    ckt, T, gates = all_kinds()
    sim = P.Simulator(ckt, T, gates)
    res = sim.steady_state()
    for start in ("pwl", "default"):
        cc = SB.cross_check(ckt, T, gates, res=res, out_dir=rd("b1_" + start), start=start, npt=20001)
        check("states max rel (%s start)" % start, cc["state_rel_max"], 0.0, atol=1e-8)
        check("states max rel, kind scale (%s start)" % start, cc["state_rel_kind_max"], 0.0, atol=1e-8)
        check("I_o solver dev (%s)" % start, cc["I_o"]["rel_solver"], 0.0, atol=1e-7)
        check("I_o probe vs pwlsim exact (%s)" % start, cc["I_o"]["rel_probe"], 0.0, atol=1e-6)
        check("waveforms max dev off events (%s)" % start, cc["waveform_dev_max"], 0.0, atol=2e-6)
        worst = finite_max(abs(q.get("power_dev_solver", 0.0)) for q in cc["quantities"] if "power_simplis" in q)
        check("element dissipation solver dev (%s)" % start, worst, 0.0, atol=1e-6)
        for s_ in cc["sources"]:
            check("avg current probe %s (%s)" % (s_["source"], start), s_["rel"], 0.0, atol=1e-6)

    print("B2 tau emulation (charge-control recovery) vs pwlsim; recovery is not negligible here")
    ckt, T, gates = tau_bridge()
    res = P.Simulator(ckt, T, gates).steady_state()
    cc = SB.cross_check(ckt, T, gates, res=res, out_dir=rd("b2"), npt=20001)
    check("tau: states max rel", cc["state_rel_max"], 0.0, atol=1e-7)
    check("tau: I_o probe", cc["I_o"]["rel_probe"], 0.0, atol=1e-6)
    ckt0, _, _ = tau_bridge(tau=None)
    res0 = P.Simulator(ckt0, T, gates).steady_state()
    check("recovery changes I_o by more than 10 %", abs(res.avg("Vo.i") / res0.avg("Vo.i") - 1), 0.18, atol=0.06)

    print("B3 PWM small signal: LF limits vs pwlsim FD; dead = 0: averaged model below f0")
    ckt, p = buck(dead=0.0)
    mod = SB.PWM(p["T"], p["D"], hi="g1", lo="g2", dead=0.0, ctrl="duty")
    Tm, gm = SB.modulator_schedule(mod)
    sim = P.Simulator(ckt, Tm, gm)
    res = sim.steady_state()
    cc = SB.cross_check(ckt, Tm, gm, res=res, out_dir=rd("b3pop"), npt=4001, modulator=mod)
    check("PWM deck reproduces the schedule (states)", cc["state_rel_max"], 0.0, atol=1e-7)
    sm = SB.small_signal(ckt, mod, ["v(o)", "L1.i"], 0.1, 20e3, n=6, inputs=["duty", "Vin"], x0=res.x0,
                         out_dir=rd("b3ac"))
    fd = SB.pwl_fd_gain(sim, mod, "v(o)", 0.01, res0=res)
    fl = SB.pwl_fd_gain(sim, mod, "v(o)", 0.5, res0=res, line="Vin")
    check("dVo/dD: AC(0.1 Hz) vs FD", sm["H"]["duty"]["v(o)"][0].real, fd["d"], rtol=2e-6)
    check("dVo/dVin: AC(0.1 Hz) vs FD", sm["H"]["Vin"]["v(o)"][0].real, fl["d"], rtol=2e-6)
    f = sm["f"]
    s = 2j * np.pi * f
    den = 1 + s * (p["L"] / p["R"] + p["Rt"] * p["C"]) + s * s * p["L"] * p["C"] + p["Rt"] / p["R"]
    m = f < 1e3
    # the state-space averaged model omits the modulator's sampling; it is an approximation, not a reference
    check("duty-to-output vs averaged model below 1 kHz (max rel; model accuracy)",
          float(np.max(np.abs(sm["H"]["duty"]["v(o)"][m] / (p["Vin"] / den[m]) - 1))), 0.0, atol=1e-3)
    check("L1.i through its probe vs direct (line, no edge motion)",
          float(np.max(np.abs(sm["H"]["Vin"]["L1.i"] / sm["H_direct"]["Vin"]["L1.i"] - 1))), 0.0, atol=1e-5)

    print("B4 duty step: SIMPLIS POP + TRAN vs pwlsim transient")
    st = SB.step_compare(ckt, mod, 0.01, "v(o)", n_before=2, n_after=30, res0=res, out_dir=rd("b4"))
    check("step per-period averages", st["dev"], 0.0, atol=1e-5)

    print("B5 VCO modulator gain: LF limit vs pwlsim FD")
    f0, dead = 87040.10161, 150e-9
    ckt = P.Circuit("vco")
    ckt.V("V5", "p", "0", 5.0)
    for j, g in enumerate(("g1", "g2", "g3", "g4")):
        ckt.SW("Q%d" % (j + 1), "p", "x%d" % j, ron=1e-3, roff=1e12, gate=g)
        ckt.R("Rd%d" % j, "x%d" % j, "0", 1e3)
    ckt.R("Rf", "x0", "y", 1e3)
    ckt.C("Cf", "y", "0", 1e-6)
    mod = SB.VCO(f0, dead=dead, f_scale=1e5)
    Tm, gm = SB.modulator_schedule(mod)
    sim = P.Simulator(ckt, Tm, gm)
    res = sim.steady_state()
    fd = SB.pwl_fd_gain(sim, mod, "v(y)", 1e-3 * f0, res0=res)
    sm = SB.small_signal(ckt, mod, ["v(y)"], 0.01, 1.0, n=2, x0=res.x0, out_dir=rd("b5"))
    check("VCO: d v(y)/df AC vs FD", sm["H"]["f"]["v(y)"][0].real, fd["d"], rtol=1e-5)

    print("B7 sine response at f_sw/50: SIMPLIS transient (SIN control) vs exact pwlsim reference")
    ckt, p = buck(dead=0.0)
    mod = SB.PWM(p["T"], p["D"], hi="g1", lo="g2", dead=0.0, ctrl="duty")
    Tm, gm = SB.modulator_schedule(mod)
    sim = P.Simulator(ckt, Tm, gm)
    res = sim.steady_state()
    ref = SB.pwl_sine_response(sim, mod, "v(o)", 50, 1e-3, res0=res, n_skip=6, n_meas=2)
    Hr = complex(ref["H"])
    for meth in ("probe", "trapezoid"):
        o = SB.simplis_sine_response(ckt, mod, "v(o)", 50, 1e-3, res=res, t_settle=3e-3, n_meas=2, method=meth,
                                     out_dir=rd("b7" + meth))
        check("SIMPLIS TRAN vs pwlsim, |H_t/H_ref - 1| (%s)" % meth, abs(complex(o["H"]) / Hr - 1), 0.0, atol=1e-5)
    modp = SB.PWM(p["T"], p["D"], hi="g1", lo="g2", dead=0.0, phase=0.85 * p["T"], ctrl="duty")
    Tp, gp = SB.modulator_schedule(modp)
    simp = P.Simulator(ckt, Tp, gp)
    resp = simp.steady_state()
    refp = SB.pwl_sine_response(simp, modp, "v(o)", 50, 1e-3, res0=resp, n_skip=6, n_meas=2)
    o = SB.simplis_sine_response(ckt, modp, "v(o)", 50, 1e-3, res=resp, t_settle=3e-3, n_meas=2,
                                 out_dir=rd("b7phase"))
    check("SIMPLIS TRAN vs pwlsim, PWM phase 0.85 T, |H_t/H_ref - 1|", abs(complex(o["H"]) / complex(refp["H"]) - 1),
          0.0, atol=1e-5)
    sm = SB.small_signal(ckt, mod, ["v(o)"], ref["f_m"], ref["f_m"] * (1 + 1e-7), n=2, x0=res.x0, sweep="LIN",
                         out_dir=rd("b7fx"))
    print("  (SIMPLIS-FX phase vs exact at f_sw/50, D 0.4, dead 0: %+.4f deg -- README sec. 6.6, not asserted)" %
          float(np.angle(complex(sm["H"]["duty"]["v(o)"][0]) / Hr, 1)))

    print("B6 run(): refuses a non-empty directory, parses solver errors, timeout kills its own solver")
    od = rd("b6")
    os.makedirs(od)
    open(os.path.join(od, "x.txt"), "w").write("keep")
    try:
        SB.run("* t\nR1 1 0 1\n.END\n", od)
        raise AssertionError("non-empty directory accepted")
    except SB.SimplisError:
        pass
    assert open(os.path.join(od, "x.txt")).read() == "keep"
    try:
        SB.run("* bad deck\nR1 1 0 1k\nC1 1 0 0 IC=0\n.TRAN 1u 0\n.OPTIONS PSP_NPT=11\n.END\n", rd("b6err"))
        raise AssertionError("bad deck accepted")
    except SB.SolverError as exc:
        assert exc.run is not None and (exc.run.errors or exc.run.returncode != 0)
    t0 = time.perf_counter()
    deck = ("* long\n.OPTIONS PSP_NPT=11\n.TRAN 100 0\nV1 1 0 SQU V1=0 V2=1 FREQ=10MEG DELAY=0 OFF_UNTIL_DELAY=NO\n"
            "R1 1 2 1\nC1 2 0 1n IC=0\n.END\n")
    r = SB.run(deck, rd("b6to"), timeout=2.0, raise_on_error=False)
    check("timeout flagged", int(r.timed_out), 1, atol=0)
    check("timeout returns promptly", time.perf_counter() - t0, 2.0, atol=10.0)
    # read-only liveness query of the solver PID (1.0.0 used os.kill(pid, 0), which on Windows sends CTRL_C_EVENT,
    # and skipped the assertion on Windows)
    check_true("the timed-out solver process is gone (read-only PID query)", not pid_alive(r.pid), "pid %d" % r.pid)


def pid_alive(pid):
    """read-only liveness query: Windows OpenProcess + GetExitCodeProcess (STILL_ACTIVE = 259); elsewhere
    /proc/<pid> or os.kill(pid, 0) (the null signal only checks)"""
    if os.name == "nt":
        import ctypes
        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(0x1000, False, int(pid))          # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        try:
            code = ctypes.c_ulong()
            if not k32.GetExitCodeProcess(h, ctypes.byref(code)):
                return False
            return code.value == 259
        finally:
            k32.CloseHandle(h)
    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False


def main():
    t0 = time.perf_counter()
    part_a()
    if SB.available():
        part_b()
    else:
        skip("part B (SIMPLIS solver)", TP.skip_reason("simplis") or "simplis.exe not found")
    nf = sum(1 for r in RESULTS if not r[4])
    print("-- test_simplis_bridge: %d checks, %d failed, %.1f s (runs in %s)" % (len(RESULTS), nf,
                                                                          time.perf_counter() - t0, RUN_ROOT))
    if nf == 0 and not os.environ.get("SIMPLIS_TEST_KEEP"):
        # the runs of a passing suite are not needed (~110 MB); set SIMPLIS_TEST_KEEP=1 to keep them
        left = remove_tree(RUN_ROOT)
        print("   (run directory removed%s; SIMPLIS_TEST_KEEP=1 keeps it)" % (
            "" if not left else ", %d entries could not be removed" % left))
    return int(nf != 0)


def remove_tree(path):
    """delete this suite's own run directory; SIMPLIS writes read-only .t0 / .tc files, which shutil.rmtree cannot
    delete on Windows without clearing the read-only flag.  Returns the number of entries left (0 = removed)."""
    import shutil
    import stat

    def onerror(func, p, exc):
        try:
            os.chmod(p, stat.S_IWRITE)
            func(p)
        except OSError:
            pass
    shutil.rmtree(path, onerror=onerror)
    if not os.path.exists(path):
        return 0
    return sum(len(f) + len(d) for _, d, f in os.walk(path)) or 1


if __name__ == "__main__":
    raise SystemExit(main())
