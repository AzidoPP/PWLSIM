# -*- coding: utf-8 -*-
"""tests of simplis_bridge: solver discovery, deck details, POP settings, run directories, finite-difference gains,
hysteresis compensation and step comparison.  Plain script with asserts.

Part A (no solver):
  A1  solver discovery: an explicit exe / $SIMPLIS_EXE that does not exist gives None / SolverNotFound (F6)
  A2  device names carry the keyword letter upper-cased, as SIMPLIS prints them (E7)
  A3  pop['convergence'] -> CONVERGENCE= on the .POP line, range 1e-14 ... 1e-6 (F3)
  A4  export(line=) prepares series line sources; bad line / ac_input refused; Deck.params['x0_given'] (API hygiene)
  A5  state-triggered Simulators refused by export(sim=), cross_check, step_compare, pwl_fd_gain, pwl_sine_response,
      bode_points (M3)
  A6  run-directory claim is atomic: of two threads claiming one new directory exactly one succeeds (F5)
  A7  fd_gain(levels=3): err_d bounds the error of the extrapolated value; levels=2 unchanged (T1)
  A8  PWM / PhaseShift hysteresis compensation (ramp offset h/2); hyst_comp=False = the uncompensated deck (H1)
  A9  .warn / .dbg parsing of a POP failure (F2)
  A10 step_compare alignment helpers: the state just after pwlsim t = t_trig of a PWM(phase) orbit equals the start
      state of the phase-0 orbit; the shifted schedule equals the phase-0 schedule (E1)
  A11 explicit print lists of AC decks include the AC source nodes
Part B (solver; skipped when SB.available() is False):
  B1  step_compare with PWM(phase 0.3 T) agrees with pwlsim, Waves.t_offset = t_trig (E1)
  B2  POP criterion 1e-12 reaches SIMPLIS (.dbg) and gives the same orbit (F3)
  B3  POP failure with td_after_fail: 5019 from .warn in run.errors, 'POP failed' in the SolverError (F2)
  B4  two run() calls racing for one new out_dir: one runs, the other is refused with SimplisError (F5)
  B5  lowercase element names: every state compared, waveforms readable, I_o found ('rl') (E6, E7)
  B6  cross_check(output=<expression>)
  B7  hysteresis compensation: PWM / PhaseShift decks reproduce the pwlsim schedule, compensated vs uncompensated (H1)
  B8  keep_tables=False deletes the parsed tables, the data stay usable
  B9  small_signal(prints='outputs') gives the same transfer functions as prints='all' with a smaller .f2
  B10 cross_check with export_kw xf_sense=False: the XF rows are skipped and listed, no crash
Runs go to a fresh temp directory, removed when every check passes (SIMPLIS_TEST_KEEP=1 keeps it).
run: python -B -m tests.regression.test_simplis_deck"""
from tests.support.numeric import finite_max
import os
import sys
import math
import time
import shutil
import tempfile
import threading
import warnings

for _k in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import numpy as np                   # noqa: E402
import pwlsim as P                   # noqa: E402
from pwlx import simplis_bridge as SB          # noqa: E402
from tests.support.circuits import all_kinds    # noqa: E402
from tests.support.paths import remove_tree      # noqa: E402
from tests.support.util import check, check_true, RESULTS, skip, TP     # noqa: E402

warnings.simplefilter("ignore")
RUN_ROOT = None
TB = 1e-5


def rd(tag):
    return os.path.join(RUN_ROOT, "%s_%d" % (tag, int(time.time() * 1e3) % 10 ** 9))


# ------------------------------------------------------------------------------------------------- circuits
def buck(D=0.4, vin=24.0):
    """buck of test_simplis_bridge (100 kHz, 47 uH, 47 uF, 2 ohm)"""
    ckt = P.Circuit("buck")
    ckt.V("Vin", "p", "0", vin)
    body = dict(vf=0.7, ron=10e-3, roff=1e8)
    ckt.mosfet("Q1", "p", "x", "g1", ron=10e-3, coss=None, body=body, roff=1e8)
    ckt.mosfet("Q2", "x", "0", "g2", ron=10e-3, coss=None, body=body, roff=1e8)
    ckt.L("L1", "x", "l", 47e-6)
    ckt.R("RL", "l", "o", 20e-3)
    ckt.C("Co", "o", "0", 47e-6, v0=D * vin)
    ckt.R("Rload", "o", "0", 2.0)
    return ckt


def lowercase_circuit():
    """every element name lowercase"""
    ckt = P.Circuit("lower")
    ckt.V("vin", "p", "0", 24.0)
    ckt.SW("s1", "p", "x", ron=0.05, roff=1e7, gate="g1")
    ckt.SW("s2", "x", "0", ron=0.05, roff=1e7, gate="g2")
    ckt.D("d2", "0", "x", vf=0.7, ron=0.02, roff=1e8)
    ckt.L("l1", "x", "o", 20e-6)
    ckt.C("co", "o", "0", 10e-6, v0=5.0)
    ckt.R("rl", "o", "0", 3.0)
    return ckt, P.pwm(TB, 0.4, 50e-9, 0.0, "g1", "g2")


def triggered_buck():
    """fixed schedule g1 0.6 T, but peak-current triggers on L1.i switch g1 off / g2
    on at 4.6 A"""
    ckt = buck(0.4)
    gates = {"g1": [(0.0, 0.6 * TB)], "g2": [(0.6 * TB, TB)]}
    sim = P.Simulator(ckt, TB, gates)
    sim.add_trigger("pk", "L1.i", "g1", 0, direction=1, const=-4.6)
    sim.add_trigger("pk2", "L1.i", "g2", 1, direction=1, const=-4.6)
    return ckt, gates, sim


def psfb():
    """non-isolated phase-shifted full bridge, 48 V, 100 kHz"""
    ckt = P.Circuit("psfb_nonisolated")
    ckt.V("Vin", "p", "0", 48.0)
    body = dict(vf=0.8, ron=10e-3, roff=1e8)
    for q, d_, s_, g in (("Q1", "p", "a", "g1"), ("Q2", "a", "0", "g2"), ("Q3", "p", "b", "g3"),
                         ("Q4", "b", "0", "g4")):
        ckt.mosfet(q, d_, s_, g, ron=10e-3, coss=200e-12, body=body, roff=1e8)
    ckt.L("Lr", "a", "r1", 2e-6)
    for d_, a_, k_ in (("D1", "r1", "r"), ("D2", "b", "r"), ("D3", "0", "r1"), ("D4", "0", "b")):
        ckt.D(d_, a_, k_, vf=0.7, ron=10e-3, roff=1e8)
    ckt.C("Cj", "r", "0", 1e-9)
    ckt.L("Lo", "r", "o", 100e-6)
    ckt.C("Co", "o", "0", 20e-6, v0=25.0)
    ckt.R("Ro", "o", "0", 10.0)
    return ckt


def raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc as e:
        return str(e)
    return None


# ------------------------------------------------------------------------------------------------- part A
def part_a():
    print("A1 solver discovery: a named solver that does not exist is never replaced")
    bad = r"C:\nonexistent_dir_fix_simplis\simplis.exe"
    check_true("solver_path(bad explicit path) is None", SB.solver_path(bad) is None, repr(SB.solver_path(bad)))
    check_true("available(bad explicit path) is False", SB.available(bad) is False)
    msg = raises(SB.SolverNotFound, SB.run, "* x\n.END\n", None, exe=bad)
    check_true("run(exe=bad) raises SolverNotFound naming the path", msg is not None and bad in msg, str(msg))
    old = os.environ.get("SIMPLIS_EXE")
    try:
        os.environ["SIMPLIS_EXE"] = bad
        check_true("$SIMPLIS_EXE set to a missing file: solver_path() is None", SB.solver_path() is None)
    finally:
        if old is None:
            os.environ.pop("SIMPLIS_EXE", None)
        else:
            os.environ["SIMPLIS_EXE"] = old
    from pwlx import toolpaths
    default = toolpaths.simplis()
    if default is not None:
        check_true("no argument, no $SIMPLIS_EXE: the installation of pwlx.toolpaths", SB.solver_path() is not None and
                   os.path.normcase(SB.solver_path()) == os.path.normcase(os.path.abspath(default)), str(SB.solver_path()))

    print("A2 device names: keyword letter upper-cased (SIMPLIS output spelling)")
    ckt, g = lowercase_circuit()
    d = SB.export(ckt, TB, g, "pop")
    exp_names = {"vin": "Vin", "s1": "S1", "s2": "S2", "d2": "!Rd2", "l1": "L1", "co": "Co", "rl": "Rl"}
    for el, nm in exp_names.items():
        check_true("device of %s is %s" % (el, nm), d.dev[el] == nm, d.dev[el])
    ckt2, T2, g2 = all_kinds()
    d2 = SB.export(ckt2, T2, g2, "pop")
    check_true("upper-case names unchanged (all-kinds: Vin, Lr, Cr, Vo, Ib)",
               all(d2.dev[k] == k for k in ("Vin", "Lr", "Cr", "Vo", "Ib")), str({k: d2.dev[k] for k in ("Vin", "Lr")}))

    print("A3 POP criterion on the .POP line, range 1e-14 ... 1e-6")
    for c in (1e-14, 1e-12, 1e-6):
        dc = SB.export(ckt2, T2, g2, "pop", pop=dict(convergence=c))
        pl = [ln for ln in dc.text.splitlines() if ln.startswith(".POP")][0]
        check_true("convergence %g written" % c, pl.endswith("CONVERGENCE=" + SB.fnum(c)), pl)
        check_true("Deck.params pop_convergence %g" % c, dc.params["pop_convergence"] == c)
    for c in (9.99e-15, 0.0, 1.01e-6, float("nan")):
        check_true("convergence %r refused" % c, raises(SB.ExportError, SB.export, ckt2, T2, g2, "pop",
                                                        pop=dict(convergence=c)) is not None)

    print("A4 export(line=), input validation, Deck.params['x0_given']")
    dl = SB.export(ckt2, T2, g2, "pop", line="Vin")
    check_true("line='Vin': series source AC_Vin (0 V DC) and a ctrl entry",
               "Vin" in dl.ctrl and dl.ctrl["Vin"]["source"] == "VAC_Vin" and
               any(ln.startswith("VAC_Vin ") and ln.endswith("DC 0") for ln in dl.text.splitlines()),
               str(dl.ctrl.get("Vin")))
    dla = SB.export(ckt2, T2, g2, "ac", ac_input="Vin", ac=dict(f1=1, f2=10, n=2))
    dlb = SB.export(ckt2, T2, g2, "ac", ac_input="Vin", line="Vin", ac=dict(f1=1, f2=10, n=2))
    check_true("line=<the ac_input> changes nothing", dla.text.splitlines()[1:] == dlb.text.splitlines()[1:])
    check_true("line='Rt' (a resistor) refused", raises(SB.ExportError, SB.export, ckt2, T2, g2, "pop",
                                                       line="Rt") is not None)
    check_true("line='nope' refused", raises(SB.ExportError, SB.export, ckt2, T2, g2, "pop", line="nope") is not None)
    check_true("ac_input that is neither a control nor a V source refused",
               raises(SB.ExportError, SB.export, ckt2, T2, g2, "ac", ac_input="Rt",
                      ac=dict(f1=1, f2=10, n=2)) is not None)
    check_true("x0=None, project=True: x0_given False", d2.params["x0_given"] is False)
    res2 = P.Simulator(ckt2, T2, g2).steady_state()
    d3 = SB.export(ckt2, T2, g2, "pop", x0=res2.x0)
    check_true("x0 given: x0_given True", d3.params["x0_given"] is True)

    print("A5 state-triggered Simulators are refused")
    ckb, gates, sim = triggered_buck()
    res = sim.steady_state()
    mod = SB.PWM(TB, 0.4, hi="g1", lo="g2", dead=0.0, ctrl="duty")
    for what, fn in (
            ("export(sim=)", lambda: SB.export(None, sim=sim, analysis="pop")),
            ("cross_check(res=)", lambda: SB.cross_check(ckb, TB, gates, res=res, out_dir=None, npt=401)),
            ("cross_check(sim=)", lambda: SB.cross_check(ckb, TB, gates, sim=sim, npt=401)),
            ("step_compare(res0=)", lambda: SB.step_compare(ckb, mod, 0.01, "v(o)", res0=res)),
            ("pwl_fd_gain", lambda: SB.pwl_fd_gain(sim, mod, "v(o)", 0.01, res0=res)),
            ("pwl_sine_response", lambda: SB.pwl_sine_response(sim, mod, "v(o)", 50, 1e-3, res0=res)),
            ("bode_points", lambda: SB.bode_points([0], lambda pt: dict(ckt=ckb, res=res, modulator=mod, gates={}),
                                                   ["v(o)"], 1.0, 10.0, n=2))):
        msg = raises(SB.ExportError, fn)
        check_true("%s raises ExportError" % what, msg is not None and "trigger" in msg, str(msg)[:90])

    print("A6 run-directory claim: exactly one of two racing claims succeeds")
    root = tempfile.mkdtemp(prefix="test_simplis_fixes_claim_")
    bad = 0
    for k in range(20):
        path = os.path.join(root, "race_%02d" % k)
        out = [None, None]
        bar = threading.Barrier(2)

        def job(j):
            bar.wait()
            try:
                out[j] = SB._claim_dir(path)
            except SB.SimplisError as exc:
                out[j] = exc
        th = [threading.Thread(target=job, args=(j,)) for j in range(2)]
        for t in th:
            t.start()
        for t in th:
            t.join()
        n_ok = sum(isinstance(o, str) for o in out)
        n_ref = sum(isinstance(o, SB.SimplisError) for o in out)
        bad += int(not (n_ok == 1 and n_ref == 1))
    check("racing claims with not exactly one winner (20 races)", bad, 0, atol=0)
    p2 = os.path.join(root, "nonempty")
    os.makedirs(p2)
    open(os.path.join(p2, "keep.txt"), "w").write("keep")
    check_true("a non-empty directory is refused and left as it was",
               raises(SB.SimplisError, SB._claim_dir, p2) is not None and os.listdir(p2) == ["keep.txt"])
    p3 = os.path.join(root, "empty_existing")
    os.makedirs(p3)
    check_true("an existing empty directory is claimed", SB._claim_dir(p3) == os.path.abspath(p3) and
               os.listdir(p3) == [SB.CLAIM_FILE])
    check_true("a claimed directory is refused for a second run", raises(SB.SimplisError, SB._claim_dir, p3) is not None)
    shutil.rmtree(root, ignore_errors=True)

    print("A7 fd_gain(levels=3): error estimate of the extrapolated value")
    x, h = 0.3, 0.2
    ex = math.exp(x)
    g2_ = SB.fd_gain(math.exp, x, h)
    g3_ = SB.fd_gain(math.exp, x, h, levels=3)
    check_true("levels=2: d = (4 D(h/2) - D(h))/3, err_d None", g2_["err_d"] is None and
               g2_["d"] == (4 * g2_["d_h2"] - g2_["d_h"]) / 3)
    check_true("levels=3 keeps R(h, h/2) as d_r1", g3_["d_r1"] == g2_["d"])
    check_true("levels=3: |d - exact| <= err_d / 10", abs(g3_["d"] - ex) <= 0.1 * g3_["err_d"],
               "%.2e vs %.2e" % (abs(g3_["d"] - ex), g3_["err_d"]))
    check_true("levels=3: err_d ~ 15/16 of the error of R(h, h/2)",
               abs(abs(g2_["d"] - ex) / g3_["err_d"] - 16.0 / 15.0) < 0.05,
               "%.4f" % (abs(g2_["d"] - ex) / g3_["err_d"]))
    check_true("err_est (of D(h/2)) is much larger than the error of R(h, h/2) here",
               g2_["err_est"] > 100 * abs(g2_["d"] - ex), "%.2e vs %.2e" % (g2_["err_est"], abs(g2_["d"] - ex)))

    print("A8 PWM / PhaseShift hysteresis compensation")
    ckb0 = buck(0.4)
    for hyst, comp, v1, v2 in ((1e-9, True, "5e-10", "1.0000000005"), (1e-9, False, "0", "1"),
                               (1e-5, True, "5e-06", "1.000005")):
        m = SB.PWM(TB, 0.4, hi="g1", lo="g2", hyst=hyst, hyst_comp=comp)
        dd = SB.export(ckb0, TB, {}, "pop", modulator=m)
        ln = [q for q in dd.text.splitlines() if q.startswith("VRAMP_duty")][0]
        check_true("PWM ramp (hyst %g, comp %s) V1=%s V2=%s" % (hyst, comp, v1, v2),
                   (" V1=%s " % v1) in ln and (" V2=%s " % v2) in ln, ln)
    ckp = psfb()
    for comp, v1 in ((True, "5e-10"), (False, "0")):
        dd = SB.export(ckp, TB, {}, "pop", modulator=SB.PhaseShift(TB, 0.4, dead=100e-9, hyst_comp=comp))
        ln = [q for q in dd.text.splitlines() if q.startswith("VPSRAMP")][0]
        check_true("PhaseShift ramp (comp %s) V1=%s" % (comp, v1), (" V1=%s " % v1) in ln, ln)

    print("A9 .warn and .dbg of a POP failure are parsed")
    tdir = tempfile.mkdtemp(prefix="test_simplis_fixes_parse_")
    warn = os.path.join(tdir, "deck.ckt.warn")
    with open(warn, "w") as fh:
        fh.write("\n****************************************\n<<<<<<<< Error Message ID: 5019 >>>>>>>>\n\n"
                 "Periodic Operating-Pt Analysis:\n\n    Unable to find a periodic operating\n    point after 2 "
                 "attempts.\n\n    Cj7,  Lp,  Cr,  Lr,  Cj8\n")
    dbg = os.path.join(tdir, "deck.ckt.dbg")
    with open(dbg, "w") as fh:
        fh.write("\t*** POP version: 8.400000\n\t*** Required POP convergence: 1.000000e-14\n\t*** POP analysis "
                 "failed.  Max. # of 2 iteration(s) reached.\n\t*** POP convergence when exiting the POP analysis: "
                 "2.242417e-03.\n")
    m_ = SB.read_err(warn)
    check_true(".warn message id 5019", len(m_) == 1 and m_[0]["id"] == 5019 and "Cj7" in m_[0]["text"], str(m_))
    db = SB.read_dbg(dbg)
    check_true(".dbg: pop_ok False, failure line kept", db["pop_ok"] is False and "Max. # of 2" in db["pop_fail"],
               str(db["pop_fail"]))
    check("required convergence parsed", db["pop_required"], 1e-14, rtol=1e-12)
    shutil.rmtree(tdir, ignore_errors=True)

    print("A10 step_compare alignment: state just after pwlsim t = t_trig, shifted schedule")
    D, ph = 0.4, 0.3 * TB
    ck = buck(D)
    resB = P.Simulator(ck, TB, P.pwm(TB, D, 0.0, ph, "g1", "g2")).steady_state()
    resA = P.Simulator(ck, TB, P.pwm(TB, D, 0.0, 0.0, "g1", "g2")).steady_state()
    xs, ks = SB._pwl_state_key_after(resB, resB.t0 + ph)
    sc = np.maximum(np.abs(resA.x0), 1e-3)
    check("state after t_trig of the phase-0.3T orbit = start of the phase-0 orbit", float(np.max(np.abs(xs - resA.x0)
                                                                                              / sc)), 0.0, atol=1e-9)
    # Result.key_start holds the switch states before the gate edges at t = 0; a transient takes the switch part of
    # key0 from the gate vector at t0+ (pwlsim _key_from), so the diode part is what must agree
    nsw = resA.net.nsw
    check_true("diode states after t_trig = diode states at the start of the phase-0 orbit",
               tuple(ks)[nsw:] == tuple(resA.key_start)[nsw:], "%s vs %s" % (ks, resA.key_start))
    check_true("switch states after t_trig = the gates just after the period start (g1 on, g2 off)",
               tuple(ks)[:nsw] == (1, 0), str(ks))
    sh = SB._shift_schedule(P.pwm(TB, D + 0.01, 0.0, ph, "g1", "g2"), -ph)
    iv1 = SB.schedule_intervals(sh, TB, ["g1", "g2"])
    iv0 = SB.schedule_intervals(P.pwm(TB, D + 0.01, 0.0, 0.0, "g1", "g2"), TB, ["g1", "g2"])
    err = finite_max(abs(a[0] - b[0]) + abs(a[1] - b[1]) for g in iv0 for a, b in zip(iv0[g], iv1[g]))
    check("shifted schedule = phase-0 schedule (s)", err, 0.0, atol=1e-18)

    print("A11 explicit print lists of AC decks include the AC source nodes")
    mod = SB.PWM(TB, 0.4, hi="g1", lo="g2", dead=0.0, ctrl="duty")
    da = SB.export(ckb0, TB, {}, "ac", modulator=mod, ac_input="duty", ac=dict(f1=1, f2=10, n=2), prints=["v(o)"])
    src = da.ctrl["duty"]["source"]
    sl = [q.split() for q in da.text.splitlines() if q.split() and q.split()[0] == src][0]
    prl = [q for q in da.text.splitlines() if q.startswith(".PRINT")][0].split()
    check_true("both nodes of the AC source %s printed" % src, ("V(%s)" % sl[1]) in prl and
               (sl[2] == "0" or ("V(%s)" % sl[2]) in prl), " ".join(prl))
    check_true("print list = v(o) + the AC-source nodes", len(prl) == 1 + 1 + (sl[2] != "0") + 1, " ".join(prl))

    print("A12 one POP trigger: PhaseShift beside scheduled or constant gates")
    extra = psfb()
    extra.SW("Qx", "o", "x", ron=0.1, roff=1e8, gate="gx")
    extra.R("Rx", "x", "0", 100.0)
    ps = SB.PhaseShift(TB, 0.4)
    for what, ckt_, gates_ in (("the modulator alone", psfb(), {}), ("a scheduled gate", extra, {"gx": [(0.0, 0.5 * TB)]}),
                               ("a constant gate", extra, {"gx": 1}), ("an unscheduled gate", extra, {})):
        d = SB.export(ckt_, TB, gates_, "pop", modulator=ps)
        first = [q.split()[0] for q in d.text.splitlines() if q.split()]
        refs = [n for n in first if n.startswith("VPOPREF")]
        trigs = [n for n in first if n.startswith("!DPOPTRIG")]
        check_true("%s: one POPREF source and one trigger, the .POP gate" % what,
                   len(refs) == 1 and trigs == [d.trigger], "%s %s %s" % (refs, trigs, d.trigger))
    d = SB.export(extra, TB, {"gx": 1}, "tran", modulator=ps, tran=dict(t_stop=2 * TB))
    check_true("a transient deck has no POP trigger", "POPTRIG" not in d.text and "POPREF" not in d.text)

    print("A13 the pwlsim studies of a line source give a driven source its law back")
    law = P.Sine(1.0, 1.0 / TB, offset=24.0)
    ck = buck()
    ck.set("Vin", law)
    sim = P.Simulator(ck, TB, P.pwm(TB, 0.4, 0.0, 0.0, "g1", "g2"))
    res = sim.steady_state()
    for what, study in (
            ("pwl_fd_gain", lambda: SB.pwl_fd_gain(sim, mod, "v(o)", 0.1, res0=res, line="Vin")),
            ("pwl_sine_response", lambda: SB.pwl_sine_response(sim, mod, "v(o)", 50, 1e-3, res0=res, line="Vin"))):
        raises(P.InputError, study)         # a constant line has none of the generator states of res0
        check_true("%s: Vin keeps its law" % what, ck["Vin"].p.get("law") is law, str(ck["Vin"].p))


# ------------------------------------------------------------------------------------------------- part B
def part_b():
    print("B1 step_compare with PWM(phase 0.3 T): SIMPLIS POP + TRAN vs pwlsim in SIMPLIS's frame")
    D, dD = 0.4, 0.01
    for ph in (0.0, 0.3):
        ck = buck(D)
        mod = SB.PWM(TB, D, hi="g1", lo="g2", dead=0.0, phase=ph * TB, ctrl="duty")
        T0, g0 = SB.modulator_schedule(mod)
        res = P.Simulator(ck, T0, g0).steady_state()
        st = SB.step_compare(ck, mod, dD, "v(o)", n_before=2, n_after=30, res0=res, out_dir=rd("b1_ph%.1f" % ph))
        check("step_compare dev, phase %.1f T" % ph, st["dev"], 0.0, atol=1e-5)
        check("Waves.t_offset = deck.t_trig (phase %.1f T)" % ph, st["run"].waves.t_offset, st["deck"].t_trig,
              atol=1e-20)
        # independent reference in SIMPLIS's frame: the phase-0 orbit and schedule
        resA = P.Simulator(ck, T0, P.pwm(T0, D, 0.0, 0.0, "g1", "g2")).steady_state()
        simB = P.Simulator(ck, T0, P.pwm(T0, D + dD, 0.0, 0.0, "g1", "g2"))
        ref = [resA.avg("v(o)")] * 2
        x, key = resA.x0, resA.key_start
        for k in range(30):
            rk = simB.transient(T0, x0=x, key0=key, nsamp=8)
            ref.append(rk.avg("v(o)"))
            x, key = rk.x1, rk.final_key
        ref = np.array(ref)
        check("step_compare pwlsim side vs own reference, phase %.1f T (of the change)" % ph,
              float(np.max(np.abs(st["avg_pwl"] - ref)) / abs(ref[-1] - ref[0])), 0.0, atol=1e-9)

    print("B2 POP criterion 1e-12 reaches SIMPLIS and gives the same orbit")
    ckt, T, gates = all_kinds()
    d0 = SB.export(ckt, T, gates, "pop")
    d1 = SB.export(ckt, T, gates, "pop", pop=dict(convergence=1e-12))
    r0 = SB.run(d0, rd("b2_default"))
    r1 = SB.run(d1, rd("b2_conv"))
    check("required POP convergence (.dbg), default", r0.dbg["pop_required"], 1e-14, rtol=1e-9)
    check("required POP convergence (.dbg), 1e-12", r1.dbg["pop_required"], 1e-12, rtol=1e-9)
    res_ak = P.Simulator(ckt, T, gates).steady_state()
    worst = finite_max(abs(r1.state(s) - r0.state(s)) / float(np.max(np.abs(res_ak.wave(s)[1])))
                for s in res_ak.sim.state_names)
    check("periodic state, criterion 1e-12 vs default (rel. to each state's swing)", worst, 0.0, atol=1e-9)
    print("   POP passes: default %s, 1e-12 %s" % (r0.dbg["pop_iterations"], r1.dbg["pop_iterations"]))

    print("B3 POP failure with td_after_fail: the .warn message is reported")
    d2 = SB.export(ckt, T, gates, "pop", x0=None, pop=dict(itrmax=2, td_after_fail=1e-4))
    rr = SB.run(d2, rd("b3_noraise"), raise_on_error=False)
    check_true("ok False", rr.ok is False)
    check_true("run.errors holds 5019 (source warn)", any(m["id"] == 5019 and m.get("source") == "warn"
                                                          for m in rr.errors), str(rr.errors)[:200])
    check_true("run.warnings holds the .warn messages", any(m["id"] == 5019 for m in rr.warnings))
    try:
        SB.run(d2, rd("b3_raise"))
        msg = None
    except SB.SolverError as exc:
        msg = str(exc)
    check_true("SolverError names the POP failure and 5019", msg is not None and "POP failed" in msg and
               "5019" in msg, (msg or "no exception")[-160:])

    print("B4 two run() calls racing for one new out_dir")
    deck = "* rc\n.OPTIONS PSP_NPT=11\n.TRAN 1e-6 0\nV1 1 0 DC 1\nR1 1 2 1000\nC1 2 0 1e-9 IC=0\n.END\n"
    od = rd("b4_race")
    out = [None, None]
    bar = threading.Barrier(2)

    def job(j):
        bar.wait()
        try:
            out[j] = SB.run(deck, od)
        except Exception as exc:  # noqa: BLE001
            out[j] = exc
    th = [threading.Thread(target=job, args=(j,)) for j in range(2)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    n_ok = sum(1 for o in out if isinstance(o, SB.SimplisRun) and o.ok)
    n_ref = sum(1 for o in out if isinstance(o, SB.SimplisError) and not isinstance(o, SB.SolverError))
    check_true("exactly one run ok, the other refused (SimplisError)", n_ok == 1 and n_ref == 1,
               str([type(o).__name__ for o in out]))

    print("B5 lowercase element names")
    ckl, gl = lowercase_circuit()
    resl = P.Simulator(ckl, TB, gl).steady_state()
    cc = SB.cross_check(ckl, TB, gl, res=resl, out_dir=rd("b5_lower"), npt=4001)
    check("states compared (all)", len(cc["states"]), len(resl.sim.state_names), atol=0)
    check("states max rel", cc["state_rel_max"], 0.0, atol=1e-9)
    check_true("waveform vin.i readable", len(cc["_run"].waves("vin.i")) > 0)
    check_true("I_o found for 'rl' (case-insensitive default)", cc["I_o"].get("name") == "rl", str(cc["I_o"])[:80])
    check("I_o probe vs pwlsim ('rl')", cc["I_o"]["rel_probe"], 0.0, atol=1e-6)

    print("B6 cross_check(output=<expression>)")
    ck = buck(0.4)
    g = P.pwm(TB, 0.4, 20e-9, 0.0, "g1", "g2")
    resb = P.Simulator(ck, TB, g).steady_state()
    cc = SB.cross_check(ck, TB, g, res=resb, out_dir=rd("b6_output"), npt=4001, output="L1.i")
    check_true("I_o of output='L1.i'", cc["I_o"].get("expr") == "L1.i", str(cc["I_o"])[:80])
    check("I_o probe vs pwlsim (L1.i)", cc["I_o"]["rel_probe"], 0.0, atol=1e-6)
    cc2 = SB.cross_check(ck, TB, g, res=resb, out_dir=rd("b6_default"), npt=4001)
    check_true("default: 'RL' of the buck (exact name first)", cc2["I_o"].get("name") == "RL", str(cc2["I_o"])[:60])

    print("B7 hysteresis compensation: modulator decks vs the pwlsim schedule (before / after)")
    D = 0.4
    ck = buck(D)
    resp = P.Simulator(ck, TB, P.pwm(TB, D, 0.0, 0.0, "g1", "g2")).steady_state()
    rows = {}
    for comp in (True, False):
        mod = SB.PWM(TB, D, hi="g1", lo="g2", dead=0.0, ctrl="duty", hyst_comp=comp)
        cc = SB.cross_check(ck, TB, P.pwm(TB, D, 0.0, 0.0, "g1", "g2"), res=resp, modulator=mod, npt=4001,
                            out_dir=rd("b7_pwm_%s" % comp))
        rows[comp] = cc["state_rel_max"]
    print("   PWM states: compensated %.2e, hyst_comp=False %.2e" % (rows[True], rows[False]))
    check("PWM deck (compensated) vs pwlsim", rows[True], 0.0, atol=1e-12)
    check("PWM deck hyst_comp=False: the uncompensated offset dVo/dD 5e-10 / Vo", rows[False], 1.25e-9, rtol=0.2)
    ckp = psfb()
    modp = SB.PhaseShift(TB, 0.4, dead=100e-9)
    T0, g0 = SB.modulator_schedule(modp)
    resq = P.Simulator(ckp, T0, g0).steady_state()
    rowp = {}
    for comp in (True, False):
        modp = SB.PhaseShift(TB, 0.4, dead=100e-9, hyst_comp=comp)
        cc = SB.cross_check(ckp, T0, g0, res=resq, modulator=modp, npt=20001, out_dir=rd("b7_ps_%s" % comp))
        rowp[comp] = cc["state_rel_max"]
    print("   PhaseShift states: compensated %.2e, hyst_comp=False %.2e" % (rowp[True], rowp[False]))
    check_true("PhaseShift: compensated deck closer to pwlsim than the uncompensated deck", rowp[True] < rowp[False],
               "%.2e vs %.2e" % (rowp[True], rowp[False]))
    check("PhaseShift deck (compensated) vs pwlsim", rowp[True], 0.0, atol=1e-9)

    print("B8 keep_tables=False")
    dk = SB.export(ck, TB, g, "pop", npt=401)
    rk = SB.run(dk, rd("b8_drop"), keep_tables=False)
    check_true(".t2 deleted after parsing", not os.path.isfile(os.path.join(rk.dir, "deck.ckt.t2")) and
               rk.tables_kept is False)
    check_true("waves still usable", abs(rk.waves.avg("v(o)") - resb.avg("v(o)")) < 1e-3 * abs(resb.avg("v(o)")))
    old = SB.RUN_DEFAULTS["keep_tables"]
    try:
        SB.RUN_DEFAULTS["keep_tables"] = False
        rk2 = SB.run(dk, rd("b8_default_off"))
        check_true("RUN_DEFAULTS['keep_tables'] = False applies", rk2.tables_kept is False)
    finally:
        SB.RUN_DEFAULTS["keep_tables"] = old
    rk3 = SB.run(dk, rd("b8_keep"))
    check_true("default keeps the tables", os.path.isfile(os.path.join(rk3.dir, "deck.ckt.t2")) and rk3.tables_kept)

    print("B9 small_signal(prints='outputs') vs prints='all'")
    mod = SB.PWM(TB, 0.4, hi="g1", lo="g2", dead=0.0, ctrl="duty")
    T0, g0 = SB.modulator_schedule(mod)
    res9 = P.Simulator(ck, T0, g0).steady_state()
    sa = SB.small_signal(ck, mod, ["v(o)", "L1.i"], 1.0, 1e4, n=3, inputs=["duty", "Vin"], x0=res9.x0,
                         out_dir=rd("b9_all"))
    so = SB.small_signal(ck, mod, ["v(o)", "L1.i"], 1.0, 1e4, n=3, inputs=["duty", "Vin"], x0=res9.x0,
                         out_dir=rd("b9_out"), prints="outputs")
    dev = finite_max(float(np.max(np.abs(so["H"][i][e] / sa["H"][i][e] - 1))) for i in ("duty", "Vin")
              for e in ("v(o)", "L1.i"))
    check("transfer functions, outputs-only print vs all", dev, 0.0, atol=1e-6)
    fa = os.path.getsize(os.path.join(sa["runs"]["duty"].dir, "deck.ckt.f2"))
    fo = os.path.getsize(os.path.join(so["runs"]["duty"].dir, "deck.ckt.f2"))
    check_true("outputs-only .f2 smaller", fo < fa, "%d vs %d bytes" % (fo, fa))

    print("B10 cross_check with xf_sense=False")
    cc = SB.cross_check(ckt, T, gates, res=P.Simulator(ckt, T, gates).steady_state(), out_dir=rd("b10_nosense"),
                        npt=4001, export_kw=dict(xf_sense=False))
    check_true("XF rows skipped and listed", any(q["element"] == "T2" for q in cc["quantities_skipped"]),
               str(cc["quantities_skipped"])[:100])
    check("states still compared", cc["state_rel_max"], 0.0, atol=1e-8)


def main():
    global RUN_ROOT
    t0 = time.perf_counter()
    part_a()
    if SB.available():
        RUN_ROOT = tempfile.mkdtemp(prefix="test_simplis_fixes_")
        part_b()
    else:
        skip("part B (SIMPLIS solver)", TP.skip_reason("simplis") or "simplis.exe not found")
    nf = sum(1 for r in RESULTS if not r[4])
    print("-- test_simplis_fixes: %d checks, %d failed, %.1f s (runs in %s)" % (len(RESULTS), nf,
                                                                         time.perf_counter() - t0, RUN_ROOT))
    if RUN_ROOT and nf == 0 and not os.environ.get("SIMPLIS_TEST_KEEP"):
        left = remove_tree(RUN_ROOT)
        print("   (run directory removed%s; SIMPLIS_TEST_KEEP=1 keeps it)" % (
            "" if not left else ", %d entries could not be removed" % left))
    return int(nf != 0)


if __name__ == "__main__":
    raise SystemExit(main())
