"""PLECS bridge of the cross-validation module: model text, branch laws, reachability handling.

Model-text checks need no PLECS. The live check runs only when the XML-RPC port answers; otherwise
it reports a skip (PLECS not reachable) instead of failing. Regenerate the stored model texts with
`python test_xval_plecs.py --store` after an intended writer change, and review the diff.
"""
import math
from pathlib import Path
import sys
import tempfile

import numpy as np

from .checks import Skip, close, run
import pwlx.netlist as N
from tests.xval.plecs_model import build_model
from tests.xval.metrics import read_names

HERE = Path(__file__).resolve().parent
CORPUS = HERE / "corpus"
STORED = HERE / "plecs_models"
DECKS = ("rc_charge", "stepped_buck", "matrix_windings", "sensed_current", "ideal_transformer", "vcvs",
         "fullbridge_rectifier", "pwl_voltage")


def _deck(name):
    return N.elaborate(N.load(CORPUS / f"{name}.cir"))


def _model(name):
    d = _deck(name)
    span = d.period if d.analysis.kind == "steady" else d.analysis.values[0]
    from tests.netlist.corpus_reference import reference_cases
    probe = reference_cases()[name].probe
    return build_model(d, "xv_" + name, read_names(d, probe), duration=span)


def stored_model_texts():
    worst = 0
    for name in DECKS:
        text, labels = _model(name)
        expected = (STORED / f"{name}.plecs").read_text(encoding="utf-8")
        assert text == expected, f"{name}: PLECS model text differs from the stored expectation"
        assert all(f'Index         "{j+1}"' in text for j in range(len(labels)))
        worst += 1
    return f"{worst} stored models identical"


def leakage_branch_law():
    """A finite OFF resistance becomes Roff || (ideal diode with Ron', Vf'); the total branch law must
    equal the engine's max((v - vf)/ron, v/roff)."""
    d = _deck("fullbridge_rectifier")
    text, _ = build_model(d, "xv_law", ("rload.v",), duration=d.period)
    diode = next(e for e in d.elements if e.kind == "d")
    p = dict(diode.params)
    ron, roff, vf = p["ron"], p["roff"], p["vf"]
    ratio = 1 - ron / roff
    assert repr(float(ron / ratio)) in text and repr(float(vf / ratio)) in text and repr(float(roff)) in text
    v = np.linspace(-3, 3, 601)
    plecs = v / roff + np.where(v > vf / ratio, (v - vf / ratio) / (ron / ratio), 0.)
    return close(plecs, np.maximum((v - vf) / ron, v / roff), tol=1e-13)


def charge_laws():
    """the charge-state diode (corpus charge_diode) is a gated switch with a charge Integrator and its charge is a
    readout; a PWL capacitor whose law (end slopes continued) is odd is a Saturable Capacitor, any other (the corpus
    charge_capacitor, a table on v >= 0 only that bends) a Variable Capacitor fed its
    differential capacitance"""
    d = _deck("charge_diode")
    text, labels = build_model(d, "xv_charge_diode", ("v(out)", "D1.q"), duration=d.analysis.values[0])
    assert "Type          Integrator" in text and "Type          Mosfet" in text and labels == ("v(out)", "D1.q")
    for table, kind in (("(-1 -1u) (0 0) (1 1u) (2 3u)", "VarCapacitor"), ("(0 0) (1 1u) (2 3u)", "VarCapacitor"),
                        ("(0 0) (1 1u) (2 2u)", "SatCapacitor"), ("(-2 -3u) (-1 -1u) (0 0) (1 1u) (2 3u)",
                                                                   "SatCapacitor")):
        flat = table.replace(")", "").replace("(", "")
        deck = N.elaborate(N.parse(f'I1 0 out 1m\n.element CQ "cq" out 0 ({flat})\n.tran 1m'))
        text, _ = build_model(deck, "xv_cq", ("v(out)",), duration=1e-3)
        assert f"Type          {kind}" in text, (table, kind)
    return "charge-state diode as switch + charge integrator; odd q(v) Saturable Capacitor, other q(v) Variable Capacitor"


def _placed(deck, plan):
    """the deck with every capacitor where source_loops writes it (law offsets do not change the graph)"""
    from dataclasses import replace
    out = []
    for d in deck.elements:
        if d.name in plan["removed"]:
            continue
        if d.name in plan["moves"]:
            d = replace(d, nodes=plan["moves"][d.name][:2])
        out.append(d)
    return replace(deck, elements=tuple(out))


def capacitor_loops_through_sources():
    """source_loops: a half bridge with a capacitor across each switch (a loop C_high, C_low, V_bus), a stack of three
    capacitors across a source, a capacitor straight across a source, a full bridge (two such legs) and a loop
    through a 0 V sensor: every capacitor loop through a DC source is removed by moving capacitor terminals to the
    source group's reference node with the source voltages as law offsets; the placed network has no loop left (the
    same function finds none); a capacitor-only loop and a deck without such a loop are left as they are; a loop
    through a time-varying source is refused by name"""
    from tests.xval.plecs_model import UnsupportedModel, source_loops
    cases = {
        "half bridge": ("Vp p 0 24\nCh p a 1n IC=24\nCl a 0 1n\nR1 a 0 1k\n.tran 1u",
                        {"Ch": ("0", "a", 24.)}, set(), {"vp": [("Ch", -1.)]}),
        "stack": ("V1 p 0 10\nC1 p m1 1n\nC2 m1 m2 1n\nC3 m2 0 1n\nR1 m1 0 1k\nR2 m2 0 1k\n.tran 1u",
                  {"C1": ("0", "m1", 10.)}, set(), {"v1": [("C1", -1.)]}),
        "across": ("V1 p 0 5\nC1 p 0 1n\nC2 0 p 1n\nR1 p 0 1k\n.tran 1u", {}, {"C1", "C2"}, {}),
        "full bridge": ("V1 p 0 24\nC1 p a 1n\nC2 a 0 1n\nC3 p b 1n\nC4 b 0 1n\nR1 a b 1k\n.tran 1u",
                        {"C1": ("0", "a", 24.), "C3": ("0", "b", 24.)}, set(), {"v1": [("C1", -1.), ("C3", -1.)]}),
        "sensor": ("V1 p 0 3\nVs p q 0\nC1 q a 1n\nC2 a 0 1n\nR1 a 0 1k\n.tran 1u",
                   {"C1": ("0", "a", 3.)}, set(), {"v1": [("C1", -1.)], "vs": [("C1", 1.)]}),
        "capacitors only": ("V1 p 0 3\nR1 p a 1k\nC1 a 0 1n\nC2 a b 1n\nC3 b 0 1n\n.tran 1u", {}, set(), {}),
    }
    for name, (text, moves, removed, corrections) in cases.items():
        deck = N.elaborate(N.parse(text))
        plan = source_loops(deck)
        low = lambda s: s.lower()
        got = ({low(k): v for k, v in plan["moves"].items()}, {low(k) for k in plan["removed"]},
               {low(k): [(low(c), s) for c, s in v] for k, v in plan["corrections"].items()})
        want = ({low(k): v for k, v in moves.items()}, {low(k) for k in removed},
                {low(k): [(low(c), s) for c, s in v] for k, v in corrections.items()})
        assert got == want, (name, plan)
        again = source_loops(_placed(deck, plan))
        assert not again["moves"] and not again["removed"], (name, again)
    try:
        source_loops(N.elaborate(N.parse("V1 p 0 SIN(0 1 1k)\nC1 p a 1n\nC2 a 0 1n\nR1 a 0 1k\n.tran 1m")))
    except UnsupportedModel as exc:
        assert "v1" in str(exc).lower(), exc
    else:
        raise AssertionError("a capacitor loop through a sine source is not refused")
    return f"{len(cases)} networks placed without a capacitor loop through a source"


def unreachable_is_a_row_status():
    from tests.xval.plecs import Session
    from tests.xval.cases import Case
    from tests.xval.compare import compare
    from tests.xval.plecs import PlecsUnreachable
    assert not Session("").reachable()[0]
    try:
        Session("http://127.0.0.1:9/RPC2").reachable()
    except PlecsUnreachable as exc:
        note = str(exc)
        assert note.startswith("PLECS not reachable"), note
    else:
        raise AssertionError("configured server failure was ignored")
    d = _deck("rc_charge")
    case = Case("corpus", "rc_charge", d, "c1.v")
    with tempfile.TemporaryDirectory() as folder:
        summary, rows = compare(case, {"plecs": note}, Path(folder))
    assert summary["engine"] == "ok" and summary["plecs"] == note and not rows
    return note[:40]


def machine_wide_lock():
    """the PLECS session lock is one operating-system file lock per server URL in one folder of the machine: the same
    for every source tree and spelling of the URL; a holder in another process (started from another folder) makes a
    second user wait until it releases and is named to it; a holder killed while holding releases it; two processes
    taking it 200 times each in quick turns never overlap (a counter read and rewritten under the lock ends at 400)
    and raise nothing"""
    import os
    import signal
    import subprocess
    import time
    from tests.xval import toollock
    from tests.support.paths import REPO
    url = "http://127.0.0.1:1080/RPC2"
    assert toollock.lock_path("plecs", url) == toollock.lock_path("plecs", "HTTP://127.0.0.1:1080/RPC2/")
    assert toollock.lock_path("plecs", url) != toollock.lock_path("plecs", "http://127.0.0.1:1081/RPC2")
    with tempfile.TemporaryDirectory() as folder:
        env = dict(os.environ, PWLSIM_LOCK_DIR=folder, PYTHONPATH=os.pathsep.join([str(REPO / "src"), str(REPO)]))
        old = os.environ.get("PWLSIM_LOCK_DIR")
        os.environ["PWLSIM_LOCK_DIR"] = folder

        def child(code):
            return subprocess.Popen([sys.executable, "-B", "-c", "import os, time\nfrom pathlib import Path\n"
                                     "from tests.xval.toollock import tool_lock\n" + code],
                                    cwd=folder, env=env, stdout=subprocess.PIPE, text=True)
        try:
            hold = f"with tool_lock('plecs', {url!r}):\n    print(os.getpid(), flush=True)\n    time.sleep(%g)\n"
            holder = child(hold % 3.)
            pid = int(holder.stdout.readline())      # the interpreter's own pid (a venv launcher has another)
            t0 = time.monotonic()
            with tempfile.TemporaryFile("w+") as msg:
                with toollock.tool_lock("plecs", url, out=msg):
                    waited = time.monotonic() - t0
                msg.seek(0)
                told = msg.read()
            holder.wait(30)
            assert waited > 1.0 and f"held by pid {pid}" in told and folder in told, (waited, told)
            killed = child(hold % 60.)
            os.kill(int(killed.stdout.readline()), signal.SIGTERM)
            killed.wait(30)
            t0 = time.monotonic()
            with toollock.tool_lock("plecs", url, wait=5.):
                assert time.monotonic() - t0 < 2.
            counter = Path(folder) / "counter"
            counter.write_text("0")
            turns = (f"for k in range(200):\n    with tool_lock('plecs', {url!r}, poll=0.001):\n"
                     f"        n = int(Path({str(counter)!r}).read_text())\n        time.sleep(0.0005)\n"
                     f"        Path({str(counter)!r}).write_text(str(n + 1))\nprint('done', flush=True)\n")
            pair = [child(turns), child(turns)]
            assert [p.communicate(timeout=120)[0].strip() for p in pair] == ["done", "done"]
            assert [p.returncode for p in pair] == [0, 0] and counter.read_text() == "400", counter.read_text()
        finally:
            if old is None:
                os.environ.pop("PWLSIM_LOCK_DIR", None)
            else:
                os.environ["PWLSIM_LOCK_DIR"] = old
    return f"waited {waited:.1f} s for a holder in another process; a killed holder released it; 400 turns exclusive"


def live_rc_against_closed_form():
    from tests.xval.plecs import Session, observe
    from tests.xval.cases import Case
    session = Session()
    ok, note = session.reachable()
    if not ok:
        raise Skip(note)
    d = N.elaborate(N.parse("V1 in 0 2\nR1 in out 1k\nC1 out 0 1u\n.tran 3m"))
    case = Case("corpus", "live_rc", d, "C1.v")
    with tempfile.TemporaryDirectory() as folder:
        obs, changes, history, stable, notes, tail = observe(case, session, Path(folder), ["C1.v"])
    exact = 2 * (1 - math.exp(-3))
    mean = 2 * (1 - (1 - math.exp(-3)) / 3)
    close(obs.values["C1.v", "end"], exact, scale=2., tol=1e-10)
    return close(obs.values["C1.v", "avg"], mean, scale=2., tol=1e-8)


def live_capacitor_loop_through_source():
    """Two PWL charge capacitors in series across a 30 V source (C1 from the rail p to a, C2 from a to ground, the
    table (0, 0) (2 V, 1 uC) (12 V, 3 uC) (40 V, 9 uC), not odd), 2 mA injected into a: PLECS refuses the loop as
    written; source_loops moves C1 to ground with the law q1(30 - v).  Closed form: the charge into a is
    Q(v_a) = q2(v_a) - q1(30 - v_a) = Q(3) + I t (Q piecewise linear with breakpoints where either capacitor
    crosses one: v_a = 2, 12, 18, 28), C1's current dq1/dt = -C1(30 - v_a) dv_a/dt and the source current
    (p -> ground through the source) -C1's current.  v(a), C1's charge and current and the source current over
    3.5 ms through three breakpoints."""
    from tests.xval.plecs import Session
    from tests.xval.plecs_model import SETTINGS
    session = Session()
    ok, note = session.reachable()
    if not ok:
        raise Skip(note)
    table = "(0 0 2 1u 12 3u 40 9u)"
    stop, current, rail = 3.5e-3, 2e-3, 30.
    deck = N.elaborate(N.parse(f'V1 p 0 {rail!r}\n.element CQ "C1" p a {table} IC=27\n'
                               f'.element CQ "C2" a 0 {table} IC=3\nI1 0 a {current!r}\n.tran {stop!r}'))
    labels_in = ("v(a)", "C1.q", "C1.i", "V1.i")
    text, labels = build_model(deck, "xv_cap_loop", labels_in, duration=stop,
                               settings=dict(SETTINGS, reltol=1e-11, abstol=1e-12))
    grid = np.linspace(0., stop, 3501)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "xv_cap_loop.plecs"
        path.write_text(text, encoding="utf-8")
        ((t, y),) = session.run(path, list(labels), [{"TimeSpan": stop, "RelTol": 1e-11, "AbsTol": 1e-12,
                                                       "MaxStep": 1e-6, "OutputTimes": grid.tolist(),
                                                       "OutputTimesOption": "range"}])
    vq, qq = np.array([0., 2., 12., 40.]), np.array([0., 1e-6, 3e-6, 9e-6])
    q = lambda v: np.interp(v, vq, qq)
    cdiff = lambda v: (np.diff(qq) / np.diff(vq))[np.clip(np.searchsorted(vq, v, side="right") - 1, 0, 2)]
    knots = np.array([2., 12., 18., 28.])
    big_q = lambda v: q(v) - q(rail - v)
    v_a = np.interp(big_q(3.) + current * t, big_q(knots), knots)
    slope = current / (cdiff(v_a) + cdiff(rail - v_a))
    i_c1 = -cdiff(rail - v_a) * slope
    # currents (piecewise constant): away from a breakpoint, where the step changes, and after t = 0 (the first output
    # row of a PLECS ammeter is written before the first step)
    away = (np.min(np.abs(v_a[:, None] - knots[None, :]), axis=1) > 1e-3) & (t > 0.)
    err = close(y["v(a)"], v_a, scale=rail, tol=1e-9)
    close(q(y["C1.q"]), q(rail - v_a), scale=9e-6, tol=1e-9)        # the readout is v(p, a), its charge by the law
    close(y["C1.i"][away], i_c1[away], scale=current, tol=1e-8)
    close(y["V1.i"][away], -i_c1[away], scale=current, tol=1e-8)
    return err


def live_half_bridge_against_engine():
    """A half bridge with a PWL charge capacitor (not odd) across each switch and a body diode across the low one,
    an LC output: the two capacitors close a loop with the supply, which PLECS refuses as written; source_loops moves
    the high one to ground.  The capacitors carry the switch-node swings (dead times, a switch closing on the other
    capacitor), so their currents are a large part of the supply current.  PLECS and the engine on 5000 instants of
    five periods:
    the switch-node voltage, the inductor current, both capacitor currents and the supply current (the readout
    source_loops corrects), at instants farther than 1 ns from every engine event (a current steps there), relative
    to each signal's scale."""
    from tests.xval.plecs import Session
    from tests.xval.plecs_model import SETTINGS
    from pwlx import simplis_bridge as B
    from pwlx.netlist.analysis import simulate
    session = Session()
    ok, note = session.reachable()
    if not ok:
        raise Skip(note)
    stop = 50e-6
    deck = N.elaborate(N.parse(
        "Vp p 0 24\n.model sw SW(ron=15m roff=1meg)\nSh p a gh sw\nSl a 0 gl sw\n"
        '.element CQ "Ch" p a (0 0 2 20n 12 60n 40 180n) IC=24\n.element CQ "Cl" a 0 (0 0 2 20n 12 60n 40 180n)\n'
        ".model body D(vf=0.7 ron=20m roff=10meg)\nDbl 0 a body\nL1 a o 33u IC=1\nCo o 0 10u IC=9\nRo o 0 5\n"
        f".period 10u\n.pwl_gates gh (0.2u 4.4u)\n.pwl_gates gl (4.8u 9.8u)\n.tran {stop!r}"))
    labels_in = ("v(a)", "L1.i", "Ch.i", "Cl.i", "Vp.i")
    text, labels = build_model(deck, "xv_half_bridge", labels_in, duration=stop,
                               settings=dict(SETTINGS, reltol=1e-12, abstol=1e-13))
    grid = (np.arange(5000) + .5) / 5000 * stop
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "xv_half_bridge.plecs"
        path.write_text(text, encoding="utf-8")
        ((t, y),) = session.run(path, list(labels), [{"TimeSpan": stop, "RelTol": 1e-12, "AbsTol": 1e-13,
                                                       "MaxStep": 1e-8, "OutputTimes": grid.tolist(),
                                                       "OutputTimesOption": "range"}])
    r = simulate(deck)
    edges = np.array([piece.ta for part in getattr(r, "parts", (r,)) for piece in part.pieces])
    away = np.min(np.abs(t[:, None] - edges[None, :]), axis=1) > 1e-9
    names = {name.lower(): name for name in r.observations.output_names}
    worst = {}
    for label in labels_in:
        engine = B.pwl_eval(r, names[label.lower()], t)
        worst[label] = close(y[label][away], engine[away], scale=float(np.max(np.abs(engine))), tol=1e-8)
    share = np.max(np.abs(y["Ch.i"][away])) / np.max(np.abs(y["Vp.i"][away]))
    assert np.count_nonzero(away) > 4500 and share > .1, (np.count_nonzero(away), share)
    return max(worst.values())


def live_capacitor_across_time_varying_sources():
    """A capacitor straight across a PWL triangle in series with a PULSE of finite edges (and a resistor across them):
    source_loops removes it and its current is C dV/dt, the piecewise-constant slope of the two tables
    (_Schematic.source_derivative); PLECS against the closed form C dV/dt and against the engine for v(p), the
    capacitor current and both source currents over two pulse periods, at instants farther than 1 ns from a corner
    (the currents step there).  A source with a zero-time edge across the capacitor (an impulse current) and a loop
    through a controlled source are refused by name."""
    from tests.xval.plecs import Session
    from tests.xval.plecs_model import SETTINGS, UnsupportedModel
    from pwlx import simplis_bridge as B
    from pwlx.netlist.analysis import simulate
    for text, culprit in (("V1 p 0 PULSE(0 1 0.5m 0 0 0.2m 1m)\nC1 p 0 1u\nR1 p 0 1k\n.tran 3m", "v1"),
                          ("V1 x 0 1\nR1 x 0 1k\nE1 p 0 x 0 2\nC1 p 0 1u\n.tran 1m", "e1")):
        try:
            build_model(N.elaborate(N.parse(text)), "xv_refused", ("v(p)", "C1.i"), duration=1e-3)
        except UnsupportedModel as exc:
            assert culprit in str(exc).lower(), exc
        else:
            raise AssertionError(f"not refused: {text!r}")
    session = Session()
    ok, note = session.reachable()
    if not ok:
        raise Skip(note)
    stop, cap = 4e-3, 1e-6
    deck = N.elaborate(N.parse(f"V1 p m PWL(0 0 1m 1 2m -1 3m 0)\nV2 m 0 PULSE(0 2 0.5m 0.2m 0.3m 0.5m 2m)\n"
                               f"C1 p 0 {cap!r}\nR1 p 0 1k\n.tran {stop!r}"))
    labels_in = ("v(p)", "C1.i", "V1.i", "V2.i")
    text, labels = build_model(deck, "xv_cap_varying", labels_in, duration=stop,
                               settings=dict(SETTINGS, reltol=1e-11, abstol=1e-12))
    grid = (np.arange(4000) + .5) / 4000 * stop
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "xv_cap_varying.plecs"
        path.write_text(text, encoding="utf-8")
        ((t, y),) = session.run(path, list(labels), [{"TimeSpan": stop, "RelTol": 1e-11, "AbsTol": 1e-12,
                                                       "MaxStep": 1e-6, "OutputTimes": grid.tolist(),
                                                       "OutputTimesOption": "range"}])
    corners = np.array([0., .5, .7, 1., 1.2, 1.5, 2., 2.5, 2.7, 3., 3.2, 3.5]) * 1e-3
    away = np.min(np.abs(t[:, None] - corners[None, :]), axis=1) > 1e-9
    tri = np.interp(t, [0., 1e-3, 2e-3, 3e-3, stop], [0., 1., -1., 0., 0.])
    dtri = np.select([t < 1e-3, t < 2e-3, t < 3e-3], [1e3, -2e3, 1e3], 0.)
    phase = np.mod(t - .5e-3, 2e-3)
    dpul = np.where(t < .5e-3, 0., np.select([phase < .2e-3, phase < .7e-3, phase < 1e-3], [1e4, 0., -2e4 / 3], 0.))
    worst = close(y["C1.i"][away], cap * (dtri + dpul)[away], scale=cap * 2e4, tol=1e-9)
    r = simulate(deck)
    names = {name.lower(): name for name in r.observations.output_names}
    for label in labels_in:
        engine = B.pwl_eval(r, names[label.lower()], t)
        worst = max(worst, close(y[label][away], engine[away], scale=float(np.max(np.abs(engine))), tol=1e-8))
    assert np.max(np.abs(y["v(p)"] - tri - np.interp(t, *_pulse_points()))) < 1e-9
    return worst


def open_branch_terminals():
    """an IGBT with r_off = inf held off (its channel switch writes no component) and its anti-parallel diode
    conducting: the conduction diode in series with the open channel ends on a node nothing else connects, which PLECS
    refuses ('unconnected terminals'); the writer holds that node with an ideal switch open by a 0 gate.  Every wire
    of the model then joins two terminals or more, and a node left with one terminal for any other reason is refused
    (a writer error, not a floating element); live: v(c) = -(10 - 1.5) x 0.02 / 10.02 - 1.5 (closed form)."""
    from tests.xval.plecs import Session
    deck = N.elaborate(N.parse("V1 in 0 -10\nR1 in c 10\nXq c 0 g igbt vce0=1 rce=.05 roff=inf dvf=1.5 dron=.02\n"
                               ".pwl_gates g 0\n.tran 1m"))
    text, labels = build_model(deck, "xv_open_branch", ("v(c)",), duration=1e-3)
    assert "open_xq_m" in text, text
    from tests.xval.plecs_model import SETTINGS, UnsupportedModel, _Schematic
    graph = _Schematic()                    # a node left with one terminal without an open branch: a writer error
    graph.branch("Resistor", "a", "0", name="r1", params={"R": "1"})
    graph.branch("Resistor", "a", "b", name="r2", params={"R": "1"})
    try:
        graph.emit("xv_dangling", 1e-3, SETTINGS)
    except UnsupportedModel as exc:
        assert "'b'" in str(exc), exc
    else:
        raise AssertionError("a dangling node was written")
    session = Session()
    ok, note = session.reachable()
    if not ok:
        raise Skip(note)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "xv_open_branch.plecs"
        path.write_text(text, encoding="utf-8")
        ((t, y),) = session.run(path, list(labels), [{"TimeSpan": 1e-3, "RelTol": 1e-11, "AbsTol": 1e-12}])
    return close(y["v(c)"][-1], -1.5 - 8.5 * 0.02 / 10.02, scale=1.5, tol=1e-12)


def _pulse_points():
    """corner times and values of PULSE(0 2 0.5m 0.2m 0.3m 0.5m 2m) over 4 ms"""
    ts, vs = [0., .5e-3], [0., 0.]
    for k in range(2):
        a = .5e-3 + 2e-3 * k
        ts += [a + .2e-3, a + .7e-3, a + 1e-3]
        vs += [2., 2., 0.]
        ts.append(a + 2e-3)
        vs.append(0.)
    return np.array(ts), np.array(vs)


def live_repeating_pwl_cycle_starts():
    """a repeating PWL source (sawtooth, R=0) over 500 cycles: the solver lands on cycle starts computed as
    (k - 1) P + P, where (t - S) / P rounds to just below k; the source's next sample hit must still lie after t
    (PLECS stops with 'The next sample hit must be later than the current simulation time' otherwise).  Values at
    mid-cycle and just before the cycle ends against the law"""
    from tests.xval.plecs import Session
    session = Session()
    ok, note = session.reachable()
    if not ok:
        raise Skip(note)
    T, stop = 1e-5, 5e-3
    d = N.elaborate(N.parse(f"Vr s 0 PWL(0 0 {T!r} 1) R=0\nRs s 0 1\n.tran {stop!r}"))
    text, labels = build_model(d, "xv_pwl_cycles", ("v(s)",), duration=stop)
    k = np.arange(1, 500)
    times = np.sort(np.r_[(k + 0.5) * T, (k + 0.9) * T])
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "xv_pwl_cycles.plecs"
        path.write_text(text, encoding="utf-8")
        ((t, y),) = session.run(path, list(labels), [{"TimeSpan": stop, "MaxStep": T / 64, "RelTol": 1e-10,
                                                       "OutputTimes": times.tolist(),
                                                       "OutputTimesOption": "specified"}])
    return close(y["v(s)"], (t / T) % 1.0, scale=1., tol=1e-9)


TESTS = [stored_model_texts, leakage_branch_law, charge_laws, capacitor_loops_through_sources,
         unreachable_is_a_row_status, machine_wide_lock, live_rc_against_closed_form,
         live_capacitor_loop_through_source, live_half_bridge_against_engine,
         live_capacitor_across_time_varying_sources, open_branch_terminals, live_repeating_pwl_cycle_starts]

if __name__ == "__main__":
    if "--store" in sys.argv:
        STORED.mkdir(exist_ok=True)
        for name in DECKS:
            (STORED / f"{name}.plecs").write_text(_model(name)[0], encoding="utf-8", newline="\n")
        raise SystemExit(0)
    raise SystemExit(run(TESTS))
