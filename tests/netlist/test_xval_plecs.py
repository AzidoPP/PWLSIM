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


def unreachable_is_a_row_status():
    from tests.xval.plecs import Session
    from tests.xval.cases import Case
    from tests.xval.compare import compare
    ok, note = Session("http://127.0.0.1:9/RPC2").reachable()
    assert not ok and note.startswith("PLECS not reachable"), note
    d = _deck("rc_charge")
    case = Case("corpus", "rc_charge", d, "c1.v")
    with tempfile.TemporaryDirectory() as folder:
        summary, rows = compare(case, {"plecs": note}, Path(folder))
    assert summary["engine"] == "ok" and summary["plecs"] == note and not rows
    return note[:40]


def machine_wide_lock():
    """the PLECS session lock is one file per server URL in one folder of the machine: the same for every source
    tree and spelling of the URL; a holder in another process (started from another folder) makes a second user
    wait until it releases; a record whose process is gone is removed"""
    import json
    import os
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
        try:
            path = toollock.lock_path("plecs", url)
            hold = ("import time, sys\nfrom tests.xval.toollock import tool_lock\n"
                    f"with tool_lock('plecs', {url!r}):\n    print('held', flush=True)\n    time.sleep(3.)\n")
            child = subprocess.Popen([sys.executable, "-B", "-c", hold], cwd=folder, env=env,
                                     stdout=subprocess.PIPE, text=True)
            assert child.stdout.readline().strip() == "held"
            t0 = time.monotonic()
            with tempfile.TemporaryFile("w+") as msg:
                with toollock.tool_lock("plecs", url, out=msg):
                    waited = time.monotonic() - t0
                msg.seek(0)
                told = msg.read()
            child.wait(30)
            assert waited > 1.0 and "held by pid" in told and folder in told, (waited, told)
            assert not path.exists()
            path.write_text(json.dumps(dict(pid=child.pid, started=0., host=__import__("socket").gethostname(),
                                            since=0.)), encoding="utf-8")
            t0 = time.monotonic()
            with toollock.tool_lock("plecs", url, wait=5.):
                assert time.monotonic() - t0 < 2.
        finally:
            if old is None:
                os.environ.pop("PWLSIM_LOCK_DIR", None)
            else:
                os.environ["PWLSIM_LOCK_DIR"] = old
    return f"waited {waited:.1f} s for a holder in another process; stale record removed"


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


TESTS = [stored_model_texts, leakage_branch_law, charge_laws, unreachable_is_a_row_status, machine_wide_lock,
         live_rc_against_closed_form, live_repeating_pwl_cycle_starts]

if __name__ == "__main__":
    if "--store" in sys.argv:
        STORED.mkdir(exist_ok=True)
        for name in DECKS:
            (STORED / f"{name}.plecs").write_text(_model(name)[0], encoding="utf-8", newline="\n")
        raise SystemExit(0)
    raise SystemExit(run(TESTS))
