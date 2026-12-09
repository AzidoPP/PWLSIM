"""Peak-current buck with Filippov sliding against ngspice, SIMPLIS and PLECS (tests/xval/pcm_sliding.py).

Four points of the grid: the current slides on the threshold in every set pulse (plain, D 0.3, hysteresis 0); the
plain converter with R1 4 Ohm (hysteresis 0: period-2 attractor with one sliding segment per two periods); the
same duty with 20 mV hysteresis (relay chattering, every tool on its own ladder); slope compensation at D 0.9 with
20 mV.  Every quantity (end state, window means and peak of a 5 ms transient from rest; the engine's steady state
against the tools' window means) passes the acceptance rule (tests.xval.metrics.three_way_verdict: IN / NEAR, bars
from each tool's own refinement; for hysteresis 0 each tool's value is the first-order Richardson limit h -> 0 of
its hysteresis ladder, its bar the change of that limit).  The two backends agree to 1e-9.  A tool is left out only
when it is absent (pwlx.toolpaths, PLECS server not answering); with none the test is skipped, with one the engine
must lie within that tool's own bar (d_ref: the IN band).  A failed engine steady state is a failed row.  About 22
minutes with all three tools (ngspice's hysteresis ladders reach its 300 s timeout at h = 0.5 mA).

usage: python -B -m tests.control.test_pcm_sliding_tools
"""
import shutil
import tempfile
from pathlib import Path

from ._checks import Skip, main
from tests.xval import pcm_sliding as S
from tests.xval.metrics import PASS
from tests.support.paths import TMP


def _judge(check, name):
    tools, skipped = S.available_tools()
    for tool, why in skipped.items():
        print(f"SKIP {tool}: {why}", flush=True)
    if not tools:
        raise Skip("no reference tool: " + "; ".join(skipped.values()))
    # a fresh work folder per run (the SIMPLIS bridge never reuses an output directory), removed afterwards
    TMP.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="pcm-sliding-", dir=TMP))
    try:
        rows = S.compare(S.grid()[name], tools, work)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    bad = []
    for r in rows:
        ok = r["verdict"] in PASS or (len(tools) == 1 and r["verdict"] == "SINGLE" and r["d_E"] <= r["d_ref"])
        if not ok:
            bad.append(f"{r['quantity']}: {r['verdict']} E={r['engine']} centre={r['centre']} dE={r['d_E']:.3g} "
                       f"dref={r['d_ref']:.3g} " + " ".join(f"{t}={r[t]} (bar {r[t + '_bar']})" for t in tools))
        check.near(r["engine_route"], r["engine"], scale=max(abs(r["engine"]), 1.0), tol=1e-9,
                   label=r["quantity"] + " backends")
    if bad:
        raise AssertionError(f"{name}: " + "; ".join(bad))


def test_sliding_every_period(check):
    _judge(check, "plain-D0.3-h0")


def test_r4_period_two(check):
    _judge(check, "plain-R4-h0")


def test_relay_hysteresis(check):
    _judge(check, "plain-D0.3-h20")


def test_slope_compensated(check):
    _judge(check, "comp-D0.9-h20")


if __name__ == "__main__":
    main(__name__)
