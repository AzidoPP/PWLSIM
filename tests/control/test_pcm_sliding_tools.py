"""Peak-current buck with Filippov sliding against ngspice, SIMPLIS and PLECS (tests/xval/pcm_sliding.py).

Four points of the grid: the current slides on the threshold in every set pulse (plain, D 0.3, hysteresis 0); the
plain converter with R1 4 Ohm (hysteresis 0: period-2 attractor with one sliding segment per two periods); the
same duty with 20 mV hysteresis (relay chattering, every tool on its own ladder); slope compensation at D 0.9 with
20 mV.  Every quantity (end state, window means and peak of a 5 ms transient from rest; the engine's steady state
against the tools' window means) passes the acceptance rule (tests.xval.metrics.three_way_verdict: IN / NEAR, bars
from each tool's own refinement; for hysteresis 0 each tool's value is the first-order Richardson limit h -> 0 of
its hysteresis ladder, its bar the change of that limit).  The two backends agree to 1e-9.  A tool is left out only
when it is absent (pwlx.toolpaths, PLECS server not answering); with none the test is skipped, with one the engine
must lie within that tool's own bar (d_ref: the IN band).  A failed engine steady state is a failed row.  The
ladder's estimator (Richardson limit for a bias smooth in h, last level for alternating levels) is checked on
synthetic ladders without a tool.  About 22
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


def test_ladder_estimates(check):
    """the tool value of a hysteresis ladder (no tool run): a quantity with a bias smooth in h (q = q0 + a h) gives
    its first-order limit q0 exactly, its bar the change of the limit; a quantity whose levels alternate about q0 (the
    chattering-exit term) gives its last level, its bar 2 x the last change, which covers q0 (the limit of the last
    two levels would lie 3 x the last deviation off); one whose last three changes are not first order (a sign change
    among them) also gives its last level"""
    p = S.grid()["plain-D0.3-h0"]
    hs = [S.H_START / 2 ** k for k in range(5)]
    hist = []
    for k, h in enumerate(hs):
        q = {name: 1. + 0.5 * h for name in S.QUANTITIES}
        q["iL_end"] = 2. + (-1) ** k * 0.3 * h
        q["vo_avg"] = 1. + 0.5 * h + (0.4 * h if k == 2 else 0.)        # one sign change three levels back
        hist.append((h, "", dict(q, settling=0.)))
    r = S._bars("simplis", p, hist)
    check.near(r["values"]["iL_avg"], 1., scale=1., tol=1e-12, label="smooth bias: the limit")
    check.near(r["values"]["vo_avg"], hist[-1][2]["vo_avg"], scale=1., tol=0., label="not first order: the last level")
    check.near(r["values"]["iL_end"], hist[-1][2]["iL_end"], scale=1., tol=0., label="alternating: the last level")
    dev = abs(hist[-1][2]["iL_end"] - 2.)
    lim = 2 * hist[-1][2]["iL_end"] - hist[-2][2]["iL_end"]
    assert r["bar"]["iL_end"] >= dev and abs(lim - 2.) > 2.9 * dev, (r["bar"]["iL_end"], dev, lim)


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
