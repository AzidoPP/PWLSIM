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


# a SIMPLIS hysteresis ladder of plain D 0.3 (h = 4 mA / 2^k, k < 8: end current, mean output voltage, mean current)
# and the engine's Filippov values of the same quantities
SIMPLIS_LADDER = ((1.983537, 3.60216912, 2.50930323), (1.981033, 3.59942163, 2.50738931),
                  (1.98145, 3.59987951, 2.50770827), (1.981242, 3.59965029, 2.5075486),
                  (1.981346, 3.59976483, 2.50762839), (1.981189, 3.59959298, 2.50750867),
                  (1.981215, 3.59962162, 2.50752862), (1.981176, 3.59957865, 2.50749869))
ENGINE = (1.9811753561, 3.5995773744, 2.5074978031)


def test_ladder_estimates(check):
    """the tool value of a hysteresis ladder (no tool run): a bias smooth in h (q0 + a h, q0 + a h + b h^2) gives
    its exact polynomial limit; levels that alternate about q0 (the chattering-exit term) give the last level, whose
    bar covers q0.  On the recorded SIMPLIS ladder, cut at every length from four levels on, the engine lies inside
    the bar of every quantity, and the bar is no wider than twice the larger of the last two level changes plus the
    allowance (the refinement measured, nothing added)."""
    p = S.grid()["plain-D0.3-h0"]
    hs = [S.H_START / 2 ** k for k in range(6)]
    hist = []
    for k, h in enumerate(hs):
        q = {name: 1. + 0.5 * h for name in S.QUANTITIES}
        q["vo_avg"] = 1. + 0.5 * h + 30. * h * h
        q["iL_end"] = 2. + (-1) ** k * 0.3 * h
        hist.append((h, "", dict(q, settling=0.)))
    r = S._bars("simplis", p, hist)
    check.near(r["values"]["iL_avg"], 1., scale=1., tol=1e-12, label="first-order bias: its limit")
    check.near(r["values"]["vo_avg"], 1., scale=1., tol=1e-12, label="second-order bias: its limit")
    check.near(r["values"]["iL_end"], hist[-1][2]["iL_end"], scale=1., tol=0., label="alternating: the last level")
    assert r["estimator"]["iL_end"] == "last level" and r["bar"]["iL_end"] >= abs(hist[-1][2]["iL_end"] - 2.), r
    keys = ("iL_end", "vo_avg", "iL_avg")
    for n in range(4, len(SIMPLIS_LADDER) + 1):
        hist = []
        for k, row in enumerate(SIMPLIS_LADDER[:n]):
            q = dict(zip(keys, row), vC_end=row[1], iL_max=2.8 + S.H_START / 2 ** k / 2, settling=0.)
            hist.append((S.H_START / 2 ** k, "", q))
        r = S._bars("simplis", p, hist)
        for key, e in zip(keys, ENGINE):
            v, bar = r["values"][key], r["bar"][key]
            assert abs(e - v) <= bar, (n, key, e, v, bar, r["estimator"][key])
            raw = max(abs(hist[-1][2][key] - hist[-2][2][key]), abs(hist[-2][2][key] - hist[-3][2][key]))
            assert bar <= 2 * raw + 3e-6 * max(abs(v), 2.8), (n, key, bar, raw)      # no wider than measured
            check.near(abs(e - v) / bar, 0., scale=1., tol=1., label=f"{n} levels, {key}: engine within the bar")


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
