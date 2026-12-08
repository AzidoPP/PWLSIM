"""Peak-current buck with Filippov sliding against ngspice, SIMPLIS and PLECS (tests/xval/pcm_sliding.py).

Representative points of the grid: SUBSET.  Every quantity (end state, window means and peak of a 5 ms transient
from rest; the engine's steady state against the tools' window means) is judged by the acceptance rule
(tests.xval.metrics.three_way_verdict, bars from each tool's own refinement; for zero hysteresis the tools'
hysteresis ladder).  A tool is left out only when it is absent (pwlx.toolpaths, PLECS server not answering); with
none the test is skipped, with one the engine must lie within ten times that tool's bar.

usage: python -B -m tests.control.test_pcm_sliding_tools
"""
from ._checks import Skip, main
from tests.xval import pcm_sliding as S
from tests.xval.metrics import PASS
from tests.support.paths import TMP


def _rows(name):
    tools, skipped = S.available_tools()
    for tool, why in skipped.items():
        print(f"SKIP {tool}: {why}", flush=True)
    if not tools:
        raise Skip("no reference tool: " + "; ".join(skipped.values()))
    return S.compare(S.grid()[name], tools, TMP / "pcm-sliding-test"), len(tools)


def _judge(check, name):
    rows, n_tools = _rows(name)
    bad = []
    for r in rows:
        ok = r["verdict"] in PASS or (n_tools == 1 and r["verdict"] == "SINGLE" and r["d_E"] <= 10 * r["d_ref"])
        if not ok:
            bad.append(f"{r['quantity']}: {r['verdict']} E={r['engine']:.9g} centre={r['centre']} "
                       f"dE={r['d_E']:.3g} dref={r['d_ref']:.3g} refs={r['refs']} "
                       f"ngspice={r['ngspice']} simplis={r['simplis']} plecs={r['plecs']}")
        check.near(r["route_dev"], 0.0, scale=max(abs(r["engine"]), 1.0), tol=1e-9, label=r["quantity"] + " routes")
    if bad:
        raise AssertionError(f"{name}: " + "; ".join(bad))


def test_sliding_every_period(check):
    """plain, D 0.3, h 0: the current slides on 2.8 A in every set pulse (499 segments in 5 ms)"""
    _judge(check, "plain-D0.3-h0")


def test_reviewer_period_two(check):
    """the reviewer's converter (R1 4 Ohm), h 0: period-2 attractor, one sliding segment every two periods"""
    _judge(check, "reviewer-h0")


def test_slope_compensated_hysteresis(check):
    """slope compensation m_a = V_in / (2 L), D 0.75, hysteresis 20 mV: stable period-1 orbit"""
    _judge(check, "comp-D0.75-h20")


if __name__ == "__main__":
    main(__name__)
