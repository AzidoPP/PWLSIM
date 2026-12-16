"""The acceptance rule (tests.xval.metrics.three_way_verdict) on hand-made cases: python -B -m tests.elements.test_acceptance"""
import sys
from pathlib import Path


from tests.xval.metrics import three_way_complex, three_way_verdict as verdict  # noqa: E402


def main():
    three = {"a": (1.001, .001), "b": (.999, .001), "c": (1.0, 1e-6)}       # spread d_ref = 0.002
    assert verdict(1.0, three)["verdict"] == "IN"
    assert verdict(1.003, three)["verdict"] == "NEAR"
    assert verdict(1.05, three)["verdict"] == "OUT"
    assert verdict(1.0, {"a": (1.001, .001)})["verdict"] == "SINGLE"
    two = {"a": (1.001, .001), "b": (.999, .001)}
    assert verdict(1.0, two)["verdict"] == "NO-ROUTE"
    assert verdict(1.0, two, route=1.0)["verdict"] == "IN"
    assert verdict(1.0, two, route=1.5)["verdict"] == "ROUTE-OUT"
    r = verdict(1.0, {"a": (1.1, .001), "b": (1.0, 1e-6), "c": (1.0, 1e-6)}, closed_form=1.0)
    assert r["flagged"] == "a" and r["n_refs"] == 2 and r["verdict"] == "NO-ROUTE"
    assert verdict(None, three)["verdict"] == "ENGINE-ERROR"
    assert verdict(float("nan"), three)["verdict"] == "ENGINE-ERROR"
    assert verdict(1., two, route=float("nan"))["verdict"] == "ROUTE-OUT"
    assert verdict(1.0, {})["verdict"] == "NOREF"
    assert three_way_complex(1 + 1j, {"s": (1 + 1.001j, 1e-3), "p": (1 + 1j, 1e-9), "n": (1 + 1j, 1e-9)},
                             fx_tools=("s",))[2]["verdict"] == "IN"
    _, _, result = three_way_complex(.25, {"zero": (0j, 1e-36), "meter": (.25+0j, 1e-11)},
                                     closed_form=.25+0j, route=.25)
    assert result["verdict"] == "SINGLE" and result["flagged"] == "zero", result
    import numpy as np
    transfer = np.array([1., .001], complex)
    noisy = {key: (transfer, np.array([.1, 1e-13])) for key in ("a", "b", "c")}
    _, _, stop = three_way_complex(transfer * [1., 1.001], noisy, closed_form=transfer)
    assert stop["verdict"] == "OUT" and stop["index"] == 1, stop
    print("PASS acceptance rule: IN / NEAR / OUT / SINGLE / NO-ROUTE / ROUTE-OUT / flagged / ENGINE-ERROR / NOREF / complex")
    lost_reference()


def lost_reference():
    """the strict diff of the element baseline counts a case that lost a reference tool, with every verdict and
    engine value unchanged: the stored baseline against itself is clean; the same with one PLECS reference gone
    (an element case, an xval case) is a regression in strict mode only"""
    from tests.elements import baseline as B
    xr = B.read(B.BASE / "crosscheck.csv") + [dict(e, signal="events", quantity="events")
                                              for e in B.read(B.BASE / "events.csv")]
    cover, three = B.read(B.BASE / "coverage.csv"), B.read(B.BASE / "THREEWAY.csv")
    # A self-comparison still rejects an OUT. Isolate changes to coverage with passing rows.
    for table in (xr, cover, three):
        for row in table:
            if row["verdict"] in B.FAILED:
                row["verdict"] = "IN"
    assert B.diff(xr, cover, three, strict=True)[1] == 0
    assert B.diff(xr, cover, three[:-1], strict=True)[1] == 1
    assert B.diff(xr, cover[:-1], three, strict=True)[1] == 1
    new = dict(three[0], case="new", verdict="OUT")
    lines, rc = B.diff(xr, cover, three + [new], strict=True)
    assert rc == 1 and any("elements/new: OUT" in line for line in lines)
    assert B.diff(xr + [dict(xr[0], case="new", verdict="OUT")], cover, three, strict=True)[1] == 1
    assert B.diff(xr + [xr[0]], cover, three, strict=True)[1] == 2
    # An engine value counts as changed only beyond the reference spread d_ref of its quantity.
    i = next(j for j, r in enumerate(xr) if r.get("units") == "abs" and B.num(r["d_ref"]) > 0
             and B.engine_numbers(r["engine"]) and not B.engine_numbers(r["engine"])[1]
             and len(B.engine_numbers(r["engine"])[0]) == 1)
    value, bar = B.engine_numbers(xr[i]["engine"])[0][0].real, B.num(xr[i]["d_ref"])
    for shift, rc in ((.5, 0), (2., 1)):
        moved = [dict(r, engine=f"{value + shift * bar:.17g}") if j == i else r for j, r in enumerate(xr)]
        lines, code = B.diff(moved, cover, three, strict=True)
        assert code == rc and ("beyond d_ref 1," if rc else "within d_ref 1 ") in lines[2], lines[:3]
        assert B.diff(moved, cover, three, strict=False)[1] == 0
    case =next(r for r in three if "plecs" in r["refs"].split(","))
    three2 = [dict(r, refs=",".join(t for t in r["refs"].split(",") if t != "plecs"), plecs="not run")
              if r is case else r for r in three]
    group = next(c for c in cover if int(c["plecs_quantities"] or 0) > 0)
    cover2 = [dict(c, plecs_quantities="0", plecs="not run") if c is group else c for c in cover]
    lines, rc = B.diff(xr, cover2, three2, strict=True)
    assert rc == 1 and "references lost 2" in lines[2], lines[:3]
    assert any(f"elements/{case['case']}: " in line and "lost plecs" in line for line in lines), lines
    assert B.diff(xr, cover2, three2, strict=False)[1] == 0
    print(f"PASS strict baseline diff: a lost reference tool is a regression ({case['case']}, "
          f"{group['group']}/{group['case']})")


if __name__ == "__main__":
    main()
