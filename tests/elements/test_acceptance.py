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
    assert verdict(1.0, {})["verdict"] == "NOREF"
    assert three_way_complex(1 + 1j, {"s": (1 + 1.001j, 1e-3), "p": (1 + 1j, 1e-9), "n": (1 + 1j, 1e-9)},
                             fx_tools=("s",))[2]["verdict"] == "IN"
    print("PASS acceptance rule: IN / NEAR / OUT / SINGLE / NO-ROUTE / ROUTE-OUT / flagged / ENGINE-ERROR / NOREF / complex")


if __name__ == "__main__":
    main()
