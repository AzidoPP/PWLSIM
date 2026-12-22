"""Border candidates that no probe can reach (periodic.screen_border_candidates, C++ screen_border_candidates).

A half-bridge LLC with a centre-tapped two-diode rectifier: at every diode commutation (a state event) the guard of
the diode's other side sits on zero and falls, a candidate of the orbit's record at the start of the interval the
event opens.  With the event-time term its total gradient moves the guard by rounding only: the screen leaves these
candidates out.  Checks, on a cold steady state and a warm one at another load:
  - the screen leaves candidates out (border_screened > 0) and the classification runs drop;
  - the stability report (class, largest multiplier, sides) is the one of the same solve without the screen (Python
    backend, screen replaced by the identity: every candidate probed) -- the left-out probes would not have crossed;
  - both backends leave out the same number of candidates and give the same class.

usage: python -B -m tests.core.test_border_screen"""
from __future__ import annotations

import pwlsim as P
import pwlsim.periodic as PP


def llc(be):
    T = 1.0 / 95e3
    c = P.Circuit("llc")
    c.V("Vin", "p", "0", 400.0)
    body = dict(vf=0.8, ron=0.02, roff=1e8)
    c.mosfet("Q1", "p", "a", "g1", 0.05, 200e-12, body, roff=1e8)
    c.mosfet("Q2", "a", "0", "g2", 0.05, 200e-12, body, roff=1e8)
    c.L("Lr", "a", "a1", 60e-6)
    c.R("Rr", "a1", "a2", 0.1)
    c.C("Cr", "a2", "a3", 24e-9)
    c.L("Lm", "a3", "0", 300e-6)
    c.XF("T1", [("a3", "0", 16.0), ("s1", "ct", 1.0), ("ct", "s2", 1.0)])
    c.D("D1", "s1", "o", 0.7, 0.01, 1e8)
    c.D("D2", "s2", "o", 0.7, 0.01, 1e8)
    c.C("Cj1", "s1", "o", 100e-12)
    c.C("Cj2", "s2", "o", 100e-12)
    c.C("Co", "o", "ct", 200e-6, v0=12.0)
    c.R("Rload", "o", "ct", 1.2)
    c.R("Rgnd", "ct", "0", 1e6)
    return c, P.Simulator(c, T, P.halfbridge(T, dead=150e-9), backend=be)


def solves(be):
    c, sim = llc(be)
    r1 = sim.steady_state()
    c.set("Rload", 2.0)
    r2 = sim.steady_state(x0=r1.x0, key0=r1.key_start)
    return [r1, r2]


def report(r):
    fl = r.info["floquet"]
    sides = [(s["side"], s["stability"], round(float(s["mu_max"]), 9)) for s in fl.get("sides", [])]
    return fl["stability"], float(fl["mu_max"]), sides


def test_screen():
    got = {be: solves(be) for be in ("python", "cpp")}
    keep = PP.screen_border_candidates
    PP.screen_border_candidates = lambda log, cands, n, sc, rho: (list(cands), 0)
    try:
        ref = solves("python")          # the patch reaches the Python solver only
    finally:
        PP.screen_border_candidates = keep
    for k in range(2):
        sp, sc_, s0 = (got["python"][k].info["orbit_search"], got["cpp"][k].info["orbit_search"],
                       ref[k].info["orbit_search"])
        assert sp["border_screened"] > 0, sp
        assert sp["border_screened"] == sc_["border_screened"], (sp, sc_)
        assert sp["classify_runs"] < s0["classify_runs"], (sp, s0)
        a, b, c = report(got["python"][k]), report(ref[k]), report(got["cpp"][k])
        assert a[0] == b[0] and a[2] == b[2] and abs(a[1] - b[1]) <= 1e-12 * abs(b[1]), (a, b)
        assert a[0] == c[0] and abs(a[1] - c[1]) <= 1e-9 * abs(a[1]), (a, c)
        print("[PASS] solve %d: %d of %d candidates left out (C++ %d), classification runs %d -> %d, class %s mu %.9f "
              "= without the screen" % (k, sp["border_screened"], sp["border_candidates"], sc_["border_screened"],
                                       s0["classify_runs"], sp["classify_runs"], a[0], a[1]))


def main():
    test_screen()
    print("ALL BORDER-SCREEN TESTS PASSED.")


if __name__ == "__main__":
    main()
