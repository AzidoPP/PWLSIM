"""Border candidates that no probe can reach (cpp/src/periodic.cpp, screen_border_candidates).

A half-bridge LLC with a centre-tapped two-diode rectifier: at every diode commutation (a state event) the guard of
the diode's other side sits on zero and falls, a candidate of the orbit's record at the start of the interval the
event opens.  With the event-time term its total gradient moves the guard by rounding only: the screen leaves these
candidates out.  Checks, on a cold steady state and a warm one at another load:
  - the screen leaves candidates out (border_screened > 0);
  - the orbit has no border the screen would have hidden: along every state the difference Jacobians of the period map on the two
    sides agree with the exact monodromy, and its largest multiplier is the reported one, of a stable orbit.

usage: python -B -m tests.core.test_border_screen"""
from __future__ import annotations

import numpy as np

import pwlsim as P
from tests.support import internals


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
    return c, P.Simulator(c, T, P.halfbridge(T, dead=150e-9))


def check(k, sim, r):
    search, floquet = r.info["orbit_search"], r.info["floquet"]
    assert search["border_screened"] > 0, search
    assert floquet["stability"] == "stable" and not floquet.get("sides"), floquet
    start = dict(key0=r.key_start)
    x, J, _ = sim.period_map(r.x0, **start)
    mu = float(np.max(np.abs(np.linalg.eigvals(J))))
    assert abs(mu - floquet["mu_max"]) <= 1e-9 * mu, (mu, floquet)
    # one-sided differences on both sides of every state: at a border their distance from the monodromy keeps its size,
    # inside one region it falls with the step (the curvature of the map)
    scale, worst = internals.scales(sim), {}
    for h in (1e-6, 1e-7):
        off = 0.0
        for q in range(len(x)):
            for side in (1.0, -1.0):
                step = np.zeros(len(x))
                step[q] = side * h * scale[q]
                column = (sim.period_map(r.x0 + step, jac=False, **start)[0] - x) / step[q]
                off = max(off, float(np.max(np.abs(column - J[:, q]) * scale[q] / scale)))
        worst[h] = off
    assert worst[1e-7] <= 0.2 * worst[1e-6] and worst[1e-6] <= 0.1, worst
    print("[PASS] solve %d: %d of %d candidates left out, %d classification runs, stable, mu %.9f; one-sided differences "
          "of the map %.1e from the monodromy, %.1e at a tenth of the step" % (k, search["border_screened"], search["border_candidates"],
                                                       search["classify_runs"], mu, *worst.values()))


def solves(be):
    """(simulator, its results): a cold steady state, then a warm one at another load"""
    c, sim = llc(be)
    first = sim.steady_state()
    c.set("Rload", 2.0)
    return sim, [first, sim.steady_state(x0=first.x0, key0=first.key_start)]


def test_screen():
    sim, results = solves("cpp")
    for load, (k, r) in zip((1.2, 2.0), enumerate(results)):
        sim.ckt.set("Rload", load)
        check(k, sim, r)


def main():
    test_screen()
    print("ALL BORDER-SCREEN TESTS PASSED.")


if __name__ == "__main__":
    main()
