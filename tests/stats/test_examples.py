"""Independent verification of the three worked design examples and input/output mapping."""
import csv
import math
from pathlib import Path
import sys
import tempfile

from ._check import check, run
import numpy as np
from scipy.linalg import expm
from scipy.optimize import brentq
import pwlsim as P
from pwlx.stats import Parameter, Parameters, write_csv
from pwlx.stats.examples import buck_budget, resonant_yield, regulator_limits


def ripple(p):
    """Solve the two hand-derived LC equations and bracket capacitor-current zeros."""
    L, C, f = p
    A = np.array([[-.1/L, -1/L], [1/C, -1/(4*C)]])
    dc = np.array([12/4.1, 48/4.1])
    t1, t2 = .4/f, .6/f
    E1, E2 = expm(A*t1), expm(A*t2)
    x0 = np.linalg.solve(np.eye(2)-E2@E1, E2 @ ((np.eye(2)-E1) @ dc))
    x1 = dc + E1 @ (x0-dc)
    extremes = []
    for x, eq, duration in ((x0, dc, t1), (x1, np.zeros(2), t2)):
        def state(t):
            return eq + expm(A*t) @ (x-eq)
        t = brentq(lambda t: np.array([1., -.25]) @ state(t), 0., duration, xtol=1e-18)
        extremes.append(state(t)[1])
    return abs(extremes[1]-extremes[0])


def test_buck_ripple_budget():
    """Implicit ripple gradients vs Richardson differences of independently solved
    extrema of the damped LC response. Ripple subtracts two ~4.7 V values, so its
    derivative loses ~400 times more relative precision than an output mean.
    """
    h, budget = buck_budget()
    p = h.linear.point
    g = []
    for i in range(3):
        v = np.diag(p)[i]
        def d(t):
            return (ripple(p+t*v)-ripple(p-t*v))/(2*t*p[i])
        g.append((4*d(.0015)-d(.003))/3)
    radii = p*[.10, .05, .01]
    rss = np.linalg.norm(g*radii)/math.sqrt(3)
    return max(check(h.linear.value, [ripple(p)], 1e-9), check(h.linear.dvalue[0], g, 1e-7),
               check(budget.rss, [rss], 1e-7))


def test_resonant_gain_yield():
    """From G=(1+q²)^-0.5 and q=w(L-L0)/R, a uniform L has a contiguous
    passing interval |L-L0| <= R/w sqrt(1/.9²-1). Compare each sampled gain and
    the observed pass count to its exact population probability.
    """
    n = 96
    frac, _, batch = resonant_yield(n, seed=19)
    w, R = 2*np.pi*50e3, 4.
    L0 = 1/(w*w*100e-9)
    ref = 1/np.sqrt(1+((batch.points[:,0]-L0)*w/R)**2)
    check(batch.values[:,0], ref, 1e-10)
    expected = min(1., R/w*math.sqrt(.9**-2-1)/(.10*L0))
    return check(frac, expected, 4., np.sqrt(expected*(1-expected)/n))


def test_regulator_comparison():
    """An ideal regulator gives (1+Rt/Rb)*Vref. Signs +,+,- locate both box
    corners. Independent uniform variances times squared analytic derivatives sum to RSS².
    """
    low, high, b, sample = regulator_limits(40, seed=3)
    grad = np.array([4., 1.25/1e3, -1.25*3e3/1e6])
    rss = np.linalg.norm(grad*np.array([.0125, 30., 20.]))/np.sqrt(3)
    if not low.value <= sample[0] <= sample[1] <= high.value:
        raise AssertionError("an observed sample escapes the exact box")
    return max(check(low.value, 1.2375*(1+2970/1020), 1e-12),
               check(high.value, 1.2625*(1+3030/980), 1e-12), check(b.rss, [rss], 1e-9))


def test_named_bindings_and_table():
    """Exact two-resistor DC divider with a switch on resistance tests named fields.
    The CSV round-trip exercises commas, Unicode units and preservation of a complete table
    on a short row. Column order is the explicitly declared order.
    """
    p = Parameters(Parameter("bias", 4., "V", "Vin"), Parameter("load", 20., "ohm", "R"),
                   Parameter("contact", 2., "ohm", ("S", "ron")))
    c = P.Circuit()
    c.V("Vin", "in", "0", 1.)
    c.SW("S", "in", "o", 0, P.INF, "g")
    c.R("R", "o", "0", 1.)
    p.apply(c, {"bias": 6., "contact": 4.})
    y = P.Simulator(c, 1., {"g": 1}, steps=4).transient(1., nsamp=1).avg("R.v")
    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tmp:
        path = Path(tmp.name)
    try:
        write_csv(path, ["quantity, unit", "value"], [["R, Ω", 20.5]])
        try:
            write_csv(path, ["a", "b"], [[1], [2, 3]])
        except ValueError:
            pass
        else:
            raise AssertionError("incomplete CSV row accepted")
        with path.open(encoding="utf-8", newline="") as f:
            if list(csv.reader(f)) != [["quantity, unit", "value"], ["R, Ω", "20.5"]]:
                raise AssertionError("CSV field or atomic replacement mismatch")
    finally:
        path.unlink(missing_ok=True)
    return check(y, 5., 1e-12)


if __name__ == "__main__":
    raise SystemExit(run(sys.modules[__name__]))
