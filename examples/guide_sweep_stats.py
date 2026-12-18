"""Parameter sweeps and statistics: the engine's worker pool (pwlsim.sweep), the range-study service (pwlx.sweep) on a
netlist solver, and first-order sensitivity and tolerance propagation of a periodic model (pwlx.stats).

usage: python -B guide_sweep_stats.py"""
import numpy as np
import pwlsim as P
import pwlx.netlist as N
from pwlx.stats import (Parameter as StatParameter, Parameters, PeriodicModel, Tolerances, Uniform, propagate,
                        sensitivities)
from pwlx.sweep import Parameter, ParameterSpace, monte_carlo, sweep_1d


def check(name, value, expected, rtol=1e-9):
    assert abs(value - expected) <= rtol * max(abs(expected), 1e-30), (name, value, expected)
    print("PASS %-26s %.9g (expected %.9g)" % (name, value, expected))


# ------------------------------------------------------------------------------------------------ pwlsim.sweep
def build_buck():
    """called once per worker: returns the Simulator every point of that worker reuses"""
    c = P.Circuit("buck")
    c.V("Vin", "in", "0", 12.0)
    c.SW("Sh", "in", "sw", 0.0, P.INF, gate="hi")
    c.SW("Sl", "sw", "0", 0.0, P.INF, gate="lo")
    c.L("L1", "sw", "out", 100e-6)
    c.C("C1", "out", "0", 10e-6)
    c.R("RL", "out", "0", 4.0)
    T = 20e-6
    return P.Simulator(c, T, {"hi": [(0.0, 0.4 * T)], "lo": [(0.4 * T, T)]}, precision='required')


def measure_vout(result, point):
    return {"vout": result.avg("v(out)"), "iload": result.avg("RL.i")}


def engine_sweep():
    # a point is {element: value}: absolute with respect to the circuit build() returned; warm starts inside a chain
    points = [{"RL": r} for r in (8.0, 4.0, 2.0, 1.0)]
    results = P.sweep(build_buck, points, workers=1, measure=measure_vout)
    for p, res in zip(points, results):
        assert not isinstance(res, P.SweepFailure), res
        check("RL = %g: v(out)" % p["RL"], res["vout"], 0.4 * 12.0, rtol=1e-8)
    bad = P.sweep(build_buck, [{"nope": 1.0}], workers=1, measure=measure_vout)[0]
    assert isinstance(bad, P.SweepFailure) and not bad
    print("PASS %-26s %s: %s" % ("failed point", bad.error, bad.message))


# ------------------------------------------------------------------------------------------------ pwlx.sweep
DECK = """.param r=1k
V1 in 0 10
R1 in out {r}
R2 out 0 1k
.tran 1m
.measure vout AVG V(out)
"""


def solve(point):
    deck = N.elaborate(N.parse(DECK), point)
    result = N.simulate(deck, nsamp=1, precision='required')
    return {"result": result, "quantities": N.measurements(deck, result)}


def range_study():
    space = ParameterSpace([Parameter("r", 1e3, unit="ohm", range=(500.0, 2000.0), points=4,
                                      distribution={"type": "uniform", "low": 900.0, "high": 1100.0})])
    band = sweep_1d(space, "r", solve=solve, quantity="vout", tolerance_space=space, tolerance_points=2)
    exact = lambda r: 10.0 * 1e3 / (r + 1e3)
    assert np.allclose(band.nominal, exact(band.points), rtol=1e-9)
    # the band is the range of the quantity when the other parameters vary over their tolerance distributions
    assert np.all(band.lower <= band.nominal + 1e-12) and np.all(band.upper >= band.nominal - 1e-12)
    print("PASS %-26s r = %s ohm gives v(out) = %s V" % ("sweep_1d", band.points, np.round(band.nominal, 6)))
    mc = monte_carlo(space, 16, solve=solve, quantity="vout", seed=3)
    assert np.allclose(mc.values, exact(np.array([p["r"] for p in mc.points])), rtol=1e-9)
    print("PASS %-26s %d points, all inside the declared distribution [900, 1100]: %s" % (
        "monte_carlo", len(mc.points), all(900.0 <= p["r"] <= 1100.0 for p in mc.points)))


# ------------------------------------------------------------------------------------------------ pwlx.stats
AXES = Parameters(StatParameter("R", 3.0, "ohm", "R"), StatParameter("f", 500.0, "Hz"))


def build_halfbridge(p):
    c = P.Circuit()
    c.V("in", "src", "0", 12.0)
    c.SW("H", "src", "a", 0, P.INF, "hi")
    c.SW("S", "a", "0", 0, P.INF, "lo")
    c.L("L", "a", "b", 0.012)
    c.R("R", "b", "0", 3.0)
    AXES.apply(c, p)                   # sets the element bound to each coordinate: R -> element R
    T = 1.0 / p["f"]
    return P.Simulator(c, T, P.halfbridge(T, 0.37, names=("hi", "lo")), precision='required')


def statistics():
    model = PeriodicModel(AXES, build_halfbridge, {"iavg": lambda r: r.avg("R.i")})
    s = sensitivities(model)
    # the mean current is D V / R: d/dR = -D V / R^2, and it does not depend on the frequency
    check("d iavg / dR", s.dvalue[0, 0], -0.37 * 12.0 / 9.0, rtol=1e-6)
    assert abs(s.dvalue[0, 1]) < 1e-9
    # tolerance propagation: R uniform +-1 %, f fixed: the standard deviation of iavg
    law = Tolerances([Uniform(2.97, 3.03), Uniform(499.9, 500.1)])
    budget = propagate(s.point, s.value, s.dvalue, law)
    sigma = abs(s.dvalue[0, 0]) * 0.06 / np.sqrt(12.0)         # uniform width 0.06 ohm
    check("linear std of iavg", np.sqrt(budget.linear_covariance[0, 0]), sigma, rtol=1e-6)


def main():
    engine_sweep()
    range_study()
    statistics()


if __name__ == "__main__":
    main()
