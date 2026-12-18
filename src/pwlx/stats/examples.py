"""Three small circuit designs. Run with python -B -m pwlx.stats.examples."""
import numpy as np
import pwlsim as P

from .designs import sample_design
from .distributions import Tolerances, Uniform
from .estimators import wilson
from .model import PeriodicModel
from .orbit import curvatures, sensitivities
from .parameters import Parameter, Parameters
from .sampling import evaluate_samples
from .tolerance import propagate
from .worstcase import corner_extrema


def _bridge(c, voltage):
    c.V("drive", "in", "0", voltage)
    c.SW("hi", "in", "sw", 0, P.INF, "hi")
    c.SW("lo", "sw", "0", 0, P.INF, "lo")


def _buck(p):
    c = P.Circuit()
    _bridge(c, 12.)
    c.L("choke", "sw", "b", p["L"])
    c.R("winding", "b", "out", .10)
    c.C("filter", "out", "0", p["C"])
    c.R("load", "out", "0", 4.)
    T = 1/p["frequency"]
    return P.Simulator(c, T, P.halfbridge(T, .4, names=("hi", "lo")), steps=24, precision='required')


def _ripple(r):
    peak = r.peak("filter.v")
    return peak["max"]-peak["min"]


def buck_ripple_model():
    axes = Parameters(Parameter("L", 100e-6, "H", "choke"), Parameter("C", 47e-6, "F", "filter"),
                      Parameter("frequency", 80e3, "Hz"))
    return PeriodicModel(axes, _buck, {"ripple_Vpp": _ripple}, nsamp=32)


def buck_budget():
    """Independent uniform half widths of 10% L, 5% C and 1% switching frequency."""
    model = buck_ripple_model()
    h = curvatures(model)
    p = h.linear.point
    radius = p*np.array([.10, .05, .01])
    tol = Tolerances([Uniform(a-b, a+b) for a, b in zip(p, radius)])
    budget = propagate(p, h.linear.value, h.linear.dvalue, tol, hessian=h.d2value)
    return h, budget


def _tank(p):
    c = P.Circuit()
    _bridge(c, 8.)
    c.L("L", "sw", "a", p["L"])
    c.C("C", "a", "out", 100e-9)
    c.R("load", "out", "0", 4.)
    T = 1/50e3
    return P.Simulator(c, T, P.halfbridge(T, .5, names=("hi", "lo")), steps=24, precision='required')


def _gain(r):
    return abs(r.fourier("load.v", 1)[1]/r.fourier("v(sw)", 1)[1])


def resonant_model():
    L0 = 1/((2*np.pi*50e3)**2*100e-9)
    return PeriodicModel(Parameters(Parameter("L", L0, "H", "L")), _tank, {"gain": _gain})


def resonant_yield(n=256, seed=41):
    """Probability that fundamental load gain is at least 0.90, using IID samples."""
    model = resonant_model()
    L0 = model.parameters.vector()[0]
    law = Tolerances([Uniform(.9*L0, 1.1*L0)])
    points = law.transform(sample_design("mc", n, 1, seed=seed))
    batch = evaluate_samples(model, points)
    passed = int(np.count_nonzero(batch.require_complete()[:, 0] >= .90))
    return passed/n, wilson(passed, n), batch


def _divider(p):
    c = P.Circuit()
    c.V("reference", "ref", "0", p["Vref"])
    c.V("test", "out", "0", 1.)
    c.R("top", "out", "fb", p["top"])
    c.R("bottom", "fb", "0", p["bottom"])
    return P.Simulator(c, 1., steps=4, precision='required')


def _setpoint(r):
    feedback_fraction = r.avg("v(fb)")/r.avg("test.v")
    return r.avg("reference.v")/feedback_fraction


def regulator_model():
    axes = Parameters(Parameter("Vref", 1.25, "V", "reference"),
                      Parameter("top", 3e3, "ohm", "top"),
                      Parameter("bottom", 1e3, "ohm", "bottom"))
    return PeriodicModel(axes, _divider, {"setpoint_V": _setpoint}, nsamp=1)


def regulator_limits(n=256, seed=41):
    """Compare guaranteed corners with linear RSS and finite-sample observed extremes."""
    m = regulator_model()
    s = sensitivities(m)
    p = s.point
    r = p*np.array([.01, .01, .02])
    box = np.column_stack((p-r, p+r))
    low, high, _ = corner_extrema(lambda x: m.measure(m.solve(x))[0], box, signs=[1, 1, -1])
    laws = Tolerances([Uniform(a, b) for a, b in box])
    budget = propagate(p, s.value, s.dvalue, laws)
    pts = laws.transform(sample_design("mc", n, len(p), seed=seed))
    data = evaluate_samples(m, pts).require_complete()[:, 0]
    return low, high, budget, (float(data.min()), float(data.max()))


def main():
    h, b = buck_budget()
    print("buck nominal Vpp, corrected mean and standard deviation",
          h.linear.value[0], b.mean[0], np.sqrt(b.covariance[0, 0]))
    print("buck variance shares", dict(zip(h.parameters, b.driver_share[0])))
    y, ci, _ = resonant_yield()
    print("tank yield and 95% Wilson interval", y, ci)
    low, high, b, mc = regulator_limits()
    print("regulator minimum V, coordinates", low.value, low.point)
    print("regulator maximum V, coordinates", high.value, high.point)
    print("regulator RSS V, observed range V", b.rss[0], mc)


if __name__ == "__main__":
    main()
