"""References for charge fitting, energy and constant-current commutation."""

from tests.support.numeric import finite_max
from .checks import error, run
from itertools import combinations
import math

import numpy as np
import pwlsim as P
from pwlx.devices.charge import ChargeCurve
from pwlx.devices.commutation import node_charge
from pwlx.devices.fitting import fit_cv, fit_qv


def primitive(x, p):
    """Integral from 1 to x of u^(p-1), including its logarithmic limit."""
    return np.log(x) if p == 0 else np.expm1(p*np.log(x))/p


def junction(v, c0, v0, m):
    """Substitute u=1+v/V0 in Q=∫C dv and E=∫vC dv."""
    x = 1 + np.asarray(v)/v0
    a = primitive(x, 1-m)
    return c0*x**(-m), c0*v0*a, c0*v0**2*(primitive(x, 2-m) - a)


def objective(knots, v, q, c):
    """Integrate squared polynomial residual by powers on each data interval."""
    total = 0.
    for a, b in zip(knots[:-1], knots[1:]):
        slope = (q[b]-q[a]) / (v[b]-v[a])
        for j in range(a, b):
            h = v[j+1]-v[j]
            offset = q[j] - (q[a]+slope*(v[j]-v[a]))
            if c is None:
                coeff = [offset, q[j+1]-q[j]-slope*h]
            else:
                coeff = [offset, (c[j]-slope)*h, (c[j+1]-c[j])*h/2]
            total += h*sum(ax*bx/(k+l+1) for k, ax in enumerate(coeff) for l, bx in enumerate(coeff))
    return total


def test_optimal_knots():
    """Enumerate every subset on an irregular sample grid, for two different interpolants."""
    v = np.array([0., .1, .8, 1.25, 2., 4.7, 8., 10.])
    c = np.array([9., 7., 6., 3.2, 2., 2.4, 3.1, 1.3])*1e-9
    q = np.r_[0., np.cumsum(np.diff(v)*(c[1:]+c[:-1])/2)]
    worst = 0.
    for segments in (2, 3, 4, 5):
        for source, fit in [(c, fit_cv(v, c, segments)), (None, fit_qv(v, q, segments))]:
            choices = [(0, *inner, len(v)-1) for inner in combinations(range(1, len(v)-1), segments-1)]
            optimum = min(objective(knots, v, q, source) for knots in choices)
            actual = objective(np.searchsorted(v, fit.voltage), v, q, source)
            worst = finite_max(worst, error(actual, optimum))
    return worst, 1e-12


def test_signed_table_energy():
    """Integrate V dQ on both sides of zero, extending outer slopes to ±∞."""
    curve = ChargeCurve([-3., -1., 0., 2.], [-6., -4., 0., 6.])
    v = np.array([-4., -3., -2., -1., -1e-18, 0., 1e-18, 1., 2., 4.])
    refq = np.where(v < -1, v-3, np.where(v < 0, 4*v, 3*v))
    refe = np.where(v < -1, 2+(v*v-1)/2, np.where(v < 0, 2*v*v, 1.5*v*v))
    mask = v != 0
    return finite_max(error(curve.q(v), refq), error(curve.voltage_at(refq), v),
               error(curve.energy(v)[mask], refe[mask], refe[mask]),
               error(curve.c_time(v)[mask], refq[mask]/v[mask]),
               error(curve.c_energy(v)[mask], 2*refe[mask]/v[mask]**2),
               error([curve.c_time(0), curve.c_energy(0)], [3, 3])), 2e-14


def test_effective_capacitance_limits():
    """At tiny or very large |V| both equivalents approach their local outer
    slopes. One positive sample plus a zero-bias C fixes one trapezoidal chord.
    """
    c = ChargeCurve([-4., -1., 0., 2., 5.], [-8., -5., 0., 8., 14.])
    v = np.array([-1e250, -1e-250, 0., 1e-250, 1e250])
    expected = [1.,5.,4.,4.,2.]
    single = fit_cv([6.], [1e-9], 1, c_zero=3e-9, interpolation="loglog")
    return finite_max(error(c.c_time(v), expected), error(c.c_energy(v), expected),
               error(single.q(6.), 12e-9), error(single.energy(6.), 36e-9)), 1e-12


def test_junction_effective_capacitances():
    """C=C0*(1+V/V0)^(-m). Bound charge interpolation by max|Q''|*h²/8 and
    C digitization by the sum of max|C''|*h³/12. Integration by parts gives
    |ΔE| <= V*|ΔQ(V)| + ∫|ΔQ| dV. The same bounds apply to Q/V and 2E/V².
    """
    c0, v0, vmax = 3e-9, 12., 96.
    v = v0*np.expm1(np.linspace(0, math.log1p(vmax/v0), 421))
    grid = np.linspace(vmax/200, vmax, 200)
    worst = 0.
    for m in (.5, 1., 2.):
        cs, _, _ = junction(v, c0, v0, m)
        fit = fit_cv(v[1:], cs[1:], 24, c_zero=cs[0])
        _, q, e = junction(grid, c0, v0, m)
        dv = np.diff(v)
        trap = np.sum(c0*m*(m+1)/v0**2*(1+v[:-1]/v0)**(-m-2)*dv**3/12)
        h = np.diff(fit.voltage)
        chord = np.max(c0*m/v0*(1+fit.voltage[:-1]/v0)**(-m-1)*h*h/8)
        bound = trap + chord
        worst = finite_max(worst, error(fit.q(grid), q, bound), error(fit.energy(grid), e, 2*grid*bound),
                    error(fit.c_time(grid), q/grid, bound/grid),
                    error(fit.c_energy(grid), 2*e/grid**2, 4*bound/grid))
    return worst, 1.0


def test_second_order_charge_fit():
    """For smooth Q, squared interpolation error per chord is Q''²*h^5/120.
    Optimal knot density is proportional to |Q''|^(2/5), so RMS error is O(N^-2).
    The exponent uses N=8,16,32 on a digitization grid with 800 intervals.
    """
    v0, vmax, m = 12., 96., .5
    v = v0*np.expm1(np.linspace(0, math.log1p(vmax/v0), 801))
    _, q, _ = junction(v, 1., v0, m)
    grid = np.linspace(0, vmax, 16001)
    exact = junction(grid, 1., v0, m)[1]
    rms = []
    for n in (8, 16, 32):
        fit = fit_qv(v, q, n)
        rms.append(np.sqrt(np.trapz((fit.q(grid)-exact)**2, grid)/vmax))
    orders = np.log2(np.array(rms[:-1])/rms[1:])
    # The leading correction for smooth curvature and finite knot spacing is measured in order units.
    return float(np.max(np.abs(orders-2))), .05


def test_current_commutation_time():
    """Charge continuity gives I*t = Qlo(Vbus)+Qhi(Vbus) for a 0-to-bus transition.
    The two different analytic junction laws are sampled as Q, making both rail charges exact.
    """
    bus, current = 48., 2.3
    v = np.r_[0, np.geomspace(.2, bus, 35)]
    qlo = junction(v, 2e-9, 4., .5)[1]
    qhi = junction(v, 1.3e-9, 7., 1.)[1]
    low, high = fit_qv(v, qlo, 5), fit_qv(v, qhi, 6)
    expected = (qlo[-1]+qhi[-1])/current
    c = P.Circuit()
    c.V("bus", "b", 0, bus)
    c.I("i", 0, "n", current)
    c.CQ("low", "n", 0, low.table, v0=0)
    c.CQ("high", "b", "n", high.table, v0=bus)
    c.D("clamp", "n", "b", 0, .05, math.inf)
    r = P.Simulator(c, expected*1.2, steps=41).transient(expected*1.2)
    times = [e["t"] for e in r.switching("clamp") if e["new"]]
    assert len(times) == 1
    return finite_max(error(times[0], expected), error(node_charge(low, high, bus, 0, bus)/current, expected)), 1e-9


if __name__ == "__main__":
    raise SystemExit(int(bool(run(globals()))))
