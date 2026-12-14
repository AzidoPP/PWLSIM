"""Independent charge, energy and optimization checks on digitized logarithmic axes."""

from tests.support.numeric import finite_max
from .checks import error, run
from itertools import combinations
import math

import mpmath as mp
import numpy as np
from scipy.integrate import quad
from pwlx.devices import cv_fit_errors, fit_cv


def test_log_integral_limits():
    """C=Ca below a and Ca*(v/a)^(-m) above it. Q and E use exact power integrals,
    with logarithms at m=1 and 2. Compare all raw endpoint charges and the fitted
    full-scale energy corrected by its independently reported endpoint error.
    """
    ca, a = 6e-9, .7
    v = np.array([a, 1.5, 4.8, 16., 52., 100.])
    worst = 0.
    for m in (0., .5, 1., 2., 1+1e-12, 2-1e-12):
        c = ca*(v/a)**(-m)
        f = fit_cv(v, c, len(v), c_zero=ca, interpolation="loglog")
        d = cv_fit_errors(f, v, c, c_zero=ca, interpolation="loglog")
        with mp.workdps(54):
            def integral(x, p):
                return mp.log(x) if p == 0 else mp.expm1(p*mp.log(x))/p
            q = [float(ca*a*(1+integral(mp.mpf(t)/a, 1-m))) for t in v]
            e = float(ca*a*a*(mp.mpf(".5")+integral(mp.mpf(v[-1])/a, 2-m)))
        worst = finite_max(worst, error(f.q(v), q, q), error(f.energy(v[-1])-d.end_energy, e))
    return worst, 1e-12


def test_log_knots_and_metrics():
    """Enumerate three-segment chords against separate quadratures of C and v*C.
    For charge extrema solve C(v)=Cchord. Integrate the squared residuals in
    physical voltage using an independent adaptive real-axis quadrature.
    """
    v = np.array([0., .25, 1.1, 3.5, 9., 28., 75.])
    c = np.array([4.8, 4.5, 2.8, 1.3, .92, 1.1, .65])*1e-9
    def cap(t, j):
        a, b = v[j:j+2]
        if a == 0:
            return c[j]+(c[j+1]-c[j])*t/b
        return c[j]*(t/a)**(math.log(c[j+1]/c[j])/math.log(b/a))
    def integrate(j, end, moment):
        return quad(lambda t: (t**moment)*cap(t, j), v[j], end, epsabs=1e-28)[0]
    q = np.r_[0., np.cumsum([integrate(j, v[j+1], 0) for j in range(len(v)-1)])]
    e = np.r_[0., np.cumsum([integrate(j, v[j+1], 1) for j in range(len(v)-1)])]
    def costs(idx):
        charge_cost = work_cost = 0.
        for a, b in zip(idx[:-1], idx[1:]):
            slope = (q[b]-q[a])/(v[b]-v[a])
            work_cost += abs((q[b]-q[a])*(v[a]+v[b])/2-(e[b]-e[a]))
            for j in range(a, b):
                def sq(t):
                    delta = q[a]+slope*(t-v[a])-q[j]-integrate(j, t, 0)
                    return delta**2
                charge_cost += quad(sq, v[j], v[j+1], epsabs=1e-33)[0]
        return charge_cost, work_cost
    partitions = [(0, *p, len(v)-1) for p in combinations(range(1, len(v)-1), 2)]
    all_costs = np.array([costs(p) for p in partitions])
    worst = 0.
    for col, mode in enumerate(("charge", "energy")):
        f = fit_cv(v, c, 3, interpolation="loglog", objective=mode)
        actual = costs(np.searchsorted(v, f.voltage))
        d = cv_fit_errors(f, v, c, interpolation="loglog")
        # Charge and work extrema share a root because d(δE)/dv = v*d(δQ)/dv.
        maxima = np.zeros(2)
        sqe = 0.
        for j in range(len(v)-1):
            a, b = v[j:j+2]
            slope = (f.q(b)-f.q(a))/(b-a)
            roots = [a, b]
            if min(c[j:j+2]) < slope < finite_max(c[j:j+2]):
                if a == 0:
                    roots.append(b*(slope-c[j])/(c[j+1]-c[j]))
                else:
                    roots.append(a*(b/a)**(math.log(slope/c[j])/math.log(c[j+1]/c[j])))
            for t in roots:
                maxima = np.maximum(maxima, np.abs([f.q(t)-q[j]-integrate(j,t,0),
                                                    f.energy(t)-e[j]-integrate(j,t,1)]))
            sqe += quad(lambda t: (f.energy(t)-e[j]-integrate(j,t,1))**2, a, b, epsabs=1e-32)[0]
        worst = finite_max(worst, error(actual[col], all_costs[:,col].min()),
                    error([d.max_charge,d.max_energy], maxima, maxima),
                    error(d.rms_charge, math.sqrt(actual[0]/v[-1])), error(d.rms_energy, math.sqrt(sqe/v[-1])))
    return worst, 1e-11


if __name__ == "__main__":
    raise SystemExit(int(bool(run(globals()))))
