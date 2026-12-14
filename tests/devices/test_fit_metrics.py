"""Continuous charge and energy diagnostic references and optimal work knots."""

from tests.support.numeric import finite_max
from .checks import error, run
from itertools import combinations
import math

import mpmath as mp
import numpy as np
from scipy.integrate import quad
from pwlx.devices import ChargeCurve, cv_fit_errors, fit_cv, fit_qv, qv_fit_errors


def test_closed_form_fit_errors():
    """C=C0−kV on [0,B]. A single chord gives δQ=k(v²−Bv)/2 and
    δE=k(v³/3−Bv²/4). Their absolute maxima are kB²/8 and kB³/12.
    Integrating their squares gives RMS kB²/sqrt(120) and kB³/sqrt(1680).
    """
    v = np.array([0., .7, 3.2, 7.4, 13.])
    k, b = .05e-9, v[-1]
    c = 2e-9-k*v
    f = cv_fit_errors(fit_cv(v, c, 1), v, c)
    ref = [k*b*b/8, k*b*b/math.sqrt(120), k*b**3/12, k*b**3/math.sqrt(1680), k*b**3/12]
    return error([f.max_charge, f.rms_charge, f.max_energy, f.rms_energy, f.end_energy], ref, ref), 1e-12


def test_energy_optimality():
    """Enumerate all subsets. On one input interval [a,b] the work reference is
    ∫v [C(a)+(C(b)−C(a))*(v-a)/(b-a)]dv, or mean(v)*ΔQ for measured Q.
    """
    v = np.array([0, .3, 1.1, 3., 5.2, 9., 16.])
    h = np.diff(v)
    worst = 0.
    for c in (np.array([6, 4, 3.2, 2.5, 1.7, 1.1, .8])*1e-9,
              np.array([6, 4, 2.1, 3.5, 2.7, 5.1, .8])*1e-9):
        q = np.r_[0., np.cumsum(h*(c[:-1]+c[1:])/2)]
        for differential in (False, True):
            if differential:
                de = np.array([quad(lambda x: x*np.interp(x, v, c), a, b, epsabs=1e-25)[0]
                               for a, b in zip(v[:-1], v[1:])])
            else:
                de = (v[:-1]+v[1:])*np.diff(q)/2
            def cost(indices):
                return sum(abs((v[a]+v[b])*(q[b]-q[a])/2-sum(de[a:b])) for a, b in zip(indices[:-1], indices[1:]))
            choices = [(0, *i, len(v)-1) for i in combinations(range(1, len(v)-1), 2)]
            best = min(cost(idx) for idx in choices)
            fit = fit_cv(v, c, 3, objective="energy") if differential else fit_qv(v, q, 3, objective="energy")
            worst = finite_max(worst, error(cost(np.searchsorted(v, fit.voltage)), best))
    return worst, 1e-12


def test_mismatched_measurement_knots():
    """A fitted curve with its own knots is compared to a measured charge curve.
    Independent scalar quadratures integrate squared errors across their union.
    """
    v = np.array([0., 3., 7., 11.])
    q = np.array([0., 6., 9., 10.])*1e-9
    f = ChargeCurve([0., 2., 8., 11.], np.array([0., 4.2, 9.3, 10.])*1e-9)
    d = qv_fit_errors(f, v, q)
    knots = np.union1d(v, f.voltage)
    def delta_q(x):
        return np.interp(x, f.voltage, f.charge)-np.interp(x, v, q)
    def work(x, xs, ys):
        pts = np.r_[xs[xs < x], x]
        return np.trapz(pts, np.interp(pts, xs, ys))
    def delta_e(x):
        return work(x, f.voltage, f.charge)-work(x, v, q)
    def rms(delta):
        sq = sum(quad(lambda x: delta(x)**2, a, b, epsabs=1e-35)[0] for a, b in zip(knots[:-1], knots[1:]))
        return math.sqrt(sq/v[-1])
    expected = [finite_max(abs(delta_q(knots))), rms(delta_q), finite_max(abs(delta_e(k)) for k in knots), rms(delta_e)]
    return error([d.max_charge, d.rms_charge, d.max_energy, d.rms_energy], expected, expected), 1e-12


def test_signed_knot_selection():
    """Retain the zero-work origin while distributing a fixed segment budget
    across both voltage polarities. Exhaustively integrate all admissible chords.
    """
    v = np.array([-5., -2., -.7, 0., .4, 1.5, 4., 9.])
    q = np.array([-9., -7., -3.9, 0., 2.4, 4.8, 7., 8.2])*1e-9
    origin = list(v).index(0.)
    def squared(knots):
        # Trapezoidal endpoint residuals are linear within each original interval.
        residual = np.interp(v, v[knots], q[knots])-q
        a, b = residual[:-1], residual[1:]
        return np.sum(np.diff(v)*(a*a+a*b+b*b)/3)
    worst = 0.
    for count in (2, 3, 4, 5):
        fit = fit_qv(v, q, count)
        assert 0. in fit.voltage
        li = [[0,*p,len(v)-1] for p in combinations(range(1,len(v)-1), count-1) if origin in p]
        best = min(squared(idx) for idx in li)
        d = qv_fit_errors(fit, v, q)
        worst = finite_max(worst, error(squared(np.searchsorted(v,fit.voltage)), best),
                    error(d.rms_charge, math.sqrt(best/(v[-1]-v[0]))))
    return worst, 1e-12


def test_exact_energy_optimal_junction():
    """For C=C0/(1+v/V0)², let x=1+v/V0. Q=C0 V0(1−1/x).
    On [x_a,x_b] the fitted endpoint energy excess is C0 V0²*(sinh(h)−h),
    h=log(x_b/x_a). Convexity gives equal log steps at the global optimum.
    K*sinh(log(X)/K)−log(X) starts with log(X)³/(6K²), so the energy error
    is exactly second order asymptotically. Equal log spacing in the measured
    Q grid contributes a fixed reference area for every retained-knot subset.
    """
    c0, v0, top = 3e-9, 12., 9.
    base = np.linspace(0.,math.log(top),257)
    v = v0*np.expm1(base)
    q = -c0*v0*np.expm1(-base)
    worst = 0.
    with mp.workdps(60):
        for k in (4,8,16,32):
            fit = fit_qv(v,q,k,objective="energy")
            selected = v[::256//k]
            worst = finite_max(worst,error(fit.voltage,selected))
            h = mp.log(top)/k
            per_segment = mp.mpf(c0)*v0**2*(mp.sinh(h)-h)
            for j in range(1,k+1):
                x = mp.exp(j*h)
                exact = float(mp.mpf(c0)*v0**2*(mp.log(x)+1/x-1))
                bias = float(j*per_segment)
                measured = fit.energy(selected[j])-exact
                worst = finite_max(worst,error(measured,bias),
                            error(fit.c_energy(selected[j]),2*(exact+bias)/selected[j]**2))
    return worst, 1e-10


if __name__ == "__main__":
    raise SystemExit(int(bool(run(globals()))))
