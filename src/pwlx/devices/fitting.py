"""Fit digitized charge or capacitance and measure the continuous charge and energy errors."""

from dataclasses import dataclass

import numpy as np

from .charge import ChargeCurve
from .interpolation import capacitance_samples, exponent, gauss_rule, increments, integration_nodes
from .tables import select_knots


def _capacitance_data(voltage, capacitance, c_zero, interpolation):
    v, c = capacitance_samples(voltage, capacitance, c_zero)
    if interpolation == "linear":
        dq = np.diff(v)*(c[:-1]/2+c[1:]/2)
    elif interpolation == "loglog":
        dq = []
        for a, b, ca, cb in zip(v[:-1], v[1:], c[:-1], c[1:]):
            p = exponent(a, b, ca, cb) if a > 0 else None
            dq.append(increments(a, b, ca, cb, b-a, p)[0])
    else:
        raise ValueError("interpolation must be 'linear' or 'loglog'")
    q = np.r_[0., np.cumsum(dq)]
    return ChargeCurve(v, q), c


def fit_qv(voltage, charge, segments, *, objective="charge"):
    """Fit absolute Q(V) through (0,0), interpolating the measured charge linearly in V.
    The objectives have the same meanings as in fit_cv.
    """
    data = ChargeCurve(voltage, charge)
    k = select_knots(data.voltage, data.charge, segments, objective=objective)
    return ChargeCurve(data.voltage[k], data.charge[k])


def fit_cv(voltage, capacitance, segments, *, c_zero=None, objective="charge", interpolation="linear"):
    """Fit positive differential C(V) on increasing, arbitrarily spaced voltages in V.

    Linear interpolation uses physical voltage. Loglog interpolation uses a power law
    between positive samples and a linear first interval from zero. Supply c_zero
    in F when the first voltage is positive. Selected knots lie on the integrated Q
    curve and include both ends. 'charge' minimizes the voltage integral of squared
    charge error. 'energy' minimizes the sum of absolute errors in the energy increment
    of each selected chord. For monotone C this also minimizes absolute full-scale
    stored-energy error. Both optima are over measured-knot subsets of the given size.
    """
    data, c = _capacitance_data(voltage, capacitance, c_zero, interpolation)
    k = select_knots(data.voltage, data.charge, segments, derivative=c, objective=objective,
                     log_slopes=interpolation == "loglog")
    return ChargeCurve(data.voltage[k], data.charge[k])


@dataclass(frozen=True)
class FitErrors:
    """Absolute maxima and RMS over voltage (charge in C, energy in J), plus signed endpoint error."""
    max_charge: float
    rms_charge: float
    max_energy: float
    rms_energy: float
    end_energy: float


def _errors(fit, data, c):
    # Calculate on the union so each fitted slope is constant and each reference
    # differential capacitance is linear. u is local normalized voltage in [0,1].
    v = data.voltage
    interior = fit.voltage[(fit.voltage > v[0]) & (fit.voltage < v[-1])]
    knots = np.union1d(v, interior)
    a, h = knots[:-1], np.diff(knots)
    def interval_slope(curve):
        slopes = np.diff(curve.charge)/np.diff(curve.voltage)
        return slopes[np.searchsorted(curve.voltage[1:-1], a, side="right")]
    cf = interval_slope(fit)
    if c is None:
        left, change = interval_slope(data), np.zeros_like(a)
        q_start, e_start = fit.q(a)-data.q(a), fit.energy(a)-data.energy(a)
    else:
        at = np.interp(knots, v, c)
        left, change = at[:-1], np.diff(at)
        dq = h*(left+change/2)
        de = a*dq + h*h*(left/2+change/3)
        q_start = fit.q(a)-np.r_[0., np.cumsum(dq)[:-1]]
        e_start = fit.energy(a)-np.r_[0., np.cumsum(de)[:-1]]
    slope_error = cf-left

    def evaluate(u):
        q_error = q_start + h*u*(slope_error-u*change/2)
        e_error = e_start + h*u*(a*slope_error+u*((h*slope_error-a*change)/2-u*h*change/3))
        return q_error, e_error

    # Both errors have stationary points where Cfit = Cref (E'=V*Q').
    root = np.clip(np.divide(slope_error, change, out=np.zeros_like(a), where=change != 0), 0., 1.)
    extrema = [evaluate(u) for u in (0., 1., root)]
    qmax, emax = (max(np.max(np.abs(e[i])) for e in extrema) for i in (0, 1))
    # The squares have polynomial degree ≤6; four Gauss points integrate them exactly.
    nodes, weights = np.polynomial.legendre.leggauss(4)
    sq_q = sq_e = 0.
    for t, w in zip((nodes+1)/2, weights/2):
        qe, ee = evaluate(t)
        sq_q += w*np.dot(h, qe*qe)
        sq_e += w*np.dot(h, ee*ee)
    span = v[-1]-v[0]
    return FitErrors(float(qmax), float(np.sqrt(sq_q/span)), float(emax), float(np.sqrt(sq_e/span)),
                     float(extrema[1][1][-1]))


def _log_errors(fit, data, c):
    v = data.voltage
    knots = np.union1d(v, fit.voltage[(0 < fit.voltage) & (fit.voltage < v[-1])])
    fit_slope = np.diff(fit.charge)/np.diff(fit.voltage)
    rule = gauss_rule(12)
    q_ref = e_ref = max_q = max_e = sq_q = sq_e = 0.
    for a, b in zip(knots[:-1], knots[1:]):
        j = np.searchsorted(v[1:-1], a, side="right")
        x, y = v[j:j+2]
        ca, cb = c[j:j+2]
        p = exponent(x, y, ca, cb) if x > 0 else None
        if p is None:
            ca, cb = np.interp([a, b], [x, y], [ca, cb])
        else:
            ca, cb = ca*np.exp(p*np.log1p((np.array([a,b])-x)/x))
        cf = fit_slope[np.searchsorted(fit.voltage[1:-1], a, side="right")]
        root = 0.
        if min(ca, cb) < cf < max(ca, cb):
            root = ((b-a)*(cf-ca)/(cb-ca) if p is None else a*np.expm1(np.log(cf/ca)/p))
        dx, weights = integration_nodes(a, b, p, *rule)
        offsets = np.r_[0., root, b-a, dx]
        dq, de = increments(a, b, ca, cb, offsets, p)
        qe = (fit.q(a)-q_ref) + cf*offsets-dq
        ee = (fit.energy(a)-e_ref) + cf*offsets*(a+offsets/2)-de
        max_q = max(max_q, np.max(np.abs(qe[:3])))
        max_e = max(max_e, np.max(np.abs(ee[:3])))
        sq_q += np.dot(weights, qe[3:]**2)
        sq_e += np.dot(weights, ee[3:]**2)
        q_ref += dq[2]
        e_ref += de[2]
    return FitErrors(float(max_q), float(np.sqrt(sq_q/v[-1])), float(max_e), float(np.sqrt(sq_e/v[-1])),
                     float(fit.energy(v[-1])-e_ref))


def cv_fit_errors(fit, voltage, capacitance, *, c_zero=None, interpolation="linear"):
    """Continuous errors over the supplied C(V) interpolation law, in C and J."""
    data, c = _capacitance_data(voltage, capacitance, c_zero, interpolation)
    return _log_errors(fit, data, c) if interpolation == "loglog" else _errors(fit, data, c)


def qv_fit_errors(fit, voltage, charge):
    """Continuous errors against piecewise-linear measured charge on the given voltage range."""
    return _errors(fit, ChargeCurve(voltage, charge), None)
