"""Normalized 50%-duty Class-E circuits with a unit DC feed and angular frequency."""
import math

import numpy as np
import pwlsim as P
from scipy.optimize import root

from pwlx.analytic.reference import affine_map, scalar_response


def sokal_values(quality):
    """Return R, L, series C and shunt C for the sinusoidal-load-current limit."""
    resistance = 8 / (math.pi**2 + 4)
    reactance = resistance * math.pi * (math.pi**2-4) / 16
    inductance = quality * resistance
    return resistance, inductance, 1/(inductance-reactance), 1/math.pi


def circuit(values, switch_r, x, precision=None):
    resistance, inductance, series, shunt = values
    c = P.Circuit()
    c.I("feed", "0", "d", 1.)
    c.C("shunt", "d", "0", shunt)
    c.SW("Q", "d", "0", switch_r, np.inf, gate="g")
    c.L("rf", "d", "r", inductance, i0=x[0])
    c.R("load", "r", "k", resistance)
    c.C("series", "k", "0", series, v0=x[1])
    period = 2*math.pi
    return P.Simulator(c, period, {"g": [(math.pi, period)]}, steps=48, precision=precision)


def ideal_interval(values, off, x, time):
    """[Branch current, series-capacitor voltage, drain voltage] on an ideal interval."""
    resistance, inductance, series, shunt = values
    alpha = resistance / (2*inductance)
    omega2 = (1/series + (1/shunt if off else 0.)) / inductance
    particular = series/(series+shunt) if off else 0.
    slope = (-resistance*x[0] - x[1]) / inductance
    h, dh = scalar_response(alpha, omega2, x[0]-particular, slope, time)
    charge = particular*time + (slope-dh+2*alpha*(x[0]-particular-h))/omega2
    drain = (time-charge)/shunt if off else np.zeros_like(time)
    return np.array([h+particular, x[1]+charge/series, drain])


def ideal_orbit(values):
    """Periodic branch state and drain turn-on conditions from two scalar two-pole laws."""
    def period(x):
        end_off = ideal_interval(values, True, x, math.pi)
        return ideal_interval(values, False, end_off[:2], math.pi)[:2]
    offset = period(np.zeros(2))
    phi = np.column_stack([period(unit)-offset for unit in np.eye(2)])
    x = np.linalg.solve(np.eye(2)-phi, offset)
    return x, ideal_interval(values, True, x, math.pi)


def finite_q_design(quality):
    """Select series reactance and shunt capacitance by the exact two turn-on conditions."""
    resistance, inductance, series, shunt = sokal_values(quality)
    def values(unknowns):
        return resistance, inductance, 1/(inductance-unknowns[0]), math.exp(unknowns[1])
    def residual(unknowns):
        _, end = ideal_orbit(values(unknowns))
        return [end[2], 1-end[0]]
    solution = root(residual, [inductance-1/series, math.log(shunt)], tol=1e-12)
    if np.max(np.abs(residual(solution.x))) > 1e-12:
        raise ArithmeticError("independent Class-E design did not reach its two boundary conditions")
    return values(solution.x)


def finite_switch_intervals(values, switch_r):
    """Hand-written affine equations on [series current, series voltage, drain voltage]."""
    resistance, inductance, series, shunt = values
    intervals = []
    for conductance in (0., 1/switch_r):
        matrix = np.array([[-resistance/inductance, -1/inductance, 1/inductance],
                           [1/series, 0., 0.], [-1/shunt, 0., -conductance/shunt]])
        intervals.append((matrix, np.array([0., 0., 1/shunt]), math.pi))
    return intervals


def feed_orbit(values, feed_l, feed_r):
    """Close the three persistent states with drain voltage zero over the conducting half."""
    resistance,inductance,series,shunt = values
    off = np.array([[-resistance/inductance,-1/inductance,0.,1/inductance],
                    [1/series,0.,0.,0.], [0.,0.,-feed_r/feed_l,-1/feed_l],
                    [-1/shunt,0.,1/shunt,0.]])
    source = np.array([0.,0.,1/feed_l,0.])
    on = off[:3,:3]
    m1,b1 = affine_map(off,source,math.pi)
    m2,b2 = affine_map(on,source[:3],math.pi)
    initial = np.linalg.solve(np.eye(3)-m2@m1[:3,:3],m2@b1[:3]+b2)
    edge = m1@np.r_[initial,0.]+b1
    return initial,edge,((off,source),(on,source[:3]))


def finite_feed_design(quality, feed_factor, feed_r):
    """Set finite-choke edge voltage and capacitor current to zero at turn-on."""
    base = finite_q_design(quality)
    resistance,inductance,series,shunt = base
    feed_l = feed_factor*resistance
    def values(x):
        return resistance,inductance,1/(inductance-x[0]),math.exp(x[1])
    def residual(x):
        _,edge,_ = feed_orbit(values(x),feed_l,feed_r)
        return [edge[3],edge[2]-edge[0]]
    solution = root(residual,[inductance-1/series,math.log(shunt)],tol=1e-12)
    result = values(solution.x)
    if min(result)<=0 or max(abs(np.array(residual(solution.x))))>1e-11:
        raise ArithmeticError("finite-feed analytical Class-E design did not close")
    return result,feed_l
