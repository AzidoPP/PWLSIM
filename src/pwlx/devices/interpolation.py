"""Integrals of a differential capacitance drawn as a line on linear or log axes."""

import math

import numpy as np
from scipy.special import exprel

from .monotone import sample_vector


def capacitance_samples(voltage, capacitance, c_zero=None):
    """Validate one positive-bias trace in V and F and establish its measured origin."""
    v = sample_vector(voltage, "voltage", minimum=1)
    c = sample_vector(capacitance, "capacitance", minimum=1)
    if v.shape != c.shape or np.any(np.diff(v) <= 0) or v[0] < 0 or np.any(c <= 0):
        raise ValueError("C(V) needs positive capacitances on increasing nonnegative voltages")
    if v[0] > 0:
        if c_zero is None or not np.isfinite(c_zero) or c_zero <= 0:
            raise ValueError("supply c_zero in F for a curve starting above zero voltage")
        v, c = np.r_[0., v], np.r_[c_zero, c]
    elif c_zero is not None and c_zero != c[0]:
        raise ValueError("c_zero disagrees with the supplied zero-bias sample")
    if len(v) < 2:
        raise ValueError("at least one positive voltage and the zero-bias point are required")
    return v, c

def exponent(a, b, ca, cb):
    """Local slope of log C against log V on a positive-voltage interval."""
    log_c = math.log1p((cb-ca)/ca) if abs(cb-ca) < ca/2 else math.log(cb)-math.log(ca)
    return log_c/math.log1p((b-a)/a)


def increments(a, b, ca, cb, offset, power=None):
    """ΔQ and ∫v dQ from a to a+offset. power=None selects linear C versus V."""
    if power is None:
        change = (cb-ca)*(offset/(b-a))
        dq = offset*(ca+change/2)
        return dq, a*dq+offset*offset*(ca/2+change/3)
    u = np.log1p(offset/a)
    # exprel(z)=expm1(z)/z has the exact logarithmic limit when p=-1 or p=-2.
    dq = ca*a*u*exprel((power+1)*u)
    de = ca*a*a*u*exprel((power+2)*u)
    return dq, de


def integration_nodes(a, b, power, nodes, weights):
    """Offsets and dV weights. Gauss nodes and weights are supplied on [0,1]."""
    if power is None:
        return (b-a)*nodes, (b-a)*weights
    span = math.log1p((b-a)/a)
    # In log(V/a), weighted squares of charge and energy contain exponential
    # factors up to exp((2*p+5)*u), plus polynomial factors at logarithmic limits.
    # Bound their exponent span per panel for the 12-point Gaussian quadrature.
    rate = max(5., abs(power+4), abs(2*power+3), abs(2*power+5))
    panels = max(1, math.ceil(span*rate/2))
    step = span/panels
    u = (np.arange(panels)[:, None]+nodes)*step
    return (a*np.expm1(u)).ravel(), (a*step*np.exp(u)*weights).ravel()


def gauss_rule(order):
    nodes, weights = np.polynomial.legendre.leggauss(order)
    return (nodes+1)/2, weights/2
