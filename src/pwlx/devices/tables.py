"""Numerical operations on monotone response tables, independent of physical units."""

import operator

import numpy as np

from .interpolation import exponent, gauss_rule, increments, integration_nodes


def _point_rows(x, y, derivative, log_slopes):
    g = np.sqrt(3/5)
    t_poly, w_poly = np.array([(1-g)/2, .5, (1+g)/2]), np.array([5/18, 4/9, 5/18])
    rule = gauss_rule(12) if log_slopes else None
    for j in range(1, len(x)):
        a, b = x[j-1], x[j]
        if log_slopes and a > 0:
            p = exponent(a, b, derivative[j-1], derivative[j])
            offset, w = integration_nodes(a, b, p, *rule)
            dq, _ = increments(a, b, derivative[j-1], derivative[j], offset, p)
        else:
            offset, w = (b-a)*t_poly, (b-a)*w_poly
            if derivative is None:
                dq = t_poly*(y[j]-y[j-1])
            else:
                dq = offset*(derivative[j-1]+(derivative[j]-derivative[j-1])*t_poly/2)
        yield offset, dq, w


def _squared_response(x, y, derivative, log_slopes):
    # For each start i, the quadratic cost of a chord of slope s is scatter +
    # weight*(mean-s)². The moments describe (y(u)-y[i])/(u-x[i]) weighted by
    # (u-x[i])² du. Three-point Gauss is exact for squared quadratic residuals.
    n = len(x)
    weight, mean, scatter = np.zeros(n), np.zeros(n), np.zeros(n)
    for j, row in enumerate(_point_rows(x, y, derivative, log_slopes), 1):
        for offset, increment, w in zip(*row):
            distance = (x[j-1]-x[:j])+offset
            sample = ((y[j-1]-y[:j])+increment)/distance
            added = w*distance**2
            total = weight[:j]+added
            delta = sample-mean[:j]
            scatter[:j] += (weight[:j]/total)*added*delta**2
            mean[:j] += (added/total)*delta
            weight[:j] = total
        slope = (y[j]-y[:j])/(x[j]-x[:j])
        yield scatter[:j]+weight[:j]*(mean[:j]-slope)**2


def _work_variation(x, y, derivative, log_slopes):
    # Error in ∫x dy over a chord equals the signed area between the original
    # curve and chord because their endpoint responses agree. Extending a chord
    # adds the new local error and the triangle formed with the previous endpoint.
    area = np.zeros_like(x)
    samples = _point_rows(x, y, derivative, True) if log_slopes else None
    for j in range(1, len(x)):
        dx, dy = x[j]-x[j-1], y[j]-y[j-1]
        triangle = (dx*(y[j-1]-y[:j]) - dy*(x[j-1]-x[:j]))/2
        if samples is None:
            local = 0. if derivative is None else dx*dx*(derivative[j-1]-derivative[j])/12
        else:
            offsets, charge, weights = next(samples)
            local = np.dot(weights, charge-(dy/dx)*offsets)
        area[:j] += triangle+local
        yield np.abs(area[:j])


def select_knots(x, y, segments, *, derivative=None, objective="charge", log_slopes=False):
    """Optimal subset of measured knots, including both endpoints and the origin.

    With derivative data, y is the integral of a piecewise-linear slope.
    Otherwise y is piecewise linear. The charge objective integrates squared
    response error. The energy objective sums absolute ∫x dy errors per chord.
    """
    if isinstance(segments, (bool, np.bool_)):
        raise ValueError("segment count must be an integer")
    k = operator.index(segments)
    n = len(x)
    if not 1 <= k < n:
        raise ValueError("segment count must be between 1 and the number of intervals")
    if objective not in ("charge", "energy"):
        raise ValueError("objective must be 'charge' or 'energy'")
    origin = np.searchsorted(x, 0.)
    signed = 0 < origin < n-1
    if signed and k < 2:
        raise ValueError("a signed fit needs at least two segments to retain the explicit origin")
    if k == 1:
        return np.array([0, n-1])
    if k == n-1:
        return np.arange(n)
    # Normalization leaves both optima invariant and keeps the moments well scaled.
    width, height = x[-1]-x[0], y[-1]-y[0]
    scale = width/height
    # Scaling about the storage origin retains small positive and negative knees
    # even when the opposite end of a signed measurement is much larger.
    x, y = x/width, y/height
    derivative = derivative*scale if derivative is not None else None
    evaluate = _squared_response if objective == "charge" else _work_variation
    costs = evaluate(x, y, derivative, log_slopes)
    best = np.full((k+1, n), np.inf)
    previous = np.zeros((k+1, n), dtype=int)
    best[0, 0] = 0.0
    for j, cost in enumerate(costs, 1):
        if signed and j > origin:
            cost[:origin] = np.inf
        count = min(j, k)
        candidates = best[:count, :j]+cost
        start = np.argmin(candidates, axis=1)
        previous[1:count+1, j] = start
        best[1:count+1, j] = candidates[np.arange(count), start]
    indices = [n-1]
    for count in range(k, 0, -1):
        indices.append(previous[count, indices[-1]])
    return np.array(indices[::-1])
