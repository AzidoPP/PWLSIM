"""Bounded Gauss–Newton tuning with physically scaled target residuals."""
from dataclasses import dataclass
import operator
import numpy as np
from scipy.optimize import least_squares
from .orbit import sensitivities
from .parameters import box_bounds


@dataclass(frozen=True)
class Tuning:
    point: np.ndarray
    value: np.ndarray
    residual: np.ndarray
    jacobian: np.ndarray
    active: np.ndarray
    evaluations: int
    met_targets: bool
    status: str


def tune(evaluate, initial, target, bounds, *, output_scale, parameter_scale, tol=1e-8,
         max_evaluations=80):
    """Minimize the sum of squared (output-target)/scale using a reflective trust region.

    evaluate(p) returns real values and their physical Jacobian (output rows).
    active is -1 at a lower bound, +1 at an upper bound, and 2 for a fixed coordinate.
    met_targets tests the maximum normalized residual independently of solver termination.
    """
    lo, hi = box_bounds(bounds)
    x = np.asarray(initial, float)
    target, sy = np.atleast_1d(target).astype(float), np.atleast_1d(output_scale).astype(float)
    sx = np.asarray(parameter_scale, float)
    limit = operator.index(max_evaluations)
    if (x.shape != lo.shape or sx.shape != x.shape or sy.shape != target.shape or target.ndim != 1
            or not len(target) or not np.all((x >= lo) & (x <= hi)) or not np.isfinite(target).all()
            or not np.all(np.isfinite(sy) & (sy > 0)) or not np.all(np.isfinite(sx) & (sx > 0))
            or not np.isfinite(tol) or tol <= 0 or limit < 1):
        raise ValueError("invalid initial point, targets, scales, bounds or iteration budget")
    free = hi > lo
    last = None
    count = 0
    def sample(z):
        nonlocal last, count
        p = x.copy()
        p[free] += sx[free]*z
        p = np.clip(p, lo, hi)
        if last is None or not np.array_equal(last[0], p):
            y, J = map(np.asarray, evaluate(p.copy()))
            if (y.shape != target.shape or J.shape != (len(y), len(p)) or np.iscomplexobj(y)
                    or np.iscomplexobj(J) or not np.isfinite(y).all() or not np.isfinite(J).all()):
                raise ValueError("tuning needs finite, real outputs and their physical Jacobian")
            last = p, y.copy(), J.copy()
            count += 1
        return last

    active = np.full(len(x), 2, dtype=int)
    if free.any():
        def residual(z):
            return (sample(z)[1]-target)/sy
        def jacobian(z):
            return (sample(z)[2][:, free]/sy[:, None])*sx[free]
        zlo, zhi = (lo[free]-x[free])/sx[free], (hi[free]-x[free])/sx[free]
        result = least_squares(residual, np.zeros(free.sum()), jac=jacobian, bounds=(zlo, zhi),
                               method="trf", max_nfev=limit, gtol=1e-13, ftol=1e-13, xtol=1e-13)
        p, y, J = sample(result.x)
        active[free] = result.active_mask
        status = result.message
    else:
        p, y, J = sample(np.empty(0))
        status = "All tuning coordinates are fixed."
    r = (y-target)/sy
    return Tuning(p, y, r, J, active, count, bool(np.max(abs(r)) <= tol), status)


def tune_periodic(model, names, targets, bounds, *, values=None, output_scale, **options):
    """Tune named circuit coordinates against a mapping of measure names to requested values."""
    names = tuple(names)
    if len(set(names)) != len(names) or not names or not targets:
        raise ValueError("select distinct tuning coordinates and at least one target")
    cols = [model.parameters.names.index(name) for name in names]
    rows = [tuple(model.measures).index(name) for name in targets]
    point = model.parameters.vector(values)
    def evaluate(x):
        p = point.copy()
        p[cols] = x
        s = sensitivities(model, p, selected=names)
        y, J = s.value[rows], s.dvalue[rows]
        if np.any(y.imag != 0) or np.any(J.imag != 0):
            raise ValueError("choose real-valued circuit measures for tuning")
        return y.real, J.real
    return tune(evaluate, point[cols], list(targets.values()), bounds, output_scale=output_scale,
                parameter_scale=model.parameters.scales[cols], **options)
