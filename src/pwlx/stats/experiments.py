"""Factorial experiments and scaled polynomial response surfaces."""
from dataclasses import dataclass
import itertools
import operator

import numpy as np
from .parameters import box_bounds


def factorial(base_factors, *, generators=(), bounds=None):
    """Two-level full or regular fractional design. Each generator is a product of base columns.

    factorial(3, generators=[(0,1,2)]) gives D=ABC (a half fraction of four factors).
    Column order is base coordinates then generated coordinates. bounds maps -1,+1 to units.
    """
    k = operator.index(base_factors)
    if k < 1:
        raise ValueError("a factorial needs at least one base factor")
    terms = [tuple(operator.index(i) for i in term) for term in generators]
    if (any(len(term) < 2 or len(set(term)) != len(term) or min(term) < 0 or max(term) >= k
            for term in terms) or len({tuple(sorted(term)) for term in terms}) != len(terms)):
        raise ValueError("supply distinct products of two or more different base factors")
    coded = np.array(list(itertools.product((-1., 1.), repeat=k)))
    if terms:
        coded = np.column_stack([coded, *(coded[:, term].prod(axis=1) for term in terms)])
    if bounds is None:
        return coded
    lo, hi = box_bounds(bounds)
    if len(lo) != coded.shape[1]:
        raise ValueError("bounds must cover all factorial columns")
    return np.where(coded > 0, hi, lo)


def _features(z, terms):
    parts = [np.ones(len(z)), *z.T]
    parts.extend(z[:, i]*z[:, j] for i, j in terms)
    return np.column_stack(parts)


@dataclass(frozen=True)
class Surface:
    center: np.ndarray
    scale: np.ndarray
    terms: tuple
    coefficients: np.ndarray
    fit_rmse: np.ndarray
    fit_max: np.ndarray
    loo_rmse: np.ndarray
    validation_rmse: np.ndarray | None
    validation_max: np.ndarray | None

    def predict(self, points):
        """Return rows by output. A single vector returns one output vector."""
        x = np.asarray(points, float)
        if x.ndim not in (1, 2) or x.shape[-1] != len(self.center) or not np.isfinite(x).all():
            raise ValueError("invalid prediction coordinates")
        z = (np.atleast_2d(x)-self.center)/self.scale
        y = _features(z, self.terms) @ self.coefficients
        return y[0] if x.ndim == 1 else y

    def gradient(self, point):
        p = np.asarray(point, float)
        if p.shape != self.center.shape or not np.isfinite(p).all():
            raise ValueError("gradient requires one finite point")
        z = (p-self.center)/self.scale
        n = len(z)
        g = self.coefficients[1:n+1].T.copy()
        for (i, j), c in zip(self.terms, self.coefficients[n+1:]):
            g[:, i] += c*z[j]
            g[:, j] += c*z[i]
        return g/self.scale

    def hessian(self):
        n = len(self.center)
        H = np.zeros((self.coefficients.shape[1], n, n))
        for (i, j), c in zip(self.terms, self.coefficients[n+1:]):
            v = c/(self.scale[i]*self.scale[j])
            H[:, i, j] += v
            H[:, j, i] += v
        return H


def fit_surface(points, values, *, degree=2, validation=None):
    """Least-squares full linear/quadratic fit with training, leave-one-out and holdout errors."""
    x, y = np.asarray(points, float), np.asarray(values, float)
    y = y[:, None] if y.ndim == 1 else y
    if (x.ndim != 2 or min(x.shape) < 1 or y.ndim != 2 or y.shape[0] != len(x)
            or not np.isfinite(x).all() or not np.isfinite(y).all() or degree not in (1, 2)):
        raise ValueError("supply finite design rows and output rows for degree 1 or 2")
    n = x.shape[1]
    lo, hi = x.min(axis=0), x.max(axis=0)
    center, scale = lo + (hi-lo)/2, (hi-lo)/2
    if (scale <= 0).any():
        raise ValueError("a constant coordinate cannot identify a response coefficient")
    terms = tuple(itertools.combinations_with_replacement(range(n), 2)) if degree == 2 else ()
    D = _features((x-center)/scale, terms)
    coef, _, rank, _ = np.linalg.lstsq(D, y, rcond=None)
    if rank != D.shape[1]:
        raise ValueError("design does not identify all requested polynomial terms")
    residual = D @ coef-y
    leverage = np.sum(np.linalg.qr(D, mode="reduced")[0]**2, axis=1)
    rms = lambda e: np.sqrt(np.mean(e**2, axis=0))
    loo = (rms(residual/(1-leverage[:, None])) if np.all(1-leverage > 1e-12)
           else np.full(y.shape[1], np.nan))
    val_rms = val_max = None
    if validation is not None:
        xv, yv = (np.asarray(v, float) for v in validation)
        yv = yv[:, None] if yv.ndim == 1 else yv
        if (xv.ndim != 2 or xv.shape[1] != n or not len(xv) or yv.shape != (len(xv), y.shape[1])
                or not np.isfinite(xv).all() or not np.isfinite(yv).all()):
            raise ValueError("invalid held-out rows")
        error = _features((xv-center)/scale, terms) @ coef-yv
        val_rms, val_max = rms(error), np.max(abs(error), axis=0)
    return Surface(center, scale, terms, coef, rms(residual), np.max(abs(residual), axis=0),
                   loo, val_rms, val_max)
