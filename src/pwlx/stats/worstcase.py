"""Box extrema, monotone-face reduction and optional Taylor certificates."""
from dataclasses import dataclass
import heapq
import itertools
import operator

import numpy as np
from scipy.optimize import minimize
from .parameters import box_bounds


@dataclass(frozen=True)
class Extremum:
    point: np.ndarray
    value: float
    gap: float
    status: str


@dataclass(frozen=True)
class WorstCase:
    minimum: Extremum
    maximum: Extremum
    corner_min: Extremum
    corner_max: Extremum
    vertices: int
    evaluations: int


def _vertices(lo, hi, signs):
    free = np.flatnonzero((signs == 0) & (hi > lo))
    known = np.any((signs != 0) & (hi > lo))
    for direction in ((1, -1) if known else (1,)):
        fixed = np.where(direction*signs >= 0, lo, hi)
        for bits in itertools.product((False, True), repeat=len(free)):
            p = fixed.copy()
            p[free] = np.where(bits, hi[free], lo[free])
            yield p


def corner_extrema(value, bounds, *, signs=None, max_vertices=65536):
    """Exact extreme vertices given globally valid derivative signs (-1, 0 unknown, +1)."""
    lo, hi = box_bounds(bounds)
    signs = np.zeros(len(lo)) if signs is None else np.asarray(signs)
    if signs.shape != lo.shape or not np.isin(signs, (-1, 0, 1)).all():
        raise ValueError("supply one globally valid sign per coordinate")
    count = 2**int(np.count_nonzero((signs == 0) & (hi > lo)))
    if np.any((signs != 0) & (hi > lo)):
        count *= 2
    if count > max_vertices:
        raise ValueError(f"{count} extreme-vertex candidates exceed max_vertices={max_vertices}")
    low = high = None
    for x in _vertices(lo, hi, signs):
        y = float(value(x))
        if not np.isfinite(y):
            raise ValueError("nonfinite vertex response")
        if low is None or y < low.value:
            low = Extremum(x.copy(), y, 0., "vertex")
        if high is None or y > high.value:
            high = Extremum(x.copy(), y, 0., "vertex")
    return low, high, count


def box_extrema(value_gradient, bounds, *, hessian_bound=None, tolerance=1e-8, max_boxes=2048,
                max_vertices=65536, value_error=0., gradient_error=None):
    """Search a scalar response using actual evaluations and gradients in physical units.

    hessian_bound is an entrywise absolute Hessian enclosure valid over the whole box,
    or a callable (lo, hi) returning such an enclosure on that box. Global signs prune
    corners. Taylor enclosures on a priority queue bound the gap to each true extremum.
    value_error and gradient_error are absolute oracle error bounds. Without a supplied
    Hessian enclosure, gradient optimization and vertex results are local candidates.
    """
    low, high = box_bounds(bounds)
    n = len(low)
    max_boxes = operator.index(max_boxes)
    if (not np.isfinite(tolerance) or tolerance <= 0 or max_boxes < 1
            or not np.isfinite(value_error) or value_error < 0):
        raise ValueError("invalid tolerance, box budget or value enclosure")
    eg = np.zeros(n) if gradient_error is None else np.asarray(gradient_error, float)
    if eg.shape != low.shape or not np.isfinite(eg).all() or (eg < 0).any():
        raise ValueError("gradient_error needs one nonnegative bound per coordinate")
    cache = {}

    def oracle(x):
        key = tuple(x)
        if key not in cache:
            y, g = value_gradient(x.copy())
            g = np.asarray(g)
            if (np.iscomplexobj(y) or np.iscomplexobj(g) or np.ndim(y) or g.shape != low.shape
                    or not np.isfinite(y) or not np.isfinite(g).all()):
                raise ValueError("value_gradient must return one finite real value and gradient")
            cache[key] = float(y), g.astype(float)
        return cache[key]

    def bound(lo, hi):
        b = hessian_bound(lo.copy(), hi.copy()) if callable(hessian_bound) else hessian_bound
        b = np.asarray(b, float)
        if b.shape != (n, n) or (b < 0).any() or not np.isfinite(b).all():
            raise ValueError("provide a finite nonnegative absolute Hessian enclosure")
        return b

    mid = low + (high-low)/2
    signs = np.zeros(n)
    if hessian_bound is not None:
        g = oracle(mid)[1]
        uncertainty = bound(low, high) @ ((high-low)/2) + eg
        signs = np.where(g > uncertainty, 1, np.where(g < -uncertainty, -1, 0))
    cmin, cmax, count = corner_extrema(lambda x: oracle(x)[0], bounds, signs=signs,
                                      max_vertices=max_vertices)

    def search(sense, corner):
        # Work in minimization convention, with an incumbent evaluated on the feasible box.
        best, xbest = sense*corner.value, corner.point.copy()

        def sample(x):
            nonlocal best, xbest
            y, g = oracle(x)
            if sense*y < best:
                best, xbest = sense*y, x.copy()
            return sense*y, sense*g

        width = high-low
        active = width > 0
        def objective(z):
            x = low.copy()
            x[active] += z*width[active]
            f, g = sample(x)
            return f, g[active]*width[active]

        if active.any():
            opt = minimize(objective, np.full(active.sum(), .5), jac=True, method="L-BFGS-B",
                           bounds=[(0., 1.)]*active.sum(), options={"gtol": 1e-12, "ftol": 1e-15})
            objective(opt.x)
        if hessian_bound is None:
            return Extremum(xbest, sense*best, np.inf, "local")

        queue = []
        serial = itertools.count()
        def enqueue(lo, hi):
            while True:
                r = (hi-lo)/2
                center = lo + r
                f, g = sample(center)
                H = bound(lo, hi)
                variation = H @ r + eg
                increasing = (g > variation) & (r > 0)
                decreasing = (g < -variation) & (r > 0)
                if not (increasing.any() or decreasing.any()):
                    break
                hi[increasing] = lo[increasing]
                lo[decreasing] = hi[decreasing]
            lb = f - value_error - (abs(g) + eg) @ r - .5*r @ H @ r
            score = (abs(g) + variation)*r
            heapq.heappush(queue, (float(lb), next(serial), lo, hi, score))

        enqueue(low.copy(), high.copy())
        splits = 0
        while queue and best + value_error - queue[0][0] > tolerance and splits < max_boxes:
            lb, _, lo, hi, score = heapq.heappop(queue)
            j = int(np.argmax(score))
            middle = lo[j] + (hi[j]-lo[j])/2
            if not lo[j] < middle < hi[j]:
                heapq.heappush(queue, (lb, next(serial), lo, hi, score))
                break
            left, right = hi.copy(), lo.copy()
            left[j] = right[j] = middle
            enqueue(lo.copy(), left)
            enqueue(right, hi.copy())
            splits += 1
        gap = max(0., best + value_error - queue[0][0])
        return Extremum(xbest, sense*best, gap, "certified" if gap <= tolerance else "unresolved")

    minimum = search(1, cmin)
    maximum = search(-1, cmax)
    return WorstCase(minimum, maximum, cmin, cmax, count, len(cache))


def quadratic_extrema(point, value, gradient, hessian, bounds, *, max_faces=65536):
    """Global extrema of an explicit quadratic response, to linear-solve roundoff.

    A box extremum lies in the relative interior of some face and is stationary
    in that face's free coordinates. A flat family of stationary points extends
    to a lower-dimensional face. Derivative sign enclosures eliminate monotone axes.
    """
    lo, hi = box_bounds(bounds)
    p, g, H = np.asarray(point, float), np.asarray(gradient, float), np.asarray(hessian, float)
    n = len(lo)
    if (p.shape != (n,) or g.shape != (n,) or H.shape != (n, n) or not np.isfinite(value)
            or not all(np.isfinite(a).all() for a in (p, g, H))
            or not np.allclose(H, H.T, rtol=1e-12, atol=0)):
        raise ValueError("supply a finite quadratic with a symmetric Hessian")
    radius = (hi-lo)/2
    center = lo + radius
    dc = center-p
    fmid = value + g @ dc + .5*dc @ H @ dc
    a = radius*(g + H @ dc)
    K = radius[:, None]*H*radius[None, :]
    signs = np.where(abs(a) > abs(K).sum(axis=1), np.sign(a), 0.)
    unknown = np.flatnonzero((signs == 0) & (radius > 0))
    if 3**len(unknown) > max_faces:
        raise ValueError("quadratic face enumeration exceeds max_faces")

    def search(sense):
        best = None
        for v in itertools.product((-1, 0, 1), repeat=len(unknown)):
            z = -sense*signs
            z[unknown] = v
            free = (radius > 0) & (z == 0)
            if free.any():
                B = K[np.ix_(free, free)]
                rhs = -(a + K @ z)[free]
                zz = np.linalg.lstsq(B, rhs, rcond=None)[0]
                slack = 64*np.finfo(float).eps
                residual = abs(B @ zz-rhs)
                if (np.any(residual > slack*(abs(B) @ abs(zz)+abs(rhs)))
                        or np.any(abs(zz) > 1+slack)):
                    continue
                z[free] = np.clip(zz, -1, 1)
            y = fmid + a @ z + .5*z @ K @ z
            if best is None or sense*y < sense*best.value:
                best = Extremum(center+radius*z, float(y), 0., "quadratic")
        return best

    return search(1), search(-1)
