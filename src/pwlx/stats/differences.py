"""Centred differences in a dimensionless coordinate with Richardson error estimates."""
from dataclasses import dataclass
import numpy as np


class ModeBoundary(ValueError):
    """A local difference crosses a change in the discrete event sequence."""


class NonSmoothResponse(ValueError):
    """One-sided limits of a recorded quantity differ across the refined stencil."""

    def __init__(self, indices, order, *, names=None, parameter=None):
        self.indices = tuple(indices)
        self.order = order
        self.parameter = parameter
        rows = list(self.indices) if names is None else [names[i] for i in self.indices]
        context = "" if parameter is None else f" along {parameter}"
        super().__init__(f"one-sided derivatives of order {order} disagree for {rows}{context}")


@dataclass(frozen=True)
class Difference:
    value: np.ndarray
    error: np.ndarray
    step: float


def differentiate(evaluate, step, *, center=None, baseline=None, scale=0., rtol=2e-8, max_halvings=8):
    """Differentiate evaluate(t) at zero. Supply f(0) as center for a second derivative.

    Three symmetric pairs cancel the leading quadratic stencil bias. Refine when estimated
    error exceeds rtol times the larger of the derivative and physical scale. Keep the
    best resolved stencil when roundoff rises. With baseline=f(0), also examine persistent
    one-sided jumps. The estimates describe the supplied samples, including their rounding.
    """
    if not np.isfinite(step) or step <= 0 or rtol <= 0:
        raise ValueError("difference step and relative tolerance must be positive")
    origin = center if center is not None else baseline
    order = 1 if center is None else 2
    eps = np.finfo(float).eps
    cached = {}
    best, best_score = None, np.inf

    def pair(h):
        if h not in cached:
            plus, minus = np.asarray(evaluate(h)), np.asarray(evaluate(-h))
            if plus.shape != minus.shape or not (np.isfinite(plus).all() and np.isfinite(minus).all()):
                raise ValueError("inconsistent or nonfinite difference probe")
            amp = abs(plus) + abs(minus)
            if order == 1:
                value, rounding = (plus-minus)/(2*h), 4*eps*amp/(2*h)
            else:
                value = ((plus-center) + (minus-center))/h**2
                rounding = 4*eps*(amp+2*abs(center))/h**2
            jump = None if origin is None else ((plus-origin)+(minus-origin))/h
            cached[h] = value, rounding, jump, plus-minus
        return cached[h]

    for attempt in range(max_halvings+1):
        try:
            coarse, _, jc, oddc = pair(step)
            mid, _, jm, oddm = pair(step/2)
            fine, floor, jf, oddf = pair(step/4)
        except ModeBoundary as exc:
            if attempt == max_halvings:
                raise ModeBoundary(f"{exc} (dimensionless half-width {step:g})") from exc
            step /= 2
            continue
        first, last = (4*mid-coarse)/3, (4*fine-mid)/3
        # Smooth central truncation contracts by four. Unstructured noise does not.
        regular = abs(fine-mid) <= .45*abs(mid-coarse) + floor
        error = abs(last-first)/np.where(regular, 15., 1.) + floor
        magnitude = np.maximum(abs(last), scale)

        suspect = None
        if origin is not None:
            # The O(h) term of the forward/backward slope gap cancels on extrapolation.
            first_gap, last_gap = 2*jm-jc, 2*jf-jm
            noise = 128*eps*(abs(origin)+abs(oddf))/(step/4)
            noise = np.maximum(noise, 32*floor*(step/4)**(order-1))
            persistent = ((abs(first_gap-last_gap) < .25*abs(last_gap)) &
                          (abs(last_gap) > noise + rtol*abs(oddf/(step/2))))
            if np.any(persistent):
                suspect = NonSmoothResponse(np.flatnonzero(persistent), 1)
            if order == 2:
                # Difference of forward and backward second differences at two widths.
                j2c = (oddc-2*oddm)/(step/2)**2
                j2m = (oddm-2*oddf)/(step/4)**2
                jump2 = ((abs(j2c-j2m) < .25*abs(j2m)) &
                         (abs(j2m) > 128*floor + rtol*magnitude))
                if np.any(jump2):
                    suspect = NonSmoothResponse(np.flatnonzero(jump2), 2)
        if suspect is not None:
            if attempt == max_halvings:
                raise suspect
            step /= 2
            continue

        score = float(np.max(error/np.maximum(magnitude, np.finfo(float).tiny), initial=0.))
        candidate = Difference(last, error, step/4)
        if best is None or score < best_score:
            best, best_score = candidate, score
        if score <= rtol or (attempt > 0 and score >= 2*best_score):
            return best
        step /= 2
    return best
