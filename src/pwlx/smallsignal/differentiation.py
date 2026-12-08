"""Validated two-sided derivatives for real scalar parameters."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Difference:
    step: float
    error: np.ndarray


class PatternChange(ValueError):
    """A finite perturbation left the operating orbit's smooth topology."""


def _represented_slopes(offsets, values, step):
    """Polynomial derivatives on the actual, possibly unequal binary64 displacements."""
    x = offsets/step
    slopes, amplification = [], 1.
    for indices in ((0, 1, 2, 3, 4), (1, 2, 3), (0, 1, 2), (2, 3, 4)):
        selected = list(indices)
        n = len(selected)
        powers = x[selected][None, :] ** np.arange(n)[:, None]
        target = np.zeros(n)
        target[1] = 1.
        weights = np.linalg.solve(powers, target)
        slopes.append(np.tensordot(weights, values[selected], axes=(0, 0))/step)
        amplification = max(amplification, np.sum(abs(weights)))
    return (*slopes, amplification)


def central_difference(fn, value, step, central, rtol, *, magnitude_floor=0.):
    if not np.isfinite(rtol) or rtol <= 0:
        raise ValueError("derivative tolerance must be positive and finite")
    if step is None:
        step = .002 * abs(value)
    if not np.isfinite(value) or not np.isfinite(step) or step <= 0:
        raise ValueError("provide a finite nominal parameter and a positive initial step")
    outer = None
    eps = np.finfo(float).eps
    pattern_error = None
    for _ in range(10):
        h = step * .5
        nodes = np.array([value-step, value-h, value, value+h, value+step])
        if not np.all(np.isfinite(nodes)) or np.any(np.diff(nodes) <= 0):
            break
        try:
            plus, minus = outer if outer is not None else (fn(value + step), fn(value - step))
            ph, mh = fn(value + h), fn(value - h)
        except PatternChange as error:
            pattern_error = error
            step, outer = h, None
            continue
        offsets = nodes-value
        ideal = np.array([-step, -h, 0., h, step])
        amplification = 1.
        if max(abs(offsets-ideal)) > 16*eps*step:
            differences = np.stack([minus-central, mh-central, np.zeros_like(central), ph-central, plus-central])
            best, fine, left, right, amplification = _represented_slopes(offsets, differences, step)
        else:
            coarse = (plus - minus) / (2 * step)
            fine = (ph - mh) / (2 * h)
            best = fine + (fine - coarse) / 3
            # Opposite one-sided slopes distinguish a cusp from a smooth extremum.
            left = (3 * (central - mh) - (mh - minus)) / (2 * h)
            right = (3 * (ph - central) - (plus - ph)) / (2 * h)
        error = np.maximum(abs(best - fine), abs(left - right))
        mag = np.maximum.reduce([abs(central), abs(plus), abs(minus), abs(ph), abs(mh)])
        rounding = 32 * amplification * eps * np.maximum(mag, magnitude_floor) / h
        if np.all(error <= rtol * abs(best) + rounding):
            return best, Difference(h, error + rounding)
        step, outer = h, (ph, mh)
    raise ValueError("parameter derivative did not converge on both sides of the nominal value") from pattern_error
