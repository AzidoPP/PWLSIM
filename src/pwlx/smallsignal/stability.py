"""Floquet stability of a driven orbit or an autonomous Poincaré section."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eig
from scipy.optimize import brentq, linear_sum_assignment

from .orbit import orbit_map


@dataclass
class Stability:
    """Orbital margins use transverse multipliers. Rates are in inverse seconds."""

    matrix: np.ndarray
    multipliers: np.ndarray
    transverse: np.ndarray
    spectral_radius: float
    radial_margin: float
    decay_rate: float
    period: float
    offsets: np.ndarray
    modal_margins: np.ndarray
    resolution: np.ndarray
    exponents: np.ndarray
    method: str = "supplied matrix"
    states: tuple = ()

    @property
    def status(self):
        if np.any(self.modal_margins < -self.resolution):
            return "unstable"
        return "stable" if np.all(self.modal_margins > self.resolution) else "marginal"


def stability(matrix, period, *, tangent=None, map_increment=None):
    """Analyse dx_next/dx. For a section map, tangent contains orthonormal section columns."""
    original = np.asarray(matrix)
    if np.iscomplexobj(original) and np.any(original.imag != 0):
        raise ValueError("the physical monodromy matrix must be real")
    matrix = np.asarray(original.real, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or not np.all(np.isfinite(matrix)):
        raise ValueError("monodromy must be a finite square matrix")
    if not np.isfinite(period) or period <= 0:
        raise ValueError("period must be positive and finite (seconds)")
    restricted = matrix
    delta = None if map_increment is None else np.asarray(map_increment, float)
    if delta is not None and (delta.shape != matrix.shape or not np.all(np.isfinite(delta))):
        raise ValueError("centered monodromy must match the supplied matrix")
    if tangent is not None:
        tangent = np.asarray(tangent, dtype=float)
        n = len(matrix)
        if (tangent.shape != (n, n - 1) or
                not np.allclose(tangent.T @ tangent, np.eye(n - 1), rtol=0, atol=1e-12)):
            raise ValueError("section basis must contain n-1 orthonormal tangent vectors")
        restricted = tangent.T @ matrix @ tangent
        if delta is not None:
            delta = tangent.T @ delta @ tangent
    transverse = np.linalg.eigvals(restricted).astype(complex)
    offsets = transverse-1
    margins = 1-abs(transverse)
    resolution = 64*np.finfo(float).eps*np.maximum(1., abs(transverse))
    with np.errstate(divide="ignore"):
        logarithms = np.log(abs(transverse))
    if delta is not None and len(delta):
        small, left, right = eig(delta, left=True, right=True)
        _, order = linear_sum_assignment(abs(offsets[:, None]-small[None, :]))
        for i, j in enumerate(order):
            d = small[j]
            if abs(d) > .25:
                continue
            offsets[i], transverse[i] = d, 1+d
            change = 2*d.real + abs(d)**2
            logarithms[i] = .5*np.log1p(change)
            margins[i] = -np.expm1(logarithms[i])
            denom = abs(np.vdot(left[:, j], right[:, j]))
            absolute = abs(left[:, j]) @ abs(delta) @ abs(right[:, j])
            resolution[i] = 64*np.finfo(float).eps*len(delta)*absolute/denom if denom else np.inf
    full = transverse.copy() if tangent is None else np.r_[1.0, transverse]
    radius = float(np.max(np.abs(transverse), initial=0.0))
    margin = float(np.min(margins, initial=1.))
    decay = -float(np.max(logarithms, initial=-np.inf))/period
    exponents = np.array(logarithms/period, complex)
    exponents.imag = np.angle(transverse)/period
    if tangent is not None:
        exponents = np.r_[0., exponents]
    return Stability(matrix.copy(), full, transverse, radius, margin, decay, period, offsets, margins,
                     resolution, exponents)


def floquet(orbit, *, section=None):
    """Exact driven monodromy or transverse return map and the autonomous phase multiplier."""
    data = orbit_map(orbit, section)
    result = stability(data.matrix, data.period, tangent=data.tangent, map_increment=data.map_increment)
    result.method, result.states = data.method, data.names
    return result


@dataclass(frozen=True)
class Boundary:
    parameter: float
    multiplier: complex
    kind: str
    direction: str


def _mode_order(reference, values):
    if len(reference) != len(values):
        raise ValueError("mode count changed across the parameter bracket")
    _, columns = linear_sum_assignment(abs(reference[:, None] - values[None, :]))
    return columns


def boundaries(parameters, evaluate, *, xtol=1e-12):
    """Refine simple unit-circle crossings on a strictly increasing parameter grid.

    evaluate(p) returns Stability. Neighbouring spectra must resolve individual branches.
    Direction describes increasing parameter. A complex pair is reported once.
    """
    grid = np.asarray(parameters, dtype=float)
    if (grid.ndim != 1 or len(grid) < 2 or not np.all(np.isfinite(grid))
            or not np.all(np.diff(grid) > 0) or not np.isfinite(xtol) or xtol <= 0):
        raise ValueError("need an increasing finite grid and positive parameter tolerance")
    cache = {}
    def sample(p, guess=None):
        if p not in cache:
            cache[p] = evaluate(p)
        result = cache[p]
        order = slice(None) if guess is None else _mode_order(guess, result.offsets)
        return result.offsets[order], -result.modal_margins[order], result.resolution[order]

    sampled = [sample(grid[0])]
    for p in grid[1:]:
        sampled.append(sample(p, sampled[-1][0]))
    offsets, distances, tolerances = (np.array([s[i] for s in sampled]) for i in range(3))
    found = []

    def add(p, mu, direction):
        if mu.imag < 0:
            return
        kind = ("Neimark-Sacker" if mu.imag != 0 else
                "period-doubling" if mu.real < 0 else "saddle-node")
        found.append(Boundary(float(p), complex(mu), kind, direction))

    for j, distance in enumerate(distances.T):
        signs = np.sign(distance)
        signs[abs(distance) <= tolerances[:, j]] = 0
        for i in np.flatnonzero(signs == 0):
            left = signs[i-1] if i > 0 else None
            right = signs[i+1] if i+1 < len(grid) else None
            if left == 0 or right == 0:
                continue                 # an interval on the unit circle is not an isolated boundary
            if left == right:
                direction = "tangent"
            else:
                outward = right > 0 if right is not None else left < 0
                direction = "outward" if outward else "inward"
            add(grid[i], 1+offsets[i, j], direction)
        for i in np.flatnonzero(signs[:-1]*signs[1:] < 0):
            lo, hi = grid[i:i+2]
            left, right = offsets[i:i+2]

            def mode(p):
                if p == lo:
                    return left[j], distance[i]
                if p == hi:
                    return right[j], distance[i+1]
                guess = left + ((p-lo)/(hi-lo))*(right-left)
                off, gap, _ = sample(p, guess)
                return off[j], gap[j]

            root = brentq(lambda p: mode(p)[1], lo, hi, xtol=xtol)
            add(root, 1+mode(root)[0], "outward" if signs[i] < 0 else "inward")
    return sorted(found, key=lambda hit: hit.parameter)
