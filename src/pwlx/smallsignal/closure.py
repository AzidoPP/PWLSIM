"""One-period propagation and the resolvent near a slow Floquet mode."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm


def clock_factor(f, period):
    """exp(2 pi j f T) and its increment, retaining small offsets and exact half clocks."""
    with np.errstate(over="ignore", invalid="ignore"):
        cycles = np.asarray(f)*period
    if not np.all(np.isfinite(cycles)):
        raise ValueError("frequency times period exceeds floating-point range")
    fraction = cycles - np.rint(cycles)
    tol = np.minimum(.125, 4*np.finfo(float).eps*abs(cycles))
    fraction = np.where(abs(fraction) <= tol, 0., fraction)
    half = abs(abs(fraction)-.5) <= tol
    argument = 2j*np.pi*fraction
    return np.where(half, -1., np.exp(argument)), np.where(half, -2., np.expm1(argument))


def resolvent(matrix, increment, z, dz):
    eye = np.eye(len(matrix))
    return dz*eye - increment if abs(dz) < .5 else z*eye - matrix


class ResonanceError(ValueError):
    """A bounded periodic phasor cannot be selected at this Floquet resonance."""


@dataclass
class _Resolvent:
    rows: np.ndarray
    cols: np.ndarray
    balanced: np.ndarray
    left: np.ndarray
    singular: np.ndarray
    right_h: np.ndarray
    rank: int
    threshold: float = 0.

    def on_pole(self, gap):
        """True when z0*expm1(darg) = gap is inside the band that already made the resolvent rank deficient.

        The rank decision treats singular values <= threshold of the balanced resolvent as zero.  A clock offset
        gap moves it by gap*I, i.e. by |gap|*max(1/(rows*cols)) in the balanced coordinates; inside the same band
        the frequency is at the pole to the precision the pole itself is known (its phase comes from an eigenvalue
        of a computed monodromy matrix, not from the clock arithmetic alone)."""
        return abs(gap)*float(np.max(1/self.rows/self.cols)) <= self.threshold

    def residue(self, rhs, derivative):
        n, r = len(self.rows), self.rank
        left, right = self.left[:, r:].conj().T, self.right_h[r:].conj().T
        b, db = rhs/self.rows[:, None], derivative/self.rows[:, None]
        projected = left @ b
        bound = 256*np.finfo(float).eps*n*(abs(left) @ (abs(b)+abs(db)))
        projected = np.where(abs(projected) > bound, projected, 0.)
        cross = (left*(1/self.rows/self.cols)) @ right
        return (right @ np.linalg.solve(cross, projected))/self.cols[:, None]

    def continued(self, gap, rhs, at_pole, divided, *, compatible=False):
        """Split the resonant forcing into its residue and analytic divided difference."""
        n, r = len(self.rows), self.rank
        u = self.left.conj().T
        null = u[r:]
        metric = 1/self.rows/self.cols
        b0, diff = at_pole/self.rows[:, None], divided/self.rows[:, None]
        residue = null @ b0
        uncertainty = 256*np.finfo(float).eps*n*(abs(null) @ (abs(b0)+abs(diff)))
        driven = (abs(residue) > uncertainty) & (not compatible)
        if gap == 0 and np.any(driven):
            raise ResonanceError("the input excites a Floquet pole at this frequency")
        correction = np.where(driven, residue, 0.)/gap if gap else np.zeros_like(residue)
        cross = (null*metric) @ self.right_h[r:].conj().T
        reference = (abs(null)*metric) @ abs(self.right_h[r:]).T
        if np.linalg.svd(cross, compute_uv=False)[-1] <= 32*np.finfo(float).eps*n*np.linalg.norm(reference, np.inf):
            raise ResonanceError("a defective Floquet pole requires a higher-order return derivative")
        upper = self.singular[:r, None]*self.right_h[:r] + gap*u[:r]*metric
        lhs = np.vstack([upper, null*metric])
        right = np.vstack([u[:r] @ (rhs/self.rows[:, None]), correction + null @ diff])
        scales = np.max(abs(lhs), axis=1)
        return np.linalg.solve(lhs/scales[:, None], right/scales[:, None])/self.cols[:, None]


def _decompose(matrix, increment, z, dz):
    n = len(matrix)
    lhs = resolvent(matrix, increment, z, dz)
    magnitude = (abs(increment) + abs(dz)*np.eye(n) if abs(dz) < .5 else
                 abs(matrix) + abs(z)*np.eye(n))
    row = np.max(magnitude, axis=1)
    row[row == 0] = 1.
    magnitude /= row[:, None]
    col = np.max(magnitude, axis=0)
    col[col == 0] = 1.
    balanced = lhs/row[:, None]/col
    u, singular, vh = np.linalg.svd(balanced)
    threshold = 32*np.finfo(float).eps*n*np.linalg.norm(magnitude/col, np.inf)
    return _Resolvent(row, col, balanced, u, singular, vh, int(np.sum(singular > threshold)), threshold)


def bounded_solution(matrix, increment, z, dz, rhs, derivative=None):
    """Solve (zI-Phi)x=b(z), continuing removable semisimple poles analytically."""
    if not len(matrix):
        return rhs.copy()
    space = _decompose(matrix, increment, z, dz)
    if space.rank == len(matrix):
        return np.linalg.solve(space.balanced, rhs/space.rows[:, None])/space.cols[:, None]
    return space.continued(0., rhs, rhs, np.zeros_like(rhs) if derivative is None else derivative())


def pole_parts(matrix, increment, z, dz, rhs, derivative):
    """Residue and finite part of x(z) about a semisimple pole."""
    space = _decompose(matrix, increment, z, dz)
    if space.rank == len(matrix):
        raise ResonanceError("the candidate probe pole is numerically unresolved")
    residue = space.residue(rhs, derivative)
    regular_rhs = rhs-residue
    regular = space.continued(0., regular_rhs, regular_rhs, derivative, compatible=True)
    return residue, regular


def unit_resonances(matrix, increment):
    """Return rank-certified unit-circle eigenspaces in cycles per orbit."""
    found = []
    eps = np.finfo(float).eps
    for mu in np.linalg.eigvals(matrix):
        if abs(abs(mu)-1.) > np.sqrt(eps):
            continue
        phase = np.angle(mu)/(2*np.pi)
        if any(abs((phase-p+.5) % 1.-.5) <= 8*eps for p, _, _ in found):
            continue
        z, dz = clock_factor(phase, 1.)
        space = _decompose(matrix, increment, z, dz)
        if space.rank < len(matrix):
            found.append((phase, z, space))
    return tuple(found)


def propagation(intervals, section_time=None):
    """Compose Phi and Phi-I independently. The off-diagonal exponential is exp(At)-I."""
    n = len(intervals[0].A)
    result, total = np.eye(n), np.zeros((n, n))
    for i, phase in enumerate(intervals):
        block = np.zeros((2*n, 2*n))
        block[:n, :n] = block[:n, n:] = phase.A*phase.duration
        value = expm(block)[:n]
        e, delta = value[:, :n], value[:, n:]
        j, jump = phase.J, phase.jump_increment
        if section_time is not None and i == len(intervals)-1:
            term = np.outer(intervals[0].flow, section_time[0])
            j, jump = j+term, jump+term
        result = j @ (e @ result)
        total = jump + j @ (delta + e @ total)
    return result, total
