"""Local refinement of a smooth saddle-node of periodic orbits."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import root

from ._engine_access import (check_basis, increment_roundoff_scale, independent_guards, initial_vector,
                             state_scales, trial_map)
from .orbit import orbit_map
from .differentiation import PatternChange, central_difference


@dataclass(frozen=True)
class Fold:
    parameter: float
    state: np.ndarray
    direction: np.ndarray
    residual: float
    transversality: float
    curvature: float


def _physical_trial(orbit, sim, vector, section, groups, scale, separate, motion):
    """Off-orbit map on independent timer coordinates for the local fold corrector."""
    n = len(orbit.x0)
    take = np.array([*range(n), *(n+g[0] for g in groups)], int)
    expand = np.arange(n+len(orbit.info["pending"]))
    for j, group in enumerate(groups):
        expand[n+np.array(group)] = n+j
    base = trial_map(orbit, sim, vector[expand], section)
    if not base.coincident_actions and not separate and len(expand) == len(take):
        return base.increment, base.matrix, base.pattern

    def increments(state):
        trial = trial_map(orbit, sim, state[expand], section)
        if (trial.pattern[1:] if separate else trial.pattern) != (base.pattern[1:] if separate else base.pattern):
            raise PatternChange("off-orbit difference changed the delayed action sequence")
        return trial.increment[take]

    # Away from an orbit there is no closed variational itinerary. The nonlinear map advances
    # the shared physical timer once. Its controlled differences give derivatives on this subspace.
    residual = base.increment[take]
    matrix = np.eye(len(vector))
    for j, direction in enumerate(np.diag(scale)):
        column, _ = central_difference(lambda h: increments(vector+h*direction), 0., .001, residual,
                                       1e-5, magnitude_floor=motion)
        matrix[:, j] += column/scale[j]
    return residual, matrix, base.pattern


def saddle_node(orbit, parameter, *, section=None, scales=None, tol=1e-10):
    """Locate F(x,p)=x with a simple +1 multiplier near a supplied periodic orbit.

    parameter is a Parameter with a fresh simulator factory. The corrector evaluates
    the return map away from equilibrium, allowing a seed on either branch. direction is a
    state displacement in physical units. The reported
    transversality is per physical parameter unit and curvature per squared normalized
    state displacement, both projected onto a unit left null vector in scaled coordinates.
    """
    data = orbit_map(orbit, section)
    groups = data.pending_groups
    electrical = len(orbit.x0)
    take = np.array([*range(electrical), *(electrical+g[0] for g in groups)], int)
    start = initial_vector(orbit)[take]
    n = len(start)
    scale = state_scales(orbit)[take] if scales is None else np.asarray(scales, dtype=float)
    if (not n or scale.shape != (n,) or not np.all(np.isfinite(scale)) or np.any(scale <= 0)
            or not np.isfinite(tol) or tol <= 0):
        raise ValueError("need positive state scales, a positive tolerance and at least one state")
    unit = abs(parameter.value) or parameter.step
    if unit is None or not np.isfinite(unit) or unit <= 0:
        raise ValueError("a zero nominal parameter needs a positive step in physical units")
    separate = independent_guards(orbit)
    motion = np.r_[increment_roundoff_scale(orbit), np.full(len(groups), orbit.span)]
    _, _, pattern = _physical_trial(orbit, orbit.sim, start, section, groups, scale, separate, motion)
    eye = np.eye(n)

    def point(x, p):
        sim = parameter.build(p)
        check_basis(orbit, sim)
        residual, matrix, visited = _physical_trial(orbit, sim, x*scale, section, groups, scale, separate, motion)
        if visited != pattern:
            raise PatternChange("fold corrector left the seed orbit's event pattern")
        return residual/scale, matrix * (scale[None, :]/scale[:, None]) - eye

    y = start/scale
    residual, j = point(y, parameter.value)
    if (max(abs(residual)) > max(1e-7, 100*tol) or
            not np.allclose(j+eye, data.matrix*(scale[None, :]/scale[:, None]), rtol=1e-7, atol=1e-10)):
        raise ValueError("fold factory does not reproduce the seed fixed point")
    _, _, vt = np.linalg.svd(j)
    reference = vt[-1]

    def equations(unknown):
        x, p, v = unknown[:n], parameter.value + unit*unknown[n], unknown[n+1:]
        residual, j = point(x, p)
        return np.r_[residual, j @ v, reference @ v - 1]

    solution = root(equations, np.r_[y, 0., reference], options={"xtol": tol, "factor": .2})
    x, p = solution.x[:n], parameter.value + unit*solution.x[n]
    error = float(np.linalg.norm(equations(solution.x), np.inf))
    if not np.isfinite(error) or error > 10*tol:
        raise ValueError(f"fold corrector failed to close the augmented map (residual {error:.3g})")
    residual, j = point(x, p)
    u, singular, vt = np.linalg.svd(j)
    if n > 1 and singular[-2] <= 1e-9 * max(1., singular[0]):
        raise ValueError("fold requires a simple +1 multiplier")
    left, right = u[:, -1], vt[-1]
    if reference @ right < 0:
        right = -right
    param_step = parameter.step if parameter.step is not None else .001*unit
    beta, be = central_difference(lambda v: left @ point(x, v)[0], p, param_step, left @ residual, 1e-5)
    curvature, ce = central_difference(lambda h: left @ point(x+h*right, p)[1] @ right,
                                       0., .001, left @ j @ right, 1e-5)
    if abs(beta) <= be.error or abs(curvature) <= ce.error:
        raise ValueError("transversality or quadratic curvature is unresolved at the +1 multiplier")
    return Fold(float(p), x*scale, right*scale, error, float(beta), float(curvature))
