"""Return-map coordinates and the choice of Floquet linearization."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import null_space

from ._engine_access import (check_mode_borders, check_resting_pairs, check_unfired_thresholds, coordinate_names,
                             homogeneous_model, independent_guards, replay)


@dataclass
class OrbitMap:
    matrix: np.ndarray
    period: float
    names: tuple
    tangent: np.ndarray | None
    pending_groups: tuple
    method: str
    state_change: np.ndarray
    map_increment: np.ndarray | None


def orbit_map(orbit, section=None):
    point = replay(orbit, section)
    check_unfired_thresholds(orbit, ())
    check_mode_borders(orbit, ())
    check_resting_pairs(orbit, ())
    normal, matrix = point.normal, point.matrix
    groups = tuple((i,) for i in range(len(orbit.info["pending"])))
    method = "engine return map"
    independent = independent_guards(orbit)
    near_one = np.any(abs(np.linalg.eigvals(matrix)-1) < 64*np.sqrt(np.finfo(float).eps))
    increment = None
    if point.coincident_actions or independent or near_one:
        # The engine can apply one combined flow difference for each of two simultaneous
        # delayed gate actions. A public shared-edge saltation would apply it once.
        model = homogeneous_model(orbit, section)
        sampled = model.sampled()
        if point.coincident_actions or independent:
            matrix, groups = sampled.A, model.pending_groups
            increment = sampled.map_increment
            method = "shared-edge variational map" if point.coincident_actions else "simultaneous-event variational map"
            if normal is not None:
                normal = np.r_[normal[:len(orbit.x0)], np.zeros(len(groups))]
        elif np.allclose(matrix, sampled.A, rtol=1e-10, atol=1e-13):
            increment = sampled.map_increment
            method = "engine return map with centered increment"
    tangent = null_space(normal[None, :]) if normal is not None else None
    n = len(orbit.x0)
    take = [*range(n), *(n+group[0] for group in groups)]
    return OrbitMap(matrix, point.period, coordinate_names(orbit, groups), tangent, groups, method,
                    point.increment[take], increment)
