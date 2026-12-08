"""Adaptive one- and two-coordinate surveys of outputs and discrete modes."""
from collections import deque
from dataclasses import dataclass
import itertools
import operator

import numpy as np
from .parameters import box_bounds
from .sampling import OrbitSampler


@dataclass(frozen=True)
class SweepCell:
    low: np.ndarray
    high: np.ndarray
    status: str


@dataclass(frozen=True)
class AdaptiveSweep:
    points: np.ndarray
    values: np.ndarray
    modes: tuple
    cells: tuple
    boundaries: tuple


def adaptive_sweep(evaluate, bounds, *, atol, boundary_tol, rtol=0., max_change=np.inf,
                   initial=2, max_points=4096):
    """evaluate(point) -> (scalar or vector, hashable mode). Refine midpoint stencils.

    Changes of sampled mode are bracketed along coordinate lines to boundary_tol in
    physical units. Refine smooth lines when midpoint interpolation error exceeds
    atol+rtol*scale or the output span exceeds max_change (scalar or per-output).
    Unresolved cells identify budget exhaustion. Features between all probes can be missed.
    """
    lo, hi = box_bounds(bounds)
    dim = len(lo)
    initial, max_points = operator.index(initial), operator.index(max_points)
    bt = np.broadcast_to(np.asarray(boundary_tol, float), lo.shape)
    at, rt, change = map(lambda v: np.asarray(v, float), (atol, rtol, max_change))
    if (dim not in (1, 2) or np.any(lo == hi) or initial < 1 or max_points < 3**dim
            or not np.all(np.isfinite(bt) & (bt > 0)) or not np.all(np.isfinite(at) & (at >= 0))
            or not np.all(np.isfinite(rt) & (rt >= 0)) or not np.all(change > 0)):
        raise ValueError("invalid sweep dimensions, resolution, tolerances or budget")
    grid = [np.linspace(a, b, initial+1) for a, b in zip(lo, hi)]
    pending = deque((np.array([grid[j][v] for j, v in enumerate(ij)]),
                     np.array([grid[j][v+1] for j, v in enumerate(ij)]))
                    for ij in itertools.product(range(initial), repeat=dim))
    cache, cells, edges = {}, [], set()
    ny = None
    while pending:
        left, right = pending.popleft()
        mid = left + (right-left)/2
        nodes = [tuple(levels) for levels in zip(left, mid, right)]
        coords = list(itertools.product(*nodes))
        if sum(p not in cache for p in coords) + len(cache) > max_points:
            cells.append(SweepCell(left, right, "unresolved"))
            continue
        for p in coords:
            if p not in cache:
                value, mode = evaluate(np.array(p))
                value = np.atleast_1d(value)
                if ny is None:
                    ny = len(value)
                if value.shape != (ny,) or not ny or not np.isfinite(value).all():
                    raise ValueError("sweep output must have a fixed finite vector shape")
                hash(mode)
                cache[p] = value.copy(), mode
        scores = np.zeros(dim)
        crossed = []
        for axis in range(dim):
            lines = itertools.product(*(range(1) if j == axis else range(3) for j in range(dim)))
            for ix in lines:
                points = [tuple(nodes[j][k if j == axis else ix[j]] for j in range(dim))
                          for k in range(3)]
                ys, modes = zip(*(cache[p] for p in points))
                if len(set(modes)) > 1:
                    for k in (0, 1):
                        if modes[k] != modes[k+1]:
                            crossed.append((points[k], points[k+1]))
                    scores[axis] = max(scores[axis], (right[axis]-left[axis])/bt[axis])
                    continue
                v0, vm, v1 = ys
                error = abs(vm - (v0+v1)/2)
                limit = at + rt*np.max(np.abs(ys), axis=0)
                relative = np.divide(error, limit, out=np.full_like(error, np.inf, dtype=float),
                                     where=limit > 0)
                relative = np.where(error == 0, 0, relative)
                span = np.maximum.reduce([abs(v1-v0), abs(vm-v0), abs(vm-v1)])
                scores[axis] = max(scores[axis], float(np.max(relative)), float(np.max(span/change)))
        axis = int(np.argmax(scores))
        if scores[axis] <= 1:
            cells.append(SweepCell(left, right, "boundary" if crossed else "smooth"))
            edges.update(crossed)
        elif left[axis] < mid[axis] < right[axis]:
            first_end, second_start = right.copy(), left.copy()
            first_end[axis] = second_start[axis] = mid[axis]
            pending.append((left, first_end))
            pending.append((second_start, right))
        else:
            cells.append(SweepCell(left, right, "unresolved"))
    keys = sorted(cache)
    return AdaptiveSweep(np.asarray(keys), np.array([cache[p][0] for p in keys]),
                         tuple(cache[p][1] for p in keys), tuple(cells), tuple(sorted(edges)))


def sweep_periodic(model, names, bounds, *, values=None, **options):
    """Adaptively sweep named coordinates, seeding each point from its nearest solved orbit."""
    indices = [model.parameters.names.index(name) for name in names]
    if len(indices) != len(bounds) or len(set(indices)) != len(indices):
        raise ValueError("supply a separate box interval for each distinct swept parameter")
    point = model.parameters.vector(values)
    sampler = OrbitSampler(model)
    def evaluate(x):
        p = point.copy()
        p[indices] = x
        y, mode, _ = sampler.evaluate(p, len(sampler.ids))
        return y, mode
    return adaptive_sweep(evaluate, bounds, **options)
