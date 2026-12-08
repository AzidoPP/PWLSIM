"""Range-study analyses built on the public sweep and statistics interfaces."""

from __future__ import annotations

from dataclasses import dataclass, field
import itertools
import math

import numpy as np
from scipy.optimize import minimize

from pwlx import stats, smallsignal

from .execution import SweepPlan, SweepRecord, SweepResult, SweepRunner
from .parameters import ParameterSpace


def _runner(solve=None, *, runner=None, space=None, measure=None, **options):
    if runner is not None:
        return runner
    if solve is None:
        raise ValueError("supply solve or runner")
    return SweepRunner(solve, space=space, measure=measure, **options)


def _scalar(record, name=None):
    if name is None:
        if not record.quantities:
            raise ValueError("record has no quantities")
        name = next(iter(record.quantities))
    value = record.quantities[name]
    if not np.isscalar(value) or np.iscomplexobj(value):
        raise ValueError(f"quantity {name!r} is not a real scalar")
    return float(value)


@dataclass(frozen=True)
class BandResult:
    parameter: str
    points: np.ndarray
    nominal: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    records: SweepResult
    tolerance_records: tuple[SweepResult, ...]


@dataclass(frozen=True)
class MapResult:
    parameters: tuple[str, str]
    x: np.ndarray
    y: np.ndarray
    values: np.ndarray
    records: SweepResult


@dataclass(frozen=True)
class CornerResult:
    minimum: dict
    maximum: dict
    vertices: tuple[dict, ...]
    evaluations: int
    local_status: str


@dataclass(frozen=True)
class MonteCarloResult:
    points: tuple[dict, ...]
    values: np.ndarray
    mean: float
    mean_interval: np.ndarray
    quantile: float
    quantile_interval: np.ndarray
    records: SweepResult
    seed: int


@dataclass(frozen=True)
class SensitivityRow:
    parameter: str
    derivative: float
    effect: float
    relative_effect: float
    small: bool


@dataclass(frozen=True)
class LimitPoint:
    along: dict
    value: float | None
    low: float | None
    high: float | None
    error: float | None
    status: str


@dataclass(frozen=True)
class LimitResult:
    tracked: str
    along: tuple[str, ...]
    points: tuple[LimitPoint, ...]
    guaranteed: float | None


@dataclass(frozen=True)
class SmallSignalSweep:
    records: SweepResult
    margins: tuple[dict, ...]


@dataclass(frozen=True)
class OptimizationResult:
    point: dict
    value: float
    evaluations: int
    accepted: tuple[dict, ...]
    status: str


def sweep_1d(space, parameter, values=None, *, solve=None, runner=None, measure=None,
             tolerance_space=None, tolerance_points=3, quantity=None, **options):
    """Evaluate a nominal one-dimensional curve and a tolerance envelope."""
    space = space if isinstance(space, ParameterSpace) else ParameterSpace(space)
    p = space.parameter(parameter)
    values = tuple(p.grid() if values is None else values)
    base = space.independent_values()
    nominal_points = [space.resolve({**base, parameter: value}) for value in values]
    run = _runner(solve, runner=runner, space=space, measure=measure, **options)
    nominal = run.run(nominal_points, space=space)
    solved = nominal.records_for(nominal_points)
    if any(r is None or not r.ok for r in solved):
        raise ValueError("nominal sweep contains failed points")
    y = np.asarray([_scalar(r, quantity) for r in solved], float)
    lows, highs = y.copy(), y.copy()
    tolerance_runs = []
    if tolerance_space is not None:
        tolerance_space = (tolerance_space if isinstance(tolerance_space, ParameterSpace)
                           else ParameterSpace(tolerance_space))
        nuisance = [n for n in tolerance_space.independent_names if n != parameter]
        for other in tolerance_space.tolerance_grid(nuisance, points=tolerance_points):
            other = tolerance_space.independent_values(other)
            points = [space.resolve({**base, **other, parameter: value}) for value in values]
            current = run.run(points, space=space)
            tolerance_runs.append(current)
            for i, record in enumerate(current.records_for(points)):
                if record is None or not record.ok:
                    continue
                value = _scalar(record, quantity)
                lows[i], highs[i] = min(lows[i], value), max(highs[i], value)
    return BandResult(parameter, np.asarray(values, float), y, lows, highs, nominal,
                      tuple(tolerance_runs))


def map_2d(space, first, second, first_values=None, second_values=None, *, solve=None,
           runner=None, measure=None, quantity=None, **options):
    """Evaluate a rectangular map in serpentine continuation order."""
    space = space if isinstance(space, ParameterSpace) else ParameterSpace(space)
    first_values = tuple(space.parameter(first).grid() if first_values is None else first_values)
    second_values = tuple(space.parameter(second).grid() if second_values is None else second_values)
    base = space.independent_values()
    points = [space.resolve({**base, first: x, second: y})
              for y in second_values for x in first_values]
    run = _runner(solve, runner=runner, space=space, measure=measure, **options)
    result = run.run(points, space=space)
    values = np.full((len(second_values), len(first_values)), np.nan)
    for index, record in enumerate(result.records_for(points)):
        if record is not None and record.ok:
            values[divmod(index, len(first_values))] = _scalar(record, quantity)
    return MapResult((first, second), np.asarray(first_values), np.asarray(second_values), values, result)


def _vertices(bounds):
    bounds = {name: tuple(map(float, pair)) for name, pair in bounds.items()}
    names = tuple(bounds)
    for choices in itertools.product(*[(lo, hi) for lo, hi in bounds.values()]):
        yield dict(zip(names, choices))


def corner_search(space, bounds, evaluate=None, *, solve=None, measure=None, quantity=None,
                  local=True, tolerance=1e-9, **options):
    """Evaluate all corners, then optionally refine from each extreme corner."""
    space = space if isinstance(space, ParameterSpace) else ParameterSpace(space)
    if evaluate is None:
        run = _runner(solve, space=space, measure=measure, **options)
        def evaluate(point):
            result = run.run([point], space=space)
            if not result.successful:
                raise ValueError(result.failures[0].reason)
            return _scalar(result.successful[0], quantity)
    vertices = tuple(space.resolve(p) for p in _vertices(bounds))
    values = np.asarray([float(evaluate(p)) for p in vertices])
    names = tuple(bounds)
    min_index, max_index = int(np.argmin(values)), int(np.argmax(values))
    candidates = [(vertices[min_index], values[min_index], "corner"),
                  (vertices[max_index], values[max_index], "corner")]
    status = "corners"
    if local and len(names):
        bounds_array = np.asarray([bounds[n] for n in names], float)
        for sign, index in ((1, min_index), (-1, max_index)):
            start = np.asarray([vertices[index][n] for n in names])
            def objective(unit):
                point = bounds_array[:, 0] + np.asarray(unit) * (bounds_array[:, 1]-bounds_array[:, 0])
                value = float(evaluate(space.resolve(dict(zip(names, point)))))
                return sign * value
            try:
                scaled = np.divide(start-bounds_array[:, 0], bounds_array[:, 1]-bounds_array[:, 0],
                                   out=np.full(len(names), .5), where=np.diff(bounds_array, axis=1)[:, 0] != 0)
                trial = minimize(objective, scaled, method="Nelder-Mead",
                                 bounds=[(0., 1.)]*len(names), options={"xatol": tolerance, "fatol": tolerance})
                point = bounds_array[:, 0] + trial.x*(bounds_array[:, 1]-bounds_array[:, 0])
                value = float(evaluate(space.resolve(dict(zip(names, point)))))
                candidates[0 if sign == 1 else 1] = (space.resolve(dict(zip(names, point))), value, "local")
                status = "corners+local"
            except (ValueError, FloatingPointError):
                status = "corners+local-failed"
    return CornerResult(candidates[0][0], candidates[1][0], vertices,
                        len(vertices), status)


def monte_carlo(space, count, *, solve=None, runner=None, measure=None, quantity=None,
                seed=0, method="mc", confidence=.95, quantile=.5, **options):
    """Run a reproducible tolerance sample and report mean/quantile intervals."""
    space = space if isinstance(space, ParameterSpace) else ParameterSpace(space)
    points = tuple(space.sample(count, seed=seed, method=method))
    run = _runner(solve, runner=runner, space=space, measure=measure, **options)
    result = run.run(points, space=space)
    # values[i] belongs to points[i]; a failed sample is NaN and does not enter the statistics
    values = np.asarray([_scalar(r, quantity) if r is not None and r.ok else np.nan
                         for r in result.records_for(points)], float)
    solved = values[~np.isnan(values)]
    if len(solved) < 2:
        raise ValueError("Monte Carlo needs at least two successful samples")
    mean_interval = stats.replicate_interval(solved, confidence)
    quantile_interval = stats.bootstrap_quantile(solved, quantile, seed=seed, confidence=confidence)
    return MonteCarloResult(points, values, float(solved.mean()), mean_interval,
                            float(np.quantile(solved, quantile)), quantile_interval, result, int(seed))


def sensitivity(space, solve=None, *, runner=None, measure=None, quantity=None, values=None,
                relative_step=1e-3, small_threshold=.01, **options):
    """Finite-difference effect sizes in physical parameter units."""
    space = space if isinstance(space, ParameterSpace) else ParameterSpace(space)
    given = {} if values is None else dict(values)
    base = space.resolve(given)
    # coupled entries the caller fixed stay fixed; the others are re-derived at every perturbed point
    free = {**space.independent_values(), **given}
    run = _runner(solve, runner=runner, space=space, measure=measure, **options)
    center = run.run([base], space=space).successful
    if not center:
        raise ValueError("nominal point failed")
    y0 = _scalar(center[0], quantity)
    rows = []
    for p in space.parameters:
        span = 0.5 * (p.range[1]-p.range[0]) if p.range is not None else abs(p.value)
        h = relative_step * max(abs(p.value), abs(span), p.scale)
        if h == 0:
            h = relative_step
        plus = space.resolve({**free, p.name: base[p.name]+h})
        minus = space.resolve({**free, p.name: base[p.name]-h})
        results = run.run([plus, minus], space=space)
        solved = results.records_for([plus, minus])
        if any(r is None or not r.ok for r in solved):
            rows.append(SensitivityRow(p.name, math.nan, math.nan, math.nan, False))
            continue
        derivative = (_scalar(solved[0], quantity)-_scalar(solved[1], quantity))/(2*h)
        effect = derivative * (p.range[1]-p.range[0])/2 if p.range is not None else derivative*h
        relative = abs(effect)/max(abs(y0), np.finfo(float).tiny)
        rows.append(SensitivityRow(p.name, float(derivative), float(effect), float(relative),
                                   bool(relative < small_threshold)))
    return tuple(rows)


def track_limit(space, tracked, along, bounds, criterion, *, solve=None, runner=None,
                measure=None, quantity=None, count=11, tolerance=1e-6, max_iter=60, **options):
    """Find criterion=0 brackets for a tracked parameter over an along-grid."""
    space = space if isinstance(space, ParameterSpace) else ParameterSpace(space)
    if isinstance(along, str):
        along = (along,)
    along = tuple(along)
    if not along:
        along = ()
    base = space.independent_values()
    along_spec = options.pop("along_values", {})
    along_values = [space.parameter(name).grid() if name not in along_spec
                    else along_spec[name] for name in along]
    if len(along) == 1:
        along_points = [{along[0]: value} for value in along_values[0]]
    else:
        along_points = [dict(zip(along, values)) for values in itertools.product(*along_values)]
    run = _runner(solve, runner=runner, space=space, measure=measure, **options)
    found = []
    cache = {}
    def f(point):
        key = tuple(sorted(point.items()))
        if key in cache:
            return cache[key]
        record = run.run([space.resolve(point)], space=space).successful
        if not record:
            raise ValueError("criterion point failed")
        value = criterion(record[0].result if record[0].result is not None else record[0].quantities,
                          record[0].point)
        cache[key] = float(value)
        return cache[key]
    for along_point in along_points:
        lo_bound, hi_bound = map(float, bounds)
        low = {**base, **along_point, tracked: lo_bound}
        high = {**base, **along_point, tracked: hi_bound}
        try:
            flo, fhi = f(low), f(high)
        except ValueError:
            found.append(LimitPoint(along_point, None, None, None, None, "failed"))
            continue
        if flo == 0:
            found.append(LimitPoint(along_point, lo_bound, lo_bound, lo_bound, 0., "exact"))
            continue
        if fhi == 0:
            found.append(LimitPoint(along_point, hi_bound, hi_bound, hi_bound, 0., "exact"))
            continue
        if flo * fhi > 0:
            found.append(LimitPoint(along_point, None, lo_bound, hi_bound, None, "unbracketed"))
            continue
        for _ in range(max_iter):
            mid_value = (lo_bound+hi_bound)/2
            if abs(hi_bound-lo_bound) <= tolerance:
                break
            mid = {**base, **along_point, tracked: mid_value}
            fm = f(mid)
            if flo * fm <= 0:
                hi_bound, fhi = mid_value, fm
            else:
                lo_bound, flo = mid_value, fm
        value = (lo_bound+hi_bound)/2
        found.append(LimitPoint(along_point, value, lo_bound, hi_bound,
                                abs(hi_bound-lo_bound)/2, "bracketed"))
    finite = [p.value for p in found if p.value is not None and np.isfinite(p.value)]
    return LimitResult(tracked, along, tuple(found), min(finite) if finite else None)


def small_signal_sweep(space, solve, *, analyser=None, runner=None, measure=None, **options):
    """Sweep a caller-supplied public small-signal analysis.

    ``analyser`` receives the solved result and returns a mapping.  When omitted,
    the callback's result is measured directly.  This keeps the service usable
    with ``pwlx.smallsignal.margins`` and with application-specific port setup.
    """
    if analyser is None:
        analyser = lambda result, point: result
    run = _runner(solve, runner=runner, space=space, measure=lambda result, point: analyser(result, point), **options)
    result = run.run(space=space)
    return SmallSignalSweep(result, tuple(r.quantities for r in result.successful))


def loop_margin_analyser(loop, frequencies):
    """Build an analyser around the public ``pwlx.smallsignal.margins`` call."""
    def analyse(result, point):
        response = loop(result, point)
        return dict(smallsignal.margins(frequencies, response))
    return analyse


def optimize(space, objective, *, solve=None, runner=None, measure=None, quantity=None,
             bounds=None, seed=None, gain_fraction=0., max_iter=80, **options):
    """Bounded derivative-free search with an explicit accepted-step rule."""
    space = space if isinstance(space, ParameterSpace) else ParameterSpace(space)
    names = tuple(bounds or space.independent_names)
    box = np.asarray([bounds[n] if bounds else space.parameter(n).range for n in names], float)
    if np.any(~np.isfinite(box)) or np.any(box[:, 0] > box[:, 1]):
        raise ValueError("optimizer bounds must be finite ordered pairs")
    base = space.independent_values()
    run = _runner(solve, runner=runner, space=space, measure=measure, **options)
    accepted = []
    cache = {}
    def evaluate(x):
        key = tuple(map(float, x))
        if key not in cache:
            point = space.resolve({**base, **dict(zip(names, x))})
            record = run.run([point], space=space).successful
            if not record:
                raise ValueError("optimizer point failed")
            cache[key] = float(objective(record[0].result, point) if objective else _scalar(record[0], quantity))
        return cache[key]
    nominal = space.resolve(base)
    start = np.asarray([nominal[n] for n in names], float)
    start = np.maximum(box[:, 0], np.minimum(box[:, 1], start))
    best = evaluate(start)
    accepted.append(space.resolve({**base, **dict(zip(names, start))}))
    def fun(x):
        nonlocal best
        x = np.maximum(box[:, 0], np.minimum(box[:, 1], x))
        value = evaluate(x)
        gain = (best-value)/max(abs(best), np.finfo(float).tiny)
        if gain >= gain_fraction:
            best = value
            accepted.append(space.resolve({**base, **dict(zip(names, x))}))
        return value
    trial = minimize(fun, start, method="Nelder-Mead", bounds=[tuple(row) for row in box],
                     options={"maxiter": int(max_iter), "xatol": 1e-9, "fatol": 1e-12})
    point = space.resolve({**base, **dict(zip(names, trial.x))})
    return OptimizationResult(point, float(best), len(cache), tuple(accepted), trial.message)


def text_report(result, *, quantity=None):
    """Return a compact plain-text report suitable for a terminal or log."""
    rows = ["point_id,status,duration_s,quantities"]
    for record in result.records:
        values = record.quantities if quantity is None else {quantity: record.quantities.get(quantity)}
        rows.append(f"{record.point_id},{record.status},{record.duration_s:.9g},"
                    f"{values!r}")
    rows.append(f"solves={result.solves} failures={len(result.failures)} "
                f"boundaries={len(result.boundaries)} folds={len(result.folds)}")
    return "\n".join(rows)


__all__ = ["BandResult", "CornerResult", "LimitPoint", "LimitResult", "MapResult",
           "MonteCarloResult", "OptimizationResult", "SensitivityRow", "SmallSignalSweep",
           "corner_search", "loop_margin_analyser", "map_2d", "monte_carlo", "optimize",
           "sensitivity", "small_signal_sweep", "sweep_1d", "text_report", "track_limit"]
