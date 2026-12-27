"""Continuation-aware execution of ordered parameter points."""

from __future__ import annotations

from dataclasses import dataclass, field
import copy
import inspect
import math
import os
import time
from collections.abc import Mapping, Sequence

import numpy as np
from pwlsim import RunState

from pwlx import stats

from .parameters import ParameterSpace
from .store import ResultStore, canonical_point


def _point_distance(a, b, names):
    values = []
    for name in names:
        try:
            values.append(float(a[name]) - float(b[name]))
        except (KeyError, TypeError, ValueError):
            return math.inf
    return float(np.linalg.norm(values))


def _point_key(point):
    return canonical_point(point)[0]


def order_points(points, *, names=None):
    """Order points by a nearest-neighbour serpentine traversal.

    One-dimensional sweeps are monotone.  Rectangular grids use alternating
    rows, which keeps adjacent points close and makes a periodic warm start
    useful without assuming anything about the circuit.
    """
    points = [dict(p) for p in points]
    if not points:
        return []
    names = tuple(names or sorted(points[0]))
    if len(names) == 1:
        return sorted(points, key=lambda p: (float(p[names[0]]), _point_key(p)))
    axes = []
    for name in names:
        values = sorted({p[name] for p in points})
        axes.append(values)
    if len(points) == math.prod(map(len, axes)):
        grouped = {}
        for point in points:
            key = tuple(point[name] for name in names[:-1])
            grouped.setdefault(key, []).append(point)
        ordered = []
        for i, key in enumerate(sorted(grouped)):
            row = sorted(grouped[key], key=lambda p: (p[names[-1]], _point_key(p)))
            if i % 2:
                row.reverse()
            ordered.extend(row)
        return ordered
    remaining = points[:]
    current = min(remaining, key=lambda p: tuple(float(p[name]) for name in names))
    ordered = [current]
    remaining.remove(current)
    while remaining:
        current = min(remaining, key=lambda p: (_point_distance(current, p, names),
                                                tuple(float(p[name]) for name in names)))
        ordered.append(current)
        remaining.remove(current)
    return ordered


def _copy_warm(value):
    if value is None:
        return None
    try:
        return copy.deepcopy(value)
    except Exception:
        return value


def _predict(a, b):
    """Extrapolate a warm-state object when it is numeric and shape-compatible."""
    if a is None or b is None:
        return None
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and a.shape == b.shape:
        return b + (b - a)
    if isinstance(a, RunState) and isinstance(b, RunState) and a.names == b.names:
        return b.replace(x=b.x + (b.x - a.x))
    if isinstance(a, Mapping) and isinstance(b, Mapping) and set(a) == set(b):
        result = dict(b)
        for key in result:
            result[key] = _predict(a[key], b[key])
            if result[key] is None:
                result[key] = _copy_warm(b[key])
        return result
    if isinstance(a, (int, float, np.number)) and isinstance(b, (int, float, np.number)):
        return b + (b - a)
    return _copy_warm(b)


@dataclass(frozen=True)
class ContinuationPolicy:
    max_refinements: int = 8
    boundary_tolerance: float = 0.0
    minimum_step: float = 0.0
    retry_cold: bool = True
    detect_folds: bool = True

    def __post_init__(self):
        if self.max_refinements < 0 or self.boundary_tolerance < 0 or self.minimum_step < 0:
            raise ValueError("continuation limits must be nonnegative")


@dataclass
class SweepRecord:
    point: dict
    status: str = "success"
    quantities: dict = field(default_factory=dict)
    result: object = None
    warm: object = None
    mode: object = None
    reason: str | None = None
    duration_s: float = 0.0
    warm_from: str | None = None
    provenance: str = ""
    requested: bool = True
    attempt: int = 1
    lane: int | None = None
    parameter_kinds: dict = field(default_factory=dict)
    units: dict = field(default_factory=dict)

    @property
    def point_id(self):
        return _point_key(self.point)

    @property
    def ok(self):
        return self.status in ("success", "boundary")


@dataclass(frozen=True)
class ModeBoundary:
    low: dict
    high: dict
    low_mode: object
    high_mode: object
    width: float


@dataclass(frozen=True)
class Fold:
    low: dict
    high: dict
    output_low: float
    output_high: float
    bracket_width: float
    point: dict | None = None
    error: float | None = None


@dataclass
class SweepResult:
    records: list[SweepRecord]
    requested: tuple[dict, ...]
    boundaries: list[ModeBoundary] = field(default_factory=list)
    folds: list[Fold] = field(default_factory=list)
    elapsed_s: float = 0.0

    @property
    def failures(self):
        return [r for r in self.records if r.status == "failed"]

    @property
    def successful(self):
        """Successful requested records in solve order (the runner reorders points; see ``records_for``)."""
        return [r for r in self.records if r.ok and r.requested]

    def records_for(self, points):
        """Final requested record of each point, in the order of ``points`` (None if it was not run).

        The runner solves in continuation order, not in request order; analyses that pair results with
        their inputs must look them up by point, never by position in ``successful``.
        """
        final = self.by_point()
        return [final.get(_point_key(p)) for p in points]

    @property
    def solves(self):
        return len(self.records)

    def values(self, name=None):
        rows = [r for r in self.successful]
        if name is None:
            return [r.quantities for r in rows]
        return np.asarray([r.quantities[name] for r in rows])

    def by_point(self):
        return {r.point_id: r for r in self.records if r.requested}

    def export_csv(self, path):
        store = ResultStore(":memory:")
        try:
            for record in self.records:
                store.save(record)
            return store.export_csv(path)
        finally:
            store.close()


@dataclass(frozen=True)
class SweepPlan:
    space: ParameterSpace
    points: tuple[dict, ...]
    outputs: tuple[str, ...] = ()
    provenance: str = ""

    @classmethod
    def grid(cls, space, names=None, *, outputs=(), provenance=""):
        space = space if isinstance(space, ParameterSpace) else ParameterSpace(space)
        return cls(space, tuple(space.grid(names)), tuple(outputs), str(provenance))

    @classmethod
    def points_from(cls, space, points, *, outputs=(), provenance=""):
        space = space if isinstance(space, ParameterSpace) else ParameterSpace(space)
        return cls(space, tuple(space.resolve(p) for p in points), tuple(outputs), str(provenance))


class SweepFailure(RuntimeError):
    """Exception carrying a failed point when a caller requests strict mode."""

    def __init__(self, record):
        self.record = record
        super().__init__(f"sweep point {record.point_id} failed: {record.reason}")


def _call_with_context(function, point, *, warm=None, predictor=None):
    try:
        signature = inspect.signature(function)
    except (TypeError, ValueError):
        return function(point)
    parameters = signature.parameters
    accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters.values())
    kwargs = {}
    if accepts_kwargs or "warm" in parameters:
        kwargs["warm"] = warm
    if accepts_kwargs or "predictor" in parameters:
        kwargs["predictor"] = predictor
    if kwargs:
        return function(point, **kwargs)
    return function(point)


def _normalise_output(output):
    result, warm, mode, quantities = output, None, None, None
    if isinstance(output, SolveOutput):
        return output.result, output.warm, output.mode, output.quantities
    if isinstance(output, Mapping) and ("result" in output or "quantities" in output):
        result = output.get("result")
        warm = output.get("warm")
        mode = output.get("mode")
        quantities = output.get("quantities")
    elif isinstance(output, tuple) and len(output) == 2:
        result, warm = output
    return result, warm, mode, quantities


@dataclass(frozen=True)
class SolveOutput:
    result: object
    warm: object = None
    mode: object = None
    quantities: object = None


def _default_mode(result):
    if result is None:
        return None
    mode = getattr(result, "mode", None)
    if mode is not None:
        return mode
    try:
        return stats.event_signature(result)
    except Exception:
        events = getattr(result, "events", None)
        if events is not None:
            return tuple((getattr(item, "kind", None), getattr(item, "t", None))
                         for item in events)
    return None


def _default_warm(result):
    if result is None:
        return None
    try:
        return stats.warm_start(result)
    except Exception:
        return None


class SweepRunner:
    """Run an ordered sweep with warm starts, prediction and boundary refinement."""

    def __init__(self, solve, *, measure=None, mode=None, warm_start=None,
                 space=None, policy=None, provenance="", store=None):
        if not callable(solve):
            if callable(getattr(solve, "solve", None)):
                model = solve
                solve = model.solve
                if measure is None and callable(getattr(model, "measure", None)):
                    measure = lambda result, point: dict(zip(model.measures, model.measure(result)))
            else:
                raise TypeError("solve must be callable or expose solve(point, warm=...)")
        self.solve = solve
        self.measure = measure
        self.mode = mode
        self.warm_start = warm_start or _default_warm
        self.space = space
        self.policy = policy or ContinuationPolicy()
        self.provenance = str(provenance)
        self.store = store

    def _measure(self, result, point, quantities):
        if quantities is None:
            quantities = self.measure(result, point) if self.measure is not None else result
        if isinstance(quantities, Mapping):
            return dict(quantities)
        if np.isscalar(quantities):
            return {"value": quantities}
        array = np.asarray(quantities)
        if array.ndim == 1:
            return {f"value_{i}": value for i, value in enumerate(array)}
        return {"value": quantities}

    def _attempt(self, point, warm, predictor, *, requested, lane, attempt, kinds, units, warm_from):
        t0 = time.perf_counter()
        try:
            output = _call_with_context(self.solve, point, warm=warm, predictor=predictor)
            result, returned_warm, mode, quantities = _normalise_output(output)
            quantities = self._measure(result, point, quantities)
            if mode is None:
                mode = self.mode(result, point) if self.mode is not None else _default_mode(result)
            if returned_warm is None:
                returned_warm = self.warm_start(result)
            record = SweepRecord(dict(point), "success", quantities, result, _copy_warm(returned_warm),
                                 mode, None, time.perf_counter()-t0, warm_from, self.provenance,
                                 requested, attempt, lane, kinds, units)
        except Exception as exc:  # one bad point must not discard the sweep
            record = SweepRecord(dict(point), "failed", {}, None, None, None,
                                 f"{type(exc).__name__}: {exc}", time.perf_counter()-t0,
                                 warm_from, self.provenance, requested, attempt, lane, kinds, units)
        if self.store is not None:
            self.store.save(record, lane=lane, attempt=attempt)
        return record

    def _refine_boundary(self, low, high, *, lane, kinds, units, records, cache):
        if low.mode is None or high.mode is None or low.mode == high.mode:
            return None
        a, b = low, high
        for _ in range(self.policy.max_refinements):
            distance = _point_distance(a.point, b.point, tuple(a.point))
            if distance <= self.policy.boundary_tolerance or distance <= self.policy.minimum_step:
                break
            midpoint = {name: (float(a.point[name]) + float(b.point[name]))/2
                         for name in a.point}
            key = _point_key(midpoint)
            if key in cache:
                probe = cache[key]
            else:
                probe = self._attempt(midpoint, a.warm, _predict(a.warm, b.warm), requested=False,
                                      lane=lane, attempt=1, kinds=kinds, units=units,
                                      warm_from=a.point_id)
                cache[key] = probe
                records.append(probe)
            if probe.status != "success":
                b = probe
                continue
            if probe.mode == a.mode:
                a = probe
            else:
                b = probe
        return ModeBoundary(dict(a.point), dict(b.point), a.mode, b.mode,
                            _point_distance(a.point, b.point, tuple(a.point)))

    @staticmethod
    def _scalar_output(record):
        if record.status != "success" or not record.quantities:
            return None
        value = next(iter(record.quantities.values()))
        return float(np.real(value)) if np.isscalar(value) and np.isreal(value) else None

    def _refine_fold(self, before, low, high, *, lane, kinds, units, records, cache):
        """Bisect a detected turn while retaining every probe as a record."""
        y_before = self._scalar_output(before)
        y_low = self._scalar_output(low)
        y_high = self._scalar_output(high)
        if None in (y_before, y_low, y_high):
            return None
        direction = np.sign(y_low-y_before)
        if direction == 0:
            return None
        left, right = low, high
        best = low if abs(y_low-y_high) < abs(y_low-y_before) else high
        for _ in range(self.policy.max_refinements):
            midpoint = {name: (float(left.point[name])+float(right.point[name]))/2
                        for name in left.point}
            key = _point_key(midpoint)
            probe = cache.get(key)
            if probe is None:
                probe = self._attempt(midpoint, left.warm, _predict(left.warm, right.warm),
                                      requested=False, lane=lane, attempt=1, kinds=kinds,
                                      units=units, warm_from=left.point_id)
                cache[key] = probe
                records.append(probe)
            if probe.status != "success":
                break
            y_mid = self._scalar_output(probe)
            if y_mid is None:
                break
            if abs(y_mid-max(y_low, y_high)) < abs(self._scalar_output(best)-max(y_low, y_high)):
                best = probe
            if np.sign(y_mid-y_low) == direction:
                left, y_low = probe, y_mid
            else:
                right, y_high = probe, y_mid
            if _point_distance(left.point, right.point, tuple(left.point)) <= self.policy.minimum_step:
                break
        width = _point_distance(left.point, right.point, tuple(left.point))
        point = dict(best.point)
        return Fold(dict(left.point), dict(right.point), self._scalar_output(left),
                    self._scalar_output(right), width, point, width/2)

    def run(self, points=None, *, plan=None, space=None, lane=0, lanes=1,
            resume=True, retry_failed=False, strict=False):
        if plan is not None:
            if points is not None:
                raise ValueError("supply points or plan, not both")
            points = plan.points
            space = plan.space
            if not self.provenance:
                self.provenance = plan.provenance
        if points is None:
            space = space or self.space
            if space is None:
                raise ValueError("supply points or a ParameterSpace")
            points = space.grid()
        if not isinstance(lane, (int, np.integer)) or not isinstance(lanes, (int, np.integer)):
            raise ValueError("lane and lanes must be integers")
        lane, lanes = int(lane), int(lanes)
        if lanes < 1 or lane < 0 or lane >= lanes:
            raise ValueError("lane must satisfy 0 <= lane < lanes")
        if space is not None and not isinstance(space, ParameterSpace):
            space = ParameterSpace(space)
        resolved = [space.resolve(p) if space is not None else dict(p) for p in points]
        selected = [p for i, p in enumerate(resolved) if i % lanes == lane]
        ordered = order_points(selected, names=(space.independent_names if space else None))
        kinds = space.kinds if space else {}
        units = space.units if space else {}
        records, boundaries, folds = [], [], []
        cache = {}
        successful = []
        start = time.perf_counter()
        for target in ordered:
            key = _point_key(target)
            existing = cache.get(key)
            if existing is None and resume and self.store is not None:
                state = self.store.status(target)
                if state is not None and (state["status"] in ("success", "boundary") or
                                          (state["status"] == "failed" and not retry_failed)):
                    existing = SweepRecord(target, state["status"], self.store.quantities(target),
                                           None, None, _restore_mode(state["mode_json"]),
                                           state["reason"], state["duration_s"], state["warm_from"],
                                           state["provenance"], bool(state["requested"]),
                                           state["attempt"], state["lane"], kinds, units)
                    cache[key] = existing
            if existing is not None:
                records.append(existing)
                if existing.ok:
                    successful.append(existing)
                continue
            previous = successful[-1] if successful else None
            prior_prior = successful[-2] if len(successful) > 1 else None
            warm = previous.warm if previous is not None else None
            predictor = (_predict(prior_prior.warm, previous.warm)
                         if prior_prior is not None and previous is not None else warm)
            warm_from = previous.point_id if previous is not None else None
            target_record = self._attempt(target, warm, predictor, requested=True, lane=lane,
                                          attempt=1, kinds=kinds, units=units, warm_from=warm_from)
            records.append(target_record)
            cache[key] = target_record
            if target_record.status == "failed" and previous is not None:
                current = previous
                for attempt in range(1, self.policy.max_refinements + 1):
                    distance = _point_distance(current.point, target, tuple(target))
                    if distance <= self.policy.minimum_step:
                        break
                    midpoint = {name: (float(current.point[name]) + float(target[name]))/2
                                 for name in target}
                    midkey = _point_key(midpoint)
                    probe = cache.get(midkey)
                    if probe is None:
                        probe = self._attempt(midpoint, current.warm, _predict(current.warm, predictor),
                                              requested=False, lane=lane, attempt=attempt,
                                              kinds=kinds, units=units, warm_from=current.point_id)
                        cache[midkey] = probe
                        records.append(probe)
                    if probe.status == "success":
                        current = probe
                        if _point_distance(current.point, target, tuple(target)) <= self.policy.minimum_step:
                            break
                        target_record = self._attempt(target, current.warm, _predict(current.warm, predictor),
                                                      requested=True, lane=lane, attempt=attempt+1,
                                                      kinds=kinds, units=units, warm_from=current.point_id)
                        records.append(target_record)
                        cache[key] = target_record
                        if target_record.status == "success":
                            break
                    else:
                        break
            if target_record.status == "failed" and self.policy.retry_cold:
                cold = self._attempt(target, None, None, requested=True, lane=lane,
                                     attempt=target_record.attempt + 1, kinds=kinds, units=units,
                                     warm_from=None)
                records.append(cold)
                cache[key] = cold
                target_record = cold
            if target_record.status != "success":
                if strict:
                    raise SweepFailure(target_record)
                continue
            if previous is not None and previous.mode != target_record.mode:
                boundary = self._refine_boundary(previous, target_record, lane=lane, kinds=kinds,
                                                  units=units, records=records, cache=cache)
                if boundary is not None:
                    boundaries.append(boundary)
            if self.policy.detect_folds and len(successful) >= 2:
                a, b = successful[-2], previous
                ya, yb, yc = self._scalar_output(a), self._scalar_output(b), self._scalar_output(target_record)
                if ya is not None and yb is not None and yc is not None:
                    first = yb - ya
                    second = yc - yb
                    if first and second and first * second < 0:
                        fold = self._refine_fold(a, previous, target_record, lane=lane, kinds=kinds,
                                                 units=units, records=records, cache=cache)
                        if fold is not None:
                            folds.append(fold)
            successful.append(target_record)
        return SweepResult(records, tuple(resolved), boundaries, folds, time.perf_counter()-start)


def _restore_mode(encoded):
    if not encoded:
        return None
    import json
    return json.loads(encoded)


def run_sweep(solve, points=None, *, space=None, measure=None, **options):
    """Compact functional entry point for :class:`SweepRunner`."""
    return SweepRunner(solve, measure=measure, space=space, **options).run(points, space=space)


def available_memory_gb():
    """Return physical free memory when the host exposes it, else ``inf``."""
    try:
        if os.name == "nt":
            import ctypes
            class Status(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("memory_load", ctypes.c_ulong),
                            ("total", ctypes.c_ulonglong), ("available", ctypes.c_ulonglong),
                            ("total_page", ctypes.c_ulonglong), ("available_page", ctypes.c_ulonglong),
                            ("total_virtual", ctypes.c_ulonglong),
                            ("available_virtual", ctypes.c_ulonglong),
                            ("available_extended", ctypes.c_ulonglong)]
            status = Status()
            status.length = ctypes.sizeof(Status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return status.available / 1024**3
        page = os.sysconf("SC_PAGE_SIZE")
        available = os.sysconf("SC_AVPHYS_PAGES")
        return available * page / 1024**3
    except (AttributeError, OSError, ValueError):
        return math.inf


def _lane_task(payload):
    runner, points, space, lane, lanes, store_path = payload
    if store_path:
        with ResultStore(store_path, provenance=runner.provenance) as store:
            runner.store = store
            return runner.run(points, space=space, lane=lane, lanes=lanes)
    runner.store = None
    return runner.run(points, space=space, lane=lane, lanes=lanes)


def run_lanes(runner, points, *, space=None, lanes=1, workers=None, store_paths=None,
              memory_guard_gb=3.0):
    """Execute independent lanes in a process pool with a physical-memory guard."""
    lanes = int(lanes)
    if lanes < 1:
        raise ValueError("lanes must be positive")
    if lanes == 1:
        return [runner.run(points, space=space, lane=0, lanes=1)]
    available = available_memory_gb()
    if available < float(memory_guard_gb):
        raise MemoryError(f"parallel sweep requires at least {memory_guard_gb:g} GB free, "
                          f"only {available:.3g} GB is available")
    if store_paths is not None and len(store_paths) != lanes:
        raise ValueError("store_paths must contain one path per lane")
    workers = lanes if workers is None else max(1, min(int(workers), lanes))
    worker_runner = copy.copy(runner)
    worker_runner.store = None
    payloads = [(worker_runner, list(points), space, lane, lanes,
                  None if store_paths is None else str(store_paths[lane]))
                for lane in range(lanes)]
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        return list(pool.map(_lane_task, payloads))


__all__ = ["ContinuationPolicy", "Fold", "ModeBoundary", "SolveOutput", "SweepFailure",
           "SweepPlan", "SweepRecord", "SweepResult", "SweepRunner", "available_memory_gb",
           "order_points", "run_lanes", "run_sweep"]
