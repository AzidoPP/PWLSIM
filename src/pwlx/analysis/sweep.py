"""Thin multi-step and Monte Carlo wrappers for analyses."""

from __future__ import annotations

from dataclasses import dataclass, field
import itertools
import math

import numpy as np


@dataclass
class SweepResult:
    points: tuple[dict, ...]
    results: tuple
    scalars: dict[str, np.ndarray] = field(default_factory=dict)
    waveforms: tuple[dict, ...] = ()
    failures: tuple[tuple[int, str], ...] = ()

    def require_complete(self):
        if self.failures:
            raise RuntimeError("sweep contains failures: " + "; ".join(f"{i}: {e}" for i, e in self.failures))
        return self


def _call(analyse, point):
    try:
        return analyse(point)
    except TypeError as first:
        try:
            return analyse(**point)
        except TypeError:
            raise first


def _extract(result, measure):
    if measure is None:
        return None
    if callable(measure):
        return measure(result)
    if hasattr(result, "scalars") and measure in result.scalars:
        return result.scalars[measure]
    if hasattr(result, "avg"):
        return result.avg(measure)
    raise ValueError(f"cannot measure {measure!r} from analysis result")


def multi_step(analyse, cases, *, measures=None, continue_on_error=True):
    """Evaluate an analysis at named parameter points.

    ``cases`` may be an iterable of mappings or a mapping of parameter names
    to value sequences, in which case a Cartesian product is evaluated.
    """
    if isinstance(cases, dict):
        names = tuple(cases)
        points = tuple(dict(zip(names, values)) for values in itertools.product(*(cases[n] for n in names)))
    else:
        points = tuple(dict(point) for point in cases)
    results, failures, waveforms = [], [], []
    scalar_rows = {str(name): [] for name in (dict(measures or {}) if isinstance(measures, dict) else (measures,) if measures else ())}
    for index, point in enumerate(points):
        try:
            result = _call(analyse, point)
            results.append(result)
            waveforms.append(getattr(result, "waveforms", {}))
            if isinstance(measures, dict):
                for name, measure in measures.items():
                    scalar_rows[str(name)].append(_extract(result, measure))
            elif measures is not None:
                scalar_rows[str(measures)].append(_extract(result, measures))
        except Exception as error:
            if not continue_on_error:
                raise
            failures.append((index, f"{type(error).__name__}: {error}"))
            results.append(None)
            waveforms.append({})
            for row in scalar_rows.values():
                row.append(math.nan)
    return SweepResult(points, tuple(results), {name: np.asarray(row) for name, row in scalar_rows.items()},
                       tuple(waveforms), tuple(failures))


def _sample_value(spec, rng):
    if callable(spec):
        return spec(rng)
    if isinstance(spec, dict):
        kind = spec.get("distribution", spec.get("kind", "uniform"))
        if kind == "normal":
            return float(rng.normal(spec["mean"], spec["sigma"]))
        if kind in ("choice", "discrete"):
            return rng.choice(spec["values"], p=spec.get("probabilities"))
        return float(rng.uniform(spec["low"], spec["high"]))
    if isinstance(spec, (tuple, list)) and len(spec) == 2:
        return float(rng.uniform(spec[0], spec[1]))
    if isinstance(spec, (tuple, list)):
        return rng.choice(spec)
    return spec


def monte_carlo(analyse, parameters, n=100, *, seed=None, measures=None, continue_on_error=True):
    """Evaluate random parameter points with reproducible NumPy sampling."""
    rng = np.random.default_rng(seed)
    points = tuple({name: _sample_value(spec, rng) for name, spec in dict(parameters).items()}
                   for _ in range(int(n)))
    out = multi_step(analyse, points, measures=measures, continue_on_error=continue_on_error)
    out.seed = seed
    out.method = "monte_carlo"
    return out


__all__ = ["SweepResult", "multi_step", "monte_carlo"]
