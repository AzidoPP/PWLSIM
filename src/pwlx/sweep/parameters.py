"""Named parameter spaces used by range studies.

The sweep package keeps the physical coordinates separate from the circuit
builder.  A builder receives a plain mapping of names to values, while the
space retains units, roles, ranges and tolerance laws for result metadata.
"""

from __future__ import annotations

from dataclasses import dataclass
import inspect
import math
from collections.abc import Mapping, Sequence

import numpy as np

from pwlx import stats


_KINDS = {"design", "assumed", "operating"}
_KIND_ALIASES = {
    "variable": "design",
    "design_variable": "design",
    "input": "assumed",
    "assumed_input": "assumed",
    "condition": "operating",
    "operating_condition": "operating",
}


def _kind(value: str) -> str:
    key = str(value).strip().lower().replace("-", "_")
    key = _KIND_ALIASES.get(key, key)
    if key not in _KINDS:
        raise ValueError(f"parameter kind must be one of {sorted(_KINDS)}")
    return key


def _finite_number(value, what: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{what} must be finite") from exc
    if not math.isfinite(result):
        raise ValueError(f"{what} must be finite")
    return result


def _distribution(value, nominal: float):
    if value is None:
        return None
    if isinstance(value, (int, float)):
        fraction = abs(_finite_number(value, "tolerance"))
        if fraction == 0:
            return None
        if nominal == 0:
            raise ValueError("a zero nominal needs an explicit tolerance distribution")
        return stats.Uniform(*sorted((nominal * (1.0 - fraction), nominal * (1.0 + fraction))))
    if isinstance(value, Mapping):
        name = str(value.get("type", value.get("kind", "uniform"))).lower()
        if name == "uniform":
            return stats.Uniform(float(value["low"]), float(value["high"]))
        if name == "normal":
            return stats.Normal(float(value.get("mean", nominal)), float(value["sigma"]))
        if name in ("truncated_normal", "truncatednormal"):
            return stats.TruncatedNormal(float(value.get("mean", nominal)), float(value["sigma"]),
                                         float(value["low"]), float(value["high"]))
        if name == "discrete":
            return stats.Discrete(value["values"], value["probabilities"])
        raise ValueError(f"unknown tolerance distribution {name!r}")
    if not callable(getattr(value, "ppf", None)):
        raise ValueError("tolerance must provide ppf(u) or be a fraction/mapping")
    return value


class Parameter:
    """One named physical coordinate.

    ``value`` is the nominal coordinate.  ``range`` and ``values`` define a
    deterministic design grid, while ``distribution``/``tolerance`` define an
    uncertainty law used by :meth:`ParameterSpace.sample`.  ``target`` is an
    optional public ``Circuit.set`` target and is never used as a private
    engine handle.
    """

    __slots__ = ("name", "value", "kind", "unit", "range", "values", "points",
                 "grid_scale", "scale", "distribution", "target", "metadata")

    def __init__(self, name, value=None, *, kind="design", unit="", range=None,
                 values=None, points=None, scale="linear", distribution=None,
                 tolerance=None, target=None, metadata=None, bounds=None):
        if not isinstance(name, str) or not name.strip():
            raise ValueError("parameter name must be a non-empty string")
        self.name = name.strip()
        self.kind = _kind(kind)
        self.unit = str(unit)
        if range is not None and bounds is not None:
            raise ValueError("supply range or bounds, not both")
        range = bounds if bounds is not None else range
        if range is not None:
            try:
                pair = tuple(range)
            except TypeError as exc:
                raise ValueError("range must contain two finite endpoints") from exc
            if len(pair) != 2:
                raise ValueError("range must contain two finite endpoints")
            self.range = tuple(_finite_number(v, "range endpoint") for v in pair)
            if self.range[0] > self.range[1]:
                raise ValueError("range endpoints must be ordered")
        else:
            self.range = None
        if values is not None:
            if isinstance(values, (str, bytes)):
                raise ValueError("values must be a finite sequence")
            self.values = tuple(_finite_number(v, "discrete value") for v in values)
            if not self.values:
                raise ValueError("values must not be empty")
        else:
            self.values = None
        if self.range is not None and self.values is not None:
            raise ValueError("range and values are mutually exclusive")
        if points is None:
            points = 2 if self.range is not None and self.range[0] != self.range[1] else 1
        try:
            points = int(points)
        except (TypeError, ValueError) as exc:
            raise ValueError("points must be a positive integer") from exc
        if points < 1 or float(points) != float(points):
            raise ValueError("points must be a positive integer")
        self.points = points
        if scale is None:
            grid_scale = "linear"
            physical_scale = max(abs(self._nominal(value)), np.finfo(float).eps)
        elif isinstance(scale, str):
            grid_scale = scale.lower()
            physical_scale = max(abs(self._nominal(value)), np.finfo(float).eps)
        else:
            grid_scale = "linear"
            physical_scale = _finite_number(scale, "scale")
            if physical_scale <= 0:
                raise ValueError("scale must be positive")
        if grid_scale not in ("linear", "log"):
            raise ValueError("scale must be 'linear' or 'log'")
        if grid_scale == "log" and self.range is not None and min(self.range) <= 0:
            raise ValueError("logarithmic ranges require positive endpoints")
        self.grid_scale = grid_scale
        self.scale = physical_scale
        if distribution is not None and tolerance is not None:
            raise ValueError("supply distribution or tolerance, not both")
        law_spec = distribution if distribution is not None else tolerance
        if value is None and law_spec is not None:
            if isinstance(law_spec, Mapping):
                if "mean" in law_spec:
                    value = law_spec["mean"]
                elif "low" in law_spec and "high" in law_spec:
                    value = (float(law_spec["low"])+float(law_spec["high"]))/2
                elif "values" in law_spec:
                    value = law_spec["values"][0]
            elif hasattr(law_spec, "moments"):
                value = law_spec.moments[0]
        self.distribution = _distribution(law_spec, self._nominal(value))
        nominal = self._nominal(value)
        if self.range is not None and not self.range[0] <= nominal <= self.range[1]:
            raise ValueError("nominal value must lie in range")
        if self.values is not None and nominal not in self.values:
            raise ValueError("nominal value must be one of values")
        self.value = nominal
        if grid_scale == "log" and nominal <= 0:
            raise ValueError("logarithmic parameter nominal value must be positive")
        if target is not None and not isinstance(target, (str, tuple)):
            raise ValueError("target must be an element name or (element, field) pair")
        self.target = target
        self.metadata = dict(metadata or {})

    def _nominal(self, value):
        if value is not None:
            return _finite_number(value, "nominal value")
        if self.values:
            return float(self.values[0])
        if self.range is not None:
            return float((self.range[0] + self.range[1]) / 2)
        raise ValueError("a parameter without a range or values needs a nominal value")

    @property
    def tolerance(self):
        """Alias for the distribution used for tolerance sampling."""
        return self.distribution

    @property
    def role(self):
        return self.kind

    def grid(self):
        if self.values is not None:
            return self.values
        if self.range is None or self.points == 1:
            return (self.value,)
        lo, hi = self.range
        if self.grid_scale == "log":
            return tuple(float(v) for v in np.geomspace(lo, hi, self.points))
        return tuple(float(v) for v in np.linspace(lo, hi, self.points))

    def sample(self, n: int, seed=None):
        if n < 1:
            raise ValueError("sample count must be positive")
        if self.distribution is None:
            return np.full(n, self.value, dtype=float)
        # Sampling through a local generator keeps a single-parameter request
        # reproducible without introducing a dependency on scipy internals.
        u = np.clip(np.random.default_rng(seed).random(n), np.finfo(float).eps,
                    1. - np.finfo(float).eps)
        return np.asarray(self.distribution.ppf(u), dtype=float)

    def descriptor(self):
        law = self.distribution
        if law is None:
            law_data = None
        elif hasattr(law, "support"):
            law_data = {"type": type(law).__name__, "support": list(law.support)}
        else:
            law_data = {"type": type(law).__name__}
        return {"name": self.name, "value": self.value, "kind": self.kind,
                "unit": self.unit, "range": self.range, "values": self.values,
                "points": self.points, "scale": self.grid_scale, "step_scale": self.scale,
                "distribution": law_data,
                "target": self.target, "metadata": self.metadata}

    def __repr__(self):
        return f"Parameter({self.name!r}, {self.value!r}, kind={self.kind!r})"


@dataclass(frozen=True)
class CoupledParameter:
    """A derived coordinate evaluated after its source coordinates."""

    name: str
    depends_on: tuple[str, ...]
    function: object
    kind: str = "operating"
    unit: str = ""

    def __post_init__(self):
        if not self.name or not self.depends_on or not callable(self.function):
            raise ValueError("a coupled parameter needs a name, dependencies and a callable")
        object.__setattr__(self, "kind", _kind(self.kind))

    def evaluate(self, point):
        try:
            return self.function(dict(point))
        except (TypeError, KeyError):
            values = [point[name] for name in self.depends_on]
            return self.function(*values)


class ParameterSpace:
    """Ordered named coordinates and optional coupled coordinates."""

    def __init__(self, parameters=(), *, coupled=(), couplings=None):
        if couplings is not None:
            if coupled:
                raise ValueError("supply coupled or couplings, not both")
            coupled = couplings
        if isinstance(parameters, stats.Parameters):
            parameters = parameters.items
        elif isinstance(parameters, Mapping):
            parameters = tuple(parameters.values())
        converted = []
        for item in parameters:
            if isinstance(item, Parameter):
                converted.append(item)
            elif isinstance(item, stats.Parameter):
                converted.append(Parameter(item.name, item.value, unit=item.unit,
                                           scale=item.scale, target=item.target))
            elif isinstance(item, Mapping):
                converted.append(Parameter(**item))
            else:
                raise TypeError("parameters must be sweep or stats Parameter objects")
        self.parameters = tuple(converted)
        self.coupled = tuple(c if isinstance(c, CoupledParameter) else CoupledParameter(**c)
                             for c in coupled)
        names = [p.name for p in self.parameters] + [c.name for c in self.coupled]
        if len(set(names)) != len(names):
            raise ValueError("parameter names must be distinct")
        base = set(p.name for p in self.parameters)
        for c in self.coupled:
            if not set(c.depends_on) <= base | {x.name for x in self.coupled[:self.coupled.index(c)]}:
                raise ValueError(f"unknown source in coupled parameter {c.name!r}")

    @property
    def names(self):
        return tuple(p.name for p in self.parameters) + tuple(c.name for c in self.coupled)

    @property
    def independent_names(self):
        return tuple(p.name for p in self.parameters)

    @property
    def kinds(self):
        return {p.name: p.kind for p in self.parameters} | {c.name: c.kind for c in self.coupled}

    @property
    def units(self):
        return {p.name: p.unit for p in self.parameters} | {c.name: c.unit for c in self.coupled}

    def __len__(self):
        return len(self.names)

    def parameter(self, name):
        for p in self.parameters:
            if p.name == name:
                return p
        raise KeyError(name)

    def resolve(self, values=None):
        values = {} if values is None else dict(values)
        unknown = set(values) - set(self.independent_names) - {c.name for c in self.coupled}
        if unknown:
            raise KeyError(f"unknown parameters {sorted(unknown)}")
        point = {}
        for p in self.parameters:
            point[p.name] = _finite_number(values.get(p.name, p.value), p.name)
        for c in self.coupled:
            if c.name in values:
                point[c.name] = _finite_number(values[c.name], c.name)
            else:
                point[c.name] = _finite_number(c.evaluate(point), c.name)
        return point

    def nominal(self):
        return self.resolve()

    def independent_values(self, point=None):
        """Independent coordinates of ``point`` (nominal where absent), without coupled entries.

        A resolved point carries its coupled values; passed back to :meth:`resolve` they are taken as
        explicit overrides and would no longer follow the independent coordinates.  Build varied points
        from this mapping instead.
        """
        point = {} if point is None else point
        return {p.name: float(point.get(p.name, p.value)) for p in self.parameters}

    def grid(self, names=None):
        selected = self.independent_names if names is None else tuple(names)
        if not set(selected) <= set(self.independent_names):
            raise KeyError("grid names must be independent parameter names")
        choices = [self.parameter(name).grid() if name in selected else (self.parameter(name).value,)
                   for name in self.independent_names]
        points = []
        import itertools
        for values in itertools.product(*choices):
            points.append(self.resolve(dict(zip(self.independent_names, values))))
        return points

    def tolerance_grid(self, names=None, points=3):
        selected = self.independent_names if names is None else tuple(names)
        choices = []
        for name in self.independent_names:
            p = self.parameter(name)
            if name not in selected or p.distribution is None:
                choices.append((p.value,))
            elif hasattr(p.distribution, "support") and all(np.isfinite(p.distribution.support)):
                lo, hi = p.distribution.support
                choices.append(tuple(np.linspace(lo, hi, max(2, int(points)))))
            else:
                choices.append(tuple(p.sample(max(2, int(points)), seed=17)))
        import itertools
        return [self.resolve(dict(zip(self.independent_names, values)))
                for values in itertools.product(*choices)]

    def sample(self, count, *, seed=0, method="mc", names=None):
        count = int(count)
        if count < 1:
            raise ValueError("sample count must be positive")
        selected = self.independent_names if names is None else tuple(names)
        if not set(selected) <= set(self.independent_names):
            raise KeyError("sample names must be independent parameter names")
        if method in ("mc", "random"):
            unit = np.random.default_rng(seed).random((count, len(selected)))
        else:
            unit = stats.sample_design(method, count, len(selected), seed=seed)
        rows = []
        for u in unit:
            values = self.independent_values()
            for name, fraction in zip(selected, u):
                p = self.parameter(name)
                if p.distribution is None:
                    values[name] = p.value
                else:
                    fraction = float(np.clip(fraction, np.finfo(float).eps,
                                              1. - np.finfo(float).eps))
                    values[name] = float(p.distribution.ppf(fraction))
            rows.append(self.resolve(values))
        return rows

    def apply(self, circuit, values=None):
        """Apply targets through the public ``Circuit.set`` interface."""
        point = self.resolve(values)
        for p in self.parameters:
            if p.target is None:
                continue
            if isinstance(p.target, tuple):
                element, field = p.target
                circuit.set(element, **{field: point[p.name]})
            else:
                circuit.set(p.target, point[p.name])
        return point

    def descriptors(self):
        return ([p.descriptor() for p in self.parameters] +
                [{"name": c.name, "kind": c.kind, "unit": c.unit,
                  "depends_on": c.depends_on} for c in self.coupled])

    def __repr__(self):
        return f"ParameterSpace({', '.join(self.names)})"


def design(name, value=None, **kwargs):
    return Parameter(name, value, kind="design", **kwargs)


def assumed(name, value=None, **kwargs):
    return Parameter(name, value, kind="assumed", **kwargs)


def operating(name, value=None, **kwargs):
    return Parameter(name, value, kind="operating", **kwargs)


__all__ = ["CoupledParameter", "Parameter", "ParameterSpace", "assumed", "design", "operating"]
