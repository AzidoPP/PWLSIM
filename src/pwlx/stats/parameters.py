"""Named physical coordinates shared by circuit builders, measures and tabular results."""
from collections.abc import Mapping
from dataclasses import dataclass
import csv
import os
from pathlib import Path
import tempfile

import numpy as np


def box_bounds(bounds):
    """Return independent lower and upper vectors in the given parameter order."""
    b = np.asarray(bounds, float)
    if (b.ndim != 2 or not b.shape[0] or b.shape[1] != 2
            or not np.isfinite(b).all() or np.any(b[:, 0] > b[:, 1])):
        raise ValueError("bounds must contain a finite [low, high] pair per coordinate")
    return b[:, 0].copy(), b[:, 1].copy()


def displaced(point, delta):
    """Apply a physical probe, rejecting nonzero coordinate steps lost to rounding."""
    point, delta = np.asarray(point), np.asarray(delta)
    result = point + delta
    if np.any((delta != 0) & (point == result)):
        raise ValueError("parameter step is below floating-point resolution at this point")
    return result


@dataclass(frozen=True)
class Parameter:
    """Nominal value and unit. A target is an element name or (element, keyword).

    scale sets a physical difference-step scale, required when the nominal value is zero.
    Leave target unset for timing variables and coordinates handled by the builder.
    """

    name: str
    value: float
    unit: str
    target: str | tuple[str, str] | None = None
    scale: float | None = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name or not isinstance(self.unit, str):
            raise ValueError("a parameter needs a name and a unit string")
        scale = abs(self.value) if self.scale is None else self.scale
        if not np.isfinite(self.value) or not np.isfinite(scale) or scale <= 0:
            raise ValueError(f"{self.name} needs a finite nominal value and positive scale")
        if self.target is not None:
            parts = self.target if isinstance(self.target, tuple) else (self.target,)
            if (isinstance(self.target, tuple) and len(parts) != 2 or
                    not all(isinstance(part, str) and part for part in parts)):
                raise ValueError("target must name an element or an (element, keyword) pair")
        object.__setattr__(self, "scale", float(scale))


class Parameters:
    """Ordered flat vector. A mapping overrides named defaults. An array must be complete."""

    def __init__(self, *items):
        self.items = tuple(items)
        self.names = tuple(item.name for item in items)
        if not items or len(set(self.names)) != len(items):
            raise ValueError("parameters must have distinct names")
        targets = [p.target for p in items if p.target is not None]
        if len(set(targets)) != len(targets):
            raise ValueError("two parameters bind the same element field")

    @property
    def scales(self):
        return np.array([p.scale for p in self.items])

    def vector(self, values=None):
        if values is None:
            values = {}
        if isinstance(values, Mapping):
            unknown = set(values).difference(self.names)
            if unknown:
                raise KeyError(f"unknown parameters {sorted(unknown)}")
            values = [values.get(p.name, p.value) for p in self.items]
        x = np.asarray(values, dtype=float)
        if x.shape != (len(self.items),) or not np.all(np.isfinite(x)):
            raise ValueError("expected one finite value per parameter")
        return x.copy()

    def named(self, values=None):
        return dict(zip(self.names, self.vector(values).tolist()))

    def apply(self, circuit, values=None):
        """Set bound element fields in the supplied Circuit and return its named coordinates."""
        named = self.named(values)
        for p in self.items:
            if isinstance(p.target, tuple):
                element, field = p.target
                circuit.set(element, **{field: named[p.name]})
            elif p.target is not None:
                circuit.set(p.target, named[p.name])
        return named


def write_csv(path, columns, rows):
    """Write a rectangular table with one header row and no implicit index."""
    columns = tuple(columns)
    if not columns or len(set(columns)) != len(columns):
        raise ValueError("table needs distinct column names")
    path = Path(path)
    scratch = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False,
                                         newline="", encoding="utf-8") as stream:
            scratch = stream.name
            writer = csv.writer(stream)
            writer.writerow(columns)
            for row in rows:
                row = tuple(row)
                if len(row) != len(columns):
                    raise ValueError("row width differs from the header")
                writer.writerow(row)
        os.replace(scratch, path)
    finally:
        if scratch is not None:
            Path(scratch).unlink(missing_ok=True)
