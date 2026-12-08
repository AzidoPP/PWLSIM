"""Decode source-labelled numeric parameters, temperature maps and tolerance bands."""

from dataclasses import dataclass
import math
from types import MappingProxyType

import numpy as np


# An explicit conversion table keeps compound units such as mm2 and A/us unambiguous.
_UNITS = MappingProxyType({
    "1": ("1", 1), "degC": ("degC", 1), "1/K": ("1/K", 1),
    "V": ("V", 1), "mV": ("V", 1e-3), "A": ("A", 1), "mA": ("A", 1e-3),
    "ohm": ("ohm", 1), "mohm": ("ohm", 1e-3), "kohm": ("ohm", 1e3), "Mohm": ("ohm", 1e6),
    "F": ("F", 1), "uF": ("F", 1e-6), "nF": ("F", 1e-9), "pF": ("F", 1e-12),
    "H": ("H", 1), "mH": ("H", 1e-3), "uH": ("H", 1e-6), "nH": ("H", 1e-9),
    "C": ("C", 1), "uC": ("C", 1e-6), "nC": ("C", 1e-9), "pC": ("C", 1e-12),
    "s": ("s", 1), "ms": ("s", 1e-3), "us": ("s", 1e-6), "ns": ("s", 1e-9),
    "Hz": ("Hz", 1), "kHz": ("Hz", 1e3), "MHz": ("Hz", 1e6),
    "A/s": ("A/s", 1), "A/us": ("A/s", 1e6), "A/m": ("A/m", 1),
    "T": ("T", 1), "mT": ("T", 1e-3), "m": ("m", 1), "mm": ("m", 1e-3), "um": ("m", 1e-6),
    "m2": ("m2", 1), "mm2": ("m2", 1e-6), "Wb.turn": ("Wb.turn", 1), "uWb.turn": ("Wb.turn", 1e-6),
    "J": ("J", 1), "mJ": ("J", 1e-3), "uJ": ("J", 1e-6),
})


def _number(data, name):
    raw = np.asarray(data)
    if raw.dtype.kind not in "iuf" or raw.ndim > 1 or raw.size == 0 or not np.all(np.isfinite(raw)):
        raise ValueError(f"{name} requires a finite numeric scalar or nonempty vector")
    return raw.astype(float)


def _frozen(value):
    a = np.array(value, dtype=float, copy=True)
    a.setflags(write=False)
    return a[()] if a.ndim == 0 else a


def _temperature_factor(table, value, celsius):
    t = _number(table["degC"], "temperature.degC")
    f = np.asarray(table["factor"])
    if t.ndim != 1 or len(t) < 2 or np.any(np.diff(t) <= 0):
        raise ValueError("temperature maps require at least two increasing Celsius samples")
    if (f.dtype.kind not in "iuf" or f.shape not in ((len(t),), (len(t), *value.shape)) or
            not np.all(np.isfinite(f)) or np.any(f <= 0)):
        raise ValueError("temperature factors must be positive with one scalar or matching vector per temperature")
    if celsius is None:
        return 1.
    if not t[0] <= celsius <= t[-1]:
        raise ValueError(f"temperature {celsius} °C lies outside measured range [{t[0]}, {t[-1]}]")
    j = min(np.searchsorted(t, celsius, side="right")-1, len(t)-2)
    a = (celsius-t[j])/(t[j+1]-t[j])
    return (1-a)*f[j] + a*f[j+1]


@dataclass(frozen=True, eq=False)
class Quantity:
    value: object
    unit: str
    source: str
    lower: object
    upper: object


@dataclass(frozen=True, eq=False)
class ParameterVector:
    names: tuple
    values: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    units: tuple
    sources: tuple


@dataclass(frozen=True, eq=False)
class Parameters:
    device_class: str
    synthetic: bool
    fields: MappingProxyType

    def value(self, name, unit):
        """Read a scalar or vector, checking its canonical SI unit."""
        q = self.fields[name]
        if unit != q.unit:
            raise ValueError(f"{name} requires {unit}, record supplies {q.unit}")
        return q.value

    def vector(self):
        """Return sorted SI names, nominal/sample values, bounds, units and source labels."""
        names, values, lower, upper, units, sources = [], [], [], [], [], []
        for name, q in sorted(self.fields.items()):
            for j, v in enumerate(np.atleast_1d(q.value)):
                names.append(name if np.ndim(q.value) == 0 else f"{name}[{j}]")
                values.append(v)
                lower.append(np.atleast_1d(q.lower)[j])
                upper.append(np.atleast_1d(q.upper)[j])
                units.append(q.unit)
                sources.append(q.source)
        return ParameterVector(tuple(names), _frozen(values), _frozen(lower), _frozen(upper), tuple(units), tuple(sources))


def read_parameters(record, *, temperature_c=None, sample=None):
    """Read an ordinary JSON-compatible dict. Flat sample overrides are already in SI.

    Each field has value, unit and source. Optional bounds=[low,high] are in the
    source unit. Positive tabular temperature factors scale value and bounds.
    Without a temperature, the nominal reference condition applies. Bounds carry
    no probability model. Sampling never mutates or clamps the supplied values.
    """
    kind, synthetic = record["class"], record["synthetic"]
    if not isinstance(kind, str) or not kind.strip() or not isinstance(synthetic, bool):
        raise ValueError("a parameter set needs a device class and a boolean synthetic flag")
    if temperature_c is not None and not math.isfinite(temperature_c):
        raise ValueError("temperature must be finite")
    overrides = dict(sample or {})
    fields = {}
    for name, entry in record["parameters"].items():
        if not isinstance(name, str) or not name or "[" in name or "]" in name:
            raise ValueError("field names must be nonempty text without index brackets")
        if not isinstance(entry["unit"], str):
            raise ValueError(f"{name} requires a unit string")
        unit = entry["unit"].strip().replace("Ω","ohm").replace("µ","u").replace("μ","u")
        unit = unit.replace("²","2").replace("°C","degC").replace("·",".")
        if unit not in _UNITS or not isinstance(entry["source"], str) or not entry["source"].strip():
            raise ValueError(f"{name} requires a supported unit and nonempty source label")
        si, scale = _UNITS[unit]
        value = _number(entry["value"], name)
        lower, upper = (_number(v, name+".bounds") for v in entry.get("bounds", (value, value)))
        if lower.shape != value.shape or upper.shape != value.shape or np.any(lower > value) or np.any(value > upper):
            raise ValueError(f"{name} bounds must match the data shape and bracket the nominal value")
        if "temperature" in entry:
            scale = scale*_temperature_factor(entry["temperature"], value, temperature_c)
        value = np.asarray(value*scale)
        for j in range(value.size):
            flat = name if value.ndim == 0 else f"{name}[{j}]"
            if flat in overrides:
                v = overrides.pop(flat)
                if not np.isscalar(v) or not math.isfinite(v):
                    raise ValueError(f"{flat} must have a finite scalar override")
                value.flat[j] = v
        fields[name] = Quantity(_frozen(value), si, entry["source"], _frozen(lower*scale), _frozen(upper*scale))
    if not fields or overrides:
        raise ValueError(f"missing parameters or unknown sample names {sorted(overrides)}")
    return Parameters(kind, synthetic, MappingProxyType(fields))
