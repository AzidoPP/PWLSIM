"""Affine native readouts and scalar unit validation shared by control blocks."""
from collections.abc import Mapping
from numbers import Real
import math


def positive(value, name):
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return float(value)


def linear(*terms, offset=0.0):
    """Build a native expression dict from weighted names, mappings, pair lists or constants."""
    out = {"1": float(offset)}
    for weight, signal in terms:
        if isinstance(signal, str):
            items = [(signal, 1.0)]
        elif isinstance(signal, Real):
            items = [("1", signal)]
        elif isinstance(signal, Mapping):
            items = signal.items()
        elif isinstance(signal, (list, tuple)):
            items = signal
        else:
            raise TypeError("a signal must be an output name, coefficient pairs or a number")
        for name, value in items:
            out[name] = out.get(name, 0.0) + float(weight)*float(value)
    if not all(math.isfinite(v) for v in out.values()):
        raise ValueError("signal coefficients must be finite")
    return {k: v for k, v in out.items() if v}


def voltage(positive_node, negative_node="0"):
    """Differential node voltage as a native readout."""
    return linear((1, f"v({positive_node})"), (-1, f"v({negative_node})"))


def normalized(signal, low, high):
    """Subtract a common DC baseline before scaling to unit duty."""
    span = positive(high-low, "carrier span")
    return linear((1/span, linear((1, signal), offset=-low)))
