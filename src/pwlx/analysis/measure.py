"""Waveform and analysis-result measurements.

The functions accept a ``pwlsim.Result``, an analysis ``RunResult`` plus an
expression, or a ``(time, value)`` pair.  Sampled calculations use linear
interpolation between the samples and a window chosen by the caller.  Exact
engine integrals, extrema and Fourier coefficients are used whenever a result
provides them.
"""

from __future__ import annotations

import ast
import math
from typing import Mapping

import numpy as np


def _engine(data):
    """the object that answers exact quantities: a joined run itself, the engine result inside a wrapper"""
    if hasattr(data, "results") and hasattr(data, "wave"):
        return data
    return data.raw if hasattr(data, "raw") else data


def _record(data, expr=None, events=True):
    """(t, y) of the whole record: the samples of a result end before the end of its span, whose value is added"""
    t, y = _check(*_unwrap(data, expr, events))
    engine = _engine(data)
    if expr is not None and hasattr(engine, "t1") and hasattr(engine, "value") and t[-1] < engine.t1:
        t, y = np.append(t, engine.t1), np.append(y, engine.value(expr, "end"))
    return t, y


def _unwrap(data, expr=None, events=True):
    if hasattr(data, "results") and hasattr(data, "wave"):
        if expr is None:
            raise ValueError("an expression is required for a simulation result")
        t, y = data.wave(expr, events=events)
        return np.asarray(t, float), np.asarray(y)
    if hasattr(data, "raw") and not isinstance(data, tuple):
        data = data.raw
    if hasattr(data, "wave"):
        if expr is None:
            raise ValueError("an expression is required for a simulation result")
        t, y = data.wave(expr, events=events)
        return np.asarray(t, float), np.asarray(y)
    if isinstance(data, Mapping) and "time" in data and "value" in data:
        return np.asarray(data["time"], float), np.asarray(data["value"])
    if isinstance(data, (tuple, list)) and len(data) == 2:
        return np.asarray(data[0], float), np.asarray(data[1])
    if expr is not None and hasattr(data, "__getitem__"):
        return _unwrap(data[expr])
    raise TypeError("waveform must be (time, values), a result and expression, or {time,value}")


def _check(t, y):
    if t.ndim != 1 or y.ndim != 1 or len(t) != len(y) or len(t) < 1:
        raise ValueError("time and value arrays must be one-dimensional and have equal nonzero length")
    if not np.all(np.isfinite(t)) or not np.all(np.diff(t) >= 0):
        raise ValueError("time must be finite and nondecreasing")
    return t, y


def integral(data, expr=None):
    if expr is not None and hasattr(data, "integral"):
        return float(data.integral(expr))
    t, y = _check(*_unwrap(data, expr))
    if len(t) == 1:
        return 0.0
    return float(np.trapz(np.real(y), t))


def average(data, expr=None):
    if expr is not None and hasattr(data, "avg"):
        return float(data.avg(expr))
    t, y = _check(*_unwrap(data, expr))
    span = t[-1] - t[0]
    return float(np.trapz(np.real(y), t) / span) if span > 0 else float(np.real(y[-1]))


mean = average


def rms(data, expr=None):
    if expr is not None and hasattr(data, "rms"):
        return float(data.rms(expr))
    t, y = _check(*_unwrap(data, expr))
    span = t[-1] - t[0]
    if span <= 0:
        return float(abs(y[-1]))
    return float(math.sqrt(max(np.trapz(np.real(y)**2, t) / span, 0.0)))


def peak(data, expr=None):
    engine = _engine(data)
    if expr is not None and hasattr(engine, "peak"):
        return dict(engine.peak(expr))
    t, y = _check(*_unwrap(data, expr))
    y = np.real(y)
    i_max, i_min = int(np.argmax(y)), int(np.argmin(y))
    return {"max": float(y[i_max]), "t_max": float(t[i_max]),
            "min": float(y[i_min]), "t_min": float(t[i_min])}


extrema = peak


def minimum(data, expr=None):
    return peak(data, expr)["min"]


def maximum(data, expr=None):
    return peak(data, expr)["max"]


def peak_to_peak(data, expr=None):
    p = peak(data, expr)
    return float(p["max"] - p["min"])


p2p = peak_to_peak


def _crossings(t, y, level, direction=0):
    """times at which the linear interpolation of the samples passes from one side of the level to the other: a stretch
    on the level counts once, where it is reached, and not at all if the signal returns to the side it came from; a
    record that starts on the level crosses where it leaves it, one that ends there where it reached it"""
    t, y = _check(np.asarray(t, float), np.asarray(y, float))
    d = y - level
    side = np.sign(d)
    off = np.flatnonzero(side)
    if not len(off):
        return np.empty(0)
    out = []
    first, last = off[0], off[-1]
    if first > 0:
        out.append((t[first-1], side[first]))
    for i, j in zip(off[:-1], off[1:]):
        if side[i] != side[j]:
            out.append((t[i+1] if j > i + 1 else t[i] + (t[j]-t[i]) * d[i]/(d[i]-d[j]), side[j]))
    if last < len(t) - 1:
        out.append((t[last+1], -side[last]))
    return np.asarray([tc for tc, way in out if not direction or way * direction > 0], float)


def crossings(data, level=0.0, direction=0, expr=None):
    return _crossings(*_unwrap(data, expr), float(level), int(direction))


def _edge_time(data, first, second, expr, occurrence, direction, name):
    """duration of the occurrence-th whole edge between two levels (fractions of the range): from the last crossing of
    the first level before a crossing of the second one"""
    t, y = _check(*_unwrap(data, expr))
    y = np.real(y)
    base, span = float(np.min(y)), float(np.max(y) - np.min(y))
    starts, ends = (_crossings(t, y, base + level*span, direction) for level in (first, second))
    edges, used = [], 0
    for end in ends:
        count = int(np.searchsorted(starts, end, side="right"))
        if count > used:
            edges.append(end - starts[count-1])
            used = count
    if not 1 <= occurrence <= len(edges):
        raise ValueError(f"{name} crossing not found")
    return float(edges[occurrence-1])


def rise_time(data, low=0.1, high=0.9, expr=None, occurrence=1):
    return _edge_time(data, low, high, expr, occurrence, 1, "rise")


def fall_time(data, high=0.9, low=0.1, expr=None, occurrence=1):
    return _edge_time(data, high, low, expr, occurrence, -1, "fall")


def settling_time(data, band=0.02, reference=None, expr=None):
    """time [s] from the first sample to the one after which the signal stays within band * |reference| of
    `reference` (default: the last value): inf when the last sample is outside the band"""
    t, y = _check(*_unwrap(data, expr))
    y = np.real(y)
    ref = float(y[-1] if reference is None else reference)
    width = abs(ref) * abs(float(band))
    if width == 0:
        width = abs(float(band))
    outside = np.flatnonzero(~(abs(y-ref) <= width))
    first = outside[-1] + 1 if len(outside) else 0
    return float(t[first] - t[0]) if first < len(t) else math.inf


def overshoot(data, reference=None, expr=None):
    t, y = _check(*_unwrap(data, expr))
    y = np.real(y)
    ref = float(y[-1] if reference is None else reference)
    if ref == 0:
        return float(np.max(np.maximum(y, 0.0)))
    return float(max(0.0, (np.max(y)-ref)/abs(ref)))


def undershoot(data, reference=None, expr=None):
    t, y = _check(*_unwrap(data, expr))
    y = np.real(y)
    ref = float(y[-1] if reference is None else reference)
    if ref == 0:
        return float(np.max(np.maximum(-y, 0.0)))
    return float(max(0.0, (ref-np.min(y))/abs(ref)))


def delay(data_a, data_b=None, level=0.0, direction=1, expr=None):
    """Difference between first directed crossings, or between two waveforms."""
    a = crossings(data_a, level, direction, expr)
    if data_b is None:
        if len(a) < 2:
            raise ValueError("at least two crossings are required for delay")
        return float(a[1]-a[0])
    b = crossings(data_b, level, direction, expr)
    if not len(a) or not len(b):
        raise ValueError("delay crossing not found")
    return float(b[0]-a[0])


def frequency(data, threshold=None, expr=None, direction=1):
    t, y = _check(*_unwrap(data, expr))
    y = np.real(y)
    if threshold is None:
        threshold = 0.5 * (float(np.min(y)) + float(np.max(y)))
    c = _crossings(t, y, float(threshold), int(direction))
    if len(c) < 2:
        return math.nan
    periods = np.diff(c)
    return float(1.0 / np.mean(periods))


def duty(data, threshold=None, expr=None, direction=1):
    """fraction of the record above the threshold (direction 1; a stretch on it counts) or below it (-1)"""
    t, y = _record(data, expr)
    y = np.real(y)
    if threshold is None:
        threshold = 0.5 * (float(np.min(y)) + float(np.max(y)))
    d = y - float(threshold)
    if not t[-1] > t[0]:
        above = float(d[-1] >= 0)
    else:
        a, b = d[:-1], d[1:]
        above = ((a >= 0) & (b >= 0)).astype(float)
        mixed = (a >= 0) != (b >= 0)
        above[mixed] = np.maximum(a, b)[mixed] / np.abs(a - b)[mixed]
        above = float(np.sum(above * np.diff(t)) / (t[-1]-t[0]))
    return 1.0 - above if direction < 0 else above


def _window(name, count):
    """the periodic window of a record of count samples whose end is the next one"""
    name = "rect" if name is None else str(name).lower()
    if name in ("rect", "rectangular", "none"):
        return np.ones(count)
    shape = {"hann": np.hanning, "hanning": np.hanning, "hamming": np.hamming, "blackman": np.blackman}.get(name)
    if shape is None:
        raise ValueError("window must be None, hann, hamming or blackman")
    return shape(count + 1)[:-1]


def fft(data, expr=None, window="hann", n=None, detrend=True):
    t, y = _record(data, expr, events=False)
    complex_input = np.iscomplexobj(y)
    y = np.asarray(y, complex)
    if len(t) < 2:
        return np.asarray([0.0]), np.asarray([complex(y[0])])
    # the record as one analysis window: its end is the start of the next one, so that a tone of whole cycles is on a bin
    size = len(t) - 1 if len(t) > 2 else 2
    count = size if n is None else int(n)
    if count < 2:
        raise ValueError("FFT length must be at least two")
    uniform = np.linspace(t[0], t[-1], size, endpoint=False)[:count]
    values = np.interp(uniform, t, y.real)
    if complex_input:
        values = values + 1j*np.interp(uniform, t, y.imag)
    if detrend:
        values = values - np.mean(values)
    w = _window(window, len(values))
    step = (t[-1]-t[0])/size
    if complex_input:
        spec = np.fft.fft(values*w, n=count)
        freq = np.fft.fftfreq(count, step)
    else:
        spec = np.fft.rfft(values*w, n=count)
        freq = np.fft.rfftfreq(count, step)
    scale = np.sum(w)/2.0
    return freq, spec/scale


THD_EXACT_HARMONICS = 4096      # Fourier coefficients of the span up to this order are taken from the exact pieces


def thd(data, expr=None, fundamental=None, window="hann", harmonics=5):
    """ratio of the rms sum of the harmonics 2 .. harmonics to the fundamental [Hz] (None: the largest non-dc line of the
    spectrum).  A result whose span holds whole cycles of the fundamental gives its exact Fourier coefficients; other
    records are projected on the harmonics by their linear interpolation, without a window"""
    harmonics = int(harmonics)
    t, y = _record(data, expr, events=False)
    span = t[-1] - t[0]
    if span <= 0:
        return 0.0
    if fundamental is None:
        f, s = fft(data, expr, window)
        if len(s) < 3:
            return 0.0
        k = int(np.argmax(abs(s[1:])) + 1)
        if k < 4:                   # the window's main lobe reaches the neighbouring harmonics
            f, s = fft(data, expr, None)
            k = int(np.argmax(abs(s[1:])) + 1)
        f0 = abs(float(f[k]))
    else:
        f0 = float(fundamental)
        if not np.isfinite(f0) or f0 <= 0:
            raise ValueError("fundamental must be positive and finite")
    cycles = f0 * span
    whole = int(round(cycles))
    engine = _engine(data)
    if (expr is not None and hasattr(engine, "fourier") and whole >= 1 and abs(cycles - whole) <= 1e-9 * cycles
            and whole * harmonics <= THD_EXACT_HARMONICS):
        lines = 2.0 * abs(np.asarray(engine.fourier(expr, whole * harmonics)))[whole::whole]
    elif fundamental is None:
        lines = abs(s[[j*k for j in range(1, harmonics+1) if j*k < len(s)]])
    else:
        y = np.asarray(y, complex)
        y = y - np.trapz(y, t) / span
        lines = np.asarray([2.0*abs(np.trapz(y*np.exp(-2j*np.pi*j*f0*t), t))/span for j in range(1, harmonics+1)])
    return float(np.sqrt(np.sum(np.square(lines[1:]))) / max(lines[0], np.finfo(float).tiny))


def energy(data, expr=None):
    return integral(data, expr)


def power(data, voltage=None, current=None):
    engine = _engine(data)
    if voltage is None and current is None and isinstance(data, str):
        return float(engine.power(data))
    if voltage is None or current is None:
        if isinstance(voltage, str) and current is None and hasattr(engine, "power"):
            return float(engine.power(voltage))
        raise ValueError("power needs voltage and current expressions")
    if hasattr(engine, "integral_prod"):
        return float(engine.integral_prod(voltage, current)/engine.span)
    tv, vv = _unwrap(data, voltage)
    tc, ii = _unwrap(data, current)
    if not np.array_equal(tv, tc):
        ii = np.interp(tv, tc, np.real(ii))
    return average((tv, np.real(vv)*np.real(ii)))


def efficiency(data, output, input_port):
    engine = _engine(data)
    if hasattr(engine, "power") and isinstance(output, str) and isinstance(input_port, str):
        pout = float(engine.power(output))
        pin = -float(engine.power(input_port))
    else:
        pout, pin = power(data, *output), power(data, *input_port)
    return float(pout/pin) if pin else math.nan


def evaluate(expression, signals):
    """Evaluate a scalar expression over aligned named signals.

    Expressions are parsed with Python's expression grammar and run with an
    empty builtins dictionary.  ``np`` and the supplied signal names are the
    only available names.
    """
    if callable(expression):
        return expression(signals)
    tree = ast.parse(str(expression), mode="eval")
    allowed = {"np", "abs", "min", "max", "sqrt", "sin", "cos", "exp", "log"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id not in allowed and node.id not in signals:
            raise ValueError(f"unknown signal {node.id!r}")
        if isinstance(node, ast.Attribute):
            if not (isinstance(node.value, ast.Name) and node.value.id == "np"):
                raise ValueError("only np attributes are allowed in expressions")
    env = {"np": np, "abs": np.abs, "min": np.minimum, "max": np.maximum,
           "sqrt": np.sqrt, "sin": np.sin, "cos": np.cos, "exp": np.exp, "log": np.log}
    env.update(signals)
    return eval(compile(tree, "<waveform-expression>", "eval"), {"__builtins__": {}}, env)


def measure(data, operation, *args, **kwargs):
    """Dispatch one named measurement or a mapping of names to operations."""
    if isinstance(operation, Mapping):
        return {name: measure(data, op, *args, **kwargs) for name, op in operation.items()}
    if callable(operation):
        return operation(data, *args, **kwargs)
    name = str(operation).lower().replace("-", "_").replace(" ", "_")
    aliases = {"mean": "average", "avg": "average", "p2p": "peak_to_peak",
               "peakpeak": "peak_to_peak", "min": "minimum", "max": "maximum",
               "settling": "settling_time", "risetime": "rise_time", "falltime": "fall_time"}
    name = aliases.get(name, name)
    fn = globals().get(name)
    if fn is None or name.startswith("_"):
        raise ValueError(f"unknown measurement {operation!r}")
    return fn(data, *args, **kwargs)


__all__ = [name for name in globals() if not name.startswith("_")]
