"""Waveform and analysis-result measurements.

The functions accept a ``pwlsim.Result``, an analysis ``RunResult`` plus an
expression, or a ``(time, value)`` pair.  Sampled calculations use linear
interpolation at crossings and a window chosen by the caller.  Exact engine
integrals and extrema are used whenever a raw result provides them.
"""

from __future__ import annotations

import ast
import math
from typing import Mapping

import numpy as np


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


def _exact(data, name, expr):
    raw = data.raw if hasattr(data, "raw") else data
    return getattr(raw, name)(expr)


def integral(data, expr=None):
    raw = data.raw if hasattr(data, "raw") else data
    if expr is not None and hasattr(raw, "integral") and not hasattr(data, "results"):
        return float(raw.integral(expr))
    t, y = _unwrap(data, expr)
    if len(t) == 1:
        return 0.0
    return float(np.trapz(np.real(y), t))


def average(data, expr=None):
    raw = data.raw if hasattr(data, "raw") else data
    if expr is not None and hasattr(raw, "avg") and not hasattr(data, "results"):
        return float(raw.avg(expr))
    t, y = _unwrap(data, expr)
    span = t[-1] - t[0]
    return float(np.trapz(np.real(y), t) / span) if span > 0 else float(np.real(y[-1]))


mean = average


def rms(data, expr=None):
    raw = data.raw if hasattr(data, "raw") else data
    if expr is not None and hasattr(raw, "rms") and not hasattr(data, "results"):
        return float(raw.rms(expr))
    t, y = _unwrap(data, expr)
    span = t[-1] - t[0]
    if span <= 0:
        return float(abs(y[-1]))
    return float(math.sqrt(max(np.trapz(np.real(y)**2, t) / span, 0.0)))


def peak(data, expr=None):
    raw = data.raw if hasattr(data, "raw") else data
    if expr is not None and hasattr(raw, "peak") and not hasattr(data, "results"):
        return dict(raw.peak(expr))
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
    t, y = _check(np.asarray(t, float), np.asarray(y, float))
    out = []
    for i in range(len(t)-1):
        y0, y1 = y[i]-level, y[i+1]-level
        if y0 == 0:
            tc = t[i]
        elif y0*y1 > 0:
            continue
        elif y1 == y0:
            continue
        else:
            tc = t[i] + (t[i+1]-t[i]) * (-y0)/(y1-y0)
        slope = y1-y0
        if direction and ((direction > 0 and slope <= 0) or (direction < 0 and slope >= 0)):
            continue
        if not out or tc != out[-1]:
            out.append(float(tc))
    return np.asarray(out, float)


def crossings(data, level=0.0, direction=0, expr=None):
    return _crossings(*_unwrap(data, expr), float(level), int(direction))


def rise_time(data, low=0.1, high=0.9, expr=None, occurrence=1):
    t, y = _check(*_unwrap(data, expr))
    y = np.real(y)
    lo, hi = float(np.min(y) + low*(np.max(y)-np.min(y))), float(np.min(y) + high*(np.max(y)-np.min(y)))
    a, b = _crossings(t, y, lo, 1), _crossings(t, y, hi, 1)
    if len(a) < occurrence or len(b) < occurrence:
        raise ValueError("rise crossing not found")
    return float(b[occurrence-1] - a[occurrence-1])


def fall_time(data, high=0.9, low=0.1, expr=None, occurrence=1):
    t, y = _check(*_unwrap(data, expr))
    y = np.real(y)
    lo, hi = float(np.min(y) + low*(np.max(y)-np.min(y))), float(np.min(y) + high*(np.max(y)-np.min(y)))
    a, b = _crossings(t, y, hi, -1), _crossings(t, y, lo, -1)
    if len(a) < occurrence or len(b) < occurrence:
        raise ValueError("fall crossing not found")
    return float(b[occurrence-1] - a[occurrence-1])


def settling_time(data, band=0.02, reference=None, expr=None, from_end=True):
    t, y = _check(*_unwrap(data, expr))
    y = np.real(y)
    ref = float(y[-1] if reference is None else reference)
    width = abs(ref) * abs(float(band))
    if width == 0:
        width = abs(float(band))
    good = abs(y-ref) <= width
    if from_end:
        bad = np.flatnonzero(~good)
        return float(t[bad[-1]+1] - t[0]) if len(bad) and bad[-1]+1 < len(t) else float(t[0])
    for i in range(len(t)):
        if np.all(good[i:]):
            return float(t[i]-t[0])
    return math.inf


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
    t, y = _check(*_unwrap(data, expr))
    y = np.real(y)
    if threshold is None:
        threshold = 0.5 * (float(np.min(y)) + float(np.max(y)))
    high = y >= threshold
    return float(np.trapz(high.astype(float), t) / (t[-1]-t[0])) if t[-1] > t[0] else float(high[-1])


def fft(data, expr=None, window="hann", n=None, detrend=True):
    t, y = _check(*_unwrap(data, expr, events=False))
    complex_input = np.iscomplexobj(y)
    y = np.asarray(y, complex)
    if len(t) < 2:
        return np.asarray([0.0]), np.asarray([complex(y[0])])
    count = len(t) if n is None else int(n)
    if count < 2:
        raise ValueError("FFT length must be at least two")
    # Treat a finite record as one analysis window.  Excluding the repeated
    # endpoint keeps an integer-cycle tone on an FFT bin.
    uniform = np.linspace(t[0], t[-1], len(t), endpoint=False)
    values = np.interp(uniform, t, y.real)
    if complex_input:
        values = values + 1j*np.interp(uniform, t, y.imag)
    if detrend:
        values = values - np.mean(values)
    if window is None or str(window).lower() in ("rect", "rectangular", "none"):
        w = np.ones(len(values))
    elif str(window).lower() in ("hann", "hanning"):
        w = np.hanning(len(values))
    elif str(window).lower() == "hamming":
        w = np.hamming(len(values))
    elif str(window).lower() == "blackman":
        w = np.blackman(len(values))
    else:
        raise ValueError("window must be None, hann, hamming or blackman")
    step = (t[-1]-t[0])/len(uniform)
    if complex_input:
        spec = np.fft.fft(values*w, n=count)
        freq = np.fft.fftfreq(count, step)
    else:
        spec = np.fft.rfft(values*w, n=count)
        freq = np.fft.rfftfreq(count, step)
    scale = np.sum(w)/2.0
    return freq, spec/scale


def thd(data, expr=None, fundamental=None, window="hann", harmonics=5):
    if fundamental is not None:
        t, y = _check(*_unwrap(data, expr, events=False))
        y = np.asarray(y, complex)
        f0 = float(fundamental)
        if not np.isfinite(f0) or f0 <= 0:
            raise ValueError("fundamental must be positive and finite")
        y = y - np.mean(y)
        span = t[-1]-t[0]
        if span <= 0:
            return 0.0
        tone = lambda n: 2.0*abs(np.mean(y*np.exp(-2j*np.pi*n*f0*t)))
        fundamental_amplitude = tone(1)
        harmonic_amplitudes = [tone(n) for n in range(2, int(harmonics)+1)]
        return float(np.sqrt(np.sum(np.square(harmonic_amplitudes))) /
                     max(fundamental_amplitude, np.finfo(float).tiny))
    f, s = fft(data, expr, window)
    if len(s) < 3:
        return 0.0
    if fundamental is None:
        k = int(np.argmax(abs(s[1:])) + 1)
    else:
        k = int(np.argmin(abs(f-fundamental)))
    bins = [j*k for j in range(2, int(harmonics)+1) if j*k < len(s)]
    return float(np.sqrt(np.sum(abs(s[bins])**2)) / max(abs(s[k]), np.finfo(float).tiny))


def energy(data, expr=None):
    return integral(data, expr)


def power(data, voltage=None, current=None):
    raw = data.raw if hasattr(data, "raw") else data
    if voltage is None and current is None and isinstance(data, str):
        return float(raw.power(data))
    if voltage is None or current is None:
        if isinstance(voltage, str) and current is None and hasattr(raw, "power") and not hasattr(data, "results"):
            return float(raw.power(voltage))
        raise ValueError("power needs voltage and current expressions")
    if hasattr(raw, "integral_prod") and not hasattr(data, "results"):
        return float(raw.integral_prod(voltage, current)/raw.span)
    tv, vv = _unwrap(data, voltage)
    tc, ii = _unwrap(data, current)
    if not np.array_equal(tv, tc):
        ii = np.interp(tv, tc, np.real(ii))
    return average((tv, np.real(vv)*np.real(ii)))


def efficiency(data, output, input_port):
    raw = data.raw if hasattr(data, "raw") else data
    if hasattr(raw, "power") and not hasattr(data, "results") and isinstance(output, str) and isinstance(input_port, str):
        pout = float(raw.power(output))
        pin = -float(raw.power(input_port))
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
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Attribute)) and isinstance(node, ast.Attribute):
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
