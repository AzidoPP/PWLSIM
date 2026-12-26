"""Shared containers and simulator adapters for public analyses.

The analysis layer deliberately keeps the numerical engine objects intact.  A
result object owns the raw engine result and adds named metadata so callers can
move between exact engine quantities and analysis-level tables without copying
waveforms.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import math
from typing import Any, Mapping

import numpy as np
import pwlsim as P

from .measure import measure as waveform_measure


def as_simulator(system, *, period=None, gates=None, simulator_options=None, precision=None):
    """Return ``(simulator, circuit)`` for a Simulator or Circuit.

    A bare circuit has no time base in the netlist API.  A one-second period
    is used for static analyses, and callers doing dynamic work should supply
    a real period.  Existing simulators are returned without modification.
    The Simulator built for a circuit takes ``precision`` (else the one in ``simulator_options``, else the
    environment variable PWLSIM_PRECISION, else InputError).
    """
    if isinstance(system, P.Simulator):
        return system, system.ckt
    if hasattr(system, "ckt") and isinstance(system.ckt, P.Circuit):
        return system, system.ckt
    if isinstance(system, P.Circuit):
        options = dict(simulator_options or {})
        if precision is not None:
            options["precision"] = precision
        return P.Simulator(system, 1.0 if period is None else float(period), gates or {}, **options), system
    raise TypeError("analysis expects a pwlsim.Circuit or pwlsim.Simulator")


def named_measures(measures):
    """{name: measure} of the `measures` of a study: None, one measure (an expression string or a callable of the
    result, listed under itself or the function's name) or a mapping of names to measures"""
    if measures is None:
        return {}
    if isinstance(measures, Mapping):
        return {str(name): measure for name, measure in measures.items()}
    if callable(measures):
        return {getattr(measures, "__name__", "value"): measures}
    return {str(measures): measures}


def measure_result(result, measure):
    """one measure of one result: a callable of the result; a name among its scalars; an expression the result
    averages (`avg`); else the name of a waveform measurement (pwlx.analysis.measure)"""
    if callable(measure):
        return measure(result)
    scalars = getattr(result, "scalars", None)
    if scalars and measure in scalars:
        return scalars[measure]
    if hasattr(result, "avg"):
        return result.avg(measure)
    return waveform_measure(result, measure)


def element_setting(element):
    """Value accepted by Circuit.set that preserves the complete source law."""
    return element.p.get("law", element.val)


@contextmanager
def restored(circuit, names, *, only_on_error=False):
    """set the elements `names` back to their present values (a source to its law) when the block ends, or only
    when it raises"""
    before = [(name, element_setting(circuit[name])) for name in names]
    failed = True
    try:
        yield
        failed = False
    finally:
        if failed or not only_on_error:
            for name, value in before:
                circuit.set(name, value)


def source_settings(circuit):
    return {e.name: element_setting(e) for e in circuit.elements if e.kind in ("V", "I")}


def source_values(circuit):
    return {e.name: float(e.val) for e in circuit.elements if e.kind in ("V", "I")}


def switch_gates(circuit):
    """the gates of the switches that the circuit's discrete layer does not drive"""
    driven = {e.name for e in circuit.discrete if e.kind in ("CLK", "CMP")}
    driven.update(bit for e in circuit.discrete if e.kind == "LOG" for bit in e.p["outs"])
    names = []
    for element in circuit.elements:
        if element.kind == "SW":
            gate = element.p.get("gate", element.name)
            if gate not in names and gate not in driven:
                names.append(gate)
    return tuple(names)


def switch_states(result):
    """Map switching element names to the state of the first recorded piece."""
    if not getattr(result, "pieces", None):
        return {}
    key = result.piece_configuration(result.pieces[0]).key
    sim = result.sim
    out = {}
    for i, element in enumerate(sim.net.sw_el):
        out[element.name] = bool(key[i])
    offset = len(sim.net.sw_el)
    for i, element in enumerate(sim.net.d_el):
        out[element.name] = bool(key[offset + i])
    return out


@dataclass
class AnalysisResult:
    """Common result wrapper.

    ``raw`` is usually ``pwlsim.Result`` or ``pwlsim.ACResult``.  Attribute
    access and item access are delegated, preserving the complete engine API.
    """

    raw: Any
    name: str = "analysis"
    scalars: dict[str, Any] = field(default_factory=dict)
    waveforms: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __getattr__(self, name):
        raw = object.__getattribute__(self, "raw")
        return getattr(raw, name)

    def __getitem__(self, key):
        return self.raw[key]

    @property
    def result(self):
        return self.raw

    def wave(self, expr, events=True):
        if hasattr(self.raw, "wave"):
            return self.raw.wave(expr, events=events)
        return self.waveforms[expr]

    def measure(self, operation, *args, **kwargs):
        return waveform_measure(self.raw, operation, *args, **kwargs)

    def summary(self, exprs=()):
        if hasattr(self.raw, "summary"):
            return self.raw.summary(exprs)
        lines = [f"{self.name} result"]
        lines.extend(f"  {k}: {v}" for k, v in self.scalars.items())
        return "\n".join(lines)


@dataclass
class RunResult:
    """A sequence of contiguous transient results.

    Engine results remain available in ``results``.  The integral quantities (``integral``, ``integral_sq``,
    ``integral_prod``, ``avg``, ``rms``, ``energy``, ``power``) and ``peak`` are exact over all of them; other
    attributes delegate to the last one.
    """

    results: tuple[Any, ...]
    name: str = "transient"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        self.results = tuple(self.results)
        if not self.results:
            raise ValueError("at least one transient result is required")

    @property
    def raw(self):
        return self.results[-1]

    @property
    def final(self):
        return self.results[-1]

    @property
    def t0(self):
        return self.results[0].t0

    @property
    def t1(self):
        return self.results[-1].t1

    @property
    def span(self):
        return self.t1 - self.t0

    @property
    def events(self):
        return tuple(event for result in self.results for event in result.events)

    def __getattr__(self, name):
        return getattr(self.raw, name)

    def wave(self, expr, events=True):
        """the sampled traces of the runs joined.  With events a joint has the value at the end of the run before it and,
        where a changed element makes the signal jump, the first one of the run after it"""
        times, values = [], []
        for index, result in enumerate(self.results):
            t, y = result.wave(expr, events=events)
            if events and index and len(t):
                previous = self.results[index - 1]
                end = previous.value(expr, "end")
                if times[-1][-1] < previous.t1:
                    times.append(np.array([previous.t1]))
                    values.append(np.array([end]))
                start = result.value(expr, "start")
                keep = t > previous.t1
                t, y = t[keep], y[keep]
                if start != end:
                    t, y = np.append(previous.t1, t), np.append(start, y)
            times.append(t)
            values.append(y)
        return (np.concatenate(times) if times else np.empty(0),
                np.concatenate(values) if values else np.empty(0))

    def samples(self, expr):
        return self.wave(expr, events=False)

    def peak(self, expr):
        """exact extrema over all runs: dict(max, t_max, min, t_min)"""
        found = [result.peak(expr) for result in self.results]
        high, low = max(found, key=lambda p: p["max"]), min(found, key=lambda p: p["min"])
        return {"max": high["max"], "t_max": high["t_max"], "min": low["min"], "t_min": low["t_min"]}

    def integral_sq(self, expr):
        return math.fsum(result.integral_sq(expr) for result in self.results)

    def integral_prod(self, first, second):
        return math.fsum(result.integral_prod(first, second) for result in self.results)

    def energy(self, name):
        """energy absorbed by an element over all runs"""
        return math.fsum(result.energy(name) for result in self.results)

    def power(self, name):
        return self.energy(name) / self.span

    def integral(self, expr):
        """exact int y dt over all runs"""
        return math.fsum(result.integral(expr) for result in self.results)

    def avg(self, expr):
        return self.integral(expr) / self.span

    average = avg

    def rms(self, expr):
        return math.sqrt(max(self.integral_sq(expr) / self.span, 0.0))


@dataclass
class DCResult:
    """All admissible static branches found by ``dc_operating_point``."""

    solutions: tuple[Any, ...]
    gates: tuple[Mapping[str, int], ...]
    values: tuple[dict[str, float], ...]
    selected: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def raw(self):
        return self.solutions[self.selected]

    @property
    def result(self):
        return self.raw

    def __getattr__(self, name):
        return getattr(self.raw, name)

    def __iter__(self):
        return iter(self.solutions)

    def branch(self, index):
        return self.solutions[index]


@dataclass
class DCSweepResult:
    parameter: str
    values: np.ndarray
    forward: tuple[Any, ...]
    reverse: tuple[Any, ...]
    forward_measurements: dict[str, np.ndarray]
    reverse_measurements: dict[str, np.ndarray]
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def hysteresis(self):
        return {name: (self.forward_measurements[name], self.reverse_measurements[name])
                for name in self.forward_measurements}


@dataclass
class ACResult:
    """Analysis-level view of a fixed-configuration or periodic AC result."""

    raw: Any
    frequencies: np.ndarray
    transfers: dict[str, np.ndarray] = field(default_factory=dict)
    poles: np.ndarray | None = None
    zeros: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __getattr__(self, name):
        return getattr(self.raw, name)

    @property
    def f(self):
        return self.frequencies

    def transfer(self, output, source):
        if hasattr(self.raw, "transfer"):
            return self.raw.transfer(output, source)
        return self.transfers[(source, output)]

    def magnitude(self, output, source):
        return np.abs(self.transfer(output, source))

    def phase(self, output, source, degrees=True):
        value = np.unwrap(np.angle(self.transfer(output, source)))
        return np.rad2deg(value) if degrees else value

    def bode(self, output, source):
        gain = self.transfer(output, source)
        return 20.0 * np.log10(np.maximum(np.abs(gain), np.finfo(float).tiny)), np.rad2deg(np.unwrap(np.angle(gain)))

    def impedance(self, source):
        return self.raw.zin(source)
