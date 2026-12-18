"""Convenience analyses built on the generic analysis layer.

Names in this module describe common power-stage test situations.  The
implementation only changes ordinary source, resistor, or gate parameters, so
the same functions also work on general PWL filters, oscillators, and logic
circuits when the caller supplies the appropriate element names.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import pickle
from pathlib import Path

import numpy as np
import pwlsim as P

from ._common import AnalysisResult, RunResult, as_simulator, source_settings, source_values
from .core import ac_periodic, time_fra
from .measure import average, efficiency as measure_efficiency, peak, peak_to_peak, power, rms


def _raw(value):
    return value.raw if isinstance(value, AnalysisResult) else value


def _continuation(raw):
    """Continuation fields are explicit on transients and stored in POP info."""
    return dict(key0=raw.final_key,
                gv0=getattr(raw, "final_gv", raw.info.get("gv0", {})),
                pending0=getattr(raw, "final_pending", raw.info.get("pending", [])),
                suppress0=getattr(raw, "final_suppress", raw.info.get("suppress", [])))


def _start_state(sim, start, initial):
    raw = _raw(start) if start is not None else None
    if raw is not None:
        return (raw.x1, _continuation(raw), raw.t1)
    if initial is None:
        return None, {}, 0.0
    return initial, {}, 0.0


def _run_intervals(sim, circuit, intervals, *, start=None, initial=None, nsamp=200):
    state, continuation, t = _start_state(sim, start, initial)
    results = []
    for stop, changes in intervals:
        stop = float(stop)
        if stop <= t:
            raise ValueError("interval end times must be strictly increasing")
        for name, value in changes.items():
            circuit.set(name, float(value))
        kwargs = dict(continuation)
        if state is not None:
            kwargs["x0"] = state
        result = sim.transient(stop, t0=t, nsamp=int(nsamp), **kwargs)
        results.append(result)
        state = result.x1
        continuation = dict(key0=result.final_key, gv0=result.final_gv,
                            pending0=result.final_pending, suppress0=result.final_suppress)
        t = stop
    return RunResult(tuple(results), metadata={"continuation": continuation,
                                                "state": state, "time": t})


def _ramp_values(start, final, duration, points):
    return [(duration * (i+1) / points, start + (final-start) * (i+1) / points)
            for i in range(points)]


def startup(system, *, input_source=None, target=None, duration=0.0, points=16,
            soft_start=None, prebias=None, stop=None, period=None, gates=None,
            start=None, nsamp=200, precision=None):
    """Start from zero stored energy with an optional input and reference ramp.

    ``soft_start`` is a mapping from source names to final values or a mapping
    to ``(initial, final)`` pairs.  ``prebias`` uses engine state names and is
    applied before the first interval.  A final ``stop`` extends the run after
    the ramp for observing regulation.  The functions of this module build the Simulator of a circuit with
    ``precision`` (else the environment variable PWLSIM_PRECISION, else InputError); a Simulator brings its own.
    """
    sim, circuit = as_simulator(system, period=period, gates=gates, precision=precision)
    baseline = source_settings(circuit)
    duration = float(duration)
    if duration < 0 or not math.isfinite(duration):
        raise ValueError("duration must be finite and nonnegative")
    if input_source is not None:
        target = float(circuit[input_source].val if target is None else target)
        ramp = {input_source: (0.0, target)}
    else:
        ramp = {}
    for name, value in dict(soft_start or {}).items():
        if isinstance(value, (tuple, list)):
            ramp[name] = (float(value[0]), float(value[1]))
        else:
            ramp[name] = (0.0, float(value))
    if not ramp and input_source is None:
        ramp = {name: (0.0, value) for name, value in source_values(circuit).items()}
    if points < 1:
        raise ValueError("points must be positive")
    initial = prebias
    if initial is None:
        initial = {name: 0.0 for name in sim.state_names}
    intervals = []
    if duration > 0:
        for i in range(int(points)):
            changes = {name: a + (b-a)*(i+1)/points for name, (a, b) in ramp.items()}
            intervals.append((duration*(i+1)/points, changes))
    elif ramp:
        intervals.append((max(float(getattr(sim, "T", 1.0)), 1e-12),
                          {name: b for name, (_, b) in ramp.items()}))
    final_stop = float(stop) if stop is not None else (intervals[-1][0] if intervals else max(float(getattr(sim, "T", 1.0)), 1e-12))
    if final_stop > (intervals[-1][0] if intervals else 0.0):
        final = {name: b for name, (_, b) in ramp.items()}
        intervals.append((final_stop, final))
    try:
        return _run_intervals(sim, circuit, intervals, start=start, initial=initial, nsamp=nsamp)
    finally:
        for name, value in baseline.items():
            circuit.set(name, value)


def transient_from_orbit(orbit, duration, *, changes=None, nsamp=200):
    """Start a perturbation directly from a recorded periodic orbit."""
    raw = _raw(orbit)
    if getattr(raw, "kind", None) not in ("steady_state", "autonomous"):
        raise ValueError("orbit must be a recorded periodic or autonomous result")
    sim, circuit = raw.sim, raw.sim.ckt
    baseline = source_settings(circuit)
    try:
        for name, value in dict(changes or {}).items():
            circuit.set(name, float(value))
        result = sim.transient(raw.t1 + float(duration), t0=raw.t1, x0=raw.x1,
                               **_continuation(raw), nsamp=int(nsamp))
        return AnalysisResult(result, "orbit_transient", metadata={"orbit": raw})
    finally:
        for name, value in baseline.items():
            circuit.set(name, value)


transient_from_periodic = transient_from_orbit


def load_step(system, load, initial_value, final_value, duration, *, start=None,
              period=None, gates=None, nsamp=200, precision=None):
    """Apply a load step or release.  A release is represented by ``final_value``."""
    sim, circuit = as_simulator(system, period=period, gates=gates, precision=precision)
    baseline = source_settings(circuit)
    load_original = baseline.get(load, circuit[load].val)
    try:
        circuit.set(load, float(initial_value))
        if start is None:
            before = sim.steady_state(nsamp=max(2, nsamp))
            run_start = before
        else:
            run_start = start
        circuit.set(load, float(final_value))
        raw = _raw(run_start)
        result = sim.transient(raw.t1 + float(duration), t0=raw.t1, x0=raw.x1,
                               **_continuation(raw), nsamp=int(nsamp))
        return AnalysisResult(result, "load_step", metadata={"load": load,
                                                                "initial": initial_value,
                                                                "final": final_value,
                                                                "operating_point": run_start})
    finally:
        for name, value in baseline.items():
            circuit.set(name, value)
        circuit.set(load, load_original)


def line_step(system, source, initial_value, final_value, duration, *, start=None,
              period=None, gates=None, nsamp=200, precision=None):
    """Apply an input line step to a source element."""
    return _source_step(system, source, initial_value, final_value, duration,
                        "line_step", start=start, period=period, gates=gates, nsamp=nsamp, precision=precision)


def line_ramp(system, source, initial_value, final_value, duration, *, points=16,
              start=None, period=None, gates=None, nsamp=200, precision=None):
    """Apply a finite-slope line ramp with exact piecewise-constant updates."""
    sim, circuit = as_simulator(system, period=period, gates=gates, precision=precision)
    baseline = source_settings(circuit)
    try:
        circuit.set(source, float(initial_value))
        raw_start = _raw(start) if start is not None else sim.steady_state(nsamp=max(2, nsamp))
        values = [(raw_start.t1 + float(duration)*(i+1)/int(points),
                   {source: float(initial_value) + (float(final_value)-float(initial_value))*(i+1)/int(points)})
                  for i in range(int(points))]
        return _run_intervals(sim, circuit, values, start=raw_start, nsamp=nsamp)
    finally:
        for name, value in baseline.items():
            circuit.set(name, value)


def load_release(system, load, initial_value, duration, *, period=None, gates=None,
                 start=None, nsamp=200, precision=None):
    """Release a load by setting its scalar value to an effectively open circuit."""
    element = system.ckt[load] if isinstance(system, P.Simulator) else system[load]
    final = np.inf if element.kind == "R" else 0.0
    if element.kind == "R" and not np.isfinite(final):
        final = 1e30
    return load_step(system, load, initial_value, final, duration, start=start,
                     period=period, gates=gates, nsamp=nsamp, precision=precision)


def _source_step(system, source, initial, final, duration, name, *, start, period, gates, nsamp, precision):
    sim, circuit = as_simulator(system, period=period, gates=gates, precision=precision)
    baseline = source_settings(circuit)
    try:
        circuit.set(source, float(initial))
        raw_start = _raw(start) if start is not None else sim.steady_state(nsamp=max(2, nsamp))
        circuit.set(source, float(final))
        raw = sim.transient(raw_start.t1 + float(duration), t0=raw_start.t1,
                            x0=raw_start.x1, **_continuation(raw_start), nsamp=int(nsamp))
        return AnalysisResult(raw, name, metadata={"source": source, "initial": initial, "final": final})
    finally:
        for name_, value in baseline.items():
            circuit.set(name_, value)


def short_circuit(system, load, *, initial_value=None, short_value=1e-6,
                  duration=0.0, recovery_value=None, recovery_time=None,
                  period=None, gates=None, nsamp=200, precision=None):
    """Short a load and optionally restore it after a fault interval."""
    sim, circuit = as_simulator(system, period=period, gates=gates, precision=precision)
    baseline = source_settings(circuit)
    load_original = baseline.get(load, circuit[load].val)
    original = circuit[load].val if initial_value is None else float(initial_value)
    try:
        circuit.set(load, original)
        orbit = sim.steady_state(nsamp=max(2, nsamp))
        circuit.set(load, float(short_value))
        first = sim.transient(orbit.t1 + float(duration), t0=orbit.t1, x0=orbit.x1,
                              **_continuation(orbit), nsamp=int(nsamp))
        parts = [first]
        if recovery_time is not None:
            circuit.set(load, original if recovery_value is None else float(recovery_value))
            second = sim.transient(first.t1 + float(recovery_time), t0=first.t1,
                                   x0=first.x1, **_continuation(first), nsamp=int(nsamp))
            parts.append(second)
        return RunResult(tuple(parts), "short_circuit", {"load": load, "short_value": short_value,
                                                           "recovered": recovery_time is not None})
    finally:
        for name, value in baseline.items():
            circuit.set(name, value)
        circuit.set(load, load_original)


def shutdown(system, source, *, initial_value=None, duration=0.0, points=16,
             final_value=0.0, period=None, gates=None, nsamp=200, precision=None):
    """Ramp a source down and record the non-steady-state shutdown response."""
    sim, circuit = as_simulator(system, period=period, gates=gates, precision=precision)
    baseline = source_settings(circuit)
    value = circuit[source].val if initial_value is None else float(initial_value)
    if int(points) < 1:
        raise ValueError("points must be positive")
    try:
        circuit.set(source, value)
        orbit = sim.steady_state(nsamp=max(2, nsamp))
        intervals = [(orbit.t1 + float(duration)*(i+1)/points,
                      {source: value + (final_value-value)*(i+1)/points})
                     for i in range(int(points)) if duration > 0]
        if not intervals:
            intervals = [(orbit.t1 + max(float(duration), sim.T), {source: final_value})]
        else:
            intervals[-1] = (orbit.t1 + float(duration), {source: float(final_value)})
        return _run_intervals(sim, circuit, intervals, start=orbit, nsamp=nsamp)
    finally:
        for name, value in baseline.items():
            circuit.set(name, value)


@dataclass
class Snapshot:
    time: float
    state: np.ndarray
    key: tuple
    gates: object
    pending: list
    suppress: object
    sources: dict[str, float]
    period: float
    gate_values: object = None
    metadata: dict = field(default_factory=dict)

    @classmethod
    def from_result(cls, result):
        return cls(time=float(result.t1), state=np.asarray(result.x1, float).copy(),
                   key=tuple(result.final_key), gates=dict(result.sim.gates),
                   pending=list(result.final_pending), suppress=result.final_suppress,
                   sources=source_values(result.sim.ckt), period=float(result.sim.T),
                   gate_values=result.final_gv, metadata={})

    def save(self, path):
        path = Path(path)
        with path.open("wb") as stream:
            pickle.dump(self, stream, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path):
        with Path(path).open("rb") as stream:
            value = pickle.load(stream)
        if not isinstance(value, cls):
            raise TypeError("snapshot file does not contain a pwlx.analysis Snapshot")
        return value


def long_transient(system, stop, *, period=None, gates=None, initial=None,
                   nsamp=200, decimate=1, snapshot_interval=None, snapshot_path=None,
                   precision=None, **options):
    """Run a long transient with decimated recording and optional snapshots."""
    if not math.isfinite(float(stop)) or float(stop) <= 0:
        raise ValueError("stop must be positive and finite")
    sim, circuit = as_simulator(system, period=period, gates=gates, precision=precision)
    decimate = max(1, int(decimate))
    if snapshot_interval is None:
        result = sim.transient(float(stop), x0=initial, nsamp=max(1, int(nsamp)//decimate), **options)
        snapshots = [Snapshot.from_result(result)] if snapshot_path else []
    else:
        snapshots, parts, state, continuation, t = [], [], initial, {}, 0.0
        while t < float(stop) - 1e-15 * max(1.0, float(stop)):
            end = min(float(stop), t + float(snapshot_interval))
            kwargs = dict(continuation)
            if state is not None:
                kwargs["x0"] = state
            part = sim.transient(end, t0=t, nsamp=max(1, int(nsamp)//decimate), **kwargs)
            parts.append(part)
            snapshot = Snapshot.from_result(part)
            snapshots.append(snapshot)
            state = part.x1
            continuation = dict(key0=part.final_key, gv0=part.final_gv,
                                pending0=part.final_pending, suppress0=part.final_suppress)
            t = end
        result = RunResult(tuple(parts), "long_transient")
    if snapshot_path:
        path = Path(snapshot_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        snapshots[-1].save(path)
    if isinstance(result, RunResult):
        result.metadata.update(snapshots=snapshots, decimate=decimate)
        return result
    return AnalysisResult(result, "long_transient", metadata={"snapshots": snapshots, "decimate": decimate})


def restart_from_snapshot(system, snapshot, stop, *, period=None, gates=None, nsamp=200, precision=None):
    """Continue a transient from a :class:`Snapshot`."""
    if isinstance(snapshot, (str, Path)):
        snapshot = Snapshot.load(snapshot)
    sim, circuit = as_simulator(system, period=period or snapshot.period, gates=snapshot.gates,
                                precision=precision)
    for name, value in snapshot.sources.items():
        if name in circuit:
            circuit.set(name, value)
    result = sim.transient(float(stop), t0=snapshot.time, x0=snapshot.state,
                           key0=snapshot.key, gv0=(snapshot.gate_values if snapshot.gate_values is not None
                                                   else snapshot.gates),
                           pending0=snapshot.pending, suppress0=snapshot.suppress,
                           nsamp=int(nsamp))
    return AnalysisResult(result, "restart", metadata={"snapshot": snapshot})


@dataclass
class SteadyStateReport:
    result: object
    efficiency: float
    losses: dict[str, float]
    ripple: dict[str, float]
    stress: dict[str, dict[str, float]]
    switching: dict[str, tuple[dict, ...]]
    balance: dict[str, float]


def steady_state_report(orbit, *, expressions=(), input_port=None, output_port=None,
                        stress_elements=None):
    """Return converter-oriented loss, ripple, stress, and switching tables.

    Input power: ``input_port``'s delivered power, else the balance's P_in.  Efficiency is the output port's power
    over the input power; without ``output_port`` it is NaN.  Every expression of ``expressions`` must be readable
    (an unknown one raises); stress entries of ``stress_elements`` likewise, while the default element list skips
    quantities an element does not have."""
    result = _raw(orbit)
    losses = dict(result.losses())
    balance = result.balance()
    if input_port is None:
        input_power = balance["P_in"]
    else:
        input_power = -float(result.power(input_port))
    if output_port is None:
        output_power = math.nan
    else:
        output_power = float(result.power(output_port))
    eff = output_power/input_power if input_power else math.nan
    ripple = {str(expr): float(peak_to_peak(result, expr)) for expr in expressions}
    stress = {}
    for element in (stress_elements or [e.name for e in result.sim.ckt.elements
                                         if e.kind in ("R", "SW", "D", "L", "C", "CQ")]):
        item = {}
        for suffix in ("v", "i"):
            expr = f"{element}.{suffix}"
            try:
                item[f"{suffix}_peak"] = float(max(abs(result.peak(expr)["max"]), abs(result.peak(expr)["min"])))
                item[f"{suffix}_rms"] = float(rms(result, expr))
                item[f"{suffix}_average"] = float(average(result, expr))
            except (P.PWLError, KeyError, ValueError):
                if stress_elements is not None:
                    raise
        if item:
            stress[element] = item
    switching = {}
    for element in result.sw_names:
        try:
            rows = []
            for row in result.switching(element):
                row = dict(row)
                vtol = 1e-8 * max(1.0, abs(row["v_before"]), abs(row["v_after"]))
                itol = 1e-8 * max(1.0, abs(row["i_before"]), abs(row["i_after"]))
                row["commutation"] = "soft" if abs(row["v_before"]) <= vtol or abs(row["i_before"]) <= itol else "hard"
                rows.append(row)
            switching[element] = tuple(rows)
        except P.PWLError:
            switching[element] = ()
    return SteadyStateReport(result, float(eff), losses, ripple, stress, switching, balance)


@dataclass
class FrequencyAnalysis:
    frequencies: np.ndarray
    response: np.ndarray
    margins: object = None
    model: object = None


def loop_gain(orbit, inputs, outputs, injection, frequencies):
    model = ac_periodic(orbit, inputs, outputs).raw
    gain = model.loop_gain(injection, frequencies)
    return FrequencyAnalysis(np.asarray(frequencies, float), np.asarray(gain), model.margins(injection, frequencies), model)


def control_to_output(orbit, inputs, outputs, input_name, output_name, frequencies):
    model = ac_periodic(orbit, inputs, outputs).raw
    response = model.transfer(input_name, output_name, frequencies)
    return FrequencyAnalysis(np.asarray(frequencies, float), np.asarray(response), model=model)


def line_to_output(orbit, inputs, outputs, input_name, output_name, frequencies):
    return control_to_output(orbit, inputs, outputs, input_name, output_name, frequencies)


def output_impedance(orbit, inputs, outputs, injection, voltage, current, frequencies):
    model = ac_periodic(orbit, inputs, outputs).raw
    response = model.impedance(frequencies, injection=injection, voltage=voltage, current=current)
    return FrequencyAnalysis(np.asarray(frequencies, float), np.asarray(response), model=model)


def input_impedance(orbit, inputs, outputs, injection, voltage, current, frequencies):
    return output_impedance(orbit, inputs, outputs, injection, voltage, current, frequencies)


def middlebrook_check(output_impedance, source_impedance, *, margin_db=0.0):
    """Return whether a source impedance stays below the measured output impedance."""
    zo = np.asarray(output_impedance, complex)
    zs = np.asarray(source_impedance, complex)
    if zo.shape != zs.shape:
        raise ValueError("source and output impedances must have equal shape")
    ratio_db = 20*np.log10(np.maximum(abs(zo/zs), np.finfo(float).tiny))
    return {"pass": bool(np.all(ratio_db >= float(margin_db))),
            "minimum_margin_db": float(np.min(ratio_db)), "margin_db": ratio_db}


def multi_tone(orbit, inputs, outputs, tones, phasors):
    model = ac_periodic(orbit, inputs, outputs).raw
    tones = np.asarray(tones, float)
    return {float(f): model.real_tone(float(f), phasors) for f in tones}


@dataclass
class AveragedModel:
    frequencies: np.ndarray
    response: np.ndarray
    poles: np.ndarray
    zeros: np.ndarray
    numerator: np.ndarray
    denominator: np.ndarray

    def __call__(self, frequency):
        s = 2j*np.pi*np.asarray(frequency, float)
        return np.polyval(self.numerator, s)/np.polyval(self.denominator, s)


def averaged_model(frequencies, response, order=2):
    from .core import _fit_poles_zeros
    frequencies = np.asarray(frequencies, float)
    response = np.asarray(response, complex)
    poles, zeros = _fit_poles_zeros(frequencies, response, int(order))
    # Refit coefficients using the pole/zero roots and a least-squares gain.
    denominator = np.poly(poles) if len(poles) else np.array([1.0])
    numerator = np.poly(zeros) if len(zeros) else np.array([1.0])
    s = 2j*np.pi*frequencies
    basis = np.polyval(numerator, s)/np.polyval(denominator, s)
    gain = np.vdot(basis, response)/max(float(np.vdot(basis, basis).real), 1e-300)
    numerator = numerator * gain
    return AveragedModel(frequencies, response, poles, zeros, numerator, denominator)


__all__ = [name for name in globals() if not name.startswith("_")]
