"""Generic piecewise-linear analyses.

These functions are intentionally circuit-agnostic.  Converter tests in
``converter.py`` compose them with source and load perturbations.
"""

from __future__ import annotations

from dataclasses import replace
import itertools
import math
from typing import Callable, Mapping, Sequence

import numpy as np
import pwlsim as P

from ._common import (ACResult, AnalysisResult, DCResult, DCSweepResult,
                      as_simulator, clone_circuit, element_setting,
                      switch_gates, switch_states)


def _is_deck(system):
    return hasattr(system, "elements") and hasattr(system, "analysis") and not isinstance(system, P.Circuit)


def _gate_combinations(circuit, gates, branches):
    names = switch_gates(circuit)
    if not branches:
        return (dict(gates or {}),)
    given = dict(gates or {})
    if not names:
        return (given,)
    choices = []
    for name in names:
        if name in given:
            choices.append((int(bool(given[name])),))
        else:
            choices.append((0, 1))
    return tuple({**given, **dict(zip(names, values))}
                 for values in itertools.product(*choices))


def _result_states(result):
    if not getattr(result, "pieces", None):
        return {}
    return switch_states(result)


def _continuation(result):
    return dict(key0=result.final_key,
                gv0=getattr(result, "final_gv", result.info.get("gv0", {})),
                pending0=getattr(result, "final_pending", result.info.get("pending", [])),
                suppress0=getattr(result, "final_suppress", result.info.get("suppress", [])))


def _measure_values(result, measures):
    if measures is None:
        return {}
    if callable(measures):
        measures = {getattr(measures, "__name__", "value"): measures}
    values = {}
    for name, expression in dict(measures).items():
        values[name] = float(expression(result) if callable(expression) else result.avg(expression))
    return values


def _static_gates(gates, period):
    """Reduce constant gate schedules to their bit assignments."""
    names = list(gates or {})
    levels, edges = P._compile_gates(gates, period, names)
    if edges:
        name = names[edges[0][1]]
        raise ValueError(f"DC requires a fixed switch state for {name!r}, got {gates[name]!r}")
    return dict(zip(names, map(int, levels)))


def dc_operating_point(system, *, period=None, gates=None, branches=True,
                       measures=None, nsamp=2, precision=None, **solve_options):
    """Solve the static operating point and retain every explicit switch branch.

    A circuit without a clock is solved by a one-period shooting map with no
    scheduled edges.  Explicit switch gates are enumerated when ``branches``
    is true.  Diode complementarity is resolved by the engine for each branch.
    ``solutions`` therefore contains the physically admissible diode state for
    each explicit switch assignment instead of silently selecting one branch.
    A gate held constant over the period by a schedule counts as that fixed state; a gate schedule with edges (PWM)
    has no static operating point and raises ValueError naming the gate.
    ``precision``: the Simulator's setting for a circuit or deck (else PWLSIM_PRECISION, else InputError); a Simulator
    brings its own, which the simulators of further branches inherit.
    """
    if _is_deck(system):
        from pwlx.netlist.circuit import simulator as deck_simulator
        sim = deck_simulator(system, precision=precision)
        _static_gates(sim.gates, sim.T)
        result = sim.steady_state(nsamp=max(1, int(nsamp)), **solve_options)
        return DCResult((result,), (dict(getattr(sim, "gates", {})),),
                        (_measure_values(result, measures),), metadata={"branches": 1})
    sim, circuit = as_simulator(system, period=period, gates=gates, precision=precision)
    fixed = gates if gates is not None else getattr(sim, "gates", {})
    fixed = _static_gates(fixed, sim.T)
    combinations = _gate_combinations(circuit, fixed, branches)
    solutions, used_gates, values = [], [], []
    base_period = float(getattr(sim, "T", period if period is not None else 1.0))
    for assignment in combinations:
        if isinstance(system, P.Simulator) and len(combinations) == 1 and (gates is None or assignment == sim.gates):
            candidate = sim
        else:
            candidate = P.Simulator(clone_circuit(circuit), base_period, assignment, precision=sim.precision)
        result = candidate.steady_state(nsamp=max(1, int(nsamp)), **solve_options)
        solutions.append(result)
        used_gates.append(dict(assignment))
        values.append(_measure_values(result, measures))
    if not solutions:
        raise P.ConvergenceError("no admissible DC operating point was found")
    return DCResult(tuple(solutions), tuple(used_gates), tuple(values), metadata={
        "branches": len(solutions), "switch_gates": switch_gates(circuit),
        "states": tuple(_result_states(r) for r in solutions),
    })


def _set_parameter(circuit, parameter, value):
    """Set a source or element value using the public Circuit API."""
    element = circuit[parameter]
    if element.kind in ("V", "I", "R", "C", "L", "CQ", "K", "XF"):
        circuit.set(parameter, value)
    else:
        raise ValueError(f"DC sweep parameter {parameter!r} is not a scalar element value")


def _sweep_direction(system, parameter, values, measures, direction, *, period, gates, precision, solve_options):
    sim, circuit = as_simulator(system, period=period, gates=gates, precision=precision)
    parameter_restore = element_setting(circuit[parameter])
    previous = None
    records, measured = [], {}
    try:
        for index in direction:
            point = float(values[index])
            _set_parameter(circuit, parameter, point)
            options = dict(solve_options)
            if previous is not None:
                options.update(x0=previous.x1, **_continuation(previous), n_init=0)
            try:
                result = sim.steady_state(**options)
            except (P.PWLError, np.linalg.LinAlgError):
                # A fresh solve is useful when a hysteretic branch disappears.
                result = sim.steady_state(**solve_options)
            records.append(result)
            previous = result
            for name, expression in dict(measures or {}).items():
                value = expression(result) if callable(expression) else result.avg(expression)
                measured.setdefault(name, []).append(float(value))
    finally:
        circuit.set(parameter, parameter_restore)
    return tuple(records), {name: np.asarray(values_, float) for name, values_ in measured.items()}


def dc_sweep(system, parameter, values, *, measures=None, both_directions=True,
             period=None, gates=None, precision=None, **solve_options):
    """Trace a DC transfer curve, retaining forward and reverse hysteresis paths (``precision`` as for
    dc_operating_point)."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not len(values) or not np.all(np.isfinite(values)):
        raise ValueError("values must be a finite one-dimensional sequence")
    forward, f_meas = _sweep_direction(system, parameter, values, measures,
                                       range(len(values)), period=period, gates=gates, precision=precision,
                                       solve_options=solve_options)
    if both_directions:
        reverse_indices = range(len(values)-1, -1, -1)
        reverse, r_meas = _sweep_direction(system, parameter, values, measures,
                                            reverse_indices, period=period, gates=gates, precision=precision,
                                            solve_options=solve_options)
    else:
        reverse, r_meas = forward, f_meas
    return DCSweepResult(str(parameter), values, forward, reverse, f_meas, r_meas,
                         {"both_directions": bool(both_directions)})


def transient(system, stop, *, period=None, gates=None, initial=None, start=0.0,
              nsamp=200, record=True, simulator_options=None, measures=None,
              outputs=(), precision=None, **options):
    """Run a generic transient from arbitrary initial state (``precision`` as for dc_operating_point)."""
    if _is_deck(system):
        from pwlx.netlist.analysis import simulate as simulate_deck
        result = simulate_deck(system, nsamp=int(nsamp), precision=precision)
        return AnalysisResult(result, "transient", metadata={"deck": True})
    sim, _ = as_simulator(system, period=period, gates=gates, simulator_options=simulator_options,
                          precision=precision)
    options = dict(options)
    if initial is not None:
        options["x0"] = initial
    result = sim.transient(float(stop), t0=float(start), nsamp=int(nsamp), record=record, **options)
    scalars = _measure_values(result, measures)
    waveforms = {str(expr): result.wave(expr) for expr in outputs} if record else {}
    return AnalysisResult(result, "transient", scalars=scalars, waveforms=waveforms,
                          metadata={"initial": initial, "period": sim.T})


def periodic(system, *, period=None, gates=None, initial=None, autonomous_section=None,
             nsamp=1000, measures=None, outputs=(), precision=None, **options):
    """Find a periodic operating point of a driven or autonomous PWL circuit (``precision`` as for
    dc_operating_point)."""
    if _is_deck(system):
        from pwlx.netlist.analysis import simulate as simulate_deck
        result = simulate_deck(system, nsamp=int(nsamp), precision=precision)
        return AnalysisResult(result, "periodic", metadata={"deck": True})
    sim, _ = as_simulator(system, period=period, gates=gates, precision=precision)
    if autonomous_section is None:
        if initial is not None:
            options["x0"] = initial
        result = sim.steady_state(nsamp=int(nsamp), **options)
    else:
        if initial is not None:
            options["x0"] = initial
        result = sim.steady_state_autonomous(autonomous_section, nsamp=int(nsamp), **options)
    scalars = _measure_values(result, measures)
    waveforms = {str(expr): result.wave(expr) for expr in outputs}
    return AnalysisResult(result, "periodic", scalars=scalars, waveforms=waveforms,
                          metadata={"autonomous": autonomous_section is not None})


def autonomous(system, section, *, period=None, gates=None, initial=None, nsamp=1000, precision=None, **options):
    """Convenience alias for an autonomous periodic section solve."""
    return periodic(system, period=period, gates=gates, initial=initial,
                    autonomous_section=section, nsamp=nsamp, precision=precision, **options)


def quasiperiodic(system, periods, stop, *, beat_signal=None, period=None, gates=None,
                  initial=None, nsamp=200, decimate=1, threshold=None, precision=None):
    """Run a long transient for multiple clocks and report the expected beat.

    The core engine records a prescribed time base.  Independent source or
    gate waveforms can therefore be supplied by a netlist deck or an update
    callback, while this wrapper computes the beat period and optionally
    measures it from a selected waveform.
    """
    periods = np.asarray(periods, float)
    if periods.ndim != 1 or len(periods) < 2 or np.any(periods <= 0) or not np.all(np.isfinite(periods)):
        raise ValueError("periods must contain at least two positive finite clock periods")
    freqs = 1.0 / periods
    beat_frequency = float(np.min(np.abs(freqs[:, None]-freqs[None, :])[
        np.triu_indices(len(freqs), 1)]))
    if beat_frequency == 0.0:
        beat_period = math.inf
    else:
        beat_period = 1.0 / beat_frequency
    result = transient(system, stop, period=period, gates=gates, initial=initial,
                       nsamp=max(1, int(nsamp)//max(1, int(decimate))), precision=precision)
    measured = math.nan
    if beat_signal is not None:
        from .measure import frequency
        measured = frequency(result, threshold=threshold, expr=beat_signal)
    result.metadata.update(periods=tuple(periods), beat_frequency=beat_frequency,
                           beat_period=beat_period, measured_beat=measured)
    return result


quasi_periodic = quasiperiodic


def _fit_poles_zeros(frequencies, gain, order):
    """Fit a modest continuous-time rational model to complex AC samples."""
    f = np.asarray(frequencies, float)
    h = np.asarray(gain, complex)
    if f.ndim != 1 or h.ndim != 1 or len(f) != len(h) or order < 1:
        return np.empty(0, complex), np.empty(0, complex)
    s = 2j * np.pi * f
    n = min(int(order), max(0, len(f) - 2))
    if n == 0:
        return np.empty(0, complex), np.empty(0, complex)
    # q(s) = s^n + a[n-1]s^(n-1)+...+a[0], p(s) has degree <= n.
    cols = [h * s**k for k in range(n)]
    cols.extend(-s**k for k in range(n + 1))
    A = np.column_stack(cols)
    b = -h * s**n
    try:
        x = np.linalg.lstsq(A, b, rcond=None)[0]
    except np.linalg.LinAlgError:
        return np.empty(0, complex), np.empty(0, complex)
    den = np.r_[1.0, x[:n][::-1]]
    num = x[n:][::-1]
    poles = np.roots(den)
    zeros = np.roots(num) if np.any(abs(num) > 1e-14 * max(abs(num).max(), 1.0)) else np.empty(0, complex)
    return poles, zeros


def ac_dc(system, frequencies, *, drive=None, output=None, source=None, states=None,
          bias=None, period=None, gates=None, operating_point=None, poles_zeros=True, precision=None):
    """Classical small-signal AC at a DC operating point.

    ``drive`` follows :func:`pwlsim.ac_analysis`.  The configuration is the
    one of ``operating_point`` (switch, diode and segment pair states, CQ
    segments and voltages, mode-block modes; a Result of one configuration),
    ``states`` switch / diode states over it.
    """
    if _is_deck(system):
        from pwlx.netlist.ac import ac as ac_deck
        raw = ac_deck(system)
        return ACResult(raw, np.asarray(raw.f, float), metadata={"deck": True})
    sim, circuit = as_simulator(system, period=period, gates=gates, precision=precision)
    if operating_point is None:
        operating_point = dc_operating_point(sim, branches=False, nsamp=2).raw
    point = getattr(operating_point, "raw", operating_point)
    if states is None:
        states = _result_states(point)
    raw = P.ac_analysis(circuit, frequencies, drive=drive or {}, states=states, bias=bias,
                        operating_point=point if getattr(point, "pieces", None) else None)
    f = np.atleast_1d(np.asarray(frequencies, float))
    poles = zeros = None
    if poles_zeros:
        if getattr(operating_point, "pieces", None):
            alg = operating_point.piece_configuration(operating_point.pieces[0])
            # Store continuous poles in Hz-equivalent units (s/(2*pi)).
            poles = np.linalg.eigvals(np.asarray(alg.A, float)) / (2.0 * np.pi)
        if output is not None and source is not None:
            poles_fit, zeros = _fit_poles_zeros(f, raw.transfer(output, source),
                                                len(poles) if poles is not None else min(4, len(f)-2))
            if poles is None or not len(poles):
                poles = poles_fit
    return ACResult(raw, f, poles=poles, zeros=zeros,
                    metadata={"states": states, "operating_point": operating_point})


def ac_periodic(orbit, inputs, outputs, *, section=None):
    """Build the exact LTP small-signal model around a periodic orbit."""
    from pwlx.smallsignal import linearize
    model = linearize(orbit.raw if isinstance(orbit, AnalysisResult) else orbit,
                      inputs, outputs, section=section)
    return AnalysisResult(model, "ac_periodic", metadata={"inputs": tuple(inputs),
                                                            "outputs": tuple(outputs)})


def ac(system, frequencies, **options):
    """Short name for classical AC at the DC operating point."""
    return ac_dc(system, frequencies, **options)


linear_ac = ac


def dc_ac(system, frequencies, **options):
    """Descriptive alias used by test plans that distinguish DC-biased AC."""
    return ac_dc(system, frequencies, **options)


# Analysis-mode names used by netlist front ends and test plans.
dc = dc_operating_point
operating_point = dc_operating_point
sweep_dc = dc_sweep
pop = periodic
steady_state = periodic
transient_analysis = transient
ac_analysis = ac_dc
small_signal = ac_periodic


def time_fra(system, frequencies, *, source, output, amplitude=1.0, cycles=8,
             samples_per_cycle=32, period=None, gates=None, initial=None,
             settle_cycles=0, source_offset=None, rtol=1e-6, max_settle_cycles=2000, precision=None):
    """Measure a frequency response by piecewise-constant time-domain injection.

    The source is held, in each of ``samples_per_cycle`` steps per injection cycle, at the injected sine's value at
    the step midpoint.  The gain is the ratio of the exact fundamental Fourier coefficients (at the injection
    frequency) of the output and of the held input over at least ``cycles`` whole injection cycles: the output's from the
    engine's exact Fourier integral of every step, the input's in closed form.  Every window (settling and
    measurement) is the smallest whole number of injection cycles after which the clocks, the gate schedule and the
    other sources repeat as well (``pwlsim.waveforms.orbit_plan``), so a switched circuit is measured on coherent
    records.  For a linear(ised) response that is
    the transfer function at that frequency, independent of the step count (the held input's other harmonics lie at
    other frequencies).  The run starts from ``initial`` (else the circuit's initial state); the measurement starts
    after at least ``settle_cycles`` cycles, once the gain over a common period has settled: its remaining change, estimated
    from the decay ratio of the last two window-to-window changes, is <= ``rtol`` |gain|.  Not settled within
    ``max_settle_cycles`` cycles: ValueError.  details[k]: dict(settle_cycles, measurement_cycles, remaining) per
    frequency.  The source's own law is restored afterwards.
    This method is intentionally independent of the periodic small-signal module and is useful as a cross-check.
    ``precision`` as for dc_operating_point.
    """
    sim, circuit = as_simulator(system, period=period, gates=gates, precision=precision)
    frequencies = np.atleast_1d(np.asarray(frequencies, float))
    if np.any(frequencies <= 0) or not np.all(np.isfinite(frequencies)):
        raise ValueError("time_fra frequencies must be positive and finite")
    if amplitude == 0 or not np.isfinite(amplitude):
        raise ValueError("time_fra amplitude must be finite and nonzero")
    if source_offset is None:
        source_offset = float(circuit[source].val)
    baseline = element_setting(circuit[source])
    gains = np.empty(len(frequencies), complex)
    details = []
    state, continuation, t = initial, {}, 0.0
    try:
        for k, frequency in enumerate(frequencies):
            count = max(8, int(samples_per_cycle))
            cycle = 1.0 / frequency
            dt = cycle / count
            omega = 2*np.pi*frequency
            # exact fundamental of a unit held over [t_i, t_i + dt]: (1/T) int e^{-j w t} dt
            hold = (1.0 - np.exp(-1j*omega*dt)) / (1j*omega) / cycle

            def run_cycle():
                nonlocal state, continuation, t
                Y = U = 0.0
                t_start = t
                for index in range(count):
                    t_i = t_start + index*dt
                    injected = float(amplitude * np.sin(omega*(t_i + .5*dt - t_start)))
                    circuit.set(source, source_offset + injected)
                    kwargs = dict(x0=state, **continuation) if state is not None or continuation else {}
                    result = sim.transient(t_i + dt, t0=t_i, nsamp=1, **kwargs)
                    phase = np.exp(-1j*omega*(t_i - t_start))
                    Y = Y + result.fourier(output, 1, T=cycle)[1] * phase
                    U = U + injected * hold * phase
                    state = result.x1
                    continuation = dict(key0=result.final_key, gv0=result.final_gv,
                                        pending0=result.final_pending, suppress0=result.final_suppress)
                t = t_start + count*dt
                return Y, U

            # Only compare windows with identical clock and source phases.
            from pwlsim.waveforms import orbit_plan
            clocks = [(sim.net.gate_names[c[0]], c[1]) for c in sim.timing.clocks]
            if sim.edges:
                clocks.append(("gate schedule", sim.T))
            others = [entry for entry in sim.net.gen_list if entry[0].name != source]
            window, _, _, _ = orbit_plan(others, cycle, clocks=clocks)

            def run_window():
                y = u = 0.
                for _ in range(window):
                    sample, drive = run_cycle()
                    y += sample
                    u += drive
                return y, u

            history = []
            remaining = np.inf
            while True:
                Y, U = run_window()
                history.append(Y / U)
                n_done = len(history) * window
                if len(history) >= 3 and n_done >= int(settle_cycles):
                    d1 = abs(history[-1] - history[-2])
                    d0 = abs(history[-2] - history[-3])
                    if d1 == 0.0:
                        remaining = 0.0
                    elif d1 < d0:
                        rho = d1 / d0
                        remaining = d1 * rho / (1.0 - rho)
                    else:
                        remaining = np.inf
                    if remaining <= rtol * abs(history[-1]):
                        break
                if n_done >= int(max_settle_cycles):
                    raise ValueError(f"time_fra: response at {frequency:g} Hz not settled within "
                                     f"{n_done} cycles (remaining change {remaining:.3g} of the gain)")
            Ysum = Usum = 0.0
            windows = max(1, math.ceil(cycles / window))
            for _ in range(windows):
                Y, U = run_window()
                Ysum, Usum = Ysum + Y, Usum + U
            gains[k] = Ysum / Usum
            details.append(dict(settle_cycles=n_done, measurement_cycles=windows * window,
                                remaining=float(remaining / abs(history[-1])) if history[-1] else 0.))
    finally:
        circuit.set(source, baseline)
    return AnalysisResult(FRAResult(frequencies, gains, details), "time_fra",
                          metadata={"source": source, "output": output, "amplitude": amplitude})


class FRAResult:
    """Frequency-response data returned by :func:`time_fra`."""

    def __init__(self, frequencies, gain, details=()):
        self.f = np.asarray(frequencies, float)
        self.frequencies = self.f
        self.gain = np.asarray(gain, complex)
        self.details = tuple(details)

    def transfer(self, output=None, source=None):
        return self.gain.copy()

    def bode(self):
        return 20*np.log10(np.maximum(abs(self.gain), np.finfo(float).tiny)), np.rad2deg(np.unwrap(np.angle(self.gain)))
