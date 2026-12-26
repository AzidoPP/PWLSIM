# pwlx.analysis

Example: `examples/guide_analysis.py`. Conventions: [start.md](start.md#conventions).

## The analysis layer

One-call analyses on a `Circuit` (wrapped in a `Simulator` from `period=`, `gates=`; no period means one second) or a `Simulator`; results
are wrappers (`AnalysisResult.raw` is the `pwlsim.Result`; other attributes delegate). Families: operating point and DC sweep, AC at the dc
operating point, periodic / autonomous / transient / quasi-periodic, `time_fra`, waveform measures (`average`, `rms`,
`peak_to_peak`, `crossings`, `settling_time`, `thd`, `fft`, ...; exact on a result for `integral`, `average`, `rms`, `power`, the peaks and `thd` over whole cycles, else from the **samples**), converter studies (`steady_state_report`,
`line_step`, `load_step`, `short_circuit`, `startup`, ...), `multi_step`, `monte_carlo`, test plans (`parse_plan`, `run_plan`: rows `name |
analysis | measure | limit | key=value ...`; a limit is a number, `[low, high]`, a dict with `min` / `max` / `equals`, JSON, or a comparison
such as `0.9 <= x <= 1.1`, anything else fails the row; text limits are parsed, never executed). A netlist deck passed to
`dc_operating_point`, `transient`, `periodic`, `ac_analysis` runs through `pwlx.netlist` and most keywords are ignored; `dc_sweep`,
`time_fra` take no deck; `dc_operating_point` refuses a gate schedule with edges.

```python
r = A.periodic(c, period=T, gates=GATES, measures={"vout": "v(out)"}, outputs=["v(out)"], precision='required')
rep = A.steady_state_report(r.raw, expressions=["v(out)"], input_port="Vin", output_port="RL")
step = A.load_step(c, "RL", 4.0, 2.0, 2e-3, period=T, gates=GATES, precision='required')
```

## Interface

One-call analyses and their result types. `system` is a `pwlsim.Circuit` (wrapped in a `Simulator` built with
`period=`, `gates=`, `simulator_options=`; no period means one second; `precision=` states its precision, else
`simulator_options['precision']`, else `PWLSIM_PRECISION`, else `InputError`), a `pwlsim.Simulator` (used as it is; `period`,
`gates`, `simulator_options`, `precision` ignored; the simulators of further `dc_operating_point` branches inherit its precision) or an object with a `ckt` attribute that is a `Circuit`; anything else raises
`TypeError`. A netlist `Deck` is accepted by `dc_operating_point`, `transient`, `periodic`, `ac_dc`, which run
`pwlx.netlist` on it and ignore most other keywords (`dc_sweep`, `time_fra` take no deck). A *measure* is a callable of the
result, a name among its `scalars`, an expression read with `avg`, or else the name of a waveform measure; `measures=` takes one
measure (listed under itself or the function's name) or `{name: measure}`. Result wrappers delegate the
attributes they do not define to the wrapped `pwlsim` result. `pwlx.analysis.measure` is the function, not the submodule.
Waveform measures take `data`: a `pwlsim.Result` or `AnalysisResult` with `expr`, a `RunResult`, a mapping with
`"time"` and `"value"`, or a `(time, values)` pair [s]; a `Result`, `AnalysisResult` or `RunResult` with `expr` gives exact values where noted, every other
form is evaluated on the samples; `ValueError` for a missing `expr`, non-finite or decreasing time. Converter studies
change element values between runs and restore them afterwards (a source gets its law back); `start` is a result to continue from, `nsamp` samples
per period.

```python
# Result types
AnalysisResult(raw: Any, name: str = 'analysis', scalars: dict[str, Any] = <factory>, waveforms: dict[str, tuple[ndarray, ndarray]] = <factory>, metadata: dict[str, Any] = <factory>)
  .wave(expr, events=True)  .measure(operation, *args, **kwargs)  .summary(exprs=())  .result
RunResult(results: tuple[Any, ...], name: str = 'transient', metadata: dict[str, Any] = <factory>)
  .wave(expr, events=True)  .samples(expr)  .integral(expr)  .avg(expr)  .average(expr)  .rms(expr)  .raw  .final  .t0  .t1  .span  .events
DCResult(solutions: tuple[Any, ...], gates: tuple[Mapping[str, int], ...], values: tuple[dict[str, float], ...], selected: int = 0, metadata: dict[str, Any] = <factory>)
  .branch(index)  .raw  .result
DCSweepResult(parameter: str, values: ndarray, forward: tuple[Any, ...], reverse: tuple[Any, ...], forward_measurements: dict[str, ndarray], reverse_measurements: dict[str, ndarray], metadata: dict[str, Any] = <factory>)
  .hysteresis
ACResult(raw: Any, frequencies: ndarray, transfers: dict[str, ndarray] = <factory>, poles: ndarray | None = None, zeros: ndarray | None = None, metadata: dict[str, Any] = <factory>)
  .transfer(output, source)  .magnitude(output, source)  .phase(output, source, degrees=True)  .bode(output, source)  .impedance(source)  .f
FRAResult(frequencies, gain, details=())
  .transfer(output=None, source=None)  .bode()
SweepResult(points: tuple[dict, ...], results: tuple, scalars: dict[str, ndarray] = <factory>, waveforms: tuple[dict, ...] = (), failures: tuple[tuple[int, str], ...] = ())
  .require_complete()
SteadyStateReport(result: object, efficiency: float, losses: dict[str, float], ripple: dict[str, float], stress: dict[str, dict[str, float]], switching: dict[str, tuple[dict, ...]], balance: dict[str, float]);
FrequencyAnalysis(frequencies: ndarray, response: ndarray, margins: object = None, model: object = None);  AveragedModel(frequencies: ndarray, response: ndarray, poles: ndarray, zeros: ndarray, numerator: ndarray, denominator: ndarray)
Snapshot(time: float, state: ndarray, key: tuple, gates: object, pending: list, suppress: object, sources: dict[str, float], period: float, gate_values: object = None, metadata: dict = <factory>)
  .from_result(result)  .save(path)  .load(path)
PlanResult(rows: list[dict])
  .csv()  .text()  .passed  .failed
PlanTest(name: str, analysis: str = '', parameters: dict = <factory>, measure: object = None, limit: object = None)
# Analyses
as_simulator(system, *, period=None, gates=None, simulator_options=None, precision=None);  dc_operating_point(system, *, period=None, gates=None, branches=True, measures=None, nsamp=2, precision=None, **solve_options);
dc_sweep(system, parameter, values, *, measures=None, both_directions=True, period=None, gates=None, precision=None, **solve_options);
ac_dc(system, frequencies, *, drive=None, output=None, source=None, states=None, bias=None, period=None, gates=None, operating_point=None, poles_zeros=True, precision=None);  ac(system, frequencies, **options);  dc_ac(system, frequencies, **options);
ac_periodic(orbit, inputs, outputs, *, section=None);  periodic(system, *, period=None, gates=None, initial=None, autonomous_section=None, nsamp=1000, measures=None, outputs=(), precision=None, **options);
autonomous(system, section, *, period=None, gates=None, initial=None, nsamp=1000, precision=None, **options);  transient(system, stop, *, period=None, gates=None, initial=None, start=0.0, nsamp=200, record=True, simulator_options=None, measures=None, outputs=(), precision=None, **options);
quasiperiodic(system, periods, stop, *, beat_signal=None, period=None, gates=None, initial=None, nsamp=200, decimate=1, threshold=None, precision=None);
time_fra(system, frequencies, *, source, output, amplitude=1.0, cycles=8, samples_per_cycle=32, period=None, gates=None, initial=None, settle_cycles=0, source_offset=None, rtol=1e-06, max_settle_cycles=2000, precision=None)
# Waveform measures
measure(data, operation, *args, **kwargs);  integral(data, expr=None);  average(data, expr=None);  rms(data, expr=None);  peak(data, expr=None);  minimum(data, expr=None);  maximum(data, expr=None);  peak_to_peak(data, expr=None);
crossings(data, level=0.0, direction=0, expr=None);  rise_time(data, low=0.1, high=0.9, expr=None, occurrence=1);  fall_time(data, high=0.9, low=0.1, expr=None, occurrence=1);  settling_time(data, band=0.02, reference=None, expr=None);
overshoot(data, reference=None, expr=None);  undershoot(data, reference=None, expr=None);  delay(data_a, data_b=None, level=0.0, direction=1, expr=None);  frequency(data, threshold=None, expr=None, direction=1);
duty(data, threshold=None, expr=None, direction=1);  fft(data, expr=None, window='hann', n=None, detrend=True);  thd(data, expr=None, fundamental=None, window='hann', harmonics=5);  energy(data, expr=None);  power(data, voltage=None, current=None);
efficiency(data, output, input_port);  evaluate(expression, signals)
# Converter studies
steady_state_report(orbit, *, expressions=(), input_port=None, output_port=None, stress_elements=None);
startup(system, *, input_source=None, target=None, duration=0.0, points=16, soft_start=None, prebias=None, stop=None, period=None, gates=None, start=None, nsamp=200, precision=None);  transient_from_orbit(orbit, duration, *, changes=None, nsamp=200);
load_step(system, load, initial_value, final_value, duration, *, start=None, period=None, gates=None, nsamp=200, precision=None);  load_release(system, load, initial_value, duration, *, period=None, gates=None, start=None, nsamp=200, precision=None);
line_step(system, source, initial_value, final_value, duration, *, start=None, period=None, gates=None, nsamp=200, precision=None);  line_ramp(system, source, initial_value, final_value, duration, *, points=16, start=None, period=None, gates=None, nsamp=200, precision=None);
short_circuit(system, load, *, initial_value=None, short_value=1e-06, duration=0.0, recovery_value=None, recovery_time=None, period=None, gates=None, nsamp=200, precision=None);
shutdown(system, source, *, initial_value=None, duration=0.0, points=16, final_value=0.0, period=None, gates=None, nsamp=200, precision=None);
long_transient(system, stop, *, period=None, gates=None, initial=None, nsamp=200, decimate=1, snapshot_interval=None, snapshot_path=None, precision=None, **options);  restart_from_snapshot(system, snapshot, stop, *, period=None, gates=None, nsamp=200, precision=None);
loop_gain(orbit, inputs, outputs, injection, frequencies);  control_to_output(orbit, inputs, outputs, input_name, output_name, frequencies);  line_to_output(orbit, inputs, outputs, input_name, output_name, frequencies);
output_impedance(orbit, inputs, outputs, injection, voltage, current, frequencies);  input_impedance(orbit, inputs, outputs, injection, voltage, current, frequencies);  middlebrook_check(output_impedance, source_impedance, *, margin_db=0.0);
multi_tone(orbit, inputs, outputs, tones, phasors);  averaged_model(frequencies, response, order=2)
# Parameter studies and test plans
multi_step(analyse, cases, *, measures=None, continue_on_error=True);  monte_carlo(analyse, parameters, n=100, *, seed=None, measures=None, continue_on_error=True);  parse_plan(plan);
run_plan(plan, *, runner=None, analyse=None, output_csv=None, output_text=None)
# aliases: dc, operating_point = dc_operating_point; sweep_dc = dc_sweep; ac_analysis = ac_dc; linear_ac = ac; small_signal = ac_periodic; pop, steady_state = periodic; transient_analysis = transient; quasi_periodic = quasiperiodic; mean = average; extrema = peak; p2p = peak_to_peak; transient_from_periodic = transient_from_orbit
```

- `AnalysisResult`: `raw`, `scalars` ({measure: float}), `waveforms` ({str(expr): (t, y)}); `wave(expr)` falls back to `waveforms[expr]` (KeyError if absent), `summary()` to a text of `scalars`.
- `RunResult`: contiguous transient results in time order (ValueError if empty); `raw`/`final` = last; `t0`, `t1`, `span`, `events` over all; `wave` joins the results; with events a joint has the end value of the run before it and, where the signal jumps, the first value of the next; `integral`, `integral_sq`, `integral_prod`, `avg` (= `average`), `rms`, `peak`, `energy`, `power`: exact over all results; other attributes delegate to the last.
- `DCResult`: one entry per admissible switch assignment; `raw`/`result` = `solutions[selected]`; iteration gives `solutions`; `metadata`: `branches`, `switch_gates`, `states` (per solution `{element: bool}` of switches and diodes in the first piece); `branch(index)` raises IndexError.
- `DCSweepResult`: `forward*` and `reverse*` both follow the order of `values` (the reverse pass is solved from the last value to the first; with `both_directions=False` they are the forward objects); `hysteresis` = `{name: (forward, reverse)}`.
- `ACResult`: wraps `pwlsim.ACResult`; `phase` unwrapped, degrees by default; `bode` -> (dB, degrees); `impedance(source)` = `raw.zin`; units of `poles` / `zeros`: see `ac_dc`.
- `SweepResult`: `results` entry None for a failed point; `failures` `[(index, 'Type: message')]`; `require_complete()` returns itself or raises RuntimeError listing the failures.
- `AveragedModel`: `numerator`, `denominator` polynomials in `s = 2j pi f` [rad/s], highest power first, denominator monic; `poles`, `zeros` their roots Hz-equivalent (`s / 2 pi`); calling it with `f` [Hz] gives `numerator(s) / denominator(s)`.
- `Snapshot`: `sources` = `{name: value or law}` of the `V` / `I` sources; `restart_from_snapshot` applies them for its run; `load` reads a `pickle`: load only files you trust (TypeError for another object).
- `dc_operating_point`: a constant gate schedule counts as a fixed switch state, a schedule with edges raises ValueError naming the gate; `branches=True` solves every 0/1 assignment of the free switch gates, those the discrete layer does not drive (2^k solves, each on a `Circuit.copy()`); `nsamp`, `**solve_options` go to `steady_state`; a deck ignores `period`, `gates`, `branches`.
- `dc_sweep`: `parameter`: a `V`, `I`, `R`, `C`, `L`, `CQ`, `K` or `XF` element (else ValueError); `values`: finite 1-D in that element's unit; each point warm-started (`n_init=0`) with a cold retry on an engine error; `both_directions=True` adds a pass from the last value to the first; element value restored.
- `ac_dc`: `operating_point`: a result of one configuration (default `dc_operating_point(sim, branches=False)`); with `output` and `source` a rational model is fitted to `raw.transfer(output, source)`; `poles`, `zeros` Hz-equivalent (`s / 2 pi`): `poles` the eigenvalues of the first piece's state matrix, else the fitted ones, `zeros` the fitted ones; `poles_zeros=False` leaves both None; a deck runs the netlist AC and ignores every other argument.
- `periodic`: `scalars` from `measures`, `waveforms` from `outputs`; `autonomous_section=None` calls `steady_state(nsamp=nsamp, x0=initial, **options)`, else `steady_state_autonomous`; a deck ignores everything except `nsamp`.
- `transient`: `AnalysisResult` named `'transient'` = `sim.transient(stop, t0=start, x0=initial, nsamp, record, **options)`; `outputs` stored as `waveforms` when `record`; a deck runs its own analysis and ignores the rest.
- `quasiperiodic`: `periods`: at least two positive finite clock periods [s]; beat frequency = smallest difference of the clock frequencies (`beat_period` is `inf` if 0); adds `periods`, `beat_frequency`, `beat_period`, `measured_beat` (from `measure.frequency` of `beat_signal`, else NaN) to `metadata`.
- `time_fra`: piecewise-constant injection into the time domain; `source`: a `V` or `I` name; `amplitude` finite non-zero; `samples_per_cycle` below 8 is raised to 8; `rtol` relative to the gain; `source_offset` default the source value; ValueError if not settled within `max_settle_cycles`; the source law is restored.
- `measure`: `operation`: a mapping `{name: operation}` (returns a dict), a callable `operation(data, ...)`, or a function name of this module (case-insensitive; `-` and space as `_`; aliases `mean`/`avg`, `p2p`/`peakpeak`, `min`, `max`, `settling`, `risetime`, `falltime`); unknown name: ValueError.
- `integral`: exact (`data.integral(expr)`) for a `Result` / `AnalysisResult` / `RunResult` with `expr`, else trapezoid; `average`, `rms` likewise; `peak` (dict `max`, `t_max`, `min`, `t_min`) exact for a `Result` / `AnalysisResult` / `RunResult` with `expr`, else from the samples. Sampled data with decreasing time: ValueError.
- `crossings`: times at which the interpolated samples pass from one side of `level` to the other (`direction` `1` rising, `-1` falling, `0` both); a stretch on the level counts once, where it is reached, and not if the signal returns to its side; a record that starts (ends) on the level crosses where it leaves (reached) it.
- `rise_time` / `fall_time`: `low`, `high` as fractions of the range of the record; an edge runs from the last crossing of the first level before a crossing of the second; an edge the record starts in is not counted; ValueError without the `occurrence`-th edge.
- `duty`: fraction of the record at or above `threshold` (default the middle of the range), interpolated between samples; `direction=-1`: below it.
- `settling_time`: time from the first sample to the one after which the signal stays within `band * abs(reference)` of `reference` (default the last value; absolute `band` if the reference is 0); `inf` if the last sample is outside.
- `overshoot`: `max(0, (max - ref) / abs(ref))`, `ref` default the last value (`max(y, 0)` if 0); `undershoot` is `max(0, (ref - min) / abs(ref))`.
- `fft`: samples resampled uniformly over the span of the record (a result: `t0` to `t1`; sampled data: first to last time; endpoint excluded); `window` `'hann'`, `'hamming'`, `'blackman'`, `None` / `'rect'`; spectrum divided by `sum(window) / 2` (peak amplitude per bin); `n` FFT length >= 2: the first `n` samples, or the record padded with zeros.
- `thd`: ratio of the rms sum of harmonics 2 .. `harmonics` to the fundamental; `fundamental` [Hz], default the largest non-dc FFT bin (without a window below 4 cycles per record). Exact Fourier coefficients (`Result.fourier`) where a `Result` spans whole cycles of it; else the projection of the interpolated samples on `exp(-2j pi n f0 t)`, or the FFT bins of the harmonics without a `fundamental`.
- `power`: `Result`, `RunResult`: `integral_prod(voltage, current) / span`; `voltage` alone as a str is `power(name)`; sampled data: mean of the product.
- `efficiency`: `power(output) / -power(input_port)` for element names of a `Result` or `RunResult`, else `power(data, *output) / power(data, *input_port)` with `(voltage, current)` pairs; NaN if the input power is 0.
- `evaluate`: Python expression over named signals, empty builtins; allowed names: `np` (attributes only), `abs min max sqrt sin cos exp log`, the keys of `signals`; executed with `eval`: never pass untrusted text.
- `steady_state_report`: efficiency = `power(output_port) / -power(input_port)` (input power: the balance's `P_in` if `input_port` is None; NaN without `output_port`); `stress_elements` default every R, SW, D, L, C, CQ.
- `load_release`: `load_step` with final value 1e30 for an `R` element, 0.0 for another kind.
- `middlebrook_check`: `{'pass', 'minimum_margin_db', 'margin_db'}` from `20 log10 abs(zo / zs)` against `margin_db`; ValueError for unequal shapes.
- `multi_step`: calls `analyse(**point)` if the signature of `analyse` takes the point's parameters by name, else `analyse(point)`; `cases`: iterable of mappings or dict name -> values (Cartesian product); a point whose analysis or measure fails is recorded in `failures`, has `results` None and NaN scalars, unless `continue_on_error=False`.
- `monte_carlo`: `multi_step` on `n` random points (`default_rng(seed)`); parameter spec: callable `f(rng)`; dict with `distribution` or `kind` `'normal'` (`mean`, `sigma`), `'choice'` / `'discrete'` (`values`, `probabilities`), `'uniform'` or none (`low`, `high`), another name raises ValueError; pair `(low, high)`; other sequence = choice; constant.
- `parse_plan`: accepts JSON (object with `tests`, list, or one test), text rows `name | analysis | measure | limit | key=value ...` (tab also separates; `#`, `*` comments; `key=value` become float parameters where possible), a file path, or `PlanTest` objects; a JSON test with a key other than `name` / `label`, `analysis`, `parameters` / `params`, `measure`, `limit`, or a key beside `tests`, raises ValueError.
- `run_plan`: per test `runner(test)` (or `analyse(test.parameters)`); value: the result itself without a `measure`, else that measure of it; limit: none, a number (equal within 1e-9 relative), `[low, high]`, a dict `min` / `max` / `equals`, JSON of those, or a comparison of `x` (`0.9 <= x <= 1.1`, `< 5`); a failing or unparsable row is recorded with its reason, not raised.
