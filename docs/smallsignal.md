# pwlx.smallsignal: small signal, loop gain, stability

Example: `examples/guide_small_signal.py`. Conventions: [start.md](start.md#conventions).

## Small signal, loop gain, stability

Input is an *orbit*: a `Result` of `steady_state` or of `steady_state_autonomous` (pass the same `section`). The model includes interval
dynamics, the perturbation of switching instants and both sides of a discontinuous output. `floquet`, `stability`, `boundaries`
(Neimark-Sacker, period doubling, saddle-node), `saddle_node` and the sensitivities give multipliers, margins and parameter-grid crossings.
`linearize(orbit, inputs, outputs)` returns a `PeriodicModel` (`transfer`, `response`, `sidebands` at `f + k / T`, `real_tone`, `loop_gain`,
`impedance`, `margins`, `general_feedback`, `sampled()` for the sampled-data view); ports `Source`, `Threshold`, `Edge` (at a trailing edge
use `T` for a unit change of duty), `Frequency` (`+1 Hz`), `Register`. Digital loops: `Register` inputs and `digital_loop_gain`; a quantizer
has zero gain inside a step. `OneSidedWriteError`, `RestingPairError`, `ModeBlockError` (a write on a decision level or PID limit, a
complementarity pair or mode block resting on its border: one-sided derivative) are raised by `linearize`.

```python
model = linearize(orbit, {"probe": Source("Vi"), "line": Source("Vin")}, {"out": "v(out)", "sense": "v(sense)"})
loop = model.loop_gain(Injection("probe", returned="out", driven="sense"), f)    # f in Hz; Vi: zero-dc source in series
audio = model.transfer("line", "out", f)
```

Theory and more circuits: `src/pwlx/smallsignal/README.md`, `THEORY.md`; open loop with `Edge`: `examples/buck_small_signal.py`.

## Interface

Small signal of a periodic orbit. `orbit` is a `pwlsim.Result` of `steady_state`, or of `steady_state_autonomous`
(then pass its `section` trigger name). `inputs` maps a label to a port or tuple of ports; `outputs` maps a label to an
engine expression. Frequencies in hertz, times in seconds, rates in 1/s. Signatures below; the docstrings are the
specification.

```python
# Ports and probes
Source(name: str);  Threshold(name: str);  Edge(phase: float, seconds_per_unit: float);  Register(name: str);  Frequency();  Injection(input: str, returned: str, driven: str, kind: str = 'voltage');  DualInjection(voltage: Injection, current: Injection)
# Models
linearize(orbit, inputs, outputs, *, section=None)
PeriodicModel(intervals, period, inputs, outputs, fm, sample_indices=None, section_time=None, state_names=None, pending_groups=(), initial_projection=None, state_feedthrough=None, rate_guard=None, nominal_mean=None, registers=None)
  .register_response(f, input, register)  .digital_loop_gain(injection, f)  .sampled(*, readout='start')  .frequency_sensitivity()  .sidebands(f, orders, *, hold=False, method='integral')  .response(f, *, sideband=0, hold=False, method='integral')
  .transfer(input, output, f, *, sideband=0, hold=False, method='integral')  .real_tone(f, phasors, orders=(0,), *, hold=False, method='integral')  .impedance(f, *, injection, voltage, current)  .with_loop(injection_point, f)
  .loop_gain(injection_point=None, f=None)  .general_feedback(injection_point, drive, output, f)  .margins(injection_point=None, f=None)  .registers  .quantizers  .period  .inputs  .outputs  .states  .intervals  .pending_groups
SampledModel(A: ndarray, B: ndarray, C: ndarray, D: ndarray, period: float, inputs: tuple, outputs: tuple, differences: dict = <factory>, states: tuple | None = None, map_increment: ndarray | None = None, state_feedthrough: ndarray | None = None, clock_impulse: ndarray | None = None)
  .zeros(*, input=None, output=None)  .z_response(z)  .response(f)  .step(count, *, input=None, amplitude=1.0)  .poles
sampled_parameters(orbit, inputs, outputs, *, rtol=1e-07);  Parameter(value: float, build: Callable, step: float | None = None)
# Stability
floquet(orbit, *, section=None);  stability(matrix, period, *, tangent=None, map_increment=None)
Stability(matrix: ndarray, multipliers: ndarray, transverse: ndarray, spectral_radius: float, radial_margin: float, decay_rate: float, period: float, offsets: ndarray, modal_margins: ndarray, resolution: ndarray, exponents: ndarray, method: str = 'supplied matrix', states: tuple = ())
  .status
boundaries(parameters, evaluate, *, xtol=1e-12);  Boundary(parameter: float, multiplier: complex, kind: str, direction: str);  saddle_node(orbit, parameter, *, section=None, scales=None, tol=1e-10);
Fold(parameter: float, state: ndarray, direction: ndarray, residual: float, transversality: float, curvature: float);  stability_sensitivity(evaluate, value, *, step=None, rtol=1e-07);  margin_sensitivity(frequencies, response, value, *, step=None, rtol=1e-07)
# Loop gain and margins
FeedbackTransfer(closed: ndarray, direct: ndarray, return_ratio: ndarray, numerator_slope: ndarray)
  .at_gain(gain)  .asymptotic
bode(gain);  margins(frequencies, loop, *, evaluate=None)
# Exceptions
ModeBlockError();  RestingPairError();  OneSidedWriteError()
```

- `Source`: port: adds 1 V or 1 A to the named independent source.
- `Threshold`: port: raises the named trigger's threshold by one unit of its comparator expression.
- `Edge`: port: moves the scheduled edges at clock phase `phase` (cycles) later by `seconds_per_unit` seconds per unit.
- `Register`: port: adds one unit to the value the named held register (e.g. `'pi.y0'`) receives at each write.
- `Frequency`: port: modulates the instantaneous switching frequency [Hz] with continuous clock phase.
- `Injection`: probe: `input` label of the probe source; `returned`, `driven` output labels; `kind` `'voltage'` or `'current'` (else ValueError); return ratio voltage `-returned / driven`, current `+returned / driven`.
- `DualInjection`: series voltage probe plus shunt current probe at one interface; `voltage.kind == 'voltage'`, `current.kind == 'current'`, different inputs (ValueError); return ratio `(Tv Ti - 1) / (Tv + Ti + 2)`.
- `linearize`: harmonic (LPTV) model of a driven orbit, or of an autonomous orbit with its `section` (ValueError if empty inputs / outputs, `section` given for a driven orbit or missing for an autonomous one); raises `ModeBlockError` / `RestingPairError` when a mode block or complementarity pair rests on its border over a piece.
- `PeriodicModel`: responses have outputs and inputs on the last two axes; frequency arrays give a leading frequency axis. `registers`: `{register: writes per period}`; `quantizers`: `{quantizer: smallest distance of the sampled input to an output-changing decision level}` (the model gives a quantizer zero gain); `register_response(f, input, register)`: sample sequence per unit input `exp(j 2 pi f t)` (z-domain transfer at `z = exp(j 2 pi f T)` with one write per period; ValueError if not written); `digital_loop_gain`: `1 / x - 1`, `injection` a `Register` input; `sampled(readout='start'|'mean')`: right-limit sample or mean of the following cycle; `frequency_sensitivity`: free-running Hz per unit input; `sidebands`: `{k: H_k(f)}` at `f + k / period`, `hold=True` updates the input once per orbit, `method` `'integral'` or `'balance'`; `real_tone`: peak output phasors `{order: array}` for `Re(U exp(j 2 pi f t))`, `phasors` input label -> complex peak, one non-negative `f`; `impedance`: `V / I` [ohm], current positive into the port, infinite where `I = 0`, ValueError if both vanish; `with_loop(point, f)`: copy bound to a probe and a positive increasing grid [Hz] for `loop_gain` / `margins`; `general_feedback`: ValueError for a `DualInjection` or a probe equal to the drive.
- `SampledModel`: `x[k+1] = A x[k] + B u[k]`, `y[k] = C x[k] + D u[k]`, `u` held for `period`; `poles` include hidden modes; `zeros`: finite SISO zeros after controllability / observability reduction; `response(f)`: stroboscopic transfer at `z = exp(2 pi j f T)`.
- `stability`: `matrix`: real square one-period map for `period` [s] (ValueError otherwise or `period <= 0`); `tangent`: n x (n-1) orthonormal section columns for a Poincare map; `map_increment`: centred increment matrix of the same shape, resolves multipliers near 1.
- `Stability`: `multipliers` (autonomous section: phase multiplier 1 first), `radial_margin` = `1 - max abs`, `decay_rate` [1/s], `offsets` = multiplier - 1, `exponents` [1/s]; `status`: `'unstable'` if a modal margin is below minus its resolution, `'stable'` if all exceed their resolution, else `'marginal'`.
- `boundaries`: crossings of the unit circle by simple multipliers over a strictly increasing finite grid (ValueError otherwise); `evaluate(p)` returns a `Stability`; roots refined by Brent to `xtol`; list of `Boundary` sorted by parameter; a complex pair is reported once; the mode count must not change between grid points.
- `FeedbackTransfer`: arrays over `f` of the general feedback theorem; `asymptotic` = `numerator_slope / return_ratio` (ValueError where the return ratio is 0); `at_gain(g)` = `(direct + g numerator_slope) / (1 + g return_ratio)`.
- `margins`: `Margins(unity_gain, negative_real)`: tuples of `Crossover(frequency [Hz], margin, phase [deg])` on a positive strictly increasing grid; unity-gain margins are phase margins in degrees in (-180, 180], negative-real crossings carry gain margins in dB; `evaluate(f)` refines; ValueError for a bad grid or non-finite samples.
- `ModeBlockError`: a mode block rests on the border of its mode over a piece (rate limiter whose input slope equals its limit, slewing rate limiter on its input, integrator at its limit with zero input).
- `RestingPairError`: a complementarity pair rests on its switching boundary over a piece (zero voltage and zero current: a segment element at a breakpoint, an ideal diode on its threshold).
- `OneSidedWriteError`: a register write sits on a corner of its law (PID output on its limit, quantizer input on a decision level).
