# Gates, triggers, discrete layer, pwlx.control

Example: `examples/guide_control.py`. Conventions: [start.md](start.md#conventions).

## Gates, triggers, discrete layer

A *gate* comes from exactly one of: a schedule, a trigger, a clock, the discrete layer (comparator, logic, sampled block); a schedule or
`add_trigger` on a bit the discrete layer writes raises `InputError`.

**Schedules.** `gates = {gate: schedule}`, `0` / `1` or a list of `(t_on, t_off)` seconds: high on `t_on <= t < t_off` read modulo `T`;
`t_off` may exceed `T` (wrap); length `>= T` is constant 1; edges within `1e-12 T` are one instant; a name that is not a gate raises
`InputError`. Helpers `pwm`, `halfbridge`, `fullbridge`, `pushpull`: see Interface. `sim.set_timing(T, gates)` keeps the configuration caches.

**Triggers.** `sim.add_trigger(name, expr, gate, value, direction=1, delay=0.0, const=0.0)`: when `expr + const` crosses 0 in `direction`
the gate takes `value` after `delay`; the crossing is located on the exact trajectory. A delayed action is *pending* until due and part of
the orbit state; one pending at the period end is carried (`res.info['pending']`). Scheduled edges of the same gate still apply
(peak-current mode: schedule turns on, trigger turns off, the schedule's off edge is the backstop).

```python
sim = P.Simulator(c, 10e-6, {"g": [(0.0, 9.5e-6)]}, precision='required')  # clock turns the switch on at t = 0
sim.add_trigger("peak", "L.i", "g", 0, direction=+1, const=-3.0)    # L.i - 3 A rising through 0: gate := 0
```

**Discrete layer** (`Circuit` methods without terminals; signatures: see Interface). `edge` is `'rise'`, `'fall'`, `'both'`. A sampled block
reads its inputs at the *left limit* of the active edge and writes its registers at the edge (`delay > 0`: that long after); registers are
states of kind `'H'` and unknowns of a periodic orbit. `Comparator`: 1 when `plus - minus` rises through `+hysteresis/2`, 0 when it falls
through `-hysteresis/2`; `delay` on both transitions. `FlipFlop` data read at the left limit; asynchronous `set` / `reset` levels, reset
first. A zero-delay loop through logic nodes raises `LogicLoopError` at compile time: add a delay, flip-flop or latch. Ready-made laws (PWM
with type-II / III compensators, peak current, constant on-time, hiccup, burst): `pwlx.control` (below).

```python
c.Carrier("car", P.Sawtooth(0.0, 1.0, T))
c.Comparator("q", "v(cmd)", "car");  c.Logic("qn", "not", ["q"])    # comparator PWM; no schedule for the Simulator
```

**Sliding.** A zero-hysteresis comparator whose action reverses its own input at the threshold is integrated as a Filippov sliding segment
(`res.events` kind `'sliding'`); a hysteresis below the resolvable band counts as zero; a wider one runs as its relay cycle and may raise
`EventDensityError`. A non-attractive surface, or a comparator input that is not the same function of the state in both configurations,
raises `ChatteringError` (`STATUS.md`: "Filippov sliding of zero-hysteresis triggers", "Sliding on several surfaces").

## Interface

### Gate schedules

A schedule value is `{gate: 0 | 1 | [(t_on, t_off), ...]}` (semantics: Schedules above). `T`, `dead`, `phase`, `shift` in seconds.

| Function | Returns |
|---|---|
| `pwm(T, duty, dead=0.0, phase=0.0, hi='g1', lo='g2')` | `{hi: [(phase + dead, phase + duty T)], lo: [(phase + duty T + dead, phase + T)]}`; an empty interval gives the constant `0`; `hi=None` or `lo=None` omits a gate |
| `halfbridge(T, duty=0.5, dead=0.0, phase=0.0, names=('g1', 'g2'))` | `pwm` with `names` |
| `fullbridge(T, duty=0.5, dead=0.0, shift=0.0, names=('g1', 'g2', 'g3', 'g4'))` | leg A at phase 0, leg B at phase `T/2 - shift` (`shift > 0`: phase-shift modulation) |
| `pushpull(T, duty=0.5, dead=0.0, names=('g1', 'g2'))` | `names[0]` on `[dead, duty T)`, `names[1]` on `[T/2 + dead, T/2 + duty T)`; `InputError` for `duty > 0.5` |

#### Discrete layer

`edge` is `'rise'`, `'fall'` or `'both'`; `delay >= 0` [s]; `init` is `0` or `1`. Bits and registers are read by
expressions as output names.

| Signature | Ranges, outputs |
|---|---|
| `Clock(name, period, offset=0.0, duty=0.5)` | `period > 0`, `0 < duty < 1`; high on `[offset + k period, ... + duty period)` |
| `Comparator(name, plus, minus=None, hysteresis=0.0, init=0, delay=0.0)` | `plus`, `minus` expressions or numbers; `hysteresis >= 0` |
| `Logic(name, op, inputs, delay=0.0, inertial=False, table=None)` | `op` in `buf not and or nand nor xor xnor mux lut`; `buf`, `not` one input, `mux` three `[select, in0, in1]`, `lut` at most six with `len(table) == 2**k`; `inertial` needs `delay > 0` and absorbs shorter pulses |
| `FlipFlop(name, kind, clock, d=None, j=None, k=None, t=None, s=None, r=None, set=None, reset=None, edge='rise', init=0, delay=0.0)` | `kind` in `d jk t sr`; the data inputs of the kind are required |
| `Latch(name, set, reset, dominant='reset', init=0, delay=0.0)` | `dominant` `'set'` or `'reset'` |
| `Counter(name, clock, bits, modulus=None, down=False, reset=None, edge='rise', init=0)` | `1 <= bits <= 30`, `1 <= modulus <= 2**bits`, `0 <= init < modulus`; outputs `name.b0` (LSB) .. |
| `OneShot(name, trigger, width, edge='rise', retrigger=False)` | `width > 0` |
| `DeadTime(name, input, delay)` | creates `name.dh`, `name.n`, `name.dl`, `name.hi`, `name.lo` (complementary `hi`, `lo`); `delay > 0` |
| `LogicSource(name, np_, nm, bit, vol, voh, rout=0.0)` | `voh` for bit 1, `vol` for 0, behind `rout >= 0` ohm |
| `DiscreteLTI(name, inputs, Ad, Bd, Cd, Dd=None, clock=None, edge='rise', x0=None, y0=None, delay=0.0)` | `clock` required; registers `name.x<k>`, `name.y<k>` |
| `DiscreteTF(name, input, num, den, clock, edge='rise', x0=None, y0=0.0, variable='z', delay=0.0)` | `variable` `'z'` or `'z^-1'`; proper |
| `ZOH(name, input, clock, edge='rise', y0=0.0, delay=0.0)`, `UnitDelay(name, input, clock, k=1, edge='rise', y0=0.0)`, `FIR(name, input, clock, taps, edge='rise', delay=0.0)`, `MovingAverage(name, input, clock, n, edge='rise', delay=0.0)` | output `name.y0`; `k >= 1`, `n >= 1`, `taps` non-empty |
| `Quantizer(name, input, clock, step, lower=-inf, upper=inf, offset=0.0, rounding='round', output='value', edge='rise', y0=0.0, delay=0.0)` | `step > 0`; `rounding` `'round'` or `'floor'`; `output` `'value'` or `'code'` |
| `ADC(name, input, clock, bits, lower, upper, output='code', edge='rise', delay=0.0, y0=0.0)` | `1 <= bits <= 62`, `lower < upper` |
| `DiscretePID(name, input, clock, ts, kp, ki=0.0, kd=0.0, lower=-inf, upper=inf, antiwindup='clamp', kt=None, integrator='backward', edge='rise', i0=0.0, y0=0.0, delay=0.0)` | `ts > 0`; `antiwindup` `'clamp'` `'track'` `'none'`; `integrator` `'backward'` `'forward'` `'tustin'`; registers `name.x0`, `name.x1`, output `name.y0` |
| `Reset(name, block, clock, value=0.0, state=0, edge='rise')` | writes `value` into state index `state >= 0` of `block` |

### Z-domain helpers

| Name | Meaning |
|---|---|
| `ztf_realisation(num, den)`, `zinv_to_z(b, a)`, `integrator_tf(form, ts, gain=1.0)`, `differentiator_tf(form, ts, gain=1.0)` | z-domain helpers: controllable canonical `(Ad, Bd, Cd, Dd)`; descending-power coefficients from `z^-1` coefficients; `(num, den)` of a discrete integrator / differentiator (`form` `'forward'`, `'backward'`, `'tustin'`) |

## `pwlx.control`

Schedule laws return names and a `GateControl`; ready-made laws (voltage-mode PWM with type-II / III compensators, peak current, constant on-time, hiccup, burst). Worked circuits: `pwlx.control.examples` (`voltage_buck`, `peak_boost`, `cot_buck`); example `examples/guide_library.py`:

```python
sim = voltage_buck();  op = sim.steady_state(tol=1e-11)
step, = transient_steps(sim, [(30 * sim.T, {"step": 0.1})], start=op, nsamp=1)
```

Control laws that add elements or core cards to a `pwlsim.Circuit` and return what they created. SI units; `*_hz` and
`frequency` arguments in hertz; duties and gains dimensionless. A *readout* is a native expression: an output name
(weight 1), a number, a `{output: coefficient}` dict or a list of `(output, coefficient)` pairs (key `'1'` is the
constant). A created element name must be unused (`InputError` on a duplicate); a call that fails after adding elements
leaves them in the circuit. Two kinds of gate law: a *schedule* law returns a `GateControl` (build the simulator with
`GateControl.simulator(ckt, T)`; the gate name is not an element); a *bit* law adds logic cards named like the gate and
needs no schedule. The element names created (`name.<part>`) and the return value of each function are in its
docstring, which is the specification.

```python
# Readouts and sensing
linear(*terms, offset=0.0);  voltage(positive_node, negative_node='0');  reference(ckt, name, node, volts, common='0');  soft_reference(ckt, name, node, start, final, duration, *, capacitance, common='0');
track_hold(ckt, name, p, n, out, gate, *, resistance, capacitance, initial=0.0, leakage=inf);  divider(ckt, name, top, tap, bottom, r_top, r_bottom);  error_amplifier(positive_input, negative_input, gain);  feedforward(feedback, disturbance, gain);
lowpass(ckt, name, p, n, *, pole_hz, resistance);  finite_error_amplifier(ckt, name, p, n, *, dc_gain, gbw_hz, resistance);  current_sense(ckt, name, p, n, *, shunt, gain=1.0, cutoff_hz=None, filter_resistance=None);
clamp(ckt, name, p, n, *, lower, upper, resistance)
# Compensation
Compensator(integral_gain: float, zeros_hz: tuple = (), poles_hz: tuple = ())
  .from_rc(r1, c1, *, r2=None, c2=None, r3=None, c3=None)
compensate(ckt, name, p, n, spec, *, resistance, integrator_inductance=None, error_integral=None);  compensator_block(ckt, name, error, spec, x0=None)
# Carriers, bits and gate controls
Carrier(signal: dict, gates: dict, clock: dict);  ramp_source(ckt, name, period, *, low=0.0, high=1.0, shape='rising', phase=0.0);  sawtooth(ckt, name, period, phase=0.0);  triangle(ckt, name, period, phase=0.0);  phase_delay(period, phase);
edge_set(ckt, name, clock, reset, edge='rise');  gate_outputs(ckt, name, pulse, gate, complement=None, dead_time=0.0);  Crossing(name: str, signal: dict, gate: str, value: int, direction: int = 1, delay: float = 0.0)
GateControl(gates: dict = <factory>, crossings: tuple = ())
  .attach(sim)  .simulator(ckt, period, **options)
combine(*controls)
# Schedule laws (return a GateControl)
voltage_pwm(ckt, name, period, command, gate, *, edge='trailing', low=0.0, high=1.0, phase=0.0, complement=None, dead_time=0.0);  current_mode(ckt, name, period, sense, command, gate, *, mode='peak', slope=0.0, max_interval=1.0, phase=0.0, delay=0.0);
average_current_pwm(ckt, name, period, reference_node, sense_node, gate, spec, *, resistance, integrator_inductance=None, error_integral=None, bias=0.0, complement=None);  hysteresis(name, sense, lower, upper, gate, *, initially_on=False, delay=0.0);
constant_time(name, sense, threshold, gate, *, on_time=None, off_time=None);  synchronous_rectifier(name, current, gate, *, turnoff_delay, threshold=0.0);  phase_shift_bridge(ckt, name, period, shift, *, gates, dead_time=0.0, phase=0.0);
voltage_oscillator(ckt, name, p, n, *, hz_per_volt, gate)
# Bit laws (core cards)
guarded_voltage_pwm(ckt, name, period, command, gate, *, edge='trailing', low=0.0, high=1.0, phase=0.0, complement=None, dead_time=0.0);
guarded_current_mode(ckt, name, period, sense, command, gate, *, mode='peak', slope=0.0, blanking=0.0, max_interval=1.0, phase=0.0, complement=None);
line_feedforward_pwm(ckt, name, period, command, line, gate, *, gain=1.0, phase=0.0, max_duty=1.0, complement=None, dead_time=0.0);
sampled_pwm(ckt, name, period, duty, gate, *, edge='trailing', min_on=0.0, max_duty=1.0, short_pulse='skip', phase=0.0, clock=None, complement=None, dead_time=0.0);  sampled_phase_bridge(ckt, name, period, shift, *, gates, phase=0.0, dead_time=0.0);
phase_oscillator(ckt, name, frequency, gate, *, complement=None, dead_time=0.0);  hiccup(ckt, name, fault, retry_time, *, trips=1, healthy=None);  burst_enable(ckt, name, signal, lower, upper, clock, *, init=0)
# Stepped runs
transient_steps(sim, intervals, *, start=None, nsamp=64)
```

- `Compensator`: `H(s) = Ki / s * prod(1 + s / wz) / prod(1 + s / wp)`; `integral_gain` [1/s], `zeros_hz`, `poles_hz` [Hz]; at most two zeros and two poles, `len(zeros) <= len(poles) + 1` (ValueError); `from_rc`: inverting network (`r1`, `c1`; optionally `r2` PI feedback, `c2` needs `r2`, lead branch `r3`, `c3` both with `r2`; ValueError otherwise).
- `compensate`: give exactly one of `integrator_inductance` [H] (adds `name.int`) or `error_integral` (readout of the integral of `p - n` in V s).
- `Carrier`: result of `ramp_source`: `signal` (readout), `gates` (schedule of the two cells), `clock` (readout).
- `ramp_source`: two capacitor banks switched alternately; `shape` `'rising'`, `'falling'`, `'triangle'`; `low < high` [V]; `phase` [s]; ValueError for existing element names or bad rails.
- `gate_outputs`: `dead_time > 0` goes through `Circuit.DeadTime`; ValueError for equal gate names or dead time without a complement.
- `Crossing`: at the directed zero (`direction` -1, 0, +1) of `signal` the gate takes `value` (0 or 1) after `delay` [s].
- `GateControl`: `attach(sim)` registers the crossings with `add_trigger`; `simulator(ckt, period, **options)` = `Simulator(ckt, period, self.gates, **options)` with crossings attached (`options` state `precision=`, else `PWLSIM_PRECISION`).
- `voltage_pwm`: duty `(command - low) / (high - low)`; `edge` `'trailing'`, `'leading'`, `'double'`.
- `current_mode`: `mode` `'peak'` (clock-set) or `'valley'` (clock-reset); `sense` and `command` in the same units; `slope` [sense units / s]; `max_interval` fraction of the period in (0, 1]; `delay` [s] comparator delay.
- `phase_shift_bridge`: `gates = (A_high, A_low, B_high, B_low)` distinct; leg B lags A by `shift` cycles in (0, 0.5); `dead_time` in [0, T/2).
- `voltage_oscillator`: autonomous square-wave VCO of frequency `hz_per_volt * v(p, n)` [Hz]; its section is `name + '.lower'`.
- `phase_oscillator`: free orbit: `steady_state_autonomous(name + '.cycle.on')`.
- `transient_steps`: runs `(stop [s], {element: value})` intervals in order, each from the `end_state` of the one before; `start`: a periodic or transient `Result`, gone on from its `start_state` or its `end_state`; each dict is applied at the interval start; elements must be `V`, `I` or `R` (ValueError); one `Result` per interval; the circuit keeps the last values (restored on failure).
