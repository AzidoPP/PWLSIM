# pwlx.analytic: closed-form references

Used by the test suites to verify the engine; no example file. Conventions: [start.md](start.md#conventions).

Independent closed-form and high-precision references used by the test suites. The package `__init__` exports nothing: import a
module by name (`from pwlx.analytic.converters import ccm_intervals`). The public names of a module are the functions and
classes it defines without a leading underscore. The builders that return a `Simulator` take `precision=` and pass it on (else
`PWLSIM_PRECISION`, else `InputError`).

```python
# pwlx.analytic.beating: High-precision moments of the difference of two nearby lossless modes
beat_circuit(bits);  moments(second_inductance, span, harmonics)
# pwlx.analytic.charge_domain: Independent capacitor-coordinate integration of a periodically replenished charge pump
diode_rows(stages);  packet_correction(stages);  pump_levels(stages, resistance_ratio);  sine_cycle(start, amplitude, cap, diode_r, current, rtol, impedance=None, dense=False);  periodic_sine_levels(n, amplitude, cap, diode_r, current);
storage_range(curve, stages)
# pwlx.analytic.checks: Case definitions and dimensionless, physically scaled error measurements
Measurement(quantity: str, error: float, detail: str, tolerance_floor: float = 0.0);  Checks();  Case(name: str, formula: str, measure: Callable[[Checks], None], tolerance: float = 1e-10)
# pwlx.analytic.class_e: Normalized 50%-duty Class-E circuits with a unit DC feed and angular frequency
sokal_values(quality);  circuit(values, switch_r, x, precision=None);  ideal_interval(values, off, x, time);  ideal_orbit(values);  finite_q_design(quality);  finite_switch_intervals(values, switch_r);  feed_orbit(values, feed_l, feed_r);
finite_feed_design(quality, feed_factor, feed_r)
# pwlx.analytic.converters: CCM converter fixtures and their separately written two-state Kirchhoff models
OperatingPoint(voltage: float = 8.0, period: float = 0.125, duty: float = 0.375, inductance: float = 0.42, capacitance: float = 0.13, load: float = 4.0, winding_r: float = 0.0, switch_r: float = 0.0, diode_r: float = 0.0, drop: float = 0.0, esr: float = 0.0, turns: float = 1.5);
ccm_simulator(topology, p, *, reduce=True, reverse_r=inf, zero_current_switch=False, precision=None);  ccm_intervals(topology, p)
# pwlx.analytic.discontinuous: Three-interval current law for a clamped buck, boost or inverting stage
DiscontinuousOrbit(output: float, inductance: float, period: float, on: float, conducting: float, valley: float, peak: float, rise: float, fall: float, tau: float, leakage: float)
  .current(time)  .moments()
discontinuous_orbit(topology, fraction, voltage=9.0, period=0.125, load=3.2, duty=0.4, reverse_r=inf)
# pwlx.analytic.filtered_dcm: Periodic discontinuous conduction with physical output storage and a resistive load
FilteredOrbit(stages: tuple, durations: tuple, starts: tuple, jacobian: ndarray);  filtered_orbit(topology, drive, load, inductance, cap, period, duty, reverse_r);  two_state_stages(topology, drive, load, inductance, cap, reverse_r);
release_orbit(stages, period, duty, normal, projection);  transfer_orbit(cuk, p, reverse_r);  transfer_stages(cuk, p, reverse_r)
# pwlx.analytic.forward: Single-switch forward stage with a demagnetizing winding returning energy to the input
ForwardParts(voltage: float = 6.0, period: float = 0.2, duty: float = 0.28, secondary: float = 1.6, reset: float = 1.25, magnetizing: float = 0.48, load: float = 3.0, output_c: float = 0.16, output_l: float = 0.45, forward_drop: float = 0.2, output_esr: float = 0.0);
reset_current(p, reverse_r);  simulator(p, reverse_reset, reverse_freewheel, output, v0, il0, im0, precision=None);  output_modes(p, free_r)
# pwlx.analytic.llc_orbits: LLC half-wave orbits with two exact time-domain modes and a stiff DC output
rotate(voltage, current, center, impedance, angle);  interval_flow(supply, lr, cr, lm);  two_mode_orbit(order, angles, supply, lr, cr, lm);  three_mode_orbit(order, outer, bracket, supply, lr, cr, lm)
# pwlx.analytic.nonlinear_storage: Conservative state-plane arcs for a linear winding and a piecewise-linear charge capacitor
StorageArc(start: float, stop: float, segment: int, amplitude: float, phase: float, omega: float, impedance: float);  discharge_arcs(table, inductance, vpeak);  storage_wave(table, arcs, time);  charge_energy(table, v)
# pwlx.analytic.normal_modes: Known eigenvectors of uniform spatial ladders and signed equal-mutual winding groups
ladder_modes(count);  winding_group(count, coupling)
# pwlx.analytic.oscillators: One-gate relaxation oscillators with capacitor-voltage or winding-current thresholds
shunt_relay(low, high, *, capacitance=1.0, initial=1.8, period=1.0, delay=0.0, precision=None);  resonant_relay(half_time, precision=None);  first_unreachable_edge(matrix, source, limit)
# pwlx.analytic.rectification: Capacitor-input rectifiers driven by an initially energized sinusoidal tank
rectifier_simulator(bridge, impedance, load, capacitance, amplitude, initial, *, drop=0.0, diode_r=0.0, precision=None);  sine_angles(bridge, load, capacitance);  rectifier_wave(t, bridge, impedance, load, capacitance, amplitude, initial);
lossy_sine_angles(bridge, load, cap, amplitude, diode_r, drop);  lossy_rectifier_wave(t, bridge, impedance, load, cap, amplitude, diode_r, drop);
multiplier(stages, amplitude, capacitance, charge, load_mode, width=0.025, source_ratio=None, reverse_stages=False, precision=None);  packet_levels(stages, amplitude, charge_per_cap, early_fraction)
# pwlx.analytic.reference: Closed forms for real second-order poles and affine two-state intervals
damped_terms(alpha, omega_squared, time);  scalar_response(alpha, omega_squared, initial, slope, time);  transition2(matrix, time);  affine_map(matrix, source, time);  decimal_map(matrix, source, time);  fixed_point(intervals, propagator=affine_map);
interval_coefficients(matrix, source, duration, initial);  interval_moments(matrix, source, duration, initial);  polynomial_range(coefficients);  real_pole_moments(matrix, source, duration, initial);  modal_moments(matrix, source, duration, initial);
bisect_zero(function, left, right)
# pwlx.analytic.resonant_filter: Half-wave-symmetric resonant tanks feeding a physical output resistor and capacitor
ResonantHalfCycle(modes: str, matrices: tuple, starts: tuple, durations: tuple);  matrices(mode, supply, lr, cr, lm, load, output_c);  half_cycle(modes, supply, lr, cr, lm, load, output_c, period);  parallel_half_cycle(supply, lr, cr, load, co, period, guess)
# pwlx.analytic.sine_doubler: Exact conduction angles of a doubler with continuous sinusoidal excitation and DC load
sine_start(amplitude, cap, current);  oscillation(v, dv, frequency, t);  wave(times, impedance, amplitude, cap, current)
# pwlx.analytic.transfer_stage: Four-state transfer-capacitor power stages with explicit copper and capacitor ESR
TransferParts(supply: float = 6.0, period: float = 0.12, duty: float = 0.45, l1: float = 0.55, l2: float = 0.37, transfer_c: float = 0.27, output_c: float = 0.16, load: float = 2.6, r1: float = 0.055, r2: float = 0.04, transfer_esr: float = 0.13, output_esr: float = 0.09, switch_r: float = 0.067, diode_r: float = 0.041, diode_drop: float = 0.26);
simulator(cuk, p, *, reverse_r=inf, zero_current_switch=False, reduce=False, precision=None);  intervals(cuk, p)
# pwlx.analytic.validation_quadrature: A separate Padé propagation and positive-weight quadrature for auditing interval references
augmented(matrix, source);  pade_map(matrix, source, duration);  quadrature_moments(matrix, source, duration, initial, order)
```
