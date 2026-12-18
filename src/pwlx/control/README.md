# Analog and sampled control for pwlsim

Install the package and import `pwlx.control`. Native readouts accept
output names, real constants, coefficient dictionaries or lists of name/coefficient
pairs. Netlist macros return expressions for `Result.avg`, `Result.samples`,
`ACResult.value` or a trigger. Control laws add core cards to the circuit and return the names they. Frequencies are Hz, slopes are signal units per second and times are seconds.
Pass complete control specifications into a circuit before building its simulator.

![Clock-sampled buck load step, two boost current cycles with and without added slope, and constant-on-time buck frequency versus resistance](figures/worked_examples.png)

The three worked circuits are shown in the [vector figure](figures/worked_examples.pdf).
The plotted coordinates and axes are in the [TikZ source](figures/worked_examples.tex).

## Voltage-mode buck with type-III compensation

The 100 kHz synchronous buck uses 12 V input, a 5 V reference, 47 µH, 33 µF and a 4 Ω
load. The compensator has integral gain 258/s, zeros at 1.5 and 3 kHz, and poles at
22 and 48 kHz. Its integral uses winding fluxes and has no DC path to the output.
The physical high-frequency sense branch draws its modeled current.

```python
from pwlx.control.examples import voltage_buck
from pwlx.control import transient_steps

sim = voltage_buck()
op = sim.steady_state(tol=1e-11)
print(op.avg("output.v"))                       # 5.000000000 V
print(op.value("output.v"))                     # 4.997239033 V at the clock
step, = transient_steps(sim, [(220*sim.T, {"step": 0.1})], start=op, nsamp=1)
times, volts = step.samples("output.v")
print(volts.min())                              # about 4.92513 V
```

The added 0.1 A load gives a 72.109 mV sampled dip at cycle 4. It settles in 80
cycles within 2% of the largest deviation from the final sampled level. For an
operating-point sweep, reset `sim.ckt.set("step", 0)` and call the native
`steady_state_continuation("load", target, start=4, x0=op.x0, key0=op.key0)` on
the simulator. A clock-updated soft start can use the same transient interface.

```python
cold = voltage_buck(reference=0)
ramp = [((k+1)*cold.T, {"reference": 5*(k+1)/40}) for k in range(40)]
startup = transient_steps(cold, ramp + [(140*cold.T, {})], nsamp=4)
```

The dominant real multiplier is 0.97834734, giving a 456.82 µs decay time. The
complex pair rings at 4.934 kHz with a 140.70 µs envelope time constant. Switched
ringdown transients verify both modes independently of the returned engine Jacobian.

## Peak-current boost and subharmonics

This boost delivers current into a stiff 9 V bus. With 3 V input, 10 µH and a
10 µs clock, its slopes are +0.3 A/µs on and −0.6 A/µs off. The nominal duty is
2/3. At this duty the uncompensated continuous-conduction one-clock multiplier
is −2. A 2.1 A peak allows one pulse in two to reach discontinuous conduction.

```python
from pwlx.control.examples import peak_boost

sim = peak_boost(3, 9, peak_command=2.1)
two = sim.steady_state(nper=2, tol=1e-10)
print([e["t"]/sim.T for e in two.switching("main") if e["new"] == 0])
# Turn-offs at 0.700001 and 1.599998 clocks.

stable = peak_boost(3, 9, peak_command=6.1, slope=600e3)
one = stable.steady_state(tol=1e-10)
print(one.value("power.i"))                     # 0.1 A valley
```

The compensated command includes the 4 A artificial ramp at the nominal turn-off
instant. The physical peak stays at 2.1 A. The valley-map multiplier becomes zero.
The tests also cover duties below, at and above the uncompensated half-duty boundary.

For an output that moves each cycle, supply `capacitance` and `load`.
With 4 V input, 35 µH, 8 Ω, 5 µF and a 20 mΩ rectifier, the flip occurs at
45.8222% duty. At a 1.974228 A command the two successive duties are 32.7850%
and 59.4351%, with positive winding current throughout. Increasing the output
capacitance to 320 µF moves the boundary to 49.9778%.

## Constant-on-time buck frequency against load

A 9 V asynchronous buck with a 48 µH inductor drives a resistive load. Its load
voltage falls through 3.5 V to start a 3 µs pulse. The output capacitance is zero
in this analytic example, so the winding current and load voltage have the same
threshold times.

```python
from pwlx.control.examples import cot_buck

for ohms in (1.7, 3.1, 6.2):
    sim = cot_buck(ohms)
    orbit = sim.steady_state_autonomous("timer.start", tol=1e-11)
    print(ohms, 1e-3/orbit.info["period"])       # 139.827, 147.418, 162.235 kHz
```

The section begins with a 3 µs turn-off pending. With load resistance R and on-time
w, the upper voltage is `Vin+(Vlo-Vin)*exp(-R*w/L)`. The off-time is
`(L/R)*log(Vhi/Vlo)`. The solve finds the free period from the section crossing.

`cot_buck` also accepts `capacitance` and `esr`. At 12 V input, 4.95 V threshold,
33 µH, 22 µF, 0.18 Ω ESR and 2.5 µs on-time, loads of 2, 4 and 8 Ω give
166.524, 166.589 and 166.624 kHz. The finite capacitor gives a much smaller
load-frequency variation. A two-state KVL/KCL calculation checks each threshold
and period independently.

## Blocks and switching conventions

| Need | Public calls and conventions |
|---|---|
| Reference, divider, gain | `reference`, `divider`, `error_amplifier`, `feedforward` and `linear` return native affine readouts. `finite_error_amplifier` takes a gain-bandwidth product. |
| Physical reference and sampler | `soft_reference` ramps at constant current to a diode-clamped rail. `track_hold` stamps the track resistance, storage capacitance and optional leakage resistance. Both can drive a measured terminal. |
| Current and voltage conditioning | `current_sense` includes the physical shunt and optional RC filter. `lowpass` returns an RC capacitor voltage. `clamp` stamps two diodes, two rails and a series resistor. |
| Type I, II, III | `Compensator(Ki, zeros_hz, poles_hz)` or `Compensator.from_rc(r1, c1, r2=..., c2=..., r3=..., c3=...)`. `compensate` takes either an integral readout in volt-seconds or a physical shunt inductance. A shunt inductor can draw DC. |
| Carriers | `ramp_source` returns a voltage readout and clock schedule. Select `rising`, `falling` or `triangle`. Its physical output is intended for a high-impedance input. |
| Voltage PWM | `voltage_pwm` supports `trailing`, `leading` and `double`. Native directed crossings assume that the command stays inside the rails. A complementary gate gets delayed turn-on. Both gate intervals must exceed the requested dead time. |
| Current modulation | `current_mode` supports clock-set peak and clock-reset valley modes. Supply a maximum clock-to-trip fraction and optional artificial slope. `average_current_pwm` compensates the error between reference and current-sense voltages. |
| Free-running control | `hysteresis` accepts voltage or current thresholds. `constant_time` schedules an on- or off-time on a demand crossing. With native transport delays, demands closer together than the pulse width can queue more actions. |
| Bridges and rectification | `phase_shift_bridge` takes leg-B lag in cycles in the open interval (0, 0.5). `voltage_oscillator` drives a phase inductor, with frequency proportional to its positive input voltage. `synchronous_rectifier` takes total leg current and a reverse-crossing turn-off delay. |
| Simulation | `GateControl.simulator(ckt, T, precision=...)` installs the schedule and crossings (the `Simulator` options, `precision=` among them, are passed on). `combine` joins controllers. Every native model can use engine transient or shooting methods appropriate to its clock. `transient_steps` preserves continuous state, configuration, gate bits, pending actions and trigger suppression across each step. |
| Clocked logic and protection | Laws add core cards to the circuit (`LOGIC.md`): `Clock`, `Comparator`, `Latch`, `FlipFlop`, `Counter`, `OneShot`, `DeadTime` and sampled blocks with held registers. `guarded_current_mode` blanks peaks and checks the comparator level at release. `steady_state`, `steady_state_autonomous` and `steady_state_continuation` solve the laws with the plant. |
| PWM limits and faults | `guarded_voltage_pwm` saturates analog commands at the rails; with a dead time a request shorter than it never turns its side on. `sampled_pwm` can skip or extend a pulse below minimum on-time and cap duty. `hiccup` and `burst_enable` implement fault retry and sampled burst hysteresis. |
| Unloaded analog feedback | `compensator_block` adds a `Compensator` as a core `LTI` block on any affine voltage/current measurement (no circuit branch); `Circuit.LTI` / `TF` give other readouts. Their outputs feed comparators and laws (`OBSERVERS.md`). |
| Line feed-forward | `line_feedforward_pwm` integrates measured line voltage from each clock. The gate is high while the applied volt-seconds are below the command times the clock period divided by gain. A line change during a pulse advances or delays that pulse's own falling edge. |
| Sampled phase and free-running timing | `sampled_phase_bridge` uses a single lag sample per clock for both lagging-leg edges. `phase_oscillator` integrates a frequency signal and restarts its phase at each cycle; its free orbit is `steady_state_autonomous(name + ".cycle.on")`. |
| Held electrical outputs | A sampled block (`DiscretePID`, `ZOH`, `DiscreteLTI`) holds a register; a controlled source `Circuit.E` / `G` reading it drives a real load until the next update. The register is an unknown of the periodic orbit. |

The event API and a sampled PI example are in [LOGIC.md](LOGIC.md). A zero-input-current
type-III controller and its integration method are in [OBSERVERS.md](OBSERVERS.md).
The individual circuit derivations are in [THEORY.md](THEORY.md). Native trigger
experiments and edge cases are in [CAPABILITY.md](CAPABILITY.md). Run the full
extension suite with `python -B -m tests.control.run_all` in a single-threaded
BLAS environment.
