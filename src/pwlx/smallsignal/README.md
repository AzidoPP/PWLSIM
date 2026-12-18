# Small-signal analysis of switched circuits

Pass a recorded `pwlsim` steady state to `floquet` for stability or to `linearize` for a frequency
response. The model includes interval dynamics, perturbed switching times and both sides of
a discontinuous output. Input frequencies use Hz, times use seconds, and all circuit
quantities use SI units. Install the package (README.md at the source tree root).

## Voltage-mode buck loop

The 12 V buck has its integrator, filter poles, comparator ramp and complementary PWM switches
inside the circuit. A zero-DC series voltage source and shunt current source share the feedback
sense terminal. The type-II controller has a unity crossing near 988 Hz and 98.3° phase margin.

```python
import numpy as np
from pwlx.smallsignal import bode
from pwlx.smallsignal.examples.buck_loop import example, probes

orbit, model = example("II")                     # "III" selects the two-zero controller
f = np.geomspace(40., 40000., 48)
point = probes()
loop = model.with_loop(point, f)
db, phase_deg = bode(loop.loop_gain())
crossing, = loop.margins().unity_gain
print(crossing.frequency, crossing.margin)

zin = model.impedance(f, injection="line", voltage="supply", current="draw")
zout = model.impedance(f, injection="load", voltage="output", current="port_current")
audio = model.transfer("line", "output", f)
gft = model.general_feedback(point.voltage, "load", "output", f)
```

`point.voltage` and `point.current` select individual measurements. The voltage return ratio
is −Vreturned/Vdriven. The current ratio is Ireturned/Idriven with both currents leaving
the probe node. `DualInjection` combines both probes with loading in place.
`general_feedback` uses one auxiliary source and the normal signal drive. It returns the
closed, direct and asymptotic gains and `at_gain(g)` for a rescaled return-to-drive link at
the measured frequency. The other harmonic channels keep their closed-loop terminations.
[Example netlist](examples/buck_loop.py)

## Peak-current subharmonic

A 10 µs clock turns on a stiff-output buck. The inductor current plus a linear compensation
ramp trips the comparator at 7 A. Varying the output clamp sweeps equilibrium duty. With
a 40,000 A/s ramp the multiplier crosses −1 at duty 0.56. With zero ramp it crosses at 0.50.

```python
from pwlx.smallsignal import Threshold, floquet, linearize
from pwlx.smallsignal.examples.peak_current import current_mode, example

boundary, = example(slope=40000.)
sim, x0 = current_mode(.53, 40000.)
orbit = sim.steady_state(x0=x0, n_init=0)
st = floquet(orbit)
model = linearize(orbit, {"peak": Threshold("peak")}, {"current": "L.i"})

print(boundary.parameter, st.multipliers)          # −0.88679245 and 3.06e−7
h = model.transfer("peak", "current", .5/sim.T)    # about −j10.6103 A/A
phasor = model.real_tone(.5/sim.T, {"peak": 1j}, [0])[0]
```

The near-half-clock peak comes from the negative electrical mode. At exactly half clock a
real source's positive and negative input images coincide, so the measured phasor depends
on its phase relative to the clock. `real_tone` combines both images. Delayed gates driven
by one comparator use a common timing coordinate. Supply a tuple of thresholds to move
the shared reference on both actions. [Example netlist](examples/peak_current.py)

## Frequency-controlled LLC

A bipolar square wave drives a 22 µH / 100 nF tank with a 110 µH magnetizing branch.
Two diodes rectify a centre-tapped secondary into 9 Ω. Clock phase is continuous under
sinusoidal frequency control. At 115 kHz the mean output is 9.49737 V and its DC slope is
−0.0770177 V/kHz.

```python
from pwlx.smallsignal import Parameter, sampled_parameters
from pwlx.smallsignal.examples.llc import example, llc

orbit, model = example(115000.)
h_dc = model.transfer("frequency", "dc", 0.)       # V/Hz
bands = model.sidebands([1000., 10000.], [-2, 0, 2])
mean_model = model.sampled(readout="mean")
step = mean_model.step(12, amplitude=50.)          # V change for a 50 Hz clock step

held = sampled_parameters(orbit, {"clock": Parameter(115000., llc)}, {"out": "Load.v"})
print(held.states, held.B[:, 0], held.differences["clock"].step)
```

`example(115000., output_cap=12e-6)` adds a DC output capacitor and diode-blocking
intervals. `example(108000., load=6., magnetizing=None)` selects the series-resonant
stage. Its DC control gain reverses sign at 108.542 kHz. [Example netlist](examples/llc.py)

## Digital control loops

Held registers of sampled blocks (`ZOH`, `DiscreteTF`, `DiscretePID`, `Quantizer`, delays) are states of the
period map; their writes enter it as reset maps. A 100 kHz buck samples its output at each clock edge, a PID
computes the duty command and a ZOH applies it one sample later to a sawtooth DPWM. A `Register` input adds a
sample to the value a register receives (a digital summing point); a zero-DC source in front of the sampler is
the analog probe.

```python
import math
import pwlsim as P
from pwlx.smallsignal import Injection, Register, Source, floquet, linearize

c = P.Circuit("digital buck")
c.V("Vin", "in", "0", 12.)
c.SW("S1", "in", "sw", 0., math.inf, "q")
c.SW("S2", "sw", "0", 0., math.inf, "qn")
c.L("L1", "sw", "out", 20e-6)
c.C("C1", "out", "0", 20e-6)
c.R("RL", "out", "0", 2.)
c.V("Vi", "sense", "out", 0.)
c.Clock("clk", 1e-5)
c.DiscretePID("pi", "5 - v(sense)", "clk", ts=1e-5, kp=.01, ki=300., lower=0., upper=1.)
c.ZOH("d", "pi.y0", "clk")
c.Carrier("car", P.Sawtooth(0., 1., 1e-5))
c.Comparator("q", "d.y0", "car")
c.Logic("qn", "not", ["q"])
orbit = P.Simulator(c, 1e-5, {}, precision='required').steady_state()

print(floquet(orbit).multipliers)
model = linearize(orbit, {"digital": Register("d.y0"), "analog": Source("Vi"), "line": Source("Vin")},
                  {"out": "v(out)", "sense": "v(sense)"})
f = [100., 1000., 10000.]
tz = model.digital_loop_gain("digital", f)                       # z-domain loop gain T(z)
ts = model.loop_gain(Injection("analog", returned="out", driven="sense"), f)
audio = model.transfer("line", "out", f)                         # closed-loop line to output
```

`digital_loop_gain` is −r/x at the summing point of the register samples. With one write per period it is
T(z) at z = exp(j2πfT), the sum over every image and periodic in f. The analog probe measures the continuous
phasors at f: P0/(1 + T(z) − P0), the images other than P0 moved to the denominator (theory note).
`register_response(f, input, register)` gives the component at f of any register's sample sequence and
`registers` lists the registers written on the orbit. A quantizer has zero gain inside a step: the model is
exact for sampled-input perturbations smaller than the distance to the nearest decision level, which
`quantizers` reports, and a loop through the quantizer is open (zero loop gain, open-loop multipliers). A
sampled input on a decision level or a PID output on its limit raises `OneSidedWriteError`.

## Inputs and measurements

Pass dictionaries mapping input names to the ports below and output names to engine linear
expressions such as `"L.i"`, `"v(out)"` or `{"Vg.i": -1.}`. A tuple of ports applies
one input to all its members.

| Input | Meaning of one positive unit |
|---|---|
| `Source(name)` | Add 1 V or 1 A using the independent source's circuit polarity |
| `Threshold(name)` | Raise this comparator level by one unit of its expression |
| `Edge(phase, seconds_per_unit)` | Move all scheduled actions at this clock phase later by the specified time. At a trailing edge use the clock period for a unit duty change |
| `Frequency()` | Increase instantaneous clock frequency by 1 Hz |
| `Register(name)` | Add one unit to each value the held register (e.g. `"d.y0"`) receives at its writes |
| `Parameter(value, build, step)` in `sampled_parameters` | Change one held scalar through a fresh simulator factory. Supply a positive initial step for zero nominal value |

* **Continuous gain.** `response(f)` returns complex matrices with output and input as the
  last two axes. A frequency vector adds a leading frequency axis. `sidebands(f, orders)[k]`
  is the component at `f + k/model.period` from a unit exponential at `f`. A period-two
  orbit therefore has half-clock sideband spacing. `real_tone(f, phasors, orders)` accepts
  complex peak input amplitudes. The result gives peak phasors at signed output frequencies
  and actual mean variation at zero output frequency.
* **Digital command.** `response(f, hold=True)` measures the continuous output of a command
  held for each orbit. The update occurs just after the clock event. `sampled()`
  returns A, B, C, D for the right-limit sample. `sampled(readout="mean")` measures the
  ensuing cycle. `z_response(z)`, `poles`, `zeros(input=..., output=...)` and `step(count)`
  give the discrete transfer, all state poles, finite minimal channel zeros and samples at
  k=0 through count. Arbitrary factory inputs use controlled two-sided differences of the
  map at a fixed initial state, with the accepted step and error estimate in `differences`.
* **Weak harmonics.** The default `method="integral"` integrates the waveform variation.
  The optional `method="balance"` reconstructs the state harmonic from the differential
  equation and event jumps. It falls back to the integral at an ill-conditioned reference
  operator. At a removable Floquet alias the solution retains its finite limit.
* **Impedance and margins.** Use current positive into the tested terminal. A driven open
  terminal gives infinite impedance. `margins(point, f)` returns every isolated crossover
  resolved by the supplied positive increasing grid. Unity crossings carry Hz and signed
  phase margin in (−180°, 180°]. Negative-real crossings carry Hz and gain margin in dB.
  The `phase` field gives the unwrapped angle. `with_loop(point, f)` binds these choices
  to a new view. A sampled-array Bode phase is undefined at an exact transfer zero.
* **Free-running circuits.** Pass the same `section` to `floquet` or `linearize` that was
  supplied to `steady_state_autonomous`. `frequency_sensitivity()` gives Hz per constant
  input unit. DC baseband gain is the derivative of the cycle mean. Phase-driving excitation
  at a natural harmonic can produce secular motion. A compatible transverse input retains
  its finite response.
* **Ideal storage.** In a source-constrained held model the physical storage deviation is
  `x + state_feedthrough @ u`. `clock_impulse @ (u_new-u_old)` gives the output impulse
  area at a source update. The right-limit readout measures the regular value. A reconnected
  free capacitor can require an impulsive reset law, and a step sensed directly through an
  ideal derivative can require a finite-rise drive at a comparator.

## Stability and validity

`floquet(orbit)` reports multipliers, principal exponents in inverse seconds, the signed
radial margin `1 − max|λ|`, and decay rate `−log(max|λ|)/T`. Autonomous margins exclude
the neutral phase. `method` and `states` identify the map and its timer coordinates.
Near +1, centered eigenvalue offsets can resolve decay even when the printed multiplier is 1.

`boundaries(grid, evaluate)` tracks individual transverse modes. Choose a grid fine enough
to separate neighbouring branches and bracket each crossing. A +1 crossing is a candidate
for a fold. `saddle_node(orbit, parameter)` refines the fixed point and null direction
and verifies transversality and curvature. `stability_sensitivity` differentiates simple
modes and one-sided radial margins. `margin_sensitivity` differentiates simple crossover
frequencies and their gain or phase margins.

Keep the simulator at its recorded operating point while constructing an analysis. The
adapter checks physical endpoint closure, source values, active gates and comparator
predicates. The completed harmonic model owns its interval data. Grazing, order-dependent
switching and changing ideal storage constraints can lack a unique small-signal derivative.
An unfired latch is checked against its refined nominal extrema when its guard can move.
This check covers identified extrema on the recorded orbit.
A complementarity pair resting on its boundary over a piece, such as a limiter or PWL
resistor operated exactly at a breakpoint, has a one-sided derivative. The side the engine
holds depends on how the state was reached, so `RestingPairError` names the element and
the breakpoint. Orbits that cross breakpoints are differentiable.
Rate limiters and clamped integrators are linear within each mode: a slewing block keeps the deviation it had at
the slew start, a held one has none, a tracking rate limiter follows its input's deviation, and the engine's mode
changes are differentiated like other events. A block resting on a mode border over a piece, such as a rate
limiter whose input slope equals its limit, raises `ModeBlockError` naming the block and the border.
On an unstable orbit a sinusoidal particular solution can coexist with growing free modes.

The derivations, sampling conventions and reference approximations are in the theory note.
Each verification script runs separately or under the single-process runner.
[Theory](THEORY.md) · [Test runner](../../../tests/smallsignal/run_all.py)

```text
python -B -m pwlx.smallsignal.examples.buck_loop
python -B -m pwlx.smallsignal.examples.peak_current
python -B -m pwlx.smallsignal.examples.llc
python -B -m tests.smallsignal.run_all
```
