# Sampled and event-driven control

A control law of this package is a function that adds cards of the engine's discrete layer (`pwlsim.discrete`) to
a `pwlsim.Circuit` and returns a dict of the names it added.  The laws and the plant are one network: transients,
`steady_state`, `steady_state_autonomous` and `steady_state_continuation` solve them together, with the exact
monodromy (registers and pending actions are unknowns of the orbit, their writes carry the saltation of their
instant).  Use `GateControl` for gates written only by schedules and directed crossings.

## Core cards

`Circuit.Clock` (bits with their own period), `Comparator` (a bit from two triggers, optional hysteresis and
delay), `Logic` gates (transport or inertial delays), `Latch`, `FlipFlop` (D, JK, T, SR; data read at the left limit
of the clock edge), `Counter`, `OneShot`, `DeadTime`, the sampled blocks (`ZOH`, `DiscreteTF`, `DiscreteLTI`,
`DiscretePID`, `Quantizer`, `ADC`), `Carrier`, `Integrator` / `LTI` / `TF` blocks and `Reset` (a register write onto
a block state).  A switch reads the bit of its gate name; a bit name must differ from every element name.  A
zero-delay loop through the logic network is refused (`LogicLoopError`).

Rules of an instant: source events first (a carrier reset), then gate and clock edges, then the register writes of
the blocks clocked there (every block reads the state before any write); comparators follow every jump; a bit that
changes and changes back within one instant is no change for an inertial delay.  A fresh start (and a periodic solve
without `gv0`) builds the left limit at its start from the state: comparator levels and combinational outputs; its
edges at t0 then propagate as at any instant.

## Laws

| Law | Cards |
|---|---|
| `guarded_voltage_pwm` | clock-set flip-flop cleared by a stop comparator against a 0..1 sawtooth; leading and double edges as mirrored and half-period trailing laws |
| `guarded_current_mode` | clock-set flip-flop cleared by the trip comparator after a blanking one-shot or by a maximum-interval clock; slope compensation as a carrier term |
| `line_feedforward_pwm` | integrator of the line restarted by the clock (`Reset`), trip comparator against the command, max-duty window clock |
| `sampled_pwm` | duty held over the clock (a ZOH or a register of the same clock) against a sawtooth or triangle; skip / extend below a minimum on-time, max-duty window |
| `sampled_phase_bridge` | lag sampled and clipped at the clock, two comparators on the clock's carrier, dead-time legs |
| `phase_oscillator` | integrator of the frequency, half-cycle comparator, cycle comparator restarting the phase (`Reset`) |
| `hiccup` | counter of fault edges (cleared by a healthy bit), inhibit one-shot at the trips-th fault |
| `burst_enable` | SR flip-flop clocked by the sampling clock on two comparators (below lower, above upper) |
| `compensator_block` | a `Compensator` as an unloaded `LTI` block (no current into the measured circuit) |

## Clocked PI example

An ideal synchronous leg feeds a 1 Ω, 0.4 F RC. At each 0.1 s clock a discrete PI samples the capacitor and
commands one trailing pulse.

```python
import math
import pwlsim as P
from pwlx.control import sampled_pwm

c = P.Circuit()
c.V("supply", "bus", "0", 1)
c.SW("high", "bus", "sw", 0, math.inf, "hi")
c.SW("low", "sw", "0", 0, math.inf, "lo")
c.R("R", "sw", "out", 1)
c.C("C", "out", "0", 0.4, v0=0.3)
period = 0.1
c.Clock("sample", period)
c.DiscretePID("pi", "0.42 - C.v", "sample", ts=period, kp=0.7, ki=1.6, lower=0, upper=1, antiwindup="track",
              i0=0.34)
sampled_pwm(c, "pulse", period, "pi.y0", "hi", clock="sample", complement="lo")
orbit = P.Simulator(c, period, {}, precision='required').steady_state(tol=1e-11)
print(orbit.x0[0])                                # sampled output 0.42 V
```

At a fixed point the sampled error is zero; the cycle mean is the duty times the supply.  The closed-form RC
response and its two-by-two monodromy are in `tests/control/test_logic.py`.

## Laws without a core form

A timer started by its own output (a constant-time pulse with a level check at the end of a mandatory rest, a
minimum dwell time on each gate state) is a zero-delay loop through a one-shot and is refused; a register update with
a product of inputs (a sampled power command u += k (P - u i)) has no register map.  `STATUS.md` names both.
