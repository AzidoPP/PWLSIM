# Native control events

These experiments use the public `pwlsim` API. Run
`python -B -m tests.control.test_capability` from the source tree root.
The rig has a 1 F capacitor charged at 1 A, so its voltage equals time in seconds. A switch
connects a 1 V source to a 1 Ω load and makes its gate observable.

| Behaviour | Experiment and observation |
|---|---|
| Periodic clock | `test_schedule_edges_and_gate_memory` wraps the high interval [0.875, 1.5) around a 1 s clock. The gate starts high, a rising comparator resets it at 0.25 s, and it stays low until 0.875 s. A scalar high schedule supplies only the initial value. A recurring set needs an actual edge; a recurring falling edge can also enforce maximum duty. |
| Directed crossings | `test_autonomous_hysteresis_and_both_directions` sets and resets one gate from separate falling and rising current thresholds. A third comparator with direction zero queues actions on both passes through 1.5 A. `test_edge_arming_and_clock_sampling` starts strictly above threshold. The ramp remains above threshold and a later scheduled edge does not retrigger the comparator. |
| Latch and priority | `test_native_priority_and_short_pulses` registers two opposing writes to one gate at the same crossing. The last registration wins for both orderings tested. A prequeued action at exactly the scheduled rising edge wins over the schedule. The API has no priority argument. Models that need a defined tie policy must encode it explicitly. |
| Blanking and minimum times | The same test emits a 1 ms pulse from roots at 0.200 and 0.201 s. There is no inherent minimum pulse width, refractory interval, comparator-enable argument or minimum interval between different comparators. The transport test places an action from an earlier crossing after an intervening reset. A delay alone does not blank a crossing or cancel an action. |
| Fixed transport delay | `test_transport_delay_and_restart` fires at 0.125 s with a 0.5 s delay. A reset at 0.2 s leaves the action queued. At the 0.375 s cut its remaining time is 0.25 s. Passing `x1, final_key, final_gv, final_pending, final_suppress` into the continuation produces the set at 0.625 s. Times passed to `pending0` are relative to the new start. |
| Clocked sampling and named state | `test_edge_arming_and_clock_sampling` clocks a switch while the ramp changes. The simulator still has just one analog state, and a trigger accepts a linear expression and a fixed integer assignment to a switch gate. Reading a gate as a signal, naming an independent counter as the target, and multiplying two outputs are rejected. A switched capacitor can store a physical sample. A sampled arithmetic update needs an external law. |
| Driven periodic operation | `test_driven_closed_orbit_and_sensitivity` uses a clock set, current reset and fixed output voltage. Inductor slopes +2 and −1 A/s imply duty 1/3, valley 4/3 A, peak 2 A and cycle multiplier −1/2. Both the shooting result and the public period-map derivative agree. |
| Autonomous operation | `test_autonomous_hysteresis_and_both_directions` chooses the lower-threshold crossing as the section. Between 1 and 2 A the same slopes give a free period of 1.5 s and mean 1.5 A. The section is a named trigger. The input gate bit and pending actions belong to the orbit. |
| Analog primitives | `test_public_elements_and_transformer_loading` checks the public device constructors and a source call with a time function. V and I take scalar values. There are R, L, C, CQ, K, XF, SW and D stamps. A 1:2 ideal transformer driving 4 Ω draws 1 A from a 1 V primary. Its voltage scaling includes reflected loading. |

The triggers above write fixed values to gates. The core discrete layer (`pwlsim.discrete`, tests/core/test_discrete.py)
adds what they reject: `Circuit.LogicSource` reads a bit as a voltage, `Counter`, `FlipFlop`, `Latch`, `OneShot` and
`Logic` hold and combine bits (transport or inertial delays, cancellation), `Comparator` writes a bit from two
triggers, and sampled blocks (`ZOH`, `DiscreteTF`, `DiscretePID`, `Quantizer` ...) hold real-valued registers
updated at clock edges with exact Jacobians.

## Interacting comparators, sampling and periodic boundaries

`test_comparator_fanout_and_discontinuous_input` assigns two independent gates
at the same root. Both switch at 0.25 s. A third comparator monitoring a gate's
algebraic voltage jump from 0 to 1 V misses its 0.5 V level. A physical RC driven by
the same gate trips at `0.25+0.12*ln(2)` s. Combinational logic that must react to a
discontinuous value needs a level decision at the event.

`test_transport_dead_time_on_reversing_request` issues opposite requests at 0.20
and 0.24 s with 0.10 s turn-on delay. The obsolete high-side turn-on arrives at 0.30 s.
The low-side turn-on arrives at 0.34 s. The two independent probes overlap for 0.16 s
of a 0.50 s run. A cancellable timer produces the expected short-pulse behaviour.
`test_track_hold_aperture_and_droop` measures a real switched storage capacitor's
finite acquisition time and hold droop. A clocked PI separately verifies sampled
real-valued memory.

`test_autonomous_clock_schedule_experiment` adds a 20%-duty probe clock to a
free-running hysteretic inductor. The driven transient sees 20% high. The autonomous
section solve ignores the prescribed edges and sees zero. A model with both a real
clock and state-dependent switching can use the driven return map.

`test_native_pending_time_at_shooting_section` has 0.0625 s of comparator delay
outstanding at the cut. The driven solver and full-state continuation start and
finish at 2.125 A. Public `period_map(x0)` accepts the continuous state and optional
configuration, so it initializes the pending queue empty and returns 3.825 A. Its
Jacobian at that cut is missing the timer coordinate. `test_logic.py` checks the orbit's
derivative with respect to a native pending time.

## Event arming near a prescribed edge

Run `tests/control/reproduce_trigger_band.py`. A 0.1 F capacitor charged at 1 A crosses
0.80000000001 V just after a clock at phase 0.8 of a 0.1 s period. With event
location tolerance 1e-13 of a period, the located phase is 0.800000000010005
(error 4.6e-15 of a period). The second case places a transient cut at phase 0.8
with no scheduled edge there and restarts from the documented state, configuration,
gates, pending actions and suppression names: uncut 0.800000000010004, restarted
0.800000000010005.

## Section convergence and event precision

In `test_modulation.py::test_constant_on_and_off_times_against_load`, select the
3.1 Ω on-time case (9 V line, 48 µH, 3.5 V threshold, 3 µs pulse, 48 steps).
Use the default event tolerance and request autonomous shooting tolerance 1e-11.
The solver reports a period-two pattern near a 3e-11 one-map residual. The RL
threshold equations give a one-clock orbit. At event tolerance 1e-13 of its
period the measured free period agrees with the equations. The numerical indication
at the tighter shooting target does not establish a physical period doubling.

## Ideal commutations

Run `python -B -m tests.control.reproduce_ideal_commutation`. With both off
resistances infinite and positive inductor current, the freewheel diode takes the
current as the switch opens. The second case uses 4 V, 35 µH, a 5 µF output initially
at 8 V, 8 Ω and a prescribed 47% on interval, main switch and rectifier with zero on
resistance and 1 MΩ off resistance. At the first clock cut the rectifier conducts, the
result returns key `(0, 1)` and next gate vector `[1]`, and the output is
7.98656611902 V; a restart with those fields and a fresh configuration resolution from
the same state both keep 7.98656611902 V.

