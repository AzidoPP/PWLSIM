# pwlx.devices

Example: `examples/guide_library.py`. Conventions: [start.md](start.md#conventions).

## Usage

`pwlx.devices` holds the registry `DEVICES`, `add_device` and helpers that add elements to a `Circuit` or fit quantities: passives with parasitics and ESR ladders, diodes / stacks / recovery, MOSFET and charge curves, switching energy, magnetics, parameter records. `add_device` stamps MOSFET, IGBT, BJT, op-amp, comparator, TL431, ... as elements of [circuit.md](circuit.md); `describe(kind)` lists pins and parameters; the same devices are `X` cards in decks ([netlist.md](netlist.md)).

```python
add_device(c, "opamp", "U1", "0", "m", "o", "0", gain=1e5, vol=-12.0, voh=12.0)       # pins (inp, inn, out, ref)
```

## Interface

Device models and helpers. `add_device` stamps a registered device (`DEVICES`) on a circuit; the `add_*` functions take the
`Circuit` first and a unique instance `name` and add elements to it; the other functions compute or fit quantities. SI
units. The kinds of `DEVICES`, their pins and parameters are printed by `describe()`. Signatures below; the docstrings
are the specification.

```python
# Registry
Device(name: str, summary: str, pins: tuple, params: tuple, network: object, writers: dict, limits: str, signals: tuple = (), check: object = None)
  .resolve(given, instance=None)  .primitives(values, instance=None)
Param(name: str, unit: str, default: object, doc: str, card: bool = True);  Prim(kind: str, local: str, nodes: tuple, value: object = None, control: tuple = (), const: float = 0.0, laplace: tuple = None, ic: float = 0.0, block: tuple = None);
Stamp(name: str, kind: str, elements: dict = <factory>, nodes: dict = <factory>, diodes: int = 0, controls: GateControls = <factory>);  DEVICES;  add_device(circuit, kind, name, *pins, **params);  describe(kind=None);  diode_count(kind, **params);
subcircuit_text(kind, params=None)
# Passive elements and parasitics (`add_*`)
add_capacitor(circuit, name, positive, negative, capacitance, *, esr=0.0, esl=0.0, v0=0.0);  add_inductor(circuit, name, positive, negative, inductance, *, dcr=0.0, winding_c=0.0, i0=0.0, v0=0.0);
add_pcb_loop(circuit, name, positive, negative, *, forward_l, return_l, mutual, resistance=0.0);  add_resistor_network(circuit, name, branches);  add_winding_capacitances(circuit, name, links);  ceramic_curve(voltage, capacitance, segments, *, c_zero=None);
loop_inductance(forward_l, return_l, mutual);  add_esr_ladder(circuit, name, positive, negative, ladder)
ESRLadder(resistance: float, branches: tuple = ())
  .impedance(frequency)
FosterBranch(kind: str, resistance: float, corner_hz: float)
  .impedance(frequency)
ESRFit(ladder: ESRLadder, rms_relative: float, max_relative: float, refinement_converged: bool | None = None);  fit_esr(frequency, resistance, *, rc_hz=(), rl_hz=(), refine=False)
# Diodes, stacks and recovery
add_diode(circuit, name, anode, cathode, law=DiodeLaw(vf=0.0, ron=0.0, roff=inf, tau=None, forward=None), *, junction=None, reverse_voltage=0.0, stored_charge=0.0, forward_current0=0.0);
add_stack(circuit, name, anode, cathode, sections, *, reverse_voltages=None);  DiodeLaw(vf: float = 0.0, ron: float = 0.0, roff: float = inf, tau: float | None = None, forward: ForwardRecovery | None = None)
DiodeEnergy(port_work: float, slope_heat: float, barrier_heat: float, leakage_heat: float, excess_heat: float, carrier_change: float, junction_change: float, relaxation_change: float)
  .heat  .stored_change
diode_energy(result, name, law, *, junction=None)
StackSection(law: DiodeLaw, junction: ChargeCurve | None = None, sharing_r: float = inf, sharing_c: float = 0.0)
  .reverse_charge()
StackDivision(voltages: ndarray, transferred_charge: float);  dc_sharing(sections, reverse_voltage);  capacitive_sharing(sections, reverse_voltage);  reverse_charge_sharing(sections, reverse_voltage, *, initial_voltages=None, recovered_charges=None)
ForwardRecovery(resistance: float, time_constant: float)
  .from_step(forward_current, excess_voltage, recovery_time, fraction)  .inductance
RecoveryFit(tau: float, predicted: SnapRecovery, relative_errors: dict, time_condition: float = nan);  SnapRecovery(trr: float, irrm: float, qrr: float);  fit_recovery(forward_current, di_dt, *, qrr=None, trr=None, irrm=None, forward_dwell=None);
snap_recovery(tau, forward_current, di_dt, *, forward_dwell=None);  step_recovery(tau, stored_charge, reverse_current)
# Switching devices, charge curves and commutation
add_mosfet(circuit, name, drain, source, *, level, gate=None, gate_pin=None, channel=None, body=None, caps=None, driver=None, source_inductance=0.0, temperature_c=25.0, vds0=0.0, vgs0=0.0, source_current0=0.0)
Channel(ron: float, roff: float = inf, tempco: float = 0.0, reference_c: float = 25.0)
  .resistance(temperature_c)
MillerGate(resistance: float, threshold: float, plateau: float, band: float, weak_resistance: float)
MosfetCaps(ds: ChargeCurve, gd: ChargeCurve, gs: ChargeCurve)
  .output_curve()  .from_terminal_cv(vds, coss, crss, ciss, segments, *, gate_bias_vds)  .charges(vds, vgs)  .energy(vds, vgs)  .capacitance_matrix(vds, vgs)  .biases(name, vds, vgs=None)  .add_to(circuit, name, drain, gate, source, vds, vgs)
TerminalChargeSurface(ds: ChargeCurve, gd: ChargeCurve, pair: ChargeCurve, ratio: float)
  .from_terminal_cv(vds, coss, crss, ciss, segments, *, ratio=None)  .output_curve()  .charges(vds, vgs)  .energy(vds, vgs)  .capacitance_matrix(vds, vgs)  .biases(name, vds, vgs=None)  .add_to(circuit, name, drain, gate, source, vds, vgs)
align_terminal_cv(coss, crss, ciss, *, c_zero=(None, None, None))
ChargeCurve(voltage: ndarray, charge: ndarray)
  .linear(capacitance)  .add_to(circuit, name, positive, negative, *, v0=0.0)  .bias(name, voltage)  .q(voltage)  .voltage_at(charge)  .energy(voltage)  .incremental(voltage)  .c_time(voltage)  .c_energy(voltage)  .table  .constant_capacitance
FitErrors(max_charge: float, rms_charge: float, max_energy: float, rms_energy: float, end_energy: float);  fit_qv(voltage, charge, segments, *, objective='charge');
fit_cv(voltage, capacitance, segments, *, c_zero=None, objective='charge', interpolation='linear');  cv_fit_errors(fit, voltage, capacitance, *, c_zero=None, interpolation='linear');  qv_fit_errors(fit, voltage, charge);
HardCycle(low_voltage: float, high_voltage: float, rising_heat: float, falling_heat: float, power: float);  ResonantTransition(reached: bool, time: float, voltage: float, current: float);
hard_switching_cycle(low, high, bus, *, frequency, duty, ron_high, ron_low);  resonant_transition(low, high, bus, start, stop, *, inductance, current, drive=0.0);  hard_edge_loss(discharged, charged, bus);
zvs_energy(low, high, bus, start, stop, *, drive=0.0);  node_charge(low, high, bus, start, stop)
# Magnetics and windings
add_transformer(circuit, name, windings, *, magnetizing, leakage, remanence=0.0, hysteresis=None, currents=None, direction_at_knee=0, hysteresis_currents=None);  add_saturating_inductor(circuit, name, positive, negative, curve, *, i0=0.0, direction_at_knee=0);
add_hysteresis(circuit, name, positive, negative, loop);  add_stop_loop(circuit, name, positive, negative, loop, *, currents=None);  add_coupled(circuit, name, terminals, matrix, *, currents=None);
add_cantilever(circuit, name, terminals, matrix, *, currents=None);  cantilever_parameters(matrix);  fit_bh(field, induction, *, turns, area, length, gap=0.0, segments=None);  effective_permeability(mu_r, length, gap)
FluxCurve(current: ndarray, linkage: ndarray)
  .flux(current)  .current_at(linkage)  .energy(current)  .inductances
CoerciveLoop(current: float)
  .from_cycle_loss(joules, linkage_low, linkage_high)
StopCell(elastic_linkage: float, current_limit: float)
  .cycle_loss(linkage_peak)  .inductance
StopLoop(cells: tuple)
  .cycle_loss(linkage_peak)  .state_after(linkage_history, initial=None)  .initial_state(currents)
LoopFit(loop: StopLoop, rms_relative: float, max_relative: float)
MajorLoopFit(curve: FluxCurve, coercive: CoerciveLoop, zero_induction: float, turns_area: float, cycle_joules: float, rms_current_error: float, max_current_error: float)
  .relative_linkage(induction)
fit_loop_loss(linkage_peak, energy_per_cycle, *, elastic_linkages);  fit_major_loop(induction, ascending_h, descending_h, *, turns, area, length, gap=0.0, segments=None);  WindingFit(matrix: ndarray, rms_relative: float, max_relative: float);
fit_winding_matrix(open_inductances, short_tests);  leakage_matrix(magnetizing, turns, leakage)
# Parameter records
Parameters(device_class: str, synthetic: bool, fields: mappingproxy)
  .value(name, unit)  .vector()
ParameterVector(names: tuple, values: ndarray, lower: ndarray, upper: ndarray, units: tuple, sources: tuple);  read_parameters(record, *, temperature_c=None, sample=None);  capacitor_parameters(p, *, segments);  rectifier_parameters(p, *, segments);
mosfet_parameters(p, *, level, segments);  magnetic_curve(p, *, segments=None);  magnetic_loop(p, *, segments=None)
```

- `Device`: `resolve(given, instance=None)` checks the parameters where the device is added (unknown or missing, a required one given as None, a card parameter that is not a real finite number).
- `Stamp`: result of `add_device`: `elements` (local name -> circuit element name), `nodes` (internal node names), `diodes` (count), `controls` (`GateControls` of sensed switches).
- `add_device`: all elements are validated before the circuit changes; returns a `Stamp`; `InputError` for a wrong pin count or a missing required parameter; the kinds `clampint` and `ratelimiter` raise `AttributeError` (use `Circuit.Integrator(lower=, upper=)`, `Circuit.RateLimiter`).
