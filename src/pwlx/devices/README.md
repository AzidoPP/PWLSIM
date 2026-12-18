# PWL device models

All values use SI units. Install the package (README.md at the source tree root). Device functions build a standard `pwlsim.Circuit`. [Element capabilities](CAPABILITY.md) lists the measured engine laws.

Give each macro a unique name. Internal nodes and elements use that name as a prefix. Builders validate their public element calls as a group, so a rejected value or duplicate element name leaves the destination circuit available for a corrected build.

## Registered devices

`library.py` holds one table, `DEVICES`. Each entry gives the pins, the parameters (SI unit, default, meaning; *required* parameters have no default, *absent* ones add their part only when given), the canonical network of core primitives built from the parameters (ideal diodes with forward drop, on-slope and optional charge recovery, ideal switches, linear R / L / C, sources, linear controlled sources, rational transfer functions, sub-devices), one note per external tool, and the model's limits. The same network feeds both routes:

```python
import pwlsim as P
from pwlx.devices import add_device, describe
c = P.Circuit()
add_device(c, "igbt", "Q1", "c", "0", "g", vce0=1.2, rce=0.02, dvf=1.5)      # gate signal "g"
add_device(c, "npn", "Q2", "k", "b", "0", bf=50, vbe=0.7, vbc=0.5)
print(describe("npn"))                                                       # pins, parameters, limits
```

```spice
Xq1 c 0 g igbt vce0=1.2 rce=0.02 dvf=1.5
Xq2 k b 0 npn bf=50 vbe=0.7 vbc=0.5
```

`add_device` returns a `Stamp`: the core names of the elements (`Q2.dbe`, `Q2.fc`, ...; the main element is called by the device name), the internal nodes (`Q2.xe`), the number of ideal diodes, and the gate controls of devices whose switches sense a voltage (`nmos`, `pmos`, `comparator`): merge `stamp.controls.initial` into the gate schedule, then `stamp.controls.attach(simulator)`. In a netlist the X card names the device; a deck subcircuit of the same name takes precedence; elements are `<instance>:<card>` (`xq2:dbe`). `subcircuit_text(kind, params)` shows the card form. The ngspice, SIMPLIS and PLECS writers receive the flattened network.

The configuration of ideal diodes at an instant is found by enumerating at most 6 ideal diodes per circuit; the third column gives each device's count with its default parameters (`diode_count`).

| Device | Pins | Diodes | Model |
|---|---|---:|---|
| `diode` | a k | 1 | v = vf + ron i (on), i = v / roff (off); optional charge-control recovery (tau), linear `cj` or charge-curve `junction`, forward-recovery R ∥ L (`fr_r`, `fr_tau`) |
| `schottky`, `led` | a k | 1 | the diode line without stored charge; optional `cj` |
| `zener` | a k | 2 | forward a → k (vf, ron) and breakdown k → a (vz, rz) |
| `tvs` | a b | 2 | breakdown at vbr (a above b) and vbr_rev (b above a), slope rd |
| `bridge`, `bridge3` | ac1 ac2 p n / a b c p n | 4 / 6 | single- and three-phase diode bridges, one diode law |
| `mosfet` | d s g | 0–1 | channel ron / roff switched by the gate signal g, body diode s → d, linear `coss`, or the charge curve Q(v_ds) as card points `coss_v1 coss_q1` .. `coss_v8 coss_q8` (explicit (0, 0), increasing) or the Python `coss_curve` (ChargeCurve) |
| `nmos`, `pmos` | d g s | 0–1 | channel on while v(g, s) > vth (v(s, g) for pmos), hysteresis half-width vh (two core triggers), body diode, linear cgs / cgd / cds |
| `bidirectional_switch` | p n g | 0 | two anti-series switches on one gate signal |
| `igbt` | c e g | 1–4 | c → e conduction v_ce = vce0 + rce i_ch only with the gate on (reverse blocking); anti-parallel diode (dvf, dron, dtau); coes; first-order tail i_tail = tail_fraction i_ch / (1 + s tail_tau) while v_ce ≥ 0 |
| `npn`, `pnp` | c b e | 2 | piecewise-linear Ebers-Moll: junction diodes b-e (vbe, rbe) and b-c (vbc, rbc), bf times the forward and br times the reverse junction current between c and e; cut-off, active, saturation (v_ce = vbe − vbc + slope terms) and reverse-active follow from the junctions; rb, rc, re, cje, cjc |
| `darlington` | c b e | 4 | two npn (bf1, bf2), optional rbe2; v_ce(sat) = 2 vbe − vbc |
| `opto` | a k c e | 3 | LED (led_vf, led_ron); its current injects ctr / bf i_led into the base of an npn output transistor, so the active collector current is ctr i_led and saturation follows from the junctions |
| `opamp` | inp inn out ref | 2–4 | 1 S of v(inp, inn) + vos into gain Ω ∥ 1 / (2π gbw) F (one pole at gbw / gain), the pole node clamped to [vol, voh] by ideal diodes (no windup), unity buffer and rout; optional slew limit (input current clamped to ± slew C) |
| `comparator` | inp inn out ref | 0 | out switches to voh / vol behind rout when v(inp, inn) crosses vt ± vh (two complementary switches on core triggers, exact instants) |
| `tl431` | k a r | 3–5 | i_k = gm (v(r, a) − vref) / (1 + s / 2π fp) clamped to [0, i_max], sunk k → a while v(k, a) ≥ v_min + ron i_k, saturated below; optional reverse diode |
| `gyrator` | p1 n1 p2 n2 | 0 | i(p1) = g v(p2, n2), i(p2) = −g v(p1, n1) |

A new device is one `register(Device(...))` call: pins, `Param` rows, a `network(params)` function returning `Prim` rows, writer notes and limits; its checks are rows of the case table in [test_library.py](../../../tests/devices/test_library.py) (one deck per case, both routes and both backends against the closed form) and, for the external tools, rows of `tests/elements/threeway_cases.csv`.

## Fit an output capacitance and predict ZVS

This synthetic digitization gives differential capacitance in farads on a logarithmically spaced voltage axis. Its measured zero-bias point anchors the charge integral.

```python
import numpy as np
from pwlx.devices import fit_cv, node_charge, zvs_energy

v = np.r_[0., np.geomspace(0.05, 48., 120)]
c = 2e-9 / np.sqrt(1 + v / 4)
cap = fit_cv(v, c, 8)
bus, inductance = 48., 3e-6
t = node_charge(cap, cap, bus, 0, bus) / 2.0   # seconds at 2 A
w = zvs_energy(cap, cap, bus, 0, bus, drive=0)
i_min = np.sqrt(2*w/inductance)                # A, inductor injects current at midpoint
```

`fit_cv` interpolates C linearly in physical voltage and integrates that interpolant. If the first sample is above zero, pass an explicit `c_zero` in F. For measured absolute charge, use `fit_qv(v, q, segments)` with an explicit (0,0). A signed sweep retains the origin and allocates the total segment budget across both polarities. Both fitters retain end charges and select exactly the prescribed number of segments from the input knots. The default objective minimizes the voltage integral of squared absolute charge error. The dynamic program uses O(k n²) time and O(k n) memory for k segments and n data points.

`objective="energy"` minimizes the sum of absolute errors in ∫v dQ over the selected segments. On a nonnegative sweep with monotone differential C these errors share a sign, so this choice also minimizes absolute stored-energy error at the measured maximum voltage. `cv_fit_errors(cap, v, c)` and `qv_fit_errors(cap, v, q)` give continuous maxima and RMS errors in C and J and the signed full-scale energy bias. With 4, 8 and 16 charge-optimized segments, the synthetic sweep above gives 0.2793, 0.07026 and 0.01804 nC RMS charge error.

For C = C₀/(1+V/V₀)² the energy-optimal knots have equal increments h in log(1+V/V₀). The stored-energy bias per segment is exactly C₀V₀² [sinh(h) − h]. The benchmark checks every retained breakpoint at 4, 8, 16 and 32 segments.

For points connected by straight lines on logarithmic C and V axes, select `interpolation="loglog"` in both `fit_cv` and `cv_fit_errors`. Between positive samples the reference is C = C_a (V/a)^p. At p = −1 the charge integral is logarithmic and at p = −2 the energy integral is logarithmic. The interval from zero to the first positive sample is linear. Knot selection uses positive Gaussian quadrature in log voltage with the exponent span bounded on each panel.

`cap.table` goes straight into `Circuit.CQ`. `cap.q(v)`, `cap.energy(v)`, `cap.incremental(v)`, `cap.c_time(v)` and `cap.c_energy(v)` report Q, ∫v dQ, dQ/dV, Q/V and 2E/V² respectively. Energy is continuous across every knot. Outer slopes continue beyond the measured interval. `ChargeCurve(v, q)` also accepts signed tables containing an explicit origin.

`cap.add_to(circuit, name, p, n, v0=...)` and the macro builders use the native voltage-state C for identical slopes and the charge-state CQ for varying slopes. Both expose `name.v`. Evaluate `cap.q(result.value(name+".v", "end"))` for terminal charge in either representation. The AC bias mapping includes the branches that need a CQ bias.

For an inductor between a stiff potential and the midpoint, `zvs_energy` integrates (v − drive) times the two differential midpoint capacitances along the requested excursion. At 0 V drive, a 0-to-bus transition needs E_low + bus Q_high − E_high. Identical devices need bus Q, which reduces to 2E for constant capacitance. A constant-current drive instead has duration ΔQ/I.

`resonant_transition(low, high, bus, start, stop, inductance=L, current=i0, drive=Vd)` also gives the time. On each capacitance segment the midpoint follows an LC sinusoid about Vd. The result contains `reached`, `time`, `voltage` and `current` at arrival or at the first turnaround. A rail whose residual kinetic energy is within the accumulated work's rounding uncertainty is reported as a zero-current arrival. ZVS during an imposed dead time requires rail arrival within that interval.

## Half-bridge loss against frequency

This synthetic pair has the same output curve on both sides. Each channel commutates a capacitive load with a stiff 48 V supply. The gate is tied electrically to its source for the charge measurement. Logic gates control the level-2 channels.

```python
import pwlsim as P
import numpy as np
from pwlx.devices import Channel, DiodeLaw, MosfetCaps, add_mosfet, hard_edge_loss

bus = 48.
v = np.r_[0., np.geomspace(0.05, bus, 120)]
coss = 2e-9 / np.sqrt(1 + v/4)
crss = .35e-9 / (1 + v/6)
cs = MosfetCaps.from_terminal_cv(v, coss, crss, 1.5e-9 + crss, 8, gate_bias_vds=24.)
output = cs.output_curve()
for frequency in (100e3, 500e3):
    T = 1/frequency
    circuit = P.Circuit()
    circuit.V("rail", "bus", 0, bus)
    for name, d, s, logic, vds in (("H", "bus", "mid", "h", bus), ("L", "mid", 0, "l", 0.)):
        add_mosfet(circuit, name, d, s, level=2, gate=logic, channel=Channel(0.8),
                   body=DiodeLaw(0.7, 0.15), caps=cs, vds0=vds)
    sim = P.Simulator(circuit, T, P.halfbridge(T, names=("h", "l")), precision='required')
    sim.rec_steps_max = 1
    r = sim.transient(T)
    print(frequency, r.power("H")+r.power("L"), 2*frequency*hard_edge_loss(output, output, bus))
```

The source supplies VQ to the charging partner. That partner retains E, and the discharging device releases its own E. `hard_edge_loss(discharged, charged, bus)` includes all three terms. Both edges in this example settle before the next gate command.

`hard_switching_cycle(low, high, bus, frequency=f, duty=D, ron_high=Rh, ron_low=Rl)` also handles incomplete settling. It solves the periodic RC midpoint waveform segment by segment and returns both endpoint voltages, per-edge channel heat in J and average power in W. Its assumptions are a capacitive load, source-tied electrical gates and complementary switches with zero dead time.

| Level | Parameters and terminals |
|---|---|
| 0 | `gate` controls an ideal bilateral switch. |
| 1 | `Channel(ron, roff, tempco, reference_c)` gives Ron(T) = Ron_ref [1 + tempco (T − T_ref)]. `DiodeLaw` adds a body diode from source to drain. |
| 2 | `MosfetCaps(ds, gd, gs)` accepts three positive charge tables on Vds, **Vdg**, Vgs. With a separate `gate_pin`, their element suffixes are `.ds`, `.gd`, `.gs`. A gate tied to its source gives the electrically equivalent single `.oss` table. |
| 3 | `gate_pin` connects the electrical driver through `.rg` to the internal gate. `MillerGate(resistance, threshold, plateau, band, weak_resistance)` sets the gate network. Optional `source_inductance` is in H. Merge the returned `ctl.initial` into the gate schedule, then call `ctl.attach(sim)`. |

`MosfetCaps.from_terminal_cv` decomposes Coss, Crss and Ciss measured versus Vds at Vgs = 0. It samples Cgs = Ciss − Crss at the explicitly selected drain bias. A measured gate-bias law can be passed as `gs` directly. These three two-terminal tables assign a single-valued energy to each branch.

`align_terminal_cv(coss_trace, crss_trace, ciss_trace)` accepts three independent (voltage, capacitance) pairs. It retains every physical-voltage interpolation knot up to the smallest final measured bias. Its four returned arrays go into either terminal model. A `c_zero` tuple supplies explicit zero-bias ordinates for traces starting above zero.

For varying Cgs across the drain sweep, `TerminalChargeSurface.from_terminal_cv(vds, coss, crss, ciss, segments)` fits all three traces along Vgs = 0. Two identical charge branches see Vds ± k Vgs through a signed ideal transformer. At zero gate bias the pair contributes 2 Cpair to Coss, 2k² Cpair to Ciss and zero cross term. The direct drain and Miller branches supply the remaining capacitance. The ratio k selects a passive extension away from the measured line. Both models provide terminal `charges(vds, vgs)`, `energy(vds, vgs)` and an AC `biases(name, vds, vgs)` mapping. In a parameter record, an explicit `gate_bias_vds` selects the three-branch model. Omitting it selects the coupled surface, with optional `surface_ratio`.

`capacitance_matrix(vds, vgs)` returns the reciprocal incremental matrix in F in drain,gate order with common source. It accepts broadcast arrays of bias points. For an electrically source-tied level-2 device, `biases(name, vds)` addresses the collapsed output element.

The level-3 weak channel turns on near threshold. The strong channel adds enough conductance to give the specified fully enhanced Ron. Its two voltage crossings bound the gate around the measured plateau while gate-drain displacement current slews the drain. The band determines the internal switching ripple and event count. Use `r.energy(name) + r.energy(name+".weak")` for channel loss and `r.energy(name+".rg")` for gate-resistor loss. The plateau and weak resistance describe the load point at which they were characterized. The model supports both edge polarities.

The classic gate-charge time assumes the drain current can sustain that slew. In the 36 V test, a 2 A load and 20 Ω gate resistance give 253, 483 and 941 recorded events at 0.36, 0.18 and 0.09 V bands. At 1.5 A and 10 Ω the weak-channel current plus required displacement current exceeds the available load current near the upper rail. Vgs drops to 3.379 V at the 90% crossing, and the measured rise takes 24.428 ns against 21.600 ns at a fixed 4 V plateau. The two-node gate/drain equations reproduce the released portion of that edge.

## A saturating inductor in a boost converter

The input is 6 V and the output bus is held at 12 V. The winding starts at 0.5 A. At 1 A its incremental inductance drops from 80 µH to 8 µH. During the 12 µs on-time the linkage rises from 40 to 112 µWb·turn, giving a peak of 5 A. The off-time returns the current to 0.5 A.

```python
import math
import pwlsim as P
from pwlx.devices import DiodeLaw, FluxCurve, add_diode, add_saturating_inductor

c = P.Circuit()
c.V("in", "input", 0, 6)
c.V("out", "output", 0, 12)
c.SW("sw", "mid", 0, 0, math.inf, "g")
add_diode(c, "rect", "mid", "output", DiodeLaw(0, 0, 1e6))
core = FluxCurve([0, 1, 6], [0, 80e-6, 120e-6])
w = add_saturating_inductor(c, "L", "input", "mid", core, i0=0.5)
sim = P.Simulator(c, 24e-6, {"g": [(0, 12e-6)], **w.controls.initial}, precision='required')
w.controls.attach(sim)
r = sim.transient(24e-6)
print(r.peak(w.current)["max"], r.value(w.current, "end"))
```

`FluxCurve` reflects positive-only current data about the origin. Supplying signed current and linkage retains different knees and slopes on each side. `fit_bh(H, B, turns=N, area=A, length=l, gap=g, segments=k)` uses l H + g B/μ₀ = N i and λ = N A B. `curve.energy(i)` gives ∫i dλ. A base inductor and a series of bypassable inductors realize the differential slopes. Each bypass retains its boundary current. A curve with an off-centre permeability maximum can require prebiased cells. Their constant zero-port-current energy is `w.bias_energy`. The terminal voltage expression is `w.voltage` and the current expression is `w.current`.

For incremental AC impedance, initialize the winding at its DC current and pass `states=w.controls.initial` to `P.ac_analysis`. At an exact knee, `direction_at_knee` selects the increment direction. Coalescing secants that differ by at most 16 machine epsilons keeps rounded samples of a straight line in one winding state.

`CoerciveLoop.from_cycle_loss(joules, λ_min, λ_max)` sets a constant coercive current half-width. `add_hysteresis` places its full-wave bridge across the winding. The returned current-sink name reports positive core loss via `r.energy(name)`. The terminal work per full cycle is 2 I_c (λ_max − λ_min). At zero voltage the branch holds the current needed within ±I_c. Its law gives rate-independent rectilinear offsets and accommodates remanent initial flux.

For minor-loop memory, `StopLoop((StopCell(elastic_linkage, current_limit), ...))` superposes positive magnetic stop elements. On a monotone linkage increment each cell current changes by Δλ/L until it reaches ±I_c, with L = elastic_linkage/I_c. A closed cycle of amplitude a dissipates 4 I_c max(a − L I_c, 0) joules per cell. `fit_loop_loss` fits measured energy per cycle at specified elastic ranges and reports RMS and maximum fractional errors. `loop.state_after(linkage_history)` recovers the internal currents from reversal coordinates.

`add_stop_loop` returns controls and a `joules(result)` loss measurement. With `add_transformer(..., hysteresis=loop, hysteresis_currents=state)`, merge `xf.controls.initial` into the schedule, call `xf.controls.attach(sim)` and use `xf.loss.joules(r)`. For a remanent open winding, the reversible and memory currents sum to zero before energization.

`fit_major_loop(B, H_up, H_down, turns=N, area=A, length=l, gap=g, segments=k)` takes measured ascending and descending branches on a common induction axis. The branch centreline sets the reversible winding. The integral A l ∮H dB sets the coercive current, so its dissipated work matches the supplied PWL loop area. The fit reports RMS and peak terminal-current shape errors in A. Use `fit.relative_linkage(B_initial)` when the measured centreline has a magnetic offset. The synthetic magnetic record gives 28.58992 µJ/cycle, 37.674 mA coercive half-width and 19.945 mA RMS shape error with four reversible segments.

`add_transformer` combines signed turns, individual series leakages, a linear or PWL magnetizing winding, optional hysteresis and initial primary linkage. Its magnetizing winding exposes the same controls as the inductor. `add_coupled` accepts a symmetric positive-definite inductance matrix directly. `add_cantilever` realizes the equivalent extended cantilever with one magnetizing branch and positive pairwise leakage links when the referred inverse matrix admits them.

`fit_winding_matrix(open_H, short_tests)` reconstructs the matrix from low-frequency open and pairwise short-circuit inductances with other windings open. A test record is `(driven_index, shorted_index, measured_H, mutual_sign)`, with zero-based winding indices. Signed voltage ratios supply the polarity. Reciprocal observations fit the same squared coupling by minimizing their fractional short-inductance residuals. The result gives the matrix, RMS and maximum relative errors.

## Rectifiers and recovery

`add_diode(c, name, anode, cathode, DiodeLaw(vf, ron, roff, tau), junction=curve)` stamps the registered `diode` device and places the junction capacitance cathode-to-anode. `DiodeLaw()` gives an ideal diode. A drop and slope with a junction curve and no lifetime model a capacitive-only Schottky or SiC rectifier. The initial carrier charge in C and reverse junction voltage in V are independent arguments.

An optional `DiodeLaw(..., forward=ForwardRecovery.from_step(IF, excess_V, time_s, fraction))` fits the dynamic excess forward drop above the static I–V line. The measured current step sets Rf = excess_V/IF, and the residual fraction sets τf = −time_s/ln(fraction). An Rf∥Lf cell with Lf = Rf τf lies in series with the conducting branch. Its incremental transfer impedance is Rf sτf/(1+sτf), giving an exponential excess drop for a current step and a finite overshoot for an inductive current rise. The junction capacitor spans the external pins. Element `.fr` dissipates the excess heat and `.fr_l` stores the relaxation energy. This empirical port fit can be calibrated independently of carrier lifetime.

For a forward dwell long enough to reach q = τ I_F and a reverse ramp with magnitude S = |di/dt|, put a = I_F/(Sτ). The snap time after current zero is t_rr = τ [1 + W₀(−exp(−1−a))]. Integrating the triangular reverse current gives I_rrm = S t_rr and Q_rr = S t_rr²/2. `snap_recovery(tau, forward_current, di_dt)` returns all three. `fit_recovery(forward_current, di_dt, qrr=..., trr=..., irrm=...)` accepts any nonempty subset. It minimizes the sum of squared logarithmic residuals. Its predicted values and signed fractional errors quantify how well a single lifetime applies to the measurement. Reported t_rr must refer to current zero through snap.

Both functions accept `forward_dwell` in s for initially depleted carriers. The charge at ramp start becomes τ I_F [1 − exp(−dwell/τ)]. Even infinite lifetime can then remove only the forward charge delivered during dwell and ramp. For a reverse-current step, `step_recovery(tau, stored_charge, reverse_current)` gives t_snap = τ ln[1 + q₀/(τ I_R)] and Q_rr = I_R t_snap.

`fit_recovery(...).time_condition` estimates the fractional lifetime change per fractional change of the inferred snap duration. Near the finite-dwell charge-delivery limit a precise predicted t_rr can coexist with a poorly identified lifetime.

`diode_energy(result, name, law, junction=curve)` partitions signed terminal work into model heat and changes in stored energy. On the conducting lifetime branch, Vf i = Vf dq/dt + Vf q/τ. The model-consistent carrier energy is therefore Vf q and the recombination power is Vf q/τ. The returned terms also account for slope resistance, off leakage, optional excess-drop R∥L and the supplied junction curve. In the reverse-pulse benchmark the diode delivers 28.0 nJ at its pins while carrier energy falls by 79.123 nJ and 51.123 nJ is dissipated.

`add_stack(c, name, anode, cathode, sections)` accepts an ordered sequence of `StackSection(law, junction, sharing_r, sharing_c)`. `dc_sharing(sections, voltage)` includes diode leakage in parallel with each grading resistor. `capacitive_sharing` gives the equal-charge voltages of initially uncharged sections for a transition short compared with their leakage time constants.

`reverse_charge_sharing` also accepts `initial_voltages` and `recovered_charges`. It returns individual voltages and the common reverse charge at the requested stack voltage. Each junction begins charging after its own recovery budget has passed. This includes the interval when some sections still conduct.

## Passive parts

`add_capacitor` takes a C in F or a `ChargeCurve`, series `esl` in H and `esr` in Ω or an `ESRLadder`. `ceramic_curve(v, c, segments)` mirrors a positive bias sweep to give Q(−V) = −Q(V). `add_inductor` places DCR in series and winding capacitance across the two external terminals. `add_winding_capacitances` takes explicit pairs of terminals for inter-winding coupling.

`fit_esr(f, measured_ohm, rc_hz=[...], rl_hz=[...])` fits a series resistor plus positive R∥C and R∥L cells at specified pole frequencies. It minimizes squared fractional resistance error. Its `ladder`, `rms_relative` and `max_relative` expose the model and both errors. R∥C represents a falling ESR contribution, R∥L a rising contribution. The inferred reactance depends on the selected pole families. A synthetic measurement with 1.3% sinusoidal variation about its two-pole curve gives 0.905% RMS and 1.478% maximum fitted error.

With `refine=True`, the supplied frequencies initialize a local fit in log Hz. It solves for nonnegative resistances at every pole evaluation and reports `refinement_converged`. The supplied ceramic record gives 1.602% RMS and 2.460% maximum ESR error with fixed poles. Refining their locations gives 2.045 kHz and 788.0 kHz, with 1.526% RMS and 2.351% maximum error. A constant ESR trace uses one series resistor.

`add_pcb_loop` uses the closed-loop partial-inductance combination L_forward + L_return − 2M and the specified total trace resistance. Both partial inductance reference arrows point along the traces. `add_resistor_network` accepts named resistor branches, including zero-ohm links and opens.

## Parameter sets, temperature and tolerances

The [examples](examples) directory contains invented electrical and material data for an NMOS, a stored-charge rectifier, a Schottky rectifier, a magnetic core and a ceramic capacitor. Each file is ordinary JSON with a device `class`, a boolean `synthetic` and a `parameters` object. Each field carries its numeric `value`, `unit` and `source`. A curve has an explicitly named axis and one or more equally long value arrays.

Optional `bounds: [lower, upper]` are absolute values in the same unit and shape. A `temperature` object carries increasing `degC` coordinates and positive `factor` values, either one per temperature or an entire factor row per temperature for a curve. Linear interpolation scales both values and bounds within the supplied range. Omitting temperature uses the recorded nominal value.

```python
from pathlib import Path
import json
import pwlx.devices as D

path = Path(D.__file__).parent / "examples" / "nmos.json"
record = json.loads(path.read_text(encoding="utf-8"))
p = D.read_parameters(record, temperature_c=62.5)
x = p.vector()
j = x.names.index("ron")
hot = D.read_parameters(record, temperature_c=62.5, sample={"ron": x.upper[j]})
kwargs = D.mosfet_parameters(hot, level=2, segments=4)
```

`x.names`, `x.values`, `x.lower`, `x.upper`, `x.units`, `x.sources` are aligned. Scalar field names and indexed names such as `crss[2]` have deterministic order. Numeric columns and overrides use canonical SI. Bounds convey tolerances. A statistical caller chooses correlations and distributions. `mosfet_parameters`, `rectifier_parameters`, `magnetic_curve` and `capacitor_parameters` check physical units before constructing the model.

| Record class | Inputs consumed by the adapters |
|---|---|
| `nmos` | `ron`, optional `roff`, body `body_vf/body_ron/body_tau`, terminal `coss/crss/ciss` and `vds`. Individual axes `vds_coss/vds_crss/vds_ciss` override the common axis. Respective `coss_zero/crss_zero/ciss_zero` supply zero-bias samples. The electrical gate uses `rg/threshold/plateau/band/weak_resistance` and optional `source_inductance`. |
| `rectifier` | `vf/ron`, optional `roff`, `reverse_voltage/cj`, and either a measured recovery record (`forward_current/di_dt`, optional `forward_dwell`, and one or more of `qrr/trr/irrm`) or `tau`. Forward overshoot uses `fr_current/fr_excess_v/fr_time/fr_fraction`. |
| `magnetic` | Reversible `h/b` samples, `turns`, cross-sectional `area`, material `length` and total series `gap`. `magnetic_loop` reads `loop_b/loop_h_up/loop_h_down` on the same geometry. |
| `ceramic` | `voltage/capacitance`, `frequency/esr`, optional `rc_hz/rl_hz` arrays of pole locations, and series `esl`. |

Unit strings preserve SI case. Examples include `mohm` or `mΩ`, `uF` or `µF`, `mm2` or `mm²`, and `A/us` or `A/μs`. A common uniform ±10% multiplier on the synthetic Coss trace produces a full-scale charge standard deviation of 0.1 Qnom/√3. Independent or partially correlated samples can use the same named inputs.

## Verification

Run `python -B -m tests.devices.run_all` or any `test_*.py` directly. The runner reports one normalized deviation and bound per physical check.

Use `run_all.py --engine-lib PATH` to exercise the same device files against another directory containing the `pwlsim` module or package.
