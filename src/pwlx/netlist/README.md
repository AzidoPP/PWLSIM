# Circuit netlists for pwlsim

`pwlx.netlist` reads a documented SPICE-style subset, flattens hierarchy, runs time-domain or phasor analyses, and writes decks for cross-checking. It is part of the installed `pwlsim` package (`import pwlx.netlist`; installation: the README at the source tree root); NumPy and SciPy are its only dependencies.

| Call | Returns |
|---|---|
| `parse(text, filename="<string>")` | Immutable syntax tree with physical source positions |
| `load(path)` | The same tree with relative includes and selected library sections expanded |
| `elaborate(document, parameters=None)` | Checked, flat `Deck` for one absolute parameter point |
| `to_circuit(deck)` | Public `pwlsim.Circuit` with every card except sensed switches (they need triggers) |
| `simulator(deck)` | One core `Simulator` for the whole deck: source laws, controlled sources, LAPLACE / INTEG blocks, scheduled and sensed switches |
| `simulate(deck, nsamp=None)` | Native `Result` or native `ACResult` |
| `measurements(deck, result)` | Named numeric measurements for one time-domain result |
| `sweep_points(document, parameters=None)` | Iterator of parameter dictionaries in nested deck order |
| `run(document, parameters=None, nsamp=None)` | Ordered list of `OperatingPoint(parameters, result, measures)` or `pwlsim.SweepFailure` |
| `write`, `write_ngspice`, `write_simplis` | A string containing a canonical, ngspice or SIMPLIS deck |

`parse`, `load` and expression evaluation use the Python standard library. Use `load` for input containing `.include` or `.lib "path" section`. A failure such as `divider.cir:8:14: undefined parameter 'ratio'` points to the physical file and expression. Unquoted names fold to lowercase. Current through a branch is positive from its first terminal to its second. The grammar gives units and all card forms. [Language reference](GRAMMAR.md)

## A synchronous buck with a stepped duty

The switch-cell subcircuit takes two gate pins. Each switch has 125 mΩ on resistance and an open off state. The filter supplies a 4 Ω load. The file defines one period of complementary drive and three steady-state operating points. [Runnable buck deck](../../../tests/netlist/corpus/stepped_buck.cir)

```spice
.param duty=.375 T=20u
.subckt cell bus sw ret hi lo
.model contact SW(ron=.125 roff=inf)
Supper bus sw hi contact
Slower sw ret lo contact
.ends cell
Vin in 0 12
Xleg in sw 0 high low cell
L1 sw out 100u
C1 out 0 10u
Rload out 0 4
.period T
.pwl_gates high (0 {duty*T})
.pwl_gates low ({duty*T} T)
.steady
.step param duty list .25 .375 .5
.measure vout AVG V(out)
.measure eta EFFICIENCY rload vin
```

```python
from pathlib import Path
import pwlsim as P
import pwlx.netlist as N

corpus = Path("tests/netlist/corpus")             # the corpus of the source tree
for point in N.run(N.load(corpus / "stepped_buck.cir"), precision='required'):
    if isinstance(point, P.SweepFailure):
        raise RuntimeError(point.message)
    print(point.parameters["duty"], point.measures["vout"], point.measures["eta"])
```

| Duty | Mean output (V) | Efficiency |
|---:|---:|---:|
| 0.250 | 2.909090909 | 0.968748701 |
| 0.375 | 4.363636364 | 0.969037659 |
| 0.500 | 5.818181818 | 0.969274768 |

Over a period, the mean inductor voltage and mean capacitor current are zero. The expected output is `12 × duty × 4 / (4 + 0.125)` volts. Efficiency uses the exact absorbed load energy divided by the energy delivered by the source. Each step re-evaluates the hierarchy. `run` uses the engine's in-process sweep worker, and a failed solve carries its parameter point and diagnostic.

## A resonant half bridge with coupled inductors

The series capacitor blocks DC. The first terminal of each winding is dotted. Here the two inductances and `k=0.5` give a mutual inductance of 25 µH. [Runnable resonant deck](../../../tests/netlist/corpus/resonant_halfbridge.cir)

```spice
.param T=20u
Vin bus 0 12
.model s SW(ron=.125 roff=1meg)
Sh bus sw hi s
Sl sw 0 lo s
Cseries sw a 4u
Lprimary a 0 100u
Lsecondary b 0 25u
Kpair Lprimary Lsecondary .5
Rload b 0 4
.period T
.pwl_gates hi (0 {T/2})
.pwl_gates lo ({T/2} T)
.steady
```

```python
deck = N.elaborate(N.load(corpus / "resonant_halfbridge.cir"))
res = N.simulate(deck, precision='required')
print(res.rms("rload.i"), res.avg("cseries.v"), res.power("rload"))
simplis_text = N.write_simplis(deck)
```

The load carries 0.197513642 A RMS and absorbs 0.156046554 W. The capacitor has 6 V mean voltage. SIMPLIS receives a mutual inductance in henries and a POP trigger for the switching period.

## Round-trip a Python circuit and emit an ngspice transient

A 5 V DC source charges a 1 µF capacitor through 1 kΩ. The capacitor starts at 1 V. After two time constants, the voltage is `5 − 4 exp(−2)`, or 4.458658867 V.

```python
import pwlsim as P
import pwlx.netlist as N

c = P.Circuit("RC load")
c.V("Vstep", "in", 0, 5)
c.R("R1", "in", "out", 1000)
c.C("C1", "out", 0, 1e-6, v0=1)
canonical = N.write(c, tran_stop=.002)
deck = N.elaborate(N.parse(canonical))
restored = N.to_circuit(deck)
print(N.simulate(deck, precision='required').value("v(out)", "end"))
print(N.write_ngspice(deck))
```

The emitted deck carries the element IC and requests a transient from that state.

```spice
* RC load
Vstep in 0 DC 5.0
R1 in out 1000.0
C1 out 0 1e-06 IC=1.0
.tran 1e-05 0.002 UIC
.end
```

## Circuit and analysis mapping

| Input | Engine representation and verification convention |
|---|---|
| R, C, L and element IC | `Circuit.R/C/L` with resistance, capacitance, inductance and oriented initial voltage/current |
| K, matrix K | `Circuit.K` with one full matrix per connected winding group |
| CQ, XF | `Circuit.CQ` with charge breakpoints, `Circuit.XF` with signed turns |
| V/I DC and AC amplitude | `Circuit.V/I`, complex peak phasor for `ac_analysis` |
| V/I PULSE, PWL (R=, TD=), SIN, EXP, AM | Core source laws `pwlsim.Pulse`, `PWL`, `Sine` (before='phase'), `Exp`, `AM`: exact generator states inside the engine, one run for the whole analysis |
| V/I SFFM | `pwlsim.FM`: tabulated with cubic Hermite pieces at a stated relative error of 1e-10; the achieved error is in `result.info["tabulation"]` |
| S with gate | `Circuit.SW` and a periodic engine schedule |
| S with control terminals, W with current sense | `Circuit.SW` with two directed threshold triggers. The initial control is reconciled with the hysteresis state. |
| D | `Circuit.D` with forward offset, both slopes, optional recovery time and initial charge |
| E, H (gain, POLY, VALUE) | Core `Circuit.E` / `Circuit.H`: voltage branch equal to a linear expression of node voltages and sensed currents |
| G, F (gain, POLY, VALUE) | Core `Circuit.G` / `Circuit.F`: current branch equal to such an expression |
| E/F/G/H LAPLACE, INTEG | Core block `Circuit.TF` (frequency-scaled controllable canonical form) or `Circuit.Integrator` read by a core E / G |
| X | Positional pin binding followed by depth-first expansion in original device order |
| .tran, .steady [HOLD] | `Simulator.transient` or `Simulator.steady_state` with the core's rules: the orbit spans the common period of the schedule and the sources, incommensurate periods raise `QuasiPeriodicError`, aperiodic sources are refused unless HOLD (held at their t = 0 value, SIMPLIS POP semantics) |
| .ac | `pwlsim.ac_analysis` of the deck's core circuit (controlled sources and LAPLACE / INTEG blocks included) in the deck's fixed switch configuration with the diodes off; a mode block (SLEW, INTEG with LO / HI) is refused: a deck names no operating point for its mode |
| .step, .measure | Single-process SweepPool, exact Gramian integrals and within-interval root location |

`nsamp` is uniform output samples per reference period. Exact AVG, RMS and EFFICIENCY use every recorded interval. CROSS and PERIOD refine directed crossings on smooth pieces and return the event time at jumps. PEAK compares stationary extrema and both sides of each event. A plateau counts at its first arrival only if the signal subsequently exits on the opposite side. A tangent touch or an endpoint with only one side in the span does not count as a strict crossing. Time-domain measures on AC results raise `ElaborationError`.

Sensed switches start from the gate state consistent with their hysteresis at t = 0; afterwards the core fires their triggers, including at source steps that change a sensed value without a configuration change. A steady PULSE, undamped SIN, repeating PWL, AM or SFFM uses its established repeating waveform including its phase delay. A transient starts each source at its specified delay.

Ideal source constraints can impose a physical capacitor-voltage or inductor-current jump at the start (`result.info["start_jump_energy"]`) or at a source step (`result.info["source_jumps"]`), with the engine's projection energies in joules.

## Export conventions

Canonical export writes evaluated values, flat identifiers and element order. Quotes retain arbitrary Python names, including case. A full-matrix K preserves the binary64 mutual entries directly. A `Circuit` has no clock or analysis, so supply `period=`, `gates=` and/or `tran_stop=` as needed. For a `Deck`, `tran_stop=` explicitly selects a target transient. A writer returns text and launches no solver.

| Target | Representation and limits |
|---|---|
| ngspice | Standard sources, E/F/G/H, S/W, pairwise K and coupled-source ideal windings. PULSE with an instantaneous edge and repeating PWL: a PWL with `r=` whose instantaneous jumps are ramps of `clock_edge_fraction` × period centred on them. SIN with delay and phase, AM with a delay and SFFM with a delay or an index above FC/FS (ngspice's limit): the netlist formula as a B-source. VALUE / POLY: B-source. LAPLACE / INTEG: 1 F capacitor states fed by B current sources (the engine's own realisation). Scheduled contacts switch where the gate ramp crosses one half, with no breakpoint at that instant. A CQ is a native capacitor of the table's smallest incremental capacitance plus the rest of the Q(V) table in ngspice's charge form (a B current source drives an inductor whose voltage a G source returns as the port current; rate weight `CHARGE_RATE_OHM`), with the initial charge as the inductor's IC under UIC. A recovery diode integrates Q/τ and needs finite positive on resistance. Its zero-charge transition width is printed in coulombs. A static near-ideal diode uses a current-sensing constitutive row. Scheduled contacts use exact open/short or resistive branch equations. Complementary contacts share one threshold. A POP deck requires a chosen target transient duration. |
| SIMPLIS | Native devices, mutual H, PWLC, VPWLR, charge recovery, scheduled gates and the POP clock are written by `pwlx.simplis_bridge`, the other cards by `netlist/simplis.py`, into one `pwlx.simplis.cards.DeckBuilder`. SPICE EXP as two never-falling SIMPLIS EXP terms in series with DC V1 (the SIMPLIS EXP itself decays from its value at the fall delay, a different law), AM as three native sines, repeating PWL as a SAW-driven VPWLR (at most one instantaneous jump per period), VALUE / POLY as E / H chains or parallel G / F, LAPLACE / INTEG as 1 F capacitor states fed by G / F sources (the engine's own realisation). SFFM: not representable (no FM source). `.steady HOLD` is written as it is: POP holds aperiodic sources itself. Its resistance floors and ceilings (r_on = 0 as `write_simplis(r_min=...)`, default 1e-6 ohm, r_off = inf as 1e12 ohm) and recovery-model notes appear in deck comments. E/F/G/H and sensed switches use native controlled laws. Source shaping uses PUL, PWL, SIN/COS or a sawtooth and VPWLR characteristic. A sensed S/W without hysteresis gets HYSTWD = 1e-9 x max(1, |threshold|) (SIMPLIS needs HYSTWD > 0), r_on = 0 / r_off = inf the floor / ceiling. The recovery representation requires nonnegative forward offset. A nonzero value below 1e-99 (the tool reads exponents of two digits) raises a diagnostic. |
| Both | An AC deck freezes the selected device states. A continuous gate schedule requires an explicit fixed configuration for AC. LIN and DEC export directly. A LIST with a compact common spacing exports a native linear sweep containing the requested frequencies. For an arbitrary list, iterate `write_frequency_decks(deck, write_simplis)` or `write_frequency_decks(deck, write_ngspice)` to obtain ordered (frequency, text) pairs. This preserves duplicates without interpolating phasors. Both writers export one evaluated parameter point. |
| SIMPLIS import | `read_simplis(text, filename=..., strict=False)` reconstructs a `Deck` from standalone SIMPLIS text. It accepts node maps, R/L/C with IC, DC/PUL/PWL/SIN sources, E/F/G/H, D, S/W, pairwise K, `.PARAM`, `.TRAN`, `.AC`, `.POP` and native SW/VCSW/ICSW/D models. POP period is inferred from a PUL clock. Vendor behavioural and magnetic cards such as COMP, PWLC and VPWLR are reported when `strict=True` and skipped otherwise. |

The device-file contract describes reusable model cards and subcircuits with no Python imports. [Device libraries](MODELS.md)

Both target writers retain the polarity of the sensed branch in F, H and W cards. The PLECS model text (`tests/xval/plecs_model.py`) maps the same cards to native blocks or C-Script sources (State Space, Integrator, Sum, Gain, PulseGenerator) and gives `.steady HOLD` decks the held value.

## Verification

From the source tree root, run `python -B -m tests.netlist.run_all` with one BLAS thread. Each `test_*.py` also runs as `python -B -m tests.netlist.<name>`. The circuit corpus pairs checked-in text with independent API wiring and closed forms. Random serialization tests compare binary matrix entries and complete selected transient and steady waveforms. External formats are verified as text and by reconstructing their constitutive laws.

The derivations cover the converter period maps, forced source states, threshold isolation and the error scale of each kind of check. [Verification theory](THEORY.md)

The batch cross-validation runner compares native transient, POP and AC output from installed external solvers. Its report includes measured error bars and individual discrepancies. [External validation](../../../tests/xval/README.md) · [Measurements](../../../tests/elements/RESULTS.md)
