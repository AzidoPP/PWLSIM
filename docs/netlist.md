# Netlists: pwlx.netlist, pwlx.toolpaths, pwlx.simplis_bridge

Example: `examples/guide_netlist.py`. Conventions: [start.md](start.md#conventions).

## Netlists

Reads a SPICE-style deck, flattens it, runs one analysis, writes decks for ngspice and SIMPLIS. The dialect is its own, not a copy of any
tool's. Calls: see Interface.

```python
doc = N.parse(text); deck = N.elaborate(doc, {"c": 2e-6})    # syntax tree; one checked flat Deck (overrides .param)
res = N.simulate(deck, precision='required'); m = N.measurements(deck, res)        # pwlsim.Result (.tran/.steady) or ACResult (.ac)
points = N.run(N.parse(stepped_deck), precision='required')                        # one OperatingPoint per .step value
```

### Dialect

UTF-8 (BOM allowed); one card per logical line; blank and `*` lines are comments, `;` and `$` outside double quotes start a comment, a
leading `+` continues. Names (letters, digits, `_ . :`) fold to lowercase; double-quoted names keep case and accept JSON escapes. Ground `0`
or `gnd`. `.title "text"` (the first card is not a title), `.end`. Numbers: signed decimals, optional exponent, one suffix `f p n u m k meg
g t` (`1M` = `0.001`, `1meg` = `1e6`); a unit tail (`10kOhm`) is an error. A numeric field can be a parameter name or `{expression}` (`+ - *
/ ^ **`, unary signs, parentheses, `pi`, `inf`, `abs sqrt exp ln log log10 sin cos tan asin acos atan atan2 floor ceil min max pow`,
radians). Nesting of expressions, parameter chains, subcircuits, includes: depth 64. Current flows from `p` through the element to `n`.

| Card | Form | Deviations and rules |
|---|---|---|
| `R C L` | `Rn p n v`, `Cn p n v [IC=v]`, `Ln p n v [IC=i]` | |
| `K` | `Kn L1 L2 k` | first terminal of each inductor is the dot; pairs sharing a winding form one group (positive-definite matrix) |
| `V I` | `Vn p n [DC] v [AC mag [phase]]` | `AC` peak phasor, degrees; AC-only source has zero dc |
| waveforms | `PULSE(low high delay rise fall width period)`, `SIN(offset amp freq [delay [damping [phase]]])`, `PWL(t v ...) [R=repeat] [TD=delay]`, `EXP(v1 v2 riseDelay riseTau fallDelay fallTau)`, `SFFM(offset amp carrierFreq modIndex signalFreq [delay [signalPhase [carrierPhase]]])`, `AM(offset carrierAmp modAmp modFreq carrierFreq [delay [modPhase [carrierPhase]]])` | separators space or comma; `PULSE` width excludes rise and fall; `SIN` damping 1/s, phase degrees; `PWL` times strictly increase, values held outside, `R=` a time point before the last (table from there repeats) |
| `S W` | `Sn p n gate model`, `Sn p n cp cn model`, `Wn p n senseV model` | gate form takes its state from a schedule or bit |
| `D` | `Dn a k model [IC=charge]` | |
| `E F G H` | `En p n cp cn gain`, `Gn p n cp cn gm`, `Fn p n senseV gain`, `Hn p n senseV rm`; forms `POLY(k) c1p c1n ... p0 p1 ... pk`, `VALUE={expr}`, `LAPLACE cp cn (num) (den)`, `INTEG cp cn gain [IC=] [LO=] [HI=]`, `SLEW cp cn rise fall [IC=]` | `G`, `H` accept every `E`, `F` form (sensed forms: a source name instead of `cp cn`); sensed current must belong to a voltage source, `E` or `H`; `POLY` constant and first-order terms only; `VALUE`: sums, products with and division by a constant of `V(node[,node])`, `I(source)`, parameters; `LAPLACE` proper, descending powers of `s`, from rest; `INTEG` with limits = clamped integrator, `SLEW` = rate limiter (mode blocks) |
| `X` | `Xn pins... subckt [PARAMS:] [k=v ...]` | subcircuits at file level, before or after use; an undefined name that is a registered device (`Xq c b e npn bf=50 vbe=.7 vbc=.5`) expands to its network; internal nodes prefixed `name:` |
| `.model` | `name SW (ron roff [vt vh init])`, `CSW (ron roff [it ih init])`, `D (vf ron roff [tau])` | parentheses optional; unlisted parameters are errors; sensed switches compare with `vt` / `it` plus or minus half `vh` / `ih` (default 0); `init` initial gate bit |
| structure | `.subckt name pins [PARAMS: p=d] ... .ends`, `.param k=expr ...`, `.include "path"`, `.lib "path" section`, `.lib section ... .endl`, `.ic V(node)=v [I(L)=i] [VC(C)=v] [Q(D)=q]` | paths relative to the including file; element `IC=` and `.ic` for one state conflict; `.ic V(node)` gives the node-voltage difference to each incident capacitor |
| gating | `.period s`; `.pwl_gates gate 0\|1`; `.pwl_gates gate (on off) [(on off) ...]` | high at interval start, low at end, repeat modulo the period, may wrap; each gate must be used by a switch (else `ElaborationError`) |
| analysis (one per deck) | `.tran stop`, `.steady [HOLD]`, `.ac LIST f...`, `.ac LIN n a b`, `.ac DEC ppd a b` | `.tran` without a clock takes its stop time as reference period; `.steady` needs `.period`; `.ac` is the fixed-configuration phasor response (diodes off; mode blocks refused: no operating point) |
| `.step` | `.step PARAM name LIST v...`, `LIN n a b`, `LOG n a b` | endpoints included, `LOG` geometric; first `.step` is the outermost loop; each point re-evaluates hierarchy and analysis |
| `.measure` | `name AVG\|RMS\|PEAK V(node)`, `name CROSS\|PERIOD V(node) level RISE\|FALL [n]`, `name EFFICIENCY outEl supplyEl` | signals `V(node)`, `V(p,n)`, `I(el)`, `VC(el)`; `PEAK` largest signed value; `PERIOD` between successive directed crossings; whole recorded span; `AVG`, `RMS`, `EFFICIENCY` exact, `CROSS`, `PERIOD`, `PEAK` located on the exact solution |
| canonical | `.element kind "exact name" ...`; native `CQ p n (v q ...) [IC=v]`, `XF (p n turns) ...`, `K (Lname ...) (entries ...)` | what `write()` emits so a `Circuit` round-trips with names, order, mutual values, initial conditions |

**A cards (discrete layer).** The card writes the bit named by the card; fields: nodes, bits, element, values, then `KEY=value`; `EDGE` `1`
rise, `2` fall, `3` both.

| Card | Fields |
|---|---|
| `A n CLOCK` | `period [offset [duty]]` |
| `A n COMP` / `ICOMP` | `inp inn [VT VH INIT DELAY]` (1 after `v(inp,inn)` rises through `VT+VH`, 0 after it falls through `VT-VH`) / `element [IT IH INIT DELAY]` (current of any element) |
| `A n AND OR NAND NOR XOR XNOR` / `NOT BUF` / `MUX` / `LATCH` | `bit ... [DELAY INERTIAL]` / `bit [DELAY INERTIAL]` / `select in0 in1 [DELAY INERTIAL]` / `set reset [DOMINANT INIT DELAY]` |
| `A n DFF JKFF TFF SRFF` | `clk d` / `clk j k` / `clk t` / `clk s r`, optional asynchronous `set reset` levels (reset first), `[EDGE INIT DELAY]` |
| `A n COUNTER` / `ONESHOT` / `LSRC` | `clk nbits [MODULUS DOWN EDGE INIT]` / `trigger width [EDGE RETRIGGER]` / `p n bit vol voh [ROUT]` |
| `A n ZOH` / `DTF` / `QUANT` / `ADC` | `inp inn out clk [EDGE DELAY Y0]` / `inp inn out clk (num) (den) [...]` / `inp inn out clk step [LO HI OFFSET FLOOR ...]` / `inp inn out clk nbits lo hi [CODE ...]`; sample `v(inp,inn)` at active edges, drive `out` against ground; `ADC` code `floor((v - lo) / q)`, `q = (hi - lo) / 2^nbits` |
| `A n PID` | `inp inn out clk ts kp ki kd [LO HI AW KT FORM EDGE DELAY Y0 I0]`; `AW` 0 none, 1 clamp, 2 track; `FORM` 0 backward, 1 forward, 2 Tustin |
| `A n RESET` | `clk element [VALUE STATE EDGE]`: sets state `STATE` of the `LAPLACE`, `INTEG` or `SLEW` block of an `E F G H` card at each active edge |

In `.steady` a periodic source (`PULSE`, undamped `SIN`, repeating `PWL`, `AM`, `SFFM` with rational ratio) is its repeating waveform; an
aperiodic one (`EXP`, `PWL` without `R=`, damped `SIN`) is refused unless `.steady HOLD`, which holds it at its `t = 0` value (SIMPLIS POP
semantics). Incommensurate periods raise `QuasiPeriodicError`; a zero-delay logic loop raises `LogicLoopError` (`ElaborationError` at the
card). Errors are `NetlistError` subclasses (`pos` = `file:line:column`): `NetlistSyntaxError`, `ElaborationError` (includes
`TopologyError`: voltage-source loop or current-source cut-set found by the preflight), `ExportError` (target cannot represent it).

### Writing decks

`write` (canonical), `write_ngspice`, `write_simplis` return text for one evaluated parameter point and launch nothing; a `Circuit`
round-trips through `write` and `elaborate` (`to_circuit(deck)` returns it) but has no analysis: give `tran_stop=` (and `period=`, `gates=`
for steady states). A refusal is an `ExportError` with the card position. Blocks, carriers and the discrete layer of a
`Circuit` have no card form and are refused naming the element (as `simplis_bridge.export` refuses them).

| Target | Behaviour |
|---|---|
| ngspice | `PULSE` with instantaneous edges and repeating `PWL` as `PWL` with ramps of `clock_edge_fraction` times the period; `SIN` with delay and phase, `AM`, `SFFM` with a delay or index above `fc/fm` as `B` formulas; `VALUE`, `POLY` as `B`; `LAPLACE`, `INTEG` as capacitor states fed by `B` sources; scheduled contacts switch where the gate ramp crosses one half; ideal windings as coupled sources; `CQ` as native capacitor plus charge form; **a `.steady` deck is refused without `tran_stop=`** (no POP card); a recovery diode needs finite positive `ron` |
| SIMPLIS | native devices, mutual `H`, `PWLC`, `VPWLR`, charge recovery, POP clock; `EXP` as two non-falling `EXP` terms, `AM` as three sines, repeating `PWL` as sawtooth-driven `VPWLR` (at most one instantaneous jump per period); `.steady HOLD` as is; `ron = 0` as `r_min` (`1e-6` ohm), `roff = inf` as `1e12`, noted in comments; sensed switch without hysteresis gets `HYSTWD = 1e-9 max(1, abs(threshold))`; **`SFFM` refused**; **a nonzero value below `1e-99` refused** |
| both | an AC deck freezes the selected device states; a mode block with `.ac` is refused ("has no small-signal law"); an arbitrary `.ac LIST` goes through `write_frequency_decks` |

`read_simplis(text, strict=False)` rebuilds a `Deck` from standalone SIMPLIS text (node maps, R / L / C with IC, `DC` / `PUL` / `PWL` /
`SIN` sources, `E F G H`, `D`, `S` / `W`, pairwise `K`, `.PARAM`, `.TRAN`, `.AC`, `.POP`, native `SW` / `VCSW` / `ICSW` / `D`);
`strict=True` raises on an unsupported card, else it is skipped and listed in a `UserWarning`.
Its numbers and those of `convert_sxsch` take one engineering suffix; a unit tail (`1kHz`) is an error in a deck and lists the part as unsupported in a schematic.

## Interface

`import pwlx.netlist as N`: the 32 names of `__all__`; heavy modules (solvers, writers) load on first use. Dialect: above.

| Signature | Notes | Returns | Raises |
|---|---|---|---|
| `parse(text, filename='<string>')` | | `Document(cards, file)`, immutable syntax tree | `NetlistSyntaxError` |
| `load(path)` | UTF-8, BOM allowed; `.include` and `.lib "path" section` expanded relative to the including file | `Document` | `ElaborationError` (unreadable file, include cycle, nesting over 64, library section not found exactly once), `NetlistSyntaxError` |
| `elaborate(document, parameters=None)` | `{name: value}` overrides `.param`; every name must be declared | `Deck(title, elements, period, gates, analysis, measures, parameters, pos)` | `ElaborationError`, `TopologyError` |
| `simulate(deck, *, nsamp=None, precision=None)` | `nsamp` positive integer: uniform samples per reference period (default 1000 `.steady`, 200 `.tran`); tabulated laws reported in `result.info['tabulation']`; `precision`: the `Simulator` setting (else `PWLSIM_PRECISION`, else `InputError`; an `.ac` deck builds no `Simulator`) | `pwlsim.Result` (`.tran`, `.steady`) or `pwlsim.ACResult` (`.ac`) | `ElaborationError` (no analysis, empty circuit, bad `nsamp`, mode block with `.ac`), `QuasiPeriodicError`, engine errors |
| `simulator(deck, **options)` | `options`: `Simulator` arguments (`precision=`, which must be stated here or by `PWLSIM_PRECISION`, ...) | configured `pwlsim.Simulator` (sensed switches start from the gate state consistent with their hysteresis) | `ElaborationError` |
| `to_circuit(deck)` | every card except sensed switches; timing in `deck.period`, `deck.gates` | `pwlsim.Circuit` | `ElaborationError` |
| `measurements(deck, result)` | time-domain `Result` of the deck | `{measure name: float}` | `ElaborationError` for an AC result |
| `sweep_points(document, parameters=None)` | first `.step` is the outermost loop | iterator of absolute parameter dicts | `ElaborationError` (undeclared or duplicate step parameter) |
| `run(document, *, parameters=None, nsamp=None, precision=None)` | solved in the calling process, `precision` as for `simulate` | list of `OperatingPoint(parameters, result, measures)` or `pwlsim.SweepFailure`, one per point | |
| `write(value, *, period=None, gates=None, tran_stop=None)` | `value`: `Deck` or `Circuit`; `period`, `gates` for a `Circuit` steady state; `tran_stop` [s] target transient | canonical deck text | `ExportError` |
| `write_ngspice(value, *, period=None, gates=None, tran_stop=None, clock_edge_fraction=2e-05, explicit_until=None)` | `clock_edge_fraction`: ramp width of an instantaneous edge as a fraction of the period; `explicit_until` [s]: write every repeating `PWL` as an explicit table up to that time | ngspice deck text | `ExportError` (Writing decks above) |
| `write_simplis(value, *, period=None, gates=None, tran_stop=None, r_min=1e-06)` | `r_min` [ohm] written for `ron = 0` | SIMPLIS deck text | `ExportError` |
| `write_frequency_decks(deck, writer)` | `writer`: `write_ngspice` or `write_simplis` | iterator of `(frequency [Hz], deck text)` in original order, repeats kept | `ExportError` |
| `read_simplis(text, filename='<string>', *, strict=False)`, `parse_simplis(...)` (same function) | `strict=True` raises on the first unsupported card, else skipped and listed in a `UserWarning` | `Deck` | `NetlistError` |
| `parse_expression(text, filename='<expression>')` | deck-language expression | `Expr` tree | `NetlistSyntaxError` |
| `evaluate(expr, lookup=None)` | `lookup`: mapping or resolver of parameter names; no Python code is executed | float | `ElaborationError` |
| `parse_sxsch(text, *, path='<string>')`, `read_sxsch(path)` | SIMetrix schematic text / file | `SXDocument(path, symbols, instances, wires, simulator_text, metadata)`; methods `symbol_for(instance)`, `resolved_netnames(instance)`, `connectivity()` -> `SXConnectivity(floating_pins, unknown_symbols, pin_count_mismatches, unnamed_wires)` (`.ok`), `cards()` (deck cards as text: `R`, `L`, `C`, DC / sine / pulse sources, two-segment `VPWLR` as a diode), `unsupported_instances()` (references left out), both of `pwlx.netlist.sxsch_convert.convert_sxsch` | |

Value classes (frozen dataclasses): `SXPin(name, order, x, y, attributes)`, `SXProperty(name, value, attributes)`,
`SXSymbol(name, attributes, pins, properties)` (`pin_names`, `property(name, default=None)`),
`SXInstance(type, name, attributes, properties, netnames)` (`x`, `y`, `orient`, `property(...)`),
`SXWire(x1, y1, x2, y2, net, branch, attributes, properties)`, `SXConnectivity`, `SXDocument`;
`OperatingPoint(parameters: dict, result, measures: dict)`.

`Deck` fields: `title`; `elements`: tuple of `Device(pos, kind, name, nodes, values, refs, form, params, ac)` with evaluated
floats; `period` [s] or `None`; `gates`: `{gate: schedule}`; `analysis`: `Analysis(pos, kind, values, mode)` with `kind`
`'tran'`, `'steady'`, `'ac'` or `None`; `measures`: tuple of `Measurement(pos, name, op, probe, refs, edge, values)`;
`parameters`: evaluated `.param` values; `pos`. `Position(file, line, column)` prints as `file:line:column`.

Exceptions: `NetlistError(pos, message)` (a `ValueError`; attributes `pos`, `message`) with subclasses `NetlistSyntaxError`,
`ElaborationError`, `TopologyError` (an `ElaborationError`), `ExportError`. `NetlistError` does not derive from
`PWLError`; engine errors raised while simulating a deck are `PWLError` subclasses, except that `.steady` with an
aperiodic source raises `ElaborationError` suggesting `.steady HOLD`.

## pwlx.toolpaths

Where the external tools (ngspice, SIMPLIS, PLECS) are installed. Each tool is found, in this order, from its environment
variable (`NGSPICE_EXE`, `SIMPLIS_EXE`, `PLECS_RPC`, `PLECS_SERVER_EXE`), from the JSON file named by `PWLSIM_TOOLS_CONFIG`
or else `tools.local.json` at the source tree root (template `tools.local.example.json`; keys `ngspice`, `simplis`,
`plecs_rpc`, `plecs_server`), then from `PATH` (`ngspice_con`, `ngspice`, `simplis`; PLECS has none). A path that does
not exist counts as missing; a value in angle brackets counts as unset. The functions return a `pathlib.Path`, `None`
when the tool is missing, or a URL string for `plecs_rpc`.

```python
ToolMissing(tool, searched);  root() -> 'Path | None';  config_path() -> 'Path | None';  ngspice() -> 'Path | None';  simplis() -> 'Path | None';  plecs_rpc() -> 'str | None';  plecs_server() -> 'Path | None';  simplis_examples() -> 'Path | None';
require(name: str);  skip_reason(name: str) -> 'str | None';  version(name: str, where=None) -> 'str | None'
```

- `ToolMissing`: `.tool` its name, `.searched` the places looked at; raised by `require(name)` (the path, URL for `plecs_rpc`, of a tool).
- `root`: nearest parent of this file that holds `pyproject.toml`, `src/` and `cpp/` (None for a package installed outside its source tree).
- `plecs_server`: `PLECS_server.exe`, started by `tests/elements/rerun_baseline.ps1` only when no server answers.
- `simplis_examples`: `<simplis install>/support/examples/SIMPLIS` (`simplis.exe` sits in `<install>/bin`).
- `skip_reason`: None when the tool is found, else a short reason for a named SKIP line.
- `version`: ngspice: its banner line; simplis: `simplis (SIMetrix 8.40)` from the install folder; plecs: asked of the RPC server (None when it does not answer).

## pwlx.simplis_bridge

The SIMPLIS tool layer under `pwlx.netlist.write_simplis` (both fill one `pwlx.simplis.cards.DeckBuilder`): deck export, running
the solver, reading its tables, comparison with the engine. Its `ExportError` is the bridge's own (a `SimplisError`), not `pwlx.netlist.ExportError`. `sample_clusters`, `PwlGrid`,
`pwl_eval` and `pwl_state_at`, which only evaluate an engine result, are defined in `pwlx.evaluate`. Signatures below; the docstrings are the specification.

```python
SimplisError();  ExportError();  SolverError(msg, run=None);  SolverNotFound();  solver_path(exe=None);  available(exe=None);  fnum(x)
Deck(b, **kw)
  .write(path)  .node_column(node)  .column_aliases(node)  .summary()
diode_vpwlr(vf, ron, roff, r_min=1e-06, r_max=1000000000000.0);  consistent_start(ckt, T, gates=None, x0=None, sim=None, want_result=False, precision=None);  schedule_intervals(gates, T, gate_names)
Modulator()
  .gates()  .schedule(value=None)  .edges(u, n_per)  .ctrl  .value  .gain  .fixed_period
PWM(T, duty, hi='g1', lo='g2', dead=0.0, phase=0.0, ctrl='duty', hyst=1e-09, hyst_comp=True)
  .gates()  .emit(b, ac=False, step=None, sine=None)
PhaseShift(T, phi, names=('g1', 'g2', 'g3', 'g4'), dead=0.0, ctrl='phi', hyst=1e-09, hyst_comp=True)
  .gates()  .emit(b, ac=False, step=None, sine=None)
VCO(f, names=('g1', 'g2', 'g3', 'g4'), dead=0.0, f_scale=None, bridge='full', ctrl='f', v_pp=1.0, c_osc=1e-09)
  .gates()  .emit(b, ac=False, step=None, sine=None)
export(ckt, T=None, gates=None, analysis='pop', *, sim=None, modulator=None, x0=None, title=None, pop=None, tran=None, ac=None, ac_input=None, step=None, sine=None, npt=None, options=None, r_min=1e-06, r_max=1000000000000.0, tau_model='charge', xf_sense=True, t_trig=0.0, hyst_v=None, line=None, probes=None, probe_ic=None, prints='all', cap_networks=None, project=True, precision=None);
read_table(path);  read_init(path);  read_err(path);  read_dbg(path);  read_log(path)
Waves(deck, tab, t_offset=0.0)
  .window(t0=None, t1=None)  .avg(expr, t0=None, t1=None)  .rms(expr, t0=None, t1=None)  .power(element, t0=None, t1=None)  .peak(expr, t0=None, t1=None)  .at(expr, times)  .probe(name)  .probe_avg(name, t0=None, t1=None, snap=1e-12)
ACData(deck, tab)
  .transfer(expr, inp=None)  .probe_transfer(name, inp=None)
SimplisRun(**kw)
  .summary()  .state(name)
run(deck, out_dir=None, timeout=600.0, exe=None, name='deck', raise_on_error=True, keep_tables=None);  sample_clusters(t, T, rel=1e-15);  PwlGrid(res, t, T=None, tol_abs=1e-12, tol_rel=5e-08);  pwl_eval(res, expr, t);  pwl_state_at(res, t);
cross_check(ckt, T, gates, res=None, sim=None, out_dir=None, start='pwl', npt=20001, elements=None, waves=None, timeout=600.0, export_kw=None, steady_kw=None, run_kw=None, grid=True, modulator=None, output=None, precision=None);
cross_check_table(cc, kinds=('avg', 'rms', 'power'), top=None);  jsonable(obj);  modulator_schedule(mod, value=None);
small_signal(ckt, modulator, outputs, f1, f2, n=10, gates=None, inputs=None, out_dir=None, x0=None, timeout=3600.0, export_kw=None, sweep='DEC', probe_currents=True, tau_probe=10.0, prints='all');  fd_gain(fun, x, h, richardson=True, levels=2);
pwl_fd_gain(sim, modulator, expr, h, value=None, res0=None, line=None, steady_kw=None, gates=None, levels=2);  rational_fit(f, H, nz, npole, iters=12, w_ref=None);  fit_step(fit, t);
step_compare(ckt, modulator, delta, expr, n_before=2, n_after=40, gates=None, inp=None, x0=None, out_dir=None, timeout=3600.0, export_kw=None, nsamp_pwl=400, npt_per_period=1000, steady_kw=None, res0=None, prints=None, avg_method='auto', precision=None);
bode_points(points, make, outputs, f1, f2, n=10, inputs=None, out_dir=None, timeout=3600.0, export_kw=None, fd=None);  export_design(ckt, T, gates, path, analysis='pop+tran', modulator=None, x0=None, info=None, tran_periods=20, **kw);
pwl_sine_response(sim, mod, expr, N, amp, gates=None, res0=None, n_skip=2, n_meas=2, nsamp=8, line=None, steady_kw=None);
simplis_sine_response(ckt, mod, expr, N, amp, gates=None, res=None, x0=None, t_settle=None, n_meas=2, out_dir=None, timeout=1200.0, npt_per_period=400, tau_probe=10.0, export_kw=None, method='probe')
# aliases: VCOBridge = VCO
```

- `SimplisError`: base class of the bridge's errors; `ExportError` (a circuit / schedule that cannot be translated), `SolverError` (the solver failed; `.run` holds the `SimplisRun` with the messages) and `SolverNotFound` derive from it.
- `solver_path`: the argument `exe` if given, else `SIMPLIS_EXE`, else the installation found by `pwlx.toolpaths`.
- `diode_vpwlr`: VPWLR two-segment model of pwlsim's diode: off `i = v / r_off`, on `i = (v - v_F) / r_on`.
- `consistent_start`: pwlsim's projected start state (`Result.x0` of a 1e-9 T transient) of `x0`; `export`, `cross_check`, `step_compare` and `consistent_start` build their `Simulator` with `precision` (else that of the `sim` given, else `PWLSIM_PRECISION`, else `InputError`).
- `schedule_intervals`: `{gate: 'const0' | 'const1' | [(t_on, width), ...]}` with pwlsim's own reading of the schedule (intervals modulo T, edges within 1e-12 T snapped together).
- `Modulator`: base class: `emit(b, ac, step, sine)` writes its cards into the `DeckBuilder` `b` and returns `dict(gates={gate: node}, trigger, t_trig, ctrl, notes)`; `schedule(value)` is the pwlsim schedule `(T, gates)` at a control value, `edges(u, n_per)` the on-intervals and period starts for a control waveform `u(t)`; `ctrl` names the control input, `value` is its variable at the operating point, `gain` that variable per volt, `fixed_period` whether the period stays when it moves; the deck's one POP trigger is `trigger` (a comparator of the modulator) or a comparator on the 0/5 V node `trigger_node`, and a clock of its own when fixed-time gates run beside the modulator (not beside a `VCO`).
- `export`: pwlsim circuit + gate schedule (or modulator) -> `Deck`; `V` / `I` sources are written as DC values: a time-varying source, a block, a carrier or a discrete element of the circuit raises `ExportError` naming it. An input (the control of the modulator or a `V` source) takes an AC source (`ac_input`), a step (`step`) or a sine (`sine=dict(input=, amplitude=, frequency=)`) in series; an unknown input is refused. A nonzero value below `1e-99` is refused, a computed start state below it is 0.
- `Deck`: `cards` is the `pwlx.simplis.cards.DeckBuilder` that holds the cards; `text` and `sha256` are made from it when first read.
- `read_table`: SIMPLIS text table (.t2 transient / POP, .f2 AC) -> `dict(kind, names, data (npts x nvars+1), header)`.
- `read_init`: 'State of Exit' file (.init) -> `{'V(C1)': float, 'I(L1)': float, 'S1': 'OPEN', '!RD1': 1, ...}` (17 digits).
- `Waves`: time-domain table (.t2 of TRAN or POP) with pwlsim-name access; `power(element)`: passive convention, `XF` sums over windings; `at(expr, times)`: linear interpolation.
- `ACData`: small-signal table (.f2); `transfer(expr, inp)`: `expr` per unit of the injected AC source `H = X / (V+ - V-)`.
- `SimplisRun`: outcome of one solver run (`ok`, `dir`, `deck`, `deck_path`, `sha256`, `exe`, `cmd`, `pid`, `returncode`, `wall_s`, `banner`, `log`, `errors`, `warnings`, `dbg`, ...); `state(name)`: exit state (.init, 17 digits) of a pwlsim state `'C.v'`, `'L.i'`, `'CQ.q'`, `'D.q'`.
- `run`: runs the standalone solver on `deck` (`Deck`, deck text or a .ckt path) in a fresh directory.
- `cross_check`: the same circuit and operating point solved by pwlsim `steady_state` and SIMPLIS POP.
- `modulator_schedule`: `(T, gates)` of the pwlsim schedule that `mod` produces at control value `value` (PWM -> `pwlsim.pwm`, PhaseShift -> `pwlsim.fullbridge`, VCO -> `fullbridge` / `halfbridge` at `T = 1/f`).
- `export_design`: self-contained SIMPLIS hand-over deck (standalone: `simplis.exe <deck> -f` in an empty directory).
