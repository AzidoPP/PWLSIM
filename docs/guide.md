# Using pwlsim: a guide for callers

Usage by task. Signatures, ranges, return shapes and exceptions of every public name: [`api.md`](api.md); algorithms, constants, limits:
[`reference.md`](reference.md); open defects: `STATUS.md`; build, tests, environment switches: `README.md`. Each area names its runnable
example `examples/guide_<area>.py` (all run on both backends via `python -B -m tests.integration.test_examples`).

## 1. What the engine is

`pwlsim` simulates switched circuits of piecewise-linear elements: R, C, L (coupled or not), ideal transformers, sources with
exponential-polynomial laws, switches on gate bits, diodes, controlled sources, linear blocks, sampled digital blocks. In one configuration
(every switch and diode in one state) the circuit is linear: the engine advances with the exact matrix exponential, locates each state event
(diode on / off, comparator trigger, segment change) on the exact solution, evaluates integrals, rms, Fourier coefficients and peaks exactly
per piece, and finds periodic steady states by Newton on the period map with the exact monodromy. The Python and C++ backends give the same
switching sequences and values equal to round-off. It is not a general nonlinear simulator: no device equations, no step error control, and
switching is ideal at the gate edge. Results are accepted against closed forms, else inside the spread of ngspice, SIMPLIS and PLECS
(`tests/xval/README.md`); the engine is not fitted to one of them.

Packages: `pwlsim` (sections 5-12); `pwlx.netlist` (13); `pwlx.analysis` (14); `pwlx.smallsignal` (15); `pwlx.control`, `pwlx.devices` (16);
`pwlx.sweep`, `pwlx.stats` (17); `pwlx.analytic`, `pwlx.toolpaths`, `pwlx.simplis_bridge` (`api.md` only). Per-layer documents:
`src/pwlx/<layer>/` (`README.md`, `GRAMMAR.md`, `THEORY.md`).

## 2. Getting started

Put `src/` on `PYTHONPATH`; build the C++ core once (`build.ps1` / `build.sh`), else the Python backend runs. Set `OPENBLAS_NUM_THREADS`,
`OMP_NUM_THREADS`, `MKL_NUM_THREADS` to `1` before the first `import numpy` (`pwlsim` does it if numpy is not yet imported; otherwise
OpenBLAS may commit gigabytes; `pwlsim.blas_check()`). Python 3.12+, numpy, scipy.

Backend: `Simulator(backend=...)`, `pwlsim.set_backend(name)`, environment `PWLSIM_BACKEND` (`PWLX_NATIVE=1` = `cpp`); `auto` (default) uses
C++ when the core loads. `sim.backend_stats()['fallback']` says C++ was selected but a call ran in Python (an opt-in event-search mode, a
replaced private hook). Result type names differ by backend; members do not.

`examples/guide_quickstart.py`:

```python
import pwlsim as P
c = P.Circuit("buck")                                     # nodes are strings, '0' is ground
c.V("Vin", "in", "0", 12.0)
c.SW("Sh", "in", "sw", 0.0, P.INF, gate="hi")             # ideal switch: ron = 0, roff = inf
c.SW("Sl", "sw", "0", 0.0, P.INF, gate="lo")
c.L("L1", "sw", "out", 100e-6); c.C("C1", "out", "0", 10e-6); c.R("RL", "out", "0", 4.0)
T = 20e-6
sim = P.Simulator(c, T, {"hi": [(0.0, 0.4 * T)], "lo": [(0.4 * T, T)]})
res = sim.steady_state(); vout = res.avg("v(out)")        # Newton on the period map; exact average
```

## 3. Conventions

- **Units** SI; frequencies in hertz unless a name says `omega`; source phases in degrees where the law says so. Numeric arguments are
  finite reals (no `bool`, no NaN) unless the range allows infinity.
- **Names.** Element names are unique non-empty strings. Ground: `'0'`, the integer `0`, `'gnd'` in any case (also `v(gnd)`). A *bit* is a
  gate, clock, comparator or logic output; bit names share the element-name space.
- **Signs.** `V(name, n+, n-)` forces `v(n+) - v(n-)`. A current source delivers its value from `n+` through the source to `n-`. For every
  two-terminal `X`: `X.i` flows from its first node through the element to its second, `X.v` is `v(n1) - v(n2)`; a source that delivers
  power has a negative `.i`.
- **Outputs.** `X.v`, `X.i`; `X.q` (`CQ`, diode with `tau`); `X.w<k>.v`, `X.w<k>.i` (winding `k` of `XF`); `v(node)`; `blk.y<k>`,
  `blk.x<k>`; `car` of a carrier; `V1.w<k>` generator states of a time-varying source. Case sensitive.
- **Expressions** (`expr`): a linear combination of outputs: a name, `'2*v(a) - 0.5*R1.i + 3'` (coefficient before or after the name;
  division by a number allowed), a number, a dict `{output: coefficient}` (key `'1'` is the constant) or a list of `(output, coefficient)`
  pairs. Products of outputs are refused. A triple `(cp, cn, gain)` where accepted is `gain * (v(cp) - v(cn))`. An unknown name raises
  `InputError` listing examples.
- **Exactness.** `avg`, `rms`, `integral`, `power`, `fourier`, `peak` are exact per piece; samples (`wave`, `samples`) are for plots and
  post-processing.
- **Time.** A `Simulator` has a period `T`; gate schedules, clocks and periodic sources repeat with it. `transient` runs `t0` to `t_end` on
  that clock; `steady_state` solves one period or an integer number of them (8).
- **Failures.** Bad input raises `InputError` (a `ValueError`) before anything is solved, identically on both backends; a failed solve
  raises another `PWLError` (12).

## 4. Choosing a model

1. **Ideal elements are valid and preferred when the circuit is ideal** (`ron=0`, `roff=inf`, `vf=0`): ideal loops and cut-sets are reduced
   exactly, conserved quantities held (a capacitor isolated by an open switch keeps its charge). An ideal contradiction (parallel voltage
   sources of different value, current-source cut-set) raises `SingularConfigError`, never a wrong number.
2. **Near-ideal elements cost arithmetic, not accuracy** (`ron = 1e-9`, `roff = 1e12` are stiff): the default `precision='required'` uses
   precise arithmetic exactly where needed (11). Do not replace an ideal element by a small parasitic to help the solver.
3. **Parasitics are never defaulted:** `SW`, `D`, `mosfet` require `ron`, `roff` (`vf`); junction and output capacitances are separate `C` /
   `CQ` (or `mosfet(coss=...)`).
4. **Diode with finite `roff`:** off `i = v / roff`; on `v = vf + ron i`; turn-on at `v = vf`, turn-off at `i = 0`, so the current steps by
   `vf / roff` at turn-on. Other simulators get the continuous law `i = max((v - vf) / ron, v / roff)`, which differs between `vf` and `v* =
   vf roff / (roff - ron)` by up to `vf / roff` (`STATUS.md`: "Native diode law with a finite off-resistance"). With `roff = inf` no
   difference. Compare with `roff` large against `vf / i_on`.
5. **Switches need a driver:** schedule, trigger or discrete layer (6). An undriven gate keeps its switch off with a `UserWarning` once per
   schedule; a bit the discrete layer reads and nothing writes raises `InputError`.
6. **Gate edges are ideal;** no gate drive or commutation transient: use `Coss` tables, `pwlx.devices.add_mosfet` or a gate network.
7. **Event density:** more than `max_events_period` (20000) state events per period raises `EventDensityError`; usual cause an undamped LC
   loop ringing across PWL-capacitance breakpoints. About 0.5 ms per event.
8. **Periodic steady state needs commensurate periods:** each source / clock period over `T` must be `p / q` within `1e-12`,
   `q <= 10000` (the orbit spans the lcm of the numerators), else `QuasiPeriodicError` (`ratios = [(source, period, best p/q,
   relative frequency error)]`); `snap=True` moves source frequencies (never clocks), reported in `info['snapped_sources']`. A
   transient needs none (`pwlx.analysis.quasiperiodic` runs one and reports the beat).
9. **Several periodic orbits can exist:** `steady_state` returns the orbit the circuit's own time evolution from the start reaches (route
   `'evolve'`); unstable period-1 orbits only with `orbit='any'` (8.4).
10. **Open items** are one row each in `STATUS.md` (sliding, light-load multiplier chains from a cold start, comparator re-reads,
    segment-element cost, precision bands); those that change what a caller does are named below. Verify with a closed form
    (`pwlx.analytic`) or a second simulator (writers, 13.2).

## 5. Building a circuit (`examples/guide_elements.py`)

Element methods add one element and return its name (`mosfet` a dict); a duplicate name raises `InputError`. Signatures, ranges, meanings:
`api.md` (Circuit). Model facts: `D` is off `roff`, on `v = vf + ron i`; `tau` adds charge-controlled reverse recovery (`dq/dt = i - q/tau`
while on, off when `q` reaches 0). `CQ`: end slopes continue beyond the points. `XF`: `v_k / N_k` equal, `sum N_k i_k = 0`, `i_k` entering
`n1_k`. `K`: the matrix replaces the `L` values, the `L` elements keep nodes and `i0`. `mosfet`: switch `name`, body diode `name.bd` (anode
`s`), `name.coss`. `E`, `G` controls are linear expressions (or the triple); a non-linear control raises `PWLError` ("unknown output") at
`Simulator` build; loops of direct dependences between controlled sources are solved with the network. Rate limiters and clamped integrators
are *mode blocks*: their modes belong to the configuration and are found by the event search.

`c.set(name, value=None, **params)`: a changed `V`, `I` or controlled-source value or law applies without rebuild; any other change (`R`,
`C`, `L`, `K`, `SW`, `D`, `control=`) recompiles at the next call (`examples/guide_performance.py`). Switches and diodes take keywords only
(`c.set('Sh', ron=0.02)`); blocks, clocks, comparators, logic are not editable.

**Laws.** `V` / `I` take a number or a `Waveform` (laws: `api.md`): generator states with their own event stream, exact, no sampling; they
add, subtract, scale. In a periodic steady state a periodic law (`Pulse` with period, `Square`, undamped `Sine`, `PWL` with `period`, `AM`,
`FM` with rational ratio) is its repeating waveform and the orbit spans the common period (4, item 8); an aperiodic law (`Exp`, damped `Sine`,
`PWL` without `period`) is refused unless `aperiodic='hold'` (held at its value at the orbit start) or `idle_in_steady_state=True` (held at
its `t = 0` value). `Circuit.Carrier(name, waveform)` is a terminal-less source readable in triggers, comparators, controlled sources and
block inputs.

```python
c.V("Vs", "a", "0", P.Sine(amplitude=2.0, freq=1e3, offset=1.0))
c.E("E1", "e", "0", "3*v(in) + 1");  c.F("F1", "0", "f", "V1", 10.0)     # F: 10 * i(V1), from n+ to n-
```

**Registered devices.** `pwlx.devices.add_device(circuit, kind, name, *pins, **params)` stamps MOSFET, IGBT, BJT, op-amp, comparator, TL431,
... as elements of the above; `describe(kind)` lists pins and parameters; the same devices are `X` cards in decks (13).

## 6. Gates, triggers, discrete layer (`examples/guide_control.py`)

A *gate* comes from exactly one of: a schedule, a trigger, a clock, the discrete layer (comparator, logic, sampled block); a schedule or
`add_trigger` on a bit the discrete layer writes raises `InputError`.

**Schedules.** `gates = {gate: schedule}`, `0` / `1` or a list of `(t_on, t_off)` seconds: high on `t_on <= t < t_off` read modulo `T`;
`t_off` may exceed `T` (wrap); length `>= T` is constant 1; edges within `1e-12 T` are one instant; a name that is not a gate raises
`InputError`. Helpers `pwm`, `halfbridge`, `fullbridge`, `pushpull`: `api.md`. `sim.set_timing(T, gates)` keeps the configuration caches.

**Triggers.** `sim.add_trigger(name, expr, gate, value, direction=1, delay=0.0, const=0.0)`: when `expr + const` crosses 0 in `direction`
the gate takes `value` after `delay`; the crossing is located on the exact trajectory. A delayed action is *pending* until due and part of
the orbit state; one pending at the period end is carried (`res.info['pending']`). Scheduled edges of the same gate still apply
(peak-current mode: schedule turns on, trigger turns off, the schedule's off edge is the backstop).

```python
sim = P.Simulator(c, 10e-6, {"g": [(0.0, 9.5e-6)]})                 # clock turns the switch on at t = 0
sim.add_trigger("peak", "L.i", "g", 0, direction=+1, const=-3.0)    # L.i - 3 A rising through 0: gate := 0
```

**Discrete layer** (`Circuit` methods without terminals; signatures: `api.md`). `edge` is `'rise'`, `'fall'`, `'both'`. A sampled block
reads its inputs at the *left limit* of the active edge and writes its registers at the edge (`delay > 0`: that long after); registers are
states of kind `'H'` and unknowns of a periodic orbit. `Comparator`: 1 when `plus - minus` rises through `+hysteresis/2`, 0 when it falls
through `-hysteresis/2`; `delay` on both transitions. `FlipFlop` data read at the left limit; asynchronous `set` / `reset` levels, reset
first. A zero-delay loop through logic nodes raises `LogicLoopError` at compile time: add a delay, flip-flop or latch. Ready-made laws (PWM
with type-II / III compensators, peak current, constant on-time, hiccup, burst): `pwlx.control` (16).

```python
c.Carrier("car", P.Sawtooth(0.0, 1.0, T))
c.Comparator("q", "v(cmd)", "car");  c.Logic("qn", "not", ["q"])    # comparator PWM; no schedule for the Simulator
```

**Sliding.** A zero-hysteresis comparator whose action reverses its own input at the threshold is integrated as a Filippov sliding segment
(`res.events` kind `'sliding'`); a hysteresis below the resolvable band counts as zero; a wider one runs as its relay cycle and may raise
`EventDensityError`. A non-attractive surface, or a comparator input that is not the same function of the state in both configurations,
raises `ChatteringError` (`STATUS.md`: "Filippov sliding of zero-hysteresis triggers", "Sliding on several surfaces").

## 7. Transient runs (`examples/guide_runs.py`)

`sim.transient(t_end, x0=None, t0=0.0, ...)`: `x0` a vector in `sim.state_names` order or `{state name: value}` (others take element initial
conditions). `nsamp` is samples **per period `T`** (`nsamp (t_end - t0) / T` samples at `t0 + k T / nsamp`; the end is not a sample).
`record='lazy'` defers exact integrals, `False` returns the raw run dict. `gv0`: gate vector at `t0+`, used as given (scheduled edges at
exactly `t0` not applied on top); `pending0`: `[(t_rel, gate, value), ...]` relative to `t0`; `suppress0`: triggers that fired just before
`t0`. Ideal constraints can force a jump of a capacitor voltage or inductor current at the start or at a source step:
`res.info['start_jumps']`, `['start_jump_energy']`, `['source_jumps']` [J]. Assignable `Simulator` settings: `api.md`; ranges:
`reference.md`.

A run continues exactly from its end when the discrete state is handed over; the result equals one long run. `final_gv` is the gate vector
at `t_end+` (edges at exactly `t_end` applied), `final_pending` is relative to `t_end`:

```python
a = sim.transient(1e-3)
b = sim.transient(2e-3, t0=1e-3, x0=a.x1, key0=a.final_key, gv0=a.final_gv,
                  pending0=a.final_pending, suppress0=a.final_suppress)
```

`pwlx.control.transient_steps` and `pwlx.analysis.RunResult` chain such runs and change element values between them.

## 8. Periodic steady state

### 8.1 Driven orbits

`sim.steady_state(**kw)` runs `n_init` plain periods, then Newton on the period map with the exact monodromy, and returns a `Result` over
one orbit. Warm start from a neighbour: `x0=res.x0, key0=res.key_start`, usually one iteration. Arguments (full list: `api.md`):

| Argument | Meaning |
|---|---|
| `tol=1e-9` | converged when the period residual `max_i abs(F_i) / scale_i` and the Newton correction are both `<= tol` |
| `max_transient=3000` | periods of plain evolution allowed in total |
| `record=False` | returns `(x0, key, info)` without a `Result` |
| `symmetry` | `True`: shoot over `T/2` (needs `set_symmetry`, 8.7); `'fallback'`: full period if it does not hold |
| `origin='auto'` | start of the shooting interval; moved automatically when delayed actions straddle the period boundary |
| `nper` | base periods in the orbit; default the common period of schedule, clocks and sources; an explicit value must be a multiple of it |
| `orbit` | `'stable'`: only a stable, neutral or grazing orbit; `'any'`: the orbit reached whatever its stability |
| `route` | `'evolve'` (default with `orbit='stable'`) or `'newton'` (default with `'any'`), 8.4 |
| `homotopy` | element name or `dict(param, start, steps, target)`: continuation started when the direct solve fails (8.3) |
| `attractor=True` | without `nper`, a circuit settling on a period-k pattern returns that orbit (8.5) |
| `aperiodic='refuse'` | `'hold'` holds aperiodic sources at their value at the orbit start |
| `snap` | `True` or `{'rtol': 1e-3, 'q_max': 10000}`: move a source period to the nearest `T p / q`; `info['snapped_sources']` |

### 8.2 What the orbit means

`res.x0` is the state at the period start, `res.x1` at `T`, `res.key_start` the configuration for `key0`, `res.span` is `nper T`; every
quantity of 9 refers to this orbit. Non-obvious `res.info` keys: `floquet` (`dict(mu_max, stability, mu_top, bound, held[, sides, probe])`,
`stability` `'stable'`, `'neutral'`, `'unstable'`, `'grazing'`); `nper`, `attractor` (period-k: `dict(kind='period-k', periods, base_nper,
left)`); `pending`, `gv0`, `suppress`, `origin_state` (discrete state for warm starts); `conserved*` (quantities held at their declared
value: isolated capacitor charge, inductor loops, ring registers); `stiffness` (11); `snapped_sources`; `held_sources` (`(name, why, time)`,
why `'aperiodic'`, `'idle_in_steady_state'`, `'settled'`); `start_jumps`, `start_jump_energy`, `source_jumps`; `iterations`, `residual`,
`error_estimate`, `history`, `configs`, `cpu_s`, `orbit_search`, `symmetry*`.

A Floquet multiplier of modulus `<= 1` is acceptable. Where the switching pattern changes at the orbit only one-sided multipliers exist and
the label is `'grazing'` unless both sides agree (`README.md`, "Periodic steady state: what `steady_state` returns").

### 8.3 Continuation and homotopy

`pwlsim.continuation(sim, param, target, start=None, ...)` marches a parameter from a value where the orbit converges to `target`: each step
starts from the previous orbit, a failed step is halved, the last step is exactly `target`. `param`: an element name (`R`, `C`, `L`, `V`,
`I`) or a callable `setter(value)` (then `start` is required); `scale` `'log'`, `'lin'`, `'auto'`; `**kw` go to `steady_state`; `section=`
continues an autonomous orbit. The parameter stays at `target` on success and is restored on failure (`ConvergenceError` with the path).
`steady_state(homotopy='RL')` runs it with the present value as target when the direct solve fails: for voltage multipliers and rectifiers
with a large output capacitor at light load (a cold start can end in a basin where diodes stay reverse biased) and resonant converters near
a jump of the conduction pattern. `pwlsim.fha_initial_state` gives a start state from a first-harmonic solution (10).

### 8.4 Which orbit

`route='evolve'` returns the orbit the circuit's own evolution from the start settles to (plain periods, with a local Newton attempt before
each block of 25); where several stable orbits coexist it is the one the transient reaches, the same on both backends. `route='newton'` runs
a globalised Newton iteration; an unacceptable orbit it reaches is left along its growing direction; which stable orbit results follows
Newton's basin, not the transient's. `orbit='any'` returns an unstable orbit (boundary and saddle-node analysis). With no acceptable orbit
within `max_transient` periods `UnstableOrbitError` is raised, with `subharmonic = k` when the evolution approaches a period-k pattern.
`steady_start` (`'direct'`, `'settled'`) selects how route `'newton'` starts and which conserved quantities it holds.

### 8.5 Subharmonics

A peak-current-mode buck above duty 0.5 has an unstable period-1 orbit: `steady_state()` returns the attractor (period 2, span `2 T`);
`orbit='any'` the unstable period-1 orbit (multiplier = ratio of falling to rising current slope, `(Vo + vf) / (Vin - Vo)`); `nper=1,
attractor=False` raises `UnstableOrbitError` (`err.subharmonic == 2`). `nper=k` solves a `k`-period orbit directly.

### 8.6 Autonomous orbits

A circuit without time-based gating has a free period. `sim.steady_state_autonomous(section, ...)` solves the orbit on the Poincare section
that is the firing of the trigger `section`: the period starts right after it fired (action applied; with a delay, pending) and ends when it
fires again; `info['period']` equals `res.span`. `t_max` [s] limits one section-to-section run. No clocks and no periodic source allowed. An
unstable orbit raises `UnstableOrbitError` unless `orbit='any'`. `continuation(..., section=name)` continues it. If a warm solve with
`n_init > 0` collapses the oscillation it is repeated once from `x0` without initial periods (`info['n_init_retry']`). Astable RC
oscillator, Schmitt thresholds as triggers on `v(a)` (constant initial gates `{"gc": 1, "gd": 0}`; the triggers take over):

```python
sim.add_trigger("hi_c", "v(a)", "gc", 0, direction=+1, const=-3.0)   # v(a) rises through 3 V: charge off
r = sim.steady_state_autonomous("hi_c", x0={"C1.v": 3.0}, tol=1e-11)
```

### 8.7 Half-period symmetry

`sim.set_symmetry(pairs=(), nodes=(), negate=(), keep=(), check=True)` declares `x(T/2) = S x(0)` of a symmetric converter: `pairs` element
pairs exchanging roles after `T/2`, `nodes` node pairs exchanged by the mirror, `negate` / `keep` elements mapped onto themselves with
opposite / same sign. `steady_state(symmetry=True)` shoots over `T/2`; the map is checked functionally unless `check=False`;
`clear_symmetry()` removes it.

## 9. Reading a `Result` (`examples/guide_results.py`)

A `Result` holds exact pieces (intervals of one configuration), uniform samples, events and start / end states; every exact quantity covers
the whole span. Methods and return shapes: `api.md` (Result). Non-obvious contracts: `balance()`: `P_in = P_sink + P_diss + dE/T`, `rel` the
relative residual. `power(name)` absorbed power (passive sign convention). `peak`: exact extrema (stationary points of each flow and both
sides of each event). `value(expr, which)`: `'start'` is `t0+`, `'end'` is `t1-`. `fourier`: `c_k = (1/T) int y e^{-j k w t} dt`, `c_0` the
mean, peak amplitude of harmonic `k` is `2 abs(c_k)`. `wave(expr, events=True)` adds left and right limits at every piece boundary (an event
appears twice); `samples` has `t = t0 + k T / nsamp` only; samples are exact values, but one sample per oscillation aliases a signal: choose
`nsamp` for plots, not for peaks. `flux`: `(1/N) int v dt` of a winding voltage, mean removed (peak flux; `B = flux / A_e`). `split(name)`:
time, `int i dt`, `int i^2 dt`, absorbed energy per state (divide by `span`). `events` entries are dicts: `t`, `kind` (`'gate'`, `'state'`,
`'sliding'`), `piece`, `changes` (`[(element or 'gate:<name>', old, new)]`), `triggered`, arrays `v_before`, `i_before`, `v_after`,
`i_after`, `didt_before`, `dvdt_before` over `sw_names` (switches and diodes in event-row order); `pwlsim.EV_*` identify guards in replay
views.

```python
r = P.Simulator(c, T).steady_state()           # sine source through R and L: the orbit spans its period
r.rms("L1.i"); r.peak("L1.i")["max"]; r.fourier("L1.i", 3)[1]; r.integral_wave("L1.i")
r.balance(); r.losses(); r.split("Sh")["on"]; r.switching("Sh"); r.audit()      # converter: events, losses, balance
```

**Provenance.** `res.code_stamp()` is a deterministic string `pwlsim-exec:<hash>:<json>` (package version, digest of the Python
layers, backend, C++ image hash, output extras, option switches in force, BLAS thread request; no paths, ids, host names, clocks);
`pwlsim.provenance.execution_stamp` builds it for a simulator, `register_stamp_switch` adds a user-library switch.
**Output extras.** `set_extras(profile=None, **switches)`: profile `'full'` (default) or `'search'` (peaks from bisection-refined
samples, integrals by plain products; deviations in `reference.md`); switches `exact_peaks`, `refine_moments`, `refine_samples` change only
how queried outputs are computed, never the trajectory. Environment `PWLSIM_EXTRAS`.

## 10. Phasor analysis (`examples/guide_ac.py`)

`pwlsim.ac_analysis(ckt, freqs, drive=None, states=None, replace=None, bias=None, key=None, operating_point=None)` solves peak phasors `x(t)
= Re{X e^{j w t}}` of one *configuration* at `freqs` [Hz, `>= 0`]; linear in the drive. Returns an `ACResult` (members: `api.md`).

- `drive`: `{source: amplitude}` for `V` / `I` and / or `{(n1, n2): amplitude}` for an ideal voltage source inserted from `n2` to `n1`
  (named `Vac0`, ...); complex scalars or arrays over the frequencies. Undriven sources are zero (`V` short, `I` open): dc values,
  controlled-source offsets and diode forward voltages do not enter.
- `operating_point` / `key`: a `Result` whose pieces all have one configuration (a DC point from `steady_state`), a `ConfigurationView` or a
  configuration key; a switching orbit is refused. Default: switches and diodes off, `CQ` at their bias, clamped integrators in the mode of
  their initial state, rate limiters tracking.
- `states`: `{switch or diode: 0/1 or 'off'/'on'}`; `replace`: `{two-terminal: R, ('R', R), ('C', C), ('L', L), 'open', 'short'}`; `bias`:
  `{CQ name: voltage}` picks the small-signal capacitance of its `q(v)` table.
- A deck's `.ac` runs in the deck's fixed switch states with diodes off (`STATUS.md`: "AC of a netlist deck at an operating point").

`pwlsim.fha_initial_state(sim, freq, drive, ...)` returns `{state name: value}` for `steady_state(x0=...)` from a first-harmonic solution;
`dc` adds dc components a phasor solution cannot give. The drive phase refers to the schedule's `t = 0`: a bridge voltage `+V` on `(0, T/2)`
has the fundamental `(4V/pi) sin(w t)`, drive amplitude `-4jV/pi`.

```python
ac = P.ac_analysis(c, np.array([100.0, 1e3, 5e3]), drive={"Vin": 1.0})
ac.transfer("v(out)", "Vin"); ac.zin("Vin"); x0 = P.fha_initial_state(sim, 1.0 / Tsw, {"Vin": -4j / math.pi})
```

## 11. The precision setting (`examples/guide_errors.py`)

`Simulator.precision` (argument, attribute, `PWLSIM_PRECISION`) selects the arithmetic of *stiff* configurations (fast time constants make
the binary64 matrix exponential lose digits of the slow dynamics); other values raise `InputError`.

| Value | Behaviour | Use |
|---|---|---|
| `'required'` (default) | binary64 unless a computed criterion requires tables from the exact stamps or the precise flow (two binary64 words per number) | every circuit; free where binary64 suffices |
| `'fast'` | binary64 everywhere; error reported as `eps \|M\|_1 h`; a warning names `'required'` when it exceeds the event tolerance (event times and switching sequence may then be wrong, and differ between backends) | only to measure the cost of the default on non-stiff circuits |
| `'full'` | precise flow wherever the criterion says stiff, tables from the exact stamps elsewhere | reference for `'required'`; slower |

`res.info['stiffness']` is the relative error per base step (at least machine epsilon); a warning above `1e-6` (`'fast'`: above the event
tolerance). Criteria: `reference.md`. `'required'` and `'full'` agree on both backends.

## 12. Errors (`examples/guide_errors.py`)

All engine exceptions derive from `pwlsim.PWLError` (hierarchy and attributes: `api.md`).

| Exception | Means / caller does |
|---|---|
| `InputError` | bad value, name, node, argument, setting or card, before solving (`R = -1`, duplicate name, `T <= 0`, `precision='best'`, `nper < 1`, `symmetry=True` without `set_symmetry`, `t_end <= t0`): fix the input; never retried by `homotopy`, `continuation`, the autonomous retry |
| `SingularConfigError` | no unique solution (parallel ideal voltage sources, capacitor / voltage-source loop whose constraint cannot hold, current-source cut-set, floating node group): add the resistance or ground path |
| `QuasiPeriodicError` | periods without a common multiple: `snap=True` or a transient |
| `LogicLoopError` | zero-delay logic loop: add a delay, flip-flop or latch |
| `EventDensityError` | more than `max_events_period` state events per period (or a clock with more edges): damp the loop, fewer breakpoints, or raise the limit knowingly |
| `ChatteringError` | too many events at one instant, or a non-attractive sliding surface: change the model (`STATUS.md`) |
| `ConsistencyError`, `NonUniqueConfigError` | no consistent diode configuration / a pair consistent in both modes in an active network (negative resistance at the instant): change the model |
| `ConvergenceError` | periodic steady state not found; `subharmonic = k` when the transient approaches a period-k pattern (`nper=k`): `homotopy`, warm start, larger `max_transient` |
| `UnstableOrbitError` | no stable or neutral orbit within `max_transient`, or the autonomous solver reached an unstable one (`attractor` `'drift'` or `'aperiodic'`): `orbit='any'`, `nper=k`, or a transient |
| `StructureError` | gate vector, pending actions or trigger suppression do not repeat per period (usually a subharmonic): `nper` |
| `SymmetryError` | declared symmetry does not hold: `symmetry='fallback'` or re-declare |
| plain `ValueError` / `PWLError` | unknown backend name / element missing from a sweep point, non-linear control (`unknown output`), unsolvable point |

`homotopy` treats every failure except `InputError`, `SymmetryError`, `EventDensityError` as a failed solve. `SweepFailure` is the falsy
placeholder of a failed sweep point, not an exception. Netlist errors: 13.

## 13. Netlists (`pwlx.netlist`, `examples/guide_netlist.py`)

Reads a SPICE-style deck, flattens it, runs one analysis, writes decks for ngspice and SIMPLIS. The dialect is its own, not a copy of any
tool's. Calls: `api.md`.

```python
doc = N.parse(text); deck = N.elaborate(doc, {"c": 2e-6})    # syntax tree; one checked flat Deck (overrides .param)
res = N.simulate(deck); m = N.measurements(deck, res)        # pwlsim.Result (.tran/.steady) or ACResult (.ac)
points = N.run(N.parse(stepped_deck))                        # one OperatingPoint per .step value
```

### 13.1 Dialect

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

### 13.2 Writing decks

`write` (canonical), `write_ngspice`, `write_simplis` return text for one evaluated parameter point and launch nothing; a `Circuit`
round-trips through `write` and `elaborate` (`to_circuit(deck)` returns it) but has no analysis: give `tran_stop=` (and `period=`, `gates=`
for steady states). A refusal is an `ExportError` with the card position.

| Target | Behaviour |
|---|---|
| ngspice | `PULSE` with instantaneous edges and repeating `PWL` as `PWL` with ramps of `clock_edge_fraction` times the period; `SIN` with delay and phase, `AM`, `SFFM` with a delay or index above `fc/fm` as `B` formulas; `VALUE`, `POLY` as `B`; `LAPLACE`, `INTEG` as `s_xfer`; scheduled contacts switch where the gate ramp crosses one half; ideal windings as coupled sources; `CQ` as native capacitor plus charge form; **a `.steady` deck is refused without `tran_stop=`** (no POP card); a recovery diode needs finite positive `ron` |
| SIMPLIS | native devices, mutual `H`, `PWLC`, `VPWLR`, charge recovery, POP clock; `EXP` as two non-falling `EXP` terms, `AM` as three sines, repeating `PWL` as sawtooth-driven `VPWLR` (at most one instantaneous jump per period); `.steady HOLD` as is; `ron = 0` as `r_min` (`1e-6` ohm), `roff = inf` as `1e12`, noted in comments; sensed switch without hysteresis gets `HYSTWD = 1e-9 max(1, abs(threshold))`; **`SFFM` refused**; **a nonzero value below `1e-99` refused** |
| both | an AC deck freezes the selected device states; a mode block with `.ac` is refused ("has no small-signal law"); an arbitrary `.ac LIST` goes through `write_frequency_decks` |

`read_simplis(text, strict=False)` rebuilds a `Deck` from standalone SIMPLIS text (node maps, R / L / C with IC, `DC` / `PUL` / `PWL` /
`SIN` sources, `E F G H`, `D`, `S` / `W`, pairwise `K`, `.PARAM`, `.TRAN`, `.AC`, `.POP`, native `SW` / `VCSW` / `ICSW` / `D`);
`strict=True` raises on an unsupported card, else it is skipped and listed in a `UserWarning`.

## 14. The analysis layer (`pwlx.analysis`, `examples/guide_analysis.py`)

One-call analyses on a `Circuit` (wrapped in a `Simulator` from `period=`, `gates=`; no period means one second) or a `Simulator`; results
are wrappers (`AnalysisResult.raw` is the `pwlsim.Result`; other attributes delegate). Families: operating point and DC sweep, AC at the dc
operating point, periodic / autonomous / transient / quasi-periodic, `time_fra`, **sampled** waveform measures (`average`, `rms`,
`peak_to_peak`, `crossings`, `settling_time`, `thd`, `fft`, ...; not the exact `Result` methods), converter studies (`steady_state_report`,
`line_step`, `load_step`, `short_circuit`, `startup`, ...), `multi_step`, `monte_carlo`, test plans (`parse_plan`, `run_plan`: rows `name |
analysis | measure | limit | key=value ...`; a limit is a number, `[low, high]`, a dict with `min` / `max` / `equals`, JSON, or a comparison
such as `0.9 <= x <= 1.1`, anything else fails the row; text limits are parsed, never executed). A netlist deck passed to
`dc_operating_point`, `transient`, `periodic`, `ac_analysis` runs through `pwlx.netlist` and most keywords are ignored; `dc_sweep`,
`time_fra` take no deck; `dc_operating_point` refuses a gate schedule with edges.

```python
r = A.periodic(c, period=T, gates=GATES, measures={"vout": "v(out)"}, outputs=["v(out)"])
rep = A.steady_state_report(r.raw, expressions=["v(out)"], input_port="Vin", output_port="RL")
step = A.load_step(c, "RL", 4.0, 2.0, 2e-3, period=T, gates=GATES)
```

## 15. Small signal, loop gain, stability (`pwlx.smallsignal`, `examples/guide_small_signal.py`)

Input is an *orbit*: a `Result` of `steady_state` or of `steady_state_autonomous` (pass the same `section`). The model includes interval
dynamics, the perturbation of switching instants and both sides of a discontinuous output. `floquet`, `stability`, `boundaries`
(Neimark-Sacker, period doubling, saddle-node), `saddle_node` and the sensitivities give multipliers, margins and parameter-grid crossings.
`linearize(orbit, inputs, outputs)` returns a `PeriodicModel` (`transfer`, `response`, `sidebands` at `f + k / T`, `real_tone`, `loop_gain`,
`impedance`, `margins`, `general_feedback`, `sampled()` for the sampled-data view); ports `Source`, `Threshold`, `Edge` (at a trailing edge
use `T` for a unit change of duty), `Frequency` (`+1 Hz`), `Register`. Digital loops: `Register` inputs and `digital_loop_gain`; a quantizer
has zero gain inside a step. `OneSidedWriteError`, `RestingPairError`, `ModeBlockError` (a write on a decision level or PID limit, a
complementarity pair or mode block resting on its border: one-sided derivative) are raised by `linearize`.

```python
model = linearize(orbit, {"probe": Source("Vi"), "line": Source("Vin")}, {"out": "v(out)", "sense": "v(sense)"})
loop = model.loop_gain(Injection("probe", returned="out", driven="sense"), f)    # f in Hz; Vi: zero-dc source in series
audio = model.transfer("line", "out", f)
```

Theory and more circuits: `src/pwlx/smallsignal/README.md`, `THEORY.md`; open loop with `Edge`: `examples/buck_small_signal.py`.

## 16. Device and control libraries (`examples/guide_library.py`)

`pwlx.devices`: registry `DEVICES` (pins and parameters via `describe`), `add_device`, and helpers that add elements to a `Circuit` or fit
quantities: passives with parasitics and ESR ladders, diodes / stacks / recovery, MOSFET and charge curves, switching energy, magnetics,
parameter records. `pwlx.control`: control laws that add elements and return the names they create (a readout expression, a bit, or a
`GateControl` with a schedule and trigger crossings; build its simulator with `GateControl.simulator(ckt, T)`); readouts, compensators,
carriers, schedule laws, bit laws and `transient_steps` (applies element changes at given instants, keeps state, configuration, gate bits,
pending actions and suppression across steps). Worked circuits: `pwlx.control.examples` (`voltage_buck`, `peak_boost`, `cot_buck`).

```python
add_device(c, "opamp", "U1", "0", "m", "o", "0", gain=1e5, vol=-12.0, voh=12.0)       # pins (inp, inn, out, ref)
sim = voltage_buck();  op = sim.steady_state(tol=1e-11)
step, = transient_steps(sim, [(30 * sim.T, {"step": 0.1})], start=op, nsamp=1)
```

## 17. Sweeps and statistics (`examples/guide_sweep_stats.py`)

`pwlsim.sweep(build, points, workers=2, ...)` solves many points with one `Simulator` (one configuration cache) per worker; `build()`
returns the `Simulator`. A point is `{element: value, 'T': period, 'gates': schedule, 'kw': steady_state arguments}`, absolute with respect
to the circuit `build` returned (elements changed by an earlier point and not listed are restored first); chains are warm started; a failed
point is a falsy `pwlsim.SweepFailure`. `workers=1` runs in the calling process; `mode='process'` spawns workers (functions must be
importable; guard the entry point), `'thread'` shares one C++ cache. `pwlx.sweep`: `Parameter` / `ParameterSpace`, a solver `solve(point)`
returning `{'result':..., 'quantities': {...}}`, studies (`sweep_1d`, `map_2d`, `monte_carlo`, `corner_search`, ...), `SweepRunner` with
warm starts, mode-boundary bracketing and a SQLite `ResultStore` (resume, CSV). `pwlx.stats`: `PeriodicModel` from a `Parameters` object, a
builder returning a `Simulator` for absolute values and named measures (`Result -> number`); `sensitivities` (fixed-point tangent with event
saltation), `curvatures`, `propagate` (quadratic surrogate under `Tolerances`), sampling, estimators, extrema, continuation and tuning.

```python
results = P.sweep(build_buck, [{"RL": r} for r in (8.0, 4.0, 2.0, 1.0)], workers=1, measure=measure_vout)
s = sensitivities(model)                               # s.dvalue[i, j] = d measure_i / d parameter_j
budget = propagate(s.point, s.value, s.dvalue, Tolerances([Uniform(2.97, 3.03), Uniform(499.9, 500.1)]))
```

## 18. Performance (`examples/guide_performance.py`)

Cost in order: **configurations** (the first call builds per configuration met its reduced network, exponentials (0.5 to 2 MB at 20
to 35 states) and factorizations; count `sim.stats['n_alg']`); **events** (about 0.5 ms each; `info['events_per_period']`);
**records** (`nsamp` costs time and memory; `record=False`, `'lazy'`; a `Result` keeps its circuit, pieces, samples and the
`Simulator`: extract numbers, drop it); **cold starts** (a warm start usually needs one iteration). Reuse one `Simulator` per circuit
structure and change values only: a changed `V` / `I` or controlled-source offset keeps every cache, any passive, switch or diode
change rebuilds at the next call. Budgets `cache_mb` (384; C++ caps its propagator cache at `cpp_cache_mb` = 192) and `alg_mb` (256); a
cache smaller than one orbit's configurations thrashes; plan up to about 1 GB per process; `sim.clear_cache()` releases it. C++ is
faster; Python is the reference for debugging. Benchmarks: `python -B -m tools.bench list | run | gate | pair` (`tools/bench.py`).

## 19. Environment switches and module constants

Read at import: `PWLSIM_BACKEND`, `PWLX_NATIVE`, `PWLSIM_PRECISION` (11), `PWLSIM_EXTRAS`, `PWLSIM_EXACT_PEAKS`, `PWLSIM_REFINE_MOMENTS`,
`PWLSIM_REFINE_SAMPLES` (9), `PWLSIM_CACHE_MB`, `PWLSIM_CPP_CACHE_MB`, `PWLSIM_ALG_MB`, `PWLSIM_MAX_EVENTS_PERIOD` (20000, `0` = no limit),
`PWLSIM_REC_STEPS_MAX`, `PWLSIM_PIECE_STEPS_FULL`, `PWLSIM_BLAS_LIB`, `PWLSIM_CORE_LIB`; tool locations `PWLSIM_TOOLS_CONFIG`, `NGSPICE_EXE`,
`SIMPLIS_EXE`, `PLECS_RPC`, `PLECS_SERVER_EXE`. The opt-in switches that change only how a result is computed are in `README.md`.
`pwlsim.TOL_EVENT_ABS` (`1e-12` s), `TOL_EVENT_REL` (`1e-9`) may be assigned (effect at the next solve); `INF`, `PACKAGE_VERSION`,
`PWLSIM_VERSION`, `BLAS_INFO` raise `AttributeError` on assignment.
