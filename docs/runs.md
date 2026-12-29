# Runs: Simulator, transient, periodic steady state, performance

Examples: `examples/guide_runs.py`, `examples/guide_performance.py`. Conventions and the precision modes: [start.md](start.md).

## Transient runs

`sim.transient(t_end, x0=None, t0=None, ...)` from `t0` (0 if not given): `x0` a vector in `sim.state_names` order or `{state name: value}` (others take element initial
conditions). `nsamp` is samples **per period `T`** (`nsamp (t_end - t0) / T` samples at `t0 + k T / nsamp`; the end is not a sample).
`record=False` returns the raw run dict (`'lazy'` is accepted for `True`). `gv0`: gate vector at `t0+`, used as given (scheduled edges at
exactly `t0` not applied on top); `key0`: the configuration before those edges (with it the triggers are judged across the start, without it the
run starts afresh: `reference.md`, "Start of a run"); `pending0`: `[(t_rel, gate, value), ...]` relative to `t0`; `suppress0`: triggers that fired just before
`t0`. Ideal constraints can force a jump of a capacitor voltage or inductor current at the start or at a source step:
`res.info['start_jumps']`, `['start_jump_energy']`, `['source_jumps']` [J]. Assignable `Simulator` settings are listed under Interface; ranges:
`reference.md`.

A run goes on from the state of another one; both together are one long run:

```python
a = sim.transient(1e-3)
b = sim.transient(2e-3, start=a.end_state)
c = sim.transient(2e-3, start=a.end_state.replace(x={'L.i': 0.0}))
```

`end_state` is a `pwlsim.RunState`: time, state, configuration and gates before the changes due at that time, pending actions, triggers that fired,
guards that are armed or cross there, and of a run in more than binary64 the unrounded part of the state.
It prints readably, pickles, does not change (`replace` returns another one) and belongs to its circuit: a `Simulator` with other states, gates,
switches, diodes, segments or triggers refuses it by their names; element values may differ, and so may the laws of
time-varying sources, whose states have no names in it. An orbit has `end_state` and `start_state` (t = 0). A
source with a delay repeats over the whole orbit, but a run follows its law: from a state of the orbit at which it has not begun
(`start_state`, with a delay beyond the orbit `end_state` too) `transient`, `replay`, `period_map` and what is built on them raise `InputError` naming the source; go on from `end_state`, or from
`start_state.replace(t=...)` a whole number of orbit periods later. A start by numbers (`x0=orbit.x0`) cannot be recognised and leaves the
orbit without a message. `transient`, `replay`, `period_map`, `steady_state` and
`steady_state_autonomous` take `start=`; beside it `t0`, `x0`, `key0`, `gv0`, `pending0` and `suppress0` are refused. For a start stated by hand a
transient also gives the single values `final_key`, `final_gv` (the gates at `t_end+`, edges at exactly `t_end` applied), `final_pending`
(relative to `t_end`) and `final_suppress`.

`pwlx.control.transient_steps` and `pwlx.analysis.RunResult` chain such runs and change element values between them.

## Periodic steady state

### Driven orbits

`sim.steady_state(**kw)` runs `n_init` plain periods, then Newton on the period map with the exact monodromy, and returns a `Result` over
one orbit. Warm start from a neighbour: `start=res.start_state`, usually one iteration; `start=` the `end_state` of a run shoots from its phase
in the period. Arguments (full list: the `steady_state` row under Interface):

| Argument | Meaning |
|---|---|
| `tol=1e-9` | converged when the period residual `max_i abs(F_i) / scale_i` and the Newton correction are both `<= tol` |
| `max_transient=3000` | periods of plain evolution allowed in total |
| `record=False` | returns `(x0, key, info)` without a `Result` |
| `symmetry` | `True`: shoot over `T/2` (needs `set_symmetry`, see [Half-period symmetry](#half-period-symmetry)); `'fallback'`: full period if it does not hold |
| `origin='auto'` | start of the shooting interval; moved automatically when delayed actions straddle the period boundary |
| `nper` | base periods in the orbit; default the common period of schedule, clocks and sources; an explicit value must be a multiple of it |
| `orbit` | `'stable'`: only a stable, neutral or grazing orbit; `'any'`: the orbit reached whatever its stability |
| `route` | `'evolve'` (default with `orbit='stable'`) or `'newton'` (default with `'any'`), see [Which orbit](#which-orbit) |
| `homotopy` | element name or `dict(param, start, steps, target)`: continuation started when the direct solve fails (see Continuation and homotopy) |
| `attractor=True` | without `nper`, a circuit settling on a period-k pattern returns that orbit (see Subharmonics) |
| `aperiodic='refuse'` | `'hold'` holds aperiodic sources at their value at the orbit start |
| `snap` | `True` or `{'rtol': 1e-3, 'q_max': 10000}`: move a source period to the nearest `T p / q`; `info['snapped_sources']` |

### What the orbit means

`res.x0` is the state at the period start (registers after the writes there), `res.x1` at `T` (registers before them: the start state for
continuing the orbit or for `period_map`), `res.key_start` the configuration for `key0`, `res.span` is `nper T`; every
quantity of [results.md](results.md) refers to this orbit. Non-obvious `res.info` keys: `floquet` (`dict(mu_max, stability, mu_top, bound, held[, sides, probe])`,
`stability` `'stable'`, `'neutral'`, `'unstable'`, `'grazing'`); `nper`, `attractor` (period-k: `dict(kind='period-k', periods, base_nper,
left)`); `pending`, `gv0`, `suppress`, `origin_state` (discrete state for warm starts); `conserved*` (quantities held at their declared
value: isolated capacitor charge, inductor loops, ring registers); `stiffness`, `late_event` ([start.md](start.md#the-precision-setting)); `snapped_sources`; `held_sources` (`(name, why, time)`,
why `'aperiodic'`, `'idle_in_steady_state'`, `'settled'`); `start_jumps`, `start_jump_energy`, `source_jumps`; `iterations`, `residual`,
`error_estimate`, `history`, `configs`, `cpu_s`, `orbit_search`, `symmetry*`.

A Floquet multiplier of modulus `<= 1` is acceptable. Where the switching pattern changes at the orbit only one-sided multipliers exist and
the label is `'grazing'` unless both sides agree (`README.md`, "Periodic steady state: what `steady_state` returns").

### Continuation and homotopy

`pwlsim.continuation(sim, param, target, start=None, ...)` marches a parameter from a value where the orbit converges to `target`: each step
starts from the previous orbit with its comparators read on the circuit of the step, a failed step is halved, the last step is exactly `target`. `param`: an element name (`R`, `C`, `L`, `V`,
`I`) or a callable `setter(value)` (then `start` is required); `scale` `'log'`, `'lin'`, `'auto'`; `**kw` go to `steady_state`; `section=`
continues an autonomous orbit. The parameter stays at `target` on success and is restored on failure (`ConvergenceError` with the path).
`steady_state(homotopy='RL')` runs it with the present value as target and the other arguments of the solve when the direct solve fails: for voltage multipliers and rectifiers
with a large output capacitor at light load (a cold start can end in a basin where diodes stay reverse biased) and resonant converters near
a jump of the conduction pattern. `pwlsim.fha_initial_state` gives a start state from a first-harmonic solution ([results.md](results.md#phasor-analysis)).

### Which orbit

`route='evolve'` returns the orbit the circuit's own evolution from the start settles to (plain periods, with a local Newton attempt before
each block of 25); where several stable orbits coexist it is the one the transient reaches. `route='newton'` runs
a globalised Newton iteration; an unacceptable orbit it reaches is left along its growing direction; which stable orbit results follows
Newton's basin, not the transient's. `orbit='any'` returns an unstable orbit (boundary and saddle-node analysis). With no acceptable orbit
within `max_transient` periods `UnstableOrbitError` is raised, with `subharmonic = k` when the evolution approaches a period-k pattern.
`steady_start` (`'direct'`, `'settled'`) selects how route `'newton'` starts and which conserved quantities it holds.

### Subharmonics

A peak-current-mode buck above duty 0.5 has an unstable period-1 orbit: `steady_state()` returns the attractor (period 2, span `2 T`);
`orbit='any'` the unstable period-1 orbit (multiplier = ratio of falling to rising current slope, `(Vo + vf) / (Vin - Vo)`); `nper=1,
attractor=False` raises `UnstableOrbitError` (`err.subharmonic == 2`). `nper=k` solves a `k`-period orbit directly.

### Autonomous orbits

A circuit without time-based gating has a free period. `sim.steady_state_autonomous(section, ...)` solves the orbit on the Poincare section
that is the firing of the trigger `section`: the period starts right after it fired (action applied; with a delay, pending) and ends when it
fires again; `info['period']` equals `res.span`. `t_max` [s] limits one section-to-section run. No clocks and no periodic source allowed.
A `section` of a comparator that slides (it holds its input on the threshold by switching without end) raises `InputError` naming it: choose a trigger that
fires once per period. The firings are located to `bisect_rtol` of the scales of the states; where the orbit moves the states so little that this is more than 1e-6
of the period, `info['period_error']` is the relative error of the period, with a warning (`None` otherwise); a smaller `tol` reduces it. An
unstable orbit raises `UnstableOrbitError` unless `orbit='any'`. `continuation(..., section=name)` continues it. If a warm solve with
`n_init > 0` collapses the oscillation it is repeated once from `x0` without initial periods (`info['n_init_retry']`). Astable RC
oscillator, Schmitt thresholds as triggers on `v(a)` (constant initial gates `{"gc": 1, "gd": 0}`; the triggers take over):

```python
sim.add_trigger("hi_c", "v(a)", "gc", 0, direction=+1, const=-3.0)   # v(a) rises through 3 V: charge off
r = sim.steady_state_autonomous("hi_c", x0={"C1.v": 3.0}, tol=1e-11)
```

### Half-period symmetry

`sim.set_symmetry(pairs=(), nodes=(), negate=(), keep=(), check=True)` declares `x(T/2) = S x(0)` of a symmetric converter: `pairs` element
pairs exchanging roles after `T/2`, `nodes` node pairs exchanged by the mirror, `negate` / `keep` elements mapped onto themselves with
opposite / same sign. `steady_state(symmetry=True)` shoots over `T/2`; the map is checked functionally unless `check=False`;
`clear_symmetry()` removes it.

## Performance

Cost in order: **configurations** (the first call builds per configuration met its reduced network, exponentials (0.5 to 2 MB at 20
to 35 states) and factorizations; count `sim.stats['n_alg']`); **events** (about 0.5 ms each; `info['events_per_period']`);
**records** (`nsamp` costs time and memory; `record=False`; a `Result` keeps its circuit, pieces, samples and the
`Simulator`: extract numbers, drop it); **cold starts** (a warm start usually needs one iteration). Reuse one `Simulator` per circuit
structure and change values only: a changed `V` / `I` or controlled-source offset keeps every cache, any passive, switch or diode
change, and one of a trigger, a budget or a setting the configurations depend on (`precision`, `reduce`, `h_base`, `n_osc`, `levels`,
`chunk`), rebuilds at the next call. Budgets `cache_mb` (384; the propagator cache is capped at `cpp_cache_mb` = 192) and `alg_mb` (256); a
cache smaller than one orbit's configurations thrashes; plan up to about 1 GB per process; `sim.clear_cache()` releases it. Benchmarks: `python -B -m tools.bench list | run | gate | pair` (`tools/bench.py`).

## Interface

### Simulator

Constructor signature: [start.md](start.md#core-calls).
| Argument | Meaning | Range; error |
|---|---|---|
| `ckt` | circuit, kept by reference (later `set` edits are seen at the next call) | a `Circuit`, else `InputError` |
| `T` | period [s] of schedule, clocks and periodic sources | `> 0` |
| `gates` | `{gate: schedule}`; unknown gate: `InputError` | |
| `steps`, `h` | standard step `h = T / steps` (fixed at build so the exponential cache survives a change of `T`), or `h` [s] directly | integer `>= 1`; `None` or `> 0` |
| `n_osc` | steps per half period of an oscillatory mode that survives a step | `> 0` |
| `chunk`, `levels` | width of the step-power table; dyadic sub-step levels per configuration (time and memory, not the equations) | integers `>= 1` |
| `scan`, `hump` | event-search aids: dyadic scan of the first step; maxima of event functions between grid points | bool |
| `tol_event` | event tolerance [s] | `None` (`min(TOL_EVENT_ABS, TOL_EVENT_REL T)`) or `> 0` |
| `reduce` | reduce constrained configurations to minimal coordinates | bool |
| `cache_mb`, `alg_mb` | budgets [MB] of propagation data / algebraic structures; beyond them data is dropped and rebuilt with identical results | defaults `PWLSIM_CACHE_MB` (384), `PWLSIM_ALG_MB` (256) |
| `stamp_hook` | `f(net)` called after every compilation; may edit `net.G0`, `net.rowV0`, `net.el_kind` in place | callable or `None` |
| `precision` | `'required'`, `'fast'`, `'full'`; no default: the argument, else `PWLSIM_PRECISION`, else `InputError`; [start.md](start.md#the-precision-setting) | else `InputError` |

Read-only properties: `T`, `ckt`, `net`, `gates`, `g0`, `edges`, `h_base`, `steps`, `n_osc`, `chunk`, `levels`, `scan`,
`hump`, `reduce`, `tol_event`, `tol_t`, `state_names`, `state_kinds` (`'C'`, `'L'`, `'CQ'`, `'B'` block, `'G'` generator,
`'H'` register), `stats` (counters `n_alg`, `n_dyn`, `n_events`, `n_runs`, `t_alg`, `t_dyn`, `t_simulated`,
`start_jumps`, `drift_max`, `near_ideal`, `lcp`), `triggers`.

Settings assignable between calls (`sim.name = value`; a value the setting does not have raises `InputError` at its next use). On the
class (`pwlsim.Simulator.name = value`) they are the defaults of the simulators built from then on:

| Attribute | Default | Meaning |
|---|---|---|
| `precision` | the stated setting | arithmetic of stiff configurations |
| `cache_mb`, `alg_mb`, `cpp_cache_mb` | 384, 256, 192 | memory budgets [MB] |
| `max_events`, `max_events_period` | 200000, 20000 | state events per run / per period before `EventDensityError` (`0` = no limit) |
| `max_same`, `max_cascade` | 60, 20000 | re-entries of a configuration within one event cluster / events per cluster before `ChatteringError` |
| `bisect_rtol` | `1e-10` | relative state change ending event-time refinement; a steady-state solve uses `max(eps, min(bisect_rtol, tol))` |
| `loop_jump_rtol` | `1e-6` | capacitor-loop violations below this are projected, not raised |
| `near_ideal`, `start_fire` | `True`, `True` | arming of the current zero crossing of near-ideal conducting diodes; a diode event function beyond the unarmed threshold at an interval start fires |
| `steady_start`, `n_settle` | `'direct'`, 25 | start mode of `route='newton'` (`'direct'` or `'settled'`); periods of the settling phase |
| `rec_steps_max` | 20000 | a recorded interval is split after this many standard steps (`0` = never) |
| `exact_peaks`, `refine_moments`, `refine_samples` | `True` | output extras (`set_extras`) |
| `track_gate_edits` | `False` | opt-in switch of `README.md` |
| `creep`, `creep_cap_s`, `creep_k`, `creep_ntarget`, `creep_log`, `creep_tag` | `'off'`, 0, 20, 5, `''`, `''` | creep stop of `continuation` (`README.md`) |

Methods:

| Signature | Meaning, returns, exceptions |
|---|---|
| `transient` (signature: [start.md](start.md#core-calls)) | `Result` (`record=True`) or the raw run dict (`False`: keys `end_state z x key key_start gv gv_next gv_end Jz t n_ev pending section_hit x_start dx jac_bad jac_nonsmooth suppress delayed start_jumps start_jump_energy stiffness source_jumps late_event rounding_event conserved_rounding`). `Result` extras: `end_state`, `final_key`, `final_gv`, `final_pending`, `final_suppress`. `InputError`: `t_end <= t0`, `x0` of wrong length or unknown state name, `nsamp` outside `1 .. 2^31 - 1` |
| `steady_state` (signature: [start.md](start.md#core-calls)) | periodic steady state; `args` / `kw` are `x0, key0, tol=1e-9, max_iter=300, n_init=3, nsamp=1000, record=True, verbose=False, jacobian='exact', max_transient=3000, gv0=None, pending0=None, symmetry=False, origin='auto', suppress0=None, nper=None, orbit='stable', route=None` (`nper=None`: the common period of schedule, sources and clocks) and, by name, `start=None` (a `RunState` in place of `x0, key0, gv0, pending0, suppress0, origin`), `attractor=True`, `aperiodic='refuse'`, `snap=None` (meanings: [Driven orbits](#driven-orbits)). `Result`, or `(x0, key, info)` when `record=False`. Raises `ConvergenceError` (`UnstableOrbitError`, `StructureError`), `QuasiPeriodicError`, `SymmetryError`, `InputError`, `SingularConfigError`, `ChatteringError` |
| `steady_state_autonomous(section, x0=None, gv0=None, t_max=None, tol=1e-09, max_iter=40, n_init=5, nsamp=1000, record=True, verbose=False, pending0=None, key0=None, suppress0=None, max_transient=3000, nper=1, start=None, orbit='stable', aperiodic='refuse')` | free-running orbit on the section of the trigger `section`; `aperiodic` `'refuse'` or `'hold'`; other keywords raise `TypeError`; a circuit with clocks raises `InputError` |
| `steady_state_continuation(param, target, **kw)` | `pwlsim.continuation(self, param, target, **kw)` |
| `add_trigger(name, expr, gate, value, direction=1, delay=0.0, const=0.0)` | `direction` `+1`, `-1`, `0`; returns the trigger; the configurations are built again; `InputError` for an unknown gate or one written by the discrete layer |
| `set_timing(T, gates=None)` | another period and schedule, keeping configuration data |
| `set_symmetry(pairs=(), nodes=(), negate=(), keep=(), check=True)`, `clear_symmetry()` | declare `x(T/2) = S x(0)`; returns the symmetry data dict; `PWLError` for an undetermined image |
| `period_map(x0=None, key0=None, jac=True, start=None)` | `start=res.start_state` (or `key0=res.key_start`) for the map of an orbit (without either a fresh start); the period begins at the time of `start`. `(x(T), exact monodromy dx(T)/dx(0) (None with jac=False), raw run dict of replay())` |
| `set_extras(profile=None, **switches)`, `extras()` | profile `'full'` or `'search'`; switches `exact_peaks`, `refine_moments`, `refine_samples`; `extras()` returns `{switch: bool}` |
| `cache_stats()`, `configuration_count()`, `clear_cache()` | residency and counters of the configuration cache; number of configurations; release all configuration data (results stay valid) |

Engine views (read-only; contracts in the docstrings, `tests/integration/test_views.py`, `test_replay_views.py`):

| Signature | Returns |
|---|---|
| `configuration(key)` | read-only `ConfigurationView` of a physical configuration key |
| `consistent_key(z, key)` | consistent key at `z = [x; u]` starting from `key` (instantaneous complementarity solver); `PWLError` (`NonUniqueConfigError`) when none |
| `event_label(kind, element)` | `(event kind name, element name)` of a guard id |
| `gate_edges(t0, t1)`, `gate_edges_at(t)` | scheduled gate changes strictly inside `(t0, t1)` as `[(t, [(gate index, value), ...]), ...]`; at the instant `t` (mod `T`, within `1e-12 T`) as `[(gate index, value), ...]` |
| `pending_actions(pending)`, `suppressed_guards(names)` | `[(t, gate index, value)]` sorted by `t` (`InputError` for an unknown gate); trigger names to `frozenset` of guard ids |
| `replay(x0=None, t0=None, t1=None, key0=None, jac=False, gv0=None, pending0=None, suppress0=None, section=None, nsec=1, start=None)` | advance without recording (times of `pending0` on the run's clock; `section`: a trigger's name or index): raw run dict (`end_state x z t key key_start gv Jz x_start dx jac_bad n_ev pending delayed suppress section_hit start_jumps start_jump_energy stiffness source_jumps late_event rounding_event conserved_rounding`) |
| `source_vector()` | copy of the source vector `u` of the live circuit; `1.0` at the constant column |

### continuation

`continuation(sim, param, target, start=None, x0=None, key0=None, steps=None, scale='auto', max_halvings=10, record=True,
verbose=False, section=None, **kw)`: see Continuation and homotopy. `Result` or `(x0, key, info)`; `info['continuation']` lists
`dict(value, ok, iterations, cpu, error)` per step. `ConvergenceError` on failure (parameter restored); `InputError`
is re-raised at once.

### Engine helpers and constants

| Name | Meaning |
|---|---|
| `set_phase_hook(hook)` | `hook(name)` called with `'cold'` / `'warm'` at the start of the outermost steady-state solve, `'homotopy'` at `continuation`, and with the previous phase at the end; returns the hook it replaces; never affects a solve |
| `TOL_EVENT_ABS = 1e-12`, `TOL_EVENT_REL = 1e-9` | event tolerance constants, assignable; effect at the next solve |
