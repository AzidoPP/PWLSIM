# Interface: pwlsim and pwlx

Every public name of `pwlsim` and `pwlx.netlist` with its exact signature, as tables (meaning, units, admissible range,
defaults, return value, exceptions, backend differences). The helper layers (`pwlx.analysis` ... `pwlx.simplis_bridge`)
are listed by name only. Tasks and examples: [`guide.md`](guide.md); algorithms, constants,
limits: [`reference.md`](reference.md). Conventions (SI units, ground, signs, outputs, expressions, time base) are those
of guide section 3.

Public: names in a package's `__all__` or in the `__init__` of a `pwlx` sub-package, or used as public API by an example
or test, or named in the docstring of a public name; class members without a leading underscore that belong to the
documented interface (including the read-only views named in `README.md`, "Public engine views for add-on modules").
Left out: underscore names, submodules (`pwlsim.integrate`, `.lcp`, `.mna`, ...), the settings machinery
(`Simulator.options`, `.timing`, `.compiled`, `.scales`, `.run_state`, `.interval_state`, `.symmetry_state`,
`.sweep_state`, `.instrument`, `.trigger_registry`), `pwlsim.RecorderInputs`, `pwlsim.restore_recorded_circuit`, and
helpers imported from numpy and the standard library.

Conventions of this file: "required" = no default; "keyword" = keyword-only. Invalid arguments raise `pwlsim.InputError`
(a `PWLError` and a `ValueError`; message `'<owner>: <parameter> = <value> <reason>'`) before anything is solved,
identically on both backends; failed solves raise the other `PWLError` classes. Not `PWLError`: `ValueError` for an
unknown backend name, `AttributeError` for an assignment to a fixed module constant. Unless stated, both backends give
the same discrete outcomes (switching sequences, event counts, error classes) and values equal to round-off; their
result classes differ in name (`pwlsim._cpp_backend.CppResult`, `pwlsim.Result`) but not in public members.

## pwlsim

`import pwlsim as P`: the 36 names of `__all__`, waveform laws, four further exception classes, event-kind constants,
discrete-layer helpers, engine views.

### Circuit

```python
class Circuit(title='')
```

Every element method adds one element and returns its name (`mosfet` returns a dict); names are unique. A `Simulator`
recompiles at its next call after a structural edit and keeps its caches after a source-value edit.

| Member | Meaning |
|---|---|
| `title`; `version`, `src_version` | free text; counters of structural / source-value edits |
| `__getitem__(name)`, `__contains__(name)` | the element (`.kind`, `.name`, `.val`, `.p`); `KeyError` if unknown |
| `elements`; `blocks`, `carriers`, `discrete` | network elements (those with terminals, `XF`, `K`); lists of signal-domain blocks, carriers, and clocks / sampled blocks / logic nodes / comparators |
| `summary()`; `compilation_inputs()` | one text line per element; `(version, elements, read-only name index)` |

#### Network elements

| Signature | Meaning, units | `InputError` when |
|---|---|---|
| `R(name, n1, n2, R)` | ohm | `R < 0` or NaN (`inf` allowed) |
| `C(name, n1, n2, C, v0=0.0)` | F; `v0 = v(n1) - v(n2)` at `t = 0` | `C <= 0`, `v0` not finite |
| `L(name, n1, n2, L, i0=0.0)` | H; `i0` from `n1` to `n2` at `t = 0` | `L <= 0` or infinite |
| `K(name, lnames, Lmatrix)` | coupled group: names of the `L` elements and their full inductance matrix [H], replacing the `L` values | wrong shape, not finite; asymmetric (relative `1e-12`) or not positive definite at compile |
| `CQ(name, n1, n2, qv, v0=0.0)` | `qv = [(v_k, q_k), ...]` [V, C] | fewer than 2 points, not strictly increasing in `v` and `q`, not through the origin |
| `XF(name, windings)` | `windings = [(n1, n2, N), ...]`; outputs `X.w<k>.v`, `X.w<k>.i` | fewer than 2 windings, `N` not finite or zero |
| `V(name, np_, nm, value)`, `I(name, np_, nm, value)` | `value`: number or `Waveform`; `I`: from `np_` through the source to `nm` | not finite |
| `E(name, np_, nm, control)`, `G(name, np_, nm, control)` | `v(np_) - v(nm) = control`; `G`: current `np_` to `nm` | invalid control form; a control output that does not exist raises `PWLError` at `Simulator` build |
| `H(name, np_, nm, sensor, gain)`, `F(name, np_, nm, sensor, gain)` | `v(np_) - v(nm) = gain * i(sensor)` (`gain` ohm); current `gain * i(sensor)` (dimensionless) | `gain` not finite |
| `SW(name, n1, n2, ron, roff, gate=None)` | ohm; `gate` bit name (default `name`) | `ron < 0`, `roff < 0`, NaN |
| `D(name, a, k, vf, ron, roff, tau=None, q0=0.0)` | `vf` V, `ron`, `roff` ohm, `tau` s, `q0` C | `ron < 0` or infinite, `roff <= ron`, `vf` not finite, `tau <= 0`, `q0` not finite |
| `mosfet(name, d, s, gate, ron, coss, body, roff)` | returns `{'sw': name, 'bd': name + '.bd', 'coss': name + '.coss'}` (keys of the parts created); `coss`: float F, list of `(v, q)`, `dict(v=[...], c=[...])` or `None`; `body`: `dict(vf, ron, roff[, tau])` or `None`; no defaults | `body` lacks `vf`, `ron` or `roff`; the parameters of `SW`, `D`, `C`, `CQ` |
| `PWLR(name, p, n, v_pts, i_pts)` | current `i(v)` from `p` to `n`; output `name.i` | `i` not strictly increasing with `v` |
| `LQ(name, p, n, i_pts, flux_pts, i0=0.0)` | flux `lambda(i)` through the points; outputs `name.i`, `name.flux.q` | as `CQ` |
| `Carrier(name, waveform)` | terminal-less signal, output `name` | `waveform` is not a `Waveform` |

#### Blocks (no terminals)

| Signature | Meaning, ranges |
|---|---|
| `LTI(name, inputs, A, B, C, D=None, x0=None)` | `x' = A x + B u`, `y = C x + D u`; `inputs` list of expressions (a str or dict is one input); `A` n x n, `B` n x m, `C` p x n, `D` p x m; outputs `name.y<k>`, states `name.x<k>` (kind `'B'`); `n = 0` static gain; at least one input and output |
| `TF(name, input, num, den, x0=None)` | descending powers of `s`, `deg num <= deg den`, `den` not zero; output `name.y0`; `x0` is the state of the unscaled controllable canonical form |
| `Integrator(name, input, gain=1.0, x0=0.0, lower=-inf, upper=inf)` | output `name.y0`, state `name.x0`; a finite limit makes it a clamped integrator (mode block: stops at a limit while the input pushes into it); `lower < upper`, `x0` inside |
| `RateLimiter(name, input, rise, fall, y0=0.0)` | `-fall <= dy/dt <= rise`, both `> 0` [input units / s]; output `name.y0`, state `name.x0` |
| `Limiter(name, input, lower, upper)` | `lower < upper`; output `name.y0` |
| `PWLMap(name, input, xs, ys)` | `xs` strictly increasing, end slopes continue; a segment narrower than `1e-9` of the span is refused; output `name.y0` |

#### Discrete layer

`edge` is `'rise'`, `'fall'` or `'both'`; `delay >= 0` [s]; `init` is `0` or `1`. Bits and registers are read by
expressions as output names.

| Signature | Ranges, outputs |
|---|---|
| `Clock(name, period, offset=0.0, duty=0.5)` | `period > 0`, `0 < duty < 1`; high on `[offset + k period, ... + duty period)` |
| `Comparator(name, plus, minus=None, hysteresis=0.0, init=0, delay=0.0)` | `plus`, `minus` expressions or numbers; `hysteresis >= 0` |
| `Logic(name, op, inputs, delay=0.0, inertial=False, table=None)` | `op` in `buf not and or nand nor xor xnor mux lut`; `buf`, `not` one input, `mux` three `[select, in0, in1]`, `lut` at most six with `len(table) == 2**k`; `inertial` needs `delay > 0` and absorbs shorter pulses |
| `FlipFlop(name, kind, clock, d=None, j=None, k=None, t=None, s=None, r=None, set=None, reset=None, edge='rise', init=0, delay=0.0)` | `kind` in `d jk t sr`; the data inputs of the kind are required |
| `Latch(name, set, reset, dominant='reset', init=0, delay=0.0)` | `dominant` `'set'` or `'reset'` |
| `Counter(name, clock, bits, modulus=None, down=False, reset=None, edge='rise', init=0)` | `1 <= bits <= 30`, `1 <= modulus <= 2**bits`, `0 <= init < modulus`; outputs `name.b0` (LSB) .. |
| `OneShot(name, trigger, width, edge='rise', retrigger=False)` | `width > 0` |
| `DeadTime(name, input, delay)` | creates `name.dh`, `name.n`, `name.dl`, `name.hi`, `name.lo` (complementary `hi`, `lo`); `delay > 0` |
| `LogicSource(name, np_, nm, bit, vol, voh, rout=0.0)` | `voh` for bit 1, `vol` for 0, behind `rout >= 0` ohm |
| `DiscreteLTI(name, inputs, Ad, Bd, Cd, Dd=None, clock=None, edge='rise', x0=None, y0=None, delay=0.0)` | `clock` required; registers `name.x<k>`, `name.y<k>` |
| `DiscreteTF(name, input, num, den, clock, edge='rise', x0=None, y0=0.0, variable='z', delay=0.0)` | `variable` `'z'` or `'z^-1'`; proper |
| `ZOH(name, input, clock, edge='rise', y0=0.0, delay=0.0)`, `UnitDelay(name, input, clock, k=1, edge='rise', y0=0.0)`, `FIR(name, input, clock, taps, edge='rise', delay=0.0)`, `MovingAverage(name, input, clock, n, edge='rise', delay=0.0)` | output `name.y0`; `k >= 1`, `n >= 1`, `taps` non-empty |
| `Quantizer(name, input, clock, step, lower=-inf, upper=inf, offset=0.0, rounding='round', output='value', edge='rise', y0=0.0, delay=0.0)` | `step > 0`; `rounding` `'round'` or `'floor'`; `output` `'value'` or `'code'` |
| `ADC(name, input, clock, bits, lower, upper, output='code', edge='rise', delay=0.0, y0=0.0)` | `1 <= bits <= 62`, `lower < upper` |
| `DiscretePID(name, input, clock, ts, kp, ki=0.0, kd=0.0, lower=-inf, upper=inf, antiwindup='clamp', kt=None, integrator='backward', edge='rise', i0=0.0, y0=0.0, delay=0.0)` | `ts > 0`; `antiwindup` `'clamp'` `'track'` `'none'`; `integrator` `'backward'` `'forward'` `'tustin'`; registers `name.x0`, `name.x1`, output `name.y0` |
| `Reset(name, block, clock, value=0.0, state=0, edge='rise')` | writes `value` into state index `state >= 0` of `block` |

#### Edits and helpers

- `set(name, value=None, **params)`: `V`, `I`, `Carrier`: number or law (no rebuild when the generator structure is
  unchanged). `E`, `G`: `value` is the constant offset; `control=` replaces the control (rebuild). `SW`, `D`: keywords
  only (`ron`, `roff`, `vf`, `tau`, `gate`, `q0`). `R`, `C`, `L`: `value`, with `v0` / `i0` keywords. `CQ`: `value` is
  another `qv` table. `K`: `value` another matrix (re-checked), `lnames` another group. Blocks, `CLK`, `CMP`, `LOG`,
  `SMP` are not editable; unknown element or parameter: `InputError`.
- `pwlsim.qv_from_cv(v, c)` -> list of `(v, q)`: `v` increasing `>= 0`, `c` capacitances [F]; `q(0) = 0`, trapezoidal
  (charge-exact at the breakpoints).

### Gate schedules

A schedule value is `{gate: 0 | 1 | [(t_on, t_off), ...]}` (semantics: guide 6). `T`, `dead`, `phase`, `shift` in seconds.

| Function | Returns |
|---|---|
| `pwm(T, duty, dead=0.0, phase=0.0, hi='g1', lo='g2')` | `{hi: [(phase + dead, phase + duty T)], lo: [(phase + duty T + dead, phase + T)]}`; an empty interval gives the constant `0`; `hi=None` or `lo=None` omits a gate |
| `halfbridge(T, duty=0.5, dead=0.0, phase=0.0, names=('g1', 'g2'))` | `pwm` with `names` |
| `fullbridge(T, duty=0.5, dead=0.0, shift=0.0, names=('g1', 'g2', 'g3', 'g4'))` | leg A at phase 0, leg B at phase `T/2 - shift` (`shift > 0`: phase-shift modulation) |
| `pushpull(T, duty=0.5, dead=0.0, names=('g1', 'g2'))` | `names[0]` on `[dead, duty T)`, `names[1]` on `[T/2 + dead, T/2 + duty T)`; `InputError` for `duty > 0.5` |

### Waveform laws

`Waveform(gens=(), offset=0.0, label='', idle_in_steady_state=False, info=None)` is the base class of the laws below.
Members: `value(t)` (exact, right limit at a knot), `is_dc`, `structure()`, `periods()`, `idle(flag=True)` (same law with
`idle_in_steady_state` set), `with_periods(mapping)`, `phased()` (established repeating law). Operators: `law + law`,
`law - law`, `k * law`, `law + number`. `idle_in_steady_state=True` holds the law at its `t = 0` value in a periodic steady
state.

| Constructor | Meaning |
|---|---|
| `Sine(amplitude, freq, offset=0.0, phase=0.0, delay=0.0, damping=0.0, idle_in_steady_state=False, before='offset')` | `offset + amplitude e^{-damping (t - delay)} sin(2 pi freq (t - delay) + phase)` for `t >= delay`; `phase` degrees; `damping` 1/s; before the delay the offset (`before='offset'`) or the initial phase value (`'phase'`) |
| `Cosine(amplitude, freq, offset=0.0, phase=0.0, delay=0.0, damping=0.0, idle_in_steady_state=False)` | `Sine` with `phase + 90` |
| `Pulse(v1, v2, delay=0.0, rise=0.0, fall=0.0, width=None, period=None, idle_in_steady_state=False)` | SPICE pulse; zero `rise`, `fall` are exact steps; `width=None` no fall; `period=None` one pulse |
| `Square(low, high, period, duty=0.5, delay=0.0, idle_in_steady_state=False)` | `high` for `duty period` |
| `Sawtooth(low, high, period, delay=0.0, idle_in_steady_state=False)`, `Triangle(low, high, period, duty=0.5, delay=0.0, idle_in_steady_state=False)` | ramp over each period with step back; `low` at the period start, `high` at `duty period` |
| `PWL(times, values, period=None, delay=0.0, idle_in_steady_state=False)`, `Table(times, values, period=None, delay=0.0, idle_in_steady_state=False)` | ends held; repeated times are a step; with `period`, `times[0] = 0`, `times[-1] <= period`, the table repeats |
| `Steps(times, values, initial=0.0, period=None, delay=0.0, idle_in_steady_state=False)` | piecewise constant |
| `PiecewisePoly(times, coeffs, period=None, delay=0.0, idle_in_steady_state=False)` | `coeffs[k] = [y, y', y'', y''']` at `times[k]` (order up to 3) |
| `Exp(v1, v2, td1=0.0, tau1=1.0, td2=None, tau2=None, idle_in_steady_state=False)` | SPICE `EXP` |
| `AM(offset, carrier_amp, mod_amp, fm, fc, delay=0.0, phase_m=0.0, phase_c=0.0, idle_in_steady_state=False)` | SPICE `AM` (three sines) |
| `FM(offset, amplitude, fc, fm, index, delay=0.0, phase_m=0.0, phase_c=0.0, rtol=1e-06, atol=0.0, order=3, span=None, idle_in_steady_state=False)` | SPICE `SFFM`, tabulated; periodic with period `q / fm` when `fc / fm = p / q`, else give `span=(t0, t1)` |
| `Tabulated(f, t0=0.0, t1=None, rtol=1e-06, atol=0.0, order=1, period=None, df=None, d2_bound=None, d4_bound=None, delay=0.0, max_segments=200000, idle_in_steady_state=False)` | tabulated with stated error control (`order` 1 piecewise linear, 3 cubic Hermite); `info['tabulation_error']` reports the largest sampled deviation, the segment count and, with a bound, `'guaranteed_bound'` |
| `Generator(S, c, w0, delay=0.0, period=None, idle_in_steady_state=False)`, `ExpPoly(blocks, c, w0, delay=0.0, period=None, idle_in_steady_state=False)` | exponential polynomial `w' = S w`, value `c . w` |

### Simulator

```python
class Simulator(ckt, T, gates=None, steps=200, h=None, n_osc=12, chunk=64, levels=50, scan=True, tol_event=None,
                reduce=True, hump=True, cache_mb=None, alg_mb=None, stamp_hook=None, backend=None, precision=None)
```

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
| `backend` | `'cpp'`, `'python'`, `'auto'`, `None` (process preference) | else `ValueError` |
| `precision` | `'required'`, `'fast'`, `'full'`, `None` (then `PWLSIM_PRECISION`, else `'required'`); guide 11 | else `InputError` |

Read-only properties: `T`, `ckt`, `net`, `gates`, `g0`, `edges`, `h_base`, `steps`, `n_osc`, `chunk`, `levels`, `scan`,
`hump`, `reduce`, `tol_event`, `tol_t`, `state_names`, `state_kinds` (`'C'`, `'L'`, `'CQ'`, `'B'` block, `'G'` generator,
`'H'` register), `stats` (counters `n_alg`, `n_dyn`, `n_events`, `n_runs`, `t_alg`, `t_dyn`, `t_simulated`,
`start_jumps`, `drift_max`, `near_ideal`, `lcp`), `triggers`, `resolution_policy`.

Settings assignable between calls (`sim.name = value`):

| Attribute | Default | Meaning |
|---|---|---|
| `precision` | `'required'` | arithmetic of stiff configurations |
| `cache_mb`, `alg_mb`, `cpp_cache_mb`, `chunk_max` | 384, 256, 192, 512 | memory budgets [MB]; largest chunk width |
| `max_events`, `max_events_period` | 200000, 20000 | state events per run / per period before `EventDensityError` (`0` = no limit) |
| `max_same`, `max_cascade` | 60, 20000 | re-entries of a configuration within one event cluster / events per cluster before `ChatteringError` |
| `bisect_rtol` | `1e-10` | relative state change ending event-time refinement; a steady-state solve uses `max(eps, min(bisect_rtol, tol))` |
| `loop_jump_rtol` | `1e-6` | capacitor-loop violations below this are projected, not raised |
| `near_ideal`, `start_fire` | `True`, `True` | arming of the current zero crossing of near-ideal conducting diodes; a diode event function beyond the unarmed threshold at an interval start fires |
| `steady_start`, `n_settle` | `'direct'`, 25 | start mode of `route='newton'` (`'direct'` or `'settled'`); periods of the settling phase |
| `rec_steps_max`, `piece_steps_full` | 20000, 2048 | a recorded interval is split after this many standard steps; a piece with more steps keeps N x N step sums (`0` = never) |
| `exact_peaks`, `refine_moments`, `refine_samples` | `True` | output extras (`set_extras`) |
| `lazy_powers`, `canonical_peaks`, `block_dynamics`, `event_search`, `lazy_recording`, `track_gate_edits` | off | opt-in switches of `README.md` |

Methods:

| Signature | Meaning, returns, exceptions |
|---|---|
| `transient(t_end, x0=None, t0=0.0, key0=None, record=True, nsamp=200, gv0=None, pending0=None, suppress0=None)` | guide 7. `Result` (`record=True`), `Result` with deferred integrals (`'lazy'`), or the raw run dict (`False`: keys `z x key key_start gv gv_next gv_end Jz t n_ev pending section_hit x_start dx jac_bad jac_nonsmooth suppress delayed start_jumps start_jump_energy stiffness source_jumps`). `Result` extras: `final_key`, `final_gv`, `final_pending`, `final_suppress`. `InputError`: `t_end <= t0`, `x0` of wrong length or unknown state name, `nsamp` outside `1 .. 2^31 - 1` |
| `steady_state(*args, homotopy=None, **kw)` | periodic steady state; `args` / `kw` are `x0, key0, tol=1e-9, max_iter=300, n_init=3, nsamp=1000, record=True, verbose=False, jacobian='exact', max_transient=3000, gv0=None, pending0=None, symmetry=False, origin='auto', suppress0=None, nper=1, orbit='stable', route=None` plus the wrapper arguments `attractor=True`, `aperiodic='refuse'`, `snap=None` (meanings: guide 8.1). `Result`, or `(x0, key, info)` when `record=False`. Raises `ConvergenceError` (`UnstableOrbitError`, `StructureError`), `QuasiPeriodicError`, `SymmetryError`, `InputError`, `SingularConfigError`, `ChatteringError` |
| `steady_state_autonomous(section, x0=None, gv0=None, t_max=None, tol=1e-09, max_iter=40, n_init=5, nsamp=1000, record=True, verbose=False, pending0=None, key0=None, suppress0=None, max_transient=3000, nper=1, **kw)` | free-running orbit on the section of the trigger `section`; `kw`: `aperiodic` (`'refuse'`, `'hold'`), `orbit`; other keywords raise `TypeError`; a circuit with clocks raises `InputError` |
| `steady_state_continuation(param, target, **kw)` | `pwlsim.continuation(self, param, target, **kw)` |
| `add_trigger(name, expr, gate, value, direction=1, delay=0.0, const=0.0)` | `direction` `+1`, `-1`, `0`; returns the trigger; clears caches; `InputError` for an unknown gate or one written by the discrete layer |
| `set_timing(T, gates=None)` | another period and schedule, keeping configuration data |
| `set_symmetry(pairs=(), nodes=(), negate=(), keep=(), check=True)`, `clear_symmetry()` | declare `x(T/2) = S x(0)`; returns the symmetry data dict; `PWLError` for an undetermined image |
| `period_map(x0, key0=None, jac=True)` | `(x(T), exact monodromy dx(T)/dx(0) (None with jac=False), raw run dict)` |
| `set_extras(profile=None, **switches)`, `extras()` | profile `'full'` or `'search'`; switches `exact_peaks`, `refine_moments`, `refine_samples`; `extras()` returns `{switch: bool}` |
| `backend_stats()` | `{'cpp': n, 'python': n, 'fallback': {reason: n}}` |
| `cache_stats()`, `configuration_count()`, `clear_cache()` | residency and counters of the configuration cache (fields count differently on the two backends); number of configurations; release all configuration data (results stay valid) |
| `event_search_counts()` | counters of the opt-in event search |

Engine views (read-only; contracts in the docstrings, `tests/integration/test_views.py`, `test_replay_views.py`):

| Signature | Returns |
|---|---|
| `configuration(key)` | read-only `ConfigurationView` of a physical configuration key |
| `consistent_key(z, key, forced=())` | consistent key at `z = [x; u]` starting from `key` (instantaneous complementarity solver); `PWLError` (`NonUniqueConfigError`) when none |
| `event_label(kind, element)` | `(event kind name, element name)` of a guard id |
| `gate_edges(t0, t1)`, `gate_edges_at(t)` | scheduled gate changes strictly inside `(t0, t1)` as `[(t, [(gate index, value), ...]), ...]`; at the instant `t` (mod `T`, within `1e-12 T`) as `[(gate index, value), ...]` |
| `pending_actions(pending)`, `suppressed_guards(names)` | `[(t, gate index, value)]` sorted by `t` (`InputError` for an unknown gate); trigger names to `frozenset` of guard ids |
| `replay(x0, t0, t1, key0=None, jac=False, gv0=None, pending0=None, suppress0=None, section=None, nsec=1)` | advance without recording: raw run dict (`x z t key key_start gv Jz x_start dx jac_bad n_ev pending delayed suppress section_hit start_jumps start_jump_energy stiffness`) |
| `source_vector()` | copy of the source vector `u` of the live circuit; `1.0` at the constant column |

### Result

Returned by `transient`, `steady_state`, `steady_state_autonomous`, `pwlx.netlist.simulate`, `pwlsim.continuation`.
Attributes: `kind` (`'transient'`, `'steady_state'`, `'autonomous'`), `t0`, `t1`, `span`, `T`, `x0`, `x1` (state vectors in
`sim.state_names` order), `u` (source vector at `t0`), `key0`, `key1`, `gv0`, `pieces` (exact intervals with `ta`, `tb`,
`aid`), `samples_raw`, `events`, `info` (keys: guide 8.2), `el_names`, `sw_names`, `sim`, `net`; steady states also
`key_start`; transients `final_key`, `final_gv`, `final_pending`, `final_suppress`. Every `expr` argument: an unknown
output name raises `InputError` that lists examples.

| Signature | Returns |
|---|---|
| `avg(expr)`, `rms(expr)`, `mean_square(expr)` | float, exact over the span |
| `integral(expr)`, `integral_sq(expr)`, `integral_prod(ea, eb)` | `int y dt`, `int y^2 dt`, `int ya yb dt` |
| `power(name)`, `energy(name)` | average power absorbed by element `name` (passive sign convention); `int v i dt` [J] |
| `stored_energy(z=None, which='end')` | J stored in the elements at the end or start (or at `z`) |
| `losses()` | `{name: W}` for every `R`, `SW`, `D` |
| `balance()` | dict `P_in`, `P_sink`, `P_diss`, `P_store`, `P_store_elements`, `residual`, `rel`, `tellegen`, `storage_check` (W; `rel` dimensionless); `P_in = P_sink + P_diss + dE/T` |
| `peak(expr, ncand=3, exact=None)` | dict `min`, `max`, `t_min`, `t_max`; `exact=False` uses the sampled method (default: the simulator's `exact_peaks`) |
| `extrema(expr)` | `(min, max)` |
| `value(expr, which='start')` | float at `t0+` (`'start'`) or `t1-` (`'end'`); else `InputError` |
| `fourier(expr, nmax, T=None, method='auto', info=False)` | complex `c_0 .. c_nmax`, `c_k = (1/T) int y e^{-jkwt} dt`; `T > 0` defaults to the span; `method` `'auto'`, `'resolvent'`, `'eform'`; `info=True` returns `(c, dict(eform, evaluations, error_bound, scale, parseval))` |
| `harmonic_rms(expr, nmax, method='auto')` | `[abs(dc), rms of harmonic 1, ...]` |
| `wave(expr, events=True)`, `samples(expr)` | `(t, y)`: uniform samples plus limits on both sides of every piece boundary; uniform samples only |
| `integral_wave(expr)` | `(t, y)`: exact cumulative integral at the uniform sample times |
| `flux(expr, turns=1.0, remove_mean=True)` | `(t, lambda)` [Wb] |
| `split(name)` | `{'on': {...}, 'off': {...}}` with `t`, `int_i`, `int_i2`, `int_vi`; `PWLError` if not a switch or diode |
| `switching(element)` | list of dicts `t`, `old`, `new`, `kind`, `v_before`, `i_before`, `v_after`, `i_after`, `didt_before`, `dvdt_before` (+ recovery keys); `PWLError` if not a switch or diode |
| `event_table(elements=None, kinds=None)` | `[(t, kind, changes, {element: (v_before, i_before, v_after, i_after, di/dt)})]` |
| `state(which='start')`; `state_at(piece, tau)` | `{state name: value}`; `z = [x; u]` at `piece.ta + tau`, `0 <= tau <= piece.tb - piece.ta` |
| `audit(rtol=1e-06)` | dict `ok`, `worst`, `v_excess`, `v_diode`, `v_t`, `i_negative`, `i_diode`, `i_t`, `reverse_charge`, `reverse_diode` |
| `output_coefficients(expr)`; `piece_configuration(piece)` | `(coefficient array, constant)`; `ConfigurationView` of the piece's configuration |
| `summary(exprs=())`; `code_stamp()`; `extras_in_force()` | text; identity string `pwlsim-exec:<hash>:<json>`; `{switch: bool}` under which the quantities are evaluated |

### ac_analysis and ACResult

```python
ac_analysis(ckt, freqs, drive=None, states=None, replace=None, bias=None, key=None, operating_point=None)
```

Arguments and the returned `ACResult`: guide 10. `freqs` scalar or array [Hz], `>= 0`. Raises `PWLError` when `states`,
`replace` or `bias` name an element of the wrong kind or the same element twice, for a switching orbit as
`operating_point`, a pole at `f = 0` that the drive excites, a pencil singular at a requested frequency, and sampled
blocks. Python layers only (the backend enters through the operating point).

`ACResult`: `f`, `value(expr)`, `v(node)`, `vel(name)`, `i(name)`, `state(name)`, `power(name)` (`Re(V I*) / 2`),
`zin(source)`, `transfer(expr, source)`, `configuration`, `floating`, `work`; all return complex arrays over `f` (`power`
real).

`cq_capacitance(qv, v, kind='small')` -> F: `'small'` incremental `dq/dv` (mean of the two slopes at a breakpoint),
`'charge'` `Q(v)/v`, `'energy'` `2 E(v) / v^2`. `fha_initial_state(sim, freq, drive, states=None, replace=None,
bias=None, dc=None)` -> `{state name: value}`.

### continuation and sweeps

`continuation(sim, param, target, start=None, x0=None, key0=None, steps=None, scale='auto', max_halvings=10, record=True,
verbose=False, section=None, **kw)`: guide 8.3. `Result` or `(x0, key, info)`; `info['continuation']` lists
`dict(value, ok, iterations, cpu, error)` per step. `ConvergenceError` on failure (parameter restored); `InputError`
is re-raised at once.

`SweepPool(build, workers=2, solve=None, measure=None, start_method='spawn', mode='process')` keeps one `Simulator` per
worker; `mode` `'process'`, `'thread'` (shared C++ cache), `'auto'`; `workers == 1` runs in the calling process; context
manager. `map(points, groups=None, warm=True, chunk=None, info=False)` returns results in point order (`info=True`: also
per-point dicts `pid`, `cpu_s`, `configs_built`, `cache`, `t_build`, `worker_points`); `warm` `True`, `'carry'` or `False`;
`close(cancel=False)`. `build`, `solve`, `measure` are callables, `(path, name)` or `'path.py:name'`.
`sweep(build, points, workers=2, solve=None, measure=None, groups=None, warm=True, chunk=None, info=False,
start_method='spawn', mode='process')` is the one-shot form; `measure(result, point)` returns the stored dict; a point of
the default solve: `{element: value | {param: value}, 'T': period, 'gates': schedule or callable(T), 'kw': {steady_state
arguments}}`. `SweepFailure(index, point, error, message, traceback='')`: falsy placeholder of a failed point.

### Exceptions

```text
PWLError(Exception)
InputError(PWLError, ValueError)
  QuasiPeriodicError(InputError)           ratios
  LogicLoopError(InputError)               nodes; defined in pwlsim.discrete, exported as pwlsim.LogicLoopError
SingularConfigError(PWLError)
ChatteringError(PWLError)
  EventDensityError(ChatteringError)       events, periods, limit, top
ConsistencyError(PWLError)                 diodes, key, idx
  NonUniqueConfigError(ConsistencyError)
ConvergenceError(PWLError)                 engine_errors, last_engine_error, subharmonic
  UnstableOrbitError(ConvergenceError)     unstable, periods, attractor
  StructureError(ConvergenceError)         structures, cycle
SymmetryError(PWLError)
```

Meanings and responses: guide 12.

### Process-level functions and constants

| Name | Meaning |
|---|---|
| `set_backend(name)`, `get_backend()`, `cpp_available()` | preference (`'auto'`, `'cpp'`, `'python'`; else `ValueError`); the preference in force; whether the C++ core loads |
| `blas_check(fix=True)`, `BLAS_INFO` | dict `lib`, `threads`, `numpy_preloaded`, `env`, `thread_symbol`, `ok`; `fix` limits OpenBLAS to one thread and warns once; `BLAS_INFO` is the dict taken at import |
| `set_phase_hook(hook)` | `hook(name)` called with `'cold'` / `'warm'` at the start of the outermost steady-state solve, `'homotopy'` at `continuation`, and with the previous phase at the end; returns the hook it replaces; never affects a solve |
| `register_stamp_switch(name, environment, default='off')` | state a switch of a user library in every execution stamp; `ValueError` for a conflicting definition |
| `expm_e(M, tau, levels=0, theta=0.25)` | `e^{M tau} - I` by Taylor expansion at `tau 2^-s` and doublings; `levels > 0`: the stack of `tau 2^-j`; accepts complex and stacked matrices |
| `TOL_EVENT_ABS = 1e-12`, `TOL_EVENT_REL = 1e-9` | event tolerance constants, assignable; effect at the next solve |
| `INF`, `__version__`, `PACKAGE_VERSION`, `PWLSIM_VERSION` | `math.inf`, version strings (not assignable) |
| `EV_DON`=0, `EV_QOFF`=1, `EV_DOFF`=2, `EV_IRR`=3, `EV_CQUP`=4, `EV_CQDN`=5, `EV_TRIG`=6, `EV_HOLD`=7, `EV_RELEASE`=8, `EV_SLEW`=9, `EV_TRACK`=10 | guard kinds: diode on, off at `q = 0`, off at `i = 0`, current zero while recovering, CQ segment up / down, trigger, integrator at limit / released, rate limit, rate limiter tracking |
| `ztf_realisation(num, den)`, `zinv_to_z(b, a)`, `integrator_tf(form, ts, gain=1.0)`, `differentiator_tf(form, ts, gain=1.0)` | z-domain helpers: controllable canonical `(Ad, Bd, Cd, Dd)`; descending-power coefficients from `z^-1` coefficients; `(num, den)` of a discrete integrator / differentiator (`form` `'forward'`, `'backward'`, `'tustin'`) |
| `reduction_blocks(net, G, key)` | structural part of the index reduction of the MNA matrix `G` of configuration `key`: per loop / cut-set group a block `[kind, row indices, left null basis on those rows, the same basis on all rows, free directions, pivot order]`, kind `'loop'`, `'cut'`, `'mixed'` |
| `pwlsim.provenance.execution_stamp(simulator=None, options=None, backend=None, extras=None)`, `stamp_switches()`, `python_layers_digest()` | stamp string; switches in force as `(name, environment variable, default)`; digest of the Python layers |

## pwlx.netlist

`import pwlx.netlist as N`: the 32 names of `__all__`; heavy modules (solvers, writers) load on first use. Dialect: guide 13.

| Signature | Notes | Returns | Raises |
|---|---|---|---|
| `parse(text, filename='<string>')` | | `Document(cards, file)`, immutable syntax tree | `NetlistSyntaxError` |
| `load(path)` | UTF-8, BOM allowed; `.include` and `.lib "path" section` expanded relative to the including file | `Document` | `ElaborationError` (unreadable file, include cycle, nesting over 64, library section not found exactly once), `NetlistSyntaxError` |
| `elaborate(document, parameters=None)` | `{name: value}` overrides `.param`; every name must be declared | `Deck(title, elements, period, gates, analysis, measures, parameters, pos)` | `ElaborationError`, `TopologyError` |
| `simulate(deck, *, nsamp=None)` | `nsamp` positive integer: uniform samples per reference period (default 1000 `.steady`, 200 `.tran`); tabulated laws reported in `result.info['tabulation']` | `pwlsim.Result` (`.tran`, `.steady`) or `pwlsim.ACResult` (`.ac`) | `ElaborationError` (no analysis, empty circuit, bad `nsamp`, mode block with `.ac`), `QuasiPeriodicError`, engine errors |
| `simulator(deck, **options)` | `options`: `Simulator` arguments (`precision=`, `backend=`, ...) | configured `pwlsim.Simulator` (sensed switches start from the gate state consistent with their hysteresis) | `ElaborationError` |
| `to_circuit(deck)` | every card except sensed switches; timing in `deck.period`, `deck.gates` | `pwlsim.Circuit` | `ElaborationError` |
| `measurements(deck, result)` | time-domain `Result` of the deck | `{measure name: float}` | `ElaborationError` for an AC result |
| `sweep_points(document, parameters=None)` | first `.step` is the outermost loop | iterator of absolute parameter dicts | `ElaborationError` (undeclared or duplicate step parameter) |
| `run(document, *, parameters=None, nsamp=None)` | solved in the calling process | list of `OperatingPoint(parameters, result, measures)` or `pwlsim.SweepFailure`, one per point | |
| `write(value, *, period=None, gates=None, tran_stop=None)` | `value`: `Deck` or `Circuit`; `period`, `gates` for a `Circuit` steady state; `tran_stop` [s] target transient | canonical deck text | `ExportError` |
| `write_ngspice(value, *, period=None, gates=None, tran_stop=None, clock_edge_fraction=2e-05, explicit_until=None)` | `clock_edge_fraction`: ramp width of an instantaneous edge as a fraction of the period; `explicit_until` [s]: write every repeating `PWL` as an explicit table up to that time | ngspice deck text | `ExportError` (guide 13.2) |
| `write_simplis(value, *, period=None, gates=None, tran_stop=None, r_min=1e-06)` | `r_min` [ohm] written for `ron = 0` | SIMPLIS deck text | `ExportError` |
| `write_frequency_decks(deck, writer)` | `writer`: `write_ngspice` or `write_simplis` | iterator of `(frequency [Hz], deck text)` in original order, repeats kept | `ExportError` |
| `read_simplis(text, filename='<string>', *, strict=False)`, `parse_simplis(...)` (same function) | `strict=True` raises on the first unsupported card, else skipped and listed in a `UserWarning` | `Deck` | `NetlistError` |
| `parse_expression(text, filename='<expression>')` | deck-language expression | `Expr` tree | `NetlistSyntaxError` |
| `evaluate(expr, lookup=None)` | `lookup`: mapping or resolver of parameter names; no Python code is executed | float | `ElaborationError` |
| `parse_sxsch(text, *, path='<string>')`, `read_sxsch(path)` | SIMetrix schematic text / file | `SXDocument(path, symbols, instances, wires, simulator_text, metadata)`; methods `symbol_for(instance)`, `resolved_netnames(instance)`, `connectivity()` -> `SXConnectivity(floating_pins, unknown_symbols, pin_count_mismatches, unnamed_wires)` (`.ok`), `cards()` (deck cards as text), `unsupported_instances()` | |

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

**Helper layers (`pwlx.analysis` to `pwlx.simplis_bridge`): their signatures and docstrings are read from the code (`help(name)`, `inspect.signature`) and are the specification. Below they are listed by name, with notes for behaviour that is not evident.**

## pwlx.analysis

One-call analyses and their result types. `system` is a `pwlsim.Circuit` (wrapped in a `Simulator` built with
`period=`, `gates=`, `simulator_options=`; no period means one second), a `pwlsim.Simulator` (used as it is; `period`,
`gates`, `simulator_options` ignored) or an object with a `ckt` attribute that is a `Circuit`; anything else raises
`TypeError`. A netlist `Deck` is accepted by `dc_operating_point`, `transient`, `periodic`, `ac_dc`, which run
`pwlx.netlist` on it and ignore most other keywords (`dc_sweep`, `time_fra` take no deck). A *measure* is an expression
string (read with `Result.avg`) or a callable of the result, given as `{name: measure}`. Result wrappers delegate the
attributes they do not define to the wrapped `pwlsim` result. `pwlx.analysis.measure` is the function, not the submodule.
Waveform measures take `data`: a `pwlsim.Result` or `AnalysisResult` with `expr`, a `RunResult`, a mapping with
`"time"` and `"value"`, or a `(time, values)` pair [s]; a `Result` with `expr` gives exact values where noted, every other
form is evaluated on the samples; `ValueError` for a missing `expr`, non-finite or decreasing time. Converter studies
change element values between runs and restore them afterwards; `start` is a result to continue from, `nsamp` samples
per period. 

**Result types.** AnalysisResult, RunResult, DCResult, DCSweepResult, ACResult, FRAResult, SweepResult,
  SteadyStateReport, FrequencyAnalysis, AveragedModel, Snapshot, PlanResult, PlanTest
**Analyses.** as_simulator, dc_operating_point (dc, operating_point), dc_sweep (sweep_dc), ac_dc (ac_analysis), ac
  (linear_ac), dc_ac, ac_periodic (small_signal), periodic (pop, steady_state), autonomous, transient
  (transient_analysis), quasiperiodic (quasi_periodic), time_fra
**Waveform measures.** measure, integral, average (mean), rms, peak (extrema), minimum, maximum, peak_to_peak (p2p),
  crossings, rise_time, fall_time, settling_time, overshoot, undershoot, delay, frequency, duty, fft, thd, energy,
  power, efficiency, evaluate
**Converter studies.** steady_state_report, startup, transient_from_orbit (transient_from_periodic), load_step,
  load_release, line_step, line_ramp, short_circuit, shutdown, long_transient, restart_from_snapshot, loop_gain,
  control_to_output, line_to_output, output_impedance, input_impedance, middlebrook_check, multi_tone, averaged_model
**Parameter studies and test plans.** multi_step, monte_carlo, parse_plan, run_plan

- `AnalysisResult`: `raw`, `scalars` ({measure: float}), `waveforms` ({str(expr): (t, y)}); `wave(expr)` falls back to `waveforms[expr]` (KeyError if absent), `summary()` to a text of `scalars`.
- `RunResult`: contiguous transient results in time order (ValueError if empty); `raw`/`final` = last; `t0`, `t1`, `span`, `events` over all; `wave` joins the results keeping from the second on only samples after the previous `t1`; `average`, `rms`: trapezoid of the joined waveform.
- `DCResult`: one entry per admissible switch assignment; `raw`/`result` = `solutions[selected]`; iteration gives `solutions`; `metadata`: `branches`, `switch_gates`, `states` (per solution `{element: bool}` of switches and diodes in the first piece); `branch(index)` raises IndexError.
- `DCSweepResult`: `forward*` follow the order of `values`; `reverse*` are in solved order (element k belongs to `values[n-1-k]`; with `both_directions=False` they are the forward objects); `hysteresis` = `{name: (forward, reverse)}`, reverse not reordered.
- `ACResult`: wraps `pwlsim.ACResult`; `phase` unwrapped, degrees by default; `bode` -> (dB, degrees); `impedance(source)` = `raw.zin`; units of `poles` / `zeros`: see `ac_dc`.
- `SweepResult`: `results` entry None for a failed point; `failures` `[(index, 'Type: message')]`; `require_complete()` returns itself or raises RuntimeError listing the failures.
- `AveragedModel`: `poles`, `zeros` roots in `s = 2j pi f` [rad/s]; `numerator`, `denominator` highest power first, denominator monic; calling it with `f` [Hz] gives `numerator(s) / denominator(s)`.
- `Snapshot`: `load` reads a `pickle`: load only files you trust (TypeError for another object).
- `dc_operating_point`: a constant gate schedule counts as a fixed switch state, a schedule with edges raises ValueError naming the gate; `branches=True` solves every 0/1 assignment of the free switch gates (2^k solves, each on a clone built with the public constructors; an element kind other than R, C, CQ, L, K, XF, V, I, SW, D raises TypeError); `measures`: mapping or one callable; `nsamp`, `**solve_options` go to `steady_state`; a deck ignores `period`, `gates`, `branches`.
- `dc_sweep`: `parameter`: a `V`, `I`, `R`, `C`, `L`, `CQ`, `K` or `XF` element (else ValueError); `values`: finite 1-D in that element's unit; each point warm-started (`n_init=0`) with a cold retry on an engine error; `both_directions=True` adds a pass from the last value to the first; element value restored.
- `ac_dc`: `operating_point`: a result of one configuration (default `dc_operating_point(sim, branches=False)`); with `output` and `source` a rational model is fitted to `raw.transfer(output, source)`; `poles` = eigenvalues of the first piece's state matrix / 2 pi (Hz-equivalent), else the fitted roots (rad/s); `poles_zeros=False` leaves both None; a deck runs the netlist AC and ignores every other argument.
- `periodic`: `scalars` from `measures`, `waveforms` from `outputs`; `autonomous_section=None` calls `steady_state(nsamp=nsamp, x0=initial, **options)`, else `steady_state_autonomous`; a deck ignores everything except `nsamp`.
- `transient`: `AnalysisResult` named `'transient'` = `sim.transient(stop, t0=start, x0=initial, nsamp, record, **options)`; `outputs` stored as `waveforms` when `record`; a deck runs its own analysis and ignores the rest.
- `quasiperiodic`: `periods`: at least two positive finite clock periods [s]; beat frequency = smallest difference of the clock frequencies (`beat_period` is `inf` if 0); adds `periods`, `beat_frequency`, `beat_period`, `measured_beat` (from `measure.frequency` of `beat_signal`, else NaN) to `metadata`.
- `time_fra`: piecewise-constant injection into the time domain; `source`: a `V` or `I` name; `amplitude` finite non-zero; `samples_per_cycle` below 8 is raised to 8; `rtol` relative to the gain; `source_offset` default the source value; ValueError if not settled within `max_settle_cycles`; the source law is restored.
- `measure`: `operation`: a mapping `{name: operation}` (returns a dict), a callable `operation(data, ...)`, or a function name of this module (case-insensitive; `-` and space as `_`; aliases `mean`/`avg`, `p2p`/`peakpeak`, `min`, `max`, `settling`, `risetime`, `falltime`); unknown name: ValueError.
- `integral`: exact (`raw.integral(expr)`) for a `Result` / `AnalysisResult` with `expr`, else trapezoid; `average`, `rms`, `peak` (dict `max`, `t_max`, `min`, `t_min`) likewise exact for a `Result` with `expr`.
- `settling_time`: stays within `band * abs(reference)` of `reference` (default the last value; absolute `band` if the reference is 0); `from_end=False` returns `inf` if it never settles.
- `overshoot`: `max(0, (max - ref) / abs(ref))`, `ref` default the last value (`max(y, 0)` if 0); `undershoot` is `max(0, (ref - min) / abs(ref))`.
- `fft`: samples resampled uniformly (endpoint excluded); `window` `'hann'`, `'hamming'`, `'blackman'`, `None` / `'rect'`; spectrum divided by `sum(window) / 2` (peak amplitude per bin); `n` FFT length >= 2.
- `thd`: ratio of the rms sum of harmonics 2 .. `harmonics` to the fundamental; `fundamental` [Hz] projects on `exp(-2j pi n f0 t)`, else the largest non-dc FFT bin.
- `power`: `Result`: `integral_prod(voltage, current) / span`; `voltage` alone as a str is `raw.power(name)`; sampled data: mean of the product.
- `efficiency`: `power(output) / -power(input_port)` for element names of a `Result`, else `power(data, *output) / power(data, *input_port)` with `(voltage, current)` pairs; NaN if the input power is 0.
- `evaluate`: Python expression over named signals, empty builtins; allowed names: `np` (attributes only), `abs min max sqrt sin cos exp log`, the keys of `signals`; executed with `eval`: never pass untrusted text.
- `steady_state_report`: efficiency = `power(output_port) / -power(input_port)` (input power: the balance's `P_in` if `input_port` is None; NaN without `output_port`); `stress_elements` default every R, SW, D, L, C, CQ.
- `load_release`: `load_step` with final value 1e30 for an `R` element, 0.0 for another kind.
- `middlebrook_check`: `{'pass', 'minimum_margin_db', 'margin_db'}` from `20 log10 abs(zo / zs)` against `margin_db`; ValueError for unequal shapes.
- `multi_step`: calls `analyse(point)` (or `analyse(**point)` after a TypeError); `cases`: iterable of mappings or dict name -> values (Cartesian product); a failing point is recorded in `failures` and gets NaN unless `continue_on_error=False`; `measures` string: looked up in `result.scalars`, else `result.avg`.
- `monte_carlo`: `multi_step` on `n` random points (`default_rng(seed)`); parameter spec: callable `f(rng)`; dict with `distribution` or `kind` `'normal'` (`mean`, `sigma`), `'choice'` / `'discrete'` (`values`, `probabilities`), else uniform (`low`, `high`); pair `(low, high)`; other sequence = choice; constant.
- `parse_plan`: accepts JSON (object with `tests`, list, or one test), text rows `name | analysis | measure | limit | key=value ...` (tab also separates; `#`, `*` comments; `key=value` become float parameters where possible), a file path, or `PlanTest` objects.
- `run_plan`: per test `runner(test)` (or `analyse(test.parameters)`); value: the result itself, a callable of it, `result.scalars[measure]`, `result.avg(measure)` or `measure(result, name)`; limit: none, a number (equal within 1e-9 relative), `[low, high]`, a dict `min` / `max` / `equals`, JSON of those, or a comparison of `x` (`0.9 <= x <= 1.1`, `< 5`); a failing or unparsable row is recorded with its reason, not raised.

## pwlx.smallsignal

Small signal of a periodic orbit. `orbit` is a `pwlsim.Result` of `steady_state`, or of `steady_state_autonomous`
(then pass its `section` trigger name). `inputs` maps a label to a port or tuple of ports; `outputs` maps a label to an
engine expression. Frequencies in hertz, times in seconds, rates in 1/s. 

**Ports and probes.** Source, Threshold, Edge, Register, Frequency, Injection, DualInjection
**Models.** linearize, PeriodicModel, SampledModel, sampled_parameters, Parameter
**Stability.** floquet, stability, Stability, boundaries, Boundary, saddle_node, Fold, stability_sensitivity,
  margin_sensitivity
**Loop gain and margins.** FeedbackTransfer, bode, margins
**Exceptions.** ModeBlockError, RestingPairError, OneSidedWriteError

- `Source`: port: adds 1 V or 1 A to the named independent source.
- `Threshold`: port: raises the named trigger's threshold by one unit of its comparator expression.
- `Edge`: port: moves the scheduled edges at clock phase `phase` (cycles) later by `seconds_per_unit` seconds per unit.
- `Register`: port: adds one unit to the value the named held register (e.g. `'pi.y0'`) receives at each write.
- `Frequency`: port: modulates the instantaneous switching frequency [Hz] with continuous clock phase.
- `Injection`: probe: `input` label of the probe source; `returned`, `driven` output labels; `kind` `'voltage'` or `'current'` (else ValueError); return ratio voltage `-returned / driven`, current `+returned / driven`.
- `DualInjection`: series voltage probe plus shunt current probe at one interface; `voltage.kind == 'voltage'`, `current.kind == 'current'`, different inputs (ValueError); return ratio `(Tv Ti - 1) / (Tv + Ti + 2)`.
- `linearize`: harmonic (LPTV) model of a driven orbit, or of an autonomous orbit with its `section` (ValueError if empty inputs / outputs, `section` given for a driven orbit or missing for an autonomous one); raises `ModeBlockError` / `RestingPairError` when a mode block or complementarity pair rests on its border over a piece.
- `PeriodicModel`: responses have outputs and inputs on the last two axes; frequency arrays give a leading frequency axis. `registers`: `{register: writes per period}`; `quantizers`: `{quantizer: smallest distance of the sampled input to an output-changing decision level}` (the model gives a quantizer zero gain); `register_response(f, input, register)`: sample sequence per unit input `exp(j 2 pi f t)` (z-domain transfer at `z = exp(j 2 pi f T)` with one write per period; ValueError if not written); `digital_loop_gain`: `1 / x - 1`, `injection` a `Register` input; `sampled(readout='start'|'mean')`: right-limit sample or mean of the following cycle; `frequency_sensitivity`: free-running Hz per unit input; `sidebands`: `{k: H_k(f)}` at `f + k / period`, `hold=True` updates the input once per orbit, `method` `'integral'` or `'balance'`; `real_tone`: peak output phasors `{order: array}` for `Re(U exp(j 2 pi f t))`, `phasors` input label -> complex peak, one non-negative `f`; `impedance`: `V / I` [ohm], current positive into the port, infinite where `I = 0`, ValueError if both vanish; `with_loop(point, f)`: copy bound to a probe and a positive increasing grid [Hz] for `loop_gain` / `margins`; `general_feedback`: ValueError for a `DualInjection` or a probe equal to the drive.
- `SampledModel`: `x[k+1] = A x[k] + B u[k]`, `y[k] = C x[k] + D u[k]`, `u` held for `period`; `poles` include hidden modes; `zeros`: finite SISO zeros after controllability / observability reduction; `response(f)`: stroboscopic transfer at `z = exp(2 pi j f T)`.
- `stability`: `matrix`: real square one-period map for `period` [s] (ValueError otherwise or `period <= 0`); `tangent`: n x (n-1) orthonormal section columns for a Poincare map; `map_increment`: centred increment matrix of the same shape, resolves multipliers near 1.
- `Stability`: `multipliers` (autonomous section: phase multiplier 1 first), `radial_margin` = `1 - max abs`, `decay_rate` [1/s], `offsets` = multiplier - 1, `exponents` [1/s]; `status`: `'unstable'` if a modal margin is below minus its resolution, `'stable'` if all exceed their resolution, else `'marginal'`.
- `boundaries`: crossings of the unit circle by simple multipliers over a strictly increasing finite grid (ValueError otherwise); `evaluate(p)` returns a `Stability`; roots refined by Brent to `xtol`; list of `Boundary` sorted by parameter; a complex pair is reported once; the mode count must not change between grid points.
- `FeedbackTransfer`: arrays over `f` of the general feedback theorem; `asymptotic` = `numerator_slope / return_ratio` (ValueError where the return ratio is 0); `at_gain(g)` = `(direct + g numerator_slope) / (1 + g return_ratio)`.
- `margins`: `Margins(unity_gain, negative_real)`: tuples of `Crossover(frequency [Hz], margin, phase [deg])` on a positive strictly increasing grid; unity-gain margins are phase margins in degrees in (-180, 180], negative-real crossings carry gain margins in dB; `evaluate(f)` refines; ValueError for a bad grid or non-finite samples.
- `ModeBlockError`: a mode block rests on the border of its mode over a piece (rate limiter whose input slope equals its limit, slewing rate limiter on its input, integrator at its limit with zero input).
- `RestingPairError`: a complementarity pair rests on its switching boundary over a piece (zero voltage and zero current: a segment element at a breakpoint, an ideal diode on its threshold).
- `OneSidedWriteError`: a register write sits on a corner of its law (PID output on its limit, quantizer input on a decision level).

## pwlx.control

Control laws that add elements or core cards to a `pwlsim.Circuit` and return what they created. SI units; `*_hz` and
`frequency` arguments in hertz; duties and gains dimensionless. A *readout* is a native expression: an output name
(weight 1), a number, a `{output: coefficient}` dict or a list of `(output, coefficient)` pairs (key `'1'` is the
constant). A created element name must be unused (`InputError` on a duplicate); a call that fails after adding elements
leaves them in the circuit. Two kinds of gate law: a *schedule* law returns a `GateControl` (build the simulator with
`GateControl.simulator(ckt, T)`; the gate name is not an element); a *bit* law adds logic cards named like the gate and
needs no schedule. The element names created (`name.<part>`) and the return value of each function are in its
docstring, which is the specification.

**Readouts and sensing.** linear, voltage, reference, soft_reference, track_hold, divider, error_amplifier, feedforward,
  lowpass, finite_error_amplifier, current_sense, clamp
**Compensation.** Compensator, compensate, compensator_block
**Carriers, bits and gate controls.** Carrier, ramp_source, sawtooth, triangle, phase_delay, edge_set, gate_outputs,
  Crossing, GateControl, combine
**Schedule laws (return a GateControl).** voltage_pwm, current_mode, average_current_pwm, hysteresis, constant_time,
  synchronous_rectifier, phase_shift_bridge, voltage_oscillator
**Bit laws (core cards).** guarded_voltage_pwm, guarded_current_mode, line_feedforward_pwm, sampled_pwm,
  sampled_phase_bridge, phase_oscillator, hiccup, burst_enable
**Stepped runs.** transient_steps

- `Compensator`: `H(s) = Ki / s * prod(1 + s / wz) / prod(1 + s / wp)`; `integral_gain` [1/s], `zeros_hz`, `poles_hz` [Hz]; at most two zeros and two poles, `len(zeros) <= len(poles) + 1` (ValueError); `from_rc`: inverting network (`r1`, `c1`; optionally `r2` PI feedback, `c2` needs `r2`, lead branch `r3`, `c3` both with `r2`; ValueError otherwise).
- `compensate`: give exactly one of `integrator_inductance` [H] (adds `name.int`) or `error_integral` (readout of the integral of `p - n` in V s).
- `Carrier`: result of `ramp_source`: `signal` (readout), `gates` (schedule of the two cells), `clock` (readout).
- `ramp_source`: two capacitor banks switched alternately; `shape` `'rising'`, `'falling'`, `'triangle'`; `low < high` [V]; `phase` [s]; ValueError for existing element names or bad rails.
- `gate_outputs`: `dead_time > 0` goes through `Circuit.DeadTime`; ValueError for equal gate names or dead time without a complement.
- `Crossing`: at the directed zero (`direction` -1, 0, +1) of `signal` the gate takes `value` (0 or 1) after `delay` [s].
- `GateControl`: `attach(sim)` registers the crossings with `add_trigger`; `simulator(ckt, period, **options)` = `Simulator(ckt, period, self.gates, **options)` with crossings attached.
- `voltage_pwm`: duty `(command - low) / (high - low)`; `edge` `'trailing'`, `'leading'`, `'double'`.
- `current_mode`: `mode` `'peak'` (clock-set) or `'valley'` (clock-reset); `sense` and `command` in the same units; `slope` [sense units / s]; `max_interval` fraction of the period in (0, 1]; `delay` [s] comparator delay.
- `phase_shift_bridge`: `gates = (A_high, A_low, B_high, B_low)` distinct; leg B lags A by `shift` cycles in (0, 0.5); `dead_time` in [0, T/2).
- `voltage_oscillator`: autonomous square-wave VCO of frequency `hz_per_volt * v(p, n)` [Hz]; its section is `name + '.lower'`.
- `phase_oscillator`: free orbit: `steady_state_autonomous(name + '.cycle.on')`.
- `transient_steps`: runs `(stop [s], {element: value})` intervals in order, continuing state, configuration, gates, pending actions and suppression; `start`: a periodic or transient `Result`; each dict is applied at the interval start; elements must be `V`, `I` or `R` (ValueError); one `Result` per interval; the circuit keeps the last values (restored on failure).

## pwlx.devices

Device models and helpers. `add_device` stamps a registered device (`DEVICES`) on a circuit; the `add_*` functions take the
`Circuit` first and a unique instance `name` and add elements to it; the other functions compute or fit quantities. SI
units. The kinds of `DEVICES`, their pins and parameters are printed by `describe()`. 

**Registry.** Device, Param, Prim, Stamp, DEVICES, add_device, describe, diode_count, subcircuit_text
**Passive elements and parasitics (`add_*`).** add_capacitor, add_inductor, add_pcb_loop, add_resistor_network,
  add_winding_capacitances, ceramic_curve, loop_inductance, add_esr_ladder, ESRLadder, FosterBranch, ESRFit, fit_esr
**Diodes, stacks and recovery.** add_diode, add_stack, DiodeLaw, DiodeEnergy, diode_energy, StackSection, StackDivision,
  dc_sharing, capacitive_sharing, reverse_charge_sharing, ForwardRecovery, RecoveryFit, SnapRecovery, fit_recovery,
  snap_recovery, step_recovery
**Switching devices, charge curves and commutation.** add_mosfet, Channel, MillerGate, MosfetCaps,
  TerminalChargeSurface, align_terminal_cv, ChargeCurve, FitErrors, fit_qv, fit_cv, cv_fit_errors, qv_fit_errors,
  HardCycle, ResonantTransition, hard_switching_cycle, resonant_transition, hard_edge_loss, zvs_energy, node_charge
**Magnetics and windings.** add_transformer, add_saturating_inductor, add_hysteresis, add_stop_loop, add_coupled,
  add_cantilever, cantilever_parameters, fit_bh, effective_permeability, FluxCurve, CoerciveLoop, StopCell, StopLoop,
  LoopFit, MajorLoopFit, fit_loop_loss, fit_major_loop, WindingFit, fit_winding_matrix, leakage_matrix
**Parameter records.** Parameters, ParameterVector, read_parameters, capacitor_parameters, rectifier_parameters,
  mosfet_parameters, magnetic_curve, magnetic_loop

- `Device`: `resolve(given, instance=None)` checks the parameters where the device is added (unknown or missing, a required one given as None, a card parameter that is not a real finite number).
- `Stamp`: result of `add_device`: `elements` (local name -> circuit element name), `nodes` (internal node names), `diodes` (count), `controls` (`GateControls` of sensed switches).
- `add_device`: all elements are validated before the circuit changes; returns a `Stamp`; `InputError` for a wrong pin count or a missing required parameter; the kinds `clampint` and `ratelimiter` raise `AttributeError` (use `Circuit.Integrator(lower=, upper=)`, `Circuit.RateLimiter`).

## pwlx.stats

Sensitivity, tolerance and statistics of periodic circuits. A `Parameters` object fixes the order, nominal values, units and
optional netlist bindings of the coordinates; a builder receives a dict of absolute values and returns a `Simulator`; a
measure maps a `Result` to one number. Arrays follow the order of the parameters (columns) and of the measures (rows).


**Parameters and models.** Parameter, Parameters, PeriodicModel, write_csv, SingularOrbit, ModeBoundary,
  NonSmoothResponse, event_signature, warm_start, state_at_phase
**Derivatives.** Sensitivity, sensitivities, Curvature, curvatures
**Distributions and tolerance budgets.** Uniform, Normal, TruncatedNormal, Discrete, Tolerances, Budget, propagate
**Sampling and estimators.** sample_design, sobol, halton, latin_hypercube, centered_discrepancy, OrbitSampler,
  SampleBatch, evaluate_samples, monitor_iid, wilson, bootstrap_quantile, replicate_interval, importance_normal,
  importance_estimate
**Extrema, sweeps, continuation and tuning.** Extremum, WorstCase, corner_extrema, box_extrema, quadratic_extrema,
  AdaptiveSweep, adaptive_sweep, sweep_periodic, Surface, factorial, fit_surface, Branch, BranchEvent, continue_branch,
  continue_gain, continue_periodic, Tuning, tune, tune_periodic

- `Parameter`: `target`: an element name or `(element, keyword)` for `Circuit.set(element, keyword=value)` (unbound coordinates are handled by the builder); `scale`: physical step scale, default `abs(value)`, positive and finite, so a zero nominal needs `scale` (ValueError otherwise).
- `Parameters`: ordered flat vector (distinct names and targets; ValueError); `vector(values)`: array from a mapping (unknown name KeyError), a complete array, or None (nominals); `apply(circuit, values)` sets bound fields through `Circuit.set`.
- `PeriodicModel`: `build(named values)` returns a `Simulator`; `measures` maps names to `Result -> finite real or complex`; ValueError for no measures, `tol <= 0`, `nsamp < 1`; `solve` is a `steady_state` (ConvergenceError if the complementarity audit fails); `measure(result)` gives an array in measure order.
- `ModeBoundary`: a local difference crosses a change in the discrete event sequence.
- `NonSmoothResponse`: one-sided limits of a recorded quantity differ across the refined stencil.
- `event_signature`: `(key0, events, key1)`: start configuration, ordered interior event labels, end configuration.
- `warm_start`: `dict(x0, key0[, gv0, pending0, suppress0])` for `steady_state` of a neighbouring circuit (trigger fields only with triggers).
- `Sensitivity`: first-order result of `sensitivities`: `dstate` (states x parameters), `dvalue` (measures x parameters), `dtime` (event times x parameters, s per parameter unit), `*_error` estimates, `step`.
- `sensitivities`: solves `(I - M) x_p = F_p` with the exact monodromy `M`, differentiates the one-period map by centred stencils (`step`: fraction of `Parameter.scale`); raises `ModeBoundary` or `NonSmoothResponse` when the stencil crosses a change of event pattern, `SingularOrbit` for a singular tangent.
- `Curvature`: `quadratic_bound(radii)`: `0.5 sum abs(d2value) r r` in a box of half-widths; `nonlinearity(radii)`: diagonal quadratic change over linear change per single-parameter radius.
- `Tolerances`: `p = offset + loadings @ Z` for independent, possibly asymmetric physical drivers `Z`; `moments` rows: mean, variance, third and fourth central moments.
- `Budget`: result of `propagate`: `linear_*` of the linear model, `mean`, `covariance` of the quadratic surrogate, `physical_share`, `driver_share`, `interval`, `interval_method` (`'Gaussian'` or `'Chebyshev'`); `rss` = sqrt of the linear variances.
- `propagate`: moments of `y + G dp + dp' H dp / 2` about `point` for `p = offset + B Z`; `value` (n,), `gradient` (n, k), `hessian` (n, k, k), real finite (ValueError); `coverage` in (0, 1): Gaussian interval if the Hessian is zero and every driver is `Normal`, else Chebyshev; with zero Hessian the interval is clipped to the support.
- `corner_extrema`: exact extreme vertices given globally valid derivative signs (-1, 0 unknown, +1).

## pwlx.sweep

Range studies. A *solver* is `solve(point)` or `solve(point, warm=None, predictor=None)` returning a dict with `"result"`,
`"quantities"` (a dict of floats) and optionally `"mode"` and `"warm"`; a `point` is a dict of absolute parameter values.
`quantity` names the entry of `"quantities"` that a study reads. 

**Parameters.** Parameter, CoupledParameter, ParameterSpace, assumed, design, operating, canonical_point
**Execution and storage.** SolveOutput, SweepFailure, SweepPlan, SweepRecord, SweepResult, SweepRunner,
  ContinuationPolicy, ResultStore, Fold, ModeBoundary, run_sweep, run_lanes, order_points, available_memory_gb
**Studies.** sweep_1d, map_2d, monte_carlo, sensitivity, corner_search, track_limit, optimize, small_signal_sweep,
  loop_margin_analyser, text_report, BandResult, MapResult, MonteCarloResult, SensitivityRow, CornerResult, LimitPoint,
  LimitResult, OptimizationResult, SmallSignalSweep

- `Parameter`: `value` nominal (default the range mid-point or first value); `kind` `'design'`, `'assumed'`, `'operating'` (aliases `variable`, `input`, `condition`); `range` (or `bounds`) `(low, high)` or `values`, not both; `points` grid size; `scale` `'linear'`, `'log'` or a positive step scale; `distribution` / `tolerance`: a fraction, a dict `type` `'uniform'`, `'normal'`, `'truncated_normal'`, `'discrete'`, or an object with `ppf`; ValueError for inconsistent arguments.
- `CoupledParameter`: derived coordinate computed by `function` (called with the point dict, else with the `depends_on` values) after its sources.
- `ParameterSpace`: ordered `Parameter`s (also stats `Parameter`s, dicts, or a `stats.Parameters`) and `coupled` coordinates (distinct names, sources defined earlier); `resolve(values)` returns the full point `{name: float}` (KeyError for unknown names); `independent_values(point)`: nominal where absent, no coupled entries; `apply` uses `Circuit.set`.
- `SweepFailure`: exception carrying a failed point when a caller requests strict mode.
- `SweepResult`: `successful`: successful requested records in solve order (the runner reorders points); `records_for(points)`: final requested record per point in the order given (None if not run).
- `ResultStore`: transactional SQLite persistence for resumable sweeps; `merge(sources, require_provenance=True)` merges lane databases keeping all attempts and the latest point state.
- `run_lanes`: independent lanes in a process pool with a physical-memory guard (`memory_guard_gb`).
- `sweep_1d`: nominal curve of one quantity plus a tolerance envelope: for each point of `tolerance_space.tolerance_grid(other names, points=tolerance_points)` the curve is solved again and `lower` / `upper` are the pointwise min / max with the nominal; needs `solve` or `runner` (ValueError), ValueError if a nominal point fails; returns `BandResult(parameter, points, nominal, lower, upper, records, tolerance_records)`.
- `map_2d`: returns `MapResult(parameters, x, y, values, records)`; `values` has shape (len(y), len(x)), NaN where a point failed.
- `monte_carlo`: points from `space.sample(count, seed=seed, method=method)`; failed samples are NaN and left out of the statistics (ValueError if fewer than two succeed); returns `MonteCarloResult(points, values, mean, mean_interval, quantile, quantile_interval, records, seed)` with coverage `confidence`.
- `corner_search`: evaluates every corner of `bounds` (`{name: (low, high)}`) with `evaluate(point)` (a float) or `solve` / `quantity`, then with `local=True` refines from the min and max corners by Nelder-Mead; returns `CornerResult`.

## pwlx.analytic

Independent closed-form and high-precision references used by the test suites (converters in CCM and DCM, forward, Class
E, LLC, rectifiers, charge pumps, transfer stages, relaxation oscillators, interval-map and moment references). The
package `__init__` exports nothing: import a module by name (`from pwlx.analytic.converters import ccm_intervals`). Main
entry points: `converters.ccm_intervals`, `discontinuous.discontinuous_orbit`, `reference.fixed_point(intervals,
propagator=affine_map)`, `rectification.rectifier_wave`.

## pwlx.toolpaths

Locates the external tools (ngspice, SIMPLIS, PLECS): `ngspice()`, `simplis()`, `plecs_rpc()`, `plecs_server()` return a
`pathlib.Path`, `None` when missing, or a URL string for `plecs_rpc`; `require(name)` raises `ToolMissing`;
`skip_reason(name)`, `version(name)`. Order of lookup: environment variable (`NGSPICE_EXE`, `SIMPLIS_EXE`, `PLECS_RPC`,
`PLECS_SERVER_EXE`), then the JSON file named by `PWLSIM_TOOLS_CONFIG` or else `tools.local.json` at the source tree
root (keys `ngspice`, `simplis`, `plecs_rpc`, `plecs_server`), then `PATH`. A path that does not exist counts as
missing; a value in angle brackets counts as unset.

## pwlx.simplis_bridge

The SIMPLIS tool layer under `pwlx.netlist.write_simplis`: deck export (`export`, `export_design`, modulators `PWM`,
`PhaseShift`, `VCO`), running the standalone solver (`run`, `solver_path`, `SimplisRun`), reading its tables
(`read_table`, `Waves`, `ACData`) and comparison with the engine (`cross_check`, `step_compare`, `small_signal`). Its
errors derive from `SimplisError` (`ExportError`, `SolverError`, `SolverNotFound`); its `ExportError` is not
`pwlx.netlist.ExportError`.
