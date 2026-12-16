# Interface specification: pwlsim and pwlx

This document lists every public name of the package `pwlsim` and of the sub-packages of `pwlx` with its exact
signature.  For `pwlsim` and `pwlx.netlist` it gives the meaning, unit and admissible range of each parameter, the
defaults, the return value, the exceptions and the behaviour that differs between the two backends (the Python layers
and the C++ core).  For the other `pwlx` sub-packages a row gives the meaning, units and return value where they are
stated, otherwise the first sentence of the function's docstring; the docstring in the code is then the specification. Usage, tasks and runnable
examples are in [`guide.md`](guide.md); algorithms, constants and limits in [`reference.md`](reference.md).

## How "public" was decided

A name is public when it is listed in the package's `__all__`, or in the `__init__` of a `pwlx` sub-package, or when an
example or a test uses it as public API, or when the docstring of a public name names it. Names with a leading
underscore, submodules (`pwlsim.integrate`, `pwlsim.lcp`, `pwlsim.mna`, ...), the machinery behind the settings
(`Simulator.options`, `.timing`, `.compiled`, `.scales`, `.run_state`, `.interval_state`, `.symmetry_state`,
`.sweep_state`, `.instrument`, `.trigger_registry`), `pwlsim.RecorderInputs` and `pwlsim.restore_recorded_circuit`
(the client protocol of result files) and the helpers imported into `pwlsim` from numpy and the standard library are
left out. Members of a class are public when they do not start with an underscore and belong to the documented
interface; the read-only views named in `README.md` ("Public engine views for add-on modules") are included.

## Conventions

- Units are SI: volt, ampere, ohm, farad, henry, second, hertz (frequency arguments), coulomb, weber. Angles of source
  laws are in degrees where stated.
- A name is a non-empty string. Ground is `'0'`, `'gnd'` in any case or the integer `0`.
- An *expression* (`expr`) is a linear combination of outputs: a name (`'L1.i'`, `'v(a)'`), a string such as
  `'2*v(a) - 3*R1.i + 0.5'`, a dict `{output: coefficient}` (the key `'1'` is the constant), or a list of
  `(output, coefficient)` pairs. A bare number is a constant. Where a control or input accepts the classic triple
  `(cp, cn, gain)` it is `gain * (v(cp) - v(cn))`.
- Exceptions: invalid arguments raise `pwlsim.InputError` (a `PWLError` and a `ValueError`) with the message
  `'<owner>: <parameter> = <value> <reason>'`, before anything is solved and identically on both backends. Failed
  solves raise the other `PWLError` classes. Errors that are not `PWLError` are `ValueError` for an unknown backend
  name and `AttributeError` for an assignment to a fixed module constant.
- Backends: unless a section says otherwise, a function gives the same discrete outcomes (switching sequences, event
  counts, error classes) and values equal to round-off on both backends. Result classes differ in name
  (`pwlsim._cpp_backend.CppResult` and `pwlsim.Result`); their public methods and attributes are the same.
- "Required" means that the argument has no default; "keyword" means keyword-only.


## pwlsim

`import pwlsim as P`. Public names: the 36 names of `__all__`, the waveform laws,
four further exception classes, the event-kind constants, the discrete-layer helpers and the engine views. Sections:
[Circuit](#circuit), [gate schedules](#gate-schedules), [waveform laws](#waveform-laws), [Simulator](#simulator),
[Result](#result), [ac_analysis and ACResult](#ac_analysis-and-acresult), [continuation, sweeps](#continuation-and-sweeps),
[exceptions](#exceptions), [process-level functions and constants](#process-level-functions-and-constants).

### Circuit

```python
class Circuit(title='')
```

Container of elements. Every element method adds one element and returns its name (`mosfet` returns a dict). Names
are unique (`InputError` on a duplicate). The circuit is edited between runs with `set`; a `Simulator` built from it
recompiles when a structural edit is detected at its next call and keeps its caches after an edit of a source value.

| Member | Signature and meaning |
|---|---|
| `title` | attribute, free text |
| `version`, `src_version` | counters of structural edits and of source-value edits (read-only use) |
| `__getitem__(name)`, `__contains__(name)` | the element object (`.kind`, `.name`, `.val`, `.p` parameters); `KeyError` for an unknown name |
| `elements` | property: list of the network elements (those with terminals, and `XF`, `K`) |
| `blocks`, `carriers`, `discrete` | properties: lists of the signal-domain blocks, carriers, and clocks / sampled blocks / logic nodes / comparators |
| `summary()` | text, one line per element |
| `compilation_inputs()` | `(version, elements, read-only name index)` for a compiler |

#### Network elements

| Signature | Parameters | Raises `InputError` when |
|---|---|---|
| `R(name, n1, n2, R)` | `R` ohm | `R < 0` or NaN (`inf` allowed) |
| `C(name, n1, n2, C, v0=0.0)` | `C` farad; `v0 = v(n1) - v(n2)` volt at `t = 0` | `C <= 0`, `v0` not finite |
| `L(name, n1, n2, L, i0=0.0)` | `L` henry; `i0` ampere from `n1` to `n2` at `t = 0` | `L <= 0` or infinite |
| `K(name, lnames, Lmatrix)` | coupled-inductor group: names of the `L` elements and their full inductance matrix in henry (shape `len(lnames)` square); the matrix replaces the `L` values | wrong shape, not finite; asymmetric (relative `1e-12`) or not positive definite when the network is compiled |
| `CQ(name, n1, n2, qv, v0=0.0)` | `qv = [(v_k, q_k), ...]` volt, coulomb | fewer than 2 points, not strictly increasing in `v` and `q`, not through the origin |
| `XF(name, windings)` | `windings = [(n1, n2, N), ...]` | fewer than 2 windings, `N` not finite or zero |
| `V(name, np_, nm, value)` | `value`: number or `Waveform` | not finite |
| `I(name, np_, nm, value)` | current from `np_` through the source to `nm`; `value` as `V` | not finite |
| `E(name, np_, nm, control)` | `v(np_) - v(nm) = control` | invalid control form; a control output that does not exist raises `PWLError` when a `Simulator` is built |
| `G(name, np_, nm, control)` | current from `np_` through the element to `nm` | as `E` |
| `H(name, np_, nm, sensor, gain)` | `v(np_) - v(nm) = gain * i(sensor)`; `gain` ohm | `gain` not finite |
| `F(name, np_, nm, sensor, gain)` | current `gain * i(sensor)`; `gain` dimensionless | `gain` not finite |
| `SW(name, n1, n2, ron, roff, gate=None)` | ohm; `gate` the bit name (default: `name`) | `ron < 0`, `roff < 0`, NaN |
| `D(name, a, k, vf, ron, roff, tau=None, q0=0.0)` | `vf` volt, `ron`, `roff` ohm, `tau` seconds, `q0` coulomb | `ron < 0` or infinite, `roff <= ron`, `vf` not finite, `tau <= 0`, `q0` not finite |
| `mosfet(name, d, s, gate, ron, coss, body, roff)` | returns `{'sw': name, 'bd': name + '.bd', 'coss': name + '.coss'}` (keys present for the parts created); `coss`: float farad, list of `(v, q)`, `dict(v=[...], c=[...])` or `None`; `body`: `dict(vf, ron, roff[, tau])` or `None` | `body` lacks `vf`, `ron` or `roff`; the parameters of `SW`, `D`, `C`, `CQ` |
| `PWLR(name, p, n, v_pts, i_pts)` | current `i(v)` from `p` to `n`; output `name.i` | `i` not strictly increasing with `v`; invalid arrays |
| `LQ(name, p, n, i_pts, flux_pts, i0=0.0)` | flux `lambda(i)` through the points; outputs `name.i`, `name.flux.q` | as `CQ` |
| `Carrier(name, waveform)` | terminal-less signal, output `name` | `waveform` is not a `Waveform` |

Outputs of every element: `X.v` (`v(n1) - v(n2)`), `X.i` (from `n1` through the element to `n2`); `CQ`, a diode with
`tau`: `X.q`; `XF`: `X.w<k>.v`, `X.w<k>.i`; `K` has none. `v(node)` is a node voltage. A source law has generator
states `X.w<k>`.

#### Blocks (no terminals)

| Signature | Meaning |
|---|---|
| `LTI(name, inputs, A, B, C, D=None, x0=None)` | `x' = A x + B u`, `y = C x + D u`; `inputs`: list of expressions (a str or dict is one input); `A` `n x n`, `B` `n x m`, `C` `p x n`, `D` `p x m`; outputs `name.y<k>`, states `name.x<k>` (kind `'B'`); `n = 0` is a static gain; at least one input and one output |
| `TF(name, input, num, den, x0=None)` | `H(s) = num(s) / den(s)`, descending powers of `s`, `deg num <= deg den`, `den` not zero; output `name.y0`; `x0` is the state of the unscaled controllable canonical form |
| `Integrator(name, input, gain=1.0, x0=0.0, lower=-inf, upper=inf)` | output `name.y0`, state `name.x0`; with a finite limit a clamped integrator (mode block); `lower < upper`, `x0` inside |
| `RateLimiter(name, input, rise, fall, y0=0.0)` | `rise`, `fall > 0` (input units per second); output `name.y0`, state `name.x0` |
| `Limiter(name, input, lower, upper)` | `y = min(max(input, lower), upper)`; `lower < upper`; output `name.y0` |
| `PWLMap(name, input, xs, ys)` | piecewise-linear `y = f(input)`; `xs` strictly increasing; a segment narrower than `1e-9` of the span is refused; output `name.y0` |

#### Discrete layer

| Signature | Meaning and ranges |
|---|---|
| `Clock(name, period, offset=0.0, duty=0.5)` | `period > 0` [s], `offset` finite [s], `0 < duty < 1` |
| `Comparator(name, plus, minus=None, hysteresis=0.0, init=0, delay=0.0)` | `hysteresis >= 0`, `delay >= 0` [s]; `plus`, `minus` expressions or numbers |
| `Logic(name, op, inputs, delay=0.0, inertial=False, table=None)` | `op` in `buf not and or nand nor xor xnor mux lut`; `buf`, `not` one input, `mux` three, `lut` at most six with `len(table) == 2**k`; `inertial` needs `delay > 0` |
| `FlipFlop(name, kind, clock, d=None, j=None, k=None, t=None, s=None, r=None, set=None, reset=None, edge='rise', init=0, delay=0.0)` | `kind` in `d jk t sr`; the data inputs of the kind are required |
| `Latch(name, set, reset, dominant='reset', init=0, delay=0.0)` | `dominant` `'set'` or `'reset'` |
| `Counter(name, clock, bits, modulus=None, down=False, reset=None, edge='rise', init=0)` | `1 <= bits <= 30`, `1 <= modulus <= 2**bits`, `0 <= init < modulus` |
| `OneShot(name, trigger, width, edge='rise', retrigger=False)` | `width > 0` [s] |
| `DeadTime(name, input, delay)` | creates `name.dh`, `name.n`, `name.dl`, `name.hi`, `name.lo`; `delay > 0` |
| `LogicSource(name, np_, nm, bit, vol, voh, rout=0.0)` | `rout >= 0` ohm |
| `DiscreteLTI(name, inputs, Ad, Bd, Cd, Dd=None, clock=None, edge='rise', x0=None, y0=None, delay=0.0)` | `clock` required; registers `name.x<k>`, `name.y<k>` |
| `DiscreteTF(name, input, num, den, clock, edge='rise', x0=None, y0=0.0, variable='z', delay=0.0)` | `variable` `'z'` or `'z^-1'`; proper |
| `ZOH(name, input, clock, edge='rise', y0=0.0, delay=0.0)`, `UnitDelay(name, input, clock, k=1, edge='rise', y0=0.0)`, `FIR(name, input, clock, taps, edge='rise', delay=0.0)`, `MovingAverage(name, input, clock, n, edge='rise', delay=0.0)` | output `name.y0`; `k >= 1`, `n >= 1`, `taps` a non-empty list |
| `Quantizer(name, input, clock, step, lower=-inf, upper=inf, offset=0.0, rounding='round', output='value', edge='rise', y0=0.0, delay=0.0)` | `step > 0`; `rounding` `'round'` or `'floor'`; `output` `'value'` or `'code'` |
| `ADC(name, input, clock, bits, lower, upper, output='code', edge='rise', delay=0.0, y0=0.0)` | `1 <= bits <= 62`, `lower < upper` |
| `DiscretePID(name, input, clock, ts, kp, ki=0.0, kd=0.0, lower=-inf, upper=inf, antiwindup='clamp', kt=None, integrator='backward', edge='rise', i0=0.0, y0=0.0, delay=0.0)` | `ts > 0`; `antiwindup` `'clamp'`, `'track'`, `'none'`; `integrator` `'backward'`, `'forward'`, `'tustin'`; registers `name.x0`, `name.x1`, output `name.y0` |
| `Reset(name, block, clock, value=0.0, state=0, edge='rise')` | `state >= 0` index of the state of `block` |

`edge` is `'rise'`, `'fall'` or `'both'`; `delay` in seconds (`>= 0`); `init` is `0` or `1`. Bits and registers are read
by expressions as output names.

#### Edits and helpers

- `set(name, value=None, **params)`: change an element value and optional parameters. `V`, `I`, `Carrier`: `value` a
  number or law (no rebuild when the generator structure is unchanged). `E`, `G`: `value` is the constant offset;
  `control=` replaces the control (rebuild). `SW`, `D`: keyword parameters only (`ron`, `roff`, `vf`, `tau`, `gate`,
  `q0`). `R`, `C`, `L`: `value`, with `v0` / `i0` as keywords. `CQ`: `value` is another `qv` table. `K`: `value` another matrix
  (re-checked), `lnames` another group. Blocks, `CLK`, `CMP`, `LOG`, `SMP` are not editable (`InputError`). Unknown element or
  parameter: `InputError`.
- `pwlsim.qv_from_cv(v, c)` -> list of `(v, q)`: `v` increasing voltages (`>= 0`), `c` the capacitances [F] at them;
  `q(0) = 0`, trapezoidal integration (charge-exact at the breakpoints).

### Gate schedules

| Function | Returns |
|---|---|
| `pwm(T, duty, dead=0.0, phase=0.0, hi='g1', lo='g2')` | `{hi: [(phase + dead, phase + duty T)], lo: [(phase + duty T + dead, phase + T)]}`; an interval that would be empty gives the constant `0`; pass `hi=None` or `lo=None` to omit a gate |
| `halfbridge(T, duty=0.5, dead=0.0, phase=0.0, names=('g1', 'g2'))` | `pwm` with `names` |
| `fullbridge(T, duty=0.5, dead=0.0, shift=0.0, names=('g1', 'g2', 'g3', 'g4'))` | leg A at phase 0, leg B at phase `T/2 - shift` |
| `pushpull(T, duty=0.5, dead=0.0, names=('g1', 'g2'))` | two interleaved gates; `InputError` for `duty > 0.5` |

`T`, `dead`, `phase`, `shift` in seconds; `duty` dimensionless. A schedule value is `{gate: 0 | 1 | [(t_on, t_off), ...]}`.
Intervals are read modulo `T`; `t_off` may exceed `T`; `t_on <= t_off`; an interval of length `>= T` is the constant 1.

### Waveform laws

`Waveform(gens=(), offset=0.0, label='', idle_in_steady_state=False, info=None)` is the base class; its instances are
returned by the law constructors. Methods: `value(t)` (exact value, right limit at a knot), `is_dc` (property),
`structure()`, `periods()` (list of the periods of its periodic generators), `idle(flag=True)` (the same law with
`idle_in_steady_state` set), `with_periods(mapping)` (periods replaced), `phased()` (established repeating law).
Operators: `law + law`, `law - law`, `k * law`, `law + number`.

| Constructor | Meaning |
|---|---|
| `Sine(amplitude, freq, offset=0.0, phase=0.0, delay=0.0, damping=0.0, idle_in_steady_state=False, before='offset')` | `offset + amplitude e^{-damping (t - delay)} sin(2 pi freq (t - delay) + phase)` for `t >= delay`; `phase` degrees; `damping` 1/s; `before`: `'offset'` or `'phase'` |
| `Cosine(amplitude, freq, offset=0.0, phase=0.0, delay=0.0, damping=0.0, idle_in_steady_state=False)` | `Sine` with `phase + 90` |
| `Pulse(v1, v2, delay=0.0, rise=0.0, fall=0.0, width=None, period=None, idle_in_steady_state=False)` | SPICE pulse; `width=None` no fall; `period=None` one pulse |
| `Square(low, high, period, duty=0.5, delay=0.0, idle_in_steady_state=False)` | `high` for `duty period` |
| `Sawtooth(low, high, period, delay=0.0, idle_in_steady_state=False)`, `Triangle(low, high, period, duty=0.5, delay=0.0, idle_in_steady_state=False)` | ramps |
| `PWL(times, values, period=None, delay=0.0, idle_in_steady_state=False)`, `Table(times, values, period=None, delay=0.0, idle_in_steady_state=False)` | piecewise linear; repeated times are a step; with `period`, `times[0] = 0` and `times[-1] <= period` |
| `Steps(times, values, initial=0.0, period=None, delay=0.0, idle_in_steady_state=False)` | piecewise constant |
| `PiecewisePoly(times, coeffs, period=None, delay=0.0, idle_in_steady_state=False)` | `coeffs[k] = [y, y', y'', y''']` at `times[k]` |
| `Exp(v1, v2, td1=0.0, tau1=1.0, td2=None, tau2=None, idle_in_steady_state=False)` | SPICE `EXP` |
| `AM(offset, carrier_amp, mod_amp, fm, fc, delay=0.0, phase_m=0.0, phase_c=0.0, idle_in_steady_state=False)` | SPICE `AM` |
| `FM(offset, amplitude, fc, fm, index, delay=0.0, phase_m=0.0, phase_c=0.0, rtol=1e-06, atol=0.0, order=3, span=None, idle_in_steady_state=False)` | SPICE `SFFM`, tabulated; periodic with period `q / fm` when `fc / fm = p / q`, else give `span=(t0, t1)` |
| `Tabulated(f, t0=0.0, t1=None, rtol=1e-06, atol=0.0, order=1, period=None, df=None, d2_bound=None, d4_bound=None, delay=0.0, max_segments=200000, idle_in_steady_state=False)` | a function tabulated with stated error control (`order` 1: piecewise linear; 3: cubic Hermite); the law's `info['tabulation_error']` reports the largest sampled deviation, the segment count and, with a bound, `'guaranteed_bound'` |
| `Generator(S, c, w0, delay=0.0, period=None, idle_in_steady_state=False)`, `ExpPoly(blocks, c, w0, delay=0.0, period=None, idle_in_steady_state=False)` | exponential polynomial `w' = S w`, value `c . w` |



### Simulator

```python
class Simulator(ckt, T, gates=None, steps=200, h=None, n_osc=12, chunk=64, levels=50, scan=True, tol_event=None,
                reduce=True, hump=True, cache_mb=None, alg_mb=None, stamp_hook=None, backend=None, precision=None)
```

Exact simulator of a `Circuit` with periodic time-based gating. Constructor arguments:

| Argument | Meaning | Range; error |
|---|---|---|
| `ckt` | the circuit, kept by reference | a `pwlsim.Circuit`; else `InputError` |
| `T` | period [s] of the schedule, clocks and periodic sources | `> 0` |
| `gates` | `{gate: schedule}` | see gate schedules; unknown gate: `InputError` |
| `steps` | standard step `h = T / steps` | integer `>= 1` |
| `h` | standard step [s] instead of `T / steps` | `None` or `> 0` |
| `n_osc` | steps per half period of an oscillatory mode that survives a step | `> 0` |
| `chunk`, `levels` | width of the step-power table and number of dyadic sub-step levels per configuration (time and memory) | integers `>= 1` |
| `scan`, `hump` | event-search aids (dyadic scan of the first step; location of event-function maxima between grid points) | bool |
| `tol_event` | event tolerance [s] | `None` (then `min(TOL_EVENT_ABS, TOL_EVENT_REL T)`) or `> 0` |
| `reduce` | reduce constrained configurations to minimal coordinates | bool |
| `cache_mb`, `alg_mb` | budgets [MB] of propagation data and algebraic structures | numbers; defaults `PWLSIM_CACHE_MB` (384), `PWLSIM_ALG_MB` (256) |
| `stamp_hook` | `f(net)` called at the end of every compilation; may edit in place `net.G0`, `net.rowV0`, `net.el_kind`; return value ignored | callable or `None` |
| `backend` | `'cpp'`, `'python'`, `'auto'` or `None` | else `ValueError` |
| `precision` | `'required'`, `'fast'`, `'full'` or `None` (then `PWLSIM_PRECISION`, else `'required'`) | else `InputError` |

Read-only properties: `T`, `ckt`, `net`, `gates`, `g0`, `edges`, `h_base`, `steps`, `n_osc`, `chunk`, `levels`, `scan`,
`hump`, `reduce`, `tol_event`, `tol_t`, `state_names`, `state_kinds` (`'C'`, `'L'`, `'CQ'`, `'B'` block state, `'G'`
generator, `'H'` register), `stats` (dict of counters: `n_alg`, `n_dyn`, `n_events`, `n_runs`, `t_alg`, `t_dyn`,
`t_simulated`, `start_jumps`, `drift_max`, `near_ideal`, `lcp`), `triggers`, `resolution_policy`.

Settings that may be assigned between calls (`sim.name = value`):

| Attribute | Default | Meaning |
|---|---|---|
| `precision` | `'required'` | arithmetic of stiff configurations |
| `cache_mb`, `alg_mb`, `cpp_cache_mb`, `chunk_max` | 384, 256, 192, 512 | memory budgets [MB]; largest chunk width |
| `max_events`, `max_events_period` | 200000, 20000 | state events of a run / per period before `EventDensityError` (`0` = no limit) |
| `max_same`, `max_cascade` | 60, 20000 | re-entries of a configuration within one event cluster / events per cluster before `ChatteringError` |
| `bisect_rtol` | `1e-10` | relative state change that ends the event-time refinement; a steady-state solve uses `max(eps, min(bisect_rtol, tol))` |
| `loop_jump_rtol` | `1e-6` | capacitor-loop violations below this are projected instead of raised |
| `near_ideal`, `start_fire` | `True`, `True` | arming of the current zero crossing of near-ideal conducting diodes; a diode event function beyond the unarmed threshold at an interval start fires |
| `steady_start`, `n_settle` | `'direct'`, 25 | start mode of `route='newton'` (`'direct'` or `'settled'`), periods of the settling phase |
| `rec_steps_max`, `piece_steps_full` | 20000, 2048 | a recorded interval is split after this many standard steps; a piece with more steps keeps N x N step sums (`0` = never) |
| `exact_peaks`, `refine_moments`, `refine_samples` | `True` | output extras (see `set_extras`) |
| `lazy_powers`, `canonical_peaks`, `block_dynamics`, `event_search`, `lazy_recording`, `track_gate_edits` | off | opt-in switches of `README.md` |

Methods:

| Signature | Meaning, parameters, returns |
|---|---|
| `transient(t_end, x0=None, t0=0.0, key0=None, record=True, nsamp=200, gv0=None, pending0=None, suppress0=None)` | section 7 of the guide. Returns a `Result` (`record=True`), a `Result` with deferred integrals (`'lazy'`) or the raw run dict (`False`: keys `z x key key_start gv gv_next gv_end Jz t n_ev pending section_hit x_start dx jac_bad jac_nonsmooth suppress delayed start_jumps start_jump_energy stiffness source_jumps`). `Result` extras: `final_key`, `final_gv`, `final_pending`, `final_suppress`. `InputError`: `t_end <= t0`, `x0` of wrong length or unknown state name, `nsamp` outside `1 .. 2^31 - 1` |
| `steady_state(*args, homotopy=None, **kw)` | periodic steady state; `args` / `kw` are `x0, key0, tol=1e-9, max_iter=300, n_init=3, nsamp=1000, record=True, verbose=False, jacobian='exact', max_transient=3000, gv0=None, pending0=None, symmetry=False, origin='auto', suppress0=None, nper=1, orbit='stable', route=None` and the wrapper arguments `attractor=True`, `aperiodic='refuse'`, `snap=None`; table in section 8.1 of the guide. Returns a `Result` or `(x0, key, info)` when `record=False`. Raises `ConvergenceError` (`UnstableOrbitError`, `StructureError`), `QuasiPeriodicError`, `SymmetryError`, `InputError`, `SingularConfigError`, `ChatteringError` |
| `steady_state_autonomous(section, x0=None, gv0=None, t_max=None, tol=1e-09, max_iter=40, n_init=5, nsamp=1000, record=True, verbose=False, pending0=None, key0=None, suppress0=None, max_transient=3000, nper=1, **kw)` | free-running orbit on the section of the trigger named `section`; `kw`: `aperiodic` (`'refuse'`, `'hold'`) and `orbit`; other keywords raise `TypeError`; a circuit with clocks raises `InputError` |
| `steady_state_continuation(param, target, **kw)` | `pwlsim.continuation(self, param, target, **kw)` |
| `add_trigger(name, expr, gate, value, direction=1, delay=0.0, const=0.0)` | when `expr + const` crosses 0 in `direction` (`+1`, `-1`, `0`) the gate takes `value` after `delay` [s]; returns the trigger; clears the caches; `InputError` for an unknown gate or a gate written by the discrete layer |
| `set_timing(T, gates=None)` | compile another period and schedule, keeping configuration data |
| `set_symmetry(pairs=(), nodes=(), negate=(), keep=(), check=True)` | declare `x(T/2) = S x(0)`; returns the symmetry data dict; `PWLError` for an undetermined image; `clear_symmetry()` removes it |
| `period_map(x0, key0=None, jac=True)` | three-tuple: `x(T)`, the exact monodromy `dx(T)/dx(0)` (`None` with `jac=False`), and the raw run dict |
| `set_extras(profile=None, **switches)`, `extras()` | profile `'full'` or `'search'`; switches `exact_peaks`, `refine_moments`, `refine_samples`; returns `{switch: bool}` |
| `backend_stats()` | `{'cpp': n, 'python': n, 'fallback': {reason: n}}` |
| `cache_stats()`, `configuration_count()`, `clear_cache()` | residency and counters of the configuration cache (the fields count differently on the two backends); number of configurations; release all configuration data (results stay valid) |
| `event_search_counts()` | counters of the opt-in event search |

Engine views (read-only; contracts in the docstrings and `tests/integration/test_views.py`, `test_replay_views.py`):

| Signature | Returns |
|---|---|
| `configuration(key)` | read-only realisation (`ConfigurationView`) of a physical configuration key |
| `consistent_key(z, key, forced=())` | the consistent configuration key at `z = [x; u]` starting from `key` (the instantaneous complementarity solver); `PWLError` (`NonUniqueConfigError`) when none |
| `event_label(kind, element)` | `(event kind name, element name)` of a guard id |
| `gate_edges(t0, t1)`, `gate_edges_at(t)` | scheduled gate changes strictly inside `(t0, t1)` as `[(t, [(gate index, value), ...]), ...]`; at the instant `t` (mod `T`, within `1e-12 T`) as `[(gate index, value), ...]` |
| `pending_actions(pending)`, `suppressed_guards(names)` | pending actions as `[(t, gate index, value)]` sorted by `t` (`InputError` for an unknown gate); trigger names to `frozenset` of guard ids |
| `replay(x0, t0, t1, key0=None, jac=False, gv0=None, pending0=None, suppress0=None, section=None, nsec=1)` | advance the state without recording: the raw run dict (`x z t key key_start gv Jz x_start dx jac_bad n_ev pending delayed suppress section_hit start_jumps start_jump_energy stiffness`) |
| `source_vector()` | the source vector `u` of the live circuit (a copy); `1.0` at the constant column |

### Result

Returned by `transient`, `steady_state`, `steady_state_autonomous`, `pwlx.netlist.simulate` and `pwlsim.continuation`.
Class `pwlsim.Result` (Python backend) or the equivalent result class of the C++ backend; both have the same public
members. Attributes: `kind` (`'transient'`, `'steady_state'`, `'autonomous'`), `t0`, `t1`, `span`, `T`, `x0`, `x1`
(state vectors in `sim.state_names` order), `u` (source vector at `t0`), `key0`, `key1`, `gv0`, `pieces` (the exact
intervals, with `ta`, `tb`, `aid`), `samples_raw`, `events`, `info` (dict; keys in section 8.2 of the guide), `el_names`,
`sw_names`, `sim`, `net`; steady states also `key_start`; transients `final_key`, `final_gv`, `final_pending`,
`final_suppress`.

| Signature | Returns |
|---|---|
| `avg(expr)`, `rms(expr)`, `mean_square(expr)` | float; exact over the span |
| `integral(expr)`, `integral_sq(expr)`, `integral_prod(ea, eb)` | float: `int y dt`, `int y^2 dt`, `int ya yb dt` |
| `power(name)`, `energy(name)` | float: average power absorbed by element `name` (passive sign convention), energy `int v i dt` [J] |
| `stored_energy(z=None, which='end')` | float [J] stored in the elements at the end or start (or at `z`) |
| `losses()` | `{name: W}` for every `R`, `SW`, `D` |
| `balance()` | dict `P_in`, `P_sink`, `P_diss`, `P_store`, `P_store_elements`, `residual`, `rel`, `tellegen`, `storage_check` (W; `rel` dimensionless) |
| `peak(expr, ncand=3, exact=None)` | dict `min`, `max`, `t_min`, `t_max`; `exact=False` uses the sampled method (default: the simulator's `exact_peaks`) |
| `extrema(expr)` | `(min, max)` |
| `value(expr, which='start')` | float at `t0+` or `t1-`; `InputError` for another `which` |
| `fourier(expr, nmax, T=None, method='auto', info=False)` | complex array `c_0 .. c_nmax`, `c_k = (1/T) int y e^{-jkwt} dt`; `T > 0` defaults to the span; `method` `'auto'`, `'resolvent'`, `'eform'`; `info=True` returns `(c, dict(eform, evaluations, error_bound, scale, parseval))` |
| `harmonic_rms(expr, nmax, method='auto')` | array `[|dc|, rms of harmonic 1, ...]` |
| `wave(expr, events=True)`, `samples(expr)` | `(t, y)`: uniform samples plus the limits on both sides of every piece boundary; uniform samples only |
| `integral_wave(expr)` | `(t, y)`: cumulative exact integral at the uniform sample times |
| `flux(expr, turns=1.0, remove_mean=True)` | `(t, lambda)` [Wb] |
| `split(name)` | `{'on': {...}, 'off': {...}}` with `t`, `int_i`, `int_i2`, `int_vi`; `PWLError` if `name` is not a switch or diode |
| `switching(element)` | list of dicts: `t`, `old`, `new`, `kind`, `v_before`, `i_before`, `v_after`, `i_after`, `didt_before`, `dvdt_before` (+ recovery keys); `PWLError` if not a switch or diode |
| `event_table(elements=None, kinds=None)` | `[(t, kind, changes, {element: (v_before, i_before, v_after, i_after, di/dt)})]` |
| `state(which='start')` | `{state name: value}` |
| `state_at(piece, tau)` | state `z = [x; u]` at `piece.ta + tau`, `0 <= tau <= piece.tb - piece.ta` |
| `audit(rtol=1e-06)` | dict `ok`, `worst`, `v_excess`, `v_diode`, `v_t`, `i_negative`, `i_diode`, `i_t`, `reverse_charge`, `reverse_diode` |
| `output_coefficients(expr)` | `(coefficient array, constant)`: the output row |
| `piece_configuration(piece)` | `ConfigurationView` of the piece's configuration |
| `summary(exprs=())` | multi-line text |
| `code_stamp()` | identity string `pwlsim-exec:<hash>:<json>` |
| `extras_in_force()` | `{switch: bool}` under which the result evaluates its quantities |

An unknown output name in any `expr` raises `InputError` that lists examples of output names.

### ac_analysis and ACResult

```python
ac_analysis(ckt, freqs, drive=None, states=None, replace=None, bias=None, key=None, operating_point=None)
```

Parameters and the returned `ACResult` are described in section 10 of the guide. `freqs`: scalar or array [Hz], `>= 0`.
Raises `PWLError` when `states`, `replace` or `bias` name an element of the wrong kind or the same element twice, for a
switching orbit as `operating_point`, a pole at `f = 0` that the drive excites, a pencil singular at a requested
frequency, and sampled blocks. Python layers only (the backend enters through the operating point).

`ACResult` members: `f` (frequencies), `value(expr)`, `v(node)`, `vel(name)`, `i(name)`, `state(name)`,
`power(name)` (`Re(V I*) / 2`), `zin(source)`, `transfer(expr, source)`, `configuration`, `floating`, `work`. All
return complex arrays over `f` (`power`: real).

`cq_capacitance(qv, v, kind='small')` -> float [F]: `'small'` incremental `dq/dv` (mean of the two slopes at a
breakpoint), `'charge'` `Q(v)/v`, `'energy'` `2 E(v) / v^2`.
`fha_initial_state(sim, freq, drive, states=None, replace=None, bias=None, dc=None)` -> `{state name: value}`.

### continuation and sweeps

`continuation(sim, param, target, start=None, x0=None, key0=None, steps=None, scale='auto', max_halvings=10,
record=True, verbose=False, section=None, **kw)`: section 8.3 of the guide. Returns a `Result` (`record=True`) or
`(x0, key, info)`; `info['continuation']` lists `dict(value, ok, iterations, cpu, error)` per step. `ConvergenceError`
on failure (parameter restored); `InputError` is re-raised at once.

`SweepPool(build, workers=2, solve=None, measure=None, start_method='spawn', mode='process')`: pool that keeps one
`Simulator` per worker. `mode`: `'process'`, `'thread'` (shared C++ cache), `'auto'`; `workers == 1` runs in the
calling process. Methods: `map(points, groups=None, warm=True, chunk=None, info=False)` returns results in point order
(`info=True`: also per-point dicts `pid`, `cpu_s`, `configs_built`, `cache`, `t_build`, `worker_points`); `warm`: `True`,
`'carry'` or `False`; `close(cancel=False)`. A context manager. `build`, `solve`, `measure` are callables, `(path, name)`
or `'path.py:name'`.
`sweep(build, points, workers=2, solve=None, measure=None, groups=None, warm=True, chunk=None, info=False,
start_method='spawn', mode='process')` is the one-shot form. A point of the default solve is
`{element: value | {param: value}, 'T': period, 'gates': schedule or callable(T), 'kw': {steady_state arguments}}`.
`SweepFailure(index, point, error, message, traceback='')`: falsy placeholder for a failed point.

### Exceptions

`PWLError(Exception)`; `InputError(PWLError, ValueError)`; `QuasiPeriodicError(InputError)` (`ratios`);
`pwlsim.discrete.LogicLoopError` is exported as `pwlsim.LogicLoopError` (`InputError`; `nodes`);
`SingularConfigError(PWLError)`; `ChatteringError(PWLError)`; `EventDensityError(ChatteringError)` (`events`,
`periods`, `limit`, `top`); `ConsistencyError(PWLError)` (`diodes`, `key`, `idx`); `NonUniqueConfigError(ConsistencyError)`;
`ConvergenceError(PWLError)` (`engine_errors`, `last_engine_error`, `subharmonic`); `UnstableOrbitError(ConvergenceError)`
(`unstable`, `periods`, `attractor`); `StructureError(ConvergenceError)` (`structures`, `cycle`);
`SymmetryError(PWLError)`; `StructureError`. Meanings and responses: section 12 of the guide.

### Process-level functions and constants

| Name | Meaning |
|---|---|
| `set_backend(name)`, `get_backend()`, `cpp_available()` | backend preference (`'auto'`, `'cpp'`, `'python'`; `ValueError` otherwise); the preference in force; whether the C++ core loads |
| `blas_check(fix=True)` | dict `lib`, `threads`, `numpy_preloaded`, `env`, `thread_symbol`, `ok`; with `fix` limits OpenBLAS to one thread and warns once |
| `BLAS_INFO` | the `blas_check` dict taken at import |
| `set_phase_hook(hook)` | register `hook(name)` called with `'cold'` / `'warm'` at the start of the outermost steady-state solve, `'homotopy'` at `continuation`, and with the previous phase at the end; returns the hook it replaces; never affects a solve |
| `register_stamp_switch(name, environment, default='off')` | state a switch of a user library in every execution stamp; `ValueError` for a conflicting definition |
| `expm_e(M, tau, levels=0, theta=0.25)` | `e^{M tau} - I` by Taylor expansion at `tau 2^-s` and doublings; with `levels > 0` the stack of `tau 2^-j`; accepts complex and stacked matrices |
| `TOL_EVENT_ABS = 1e-12`, `TOL_EVENT_REL = 1e-9` | event tolerance constants (assignable; effect at the next solve) |
| `INF`, `__version__`, `PACKAGE_VERSION`, `PWLSIM_VERSION` | `math.inf`, version strings (not assignable) |
| `EV_DON`=0, `EV_QOFF`=1, `EV_DOFF`=2, `EV_IRR`=3, `EV_CQUP`=4, `EV_CQDN`=5, `EV_TRIG`=6, `EV_HOLD`=7, `EV_RELEASE`=8, `EV_SLEW`=9, `EV_TRACK`=10 | guard kinds: diode on, off at `q = 0`, off at `i = 0`, current zero while recovering, CQ segment up / down, trigger, integrator at limit / released, rate limit, rate limiter tracking |
| `ztf_realisation(num, den)`, `zinv_to_z(b, a)`, `integrator_tf(form, ts, gain=1.0)`, `differentiator_tf(form, ts, gain=1.0)` | z-domain helpers: controllable canonical realisation `(Ad, Bd, Cd, Dd)`; descending-power coefficients from `z^-1` coefficients; `(num, den)` of a discrete integrator / differentiator (`form` `'forward'`, `'backward'`, `'tustin'`) |
| `reduction_blocks(net, G, key)` | structural part of the index reduction of the MNA matrix G of configuration key: a list with one block [kind, row indices, left null basis on those rows, the same basis on all rows, free directions, pivot order] per loop / cut-set group (kind 'loop', 'cut', 'mixed') |
| `pwlsim.provenance.execution_stamp(simulator=None, options=None, backend=None, extras=None)`, `stamp_switches()`, `python_layers_digest()` | stamp string; the switches in force as `(name, environment variable, default)`; digest of the Python layers |


## pwlx.netlist

`import pwlx.netlist as N`. Dialect and tasks: section 13 of the guide. Public names: the 32 names of `__all__`. Heavy
modules (solvers, writers) are imported on first use of the name that needs them.

| Signature | Parameters | Returns | Raises |
|---|---|---|---|
| `parse(text, filename='<string>')` | `text` deck text; `filename` used in positions | `Document(cards, file)`: immutable syntax tree | `NetlistSyntaxError` |
| `load(path)` | file path (UTF-8, BOM allowed) | `Document` with `.include` and `.lib "path" section` expanded relative to the including file | `ElaborationError` (unreadable file, include cycle, nesting over 64, library section not found exactly once), `NetlistSyntaxError` |
| `elaborate(document, parameters=None)` | `parameters`: `{name: value}` overriding `.param` values; every name must be declared | `Deck(title, elements, period, gates, analysis, measures, parameters, pos)` | `ElaborationError`, `TopologyError` |
| `simulate(deck, *, nsamp=None)` | `nsamp`: positive integer, uniform samples per reference period (default 1000 `.steady`, 200 `.tran`) | `pwlsim.Result` (`.tran`, `.steady`) or `pwlsim.ACResult` (`.ac`); tabulated laws are reported in `result.info['tabulation']` | `ElaborationError` (no analysis, empty circuit, bad `nsamp`, a mode block with `.ac`), `QuasiPeriodicError`, engine errors |
| `simulator(deck, **options)` | `options`: `Simulator` keyword arguments (`precision=`, `backend=`, ...) | a configured `pwlsim.Simulator` (sensed switches start from the gate state consistent with their hysteresis) | `ElaborationError` |
| `to_circuit(deck)` | | a `pwlsim.Circuit`; every card except sensed switches; timing in `deck.period`, `deck.gates` | `ElaborationError` |
| `measurements(deck, result)` | a time-domain `Result` of the deck | `{measure name: float}` | `ElaborationError` for an AC result |
| `sweep_points(document, parameters=None)` | | iterator of the absolute parameter dicts of the `.step` grid in nested order (the first `.step` is the outermost loop) | `ElaborationError` (undeclared or duplicate step parameter) |
| `run(document, *, parameters=None, nsamp=None)` | | list with one `OperatingPoint(parameters, result, measures)` or `pwlsim.SweepFailure` per point; solved in the calling process | |
| `write(value, *, period=None, gates=None, tran_stop=None)` | `value`: `Deck` or `Circuit`; `period` [s], `gates` for a `Circuit` steady state; `tran_stop` [s] target transient | canonical deck text | `ExportError` |
| `write_ngspice(value, *, period=None, gates=None, tran_stop=None, clock_edge_fraction=2e-05, explicit_until=None)` | `clock_edge_fraction`: ramp width of an instantaneous edge as a fraction of the period; `explicit_until` [s]: write every repeating `PWL` as an explicit table up to that time | ngspice deck text | `ExportError` (section 13.4 of the guide) |
| `write_simplis(value, *, period=None, gates=None, tran_stop=None, r_min=1e-06)` | `r_min` [ohm]: the resistance written for `ron = 0` | SIMPLIS deck text | `ExportError` |
| `write_frequency_decks(deck, writer)` | `writer`: `write_ngspice` or `write_simplis` | iterator of `(frequency [Hz], deck text)` in the original order, repeats kept | `ExportError` |
| `read_simplis(text, filename='<string>', *, strict=False)`, `parse_simplis(...)` (same function) | `strict=True` raises on the first unsupported card; otherwise unsupported cards are skipped and listed in a `UserWarning` | `Deck` | `NetlistError` |
| `parse_expression(text, filename='<expression>')` | expression text of the deck language | `Expr` tree | `NetlistSyntaxError` |
| `evaluate(expr, lookup=None)` | `lookup`: mapping or resolver of parameter names | float; no Python code is executed | `ElaborationError` |
| `parse_sxsch(text, *, path='<string>')`, `read_sxsch(path)` | SIMetrix schematic text / file | `SXDocument(path, symbols, instances, wires, simulator_text, metadata)`; methods `symbol_for(instance)`, `resolved_netnames(instance)`, `connectivity()` -> `SXConnectivity(floating_pins, unknown_symbols, pin_count_mismatches, unnamed_wires)` (`.ok`), `cards()` (deck cards as text), `unsupported_instances()` | |

Value classes (frozen dataclasses): `SXPin(name, order, x, y, attributes)`, `SXProperty(name, value, attributes)`,
`SXSymbol(name, attributes, pins, properties)` (`pin_names`, `property(name, default=None)`),
`SXInstance(type, name, attributes, properties, netnames)` (`x`, `y`, `orient`, `property(...)`),
`SXWire(x1, y1, x2, y2, net, branch, attributes, properties)`, `SXConnectivity`, `SXDocument`.
`OperatingPoint(parameters: dict, result, measures: dict)`: one point of `run`.

`Deck` fields: `title`; `elements`: tuple of `Device(pos, kind, name, nodes, values, refs, form, params, ac)` with
evaluated floats; `period` [s] or `None`; `gates`: `{gate: schedule}`; `analysis`: `Analysis(pos, kind, values, mode)`
with `kind` `'tran'`, `'steady'` or `'ac'` or `None`; `measures`: tuple of `Measurement(pos, name, op, probe, refs, edge,
values)`; `parameters`: the evaluated `.param` values; `pos`. `Position(file, line, column)` prints as `file:line:column`.

Exceptions: `NetlistError(pos, message)` (a `ValueError`; attributes `pos`, `message`) with the subclasses
`NetlistSyntaxError`, `ElaborationError`, `TopologyError` (an `ElaborationError`) and `ExportError`.
`pwlx.netlist.NetlistError` does not derive from `pwlsim.PWLError`; engine errors raised while simulating a deck are
`PWLError` subclasses, except that `.steady` with an aperiodic source raises `ElaborationError` suggesting `.steady HOLD`.

## pwlx.analysis

One-call analyses and their result types. `system` is a `pwlsim.Circuit` (wrapped in a `Simulator` built with `period=`, `gates=` and
`simulator_options=`; without a period one second is used), a `pwlsim.Simulator` (used as it is; `period`, `gates`, `simulator_options` are ignored),
or an object with a `ckt` attribute that is a `Circuit`; any other object raises `TypeError`. A netlist `Deck` is accepted by `dc_operating_point`,
`transient`, `periodic` and `ac_dc`, which run `pwlx.netlist` on it and ignore most other keyword arguments (`dc_sweep` and `time_fra` do not take a deck).
A *measure* is an expression string (read with `Result.avg`) or a callable of the result, given as `{name: measure}`. Result wrappers delegate the attributes they do not
define to the wrapped `pwlsim` result. In the package namespace `pwlx.analysis.measure` is the function `measure`, not the submodule.

### Result types

| Name and signature | Meaning, units, return value, exceptions |
|---|---|
| `AnalysisResult(raw: Any, name: str = 'analysis', scalars: dict[str, Any] = <factory>, waveforms: dict[str, tuple[ndarray, ndarray]] = <factory>, metadata: dict[str, Any] = <factory>)` | Wrapper of an engine result: `raw`; `name`; `scalars` (`{measure: float}`); `waveforms` (`{str(expr): (t, y)}`); `metadata`. Attributes and items that the wrapper does not define are read from `raw`. |
| `AnalysisResult.result` (property) | `raw`. |
| `AnalysisResult.wave(expr, events=True)` | `raw.wave(expr, events)` when `raw` has `wave`, else `waveforms[expr]` (`KeyError` if absent). |
| `AnalysisResult.measure(operation, *args, **kwargs)` | `measure(raw, operation, *args, **kwargs)` (see `measure`). |
| `AnalysisResult.summary(exprs=())` | `raw.summary(exprs)` when `raw` has it, else a text of the `scalars`. |
| `RunResult(results: tuple[Any, ...], name: str = 'transient', metadata: dict[str, Any] = <factory>)` | Contiguous transient results in time order (`ValueError` if empty). `raw` and `final` are the last result; `t0`, `t1`, `span` [s] and `events` (all results') are properties; other attributes are read from the last result. |
| `RunResult.wave(expr, events=True)` | `(t, y)` joined over the results; from the second result on only samples with `t` greater than the `t1` of the previous result are kept. |
| `RunResult.samples(expr)` | `wave(expr, events=False)`. |
| `RunResult.average(expr)` | `measure.average(self, expr)`: trapezoid mean of the joined waveform. |
| `RunResult.rms(expr)` | `measure.rms(self, expr)`: rms of the joined waveform (trapezoid). |
| `RunResult.raw`, `RunResult.final`, `RunResult.t0`, `RunResult.t1`, `RunResult.span`, `RunResult.events` (properties) | |
| `DCResult(solutions: tuple[Any, ...], gates: tuple[Mapping[str, int], ...], values: tuple[dict[str, float], ...], selected: int = 0, metadata: dict[str, Any] = <factory>)` | One entry per admissible switch assignment: `solutions` (steady-state results), `gates` (`{gate: 0/1}`), `values` (`{measure: float}`), `selected`, `metadata` (`branches`, `switch_gates`, `states`: per solution `{element: bool}` of switches and diodes in the first piece). `raw` and `result` are `solutions[selected]`; iteration gives `solutions`; other attributes are read from `raw`. |
| `DCResult.branch(index)` | `solutions[index]` (`IndexError` out of range). |
| `DCResult.raw`, `DCResult.result` (properties) | |
| `DCSweepResult(parameter: str, values: ndarray, forward: tuple[Any, ...], reverse: tuple[Any, ...], forward_measurements: dict[str, ndarray], reverse_measurements: dict[str, ndarray], metadata: dict[str, Any] = <factory>)` | `forward` and `forward_measurements` follow the order of `values`; `reverse` and `reverse_measurements` are in the order solved: element k belongs to `values[n-1-k]`. With `both_directions=False` they are the forward objects. `measurements` are `{name: float array}`. |
| `DCSweepResult.hysteresis` (property) | `{name: (forward array, reverse array)}`; the reverse array is not reordered. |
| `ACResult(raw: Any, frequencies: ndarray, transfers: dict[str, ndarray] = <factory>, poles: ndarray \| None = None, zeros: ndarray \| None = None, metadata: dict[str, Any] = <factory>)` | Wrapper of a `pwlsim.ACResult`: `raw`, `frequencies` [Hz], `poles`, `zeros` (or `None`), `metadata`. Attributes it does not define are read from `raw`. Units of `poles` / `zeros`: see `ac_dc`. |
| `ACResult.f` (property) | `frequencies`. |
| `ACResult.transfer(output, source)` | `raw.transfer(output, source)`: complex array over `f`. |
| `ACResult.magnitude(output, source)` | `abs(transfer)` (linear). |
| `ACResult.phase(output, source, degrees=True)` | Unwrapped phase of `transfer`, in degrees (`degrees=True`) or radians. |
| `ACResult.bode(output, source)` | `(20 log10 abs(transfer), unwrapped phase in degrees)`. |
| `ACResult.impedance(source)` | `raw.zin(source)`. |
| `FRAResult(frequencies, gain, details=())` | Frequency response of `time_fra`: `f` and `frequencies` [Hz], `gain` (complex), `details` (one dict per frequency: `settle_cycles`, `measurement_cycles`, `remaining`). |
| `FRAResult.transfer(output=None, source=None)` | A copy of `gain`; the arguments are ignored. |
| `FRAResult.bode()` | `(dB, unwrapped phase in degrees)` of `gain`. |
| `SweepResult(points: tuple[dict, ...], results: tuple, scalars: dict[str, ndarray] = <factory>, waveforms: tuple[dict, ...] = (), failures: tuple[tuple[int, str], ...] = ())` | `points`, `results` (`None` for a failed point), `scalars` (`{name: array}`), `waveforms`, `failures` (`[(index, 'Type: message')]`). `require_complete()` returns itself or raises `RuntimeError` listing the failures. |
| `SweepResult.require_complete()` | Returns `self`; `RuntimeError` if any point failed. |
| `SteadyStateReport(result: object, efficiency: float, losses: dict[str, float], ripple: dict[str, float], stress: dict[str, dict[str, float]], switching: dict[str, tuple[dict, ...]], balance: dict[str, float])` | `result`, `efficiency`, `losses` (`{element: W}`), `ripple` (`{expr: peak-to-peak}`), `stress` (`{element: {v_peak, v_rms, v_average, i_peak, i_rms, i_average}}`), `switching` (`{switch or diode: rows of Result.switching plus 'commutation': 'soft' \| 'hard'}`), `balance`. |
| `FrequencyAnalysis(frequencies: ndarray, response: ndarray, margins: object = None, model: object = None)` | `frequencies` [Hz], `response` (complex: loop gain, transfer or impedance in ohm), `margins` (`Margins` for `loop_gain`, else `None`), `model` (the `PeriodicModel`). |
| `AveragedModel(frequencies: ndarray, response: ndarray, poles: ndarray, zeros: ndarray, numerator: ndarray, denominator: ndarray)` | Rational fit: `frequencies`, `response`, `poles`, `zeros` (roots in `s = 2j pi f`, rad/s), `numerator` and `denominator` (highest power first, denominator monic). Calling it with `f` [Hz] gives `numerator(s) / denominator(s)`. |
| `Snapshot(time: float, state: ndarray, key: tuple, gates: object, pending: list, suppress: object, sources: dict[str, float], period: float, gate_values: object = None, metadata: dict = <factory>)` | Saved end state of a transient: `time` [s], `state`, `key`, `gates`, `pending`, `suppress`, `sources` (`{V/I name: value}`), `period`, `gate_values`, `metadata`. |
| `Snapshot.from_result(result)` | Snapshot of a transient `Result` (`t1`, `x1`, `final_*`). |
| `Snapshot.save(path)` | Writes the snapshot with `pickle`. |
| `Snapshot.load(path)` | Reads a snapshot written by `save` (`pickle`: load only files you trust); `TypeError` for another object. |
| `PlanResult(rows: list[dict])` | `rows`: dicts `name`, `analysis`, `value`, `pass`, `reason`. `passed` and `failed` are counts; `text()` and `csv()` format the rows. |
| `PlanResult.csv()` |  |
| `PlanResult.text()` |  |
| `PlanResult.passed`, `PlanResult.failed` (properties) | |
| `PlanTest(name: str, analysis: str = '', parameters: dict = <factory>, measure: object = None, limit: object = None, condition: object = None, objective: str = '')` | One plan row: `name`, `analysis`, `parameters` (dict), `measure`, `limit`, `condition`, `objective`. |

### Analyses

| Name and signature | Meaning, units, return value, exceptions |
|---|---|
| `as_simulator(system, *, period=None, gates=None, simulator_options=None)` | Returns `(simulator, circuit)`. A `Simulator`, or an object whose `ckt` attribute is a `Circuit`, is returned as it is and `period`, `gates`, `simulator_options` are ignored. A `Circuit` is wrapped in `Simulator(circuit, period [s], gates or {}, **simulator_options)`; `period=None` gives 1.0 s. Any other object: `TypeError`. |
| `dc_operating_point(system, *, period=None, gates=None, branches=True, measures=None, nsamp=2, **solve_options)` | Static operating point; returns a `DCResult`. `system`: `Circuit`, `Simulator` or deck. A constant gate schedule counts as a fixed switch state; a schedule with edges raises `ValueError` naming the gate. With `branches=True` every 0/1 assignment of the switch gates not fixed by `gates` is solved (2^k solves for k free gates; each on a clone of a `Circuit` input); `False` solves the fixed assignment only. `measures`: `{name: expression or callable}` or one callable. `nsamp` and `**solve_options` go to `steady_state`. A `Circuit` input is cloned with its public constructors; an element kind other than R, C, CQ, L, K, XF, V, I, SW, D raises `TypeError`. A deck input ignores `period`, `gates`, `branches`. Aliases: `dc`, `operating_point`. |
| `dc_sweep(system, parameter, values, *, measures=None, both_directions=True, period=None, gates=None, **solve_options)` | DC transfer curve; returns a `DCSweepResult`. `parameter`: name of a `V`, `I`, `R`, `C`, `L`, `CQ`, `K` or `XF` element (else `ValueError`); `values`: finite 1-D sequence in the unit of that element (else `ValueError`); `measures`: a mapping only. Each point is warm-started from the previous one (`n_init=0`), with a cold retry on an engine error; with `both_directions=True` a second pass runs from the last value to the first. The element value is restored afterwards. A deck is not accepted (`TypeError`). Aliases: `sweep_dc`. |
| `ac_dc(system, frequencies, *, drive=None, output=None, source=None, states=None, bias=None, period=None, gates=None, operating_point=None, poles_zeros=True)` | Phasor analysis at the DC operating point; returns an `ACResult`. `drive`, `states`, `bias` as for `pwlsim.ac_analysis`; `operating_point`: a result of one configuration (default: `dc_operating_point(sim, branches=False)`); `output`, `source`: if both are given a rational model is fitted to `raw.transfer(output, source)`. `poles`: eigenvalues of the first piece's state matrix divided by 2 pi (Hz-equivalent), else the fitted poles, which are roots in `s = 2j pi f` (rad/s); `zeros` from the fit (rad/s). `poles_zeros=False` leaves both `None`. A deck input runs `pwlx.netlist` AC and ignores every other argument. Aliases: `ac_analysis`. |
| `ac(system, frequencies, **options)` | Short name for classical AC at the DC operating point. Aliases: `linear_ac`. |
| `dc_ac(system, frequencies, **options)` | Descriptive alias used by test plans that distinguish DC-biased AC. |
| `ac_periodic(orbit, inputs, outputs, *, section=None)` | `pwlx.smallsignal.linearize(orbit, inputs, outputs, section=section)` wrapped in an `AnalysisResult` named `'ac_periodic'`; `orbit` may be an `AnalysisResult`. Aliases: `small_signal`. |
| `periodic(system, *, period=None, gates=None, initial=None, autonomous_section=None, nsamp=1000, measures=None, outputs=(), **options)` | Periodic operating point; returns an `AnalysisResult` (`scalars` from `measures`, `waveforms` from `outputs`). With `autonomous_section=None` it calls `steady_state(nsamp=nsamp, x0=initial, **options)`, else `steady_state_autonomous(autonomous_section, ...)`. A deck input ignores everything except `nsamp`. Aliases: `pop`, `steady_state`. |
| `autonomous(system, section, *, period=None, gates=None, initial=None, nsamp=1000, **options)` | `periodic(..., autonomous_section=section)`. |
| `transient(system, stop, *, period=None, gates=None, initial=None, start=0.0, nsamp=200, record=True, simulator_options=None, measures=None, outputs=(), **options)` | Transient; returns an `AnalysisResult` named `'transient'`: `sim.transient(stop [s], t0=start, x0=initial, nsamp, record, **options)`; `outputs` are stored as `waveforms` when `record` is true. A deck input runs the deck's analysis and ignores `stop`, `start`, `initial` and the rest. Aliases: `transient_analysis`. |
| `quasiperiodic(system, periods, stop, *, beat_signal=None, period=None, gates=None, initial=None, nsamp=200, decimate=1, threshold=None)` | Long transient for several clocks. `periods`: at least two positive finite clock periods [s]; the beat frequency is the smallest difference of the clock frequencies (`beat_period` is `inf` if it is 0). Runs `transient(system, stop, ...)` with `nsamp // decimate` samples and adds `periods`, `beat_frequency`, `beat_period` and `measured_beat` (from `measure.frequency` of `beat_signal`, else NaN) to `metadata`. Aliases: `quasi_periodic`. |
| `time_fra(system, frequencies, *, source, output, amplitude=1.0, cycles=8, samples_per_cycle=32, period=None, gates=None, initial=None, settle_cycles=0, source_offset=None, rtol=1e-06, max_settle_cycles=2000)` | Frequency response measured by piecewise-constant injection into the time domain; returns an `AnalysisResult` named `'time_fra'` over an `FRAResult`. `frequencies` [Hz] positive finite; `source`: name of a `V` or `I` source; `output`: expression; `amplitude`: finite non-zero, in source units; `cycles`: minimum measurement cycles; `samples_per_cycle`: hold steps per injection cycle, at least 8 (smaller values are raised to 8); `settle_cycles`: minimum cycles before settling is judged; `rtol`: settling tolerance relative to the gain; `source_offset`: dc level (default the source value); `max_settle_cycles`: `ValueError` if not settled. The source's law is restored afterwards. A deck is not accepted. |

### Waveform measures

Functions of `data` (a `pwlsim.Result` or `AnalysisResult` with an expression `expr`, a `RunResult`, a mapping with `"time"` and `"value"`, or a `(time, values)` pair; time in seconds). A `Result` with `expr` gives exact values where noted; every other form is evaluated on the samples. `ValueError` if `expr` is missing for a result, or for non-finite or decreasing time.

| Name and signature | Meaning, units, return value, exceptions |
|---|---|
| `measure(data, operation, *args, **kwargs)` | `measure(data, operation, *args, **kwargs)`: `operation` a mapping `{name: operation}` (returns a dict), a callable (called as `operation(data, ...)`), or the name of a function of this module (case-insensitive; `-` and space as `_`; aliases `mean`/`avg`, `p2p`/`peakpeak`, `min`, `max`, `settling`, `risetime`, `falltime`); unknown name: `ValueError`. |
| `integral(data, expr=None)` | `int y dt`: exact (`raw.integral(expr)`) for a `Result` or `AnalysisResult` with `expr`, else the trapezoid of the waveform. |
| `average(data, expr=None)` | Mean: exact (`raw.avg`) for a `Result` with `expr`, else the trapezoid mean of the waveform. Aliases: `mean`. |
| `rms(data, expr=None)` | Rms: exact (`raw.rms`) for a `Result` with `expr`, else the trapezoid rms. |
| `peak(data, expr=None)` | Dict `max`, `t_max`, `min`, `t_min`: exact (`raw.peak`) for a `Result` with `expr`, else from the samples (`argmax`, `argmin`). Aliases: `extrema`. |
| `minimum(data, expr=None)` | `peak(...)['min']`. |
| `maximum(data, expr=None)` | `peak(...)['max']`. |
| `peak_to_peak(data, expr=None)` | `max - min` from `peak`. Aliases: `p2p`. |
| `crossings(data, level=0.0, direction=0, expr=None)` | Array of the times [s] at which the linearly interpolated waveform crosses `level`; `direction` +1 rising, -1 falling, 0 both. |
| `rise_time(data, low=0.1, high=0.9, expr=None, occurrence=1)` | Time from the `low` to the `high` fraction of the min-to-max range on the `occurrence`-th rising edge; `ValueError` if no crossing. |
| `fall_time(data, high=0.9, low=0.1, expr=None, occurrence=1)` | Time from the `high` to the `low` fraction on the `occurrence`-th falling edge; `ValueError` if no crossing. |
| `settling_time(data, band=0.02, reference=None, expr=None, from_end=True)` | Time after the first sample until the waveform stays within `band * abs(reference)` of `reference` (default the last value; absolute `band` if the reference is 0); `from_end=False` returns `inf` if it never settles. |
| `overshoot(data, reference=None, expr=None)` | `max(0, (max - ref) / abs(ref))`, `ref` the last value by default (`max(y, 0)` if `ref` is 0). |
| `undershoot(data, reference=None, expr=None)` | `max(0, (ref - min) / abs(ref))` (`max(-y, 0)` if `ref` is 0). |
| `delay(data_a, data_b=None, level=0.0, direction=1, expr=None)` | Second minus first directed crossing of `level` of one waveform, or the first crossing of `data_b` minus that of `data_a`; `ValueError` if a crossing is missing. |
| `frequency(data, threshold=None, expr=None, direction=1)` | `1 / mean period` between directed crossings of `threshold` (default mid-range) [Hz]; NaN with fewer than two crossings. |
| `duty(data, threshold=None, expr=None, direction=1)` | Fraction of the record with `y >= threshold` (default mid-range); `direction` is not used. |
| `fft(data, expr=None, window='hann', n=None, detrend=True)` | `(frequencies [Hz], spectrum)` of the samples resampled uniformly (the endpoint excluded); `window` `'hann'` (default), `'hamming'`, `'blackman'` or `None` / `'rect'`; `detrend` removes the mean; the spectrum is divided by `sum(window) / 2` (peak amplitude per bin); `n` FFT length (>= 2). |
| `thd(data, expr=None, fundamental=None, window='hann', harmonics=5)` | Ratio of the rms sum of harmonics 2 .. `harmonics` to the fundamental. With `fundamental` [Hz] it projects the samples on `exp(-2j pi n f0 t)`; without it, it takes the largest non-dc FFT bin as the fundamental. |
| `energy(data, expr=None)` | Same as `integral`. |
| `power(data, voltage=None, current=None)` | Average power: for a `Result`, `integral_prod(voltage, current) / span` (exact); `voltage` alone as a str is `raw.power(name)`; for sampled data the mean of the product. `ValueError` if `voltage` or `current` is missing. |
| `efficiency(data, output, input_port)` | `power(output) / -power(input_port)` for element names of a `Result`, else `power(data, *output) / power(data, *input_port)` with `(voltage, current)` pairs; NaN if the input power is 0. |
| `evaluate(expression, signals)` | Evaluates a Python expression string over named signals with empty builtins. Allowed names: `np` (attributes only), `abs`, `min`, `max`, `sqrt`, `sin`, `cos`, `exp`, `log` and the keys of `signals`; another name raises `ValueError`. A callable `expression` is called with `signals`. The expression is executed (`eval`), so do not pass untrusted text. |

### Converter studies

These change element values (sources, loads) between runs and restore them afterwards; `start` is a result to continue from; `nsamp` samples per period.

| Name and signature | Meaning, units, return value, exceptions |
|---|---|
| `steady_state_report(orbit, *, expressions=(), input_port=None, output_port=None, stress_elements=None)` | Report of an orbit. Efficiency = `power(output_port) / -power(input_port)` (input power: the balance's `P_in` if `input_port` is `None`; NaN without `output_port`). `expressions` must be readable; `stress_elements` default to every R, SW, D, L, C, CQ. |
| `startup(system, *, input_source=None, target=None, duration=0.0, points=16, soft_start=None, prebias=None, stop=None, period=None, gates=None, start=None, nsamp=200)` | Transient from zero stored energy (or `prebias`, a state dict) with the sources of `input_source` / `soft_start` ramped in `points` steps over `duration` [s]; a `stop` extends the run; returns a `RunResult`. Source values are restored afterwards. |
| `transient_from_orbit(orbit, duration, *, changes=None, nsamp=200)` | Transient of `duration` [s] from the end of a periodic or autonomous orbit with the element values in `changes` applied (restored afterwards); returns an `AnalysisResult`. Another kind of result: `ValueError`. Aliases: `transient_from_periodic`. |
| `load_step(system, load, initial_value, final_value, duration, *, start=None, period=None, gates=None, nsamp=200)` | Steady state with `load = initial_value`, then a transient of `duration` [s] with `load = final_value`; `start` replaces the steady state; returns an `AnalysisResult` named `'load_step'`. Element values are restored. |
| `load_release(system, load, initial_value, duration, *, period=None, gates=None, start=None, nsamp=200)` | `load_step` with the final value 1e30 for an `R` element and 0.0 for another kind. |
| `line_step(system, source, initial_value, final_value, duration, *, start=None, period=None, gates=None, nsamp=200)` | As `load_step` for a source: steady state at `initial_value`, then `final_value` for `duration` [s]. |
| `line_ramp(system, source, initial_value, final_value, duration, *, points=16, start=None, period=None, gates=None, nsamp=200)` | The source moves linearly from `initial_value` to `final_value` over `duration` [s] in `points` constant steps; returns a `RunResult`. |
| `short_circuit(system, load, *, initial_value=None, short_value=1e-06, duration=0.0, recovery_value=None, recovery_time=None, period=None, gates=None, nsamp=200)` | Steady state at `initial_value`, then `load = short_value` (default 1e-6) for `duration`; with `recovery_time` the load returns to `recovery_value` (default the original); returns a `RunResult`. |
| `shutdown(system, source, *, initial_value=None, duration=0.0, points=16, final_value=0.0, period=None, gates=None, nsamp=200)` | Steady state, then the source ramps to `final_value` (default 0) over `duration` in `points` steps; returns a `RunResult`. |
| `long_transient(system, stop, *, period=None, gates=None, initial=None, nsamp=200, decimate=1, snapshot_interval=None, snapshot_path=None, **options)` | Transient of `stop` [s] with `nsamp // decimate` samples per period; with `snapshot_interval` the run is cut into pieces (a `RunResult`) and a `Snapshot` is kept per piece; `snapshot_path` writes the last. |
| `restart_from_snapshot(system, snapshot, stop, *, period=None, gates=None, nsamp=200)` | Continues a transient from a `Snapshot` (or a path) to `stop` [s]; the snapshot's source values are set on the circuit; returns an `AnalysisResult` named `'restart'`. |
| `loop_gain(orbit, inputs, outputs, injection, frequencies)` | `linearize(orbit, inputs, outputs)` then `model.loop_gain(injection, frequencies)` and `model.margins(...)`; returns a `FrequencyAnalysis`. |
| `control_to_output(orbit, inputs, outputs, input_name, output_name, frequencies)` | `model.transfer(input_name, output_name, frequencies)` of the linearised orbit; returns a `FrequencyAnalysis`. |
| `line_to_output(orbit, inputs, outputs, input_name, output_name, frequencies)` | Same as `control_to_output`. |
| `output_impedance(orbit, inputs, outputs, injection, voltage, current, frequencies)` | `model.impedance(frequencies, injection=, voltage=, current=)` [ohm]; returns a `FrequencyAnalysis`. |
| `input_impedance(orbit, inputs, outputs, injection, voltage, current, frequencies)` | Same as `output_impedance`. |
| `middlebrook_check(output_impedance, source_impedance, *, margin_db=0.0)` | `{'pass': bool, 'minimum_margin_db': float, 'margin_db': array}`: `20 log10 abs(zo / zs)` against `margin_db`; `ValueError` for unequal shapes. |
| `multi_tone(orbit, inputs, outputs, tones, phasors)` | `{f: model.real_tone(f, phasors)}` for each tone [Hz] of the linearised orbit. |
| `averaged_model(frequencies, response, order=2)` | Fits a rational model of `order` poles (default 2) to complex samples `response` at `frequencies` [Hz]; returns an `AveragedModel`; the gain is the least-squares fit. |

### Parameter studies and test plans

| Name and signature | Meaning, units, return value, exceptions |
|---|---|
| `multi_step(analyse, cases, *, measures=None, continue_on_error=True)` | Calls `analyse(point)` (or `analyse(**point)` after a `TypeError`) at every point; `cases`: an iterable of mappings, or a dict of name -> values (Cartesian product). `measures`: dict or one item; a string is looked up in `result.scalars`, else `result.avg`. A failing point is recorded in `failures` and gets NaN (unless `continue_on_error=False`). |
| `monte_carlo(analyse, parameters, n=100, *, seed=None, measures=None, continue_on_error=True)` | `multi_step` on `n` random points (numpy `default_rng(seed)`). A parameter spec: a callable `f(rng)`; a dict with `distribution` or `kind` `'normal'` (`mean`, `sigma`), `'choice'` / `'discrete'` (`values`, `probabilities`), or otherwise uniform (`low`, `high`); a pair `(low, high)`; another sequence (a choice); a constant. |
| `parse_plan(plan)` | Parses a plan from JSON (an object with `tests`, a list, or one test), from a plain text with rows `name \| analysis \| measure \| limit \| key=value ...` (tab also separates; `#` and `*` start comments; `key=value` become float parameters where possible), from a file path or from `PlanTest` objects. |
| `run_plan(plan, *, runner=None, analyse=None, output_csv=None, output_text=None)` | For each test calls `runner(test)` (or `analyse(test.parameters)`); the value is the result itself (no measure), a callable of it, `result.scalars[measure]`, `result.avg(measure)` or `measure(result, name)`. The limit is checked: none; a number (equal within 1e-9 relative); `[low, high]`; a dict with `min`, `max`, `equals`; JSON of those; or a comparison of `x` such as `0.9 <= x <= 1.1` or `< 5`. A failing or unparsable row is recorded with its reason, not raised. `output_csv`, `output_text` write files. |

## pwlx.smallsignal

Small signal of a periodic orbit. `orbit` is a `pwlsim.Result` of `steady_state`, or of `steady_state_autonomous` (then pass its `section` trigger name). `inputs` maps a label to a port or a tuple of ports; `outputs` maps a label to an engine expression.
Frequencies are in hertz, times in seconds, rates in 1/s.

### Ports and probes

| Name and signature | Meaning, units, return value, exceptions |
|---|---|
| `Source(name: str)` | Port: adds 1 V or 1 A to the named independent source. |
| `Threshold(name: str)` | Port: raises the named trigger's threshold by one unit of its comparator expression. |
| `Edge(phase: float, seconds_per_unit: float)` | Port: moves the scheduled edges at clock phase `phase` (cycles) later by `seconds_per_unit` seconds per unit. |
| `Register(name: str)` | Port: adds one unit to the value that the named held register (for example `'pi.y0'`) receives at each of its writes. |
| `Frequency()` | Port: modulates the instantaneous switching frequency in Hz with continuous clock phase. |
| `Injection(input: str, returned: str, driven: str, kind: str = 'voltage')` | Probe: `input` (label of the probe source), `returned` and `driven` (output labels), `kind` `'voltage'` (default) or `'current'` (else `ValueError`). Return ratio: voltage `-returned / driven`, current `+returned / driven`, both as responses to `input`. |
| `DualInjection(voltage: Injection, current: Injection)` | Series voltage probe plus shunt current probe at one interface; `voltage.kind` must be `'voltage'`, `current.kind` `'current'` and their inputs differ (`ValueError`); return ratio `(Tv Ti - 1) / (Tv + Ti + 2)`. |

### Models

| Name and signature | Meaning, units, return value, exceptions |
|---|---|
| `linearize(orbit, inputs, outputs, *, section=None)` | Harmonic (LPTV) model of a driven orbit, or of an autonomous orbit with its `section`; returns a `PeriodicModel`. `inputs` and `outputs` are non-empty dicts of label -> port(s) and label -> engine expression (`ValueError` if empty, or if `section` is given for a driven orbit or missing for an autonomous one). `ModeBlockError` and `RestingPairError` are raised when a mode block or a complementarity pair rests on its border over a piece. |
| `PeriodicModel(intervals, period, inputs, outputs, fm, sample_indices=None, section_time=None, state_names=None, pending_groups=(), initial_projection=None, state_feedthrough=None, rate_guard=None, nominal_mean=None, registers=None)` | Detached model; responses have outputs and inputs on the last two axes. Frequencies are in Hz; arrays of frequencies give a leading frequency axis. |
| `PeriodicModel.registers` (property) | `{register: writes per period}` of the held registers written on the orbit. |
| `PeriodicModel.quantizers` (property) | `{quantizer: smallest distance of the sampled input to an output-changing decision level}`; the model gives a quantizer zero gain. |
| `PeriodicModel.register_response(f, input, register)` | Sample sequence of a register per unit input `exp(j 2 pi f t)`; with one write per period it is the z-domain transfer at `z = exp(j 2 pi f T)`. `ValueError` if the register is not written on the orbit. |
| `PeriodicModel.digital_loop_gain(injection, f)` | Return ratio at a digital summing point: `1 / x - 1` with `x = register_response(f, injection, register)`; `injection` must be a `Register` input of the model (`ValueError`). |
| `PeriodicModel.period` (property) | the orbit period [s]. |
| `PeriodicModel.inputs` (property) | the input labels. |
| `PeriodicModel.outputs` (property) | the output labels. |
| `PeriodicModel.sampled(*, readout='start')` | `SampledModel` of the held-input model; `readout='start'` (right-limit sample) or `'mean'` (mean of the following cycle). |
| `PeriodicModel.frequency_sensitivity()` | Free-running frequency derivative [Hz per unit input]. |
| `PeriodicModel.sidebands(f, orders, *, hold=False, method='integral')` | `{k: H_k(f)}`: components at `f + k / period` for each integer order `k`; `hold=True` updates the input once per orbit; `method` `'integral'` or `'balance'` (else `ValueError`). |
| `PeriodicModel.response(f, *, sideband=0, hold=False, method='integral')` | Complex gain matrix (outputs x inputs on the last axes) for sinusoidal excitation at `f` [Hz] in the given `sideband`. |
| `PeriodicModel.transfer(input, output, f, *, sideband=0, hold=False, method='integral')` | Complex response of `output` to `input` at `f` [Hz]. |
| `PeriodicModel.real_tone(f, phasors, orders=(0,), *, hold=False, method='integral')` | Peak output phasors `{order: array over outputs}` for the real input `Re(U exp(j 2 pi f t))`; `phasors` maps input labels to complex peak amplitudes; coincident images are combined; one non-negative `f` only. |
| `PeriodicModel.impedance(f, *, injection, voltage, current)` | Driving-point `V / I` [ohm] from the input `injection` and the outputs `voltage` and `current` (positive into the port); infinite where the current is 0; `ValueError` if both vanish. |
| `PeriodicModel.with_loop(injection_point, f)` | A copy bound to a probe (`Injection` or `DualInjection`) and a positive increasing frequency grid [Hz] for `loop_gain` and `margins`. |
| `PeriodicModel.loop_gain(injection_point=None, f=None)` | Complex return ratio of the probe at `f` [Hz] (shape of `f`); arguments may be bound by `with_loop`; `ValueError` if neither is given. |
| `PeriodicModel.general_feedback(injection_point, drive, output, f)` | `FeedbackTransfer` with the normal `drive` input and one auxiliary `Injection`; `ValueError` for a `DualInjection` or a probe equal to the drive. |
| `PeriodicModel.margins(injection_point=None, f=None)` | `Margins` of the loop on the grid, refined on the complex response. |
| `PeriodicModel.states`, `PeriodicModel.intervals`, `PeriodicModel.pending_groups` (properties) | |
| `SampledModel(A: ndarray, B: ndarray, C: ndarray, D: ndarray, period: float, inputs: tuple, outputs: tuple, differences: dict = <factory>, states: tuple \| None = None, map_increment: ndarray \| None = None, state_feedthrough: ndarray \| None = None, clock_impulse: ndarray \| None = None)` | x[k+1]=Ax[k]+Bu[k], y[k]=Cx[k]+Du[k], with u held for period seconds. |
| `SampledModel.poles` (property) | All state poles in the z plane, including hidden modes. |
| `SampledModel.zeros(*, input=None, output=None)` | Finite SISO transfer zeros after controllability and observability reduction. |
| `SampledModel.z_response(z)` | Transfer matrix C(zI-A)^−1 B + D. Last axes are output and input. |
| `SampledModel.response(f)` | Stroboscopic transfer at z=exp(2 pi j f T), f in Hz. |
| `SampledModel.step(count, *, input=None, amplitude=1.0)` | Output deviations at k=0 through count for a held input step from rest. |
| `sampled_parameters(orbit, inputs, outputs, *, rtol=1e-07)` | Differentiate a driven return map with respect to arbitrary held scalar parameters. |
| `Parameter(value: float, build: Callable, step: float \| None = None)` | Physical value, fresh simulator factory, and optional initial step in parameter units. |

### Stability

| Name and signature | Meaning, units, return value, exceptions |
|---|---|
| `floquet(orbit, *, section=None)` | `Stability` of the exact monodromy of a driven orbit, or of the transverse return map of an autonomous orbit (pass its `section` trigger name). |
| `stability(matrix, period, *, tangent=None, map_increment=None)` | `Stability` of a real square one-period map `matrix` for `period` [s] (`ValueError` otherwise or for `period <= 0`). `tangent`: `n x (n-1)` orthonormal section columns for a Poincare map; `map_increment`: a centred increment matrix of the same shape used to resolve multipliers near 1. |
| `Stability(matrix: ndarray, multipliers: ndarray, transverse: ndarray, spectral_radius: float, radial_margin: float, decay_rate: float, period: float, offsets: ndarray, modal_margins: ndarray, resolution: ndarray, exponents: ndarray, method: str = 'supplied matrix', states: tuple = ())` | Result of `floquet` / `stability`: `matrix`, `multipliers` (for an autonomous section the phase multiplier 1 comes first), `transverse`, `spectral_radius`, `radial_margin` (`1 - max abs`), `decay_rate` [1/s], `period` [s], `offsets` (multiplier - 1), `modal_margins`, `resolution`, `exponents` [1/s], `method`, `states`. |
| `Stability.status` (property) | `'unstable'` if a modal margin is below minus its resolution, `'stable'` if all exceed their resolution, else `'marginal'`. |
| `boundaries(parameters, evaluate, *, xtol=1e-12)` | Crossings of the unit circle by simple multipliers over a strictly increasing finite grid `parameters` (`ValueError` otherwise); `evaluate(p)` returns a `Stability`; roots refined by Brent to `xtol` on the parameter. Returns a list of `Boundary` sorted by parameter. A complex pair is reported once; the mode count must not change between grid points. |
| `Boundary(parameter: float, multiplier: complex, kind: str, direction: str)` | One unit-circle crossing: `parameter`, `multiplier`, `kind` (`'Neimark-Sacker'`, `'period-doubling'`, `'saddle-node'`), `direction` (`'outward'`, `'inward'`, `'tangent'`). |
| `saddle_node(orbit, parameter, *, section=None, scales=None, tol=1e-10)` | Locate F(x,p)=x with a simple +1 multiplier near a supplied periodic orbit. |
| `Fold(parameter: float, state: ndarray, direction: ndarray, residual: float, transversality: float, curvature: float)` |  |
| `stability_sensitivity(evaluate, value, *, step=None, rtol=1e-07)` | Differentiate simple transverse multipliers and the radial margin per parameter unit. |
| `margin_sensitivity(frequencies, response, value, *, step=None, rtol=1e-07)` | Differentiate each simple loop crossover. response(f,p) returns the complex return ratio. |

### Loop gain and margins

| Name and signature | Meaning, units, return value, exceptions |
|---|---|
| `FeedbackTransfer(closed: ndarray, direct: ndarray, return_ratio: ndarray, numerator_slope: ndarray)` | Arrays over `f`: `closed`, `direct`, `return_ratio`, `numerator_slope` of the general feedback theorem. |
| `FeedbackTransfer.asymptotic` (property) | `numerator_slope / return_ratio` (transfer with the returned signal nulled); `ValueError` where the return ratio is 0. |
| `FeedbackTransfer.at_gain(gain)` | `(direct + g numerator_slope) / (1 + g return_ratio)` for a finite link gain `g` (`ValueError` if not finite or the denominator is 0). |
| `bode(gain)` | `(magnitude in dB, unwrapped phase in degrees)` of a complex gain; phase is NaN where the gain is 0 or not finite. |
| `margins(frequencies, loop, *, evaluate=None)` | `Margins(unity_gain, negative_real)`: tuples of `Crossover(frequency [Hz], margin, phase [deg])` found on a positive strictly increasing grid `frequencies` for the complex `loop` samples; unity-gain margins are phase margins in degrees in (-180, 180], negative-real crossings carry gain margins in dB. `evaluate(f)` refines crossings. `ValueError` for a bad grid or non-finite samples. |

### Exceptions

| Name and signature | Meaning, units, return value, exceptions |
|---|---|
| `ModeBlockError()` | A mode block rests on the border of its mode over a piece of the orbit (a rate limiter whose input slope equals its rate limit, a slewing rate limiter on its input, an integrator at its limit with zero input): a perturbation selects either ... |
| `RestingPairError()` | A complementarity pair rests on its switching boundary over a piece of the orbit (zero voltage and zero current: a segment element operated exactly at a breakpoint, an ideal diode on its threshold), a perturbation moves it to either side, ... |
| `OneSidedWriteError()` | A register write sits on a corner of its law at the orbit: a PID output on its limit or a quantizer input on a decision level. |

## pwlx.control

Control laws that add elements or core cards to a `pwlsim.Circuit` and return what they created. Units: volt, ampere, ohm, farad, henry, second; `*_hz` and `frequency` arguments in hertz; duties and gains dimensionless.
A *readout* is a native expression: an output name (weight 1), a number, a `{output: coefficient}` dict or a list of `(output, coefficient)` pairs (key `'1'` is the constant). A created element name must be unused (`InputError` on a duplicate); a call that fails after adding elements leaves them in the circuit.
Two kinds of gate law: a *schedule* law returns a `GateControl` (build the simulator with `GateControl.simulator(ckt, T)`; the gate name is not an element); a *bit* law adds logic cards named like the gate and needs no schedule.

### Readouts and sensing

| Name and signature | Meaning, units, return value, exceptions |
|---|---|
| `linear(*terms, offset=0.0)` | Native readout dict from `(weight, signal)` terms; a signal is an output name (weight 1), a number (constant), a `{name: coefficient}` mapping or a list of pairs; key `'1'` is the constant; zero entries dropped; `TypeError` for another type, `ValueError` for non-finite values. |
| `voltage(positive_node, negative_node='0')` | Readout `v(positive_node) - v(negative_node)`. |
| `reference(ckt, name, node, volts, common='0')` | Adds the dc source `V name (node, common)` of `volts`; returns `{name + '.v': 1.0}`. |
| `soft_reference(ckt, name, node, start, final, duration, *, capacitance, common='0')` | Reference ramping from `start` to `final` [V] over `duration` [s] on a capacitor `capacitance` [F] charged by a constant current and clamped by a diode to the final rail; elements `name.final`, `name.C`, `name.charge`, `name.limit`; returns `voltage(node, common)`. |
| `track_hold(ckt, name, p, n, out, gate, *, resistance, capacitance, initial=0.0, leakage=inf)` | Track-and-hold: switch `name.sample` (ron `resistance`, gate `gate`) from `p` to `out`, capacitor `name.C` (`capacitance`, initial voltage `initial`), optional `name.leak`; returns `voltage(out, n)`. |
| `divider(ckt, name, top, tap, bottom, r_top, r_bottom)` | Resistors `name.top` (`r_top`) and `name.bottom` (`r_bottom`) from `top` through `tap` to `bottom` [ohm]; returns `voltage(tap, bottom)`. |
| `error_amplifier(positive_input, negative_input, gain)` | Readout `gain * (positive_input - negative_input)` without port current. |
| `feedforward(feedback, disturbance, gain)` | Readout `feedback + gain * disturbance`. |
| `lowpass(ckt, name, p, n, *, pole_hz, resistance)` | Series `name.R` (`resistance`) and `name.C` across `p`, `n` with corner `pole_hz` [Hz]; returns `{name + '.C.v': 1.0}`. |
| `finite_error_amplifier(ckt, name, p, n, *, dc_gain, gbw_hz, resistance)` | `lowpass` with the pole `gbw_hz / abs(dc_gain)` times `dc_gain`: dominant-pole amplifier readout; `resistance` [ohm]. |
| `current_sense(ckt, name, p, n, *, shunt, gain=1.0, cutoff_hz=None, filter_resistance=None)` | Shunt `name.shunt` (`shunt` ohm) between `p` and `n`; readout `gain * shunt voltage`, or of a filter capacitor when `cutoff_hz` and `filter_resistance` are given together (else `ValueError`). |
| `clamp(ckt, name, p, n, *, lower, upper, resistance)` | Series resistor `name.R` and two ideal diodes to rails `lower` < `upper` [V] relative to `n`; returns `voltage(name + '.out', n)`; `ValueError` unless the rails are finite and ordered. |

### Compensation

| Name and signature | Meaning, units, return value, exceptions |
|---|---|
| `Compensator(integral_gain: float, zeros_hz: tuple = (), poles_hz: tuple = ())` | `H(s) = Ki / s * prod(1 + s / wz) / prod(1 + s / wp)`: `integral_gain` [1/s], `zeros_hz`, `poles_hz` [Hz]; at most two zeros and two poles and `len(zeros) <= len(poles) + 1` (`ValueError`). |
| `Compensator.from_rc(r1, c1, *, r2=None, c2=None, r3=None, c3=None)` | Compensator of an inverting network: `r1` [ohm], `c1` [F], optionally `r2` (PI feedback), `c2` (needs `r2`), and the lead branch `r3`, `c3` (both, with `r2`); `ValueError` otherwise. |
| `compensate(ckt, name, p, n, spec, *, resistance, integrator_inductance=None, error_integral=None)` | Stamps the compensator across `p`, `n` and returns its output readout. Give exactly one of `integrator_inductance` [H] (adds `name.int`) or `error_integral` (a readout of the integral of `p - n` in V s); finite poles use `name.R` (`resistance`), `name.C` and `name.L`. |
| `compensator_block(ckt, name, error, spec, x0=None)` | Adds the compensator as an unloaded `Circuit.LTI` block `name` on the `error` expression; returns `name + '.y0'`; states `name.x0` (integral) then one per finite pole; `x0` initial states. |

### Carriers, bits and gate controls

| Name and signature | Meaning, units, return value, exceptions |
|---|---|
| `Carrier(signal: dict, gates: dict, clock: dict)` | Result of `ramp_source`: `signal` (readout), `gates` (schedule of the two cells), `clock` (readout). |
| `ramp_source(ckt, name, period, *, low=0.0, high=1.0, shape='rising', phase=0.0)` | Periodic voltage carrier at `name.out` (two capacitor banks switched alternately); `shape` `'rising'`, `'falling'` or `'triangle'`; `low` < `high` [V]; `phase` [s]; returns a `Carrier`. `ValueError` for existing element names or bad rails. |
| `sawtooth(ckt, name, period, phase=0.0)` | Adds the carrier `name` rising 0 to 1 over each period starting at `phase + k period`; returns the name. |
| `triangle(ckt, name, period, phase=0.0)` | Adds the carrier `name`: 0 at `phase + k period`, 1 half a period later. |
| `phase_delay(period, phase)` | Non-positive delay [s] that makes a law with periods starting at `phase + k period` periodic from `t = 0`. |
| `edge_set(ckt, name, clock, reset, edge='rise')` | Bit `name` set at each active `edge` of `clock` and cleared while the bit `reset` is high (reset dominates). |
| `gate_outputs(ckt, name, pulse, gate, complement=None, dead_time=0.0)` | Drives `gate` (and `complement`) from the bit `pulse`; with `dead_time > 0` through `Circuit.DeadTime`; `ValueError` for equal gate names, or dead time without a complement. |
| `Crossing(name: str, signal: dict, gate: str, value: int, direction: int = 1, delay: float = 0.0)` | A gate action: at the directed zero (`direction` -1, 0, +1) of the readout `signal` the gate `gate` takes `value` (0 or 1) after `delay` [s] (`ValueError` otherwise). |
| `GateControl(gates: dict = <factory>, crossings: tuple = ())` | Gate schedule `gates` and tuple of `Crossing`s (unique names). |
| `GateControl.attach(sim)` | Registers the crossings on a simulator with `add_trigger`. |
| `GateControl.simulator(ckt, period, **options)` | `Simulator(ckt, period, self.gates, **options)` with the crossings attached. |
| `combine(*controls)` | One `GateControl` from several; `ValueError` for conflicting schedules of a gate or duplicate crossing names. |

### Schedule laws (return a GateControl)

| Name and signature | Meaning, units, return value, exceptions |
|---|---|
| `voltage_pwm(ckt, name, period, command, gate, *, edge='trailing', low=0.0, high=1.0, phase=0.0, complement=None, dead_time=0.0)` | PWM of a command in the carrier range: duty `(command - low) / (high - low)`; `edge` `'trailing'`, `'leading'` or `'double'`; optional `complement` gate with `dead_time` [s]; returns a `GateControl` (the gate name is not an element). |
| `current_mode(ckt, name, period, sense, command, gate, *, mode='peak', slope=0.0, max_interval=1.0, phase=0.0, delay=0.0)` | Clock-set peak or clock-reset valley current control (`mode`); `sense` and `command` in the same units; `slope` [sense units / s]; `max_interval` fraction of the period in (0, 1]; `delay` [s] comparator delay; returns a `GateControl`. |
| `average_current_pwm(ckt, name, period, reference_node, sense_node, gate, spec, *, resistance, integrator_inductance=None, error_integral=None, bias=0.0, complement=None)` | `compensate` of the error between `reference_node` and `sense_node` followed by `voltage_pwm`; returns a `GateControl`. |
| `hysteresis(name, sense, lower, upper, gate, *, initially_on=False, delay=0.0)` | Gate set on a falling crossing of `lower` and reset on a rising crossing of `upper` of `sense`; `lower < upper` finite; returns a `GateControl`. |
| `constant_time(name, sense, threshold, gate, *, on_time=None, off_time=None)` | A falling demand starts an on pulse of `on_time` (or a rising demand an off pulse of `off_time`); exactly one of the two; returns a `GateControl`. |
| `synchronous_rectifier(name, current, gate, *, turnoff_delay, threshold=0.0)` | Gate on at a rising crossing of `threshold` of `current`, off `turnoff_delay` [s] after the falling crossing; returns a `GateControl`. |
| `phase_shift_bridge(ckt, name, period, shift, *, gates, dead_time=0.0, phase=0.0)` | Full bridge; `gates = (A_high, A_low, B_high, B_low)` distinct; leg B lags A by `shift` cycles in (0, 0.5); `dead_time` in [0, T/2); returns a `GateControl`. |
| `voltage_oscillator(ckt, name, p, n, *, hz_per_volt, gate)` | Autonomous square-wave VCO of frequency `hz_per_volt * v(p, n)` [Hz]; its section is `name + '.lower'`; returns a `GateControl`. |

### Bit laws (core cards)

| Name and signature | Meaning, units, return value, exceptions |
|---|---|
| `guarded_voltage_pwm(ckt, name, period, command, gate, *, edge='trailing', low=0.0, high=1.0, phase=0.0, complement=None, dead_time=0.0)` | Natural-sampling PWM with clocked latches and saturated duties; adds `name.clock`, `name.carrier`, `name.pulse` and the gate bits; returns `{clock, carrier, pulse, gate}`. |
| `guarded_current_mode(ckt, name, period, sense, command, gate, *, mode='peak', slope=0.0, blanking=0.0, max_interval=1.0, phase=0.0, complement=None)` | Peak / valley current mode with `blanking` [s] and `max_interval`; returns `{clock, trip, pulse, gate, ...}`. |
| `line_feedforward_pwm(ckt, name, period, command, line, gate, *, gain=1.0, phase=0.0, max_duty=1.0, complement=None, dead_time=0.0)` | Trailing-edge PWM against an integral of the sensed `line` voltage restarted by the clock; duty `command / (gain * line)` at steady line; returns a dict of the names added. |
| `sampled_pwm(ckt, name, period, duty, gate, *, edge='trailing', min_on=0.0, max_duty=1.0, short_pulse='skip', phase=0.0, clock=None, complement=None, dead_time=0.0)` | One pulse per clock from a held duty (`ZOH` `name.duty` unless `clock` is an existing bit); `edge`, `min_on`, `max_duty`, `short_pulse` `'skip'` or `'extend'`; returns `{carrier, pulse, gate, clock}`. |
| `sampled_phase_bridge(ckt, name, period, shift, *, gates, phase=0.0, dead_time=0.0)` | Full bridge with the lag of leg B sampled once per clock and clipped to [0, 1/2]; returns `{clock, carrier, lag, rise, fall}`. |
| `phase_oscillator(ckt, name, frequency, gate, *, complement=None, dead_time=0.0)` | Oscillator whose phase is the integral of a frequency expression [Hz]; returns `{phase, half, cycle, pulse, gate}`; free orbit: `steady_state_autonomous(name + '.cycle.on')`. |
| `hiccup(ckt, name, fault, retry_time, *, trips=1, healthy=None)` | Enable bit `name`: 0 for `retry_time` [s] after the `trips`-th consecutive rising edge of `fault`; returns `{enable, count, inhibit, trip}`. |
| `burst_enable(ckt, name, signal, lower, upper, clock, *, init=0)` | Bit `name` set when the sampled `signal` is below `lower` and cleared above `upper`, at each edge of `clock`; `lower <= upper`; returns `{enable, low, high}`. |

### Stepped runs

| Name and signature | Meaning, units, return value, exceptions |
|---|---|
| `transient_steps(sim, intervals, *, start=None, nsamp=64)` | Runs `(stop [s], {element: value})` intervals in order on `sim`, continuing state, configuration, gates, pending actions and suppression; `start`: a periodic or transient `Result`; each dict is applied at the interval start; elements must be `V`, `I` or `R` (`ValueError`); returns one `Result` per interval; the circuit keeps the last values (restored on failure). |

## pwlx.devices

Device models and helpers. `add_device` stamps a registered device (`DEVICES`) on a circuit; the `add_*` functions take the `Circuit` first and a unique instance `name` and add elements to it;
the other functions compute or fit quantities. Quantities are SI. Rows give the exact signature and the first sentence of the docstring; the families below share these conventions. The kinds of `DEVICES`, their pins and parameters are printed by `describe()`.

### Registry

| Name and signature | Meaning, units, return value, exceptions |
|---|---|
| `Device(name: str, summary: str, pins: tuple, params: tuple, network: object, writers: dict, limits: str, signals: tuple = (), check: object = None)` |  |
| `Device.resolve(given, instance=None)` | Parameter values with defaults, checked where the device is added (pwlsim.validate): unknown or missing parameters, a required parameter given as None, a card parameter that is not a real number, NaN, or infinite (only parameters whose ... |
| `Device.primitives(values, instance=None)` | the canonical network for resolved values; a refusal of its primitive rules names the device and the instance as resolve does. |
| `Param(name: str, unit: str, default: object, doc: str, card: bool = True)` |  |
| `Prim(kind: str, local: str, nodes: tuple, value: object = None, control: tuple = (), const: float = 0.0, laplace: tuple = None, ic: float = 0.0, block: tuple = None)` | One primitive of a device network. |
| `Stamp(name: str, kind: str, elements: dict = <factory>, nodes: dict = <factory>, diodes: int = 0, controls: GateControls = <factory>)` | What `add_device` created: `name`, `kind`, `elements` (local name -> circuit element name), `nodes` (internal node names), `diodes` (count), `controls` (`GateControls` of sensed switches). |
| `DEVICES` | Registry `{kind: Device}`. |
| `add_device(circuit, kind, name, *pins, **params)` | Adds the registered device `kind` named `name` on `pins` with `**params` (all elements validated before the circuit changes); returns a `Stamp`; `InputError` for a wrong pin count or a missing required parameter. For the kinds `clampint` and `ratelimiter` it raises `AttributeError`. |
| `describe(kind=None)` | Text table of the registered devices (or one): pins, then each parameter with unit, default (`required`, `absent` or the value) and meaning. |
| `diode_count(kind, **params)` | Number of ideal diodes the device contributes for the given parameters. |
| `subcircuit_text(kind, params=None)` | The device as a netlist subcircuit for these parameter values; `ValueError` for a parameter with no card form. |

### Passive elements and parasitics (`add_*`)

| Name and signature | Meaning, units, return value, exceptions |
|---|---|
| `add_capacitor(circuit, name, positive, negative, capacitance, *, esr=0.0, esl=0.0, v0=0.0)` | Stamp a C or CQ core with a series ESR (ohm or ESRLadder) and ESL (H). |
| `add_inductor(circuit, name, positive, negative, inductance, *, dcr=0.0, winding_c=0.0, i0=0.0, v0=0.0)` | Series DCR and L, shunted across the external pins by winding capacitance (F). |
| `add_pcb_loop(circuit, name, positive, negative, *, forward_l, return_l, mutual, resistance=0.0)` | Lumped two-terminal model of a complete trace/return path, including total R in ohm. |
| `add_resistor_network(circuit, name, branches)` | Stamp (local label, pin1, pin2, ohm) branches. |
| `add_winding_capacitances(circuit, name, links)` | Stamp lumped electrostatic capacitances between specified winding terminals. |
| `ceramic_curve(voltage, capacitance, segments, *, c_zero=None)` | Fit differential C(\|V\|) and reflect Q to give even capacitance on both polarities. |
| `loop_inductance(forward_l, return_l, mutual)` | Closed-loop H from partial inductances. |
| `add_esr_ladder(circuit, name, positive, negative, ladder)` | Stamp consecutive passive Foster cells between two pins, in ohm, F and H. |
| `ESRLadder(resistance: float, branches: tuple = ())` |  |
| `ESRLadder.impedance(frequency)` |  |
| `FosterBranch(kind: str, resistance: float, corner_hz: float)` | Series-inserted R\|\|C or R\|\|L cell, parameterized by resistance and pole frequency. |
| `FosterBranch.impedance(frequency)` |  |
| `ESRFit(ladder: ESRLadder, rms_relative: float, max_relative: float, refinement_converged: bool \| None = None)` |  |
| `fit_esr(frequency, resistance, *, rc_hz=(), rl_hz=(), refine=False)` | Fit ESR in ohm at positive frequencies in Hz. |

### Diodes, stacks and recovery

| Name and signature | Meaning, units, return value, exceptions |
|---|---|
| `add_diode(circuit, name, anode, cathode, law=DiodeLaw(vf=0.0, ron=0.0, roff=inf, tau=None, forward=None), *, junction=None, reverse_voltage=0.0, stored_charge=0.0, forward_current0=0.0)` | Stamp the registered "diode" device with a DiodeLaw: the conduction branch ``name``, an optional forward-recovery R \|\| L (``name.fr``, ``name.fr_l``, internal node ``name.anode``) in series, and an optional junction charge curve ... |
| `add_stack(circuit, name, anode, cathode, sections, *, reverse_voltages=None)` | Stamp anode-to-cathode sections numbered 1..n. |
| `DiodeLaw(vf: float = 0.0, ron: float = 0.0, roff: float = inf, tau: float \| None = None, forward: ForwardRecovery \| None = None)` | Forward intercept (V), on/off slopes (ohm), and optional lifetime (s). |
| `DiodeEnergy(port_work: float, slope_heat: float, barrier_heat: float, leakage_heat: float, excess_heat: float, carrier_change: float, junction_change: float, relaxation_change: float)` | Port work, dissipative contributions and changes in stored energy, all in J. |
| `DiodeEnergy.heat`, `DiodeEnergy.stored_change` (properties) | |
| `diode_energy(result, name, law, *, junction=None)` | Partition work of a diode stamped with the supplied law and optional junction. |
| `StackSection(law: DiodeLaw, junction: ChargeCurve \| None = None, sharing_r: float = inf, sharing_c: float = 0.0)` | One series diode with its junction and parallel sharing parts (ohm, F). |
| `StackSection.reverse_charge()` | Parallel junction and grading capacitance as one monotone charge law. |
| `StackDivision(voltages: ndarray, transferred_charge: float)` |  |
| `dc_sharing(sections, reverse_voltage)` | Blocking-state division in V, including both diode leakage and sharing resistors. |
| `capacitive_sharing(sections, reverse_voltage)` | Fast-limit division in V for initially uncharged sections, neglecting leakage. |
| `reverse_charge_sharing(sections, reverse_voltage, *, initial_voltages=None, recovered_charges=None)` | Increasing reverse step of a stack. |
| `ForwardRecovery(resistance: float, time_constant: float)` | Positive terminal excess-drop fit with resistance in ohm and relaxation time in s. |
| `ForwardRecovery.from_step(forward_current, excess_voltage, recovery_time, fraction)` | Fit a current step from zero. |
| `ForwardRecovery.inductance` (properties) | |
| `RecoveryFit(tau: float, predicted: SnapRecovery, relative_errors: dict, time_condition: float = nan)` |  |
| `SnapRecovery(trr: float, irrm: float, qrr: float)` |  |
| `fit_recovery(forward_current, di_dt, *, qrr=None, trr=None, irrm=None, forward_dwell=None)` | Fit one lifetime to one measured ramp condition. |
| `snap_recovery(tau, forward_current, di_dt, *, forward_dwell=None)` | Return trr (s), peak magnitude (A) and recovered charge (C). |
| `step_recovery(tau, stored_charge, reverse_current)` | Negative current step from a stored charge in C. Return the delay, current magnitude and charge. |

### Switching devices, charge curves and commutation

| Name and signature | Meaning, units, return value, exceptions |
|---|---|
| `add_mosfet(circuit, name, drain, source, *, level, gate=None, gate_pin=None, channel=None, body=None, caps=None, driver=None, source_inductance=0.0, temperature_c=25.0, vds0=0.0, vgs0=0.0, source_current0=0.0)` | Stamp a level 0–3 MOSFET. Returns initial gate values and crossings to attach. |
| `Channel(ron: float, roff: float = inf, tempco: float = 0.0, reference_c: float = 25.0)` | On/off resistance in ohm, relative temperature coefficient in 1/K. |
| `Channel.resistance(temperature_c)` |  |
| `MillerGate(resistance: float, threshold: float, plateau: float, band: float, weak_resistance: float)` | Gate resistance (ohm), threshold and plateau (V), plateau band width (V), and weak-channel resistance (ohm) from the load point below the plateau. |
| `MosfetCaps(ds: ChargeCurve, gd: ChargeCurve, gs: ChargeCurve)` | Independent two-terminal charge laws on Vds, Vdg and Vgs respectively. |
| `MosfetCaps.output_curve()` | Output charge for a gate shorted to the intrinsic source. |
| `MosfetCaps.from_terminal_cv(vds, coss, crss, ciss, segments, *, gate_bias_vds)` | Extract Cds=Coss-Crss and Cgd=Crss at Vgs=0. |
| `MosfetCaps.charges(vds, vgs)` | Drain, gate and source charge in C; terminal currents enter the device. |
| `MosfetCaps.energy(vds, vgs)` |  |
| `MosfetCaps.capacitance_matrix(vds, vgs)` | ∂(Qd,Qg)/∂(Vds,Vgs) in F, with the source as common reference. |
| `MosfetCaps.biases(name, vds, vgs=None)` | AC bias mapping. |
| `MosfetCaps.add_to(circuit, name, drain, gate, source, vds, vgs)` | Stamp the three-terminal network and return an expression for Vgs. |
| `TerminalChargeSurface(ds: ChargeCurve, gd: ChargeCurve, pair: ChargeCurve, ratio: float)` | Passive extension of all three drain-bias C traces measured at Vgs=0. |
| `TerminalChargeSurface.from_terminal_cv(vds, coss, crss, ciss, segments, *, ratio=None)` | Use Cpair=(Ciss-Crss)/(2k²), Cgd=Crss, Cds=Coss-Crss-2Cpair. |
| `TerminalChargeSurface.output_curve()` |  |
| `TerminalChargeSurface.charges(vds, vgs)` | Terminal charges from power-preserving reflection of each branch's charge. |
| `TerminalChargeSurface.energy(vds, vgs)` |  |
| `TerminalChargeSurface.capacitance_matrix(vds, vgs)` | Reciprocal incremental two-port in F; each positive branch adds c*a*aᵀ. |
| `TerminalChargeSurface.biases(name, vds, vgs=None)` |  |
| `TerminalChargeSurface.add_to(circuit, name, drain, gate, source, vds, vgs)` |  |
| `align_terminal_cv(coss, crss, ciss, *, c_zero=(None, None, None))` | Align three separately digitized (voltage, capacitance) traces in V and F. |
| `ChargeCurve(voltage: ndarray, charge: ndarray)` | Strictly increasing Q(V), with an explicit (0, 0) and continued outer slopes. |
| `ChargeCurve.linear(capacitance)` | Constant positive capacitance in F at every bias. |
| `ChargeCurve.table` (property) | Fresh (V, C) pairs suitable for Circuit.CQ and JSON. |
| `ChargeCurve.constant_capacitance` (property) | F when all incremental slopes are identical, otherwise None. |
| `ChargeCurve.add_to(circuit, name, positive, negative, *, v0=0.0)` | Stamp C for a constant slope or CQ for varying slopes. |
| `ChargeCurve.bias(name, voltage)` | AC bias for the element made by add_to, including the constant-C case. |
| `ChargeCurve.q(voltage)` | Charge in C, including reverse bias. |
| `ChargeCurve.voltage_at(charge)` | Terminal voltage in V for a charge state in C. |
| `ChargeCurve.energy(voltage)` | Stored energy ∫ v dQ in J, with zero energy at zero voltage. |
| `ChargeCurve.incremental(voltage)` | Incremental capacitance in F, averaged across a breakpoint as in ac_analysis. |
| `ChargeCurve.c_time(voltage)` | Q(V)/V in F. At zero use the limit from positive bias. |
| `ChargeCurve.c_energy(voltage)` | 2 E(V)/V² in F. At zero use the limit from positive bias. |
| `FitErrors(max_charge: float, rms_charge: float, max_energy: float, rms_energy: float, end_energy: float)` | Absolute maxima and RMS over voltage (charge in C, energy in J), plus signed endpoint error. |
| `fit_qv(voltage, charge, segments, *, objective='charge')` | Fit absolute Q(V) through (0,0), interpolating the measured charge linearly in V. The objectives have the same meanings as in fit_cv. |
| `fit_cv(voltage, capacitance, segments, *, c_zero=None, objective='charge', interpolation='linear')` | Fit positive differential C(V) on increasing, arbitrarily spaced voltages in V. |
| `cv_fit_errors(fit, voltage, capacitance, *, c_zero=None, interpolation='linear')` | Continuous errors over the supplied C(V) interpolation law, in C and J. |
| `qv_fit_errors(fit, voltage, charge)` | Continuous errors against piecewise-linear measured charge on the given voltage range. |
| `HardCycle(low_voltage: float, high_voltage: float, rising_heat: float, falling_heat: float, power: float)` | Periodic midpoint extremes in V, per-edge channel heat in J and total average power in W. |
| `ResonantTransition(reached: bool, time: float, voltage: float, current: float)` |  |
| `hard_switching_cycle(low, high, bus, *, frequency, duty, ron_high, ron_low)` | Unloaded complementary half bridge, finite channel resistances, no dead time. |
| `resonant_transition(low, high, bus, start, stop, *, inductance, current, drive=0.0)` | First lossless LC excursion toward stop. |
| `hard_edge_loss(discharged, charged, bus)` | J dissipated in a fully settled rail-to-rail edge through a finite channel. |
| `zvs_energy(low, high, bus, start, stop, *, drive=0.0)` | Minimum initial inductor energy in J for a lossless midpoint excursion. |
| `node_charge(low, high, bus, start, stop)` | Charge in C entering the midpoint as it moves from start to stop (V). |

### Magnetics and windings

| Name and signature | Meaning, units, return value, exceptions |
|---|---|
| `add_transformer(circuit, name, windings, *, magnetizing, leakage, remanence=0.0, hysteresis=None, currents=None, direction_at_knee=0, hysteresis_currents=None)` | Stamp an ideal XF with per-winding series leakage and a primary magnetizing branch. |
| `add_saturating_inductor(circuit, name, positive, negative, curve, *, i0=0.0, direction_at_knee=0)` | Stamp the exact reversible λ(i) law with series inductors and bypass switches. |
| `add_hysteresis(circuit, name, positive, negative, loop)` | Parallel coercive branch. |
| `add_stop_loop(circuit, name, positive, negative, loop, *, currents=None)` | Stamp parallel cells across a winding. |
| `add_coupled(circuit, name, terminals, matrix, *, currents=None)` | Stamp named L windings and one K group. |
| `add_cantilever(circuit, name, terminals, matrix, *, currents=None)` | Stamp a positive extended cantilever as XF ratios and uncoupled L branches. |
| `cantilever_parameters(matrix)` | Extended cantilever referred to winding 1. |
| `fit_bh(field, induction, *, turns, area, length, gap=0.0, segments=None)` | Fit measured H (A/m), B (T) to a winding. |
| `effective_permeability(mu_r, length, gap)` | Relative permeability referred to core length, assuming equal areas and no fringing. |
| `FluxCurve(current: ndarray, linkage: ndarray)` | Monotone λ(i) in Wb·turn and A. Mirror a positive half-table, or use signed measurements. |
| `FluxCurve.inductances` (property) | Incremental inductance in H on each supplied interval. |
| `FluxCurve.flux(current)` |  |
| `FluxCurve.current_at(linkage)` |  |
| `FluxCurve.energy(current)` | Stored J, ∫i dλ, with zero reference at i=0. |
| `CoerciveLoop(current: float)` | Constant horizontal half-width (A) of the i–λ loop at fixed linkage. |
| `CoerciveLoop.from_cycle_loss(joules, linkage_low, linkage_high)` |  |
| `StopCell(elastic_linkage: float, current_limit: float)` | Magnetic stop operator. |
| `StopCell.cycle_loss(linkage_peak)` | J per settled symmetric cycle about a fixed mean linkage. |
| `StopCell.inductance` (properties) | |
| `StopLoop(cells: tuple)` | Parallel combination of magnetic stop cells. |
| `StopLoop.cycle_loss(linkage_peak)` |  |
| `StopLoop.state_after(linkage_history, initial=None)` | A per cell after monotone legs between supplied linkage extrema in Wb·turn. |
| `StopLoop.initial_state(currents)` |  |
| `LoopFit(loop: StopLoop, rms_relative: float, max_relative: float)` |  |
| `MajorLoopFit(curve: FluxCurve, coercive: CoerciveLoop, zero_induction: float, turns_area: float, cycle_joules: float, rms_current_error: float, max_current_error: float)` | Reversible centreline, coercive half-width and full-cycle fit errors in A. |
| `MajorLoopFit.relative_linkage(induction)` | Map absolute measured B in T to the winding's Wb·turn coordinate. |
| `fit_loop_loss(linkage_peak, energy_per_cycle, *, elastic_linkages)` | Fit positive measured J/cycle against Wb·turn amplitude at fixed elastic ranges. |
| `fit_major_loop(induction, ascending_h, descending_h, *, turns, area, length, gap=0.0, segments=None)` | Fit two measured H(B) branches and preserve their exact PWL loop area. |
| `WindingFit(matrix: ndarray, rms_relative: float, max_relative: float)` |  |
| `fit_winding_matrix(open_inductances, short_tests)` | Recover L in H from open self-inductances and pairwise shorts, other ports open. |
| `leakage_matrix(magnetizing, turns, leakage)` | Return diag(L_leak) + Lm*n*nᵀ in H, with n the signed turns ratios to winding 1. |

### Parameter records

| Name and signature | Meaning, units, return value, exceptions |
|---|---|
| `Parameters(device_class: str, synthetic: bool, fields: mappingproxy)` |  |
| `Parameters.value(name, unit)` | Read a scalar or vector, checking its canonical SI unit. |
| `Parameters.vector()` | Return sorted SI names, nominal/sample values, bounds, units and source labels. |
| `ParameterVector(names: tuple, values: ndarray, lower: ndarray, upper: ndarray, units: tuple, sources: tuple)` |  |
| `read_parameters(record, *, temperature_c=None, sample=None)` | Read an ordinary JSON-compatible dict. |
| `capacitor_parameters(p, *, segments)` | Return kwargs for add_capacitor using an even ceramic charge law and an ESR fit. |
| `rectifier_parameters(p, *, segments)` | Return kwargs for add_diode. |
| `mosfet_parameters(p, *, level, segments)` | Return kwargs for add_mosfet. |
| `magnetic_curve(p, *, segments=None)` | Convert a magnetic material and core-geometry record to a winding law. |
| `magnetic_loop(p, *, segments=None)` | Fit measured ascending and descending H(B) branches from a magnetic record. |

## pwlx.stats

Sensitivity, tolerance and statistics of periodic circuits. A `Parameters` object fixes the order, nominal values, units and optional netlist bindings of the coordinates; a builder receives a dict of absolute values and returns a `Simulator`;
a measure maps a `Result` to one number. Arrays follow the order of the parameters (columns) and of the measures (rows). Rows without a stated meaning give the first sentence of the docstring.

### Parameters and models

| Name and signature | Meaning, units, return value, exceptions |
|---|---|
| `Parameter(name: str, value: float, unit: str, target: str \| tuple[str, str] \| None = None, scale: float \| None = None)` | Named coordinate: `name`, nominal `value`, `unit` (str), optional `target` (an element name, or `(element, keyword)` for `Circuit.set(element, keyword=value)`; unbound coordinates are handled by the builder) and `scale` (physical step scale; default `abs(value)`; must be positive and finite, so a zero nominal needs `scale`). `ValueError` otherwise. |
| `Parameters(*items)` | Ordered flat vector of `Parameter`s (distinct names, distinct targets; `ValueError`). `names`, `items`, `scales` (array). |
| `Parameters.scales` (property) | Property: array of the parameter scales. |
| `Parameters.vector(values=None)` | Float array in parameter order from a mapping (overriding the nominals; unknown name: `KeyError`), a complete array, or `None` (nominals); `ValueError` for a wrong length or non-finite values. |
| `Parameters.named(values=None)` | `{name: float}` of `vector(values)`. |
| `Parameters.apply(circuit, values=None)` | Sets the bound element fields on `circuit` through `Circuit.set` and returns the named values. |
| `PeriodicModel(parameters, build, measures, *, tol=1e-11, nsamp=16)` | `PeriodicModel(parameters, build, measures, *, tol=1e-11, nsamp=16)`: `build(named values)` returns a `Simulator`; `measures` maps names to functions `Result -> one finite real or complex number`; `ValueError` for no measures, `tol <= 0` or `nsamp < 1`. Methods `simulator(values)`, `solve(values=None, warm=None)` (a `steady_state`; `ConvergenceError` if the complementarity audit fails) and `measure(result)` (array in measure order). |
| `PeriodicModel.simulator(values)` |  |
| `PeriodicModel.solve(values=None, warm=None)` |  |
| `PeriodicModel.measure(result)` |  |
| `write_csv(path, columns, rows)` | Writes a rectangular UTF-8 table (distinct `columns`, equal-width `rows`) by atomic replacement of `path`. |
| `SingularOrbit()` | `ValueError`: the fixed point has no numerically unique tangent. |
| `ModeBoundary()` | A local difference crosses a change in the discrete event sequence. |
| `NonSmoothResponse(indices, order, *, names=None, parameter=None)` | One-sided limits of a recorded quantity differ across the refined stencil. |
| `event_signature(result)` | `(key0, events, key1)` of a result: start configuration, ordered interior event labels (`kind`, `changes`, `triggered` of events with `t > t0`), end configuration. |
| `warm_start(result)` | `dict(x0, key0[, gv0, pending0, suppress0])` for `steady_state` of a neighbouring circuit; the trigger fields only if the simulator has triggers. |
| `state_at_phase(result, phase)` | State vector at the normalised clock phase in [0, 1] of the orbit (`ValueError` outside); phases 0 and 1 return copies of `x0`, `x1`. |

### Derivatives

| Name and signature | Meaning, units, return value, exceptions |
|---|---|
| `Sensitivity(parameters: tuple, states: tuple, outputs: tuple, point: ndarray, state: ndarray, value: ndarray, event_times: ndarray, mode: tuple, monodromy: ndarray, jacobian_method: str, dstate: ndarray, dvalue: ndarray, dtime: ndarray, state_error: ndarray, value_error: ndarray, time_error: ndarray, step: ndarray)` | First-order result of `sensitivities`: `parameters`, `states`, `outputs` (measure names), `point`, `state`, `value`, `event_times`, `mode`, `monodromy`, `jacobian_method`, `dstate` (states x parameters), `dvalue` (measures x parameters), `dtime` (event times x parameters, s per parameter unit), error estimates `state_error`, `value_error`, `time_error`, and `step`. |
| `sensitivities(model, values=None, *, selected=None, step=0.004, warm=None)` | Derivatives of the periodic state, the measures and the interior event times with respect to the parameters (all, or `selected` names) at `values`: solves `(I - M) x_p = F_p` with the exact monodromy `M` and differentiates the one-period map by centred stencils (`step`: fraction of `Parameter.scale`). `warm`: start for the solve. Raises `ModeBoundary` or `NonSmoothResponse` when the stencil crosses a change of event pattern or a one-sided derivative; `SingularOrbit` for a singular tangent. |
| `Curvature(linear: Sensitivity, parameters: tuple, d2state: ndarray, d2value: ndarray, d2time: ndarray, state_error: ndarray, value_error: ndarray, time_error: ndarray)` | Hessians of `curvatures`: `linear` (the `Sensitivity`), `parameters`, `d2state`, `d2value`, `d2time` and their error estimates. |
| `Curvature.quadratic_bound(radii)` | Bound `0.5 sum \|d2value\| r r` of the local quadratic term in a box of half-widths `radii` (one finite non-negative radius per selected parameter). |
| `Curvature.nonlinearity(radii)` | Ratio of the diagonal quadratic change to the linear change at each single-parameter radius. |
| `curvatures(model, values=None, *, selected=None, step=0.012, first_step=0.004, warm=None)` | Second derivatives in the selected directions with one nominal periodic solution (`step`, `first_step` fractions of the parameter scales); returns a `Curvature`. |

### Distributions and tolerance budgets

| Name and signature | Meaning, units, return value, exceptions |
|---|---|
| `Uniform(low: float, high: float)` |  |
| `Uniform.ppf(u)` |  |
| `Uniform.moments`, `Uniform.support` (properties) | |
| `Normal(mean: float, sigma: float)` |  |
| `Normal.ppf(u)` |  |
| `Normal.moments`, `Normal.support` (properties) | |
| `TruncatedNormal(mean: float, sigma: float, low: float, high: float)` | Location and sigma of the underlying normal, with physical truncation bounds. |
| `TruncatedNormal.ppf(u)` |  |
| `TruncatedNormal.moments`, `TruncatedNormal.support` (properties) | |
| `Discrete(values, probabilities)` |  |
| `Discrete.ppf(u)` |  |
| `Discrete.moments`, `Discrete.support` (properties) | |
| `Tolerances(drivers, loadings=None, offset=None)` | p = offset + loadings @ Z for independent, possibly asymmetric physical drivers Z. |
| `Tolerances.moments` (property) | Driver rows contain mean, variance, third central and fourth central moments. |
| `Tolerances.transform(unit)` |  |
| `Tolerances.mean`, `Tolerances.covariance` (properties) | |
| `Budget(linear_mean: ndarray, linear_covariance: ndarray, linear_interval: ndarray, mean: ndarray, covariance: ndarray, physical_share: ndarray, driver_share: ndarray, interval: ndarray, interval_method: str)` | Result of `propagate`: `linear_mean`, `linear_covariance`, `linear_interval` (support limits of the linear model), `mean`, `covariance` (quadratic surrogate), `physical_share`, `driver_share`, `interval` (marginal interval), `interval_method` (`'Gaussian'` or `'Chebyshev'`); `rss` is the sqrt of the linear variances. |
| `Budget.rss` (properties) | |
| `propagate(point, value, gradient, tolerances, *, hessian=None, coverage=0.95)` | Moments of `y + G dp + dp' H dp / 2` about `point` for `p = offset + B Z` (`tolerances`: a `Tolerances`). `value` shape (n,), `gradient` (n, k), `hessian` (n, k, k), all real and finite (`ValueError`); `coverage` in (0, 1): a Gaussian interval if the Hessian is zero and every driver is `Normal`, else a Chebyshev one; with a zero Hessian the interval is clipped to the support. Returns a `Budget`. |

### Sampling and estimators

| Name and signature | Meaning, units, return value, exceptions |
|---|---|
| `sample_design(method, n, dim, *, seed=None)` | Return n by dim unit coordinates. mc is independent pseudorandom sampling. |
| `sobol(n, dim, *, seed=None, start=0)` | Gray-code Sobol points from index start. |
| `halton(n, dim, *, seed=None, start=0)` | Radical inverses in consecutive prime bases. |
| `latin_hypercube(n, dim, *, seed=None)` | One randomly jittered point in every equal marginal stratum per coordinate. |
| `centered_discrepancy(points)` | Squared centred L2 discrepancy (Fang et al.), with the pair sum in blocks. |
| `OrbitSampler(model)` | Carry detached warm states between samples in a single process. |
| `OrbitSampler.evaluate(point, index)` |  |
| `SampleBatch(points: ndarray, values: ndarray, warm_from: ndarray, failures: dict)` |  |
| `SampleBatch.require_complete()` |  |
| `evaluate_samples(model, points, *, workers=1)` | Preserve input order. |
| `monitor_iid(values, spec, checkpoints, *, seed, probability=0.5, confidence=0.95, resamples=999)` | Pointwise intervals at fixed prefixes of one IID scalar output stream (inclusive spec). |
| `wilson(successes, n, confidence=0.95)` | Wilson score interval for an independent binomial count, including 0 and n. |
| `bootstrap_quantile(values, probability, *, seed, confidence=0.95, resamples=999)` | IID percentile bootstrap interval, using linear empirical quantiles, in bounded batches. |
| `replicate_interval(estimates, confidence=0.95)` | Student interval for the mean of independent estimates or randomized QMC replicates. |
| `importance_normal(failure, shift, n, *, seed)` | Estimate a standard normal failure probability using proposal N(shift,I). |
| `importance_estimate(failed, log_weight)` | Unnormalized importance mean E_proposal[1_fail * target/proposal]. |

### Extrema, sweeps, continuation and tuning

| Name and signature | Meaning, units, return value, exceptions |
|---|---|
| `Extremum(point: ndarray, value: float, gap: float, status: str)` |  |
| `WorstCase(minimum: Extremum, maximum: Extremum, corner_min: Extremum, corner_max: Extremum, vertices: int, evaluations: int)` |  |
| `corner_extrema(value, bounds, *, signs=None, max_vertices=65536)` | Exact extreme vertices given globally valid derivative signs (-1, 0 unknown, +1). |
| `box_extrema(value_gradient, bounds, *, hessian_bound=None, tolerance=1e-08, max_boxes=2048, max_vertices=65536, value_error=0.0, gradient_error=None)` | Search a scalar response using actual evaluations and gradients in physical units. |
| `quadratic_extrema(point, value, gradient, hessian, bounds, *, max_faces=65536)` | Global extrema of an explicit quadratic response, to linear-solve roundoff. |
| `AdaptiveSweep(points: ndarray, values: ndarray, modes: tuple, cells: tuple, boundaries: tuple)` |  |
| `adaptive_sweep(evaluate, bounds, *, atol, boundary_tol, rtol=0.0, max_change=inf, initial=2, max_points=4096)` | evaluate(point) -> (scalar or vector, hashable mode). |
| `sweep_periodic(model, names, bounds, *, values=None, **options)` | Adaptively sweep named coordinates, seeding each point from its nearest solved orbit. |
| `Surface(center: ndarray, scale: ndarray, terms: tuple, coefficients: ndarray, fit_rmse: ndarray, fit_max: ndarray, loo_rmse: ndarray, validation_rmse: ndarray \| None, validation_max: ndarray \| None)` |  |
| `Surface.predict(points)` | Return rows by output. |
| `Surface.gradient(point)` |  |
| `Surface.hessian()` |  |
| `factorial(base_factors, *, generators=(), bounds=None)` | Two-level full or regular fractional design. |
| `fit_surface(points, values, *, degree=2, validation=None)` | Least-squares full linear/quadratic fit with training, leave-one-out and holdout errors. |
| `Branch(state: ndarray, parameter: ndarray, multipliers: ndarray, events: tuple, status: str)` |  |
| `BranchEvent(kind: str, state: ndarray, parameter: float, multipliers: ndarray, bracket_width: float)` |  |
| `continue_branch(mapping, state, parameter, *, state_scale, parameter_scale, ds=0.05, steps=40, direction=1, tol=1e-11, event_tol=1e-09, detect_flip=True)` | Trace F(x,p)=x in scaled (x,p) space, including a simple turn in p. |
| `continue_gain(model, tuning, output, *, values=None, state_scale, target_scale, **options)` | Trace a level set of a circuit output with a free tuning coordinate. |
| `continue_periodic(model, name, *, values=None, state_scale, **options)` | Trace the physical period map of a driven circuit, using the engine monodromy. |
| `Tuning(point: ndarray, value: ndarray, residual: ndarray, jacobian: ndarray, active: ndarray, evaluations: int, met_targets: bool, status: str)` |  |
| `tune(evaluate, initial, target, bounds, *, output_scale, parameter_scale, tol=1e-08, max_evaluations=80)` | Minimize the sum of squared (output-target)/scale using a reflective trust region. |
| `tune_periodic(model, names, targets, bounds, *, values=None, output_scale, **options)` | Tune named circuit coordinates against a mapping of measure names to requested values. |

## pwlx.sweep

Range studies. A *solver* is `solve(point)` or `solve(point, warm=None, predictor=None)` returning a dict with `"result"`, `"quantities"` (a dict of floats) and optionally `"mode"` and `"warm"`; a `point` is a dict of absolute parameter values.
`quantity` names the entry of `"quantities"` that a study reads. Rows without a stated meaning give the first sentence of the docstring.

### Parameters

| Name and signature | Meaning, units, return value, exceptions |
|---|---|
| `Parameter(name, value=None, *, kind='design', unit='', range=None, values=None, points=None, scale='linear', distribution=None, tolerance=None, target=None, metadata=None, bounds=None)` | Named coordinate: `value` (nominal; default the range mid-point or first value), `kind` `'design'`, `'assumed'` or `'operating'` (aliases `variable`, `input`, `condition`), `unit`, `range` (or `bounds`) `(low, high)` or `values` (not both), `points` (grid size), `scale` `'linear'` or `'log'` (or a positive step scale), `distribution` or `tolerance` (a fraction, a dict `type` `'uniform'` / `'normal'` / `'truncated_normal'` / `'discrete'`, or an object with `ppf`), `target`, `metadata`. `ValueError` for inconsistent arguments (nominal outside the range, log range not positive, ...). Methods `grid()`, `sample(n, seed=None)`, `descriptor()`. |
| `Parameter.tolerance` (property) | Alias for the distribution used for tolerance sampling. |
| `Parameter.grid()` |  |
| `Parameter.sample(n: int, seed=None)` |  |
| `Parameter.descriptor()` |  |
| `Parameter.role` (properties) | |
| `CoupledParameter(name: str, depends_on: tuple[str, ...], function: object, kind: str = 'operating', unit: str = '')` | A derived coordinate `name` computed by `function` (called with the point dict, else with the `depends_on` values) after its sources; `kind`, `unit`. |
| `CoupledParameter.evaluate(point)` |  |
| `ParameterSpace(parameters=(), *, coupled=(), couplings=None)` | Ordered `Parameter`s (also stats `Parameter`s, dicts, or a `stats.Parameters`) and `coupled` coordinates (names distinct; sources defined earlier). Properties `names`, `independent_names`, `kinds`, `units`; `parameter(name)`; `resolve(values=None)` returns the full point `{name: float}` (coupled values computed unless given; `KeyError` for unknown names); `nominal()`; `independent_values(point=None)`. |
| `ParameterSpace.parameter(name)` |  |
| `ParameterSpace.resolve(values=None)` |  |
| `ParameterSpace.nominal()` |  |
| `ParameterSpace.independent_values(point=None)` | Independent coordinates of ``point`` (nominal where absent), without coupled entries. |
| `ParameterSpace.grid(names=None)` |  |
| `ParameterSpace.tolerance_grid(names=None, points=3)` |  |
| `ParameterSpace.sample(count, *, seed=0, method='mc', names=None)` |  |
| `ParameterSpace.apply(circuit, values=None)` | Apply targets through the public ``Circuit.set`` interface. |
| `ParameterSpace.descriptors()` |  |
| `ParameterSpace.names`, `ParameterSpace.independent_names`, `ParameterSpace.kinds`, `ParameterSpace.units` (properties) | |
| `assumed(name, value=None, **kwargs)` |  |
| `design(name, value=None, **kwargs)` |  |
| `operating(name, value=None, **kwargs)` |  |
| `canonical_point(point)` | Return a stable point identifier and its canonical parameter JSON. |

### Execution and storage

| Name and signature | Meaning, units, return value, exceptions |
|---|---|
| `SolveOutput(result: object, warm: object = None, mode: object = None, quantities: object = None)` |  |
| `SweepFailure(record)` | Exception carrying a failed point when a caller requests strict mode. |
| `SweepPlan(space: ParameterSpace, points: tuple[dict, ...], outputs: tuple[str, ...] = (), provenance: str = '')` |  |
| `SweepPlan.grid(space, names=None, *, outputs=(), provenance='')` |  |
| `SweepPlan.points_from(space, points, *, outputs=(), provenance='')` |  |
| `SweepRecord(point: dict, status: str = 'success', quantities: dict = <factory>, result: object = None, warm: object = None, mode: object = None, reason: str \| None = None, duration_s: float = 0.0, warm_from: str \| None = None, provenance: str = '', requested: bool = True, attempt: int = 1, lane: int \| None = None, parameter_kinds: dict = <factory>, units: dict = <factory>)` |  |
| `SweepRecord.point_id`, `SweepRecord.ok` (properties) | |
| `SweepResult(records: list[SweepRecord], requested: tuple[dict, ...], boundaries: list[ModeBoundary] = <factory>, folds: list[Fold] = <factory>, elapsed_s: float = 0.0)` |  |
| `SweepResult.successful` (property) | Successful requested records in solve order (the runner reorders points; see ``records_for``). |
| `SweepResult.records_for(points)` | Final requested record of each point, in the order of ``points`` (None if it was not run). |
| `SweepResult.values(name=None)` |  |
| `SweepResult.by_point()` |  |
| `SweepResult.export_csv(path)` |  |
| `SweepResult.failures`, `SweepResult.solves` (properties) | |
| `SweepRunner(solve, *, measure=None, mode=None, warm_start=None, space=None, policy=None, provenance='', store=None)` | Run an ordered sweep with warm starts, prediction and boundary refinement. |
| `SweepRunner.run(points=None, *, plan=None, space=None, lane=0, lanes=1, resume=True, retry_failed=False, strict=False)` |  |
| `ContinuationPolicy(max_refinements: int = 8, boundary_tolerance: float = 0.0, minimum_step: float = 0.0, retry_cold: bool = True, detect_folds: bool = True)` |  |
| `ResultStore(path, *, provenance='', create=True)` | Transactional SQLite persistence for resumable sweep execution. |
| `ResultStore.close()` |  |
| `ResultStore.save(record, *, kinds=None, lane=None, attempt=None)` | Persist a record and return its stable point id. |
| `ResultStore.status(point)` |  |
| `ResultStore.attempts(point)` |  |
| `ResultStore.records(*, status=None)` |  |
| `ResultStore.quantities(point)` |  |
| `ResultStore.export_csv(path, *, status=None)` |  |
| `ResultStore.merge(sources, *, require_provenance=True)` | Merge lane databases, retaining all attempts and latest point state. |
| `Fold(low: dict, high: dict, output_low: float, output_high: float, bracket_width: float, point: dict \| None = None, error: float \| None = None)` |  |
| `ModeBoundary(low: dict, high: dict, low_mode: object, high_mode: object, width: float)` |  |
| `run_sweep(solve, points=None, *, space=None, measure=None, **options)` | Compact functional entry point for :class:`SweepRunner`. |
| `run_lanes(runner, points, *, space=None, lanes=1, workers=None, store_paths=None, memory_guard_gb=3.0)` | Execute independent lanes in a process pool with a physical-memory guard. |
| `order_points(points, *, names=None)` | Order points by a nearest-neighbour serpentine traversal. |
| `available_memory_gb()` | Return physical free memory when the host exposes it, else ``inf``. |

### Studies

| Name and signature | Meaning, units, return value, exceptions |
|---|---|
| `sweep_1d(space, parameter, values=None, *, solve=None, runner=None, measure=None, tolerance_space=None, tolerance_points=3, quantity=None, **options)` | Nominal curve of one quantity over `values` (default the parameter's grid) with the other parameters at their nominals, plus a tolerance envelope: for each point of `tolerance_space.tolerance_grid(other names, points=tolerance_points)` the curve is solved again and `lower` / `upper` are the pointwise minimum / maximum with the nominal curve. `quantity`: key of `quantities` (default the first), a real scalar. Needs `solve` or `runner` (`ValueError`); `ValueError` if a nominal point fails. Returns `BandResult(parameter, points, nominal, lower, upper, records, tolerance_records)`. |
| `map_2d(space, first, second, first_values=None, second_values=None, *, solve=None, runner=None, measure=None, quantity=None, **options)` | Values of one quantity on the grid `first_values` x `second_values` (default the parameter grids), other parameters nominal. Returns `MapResult(parameters, x, y, values, records)`; `values` has shape (len(y), len(x)) and holds NaN where a point failed. |
| `monte_carlo(space, count, *, solve=None, runner=None, measure=None, quantity=None, seed=0, method='mc', confidence=0.95, quantile=0.5, **options)` | `count` points from `space.sample(count, seed=seed, method=method)` solved with `solve` or `runner`; failed samples are NaN and left out of the statistics (`ValueError` if fewer than two succeed). Returns `MonteCarloResult(points, values, mean, mean_interval, quantile, quantile_interval, records, seed)`; the intervals have coverage `confidence`. |
| `sensitivity(space, solve=None, *, runner=None, measure=None, quantity=None, values=None, relative_step=0.001, small_threshold=0.01, **options)` | Finite-difference effect sizes in physical parameter units. |
| `corner_search(space, bounds, evaluate=None, *, solve=None, measure=None, quantity=None, local=True, tolerance=1e-09, **options)` | Evaluates every corner of the box `bounds` (`{name: (low, high)}`) with `evaluate(point)` (a float) or with `solve` / `quantity`, then, with `local=True`, refines from the minimum and maximum corners by Nelder-Mead to `tolerance`. Returns `CornerResult(minimum, maximum, vertices, evaluations, local_status)`; `minimum` and `maximum` are resolved points. |
| `track_limit(space, tracked, along, bounds, criterion, *, solve=None, runner=None, measure=None, quantity=None, count=11, tolerance=1e-06, max_iter=60, **options)` | Find criterion=0 brackets for a tracked parameter over an along-grid. |
| `optimize(space, objective, *, solve=None, runner=None, measure=None, quantity=None, bounds=None, seed=None, gain_fraction=0.0, max_iter=80, **options)` | Bounded derivative-free search with an explicit accepted-step rule. |
| `small_signal_sweep(space, solve, *, analyser=None, runner=None, measure=None, **options)` | Sweep a caller-supplied public small-signal analysis. |
| `loop_margin_analyser(loop, frequencies)` | Build an analyser around the public ``pwlx.smallsignal.margins`` call. |
| `text_report(result, *, quantity=None)` | Return a compact plain-text report suitable for a terminal or log. |
| `BandResult(parameter: str, points: ndarray, nominal: ndarray, lower: ndarray, upper: ndarray, records: SweepResult, tolerance_records: tuple[SweepResult, ...])` |  |
| `MapResult(parameters: tuple[str, str], x: ndarray, y: ndarray, values: ndarray, records: SweepResult)` |  |
| `MonteCarloResult(points: tuple[dict, ...], values: ndarray, mean: float, mean_interval: ndarray, quantile: float, quantile_interval: ndarray, records: SweepResult, seed: int)` |  |
| `SensitivityRow(parameter: str, derivative: float, effect: float, relative_effect: float, small: bool)` |  |
| `CornerResult(minimum: dict, maximum: dict, vertices: tuple[dict, ...], evaluations: int, local_status: str)` |  |
| `LimitPoint(along: dict, value: float \| None, low: float \| None, high: float \| None, error: float \| None, status: str)` |  |
| `LimitResult(tracked: str, along: tuple[str, ...], points: tuple[LimitPoint, ...], guaranteed: float \| None)` |  |
| `OptimizationResult(point: dict, value: float, evaluations: int, accepted: tuple[dict, ...], status: str)` |  |
| `SmallSignalSweep(records: SweepResult, margins: tuple[dict, ...])` |  |

## pwlx.analytic

Independent closed-form and high-precision references used by the test suites. The package `__init__` exports nothing: import a module by name (`from pwlx.analytic.converters import ccm_intervals`). The public names of a module are the functions and classes it defines without a leading underscore. Rows give the exact signature and the first sentence of the docstring.

### `pwlx.analytic.beating`

High-precision moments of the difference of two nearby lossless modes.

| Name and signature | Meaning, units, return value, exceptions |
|---|---|
| `beat_circuit(bits)` |  |
| `moments(second_inductance, span, harmonics)` | Real/imaginary elementary integrals at 70 digits before cancellation. |

### `pwlx.analytic.charge_domain`

Independent capacitor-coordinate integration of a periodically replenished charge pump.

| Name and signature | Meaning, units, return value, exceptions |
|---|---|
| `diode_rows(stages)` | Diode forward voltages equal rows @ capacitor_voltages + polarity * drive. |
| `packet_correction(stages)` | I minus the complete-clamping cycle derivative from equal-capacitor charge sharing. |
| `pump_levels(stages, resistance_ratio)` | Return capacitor levels at the start and positive crest of the 2 V, 0.001 C fixture. |
| `sine_cycle(start, amplitude, cap, diode_r, current, rtol, impedance=None, dense=False)` | One sinusoidal cycle, either prescribed or generated by a finite lossless LC one-port. |
| `periodic_sine_levels(n, amplitude, cap, diode_r, current)` | Periodic capacitor levels at the negative trough of a prescribed sinusoidal input. |
| `storage_range(curve, stages)` | Refine the DC-output extrema of the charge-domain interpolant around all visible extrema. |

### `pwlx.analytic.checks`

Case definitions and dimensionless, physically scaled error measurements.

| Name and signature | Meaning, units, return value, exceptions |
|---|---|
| `Measurement(quantity: str, error: float, detail: str, tolerance_floor: float = 0.0)` |  |
| `Checks()` | One infinity-norm error per physical quantity, including complex phasors. |
| `Case(name: str, formula: str, measure: Callable[[Checks], None], tolerance: float = 1e-10)` |  |

### `pwlx.analytic.class_e`

Normalized 50%-duty Class-E circuits with a unit DC feed and angular frequency.

| Name and signature | Meaning, units, return value, exceptions |
|---|---|
| `sokal_values(quality)` | Return R, L, series C and shunt C for the sinusoidal-load-current limit. |
| `circuit(values, switch_r, x)` |  |
| `ideal_interval(values, off, x, time)` | [Branch current, series-capacitor voltage, drain voltage] on an ideal interval. |
| `ideal_orbit(values)` | Periodic branch state and drain turn-on conditions from two scalar two-pole laws. |
| `finite_q_design(quality)` | Select series reactance and shunt capacitance by the exact two turn-on conditions. |
| `finite_switch_intervals(values, switch_r)` | Hand-written affine equations on [series current, series voltage, drain voltage]. |
| `feed_orbit(values, feed_l, feed_r)` | Close the three persistent states with drain voltage zero over the conducting half. |
| `finite_feed_design(quality, feed_factor, feed_r)` | Set finite-choke edge voltage and capacitor current to zero at turn-on. |

### `pwlx.analytic.converters`

CCM converter fixtures and their separately written two-state Kirchhoff models.

| Name and signature | Meaning, units, return value, exceptions |
|---|---|
| `OperatingPoint(voltage: float = 8.0, period: float = 0.125, duty: float = 0.375, inductance: float = 0.42, capacitance: float = 0.13, load: float = 4.0, winding_r: float = 0.0, switch_r: float = 0.0, diode_r: float = 0.0, drop: float = 0.0, esr: float = 0.0, turns: float = 1.5)` |  |
| `ccm_simulator(topology, p, *, reduce=True, reverse_r=inf, zero_current_switch=False)` | Build a signed two-state stage with its flyback inductance referred to the primary. |
| `ccm_intervals(topology, p)` | Each interval contains A, b, duration, and rows for terminal observables on [iL,vC,1]. |

### `pwlx.analytic.discontinuous`

Three-interval current law for a clamped buck, boost or inverting stage.

| Name and signature | Meaning, units, return value, exceptions |
|---|---|
| `DiscontinuousOrbit(output: float, inductance: float, period: float, on: float, conducting: float, valley: float, peak: float, rise: float, fall: float, tau: float, leakage: float)` |  |
| `DiscontinuousOrbit.current(time)` |  |
| `DiscontinuousOrbit.moments()` | Integrals of i and i² on the switch interval and on its complement. |
| `discontinuous_orbit(topology, fraction, voltage=9.0, period=0.125, load=3.2, duty=0.4, reverse_r=inf)` | Discontinuous loading with K = fraction times the corresponding boundary K. |

### `pwlx.analytic.filtered_dcm`

Periodic discontinuous conduction with physical output storage and a resistive load.

| Name and signature | Meaning, units, return value, exceptions |
|---|---|
| `FilteredOrbit(stages: tuple, durations: tuple, starts: tuple, jacobian: ndarray)` |  |
| `filtered_orbit(topology, drive, load, inductance, cap, period, duty, reverse_r)` | Find the diode release time from three analytic interval maps and periodic closure. |
| `two_state_stages(topology, drive, load, inductance, cap, reverse_r)` | State equations and the ideal-current constraint in primary-referred units. |
| `release_orbit(stages, period, duty, normal, projection)` | Close three maps and find the interior zero of the rectifier current. |
| `transfer_orbit(cuk, p, reverse_r)` | Open-diode flux constraint for the four-state Ćuk/SEPIC discontinuous orbit. |
| `transfer_stages(cuk, p, reverse_r)` | Three transfer-stage matrices on current/voltage coordinates and the idle projection. |

### `pwlx.analytic.forward`

Single-switch forward stage with a demagnetizing winding returning energy to the input.

| Name and signature | Meaning, units, return value, exceptions |
|---|---|
| `ForwardParts(voltage: float = 6.0, period: float = 0.2, duty: float = 0.28, secondary: float = 1.6, reset: float = 1.25, magnetizing: float = 0.48, load: float = 3.0, output_c: float = 0.16, output_l: float = 0.45, forward_drop: float = 0.2, output_esr: float = 0.0)` |  |
| `reset_current(p, reverse_r)` | Primary magnetizing ramp, reset ramp and post-reset leakage tail. |
| `simulator(p, reverse_reset, reverse_freewheel, output, v0, il0, im0)` |  |
| `output_modes(p, free_r)` | Three output-filter arcs including the series voltage across capacitor ESR. |

### `pwlx.analytic.llc_orbits`

LLC half-wave orbits with two exact time-domain modes and a stiff DC output.

| Name and signature | Meaning, units, return value, exceptions |
|---|---|
| `rotate(voltage, current, center, impedance, angle)` | Series LC rotation on [capacitor voltage, winding current]. |
| `interval_flow(supply, lr, cr, lm)` | State flow for the signed rectifier rails and the open-secondary mode. |
| `two_mode_orbit(order, angles, supply, lr, cr, lm)` | Angles use each mode's own resonant frequency. |
| `three_mode_orbit(order, outer, bracket, supply, lr, cr, lm)` | Two change-of-mode constraints and half-wave closure determine the inner angle and load. |

### `pwlx.analytic.nonlinear_storage`

Conservative state-plane arcs for a linear winding and a piecewise-linear charge capacitor.

| Name and signature | Meaning, units, return value, exceptions |
|---|---|
| `StorageArc(start: float, stop: float, segment: int, amplitude: float, phase: float, omega: float, impedance: float)` |  |
| `discharge_arcs(table, inductance, vpeak)` | Trace one monotone descent to zero current. |
| `storage_wave(table, arcs, time)` |  |
| `charge_energy(table, v)` |  |

### `pwlx.analytic.normal_modes`

Known eigenvectors of uniform spatial ladders and signed equal-mutual winding groups.

| Name and signature | Meaning, units, return value, exceptions |
|---|---|
| `ladder_modes(count)` |  |
| `winding_group(count, coupling)` |  |

### `pwlx.analytic.oscillators`

One-gate relaxation oscillators with capacitor-voltage or winding-current thresholds.

| Name and signature | Meaning, units, return value, exceptions |
|---|---|
| `shunt_relay(low, high, *, capacitance=1.0, initial=1.8, period=1.0, delay=0.0)` | 1 A charges C. A closed switch connects a 1 ohm shunt across C. |
| `resonant_relay(half_time)` | A symmetric RLC relay with current thresholds obtained from its exact half-turn map. |
| `first_unreachable_edge(matrix, source, limit)` | Cold-start crossings followed by the first signed current maximum below the threshold. |

### `pwlx.analytic.rectification`

Capacitor-input rectifiers driven by an initially energized sinusoidal tank.

| Name and signature | Meaning, units, return value, exceptions |
|---|---|
| `rectifier_simulator(bridge, impedance, load, capacitance, amplitude, initial, *, drop=0.0, diode_r=0.0)` | The unloaded generator has angular frequency 1 rad/s and impedance Z ohms. |
| `sine_angles(bridge, load, capacitance)` | Ideal-source turn-on and turn-off angles in [0, pi] and v(0)/Vpk. |
| `rectifier_wave(t, bridge, impedance, load, capacitance, amplitude, initial)` | Exact off/on segments, diode angles and both source and load voltages. |
| `lossy_sine_angles(bridge, load, cap, amplitude, diode_r, drop)` | On-state sinusoidal particular solution and off-state RC together determine both angles. |
| `lossy_rectifier_wave(t, bridge, impedance, load, cap, amplitude, diode_r, drop)` | Signed generator and storage modes with a finite forward threshold and slope. |
| `multiplier(stages, amplitude, capacitance, charge, load_mode, width=0.025, source_ratio=None, reverse_stages=False)` | Half-wave Cockcroft-Walton ladder. |
| `packet_levels(stages, amplitude, charge_per_cap, early_fraction)` | Smoothing capacitor levels just after high transfer and just before the next transfer. |

### `pwlx.analytic.reference`

Closed forms for real second-order poles and affine two-state intervals.

| Name and signature | Meaning, units, return value, exceptions |
|---|---|
| `damped_terms(alpha, omega_squared, time)` | Return the cosine-like and sine-like decaying solutions (second term in s). |
| `scalar_response(alpha, omega_squared, initial, slope, time)` | y and dy/dt for y'' + 2 alpha y' + omega_squared y = 0. |
| `transition2(matrix, time)` | Cayley-Hamilton exponential for a 2 by 2 matrix and a scalar time. |
| `affine_map(matrix, source, time)` | Return Phi and d in x(t)=Phi x(0)+d for a constant affine interval. |
| `decimal_map(matrix, source, time)` | Evaluate the affine power series at 60 decimal digits for conditioned references. |
| `fixed_point(intervals, propagator=<function affine_map at 0x000001E5FC1899E0>)` | Compose affine maps in time order, then solve periodic closure. |
| `interval_coefficients(matrix, source, duration, initial)` | Power-series coefficients of [x,1] in normalized time t/duration. |
| `interval_moments(matrix, source, duration, initial)` | Integrate [x,1] and its outer product by integrating polynomial coefficients. |
| `polynomial_range(coefficients)` | Enclose the extrema on [0,1] using the convex-hull property of the Bernstein basis. |
| `real_pole_moments(matrix, source, duration, initial)` | Exact affine moments for a stiff stable two-state interval with distinct real poles. |
| `modal_moments(matrix, source, duration, initial)` | Integrate an affine, diagonalizable stable system with a finite DC equilibrium. |
| `bisect_zero(function, left, right)` | A sign bracket bisected down to adjacent representable times. |

### `pwlx.analytic.resonant_filter`

Half-wave-symmetric resonant tanks feeding a physical output resistor and capacitor.

| Name and signature | Meaning, units, return value, exceptions |
|---|---|
| `ResonantHalfCycle(modes: str, matrices: tuple, starts: tuple, durations: tuple)` |  |
| `matrices(mode, supply, lr, cr, lm, load, output_c)` |  |
| `half_cycle(modes, supply, lr, cr, lm, load, output_c, period)` | Periodic closure for each candidate event, followed by a scalar current-zero bracket. |
| `parallel_half_cycle(supply, lr, cr, load, co, period, guess)` | N/O/P closure for a capacitor-input rectifier across the parallel resonant capacitor. |

### `pwlx.analytic.sine_doubler`

Exact conduction angles of a doubler with continuous sinusoidal excitation and DC load.

| Name and signature | Meaning, units, return value, exceptions |
|---|---|
| `sine_start(amplitude, cap, current)` | Initial storage voltage at the negative trough of the ideal periodic drive (omega=1). |
| `oscillation(v, dv, frequency, t)` |  |
| `wave(times, impedance, amplitude, cap, current)` | Generator, pump and reservoir trajectories on the first cycle and its final trough. |

### `pwlx.analytic.transfer_stage`

Four-state transfer-capacitor power stages with explicit copper and capacitor ESR.

| Name and signature | Meaning, units, return value, exceptions |
|---|---|
| `TransferParts(supply: float = 6.0, period: float = 0.12, duty: float = 0.45, l1: float = 0.55, l2: float = 0.37, transfer_c: float = 0.27, output_c: float = 0.16, load: float = 2.6, r1: float = 0.055, r2: float = 0.04, transfer_esr: float = 0.13, output_esr: float = 0.09, switch_r: float = 0.067, diode_r: float = 0.041, diode_drop: float = 0.26)` |  |
| `simulator(cuk, p, *, reverse_r=inf, zero_current_switch=False, reduce=False)` |  |
| `intervals(cuk, p)` | KCL rows on [i₁,i₂,vtransfer,voutput,1], with internal capacitor voltages. |

### `pwlx.analytic.validation_quadrature`

A separate Padé propagation and positive-weight quadrature for auditing interval references.

| Name and signature | Meaning, units, return value, exceptions |
|---|---|
| `augmented(matrix, source)` |  |
| `pade_map(matrix, source, duration)` |  |
| `quadrature_moments(matrix, source, duration, initial, order)` |  |

## pwlx.toolpaths

Where the external tools (ngspice, SIMPLIS, PLECS) are installed. Each tool is found, in this order, from its environment variable (`NGSPICE_EXE`, `SIMPLIS_EXE`, `PLECS_RPC`, `PLECS_SERVER_EXE`), from the JSON file named by `PWLSIM_TOOLS_CONFIG` or else `tools.local.json` at the source tree root (template `tools.local.example.json`; keys `ngspice`, `simplis`, `plecs_rpc`, `plecs_server`), and then from `PATH` (`ngspice_con`, `ngspice`, `simplis`; PLECS has none). A path that does not exist counts as missing; a value in angle brackets counts as unset. The functions return a `pathlib.Path`, `None` when the tool is missing, or a URL string for `plecs_rpc`.

| Name and signature | Meaning, units, return value, exceptions |
|---|---|
| `ToolMissing(tool, searched)` | A required external tool was not found; .tool is its name, .searched the places looked at. |
| `root() -> 'Path \| None'` | source tree root: the nearest parent of this file that holds pyproject.toml, src/ and cpp/ (None for a package installed outside its source tree). |
| `config_path() -> 'Path \| None'` | the tool configuration file: $PWLSIM_TOOLS_CONFIG, else tools.local.json at the source tree root. |
| `ngspice() -> 'Path \| None'` |  |
| `simplis() -> 'Path \| None'` |  |
| `plecs_rpc() -> 'str \| None'` | XML-RPC URL of a PLECS server (configured; whether it answers is Session.reachable's question). |
| `plecs_server() -> 'Path \| None'` | PLECS_server.exe: started by tests/elements/rerun_baseline.ps1 only when no server answers. |
| `simplis_examples() -> 'Path \| None'` | <simplis install>/support/examples/SIMPLIS (simplis.exe sits in <install>/bin). |
| `require(name: str)` | the path (URL for plecs_rpc) of a tool; raises ToolMissing naming the tool and the places searched. |
| `skip_reason(name: str) -> 'str \| None'` | None when the tool is found, else a short reason for a named SKIP line. |
| `version(name: str, where=None) -> 'str \| None'` | ngspice: its banner line (`ngspice-46 : Circuit level simulation program`); simplis: `simplis (SIMetrix 8.40)` from the install folder; plecs: `PLECS 5.0.6` asked of the RPC server (None when it does not answer). |

## pwlx.simplis_bridge

The SIMPLIS tool layer under `pwlx.netlist.write_simplis`: deck export, running the solver, reading its tables, comparison with the engine. Rows give the exact signature and the first sentence of the docstring.

| Name and signature | Meaning, units, return value, exceptions |
|---|---|
| `SimplisError()` | base class of the bridge's errors. |
| `ExportError()` | a circuit / schedule that cannot be translated. |
| `SolverError(msg, run=None)` | the solver failed (syntax error, POP failure, timeout ...); .run holds the SimplisRun with the messages. |
| `SolverNotFound()` | base class of the bridge's errors. |
| `solver_path(exe=None)` | path of simplis.exe: the argument `exe` if given, else the environment variable SIMPLIS_EXE if set, else the installation found by pwlx.toolpaths (tools.local.json, PATH). |
| `available(exe=None)` | True if the standalone solver exists (tests skip cleanly otherwise). |
| `fnum(x)` | SIMPLIS floating-point entry: shortest round-trip repr, exponent of at most two digits, no leading '+'. |
| `Deck(b, **kw)` | an exported SIMPLIS deck plus everything needed to read its results under the pwlsim names. |
| `Deck.write(path)` |  |
| `Deck.node_column(node)` |  |
| `Deck.column_aliases(node)` | both spellings (mapped and numbered) of a node column. |
| `Deck.summary()` |  |
| `diode_vpwlr(vf, ron, roff, r_min=1e-06, r_max=1000000000000.0)` | VPWLR two-segment model of pwlsim's diode: off i = v / r_off (through the origin), on i = (v - v_F) / r_on. |
| `consistent_start(ckt, T, gates=None, x0=None, sim=None, want_result=False)` | pwlsim's projected start state (Result.x0 of a 1e-9 T transient: the start projection onto the loop / cut-set constraints of the start configuration, with impulsive jumps for start states no configuration accepts) of x0 (vector over the ... |
| `schedule_intervals(gates, T, gate_names)` | {gate: 'const0' \| 'const1' \| [(t_on, width), ...]} with pwlsim's own reading of the schedule (pwlsim._compile_gates: intervals modulo T, edges within 1e-12 T snapped together). |
| `Modulator()` | base class: emit(b, ac, step) -> dict(gates={gate: node}, trigger=(device or None), t_trig, ctrl={...}, period=T, notes=[...]). |
| `Modulator.gates()` |  |
| `PWM(T, duty, hi='g1', lo='g2', dead=0.0, phase=0.0, ctrl='duty', hyst=1e-09, hyst_comp=True)` | trailing-edge PWM of one leg (pwlsim.pwm convention): hi on [phase + dead, phase + duty T), lo on [phase + duty T + dead, phase + T). |
| `PWM.gates()` |  |
| `PWM.emit(b, ac=False, step=None)` |  |
| `PhaseShift(T, phi, names=('g1', 'g2', 'g3', 'g4'), dead=0.0, ctrl='phi', hyst=1e-09, hyst_comp=True)` | phase-shifted full bridge = pwlsim.fullbridge(T, duty=0.5, dead, shift = phi T/2): leg A (names[0] high, names[1] low) from a fixed square wave (high on [0, T/2)), leg B (names[2], names[3]) high on [T/2 - s, T - s), s = phi T/2, from two ... |
| `PhaseShift.gates()` |  |
| `PhaseShift.emit(b, ac=False, step=None)` |  |
| `VCO(f, names=('g1', 'g2', 'g3', 'g4'), dead=0.0, f_scale=None, bridge='full', ctrl='f', v_pp=1.0, c_osc=1e-09)` | voltage-controlled oscillator from SIMPLIS primitives, after the vendor's SIMPLIS_VCO_BB (support/models/simplis_analog_functions.lb), driving a full or half bridge. Aliases: `VCOBridge`. |
| `VCO.gates()` |  |
| `VCO.emit(b, ac=False, step=None)` |  |
| `export(ckt, T=None, gates=None, analysis='pop', *, sim=None, modulator=None, x0=None, title=None, pop=None, tran=None, ac=None, ac_input=None, step=None, npt=None, options=None, r_min=1e-06, r_max=1000000000000.0, tau_model='charge', xf_sense=True, t_trig=0.0, hyst_v=None, line=None, probes=None, probe_ic=None, prints='all', cap_networks=None, project=True)` | pwlsim circuit + gate schedule (or modulator) -> Deck. |
| `read_table(path)` | SIMPLIS text table (.t2 transient / POP, .f2 AC): -> dict(kind, names, data (npts x nvars+1), header). |
| `read_init(path)` | 'State of Exit' file (.init): {'V(C1)': float, 'I(L1)': float, 'S1': 'OPEN', '!RD1': 1, ...} (17 digits). |
| `read_err(path)` | error file -> list of dict(id, text). |
| `read_dbg(path)` | .dbg: license checkouts and the POP summary. |
| `read_log(path)` | solver stdout: banner, POP passes, reported CPU times. |
| `Waves(deck, tab, t_offset=0.0)` | time-domain table (.t2 of a TRAN or POP analysis) with pwlsim-name access. |
| `Waves.window(t0=None, t1=None)` |  |
| `Waves.avg(expr, t0=None, t1=None)` |  |
| `Waves.rms(expr, t0=None, t1=None)` |  |
| `Waves.power(element, t0=None, t1=None)` | average power absorbed by a pwlsim element (passive convention; XF: sum over windings). |
| `Waves.peak(expr, t0=None, t1=None)` |  |
| `Waves.at(expr, times)` | linear interpolation of the samples at the given table times. |
| `Waves.probe(name)` | filtered probe state V_p (see export(probes=)). |
| `Waves.probe_avg(name, t0=None, t1=None, snap=1e-12)` | exact average of a probe's expression over [t0, t1] from its smooth state: tau_f dV_p/dt + avg V_p (trapezoid of V_p). |
| `ACData(deck, tab)` | small-signal table (.f2) with pwlsim-name access: complex arrays over f. |
| `ACData.transfer(expr, inp=None)` | expr per unit of the injected AC source: H = X / (V+ - V-) of the AC source; inp = control name. |
| `ACData.probe_transfer(name, inp=None)` | transfer of a probe's expression x per unit of the AC source: H_x = H_Vp (1 + j w tau_f) / R_p. |
| `SimplisRun(**kw)` | outcome of one solver run: ok, dir, deck (Deck or None), deck_path, sha256, exe, cmd, pid, returncode, wall_s, banner, log, errors [dict(id, text[, source='warn'])], warnings [dict(id, text)] (the <deck>.warn file), dbg (license checkouts, ... |
| `SimplisRun.summary()` |  |
| `SimplisRun.state(name)` | exit state (.init, 17 digits) of a pwlsim state 'C.v', 'L.i', 'CQ.q', 'D.q' (emulated tau). |
| `run(deck, out_dir=None, timeout=600.0, exe=None, name='deck', raise_on_error=True, keep_tables=None)` | run the standalone solver on `deck` (Deck, deck text or path of a .ckt) in a fresh directory. |
| `sample_clusters(t, T, rel=1e-15)` | SIMPLIS writes every switching instant as a cluster of samples (before / after, ~1e-21 s apart; several for cascaded events). |
| `PwlGrid(res, t, T=None, tol_abs=1e-12, tol_rel=5e-08)` | exact pwlsim solution of a Result at the sample times t of a SIMPLIS table (pwlsim time, inside [res.t0, res.t1]). |
| `pwl_eval(res, expr, t)` | exact value of a pwlsim output expression at the times t of a Result (see PwlGrid). |
| `pwl_state_at(res, t)` | exact pwlsim state vector at time t of a Result (see pwl_eval). |
| `cross_check(ckt, T, gates, res=None, sim=None, out_dir=None, start='pwl', npt=20001, elements=None, waves=None, timeout=600.0, export_kw=None, steady_kw=None, run_kw=None, grid=True, modulator=None, output=None)` | the same circuit and operating point solved by pwlsim steady_state and SIMPLIS POP. |
| `cross_check_table(cc, kinds=('avg', 'rms', 'power'), top=None)` | markdown rows of a cross_check result (largest \|solver deviation\| first). |
| `jsonable(obj)` | copy of a result dict without the private '_' entries and with numpy values converted. |
| `modulator_schedule(mod, value=None)` | (T, gates) of the pwlsim schedule that `mod` produces at the control value `value` (default: its operating point): PWM -> pwlsim.pwm, PhaseShift -> pwlsim.fullbridge(shift = phi T/2), VCO -> fullbridge / halfbridge at T = 1/f. |
| `small_signal(ckt, modulator, outputs, f1, f2, n=10, gates=None, inputs=None, out_dir=None, x0=None, timeout=3600.0, export_kw=None, sweep='DEC', probe_currents=True, tau_probe=10.0, prints='all')` | POP + AC transfer functions of the pwlsim expressions `outputs` with respect to every input. |
| `fd_gain(fun, x, h, richardson=True, levels=2)` | central finite difference d fun / dx at x with step h; with richardson also with h/2 and the extrapolated value (4 D(h/2) - D(h))/3. fun(value) -> float. |
| `pwl_fd_gain(sim, modulator, expr, h, value=None, res0=None, line=None, steady_kw=None, gates=None, levels=2)` | d avg(expr) / d(control variable) of pwlsim steady states (central differences + Richardson, warm starts from res0) for the modulator's control (value = its operating point) or, with line='Vin', for a V source. gates: the fixed part of the ... |
| `rational_fit(f, H, nz, npole, iters=12, w_ref=None)` | least-squares rational fit H(s) ~ N(s)/D(s), deg N = nz, deg D = npole, D(0) = 1 (Sanathanan-Koerner iteration on s/w_ref). |
| `fit_step(fit, t)` | step response of a rational_fit at times t (scipy.signal). |
| `step_compare(ckt, modulator, delta, expr, n_before=2, n_after=40, gates=None, inp=None, x0=None, out_dir=None, timeout=3600.0, export_kw=None, nsamp_pwl=400, npt_per_period=1000, steady_kw=None, res0=None, prints=None, avg_method='auto')` | large-signal step of the control (or of a V source, inp='Vin') at t_s = n_before T: SIMPLIS POP + TRAN with a PWL control source against a pwlsim transient started from its periodic state with the new schedule (VCO: period 1/(f + delta)) ... |
| `bode_points(points, make, outputs, f1, f2, n=10, inputs=None, out_dir=None, timeout=3600.0, export_kw=None, fd=None)` | control-to-output (and line-to-output) transfer functions at several operating points, e.g. along a capacitor-charging trajectory. |
| `export_design(ckt, T, gates, path, analysis='pop+tran', modulator=None, x0=None, info=None, tran_periods=20, **kw)` | hand-over deck of a design: a self-contained SIMPLIS netlist that the user can rerun (standalone: 'simplis.exe <deck> -f' in an empty directory; SIMetrix GUI: File > Open the deck, Simulator > Run Netlist), with a comment header (operating ... |
| `pwl_sine_response(sim, mod, expr, N, amp, gates=None, res0=None, n_skip=2, n_meas=2, nsamp=8, line=None, steady_kw=None)` | complex response of the pwlsim circuit at f_m = f_sw / N to the control u(t) = u0 + amp sin(2 pi f_m t) (or, with line='Vin', to V_in = V_0 + amp sin(...): the source is changed period by period, i.e. sampled at the period starts), by a ... |
| `simplis_sine_response(ckt, mod, expr, N, amp, gates=None, res=None, x0=None, t_settle=None, n_meas=2, out_dir=None, timeout=1200.0, npt_per_period=400, tau_probe=10.0, export_kw=None, method='probe')` | SIMPLIS *transient* response at f_m = f_sw / N to the control u(t) = u0 + amp sin(2 pi f_m t): a SIN source in series with the modulator's control input, the transient started from the periodic state at t = 0 (res.x0 of the pwlsim steady ... |
