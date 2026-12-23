# Circuit: elements, sources, blocks

Example: `examples/guide_elements.py`, `examples/guide_performance.py` (rebuild rules). Conventions (units, signs, outputs, expressions): [start.md](start.md#conventions).

## Building a circuit

Element methods add one element and return its name (`mosfet` a dict); a duplicate name raises `InputError`. Signatures, ranges, meanings: see Interface. Model facts: `D` is off `roff`, on `v = vf + ron i`; `tau` adds charge-controlled reverse recovery (`dq/dt = i - q/tau`
while on, off when `q` reaches 0). `CQ`: end slopes continue beyond the points. `XF`: `v_k / N_k` equal, `sum N_k i_k = 0`, `i_k` entering
`n1_k`. `K`: the matrix replaces the `L` values, the `L` elements keep nodes and `i0`. `mosfet`: switch `name`, body diode `name.bd` (anode
`s`), `name.coss`. `E`, `G` controls are linear expressions (or the triple); a non-linear control raises `PWLError` ("unknown output") at
`Simulator` build; loops of direct dependences between controlled sources are solved with the network. Rate limiters and clamped integrators
are *mode blocks*: their modes belong to the configuration and are found by the event search.

`c.set(name, value=None, **params)`: a changed `V`, `I` or controlled-source value or law applies without rebuild; any other change (`R`,
`C`, `L`, `K`, `SW`, `D`, `control=`) recompiles at the next call (`examples/guide_performance.py`). Switches and diodes take keywords only
(`c.set('Sh', ron=0.02)`); blocks, clocks, comparators, logic are not editable.

**Laws.** `V` / `I` take a number or a `Waveform` (laws: see Interface): generator states with their own event stream, exact, no sampling; they
add, subtract, scale. In a periodic steady state a periodic law (`Pulse` with period, `Square`, undamped `Sine`, `PWL` with `period`, `AM`,
`FM` with rational ratio) is its repeating waveform and the orbit spans the common period ([start.md](start.md#choosing-a-model), item 8); an aperiodic law (`Exp`, damped `Sine`,
`PWL` without `period`) is refused unless `aperiodic='hold'` (held at its value at the orbit start) or `idle_in_steady_state=True` (held at
its `t = 0` value). `Circuit.Carrier(name, waveform)` is a terminal-less source readable in triggers, comparators, controlled sources and
block inputs.

```python
c.V("Vs", "a", "0", P.Sine(amplitude=2.0, freq=1e3, offset=1.0))
c.E("E1", "e", "0", "3*v(in) + 1");  c.F("F1", "0", "f", "V1", 10.0)     # F: 10 * i(V1), from n+ to n-
```

## Interface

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
| `copy()` | an independent `Circuit` with the same declarations: elements with values and source laws, blocks, carriers, discrete layer |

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

#### Edits and helpers

- `set(name, value=None, **params)`: `V`, `I`, `Carrier`: number or law (no rebuild when the generator structure is
  unchanged). `E`, `G`: `value` is the constant offset; `control=` replaces the control (rebuild). `SW`, `D`: keywords
  only (`ron`, `roff`, `vf`, `tau`, `gate`, `q0`). `R`, `C`, `L`: `value`, with `v0` / `i0` keywords. `CQ`: `value` is
  another `qv` table. `K`: `value` another matrix (re-checked), `lnames` another group. Blocks, `CLK`, `CMP`, `LOG`,
  `SMP` are not editable; unknown element or parameter: `InputError`.
- `pwlsim.qv_from_cv(v, c)` -> list of `(v, q)`: `v` increasing `>= 0`, `c` capacitances [F]; `q(0) = 0`, trapezoidal
  (charge-exact at the breakpoints).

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
