# Results and phasor analysis

Examples: `examples/guide_results.py`, `examples/guide_ac.py`. Conventions: [start.md](start.md#conventions).

## Reading a `Result`

A `Result` holds exact pieces (intervals of one configuration), uniform samples, events and start / end states; every exact quantity covers
the whole span. The core holds the record and answers the queries; a `Result` of a run cannot change, so `copy.deepcopy` shares the record
and a pickle carries it: any process reads it back into a result that gives the same answers, without the circuit being solved again. A
pickle saved with another layout is refused with `InputError`; compute that result again. Methods and return shapes: see Interface. Non-obvious contracts: `balance()`: `P_in = P_sink + P_diss + dE/T`, `rel` the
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
r = P.Simulator(c, T, precision='required').steady_state()  # sine source through R and L: the orbit spans its period
r.rms("L1.i"); r.peak("L1.i")["max"]; r.fourier("L1.i", 3)[1]; r.integral_wave("L1.i")
r.balance(); r.losses(); r.split("Sh")["on"]; r.switching("Sh"); r.audit()      # converter: events, losses, balance
```

**Provenance.** `res.code_stamp()` is a deterministic string `pwlsim-exec:<hash>:<json>` (package version, digest of the Python
sources, hash and build of the core library, output extras, option switches in force, BLAS thread request; no paths, ids, host names, clocks);
`pwlsim.provenance.execution_stamp` builds it for a simulator, `register_stamp_switch` adds a user-library switch.
**Output extras.** `set_extras(profile=None, **switches)`: profile `'full'` (default) or `'search'` (peaks from bisection-refined
samples, integrals by plain products; deviations in `reference.md`); switches `exact_peaks`, `refine_moments`, `refine_samples` change only
how queried outputs are computed, never the trajectory. Environment `PWLSIM_EXTRAS`.

## Phasor analysis

`pwlsim.ac_analysis(ckt, freqs, drive=None, states=None, replace=None, bias=None, key=None, operating_point=None)` solves peak phasors `x(t)
= Re{X e^{j w t}}` of one *configuration* at `freqs` [Hz, `>= 0`]; linear in the drive. Returns an `ACResult` (members: see Interface).

- `drive`: `{source: amplitude}` for `V` / `I` and / or `{(n1, n2): amplitude}` for an ideal voltage source inserted from `n2` to `n1`
  (named `Vac0`, ...); complex scalars or arrays over the frequencies. Undriven sources are zero (`V` short, `I` open): dc values,
  controlled-source offsets and diode forward voltages do not enter.
- `operating_point` / `key`: a `Result` whose pieces all have one configuration (a DC point from `steady_state`), a `ConfigurationView` or a
  configuration key; a switching orbit is refused. Default: switches and diodes off, `CQ` at their bias, clamped integrators in the mode of
  their initial state, rate limiters tracking.
- `states`: `{switch or diode: 0/1 or 'off'/'on'}`; `replace`: `{two-terminal: R, ('R', R), ('C', C), ('L', L), 'open', 'short'}`; `bias`:
  `{CQ name: voltage}` picks the small-signal capacitance of its `q(v)` table.
- A deck's `.ac` runs in the deck's fixed switch states with diodes off, and warns naming a diode that conducts at the bias of the sources (`STATUS.md`: "AC of a netlist deck at an operating point").

`pwlsim.fha_initial_state(sim, freq, drive, ...)` returns `{state name: value}` for `steady_state(x0=...)` from a first-harmonic solution;
`dc` adds dc components a phasor solution cannot give. The drive phase refers to the schedule's `t = 0`: a bridge voltage `+V` on `(0, T/2)`
has the fundamental `(4V/pi) sin(w t)`, drive amplitude `-4jV/pi`.

```python
ac = P.ac_analysis(c, np.array([100.0, 1e3, 5e3]), drive={"Vin": 1.0})
ac.transfer("v(out)", "Vin"); ac.zin("Vin"); x0 = P.fha_initial_state(sim, 1.0 / Tsw, {"Vin": -4j / math.pi})
```

## Interface

### Result

Returned by `transient`, `steady_state`, `steady_state_autonomous`, `pwlx.netlist.simulate`, `pwlsim.continuation`.
Attributes: `kind` (`'transient'`, `'steady_state'`, `'autonomous'`), `t0`, `t1`, `span`, `T`, `x0`, `x1` (state vectors in
`sim.state_names` order), `u` (source vector at `t0`), `key0`, `key1`, `gv0`, `pieces` (list of `Piece`, below), `samples_raw`
(the uniform samples as recorded, `[(piece index, times, states)]`), `events`, `info` (keys:
[runs.md](runs.md#what-the-orbit-means)), `el_names`, `sw_names`, `sim`, `net`; steady states also
`key_start`; every one `end_state` and `start_state` (of a transient without `start=`: `None`) (`RunState`, [runs.md](runs.md#transient-runs)); transients `final_key`, `final_gv`, `final_pending`, `final_suppress`. Every `expr` argument: an unknown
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
| `peak_work()` | dict `roots` (root solves; a bisection of the sampled method counts as one), `states` (states composed inside a piece) of the peak queries on this result so far: deterministic work counts |
| `extrema(expr)` | `(min, max)` |
| `value(expr, which='start')` | float at `t0+` (`'start'`) or `t1-` (`'end'`); else `InputError` |
| `fourier(expr, nmax, T=None, method='auto', info=False)` | complex `c_0 .. c_nmax`, `c_k = (1/T) int y e^{-jkwt} dt`; `T > 0` defaults to the span; `method` `'auto'`, `'resolvent'`, `'eform'`; `info=True` returns `(c, dict(eform, evaluations, error_bound, scale, parseval))` |
| `harmonic_rms(expr, nmax, method='auto')` | `[abs(dc), rms of harmonic 1, ...]` |
| `wave(expr, events=True)`, `samples(expr)` | `(t, y)`: uniform samples plus limits on both sides of every piece boundary; uniform samples only |
| `integral_wave(expr)` | `(t, y)`: exact cumulative integral at the uniform sample times |
| `flux(expr, turns=1.0, remove_mean=True)` | `(t, lambda)` [Wb] |
| `split(name)` | `{'on': {...}, 'off': {...}}` with `t`, `int_i`, `int_i2`, `int_vi`; `InputError` if not a switch or diode |
| `switching(element)` | list of dicts `t`, `old`, `new`, `kind`, `v_before`, `i_before`, `v_after`, `i_after`, `didt_before`, `dvdt_before` (+ recovery keys); `InputError` if not a switch or diode |
| `event_table(elements=None, kinds=None)` | `[(t, kind, changes, {element: (v_before, i_before, v_after, i_after, di/dt)})]` |
| `state(which='start')` | `{state name: value}` |
| `state_at(piece, tau)` | `z = [x; u]` at `piece.ta + tau`, `0 <= tau <= piece.duration`; of an array of times one row per time; `InputError` outside |
| `values_at(piece, expr, tau, states=None)` | array: the output at the times `piece.ta + tau`; `states` = `state_at(piece, tau)` where the caller has them (several outputs at the same times) |
| `audit(rtol=1e-06)` | dict `ok`, `worst`, `v_excess`, `v_diode`, `v_t`, `i_negative`, `i_diode`, `i_t`, `reverse_charge`, `reverse_diode` |
| `output_coefficients(expr)` | `(coefficient array, constant)` of the output row, `y = c . Y z + c0` |
| `piece_configuration(piece, side=0)` | `ConfigurationView` of the piece's configuration as recorded (of a sliding piece that of `keys[side]`) |
| `summary(exprs=())`; `code_stamp()`; `extras_in_force()` | text; identity string `pwlsim-exec:<hash>:<json>`; `{switch: bool}` under which the quantities are evaluated |

### Piece and ConfigurationView

`Piece` (frozen): `index` (place in `Result.pieces`), `kind` (the arithmetic it was propagated in: `'ordinary'` binary64, `'stepped'`
binary64 on tables from the exact resistor stamps, `'precise'` the precise flow; `'sliding'`), `keys` (configuration keys, one, or `2^k`
of a segment sliding on `k` surfaces, bit `i` of the position: surface `i` on its second side), `key` (= `keys[0]`), `sliding`, `ta`, `tb`,
`duration` [s] (of a pulse shorter than the resolution of the clock more than `tb - ta`), `za`, `zb` (`z = [x; u]` at both ends, read-only).

`ConfigurationView` (read-only): `key`; `M` (dynamics `z' = M z`), `A` (its state block), `Y` (output rows over `z`), `Cev` (guard rows,
one per entry `(kind, element, sign)` of `ev_id`), `cons_x`, `cons_u`, `cons_P` (constraint rows and the energy-normalized projector;
`None` without constraints), `constraint_kinds`, `constraint_states`, `free_directions` (columns: directions of the network unknowns that
the constraints leave free); `constraint_residual(state, inputs)`, `state_projection()`; `projected(rows)` (rows over the states read
along the motions that keep the constraints, and the scale of their rounding); `source_rate_rows()` (`dx`, `dy`: with inputs that move,
`x' = M z + dx u'` and `y = Y z + dy u'`, the current of a source across a capacitor loop or its voltage in an inductor cut-set).

### ac_analysis and ACResult

```python
ac_analysis(ckt, freqs, drive=None, states=None, replace=None, bias=None, key=None, operating_point=None)
```

Arguments: see Phasor analysis above. `freqs` scalar or array [Hz], `>= 0`. Raises `PWLError` when `states`,
`replace` or `bias` name an element of the wrong kind or the same element twice, for a switching orbit as
`operating_point`, a pole at `f = 0` that the drive excites, a pencil singular at a requested frequency, and sampled
blocks. The phasors are solved in Python from the compiled network the runs use; no run of the core is needed unless
an operating point comes from one.

`ACResult`: `f`, `value(expr)`, `v(node)`, `vel(name)`, `i(name)`, `state(name)`, `power(name)` (`Re(V I*) / 2`),
`zin(source)`, `transfer(expr, source)`, `configuration`, `floating`, `work`; all return complex arrays over `f` (`power`
real).

`cq_capacitance(qv, v, kind='small')` -> F: `'small'` incremental `dq/dv` (mean of the two slopes at a breakpoint),
`'charge'` `Q(v)/v`, `'energy'` `2 E(v) / v^2`. `fha_initial_state(sim, freq, drive, states=None, replace=None,
bias=None, dc=None)` -> `{state name: value}`.

### Event constants, provenance

| Name | Meaning |
|---|---|
| `register_stamp_switch(name, environment, default='off')` | state a switch of a user library in every execution stamp; `ValueError` for a conflicting definition |
| `EV_DON`=0, `EV_QOFF`=1, `EV_DOFF`=2, `EV_IRR`=3, `EV_CQUP`=4, `EV_CQDN`=5, `EV_TRIG`=6, `EV_HOLD`=7, `EV_RELEASE`=8, `EV_SLEW`=9, `EV_TRACK`=10 | guard kinds: diode on, off at `q = 0`, off at `i = 0`, current zero while recovering, CQ segment up / down, trigger, integrator at limit / released, rate limit, rate limiter tracking |
| `pwlsim.provenance.execution_stamp(simulator=None, options=None, extras=None)`, `stamp_switches()`, `python_layers_digest()` | stamp string; switches in force as `(name, environment variable, default)`; digest of the package's Python sources |
