# Start here: pwlsim and pwlx

Common part for every project; read it first. The chapters per topic are listed in [README.md](README.md); engine internals in [reference.md](reference.md); open defects in `STATUS.md`; build, tests and opt-in switches in the root `README.md`. Each chapter names its runnable example `examples/guide_<area>.py` (all run via `python -B -m tests.integration.test_examples`).

## What the engine is

`pwlsim` simulates switched circuits of piecewise-linear elements: R, C, L (coupled or not), ideal transformers, sources with
exponential-polynomial laws, switches on gate bits, diodes, controlled sources, linear blocks, sampled digital blocks. In one configuration
(every switch and diode in one state) the circuit is linear: the engine advances with the exact matrix exponential, locates each state event
(diode on / off, comparator trigger, segment change) on the exact solution, evaluates integrals, rms, Fourier coefficients and peaks exactly
per piece, and finds periodic steady states by Newton on the period map with the exact monodromy. The engine is a C++ core; `pwlsim` and
`pwlx` are its Python interface. It is not a general nonlinear simulator: no device equations, no step error control, and
switching is ideal at the gate edge. Results are accepted against closed forms, else inside the spread of ngspice, SIMPLIS and PLECS
(`tests/xval/README.md`); the engine is not fitted to one of them.

Per-layer documents: `src/pwlx/<layer>/` (`README.md`, `GRAMMAR.md`, `THEORY.md`).

## Getting started

Put `src/` on `PYTHONPATH` and build the C++ core once; every run goes through it. Windows: `.\build.ps1` (CMake + MinGW); Linux:
`./build.sh` (g++). Without the library circuits, netlists and simulators are built and the first run raises `FileNotFoundError` with its
path and the build command; a library of another interface version raises `RuntimeError` (build again). Set `OPENBLAS_NUM_THREADS`,
`OMP_NUM_THREADS`, `MKL_NUM_THREADS` to `1` before the first `import numpy` (`pwlsim` does it if numpy is not yet imported; otherwise
OpenBLAS may commit gigabytes; `pwlsim.blas_check()`). Python 3.12+, numpy, scipy.

`examples/guide_quickstart.py`:

```python
import pwlsim as P
c = P.Circuit("buck")                                     # nodes are strings, '0' is ground
c.V("Vin", "in", "0", 12.0)
c.SW("Sh", "in", "sw", 0.0, P.INF, gate="hi")             # ideal switch: ron = 0, roff = inf
c.SW("Sl", "sw", "0", 0.0, P.INF, gate="lo")
c.L("L1", "sw", "out", 100e-6); c.C("C1", "out", "0", 10e-6); c.R("RL", "out", "0", 4.0)
T = 20e-6
sim = P.Simulator(c, T, {"hi": [(0.0, 0.4 * T)], "lo": [(0.4 * T, T)]}, precision='required')
res = sim.steady_state(); vout = res.avg("v(out)")        # Newton on the period map; exact average
```

## Core calls

`Circuit` -> `Simulator` -> `transient` / `steady_state` -> `Result`. Arguments and settings: [circuit.md](circuit.md), [runs.md](runs.md); reading the `Result`: [results.md](results.md).
`precision` has no default: every `Simulator` states it ([The precision setting](#the-precision-setting)). The other defaults of
`Simulator` are those of its settings where neither the class nor the environment states one ([switches](#environment-switches-and-module-constants)).

```python
Circuit(title='')
Simulator(ckt, T, gates=None, steps=200, h=None, n_osc=12, chunk=64, levels=50, scan=True, tol_event=None,
          reduce=True, hump=True, cache_mb=None, alg_mb=None, stamp_hook=None, precision=...)
sim.transient(t_end, x0=None, t0=None, key0=None, record=True, nsamp=200, gv0=None, pending0=None, suppress0=None, start=None)
sim.steady_state(*args, homotopy=None, **kw)      # kw: see the steady_state row in runs.md
```

`transient` returns a `Result` (`record=True`) or the raw run dict (`False`);
`steady_state` a `Result` over one orbit, or `(x0, key, info)` with `record=False`. `InputError` for `t_end <= t0`, `x0` of wrong
length or unknown state name, `nsamp` outside `1 .. 2^31 - 1`. `T` is the period [s], `> 0`; `gates` is `{gate: schedule}`
([control.md](control.md#gates-triggers-discrete-layer)).

## Conventions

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
  that clock; `steady_state` solves one period or an integer number of them ([runs.md](runs.md#periodic-steady-state)).
- **Failures.** Bad input raises `InputError` (a `ValueError`) before anything is solved; a failed solve raises another `PWLError`
  (Errors below).

## Choosing a model

1. **Ideal elements are valid and preferred when the circuit is ideal** (`ron=0`, `roff=inf`, `vf=0`): ideal loops and cut-sets are reduced
   exactly, conserved quantities held (a capacitor isolated by an open switch keeps its charge). An ideal contradiction (parallel voltage
   sources of different value, current-source cut-set) raises `SingularConfigError`, never a wrong number.
2. **Near-ideal elements cost arithmetic, not accuracy** (`ron = 1e-9`, `roff = 1e12` are stiff): `precision='required'` uses
   precise arithmetic exactly where needed ([The precision setting](#the-precision-setting)). Do not replace an ideal element by a small parasitic to help the solver.
3. **Parasitics are never defaulted:** `SW`, `D`, `mosfet` require `ron`, `roff` (`vf`); junction and output capacitances are separate `C` /
   `CQ` (or `mosfet(coss=...)`).
4. **Diode with finite `roff`:** off `i = v / roff`; on `v = vf + ron i`; turn-on at `v = vf`, turn-off at `i = 0`, so the current steps by
   `vf / roff` at turn-on. Other simulators get the continuous law `i = max((v - vf) / ron, v / roff)`, which differs between `vf` and `v* =
   vf roff / (roff - ron)` by up to `vf / roff` (`STATUS.md`: "Native diode law with a finite off-resistance"). With `roff = inf` no
   difference. Compare with `roff` large against `vf / i_on`.
5. **Switches need a driver:** schedule, trigger or discrete layer ([control.md](control.md)). An undriven gate keeps its switch off with a `UserWarning` once per
   schedule; a bit the discrete layer reads and nothing writes raises `InputError`.
6. **Gate edges are ideal;** no gate drive or commutation transient: use `Coss` tables, `pwlx.devices.add_mosfet` or a gate network.
7. **Event density:** more than `max_events_period` (20000) state events per period raises `EventDensityError`; usual cause an undamped LC
   loop ringing across PWL-capacitance breakpoints. About 0.5 ms per event.
8. **Periodic steady state needs commensurate periods:** each source / clock period over `T` must be `p / q` within `1e-12`,
   `q <= 10000` (the orbit spans the lcm of the numerators), else `QuasiPeriodicError` (`ratios = [(source, period, best p/q,
   relative frequency error)]`); `snap=True` moves source frequencies (never clocks), reported in `info['snapped_sources']`. A
   transient needs none (`pwlx.analysis.quasiperiodic` runs one and reports the beat).
9. **Several periodic orbits can exist:** `steady_state` returns the orbit the circuit's own time evolution from the start reaches (route
   `'evolve'`); unstable period-1 orbits only with `orbit='any'` ([runs.md](runs.md#which-orbit)).
10. **Open items** are one row each in `STATUS.md` (sliding, light-load multiplier chains from a cold start, comparator re-reads,
    segment-element cost, precision bands); those that change what a caller does are named below. Verify with a closed form
    (`pwlx.analytic`) or a second simulator ([writers](netlist.md#writing-decks)).

## The precision setting

`Simulator.precision` selects the arithmetic of *stiff* configurations (fast time constants make
the binary64 matrix exponential lose digits of the slow dynamics). It has no default: the caller states it with the argument
`Simulator(..., precision=...)`, else with the environment variable `PWLSIM_PRECISION` (read at every construction; the argument wins);
with neither the construction raises `InputError` that names the three settings. Another value raises `InputError` too. Helpers that build a
simulator (`pwlx.netlist.simulator` / `simulate` / `run`, the `pwlx.analysis` functions, the `pwlx.analytic` builders, `simplis_bridge.export`
/ `cross_check` / `step_compare`) take the same `precision=` and forward it; a simulator built from another one (further DC branches), a
copy and a pickle keep the setting of the one they come from. A pickle of a simulator or a result saved with another layout is refused
with `InputError`: build the simulator and compute the results again. `copy.copy(sim)` is another simulator of the
same circuit: an edit of the circuit reaches both, settings and caches are its own.
`sim.precision = ...` changes it later (a value outside the settings is refused when used).

| Value | Behaviour | Use |
|---|---|---|
| `'required'` | binary64 unless a computed criterion requires tables from the exact stamps or the precise flow (two binary64 words per number) | every circuit; free where binary64 suffices |
| `'fast'` | binary64 everywhere; error reported as `eps \|M\|_1 h`; a warning names `'required'` when it exceeds the event tolerance (event times and switching sequence may then be wrong) | only to measure the cost of the default on non-stiff circuits |
| `'full'` | precise flow wherever the criterion says stiff, tables from the exact stamps elsewhere | reference for `'required'`; slower |

`res.info['stiffness']` is the relative error per base step (at least machine epsilon); a warning above `1e-6` (`'fast'`: above the event
tolerance). Criteria: `reference.md`. `'full'` is the second route by which a result of `'required'` is checked.

The errors of the steps add up on a quantity that the circuit conserves or changes slowly (the charge of capacitors without a load).
`res.info['conserved_rounding']` bounds the order of that sum over the run: 1e-6 after 1e4 periods of 200 steps with 1 mOhm between capacitors of 1 uF in
`'required'`, rounding with `'full'`; a state that settles within the run is not affected. Where the precise arithmetic itself adds up beyond 1e-6 (resistances below
about 1e-18 Ohm) the run warns.

A crossing in binary64 is located to the finest step of the event search, `h 2^-50`. Where a transient of the circuit still moves a state in that
step (time constants below about `1e-10` of the standard step) and the switching at the crossing holds the state there, the switching acts late: `res.info['late_event']`
is `dict(size, t, state, event)`, `size` the bound of the error of the state in its largest value, with a warning above `1e-6` ("the switching at the crossing of
'pk.on' (trigger) at t = ... acts late"); `None` otherwise. `precision='full'` locates such a crossing.

A rectifier on a floating source or winding needs a ground path of at most about 1e7 Ohm: with a larger one about 1 run in 100 is
refused with an error (`STATUS.md`).

The current of a small resistance is the difference of two voltages over it. Voltages in binary64 resolve it to about `2e-16 V / R` with
`'required'` and `'fast'` (ngspice shows the same): 2e-6 A for 1e-9 Ohm at 10 V, nothing for 1 mOhm. Where a current of that size matters,
read it from an element in series with a larger resistance, or use `'full'`.

## Errors

All engine exceptions derive from `pwlsim.PWLError`.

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
| plain `ValueError` / `PWLError` | a module setting the core does not accept / element missing from a sweep point, non-linear control (`unknown output`), unsolvable point |
| `FileNotFoundError` / `RuntimeError` | the C++ core is not built / is of another interface version: build it (`build.ps1` / `build.sh`) |

`homotopy` treats every failure except `InputError`, `SymmetryError`, `EventDensityError` as a failed solve. `SweepFailure` is the falsy
placeholder of a failed sweep point, not an exception. Netlist errors: [netlist.md](netlist.md).

Hierarchy (attributes after the class):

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

Example: `examples/guide_errors.py` (also for the precision modes).

## Environment switches and module constants

Read at every `Simulator` construction, each the default of the attribute named in brackets where it differs; an unreadable value raises
`InputError`: `PWLSIM_PRECISION` ([precision](#the-precision-setting)), `PWLSIM_CACHE_MB`, `PWLSIM_CPP_CACHE_MB`, `PWLSIM_ALG_MB`,
`PWLSIM_MAX_EVENTS_PERIOD`, `PWLSIM_REC_STEPS_MAX`, `PWLSIM_TRACK_GATE_EDITS` ([runs.md](runs.md#simulator)), `PWLSIM_EXTRAS` (all of the next
three), `PWLSIM_EXACT_PEAKS`, `PWLSIM_REFINE_MOMENTS`, `PWLSIM_REFINE_SAMPLES` ([results.md](results.md)), `PWLSIM_CREEP`, `PWLSIM_CREEP_CAP_S`,
`PWLSIM_CREEP_K`, `PWLSIM_CREEP_NTARGET`, `PWLSIM_CREEP_LOG`, `PWLSIM_CREEP_TAG` (`README.md`). The argument, then an assigned class attribute
(`Simulator.max_events = ...`) win over the variable. Read when the C++ core is loaded: `PWLSIM_BLAS_LIB`, `PWLSIM_CORE_LIB`. Tool locations:
`PWLSIM_TOOLS_CONFIG`, `NGSPICE_EXE`, `SIMPLIS_EXE`, `PLECS_RPC`, `PLECS_SERVER_EXE`.
`pwlsim.TOL_EVENT_ABS` (`1e-12` s), `TOL_EVENT_REL` (`1e-9`) may be assigned (effect at the next solve); `INF`, `PACKAGE_VERSION`,
`PWLSIM_VERSION`, `BLAS_INFO` raise `AttributeError` on assignment.

| Name | Meaning |
|---|---|
| `cpp_available()` | whether the C++ core loads |
| `blas_check(fix=True)`, `BLAS_INFO` | dict `lib`, `threads`, `numpy_preloaded`, `env`, `thread_symbol`, `ok`; `fix` limits OpenBLAS to one thread and warns once; `BLAS_INFO` is the dict taken at import |
| `INF`, `__version__`, `PACKAGE_VERSION`, `PWLSIM_VERSION` | `math.inf`, version strings (not assignable) |

## How the interface listings read

Tables and listings give exact signatures. "Required" = no default; "keyword" = keyword-only. In the helper-layer listings several short
signatures share a line, separated by `;`; the members of a class follow it, indented, as `.method(...)` or, without parentheses,
`.property`; `#` lines give the group; `# aliases:` lists `alias = name` pairs; bullets after a listing are notes for behaviour a signature
does not show. The docstrings in the code hold the detail beyond these listings.

Public: names in a package's `__all__` or in the `__init__` of a `pwlx` sub-package, or used as public API by an example or test, or named in
the docstring of a public name; class members without a leading underscore that belong to the documented interface (including the read-only
views named in the root `README.md`, "Public engine views for add-on modules"). Left out: underscore names, submodules (`pwlsim.engine`,
`.mna`, ...), the owners of a simulator's state (`Simulator.timing`, `.compiled`,
`.symmetry_state`, `.sweep_state`, `.instrument`, `.trigger_registry`), and helpers imported from numpy and the standard library.
