# pwlsim

An exact piecewise-linear circuit engine for switched converters (`pwlsim`: networks, events, periodic steady state,
transients, exact integrals, AC, continuation, sweeps; Python backend and a C++ core) and its layers (`pwlx`: devices,
netlists and their ngspice / SIMPLIS writers, the SIMPLIS bridge, control, analysis, small signal, statistics, sweeps,
analytic references, tool locations).

## Branches

| Branch | Content |
|---|---|
| `main` | the released engine; use this one |
| `next` | development; may change at any time and carries the open items listed in `STATUS.md` |

## Layout

| Path | Content |
|---|---|
| `src/pwlsim/` | the engine package; `src/pwlsim/_native/` holds the built C++ core |
| `src/pwlx/` | the add-on layers; `pwlx.simplis_bridge` and `pwlx.toolpaths` are the tool layer next to the netlist writers |
| `cpp/` | the C++ core sources (`include/`, `src/`, `build_info.cmake`) |
| `tests/` | one test tree, run as modules from this folder, `run_all.py` runs the whole gate: `core/` (engine and C++ core), `adversarial/` (incl. the soak campaign), `integration/` (suite runner, options, views, examples), `elements/` (element table and the three-way baseline with ngspice / SIMPLIS / PLECS), `xval/` (the three-way cross-validation runner), `regression/` (converter regression scripts and frozen circuits), `witness/`, `repro/` (numerical reproductions with independent references), `analytic/`, `devices/`, `control/`, `netlist/`, `smallsignal/`, `stats/`, `sweep/`, `analysis/`, `tools/`; shared helpers in `tests/support/` |
| `tools/` | gate tools: benchmark set, golden record of outcomes, paired timing statistics, structure audit, metamorphic checks, differential campaign |
| `examples/` | reference usage of the installed package, each a script with its own checks |
| `docs/reference.md` | engine reference: numerical constants, precision profiles, module overview, arguments, limits |
| `STATUS.md` | open engine items |
| `CONTRIBUTING.md` | how changes are made and merged |

## Documentation

Read [docs/start.md](docs/start.md) first; [docs/README.md](docs/README.md) lists the chapters.

## Build and install

The C++ core is optional (without it the Python backend runs) and is built into the package folder:

~~~powershell
.\build.ps1 [-Clean]          # Windows: CMake + MinGW -> src\pwlsim\_native\pwlsim_core.dll
./build.sh [--clean] [-j 8]   # Linux: g++ only -> src/pwlsim/_native/libpwlsim_core.so
~~~

Then install the package (Python >= 3.12, numpy, scipy; tests also use mpmath and psutil):

~~~sh
pip install -e .                                          # editable: the source tree is the installed package
pip install -e . --no-build-isolation --no-index          # offline, with setuptools >= 64 in the environment
~~~

Without setuptools a one-line `.pth` file in the environment's site-packages naming the absolute path of `src`
gives the same import. `import pwlsim, pwlx` then works from any folder.

## Tests and gates

Every command runs from the source tree root (the tests are the package `tests`, run with `python -m`), with one BLAS
thread (`OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=1`). The engine under test is the importable pwlsim;
`--engine <source tree>` runs a suite with another tree's `src` first on `PYTHONPATH` (two engine versions are two
source trees or two environments). Scratch goes to `tmp/`, reports to `out/` (both ignored by Git).

~~~sh
python -B -m tests.run_all --tier stage                # after a change
python -B -m tests.run_all --tier merge                # before a merge: everything below
~~~

`stage` runs the golden check, `tests/core` and `tests/tools` with the benchmark gate; `merge` adds the integration
suites and the regression scripts on both backends, the soak campaigns and the structure audit. Every suite is a process
of its own, `--jobs` of them at a time (default: by the idle cores and the free memory, at most 6), each started while the
machine has 3 GB of memory available. One line per suite is printed, the tail of a failed one too; the full outputs are in
`out/gate/`. `--only PATTERN` selects suites, `--tools` uses ngspice, SIMPLIS and PLECS and adds the three-way element
baseline. The parts alone:

~~~sh
python -B -m tests.core.test_discrete                  # one engine or C++ core test: any module of tests/core, tests/tools
python -B -m tests.integration.run_all                 # the integration suites, one row per suite; --suite NAME
python -B -m tests.regression.run_all                  # converter regression scripts (logs in tmp/regression); [names]
python -B -m tests.adversarial.soak transient 1000 2000 # soak campaigns: transient / ideal / steady [first count]
powershell -NoProfile -File tests\elements\rerun_baseline.ps1 -Python <python> -Strict   # three-way element baseline
python -B -m tools.structure --out out/structure       # structure audit; --consumers <folder> adds user code
~~~

`python -B -m tests.integration.compare_suite_logs <reference.log> <candidate.log>` compares two suite outputs case by
case. External tool locations (ngspice, SIMPLIS, PLECS) come from `pwlx.toolpaths`: environment variables, then the
JSON file named by `PWLSIM_TOOLS_CONFIG`, else `tools.local.json` at the source tree root (copy
`tools.local.example.json`), then PATH; a missing tool is a named, counted SKIP.

### Golden record: what changed between two builds

`tools/golden.py` records the outcomes of about 170 small cases (stored converters, the benchmark circuits, random
circuits, and one named circuit per engine path) on both backends and compares another build with the record. It detects
changes and says nothing about correctness, so the record belongs to one platform and is not part of the source tree.

~~~sh
python -B -m tools.golden record                       # local/golden/<platform>.json.gz: before a change
python -B -m tools.golden check                        # after it; --backend cpp|python|both, --only PATTERN
python -B -m tools.golden diff <record> <record>       # two records; `list` names the cases
~~~

The discrete outcome (events, configurations, stability class, refusal, backend that ran) must be equal, times and values
within 1e-6 of their scale; the largest deviation of each case and changed work counters are printed. A change that is
meant to alter outcomes records again in the same step.

### Performance: benchmark set and gate

`tools/bench.py` runs transients and steady states of the main circuit classes (hard-switched buck / boost in CCM and
DCM, peak-current control with and without sliding, resonant LCC / LLC with rectifiers, a resonant high-voltage
converter with transformer winding capacitances and peak queries, a Cockcroft-Walton multiplier, a sampled-data PI
loop, segment elements, an autonomous hysteretic converter, frequency / load ladders and a continuation) on both
backends.  Each case reports its process CPU time and its work counts: `runs` (propagated runs of any kind),
`events`, `configs` (configurations built), `propagators` (interval propagator sets built), of the periodic solves
`newton` (Newton and local Newton steps), `periods` (plain periods of the time evolution and of transient blocks),
`local` (local Newton attempts), `classify` (runs of the stability classification), and of the peak queries
`peak_roots` (root solves) and `peak_states` (states composed inside a piece, `Result.peak_work`).  The counts
are deterministic on one machine; rounding-level decisions (two near-coincident events resolved as one instant or as
two, a border candidate inside its probe band or not) move them between platforms.  CPU time depends on the machine
and its load.

~~~sh
python -B -m tools.bench list                                    # the cases and their classes
python -B -m tools.bench run --backend both --out out/bench.jsonl # one line per case and backend
python -B -m tools.bench pair --a <tree> --b <tree> --pairs 6 --core 3 --out out/pair   # two engines interleaved
python -B -m tools.bench gate                                    # against the rows of tools/bench_baseline.json
python -B -m tests.tools.test_bench_gate                         # the same as a test
~~~

A release is compared against the previous release with `pair` over the whole set (`--a <previous release> --b
<candidate>`, every case), not only each change against its direct predecessor: slowdowns that each change keeps
small add up across a release.

`pair` runs one child process per arm and pair, alternating the order of the arms, pinned to one core with `--core`
(taskset, Linux); it prints per case the median CPU ratio b / a with its distribution-free 95 % interval
(`tools/paired_stats.py`, at least six pairs) and every count that differs.  `gate` runs every case on the C++ backend,
the quick cases on the Python backend (`--full` all of them) and judges each against the stored row of this platform
(`tools/bench_baseline.json`, platform = operating system and machine, e.g. `windows-amd64`, `linux-aarch64`); it
fails on
- another outcome: the stability class, the error class of a refused case, or a continuous value (average, power,
  multiplier) beyond 1e-6 of itself, the finest bar of the reference simulators (`tests/support/bars.py`);
- more work: a count above its row by more than the spread of that count over the stored platforms (with one platform
  stored, any increase); `screened` (candidates no probe can reach) is not work: its changes are reported;
- another event structure (events per period, event and step counts of the values) than the row of this platform;
- a platform without rows: its outcomes are judged against the stored platforms, its work and event structure are
  listed, not judged, and the gate fails until `--write` records its rows.

Less work passes and is reported.  CPU time is reported as the ratio to the row's with the spread of `--repeat` runs,
not judged.  `--write` stores the current rows of this platform (a change of the work the engine does, stated in its
commit).

## Backend selection

`Simulator(backend=...)`, `pwlsim.set_backend()`, else `PWLSIM_BACKEND` (`auto`, `cpp`, `python`), else
`PWLX_NATIVE=1` as an alias of `cpp`; `auto` uses the C++ core when `pwlsim/_native` loads, else Python.
`tests/integration/test_backend_selection.py` checks selection, fallback reporting and the missing-library case.

## Precision

`Simulator.precision` has no default: the caller states the arithmetic of the stiff configurations, as the constructor
argument `precision=` or, without the argument, the environment variable `PWLSIM_PRECISION`; the argument wins. With
neither, the construction raises `InputError` that names the settings and both ways of stating one.

| Setting | Arithmetic of the stiff configurations |
|---|---|
| `required` | binary64 per configuration unless its criterion requires tables from the exact stamps or the precise flow |
| `fast` | binary64 only (reported in `info['stiffness']` and warned where that misses the event tolerance) |
| `full` | the precise arithmetic for every configuration |

`pwlx.netlist.simulator` / `simulate` / `run`, the `pwlx.analysis` functions, the `pwlx.analytic` builders and the SIMPLIS
bridge functions that build a simulator take `precision=` and pass it on; a simulator built from another one, a copy and a
pickle keep the setting of the one they come from. `sim.precision = ...` changes it later. Every execution stamp states it
(`pwlsim.provenance`). The test processes state `PWLSIM_PRECISION=required` in `tests/__init__.py`, the tool processes in
`tools/__init__.py`, unless the variable is already set. Tests: `tests/core/test_precision_statement.py`,
`tests/core/test_precision_setting.py`.

## Environment switches

The opt-in switches (off by default):

| Switch | Effect | Test |
|---|---|---|
| `PWLSIM_STORAGE=lazy-powers` (`sim.lazy_powers = True`) | Python backend: power tables filled on demand, same bytes (the C++ core keeps its own tables) | `tests/integration/test_lazy_powers.py` |
| `PWLSIM_CANONICAL_PEAKS=1` (`sim.canonical_peaks = True`) | state and peak queries independent of the cache history; `=per-query` builds a basis per query | `tests/integration/test_canonical_peaks.py` |
| `PWLSIM_EVENT_SEARCH=interpolation` / `verified` / `bisection` | secant probes on the event bracket / with every decision checked / counted plain bisection; `verified` and `bisection` run on the Python backend (a C++ selection falls back, `backend_stats()`), `interpolation` probes on the Python backend only (`STATUS.md`) | `tests/integration/test_event_search.py` |
| `PWLSIM_BLOCKS=1` | exponentials and powers by independent and lower block-triangular groups (values differ from the dense form at rounding level) | `tests/integration/test_block_dynamics.py` |
| `PWLSIM_LAZY_RECORD=1`, `PWLSIM_TRACK_GATE_EDITS=1` | lazy recording, gate-edit tracking | - |
| `PWLSIM_CHECK_D1C=1` | Python backend: asserts C_x D_dir = 0 on every reduced configuration of a circuit without blocks (a check: a run that violates it raises AssertionError, values are unchanged); read when `pwlsim` is imported | - |
| `PWLSIM_CREEP=observe` / `stop`, `PWLSIM_CREEP_CAP_S`, `PWLSIM_CREEP_K` (20), `PWLSIM_CREEP_NTARGET` (5), `PWLSIM_CREEP_LOG`, `PWLSIM_CREEP_TAG` | creep stop of `continuation()`, read at every call: `stop` ends a march with a 'creep stop' ConvergenceError when the time to the target at the rate of its last two steps exceeds K x the cap time left, or after NTARGET failed attempts at the target; `observe` only logs the decisions (JSON lines) | - |

Switches with a default that change results when set (stated in every execution stamp, `pwlsim.provenance`, as is `PWLSIM_PRECISION`):

| Switch | Effect | Test |
|---|---|---|
| `PWLSIM_EXTRAS=full` / `search`; `PWLSIM_EXACT_PEAKS`, `PWLSIM_REFINE_MOMENTS`, `PWLSIM_REFINE_SAMPLES` = 0 / 1 (`sim.set_extras`) | output refinements, all on by default (`full`): stationary points on the extrema mesh, refined moments and samples of cancelling outputs; `search` turns them off (peaks from samples refined by bisection, plain products); the trajectory does not depend on them | - |
| `PWLSIM_MAX_EVENTS_PERIOD=N` (`Simulator.max_events_period`) | state events allowed per period T of a run before `EventDensityError` (default 20000; 0 = no limit); read when `pwlsim` is imported | - |
| `PWLSIM_REC_STEPS_MAX=N` (`Simulator.rec_steps_max`) | a recorded interval is split after N standard steps (default 20000; 0 = never); read when `pwlsim` is imported | - |
| `PWLSIM_PIECE_STEPS_FULL=N` (`Simulator.piece_steps_full`) | a recorded piece with more than N steps keeps its N x N step sums instead of its step states (default 2048; 0 = never); read when `pwlsim` is imported | - |
| `PWLSIM_BLAS_LIB`, `PWLSIM_CORE_LIB` | path of the BLAS / LAPACK library the C++ core binds (default: the OpenBLAS NumPy loaded) and of the C++ core library (default: `pwlsim/_native`); another library can change values at rounding level | `tests/integration/test_backend_selection.py` (`PWLSIM_CORE_LIB`) |

## Extension points for user libraries

- `pwlsim.register_stamp_switch(name, environment_variable, default='off')`: a switch of a user library is stated in
  every execution stamp (`pwlsim.provenance.execution_stamp`): the simulator / options attribute `name`, else the
  environment variable. `pwlsim.provenance.stamp_switches()` lists the switches in force.
- `pwlsim.set_phase_hook(hook)`: a timing hook receives the solve phases: `hook('cold' | 'warm')` when the outermost
  steady-state solve starts, `hook('homotopy')` when `continuation()` starts, and `hook(previous)` with the phase it
  returned when the call ends. Names only; its result or errors never reach a solve.
- Component models of a user (transformers, magnetics, device tables) live in the user's code and put resistors,
  coupled inductors, capacitors, sources, switches and diodes into a `Circuit`; `examples/user_transformer/` shows one.

## Periodic steady state: what `steady_state` returns

From a start state (`x0`, else the default state after `n_init` plain periods):
- `route='evolve'` (the default): the orbit the circuit's own transient from the start settles to -- time evolution
  with a local Newton attempt (full steps that each contract the correction by half) before every block of 25
  periods, the first one before any period, so that a warm start converges at once.  Where several stable orbits
  coexist the result is the one the transient from that start reaches, on both backends.
- `route='newton'` (the default with `orbit='any'`): globalised Newton (affine covariant damping, every decision in a
  floor-free measure: the unknowns in the circuit scale of their class).  An acceptable orbit it reaches is the
  result; another one is left: displaced by 1e-3 along its growing eigenvector on the side of the start, then the
  evolution above.  Which stable orbit this is follows Newton's basin, not the transient's.
- `orbit='any'`: the orbit whatever its stability (unstable orbits for boundary and saddle-node analysis).
- `steady_start` (`'direct'` / `'settled'`) is the start of route `'newton'`: from the start state holding the
  structural conserved quantities, or after plain periods until the switching pattern repeats, holding also the
  quantities conserved along that pattern.  Route `'evolve'` holds the quantities of each evaluated period's pattern
  (at the iterate's value) in either mode, so its orbit keeps every quantity the transient keeps (`info['conserved']`).

Stability (`info['floquet']`): the period map of a switched circuit is piecewise smooth.  The run that evaluates the
orbit (else one run along it) records where a border could lie within 64 tol (scaled start state): a guard that approaches zero inside an interval,
a tangent contact, events that coincide or fall on a scheduled instant, a guard the start rests on.  The map is probed
at +-64 tol along each such border's gradient that reaches it; where the switching pattern changes the orbit lies on a
border and only one-sided monodromies exist: `sides` lists each side's multipliers (extrapolated from two probes; a
side whose derivative grows without bound has multiplier inf).  No border in reach: the orbit's own monodromy.  Sides that agree within the resolution of the one-sided derivatives are one
smooth orbit; otherwise the label is the sides' common class when both agree (`'stable'`, `'neutral'`,
`'unstable'`) and `'grazing'` when they differ or one is undetermined.  A side whose probe runs cannot start (no
admissible start state there) is listed as `'inadmissible'` and left out of the class.  Acceptable: `'stable'`,
`'neutral'`, or `'grazing'` with no growing side (every side stable, neutral, undetermined -- no one-sided Jacobian
there -- or inadmissible).  Without `nper`, an evolution that settles on a period-k pattern instead returns that
period-k orbit (`info['attractor']`, e.g. `'period-4'` of a peak-current loop above D = 0.5).  No acceptable orbit and no pattern
within `max_transient` periods: `UnstableOrbitError` (a `ConvergenceError`) naming the orbits met (grazing ones by
their one-sided multipliers) and the evidence: `attractor='drift'` (the state advances by one increment per period)
or `'aperiodic'` (spread of the period-end states, closest k-period repetition; the transient is the analysis of such
an attractor).  `info['orbit_search']` reports the search.  Tests:
`tests/adversarial/test_steady.py`, `tests/core/test_orbit_border.py`.  `steady_state_autonomous` refuses an orbit
that is not acceptable (`orbit='any'` returns it).

## Public engine views for add-on modules

Read-only views (`Result.output_coefficients`, `Result.piece_configuration`, `Result.state_at`,
`Simulator.configuration`), the post-allocation stamp hook `Simulator(..., stamp_hook=f)` and the restart / replay
views (`Simulator.replay`, `pending_actions`, `suppressed_guards`, `consistent_key`, `event_label`, `source_vector`,
`gate_edges`, `gate_edges_at`, `pwlsim.reduction_blocks`) return the values of the private calls behind them.
Contracts: docstrings in `src/pwlsim/simulator.py`; tests `tests/integration/test_views.py`, `test_stamp_hook.py`,
`test_replay_views.py`.

## Licence

Copyright (C) 2026 AzidoPP.  This program is free software: you can redistribute it and/or modify it under the terms
of the GNU General Public License version 3 as published by the Free Software Foundation.  It is distributed without
any warranty; the full terms are in `LICENSE`.
