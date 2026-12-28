# Sweeps and statistics: pwlsim.sweep, pwlx.sweep, pwlx.stats

Example: `examples/guide_sweep_stats.py`. Conventions: [start.md](start.md#conventions).

## Sweeps and statistics

`pwlsim.sweep(build, points, workers=2, ...)` solves many points with one `Simulator` (one configuration cache) per worker; `build()`
returns the `Simulator`. A point is `{element: value, 'T': period, 'gates': schedule, 'kw': steady_state arguments}`, absolute with respect
to the circuit `build` returned (elements changed by an earlier point and not listed are restored first); chains are warm started; a failed
point is a falsy `pwlsim.SweepFailure`. `workers=1` runs in the calling process; `mode='process'` spawns workers (functions must be
importable; guard the entry point), `'thread'` shares one cache of the core. `pwlx.sweep`: `Parameter` / `ParameterSpace`, a solver `solve(point)`
returning `{'result':..., 'quantities': {...}}`, studies (`sweep_1d`, `map_2d`, `monte_carlo`, `corner_search`, ...), `SweepRunner` with
warm starts, mode-boundary bracketing and a SQLite `ResultStore` (resume, CSV). `pwlx.stats`: `PeriodicModel` from a `Parameters` object, a
builder returning a `Simulator` for absolute values and named measures (`Result -> number`); `sensitivities` (fixed-point tangent with event
saltation), `curvatures`, `propagate` (quadratic surrogate under `Tolerances`), sampling, estimators, extrema, continuation and tuning.

```python
results = P.sweep(build_buck, [{"RL": r} for r in (8.0, 4.0, 2.0, 1.0)], workers=1, measure=measure_vout)
s = sensitivities(model)                               # s.dvalue[i, j] = d measure_i / d parameter_j
budget = propagate(s.point, s.value, s.dvalue, Tolerances([Uniform(2.97, 3.03), Uniform(499.9, 500.1)]))
```

## Interface

### pwlsim.sweep and SweepPool

`SweepPool(build, workers=2, solve=None, measure=None, start_method='spawn', mode='process')` keeps one `Simulator` per
worker; `mode` `'process'`, `'thread'` (shared cache of the core; a worker whose circuit, triggers or settings differ has its own), `'auto'`; `workers == 1` runs in the calling process; context
manager. `map(points, groups=None, warm=True, chunk=None, info=False)` returns results in point order (`info=True`: also
per-point dicts `pid`, `cpu_s`, `configs_built`, `cache`, `t_build`, `worker_points`); `warm` `True`, `'carry'` or `False`;
`close(cancel=False)`. `build`, `solve`, `measure` are callables, `(path, name)` or `'path.py:name'`.
`groups`: chains (lists of point indices, every index exactly once, else `PWLError`), default blocks of `chunk` points. A custom
`solve(ctx, point, warm)` returns `(result, warm for the next point)`; `ctx` is what `build` returned, `warm` is None at a cold
start, and `measure` is not called. The default solve without `measure` returns a dict: `x0`, `key0`, `losses`, `balance` and
solver figures such as `iterations`, `residual`, `period`.
`sweep(build, points, workers=2, solve=None, measure=None, groups=None, warm=True, chunk=None, info=False,
start_method='spawn', mode='process')` is the one-shot form; `measure(result, point)` returns the stored dict; a point of
the default solve: `{element: value | {param: value}, 'T': period, 'gates': schedule or callable(T), 'kw': {steady_state
arguments}}`. `SweepFailure(index, point, error, message, traceback='')`: falsy placeholder of a failed point.

### pwlx.stats

Sensitivity, tolerance and statistics of periodic circuits. A `Parameters` object fixes the order, nominal values, units and
optional netlist bindings of the coordinates; a builder receives a dict of absolute values and returns a `Simulator`; a
measure maps a `Result` to one number. Arrays follow the order of the parameters (columns) and of the measures (rows).

```python
# Parameters and models
Parameter(name: str, value: float, unit: str, target: str | tuple[str, str] | None = None, scale: float | None = None)
Parameters(*items)
  .vector(values=None)  .named(values=None)  .apply(circuit, values=None)  .scales
PeriodicModel(parameters, build, measures, *, tol=1e-11, nsamp=16)
  .simulator(values)  .solve(values=None, warm=None)  .measure(result)
write_csv(path, columns, rows);  SingularOrbit();  ModeBoundary();  NonSmoothResponse(indices, order, *, names=None, parameter=None);  event_signature(result);  warm_start(result);  state_at_phase(result, phase)
# Derivatives
Sensitivity(parameters: tuple, states: tuple, outputs: tuple, point: ndarray, state: ndarray, value: ndarray, event_times: ndarray, mode: tuple, monodromy: ndarray, jacobian_method: str, dstate: ndarray, dvalue: ndarray, dtime: ndarray, state_error: ndarray, value_error: ndarray, time_error: ndarray, step: ndarray);
sensitivities(model, values=None, *, selected=None, step=0.004, warm=None)
Curvature(linear: Sensitivity, parameters: tuple, d2state: ndarray, d2value: ndarray, d2time: ndarray, state_error: ndarray, value_error: ndarray, time_error: ndarray)
  .quadratic_bound(radii)  .nonlinearity(radii)
curvatures(model, values=None, *, selected=None, step=0.012, first_step=0.004, warm=None)
# Distributions and tolerance budgets
Uniform(low: float, high: float)
  .ppf(u)  .moments  .support
Normal(mean: float, sigma: float)
  .ppf(u)  .moments  .support
TruncatedNormal(mean: float, sigma: float, low: float, high: float)
  .ppf(u)  .moments  .support
Discrete(values, probabilities)
  .ppf(u)  .moments  .support
Tolerances(drivers, loadings=None, offset=None)
  .transform(unit)  .moments  .mean  .covariance
Budget(linear_mean: ndarray, linear_covariance: ndarray, linear_interval: ndarray, mean: ndarray, covariance: ndarray, physical_share: ndarray, driver_share: ndarray, interval: ndarray, interval_method: str)
  .rss
propagate(point, value, gradient, tolerances, *, hessian=None, coverage=0.95)
# Sampling and estimators
sample_design(method, n, dim, *, seed=None);  sobol(n, dim, *, seed=None, start=0);  halton(n, dim, *, seed=None, start=0);  latin_hypercube(n, dim, *, seed=None);  centered_discrepancy(points)
OrbitSampler(model)
  .evaluate(point, index)
SampleBatch(points: ndarray, values: ndarray, warm_from: ndarray, failures: dict)
  .require_complete()
evaluate_samples(model, points, *, workers=1);  monitor_iid(values, spec, checkpoints, *, seed, probability=0.5, confidence=0.95, resamples=999);  wilson(successes, n, confidence=0.95);
bootstrap_quantile(values, probability, *, seed, confidence=0.95, resamples=999);  replicate_interval(estimates, confidence=0.95);  importance_normal(failure, shift, n, *, seed);  importance_estimate(failed, log_weight)
# Extrema, sweeps, continuation and tuning
Extremum(point: ndarray, value: float, gap: float, status: str);  WorstCase(minimum: Extremum, maximum: Extremum, corner_min: Extremum, corner_max: Extremum, vertices: int, evaluations: int);  corner_extrema(value, bounds, *, signs=None, max_vertices=65536);
box_extrema(value_gradient, bounds, *, hessian_bound=None, tolerance=1e-08, max_boxes=2048, max_vertices=65536, value_error=0.0, gradient_error=None);  quadratic_extrema(point, value, gradient, hessian, bounds, *, max_faces=65536);
AdaptiveSweep(points: ndarray, values: ndarray, modes: tuple, cells: tuple, boundaries: tuple);  adaptive_sweep(evaluate, bounds, *, atol, boundary_tol, rtol=0.0, max_change=inf, initial=2, max_points=4096);
sweep_periodic(model, names, bounds, *, values=None, **options)
Surface(center: ndarray, scale: ndarray, terms: tuple, coefficients: ndarray, fit_rmse: ndarray, fit_max: ndarray, loo_rmse: ndarray, validation_rmse: ndarray | None, validation_max: ndarray | None)
  .predict(points)  .gradient(point)  .hessian()
factorial(base_factors, *, generators=(), bounds=None);  fit_surface(points, values, *, degree=2, validation=None);  Branch(state: ndarray, parameter: ndarray, multipliers: ndarray, events: tuple, status: str);
BranchEvent(kind: str, state: ndarray, parameter: float, multipliers: ndarray, bracket_width: float);  continue_branch(mapping, state, parameter, *, state_scale, parameter_scale, ds=0.05, steps=40, direction=1, tol=1e-11, event_tol=1e-09, detect_flip=True);
continue_gain(model, tuning, output, *, values=None, state_scale, target_scale, **options);  continue_periodic(model, name, *, values=None, state_scale, **options);
Tuning(point: ndarray, value: ndarray, residual: ndarray, jacobian: ndarray, active: ndarray, evaluations: int, met_targets: bool, status: str);  tune(evaluate, initial, target, bounds, *, output_scale, parameter_scale, tol=1e-08, max_evaluations=80);
tune_periodic(model, names, targets, bounds, *, values=None, output_scale, **options)
```

- `Parameter`: `target`: an element name or `(element, keyword)` for `Circuit.set(element, keyword=value)` (unbound coordinates are handled by the builder); `scale`: physical step scale, default `abs(value)`, positive and finite, so a zero nominal needs `scale` (ValueError otherwise).
- `Parameters`: ordered flat vector (distinct names and targets; ValueError); `vector(values)`: array from a mapping (unknown name KeyError), a complete array, or None (nominals); `apply(circuit, values)` sets bound fields through `Circuit.set`.
- `PeriodicModel`: `build(named values)` returns a `Simulator`; `measures` maps names to `Result -> finite real or complex`; ValueError for no measures, `tol <= 0`, `nsamp < 1`; `solve` is a `steady_state` (ConvergenceError if the complementarity audit fails); `measure(result)` gives an array in measure order.
- `ModeBoundary`: a local difference crosses a change in the discrete event sequence.
- `NonSmoothResponse`: one-sided limits of a recorded quantity differ across the refined stencil.
- `event_signature`: `(key0, events, key1)`: start configuration, ordered interior event labels, end configuration.
- `warm_start`: `dict(start=orbit.start_state)` for `steady_state` of a neighbouring circuit.
- `Sensitivity`: first-order result of `sensitivities`: `dstate` (states x parameters), `dvalue` (measures x parameters), `dtime` (event times x parameters, s per parameter unit), `*_error` estimates, `step`.
- `sensitivities`: solves `(I - M) x_p = F_p` with the exact monodromy `M`, differentiates the one-period map by centred stencils (`step`: fraction of `Parameter.scale`); raises `ModeBoundary` or `NonSmoothResponse` when the stencil crosses a change of event pattern, `SingularOrbit` for a singular tangent.
- `Curvature`: `quadratic_bound(radii)`: `0.5 sum abs(d2value) r r` in a box of half-widths; `nonlinearity(radii)`: diagonal quadratic change over linear change per single-parameter radius.
- `Tolerances`: `p = offset + loadings @ Z` for independent, possibly asymmetric physical drivers `Z`; `moments` rows: mean, variance, third and fourth central moments.
- `Budget`: result of `propagate`: `linear_*` of the linear model, `mean`, `covariance` of the quadratic surrogate, `physical_share`, `driver_share`, `interval`, `interval_method` (`'Gaussian'` or `'Chebyshev'`); `rss` = sqrt of the linear variances.
- `propagate`: moments of `y + G dp + dp' H dp / 2` about `point` for `p = offset + B Z`; `value` (n,), `gradient` (n, k), `hessian` (n, k, k), real finite (ValueError); `coverage` in (0, 1): Gaussian interval if the Hessian is zero and every driver is `Normal`, else Chebyshev; with zero Hessian the interval is clipped to the support.
- `corner_extrema`: exact extreme vertices given globally valid derivative signs (-1, 0 unknown, +1).

### pwlx.sweep

Range studies. A *solver* is `solve(point)` or `solve(point, warm=None, predictor=None)` returning a dict with `"result"`,
`"quantities"` (a dict of floats) and optionally `"mode"` and `"warm"`; a `point` is a dict of absolute parameter values.
`quantity` names the entry of `"quantities"` that a study reads. A solver builds its `Simulator` with a stated `precision`; the
command-line plan of a netlist (`pwlx.sweep.cli`) states it with the key `"precision"`, else `PWLSIM_PRECISION`.

```python
# Parameters
Parameter(name, value=None, *, kind='design', unit='', range=None, values=None, points=None, scale='linear', distribution=None, tolerance=None, target=None, metadata=None, bounds=None)
  .grid()  .sample(n: int, seed=None)  .descriptor()  .tolerance  .role
CoupledParameter(name: str, depends_on: tuple[str, ...], function: object, kind: str = 'operating', unit: str = '')
  .evaluate(point)
ParameterSpace(parameters=(), *, coupled=(), couplings=None)
  .parameter(name)  .resolve(values=None)  .nominal()  .independent_values(point=None)  .grid(names=None)  .tolerance_grid(names=None, points=3)  .sample(count, *, seed=0, method='mc', names=None)  .apply(circuit, values=None)  .descriptors()  .names
  .independent_names  .kinds  .units
assumed(name, value=None, **kwargs);  design(name, value=None, **kwargs);  operating(name, value=None, **kwargs);  canonical_point(point)
# Execution and storage
SolveOutput(result: object, warm: object = None, mode: object = None, quantities: object = None);  SweepFailure(record)
SweepPlan(space: ParameterSpace, points: tuple[dict, ...], outputs: tuple[str, ...] = (), provenance: str = '')
  .grid(space, names=None, *, outputs=(), provenance='')  .points_from(space, points, *, outputs=(), provenance='')
SweepRecord(point: dict, status: str = 'success', quantities: dict = <factory>, result: object = None, warm: object = None, mode: object = None, reason: str | None = None, duration_s: float = 0.0, warm_from: str | None = None, provenance: str = '', requested: bool = True, attempt: int = 1, lane: int | None = None, parameter_kinds: dict = <factory>, units: dict = <factory>)
  .point_id  .ok
SweepResult(records: list[SweepRecord], requested: tuple[dict, ...], boundaries: list[ModeBoundary] = <factory>, folds: list[Fold] = <factory>, elapsed_s: float = 0.0)
  .records_for(points)  .values(name=None)  .by_point()  .export_csv(path)  .successful  .failures  .solves
SweepRunner(solve, *, measure=None, mode=None, warm_start=None, space=None, policy=None, provenance='', store=None)
  .run(points=None, *, plan=None, space=None, lane=0, lanes=1, resume=True, retry_failed=False, strict=False)
ContinuationPolicy(max_refinements: int = 8, boundary_tolerance: float = 0.0, minimum_step: float = 0.0, retry_cold: bool = True, detect_folds: bool = True)
ResultStore(path, *, provenance='', create=True)
  .close()  .save(record, *, kinds=None, lane=None, attempt=None)  .status(point)  .attempts(point)  .records(*, status=None)  .quantities(point)  .export_csv(path, *, status=None)  .merge(sources, *, require_provenance=True)
Fold(low: dict, high: dict, output_low: float, output_high: float, bracket_width: float, point: dict | None = None, error: float | None = None);  ModeBoundary(low: dict, high: dict, low_mode: object, high_mode: object, width: float);
run_sweep(solve, points=None, *, space=None, measure=None, **options);  run_lanes(runner, points, *, space=None, lanes=1, workers=None, store_paths=None, memory_guard_gb=3.0);  order_points(points, *, names=None);  available_memory_gb()
# Studies
sweep_1d(space, parameter, values=None, *, solve=None, runner=None, measure=None, tolerance_space=None, tolerance_points=3, quantity=None, **options);
map_2d(space, first, second, first_values=None, second_values=None, *, solve=None, runner=None, measure=None, quantity=None, **options);
monte_carlo(space, count, *, solve=None, runner=None, measure=None, quantity=None, seed=0, method='mc', confidence=0.95, quantile=0.5, **options);
sensitivity(space, solve=None, *, runner=None, measure=None, quantity=None, values=None, relative_step=0.001, small_threshold=0.01, **options);
corner_search(space, bounds, evaluate=None, *, solve=None, measure=None, quantity=None, local=True, tolerance=1e-09, **options);
track_limit(space, tracked, along, bounds, criterion, *, solve=None, runner=None, measure=None, quantity=None, count=11, tolerance=1e-06, max_iter=60, **options);
optimize(space, objective, *, solve=None, runner=None, measure=None, quantity=None, bounds=None, seed=None, gain_fraction=0.0, max_iter=80, **options);  small_signal_sweep(space, solve, *, analyser=None, runner=None, measure=None, **options);
loop_margin_analyser(loop, frequencies);  text_report(result, *, quantity=None);  BandResult(parameter: str, points: ndarray, nominal: ndarray, lower: ndarray, upper: ndarray, records: SweepResult, tolerance_records: tuple[SweepResult, ...]);
MapResult(parameters: tuple[str, str], x: ndarray, y: ndarray, values: ndarray, records: SweepResult);
MonteCarloResult(points: tuple[dict, ...], values: ndarray, mean: float, mean_interval: ndarray, quantile: float, quantile_interval: ndarray, records: SweepResult, seed: int);
SensitivityRow(parameter: str, derivative: float, effect: float, relative_effect: float, small: bool);  CornerResult(minimum: dict, maximum: dict, vertices: tuple[dict, ...], evaluations: int, local_status: str);
LimitPoint(along: dict, value: float | None, low: float | None, high: float | None, error: float | None, status: str);  LimitResult(tracked: str, along: tuple[str, ...], points: tuple[LimitPoint, ...], guaranteed: float | None);
OptimizationResult(point: dict, value: float, evaluations: int, accepted: tuple[dict, ...], status: str);  SmallSignalSweep(records: SweepResult, margins: tuple[dict, ...])
```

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
