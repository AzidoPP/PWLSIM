# Circuit sensitivity and statistical analysis

Install the package (README.md at the source tree root). A `Parameters` object fixes column order, nominal values, units and optional netlist bindings. A builder receives a dictionary of absolute values. Each call returns a simulator for that point. A named measure receives a `pwlsim.Result` and returns one real or complex number.

## Worked examples

Run all three designs with `python -B -m pwlx.stats.examples`. Circuit values, schedules and measures are defined in [examples.py](examples.py).

### Buck output-ripple budget

A 12 V synchronous buck drives 4 Ω through 100 µH with 0.10 Ω winding resistance and a 47 µF output capacitor. At 80 kHz and 40% duty, the capacitor voltage ripple is 11.97784 mV peak to peak. Independent uniform tolerances are ±10% for L, ±5% for C and ±1% for frequency. Quadratic propagation gives a mean ripple of 12.02903 mV and a standard deviation of 0.78727 mV. L, C and frequency account for 77.54%, 19.37% and 3.10% of the variance.

```python
from pwlx.stats.examples import buck_budget

h, b = buck_budget()
print(h.linear.value[0], b.mean[0], b.covariance[0, 0]**0.5)
print(dict(zip(h.parameters, b.driver_share[0])))
```

### Yield against a resonant gain specification

A 50 kHz half bridge drives a series tank with 100 nF, 4 Ω load and nominal L = 1/(ω²C). L varies uniformly by ±10%. Gain is the magnitude of the ratio of the exact fundamental load and drive voltages. A unit passes at gain ≥ 0.90. With seed 41, 164 of 256 units pass. The estimated yield is 64.06% with 95% Wilson interval [58.02%, 69.69%]. The impedance formula gives the independent population reference by intersecting |ω(L−L₀)| ≤ R √(0.90⁻²−1) with the tolerance interval.

```python
from pwlx.stats.examples import resonant_yield

fraction, interval, batch = resonant_yield(n=256, seed=41)
print(fraction, interval, batch.require_complete().shape)
```

### Worst case of a divider-based set point

An ideal regulator holds its feedback pin at 1.25 V. A 3 kΩ top and 1 kΩ bottom resistor set the nominal output to 5 V. The reference, top and bottom resistors vary independently by ±1%, ±1% and ±2%. The engine measures the passive divider ratio with a 1 V test source. The set point increases with reference and top resistance and decreases with bottom resistance. Evaluating two corners gives the minimum 4.840809 V at (1.2375 V, 2970 Ω, 1020 Ω) and maximum 5.165944 V at (1.2625 V, 3030 Ω, 980 Ω). The linear RSS is 56.366 mV. The observed range over 256 IID draws with seed 41 is [4.854171, 5.148683] V.

```python
from pwlx.stats.examples import regulator_limits

lo, hi, budget, observed = regulator_limits()
print(lo.point, lo.value, hi.point, hi.value, budget.rss[0], observed)
```

## Building a periodic model

```python
import pwlsim as P
from pwlx.stats import Parameter, Parameters, PeriodicModel, sensitivities

axes = Parameters(Parameter("R", 3., "ohm", "R"), Parameter("f", 500., "Hz"))
def build(p):
    c = P.Circuit()
    c.V("in", "src", "0", 12.)
    c.SW("H", "src", "a", 0, P.INF, "hi")
    c.SW("S", "a", "0", 0, P.INF, "lo")
    c.L("L", "a", "b", .012)
    c.R("R", "b", "0", 3.)
    axes.apply(c, p)
    T = 1 / p["f"]
    return P.Simulator(c, T, P.halfbridge(T, .37, names=("hi", "lo")), precision='required')

model = PeriodicModel(axes, build, {"loss_W": lambda r: r.power("R")})
s = sensitivities(model)
# s.dstate[0, 1] is d i_L(0) / df in A/Hz.
# s.dvalue[0, 0] is d P_R / dR in W/ohm.
```

For the one-period map F and its nominal state Jacobian M, the fixed-point tangent solves (I − M) xₚ = Fₚ. The simulator supplies M including state-event saltations. Centred differences and Richardson extrapolation give Fₚ at fixed x. A second set of one-period propagations along (xₚ, 1) differentiates all measures and switching times. `dtime` gives seconds per parameter unit for each interior event in `mode[1]`. `state_at_phase(result, phase)` returns the propagated state at a fixed fraction of the current period.

`step` is a fraction of each coordinate's scale, normally its nominal magnitude. Specify a scale at zero nominal. The finest stencil widths and estimated errors are returned. Choose event-location and shooting tolerances appreciably smaller than the parameter-induced change being measured. `ModeBoundary` signals an event-pattern change across the refined stencil. `SingularOrbit` indicates a numerically singular periodic tangent. An output callback must itself be differentiable on the selected branch.

A pending delayed action contributes one extra state row in seconds, listed after the physical energy states. Gate values, action identities and trigger re-arm history are held on the nominal discrete branch. For these augmented initial conditions the full state Jacobian is obtained by differencing the public transient map. Clocked trigger runs with a compatible default start use the engine's saltation matrix. Near a unit multiplier the accumulated period increments can resolve a small residual derivative that rounds out of I−M. `jacobian_method` identifies the selected route. A re-solved branch with genuinely nonunique stored energy raises `SingularOrbit`.

`NonSmoothResponse` identifies persistent one-sided derivative differences, including RMS at zero amplitude and a state sampled at a moving edge. The parameter and affected measure names are available in the first-order diagnostic. Error estimates cover the numerical stencils at the solver's chosen resolution. The output estimate is conditional on the computed state tangent.

Run `python -B -m tests.stats.run_all` with single-thread BLAS, or execute a test script directly.

## Local tolerance budget

`curvatures(model, selected=("R", "f"))` returns the first derivatives in `linear` and the selected Hessians in physical units. The point and derivative columns follow the supplied selection order. Each mixed derivative includes the motion of the state and events. `quadratic_bound(radii)` bounds the quadratic term over a box. A bound on the Hessian throughout that box is needed to extend it to the full nonlinear response. `nonlinearity(radii)` compares each single-coordinate quadratic term with the corresponding linear change.

`Tolerances(drivers, loadings, offset)` means p = offset + B Z, where each column of B multiplies one independent driver. Use `Uniform(low, high)`, `Normal(mean, sigma)`, `TruncatedNormal(mean, sigma, low, high)` or `Discrete(values, probabilities)`. An identity B describes independent physical parameters. A common column gives shared variation. `propagate(point, value, gradient, law, hessian=H)` returns mean, cross-output covariance, RSS, affine support limits, variance shares and a marginal content interval. Inputs are real and rows follow the output order. Resolve a complex coefficient into the real observables of interest before propagation. With correlated physical parameters, signed linear shares split covariance by coordinate. Independent driver shares allocate pair interactions equally.

The linear and quadratic moments are exact for their corresponding response polynomials. A ratio or resonant gain can require higher terms. Compare the local prediction with samples when the tolerance box is large.

## Sampling

`sample_design(method, n, dim, seed=...)` produces unit-cube rows for `mc`, `sobol`, `halton` and `latin`. Sobol uses Joe–Kuo D(6) direction numbers in up to 32 dimensions, with Gray-code order and an optional 52-bit digital shift. Halton uses consecutive prime bases and an optional random torus shift. `sobol` and `halton` also accept `start` for exact continuation. Use a power-of-two Sobol prefix for digital-net balance. An unshifted prefix includes zero, which has an infinite normal quantile. A seeded randomization permits independent replicates for uncertainty estimation.

`law.transform(unit_rows)` applies the physical driver distributions. `evaluate_samples(model, points, workers=1)` returns an ordered array, nearest warm-start indices and individual solve failures. Call `require_complete()` before computing yield over the requested population. Workers keep their own short state vectors. Multi-process use requires picklable callbacks and a guarded main program.

`monitor_iid(values, (lower, upper), counts, seed=...)` reports pointwise Student intervals for the mean, Wilson score intervals for yield, and percentile bootstrap intervals for a quantile at each specified prefix. These intervals assume independent observations. For randomized QMC, compute one estimate per independent shift and call `replicate_interval(estimates)`. `importance_normal(failure, shift, n, seed=...)` tilts standard normal drivers toward a failure surface and reports an unnormalized likelihood-weighted probability, SE and weight effective sample size. `importance_estimate` accepts externally supplied log density ratios.

## Box extrema

`corner_extrema(value, bounds, signs=...)` enumerates vertices left by globally valid derivative signs. Use zero for an unknown sign. `box_extrema(value_gradient, bounds, hessian_bound=B)` combines a gradient search with subdivision. B must bound every |∂²y/∂pᵢ∂pⱼ| throughout the box, or be a function returning such a bound on a subbox. The linear Taylor term plus ½ rᵀ B r encloses each cell. The extremizing parameter vectors, corner extremes, global gap and certification status are returned. Supply oracle error bounds when using numerical values and derivatives. A local Hessian at one point alone only supports a local model. `quadratic_extrema` checks stationary points on every relevant face of an explicit quadratic model.

## Sweeps and continuation

`sweep_periodic(model, names, bounds, atol=..., boundary_tol=...)` samples one or two named parameters. Smooth-line midpoint error, output span (`max_change`) and observed mode changes drive directional bisection. Brackets use physical coordinates. `cells` retains smooth, boundary and unresolved regions. `adaptive_sweep` accepts a general callable returning (outputs, mode). Finite probe grids can miss isolated features between probes.

`factorial(3, generators=[(0,1,2)])` produces the eight-run fraction D=ABC. Omit generators for a full two-level design. Pass physical bounds to scale columns. `fit_surface(X, Y, degree=2, validation=(Xv,Yv))` returns a polynomial with prediction, gradient, Hessian and fit errors. The design must identify its terms. A centre level or additional design rows are needed to distinguish pure quadratic terms from the intercept of a two-level design.

`continue_periodic` traces fixed points with pseudo-arclength Newton correction, using the physical monodromy. Supply physical state scales. A simple fold has a +1 crossing and a turn of the parameter tangent. A −1 crossing is a period-doubling candidate. For an inverse problem use `continue_gain(model, tuning, output, state_scale=..., target_scale=...)`. The returned state includes the tuning coordinate, and the continuation parameter is the specified output. A fold of this augmented condition locates a gain peak. `continue_branch` also accepts a standalone one-parameter map. Its status records a terminal corrector failure and preserves the accepted points.

## Tuning and tables

`tune_periodic(model, names, targets, bounds, output_scale=...)` adjusts the selected coordinates using the implicit physical Jacobian. Supply an ordered mapping of real output targets and one scale per output. The solver minimizes squared residuals in those units with box-constrained Gauss–Newton steps. `met_targets` checks the requested normalized accuracy independently of optimizer termination. The return value includes the parameter vector, achieved outputs, normalized residuals, Jacobian and active bounds.

`Parameters.apply(circuit, values)` calls `Circuit.set` for each bound element. A tuple such as `("Q", "ron")` binds a device field. An unbound coordinate is available to the model's own timing or netlist builder. `write_csv(path, columns, rows)` writes a rectangular UTF-8 table by atomic replacement.
