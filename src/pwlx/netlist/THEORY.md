# Verification references and tolerances

All quantities use SI. Current is positive into the first terminal. A binary comparison checks dtype, shape and every byte, including the sign of zero. The deterministic corpus uses a separate Python construction for each text deck. The reference for a time-varying source is its own formula; a controlled source's reference is its constitutive equation on independently solved node voltages and branch currents.

## Passive and switched circuits

| Network | Independent relation |
|---|---|
| Resistive divider or current source | Kirchhoff's laws give `Vo=Vs Rb/(Ra+Rb)` and `Vo=IR`. Signed source currents and absorbed powers use the same terminal convention. |
| RC or RL step | `x(t)=xf+(x0−xf) exp(−t/τ)` with `τ=Rth C` or `L/Rth`. Mean and RMS integrate this expression and its square over the specified span. |
| Series RLC | Solve `LC v''+RC v'+v=Vs`. The two distinct characteristic roots give the over/underdamped response. A repeated root yields `v/Vs=1−(1+αt)exp(−αt)`. |
| Coupled inductors | A constant winding-voltage vector gives `i(t)=i(0)+t L⁻¹v`. For two windings `M=k√(L1 L2)`. For three windings the unlisted mutual is zero. The first terminal is dotted. |
| Ideal transformer | `vj/Nj` is common to all windings and `Σ Nj ij=0`. The secondary sign is checked with a negative turns value. |
| CQ and recovery diode | Constant current gives `Q(t)=Q0+It`, then invert each straight Q(V) segment. At constant conducting current `Q(t)=Iτ+(Q0−Iτ)exp(−t/τ)`. |
| Synchronous buck | Volt-second and charge balance give `Vo=Vin D R/(R+Ron)`. A separate two-state affine map solves `L i'=g Vin−Ron i−v`, `C v'=i−v/R` in each gate interval. |
| Full-bridge rectifier | For symmetric rails and load `R`, `(U−Vo−2Vf)/Ron = 2Vo/R + (U+Vo)/Roff`. With zero forward drop this gives `Vo=k|Vin|` in either polarity. Integrate a rectified sine for its mean and RMS. |
| Resonant half bridge | Each gate state supplies `Vth` with series resistance `Ron ‖ Roff`. Use `C vc'=ip` and `L i'=[Vth−Rth ip−vc, −Rload is]`. Compute the fixed point of the two matrix exponentials and the load RMS by 16-point Gaussian quadrature per interval. |
| Controlled branches | E imposes `vo=A vc`, F imposes `io=A ic`, G imposes `io=gm vc`, H imposes `vo=Rm ic`. KCL checks cover feedback, reverse polarity, unloaded inputs and output impedances from 1 pΩ to 1 PΩ. |
| AC | Peak phasors use `Re(X exp(jωt))`. For RC, `H=1/(1+jωRC)`. A known transconductance in parallel with C adds its admittance to the denominator. |

The independent converter reference uses SciPy's dense exponential of state equations derived directly from KCL and KVL. It does not read the engine's compiled matrices. The randomized graph checks use whole-node current balance in addition to the byte comparisons. The current scale is the largest circuit branch RMS, because all mean currents at a reactive node can vanish.

## Prescribed signals and events

Every source card is a core source law: generator states `w' = S w` inside the engine's state vector (Jordan chains for polynomial and exponential pieces, damped rotations for sines), re-anchored in closed form at the law's corners and once per period, so one exact propagation covers the whole analysis. The references are the source formulas themselves (resistive loads) and the closed-form responses of RC / RLC / first- and second-order blocks to them (`tests/netlist/test_cards.py`). A source-imposed jump of a capacitor voltage or inductor current is projected with its energy reported; a unit jump into 1 F or 1 H has projection energy 0.5 J. SFFM is the one tabulated law: its stated error (cubic Hermite, 1e-10 relative) is the reference tolerance.

A periodic steady state is the core's: the orbit is the common period of the schedule and the sources, the source phase is anchored (not a Newton unknown) and the Jacobian is the exact saltation monodromy. A free capacitor driven by a zero-mean cosine retains its initial DC bias (a conserved quantity the core holds); a nonzero mean deposits charge every cycle and is refused. A single slow RC pole has periodic starting voltage `Vhi exp(−Toff/τ) expm1(−Ton/τ)/expm1(−T/τ)`, which stays numerically evaluable for a time constant of 10¹³ periods.

AVG, RMS and absorbed power use exact engine first and second integrals. An event crossing has two possible sources. Inside an analytic piece, the signal is `y=r z+c` and its derivative comes from `z'=Mz`. On a change of configuration, compare the one-sided values at the event time. For smooth pieces, balanced derivative coordinates `w` obey `w'=Bw`. The largest eigenvalue of `(B+Bᵀ)/2` bounds forward norm growth. Its integrated bound certifies an interval has no crossing, or that the derivative retains one sign. Bisection refines a sign change using the recorded exponential solution. The same procedure applied to `y'` finds extrema between samples.

## Error scales

The standard physical tolerance is 1e-12 relative to the reference or to an explicitly named circuit scale when the reference is zero. This covers binary64 arithmetic in nodal solves, exponentials, integrals and short sums. Discrete names, diagnostics, dependency cases, matrix identities and direct-API traces use exact comparisons. Decimal suffix/function identities allow 5e-16. Generated rational-expression errors use an operation-by-operation absolute conditioning scale and a bound of four binary64 epsilons.

A crossing close to a smooth crest is ill-conditioned in time. A voltage error `δV` produces a time error of approximately `δV/|dy/dt|`. The two-exponential example uses `y=z−z²`, `z=exp(−t)`, near its 0.25 V crest. It checks the time bound from the analytic slope `z |2z−1|` and independently checks the voltage residual against eight ulps of the contributing terms. The tolerance follows the slope at each root.

For external text, the tests read back the emitted model slopes, current-sense polarity, phase and time coordinates, rather than comparing a deck to a second call to the writer. These are model-law and syntax checks. Solver parsing, iteration and convergence require a separate execution of the target program.
