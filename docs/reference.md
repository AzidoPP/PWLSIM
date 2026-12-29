# pwlsim engine reference

Numerical method, settings and limits of the engine package; the layers of `pwlx` document themselves in
`src/pwlx/<layer>/README.md`. Algorithms are named by their place in `cpp/` (sources in `cpp/src/`, headers in
`cpp/include/pwlsim/`); a name ending in `.py` is a module of `src/pwlsim/`.

## The engine

`pwlsim` simulates piecewise-linear circuits exactly: inside an interval of fixed configuration the state follows
z' = M z with the exact matrix exponential; state events are located on the exact solution; integrals, averages,
rms values, Fourier coefficients and peaks are exact per piece.  The engine is the C++ core (`cpp/`, built by
`build.ps1` / `build.sh` into `pwlsim/_native/pwlsim_core.dll` / `libpwlsim_core.so`); `pwlsim/*.py` is its Python
interface: circuits and netlists, the compiled description handed to the core, the queries of its records, AC
analysis, continuation and sweeps.  Every run needs the core: without the library it raises `FileNotFoundError`.

- Elements: R, L, C, PWL capacitors q(v) (`CQ`), ideal transformers, ideal switches with gate schedules, diodes
  (vf, ron, roff; optional stored charge tau), MOSFET macro (`Circuit.mosfet`), core controlled sources E / G / F / H
  (linear control expressions), linear blocks (`LTI`, `TF`, `Integrator`), time-varying sources (`Sine`, `Pulse`,
  `PWL`, `Exp`, carriers, `Tabulated`, ...) as generator states with their own event stream, triggers on outputs.
- Segment elements (`pwlsim/segments.py`): `PWLMap`, `Limiter`, `PWLR`, `LQ` (flux-defined PWL inductor): every
  breakpoint is one complementarity pair of the configuration solver (an ideal pair behind 1 ohm driven by the input
  minus the breakpoint), so segment changes are configuration changes for the event search, the periodic solver and
  the linearisation; the same networks are registered devices (netlist X cards 'pwlr', 'pwlmap', 'limiter', 'lq', and
  the PWL FETs 'nmos_sat' / 'pmos_sat' / 'njfet' / 'pjfet' in pwlx.devices.library: ramps of v_gs for the saturation
  current, the channel a resistor in series with two current-limiting ideal pairs).  Mode blocks: `RateLimiter` and
  `Integrator(..., lower, upper)` are block states whose modes (tracking / slewing, free / at a limit) are positions
  of the configuration key, decided by the instantaneous solver, located by the event search; X cards
  'ratelimiter', 'clampint', netlist cards SLEW and INTEG with LO / HI (the tool writers: PLECS Rate Limiter /
  Integrator with limits, a relaxed state for ngspice and SIMPLIS).  Small signal (`pwlx.smallsignal` floquet,
  linearize, sampled models): each configuration's mode relation (held deviation 0, tracking deviation = the input's)
  applies at every boundary and a tracking block's direct source feedthrough is lifted out of the interval
  coordinates (`pwlx/smallsignal/modes.py`, THEORY.md "Mode blocks"); an orbit resting on a mode border over a piece
  is refused (`ModeBlockError`).
- Discrete layer (`pwlsim/discrete.py`, `cpp/src/discrete.cpp`): clocks (bits with their own period, part of the
  orbit), sampled blocks with held registers (state kind 'H': `DiscreteLTI`, `DiscreteTF`, `ZOH`, `UnitDelay`, `FIR`,
  `MovingAverage`, `Quantizer`, `ADC`, `DiscretePID`; computation delay), comparators writing a bit, the logic network
  (`Logic` gates, mux, lut, `FlipFlop` D / JK / T / SR, `Latch`, `Counter`, `OneShot`, `DeadTime`; transport and
  inertial delays) and `LogicSource` (a bit-driven output stage).  Bits are entries of the gate vector (part of a
  periodic orbit's discrete signature); a register write is an input jump with its exact Jacobian; a zero-delay
  logic loop is refused (`LogicLoopError`).  One instant applies its scheduled changes (source events, edges,
  delayed actions, the register writes they clock) together before the comparators and the logic act on them;
  what the logic causes follows as later rounds of the instant (module docstring of `pwlsim/discrete.py`).
- The configuration at an instant (`lcp.cpp`; the formulation in `lcp.hpp`): every diode is a complementarity pair; a candidate
  configuration is consistent when each pair's basic variable (on-state current, or vf - v off) is lexicographically
  non-negative along the candidate's own trajectory (value, then derivatives up to the state dimension, with the zero
  bands of the instant); a least-index criss-cross in configuration space finds it; state jumps (impulsive charge /
  flux redistribution) are entered only at a run start or a source step and only with impulses in the conducting
  direction; non-unique configurations of active networks raise `NonUniqueConfigError`, undecidable instants
  `ConsistencyError`; counters in `sim.stats['lcp']`.
- Ideal loops and cut-sets: each configuration is propagated in its minimal coordinates (no drift off the
  constraint manifold); conserved quantities (floating node groups, inductor loops) are held at the user's value in
  periodic steady state (`info['conserved']`).
- AC (`pwlsim.ac_analysis`, module docstring of `pwlsim/ac.py`): the phasors of one configuration from the compiled
  network every run uses (the configuration rows of `mna.py` `configuration_matrices` / `configuration_flow`), so every
  element has its AC: passives, coupled groups (without the inverse inductance matrix), ideal transformers, E / G / F /
  H, LTI / TF / Integrator blocks, segment elements and mode blocks in the configuration's segment / mode.  The
  descriptor pencil (s E + P0) z = B U over [states; MNA unknowns] is solved at every frequency (equilibrated LU,
  iterative refinement with exact residuals: each phasor to the rounding of the stored system's solution); loops
  of capacitors / voltage sources, cut-sets and improper responses (j w C U) are rows of it.  Floating node groups
  are found from the stamps' structure, conserved quantities at s = 0 (a capacitor-isolated node, an inductor loop,
  an integrator) from the structural rank of P0; their rows border the pencil, so f near 0 keeps its digits and
  f = 0 is the limit s -> 0.  The compiled network (per structural version of the circuit) and each configuration's
  pencil, pins, conserved quantities, sparsity pattern and column order are kept and reused by every later call and
  frequency.  The refinement costs about 0.3 ms of fixed work per call (two exact-residual passes), so a one-state
  single point takes about 0.4 ms against 0.1 ms of a solve without refinement; it is the correctness mechanism (each
  phasor to its rounding, detection of a pencil singular to working precision).  The configuration comes from an operating point (`operating_point=` a Result of one
  configuration, or `key=`), else switches / diodes off, CQ at their bias, mode blocks from their initial state;
  `states=` / `bias=` / `replace=` adjust it; a CQ takes the incremental capacitance at its voltage (the mean of
  the two slopes at a breakpoint).  Refused: a switching orbit as operating point, a pole at f = 0 that the drive
  excites, a pencil singular at a requested frequency (an exactly zero pivot, or the refinement does not converge:
  eps cond >= 1/2, an undamped pole there), a gain-1 tracking loop (the transient's reason), sampled blocks (a
  sampled-data response) and unbalanced current into a floating node group.  Solved in Python over the compiled
  network; the core is needed only for an operating point that comes from a run.  A switching orbit's
  small signal is `pwlx.smallsignal`'s.
- Periodic steady state: Newton shooting with the exact monodromy (simultaneous transitions composed over their
  orders).  `route` decides which orbit is returned: `'evolve'` (default with `orbit='stable'`) the orbit the circuit's
  own time evolution from the start settles to (plain periods with local Newton attempts that hold every quantity
  conserved along the evaluated period's switching pattern at the iterate's value, so the result keeps what the
  transient keeps, e.g. the charge of a node isolated by a switch that stays open); `'newton'` (default with
  `orbit='any'`) the orbit of the globalised Newton iteration from the start.  `steady_start` decides how route
  `'newton'` starts: `'direct'` from the start state, holding the structural conserved quantities only; `'settled'`
  after plain periods until the switching pattern repeats, holding also the quantities conserved along that pattern.
  Route `'evolve'` holds the pattern's quantities with either start mode.  Without `nper` an evolution that settles on
  a period-k pattern returns that period-k orbit (`info['attractor']`).  Continuation (`homotopy=`), autonomous orbits
  (`steady_state_autonomous`), sources with their own period (`nper`).  Held registers are converged when their period
  residual is within the arithmetic rounding of their own map (an exact fixed point of the discrete map); registers
  circulating in a ring (a block without input whose update copies its registers in a cycle: every code word is
  periodic) are held at their declared values like conserved quantities (`info['conserved']`, 'register ...').
- Sliding: a zero-hysteresis comparator whose action reverses its own input at the threshold (a reset-dominant latch
  whose set input is still asserted, a bang-bang loop without delay) is integrated as a Filippov sliding segment
  (`sliding_watch.cpp`, `sliding.cpp`), entered after two alternating firings of the comparator's triggers adjacent in time (the state
  still between them: its rate times the dwell within 1e-6 of its scale; a threshold touched once per period is not
  sliding): the guard is held at zero with z' = (1 - lam) f_A + lam f_B, lam = c f_A / (c f_A - c f_B);
  exact linear flow where the two configurations differ by source terms only, error-controlled numerical integration
  (relative tolerance 1e-12, event entry `numeric=True`; a motion that no step continues with a finite state is refused
  with `ChatteringError`) otherwise; exits at lam = 0 / 1 and other guards, read at least
  16 times per period of the fastest oscillation that has not decayed, with the extremum between two points where the
  slopes admit one (exact flow), or at 8 points per integration step.  At a
  scheduled instant inside a segment (clock edge, source corner, delayed write) the fields after the instant decide:
  the comparator's triggers are armed into the instant, a side whose field drives the guard through fires there, and
  where both sides still drive it onto the surface (the configurations cycle through the pair at the instant) the
  segment continues from the instant.  After an event at the end of a segment (another guard) the surfaces that still
  hold go on at once: the switching of each is read by firing its comparator at the state.  lam is the share of the side the pair's rising trigger switches to, its range
  in the event entry taken over the whole segment, both ends included.  A hysteresis narrower than the unarmed band of
  the guard (100 x its event tolerance) cannot be resolved and is a zero-hysteresis comparator (sliding on the middle
  of the band); a wider band runs as its relay cycle (an EventDensityError naming the relay cycle when that exceeds the
  event budget).  Comparators on one input whose thresholds are not resolved from each other cross as one; each is paired
  with the trigger that writes its own bit back, so their order of declaration has no part in the motion.  A comparator
  resting exactly on its threshold keeps its bit through instants that do not move its input.  Recorded outputs are the averages of the chattering pair, (1 - lam) y_A + lam y_B, mean squares and
  products the averages (1 - lam) y_A^2 + lam y_B^2; `Result.events` has a `'sliding'` entry per segment (span, range
  of lam) in place of the pair's own firings; every other event stays listed.  Where several comparators slide at once their
  switchings are taken as independent: a mean square, product or energy of outputs that two of them switch depends on the phase between them,
  which the sliding limit does not determine, and warns (`Result._warn_joint`).  The steady state shoots through segments (entry saltation, exact flow).  Refused (ChatteringError naming
  the reason): a comparator input that is not the same function of the state in the two configurations, a surface
  that is not attractive.
- Start of a run.  A continued run (`start` or `key0` given) starts at an instant like every other.  A `RunState` holds the
  configuration and the gates before the changes due at the start, the guards that are armed and those that cross at that
  very time.  A crossing or a delayed action within the timing tolerance before the end of a run, where a gate edge, a source
  knot or another action is due, is one instant with that change: it belongs to the next run, whose start is that instant
  (`end_state.t`, up to the tolerance before `t1`), and the run itself goes on to its end without it.  From the `end_state` of a run
  the next one goes on as inside a run, nothing is resolved again.  Where element values changed in between and contradict
  the state (a constraint, a diode or segment beyond its bands, a comparator bit), and after `replace`, it is an initial value.
  Of a start stated by hand `key0` (`final_key` of a run,
  `key_start` of an orbit) is the configuration before these changes, `gv0` holds the gates after them.  A gate stood where its switch stands in `key0`: one that `gv0` (or the schedule) holds at the other level
  changes at the start, with or without a scheduled edge.  One that drives no switch stood at the other level where it has
  an edge; the bits of the discrete layer stand as given.  The gate edges, a source knot, the delayed actions due there and
  the sampled blocks the edges clock act together, and every trigger and comparator is judged from the left limit to the
  configuration after them; the start has an event with its changes and the triggers that fired, so the events of a run
  that is cut add up to those of the uncut run (exceptions: `STATUS.md`, "Runs cut at an instant").  The registers of the
  start state are those before the writes at the start: `res.x1` of an orbit or of the run before, not `res.x0`, which
  holds them after the writes.  An orbit is made of such runs: a current limit that the turn-on at t = 0 exceeds fires in
  every period, and the gates before the edges at the origin are part of its discrete state.  A change within
  1e-12 T of the end of a run belongs to the next one.  With `gv0` alone the configuration before the start is resolved at the
  start state with the gates before the edges; only a gate that a trigger had moved before its scheduled edge needs `key0`.  A
  fresh start (neither: the first run of a transient, `period_map(x)`), and one whose state has no network before the edges
  (an inductor current that only they give a path), has no left limit: no trigger is judged across its start, the comparators
  read their levels, and no event is recorded; pass `key0=res.key_start` to `period_map` for the map of an orbit.  A sampled
  block clocked at the start reads the network before the edges, as inside a run, wherever that exists.  Where a scheduled
  change at the start needs a jump of
  the state, a start stated by hand makes it (`info['start_jumps']`), an instant inside a run and one a run goes on from
  refuse it.  A start stated by hand is an exact state: a diode is decided to the rounding of its voltage or current, and one
  whose threshold lies ahead, however close, switches where it is reached.
- Comparator bits at a run start: a fresh start reads every comparator from its input; a continued run (`gv0` given)
  keeps its bits except one that its input contradicts at the left limit by more than the guard's event tolerance (a
  gate vector carried over from another state, as an orbit solver's iterate): that bit takes its input's level and the
  logic settles on it.  A comparator that has just fired is within its tolerance and keeps its bit; a run that starts
  at a section crossing keeps the crossing's bits.
- A trigger fires once per crossing.  It is ready again when its function has gone below zero, by more than its event tolerance and also between two
  points of the event search (the interior minimum of a waiting trigger, `events.cpp` `interior_turn`), or stands at zero (within
  its event tolerance) without rising at the start or the end of an interval between events, or where a sliding segment
  ends.  A function that turns above zero has not come back, and one that stands above 100 x its event tolerance before a
  run starts (at a fresh start: at its first state) waits until it has.  `final_suppress` and `info['suppress']` name the fired triggers whose function ends below 200 x
  its event tolerance.
- The sensitivity follows a sliding segment to its end, also where another guard or a delayed action ends it.  At an
  end at lam = 0 / 1 the field is continuous and the time of the end has no part in the sensitivity.  Where the
  switching no longer moves the surface the run sets `jac_bad` and the orbit solvers take differences.
- Errors: `ConvergenceError`, `ChatteringError` (kind named), `EventDensityError`, `SingularConfigError`,
  `ConsistencyError`, `NonUniqueConfigError`, `QuasiPeriodicError`, `LogicLoopError`, `InputError` (an invalid
  element, card, device parameter or run argument: the rules of `validate.py`, applied where the input enters its
  layer; a `ValueError` as well).  A state that outgrows the binary64 numbers, or whose stored energy does (a state of about
  1e154), is refused by a `PWLError` ("overflow") with its name and the interval of time in which it does; a sensitivity that
  outgrows them while the state stays at zero is returned as inf.
- Open engine items: `STATUS.md` at the source tree root.

## Precision profiles of the output extras

The trajectory, events and steady states never depend on the profile; only queried outputs do (`pwlsim/options.py`).
Profile 'full' (the default; every suite sets it for itself) gives the 1e-9 contract of the analytic suite.  Profile
'search' (`PWLSIM_EXTRAS=search`, `sim.set_extras('search')`) switches three refinements off; measured on the analytic
cases that need them (relative to the case scale):

| switch off | what changes | measured deviation |
|---|---|---|
| `refine_moments` | integrals / means / rms / products of outputs that cancel (terms > 32 x value) are the plain product with the piece moments | grows with the cancellation: 4e-9 at a 2^-24 small-signal current under its bias, 1.9e-4 at 2^-40; 2.4e-7 .. 3.5e-5 on nearly equal lossless modes; 1e-9 .. 7e-9 on charge-pump diode charges |
| `refine_samples` | samples / values of cancelling outputs are the plain row . state product | same order as the moments of the same output |
| `exact_peaks` | `Result.peak` / extrema from the samples (largest samples refined between their neighbours) | exact where the samples resolve every turn; a sampling commensurate with an oscillation aliases: one sample per turn of cos(t + pi/3) reads 0.5 as minimum and maximum (analytic cases results/peak-sampled-*) |

## Numerical constants of the engine

Classes: **arith** = arithmetic error bound (k eps x a computed magnitude), derived; **tol** = tolerance on a value or a
time (a band inside which two cases are treated alike), a result can move with it; **param** = documented model /
solver parameter the caller can set (Simulator attribute or package tunable); **budget** = resource limit (memory,
count), changes time or memory only; **diag** = diagnostic limit that turns a run into an error. The module settings
of `constants.py` are the defaults of `types.hpp` and go to the core before every call
(tests/core/test_module_settings.py).

| Name | Where | Value | Decides | Result depends? | Class |
|---|---|---|---|---|---|
| `alg_mb` / `PWLSIM_ALG_MB` | options.py, cache.cpp `trim` | 256 MB | when the configuration cache is cleared at a public call | time / memory only (configuration numbers stay unique across clears) | budget |
| `cache_mb` / `PWLSIM_CACHE_MB`, `cpp_cache_mb` / `PWLSIM_CPP_CACHE_MB` | options.py, cache.cpp `evict_dyn_locked` | 384 / 192 MB | propagator (Dyn) eviction | no (a Dyn is rebuilt identically) | budget |
| `max_same` | options.py, integrate.cpp `state_event` | 60 | re-entries of a configuration within one event cluster before ChatteringError (the message says whether the cluster is one instant or advancing times) | only whether a run errors | diag |
| cluster width | run.hpp `EventCluster` | 4 x timing tolerance | which consecutive events form one "instant" for max_same / max_cascade | only whether a run errors | tol |
| `max_cascade` | options.py | 20000 | events per cluster | only whether a run errors | diag |
| `max_events`, `max_events_period` | options.py | 200000 / 20000 per period | state events of a run; the edges of each clock in a run (checked before they are generated) | only whether a run errors (EventDensityError) | diag |
| `TOL_EVENT_ABS`, `TOL_EVENT_REL` | constants.py | 1e-12 s, 1e-9 T | width of "same instant" (simultaneous events, consistency band of the instantaneous solver) | grouping of near-simultaneous events; not isolated event times | param |
| `bisect_rtol` | options.py | 1e-10; a steady-state solve (`steady_state`, `steady_state_autonomous`) uses max(eps, min(bisect_rtol, tol)) (info['bisect_rtol']) | event-time refinement: the bracket of a crossing moves no state by more than this fraction of its scale, the larger of its largest value and of what the stored energy would give it, the latter up to `ENERGY_SCALE_SHARE` (1e3, integrate.cpp) times the former | event times to this relative state change | param |
| `ROUNDING_STEPS` | integrate.cpp `note_rounding` | 1e3 base steps | a trigger function whose terms stay within the rounding of so many steps is zero (`info['rounding_event']`) | a report only | diag |
| `_STIFF_WARN` (`STIFFNESS_WARNING_THRESHOLD`) | constants.py, types.hpp | 1e-6 | when an error of the arithmetic, of a late switching or of a period is warned of | a report only | diag |
| `_RTOL_G` (`EVENT_RELATIVE_TOLERANCE`) | constants.py, types.hpp | 1e-10 | arming band of event functions (armed below -tol) | which near-zero contacts fire | tol |
| `_KTRIG` (`UNARMED_THRESHOLD_FACTOR`) | constants.py, types.hpp | 100 | an unarmed function fires only above 100 tol; a diode function beyond it at an interval start fires (start_fire) | whether a contact that starts within rounding fires | tol |
| `_RTOL_R` (`RESOLUTION_RELATIVE_TOLERANCE`) | constants.py, types.hpp | 1e-9 | rounding band of the instantaneous solver (level 0, lcp.hpp `InstantBands`, and the derivative levels of lcp.cpp) | configuration at an instant | tol |
| `_FLOOR` (`CIRCUIT_SCALE_FLOOR`) | constants.py, types.hpp | 1e-12 x circuit V / I / Q scale | absolute zero of event functions and of the resolution bands | sign decisions of values within the floor | tol |
| `OBSERVED_STEPS` | integrate.hpp `observed_step`, types.hpp | 64 | of an interval without guards, the base steps whose states enter the running state maximum (`StateScales`): the first 64 and the 2^j-th after them; in an interval with guards every step passed does | scales of the event tolerances, the jump allowance and the shooting solver | param |
| `INSTANT_BAND_CAP` | lcp.hpp | 1e-6 x circuit V / I scale | the time-tolerance part of the level-0 band of the instant | configuration in stiff relaxations | tol |
| `LCP_ARITH_FACTOR` | lcp.hpp, lcp.cpp | 4 (bound 4 N eps sum abs(c) abs(.)) | resolution 'exact' of a pair that cycles under the bands | configuration at a cycling instant | arith |
| `LCP_WINDOW_FACTOR` | lcp.hpp, lcp.cpp | 1e3 event-time tolerances | resolution 'window': a violation needing more to leave its band counts as resting | configuration at a cycling instant | tol |
| `PASSAGE`, `PASSAGE_ORDER` | precise_flow.hpp | 8 event-time tolerances, 4 | time given to the transients that are over within the time resolution (a mode counts when its time constant is below one tolerance), and the states they are extrapolated back from: a slow mode of rate s keeps 1 - (8 s tol_t)^4 of itself | configuration and state at an instant with such transients | tol |
| `PASSAGE_CONTENT` | types.hpp, integrate.cpp | 1e-9 of the amplitude that holds the stored energy | the most that such transients may hold of a state for the instant to stand behind them, where the state as it stands decides no configuration; what the bracket of a located event leaves open always passes | configuration and state at an instant with such transients | tol |
| `LCP_CONSTRAINT_RTOL` | lcp.cpp `constraints_violated` | 1e-10 relative | a configuration's constraints hold at z without a projection | admissible configurations; intermediate steps of simultaneous transitions | tol |
| `LCP_SEARCH_PAIRS` | lcp.hpp, lcp.cpp | 12 pairs (2^12 keys) | last-stage search of the cycling pairs | ConsistencyError beyond it | budget |
| `lcp_pivot_budget` | lcp.hpp | 8 m + 64 pivots per criss-cross pass | diagnostic limit of one pass (the method is finite) | only whether an instant errors | diag |
| `SEGMENT_POSITION_RTOL` (`cq.segment` band) | segments.hpp, lcp.cpp `solve_instant`, start key | 1e-12 x max(abs q, max abs q_bp) | a CQ keeps its segment within this charge band of its boundaries | segment at an instant within the band | tol |
| charge-departure bound | lcp.cpp `charge_departures`, segments.cpp `resolved_slope` | 4 N eps sum abs(c z) (value and each Lie derivative) | a CQ at a breakpoint leaves by the first resolved derivative | segment choice at a breakpoint | arith |
| jump allowance | integrate.cpp `jump_allowance` | 1e-8 relative + floor + bracket change | a transition without an impulsive jump | SingularConfigError vs projection | tol |
| `loop_jump_rtol` | options.py | 1e-6 | capacitor-loop violations projected instead of raised | error vs jump | tol |
| `SIMULTANEOUS_STEP_LIMIT` | types.hpp, instant.cpp | 10 | orders composed at a simultaneous transition | Jacobian marked undefined beyond it | budget |
| `sqrt(eps)` time-gradient grouping | instant.cpp `join_equal_times` | sqrt(eps) relative | crossings composed as one step | Jacobian composition | arith |
| `TANGENT_RTOL` (tangent guard) | events.hpp, events.cpp `crossing_time_gradient` | abs(c f) <= 1e-12 sum abs | a crossing that defines no time: the Jacobian is marked undefined, a delayed action or logic output fired by it and a section on it have no time gradient, a border of the period map takes no time from it | Jacobian validity | tol |
| field continuity | instant.cpp `field_continuous` | abs(f_new - f_old) <= 4 N eps (sum abs(M_old z) + sum abs(M_new z)) per state | a transition without gate writes where the vector field does not jump: saltation = identity, no tangent test (a diode turning off at rounding-level current) | Jacobian validity | arith |
| `TAYLOR_NORM_LIMIT` | types.hpp | 0.25 | Taylor base of the propagator tables | round-off level only | arith |
| `PIVOT_TIE_TOLERANCE` | types.hpp, mna.cpp | 1e-9 | tie in the MNA row choice | state matrices off the constraint set | tol |
| `RANK_RTOL` (rank decision of the reduction) | types.hpp, mna.cpp | 1e-13 dim x s_max | null space of the reduced system | constraint set | tol |
| line-search gates | periodic.cpp | 1 and 10 state scales | large-step acceptance | Newton path | tol |
| `n_settle` | options.py | 25 | periods of a settling phase | Newton start (option 'settled') | param |
| near-ideal knees `_NI_KG`, `_NI_THG` | constants.py, types.hpp | 1e2 eps, 1e-5 I_j | event tolerance of near-ideal diode currents | turn-off timing of near-ideal diodes | tol (tunable) |
| `HELD_DIRECTION_FLOOR` | conserved.cpp `held_projection` | 1e-6 (of a unit held row) | a held row whose remainder after the constraint normals / earlier rows is below it removes no direction from r | which part of F counts in r (only for (near-)dependent held rows) | arith |
| `HELD_ROUNDING_FACTOR` | conserved.cpp `check_conserved_residual` | 30 x eps \|lambda\|max T of the map | conserved_residual above max(tol, 30 x conserved_rounding) is a ConvergenceError | only whether a solve with held quantities errors (measured ratio <= 5.2) | diag |
| block-only constraint bound | mna.cpp `normalize_constraints` | max\|Cx[r, physical]\| <= `RANK_RTOL` max\|Cx[r]\| | a loop / cut-set constraint without a physical state is a SingularConfigError | only whether such a configuration errors | arith |
| shooting floor | periodic.cpp `shooting_scales` | 1e-3 x the circuit scale of the state's class (V for capacitor voltages and generator states, A for inductor currents, C for charges, the signal scale for block states and registers); inductors also 1e-6 V T / L | Newton / convergence scale of a state whose own running maximum is below it | convergence measure only | tol |
| TF frequency scaling w_ref | netlist.py `tf_realisation` | largest \|root\| of den (else of num, else 1) | the realisation of Circuit.TF (states xi_k = w_ref^(n-k) x_k of the canonical form) | rounding only | param (fixed choice) |
| `JUMP_RTOL` (knot is a jump) | waveforms.py `GenSpec._flags` (the flag goes to the core) | 1e-13 x largest knot / before value of the generator | a knot equal to the left limit of the previous piece to this size is a pure re-anchor | only whether the event path of a knot runs | tol |
| instant width | schedule.hpp `Schedule` (source cursor, due edges and pending actions) | the timing tolerance tol_t | a source event, gate / clock edge or pending delayed write due within tol_t of an instant (a gate edge, a pending action, a state event, the run end) is applied at that instant; a knot at a run start (from 1e-12 T before it to tol_t after it) is part of that start (left limit from `GenSpec.left`) | instants of scheduled changes closer than tol_t to other events | tol |
| clock / schedule simultaneity | netlist.py `interior_edges` / `edges_at`, integrate.cpp `GateTiming` | 1e-12 T | a clock edge within it of a schedule edge (or another clock edge) is the same instant | instants of nearly coincident clock and schedule edges | tol |
| `BOUNDARY_RTOL` | instant.hpp, `Run`; netlist.py `interior_edges` / `gates_at`, integrate.cpp `GateTiming` | 1e-12 T | a gate edge, source knot or delayed action this near the end of a run belongs to the start of the next one | which of two runs applies a change at their common time | tol |
| commensurability `COMMENSURATE_RTOL`, `COMMENSURATE_QMAX` | waveforms.py `rational_approx`, `orbit_plan` | 1e-12 relative, q <= 1e4 | a source or clock period ratio P / T counts as p / q (orbit nper = lcm(p)); none: QuasiPeriodicError | whether a steady state is solved or refused; the orbit length | tol / param |
| snap defaults | waveforms.py `orbit_plan` | rtol 1e-3, q_max 1e4 (snap=True) | how far a source period may move to the nearest commensurate one when the caller asks for snapping (never a clock) | the snapped frequency (info['snapped_sources']) | param |
| `SOURCE_JUMP_REPORT_RTOL` | instant.cpp | 1e-12 of the constraint's rounding scale | a constraint residual at an input jump (source step, register write) above it is reported in info['source_jumps'] (the projection always runs) | a report only | diag |
| generator equilibrium / periodicity checks | waveforms.py `GenSpec.__init__`, `_settled`, `_custom` | 1e-13 (S before = 0), 1e-13 (settled last piece), 1e-12 (e^{S P} w0 = w0) | whether a law is accepted / whether a one-shot law counts as constant from the orbit start | accept / refuse, settled classification | tol |
| Generator(S) block form | waveforms.py `Generator` | complex if \|Im lam\| > 1e-12 \|lam\|max; cond(Q) <= 1e10; residual of Q^-1 S Q <= 1e-10 | real block form of a user S; refusal of defective / ill-conditioned S | accept / refuse; rounding of the transformed law | tol |
| Tabulated control | waveforms.py `Tabulated` | 16 start segments, 4 Gauss-Legendre points per segment, rtol / atol (default 1e-6 / 0), max_segments 2e5, central-difference step eps^(1/3) x span | the tabulation of a user function: segment count and the stated error | the source law (to the stated error) | param / budget / arith |
| neutral-direction floor | periodic.cpp `newton_correction` | (T / h_base) x eps x max\|J_s\| (scaled monodromy); a drift beyond max(30 x eps \|lambda\|max T, (T / h_base) eps) | singular values of the scaled Newton system treated as multiplier 1 (no step along them); a residual along them beyond rounding sends the solve to plain periods and, at the end of the budget, into the ConvergenceError | only whether / how a solve without an orbit in its pattern ends | arith |
| AC floating groups / conserved quantities | ac.py `_floating`, `_conserved`, `_structural_rank` | structure: exactly opposite stamp pairs, a maximum matching of rows to columns | which node groups are pinned; how many quantities P0 conserves at s = 0 | pins; f = 0 limit / refusal | arith |
| AC zero tests | ac.py `_zero_sum`, excitation of conserved quantities, pin current | N eps x the absolute sum of the terms | a row sum over a group vanishes; an input excites a conserved quantity; a pin carries current | grouping, refusal of a pole at f = 0 / unbalanced injection | arith |
| AC refinement stop | ac.py `_Solver.solve` | every correction within one unit in the last place of its component; corrections that stop halving above eps max abs(y) | iterative refinement with exact residuals (Dekker products, Rump extraction) | rounding of the phasors; refusal of a pencil singular to working precision (eps cond >= 1/2) | arith |
| AC batch size `CHUNK_ENTRIES` | ac.py | 2^16 (frequencies x nonzero entries, sparse form; frequencies x N^2, dense form) | frequencies solved per batch | memory only | budget |
| AC dense / sparse form `DENSE_UNKNOWNS` | ac.py | 64 unknowns of the pencil | dense form (batched inverse of every frequency's matrix in one LAPACK call) up to it, sparse form (SuperLU per frequency, the configuration's column order kept) above: the measured cost per frequency of a 1000-point sweep (RLC ladders, one core) crosses between 63 and 73 unknowns (dense / sparse in us: 43 unknowns 307 / 434, 63: 630 / 663, 73: 1563 / 810, 83: 884 / 655, 123: 2124 / 1141; a second run 43: 488 / 760, 63: 1051 / 1118) | time only; both forms pass the same tests | budget |
| quantizer level limits | discrete.py `Quantizer` | 1e-12 (of a step) slack when the limits are turned into level indices; +-2^62 without a limit | the lowest / highest quantization level inside [lower, upper] | levels exactly on a limit | tol |

Not listed: constants of result.cpp (extrema mesh, Fourier, refine thresholds), record.cpp, kernels.cpp (chunk ramps),
homotopy.py and sweep.py.

## Caches and records

`sim.cache_stats()` reports configuration residency, budgets and cache activity. A recorded `Result` keeps the configurations of its pieces across `sim.clear_cache()`. The run records states, waveform samples and events; the exact integrals are computed when a query first needs them.  A piece builds its first moments alone for linear integrals (averages, integrals, the diode audit's charges) and its second-moment factor at its first quadratic query (rms, products); the first moments are the same values either way.

`PWLSIM_TRACK_GATE_EDITS=1` at simulator construction, or `sim.track_gate_edits = True`, enables in-place gate-edit tracking and exact restoration of omitted sweep inputs. Default off.

The ordered powers of a configuration's standard step are filled as far as a chunk of steps first needs them, each from its predecessor, and charged to the cache as they grow.

## Memory of an engine process

Budget of one engine process (circuits of N ≈ 20 states; scale the cache line with N²): import 30 MB + OpenBLAS work
buffer 128 MB at the first BLAS call + configuration exponentials ≤ `cache_mb` (384 MB) + algebraic structures ≤
`alg_mb` (256 MB, checked between calls) + one Result (≈ 2–3 N² × 8 B per event of the recorded period, e.g. 1–3 MB for
100 events, up to ~0.3 GB at the 20 000-event guard with N = 30; long event-free stretches cost at most 4 N² × 8 B per
20 000 steps since the step states are not kept) + the caller's temporaries.  Measured: 0.6 GB flat over 30 solves of
a 20-state converter; plan ≤ 1 GB per process.  Lower `PWLSIM_CACHE_MB` to save memory (results bit-identical, only
rebuild time grows; a cache smaller than one orbit's configurations thrashes).

1. Set the thread variables in the first lines of every entry script, before any import that loads numpy
   (`MKL_NUM_THREADS`, `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` = 1).  Without them `import numpy` can commit
   gigabytes of OpenBLAS buffers (threads × 128 MB) that nothing releases later; `pwlsim` warns when it finds OpenBLAS
   running more than one thread (`pwlsim.BLAS_INFO`) and limits it to one, but the buffers stay.
2. Keep numbers, not Results: a Result keeps its circuit, pieces, samples and a reference to the Simulator.  Extract
   the arrays needed (`res.wave(...)`) and drop the Result.
3. One Simulator per circuit, released when the circuit is finished (`sim.clear_cache()` frees its tables).
4. Event-dense circuits (an undamped commutation loop with PWL C_oss / C_j tables) stop with
   `pwlsim.EventDensityError` above `max_events_period` (20 000 events per period; `PWLSIM_MAX_EVENTS_PERIOD`).  The
   message names the elements with the most events.  Add the loop damping or reduce the table segments.

Diagnostics: `sim.cache_stats()` (configurations, MB, evictions, rebuilds, trims), `pwlsim.blas_check()`.

## Arguments without defaults

pwlsim: `Circuit.SW` ron, roff; `Circuit.D` vf, ron, roff (`tau=None` = the model without stored charge);
`Circuit.mosfet` coss, body, roff (body gives vf, ron, roff).

## What a run reports, and what it does not

A result that its accuracy statement does not cover is refused or named. Refusals: the exceptions of [start.md](start.md#errors); beside those a state that outgrows the
binary64 numbers ("overflow"), a start from the state of an orbit at which a source has by its law not begun, and a Poincare section on a comparator that slides.
Reports, each a warning and an entry of `Result.info` (of the raw run dict without a record):

| entry | warns above | says |
|---|---|---|
| `stiffness` | 1e-6 (`'fast'`: 1e-10) | relative error of the state per base step in the arithmetic used |
| `conserved_rounding` | no warning; tables from the exact stamps whose errors can add up beyond 1e-6 | order of the rounding that adds up over the run on a conserved or slow quantity |
| `late_event` | 1e-6 of the largest value of the state | error of a state that a switching keeps because its crossing lies in a transient shorter than the finest step of the search |
| `rounding_event` | any | the first trigger that fired on a function that is zero up to rounding in the whole run |
| `period_error` (autonomous orbits) | 1e-6 | relative error of the period of an orbit that moves the states by little more than `bisect_rtol` of their scales |
| `start_jumps`, `source_jumps` | start jumps | impulsive jumps at the start and at source steps |
| `complementarity` (periodic orbits; `Result.audit()` for a transient) | violation of the diode conditions | a missed diode event |

`period_map` warns where its matrix is not the derivative of the map (`jac_bad`); a mean square, product or energy of what two sliding comparators switch at once warns at the query;
a deck's `.ac` names the diodes that conduct at the bias of its sources.

Not reported:

- Changes closer together than the event tolerance (`tol_t`) are one instant. A function that starts within 100 x its event tolerance of its threshold
  (about 1e-8 of its terms) and stays there does not cross; a touch within the rounding of the propagation counts as a crossing or not by that rounding.
- A run started by numbers from an orbit (`x0=orbit.x0`) with a source that begins after a delay leaves the orbit: the state does not say where it comes from.
- `info` of a transient does not tell a missed diode event: `Result.audit()` does.
- Inside a sliding segment that is integrated numerically (`numeric=True`) the exits are read at 8 points per integration step: a guard that crosses and returns between
  two of them is not seen.
- A waiting trigger whose function dips below zero, comes back and falls below it again inside one step of the event search does not fire on that excursion; it is armed.
- `Result.peak` finds the stationary points of a cell of its mesh by the signs of the first and second derivative at its ends: two extrema in a cell where the second
  derivative changes its sign twice are not seen.
- Which of several stable orbits a periodic solve returns follows from its start and route (`README.md`); that others exist is not reported.

## Known limits (engine)

- Arithmetic of stiff configurations, `Simulator.precision` (no default: constructor argument `precision=`, also through
  `pwlx.netlist.simulator(deck, precision=...)`, else environment `PWLSIM_PRECISION`, else `InputError`; the core
  refuses a configuration's propagator while none is stated, its numbers are 1 `'required'`, 2 `'fast'`, 3 `'full'`,
  0 not stated):
  - `'required'`: per configuration, binary64 unless its computed criterion requires the precise arithmetic
    (`propagator.cpp` `choose_arithmetic`, for the base step and for the coarse grids below).  (1) eps |M|_1 h, the first-order effect of the
    generator's rounding per base step h, within the event tolerance `_RTOL_G`: binary64.  (2) Above it, the structural
    error of the binary64 tables: sqrt(L + 2) eps h |P| |M| |P| in energy coordinates (sqrt of the stored-energy
    weights, per unit of an energy-weighted initial state, per unit of its own effect for the other columns), P the
    spectral projector on the modes with eps |lambda| h within `_RTOL_G` (ordered real Schur form, Sylvester
    equation), L the doublings of the table; the L + 2 roundings (generator, Taylor base, one per doubling) each reach
    the surviving modes by about eps h |P| |M| |P| and add like a random walk.  There is no estimate, and the generator of (3) is taken, where
    this error reaches the state itself (the table is rounding then) or the rounding eps |M| of the eigenvalues reaches the limit that
    selects them (a resistance below about 1e-18 ohm between capacitors of 1 uF).  Within `_RTOL_G`: binary64 (a stiff
    mode that only decays to a fixed potential, e.g. a node capacitance through a small resistance to ground).
    (3) Above it: the generator from the exact resistor stamps (G0 and their two-sum low words G0_tail) in pair
    arithmetic (two binary64 words, error-free transformations, unit `PAIR_UNIT` = 2^-103: Gaussian elimination with
    power-of-two equilibration), its exponential levels 0 .. s + 2 in pair arithmetic rounded once per level (finer
    levels in binary64: there the generator's rounding contributes eps |M| h 2^-l <= eps / 16 per use), binary64
    stepping; moments of its recorded pieces from that generator in pair arithmetic (the means of the state and of its
    outer product over the piece from its pair start, `precise_flow.cpp` `pair_mean` / `pair_gramian`: Taylor terms on a
    step of norm 1/4, then equal halves joined); samples, values and peaks from the binary64 states
    and the output rows of that generator where the output does not cancel (|terms| <= 32 |value|), on the pair
    trajectory from the piece's start where it does.  At a state event of such a configuration the instantaneous
    solver reads the Lie derivatives of a stiff candidate (eps |M|_1 h above `_RTOL_G` with its own base step, decided
    from the candidate alone, also for a configuration that is only evaluated: `cache.cpp` `field_generator`) with that
    candidate's generator from the exact stamps on the pair
    state of the crossing (the interval replayed in pair arithmetic from its binary64 start): read from a binary64
    state, the rounding eps |z| along the fast modes, carried through the stiff generator, exceeds the field of the
    surviving modes.  (4) In a configuration with eps |M|_1 h above `_RTOL_G`: a diode current read from capacitive
    states, eps h sum |c_k| / C_k (charges |c_k|) above `_RTOL_G`, a conducting diode's current guard or the current an
    off diode of finite r_on starts to carry at its turn-on (its voltage guard over r_on; the turn-on can fall inside
    a fast transient of the configuration): a binary64 state carries a voltage to eps |v| and the current to eps |v|
    |c|, against C |v| / h; the configuration takes the precise flow (below).
  - `'fast'`: binary64 for every configuration (the cost and the results of plain binary64); the reported
    error is eps |M|_1 h, or the current criterion of (4) where larger, and the warning names `precision='required'`
    when it exceeds `_RTOL_G` (event times and the switching sequence may then be wrong).
  - `'full'`: the precise flow wherever eps |M|_1 h exceeds `_RTOL_G`, tables from the exact stamps everywhere else
    (a reference for the decisions of `'required'`: the same switching sequences on the frozen fixtures,
    tests/core/test_precision_setting.py).
  - One generator per interval: on tables from the exact stamps every table level, the output, guard and rate rows
    (`Dyn::stepped`) and the steps of the extrema mesh are those of that generator, rounded once.  The entries of the binary64
    solve carry its condition; behind a mode of 1e10 .. 1e15 / s a rate formed from the rows of one and the states of the
    other has the wrong sign (tests/core/test_record_pieces.py slow_maximum, tests/core/test_trigger_crossings.py).  The
    instants compare configurations with each other and read all of them from the binary64 solve; a trigger that has fired
    is armed again by the rows of the interval.
- Interval grid: the base step h resolves every oscillatory mode that survives a step (`n_osc` steps per half period).
  Between two points a guard is searched for an extremum beyond its threshold where its rate changes its sign, and where its second derivative does
  (a maximum and a minimum inside one step); of several guards the earliest extremum is taken (`events.cpp` `interior_turn`).
  A run that does not record (Newton evaluations, probes, period maps) leaves that grid once those modes have decayed
  (`tiers.cpp` `choose_stride`).  The modes are taken in clusters
  (`tiers.cpp` `decay_clusters`, `build_step_tiers`, once per configuration):
  on the complex Schur form Q T Q^H of the balanced state matrix A_b = D^-1 A D (its real Schur form, dgees, with the
  2 x 2 block of every complex pair made upper triangular by the unitary rotation whose first row is the block's
  eigenvector of the eigenvalue with Im > 0), a cluster is a set of
  eigenvalues (Im > 0) whose invariant subspace ztrsen separates from the rest of the spectrum, its estimate sep of
  sep(T11, T22) above `MODE_ROUNDING_UNIT` n eps ||T||_F (64 n eps); while it is not separated, the nearest eigenvalue
  joins it, and while the subspace's angle error eps ||T||_F / sep (LAPACK Users' Guide 4.8) exceeds 64 n eps, the
  nearest eigenvalue joins it if the joined subspace is better separated (a larger sep): equal modes of decoupled
  copies (interleaved phases) and close modes of weakly coupled ones form one cluster.  With R from
  T11 R - R T22 = T12 (ztrsyl) the computed left map is W = [I R] Q^H; one refinement step takes its residuals
  res_l = W A_b - T11 W and A_b Q1 - Q1 T11 in compensated dot products (Dot2, `pair_matmul`, `pair_dot`), the
  correction Y on the complement from T11 Y - Y T22 = (res_l Q1) R - res_l Q2 and the cluster's matrix
  Tr = T11 + res_l Q1: W_r = W - Y Q2^H, and the cluster's part of the state's deviation from its constant-input
  equilibrium is w = W_r D^-1 x + Tr^-1 (W - Y Q2^H) D^-1 B u, the input product compensated on the pair
  (W, -Y Q2^H) (the rounding of the stored W_r would be amplified by cancellation in W B).  With T11 = diag + N,
  nu = ||N||_F, sigma = -max Re lambda over
  the cluster, its part in guard i is at most 2 |Q1^T D c_i|_2 |w|_2 e^{-sigma t} sum_{k<m} (nu t)^k / k!
  (|e^{T11 t}| <= e^{-sigma t} e^{|N| t} componentwise, N nilpotent; one term for a simple mode, the polynomial factor
  for a cluster that is not diagonalizable).  Both factors carry their errors, with theta = 64 n eps +
  eps ||T||_F / sep: the guard rows |Q1^T D c_i|_2 + theta |D c_i|_2 (the right subspace's angle); |w|_2 +
  64 n eps |l|^T |z| (the products) + dW |D^-1 x|_2 + ||Tr^-1||_F ||D^-1 B||_F dW |u|_2 + e^T |u|,
  dW = theta |Y|_F + 2 |Y|_F^2 |A_b Q1 - Q1 T11|_F / sep + |Y|_F |res_l Q1|_F / sep (the correction's own error, the
  quadratic term of the invariant-subspace equation, whose coupling block is the right residual, and the term the
  correction leaves because it is solved with T11, not Tr: W_r A_b - Tr W_r = (res_l Q1) Y Q2^H - Y E21 Q1^H), and per
  input column c, e_c = | |Tr^-1| (u^2 (|W| + |Y Q2^H|) |D^-1 B_c| + u |(W B)_c| + (u |Tr| + dT) |l_c|) |_2 with
  u = 64 n eps (the compensated product's error and the error of Tr), dT = theta |res_l|_F +
  2 |Y|_F |A_b Q1 - Q1 T11|_F.
  A cluster that is not separated from the remaining eigenvalues, or does not decay, ends
  the tiers.  An interval no longer than the tiers' cost in its base steps, MODE_TIER_COST n^3 / (2 (n + 3 n_ev) N)
  (the Schur form with vectors, its reordering and the coarse step's criterion against a base step,
  `tiers.cpp` `tier_cost_steps`), keeps the base grid and builds no
  tiers.  From the interval start z, once the K tiers' parts are each below `MODE_CONTENT_MARGIN` / K (1e-3 / K) times
  every guard's event tolerance at z (`events.hpp` `GuardReading`, the tolerance of the interval's event search,
  near-ideal knees included) for all later times (`tiers.cpp` `decay_time`: the bound decreases from (m - 1) / sigma on),
  the interval steps on 2^j base steps, j the largest with 2^j h at or below the next cluster's step and `h_base` where
  the configuration's arithmetic criterion above still gives binary64 tables (searched from the step where the base
  table error scaled by the step ratio reaches `_RTOL_G`; the structural error of a step whose slow selection a
  configuration met before reuses that selection's |P| |M| |P|, `structural_error`, `SlowBounds`).  The decay
  time is rounded up to a whole number of coarse steps, so the coarse grid and its dyadic levels are points of the base
  grid; of the possible grids the one with the fewest steps (a later start costs L steps) is taken; the arming at the
  end of the base part carries into the coarse part (`instant.hpp` `Carry`).  The coarse grid's own levels are j
  doublings of level 0 (`Dyn::doubled`, kept with the base propagator), its finer levels are the base propagator's
  (`Dyn::stride`).  Recorded runs (results, transients) step on the same grids: an
  interval whose base part continues on the coarse grid is one piece (`record.cpp` `Recorder::on_piece`, continued),
  whose moments and state queries are those of the base propagator from the piece's start; its uniform
  samples are read from the grid states of the part they fall into and that grid's levels.  Only configurations
  stepped in binary64 take it.
- `info['stiffness']` is the relative error per base step of the propagated state in the arithmetic used (per step
  of the coarse grid where an interval takes one), the largest over the configurations propagated, at least eps (the
  rounding of a binary64 state): eps + eps |M|_1 h or
  the structural error for binary64 tables, eps + `PAIR_UNIT` |M|_1 h for tables from the exact stamps, eps +
  `PAIR_UNIT` (|M|_1 h + 1) for the precise flow (its tables, and the pair rounding of the stepped state); a warning
  above `_STIFF_WARN` (`'fast'`: above `_RTOL_G`).  `stiffness_span` (`info['conserved_rounding']`, the rounding scale
  of held conserved quantities) is the largest rounding rate of the configurations propagated times the span of the
  run: eps |lambda|max for binary64 tables (the doubling chain's rounding of a conserved quantity), the error per base
  step over h otherwise.
- The precise flow carries the state as a pair (hi, lo) of binary64 words between intervals (`pair.hpp`: products
  exact by Dekker's algorithm on Veltkamp's split, no fused multiply-add, so that every build gives the same values;
  the accurate pair sum; a row times a vector as the running sum of the exact products with the two-sum error of every
  step; tests/core/test_pair_arithmetic.py compares them with exact and 80-digit arithmetic).  Their binary64 inputs
  from the reduction (the reduced equations, the constraint normals and projector of a constrained configuration) and
  the base step (from the eigenvalues) are rounded and can differ between platforms and BLAS builds.  PAIR_UNIT bounds
  the relative error of each elementary pair operation (the sum 3 u^2, products 7 u^2 and 1.5 u^2, quotients 3.5 u^2
  and 4.5 u^2, u = 2^-53).  Steps on the pair step tables of levels 0 .. s + 2, each Pi (I + E) Pi - I (projected when first
  used; the stepped state on the constraint manifold), and inside a tile of the Taylor level (|M|_1 h 2^-(s+2) <= TAYLOR_NORM_LIMIT / 4) the Taylor
  series of the generator (16 terms; the rest is below `PAIR_UNIT`).  The first block of an interval is read at the
  ends of tiles doubling away from the opening, from the opening state; a tile whose end has crossed, or whose
  interior maximum a Taylor bound cannot exclude, is searched in both halves down to the Taylor level, and there the
  crossing is located at the first point of the grid of level s + 53 at which a guard has crossed: the guard
  polynomials of the tile's series, their binary64 values with a curvature bound to exclude cells, pair values at the
  grid points (with the event tolerances of the tile's left end).  The configuration at a state event or at a
  scheduled instant (gate edge, source step or corner) after a precise interval is decided on the pair state, which takes
  the generator states after a source event of that instant (at a scheduled instant a blocking pair keeps
  the banded verdicts of the binary64 state): Lie levels in pair arithmetic, the band 4 N `PAIR_UNIT` (k + 1) |row|
  |M|^k e(z) at level k, where e(z) is the pair state's spread (every energy-weighted state a few units of `PAIR_UNIT`
  of the largest energy-coordinate component sqrt(w_k) |z_k| over its own sqrt(w_i): the step tables mix the
  components); at level 0 of a located crossing also min(|slope| tol_t, 1e-6 of the circuit's current / voltage
  scale), the time resolution of the binary64 verdicts (crossings closer than the timing tolerance are one event in
  every precision setting; none at a scheduled instant, whose time is exact, and for a pair whose decision cycles under
  it: a separate instant), and for the pairs whose guards located
  the crossing `LCP_ARITH_FACTOR` N eps of its scale (the binary64 evaluation bound of the guard rows the location
  used).  A guard read from a pair state carries N `PAIR_UNIT` max(1, |M|_1 h, L) |row| e(z) (current-guard arming,
  interior maxima, contacts).  These bands are not derived from the error the engine reports for the pair state,
  `PAIR_UNIT` (|M|_1 h + 1) per base step: that error bound read componentwise, (|row| e(z)) times it, is far wider
  than the error of a current read through the rows of a small resistance, and as a band it decided a near-ideal
  diode at a gate edge 1.9e-12 V away from the 50-digit reference (`STATUS.md`, verdict bands).
  Each recorded interval carries its local propagation time, so its charge and energy can be integrated even when its endpoints round to the same absolute time; the diode audit reads the
  physical current and blocking voltage of a precise piece on its pair trajectory.  Cost per interval: one product for
  the opening's tile ends (s + 3 of them), one per base step, one per level of a crossing's descent to the Taylor
  level, and one Taylor series (16 products) per resolved tile.
- A configuration with constraints keeps the map onto them as pairs (`Alg::onto`): the rows from the
  null vectors of the exact stamps, in which a winding that its diodes block stands alone.  The step tables, the projection
  at an instant and the precise flow read it, so that the current of such a winding is zero and not the rounding of the
  other currents of its cut-set (across 1e10 ohm 5e-18 A are 5e-8 V).
- Transients that are over within the event-time tolerance belong to the instant (`precise_flow.hpp` `Passage`,
  `RunContext::passage`, `lcp.cpp` `follow`; precision settings `'required'` and `'full'`).  A bridge on a winding that
  only 1e10 ohm tie to ground keeps, at a located turn-off or as leakage current of the configuration before, a current whose
  product with that resistance is a voltage of the circuit's size, for L / R = 1e-18 s.  The configuration is sought at the
  state as it stands, passing only what the bracket of the located event leaves open.  Where the pivoting cycles there, or
  the configuration found is consistent only by the time band and not by the values of its pairs, it is sought again with
  every such transient passed that holds at most `PASSAGE_CONTENT`; where nothing is consistent there either, the state as
  it stands decides under the finer resolutions of the solver.  Behind its transients a configuration is judged by the rows of its slow
  motion, the state goes the way of the pivots, and the interval after the instant starts from the state reached.  Charges,
  fluxes and inputs that a configuration conserves are the same before and after; the sensitivity passes with the state.  A
  transient that holds more runs its course, its crossings located by the event functions.
- A rejected binary64 factorization can represent a finite resistance between nearly constrained nodes.
  `precise_flow.cpp` `certified_solve` inverts the physical matrix (the stamp sums and
  their low words, scaled by powers of two) in pair arithmetic and certifies full rank when every row sum of a bound of
  I - A X (the pair residual, the componentwise bound of the pair product, the uncertainty of the stored conductance
  coefficients) is below 1/2 (the bound's own binary64 rounding keeps the true sums below one); the solution is refined
  with exactly computed residuals (correctly rounded exact sums of the split products) until every correction is within
  `PAIR_UNIT` of its column's largest entry (at most 8 refinements; tests/core/test_pair_arithmetic.py: a resistance
  of 1e-12 .. 1e-40 ohm between two capacitor nodes).  An exact loop of voltage
  equations or a matrix without a certified inverse goes through the configured singular-network handling.

- For a conducting diode in an interval of the precise flow, `near_ideal=True` arms its current zero
  crossing when the forward current exceeds arithmetic uncertainty. Setting `sim.near_ideal=False`
  selects the ordinary event arming tolerance. `Result.audit()` reports reverse charge as a fraction
  of forward charge; the rectifier checks in `tests/regression/test_near_ideal.py` exercise both settings.
- Segment elements (`PWLMap`, `Limiter`, `PWLR`): a segment narrower than 1e-9 of the breakpoint span
  (`SEGMENT_MIN_RELATIVE_WIDTH`) is refused -- the instantaneous solver resolves the input to `_RTOL_R` (1e-9) of its
  magnitude and the segment gain rise / width enters the rows of the element's network, whose reduction decides rank
  at 1e-13 x dim x the largest entry.  An element whose ramp sum would amplify the rounding of its input by more than
  `RAMP_FORM_CONDITION` (1e3; `segments.ramp_condition`: a narrow steep segment next to gentle ones) is built in its
  segment form, every term bounded by its segment's rise: its values are exact to the rounding of the rise.
  Breakpoints crossed within the event-time tolerance tol_t = min(`TOL_EVENT_ABS`, `TOL_EVENT_REL` T) (a segment of
  width w is crossed that fast when w < |du/dt| tol_t) are crossed at one instant located to the event-time
  resolution: a sample within that resolution of a located crossing may fall on either side of it (an error up to the
  segment's rise), every other sample is exact (`tests/core/test_segments.py` narrow_segment: w 1e-6 .. 1e-9, input
  amplitudes 1 .. 1e6).  A run start at a time instant is exact (a start at a section crossing, located by the event
  search, keeps the band of the instant): its state carries no location error, so its configuration is decided
  with the arithmetic bound of the guard values (lcp resolution 'exact'), and a crossing ahead of the start, however
  close, is a later instant -- the sample at the start reads the segment its input is on.
- Junction / output capacitances are PWL q(v) tables of the reverse voltage; `add_diode` connects them cathode →
  anode (a table connected anode → cathode extends its first segment into reverse bias).
- Event-dense circuits (PWL C_oss ringing with a loop inductance) cost ~0.5 ms per event; above `max_events_period`
  (20 000 per period) the engine stops with `EventDensityError`.
- The engine's switches are ideal at the (delayed) gate edge; switching transitions are post-processed.
- Events that coincide in exact arithmetic (the diagonal diodes of a symmetric bridge rectifier turning on together)
  are one instant when rounding places them within the same-instant width (`TOL_EVENT_REL` T), else two events a few
  widths apart: the first diode turns on carrying no current until the second joins it on the next sub-step of the
  event search.  Which of the two happens depends on the rounding of the platform (an LCC bridge orbit: 8 events per
  period on x86-64, 10 on ARM64).  The orbit, its outputs and its stability agree to the event tolerance either way;
  event counts and `info['events_per_period']` are compared on one platform only (`tools.bench gate`).
- The constraint rows of loops and cut-sets come from an elimination of the network's equations in pair arithmetic on the
  exact stamps (`precise_flow.cpp` `null_spaces`): they are exact to the rounding of their own coefficients, whatever the ratio of the
  conductances, so a loop or cut-set two configurations both hold is the same row in both.  The jump allowance of the
  strict projection (`integrate.cpp` `jump_allowance`) is `1e-8` of the constrained states' scale, the change across the event
  bracket and the circuit floor; a violation beyond them is refused as a state jump.
- Further open engine items: `STATUS.md`.
