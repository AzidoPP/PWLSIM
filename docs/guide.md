# Using pwlsim: a guide for callers

This guide shows how to build circuits, run simulations, read results and use the layers above the engine
(`pwlx`). Every example block that is marked with a file name is a file under `examples/`; the file runs on both
backends and is run by `python -B -m tests.integration.test_examples`. The `text` block under an example shows what
the file prints. The exact signature, argument ranges, return values and exceptions of every public name are in
[`api.md`](api.md); numerical constants, precision profiles and limits are in [`reference.md`](reference.md).

## 1. What the engine is

`pwlsim` simulates switched circuits whose elements are piecewise linear: resistors, capacitors, inductors
(coupled or not), ideal transformers, sources with exponential-polynomial laws, switches driven by gate bits, diodes
with a forward voltage and on / off resistances, controlled sources, linear blocks and sampled digital blocks. A
circuit in one configuration (every switch and diode in one state) is a linear system. The engine

- advances the state inside a configuration with the exact matrix exponential,
- finds the instant of every state event (a diode turning on or off, a comparator trigger, a piecewise-linear
  segment change) on that exact solution and switches configuration there,
- integrates, averages, takes rms values, Fourier coefficients and peaks exactly per piece,
- finds the periodic steady state of a switched circuit by Newton's method on the period map, with the exact
  monodromy matrix (including the saltation matrices at events),
- runs the same rules on two backends: Python (`src/pwlsim/*.py`) and a C++ core (`cpp/`, loaded from
  `src/pwlsim/_native/`). They give the same switching sequences and values equal to round-off.

It is not a general nonlinear simulator. An element is piecewise linear or it is not in the engine; there is no
Newton iteration on device equations and no time-step error control inside a configuration. Switching is ideal at the
gate edge. Results are accepted against closed forms first; where none exists the project judges them inside the
spread of ngspice, SIMPLIS and PLECS, each with its own error bar (`tests/xval/README.md`). The engine is not fitted to
one of them.

### The packages

| Package | Content | Documented in |
|---|---|---|
| `pwlsim` | `Circuit`, `Simulator`, `Result`, waveform laws, gate-schedule helpers, AC analysis, continuation, sweeps, errors | sections 5 to 12 |
| `pwlx.netlist` | SPICE-style deck language: parse, elaborate, simulate, measure, write decks for ngspice / SIMPLIS | section 13 |
| `pwlx.analysis` | one-call analyses of a `Circuit` or `Simulator` (operating point, AC, periodic, transient, converter reports, test plans) | section 14 |
| `pwlx.smallsignal` | Floquet stability, linear periodically time-varying (LPTV) models, loop gain, impedances, margins | section 15 |
| `pwlx.control`, `pwlx.devices` | control laws and registered device models that add elements to a `Circuit` | section 16 |
| `pwlx.sweep`, `pwlx.stats` | range studies; sensitivities, tolerances, sampling | section 17 |
| `pwlx.analytic` | independent closed-form references used by the test suites | `api.md` |
| `pwlx.toolpaths`, `pwlx.simplis_bridge` | locations of external tools; the SIMPLIS writer layer | `api.md` |

Other documents: `README.md` (build, tests, environment switches), `STATUS.md` (open engine items),
`docs/reference.md` (algorithms, constants, limits), the per-layer documents in `src/pwlx/<layer>/` (`README.md`,
`GRAMMAR.md`, `THEORY.md`) and `tests/` (every behaviour described here has tests).

## 2. Getting started

### Import from a source checkout

The package lives in `src/`. Put it on the import path and build the C++ core once (`build.ps1` on Windows,
`build.sh` on Linux; it writes `src/pwlsim/_native/pwlsim_core.dll` or `libpwlsim_core.so`). Without the core the
Python backend runs.

~~~powershell
$env:PYTHONPATH = "<tree>\src"                  # <tree> = the source tree root
$env:OPENBLAS_NUM_THREADS = "1"; $env:OMP_NUM_THREADS = "1"; $env:MKL_NUM_THREADS = "1"
python -B -c "import pwlsim, pwlx; print(pwlsim.__version__, pwlsim.get_backend(), pwlsim.cpp_available())"
~~~

Output of that line on a machine with the core built: `0.8.0 auto True`.

Set the three thread variables to `1` before the first `import numpy`. `pwlsim` sets them itself when numpy has not
been imported; if numpy was imported first, OpenBLAS may already have committed gigabytes of buffers
(`pwlsim.blas_check()` reports it). Requirements: Python 3.12 or later, numpy, scipy.

### Choose a backend

| Way | Effect |
|---|---|
| `Simulator(..., backend='cpp' \| 'python' \| 'auto')` | for this simulator |
| `pwlsim.set_backend(name)` | for every simulator without its own choice |
| environment `PWLSIM_BACKEND` (`auto`, `cpp`, `python`); `PWLX_NATIVE=1` is an alias of `cpp` | process default |

`auto` is the default and uses the C++ core when `pwlsim/_native` loads, else Python. `pwlsim.get_backend()` returns the
preference in force and `pwlsim.cpp_available()` whether the core loads. `sim.backend_stats()` returns
`{'cpp': n, 'python': n, 'fallback': {reason: n}}`: a `fallback` entry says that the C++ backend was selected but a
condition (for example an opt-in event-search mode or a replaced private hook) made a call run in Python. An
unknown backend name raises `ValueError`. The classes of the returned results differ between backends (the type name
of a `Result` is not part of the interface); their methods and values are the same.

### The smallest complete use (`examples/guide_quickstart.py`)

```python
import pwlsim as P

c = P.Circuit("buck")                                     # a circuit; nodes are strings, '0' is ground
c.V("Vin", "in", "0", 12.0)
c.SW("Sh", "in", "sw", 0.0, P.INF, gate="hi")             # ideal switch: ron = 0, roff = inf
c.SW("Sl", "sw", "0", 0.0, P.INF, gate="lo")
c.L("L1", "sw", "out", 100e-6)
c.C("C1", "out", "0", 10e-6)
c.R("RL", "out", "0", 4.0)
T = 20e-6                                                 # switching period [s] and the gate schedule
sim = P.Simulator(c, T, {"hi": [(0.0, 0.4 * T)], "lo": [(0.4 * T, T)]})
res = sim.steady_state()                                  # periodic steady state (Newton on the period map)
vout = res.avg("v(out)")                                  # exact average over the period [V]
```

```text
PASS quickstart: mean output 4.800000000 V (D Vin = 4.8 V), inductor peak 1.490368 A
```

The same steps are always: build a `Circuit`; make a `Simulator` from it, a period `T` and a gate schedule; call
`transient` or `steady_state`; read the `Result`.

## 3. Conventions

- **Units are SI throughout**: volt, ampere, ohm, farad, henry, second, hertz, coulomb, weber. A frequency argument is
  in hertz unless a name says `omega`. Phases of sources are in degrees where the law says so (`Sine(phase=...)`).
- **Names.** Every element has a unique non-empty string name. Node names are strings; `'0'` (and the integer `0`) is
  ground; `'gnd'` in any case is read as ground in expressions (`v(gnd)`). A *bit* is a gate, clock, comparator output
  or logic output; bit names share the element-name space for expressions.
- **Signs.** `V(name, n+, n-)` forces `v(n+) - v(n-)`. A current source delivers its value from `n+` through the source
  to `n-`. The current of a two-terminal element `X` is `X.i` from its first node through the element to its second
  node; `X.v` is `v(n1) - v(n2)`. This holds for sources too: a source that delivers power has a negative `.i`.
- **Outputs.** An *output* is a number the engine can read from the state: `X.v`, `X.i` for every two-terminal
  element, `X.q` (charge of a `CQ` or a diode with stored charge), `X.w<k>.v` and `X.w<k>.i` for winding `k` of a
  transformer `X`, `v(node)`, block outputs `blk.y<k>` and states `blk.x<k>`, the output `car` of a carrier, and the
  generator states `V1.w<k>` of a time-varying source.
- **Expressions.** Everywhere a call asks for an output ("`expr`"), it accepts a linear combination of outputs:
  a name (`'L1.i'`), a sum with coefficients (`'2*v(a) - 0.5*R1.i + 3'`; the coefficient may stand before or after
  the name, a division by a number is allowed), a number, a dict `{output: coefficient}` (the key `'1'` is the
  constant) or a list of `(output, coefficient)` pairs. Products of outputs are not linear and are refused.
  Output names are case sensitive (`v(a)`, not `V(a)`). An unknown name raises `InputError` that lists examples.
- **Exactness.** `avg`, `rms`, `integral`, `power`, `fourier`, `peak` are evaluated exactly per piece, not from
  samples. Samples (`wave`, `samples`) are for plotting and post-processing.
- **Time.** A `Simulator` has a period `T`. Gate schedules, clocks and periodic sources repeat with it. `transient`
  runs from `t0` to `t_end` on that clock; `steady_state` solves the orbit of one period (or of an integer number of
  periods, see section 8).
- **Failures.** A bad input raises `InputError` (a `ValueError`) before anything is solved, the same on both
  backends. A failed solve raises a `PWLError` subclass (section 12). `Warning`s are issued through `warnings`.

## 4. Choosing a model

Read this before building a circuit. The points below are what a newcomer meets first.

1. **Ideal elements are allowed and preferred when the circuit is ideal.** `ron=0`, `roff=inf`, `vf=0`, `ron=0` are
   valid. The engine reduces ideal loops and cut-sets exactly and holds conserved quantities (a capacitor isolated
   by an open switch keeps its charge). A circuit with an ideal contradiction (two voltage sources in parallel with
   different values, a current-source cut-set) raises `SingularConfigError`, not a wrong number.
2. **Near-ideal elements cost arithmetic, not accuracy.** `ron = 1e-9` ohm or `roff = 1e12` ohm is stiff. The default
   `precision='required'` switches to the precise arithmetic exactly where the stiffness needs it (section 11);
   `'fast'` can be wrong and says so. Do not replace an ideal element by a "small" parasitic to help the solver; it
   makes the problem harder.
3. **Parasitics are never defaulted.** `SW`, `D` and `mosfet` take `ron`, `roff` (and `vf`) as required arguments.
   Junction and output capacitances are separate `C` / `CQ` elements (or come with `mosfet(coss=...)`).
4. **A diode with a finite `roff` follows the engine's own law**: off, `i = v / roff`; on, `v = vf + ron i`; turn-on at
   `v = vf`; turn-off at `i = 0`. The current therefore steps by `vf / roff` at the turn-on. Other simulators are given
   the continuous law `i = max((v - vf) / ron, v / roff)`, whose two lines meet at `v* = vf roff / (roff - ron)`;
   between `vf` and `v*` the two laws differ by up to `vf / roff`. The open item is the row
   "Native diode law with a finite off-resistance" of `STATUS.md`. Example: a diode with `vf = 0.7 V`, `ron = 0.1`,
   `roff = 1 kOhm` behind 10 ohm and a source of 0.705 V carries 0.698 mA, and at 0.71 V it carries 0.990 mA
   (the off law gives 0.703 mA there). With `roff = inf` the diode current is exactly zero while off and the
   question does not arise. Compare to other tools with `roff` large against `vf / i_on`.
5. **Switches need a driver.** A switch reads a gate bit. The bit must be scheduled (`gates={...}`), driven by a
   trigger (`Simulator.add_trigger`), or written by the discrete layer (comparator, logic, clock). A gate that nothing
   drives keeps its switch permanently off and a `UserWarning` says so once per schedule. A bit that the discrete layer
   reads and nothing writes raises `InputError`.
6. **Gate edges are ideal.** A switch changes state at the gate edge; the engine does not model gate drive or
   commutation transients. Model them with `C_oss` tables, `pwlx.devices.add_mosfet` or an explicit gate network.
7. **Event density.** A run stops with `EventDensityError` above `Simulator.max_events_period` state events per
   period (default 20000). The usual cause is an undamped LC loop ringing across the breakpoints of a PWL
   capacitance table. Add damping or use fewer breakpoints. The cost is about 0.5 ms per event.
8. **Periodic steady state needs a period.** Sources with their own periods must have a rational ratio to `T`
   (`p / q` within `1e-12`, `q <= 10000`) or `QuasiPeriodicError` is raised; `snap=True` moves the source frequency to
   the nearest commensurate one and reports it. A transient does not need commensurate periods.
9. **Several periodic orbits can exist.** `steady_state` returns the orbit that the circuit's own time evolution from
   the start reaches (route `'evolve'`); unstable period-1 orbits are not returned (`orbit='any'` returns them).
   See section 8.
10. **Know the open items.** `STATUS.md` has one row per known defect or limit (sliding, light-load multiplier chains
    from a cold start, comparator re-reads, segment-element cost, precision bands). The ones that change what a caller
    should do are named where the affected feature is described below.
11. **Verify with a closed form or a second simulator.** `pwlx.netlist` writes decks for ngspice and SIMPLIS
    (section 13); `pwlx.analytic` holds closed-form references; section 18 lists the counters that show the work done.


## 5. Building a circuit

`pwlsim.Circuit(title='')` is a container. Every element method adds one element and returns its name. Element
names are unique; a duplicate raises `InputError`. `c['R1']` returns the element, `'R1' in c` tests a name,
`c.elements` lists the network elements, `c.blocks`, `c.carriers` and `c.discrete` list the elements without terminals,
`c.summary()` prints one line per element.

`c.set(name, value=None, **params)` edits an element between runs. A `V` or `I` source or a controlled source takes
a changed value (or law) without any rebuild; a change of any other element value (`R`, `C`, `L`, `K`, `SW` or `D`
parameters, `control=`) is a structural change and the `Simulator` recompiles and rebuilds its configurations at the
next call (`examples/guide_performance.py` shows both). Switches and diodes have no positional value: pass keywords
(`c.set('Sh', ron=0.02)`; `D`: `vf`, `ron`, `roff`, `tau`, `gate`). Blocks, clocks, comparators and logic nodes are not
edited: build the circuit again.

All numeric arguments are finite real numbers (not `bool`, not NaN) unless a range below says infinity is allowed;
violations raise `InputError` naming the element, the parameter and the value.

### 5.1 Passive and network elements (`examples/guide_elements.py`)

| Call | Meaning | Argument ranges |
|---|---|---|
| `R(name, n1, n2, R)` | resistor [ohm] | `R >= 0`, `inf` allowed (open) |
| `C(name, n1, n2, C, v0=0)` | capacitor [F]; `v0 = v(n1) - v(n2)` at `t = 0` [V] | `C > 0` |
| `L(name, n1, n2, L, i0=0)` | inductor [H]; `i0` flows `n1 -> n2` at `t = 0` [A] | `L > 0`, finite |
| `K(name, lnames, Lmatrix)` | coupled-inductor group: the full inductance matrix [H] of the inductors named in `lnames` replaces their `L` values; the `L` elements keep their nodes and `i0` | square, `len(lnames)` rows, symmetric, positive definite (checked when the network is compiled and by `set`) |
| `XF(name, windings)` | ideal multi-winding transformer, `windings = [(n1, n2, N), ...]`; `v_k / N_k` are equal and `sum N_k i_k = 0`, `i_k` entering `n1_k`; outputs `name.w<k>.v`, `name.w<k>.i` | at least two windings, turns `N` finite and non-zero (sign sets polarity) |
| `CQ(name, n1, n2, qv, v0=0)` | nonlinear capacitor with a piecewise-linear charge `q(v)`: `qv = [(v_k, q_k), ...]`; beyond the end points the end slopes continue; outputs `name.q`, `name.v`, `name.i` | at least two points, strictly increasing in `v` and `q`, passing through the origin |
| `LQ(name, p, n, i_pts, flux_pts, i0=0)` | saturating inductor defined by its flux `lambda(i)` through the points; `v = d lambda / dt`; current `name.i`, flux state `name.flux.q` | strictly increasing in both, through the origin |
| `PWLR(name, p, n, v_pts, i_pts)` | piecewise-linear resistor, current `i(v)` from `p` to `n`; current output `name.i` | `i` strictly increasing with `v` |
| `SW(name, n1, n2, ron, roff, gate=None)` | switch: `ron` when the gate bit is high, `roff` when low; `gate` defaults to `name` | `ron >= 0`, `roff >= 0`, `inf` allowed; `ron = 0`, `roff = inf` is the ideal switch |
| `D(name, a, k, vf, ron, roff, tau=None, q0=0)` | diode, anode `a`, cathode `k`: off `roff`; on `v = vf + ron i`; `tau` adds charge-controlled reverse recovery (`dq/dt = i - q/tau` while on, turn-off when `q` reaches 0); output `name.q` when `tau` is given | `ron >= 0`, finite; `roff > ron` (`inf` allowed); `vf` finite; `tau` `None` or `> 0` |
| `mosfet(name, d, s, gate, ron, coss, body, roff)` | switch `name`, body diode `name.bd` (anode `s`), output capacitance `name.coss`; returns `{'sw':..., 'bd':..., 'coss':...}` | `coss`: a float (linear `C`), a list of `(v, q)` (a `CQ`), `dict(v=[...], c=[...])` (a `CQ` from a `C(V)` curve) or `None`; `body`: `dict(vf=, ron=, roff=[, tau=])` or `None`; `coss`, `body`, `roff` have no defaults |

`pwlsim.qv_from_cv(v, c)` builds the `(v, q)` points of a `CQ` from a capacitance curve `C(v)` given at `v >= 0`
(charge by trapezoidal integration; `q(0) = 0`).

Excerpt of `examples/guide_elements.py`: a divider with a capacitor and an inductor, and a two-winding ideal
transformer with a coupled-inductor pair.

```python
c = P.Circuit("divider")
c.V("V1", "in", "0", 10.0)                  # V(name, n+, n-, value): v(n+) - v(n-) = value
c.R("R1", "in", "mid", 3e3)
c.R("R2", "mid", "0", 1e3)
c.C("C1", "mid", "0", 1e-6, v0=0.0)
c.L("L1", "mid", "x", 1e-3, i0=0.0)
c.R("R3", "x", "0", 1e3)
r = P.Simulator(c, 1e-3).steady_state()     # DC: the period only sets the output sampling of the record
```

```text
PASS divider v(mid)         1.42857143 (closed form 1.42857143)
PASS inductor current       0.00142857143 (closed form 0.00142857143)
PASS ideal XF v(s)          40 (closed form 40)
PASS XF load power          20 (closed form 20)
PASS coupled L at DC        5 (closed form 5)
```

### 5.2 Sources and waveform laws

`V(name, n+, n-, value)` and `I(name, n+, n-, value)` take a number or a *law*: a `pwlsim.Waveform`. Laws are exact
inside the engine (they are generator states with their own event stream; no sampling). Laws add (`+`, `-`) and
scale (`k * law`); a number is a constant law.

| Law | Value |
|---|---|
| `Sine(amplitude, freq, offset=0, phase=0, delay=0, damping=0, idle_in_steady_state=False, before='offset')` | `offset + amplitude e^{-damping (t-delay)} sin(2 pi freq (t-delay) + phase)` for `t >= delay`; `phase` in degrees; before the delay the offset (`before='offset'`) or the initial phase value (`before='phase'`) |
| `Cosine(...)` | `Sine` with `phase + 90` degrees |
| `Pulse(v1, v2, delay=0, rise=0, fall=0, width=None, period=None, idle_in_steady_state=False)` | SPICE pulse; `rise = fall = 0` are exact steps; `width=None`: no fall; `period=None`: one pulse |
| `Square(low, high, period, duty=0.5, delay=0, ...)` | high for `duty * period` from each period start |
| `Sawtooth(low, high, period, delay=0, ...)` | rising ramp over each period, step back at the end |
| `Triangle(low, high, period, duty=0.5, delay=0, ...)` | `low` at each period start, `high` at `duty * period` |
| `PWL(times, values, period=None, delay=0, ...)`, `Table(...)` | piecewise linear through the points; ends held; repeated times give a step; `period` repeats the table |
| `Steps(times, values, initial=0, period=None, delay=0, ...)` | piecewise constant (scheduled source events) |
| `PiecewisePoly(times, coeffs, period=None, delay=0, ...)` | piecewise polynomial of order up to 3 |
| `Exp(v1, v2, td1=0, tau1=1, td2=None, tau2=None, ...)` | SPICE `EXP` |
| `AM(offset, carrier_amp, mod_amp, fm, fc, delay=0, phase_m=0, phase_c=0, ...)` | SPICE `AM` (three sines) |
| `FM(offset, amplitude, fc, fm, index, delay=0, phase_m=0, phase_c=0, rtol=1e-6, atol=0, order=3, span=None, ...)` | SPICE `SFFM`; not an exponential polynomial: tabulated with the stated error control |
| `Tabulated(f, t0=0, t1=None, rtol=1e-6, atol=0, order=1, period=None, df=None, d2_bound=None, d4_bound=None, delay=0, max_segments=200000, ...)` | a user function tabulated with a stated error; `info['tabulation_error']` of the law reports the sampled deviation |
| `Generator(S, c, w0, delay=0, period=None, ...)`, `ExpPoly(blocks, c, w0, delay=0, period=None, ...)` | a general exponential polynomial `w' = S w`, value `c . w` |

Every law has `idle_in_steady_state=False`; with `True` the law is held at its `t = 0` value in a periodic steady state.
In a periodic steady state a periodic law (`Pulse` with a period, `Square`, an undamped `Sine`, a `PWL` with `period`,
`AM`, a `FM` with rational ratio) is its repeating waveform and the orbit spans the common period of the schedule,
the clocks and the sources (section 8). An aperiodic law (`Exp`, damped `Sine`, `PWL` without `period`) is refused
in a periodic steady state unless `aperiodic='hold'` (it is held at its value at the orbit start) or
`idle_in_steady_state=True`.

```python
c.V("Vs", "a", "0", P.Sine(amplitude=2.0, freq=1e3, offset=1.0))
c.I("Ib", "0", "b", 0.01)                   # I(name, n+, n-, value): flows n+ -> source -> n-
c.V("Vp", "p", "0", P.Pulse(v1=0.0, v2=5.0, delay=0.0, rise=0.0, fall=0.0, width=0.25e-3, period=1e-3))
```

(excerpt of `examples/guide_elements.py`; sine rms `sqrt(1 + 2^2/2)`, pulse average `1.25 V`, both exact.)

`Circuit.Carrier(name, waveform)` is a source without terminals: the output named `name` equals `waveform(t)` and can
be read in triggers, comparators, controlled sources and block inputs (a PWM carrier, section 6).

### 5.3 Controlled sources and blocks

| Call | Meaning |
|---|---|
| `E(name, np, nm, control)` | voltage source `v(np) - v(nm) = control` |
| `G(name, np, nm, control)` | current source from `np` through the element to `nm`, equal to `control` |
| `H(name, np, nm, sensor, gain)` | `v(np) - v(nm) = gain * i(sensor)`; `sensor` is any element with a current output `sensor.i` |
| `F(name, np, nm, sensor, gain)` | current `gain * i(sensor)` from `np` through the element to `nm` |
| `LTI(name, inputs, A, B, C, D=None, x0=None)` | continuous block `x' = A x + B u`, `y = C x + D u`; `inputs`: list of expressions; outputs `name.y<k>`, states `name.x<k>`; `n = 0` is a static gain |
| `TF(name, input, num, den, x0=None)` | `H(s) = num(s) / den(s)`, descending powers of `s`, proper; output `name.y0` |
| `Integrator(name, input, gain=1, x0=0, lower=-inf, upper=inf)` | `x' = gain * input`, output `name.y0`; with a finite limit a clamped integrator (stops at a limit while the input pushes into it; no windup) |
| `RateLimiter(name, input, rise, fall, y0=0)` | output follows the input with `-fall <= dy/dt <= rise`; `rise`, `fall > 0` [input units / s]; output `name.y0` |
| `Limiter(name, input, lower, upper)` | `y = min(max(input, lower), upper)`; `lower < upper` |
| `PWLMap(name, input, xs, ys)` | `y = f(input)` through the points (`xs` strictly increasing, end slopes continued); a segment narrower than `1e-9` of the breakpoint span is refused |

`control` of `E` and `G` is an expression (section 3), a `{output: coefficient}` dict, a list of pairs, or the
classic triple `(cp, cn, gain)` meaning `gain * (v(cp) - v(cn))`. The constant term is the source offset; `set(name,
value)` changes it without a rebuild. A loop of direct dependences between controlled sources is solved with the
rest of the network. Controls are linear: an expression that is not a linear combination of outputs (a product of two outputs, a
parenthesised sum times an output) raises `PWLError` ("unknown output") when the `Simulator` is built. Rate limiters and clamped integrators are *mode blocks*; their modes are part of the
configuration and are found by the event search.

```python
c.E("E1", "e", "0", "3*v(in) + 1")        # voltage source, linear expression of outputs
c.G("G1", "0", "g", "0.002*v(in)")        # current source
c.F("F1", "0", "f", "V1", 10.0)           # gain times the current of the sensing element V1
c.H("H1", "h", "0", "R0", 50.0)           # v(h) = 50 * i(R0)
c.Limiter("LIM", "v(in)", -1.0, 2.0)
c.PWLMap("MAP", "v(in)", [-3.0, 0.0, 3.0], [0.0, 0.0, 6.0])
```

(excerpt of `examples/guide_elements.py`.)

### 5.4 Registered devices

`pwlx.devices.add_device(circuit, kind, name, *pins, **params)` adds a registered device (diodes with the stored
charge, MOSFET, IGBT, BJT, op-amp, comparator, TL431, ...) as a subcircuit of the elements above;
`describe(kind)` prints its pins and parameters, `DEVICES` lists the kinds. Section 16 has an example. The same
devices are available as `X` cards of a deck.

```python
add_device(c, "igbt", "Q1", "c", "0", "g", vce0=1.2, rce=0.02, dvf=1.5, dron=0.01)
```

(excerpt of `examples/guide_elements.py`: on state `v_ce = vce0 + rce i_c` with a constant gate.)

## 6. Gate schedules, triggers and control

A *gate* is a named bit read by switches (`SW(..., gate=name)`). The bit comes from one of four sources: a schedule
given to the `Simulator`, a trigger on a state crossing, a clock, or the discrete layer (comparator, logic, sampled
block). A bit is never driven by two of them: giving a schedule for a bit that the discrete layer writes raises
`InputError`, as does `add_trigger` on such a bit.

### 6.1 Scheduled gates

`Simulator(ckt, T, gates)` takes `gates = {gate: schedule}` with `schedule` either `0` / `1` (constant) or a list of
`(t_on, t_off)` pairs in seconds. The gate is high on `t_on <= t < t_off`, read modulo `T`; `t_off` may exceed `T`
(an interval that wraps), and an interval of length `>= T` keeps the gate on for the whole period. Edges that agree to
`1e-12 T` are one instant. A schedule for a name that is not a gate of the circuit raises `InputError`.

| Helper | Returns |
|---|---|
| `pwm(T, duty, dead=0, phase=0, hi='g1', lo='g2')` | one half-bridge leg: `hi` on `[phase + dead, phase + duty T)`, `lo` on `[phase + duty T + dead, phase + T)`; `dead` is the dead time [s]; an empty interval gives the constant `0` |
| `halfbridge(T, duty=0.5, dead=0, phase=0, names=('g1','g2'))` | the same with `names` |
| `fullbridge(T, duty=0.5, dead=0, shift=0, names=('g1','g2','g3','g4'))` | leg A at phase 0, leg B at phase `T/2 - shift`; `shift > 0` is phase-shift modulation |
| `pushpull(T, duty=0.5, dead=0, names=('g1','g2'))` | `names[0]` on `[dead, duty T)`, `names[1]` on `[T/2 + dead, T/2 + duty T)`; `duty <= 0.5` |

`sim.set_timing(T, gates)` compiles another period and schedule and keeps the configuration caches.

### 6.2 State-triggered gates

`sim.add_trigger(name, expr, gate, value, direction=1, delay=0.0, const=0.0)`: when the expression `expr + const`
crosses zero in `direction` (`+1` rising, `-1` falling, `0` either), the gate takes `value` (`0` or `1`) after `delay`
seconds. The crossing is located on the exact trajectory. A delayed action is *pending* until it is due; pending
actions are part of the state of a periodic orbit. An action that is pending at the end of the period is
carried (`res.info['pending']`). The scheduled edges of the same gate are applied as well: use the schedule as a
fallback (peak-current mode: the clock turns the switch on, the trigger turns it off, the schedule's off edge is a
backstop). `examples/guide_control.py`:

```python
c = P.Circuit("peak current mode buck")
c.V("Vin", "in", "0", 12.0)
c.SW("S", "in", "sw", 0.0, P.INF, gate="g")
c.D("D", "0", "sw", 0.0, 0.0, P.INF)
c.L("L", "sw", "o", 10e-6)
c.V("Vo", "o", "0", 5.0)                       # a stiff output keeps the closed form short
sim = P.Simulator(c, 10e-6, {"g": [(0.0, 9.5e-6)]})        # the clock turns the switch on at t = 0
sim.add_trigger("peak", "L.i", "g", 0, direction=+1, const=-3.0)   # L.i - 3 A rising through 0: gate := 0
r = sim.steady_state()
```

```text
PASS turn-off at the peak       4.16666667e-06 (expected 4.16666667e-06)
PASS peak current               3 (expected 3)
```

The closed form is `t_on = m2 T / (m1 + m2)` with the slopes `m1 = (Vin - Vo) / L` and `m2 = Vo / L`.

### 6.3 Clocks, comparators, logic and sampled blocks

These are methods of `Circuit` (the *discrete layer*). They have no terminals; their outputs are bits or registers.

| Call | Meaning and ranges |
|---|---|
| `Clock(name, period, offset=0, duty=0.5)` | bit high on `[offset + k period, offset + k period + duty period)`; `period > 0`, `0 < duty < 1`; its edges are scheduled events and its period joins the orbit like a source period |
| `Comparator(name, plus, minus=None, hysteresis=0, init=0, delay=0)` | bit: 1 when `plus - minus` rises through `+hysteresis/2`, 0 when it falls through `-hysteresis/2`; `plus`, `minus` expressions or numbers; `hysteresis >= 0`; `delay >= 0` propagation delay of both transitions; `init` is the bit at a fresh start inside the band |
| `Logic(name, op, inputs, delay=0, inertial=False, table=None)` | `op` in `buf not and or nand nor xor xnor mux lut`; `mux` inputs `[select, in0, in1]`; `lut` with at most 6 inputs and a table of `2^k` bits; `inertial=True` needs `delay > 0` and absorbs pulses shorter than the delay |
| `Latch(name, set, reset, dominant='reset', init=0, delay=0)` | SR latch on levels |
| `FlipFlop(name, kind, clock, d=None, j=None, k=None, t=None, s=None, r=None, set=None, reset=None, edge='rise', init=0, delay=0)` | `kind` in `d jk t sr`; data read at the left limit of the clock edge; asynchronous `set` / `reset` levels, reset first |
| `Counter(name, clock, bits, modulus=None, down=False, reset=None, edge='rise', init=0)` | outputs `name.b0` (LSB) to `name.b<bits-1>`; `1 <= bits <= 30` |
| `OneShot(name, trigger, width, edge='rise', retrigger=False)` | pulse of `width > 0` seconds |
| `DeadTime(name, input, delay)` | complementary outputs `name.hi`, `name.lo` with dead time `delay` |
| `LogicSource(name, np, nm, bit, vol, voh, rout=0)` | voltage source `voh` (bit 1) or `vol` (bit 0) behind `rout >= 0`; a switch-type element |
| `DiscreteLTI(name, inputs, Ad, Bd, Cd, Dd=None, clock=None, edge='rise', x0=None, y0=None, delay=0)` | at each active clock edge `y+ = Cd x- + Dd u`, `x+ = Ad x- + Bd u`; registers `name.x<k>`, `name.y<k>` |
| `DiscreteTF(name, input, num, den, clock, edge='rise', x0=None, y0=0, variable='z', delay=0)` | `variable` `'z'` (descending powers of `z`) or `'z^-1'` |
| `ZOH`, `UnitDelay(k)`, `FIR(taps)`, `MovingAverage(n)`, `Quantizer(step, lower, upper, offset, rounding, output)`, `ADC(bits, lower, upper, output)` | sampled blocks; output `name.y0` |
| `DiscretePID(name, input, clock, ts, kp, ki=0, kd=0, lower=-inf, upper=inf, antiwindup='clamp', kt=None, integrator='backward', edge='rise', i0=0, y0=0, delay=0)` | PID on the error expression; `antiwindup` `'clamp'`, `'track'`, `'none'`; `integrator` `'backward'`, `'forward'`, `'tustin'` |
| `Reset(name, block, clock, value=0, state=0, edge='rise')` | writes `value` into state `state` of a continuous block at each active edge |

`edge` is `'rise'`, `'fall'` or `'both'`. A sampled block reads its inputs at the *left limit* of the clock edge and
writes its registers at the edge; `delay > 0` writes the outputs that long after the sampling instant (a computation
delay). Registers are states of kind `'H'` and are unknowns of a periodic orbit. A zero-delay loop through logic
nodes raises `LogicLoopError` when the network is compiled; break it with a delay, a flip-flop or a latch.

`examples/guide_control.py` builds a comparator PWM (a carrier, a comparator and the complement from `Logic`; the
`Simulator` gets no schedule) and a sampled digital voltage loop (PID, hold, sawtooth modulator):

```python
c.Carrier("car", P.Sawtooth(0.0, 1.0, T))
c.Comparator("q", "v(cmd)", "car")               # q = 1 while v(cmd) > carrier
c.Logic("qn", "not", ["q"])
```

```text
PASS comparator PWM v(out)      4.8 (expected 4.8)
PASS sampled output error       5 (expected 5)
PASS digital loop               duty command 0.417661, mean output 5.011936 V
```

For ready-made laws (voltage-mode PWM with type-II / III compensators, peak-current mode, constant on-time,
hiccup, burst) use `pwlx.control` (section 16).

### 6.4 Sliding, chattering and zero-hysteresis comparators

A zero-hysteresis comparator whose action reverses its own input at the threshold (a bang-bang loop without delay)
is integrated as a Filippov sliding segment (`res.events` has a `'sliding'` entry per segment). A narrow hysteresis
below the resolvable band is treated as zero hysteresis; a wider one runs as its relay cycle and may raise
`EventDensityError`. A surface that is not attractive, or a comparator input that is not the same function of the state
in the two configurations, raises `ChatteringError` naming the reason. The open items are in `STATUS.md` (rows
"Filippov sliding of zero-hysteresis triggers", "Sliding on several surfaces").


## 7. Transient runs and continued runs

### 7.1 The `Simulator`

`Simulator(ckt, T, gates=None, steps=200, h=None, n_osc=12, chunk=64, levels=50, scan=True, tol_event=None,
reduce=True, hump=True, cache_mb=None, alg_mb=None, stamp_hook=None, backend=None, precision=None)`

| Argument | Meaning | Range |
|---|---|---|
| `ckt` | the `Circuit` (kept by reference: later `ckt.set(...)` edits are seen at the next call) | a `pwlsim.Circuit` |
| `T` | period of the gate schedule, clocks and periodic sources [s] | `> 0` |
| `gates` | `{gate: schedule}` (section 6.1) | `None` or dict |
| `steps` | standard step `h = T / steps`, fixed when the simulator is built so that the exponential cache survives a change of `T` | integer `>= 1` |
| `h` | standard step [s] instead of `T / steps` | `None` or `> 0` |
| `n_osc` | an oscillatory mode that survives a step is resolved with this many steps per half period | `> 0` |
| `chunk`, `levels` | width of the table of step powers and number of dyadic sub-step levels built per configuration; they set time and memory, not the equations | integers `>= 1` |
| `scan`, `hump` | event-search aids: a dyadic scan of the first step of an interval (crossings inside stiff transients) and the location of maxima of event functions between grid points (excursions shorter than a step); both default on | bool |
| `tol_event` | event-location tolerance [s]; default `min(TOL_EVENT_ABS, TOL_EVENT_REL T)` | `None` or `> 0` |
| `reduce` | reduce constrained configurations (capacitor / voltage-source loops, inductor / current-source cut-sets) to minimal coordinates | bool, default `True` |
| `cache_mb`, `alg_mb` | memory budgets [MB] of the propagation data (default `PWLSIM_CACHE_MB` or 384) and of the algebraic structures (default `PWLSIM_ALG_MB` or 256); beyond them data is dropped and rebuilt on demand with identical results | numbers |
| `stamp_hook` | `f(net)` called at the end of every compilation to edit the compiled MNA stamps in place (an extension point; `README.md`) | `None` or callable |
| `backend` | `'cpp'`, `'python'`, `'auto'`, `None` (the process preference) | section 2 |
| `precision` | `'required'` (default), `'fast'`, `'full'`; default also from `PWLSIM_PRECISION` | section 11 |

The simulator compiles the circuit at construction. `sim.state_names` and `sim.state_kinds` give the order and kind
of the state vector (`'C'` capacitor voltage, `'L'` inductor current, `'CQ'`, `'B'` block state, `'G'` source
generator, `'H'` register). Changing an element value with `ckt.set` is detected and recompiled at the next call. Live
attributes that can be assigned between calls: `max_events`, `max_events_period`, `max_same`, `max_cascade`,
`bisect_rtol`, `loop_jump_rtol`, `near_ideal`, `start_fire`, `steady_start`, `n_settle`, `precision`, `cache_mb`,
`alg_mb`, `rec_steps_max`, `piece_steps_full`, `exact_peaks`, `refine_moments`, `refine_samples` (ranges and meaning
in `docs/reference.md`; `api.md` lists them).

### 7.2 `transient`

`sim.transient(t_end, x0=None, t0=0.0, key0=None, record=True, nsamp=200, gv0=None, pending0=None, suppress0=None)`

| Argument | Meaning |
|---|---|
| `t_end` | end time [s]; must be `> t0` |
| `t0` | start time [s]; the schedule, clocks and sources are those of time `t0` onward |
| `x0` | start state: a vector in `sim.state_names` order, or a dict `{state name: value}` (other states take the element initial conditions `v0`, `i0`); `None`: the element initial conditions |
| `key0` | start configuration key; `None`: resolved from `x0` and the gates |
| `record` | `True`: a `Result`; `'lazy'`: a `Result` that defers the exact integrals until a query needs them; `False`: the raw run dict (`'x'` final state, `'key'`, `'gv'`, `'pending'`, ...) |
| `nsamp` | uniform output samples **per period `T`** (the record has `nsamp (t_end - t0) / T` samples at `t0 + k T / nsamp`; the end instant is not a sample) |
| `gv0` | gate vector at `t0+` (`{gate: 0/1}` or array); used as given, scheduled edges at exactly `t0` are not applied on top |
| `pending0` | delayed trigger actions pending at `t0`: `[(t_rel, gate, value), ...]` with `t_rel` relative to `t0` (for example `res.info['pending']` of a steady state) |
| `suppress0` | names of triggers that fired just before `t0` (their crossing is not counted again) |

A transient starts from the element initial conditions at `t0 = 0` by default. Ideal source constraints can force a
jump of a capacitor voltage or inductor current at the start (`res.info['start_jumps']`,
`res.info['start_jump_energy']`) or at a source step (`res.info['source_jumps']`); the energies are in joules.

### 7.3 Continued runs

A run can be continued exactly from its end: hand over the end state and the discrete state. The result equals one
long run (`examples/guide_runs.py`):

```python
sim = P.Simulator(c, 1e-3)                       # an RC circuit: V 5 V, R 1 kOhm, C 1 uF with v0 = 1 V
a = sim.transient(1e-3)
b = sim.transient(2e-3, t0=1e-3, x0=a.x1, key0=a.final_key, gv0=a.final_gv,
                  pending0=a.final_pending, suppress0=a.final_suppress)
r = sim.transient(2e-3, nsamp=100)
```

```text
PASS RC transient v(out)        4.45865887 (expected 4.45865887)
PASS x0 as a dict               4.26424112 (expected 4.26424112)
PASS continued run == one run   4.45865887 (expected 4.45865887)
```

`final_key`, `final_gv` (the gate vector at `t_end+`, with the scheduled edges at exactly `t_end` applied),
`final_pending` (relative to `t_end`) and `final_suppress` are attributes of the `Result` of a `transient`.
`pwlx.control.transient_steps` and `pwlx.analysis.RunResult` chain such runs and change element values between them.

## 8. Periodic steady state

### 8.1 Driven orbits

`sim.steady_state(**kw)` finds the periodic orbit `x(T) = x(0)` of one period (or of `nper` periods) by shooting. It
starts with `n_init` plain periods from the start state, then iterates Newton's method on the period map with the exact
monodromy. It returns a `Result` over one orbit.

Arguments of `steady_state` (all keyword arguments except `x0`):

| Argument | Default | Meaning |
|---|---|---|
| `x0` | `None` | start state: vector or `{name: value}`; `None`: element initial conditions after `n_init` plain periods |
| `key0` | `None` | start configuration key; the `key_start` of a previous orbit or `None` |
| `tol` | `1e-9` | convergence: the period residual `r = max_i |F_i| / scale_i` and the Newton correction `e` (the distance to the orbit) must both be `<= tol`; `> 0` |
| `max_iter` | `300` | iteration budget; integer `>= 1` |
| `n_init` | `3` | plain periods before Newton; integer `>= 0` |
| `nsamp` | `1000` | uniform samples of the record per `T`; integer `>= 1` |
| `record` | `True` | `False` returns `(x0, key, info)` without a `Result` (cheaper) |
| `verbose` | `False` | print the iteration |
| `jacobian` | `'exact'` | `'exact'` (saltation matrices) or `'fd'` (finite differences) |
| `max_transient` | `3000` | periods of plain evolution allowed in total; integer `>= 0` |
| `gv0`, `pending0`, `suppress0` | `None` | discrete start state (gates, pending delayed actions, suppressed triggers), as for `transient` |
| `symmetry` | `False` | `True`: shoot over `T/2` (needs `sim.set_symmetry(...)`; about half the cost); `'fallback'`: solve the full period if the symmetry does not hold; a violated symmetry raises `SymmetryError` |
| `origin` | `'auto'` | start time of the shooting interval; `'auto'`, a number, or `('auto', s)`; moved automatically when delayed actions straddle the period boundary |
| `nper` | `1` / auto | integer number of base periods of the orbit; with clocks or sources the default is the common period of all and an explicit value must be a multiple of it; `>= 1` |
| `orbit` | `'stable'` | `'stable'`: only an acceptable (stable, neutral or grazing without a growing side) orbit; `'any'`: the orbit reached whatever its stability |
| `route` | `None` | `'evolve'` (the default with `orbit='stable'`) or `'newton'` (the default with `orbit='any'`); see 8.4 |
| `homotopy` | `None` | an element name, or `dict(param=..., start=..., steps=..., target=...)`: continuation in that parameter, started automatically when the direct solve fails (8.3) |
| `attractor` | `True` | with no `nper`, a circuit that settles on a period-k pattern returns that orbit (8.5) |
| `aperiodic` | `'refuse'` | `'hold'` holds aperiodic sources at their value at the orbit start |
| `snap` | `None` | `True` or `{'rtol': 1e-3, 'q_max': 10000}`: move a source period to the nearest `T p / q` (best approximation with `q <= q_max`, relative change `<= rtol`) when it has no commensurate ratio; reported in `info['snapped_sources']` |

A cold start from the element initial conditions usually converges. The orbit's start state and key give a warm start
for a nearby parameter, usually in one iteration (`examples/guide_runs.py`):

```python
res = sim.steady_state()                          # buck, 12 V in, D = 0.4, RL = 4 ohm, ron = 10 mOhm
sim.ckt.set("RL", 3.5)
w = sim.steady_state(x0=res.x0, key0=res.key_start)     # warm start
```

```text
PASS buck steady state          4.78802993 (expected 4.78802993)
PASS orbit information          iterations 1, stability stable, largest multiplier 0.778022
PASS warm start, RL = 3.5       4.78632479 (expected 4.78632479)
```

### 8.2 What the orbit means

`res.x0` is the state at `t = 0` of the orbit (the period start); `res.x1` the state at `T` (equal within the
residual); `res.key_start` the configuration to pass as `key0`; `res.span` the span of the orbit (`nper T`). Every
quantity of section 9 refers to this one orbit. `res.info` describes the solve:

| `info` key | Meaning |
|---|---|
| `iterations`, `residual`, `error_estimate`, `period_residual`, `history`, `error_history` | convergence record; `error_estimate` is the Newton correction relative to the state scales; all dimensionless |
| `floquet` | `dict(mu_max, stability, mu_top, bound, held[, sides, probe])`: the largest Floquet multiplier modulus, `'stable'`, `'neutral'`, `'unstable'` or `'grazing'`, the largest multipliers, the rounding bound of the monodromy |
| `orbit_search` | `dict(route, orbit, left, met, grazing, grazing_orbits, side, evolve_periods, local_attempts, local_steps, classify_runs, border_candidates, border_screened)` |
| `nper`, `attractor` | periods of the orbit; with a period-k attractor `dict(kind='period-k', periods, base_nper, left)` |
| `pending`, `gv0`, `suppress` | the discrete state at the orbit start (for warm starts) |
| `origin`, `origin_state` | shooting origin and the state there (`x0`, `key0`, `gv0`, `pending0`, `suppress0`) |
| `conserved`, `conserved_residual`, `conserved_rounding` | quantities held at their declared value (isolated capacitor charge, inductor loops, ring registers) |
| `stiffness` | relative error per base step of the arithmetic used (section 11) |
| `configs`, `cpu_s`, `cpu_record_s`, `cpu_total_s` | configurations built and process CPU time |
| `snapped_sources`, `held_sources` | sources moved by `snap`; sources held at one value (`(name, why, time)`, why: `'aperiodic'`, `'idle_in_steady_state'` or `'settled'`) |
| `symmetry`, `symmetry_residual`, `symmetry_error` | half-period shooting |
| `start_jumps`, `start_jump_energy`, `source_jumps` | impulsive redistributions at the start and at source steps |

A periodic orbit with a Floquet multiplier of modulus `<= 1` is acceptable. The stability test follows the border of
the piecewise smooth period map: where the switching pattern changes at the orbit, only one-sided multipliers
exist and the label is `'grazing'` unless both sides agree. Interpretation is in `README.md` ("Periodic steady state:
what `steady_state` returns").

### 8.3 Warm starts, continuation and homotopy

`pwlsim.continuation(sim, param, target, start=None, x0=None, key0=None, steps=None, scale='auto', max_halvings=10,
record=True, verbose=False, section=None, **kw)` marches a circuit parameter from a value at which the orbit
converges to `target`. Every step starts from the previous orbit; a failed step is halved; the last step is taken
at exactly `target`. `param` is an element name (the value of an `R`, `C`, `L`, `V` or `I`) or a callable
`setter(value)` (then `start` must be given). `scale` is `'log'`, `'lin'` or `'auto'`. `**kw` are arguments of
`steady_state`. It returns the `Result` at the target; `info['continuation']` lists the path. The parameter stays at
`target` on success and is restored on failure (`ConvergenceError` with the path). `section=` continues an
autonomous orbit instead (8.6). `sim.steady_state_continuation(param, target, **kw)` is the same call.
`sim.steady_state(homotopy='RL')` runs `continuation` for the named element when the direct solve fails, with the
present value as the target. Use it for voltage multipliers and rectifiers with a large output capacitor at light
load (a cold start can end in a basin where diodes stay reverse biased) and for resonant converters near a jump of
the conduction pattern.

```python
z = P.continuation(sim, "RL", 1.0, start=4.0, x0=r.x0, key0=r.key_start)
h = sim.steady_state(homotopy="RL")
```

```text
PASS continuation to RL = 1     4.75247525 (expected 4.75247525)
PASS homotopy argument          4.78802993 (expected 4.78802993)
```

(`examples/guide_runs.py`.) `pwlsim.fha_initial_state(sim, freq, drive, ...)` builds a start state from a first-harmonic
phasor solution (section 10).

### 8.4 Which orbit

A circuit can have several periodic orbits (a hardening resonance, a converter on two branches of its load curve), stable
and unstable. `route='evolve'` returns the orbit that the circuit's own time evolution from the start settles to: plain
periods, with a local Newton attempt before each block of 25 periods. From a start next to an orbit it converges
at once; where several stable orbits coexist the result is the one the transient from that start reaches, the same on
both backends. `route='newton'` runs the globalised Newton iteration from the start; an orbit it reaches that is not
acceptable is left (displaced along its growing direction) and the evolution follows. Which stable orbit that is
follows Newton's basin, not the transient's. `orbit='any'` returns an unstable orbit (needed for boundary and
saddle-node analysis). When no acceptable orbit is found within `max_transient` periods `UnstableOrbitError` is raised
with the orbits left and met and, when the evolution approaches a period-k pattern, `subharmonic = k`.
`steady_start` (`'direct'` default, `'settled'`) selects how route `'newton'` starts and which conserved quantities
it holds.

### 8.5 Subharmonics (`examples/guide_runs.py`)

A peak-current-mode buck at a duty above one half has an unstable period-1 orbit. Plain `steady_state()` returns the
circuit's attractor, the period-2 orbit; `orbit='any'` returns the unstable period-1 orbit; `nper=1` with
`attractor=False` refuses.

```python
r = sim.steady_state()                           # no nper: the attractor
u = sim.steady_state(orbit="any")                # the unstable period-1 orbit
sim.steady_state(nper=1, attractor=False)        # UnstableOrbitError, err.subharmonic == 2
```

```text
PASS attractor span             1e-05 (expected 1e-05)
PASS unstable multiplier        1.69444444 (expected 1.69444444)
PASS no stable period-1 orbit   UnstableOrbitError, subharmonic = 2
```

Here `T = 5 us`, the attractor spans `2 T`, and the unstable multiplier is `(Vo + vf) / (Vin - Vo)` = 1.6944, the ratio of
the falling to the rising current slope. `nper=k` solves the orbit of `k` periods directly.

### 8.6 Autonomous orbits

A circuit without time-based gating (a self-oscillating converter, a relaxation oscillator) has a free period.
`sim.steady_state_autonomous(section, x0=None, gv0=None, t_max=None, tol=1e-9, max_iter=40, n_init=5, nsamp=1000,
record=True, verbose=False, pending0=None, key0=None, suppress0=None, max_transient=3000, nper=1, orbit='stable',
aperiodic='refuse')` solves the orbit on the Poincare section that is the firing of the trigger named `section`: the
period starts right after the trigger fired (its action applied; with a delay, its action pending) and ends when
it fires again. `info['period']` is the period; `res.span` equals it. `t_max` [s] limits the time of one section-to-section run. The circuit must have no clocks and no periodic source (they fix the time
base: use `steady_state`). An unstable orbit raises `UnstableOrbitError` unless `orbit='any'`.
`continuation(..., section=name, start=..., x0=..., gv0=..., pending0=...)` continues such an orbit in a parameter.
`examples/guide_runs.py` solves an astable RC oscillator; the Schmitt thresholds are triggers on `v(a)`:

```python
sim = P.Simulator(c, 1e-3, {"gc": 1, "gd": 0})      # constant initial gate values; the triggers take over
sim.add_trigger("hi_c", "v(a)", "gc", 0, direction=+1, const=-3.0)   # v(a) rises through 3 V: charge off
sim.add_trigger("hi_d", "v(a)", "gd", 1, direction=+1, const=-3.0)   #                          discharge on
sim.add_trigger("lo_c", "v(a)", "gc", 1, direction=-1, const=-1.0)   # v(a) falls through 1 V: charge on
sim.add_trigger("lo_d", "v(a)", "gd", 0, direction=-1, const=-1.0)   #                          discharge off
r = sim.steady_state_autonomous("hi_c", x0={"C1.v": 3.0}, tol=1e-11)
```

```text
PASS autonomous period          0.00179175947 (expected 0.00179175947)
PASS period is the span         0.00179175947 (expected 0.00179175947)
```

(`T = RC (ln 2 + ln 3) = 1.79176 ms`: charge 1 V to 3 V toward 5 V, discharge 3 V to 1 V toward 0.) If a warm solve with
`n_init > 0` fails because the transient collapses the oscillation, the solve is repeated once from `x0` without
initial periods (`info['n_init_retry']`).

### 8.7 Sources and clocks with their own period

With periodic sources or clocks the orbit spans the common period: the ratio `P / T` of each period to the schedule
period must be `p / q` with `q <= 10000` within `1e-12` relative; `nper` is the lcm of the numerators. Otherwise
`QuasiPeriodicError` (an `InputError`) lists `ratios = [(source, period, best p/q, relative frequency error)]`.
`snap=True` moves the source frequencies to the nearest commensurate ones and reports them in
`info['snapped_sources']`; clocks are never moved. A transient needs no commensurability
(`pwlx.analysis.quasiperiodic` runs a long transient and reports the beat).

### 8.8 Half-period symmetry

`sim.set_symmetry(pairs=(), nodes=(), negate=(), keep=(), check=True)` declares the symmetry `x(T/2) = S x(0)` of a
symmetric converter (bridges, push-pull). `pairs` are element pairs that exchange roles after `T/2`, `nodes` node pairs
exchanged by the mirror, `negate` elements mapped onto themselves with opposite sign, `keep` with the same sign.
`steady_state(symmetry=True)` then shoots over `T/2`. The map is checked functionally unless `check=False`.
`sim.clear_symmetry()` removes it.


## 9. Reading a `Result`

A `Result` holds a recorded trajectory as exact pieces (intervals of one configuration), the uniform samples, the
events and the start / end states. `transient` and `steady_state` return one; so do `pwlx.netlist.simulate` and the
analysis layer (wrapped). Attributes: `kind` (`'transient'`, `'steady_state'`, `'autonomous'`), `t0`, `t1`, `span`,
`T`, `x0`, `x1` (state vectors at `t0` and `t1`), `u` (the source vector at `t0`), `key0`, `key1`, `key_start`,
`gv0`, `pieces`, `events`, `info`, `el_names`, `sw_names` (switches and diodes in the order used by event rows),
`sim`.

`expr` below is an expression of section 3. Every exact quantity is evaluated over the whole span of the `Result`.

| Call | Returns |
|---|---|
| `avg(expr)`, `rms(expr)`, `mean_square(expr)` | exact average, rms value, mean square over the span |
| `integral(expr)`, `integral_sq(expr)`, `integral_prod(ea, eb)` | exact `int y dt`, `int y^2 dt`, `int ya yb dt` |
| `power(name)`, `energy(name)` | average power absorbed by the element (passive sign convention) and the energy `int v i dt` over the span |
| `losses()` | `{element: average power}` for every `R`, `SW` and `D` |
| `balance()` | dict `P_in`, `P_sink`, `P_diss`, `P_store`, `P_store_elements`, `residual`, `rel`, `tellegen`, `storage_check`: `P_in = P_sink + P_diss + dE/T`; `rel` is the relative residual |
| `peak(expr, ncand=3, exact=None)` | dict `min`, `max`, `t_min`, `t_max` of the exact extrema (stationary points of each flow and both sides of each event) |
| `extrema(expr)` | `(min, max)` |
| `value(expr, which='start')` | the value at the start (`t0+`) or end (`t1-`) of the span; `which` `'start'` or `'end'` |
| `fourier(expr, nmax, T=None, method='auto', info=False)` | complex array of `nmax + 1` coefficients `c_k = (1/T) int y e^{-j k w t} dt`, `w = 2 pi / T`, `T` defaults to the span; `c_0` is the mean and the peak amplitude of harmonic `k` is `2 abs(c_k)`; `info=True` returns `(c, info)` with the error bound |
| `harmonic_rms(expr, nmax, method='auto')` | array of length `nmax + 1`: the dc magnitude, then the rms value of harmonics `1 .. nmax` |
| `wave(expr, events=True)` | `(t, y)` arrays: the uniform samples plus the left and right limits at every piece boundary (an event appears twice) |
| `samples(expr)` | `(t, y)` of the uniform samples only (`t = t0 + k T / nsamp`) |
| `integral_wave(expr)` | `(t, y)`: the exact cumulative integral at the uniform sample times |
| `flux(expr, turns=1, remove_mean=True)` | `(t, lambda)`: `(1/N) int v dt` of a winding voltage at the sample times, mean removed (peak flux; `B = flux / A_e`) |
| `split(name)` | for a switch or diode `{'on': {...}, 'off': {...}}`, each with `t`, `int_i`, `int_i2`, `int_vi` (time in the state, `int i dt`, `int i^2 dt`, absorbed energy); divide by `span` for averages |
| `switching(element)` | list of dicts for every change of state of a switch or diode: `t`, `old`, `new`, `kind`, `v_before`, `i_before`, `v_after`, `i_after`, `didt_before`, `dvdt_before` (and the recovery quantities of a diode with `tau`) |
| `event_table(elements=None, kinds=None)` | list of `(t, kind, changes, {element: (v_before, i_before, v_after, i_after, di/dt)})` |
| `state(which='start')` | `{state name: value}` at the start or end |
| `state_at(piece, tau)`, `stored_energy(z=None, which='end')` | exact state `[x; u]` at `piece.ta + tau` inside a recorded piece; stored energy |
| `audit(rtol=1e-6)` | complementarity audit: dict `ok`, `worst`, `v_excess`, `i_negative`, `reverse_charge`, ... |
| `summary(exprs=())` | text with the span, counts, `info` and the power balance |
| `code_stamp()` | the identity of what computed the result (below) |

`events` entries are dicts: `t`, `kind` (`'gate'` when scheduled changes happen at the instant, `'state'` for a state
event, `'sliding'` for a sliding segment), `piece`, `changes` (`[(element or 'gate:<name>', old, new)]`), `triggered`
(`[('trigger', name), ...]` or the event kind and element), and arrays `v_before`, `i_before`, `v_after`, `i_after`,
`didt_before`, `dvdt_before` over `sw_names`. Event kind codes of the constants (`pwlsim.EV_DON`, `EV_DOFF`, `EV_QOFF`,
`EV_IRR`, `EV_CQUP`, `EV_CQDN`, `EV_TRIG`, `EV_HOLD`, `EV_RELEASE`, `EV_SLEW`, `EV_TRACK`) identify guards in replay
views.

`peak`, `rms` and the other exact quantities do not depend on the sampling. Samples are exact values of the trajectory
at the sample times. One sample per oscillation of a signal aliases it: choose `nsamp` for plots, not for peaks.

### 9.1 A circuit with closed forms (`examples/guide_results.py`)

A sine source through a resistor and inductor (`R = 5 ohm`, `L = 1 mH`, `A = 10 V`, `f = 1 kHz`, `|Z| = 8.03 ohm`):

```python
r = P.Simulator(c, T).steady_state()          # a periodic source: the orbit spans its period
r.rms("L1.i"); r.peak("L1.i")["max"]; r.power("R1")
r.fourier("L1.i", 3)[1]; r.harmonic_rms("L1.i", 3)
t, i = r.samples("L1.i")                       # 1000 uniform samples
t2, q = r.integral_wave("L1.i")
r.value("L1.i", "end"); r.rms("R1.v + L1.v")
```

```text
PASS rms                        0.880598247 (expected 0.880598247)
PASS mean_square                0.775453273 (expected 0.775453273)
PASS integral_prod              3.87726637 (expected 3.87726637)
PASS power in R1                3.87726637 (expected 3.87726637)
PASS peak max                   1.24535398 (expected 1.24535398)
PASS fourier |c1|               0.622676992 (expected 0.622676992)
PASS harmonic rms 1             0.880598247 (expected 0.880598247)
PASS samples                    1000 uniform samples, peak sample 1.245354 A, exact peak 1.245354 A
PASS expression rms             7.07106781 (expected 7.07106781)
```

(The expected values are `A / (sqrt(2) |Z|)`, `A / |Z|`, `I_rms^2 R`, `A / (2 |Z|)`.)

### 9.2 A converter: events, losses, balance

```python
b = r.balance()                       # buck, ron = 10 mOhm: P_in = P_diss, dE/T = 0 over the orbit
r.losses(); r.split("Sh")["on"]; r.switching("Sh"); r.event_table(elements=["Sh"]); r.audit()
```

```text
PASS power balance              P_in 5.746609 W = P_diss 5.746609 W (relative residual below 1e-9)
PASS losses add up              5.74660939 (expected 5.74660939)
PASS Sh on-time                 8e-06 (expected 8e-06)
PASS Sh conduction loss         0.00584586371 (expected 0.00584586371)
PASS Sh turn-off current        1.48739524 (expected 1.48739524)
PASS record                     2 pieces, 2 events, complementarity audit ok
```

### 9.3 Provenance

`res.code_stamp()` returns a deterministic string `pwlsim-exec:<hash>:<json>` that states what computed the result:
the package version, a digest of the Python layers, the backend, for the C++ core the image hash and build
information, the output extras, the option switches in force and the BLAS thread request. It excludes paths, process
ids, host names and clocks. `pwlsim.provenance.execution_stamp(simulator=None, ...)` builds the same stamp for a
simulator; `register_stamp_switch(name, environment, default='off')` adds a switch of a user library to every stamp;
`pwlsim.provenance.stamp_switches()` lists the switches in force. `res.info['settings']` of a steady-state result holds the module-level
tunables used by the solve (`TOL_EVENT_ABS`, `TOL_EVENT_REL`, ...), `res.info['tol_event']` the event tolerance [s].

### 9.4 Output extras

`Simulator.set_extras(profile=None, **switches)` selects the output refinements: profile `'full'` (default) or
`'search'`, and the switches `exact_peaks`, `refine_moments`, `refine_samples`. They change only how queried outputs are
computed (cancelling outputs, peaks), never the trajectory. `'search'` computes peaks from the samples refined by
bisection and integrals by plain products; `reference.md` gives the measured deviations. Environment: `PWLSIM_EXTRAS`.

## 10. Phasor analysis and first-harmonic start states (`examples/guide_ac.py`)

`pwlsim.ac_analysis(ckt, freqs, drive=None, states=None, replace=None, bias=None, key=None, operating_point=None)`
solves the phasors of one *configuration* of a circuit at `freqs` [Hz] (scalar or array, `>= 0`; peak phasors,
`x(t) = Re{X e^{j w t}}`). It is linear in the drive.

| Argument | Meaning |
|---|---|
| `drive` | `{source name: amplitude}` for `V` and `I` sources, and/or `{(n1, n2): amplitude}` for an ideal voltage source inserted from `n2` to `n1` (named `Vac0`, `Vac1`, ...); complex scalars or arrays over the frequencies. Undriven sources are zero (`V` short, `I` open): dc values, controlled-source offsets and diode forward voltages do not enter |
| `operating_point` / `key` | the configuration: a `Result` whose pieces all have one configuration (a DC operating point from `steady_state`), a `ConfigurationView`, or a configuration key (`Simulator.configuration`). A switching orbit is refused. Without either: switches and diodes off, `CQ` at their bias, clamped integrators in the mode of their initial state, rate limiters tracking |
| `states` | `{switch or diode: 0/1 or 'off'/'on'}` over the configuration |
| `replace` | `{two-terminal element: R, ('R', R), ('C', C), ('L', L), 'open' or 'short'}` |
| `bias` | `{CQ name: voltage}`: the small-signal capacitance of the `q(v)` table at that voltage |

It returns an `ACResult` (`pwlsim.ACResult`): `f`, `value(expr)` (complex array over `f`), `v(node)`, `i(element)`,
`vel(element)`, `state(name)`, `power(element)` (`Re(V I*) / 2`), `zin(source)` (the impedance seen by a driven
source), `transfer(expr, source)` (`expr` divided by the drive amplitude), `configuration`, `floating`, `work`. Sampled
blocks and a pole at `f = 0` that the drive excites are refused. A deck's `.ac` runs in the deck's fixed switch states
with diodes off (`STATUS.md`: "AC of a netlist deck at an operating point").

`pwlsim.cq_capacitance(qv, v, kind='small')` gives the equivalent capacitance of a `q(v)` table: `'small'` incremental
`dq/dv`, `'charge'` `Q/v`, `'energy'` `2 E / v^2`. `pwlsim.fha_initial_state(sim, freq, drive, states=None,
replace=None, bias=None, dc=None)` returns `{state name: value}` for `steady_state(x0=...)` from a first-harmonic
solution; `dc` adds dc components that a phasor solution cannot give. The drive phase refers to the schedule's `t = 0`
(a bridge voltage `+V` on `(0, T/2)` has the fundamental `(4V/pi) sin(w t)`: drive amplitude `-4jV/pi`).

```python
ac = P.ac_analysis(c, np.array([100.0, 1e3, 5e3]), drive={"Vin": 1.0})   # series R, L, shunt C
ac.transfer("v(out)", "Vin"); ac.zin("Vin"); ac.power("R1")
x0 = P.fha_initial_state(sim, 1.0 / Tsw, {"Vin": -4j / math.pi})
```

```text
PASS transfer v(out)/Vin        0.871251416 (expected 0.871251416)
PASS ACResult              v(out) = [0.99842 0.87125 0.31831] V at [ 100. 1000. 5000.] Hz
PASS diode off: v(a)            0 (expected 0)
PASS diode on:  v(a)            0.8 (expected 0.8)
PASS cq_capacitance (small)     1e-10 (expected 1e-10)
PASS start from the FHA state   0.00830368472 (expected 0.00830368472)
```

(`examples/guide_ac.py`.)

## 11. The precision setting (`examples/guide_errors.py`)

`Simulator.precision` (constructor argument, attribute, or `PWLSIM_PRECISION`) selects the arithmetic of *stiff*
configurations (a configuration whose fast time constants make the binary64 matrix exponential lose digits of the
slow dynamics). The three values:

| Value | Behaviour | Use |
|---|---|---|
| `'required'` (default) | binary64 per configuration unless a computed criterion requires tables from the exact stamps or the precise flow (two binary64 words per number) | the right choice for every circuit; costs nothing where binary64 suffices |
| `'fast'` | binary64 for every configuration; the reported error is `eps |M|_1 h`; a warning names `precision='required'` when it exceeds the event tolerance (event times and the switching sequence may then be wrong) | only to measure the cost of the default on circuits that are not stiff, or when the warning is absent |
| `'full'` | the precise flow wherever the criterion says stiff, tables from the exact stamps everywhere else | a reference for the decisions of `'required'`; slower |

Any other value raises `InputError`. `res.info['stiffness']` is the relative error per base step of the propagated
state in the arithmetic used (at least machine epsilon) and a warning is issued above `1e-6` (`'fast'`: above
the event tolerance). The algorithms and the criteria are in `docs/reference.md`.

A charge-sharing circuit with a `1 nOhm` switch and a `0.1 nOhm` resistor between capacitors:

```python
sim = P.Simulator(c, 1e-3, {"g": [(0.5e-3, 1e-3)]}, precision="fast")      # 'required' or 'full' are exact
```

```text
PASS precision='required' v(C1) = 4.649865175 V (closed form 4.649865175 V), error per base step 2.2e-16, no warning
PASS precision='full'     v(C1) = 4.649865175 V (closed form 4.649865175 V), error per base step 2.2e-16, no warning
PASS precision='fast'     error per base step 1.3e-04, stiffness warning issued, v(C1) off the closed form by more than 1e-4 relative
```

The value under `'fast'` is different on the two backends (both are wrong by more than `1e-4`); `'required'` and `'full'`
agree on both backends.

## 12. Errors and refusals (`examples/guide_errors.py`)

All engine exceptions derive from `pwlsim.PWLError`. The tree:

```text
PWLError
  InputError (also ValueError)          invalid element, card, argument or setting
    QuasiPeriodicError                  periods without a common multiple
    LogicLoopError                      zero-delay loop in the logic network
  SingularConfigError                   a configuration has no unique solution
  ChatteringError                       too many events at one instant
    EventDensityError                   more state events per period than max_events_period
  ConsistencyError                      no consistent diode configuration at a state
    NonUniqueConfigError                the configuration at an instant is not decided
  ConvergenceError                      periodic steady state not found
    UnstableOrbitError                  no stable or neutral orbit found
    StructureError                      the discrete structure does not settle period to period
  SymmetryError                         the declared half-period symmetry does not hold
SweepFailure                            not an exception: placeholder result of a failed sweep point
```

| Exception | Raised when | Attributes | What the caller does |
|---|---|---|---|
| `InputError` | a bad element value, name, node, run argument, setting or card, before anything is solved: `R = -1`, a duplicate name, `T <= 0`, `precision='best'`, `x0` of the wrong length, `nper < 1`, `symmetry=True` without `set_symmetry`, a gate schedule for an unknown gate, an unknown output name in an expression, `t_end <= t0` | message `'<owner>: <parameter> = <value> <reason>'` | fix the input; `steady_state(homotopy=...)`, `continuation` and the autonomous retry re-raise it at once |
| `SingularConfigError` | the network equations of a configuration have no unique solution: two ideal voltage sources in parallel, a capacitor / voltage-source loop whose constraint cannot hold, a current-source cut-set, a floating node group | message names the elements | add the missing resistance or the ground path; a capacitor loop that carries a valid state constraint is reduced exactly instead |
| `QuasiPeriodicError` | the periods of the schedule and of the sources have no common multiple (`p / q`, `q <= 10000`, `1e-12`) | `ratios = [(source, period, best p/q, relative error)]` | `snap=True`, or a transient |
| `LogicLoopError` | a zero-delay logic loop | `nodes` (the names on the loop; a self-loop lists its node twice) | add a delay, a flip-flop or a latch |
| `EventDensityError` | more than `max_events_period` state events per period (or a clock with more edges than the limit) | `events`, `periods`, `limit`, `top = [((kind, element), count)]` | add loop damping or fewer breakpoints; raise the limit knowingly |
| `ChatteringError` | too many events at one instant, or a non-attractive sliding surface | message names the kind | change the model; see `STATUS.md` |
| `ConsistencyError`, `NonUniqueConfigError` | no consistent diode configuration at a state; a pair is consistent in both modes in an active network | `diodes`, `key`, `idx` | an active network with negative resistance at the instant: change the model |
| `ConvergenceError` | the periodic steady state is not found | `engine_errors`, `last_engine_error`, `subharmonic` (`k` when the transient approaches a period-`k` pattern: solve with `nper=k`) | try `homotopy`, a warm start, `nper`, a larger `max_transient` |
| `UnstableOrbitError` | no stable or neutral orbit within `max_transient` periods; or the autonomous solver reached an unstable orbit | `unstable` (orbits left or met: `mu_max`, `mu_top`, `x0`, ...), `periods`, `subharmonic`, `attractor` (`'drift'` or `'aperiodic'`) | `orbit='any'` returns the unstable orbit; `nper=k`; a transient is the analysis of an aperiodic attractor |
| `StructureError` | the gate vector, pending actions or trigger suppression do not repeat from period to period | `structures`, `cycle` | usually a subharmonic: `nper` |
| `SymmetryError` | the declared symmetry does not hold at this operating point | | `symmetry='fallback'` or re-declare |
| `ValueError` (plain) | an unknown backend name (`set_backend`, `Simulator(backend=...)`) | | one of `'auto'`, `'cpp'`, `'python'` |
| `PWLError` (plain) | an element name that does not exist in a sweep point, an expression in a control that is not linear (`unknown output`, at `Simulator` construction), a point that cannot be solved | | fix the model |

The solve fallbacks (`homotopy`) treat every failure class above except `InputError`, `SymmetryError` and
`EventDensityError` as a failed solve.

```text
PASS InputError            R1: R = -1.0 must be >= 0.0
PASS SingularConfigError   singular configuration [switches on: -; diodes on: -]: loop of voltage-defined...
PASS LogicLoopError        nodes on the loop: ['x', 'x']
PASS QuasiPeriodicError    source V: period 0.000810000066 s, best ratio 81/100, frequency error 8.2e-08
PASS snap=True             orbit of 0.081 s, snapped sources ['V']
PASS EventDensityError     limit 1, events seen 2
```

(`examples/guide_errors.py`.) The netlist layer has its own exceptions (section 13).


## 13. Netlists (`pwlx.netlist`)

`pwlx.netlist` reads a SPICE-style deck, flattens its hierarchy, runs one analysis on the engine and writes decks for
ngspice and SIMPLIS. The deck dialect is the one described here; it is not a copy of any tool's input language.

### 13.1 Calls

| Call | Returns |
|---|---|
| `parse(text, filename='<string>')` | an immutable syntax tree (`Document`) with file / line / column positions |
| `load(path)` | the same, with `.include` and `.lib "path" section` expanded relative to the including file |
| `elaborate(document, parameters=None)` | a checked, flat `Deck` for one parameter point (`parameters` overrides `.param` values) |
| `simulate(deck, nsamp=None)` | a `pwlsim.Result` (`.tran`, `.steady`) or `pwlsim.ACResult` (`.ac`); `nsamp` = uniform samples per reference period (default 1000 for `.steady`, 200 for `.tran`) |
| `measurements(deck, result)` | `{measure name: value}` of the deck's `.measure` cards for one time-domain result |
| `run(document, parameters=None, nsamp=None)` | list of `OperatingPoint(parameters, result, measures)` or `pwlsim.SweepFailure`, one per `.step` point, solved in the calling process |
| `sweep_points(document, parameters=None)` | iterator of the parameter dicts of the `.step` grid |
| `to_circuit(deck)` | a `pwlsim.Circuit` (every card except sensed switches); gate timing is in `deck.period`, `deck.gates` |
| `simulator(deck, **options)` | a configured `pwlsim.Simulator` (sensed switches, laws, blocks); `options` are `Simulator` arguments such as `precision=` |
| `write(value, period=None, gates=None, tran_stop=None)` | canonical deck text of a `Deck` or `Circuit`; a `Circuit` has no analysis, so give `tran_stop=` (and `period=`, `gates=` for steady states) |
| `write_ngspice(value, ..., tran_stop=None, clock_edge_fraction=2e-5, explicit_until=None)`, `write_simplis(value, ..., tran_stop=None, r_min=1e-6)` | deck text for the tool; nothing is launched |
| `write_frequency_decks(deck, writer)` | iterator of `(frequency, text)` for an arbitrary `.ac LIST` |
| `read_simplis(text, filename='<string>', strict=False)` | a `Deck` from standalone SIMPLIS text |
| `read_sxsch(path)`, `parse_sxsch(text)` | SIMetrix schematic documents (`SXDocument`) for inventory and conversion |
| `parse_expression(text)`, `evaluate(expr, lookup=None)` | the deck expression language on its own |

Exceptions (all `ValueError` subclasses of `NetlistError`, with `pos` = `file:line:column` and `message`):
`NetlistSyntaxError` (grammar), `ElaborationError` (parameter, device or analysis cannot be resolved; includes
`TopologyError`, a structural electrical error such as a voltage-source loop or a current-source cut-set, found in a
preflight of the flattened network) and `ExportError` (the target tool cannot represent the circuit or analysis).

### 13.2 The deck dialect

Files are UTF-8 (a BOM is allowed). One card per logical line. Blank lines and lines starting with `*` are comments;
outside double quotes `;` and `$` start a comment; a leading `+` continues the previous card. Names (letters, digits,
`_`, `.`, `:`) fold to lowercase; double-quoted names keep case and accept JSON escapes. Node `0` or `gnd` is ground.
`.title "text"` sets the title (the first card is not a title); `.end` ends the file.

**Numbers** are signed decimals with an optional exponent and one suffix (case-insensitive): `f p n u m k meg g t`
(`1M` is `0.001`, `1meg` is `1e6`). A unit tail (`10kOhm`) is an error. A numeric field can be a parameter name or an
expression in braces `{...}` with `+ - * / ^ **`, unary signs, parentheses, `pi`, `inf` (where a resistance may be
infinite) and the functions `abs sqrt exp ln log log10 sin cos tan asin acos atan atan2 floor ceil min max pow`
(radians). Nesting of expressions, parameter chains, subcircuits and includes is limited to depth 64.

**Elements** (first letter of the name; `p n` positive and negative terminal; current flows from `p` through the
element to `n`):

```text
Rname p n resistance                       Lname p n inductance [IC=current]
Cname p n capacitance [IC=voltage]         Kname Lfirst Lsecond coefficient
Vname p n [DC] value [AC magnitude [phase]]       Iname ... (same forms)
Vname p n PULSE(low high delay rise fall width period)      Vname p n SIN(offset amplitude frequency [delay [damping [phase]]])
Vname p n PWL(time value ...) [R=repeat] [TD=delay]          Vname p n EXP(v1 v2 riseDelay riseTau fallDelay fallTau)
Vname p n SFFM(offset amplitude carrierFreq modIndex signalFreq [delay [signalPhase [carrierPhase]]])
Vname p n AM(offset carrierAmp modAmp modFreq carrierFreq [delay [modPhase [carrierPhase]]])
Sname p n gate switchModel                 Sname p n controlPlus controlMinus switchModel
Wname p n senseVoltageSource currentSwitchModel
Dname anode cathode diodeModel [IC=charge]
Ename p n cp cn gain                       Gname p n cp cn transconductance
Fname p n senseVoltageSource gain          Hname p n senseVoltageSource transresistance
Ename p n POLY(k) c1p c1n ... p0 p1 ... pk       Fname p n POLY(k) sense1 ... p0 p1 ... pk
Ename p n VALUE={linear expression of V(node[,node]), I(source) and parameters}
Ename p n LAPLACE cp cn (numerator) (denominator)      Fname p n LAPLACE senseSource (num) (den)
Ename p n INTEG cp cn gain [IC=out] [LO=lower] [HI=upper]    Fname p n INTEG senseSource gain [...]
Ename p n SLEW cp cn rise fall [IC=out]    Fname p n SLEW senseSource rise fall [IC=out]
Xname pins... subcktName [PARAMS:] [key=value ...]
```

`G` and `H` accept every `E` and `F` form (`E`, `H` voltage output; `F`, `G` current output). `POLY` takes a constant and
first-order coefficients only; higher orders must be zero. `VALUE` accepts sums, differences, products with a
constant and divisions by a constant. `LAPLACE` is a proper rational function in descending powers of `s`, starting
from rest. `INTEG` with `LO` / `HI` is the clamped integrator; `SLEW` is the rate limiter (both core mode blocks).
`K` uses the first terminal of each inductor as its dot; mutual inductance is `k sqrt(L1 L2)`; pairs sharing a winding
form one group with a positive-definite matrix. A sensed current of `F`, `H`, `POLY` or `I()` must belong to a voltage
source, `E` or `H`. Waveform arguments may be separated by spaces or commas. `PULSE` width excludes rise and fall.
`SIN` phase in degrees, damping in 1/s. `PWL` times increase strictly; values are held outside; `R=` is one of the time
points before the last (the table from there repeats), `TD=` delays the table. `AC magnitude [phase]` (degrees) is the
peak phasor; a source with only `AC` has zero dc.

**Models and structure**

```text
.model name SW  (ron=.. roff=.. [vt=.. vh=.. init=..])     voltage-sensed or scheduled switch
.model name CSW (ron=.. roff=.. [it=.. ih=.. init=..])     current-sensed switch (W cards)
.model name D   (vf=.. ron=.. roff=.. [tau=..])            diode with optional charge recovery
.subckt name pins... [PARAMS: p=default ...]  ...  .ends [name]
.param key=expression [other=expression ...]
.include "relative/path"        .lib "relative/path" section        .lib section ... .endl [section]
.ic V(node)=value [I(inductor)=value ...]          (also VC(capacitor), Q(diode))
```

Model parentheses are optional; unlisted model parameters are errors. Sensed switches compare the sensed voltage or
current with `vt` / `it` plus or minus half the hysteresis `vh` / `ih` (default 0); `init` is the initial gate bit.
`Sname p n gate model` takes its state from a schedule or a bit. Subcircuits are defined at file level (before or
after use); an `X` card naming a registered device (`Xq c b e npn bf=50 vbe=.7 vbc=.5`) that the deck does not define
expands to the device's network. Instance names prefix internal nodes and branches with `name:`. An element `IC=` and a
`.ic` for the same state conflict (`ElaborationError`). A `.ic V(node)` contributes the node-voltage difference to each
incident capacitor.

**A cards: the discrete layer** (the card writes the bit named by the card; its inputs are gates, schedule bits or
bits of other cards; fields in the order nodes, bits, element, values, then `KEY=value`):

```text
Aname CLOCK period [offset [duty]]                      Aname COMP inp inn [VT=v] [VH=v] [INIT=0|1] [DELAY=s]
Aname ICOMP element [IT=i] [IH=i] [INIT=0|1] [DELAY=s]   Aname AND|OR|NAND|NOR|XOR|XNOR bit bit ... [DELAY=s] [INERTIAL=0|1]
Aname NOT|BUF bit [DELAY=s] [INERTIAL=0|1]               Aname MUX select in0 in1 [DELAY=s] [INERTIAL=0|1]
Aname LATCH set reset [DOMINANT=0|1] [INIT=0|1] [DELAY=s]
Aname DFF clk d [set reset]   JKFF clk j k [set reset]   TFF clk t [set reset]   SRFF clk s r [set reset]   [EDGE=1|2|3] [INIT=0|1] [DELAY=s]
Aname COUNTER clk nbits [MODULUS=m] [DOWN=0|1] [EDGE=1|2|3] [INIT=k]    Aname ONESHOT trigger width [EDGE=1|2|3] [RETRIGGER=0|1]
Aname LSRC p n bit vol voh [ROUT=r]
Aname ZOH inp inn out clk [EDGE=] [DELAY=s] [Y0=v]       Aname DTF inp inn out clk (numerator) (denominator) [EDGE=] [DELAY=s] [Y0=v]
Aname QUANT inp inn out clk step [LO=v] [HI=v] [OFFSET=v] [FLOOR=0|1] [EDGE=] [DELAY=s] [Y0=v]
Aname ADC inp inn out clk nbits lo hi [CODE=0|1] [EDGE=] [DELAY=s]
Aname PID inp inn out clk ts kp ki kd [LO=v] [HI=v] [AW=0|1|2] [KT=k] [FORM=0|1|2] [EDGE=] [DELAY=s] [Y0=v] [I0=v]
Aname RESET clk element [VALUE=v] [STATE=k] [EDGE=1|2|3]
```

`EDGE` is `1` rise, `2` fall, `3` both. `COMP` is 1 after `v(inp, inn)` rises through `VT + VH` and 0 after it falls
through `VT - VH`; `ICOMP` compares the current of any element. `DFF` and the other flip-flops read data at the left
limit of the edge; `set` and `reset` are asynchronous levels (reset first). A sampled block samples `v(inp, inn)` at
the active edges of `clk` and drives `out` (against ground). `PID`: `AW` 0 none, 1 clamp, 2 track; `FORM` 0 backward,
1 forward, 2 Tustin. `ADC`: code `floor((v - lo) / q)`, `q = (hi - lo) / 2^nbits`. `RESET` sets state `STATE` of the
`LAPLACE`, `INTEG` or `SLEW` block of an `E`, `F`, `G` or `H` card to `VALUE` at each active edge. A zero-delay logic
loop is refused (`LogicLoopError`; `ElaborationError` at the card).

**Analyses and measures** (one analysis per deck)

```text
.period seconds                          .pwl_gates gate 0|1       .pwl_gates gate (on off) [(on off) ...]
.tran stop                               .steady [HOLD]
.ac LIST f1 f2 ...    .ac LIN count start stop    .ac DEC pointsPerDecade start stop
.step PARAM name LIST v1 v2 ...    .step PARAM name LIN count first last    .step PARAM name LOG count first last
.measure name AVG|RMS|PEAK V(node)       .measure name CROSS|PERIOD V(node) level RISE|FALL [occurrence]
.measure name EFFICIENCY outputElement supplyingElement
```

Gate intervals are high at their start and low at their end, repeat modulo the period and may wrap. A transient with no
clock uses its stop time as the reference period; `.steady` needs `.period` (and every `.pwl_gates` gate must be used by
a switch: an unused schedule is an `ElaborationError`). `.ac` computes the fixed-configuration phasor response
(diodes off; a mode block, `SLEW` or `INTEG` with limits, is refused: a deck names no operating point). `.step` grids
include both endpoints, `LOG` is geometric; the first `.step` is the outermost loop; every point re-evaluates the
hierarchy and the analysis with its own parameters. Signals are `V(node)`, `V(p,n)`, `I(element)`, `VC(element)` (branch
voltage). `PEAK` is the largest signed value; `CROSS` the time of a directed crossing; `PERIOD` the time between
successive crossings of that direction; `EFFICIENCY` the absorbed output power over the delivered source power.
Measures use the whole recorded span and are exact (`AVG`, `RMS`, `EFFICIENCY`) or located inside the interval on the
exact solution (`CROSS`, `PERIOD`, `PEAK`). In a `.steady`, a periodic source (`PULSE`, undamped `SIN`, repeating
`PWL`, `AM`, `SFFM` with a rational ratio) is its repeating waveform; an aperiodic source (`EXP`, `PWL` without `R=`,
damped `SIN`) is refused unless the analysis is `.steady HOLD`, which holds it at its `t = 0` value (SIMPLIS POP
semantics). Incommensurate periods raise `QuasiPeriodicError`.

**Canonical form.** `.element kind "exact name" ...` separates the engine name from its kind and adds the native forms
`CQ p n (v q ...) [IC=v]`, `XF (p n turns) (p n turns) ...` and `K (Lname ...) (matrix entries ...)`. `write()` emits this
form so that a `Circuit` round-trips with its names, order, mutual values and initial conditions.

### 13.3 A tour (`examples/guide_netlist.py`)

```python
doc = N.parse(text)                    # syntax tree; no values evaluated
deck = N.elaborate(doc)                # one parameter point: a flat, checked Deck
res = N.simulate(deck)                 # a pwlsim.Result
m = N.measurements(deck, res)          # {measure name: value}
slow = N.simulate(N.elaborate(doc, {"c": 2e-6}))
points = N.run(N.parse(stepped_deck))  # one OperatingPoint(parameters, result, measures) per .step value
```

```text
PASS v(out) at 3 ms             4.75106466 (expected 4.75106466)
PASS measure PEAK               4.75106466 (expected 4.75106466)
PASS measure CROSS (1 tau)      0.001 (expected 0.001)
PASS elaborate(doc, {c: 2u})    3.8843492 (expected 3.8843492)
PASS vout at duty 0.250         2.90909091 (expected 2.90909091)
PASS vout at duty 0.375         4.36363636 (expected 4.36363636)
PASS vout at duty 0.500         5.81818182 (expected 5.81818182)
PASS AC deck                    5 frequencies, |v(out)| from 0.998032 to 0.157177
PASS E / LAPLACE cards          LAPLACE low-pass and VALUE gain at [ 100. 1000.] Hz
PASS comparator PWM v(out)      4.8 (expected 4.8)
PASS include: v(b)              0.909090909 (expected 0.909090909)
```

The decks are in the example file: an RC step with `PULSE`, `.tran` and three measures; a synchronous buck as a
subcircuit with `.step param duty list .25 .375 .5` and `EFFICIENCY`; an `.ac DEC` deck; `LAPLACE` and `VALUE`
sources; a comparator PWM built from a repeating `PWL` carrier, `COMP`, `NOT` and sensed switches; and a deck that
`.include`s a model file written to a temporary folder.

### 13.4 Writing decks

`write` (canonical), `write_ngspice` and `write_simplis` return text of one evaluated parameter point. They launch
nothing. A `Circuit` round-trips through `write` and `elaborate`; `to_circuit(deck)` gives it back.

```python
text = N.write(c, tran_stop=0.002)            # RC load with an initial voltage
deck = N.elaborate(N.parse(text))
print(N.write_ngspice(deck))
```

```text
* RC load
Vstep in 0 DC 5.0
R1 in out 1000.0
C1 out 0 1e-06 IC=1.0
.tran 1e-05 0.002 UIC
.end
```

What the writers do and refuse (a refusal is an `ExportError` with the card position):

| Target | Behaviour |
|---|---|
| ngspice | sources, `E F G H`, switches, pairwise `K`, ideal windings as coupled sources; `PULSE` with instantaneous edges and repeating `PWL` as a `PWL` with ramps of `clock_edge_fraction` times the period; `SIN` with a delay and phase, `AM`, `SFFM` with a delay or with an index above `fc/fm` as `B`-source formulas; `VALUE`, `POLY` as `B` sources; `LAPLACE`, `INTEG` as `s_xfer`; scheduled contacts switch where the gate ramp crosses one half; `CQ` as a native capacitor plus the charge form; **a `.steady` deck is refused without `tran_stop=`** ("ngspice has no matching POP card"); a recovery diode needs a finite positive `ron` |
| SIMPLIS | native devices, mutual `H`, `PWLC`, `VPWLR`, charge recovery and a POP clock; `EXP` as two non-falling `EXP` terms, `AM` as three sines, repeating `PWL` as a sawtooth-driven `VPWLR` (at most one instantaneous jump per period); `.steady HOLD` is written as it is; `ron = 0` is written as `r_min` (default `1e-6` ohm), `roff = inf` as `1e12` ohm, noted in comments; **`SFFM` is refused** (no FM source); **a nonzero value below `1e-99` is refused**; a sensed switch without hysteresis gets `HYSTWD = 1e-9 max(1, abs(threshold))` |
| both | an AC deck freezes the selected device states; a mode block (`SLEW`, `INTEG` with limits) with `.ac` is refused ("has no small-signal law"); an arbitrary `.ac LIST` is exported by iterating `write_frequency_decks`; a gate schedule that no card uses is an `ElaborationError` before the writer |

`read_simplis(text, strict=False)` rebuilds a `Deck` from standalone SIMPLIS text (node maps, R / L / C with IC,
`DC` / `PUL` / `PWL` / `SIN` sources, `E F G H`, `D`, `S` / `W`, pairwise `K`, `.PARAM`, `.TRAN`, `.AC`, `.POP`,
native `SW` / `VCSW` / `ICSW` / `D` models); with `strict=True` an unsupported card raises, otherwise it is skipped
and listed in a `UserWarning`. Acceptance of results against the tools is described in `tests/xval/README.md`.

```python
try:
    N.write_simplis(N.elaborate(N.parse("V1 a 0 SFFM(0 1 1k 2 100)\nR1 a 0 1\n.tran 1m")))
except N.ExportError as err:
    print(err)                   # <string>:1:1: v1: not representable in SIMPLIS: no frequency-modulated source ...
```

```text
PASS writers                    ngspice deck of 6 lines, SIMPLIS deck of 14 lines
PASS ngspice POP needs tran_stop <string>:4:1: ngspice has no matching POP card; choose tran_stop for a transient deck
PASS NetlistSyntaxError         <string>:1:7: expected number or parameter, found end of card
PASS ElaborationError           <string>:1:9: undefined parameter 'nope'
PASS NetlistSyntaxError         <string>:1:8: expected decimal number with a known suffix, found '10kOhm'
```

## 14. The analysis layer (`pwlx.analysis`, `examples/guide_analysis.py`)

`pwlx.analysis` runs the usual analyses in one call on a `pwlsim.Circuit` or `pwlsim.Simulator` (a `Circuit` is
wrapped in a `Simulator` with `period=` and `gates=` keywords; without a period one second is used for static
analyses). Results are wrappers: `AnalysisResult.raw` is the `pwlsim.Result`; attribute access is delegated, so
`avg`, `rms`, `wave`, `fourier`, `switching` and `balance` work on the wrapper. Measures are given as `{name: spec}`
where a spec is an expression string (read with `Result.avg`) or a callable of the result.

| Function (aliases) | What it does | Returns |
|---|---|---|
| `dc_operating_point` (`dc`, `operating_point`) | static point; with `branches=True` every explicit switch assignment is solved | `DCResult` (`solutions`, `gates`, `values`, `metadata['states']`; `.raw`, `.branch(i)`) |
| `dc_sweep` (`sweep_dc`) | DC transfer curve of an element value, forward and reverse | `DCSweepResult` (`forward_measurements`, `reverse_measurements` in sweep order, `hysteresis`) |
| `ac_analysis` (`ac`, `ac_dc`, `linear_ac`, `dc_ac`) | phasors at the dc operating point | `ACResult` with `transfer`, `magnitude`, `phase`, `bode`, `impedance`, `poles`, `zeros` |
| `periodic` (`pop`, `steady_state`) | periodic operating point of a driven or autonomous circuit | `AnalysisResult` (`scalars`, `waveforms`, `raw`) |
| `autonomous` | free-running orbit on a section trigger | `AnalysisResult` |
| `transient` (`transient_analysis`) | transient from a state | `AnalysisResult` |
| `quasiperiodic` (`quasi_periodic`) | long transient with several clocks and the expected beat | `AnalysisResult` |
| `time_fra` | frequency response measured by held-sample injection into the time domain | `AnalysisResult` over `FRAResult` (`gain`, `details`) |
| `small_signal`, `ac_periodic` | the exact LPTV model around an orbit | `AnalysisResult` |

Waveform measures (`average`, `rms`, `peak_to_peak`, `crossings`, `rise_time`, `settling_time`, `thd`, `fft`, ...) work on
*sampled* data (a `Result`, an `AnalysisResult`, a `RunResult`, `(t, y)` or a mapping) and call a general
`measure(data, operation, ...)`; they are not the exact `Result` methods. Converter helpers: `steady_state_report`
(efficiency, losses, ripple, stress, switching, balance), `line_step`, `line_ramp`, `load_step`, `load_release`,
`short_circuit`, `startup`, `shutdown`, `long_transient` and `restart_from_snapshot` / `Snapshot` (continued runs that
change an element value between pieces), `transient_from_orbit`, `loop_gain`, `control_to_output`, `line_to_output`,
`input_impedance`, `output_impedance`, `middlebrook_check`, `multi_tone`, `averaged_model`. Parameter studies:
`multi_step(analyse, cases)` and `monte_carlo(analyse, parameters, n)`. Test plans: `parse_plan` and `run_plan` take rows
`name | analysis | measure | limit | key=value ...` (limits: a number, `[low, high]`, a dict with `min` / `max` /
`equals`, JSON, or a comparison such as `0.9 <= x <= 1.1`; a limit that is none of these fails the row; text limits are
parsed, never executed) and return a `PlanResult` (`rows`, `passed`, `failed`, `text()`, `csv()`).

```python
r = A.periodic(c, period=T, gates=GATES, measures={"vout": "v(out)"}, outputs=["v(out)"])
rep = A.steady_state_report(r.raw, expressions=["v(out)"], input_port="Vin", output_port="RL")
step = A.load_step(c, "RL", 4.0, 2.0, 2e-3, period=T, gates=GATES)
```

```text
PASS operating point v(b)       0.709290709 (expected 0.709290709)
PASS dc_sweep at V1 = 5         0.704295704 (expected 0.704295704)
PASS AC gain at 1 kHz [dB]      -16.0722353 (expected -16.0722353)
PASS AC pole [Hz]               -159.154943 (expected -159.154943)
PASS periodic v(out)            4.78802993 (expected 4.78802993)
PASS steady_state_report        efficiency 0.99746, ripple v(out) 0.1451 V, losses {'Sh': 0.00585, 'Sl': 0.00876, 'RL': 5.732} W
PASS load step settles          4.74576607 (expected 4.74576607)
PASS time_fra                   measured by injection into the time domain, within 1e-6 of 1/(1 + j w tau)
PASS run_plan                   2 rows, 1 passed: not x > 4.79
```

Points to know: a deck passed to `dc_operating_point`, `transient`, `periodic` or `ac_analysis` runs through
`pwlx.netlist` and most keyword arguments are ignored; `dc_sweep` and `time_fra` do not take a deck.
`dc_operating_point` refuses a gate schedule with edges (a PWM gate has no static point). `time_fra` uses at least 8
samples per cycle. Details of every parameter and return value are in `api.md`.

## 15. Small signal, loop gain and stability (`pwlx.smallsignal`)

The input is an *orbit*: a `Result` of `steady_state` (or of `steady_state_autonomous`, passing the same `section`).
The model includes the interval dynamics, the perturbation of switching instants and both sides of a discontinuous
output; times are seconds, input frequencies hertz.

- `floquet(orbit, section=None)` returns a `Stability`: the multipliers, the principal exponents `[1/s]`, the spectral
  radius, the radial margin `1 - max|lambda|` and the decay rate `-log(max|lambda|) / T`. `stability(matrix, period)`
  analyses a one-period map matrix that you supply; `boundaries(parameters, evaluate)` tracks transverse modes across a
  strictly increasing parameter grid and refines the unit-circle crossings (Neimark-Sacker, period doubling,
  saddle-node); `saddle_node(orbit, parameter)` refines a fold; `stability_sensitivity` and `margin_sensitivity`
  differentiate multipliers and margins.
- `linearize(orbit, inputs, outputs)` returns a `PeriodicModel`. `inputs` maps a label to a port (or a tuple of ports):
  `Source(name)` (one unit added to an independent `V` or `I`), `Threshold(name)` (a comparator level), `Edge(phase,
  seconds_per_unit)` (scheduled edges at a clock phase moved later; at a trailing edge use `T` for a unit change of duty),
  `Frequency()` (clock frequency, `+1 Hz`), `Register(name)` (a unit added to a held register, for example `'d.y0'`).
  `outputs` maps a label to an engine expression (`'v(out)'`, `{'Vg.i': -1.0}`).
- `model.transfer(input, output, f)` is the complex frequency response at `f` [Hz] (array in, array out);
  `response(f)` returns matrices (output, input as the last axes); `sidebands(f, orders)` the components at
  `f + k / T`; `real_tone(f, phasors, orders)` the response to a real tone; `loop_gain(Injection(...), f)`,
  `impedance(f, injection=, voltage=, current=)`, `margins(point, f)`, `with_loop(point, f)`,
  `general_feedback(point, drive, output, f)`; `sampled()` and `z_response(z)` give the sampled-data (`ZOH`) view.
  `Injection(input, returned, driven, kind='voltage')` is a loop-breaking probe: the voltage return ratio is
  `-V_returned / V_driven`, the current ratio `I_returned / I_driven`. `DualInjection(voltage, current)` combines a
  series voltage probe and a shunt current probe with loading in place. `bode(h)` returns `(db, phase_deg)`.
- Digital loops: `Register` inputs and `model.digital_loop_gain(injection, f)`; a quantizer has zero gain inside a
  step; `OneSidedWriteError` is raised when a write sits on a decision level or a PID output on its limit.
  `RestingPairError` and `ModeBlockError` are raised when a complementarity pair or a mode block rests on its border over a
  piece (the derivative is one-sided).

`examples/guide_small_signal.py` closes a voltage loop (a proportional controller on a PWM buck) and compares the exact
loop gain and the closed-loop line-to-output transfer with the averaged model; `examples/buck_small_signal.py` does
the open loop with `Edge` for duty.

```python
orbit = P.Simulator(plant(), T, {}).steady_state()
model = linearize(orbit, {"probe": Source("Vi"), "line": Source("Vin")}, {"out": "v(out)", "sense": "v(sense)"})
loop = model.loop_gain(Injection("probe", returned="out", driven="sense"), f)   # f in Hz
audio = model.transfer("line", "out", f)
```

```text
PASS closed-loop orbit          largest Floquet multiplier 0.8825, mean output 4.8015 V
PASS loop_gain                  loop gain at [  50.  200. 1000.] Hz agrees with K Vin H(s) within 2.3e-03 relative
PASS transfer                   closed-loop v(out) / Vin within 1.7e-03 of D H / (1 + T)
```

(The probe is a zero-dc voltage source `Vi` in series with the sensed node; the plant is a buck with a comparator PWM.
The deviation of 0.2 percent from the averaged model is the exact model's, not an error of the engine.)
The theory and further worked circuits (peak-current subharmonic, frequency-controlled LLC, digital buck) are in
`src/pwlx/smallsignal/README.md` and `THEORY.md`.

## 16. Device and control libraries (`examples/guide_library.py`)

`pwlx.devices` holds registered piecewise-linear devices and helpers that add elements to a `Circuit`.
`DEVICES` is the registry (35 kinds), `describe(kind=None)` prints the pins and the parameters with unit, default and
meaning, `add_device(circuit, kind, name, *pins, **params)` adds a device (a missing required parameter or a wrong pin
count raises `InputError`), `diode_count(kind, **params)` and `subcircuit_text(kind, params)` give the diode count and
the equivalent deck text. Helper families: passives with parasitics (`add_capacitor`, `add_inductor`, `add_pcb_loop`,
`add_resistor_network`, `add_winding_capacitances`, `ceramic_curve`, `loop_inductance`), diodes and stacks (`add_diode`,
`add_stack`, `DiodeLaw`, `diode_energy`, sharing functions), switching (`add_mosfet`, `Channel`, `MillerGate`,
`hard_switching_cycle`, `resonant_transition`, `zvs_energy`, `node_charge`), magnetics (`add_transformer`,
`add_saturating_inductor`, `add_hysteresis`, `add_stop_loop`, `add_coupled`, `fit_bh`, `fit_winding_matrix`,
`leakage_matrix`), recovery (`fit_recovery`, `snap_recovery`, `step_recovery`), ESR (`add_esr_ladder`, `fit_esr`), fitting
(`fit_qv`, `fit_cv`, errors) and records (`read_parameters`, `capacitor_parameters`, `rectifier_parameters`,
`mosfet_parameters`, `magnetic_curve`, `magnetic_loop`). `add_device` of the kinds `clampint` and `ratelimiter` raises
`AttributeError` (use `Circuit.Integrator(lower=, upper=)` and `Circuit.RateLimiter`).

`pwlx.control` adds control laws to a circuit and returns the names they create (a readout expression, a gate
schedule inside a `GateControl`, or a bit). Families: readouts (`reference`, `divider`, `linear`, `error_amplifier`,
`finite_error_amplifier`, `feedforward`, `current_sense`, `lowpass`, `clamp`, `soft_reference`, `track_hold`);
compensators (`Compensator`, `compensate`, `compensator_block`); carriers (`ramp_source`, `Carrier`); modulators
(`voltage_pwm`, `current_mode`, `average_current_pwm`, `hysteresis`, `constant_time`, `phase_shift_bridge`,
`voltage_oscillator`, `synchronous_rectifier`, `guarded_voltage_pwm`, `guarded_current_mode`, `line_feedforward_pwm`,
`sampled_pwm`, `phase_oscillator`, `sampled_phase_bridge`); protection (`hiccup`, `burst_enable`); bits and gates
(`gate_outputs`, `edge_set`, `GateControl`, `Crossing`, `combine`, `sawtooth`, `triangle`, `phase_delay`); and
`transient_steps(sim, steps, start=None, nsamp=...)`, which applies element changes at given instants and keeps the
continuous state, configuration, gate bits, pending actions and trigger suppression across each step. A
schedule-kind law returns a `GateControl`; build the simulator with `GateControl.simulator(ckt, T)`.
`pwlx.control.examples` has worked circuits (`voltage_buck`, `peak_boost`, `cot_buck`).

```python
add_device(c, "opamp", "U1", "0", "m", "o", "0", gain=1e5, vol=-12.0, voh=12.0)    # pins (inp, inn, out, ref)
sim = voltage_buck()                       # 12 V in, 5 V reference, 4 ohm, 100 kHz, type-III loop
op = sim.steady_state(tol=1e-11)
step, = transient_steps(sim, [(30 * sim.T, {"step": 0.1})], start=op, nsamp=1)
orbit = cot_buck(1.7).steady_state_autonomous("timer.start", tol=1e-11)
```

```text
PASS DEVICES                    35 registered device kinds, e.g. bidirectional_switch, bridge, bridge3, clampint, comparator, darlington
PASS opamp closed-loop gain     -9.99890012 (expected -9.99890012)
PASS missing parameter          opamp U2: parameter vol (V) is required: lowest output level (relative to ref)
PASS regulated mean output      5 (expected 5)
PASS transient_steps            30 clock samples over the step; the lowest is 4.9251 V
PASS COT period                 7.15171727e-06 (expected 7.15171727e-06)
PASS COT frequency              switching frequency 139.827 kHz
```

## 17. Parameter sweeps and statistics (`examples/guide_sweep_stats.py`)

**Engine pool.** `pwlsim.sweep(build, points, workers=2, solve=None, measure=None, groups=None, warm=True,
chunk=None, info=False, start_method='spawn', mode='process')` solves many points of one circuit, keeping one
`Simulator` (one configuration cache) per worker. `build()` returns the `Simulator`; a point is a dict
`{element: value, 'T': period, 'gates': schedule, 'kw': steady_state keyword arguments}`, absolute with respect
to the circuit `build` returned (elements changed by an earlier point and not listed are restored first); points of
a chain are warm started from the previous one. `measure(result, point)` returns the stored dict. A failed point is a
`pwlsim.SweepFailure` (falsy; `index`, `point`, `error`, `message`, `traceback`). `workers=1` runs in the calling
process; `mode='process'` spawns workers (functions must be importable; guard the entry point), `'thread'` shares one C++
cache, `'auto'` picks. `SweepPool` is the reusable form (`map`, `close`).

**Range studies.** `pwlx.sweep` gives parameter spaces and standard studies: `Parameter(name, value, kind, unit,
range, values, points, scale, distribution, tolerance, ...)`, `ParameterSpace([...], coupled=...)`, a solver
`solve(point)` returning `{'result':..., 'quantities': {...}}`, and `sweep_1d` (band against tolerance), `map_2d`,
`monte_carlo`, `sensitivity`, `corner_search`, `track_limit`, `optimize`, `small_signal_sweep`, `text_report`;
`SweepRunner` with `ContinuationPolicy` (warm starts, mode-boundary bracketing), `ResultStore` (SQLite; resume and
CSV export), `run_sweep`, `order_points`, `run_lanes`.

**Statistics.** `pwlx.stats` takes a `Parameters` object (names, nominal values, units, optional netlist bindings), a
builder that returns a `Simulator` for a dict of absolute values, and named measures (`Result -> number`):
`PeriodicModel(parameters, build, measures)`; `sensitivities(model)` (first derivatives of the state and the measures by
the fixed-point tangent, with the saltation of events), `curvatures`, `propagate` (mean, covariance, shares and an
interval of a quadratic surrogate under `Tolerances` of `Uniform`, `Normal`, `TruncatedNormal`, `Discrete` drivers),
`sample_design` (`'mc'`, `'sobol'`, `'halton'`, `'latin'`), `evaluate_samples` (warm-started solves in input order with
per-row failures), `monitor_iid`, `wilson`, `bootstrap_quantile`, `importance_normal`, `corner_extrema`, `box_extrema`,
`sweep_periodic`, `factorial`, `fit_surface`, `continue_periodic`, `tune_periodic`.

```python
results = P.sweep(build_buck, [{"RL": r} for r in (8.0, 4.0, 2.0, 1.0)], workers=1, measure=measure_vout)
band = sweep_1d(space, "r", solve=solve, quantity="vout", tolerance_space=space, tolerance_points=2)
mc = monte_carlo(space, 16, solve=solve, quantity="vout", seed=3)
s = sensitivities(model)                               # s.dvalue[i, j] = d measure_i / d parameter_j
budget = propagate(s.point, s.value, s.dvalue, Tolerances([Uniform(2.97, 3.03), Uniform(499.9, 500.1)]))
```

```text
PASS RL = 8: v(out)             4.8 (expected 4.8)
PASS failed point               PWLError: sweep point: unknown element 'nope'
PASS sweep_1d                   r = [ 500. 1000. 1500. 2000.] ohm gives v(out) = [6.666667 5.       4.       3.333333] V
PASS monte_carlo                16 points, all inside the declared distribution [900, 1100]: True
PASS d iavg / dR                -0.493333333 (expected -0.493333333)
PASS linear std of iavg         0.00854478398 (expected 0.00854478398)
```

## 18. Performance

What costs time, in order:

1. **Building configurations.** The first call builds, for every configuration (switch and diode state) met, its
   reduced network, its exponentials (about `(2 L + 64 + ...) N^2` doubles per configuration, 0.5 to 2 MB at 20 to 35
   states) and its factorizations. The count is `sim.stats['n_alg']`; `sim.cache_stats()` reports residency and
   budgets (the fields differ between backends in what they count; use `stats['n_alg']` for the number built).
2. **Events.** Each event costs an exact event search on the matrix exponentials: about 0.5 ms for event-dense circuits.
   `len(Result.events)` counts them; `info['events_per_period']` is the number of state events per period.
3. **Records.** `nsamp` samples cost time and memory (`record=False` skips the record; `record='lazy'` defers the exact
   integrals of a transient). A `Result` keeps its circuit, pieces, samples and a reference to the `Simulator`; extract
   the numbers you need (`res.wave(...)`) and drop the `Result`.
4. **Cold starts.** A cold `steady_state` runs `n_init` plain periods and then iterates; a warm start from the previous
   orbit usually converges in one iteration.

Reuse one `Simulator` per circuit structure and change only values: a changed `V` / `I` source value or a controlled
source offset keeps every cache; any passive, switch or diode change rebuilds the configurations at the next call
(`examples/guide_performance.py`):

```text
PASS cold solve                 first solve builds 2 configurations (switch states)
PASS source value kept the caches a changed source value built no configuration (2 in total)
PASS passive value rebuilt      configurations built so far: 4
PASS counters                   configurations resident 2, no backend fallback
```

Memory: the budgets are `cache_mb` (default 384, the C++ backend caps its propagator cache at `cpp_cache_mb` = 192) and
`alg_mb` (256); a cache smaller than one orbit's configurations thrashes. Plan up to about 1 GB per process. Set the BLAS
thread variables to 1 first (section 2). Release a finished circuit with `sim.clear_cache()` (results stay valid).
`pwlsim.sweep` shares the cache between the points of a worker. The C++ backend is faster; the Python backend is the
reference for debugging and gives the same discrete outcomes.

The benchmark tool `tools/bench.py` (from the source tree root) runs transients and steady states of the main circuit
classes on both backends and reports process CPU time and work counts (`runs`, `events`, `configs`, `propagators`,
`newton`, `periods`, `local`, `classify`): `python -B -m tools.bench list` lists the cases (buck / boost in CCM and DCM,
peak-current control with and without sliding, resonant LCC / LLC, multipliers, stiff doublers, a sampled PI loop,
segment elements, AC ladders, autonomous and continuation ladders); `run --backend both --out file.jsonl` runs them;
`gate` compares the counts with `tools/bench_baseline.json`; `pair --a <tree> --b <tree> --pairs 6 --core 3` compares two
engines.

## 19. Environment switches that a caller meets

Read when `pwlsim` is imported unless said otherwise. `PWLSIM_BACKEND`, `PWLX_NATIVE` (backend), `PWLSIM_PRECISION`
(section 11), `PWLSIM_EXTRAS` and `PWLSIM_EXACT_PEAKS` / `PWLSIM_REFINE_MOMENTS` / `PWLSIM_REFINE_SAMPLES` (section 9.4),
`PWLSIM_CACHE_MB`, `PWLSIM_CPP_CACHE_MB`, `PWLSIM_ALG_MB` (memory budgets), `PWLSIM_MAX_EVENTS_PERIOD` (default 20000,
`0` = no limit), `PWLSIM_REC_STEPS_MAX`, `PWLSIM_PIECE_STEPS_FULL`, `PWLSIM_BLAS_LIB`, `PWLSIM_CORE_LIB`,
`PWLSIM_TOOLS_CONFIG` and `NGSPICE_EXE`, `SIMPLIS_EXE`, `PLECS_RPC`, `PLECS_SERVER_EXE` (locations of external tools,
`pwlx.toolpaths`). The opt-in switches that change only how a result is computed (`PWLSIM_STORAGE`,
`PWLSIM_CANONICAL_PEAKS`, `PWLSIM_EVENT_SEARCH`, `PWLSIM_BLOCKS`, `PWLSIM_LAZY_RECORD`, `PWLSIM_TRACK_GATE_EDITS`,
`PWLSIM_CHECK_D1C`, `PWLSIM_CREEP*`) are tabulated in `README.md`. Module-level values `pwlsim.TOL_EVENT_ABS`
(`1e-12` s) and `pwlsim.TOL_EVENT_REL` (`1e-9`) may be assigned and take effect at the next solve; `pwlsim.INF`,
`PACKAGE_VERSION`, `PWLSIM_VERSION` and `BLAS_INFO` cannot be assigned (`AttributeError`).
