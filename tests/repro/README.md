# Reproducers of open items

Scripts that show an open item of `STATUS.md` on the engine under test, each next to a reference that uses no engine
code. They are not part of the suites: they print values and do not assert, so the same command measures a fix.

Run from the source tree root, one BLAS thread, like the suites (`--engine` does not apply; the engine is the
importable pwlsim, so put another tree's `src` and root first on `PYTHONPATH` to measure it):

~~~sh
python -B -m tests.repro.near_ideal            # every case; or: sweep small_resistor short_clamp pump threshold clamp
~~~

| file | content |
|---|---|
| `near_ideal.py` | circuits whose diode / switch / plain resistance goes to zero: accuracy against the exact solution |
| `mp_reference.py` | the reference: exact piecewise solution of a small network in 50 digits (mpmath), events by bisection, charges and energies in closed form |
| `circuits.py` | the circuits as element tuples of `mp_reference` |
| `runner.py` | one circuit on the engine and on the reference; rescaling of time, volts and amps (`scale`) |

## `near_ideal` on this head (both backends)

| case | circuit | result |
|---|---|---|
| `sweep` | C1 (10 V) closes through a switch (r) onto Cb; two diodes (r, 3 r) to two loaded capacitors | wrong, growing as r falls: worst capacitor voltage error at T, of 10 V: 8e-9 (2e-8 C++) at r = 1e-6, 2e-6 at 1e-8, 3e-5 at 1e-9, 3e-4 at 1e-10, 2e-3 .. 3e-3 at 1e-11, 4e-2 .. 5e-2 at 1e-12; about ten times `info['stiffness']` |
| `small_resistor` | a 1e-10 .. 1e-11 ohm plain resistor between two capacitors, 10 kohm load | wrong: 5e-4 .. 4.5e-3 against the closed form |
| `short_clamp` | a clamp diode 0.1 % below an overshoot that exists only during the fast transient | wrong: clamp charge 0 against 2.5234e-10 C, state error 3e-5 .. 4.5e-5 |
| `pump` | the two-diode circuit fed from a source, r = 1e-9, periodic steady state | fails: EventDensityError (diodes switching on and off) |
| `threshold` | the `sweep` circuit at r = 1e-6, event tolerance 1e-11 .. 1e-10 | right: 8e-9 (2e-8 C++) at every tolerance |
| `clamp` | the clamp diode 3 % and 0.3 % below the overshoot peak | right: clamp charge equals the reference |

The same item in the suites: `tests/regression/test_solver.py` P1 (`python -B -c "from tests.regression import
test_solver as t; t.test_p1_precision()"`, backend by `PWLSIM_BACKEND`) stops at R = 3.16e-6 with 17 (C++) / 18
(Python) events against the 16 of the R = 0 orbit.

Circuits of the suites that are right on this head and sit next to this item: the "small normalized circuits" case of
`tests/regression/test_resonant.py`, the V_F sweep N4 of `tests/regression/test_near_ideal.py`,
`tests/devices/test_adversarial_extremes.py`, and the bench case `hysteretic_autonomous`
(`python -B -m tests.tools.test_bench_gate`).
