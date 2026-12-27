# Near-ideal circuits: reference cases

Run from the repository root with one BLAS thread. The script prints measurements for the Python and C++ backends.
The regression checks compare states, switching order and times, instantaneous currents, peaks, charge and energy
to the reference. A uniform sample at switch closure reads the right limit, even if another event occurs within
one unit in the last place of the absolute clock.

~~~sh
python -B -m tests.repro.near_ideal
python -B -m tests.core.test_near_ideal_finite
~~~

| Case | Circuit and independent reference |
|---|---|
| `sweep` | A 10 V capacitor shares charge through a switch of resistance r and two diodes of resistance r and 3r. The seven values of r span 1e-6 to 1e-12 ohm. After the switch closes, the diodes turn on in order D1, D2, turn off in order D1, D2, and D1 turns on again. |
| `small_resistor` | A finite plain resistor connects two capacitors. The regression checks the finite-resistance solution. The printed comparison is the limiting voltage after charge sharing and load decay. |
| `short_clamp` | A clamp lies 0.1% below the voltage maximum during the fast transient. Integrating the finite conducting interval gives 2.523398923e-10 C. |
| `pump` | A 10 V source charges the two-diode network through 1 kohm. At r = 1e-9 ohm the finite-resistance period map gives a mean v(c1) of 2.48895030584 V from the load's charge per period. |
| `threshold` | The two-diode circuit at r = 1e-6 ohm, over event tolerances from 1e-11 to 1e-10 s. |
| `clamp` | The clamp is 3% or 0.3% below the overshoot peak. Its charge is obtained by integrating its forward current between the two crossings. |
| `noise` | Each near-ideal circuit of this file and of `tests/core/test_near_ideal_finite.py`, and the P1 doubler orbit at ESR 0 .. 1e-8 ohm, is run from its start and from four starts moved by four times the error the run reports (`info['stiffness']`) with random signs, both backends: the switching sequence must not change (a crossing of a stiff configuration on tables from the exact stamps is tested for a contact with the Lie fields of its pair replay). |
| `floquet` | The largest Floquet multiplier of the P1 doubler orbit for an ESR of 1e-4 to 1e-8 ohm, against mu(0) plus the ESR law b R (b from 0.2 to 0.025 ohm): within 1e-10 of the law on both backends. |

`circuits.py` defines the circuits. `mp_reference.py` solves the switched network at 50-digit precision,
locates crossings by bisection, and integrates modal products in closed form. `runner.py` supplies the engine
adapter and the changes of time, voltage and current units. Individual cases can be named on the command line.

The converter-scale check P1 in `tests/regression/test_solver.py` compares the steady-state switching sequence
over an ESR sweep with the 16 events of the zero-ESR orbit. Select the backend with `PWLSIM_BACKEND`.

~~~sh
python -B -c "from tests.regression import test_solver as t; t.test_p1_precision()"
~~~

# Grazing touch of a clamp

`python -B -m tests.repro.grazing_clamp` runs an LC tank whose voltage peak touches an ideal clamp at V0 (closed form: the
diode never conducts) for 6 inductances, 5 capacitances and 1 to 5 periods on both backends and prints the runs in which
the diode turns on at a touch, and the plain tank's end-state deviation from V0 per period (the side of the clamp the
rounding puts each peak on).  Open item in `STATUS.md` (grazing touch of a clamp).

# Runs cut at an instant

`python -B -m tests.repro.run_cuts` compares an uncut run with one that is cut and goes on from its `end_state`, on both
backends, for a source that touches the threshold of two triggers at a corner and for a diode left beside its threshold.  Open
item in `STATUS.md` (runs cut at an instant).

# Rectifier grounded through a large resistance

`python -B -m tests.repro.floating_bridge` runs a diode bridge on a floating source whose only path to ground is 1e10, 1e9, 1e8
or 1e6 Ohm on both backends and prints the deviation of its current from the closed form, or the refusal.  Open item in
`STATUS.md` (rectifier grounded only through a large resistance).
