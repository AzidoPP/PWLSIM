# Analytic validation for the piecewise-linear circuit engine

Each case builds a circuit, evaluates public `pwlsim` methods and compares physical observables with an independently derived reference. The suite covers transients, switched and resonant converters, events, autonomous oscillators, periodic maps, the results layer and numerical robustness. [Derivations](THEORY.md). `run_all.py --table <file>` writes the measured verification table (reference, tolerance, worst error, time per case).

The fast defect witnesses take an arbitrary engine library. Each prints its independent physical target, the measured values or exception, and a FIXED, DEFECT or OTHER verdict. [Witnesses](witness/README.md) · [Acceptance at conditioned limits](witness/ASSUMPTIONS.md)

Run from the repository root with the project interpreter. Set `OMP_NUM_THREADS`, `MKL_NUM_THREADS` and `OPENBLAS_NUM_THREADS` to `1`, and point `TMP` and `TEMP` to a local scratch directory. The commands below use `python` to denote that interpreter. All tests run sequentially in one process.

```console
python -B -m tests.analytic.run_all --list
python -B -m tests.analytic.run_all --group periodic
python -B -m tests.analytic.run_all --engine <other source tree> --case periodic/delayed-action-seeded --details
python -B -m tests.analytic.run_all --repeat 3 --table tmp/analytic-suite.md
```

An individual group file runs directly and accepts the same options. `--case group/name` selects one circuit, `--details` prints the obtained value, reference and physical scale per observable, and `--trace` includes exception tracebacks. Any out-of-tolerance measurement or unexpected exception gives exit status 1. The table retains those cases and their failure details.

## 1. Check charge and dissipation in an RC step

A 2.75 V step charges 0.017 F through 3.5 Ω for $3.75RC$. The expected charge is $CE(1-e^{-3.75})=0.0456505453812$ C. Integrating $R i^2$ gives $CE^2(1-e^{-7.5})/2=0.0642456970453$ J. The test also checks the voltage waveform, cumulative integral, RMS and capacitor energy.

```console
python -B -m tests.analytic.linear --case linear/rc-step --details
```

## 2. Check the periodic orbit of an ideal buck

An 8 V buck operates at duty 0.375 with a 0.42 H winding, a 0.13 F capacitor and a 4 Ω load. The mean output is 3 V. The two interval maps predict 0.46943688 A and 2.98747302 V at switch closure. The test checks those starting states, both waveforms, terminal ripple, all branch RMS currents and efficiency. The unreduced formulation supports the physical freewheel commutation on this circuit.

```console
python -B -m tests.analytic.switched --case switched/buck-ccm-ideal-unreduced --details
```

With the package installed, the independent fixed point is also available directly:

```python
from pwlx.analytic.converters import OperatingPoint, ccm_intervals
from pwlx.analytic.reference import fixed_point

intervals, branch_rows = ccm_intervals("buck", OperatingPoint())
initial_state, monodromy = fixed_point(intervals)
```

## 3. Check a small branch signal on a DC bias

The same RC law makes a sensitive check of a small signal riding on a DC bias. With a 1 V source, 1 Ω and 0.5 F initially charged to $1-2^{-32}$ V, the expected resistor energy over 1 s is $1.33043039626\times10^{-20}$ J. The normalized circuit expresses the same resistor drop in units of $2^{-32}$ V and recovers the physical energy after rescaling.

```console
python -B -m tests.analytic.run_all --case linear/biased-rc-drop-2pow-32 --case linear/rc-branch-normalized-32 --details
```

The two circuits share one fixed tolerance. [Small-signal derivation](THEORY.md#source-forcing-and-small-branch-signals)

## Find a circuit

| Group file | Reference families |
|---|---|
| [linear.py](../../../tests/analytic/linear.py) | Exponentials, repeated poles, driven sources, ladders, coupling, stiff modes and exact moments |
| [switched.py](../../../tests/analytic/switched.py) | CCM/DCM, magnetic reset, finite output filters, diode angles, doublers and multipliers |
| [resonant.py](../../../tests/analytic/resonant.py) | SRC/PRC, LLC mode boundaries, Class E, finite-capacitance ZVS, PSFB and DAB |
| [events.py](../../../tests/analytic/events.py) | Coincident edges, grazing, sliding, charge and flux jumps, PWL charge and diode recovery |
| [autonomous.py](../../../tests/analytic/autonomous.py) | Hysteretic buck, delayed relaxation, self-oscillation and physical startup basins |
| [periodic.py](../../../tests/analytic/periodic.py) | Jacobians, saltation, Floquet multipliers, subharmonics, symmetry and continuation |
| [results.py](../../../tests/analytic/results.py) | Fourier coefficients, THD, extrema, RMS and AC phasors |
| [robustness.py](../../../tests/analytic/robustness.py) | Unit scaling, permutations, tangencies, absolute clock origins and long propagation |
