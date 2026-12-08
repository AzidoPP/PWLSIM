# Defect witnesses

The 27 public-API witnesses take a few seconds in one Python process. Each reduces one engine mechanism (event resolution, commutation, moments, guards, recovery, AC) to a circuit with an independent physical target. [Acceptance at conditioned limits](ASSUMPTIONS.md)

From the source tree root, with `TMP` and `TEMP` set to its `tmp` folder:

```console
python -B -m tests.witness.run_all
python -B -m tests.witness.run_all --engine <other source tree>
python -B -m tests.witness.run_all --case freewheel-A --json tmp/freewheel.json
```

The target directory supplies only the engine and its own dependencies. The script supplies the fixtures, oracles and tolerances and sets the three BLAS thread limits before importing the engine. It prints the resolved engine path, a source digest, the quantities and units, actual values or exception, and each independent target with its absolute tolerance. The JSON output also preserves warnings. FIXED requires the physical target. DEFECT means the observed outcome matches the specified defect fingerprint of the mechanism. OTHER includes an unexpected exception or a numerical change outside both envelopes. Exit status is 0 only when every selected witness is FIXED and 1 otherwise.

## Witnesses

| Witness | Mechanism | Independent target |
|---|---|---|
| `pump-orbit` | D01 | 11.7802217686 V and +1 mC per diode on the charge-pump orbit. |
| `freewheel-start` | D02 | The only return path carries 0.5 A and stores 0.125 J. |
| `freewheel-A` | D02/A | At 0.5 s the winding and diode carry **0.3934693402873666 A**, reaching 0.238651218541 A at 1 s. |
| `buck-cutset-J` | D02/J | At 0.8 ms, 1.033384451 A freewheels. |
| `boost-cutset-J` | D02/J | At 0.45 ms, 0.741284049 A flows into the 12 V sink. |
| `charged-restart` | D02/G | Independent boost arcs give 7.98656611902 V on both sides of the cut. |
| `boost-record` | E03/D02 | The two affine KCL/KVL maps close at 21.00638554 V. |
| `biased-loss` | D03 | Exponential discharge dissipates +1.33043039626e-20 J in 1 Ω. |
| `hidden-extrema` | D04/I | An LC sine over a full turn reaches −1 and +1 V. |
| `retained-energy` | D05 | One isolated 0.5 F capacitor at 2 V stores exactly 1 J; editing the live circuit afterwards leaves the recorded 1 J. |
| `diode-touch` | D06 | $1+\cos t$ touches zero without reversing: no diode change. |
| `gate-recovery` | D07 | Rectangular reverse-current area 0.04154110035 C over 0.06978904859 s. |
| `source-step-recovery` | D07/H | After a source step the snap occurs at 37.26122754 ns with 48.43959580 nC. |
| `charge-knee` | D08 | Starting at a turning knee the voltage stays on the tabulated charge graph (allowance 1e-9 V). |
| `small-gramian` | D09 | A two-element grounded RC dissipates 2.03007567789e-25 J. |
| `opposite-clamp` | D10 | With opposite winding current only Dn conducts: −0.7 A through L, +0.7 A through Dn. |
| `small-branch-charge` | D11 | A biased three-element RC transfers 1.00660221274e-10 C. |
| `joint-clock-release` | D12 | Current falls to zero exactly at 0.5 s and rises to 0.1 A by 0.6 s. |
| `shared-delay` | E01 | Both writes share one edge displacement: multiplier −0.724137931034. |
| `independent-guards` | E02 | Both independent multipliers are −0.6 with zero cross-terms. |
| `clock-arming` | G01 | A 10 V/s ramp crosses at phase 0.80000000001 just after an unrelated clock edge. |
| `restart-arming` | G01 | The same ramp after a cut at phase 0.8 crosses at 0.80000000001. |
| `invalid-charge-edit` | H01 | A decreasing charge table is rejected and the original 1 F slope retained. |
| `settled-heat` | H02 | Source work less stored-energy change gives 1.23401621622 µJ; once settled, no heat is added (target 0 fJ). |
| `floating-ac` | I01 | KCL with an isolated injected ampere has no solution: the AC solve raises an error naming the floating node or singular system. |
| `sensed-clock-jump` | I02 | The 6→2 V sensed step produces one downstream gate transition and 4 V mean. |
| `leakage-hard-edge` | LL01 | One release, zero turn-ons and 1.664505707 V at 0.55 µs. |

## Four-element leakage contact

A 1 mF capacitor, 100 A current source, diode and gated conductance share one node. The diode has $V_f=1.667$ V, $r_d=1$ mΩ and $r_b=2.4$ GΩ. The initial capacitor voltage is $v_0=V_f+r_d(87\,\mu\mathrm A)$. Set the gate resistances to $v_0/(100-87\,\mu\mathrm A)$ and $v_0/(150-87\,\mu\mathrm A)$ in ohms, using amperes throughout. This construction balances the initial current at 87 µA and then increases the load by 50 A at the edge.

On each side of diode release, $v(t)=v_\infty+(v(0)-v_\infty)e^{-Gt/C}$. The forward arc reaches $V_f$ **1.7400 ps after the gate edge**. The blocking arc then falls monotonically. Both physical modes have finite resistance. The observed repeated label is `diode on`, with the diode off in the reported configuration. Counting the physical release and turn-ons distinguishes a correct contact from merely suppressing the chatter exception. Removing the balanced source preload produced an ordinary discharge. No saved study state, external model or fixture file is needed to run this reduction.

Each witness function documents its equation or points to the independent derivation. The charge-pump constant comes from the capacitor-coordinate integration in the main analytic suite. [Core circuits](core.py) · [Commutations and guards](commutation.py) · [Device and port laws](ports.py) · [Charge-pump reference](../charge_domain.py)
