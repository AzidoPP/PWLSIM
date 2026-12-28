# External simulator cross-validation

The runner drives ngspice and standalone SIMPLIS serially. Each run imports the requested engine in one Python process and launches at most one external solver at a time. Numerical disagreements and convergence failures are recorded for each circuit. The judged three-way tables of the current tree are in [tests/elements/RESULTS.md](../../../../elements/RESULTS.md).

## Run

From the source tree root, with the engine installed:

```powershell
python -B -m tests.xval.run_all
python -B -m tests.xval.run_all --engine <other source tree>
python -B -m tests.xval.run_all --group periodic --case psfb-capacitor-input
```

`--ngspice <exe>` and `--simplis <exe>` select explicit executables. Discovery checks PATH and the two installed Windows console paths. An explicitly absent executable is skipped. If both are absent the run exits cleanly. The native SIMetrix GUI is never invoked. The reported binaries here were **ngspice-46**, build **Mar 29 2026 15:02:07**, and **simplis VERSION 8.40, RELEASE Rel-20.40.0, May 14, 2020**. ngspice's startup banner advertises KLU support. Its individual solver logs identify the linear solver actually selected.

The engine and its layers (netlist writers, analytic, device and small-signal modules) are the importable package; `--engine <source tree>` runs the same command with that tree's `src` first on `PYTHONPATH`.

Selection supports repeated `--group` and `--case`. Groups are `corpus`, `analytic`, `periodic`, `smallsignal`, `device`, `writer` and `general` (three-way cases of the general engine's sources, controlled sources and blocks). `--engine-route full` runs the engine only, with `precision='full'` (every configuration in pair arithmetic), and stores its values as `engine_route_values.npz`: the engine's second route of the acceptance rule. The runner prints the unique scratch directory under `tmp/xval/`. It retains the actual decks, solver logs, raw plots, SIMPLIS bridge output, per-case status CSV, metrics CSV and small-signal complex-response evidence. `--label` sets a scratch-directory prefix. Regular batch completion produces a report even when a physical reference cannot be certified.

## What the measurements mean

* A witness voltage reads the selected node or oriented branch voltage. To measure a current the exported circuit inserts a series 0 V sensor and an unloaded transresistance source. Every ordinary capacitor voltage, inductor current, CQ charge and recovery charge is recorded, together with conducting-device currents and blocking voltages. A CQ voltage trace is converted to charge by the specified Q(V) graph. Recovery charge is read from the target model's actual integrator.
* Transients use their specified initial conditions and full requested span. Periodic measurements use the last single period with the same clock origin. The engine is evaluated at 257 interior phases with its recorded exponential trajectory. External values are interpolated at these same times. The `wave` deviation is the largest pointwise absolute difference. Extrema are signed minima and maxima. For a sampled interval the first moment uses the trapezoid and the mean square integrates the square of the linear interpolant exactly. The ngspice UIC plot can start after zero. Two early samples extrapolate its first value. Both sides of interior jumps remain in the integration window. An `end` comparison is a storage state or a separately specified analytic end observable.
* The engine's binary configurations give switch and diode event labels. External labels are inferred from distances to the two branch laws using measured voltage and current. Intervals in which both laws coincide carry no observable state label. CQ/flux knees and clock-source half-levels are measured by directed crossings. Time-near events are grouped before comparing order. Edge-time error is normalized by the observation span. The CSV retains both ordered sequences.
* ngspice uses UIC transients, maximum step initially at most T/512 (T/4096 for the aliasing LC), Gear order two, and a trapezoidal retry with the same tolerances when needed. Each refinement halves the maximum step and tightens relative, current, voltage and charge tolerances. The initial relative tolerance is 1e-8 on linear networks and 1.6e-5 on networks with switching elements. Current, voltage and charge tolerances are respectively 1e-6, 1e-2 and 1e-9 times that setting in A, V and C. AC uses a repeated linear solve and a raw complex plot. The driver checks the plot, end time, finite values and solver diagnostics as well as exit status.
* ngspice steady operation starts from the deck's physical ICs. It carries its **own** measured capacitor voltages and winding currents between blocks of 16 cycles, then blocks of 8 during refinement. At 33 phases, the final three periods and the preceding block's final period must agree within 2e-5 of the corresponding physical signal scale. The primary signal and storage coordinates enter this test. Period counts and the measured residual are in the case evidence. The stiff multiplier uses a 256-cycle budget per refinement and other steady cases allow 2048. A sample- or settling-limited result is explicitly marked.
* SIMPLIS uses the bridge's real process launcher and table readers. It starts with 2001 and 4002 requested output points, with POP convergence 1e-10 and 1e-12 and an ideal (r_on = 0) switch or diode written as 1e-6 ohm, then 1e-8 ohm, and so on per level. If the observed signal metrics still change by more than 3e-6 of their full scale, the output grid doubles to 8004 and then 16008. The FX checks use 1001 and 4001 points. A failed POP or missing table is a failed reference. Printed amplitudes have about seven significant figures. All AC quantities are peak phasors.
* A scalar difference is divided by the maximum absolute value of the external trace of that same signal. This avoids dividing a zero mean by zero. The absolute difference and SI scale are also reported. The empirical comparison bar is twice the measured last refinement difference plus what the tool can be trusted to (`compare.tool_bar`: 1e-6 for SIMPLIS, 1e-12 for PLECS, for ngspice 3e-11 or the relative tolerance of its finest level, whichever is larger) and the observed ngspice settling residual, where applicable. The `self_delta` column keeps the actual refinement difference separately. These are estimates, not guaranteed bounds. At the ngspice refinement limit a last difference above 3e-5, failure of a finer solve or an unclosed state is labelled **uncertified**. A coarse-only value has an unknown error bar.
* For SIMPLIS-FX, complex repeatability and the manual's accuracy envelope are separate. The SIMPLIS Reference Manual, §11.2, gives 0.5 dB and 1° for the algorithm. We also compare against passive KCL and the type-III PWM harmonic sum, with 8000 and 16000 harmonics on either side of the fundamental. Magnitude and wrapped phase differences are reported individually through 0.5 times the switching frequency.

## Circuits and equivalence

The 51 corpus cases run at their nominal parameter point. The 15 F cases retain the checked-in F operating values and circuit/analysis options for the mechanism under test. This is a representative selection, including failures, rather than a rerun of all 552 analytic cases. The runner uses F's independent affine maps, rectifier arcs, signed LC rotations and capacitor-coordinate multiplier reference. F's per-ID triage is the source of the D labels. A result-object mutation such as D05 has no external physical waveform equivalent.

The periodic fixtures include asynchronous CCM buck and boost stages, a light-load DCM buck, centre-tapped phase-shifted full bridges, a half-bridge LLC with finite load and output storage, and a single-switch class-E stage. The capacitor-input phase-shifted bridge is exported with its entire physical bridge and transformer. For the finite-leakage bridge, each complementary resistive primary leg has an exact two-level Thevenin equivalent. On the secondary, KCL fixes the output current to the negative sum of the two winding currents. Its inductor therefore adds the same inductance to all four entries of the secondary two-by-two inductance block. A 0 V sensor retains the physical output-current readout. This removes a redundant dynamic coordinate from the ngspice circuit. Its finite drive ramps shrink with refinement. SIMPLIS receives the physical bridge. The independent Radau reduction checks both the output and the much stiffer diode stress. The ideal clocked rail and load selectors in F's multiplier similarly reduce to two series pulses and one load pulse. The starting capacitor levels there are 90% of the no-load estimate. The engine's output does not seed either external multiplier solve. A first-order filtered current probe recovers narrow-pulse mean charge from its voltage change plus its voltage integral.

Finite resistances used to approach an ideal diode and the class-E short are explicit in the fixtures. The nonzero resistance of the ideal-Q8 switch is halved under refinement. For D02/D10, finite external diode resistance is 2 µΩ, then 1 µΩ. A real RC recovery integrator implements the stored-charge circuit equations on both external tools. SIMPLIS uses the bridge's charge emulator with leakage/hysteresis floors. ngspice uses a stated finite band at zero stored charge. Neither result is evidence for a vendor semiconductor model with different carrier physics. The reversible inductor uses a native SIMPLIS PWLL law and a flux integrator/inverse table on ngspice. Hysteresis, frequency-dependent magnetic loss and transistor compact models have no like-for-like comparator here.

The open-loop FX buck uses a moving trailing PWM edge. E's closed-loop type-III fixture is exported with its physical compensation impedances, ramp/reset circuit, summed comparator voltage, complementary gates and late-cycle clock mask. The nominal trip lies inside the active mask. Separate series-voltage and shunt-current injections give the Middlebrook dual-injection return ratio. Independent supply and output-port injections give line susceptibility and output impedance with feedback connected. The external POP is seeded from the selected orbit for this same-branch linearization and then independently converged. Frequency-domain comparisons use SIMPLIS-FX, rather than frozen-device AC. PLECS (stage G6a) runs the same closed loop as a native model (physical buck, compensator network and reset ramp; the trailing-edge latch is a C-Script whose zero-crossing signal is the trigger guard, set at every clock edge, cleared at 0.94 T), seeded from the same orbit, with centred +/-a series, shunt, supply and load injections at 50 / 500 / 5000 Hz projected over one modulation period (`plecs_fx.closed_type3`).

## Rebuild the published tables

Run `python -B -m tests.xval.findings.triage_replay [--engine <source tree>] --results <run-directory>` for each engine to append F's unmodified verdicts. `report.py --tagged <tagged-run> --merged <merged-run> --out <directory>` then writes the tables and numeric ledgers without launching a simulator. The optional `--tagged-rechecks` and `--merged-rechecks` replace complete named case records from focused reruns. The published set rechecks the six cases with pulse/charge/flux threshold readouts after handling an exact equality as the observed crossing. The supplemental four-element and raw-writer reductions can be included using `--tagged-moments`, `--merged-moments` and `--writer-replay`.

## Acceptance rule and error bars

Every three-way table is judged by one function, `metrics.three_way_verdict`.
`crosscheck.py` applies it to the merged runner directories, `tests/elements/threeway.py` to the element table.

* **References.** Each tool that returned a finite value with a finite measured error bar e_i. A closed form c, if the
  case has one, is a reference with e_c = 1e-12 |c|. A tool farther than 10 e_i from c is flagged "reference outside
  its bar", left out of the spread and not counted as a usable reference.
* **Centre** m = c if a closed form exists, else the median of the tools (the mean of two).
* **Spread** d_ref = max_i (|r_i - m| + e_i), floored at 1e-12 |m| and the print resolution of the coarsest tool.
* **Verdict.** d_E = |E - m|. IN if d_E <= d_ref, NEAR if d_E <= 10 d_ref, OUT otherwise. IN and NEAR pass and are
  counted separately. Three usable tools: the band is the verdict. Two: the engine's second route (`precision='full'`,
  `--engine-route full`) must agree with E within 10 d_ref, else ROUTE-OUT; NO-ROUTE when no second route was run.
  One usable tool: SINGLE, not counted as passed. None: NOREF. An engine exception or invalid orbit while a tool ran:
  ENGINE-ERROR. Waveforms are judged pointwise on the 257 matched phases; complex values in magnitude (dB) and phase
  (degrees) separately; event sequences must equal the tools' majority (UNRESOLVED without one), event times then go
  through the same rule.

**How each error bar is obtained (measured per quantity, not assumed).** Each tool runs the same deck at least twice,
the second time with tighter settings; e_i = 2 x |last refinement difference| + what the tool can be trusted to (its
print / round-off allowance or its finest relative tolerance, `compare.tool_bar`; + the measured settling residual for
ngspice steady-state runs). The settings of every row are in its `<tool>_settings`
column.

| tool | refinement ladder (each level against the previous) | allowance |
|---|---|---|
| ngspice | max step T/512 (T/4096 aliasing LC) halved per level, reltol 1.6e-5 (switches, diodes, logic cards or PWL charge curves: `compare.PIECEWISE_KINDS`) / 1e-8 (linear) halved per level, abstol / vntol / chgtol scaled with it, Gear 2 with a trapezoidal retry; 5-8 levels until the change is <= 3e-5 of scale; finite clock edges 2e-5 T / 2^level; ideal diodes 2 uOhm / 2^level | 3e-11 x scale or the finest level's reltol x scale, whichever is larger (`compare.tool_bar`); steady state: + settling residual of the last three periods |
| SIMPLIS | output grid 2001, 4002, 8004, 16008 points; POP convergence 1e-10 then 1e-12; r_on = 0 written as 1e-6 ohm / 100^level (`compare.simplis_floor`: SIMPLIS needs RON > 0); stops when no quantity changes by more than 3e-6 of scale and the event groups do not change. Transients do not rest on the grid (`compare.simplis_exact`): the waveform comes from a run whose output points are the 257 comparison phases (PSP_START / PSP_END), the average of each linear readout from an integrator in the deck that SIMPLIS solves exactly; a readout whose grid samples miss a transient faster than the output step (a middle sample off its chord by more than (1 - 1/e)/2 of the variation after a switching instant, or a grid trapezoid off the exact average by more than 3e-6 of scale) has no SIMPLIS rms or extrema (named in the row notes); a maximum or minimum that the grid samples away from a switching instant (where SIMPLIS prints both sides: a kink peak is exact) is located by SIMPLIS itself: output windows of 201 points around the extreme sample, zoomed until the neighbouring samples agree with it to the 7 printed digits (`solvers.locate_extrema`) | 1e-6 x scale (seven printed digits) |
| SIMPLIS-FX | two levels (1001 / 4001 points) | max(2 x change + 1e-6, 0.5 dB, 1 degree) (SIMPLIS Reference Manual 11.2) |
| PLECS | radau, RelTol 1e-11 / AbsTol 1e-12 / MaxStep T/256 / 8192 points, then 1e-12 / 1e-13 / T/512 / 16384; AC by transient quadrature fit, 32 then 64 periods; FRA (open-loop buck) coarse / fine | 1e-12 x scale |
| closed form | - | 1e-12 x |c| |

PLECS is one server shared by every process of the machine: each model load / simulate / close holds the
machine-wide lock of the server URL (`toollock.py`: an operating-system lock on one lock file per tool endpoint in
`%LOCALAPPDATA%\Temp\pwlsim-locks` or `/tmp/pwlsim-locks`, `PWLSIM_LOCK_DIR` overrides; released by the operating
system when its process ends), so runs from several source trees queue instead of losing rows;
a waiting run prints who holds the lock, and a 'server is busy' answer (a client outside the lock) is repeated until
the server is free.

A row whose last refinement difference stays above 3e-5 of scale is marked `uncertified`; it still enters with its
(large) bar, and the table lists it in the `uncertified` column. A tool whose refinement stopped without a second
curve has no finite bar and is not a usable reference.

**Re-run of the whole baseline** (corpus, second engine route, element three-way table, engine-only element tests,
judge, tables and diff against `tests/elements/baseline`): `powershell -NoProfile -ExecutionPolicy Bypass -File
elements\rerun_baseline.ps1` from the worktree root; exit 0 no regression, 1 regression (`<out>\DIFF.md`), 2 a step
failed. See `tests/elements/RESULTS.md`.
