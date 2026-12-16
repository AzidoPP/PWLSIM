# Documentation index

| File | Content; read when |
|---|---|
| [start.md](start.md) | what the engine is, install and backends, conventions, core calls, choosing a model, precision modes, exceptions, environment switches; read first |
| [circuit.md](circuit.md) | `Circuit`: network elements, sources and waveform laws, blocks, segment elements, `set`; when building a circuit |
| [control.md](control.md) | gate schedules, triggers, discrete layer, sliding, `pwlx.control`; when a switch needs a driver or a control law |
| [runs.md](runs.md) | `Simulator` settings, transient and continued runs, periodic steady state, continuation, performance; when running a circuit |
| [results.md](results.md) | `Result` quantities, provenance, `ac_analysis` / `ACResult`; when reading a run |
| [netlist.md](netlist.md) | `pwlx.netlist` dialect, calls, writers for ngspice / SIMPLIS, `pwlx.simplis_bridge`, `pwlx.toolpaths`; when starting from a deck |
| [analysis.md](analysis.md) | `pwlx.analysis`: one-call analyses, measures, converter studies, test plans |
| [smallsignal.md](smallsignal.md) | `pwlx.smallsignal`: Floquet stability, LPTV models, loop gain, margins |
| [devices.md](devices.md) | `pwlx.devices`: registered device models and fitting helpers |
| [sweeps.md](sweeps.md) | `pwlsim` sweeps, `pwlx.sweep`, `pwlx.stats`: range studies, sensitivities, tolerances, sampling |
| [analytic.md](analytic.md) | `pwlx.analytic`: closed-form references used by the test suites |
| [reference.md](reference.md) | engine internals: algorithms, constants, precision profiles, limits |