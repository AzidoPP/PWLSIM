# A user-defined transformer outside the engine

The engine simulates circuits of resistors, capacitors, coupled inductors, sources, switches and diodes. A
component model of your own (here a two-winding transformer) lives in your code and turns its parameters into such
elements; after the solve it evaluates what it needs from the solved waveforms.

- `transformer.py` — the model: a `Design` (turns, core cross section and path length, permeability and air gap,
  window geometry, insulation, wires, Steinmetz parameters) and a `Transformer` that computes
  - the inductance matrix of two coupled inductors from a reluctance network (core path with the gap, leakage
    permeance of the winding window),
  - the winding resistances and a frequency-dependent resistance factor per winding (Dowell),
  - the inter-winding and secondary self capacitances,
  - `add_to(circuit, prefix, p1, p2, s1, s2)`: the elements in the circuit (`R`, `L` + `K`, `C`),
  - `copper_loss(result, f)` per harmonic of the solved winding currents, `core_loss(result, T)` by the iGSE on the
    solved core flux density.
- `run.py` — a full-bridge converter with a diode bridge using the model, solved to its periodic steady state, the
  losses evaluated by the model, and checks of the model against the engine (energy balance, the copper loss at DC
  resistance equals the engine's dissipation in the winding resistors, the flux swing equals the primary
  volt-seconds, the iGSE of a sine equals the Steinmetz equation).

Run it from any folder with the engine installed: `python -B examples/user_transformer/run.py`.

A model of your own follows the same pattern: parameters -> circuit elements with names under a prefix -> the
quantities it needs read back from the `Result` by those names (`rms`, `harmonic_rms`, `wave`, `power`, `avg`).
A library that wants its own switches stated in the engine's execution stamp registers them with
`pwlsim.register_stamp_switch(name, environment_variable)`; a run clock of its own receives the solve phases through
`pwlsim.set_phase_hook(hook)`.
