"""The engine internals that tests read, in one place: a change inside the engine is followed here and not in the
tests.  What the public API gives (configuration(), piece_configuration(), replay(), source_vector(),
consistent_key(), ...) is taken from the public API."""
from dataclasses import replace

import numpy as np

import pwlsim as P
from pwlsim._core import pointer
from tests.support import core_kernels


# ---------------------------------------------------------------- scales
def run_scales(sim):
    """(running maximum of each state's magnitude, circuit scales V, I, Q and 0, energy scale) over the runs of the simulator's
    engine"""
    maximum, viq, energy = np.empty(max(1, sim.net.n)), np.empty(4), np.empty(1)
    known = np.zeros(2, dtype=np.int32)
    status = core_kernels.library().pwl_engine_get_scales(
        core_kernels.engine_handle(sim), *map(pointer, (maximum, viq, energy, known[:1], known[1:])))
    assert status == 0 and known[1], 'no run yet'
    return maximum[:sim.net.n], viq, float(energy[0])


def state_maximum(sim):
    """running maximum of each state's magnitude"""
    return run_scales(sim)[0]


def scales(sim):
    """per state its running maximum, at least 1e-3 of the circuit's voltage, current or charge scale (block states and
    registers: of the largest of them), as the periodic solve judges it"""
    maximum, viq, _ = run_scales(sim)
    kinds = np.array(sim.net.x_kind)
    floor = np.empty(len(maximum))
    for kind in set(kinds.tolist()):
        circuit = {'C': 0, 'G': 0, 'L': 1, 'CQ': 2, 'Dq': 2}.get(kind)
        floor[kinds == kind] = maximum[kinds == kind].max() if circuit is None else viq[circuit]
    out = np.maximum(maximum, P._SHOOT_FLOOR * floor)
    return np.where(out > 0.0, out, 1.0)


# ---------------------------------------------------------------- one configuration
def dynamics(sim, key):
    """the propagator of a configuration: base step h, level count L, table E0 of one base step (top rows)"""
    status, message, configuration = core_kernels.lookup_configuration(core_kernels.engine_handle(sim), key, sim.net)
    assert status == 0, message
    return configuration


# ---------------------------------------------------------------- arithmetic chosen per configuration
def piece_kinds(result):
    """the kinds of the arithmetic that the pieces of a record were propagated in"""
    return {p.kind for p in result.pieces}


# ---------------------------------------------------------------- switches without a public name
def no_subharmonic_diagnosis(sim):
    """a failed steady_state of `sim` does not search the transient for a period-k pattern"""
    solve = sim._solve_orbit
    sim._solve_orbit = lambda options: solve(replace(options, diagnose_subharmonics=False))


def element_names(circuit):
    """the names the circuit's element index holds"""
    return sorted(circuit._byname)


# ---------------------------------------------------------------- schedule
def gates_at(sim, t):
    """the gate levels the schedule holds at time t, in the order of net.gate_names"""
    return sim._gates_at(t)


def gate_vector(sim, values=None):
    """values ({gate: level}, a vector or None for the schedule's) as the vector a run takes, in net.gate_names order"""
    return sim._gv_vec(values)
