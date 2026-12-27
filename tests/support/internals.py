"""The engine internals that tests read, in one place: a change inside the engine is followed here and not in the
tests.  What the public API gives (configuration(), piece_configuration(), replay(), source_vector(),
consistent_key(), ...) is taken from the public API."""
import contextlib

import numpy as np

from pwlsim import integrate, record
from pwlsim.integrate import state_classes


# ---------------------------------------------------------------- scales
def scales(sim):
    """per-state scales of the shooting solver"""
    return np.asarray(sim._scales(), float)


def state_maximum(sim):
    """running maximum of each state's magnitude"""
    return np.asarray(sim.scales.maximum, float)


def set_state_scales(sim, z):
    """the scales of a simulator that has seen the augmented state z = [x; u] and nothing else"""
    net = sim.net
    scales = sim.scales
    scales.maximum = np.abs(z[:net.n]).copy()
    scales.kind_masks = state_classes(net.x_kind, scales.generator_class)
    scales.voltage_sources = np.array([net.el_kind.get(name) == 'V' for name in net.u_names])
    scales.current_sources = np.array([net.el_kind.get(name) == 'I' for name in net.u_names])
    scales.update(net, z)


# ---------------------------------------------------------------- one configuration (Python backend)
def dynamics(sim, key):
    """propagator of a configuration: base step h, level count L, level tables E"""
    return sim._dyn(sim._alg(key))


def manifold(sim, key):
    """the constraint manifold of a configuration (kernels.project_propagator)"""
    return sim._alg(key).manifold()


def constraint_bands(sim, key, z):
    """(current bands, voltage bands) of the diodes of a configuration at the augmented state z"""
    return sim._context().bands(sim._alg(key), z)


def diode_rows(sim, key):
    return sim._alg(key).diode_rows()


def violations(sim, key, z):
    """the diodes of configuration `key` whose state is inconsistent at z"""
    return sim._context().violations(sim._alg(key), z, key)


# ---------------------------------------------------------------- arithmetic chosen per configuration (Python backend)
def configurations(sim):
    """the configurations in the simulator's Python cache, in the order they were built (.key, .dyn)"""
    return list(sim._cache.configurations)


def cached_keys(sim):
    """keys of the configurations in the simulator's Python cache"""
    return [a.key for a in configurations(sim)]


def cached_dynamics(sim):
    """(configuration, propagator) of every configuration in the cache, the propagator built on demand"""
    return [(a, sim._dyn(a)) for a in configurations(sim)]


def built_dynamics(sim):
    """the propagators the runs have built so far"""
    return [a.dyn for a in configurations(sim) if a.dyn is not None]


def exact_stamp_tables(sim):
    """whether some built propagator takes its tables from the exact stamps"""
    return any(d.physical is not None for d in built_dynamics(sim))


def binary64_only(sim):
    """whether every built propagator is plain binary64 (no exact stamps, no extended flow)"""
    return all(d.physical is None and d.precise is None for d in built_dynamics(sim))


def precise_starts(result):
    """start states of the pieces the extended (pair) flow propagates"""
    return [np.asarray(p.start) for p in result.pieces if isinstance(p, record.PrecisePiece)]


def python_cache(sim):
    """the simulator's Python cache (base_step, propagate, propagation_parameters, step_tiers of a configuration)"""
    return sim._cache


def guard_knees(sim):
    """per-guard knee values the event tolerances are taken from"""
    return sim._context().knees


def power_table(configuration, steps):
    """the powers of the standard step of a cached configuration up to `steps` steps, built on demand"""
    return configuration.dyn.powers(steps)


def record_configurations(result):
    """{aid: the cache entry} of the configurations of a record's pieces (.key, .Y, .dyn)"""
    return {p.aid: p.configurations[0].alg for p in result.pieces}


def fourier_terms(piece, expression):
    """what a piece takes for the Fourier integrals of an output: the generator, the row of the output, the scale of the
    coefficients and the error bound of the doubling chain that stands against the resolvent's"""
    return (*piece._propagation(expression), piece.magnitude(expression), piece._chain_bound(expression))


def fourier_solve(matrices, rhs, row):
    """the solves of one piece's Fourier integrals: (x, w) with matrices x = rhs and matrices^T w = row"""
    return record._fourier_solve(matrices, rhs, row)


# ---------------------------------------------------------------- the run (Python backend)
@contextlib.contextmanager
def watched(owner, name, watch):
    """within the block watch(*arguments, result) is called after every call of owner.name, a function of the module integrate
    or a method of one of its classes"""
    inner = getattr(owner, name)

    def call(*arguments, **options):
        result = inner(*arguments, **options)
        watch(*arguments, *options.values(), result)
        return result
    setattr(owner, name, call)
    try:
        yield
    finally:
        setattr(owner, name, inner)


def watched_grids(watch):
    """within the block watch(a, d, z, span, (s, coarse)) is called for the grid of every interval"""
    return watched(integrate.RunContext, 'coarse_grid', lambda context, *rest: watch(*rest))


# ---------------------------------------------------------------- switches without a public name
def uses_cpp(sim):
    """whether the simulator's next run is the C++ backend's"""
    return sim._use_cpp()


def no_subharmonic_diagnosis(sim):
    """a failed steady_state of `sim` does not search the transient for a period-k pattern"""
    sim._ss_subharmonic = False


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
