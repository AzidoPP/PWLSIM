import contextlib
from functools import partial
import os

import numpy as np

from . import _cpp_backend as _cb
from . import validate as _V
from . import config as _config_mod
from . import record as _record_mod
from . import result as _result_mod
from .config import ConfigurationCache, ConfigurationView, fill_chunk_powers
from .constants import EVENT_NAMES, MACHINE_EPSILON, current_tunables
from .errors import ConvergenceError, EventDensityError, InputError, PWLError, SymmetryError, UnstableOrbitError
from .events import (
    ResolutionPolicy, bisect_event, constraint_bands, constraint_violations, event_knees, interior_maximum,
    start_configuration, track_diode_currents, try_configuration,
)
from .lcp import InstantProblem, InstantStats, solve_instant
from .homotopy import _continuation_core, _param_access
from .instrument import Instrumentation, guarded, process_clock
from .integrate import (
    IntervalOperations, IntervalState, RunOperations, RunState, StateScales, TransientOperations,
    choose_stride, guard_tolerances, tier_cost_steps, consistent_start, energy_scale_vector, event_element_name,
    check_arrival, initial_key,
    initial_state_vector, jump_allowance, kind_scale_vector, project_state, propagate_interval, strict_jump_ok,
    run_core, run_with_increment, sample_times, scheduled_key, start_gates, state_name_list,
    state_scale_vector, suppressed_triggers, transient_run, update_scales, warn_stiff,
)
from .mna import CompiledCircuit, CompiledNetwork, impulse_charges, impulse_fluxes, threshold_jump_loss
from .netlist import (
    GateTiming, TriggerRegistry, edges_at, gate_snapshot, gate_vector, gates_at, interior_edges,
    pending_gates, pending_names,
)
from .options import EXTRA_PROFILES, EXTRA_SWITCHES, SolverOptions, extras_from_environment, stated_precision
from .periodic import (
    DiscreteOrbit, HalfWaveShooting, OrbitOutput, ShootingSteps, autonomous_entry,
    discrete_structure, finite_difference_map, least_squares, newton_correction, period_map,
    shooting_scales, solve_driven_orbit, solve_section_orbit, structure_error,
)
from .record import RecordedCircuit, Recorder, RecorderInputs, RecordingSession
from .segments import anchor as anchor_modes
from .result import ObservationLayout, Result
from .symmetry import (
    SymmetryState, check_half_schedule, check_half_trajectory, clear_permutation,
    declare_symmetry, permute_configuration, select_symmetry,
)


_MISSING = object()


class _OwnedField(property):
    def __get__(self, instance, owner=None):
        if instance is None and self.class_default is not _MISSING:
            return self.class_default
        return super().__get__(instance, owner)


def owned_field(group, name, default=_MISSING):
    """Attribute assignment and deletion on the Simulator act on the owning state object."""
    field = _OwnedField(lambda sim: getattr(getattr(sim, group), name),
                        lambda sim, value: setattr(getattr(sim, group), name, value),
                        lambda sim: delattr(getattr(sim, group), name))
    field.class_default = default
    return field


class Simulator:
    """exact PWL simulator of a Circuit with periodic time-based gating.

    Simulator(ckt, T, gates, steps=200, h=None, n_osc=12, chunk=64, levels=50, precision=...)
      precision  the arithmetic of the stiff configurations, always stated by the caller: the argument, else the
             environment variable PWLSIM_PRECISION, else InputError.  'required': binary64 per configuration, the
             precise arithmetic where a computed criterion requires it; 'fast': binary64 only (reported and warned
             where that misses the event tolerance); 'full': the precise arithmetic for every configuration.
             sim.precision = ... changes it later
      T      period of the gate schedule [s]
      gates  {gate: [(t_on, t_off), ...] or 0/1}  (see fullbridge(), pwm() ...)
      steps  standard step h = T/steps (fixed at construction so that the exponential cache
             survives changes of T); h is further limited per configuration to 1/(2 n_osc) of the
             period of every oscillatory mode that does not decay within a step
    Changing V/I values (ckt.set) or the timing (set_timing) keeps all caches.

    Memory : the per-configuration caches are bounded.
      cache_mb  byte budget of the propagation data of the configurations (dyadic exponentials, chunk powers,
                integral chains: (2 L + 64 + ...) N^2 8 bytes each, 0.5-2 MB at N = 20-35); least recently used
                configurations beyond it are dropped and rebuilt on demand (bit-identical: same inputs, same
                operations).  Default PWLSIM_CACHE_MB or 384.
      alg_mb    budget of the algebraic structures of the configurations (state matrix, output map, event rows,
                ~50-200 kB each) and of the LU cache; above it the whole configuration cache is cleared at the
                start of the next public call (steady_state, steady_state_autonomous, transient, period_map),
                never inside one.  Default PWLSIM_ALG_MB or 256.
    Results stay valid after either: they keep their own configuration list and rebuild dropped data lazily.
    cache_stats() reports the state; clear_cache() empties everything.

    Post-allocation stamp hook (stamp_hook=f, default None: nothing is called; instance attribute stamp_hook):
      f(net) is called with the compiled network at the end of every compilation - at construction and again
      after each recompilation that a structural circuit edit triggers (Circuit version change, detected at the
      next call) - after the node / branch indices are allocated, the output layout is bound and a new
      configuration-cache generation is started, and before any configuration, factorization or exponential of
      that generation exists: everything built afterwards sees the edits, retained Results keep the network of
      their own generation, and the original stamp order of the elements is unchanged. f may read net.nn (node
      count = offset of the branch rows), net.nid[node] and net.br[name] (column indices) and edit IN PLACE: the
      rows of net.G0 (configuration-independent MNA matrix; branch row of element name: nn + br[name]),
      net.rowV0[row] (True: voltage-defined row, False: current-defined; used by the index reduction) and
      net.el_kind[name] (element kind letter as the scale estimator reads it; 'I' counts its source offset as a
      current). It must not replace these objects, change any dimension or call back into the simulator; its
      return value is ignored. Unpickling does not call it (the stored network is already stamped); pickling a
      simulator pickles f (a module-level function or a bound method of a picklable object)."""

    __slots__ = ('__dict__', '__weakref__', 'options', 'timing', 'compiled', 'trigger_registry', 'scales',
                 'interval_state', 'run_state', 'symmetry_state', 'instrument', 'sweep_state', '_cache',
                 '_backend_pref', '_cpp_engine')

    reduce = owned_field('options', 'reduce')
    hump = owned_field('options', 'hump')
    steps = owned_field('options', 'steps')
    h_base = owned_field('options', 'h_base')
    n_osc = owned_field('options', 'n_osc')
    chunk = owned_field('options', 'chunk')
    levels = owned_field('options', 'levels')
    scan = owned_field('options', 'scan')
    tol_event = owned_field('options', 'tol_event')
    T = owned_field('timing', 'period')
    gates = owned_field('timing', 'gates')
    g0 = owned_field('timing', 'initial')
    edges = owned_field('timing', 'edges')
    tol_t = owned_field('timing', 'tolerance')
    _gates_checked = owned_field('timing', 'checked')
    _compiled_gates = owned_field('timing', 'compiled_inputs')
    ckt = owned_field('compiled', 'circuit')
    net = owned_field('compiled', 'network')
    triggers = owned_field('trigger_registry', 'items')
    _track = owned_field('scales', 'tracking', False)
    _xmax = owned_field('scales', 'maximum', None)
    _scales_vi = owned_field('scales', 'viq', None)
    _dimax = owned_field('scales', 'diode_maximum', None)
    _kind_masks = owned_field('scales', 'kind_masks')
    _uI = owned_field('scales', 'current_sources')
    _uV = owned_field('scales', 'voltage_sources')
    _E_scale = owned_field('scales', 'energy')
    _armed_end = owned_field('interval_state', 'armed_at_end')
    _bracket = owned_field('interval_state', 'bracket', None)
    _evcap = owned_field('interval_state', 'event_cap', None)
    _busy = owned_field('run_state', 'busy', False)
    _density_abort = owned_field('run_state', 'density_abort', None)
    _dacc = owned_field('run_state', 'increments', None)
    _jac_bad = owned_field('run_state', 'jacobian_bad')
    _start_jumps = owned_field('run_state', 'start_jumps')
    _start_proj = owned_field('run_state', 'start_projections')
    _start_energy = owned_field('run_state', 'start_energy')
    _sym = owned_field('symmetry_state', 'permutation', None)
    stats = owned_field('instrument', 'stats')

    # Live class defaults can be changed between calls. Instance overrides have normal precedence.
    _fill_chunk_powers = staticmethod(fill_chunk_powers)
    cache_mb = float(os.environ.get('PWLSIM_CACHE_MB', 384))
    alg_mb = float(os.environ.get('PWLSIM_ALG_MB', 256))
    # C++ backend: cap of its propagator / power-table cache (MB), min(cache_mb, cpp_cache_mb).  On long steady-state
    # ladders of a hard-switched converter the C++ cache filled the full 384 MB and the freed tables stayed committed
    # in the CRT heap (a 1.5 GB process limit was reached); with 192 MB the same ladder peaks at 1.40 GB.
    cpp_cache_mb = float(os.environ.get('PWLSIM_CPP_CACHE_MB', 192))
    lazy_recording = False
    track_gate_edits = False
    lazy_powers = False         # PWLSIM_STORAGE=lazy-powers: power tables filled on demand (same bytes)
    canonical_peaks = False     # PWLSIM_CANONICAL_PEAKS=1: state reconstruction independent of cache history
                                # ('per-query': a fresh basis per peak()/state query)
    event_search = None         # PWLSIM_EVENT_SEARCH=bisection|interpolation|verified (counts in event_search_counts())
    block_dynamics = False      # PWLSIM_BLOCKS=1: exponentials / powers by independent and triangular blocks
    stamp_hook = None           # post-allocation stamp hook f(net), called at the end of every compilation
    exact_peaks = True          # output extras (options.py; PWLSIM_EXTRAS=full|search, PWLSIM_EXACT_PEAKS, ...)
    refine_moments = True
    refine_samples = True

    def __init__(self, ckt, T, gates=None, steps=200, h=None, n_osc=12, chunk=64, levels=50,
                 scan=True, tol_event=None, reduce=True, hump=True, cache_mb=None, alg_mb=None,
                 stamp_hook=None, backend=None, precision=None):
        self._initialize_owners()
        self._backend_pref = backend
        if backend is not None:
            _cb.resolve_backend(backend)
        from .netlist import Circuit
        if not isinstance(ckt, Circuit):
            _V.refuse('Simulator', 'ckt', ckt, 'must be a pwlsim.Circuit')
        T = _V.real('Simulator', 'period', T, lo=0.0, lo_open=True)
        steps = _V.integer('Simulator', 'steps', steps, lo=1)
        if h is not None:
            h = _V.real('Simulator', 'h', h, lo=0.0, lo_open=True)
        n_osc = _V.real('Simulator', 'n_osc', n_osc, lo=0.0, lo_open=True)
        chunk = _V.integer('Simulator', 'chunk', chunk, lo=1)
        levels = _V.integer('Simulator', 'levels', levels, lo=1)
        if tol_event is not None:
            tol_event = _V.real('Simulator', 'tol_event', tol_event, lo=0.0, lo_open=True)
        if cache_mb is not None:
            self.cache_mb = float(cache_mb)
        if alg_mb is not None:
            self.alg_mb = float(alg_mb)
        if stamp_hook is not None:
            self.stamp_hook = stamp_hook
        if os.environ.get('PWLSIM_TRACK_GATE_EDITS') == '1':
            self.track_gate_edits = True
        if os.environ.get('PWLSIM_STORAGE') == 'lazy-powers':
            self.lazy_powers = True
        canonical = os.environ.get('PWLSIM_CANONICAL_PEAKS')
        if canonical == '1':
            self.canonical_peaks = True
        elif canonical == 'per-query':
            self.canonical_peaks = 'per-query'
        if os.environ.get('PWLSIM_BLOCKS') == '1':
            self.block_dynamics = True
        for _name, _value in extras_from_environment().items():
            setattr(self, _name, _value)
        self.precision = stated_precision(precision)
        search = os.environ.get('PWLSIM_EVENT_SEARCH')
        if search in ('bisection', 'interpolation', 'verified'):
            self.event_search = search
        self.ckt = ckt
        self.reduce = reduce
        self.hump = hump
        self.steps = int(steps)
        self.h_base = float(h) if h is not None else float(T) / self.steps
        self.n_osc = n_osc
        self.chunk = int(chunk)
        self.levels = int(levels)
        self.lazy_recording = os.environ.get("PWLSIM_LAZY_RECORD") == "1"
        self.scan = scan
        self.tol_event = tol_event
        self._compile()
        self.set_timing(T, gates)

    # ------------------------------------------------------------------ setup / caches
    def _compile(self):
        previous = getattr(self, '_cache', None)
        cache = previous.new_generation() if previous is not None else ConfigurationCache()
        self.net = CompiledNetwork(self.ckt, cache.factor_entries())
        self._cache = cache
        self._bind_output_layout()
        self._bind_propagation_cache()
        # the comparators of the circuit are triggers ahead of the triggers added by add_trigger
        self.trigger_registry.set_circuit(self._parse, self.net.gate_names, self.net.circuit_triggers)
        # scale class of the generator states (V / I source, carrier)
        self.scales.generator_class = dict(self.net.g_class) if self.net.gen_list else None
        hook = self.stamp_hook
        if hook is not None:
            # last step of the compilation, where an overriding _compile ran its own edits after super()
            tail = self.net.G0_tail
            if tail is not None:
                before = self.net.G0.copy()
            hook(self.net)
            if tail is not None:
                tail[self.net.G0 != before] = 0.0
                if not np.any(tail):
                    self.net.G0_tail = None

    def _initialize_owners(self):
        self.options = SolverOptions(vars(self), type(self))
        self.timing = GateTiming()
        self.compiled = CompiledCircuit()
        self.trigger_registry = TriggerRegistry()
        self.scales = StateScales()
        self.interval_state = IntervalState(ResolutionPolicy())
        self.run_state = RunState()
        self.symmetry_state = SymmetryState()
        self.instrument = Instrumentation()
        self.sweep_state = None
        self._backend_pref = None
        self._cpp_engine = None

    def set_extras(self, profile=None, **switches):
        """Select the optional output extras of this simulator: a profile ('full' = all on, 'search' = all off)
        and / or single switches (exact_peaks, refine_moments, refine_samples).  Results record the switches of
        their simulator at recording time (Result.extras, None = 'full')."""
        values = {}
        if profile is not None:
            if profile not in EXTRA_PROFILES:
                raise InputError('extras profile must be one of %s' % sorted(EXTRA_PROFILES))
            values.update(EXTRA_PROFILES[profile])
        for name, value in switches.items():
            if name not in EXTRA_SWITCHES:
                raise InputError('unknown extras switch %r (switches: %s)' % (name, ', '.join(EXTRA_SWITCHES)))
            values[name] = bool(value)
        for name, value in values.items():
            setattr(self, name, value)
        return self.extras()

    def extras(self):
        """{switch: bool} of the optional output extras in force."""
        return self.options.extras()

    def _use_cpp(self):
        reason = self._python_reason()
        inst = self.instrument
        counts = getattr(inst, 'backend_counts', None)
        if counts is None:
            counts = inst.backend_counts = {}
        key = 'cpp' if reason is None else 'python:' + reason
        counts[key] = counts.get(key, 0) + 1
        return reason is None

    def _python_reason(self):
        """None when this call runs on the C++ backend, else why it runs on Python: 'selected' (backend
        'python', or 'auto' without the library) or the condition that forces the fallback."""
        pref = getattr(self, '_backend_pref', None)
        if _cb.resolve_backend(pref) != 'cpp':
            return 'selected'
        if self.options.fill_chunk_powers is not fill_chunk_powers:
            return 'fill_chunk_powers replaced'
        if self.event_search in ('bisection', 'verified'):
            return 'event_search=%s' % self.event_search
        if self.canonical_peaks:
            return 'canonical_peaks'
        if _config_mod.expm_e is not _config_mod._ENGINE_EXPM_E:
            return 'expm_e replaced'
        if _record_mod._Piece.quad_rows is not _record_mod._ENGINE_QUAD_ROWS:
            return 'quad_rows replaced'
        if _result_mod.Result._fourier_solve is not _result_mod._ENGINE_FOURIER_SOLVE:
            return '_fourier_solve replaced'
        if _private_hooks_replaced(self):
            return 'private hook replaced'
        return None

    def backend_stats(self):
        """Which backend the calls of this simulator ran on: {'cpp': n, 'python': n, 'fallback': {reason: n}}.
        Every backend decision counts (public calls and the internal ones they make); 'fallback' lists the
        decisions where the C++ backend was selected but a condition forced Python ('selected' = Python chosen)."""
        counts = getattr(self.instrument, 'backend_counts', None) or {}
        py ={k[7:]: v for k, v in counts.items() if k.startswith('python:')}
        return dict(cpp=counts.get('cpp', 0), python=sum(py.values()),
                    fallback={k: v for k, v in py.items() if k != 'selected'})

    def _get_cpp(self):
        eng = getattr(self, '_cpp_engine', None)
        if eng is None:
            eng = _cb.CppEngine(self)
            self._cpp_engine = eng
        else:
            eng.sync(self)
        return eng

    def _attach_shared_cpp(self, root_cpp_engine):
        eng = getattr(self, '_cpp_engine', None)
        if eng is None:
            eng = _cb.CppEngine(self, factor_donor=root_cpp_engine)
            self._cpp_engine = eng
        eng.attach_shared(root_cpp_engine, self)
        return eng

    def __setstate__(self, state):
        if isinstance(state, tuple):
            custom, owners = state
            self.__dict__ = custom if custom is not None else {}
            self.sweep_state = None
            for name, value in owners.items():
                setattr(self, name, value)
            if not hasattr(self, '_backend_pref'):
                self._backend_pref = None
            self._cpp_engine = None
            if '_sweep_base' in vars(self):
                self._sweep_base = vars(self).pop('_sweep_base')
            if not isinstance(self.interval_state, IntervalState):
                old_interval = self.interval_state
                self.interval_state = IntervalState(old_interval)
                for field in ('bracket', 'event_cap', 'armed_at_end'):
                    if hasattr(old_interval, field):
                        setattr(self.interval_state, field, getattr(old_interval, field))
            self.options.overrides = vars(self)
            self._bind_output_layout()
            self._bind_propagation_cache()
            return
        state = state.copy()
        self._initialize_owners()
        if '_cache' not in state:
            state['_cache'] = ConfigurationCache.from_flat_state(state)
        for name, value in state.items():
            setattr(self, name, value)
        self._cpp_engine = None
        self._bind_output_layout()
        self._bind_propagation_cache()

    def retain_configurations(self):
        return self._cache.retain()

    def configuration_count(self):
        if self._use_cpp() and getattr(self, '_cpp_engine', None) is not None:
            return max(len(self._cache), self._cpp_engine.configuration_count())
        return len(self._cache)

    _alg_list = owned_field('_cache', 'configurations')
    _alg_cache = owned_field('_cache', 'by_key')
    _lru = owned_field('_cache', 'active')
    _lru_bytes = owned_field('_cache', 'active_bytes')
    _alg_bytes = owned_field('_cache', 'alg_bytes')
    _cstat = owned_field('_cache', 'counters')

    def clear_cache(self):
        """Release all configuration data. Retained records keep their configuration identities."""
        self._cache.clear()
        if getattr(self, '_cpp_engine', None) is not None:
            self._cpp_engine.clear_cache()

    def cache_stats(self):
        if self._use_cpp() and getattr(self, '_cpp_engine', None) is not None:
            return self._cpp_engine.cache_stats()
        return self.instrument.cache_statistics(self._cache)

    @property
    def _sweep_base(self):
        if self.sweep_state is None:
            raise AttributeError('_sweep_base')
        return self.sweep_state.baseline

    @_sweep_base.setter
    def _sweep_base(self, baseline):
        from .sweep import SweepState
        self.sweep_state = SweepState(baseline)

    @_sweep_base.deleter
    def _sweep_base(self):
        self.sweep_state = None

    @property
    def resolution_policy(self):
        return self.interval_state.resolution

    def prepare_public_call(self):
        # (compatibility) module-level settings assigned on the package take effect at the next solve
        if getattr(self.timing, 'period', None) is not None:
            self.timing.refresh_tolerance(self.options.tol_event)
        self._tunables_used = current_tunables()
        self._trim_caches()
        if self._use_cpp() and getattr(self, '_cpp_engine', None) is not None:
            # Trim the existing cache only. Synchronization needs the new
            # generator layout built by _check after a source law change.
            self._cpp_engine.trim_cache()

    def _trim_caches(self):
        self._cache.trim()

    def _lru_account(self, a, d):
        self._cache.account(a, d)

    def _alg(self, key):
        return self._cache.lookup(key)

    @property
    def state_kinds(self):
        """kind of every state of x, in state order (read-only tuple): 'C' capacitor voltage, 'CQ' PWL capacitor
        charge, 'L' inductor current, 'Dq' diode stored charge, 'B' block state (appended after the physical
        states, never moved by a constraint projection, no stored energy), 'H' held register of a sampled block
        (after the block states, derivative 0, written at its clock edges), 'G' generator state of a time-varying
        source (after the register states, anchored from the source law at every run start: read-only)"""
        return tuple(self.net.x_kind)

    def configuration(self, key):
        """Read-only realization (ConfigurationView) of a physical configuration key; built and cached on
        first use, exactly as the engine does when it enters that configuration."""
        return ConfigurationView(self._alg(key))

    def _coarse_grid(self, a, d, z, span):
        """(s, propagator of the coarser grid or None) of an interval of configuration a (base propagator d) from z
        over span (integrate.choose_stride)"""
        nev = a.Cev.shape[0]
        if not nev or not span / d.h > tier_cost_steps(self.net.n, a.Cev.shape[1], nev):
            return 0.0, None
        tiers = self._cache.step_tiers(a, d)
        if tiers is None:
            return 0.0, None
        tolerance = guard_tolerances(self.scales, self._ev_cap, a, a.Cabs @ np.abs(z))[2]
        s, j, error = choose_stride(tiers, d.h, d.L, z, tolerance, span)
        if j <= 0:
            return 0.0, None
        return s, self._cache.stride(a, d, j, error)

    def _dyn(self, a):
        return self._cache.propagate(a)

    def _chunk_P(self, d, kc, a=None):
        return self._cache.powers(d, kc, a)

    def _chunk_limit(self, d):
        return self._cache.chunk_limit(d, self.h_base, self.chunk, self.chunk_max)

    def _psi1(self, a, d):
        return self._cache.first_integrals(a, d)

    def _ptilde(self, a, d):
        return self._cache.integral_offsets(a, d)

    def _Lb(self, d):
        return self._cache.bisection_levels(d, self.tol_t)

    def _check(self):
        if self.canonical_peaks:
            # A recorded reconstruction basis is keyed by configuration; numeric construction options that
            # change a configuration's step or levels invalidate the live configurations.
            numeric = (self.h_base, self.n_osc, self.levels, self.chunk, self.reduce)
            if vars(self).get('_canonical_options', numeric) != numeric:
                self.clear_cache()
            self._canonical_options = numeric
        if self.ckt.version != self.net.version:
            old_gates = getattr(self, 'gates', None)
            self._compile()
            self.trigger_registry.rebind(self._parse, self.net.gate_names)
            if hasattr(self, 'T'):
                self.set_timing(self.T, old_gates)
        elif self.track_gate_edits and getattr(self, '_compiled_gates', None) != gate_snapshot(self.gates, self.net.gate_names):
            self.set_timing(self.T, self.gates)
        self.timing.sources = self._source_group()

    def _source_group(self):
        """runtime of the generators (closed-form anchors, merged event stream) for the live source laws, the
        held generators of a steady-state solve excluded; None without time-varying sources"""
        net = self.net
        if not net.gen_list:
            return None
        hold = vars(self).get('_source_hold') or {}
        sig = (net.version, self.ckt.src_version, tuple(sorted(hold.items())))
        grp = vars(self).get('_src_group')
        if grp is None or grp[0] != sig:
            from .waveforms import SourceGroup
            entries = [(off, e.p['law'].gens[gi]) for (e, gi, off, g) in net.gen_list]
            grp = (sig, SourceGroup(entries, hold.keys()))
            self._src_group = grp
        return grp[1]

    max_same = 60          # re-entries of an already visited configuration allowed at
                           # (numerically) one instant (chattering = cycling between configurations)
    max_cascade = 20000    # events allowed at one instant in total (monotone cascades through
                           # distinct configurations, e.g. a C_oss relaxing through its CQ
                           # breakpoints within femtoseconds, are legitimate)
    max_events = 200000    # events allowed per run
    max_events_period = int(os.environ.get('PWLSIM_MAX_EVENTS_PERIOD', 20000))
                           # state events allowed per period T of a run (EventDensityError); 0 = off
    chunk_max = 512        # largest stepping chunk (configurations with oscillation-limited steps)
    loop_jump_rtol = 1e-6  # capacitor-loop violations up to this relative size are projected, not raised
    rec_steps_max = int(os.environ.get('PWLSIM_REC_STEPS_MAX', 20000))
                           # a recorded interval is split after this many standard steps (the step states
                           # of an interval are held until it ends); 0 = off
    piece_steps_full = int(os.environ.get('PWLSIM_PIECE_STEPS_FULL', 2048))
                           # a recorded piece with more steps keeps N x N step sums instead of its K x N step
                           # states (Result memory independent of the step count); 0 = never
    bisect_rtol = 1e-10    # an event state is refined until every state changes by less than this
                           # fraction of its scale across the bisection bracket
    start_fire = True      # diode functions beyond threshold at an interval start are not suppressed
    near_ideal = True      # near-ideal diode tolerances (_NI_* constants); False: the plain _RTOL_G tolerances
    # precision (instance attribute, no class default): arithmetic of the stiff configurations
    #   (config.ConfigurationCache.arithmetic): 'required', per configuration binary64 unless its computed criterion
    #   requires tables from the exact resistor stamps or the precise flow; 'fast', binary64 only (info['stiffness']
    #   and the warning report where that misses the event tolerance); 'full', the precise arithmetic for every
    #   configuration.  Stated by the constructor argument precision=, else the environment PWLSIM_PRECISION
    _ss_mode0 = 'newton'   # initial mode of steady_state ('newton', 'ptc' or 'picard'; private)
    _ss_subharmonic = True  # a failed steady_state checks the transient for a period-k pattern
    steady_start = 'direct'  # steady_state route 'newton': 'settled' = Newton from a settled switching pattern (plain
                           # periods until two consecutive periods visit the same configurations in the same order,
                           # again when an accepted iterate changes the pattern; quantities conserved along the
                           # settled pattern are held); 'direct' = Newton at once (the default: production ladders of
                           # converter solves are 9-17 % slower in steady-state CPU with 'settled')
    n_settle = 25          # plain periods of one settling phase at most (then Newton from where it is)


    def set_timing(self, T, gates=None):
        """Compile a new period and gate schedule, retaining configuration data."""
        T = _V.real('set_timing', 'period', T, lo=0.0, lo_open=True)
        self.timing.configure(T, gates, self.net.gate_names, self.options.tol_event, self.options.track_gate_edits,
                              self.net.discrete)

    def _check_gates(self):
        self.timing.check_driven(self.net.gate_names, self.net.sw_el, self.trigger_registry.items)

    def add_trigger(self, name, expr, gate, value, direction=1, delay=0.0, const=0.0):
        """Register a state crossing and its delayed gate action."""
        self._check()
        disc = self.net.discrete
        if disc is not None and gate in self.net.gate_names and self.net.gate_names.index(gate) in disc.driven:
            raise InputError('trigger %r: bit %r is written by the discrete layer of the circuit' % (name, gate))
        trigger = self.trigger_registry.add(self._parse, self.net.gate_names, name, expr, gate, value,
                                            direction, delay, const)
        self.clear_cache()
        return trigger

    def _u(self):
        u = self.net.source_vector(self.ckt)
        hold = vars(self).get('_source_hold')
        if hold:
            # a held generator (aperiodic='hold' / idle_in_steady_state): its value at the hold time joins the
            # source's offset column for the solve; the generator itself is zero and has no events
            for k, th in hold.items():
                e, gi, off, g = self.net.gen_list[k]
                u[self.net.ui[e.name]] += e.p['law'].gens[gi].value(th, self.timing.tolerance)
        return u

    def _parse(self, expr):
        return self.net.coefficients(expr)

    def _gates_at(self, t):
        return gates_at(self.timing.period, self.timing.initial, self.timing.edges, t, self.timing.clocks)

    def _edge_list(self, t0, t1):
        return interior_edges(self.timing.period, self.timing.initial, self.timing.edges, t0, t1, self.timing.clocks)

    def _edges_at(self, tm):
        return edges_at(self.timing.period, self.timing.initial, self.timing.edges, tm, self.timing.clocks)

    def _gv_vec(self, gv0):
        return gate_vector(self.timing.initial, self.net.gate_names, gv0)

    def _pend_list(self, pending0):
        return pending_gates(self.net.gate_names, pending0)

    def _pend_public(self, taus, pss):
        return pending_names(self.net.gate_names, taus, pss)

    def _dtrack(self, a, G):
        return track_diode_currents(self.scales.diode_maximum,
                                   a.monitored_current_rows() if self.scales.diode_maximum is not None else None, G)

    def _ev_cap(self, a):
        return event_knees(self.scales.diode_maximum,
                           a.monitored_current_rows() if self.scales.diode_maximum is not None else None)

    def _cons_bands(self, a, z):
        return constraint_bands(a.diode_rows(), self.scales.viq, self.timing.tolerance, z)

    def _violations(self, a, z, key):
        return constraint_violations(a.diode_rows() if self.net.nd else None, self.net.nsw, self.net.nd,
            self.net.d_xq, self.scales.viq, self.timing.tolerance, z, key)

    def _resolve(self, z, key, forced=(), jump=False, precise_z=None, roots=(), contact_key=None, banded=(),
                 field_z=None, precise_crossing=False):
        """the configuration at an instant: lcp.solve_instant (one complementarity solver); jump: the solver
        decides the state jumps (run start through the resolution policy, source steps through this argument)"""
        stats = self.instrument.stats.get('lcp')
        if not isinstance(stats, InstantStats):
            stats = self.instrument.stats['lcp'] = InstantStats()
        problem = InstantProblem(self._try_lookup_strict, self.net, self.scales.viq, self.timing.tolerance,
                                 bool(jump or self.resolution_policy.allow_jump), self._jump_ok, self._impulses,
                                 self._network_active(), stats,
                                 exact=bool(getattr(self.resolution_policy, 'exact', False)), precise_z=precise_z, roots=roots,
                                 contact_key=contact_key, banded=banded, field_z=field_z,
                                 field_of=self._cache.field_generator, flow_of=self._decision_flow,
                                 precise_crossing=precise_crossing)
        return solve_instant(problem, z, key)

    def _decision_flow(self, a):
        return a.precise_flow(self.net, self._cache)

    def _try_lookup_strict(self, k):
        return self._alg(k)

    def _network_active(self):
        """active elements in the compiled network (core controlled sources, blocks): the instantaneous solver
        checks the alternative modes of ports that are not certified passive"""
        net = self.net
        flag = getattr(net, '_g3_active', None)
        if flag is None:
            flag = net._g3_active = bool(getattr(net, 'blocks', ())) or any(
                e.kind in ('E', 'G') for e in self.compiled.circuit.elements)
        return flag

    def _jump_ok(self, a, z):
        return strict_jump_ok(self.net.n, self._jump_allow, self.options.loop_jump_rtol, a.projection_rows(), a, z)

    def _impulses(self, key, z, zp):
        n = self.net.n
        els = self.compiled.circuit.elements
        return (impulse_charges(self.net, els, key, z[:n], zp[:n]), impulse_fluxes(self.net, els, key, z[:n], zp[:n]))

    def _try_alg(self, k):
        return try_configuration(self._alg, k)

    def _bisect(self, a, d, z_lo, path_lo, lev, z_hi, path_hi, armed, Lb, supp=None, tolc=0.0,
                z0=None, dz_lo=None, dz_hi=None, cap=None):
        return bisect_event(self.net.n, self.interval_state.event_cap, self.options.bisect_rtol,
            self._state_scale_vec, a.bracket_rows(), d.dyadic_steps(), z_lo, path_lo, lev, z_hi, path_hi, armed, Lb, supp, tolc, z0,
            dz_lo, dz_hi, cap,
            None if self.event_search is None else (self.event_search, self.event_search_counts()))

    def event_search_counts(self):
        """Counters of the opt-in event search (PWLSIM_EVENT_SEARCH): mat-vecs of the Python bracket loop and of
        the interpolation probes, interpolation trials / hits / skipped levels (one dict per simulator)."""
        counts = vars(self).get('_event_search_counts')
        if counts is None:
            counts = self._event_search_counts = dict(trials=0, hits=0, levels=0, matvecs=0)
        return counts

    def _hump(self, a, d, Rz, Rd, G, D, TOL, lev, armed0, supp, Lb):
        return interior_maximum(a.derivative_rows(), d.dyadic_steps(), Rz, Rd, G, D, TOL, lev, armed0, supp, Lb)

    def _bind_propagation_cache(self):
        self._cache.bind_generation(self.compiled.network, self.trigger_registry, self.options, self.instrument)

    def _bind_output_layout(self):
        self.compiled.observations = ObservationLayout(*self.net.observation_inputs())
        self.compiled.event_ports = self.net.event_log_inputs()

    def recording_context(self):
        circuit = RecordedCircuit(self.net, self.timing.period, self.ckt.elements, self._cache.retain(),
                                  self._cache.propagate, self.compiled.observations, self.compiled.event_ports)
        return RecorderInputs(circuit, self._alg, self._psi1, self._ptilde, self._ev_elname,
                              self.recorded_audit_settings, self.options)

    def recorded_audit_settings(self):
        return self.scales.viq, self.options.near_ideal

    def _bind_recorder(self, recorder):
        if recorder is None or isinstance(recorder, RecordingSession):
            return recorder
        inputs = self.recording_context() if isinstance(recorder, Recorder) else self
        return RecordingSession(recorder, inputs)

    def _key_from(self, key, gv):
        return scheduled_key(self.net.nsw, self.net.sw_gate, key, gv)

    def _initial_key(self, z, gv):
        return initial_key(self.net.nsw, self.net.nd, self.net.ncq, self.net.cq_x, self.net.cq_segment,
            self._key_from, z, gv, self.net.nmode)

    def _project(self, a, z, Jz, strict, t=None):
        return project_state(self.net.n, self.run_state, self.instrument.stats, self._jump_allow,
            self.options.loop_jump_rtol, self.net.describe_key, a.projection_rows(), a, z, Jz, strict, t)

    def _arrival_check(self, a, z, Jz):
        return check_arrival(self.net.n, self.instrument.stats, (a.cons_x, a.cons_u), a, z, Jz)

    def _sync_scales(self):
        """No-op kept for callers: the C++ backend copies its run scales into self.scales after each of its own
        runs (CppEngine.sync_stats). Pulling them here, inside the Python numerics, overwrote the scales of a
        Python-path run whenever a C++ engine was attached (a fallback solve then depended on that engine)."""
        return None

    def _jump_allow(self, a, x, u):
        self._sync_scales()
        return jump_allowance(self.net.n, self.scales.maximum, self.scales.viq,
            self.interval_state.bracket, self._energy_scale_vec, self._kind_scale_vec, (a.cons_x, a.cons_u), x, u,
            a.cons_rounding + self.interval_state.left_rounding)

    def _state_scale_vec(self):
        self._sync_scales()
        return state_scale_vector(self.net.n, self.scales.maximum, self.scales.viq,
            self._energy_scale_vec, self._kind_scale_vec)

    def _energy_scale_vec(self):
        return energy_scale_vector(self.net.n, self.net.w_diag, getattr(self.scales, 'energy', 0.0))

    def _kind_scale_vec(self):
        return kind_scale_vector(self.net.n, self.scales.viq, self.scales.kind_masks,
                                 getattr(self.scales, 'signal', 0.0))

    def _update_scales(self, z):
        return update_scales(self.net.n, self.scales, self.net.w_diag, self.net.L_min, self.net.C_max, z)

    def _start_config(self, z, key, Jz, exact=True):
        return start_configuration(self.resolution_policy, self._start_config_core, z, key, Jz, exact)

    def _start_config_core(self, z, key, Jz):
        return consistent_start(self.net.n, self.net.nsw, self.net.nd, self.net.d_el, self.run_state,
            self.instrument.stats, self._alg, self._try_alg, self._resolve, self._violations,
            self._project, self._jump_allow, self._jump_threshold_loss, self._update_scales, z, key, Jz)

    def _jump_threshold_loss(self, key, x_before, x_after):
        return threshold_jump_loss(self.compiled.network, self.compiled.circuit.elements, key, x_before, x_after)

    def _run(self, *args, **kw):
        return run_with_increment(self.run_state, self._run_core, *args, **kw)

    def _ev_elname(self, kind, el):
        return event_element_name(self.net.d_el, self.net.cq_el, self.trigger_registry.items, kind, el, self.net.seg)

    def _anchor(self, a, z, Jz):
        return anchor_modes(self.net, a, z, Jz)

    def _x_from(self, x0):
        if isinstance(x0, dict) and self.net.gen_list:
            ro = [k for k in x0 if k in self.net.x_names and self.net.x_kind[self.net.x_names.index(k)] == 'G']
            if ro:
                raise InputError('%s: generator states are read-only (anchored from the source law at every run '
                                 'start)' % ro)
        return initial_state_vector(self.net.n, self.net.x0_default, self.net.x_names, self.net.xi, x0)

    def _sample_times(self, t0, t1, nsamp, T=None):
        return sample_times(self.timing.period, t0, t1, nsamp, T)

    def _supp_ids(self, names):
        return suppressed_triggers(self.trigger_registry.items, names)

    # ------------------------------------------------------------------ restart / replay views (public)
    # Today's values of the private calls above, with today's semantics; each returns a new container (or an
    # immutable one) that the caller owns.
    def source_vector(self):
        """Source vector u of the live circuit (new array): independent source values at net.ui[name] and 1.0 at
        net.ic - the u a run starts with (= _u())."""
        return self._u()

    def gate_edges(self, t0, t1):
        """Scheduled gate changes strictly inside (t0, t1), grouped by time and in time order:
        [(t, [(gate index, value), ...]), ...], including the group that restores the period-start gates at each
        k T (= _edge_list; every group is a new list)."""
        return [(t, list(changes)) for t, changes in self._edge_list(t0, t1)]

    def gate_edges_at(self, t):
        """Scheduled gate changes at time t (mod T, within 1e-12 T): [(gate index, value), ...]; at a period
        boundary the gates that the schedule restores (= _edges_at; a new list)."""
        return list(self._edges_at(t))

    def pending_actions(self, pending):
        """Delayed gate actions [(t, gate name or index, value), ...] (e.g. Result.info['pending']) in the form
        replay() takes: [(float t, gate index, value)] sorted by t (= _pend_list; a new list; InputError for an
        unknown gate)."""
        return self._pend_list(pending)

    def suppressed_guards(self, names):
        """Trigger names (or event ids) -> frozenset of trigger event ids (EV_TRIG, index, +1 / -1), the
        directions the trigger has: the guards replay() does not count again at its start (= _supp_ids)."""
        return self._supp_ids(names)

    def replay(self, x0, t0, t1, key0=None, jac=False, gv0=None, pending0=None, suppress0=None,
               section=None, nsec=1):
        """Advance the state x0 from t0 to t1 without recording (= _run): the engine's own continuation of a run.

        key0: start configuration key (None: resolved from x0 and the gates); jac: carry the state Jacobian;
        gv0: gate levels at t0+, {gate: 0/1} or a vector (as given, the scheduled edges at exactly t0 are not
        applied on top); pending0: pending_actions(...) with times relative to t0; suppress0: suppressed_guards(...);
        section: trigger index whose nsec-th crossing ends the run (a Poincare section) instead of t1.
        Returns today's raw run dict (new): x, z, t, key, key_start, gv, Jz, x_start (start after projection),
        dx (exact increment, x_end = x_start + dx), jac_bad, n_ev, pending [(t, gate index, value, d t / d z0 or
        None)], delayed, suppress, section_hit, start_jumps, start_jump_energy, stiffness. Like the engine's
        internal runs it does not trim the configuration cache first (public calls such as transient do)."""
        return self._run(x0, t0, t1, key0, jac=jac, gv0=None if gv0 is None else self._gv_vec(gv0),
                         pending0=pending0, suppress0=suppress0, section=section, nsec=nsec)

    def consistent_key(self, z, key, forced=()):
        """Consistent configuration key at the augmented state z = [x; u], starting from `key` (= _resolve): the
        engine's right-limit resolution after an event (the instantaneous complementarity solver of lcp.py,
        lexicographic in the derivatives, least-index criss-cross; CQ segments; `forced` is not used). Builds and
        caches the configurations it visits; raises PWLError when no consistent configuration exists
        (NonUniqueConfigError where an active network leaves it undecided)."""
        return self._resolve(z, key, forced)

    def event_label(self, kind, element):
        """(event kind name, element name) of a guard id (kind, element, sign) of a configuration's ev_id - the
        label Result.events[...]['triggered'] records (= (_EV_NAMES[kind], _ev_elname(kind, element)))."""
        return EVENT_NAMES[kind], self._ev_elname(kind, element)

    def _interval(self, a, d, t_a, z_a, t_b, Jz, rec, suppress=None, base=None):
        rec = self._bind_recorder(rec)
        ops = IntervalOperations(self._Lb, self._chunk_P, self._chunk_limit, self._cons_bands,
                    self._violations, self._dtrack, self._ev_cap, self._hump, self._bisect)
        return propagate_interval(self.net.n, self.options, self.scales, self.interval_state,
            self.instrument.stats, ops, a, d, t_a, z_a, t_b, Jz, rec, suppress, base)

    def _run_core(self, x0, t0, t1, key0=None, jac=False, rec=None, gv0=None, key_prev=None,
                  section=None, pending0=None, suppress0=None, nsec=1):
        self._check()
        self._check_gates()
        if rec is None and key_prev is None and self._use_cpp():
            out = self._get_cpp().run_raw(
                self, x0, t0, t1, key0=key0, jac=jac, gv0=gv0,
                pending0=pending0, suppress0=suppress0, section=section, nsec=nsec,
                apply_end_edges=False,
            )
            self.run_state.increments = out['dx']
            self.run_state.jacobian_bad = out['jac_bad']
            self.run_state.jacobian_nonsmooth = out['jac_nonsmooth']
            return out
        rec = self._bind_recorder(rec)
        ops = RunOperations(self._alg, self._dyn, self._gates_at, self._edge_list, self._initial_key,
                    self._key_from, self._u, self._start_config, self._update_scales,
                    self._interval, self._project, self._arrival_check, self._resolve,
                    self._ev_elname, self._edges_at, self._anchor, self._state_scale_vec, self._coarse_grid)
        return run_core(self.compiled.network.propagation_inputs(), self.timing, self.trigger_registry.items, self.options,
            self.scales, self.run_state, self.interval_state, self.instrument.stats, ops, x0, t0, t1,
            key0, jac, rec, gv0, key_prev, section, pending0, suppress0, nsec)

    def _start_gates(self, x0, gv0, t0):
        """the gv0 of a periodic solve at t0 from x0 for a network with a discrete layer (integrate.start_gates):
        gv0 None, the bits of a fresh start; given (the bits of an earlier orbit, a continuation step whose
        parameter changed), those bits with the comparator levels and combinational outputs of the left limit at
        x0.  Without a discrete layer gv0 is returned as it is (None: the schedule at t0+)"""
        if getattr(self.timing, 'discrete', None) is None:
            return gv0
        ops = RunOperations(self._alg, self._dyn, self._gates_at, self._edge_list, self._initial_key,
                    self._key_from, self._u, self._start_config, self._update_scales,
                    self._interval, self._project, self._arrival_check, self._resolve,
                    self._ev_elname, self._edges_at, self._anchor, self._state_scale_vec)
        layout = self.compiled.network.propagation_inputs()
        return start_gates(ops, self.timing, self.trigger_registry.items, self._x_from(x0), float(t0),
                           None if gv0 is None else self._gv_vec(gv0), layout[0], layout[3], layout[8])

    @property
    def state_names(self):
        return state_name_list(self.net.x_names)

    def _warn_stiff(self, what, s):
        return warn_stiff(what, s, self.options.precision)

    @guarded
    def transient(self, t_end, x0=None, t0=0.0, key0=None, record=True, nsamp=200, gv0=None,
                  pending0=None, suppress0=None):
        """simulate from t0 to t_end (gate schedule repeated with period T).  x0: vector or
        {state name: value} (others from the element initial conditions).  nsamp = uniform
        samples per period T.  record='lazy' defers piece integrals and output totals until accessed.
        gv0: gate vector at t0+ ({gate: 0/1} or array; default: the
        schedule at t0+; a given gv0 is used as it is, the scheduled edges at exactly t0 are
        not applied on top of it); pending0: delayed trigger actions pending at t0,
        [(t_rel, gate, value), ...] with t_rel relative to t0 (e.g. res.info['pending'] of a
        steady state); suppress0: names of triggers that fired just before t0 (their crossing is
        not counted again).
        The Result has final_key, final_gv (gate vector at t_end+: the vector at the end of the
        run with the scheduled edges at exactly t_end applied, i.e. the gv0 of a continuation),
        final_pending ([(t_rel to t_end, gate, value)]) and final_suppress for continuing the run:
        transient(t2, t0=t_end, x0=res.x1, key0=res.final_key, gv0=res.final_gv,
        pending0=res.final_pending, suppress0=res.final_suppress) reproduces one run over
        (t0, t2).  With record=False the raw run dict is returned (states 'x', configuration
        'key', 'gv' = 'gv_next' = final_gv, 'gv_end' = the vector before the edges at t_end,
        'pending' with absolute times, 'suppress' as event ids)."""
        t_end = _V.real('transient', 't_end', t_end)
        t0 = _V.real('transient', 't0', t0)
        if not t_end > t0:
            _V.refuse('transient', 't_end', t_end, 'must be > t0 = %r' % t0)
        self._check()
        nsamp = _V.sample_count('transient', 'nsamp', nsamp, self.net.n + 1)
        self._check_gates()
        if self._use_cpp():
            return self._get_cpp().transient(
                self, t_end, x0=x0, t0=t0, key0=key0, record=record, nsamp=nsamp,
                gv0=gv0, pending0=pending0, suppress0=suppress0,
            )
        ops = TransientOperations(self._x_from, self._sample_times, self._gv_vec, self._pend_list,
                    self._supp_ids, self._run, self._edges_at, self._warn_stiff)
        return transient_run(ops, self.net.gate_names, self.trigger_registry.items,
            self.options.lazy_recording, partial(Result, self), t_end, x0, t0, key0, record, nsamp, gv0,
            pending0, suppress0)

    def set_symmetry(self, pairs=(), nodes=(), negate=(), keep=(), check=True):
        """declare the half-period symmetry of a symmetric converter, x(T/2) = S x(0) on the
        periodic orbit, for steady_state(symmetry=True) (shooting over T/2: about half the cost).

        pairs   element pairs that exchange their roles after T/2, e.g. ('Q1', 'Q3'),
                ('D5', 'D6'), ('Cj5', 'Cj6'); a MOSFET pair also pairs its body diodes and C_oss;
                an optional third entry gives the sign of the state map (+1 / -1)
        nodes   node pairs exchanged by the mirror, e.g. ('a', 'b'), ('r1', 's0'): the sign of
                the state map of every element follows from its terminals (image terminals in
                the same order: +1, swapped: -1)
        negate  elements mapped onto themselves with the opposite sign (e.g. the series tank
                Lr, Cr between the bridge legs: i(t + T/2) = -i(t))
        keep    elements mapped onto themselves with the same sign
        Elements not mentioned map onto themselves with the sign implied by 'nodes'.  A segment
        element (PWLR, PWLMap, Limiter) is declared by its own name with the sign of its input:
        sign -1 (a PWLR between mirrored nodes, or in negate) maps the ramp of breakpoint x onto
        the ramp of -x with the complementary state, +1 each ramp onto the ramp of the same
        breakpoint; an undetermined image or breakpoints that do not correspond are refused
        (PWLError naming the element).  The gates
        are mapped through the switch pairs; the schedule must satisfy
        gate_pi(g)(t + T/2) = gate_g(t).  check=True verifies the map functionally: from the
        state after two transient periods, the run over [T/2, T] from S x equals S times the run
        over [0, T/2] from x (to 1e-8 of the state scales).
        Returns the symmetry data (dict); remove with clear_symmetry()."""
        self._check()
        return declare_symmetry(self.net, self.ckt, self.trigger_registry.items, self.symmetry_state,
            self._sym_check_schedule, self._sym_check_traj, pairs, nodes, negate, keep, check)

    def clear_symmetry(self):
        if getattr(self, '_cpp_engine', None) is not None:
            self._cpp_engine.clear_symmetry()
        return clear_permutation(self.symmetry_state)

    def _sym_permute_key(self, sym, key):
        return permute_configuration(self.net, sym, key)

    def _sym_check_traj(self, sym, x=None, nper=2):
        if self._use_cpp():
            err, worst = self._get_cpp().check_symmetry_trajectory(self, x=x, nper=nper, sym_override=sym)
            sym['check_worst'] = worst
            return err
        return check_half_trajectory(self.net, self.timing.period, self._run, self._state_scale_vec, sym,
            x, nper)

    def _sym_check_schedule(self, sym):
        return check_half_schedule(self.timing.period, self.timing.edges, self.net.gate_names,
            self._gates_at, sym)

    def _sym_get(self, symmetry):
        return select_symmetry(self.symmetry_state, self.ckt, self.trigger_registry.items,
            self._sym_check_schedule, symmetry)

    @guarded
    def period_map(self, x0, key0=None, jac=True):
        """x(T) and the monodromy matrix dx(T)/dx(0) (exact, with saltation matrices)."""
        self._check()
        self._check_gates()
        if self._use_cpp():
            return self._get_cpp().period_map(self, x0, key0=key0, jac=jac)
        return period_map(self._x_from, self._run, self.timing.period, self.compiled, x0, key0, jac)

    def _scales(self):
        self._sync_scales()
        return shooting_scales(self.net, self.scales, self.timing.period)

    def _fd_jac(self, x, key, o, sc, T=None, **kw):
        return finite_difference_map(self.net, self.timing.period, self._run, x, key, o, sc, T, **kw)

    def _newton_step(self, J, F, key_start, delta=None, sc=None, conserved=None, products=0, drift_components=None):
        return newton_correction(self.net, self._alg, self._lstsq, J, F, key_start, delta, sc, conserved, products, drift_components)

    @staticmethod
    def _lstsq(A, b):
        return least_squares(A, b)

    def _struct_desc(self, gg, pss, sp):
        return discrete_structure(self.net.gate_names, self.trigger_registry.items, gg, pss, sp)

    def _structure_error(self, what, seq, descs, n_per, origin=None):
        return structure_error(self.timing.period, what, seq, descs, n_per, origin)

    def steady_state_autonomous(self, section, x0=None, gv0=None, t_max=None, tol=1e-9,
                                max_iter=40, n_init=5, nsamp=1000, record=True, verbose=False,
                                pending0=None, key0=None, suppress0=None, max_transient=3000,
                                nper=1, **kw):
        """autonomous periodic orbit (see _steady_state_autonomous_core for the method).  When a
        start state x0 is given and the solve with n_init > 0 initial section-to-section periods
        fails (e.g. after a parameter step of an unregulated self-oscillating converter the physical
        transient collapses the oscillation: 'section trigger did not fire'), the solve is
        repeated once from x0 without initial periods (Newton from the given state);
        info['n_init_retry'] then holds the first error (if the retry fails too, the first error is
        raised, with the retry's error as attribute n_init_retry_error).  For larger steps use
        continuation(sim, param, target, start=..., x0=..., section=section, gv0=..., pending0=...).
        time-varying sources: a periodic one is refused (it fixes the time base: use steady_state); aperiodic
        ones are refused unless aperiodic='hold' (held at t = 0); idle_in_steady_state laws are held at t = 0."""
        aperiodic = kw.pop('aperiodic', 'refuse')
        orbit = kw.pop('orbit', 'stable')
        if kw:
            raise TypeError('steady_state_autonomous() got unexpected keyword arguments %s' % sorted(kw))
        self._check()
        if self.timing.clocks:
            raise InputError('steady_state_autonomous: the circuit has clocks (%s), which fix the time base: use '
                             'steady_state' % ', '.join(self.net.gate_names[c[0]] for c in self.timing.clocks))
        if self.net.gen_list:
            from .waveforms import orbit_plan
            hold = orbit_plan(self.net.gen_list, self.timing.period, None, aperiodic, None, 0.0, autonomous=True)[1]
            prev = vars(self).get('_source_hold')
            self._source_hold = hold
            try:
                return self._steady_state_autonomous_dispatch(section, x0, gv0, t_max, tol, max_iter, n_init, nsamp,
                                                              record, verbose, pending0, key0, suppress0,
                                                              max_transient, nper, orbit)
            finally:
                self._source_hold = prev
        return self._steady_state_autonomous_dispatch(section, x0, gv0, t_max, tol, max_iter, n_init, nsamp, record,
                                                      verbose, pending0, key0, suppress0, max_transient, nper, orbit)

    def _steady_state_autonomous_dispatch(self, section, x0, gv0, t_max, tol, max_iter, n_init, nsamp, record,
                                          verbose, pending0, key0, suppress0, max_transient, nper, orbit):
        core = partial(self._steady_state_autonomous_core, orbit=orbit)
        if self._use_cpp():
            return core(
                section, x0=x0, gv0=gv0, t_max=t_max, tol=tol, max_iter=max_iter,
                n_init=n_init, nsamp=nsamp, record=record, verbose=verbose,
                pending0=pending0, key0=key0, suppress0=suppress0,
                max_transient=max_transient, nper=nper,
            )
        return autonomous_entry(core, section, x0, gv0, t_max, tol,
            max_iter, n_init, nsamp, record, verbose, pending0, key0, suppress0, max_transient, nper)

    def steady_state(self, *args, homotopy=None, **kw):
        """periodic steady state (arguments of _steady_state_core: x0, key0, tol, max_iter,
        n_init, nsamp, record, verbose, jacobian, max_transient, gv0, pending0, symmetry, origin,
        suppress0, nper).  homotopy: element name, or dict(param=..., start=..., steps=...,
        target=...), for an automatic continuation in that parameter when the direct solve fails
        (e.g. homotopy='RL' for a voltage multiplier at very light load): the present value is the
        target; the march starts at a converging value found by continuation().  Every failure
        class of the direct solve starts it (ConvergenceError / StructureError, ChatteringError,
        SingularConfigError, ConsistencyError, numpy LinAlgError), except SymmetryError and
        InputError (invalid arguments), which are raised at once.  When the homotopy
        fails too, the ConvergenceError carries engine_errors / last_engine_error / subharmonic of
        both attempts (subharmonic: the direct solve's diagnosis) and is chained to the
        continuation's error.  The outermost call reports the phase 'warm' (x0 given) or
        'cold' to the registered phase hook (set_phase_hook; no effect on the solve).
        Periodic attractor (no nper given, attractor=True, the default): when the time evolution leaves the unstable orbits of the base period and
        settles on a period-k pattern, the result is that period-k orbit, info['attractor'] names it
        (_steady_state_attractor); with nper given, the orbit of that period or UnstableOrbitError naming the pattern;
        an evolution that settles on no periodic pattern within max_transient periods raises UnstableOrbitError
        (aperiodic=True when no period-k pattern up to the pattern search's limit was found: the transient is the
        analysis of such an attractor)."""
        x0_ = kw['x0'] if 'x0' in kw else (args[0] if args else None)
        # no period requested: the attractor's is taken (attractor=False: the base period only, e.g. on a
        # continuation path, which follows one branch)
        follow = kw.pop('attractor', True) and kw.get('nper') is None and len(args) <= 15
        aperiodic = kw.pop('aperiodic', 'refuse')
        snap = kw.pop('snap', None)
        self._check()
        src_info = None
        restore = []
        prev_hold = vars(self).get('_source_hold')
        clocks = [(self.net.gate_names[c[0]], c[1]) for c in self.timing.clocks]
        if self.net.gen_list or clocks:
            # the orbit spans the common period of the schedule, the sources and the clocks: nper=None (the
            # default here) = the auto value; aperiodic sources refused or held; incommensurate refused or snapped
            from .waveforms import orbit_plan
            org = kw.get('origin', 'auto')
            t_hold = float(org) if isinstance(org, (int, float)) else (
                float(org[1]) if isinstance(org, tuple) and len(org) > 1 else 0.0)
            nper_eff, hold, snaps, src_info = orbit_plan(self.net.gen_list, self.timing.period, kw.get('nper'),
                                                         aperiodic, snap, t_hold, clocks=clocks)
            kw['nper'] = nper_eff
            for e, law in snaps:
                restore.append((e, e.p['law']))
                self.ckt._set_law(e, law)
            if snaps:
                self._check()
                hold = orbit_plan(self.net.gen_list, self.timing.period, nper_eff, aperiodic, None, t_hold,
                                  clocks=clocks)[1]
            self._source_hold = hold
        elif kw.get('nper') is None:
            kw.pop('nper', None)
        clock = self.instrument.clock
        tok = clock.enter('cold' if x0_ is None else 'warm')
        try:
            out = self._steady_state_attractor(args, homotopy, kw) if follow else \
                self._steady_state_entry(*args, homotopy=homotopy, **kw)
        finally:
            clock.leave(tok)
            if src_info is not None:
                self._source_hold = prev_hold
                for e, law in restore:
                    self.ckt._set_law(e, law)
                if restore:
                    self._check()
        if src_info is not None:
            info = out.info if hasattr(out, 'info') else (out[2] if isinstance(out, tuple) and len(out) > 2 else None)
            if isinstance(info, dict):
                info.update(src_info)
        # (compatibility) the event tolerance and the module settings this solve used
        info = out.info if hasattr(out, 'info') else (out[2] if isinstance(out, tuple) and len(out) > 2 else None)
        if isinstance(info, dict):
            info['tol_event'] = float(self.timing.tolerance)
            info['settings'] = dict(getattr(self, '_tunables_used', None) or current_tunables())
        return out

    def _steady_state_attractor(self, args, homotopy, kw):
        """The orbit the plain call returns is the circuit's periodic attractor: when the time evolution from the
        start leaves the unstable period-nper orbits and settles on a period-k pattern (k a multiple of nper,
        UnstableOrbitError.subharmonic), the result is the period-k orbit, solved from the same start as an orbit of
        k periods; info['attractor'] = dict(kind='period-k' (k in periods T), periods=k, base_nper, left (largest
        multipliers of the period-nper orbits left on the way)).  Only when no nper was given (steady_state); with
        orbit='any' and symmetry=True the orbit of the base period is solved."""
        try:
            return self._steady_state_entry(*args, homotopy=homotopy, **kw)
        except UnstableOrbitError as err:
            base = kw.get('nper') or 1
            k = getattr(err, 'subharmonic', None)
            if kw.get('orbit', 'stable') == 'any' or kw.get('symmetry') or not k or k <= base or k % base:
                raise
            left = [float(o_['mu_max']) for o_ in (getattr(err, 'unstable', None) or [])
                    if isinstance(o_, dict) and 'mu_max' in o_]
            try:
                out = self._steady_state_entry(*args, homotopy=homotopy, **dict(kw, nper=int(k)))
            except PWLError as err2:
                raise err2 from err
        info = out.info if hasattr(out, 'info') else (out[2] if isinstance(out, tuple) and len(out) > 2 else None)
        if isinstance(info, dict):
            info['attractor'] = dict(kind='period-%d' % int(k), periods=int(k), base_nper=int(base), left=left)
        return out

    def _steady_state_entry(self, *args, homotopy=None, **kw):
        """Try a direct solve, then an explicitly requested continuation."""
        if homotopy is None:
            return self._steady_state_core(*args, **kw)
        import inspect
        ba = inspect.signature(self._steady_state_core).bind(*args, **kw)
        ka = dict(ba.arguments)
        try:
            return self._steady_state_core(*args, **kw)
        except (SymmetryError, InputError, EventDensityError):
            raise
        except (PWLError, np.linalg.LinAlgError) as err:
            # every failure class of the direct solve starts the homotopy (ConvergenceError,
            # StructureError, ChatteringError, SingularConfigError, ConsistencyError, numpy
            # LinAlgError)
            spec = dict(homotopy) if isinstance(homotopy, dict) else dict(param=homotopy)
            param = spec.pop('param')
            get, set_ = _param_access(self, param)
            target = spec.pop('target', get())
            if target is None:
                raise InputError('homotopy with a setter needs dict(param=setter, target=..., start=...)')
            for k_ in ('gv0', 'pending0', 'suppress0'):
                ka.pop(k_, None)
            x0_ = ka.pop('x0', None)
            key0_ = ka.pop('key0', None)
            spec.setdefault('start', 'auto')
            try:
                return continuation(self, param, target, x0=x0_, key0=key0_, **spec, **ka)
            except ConvergenceError as err2:
                e3 = ConvergenceError('%s: %s -- homotopy in %s failed too: %s'
                                      % (type(err).__name__, err, param, err2))
                direct = isinstance(err, ConvergenceError)
                e3.engine_errors = (getattr(err, 'engine_errors', 0) if direct else 1) + \
                    getattr(err2, 'engine_errors', 0)
                e3.last_engine_error = getattr(err2, 'last_engine_error', None) or (
                    getattr(err, 'last_engine_error', None) if direct else
                    '%s: %s' % (type(err).__name__, str(err)[:240]))
                e3.subharmonic = getattr(err, 'subharmonic', None) or getattr(err2, 'subharmonic', None)
                raise e3 from err2

    def steady_state_continuation(self, param, target, **kw):
        """steady state at param = target by continuation (see the module function
        continuation(sim, param, target, ...))"""
        return continuation(self, param, target, **kw)

    @guarded
    def _steady_state_core(self, x0=None, key0=None, tol=1e-9, max_iter=300, n_init=3, nsamp=1000,
                           record=True, verbose=False, jacobian='exact', max_transient=3000,
                           gv0=None, pending0=None, symmetry=False, origin='auto',
                           suppress0=None, nper=1, orbit='stable', route=None):
        """periodic steady state x(T) = x(0) by shooting.

        What is returned.  A circuit can have several periodic orbits (a hardening resonance at one drive frequency,
        a converter on two branches of its load curve), stable ones and unstable ones between them.  From a start
        state (x0, else the default state after n_init plain periods):
        - route='evolve' (the default with orbit='stable'): the orbit the circuit's own time evolution from the
          start settles to.  Plain periods from the start, and before every block of 25 periods (the first one
          before any period) a local Newton attempt from the evolved state with full steps that must each contract
          the correction by at least 1/2 (the state lies in the region where Newton converges to the orbit next to
          it); the first acceptable orbit reached this way is the result, found long before the transient itself
          has decayed along its slow modes.  From a start next to an orbit (a warm start) the first local attempt
          converges at once; where several stable orbits coexist the result is the one the transient from that
          start reaches, the same on both backends.
        - route='newton' (the default with orbit='any'): the globalised Newton iteration below runs from the
          start.  An acceptable orbit it converges to is the result; an orbit that is not acceptable is left: the
          start of a time evolution is the orbit displaced by 1e-3 (in the globalisation measure) along its growing
          direction (eigenvector of the largest multiplier, of the worst side of a grazing orbit), on the side of
          the start state, and the result is the first acceptable orbit that evolution reaches.  Which stable orbit
          this is depends on Newton's path (its basin of the start), not on the circuit's time evolution.
        - orbit='any': the orbit the route converges to whatever its stability (an unstable orbit is a legitimate
          object of analysis: boundaries, saddle-node points).
        Acceptable (periodic.orbit_acceptable): stability 'stable' or 'neutral' (largest Floquet multiplier |mu| <= 1
        within the rounding bound of the monodromy), or 'grazing' with every side stable or neutral.  'grazing': the
        orbit lies on a border of the piecewise smooth period map (a fragile contact: a guard touching zero, a
        zero-duration contact, simultaneous events whose order flips; periodic.classify_orbit), where only
        one-sided monodromies exist; info['floquet']['sides'] lists them.
        No acceptable orbit within max_transient periods of evolution: UnstableOrbitError (a ConvergenceError; it
        carries the orbits left or met, the grazing ones named by their one-sided multipliers, and the period-k
        pattern the transient approaches, when there is one).  info['floquet'] = dict(mu_max, stability 'stable' |
        'neutral' | 'unstable' | 'grazing', mu_top, bound, held[, sides, probe]); info['orbit_search'] = dict(route,
        orbit, left (the orbits left: mu_max, mu_top, x0 at the shooting origin, stability), met, grazing,
        grazing_orbits, side (+1 / -1 of the displacement, 0 without), evolve_periods, local_attempts,
        local_steps, classify_runs (runs of the stability classification), border_candidates (borders from the orbits'
        records), border_screened (those no probe can reach: not probed)).

        Convergence test: besides the period residual r = max_i |F_i| / scale_i, F = x(T) - x(0)
        (accumulated from the exact sub-step increments, so that it is accurate also along slow
        modes), the Newton correction e = max_i |dx_i| / scale_i, dx = (I - J)^-1 F with the
        exact monodromy J, i.e. the distance to the orbit: along a slow Floquet mode
        mu ~ 1 - T/tau (large output capacitor with a bleeder) the residual is (1 - mu) times
        smaller than the error.  scale_i = max |x_i(t)| over the period, at least 1e-3 of the circuit
        scale of its class (periodic.shooting_scales).  Converged when r <= tol and e <= tol.
        With conserved quantities held (info['conserved']) r is the residual of the equations the
        bordered Newton system solves: F / scale without its component along the held quantities (no step can
        change it; it is the period map's rounding along a multiplier-1 direction, reported as
        info['conserved_residual']) and the distance of each held quantity to its value.

        Iteration (route 'newton'): Newton with the exact monodromy (saltation matrices at state events; finite
        differences with jacobian='fd' or after grazing events), damped by Deuflhard's affine covariant strategy:
        a step is accepted when the simplified correction (old Jacobian, trial residual) is at most 1 - lambda/4
        of the full one (restricted monotonicity), the damping factor is predicted from the previous step and
        corrected from the curvature estimate.  Every decision of the iteration is taken in the globalisation
        measure (periodic.measure_scales: the RMS of the unknowns in the circuit scale of their class, without
        floors), so no constant of the convergence scales changes the path.  When Newton fails (event pattern
        changing with the state: border collisions, grazing contacts at light load) the solver switches to
        pseudo-transient continuation (I/delta - (J - I)) dx = F, which turns into Newton near the solution;
        implicit stepping that does not progress switches to Anderson-accelerated period iteration (the plain
        period step is always accepted), back to Newton after a 10x residual reduction.  Stagnation (neither the
        residual nor the correction halved within 60 iterations) switches to the last resort, plain transient
        periods (no Jacobian) in blocks of 25 with a Newton retry after each block, up to max_transient periods.
        ConvergenceError when that stagnates too or the budget is used up (continuation() /
        steady_state_continuation() solve such cases from a nearby one).

        Discrete state carried from period to period: the configuration (key), the gate vector
        (gates driven by triggers keep their value across t = T; scheduled edges at t = 0 apply)
        and the delayed trigger actions still pending at t = T.  The times of the pending actions
        are unknowns of the shooting problem next to the states (augmented Newton system with
        the exact time sensitivities); gv0 / pending0 = [(t, gate, value), ...] give their
        initial values (default: schedule at 0+, none).
        symmetry=True: shooting over T/2 with x(T/2) = S x(0) (declared by set_symmetry());
        the recorded Result still covers the full period, info['symmetry_residual'] is
        max |x(T) - x(0)| / scale of that full period and info['symmetry_error'] the distance of
        the symmetric solution to the periodic orbit, max |dx| / scale with the full-period
        Newton correction dx = (I - J_G^2)^-1 (x(T) - x(0)) (J_G: monodromy of the symmetric half
        map; the residual alone under-reports the distance by 1/(1 - mu) along slow modes).
        Exactly symmetric circuits give symmetry_error at the event-location level (<= 1.2e-8
        in the tests); above max(1e2 tol, 1e-7) a UserWarning, above max(1e3 tol, 1e-6)
        SymmetryError (the declared symmetry does not hold here, e.g. a source changed after
        set_symmetry()); symmetry='fallback' instead solves over the full period from the
        corrected state (info['symmetry_fallback'], info['symmetry'] = False).
        origin: start time s of the shooting interval [s, s + T].  'auto' (default) keeps s = 0
        unless delayed trigger actions are pending at the boundary (after the initial periods,
        or when the discrete structure does not settle, e.g. an action landing at T on an
        unstable orbit); then s is moved to a scheduled edge of a trigger-driven gate outside
        every pending interval, or the middle of the longest interval without pending actions.
        A number s: fixed origin; ('auto', s): start at s, automatic shifts allowed.  With an
        origin s != 0, x0 / key0 / gv0 / pending0 / suppress0 refer to t = s.  The converged
        orbit is transferred to t = 0 for the returned x0 / Result (info['origin'] = s;
        info['origin_state'] = dict(x0, key0, gv0, pending0, suppress0) at t = s, the warm start
        of a nearby solve with origin=('auto', s), as continuation() does).
        Returns a Result (record=True) or (x0, key, info)."""
        tol = _V.real('steady_state', 'tol', tol, lo=0.0, lo_open=True)
        max_iter = _V.integer('steady_state', 'max_iter', max_iter, lo=1)
        n_init = _V.integer('steady_state', 'n_init', n_init, lo=0)
        nsamp = _V.sample_count('steady_state', 'nsamp', nsamp, self.net.n + 1)
        max_transient = _V.integer('steady_state', 'max_transient', max_transient, lo=0)
        nper = _V.integer('steady_state', 'nper', nper, lo=1)
        if orbit not in ('stable', 'any'):
            raise InputError("steady_state: orbit must be 'stable' or 'any'")
        if route is None:
            route = 'newton' if orbit == 'any' else 'evolve'
        if route not in ('newton', 'evolve'):
            raise InputError("steady_state: route must be 'newton' or 'evolve'")
        self._check()
        self._check_gates()
        t_org = float(origin) if isinstance(origin, (int, float)) else (
            float(origin[1]) if isinstance(origin, tuple) else 0.0)
        if gv0 is None:
            gv0 = self._start_gates(x0, None, t_org)
        rho = self._steady_event_rtol(tol)
        with self._event_rtol(rho):
            if self._use_cpp():
                out = self._get_cpp().steady_state(
                    self, x0=x0, key0=key0, tol=tol, max_iter=max_iter, n_init=n_init,
                    nsamp=nsamp, record=record, verbose=verbose, jacobian=jacobian,
                    max_transient=max_transient, gv0=gv0, pending0=pending0, symmetry=symmetry,
                    origin=origin, suppress0=suppress0, nper=nper, orbit=orbit, route=route,
                )
            else:
                shoot = ShootingSteps(self._x_from, self._run, self._scales, self._newton_step, self._alg,
                                      max(1, int(round(self.timing.period / self.h_base))), self._kind_scale_vec,
                                      self.run_state)
                discrete = DiscreteOrbit(self._gv_vec, self._pend_list, self._pend_public,
                        self._supp_ids, self._struct_desc, self._structure_error)
                outcomes = OrbitOutput(self._sample_times, self._warn_stiff, self.configuration_count)
                half_wave = HalfWaveShooting(self._sym_get, self._sym_permute_key,
                        self._steady_state_core, self._gates_at, self._edges_at)
                out = solve_driven_orbit(self.net, self.timing, self.trigger_registry.items, self.options,
                    self.scales, self.instrument, shoot, discrete, outcomes, half_wave, partial(Result, self),
                    x0, key0, tol, max_iter, n_init, nsamp, record, verbose, jacobian, max_transient, gv0,
                    pending0, symmetry, origin, suppress0, nper, orbit, route)
        info = out.info if hasattr(out, 'info') else (out[2] if isinstance(out, tuple) and len(out) > 2 else None)
        if isinstance(info, dict):
            info['bisect_rtol'] = rho
        return out

    def _steady_event_rtol(self, tol):
        """the event-location tolerance of a steady-state solve at tol: bisect_rtol, at most tol, at least the
        rounding unit eps.  Every located event leaves the period map with an error of up to bisect_rtol of the
        scale of each state it moves (the event state is refined until no state changes by more across the bisection
        bracket), and the residual of the map F = x(T) - x(0), judged in the same state scales, cannot be reduced
        below that noise: a solve whose tol is below bisect_rtol stagnates at the event noise.  A relative state change
        below eps is not representable, so the refinement stops there; a tol below what the map then resolves is
        not refused but reported by the convergence test (ConvergenceError when r or e stays above tol)."""
        return max(MACHINE_EPSILON, min(float(self.bisect_rtol), float(tol)))

    @contextlib.contextmanager
    def _event_rtol(self, rho):
        """bisect_rtol = rho for the duration of a solve (both backends read it at the solve's synchronisation)"""
        own = vars(self)
        had = 'bisect_rtol' in own
        prev = own.get('bisect_rtol')
        self.bisect_rtol = rho
        try:
            yield
        finally:
            if had:
                self.bisect_rtol = prev
            else:
                own.pop('bisect_rtol', None)

    @guarded
    def _steady_state_autonomous_core(self, section, x0=None, gv0=None, t_max=None, tol=1e-9,
                                      max_iter=40, n_init=5, nsamp=1000, record=True,
                                      verbose=False, pending0=None, key0=None, suppress0=None,
                                      max_transient=3000, nper=1, orbit='stable'):
        """autonomous periodic orbit (no time-based gating): the period starts right after the
        trigger 'section' fired (its action applied; with a delay: its action pending) and ends
        when it fires again.  Newton on the Poincare map with the exact projected monodromy.
        orbit='stable' (default): an orbit whose Poincare map has a multiplier beyond 1 is refused with
        UnstableOrbitError (carrying it); orbit='any' returns it (info['floquet'] reports its stability).
        Delayed actions of other triggers (dead times, overlaps, comparator delays) may be
        pending at the section: their times relative to the section are unknowns of the
        Poincare map next to the states, the gate vector at the section is carried as discrete
        state (gv0, pending0 = [(t, gate, value), ...] give the initial values).
        Converged when the Poincare residual r = max |F_i| / scale_i AND the Newton correction
        e = max |dx_i| / scale_i, dx = (I - J)^-1 F (the distance to the orbit; along a slow
        Floquet mode mu ~ 1 - P/tau it is r / (1 - mu)) are <= tol, followed by one polishing
        Newton step (as steady_state).  Line search: sufficient decrease of r or natural
        monotonicity (the simplified correction with the old Jacobian decreases).  When Newton
        fails (no acceptable step, or three strongly damped steps in a row) plain section-to-
        section periods (physical transient) are run in blocks of 25, 50, 100, ... periods with a
        Newton retry after each block, up to max_transient periods in total.
        info: period, pending (at the section), gv0, suppress, key (configuration at the
        section), iterations, residual, error_estimate, history, error_history, picard_periods.
        Returns a Result (record=True; Result.key_start = configuration at the section) or
        (x, period, info)."""
        self._check()
        self._check_gates()
        if gv0 is None:
            gv0 = self._start_gates(x0, None, 0.0)
        if orbit not in ('stable', 'any'):
            raise InputError("steady_state_autonomous: orbit must be 'stable' or 'any'")
        rho = self._steady_event_rtol(float(tol))
        with self._event_rtol(rho):
            if self._use_cpp():
                out = self._get_cpp().steady_state_autonomous(
                    self, section, x0=x0, gv0=gv0, t_max=t_max, tol=tol, max_iter=max_iter,
                    n_init=n_init, nsamp=nsamp, record=record, verbose=verbose,
                    pending0=pending0, key0=key0, suppress0=suppress0,
                    max_transient=max_transient, nper=nper, orbit=orbit,
                )
            else:
                shoot = ShootingSteps(self._x_from, self._run, self._scales, self._newton_step, self._alg,
                                      max(1, int(round(self.timing.period / self.h_base))), self._kind_scale_vec)
                discrete = DiscreteOrbit(self._gv_vec, self._pend_list, self._pend_public,
                        self._supp_ids, self._struct_desc, self._structure_error)
                outcomes = OrbitOutput(self._sample_times, self._warn_stiff, self.configuration_count)
                out = solve_section_orbit(self.net, self.timing, self.trigger_registry.items, self.options,
                    self.scales, self.instrument, shoot, discrete, outcomes, partial(Result, self), section, x0,
                    gv0, t_max, tol, max_iter, n_init, nsamp, record, verbose, pending0, key0, suppress0,
                    max_transient, nper, orbit)
        info = out.info if hasattr(out, 'info') else (out[2] if isinstance(out, tuple) and len(out) > 2 else None)
        if isinstance(info, dict):
            info['bisect_rtol'] = rho
        return out


# Private methods through which the Python numerical layers call back into the Simulator (_run, _newton_step,
# _scales, _fd_jac, _interval, _resolve, ...).  The C++ core runs the whole solve inside the library and cannot
# call a replaced one, so a simulator whose private method is replaced on the instance or on a class (tests patch
# _run / _newton_step to inject failures) runs on the Python backend.
_PRIVATE_HOOKS = {name: obj for name, obj in vars(Simulator).items()
                  if name.startswith('_') and not name.startswith('__')
                  and (callable(obj) or isinstance(obj, (staticmethod, classmethod)))}
_PRIVATE_HOOK_NAMES = frozenset(_PRIVATE_HOOKS)


def _private_hooks_replaced(sim):
    d = getattr(sim, '__dict__', None)
    if d and not _PRIVATE_HOOK_NAMES.isdisjoint(d):
        return True
    cls = type(sim)
    if cls is not Simulator:
        for base in cls.__mro__:
            if base is Simulator:
                break
            if not _PRIVATE_HOOK_NAMES.isdisjoint(vars(base)):
                return True
    own = vars(Simulator)
    for name, obj in _PRIVATE_HOOKS.items():
        if own.get(name) is not obj:
            return True
    return False


def _fha_states(sim, r, bias):
    from .ac import phasor_states
    return phasor_states(sim.net.phasor_state_inputs(), r, bias)


def fha_initial_state(sim, freq, drive, states=None, replace=None, bias=None, dc=None):
    """initial state for steady_state from a first-harmonic (FHA) phasor solution of the same
    netlist (ac_analysis): every capacitor voltage, inductor current and block state at t = 0 is Re{X} of
    its phasor (x(t) = Re{X e^{j w t}}), CQ charges at their bias plus the small-signal swing, diode
    charges 0; dc = {state name: value} adds dc components (e.g. output capacitor voltages,
    dc-blocking capacitor offsets) that a phasor solution cannot provide.  The drive phase must
    refer to the gate schedule's t = 0: a bridge voltage +V on (0, T/2), -V on (T/2, T) has the
    fundamental (4V/pi) sin(w t), i.e. drive amplitude -4jV/pi.  Returns {state name: value}
    for steady_state(x0=...)."""
    from .ac import ac_analysis, initial_phasor_readout
    bias = dict(bias or {})
    r = ac_analysis(sim.ckt, freq, drive=drive, states=states, replace=replace, bias=bias)
    sim._check()
    return initial_phasor_readout(sim.net.phasor_state_inputs(), r, bias, dc)


def restore_recorded_circuit(client, net, period, configurations):
    """Supply recording context for a file or client using the flat Result layout."""
    if net is None:
        return client.recording_context().circuit
    return RecordedCircuit(net, period, net.ckt.elements, configurations, client._dyn,
                           ObservationLayout(*net.observation_inputs()), net.event_log_inputs())


def continuation(sim, param, target, start=None, x0=None, key0=None, steps=None, scale='auto',
                 max_halvings=10, record=True, verbose=False, section=None, **kw):
    """steady state at param = target by natural-parameter continuation (see _continuation_core);
    the period-k diagnosis of failed solves (Simulator._ss_subharmonic) is off during the march,
    whose failed steps are halved.  reports the phase 'homotopy' to the registered phase hook (set_phase_hook)"""
    had = '_ss_subharmonic' in sim.__dict__
    old = sim.__dict__.get('_ss_subharmonic')
    sim._ss_subharmonic = False
    instrument = getattr(sim, 'instrument', None)
    clock = process_clock if instrument is None else instrument.clock
    tok = clock.enter('homotopy', force=True)
    try:
        return _continuation_core(sim, param, target, start=start, x0=x0, key0=key0, steps=steps,
                                  scale=scale, max_halvings=max_halvings, record=record,
                                  verbose=verbose, section=section, _instrument_clock=clock, **kw)
    finally:
        clock.leave(tok)
        if had:
            sim._ss_subharmonic = old
        else:
            del sim._ss_subharmonic
