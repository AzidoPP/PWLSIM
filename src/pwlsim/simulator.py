import copy
import inspect
import math
import warnings
from dataclasses import replace

import numpy as np

from . import validate as _V
from .constants import EV_CQDN, EV_CQUP, EV_TRIG, EVENT_NAMES, current_tunables
from .engine import Engine
from .errors import ConvergenceError, EventDensityError, InputError, PWLError, SymmetryError, UnstableOrbitError
from .homotopy import _param_access, march, orbit_info
from .instrument import Instrumentation, guarded
from .mna import CompiledCircuit, CompiledNetwork
from .netlist import (
    Circuit, GateTiming, TriggerRegistry, edges_at, gate_snapshot, gate_vector, gates_at, interior_edges, pending_gates,
)
from .options import EXTRA_PROFILES, EXTRA_SWITCHES, OPTIONS, PeriodicOptions, in_force, settings
from .result import ObservationLayout
from .run_state import RunState
from .segments import MODE_EVENTS
from .symmetry import SymmetryState, check_half_schedule, clear_permutation, declare_symmetry, select_symmetry


PICKLE_LAYOUT = 7       # what a pickled Simulator (a Result holds its Simulator) contains; raised with every change


def owned_field(group, name):
    """Attribute assignment and deletion on the Simulator act on the owning state object."""
    return property(lambda sim: getattr(getattr(sim, group), name),
                    lambda sim, value: setattr(getattr(sim, group), name, value),
                    lambda sim: delattr(getattr(sim, group), name))


def _unpickled(cls, layout):
    """the Simulator that a pickle fills with its state, refused before any of the state is built when the pickle was
    written with another object layout"""
    if layout != PICKLE_LAYOUT:
        raise InputError('Simulator: a pickle written with another object layout than this pwlsim reads (layout %s, '
                         'not %d): build the simulator, and solve its results, again' % (layout, PICKLE_LAYOUT))
    return object.__new__(cls)


class Simulator:
    """exact PWL simulator of a Circuit with periodic time-based gating.

    Simulator(ckt, T, gates, steps=200, h=T/steps, n_osc=12, chunk=64, levels=50, precision=...)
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
      The other settings, their defaults and the environment variables that state them: options.py.  All are resolved at
      construction and are attributes of the simulator from then on.
    Changing V/I values (ckt.set) or the timing (set_timing) keeps all caches.

    Memory : the per-configuration caches are bounded.
      cache_mb  byte budget of the propagation data of the configurations (dyadic step tables of 2 L N^2 numbers and
                the powers filled so far, 0.5-2 MB at N = 20-35); least recently used
                configurations beyond it are dropped and rebuilt on demand (bit-identical: same inputs, same
                operations).  Default PWLSIM_CACHE_MB or 384.
      alg_mb    budget of the algebraic structures of the configurations (state matrix, output map, event rows,
                ~50-200 kB each) and of the LU cache; above it the whole configuration cache is cleared at the
                start of the next public call (steady_state, steady_state_autonomous, transient, period_map),
                never inside one.  Default PWLSIM_ALG_MB or 256.
    Results stay valid after either: they keep their configurations and dropped data is built again on demand.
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

    __slots__ = ('__dict__', '__weakref__', 'timing', 'compiled', 'trigger_registry',
                 'symmetry_state', 'instrument', 'sweep_state', '_engine')

    T = owned_field('timing', 'period')
    gates = owned_field('timing', 'gates')
    g0 = owned_field('timing', 'initial')
    edges = owned_field('timing', 'edges')
    tol_t = owned_field('timing', 'tolerance')
    ckt = owned_field('compiled', 'circuit')
    net = owned_field('compiled', 'network')
    triggers = owned_field('trigger_registry', 'items')
    stats = owned_field('instrument', 'stats')

    stamp_hook = None           # post-allocation stamp hook f(net), called at the end of every compilation

    def __new__(cls, *args, **kw):
        if not args and not kw:
            # a pickle that states no object layout calls this without arguments, before any of its state is built
            _, *parameters = inspect.signature(cls.__init__).parameters.values()
            missing = [p.name for p in parameters
                       if p.default is p.empty and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)]
            if missing:
                raise InputError('%s: missing %s (a pickle that states no object layout, which this pwlsim does not '
                                 'read, ends here too: build the simulator, and solve its results, again)'
                                 % (cls.__name__, ' and '.join(missing)))
        return super().__new__(cls)

    def __init__(self, ckt, T, gates=None, steps=None, h=None, n_osc=None, chunk=None, levels=None,
                 scan=None, tol_event=None, reduce=None, hump=None, cache_mb=None, alg_mb=None,
                 stamp_hook=None, precision=None):
        self._initialize_owners()
        if not isinstance(ckt, Circuit):
            _V.refuse('Simulator', 'ckt', ckt, 'must be a pwlsim.Circuit')
        T = _V.real('Simulator', 'period', T, lo=0.0, lo_open=True)
        vars(self).update(settings(type(self), steps=steps, h_base=h, n_osc=n_osc, chunk=chunk, levels=levels, scan=scan,
                                   tol_event=tol_event, reduce=reduce, hump=hump, cache_mb=cache_mb, alg_mb=alg_mb,
                                   precision=precision))
        if self.h_base is None:
            self.h_base = T / self.steps
        if stamp_hook is not None:
            self.stamp_hook = stamp_hook
        self.ckt = ckt
        self._compile()
        self.set_timing(T, gates)

    # ------------------------------------------------------------------ setup / caches
    def _compile(self):
        self.net = CompiledNetwork(self.ckt)
        self.compiled.observations = ObservationLayout(*self.net.observation_inputs())
        # the comparators of the circuit are triggers ahead of the triggers added by add_trigger
        self.trigger_registry.set_circuit(self.net.coefficients, self.net.gate_names, self.net.circuit_triggers)
        hook = self.stamp_hook
        if hook is not None:
            tail = self.net.G0_tail
            if tail is not None:
                before = self.net.G0.copy()
            hook(self.net)
            if tail is not None:
                tail[self.net.G0 != before] = 0.0
                if not np.any(tail):
                    self.net.G0_tail = None

    def _initialize_owners(self):
        self.timing = GateTiming()
        self.compiled = CompiledCircuit()
        self.trigger_registry = TriggerRegistry()
        self.symmetry_state = SymmetryState()
        self.instrument = Instrumentation()
        self.sweep_state = None
        self._engine = None

    def set_extras(self, profile=None, **switches):
        """Select the optional output extras of this simulator: a profile ('full' = all on, 'search' = all off)
        and / or single switches (exact_peaks, refine_moments, refine_samples).  Results record the switches of
        their simulator at recording time (Result.extras, None = 'full')."""
        values = {}
        if profile is not None:
            if profile not in EXTRA_PROFILES:
                raise InputError('extras profile must be one of %s' % sorted(EXTRA_PROFILES))
            values.update(dict.fromkeys(EXTRA_SWITCHES, EXTRA_PROFILES[profile]))
        for name, value in switches.items():
            if name not in EXTRA_SWITCHES:
                raise InputError('unknown extras switch %r (switches: %s)' % (name, ', '.join(EXTRA_SWITCHES)))
            values[name] = bool(value)
        vars(self).update(values)
        return self.extras()

    def extras(self):
        """{switch: bool} of the optional output extras in force."""
        return {name: bool(getattr(self, name)) for name in EXTRA_SWITCHES}

    def _synced_engine(self, hold=None, symmetry=None):
        """the engine of the core, up to date with the circuit and the settings; hold, symmetry: those of a periodic solve"""
        engine = self._engine or Engine()
        engine.sync(self, hold, symmetry)
        self._engine = engine
        return engine

    def __reduce_ex__(self, protocol):
        return _unpickled, (type(self), PICKLE_LAYOUT), self.__getstate__()

    def __setstate__(self, state):
        fields, owners = state
        vars(self).update(fields)
        for name, value in owners.items():
            setattr(self, name, value)

    def __copy__(self):
        """another simulator of the same circuit, with settings and caches of its own"""
        return copy.deepcopy(self, {id(shared): shared for shared in (self.ckt, *self.ckt.elements)})

    def configuration_count(self):
        return 0 if self._engine is None else self._engine.configuration_count()

    def clear_cache(self):
        """Release all configuration data. Retained records keep their configurations."""
        if self._engine is not None:
            self._engine.clear_cache()

    def cache_stats(self):
        """configurations, propagators, factorizations, their bytes and budgets, evictions and clears of the core's cache"""
        return (self._engine or self._synced_engine()).cache_stats()

    def prepare_public_call(self):
        # (compatibility) module-level settings assigned on the package take effect at the next solve
        self.timing.refresh_tolerance(self.tol_event)
        self._tunables_used = current_tunables()
        if self._engine is not None:
            # Trim the existing cache only. Synchronization needs the new
            # generator layout built by _check after a source law change.
            self._engine.trim_cache()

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
        self._check()
        return self._synced_engine().configuration(self, key)

    def _check(self):
        if self.ckt.version != self.net.version:
            self._compile()
            self.trigger_registry.rebind(self.net.coefficients, self.net.gate_names)
            self.set_timing(self.T, self.gates)
        elif self.track_gate_edits and self.timing.compiled_inputs != gate_snapshot(self.gates, self.net.gate_names):
            self.set_timing(self.T, self.gates)

    def _source_group(self, hold=None):
        """runtime of the generators (closed-form anchors, merged event stream) for the live source laws, those of hold
        ({generator: time}, of a periodic solve) excluded; None without time-varying sources"""
        net = self.net
        if not net.gen_list:
            return None
        hold = hold or {}
        sig = (net.version, self.ckt.src_version, tuple(sorted(hold.items())))
        grp = self._src_group
        if grp is None or grp[0] != sig:
            from .waveforms import SourceGroup
            entries = [(off, e.p['law'].gens[gi]) for (e, gi, off, g) in net.gen_list]
            grp = (sig, SourceGroup(entries, hold.keys()))
            self._src_group = grp
        return grp[1]

    _src_group = None      # (signature, SourceGroup) of the live source laws
    _tunables_used = None  # module settings in force at the last public call

    def set_timing(self, T, gates=None):
        """Compile a new period and gate schedule, retaining configuration data."""
        T = _V.real('set_timing', 'period', T, lo=0.0, lo_open=True)
        self.timing.configure(T, gates, self.net.gate_names, self.tol_event, self.track_gate_edits, self.net.discrete)

    def _check_gates(self):
        self.timing.check_driven(self.net.gate_names, self.net.sw_el, self.trigger_registry.items)

    def add_trigger(self, name, expr, gate, value, direction=1, delay=0.0, const=0.0):
        """Register a state crossing and its delayed gate action."""
        self._check()
        disc = self.net.discrete
        if disc is not None and gate in self.net.gate_names and self.net.gate_names.index(gate) in disc.driven:
            raise InputError('trigger %r: bit %r is written by the discrete layer of the circuit' % (name, gate))
        return self.trigger_registry.add(self.net.coefficients, self.net.gate_names, name, expr, gate, value, direction, delay, const)

    def _gates_at(self, t):
        return gates_at(self.timing.period, self.timing.initial, self.timing.edges, t, self.timing.clocks)

    def _gv_vec(self, gv0):
        return gate_vector(self.timing.initial, self.net.gate_names, gv0)

    def _network_active(self):
        """active elements in the compiled network (core controlled sources, blocks): the instantaneous solver
        checks the alternative modes of ports that are not certified passive"""
        return bool(self.net.blocks) or any(e.kind in ('E', 'G') for e in self.ckt.elements)

    def _run(self, x0, t0, t1, **request):
        """one run that is not recorded (engine.Engine.run_raw)"""
        self._check()
        self._check_gates()
        return self._synced_engine().run_raw(self, x0, t0, t1, **request)

    def _stated(self, owner, start, **given):
        """the RunState `start` of a public call, checked (of this circuit, and nothing of the start given beside it), and the
        state vector a run takes from it"""
        beside = [name for name, value in given.items() if value is not None]
        if not isinstance(start, RunState):
            _V.refuse(owner, 'start', start, 'must be a RunState (Result.end_state)')
        if beside:
            raise InputError('%s: start is the whole state of a run; not together with %s (RunState.replace changes a state)'
                             % (owner, ', '.join(beside)))
        self._check()
        start.check(owner, self.net.run_names(self.trigger_registry.items))
        x = np.zeros(self.net.n)
        x[:len(start.x)] = start.x
        if len(start.x) + len(start.x_sources) == len(x):
            x[len(start.x):] = start.x_sources
        return start, x

    def _run_start(self, owner, start, **given):
        """_stated of a run, which takes the laws of the sources as they are; a periodic solve repeats them"""
        start, x = self._stated(owner, start, **given)
        start.check_sources(owner, [(e.name, e.p['law'].gens[gi]) for e, gi, _, _ in self.net.gen_list], self.timing.tolerance)
        return start, x

    def _x_from(self, x0):
        """a state vector from a vector, {state or element name: value} over the initial conditions, or None (these)"""
        net = self.net
        if x0 is None:
            return net.x0_default.copy()
        if isinstance(x0, dict):
            x = net.x0_default.copy()
            for name, value in x0.items():
                if name in net.x_names:
                    i = net.x_names.index(name)
                    if net.x_kind[i] == 'G':
                        raise InputError('%s: generator states are read-only (anchored from the source law at every run '
                                         'start)' % name)
                elif name in net.xi:
                    i = net.xi[name]
                else:
                    raise InputError('unknown state %r (states: %s)' % (name, net.x_names))
                x[i] = _V.real('x0', name, value)
            return x
        x = _V.array('initial state', 'x0', x0).ravel()
        if len(x) != net.n:
            raise InputError('x0 must have %d entries %s' % (net.n, net.x_names))
        return x

    def _sample_times(self, t0, t1, nsamp):
        dt = self.timing.period / nsamp
        ts = np.arange(int(math.ceil(t0 / dt - 1e-9)), int(math.ceil(t1 / dt - 1e-9))) * dt
        return ts[(ts >= t0) & (ts < t1)]

    # ------------------------------------------------------------------ restart / replay views (public)
    # Each returns a new container (or an immutable one) that the caller owns.
    def source_vector(self, hold=None):
        """Source vector u of the live circuit (new array): independent source values at net.ui[name] and 1.0 at
        net.ic - the u a run starts with.  hold: {generator index: time} of time-varying sources held at their value then."""
        u = self.net.source_vector(self.ckt)
        # a held generator (aperiodic='hold' / idle_in_steady_state): its value at the hold time joins the
        # source's offset column for the solve; the generator itself is zero and has no events
        for k, th in (hold or {}).items():
            e, gi, off, g = self.net.gen_list[k]
            u[self.net.ui[e.name]] += e.p['law'].gens[gi].value(th, self.timing.tolerance)
        return u

    def gate_edges(self, t0, t1):
        """Scheduled gate changes strictly inside (t0, t1), grouped by time and in time order:
        [(t, [(gate index, value), ...]), ...], including the group that restores the period-start gates at each
        k T (every group is a new list)."""
        timing = self.timing
        edges = interior_edges(timing.period, timing.initial, timing.edges, t0, t1, timing.clocks)
        return [(t, list(changes)) for t, changes in edges]

    def gate_edges_at(self, t):
        """Scheduled gate changes at time t (mod T, within 1e-12 T): [(gate index, value), ...]; at a period
        boundary the gates that the schedule restores."""
        timing = self.timing
        return list(edges_at(timing.period, timing.initial, timing.edges, t, timing.clocks))

    def pending_actions(self, pending):
        """Delayed gate actions [(t, gate name or index, value), ...] (e.g. Result.info['pending']) in the form
        replay() takes: [(float t, gate index, value)] sorted by t (InputError for an unknown gate)."""
        return pending_gates(self.net.gate_names, pending)

    def suppressed_guards(self, names):
        """Trigger names (or event ids) -> frozenset of trigger event ids (EV_TRIG, index, +1 / -1), the
        directions the trigger has (an id of a row that does not exist would never be released and would come back as
        the trigger's name at the end): the guards replay() does not count again at its start."""
        out, triggers = set(), self.trigger_registry.items
        known = [trigger.name for trigger in triggers]
        for name in names or ():
            if isinstance(name, tuple):
                out.add(name)
                continue
            if name not in known:
                raise InputError('unknown trigger %r' % name)
            k = known.index(name)
            out.update((EV_TRIG, k, sign) for sign in (1, -1) if triggers[k].direction * sign >= 0)
        return frozenset(out)

    def replay(self, x0=None, t0=None, t1=None, key0=None, jac=False, gv0=None, pending0=None, suppress0=None,
               section=None, nsec=1, start=None):
        """Advance the state x0 from t0 to t1 without recording: the engine's own continuation of a run.

        start: a RunState in place of x0, t0, key0, gv0, pending0 and suppress0: replay(t1=..., start=state);
        key0: configuration key before the edges at t0 (None: resolved from x0 and gv0, without gv0 a fresh start);
        jac: carry the state Jacobian;
        gv0: gate levels at t0+, {gate: 0/1} or a vector (as given, the scheduled edges at exactly t0 are not
        applied on top); pending0: pending_actions(...), their times on the run's own clock (not relative to t0);
        suppress0: suppressed_guards(...); section: the trigger (its name or index) whose nsec-th crossing ends the run
        (a Poincare section) instead of t1.
        Returns the raw run dict: end_state (RunState), x, z, t, key,
        key_start (the configuration of x_start, after the changes at t0 and
        the triggers that fire across them), gv, Jz, x_start (start after projection, registers before their writes at t0),
        dx (exact increment, x_end = x_start + dx), jac_bad, n_ev, pending [(t, gate index, value, d t / d z0 or
        None)], delayed, suppress, section_hit, start_jumps, start_jump_energy, stiffness, late_event,
        rounding_event, conserved_rounding. Like the engine's internal runs it does not trim the configuration cache first (public calls such
        as transient do)."""
        if isinstance(section, str):
            names = [trigger.name for trigger in self.trigger_registry.items]
            if section not in names:
                raise InputError('unknown trigger %r' % section)
            section = names.index(section)
        if start is not None:
            start, x0 = self._run_start('replay', start, x0=x0, t0=t0, key0=key0, gv0=gv0, pending0=pending0, suppress0=suppress0)
            return self._run(x0, start.t, t1, jac=jac, section=section, nsec=nsec, **start.arguments)
        return self._run(x0, t0, t1, jac=jac, section=section, nsec=nsec, key0=key0, gv0=gv0, pending0=pending0,
                         suppress0=suppress0)

    def consistent_key(self, z, key):
        """Consistent configuration key at the augmented state z = [x; u], starting from `key`: the
        engine's right-limit resolution after an event (the instantaneous complementarity solver,
        lexicographic in the derivatives, least-index criss-cross; CQ segments). Builds and
        caches the configurations it visits; raises PWLError when no consistent configuration exists
        (NonUniqueConfigError where an active network leaves it undecided)."""
        self._check()
        return self._synced_engine().consistent_key(z, key)

    def event_label(self, kind, element):
        """(event kind name, element name) of a guard id (kind, element, sign) of a configuration's ev_id - the
        label Result.events[...]['triggered'] records."""
        members = (self.trigger_registry.items if kind == EV_TRIG else self.net.cq_el if kind in (EV_CQUP, EV_CQDN)
                   else self.net.seg if kind in MODE_EVENTS else self.net.d_el)
        return EVENT_NAMES[kind], members[element].name

    def _start_gates(self, options):
        """the gates a periodic solve starts from (pwl_engine_start_gates).  Of a network with a discrete layer the given ones
        (the bits of an earlier orbit, a continuation step whose parameter changed) with the comparator levels and
        combinational outputs of the left limit at the start state, without given ones the bits of a fresh start; without a
        discrete layer as given (None: the schedule)"""
        self._check()
        gv0 = options.start['gv0']
        if self.timing.discrete is None:
            return gv0
        return self._synced_engine(options.hold).start_gates(
            self._x_from(options.start['x0']), options.origin_s, None if gv0 is None else self._gv_vec(gv0),
            len(self.net.gate_names))

    @property
    def state_names(self):
        return list(self.net.x_names)

    @guarded
    def transient(self, t_end, x0=None, t0=None, key0=None, record=True, nsamp=200, gv0=None,
                  pending0=None, suppress0=None, start=None):
        """simulate from t0 (0 where not given) to t_end (gate schedule repeated with period T).  x0: vector or
        {state name: value} (others from the element initial conditions).  nsamp = uniform
        samples per period T.  record: True (or 'lazy', the same) or False.
        gv0: gate vector at t0+ ({gate: 0/1} or array; default: the
        schedule at t0+; a given gv0 is used as it is, the scheduled edges at exactly t0 are
        not applied on top of it); pending0: delayed trigger actions pending at t0,
        [(t_rel, gate, value), ...] with t_rel relative to t0 (e.g. res.info['pending'] of a
        steady state); suppress0: names of triggers that fired just before t0 (their crossing is
        not counted again); key0: the configuration before the edges at t0 (final_key of the run before, key_start
        of a steady state): the triggers are then judged across those edges as inside a run; None: resolved from x0
        and gv0, without gv0 a fresh start.
        start: a RunState in place of all of these: transient(t2, start=res.end_state) goes on where res ended, and
        both together are one run over (t0, t2); of an orbit also start=res.start_state.  start.replace(x=...) changes it.
        The Result has end_state, with start= also start_state, and the same as single values for a start stated by hand:
        final_key, final_gv (gate vector at t_end+: the vector at the end of the
        run with the scheduled edges at exactly t_end applied, i.e. the gv0 of a continuation),
        final_pending ([(t_rel to t_end, gate, value)]) and final_suppress.
        With record=False the raw run dict is returned (end_state, states 'x', configuration
        'key', 'gv' = 'gv_next' = final_gv, 'gv_end' = the vector before the edges at t_end,
        'pending' with absolute times, 'suppress' as event ids)."""
        t_end = _V.real('transient', 't_end', t_end)
        if start is not None:
            start, x0 = self._run_start('transient', start, x0=x0, t0=t0, key0=key0, gv0=gv0, pending0=pending0,
                                        suppress0=suppress0)
            t0 = start.t
        t0 = 0.0 if t0 is None else _V.real('transient', 't0', t0)
        if not t_end > t0:
            _V.refuse('transient', 't_end', t_end, 'must be > t0 = %r' % t0)
        self._check()
        nsamp = _V.sample_count('transient', 'nsamp', nsamp, self.net.n + 1)
        self._check_gates()
        given = start.arguments if start is not None else dict(
            key0=key0, gv0=gv0, suppress0=suppress0,
            pending0=[(t0 + delay, gate, value) for delay, gate, value in self.pending_actions(pending0)])
        result = self._synced_engine().transient(self, t_end, x0, t0, record, nsamp, given)
        if record and start is not None:
            result.start_state = start
        return result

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
        clear_permutation(self.symmetry_state)

    def _sym_check_traj(self, sym):
        error, sym['check_worst'] = self._synced_engine(symmetry=sym).check_symmetry_trajectory(self)
        return error

    def _sym_check_schedule(self, sym):
        return check_half_schedule(self.timing.period, self.timing.edges, self.net.gate_names,
            self._gates_at, sym)

    def _sym_get(self, symmetry):
        return select_symmetry(self.symmetry_state, self.ckt, self.trigger_registry.items,
            self._sym_check_schedule, symmetry)

    @guarded
    def period_map(self, x0=None, key0=None, jac=True, start=None):
        """(x(T), the monodromy matrix dx(T)/dx(0) (exact, with saltation matrices; None with jac=False), the raw run
        dict of replay()).  key0: the configuration before the edges at t = 0, key_start of an orbit (None: a fresh
        start, whose edges at t = 0 no trigger is judged across).  start: a RunState in place of both; the period begins at
        its time.  Warns where the matrix is not that derivative (raw run dict: jac_bad)."""
        if start is not None:
            start, x0 = self._run_start('period_map', start, x0=x0, key0=key0)
            t0, given = start.t, start.arguments
        else:
            self._check()
            t0, x0, given = 0.0, self._x_from(x0), dict(key0=key0)
        run = self._run(x0, t0, t0 + self.timing.period, jac=jac, **given)
        J = run['Jz'][:self.net.n] if jac else None
        if jac and (run['jac_bad'] or not np.isfinite(J).all()):
            warnings.warn('period_map: the monodromy matrix is not the derivative of the map: in this period a crossing defines no '
                          'time (it touches its threshold, or falls on a corner of a source), the field jumps at the end of a '
                          'sliding segment, or the matrix outgrows the binary64 numbers (raw run dict: jac_bad); take '
                          'differences of period_map(jac=False)', stacklevel=3)
        return run['x'], J, run

    def steady_state(self, *args, homotopy=None, attractor=True, **kw):
        """periodic steady state x(T) = x(0) by shooting.  Arguments, in this order: x0=None, key0=None, tol=1e-9,
        max_iter=300, n_init=3, nsamp=1000, record=True, verbose=False, jacobian='exact', max_transient=3000, gv0=None,
        pending0=None, symmetry=False, origin='auto', suppress0=None, nper=None, orbit='stable', route=None; by name start=None,
        aperiodic='refuse', snap=None.

        start: a RunState in place of x0, key0, gv0, pending0 and suppress0 (the
        start_state of a neighbouring orbit, the end_state of a run); its phase in the period is where the shooting
        interval begins (origin).  homotopy: element name, or dict(param=..., start=..., steps=...,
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
        nper: periods T that the orbit spans; None: the common period of the schedule, the sources and the clocks.
        aperiodic, snap: sources without a common period with the schedule (waveforms.orbit_plan).
        Periodic attractor (nper None, attractor=True, the default): when the time evolution leaves the unstable
        orbits of the base period and settles on a period-k pattern, the result is that period-k orbit, info['attractor'] names it
        (dict(kind='period-k' (k in periods T), periods=k, base_nper, left: the largest multipliers of the orbits of the
        base period left on the way)); with nper given, the orbit of that period or UnstableOrbitError naming the pattern;
        an evolution that settles on no periodic pattern within max_transient periods raises UnstableOrbitError
        (aperiodic=True when no period-k pattern up to the pattern search's limit was found: the transient is the
        analysis of such an attractor).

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
          start reaches.
        - route='newton' (the default with orbit='any'): the globalised Newton iteration below runs from the
          start.  An acceptable orbit it converges to is the result; an orbit that is not acceptable is left: the
          start of a time evolution is the orbit displaced by 1e-3 (in the globalisation measure) along its growing
          direction (eigenvector of the largest multiplier, of the worst side of a grazing orbit), on the side of
          the start state, and the result is the first acceptable orbit that evolution reaches.  Which stable orbit
          this is depends on Newton's path (its basin of the start), not on the circuit's time evolution.
        - orbit='any': the orbit the route converges to whatever its stability (an unstable orbit is a legitimate
          object of analysis: boundaries, saddle-node points).
        Acceptable: stability 'stable' or 'neutral' (largest Floquet multiplier |mu| <= 1
        within the rounding bound of the monodromy), or 'grazing' with every side stable or neutral.  'grazing': the
        orbit lies on a border of the piecewise smooth period map (a fragile contact: a guard touching zero, a
        zero-duration contact, simultaneous events whose order flips), where only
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
        scale of its class.  Converged when r <= tol and e <= tol.
        With conserved quantities held (info['conserved']) r is the residual of the equations the
        bordered Newton system solves: F / scale without its component along the held quantities (no step can
        change it; it is the period map's rounding along a multiplier-1 direction, reported as
        info['conserved_residual']) and the distance of each held quantity to its value.

        Iteration (route 'newton'): Newton with the exact monodromy (saltation matrices at state events; finite
        differences with jacobian='fd' or after grazing events), damped by Deuflhard's affine covariant strategy:
        a step is accepted when the simplified correction (old Jacobian, trial residual) is at most 1 - lambda/4
        of the full one (restricted monotonicity), the damping factor is predicted from the previous step and
        corrected from the curvature estimate.  Every decision of the iteration is taken in the globalisation
        measure (the RMS of the unknowns in the circuit scale of their class, without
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
        options = self._driven_options(*args, **kw)
        clock = self.instrument.clock
        token = clock.enter('cold' if options.start['x0'] is None else 'warm')
        try:
            if homotopy is None:
                return self._driven_orbit(options, attractor)
            # the route of its steps is Newton unless the caller stated one
            homotopy = dict(homotopy) if isinstance(homotopy, dict) else dict(param=homotopy)
            return self._driven_orbit(options, attractor, homotopy, kw.get('route') == 'evolve')
        finally:
            clock.leave(token)

    def steady_state_autonomous(self, section, *args, **kw):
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
        (x, period, info).

        Arguments: section, then x0=None, gv0=None, t_max=None, tol=1e-9, max_iter=40, n_init=5, nsamp=1000, record=True,
        verbose=False, pending0=None, key0=None, suppress0=None, max_transient=3000, nper=1, start=None, orbit='stable',
        aperiodic='refuse'.  When a
        start state x0 is given and the solve with n_init > 0 initial section-to-section periods
        fails (e.g. after a parameter step of an unregulated self-oscillating converter the physical
        transient collapses the oscillation: 'section trigger did not fire'), the solve is
        repeated once from x0 without initial periods (Newton from the given state);
        info['n_init_retry'] then holds the first error (if the retry fails too, the first error is
        raised, with the retry's error as attribute n_init_retry_error).  For larger steps use
        continuation(sim, param, target, start=..., x0=..., section=section, gv0=..., pending0=...).
        time-varying sources: a periodic one is refused (it fixes the time base: use steady_state); aperiodic
        ones are refused unless aperiodic='hold' (held at t = 0); idle_in_steady_state laws are held at t = 0.
        start: a RunState (the start_state of a neighbouring orbit) in place of x0, key0, gv0, pending0 and suppress0."""
        return self._autonomous_orbit(self._section_options(section, *args, **kw))

    def _driven_options(self, x0=None, key0=None, tol=1e-9, max_iter=300, n_init=3, nsamp=1000, record=True, verbose=False,
                        jacobian='exact', max_transient=3000, gv0=None, pending0=None, symmetry=False, origin='auto',
                        suppress0=None, nper=None, orbit='stable', route=None, start=None, aperiodic='refuse', snap=None):
        """the PeriodicOptions of steady_state from its arguments"""
        given = dict(x0=x0, key0=key0, gv0=gv0, pending0=pending0, suppress0=suppress0)
        if start is not None:
            start, given = self._start_of('steady_state', start, given, origin=None if origin == 'auto' else origin)
            phase, period = start.t, self.timing.period
            if abs(phase - period * round(phase / period)) <= 1e-12 * max(period, abs(phase)):
                phase = period * round(phase / period)
            origin = 'auto', phase
        if route not in (None, 'newton', 'evolve'):
            raise InputError("steady_state: route must be 'newton' or 'evolve'")
        mode, at = (0, 0.0) if origin == 'auto' else (2, origin[1]) if isinstance(origin, (tuple, list)) else (1, origin)
        return self._periodic_options(
            'steady_state', given, tol, max_iter, n_init, nsamp, max_transient, nper, orbit, record=record, verbose=verbose,
            jacobian_exact=jacobian != 'fd', symmetry=symmetry, symmetry_mode=2 if symmetry == 'fallback' else 1 if symmetry else 0,
            origin_mode=mode, origin_s=float(at), route_evolve=route == 'evolve' or route is None and orbit != 'any',
            aperiodic=aperiodic, snap=snap)

    def _section_options(self, section, x0=None, gv0=None, t_max=None, tol=1e-9, max_iter=40, n_init=5, nsamp=1000, record=True,
                         verbose=False, pending0=None, key0=None, suppress0=None, max_transient=3000, nper=1, start=None,
                         orbit='stable', aperiodic='refuse'):
        """the PeriodicOptions of steady_state_autonomous from its arguments"""
        given = dict(x0=x0, key0=key0, gv0=gv0, pending0=pending0, suppress0=suppress0)
        if start is not None:
            start, given = self._start_of('steady_state_autonomous', start, given)
        return self._periodic_options(
            'steady_state_autonomous', given, tol, max_iter, n_init, nsamp, max_transient, nper, orbit, record=record,
            verbose=verbose, section=section, t_max=0.0 if t_max is None else float(t_max), aperiodic=aperiodic)

    def _start_of(self, owner, start, given, **more):
        """(the RunState of a solve, the start it states), nothing given beside it"""
        start, x0 = self._stated(owner, start, **given, **more)
        return start, dict(x0=x0, key0=start.key, gv0=start.gates, left=True, pending0=start.pending, suppress0=start.fired)

    def _periodic_options(self, owner, start, tol, max_iter, n_init, nsamp, max_transient, nper, orbit, **more):
        self._check()
        if orbit not in ('stable', 'any'):
            raise InputError("%s: orbit must be 'stable' or 'any'" % owner)
        return PeriodicOptions(
            start=start, tol=_V.real(owner, 'tol', tol, lo=0.0, lo_open=True), max_iter=_V.integer(owner, 'max_iter', max_iter, lo=1),
            n_init=_V.integer(owner, 'n_init', n_init, lo=0), nsamp=_V.sample_count(owner, 'nsamp', nsamp, self.net.n + 1),
            max_transient=_V.integer(owner, 'max_transient', max_transient, lo=0),
            nper=None if nper is None else _V.integer(owner, 'nper', nper, lo=1), orbit_any=orbit == 'any',
            **in_force(self, 'periodic'), **more)

    def _driven_orbit(self, options, follow=False, homotopy=None, evolve=False):
        """The orbit over the common period of the schedule, the sources and the clocks, where options.nper is None; aperiodic
        sources refused or held, incommensurate ones refused or snapped for the solve.
        follow: when the time evolution leaves the unstable orbits of that period and settles on a period-k pattern
        (UnstableOrbitError.subharmonic), the period-k orbit from the same start, unless options.nper, orbit='any' or a symmetry
        states the period.
        homotopy: dict(param, start, steps, target) of a continuation that a failed solve starts; evolve: by the route 'evolve'"""
        self._check()
        clocks = [(self.net.gate_names[c[0]], c[1]) for c in self.timing.clocks]
        follow = follow and options.nper is None and not options.orbit_any and not options.symmetry
        planned, own_laws, begins = {}, [], []
        try:
            if self.net.gen_list or clocks:
                from .waveforms import orbit_plan

                def plan(nper, snap):
                    return orbit_plan(self.net.gen_list, self.timing.period, nper, options.aperiodic, snap, options.origin_s,
                                      clocks=clocks)
                nper, hold, snaps, planned = plan(options.nper, options.snap)
                fixed = [name for name, why, _ in planned['held_sources'] if why != 'settled']
                begins = [(e.name, g.begins) for e, gi, _, _ in self.net.gen_list if e.name not in fixed
                          for g in (e.p['law'].gens[gi],) if g.begins > 0.0]
                for element, law in snaps:
                    own_laws.append((element, element.p['law']))
                    self.ckt._set_law(element, law)
                if snaps:
                    self._check()
                    hold = plan(nper, None)[1]
                options = replace(options, nper=nper, hold=hold, snap=None)
            elif options.nper is None:
                options = replace(options, nper=1)
            try:
                orbit = self._solve_or_march(options, homotopy, evolve)
            except UnstableOrbitError as err:
                k, base = err.subharmonic, options.nper
                if not follow or not k or k <= base or k % base:
                    raise
                left = [float(o['mu_max']) for o in err.unstable or () if 'mu_max' in o]
                try:
                    orbit = self._solve_or_march(replace(options, nper=int(k)), homotopy, evolve)
                except PWLError as err2:
                    raise err2 from err
                orbit_info(orbit)['attractor'] = dict(kind='period-%d' % k, periods=int(k), base_nper=int(base), left=left)
        finally:
            for element, law in own_laws:
                self.ckt._set_law(element, law)
            if own_laws:
                self._check()
        orbit_info(orbit).update(planned)
        if options.record:
            orbit.start_state, orbit.end_state = (s.of_orbit(begins) for s in (orbit.start_state, orbit.end_state))
        return orbit

    def _solve_or_march(self, options, homotopy, evolve):
        """one solve; every failure class of it but a refusal starts the homotopy, when there is one"""
        try:
            return self._solve_orbit(options)
        except (SymmetryError, InputError, EventDensityError):
            raise
        except (PWLError, np.linalg.LinAlgError) as err:
            if homotopy is None:
                raise
            spec = dict(dict(start='auto'), **homotopy)
            param = spec.pop('param')
            target = spec.pop('target', _param_access(self, param)[0]())
            if target is None:
                raise InputError('homotopy with a setter needs dict(param=setter, target=..., start=...)')
            begin = dict(options.start, gv0=None, left=False, pending0=None, suppress0=None)
            try:
                return _march(self, param, target, replace(options, start=begin, route_evolve=evolve), **spec)
            except ConvergenceError as err2:
                e3 = ConvergenceError('%s: %s -- homotopy in %s failed too: %s'
                                      % (type(err).__name__, err, param, err2))
                direct = isinstance(err, ConvergenceError)
                e3.engine_errors = (err.engine_errors if direct else 1) + err2.engine_errors
                e3.last_engine_error = err2.last_engine_error or (
                    err.last_engine_error if direct else '%s: %s' % (type(err).__name__, str(err)[:240]))
                e3.subharmonic = getattr(err, 'subharmonic', None) or err2.subharmonic
                raise e3 from err2

    def _autonomous_orbit(self, options):
        """the orbit on the section of a trigger; time-varying sources refused or held at t = 0"""
        self._check()
        if self.timing.clocks:
            raise InputError('steady_state_autonomous: the circuit has clocks (%s), which fix the time base: use '
                             'steady_state' % ', '.join(self.net.gate_names[c[0]] for c in self.timing.clocks))
        if self.net.gen_list:
            from .waveforms import orbit_plan
            options = replace(options, hold=orbit_plan(self.net.gen_list, self.timing.period, None, options.aperiodic, None, 0.0,
                                                       autonomous=True)[1])
        return self._solve_orbit(options)

    @guarded
    def _solve_orbit(self, options):
        """one periodic solve of the core with these options, whose sources are planned"""
        self._check()
        self._check_gates()
        start = dict(options.start)
        if start['gv0'] is None:
            start['gv0'] = self._start_gates(options)
        if start['x0'] is not None:
            start['x0'] = self._x_from(start['x0'])
        engine = self._synced_engine(options.hold, self._sym_get(options.symmetry))
        orbit = engine.periodic(self, replace(options, start=start))
        # (compatibility) the event tolerance and the module settings this solve used
        orbit_info(orbit).update(tol_event=float(self.timing.tolerance), settings=dict(self._tunables_used))
        return orbit

    def steady_state_continuation(self, param, target, **kw):
        """steady state at param = target by continuation (see the module function
        continuation(sim, param, target, ...))"""
        return continuation(self, param, target, **kw)


for _option in OPTIONS:             # the class attribute of a setting: its default, or what asks the environment first
    setattr(Simulator, _option.name, _option if _option.environment else _option.default)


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


def _march(sim, param, target, options, **how):
    """homotopy.march, the phase 'homotopy' of the registered phase hook (set_phase_hook)"""
    clock = sim.instrument.clock
    token = clock.enter('homotopy', force=True)
    try:
        return march(sim, param, target, options, **how)
    finally:
        clock.leave(token)


def continuation(sim, param, target, start=None, x0=None, key0=None, steps=None, scale='auto',
                 max_halvings=10, record=True, verbose=False, section=None, **kw):
    """steady state at param = target by natural-parameter continuation: homotopy.march, with the arguments start, steps, scale,
    max_halvings and verbose described there.  x0, key0, record and kw: arguments of steady_state for every step, x0, key0,
    gv0, pending0 and suppress0 those of the first; route 'newton' unless given (a step follows the branch by Newton from the
    previous orbit; orbit acceptance as in steady_state).  section: the trigger of an autonomous orbit, kw arguments of
    steady_state_autonomous, n_init 0 unless given."""
    kw.pop('attractor', None)           # a march follows one branch, whose period does not change
    if section is None:
        options = sim._driven_options(x0=x0, key0=key0, record=record, **dict(dict(route='newton'), **kw))
        probe = {name: n for name, n in (('max_iter', 80), ('max_transient', 200)) if name not in kw}
    else:
        options, probe = sim._section_options(section, x0=x0, key0=key0, record=record, **dict(dict(n_init=0), **kw)), {}
    return _march(sim, param, target, options, probe=probe, start=start, steps=steps, scale=scale, max_halvings=max_halvings,
                  verbose=verbose)
