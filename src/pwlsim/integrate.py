"""One run of the engine from a state at t0 to t1 (C++ integrate.cpp, the same functions): RunContext, what is constant during
a run; Run, what changes; run_core, the loop over its intervals, state events and scheduled instants."""
import collections
import math
import time
import warnings

import numpy as np

from . import validate as _V
from .constants import (CIRCUIT_SCALE_FLOOR, EV_CQDN, EV_CQUP, EV_DOFF, EV_DON, EV_IRR, EV_QOFF, EV_TRIG, EVENT_NAMES,
                        EVENT_RELATIVE_TOLERANCE, INF, MACHINE_EPSILON, MODE_CONTENT_MARGIN, MODE_TIER_COST,
                        STIFFNESS_WARNING_THRESHOLD, UNARMED_THRESHOLD_FACTOR)
from .errors import ChatteringError, EventDensityError, InputError, PWLError
from .events import (bisect_event, constraint_bands, constraint_violations, _Event, event_knees, event_tolerance,
                     first_crossing, guard_floor, GuardReading, interior_maximum, scan_stiff_guards, track_diode_currents,
                     unresolved_contacts)
from .instant import (Allowance, anchor_source_corner, apply_instant, apply_state_actions, BOUNDARY_RTOL, Carry, collect_due_gates,
                      correct_comparators, effective_writes, event_time_gradient, flush, input_jump, instant_jumps, left_sources,
                      NO_TRANSITION, project_event_transition, project_state, release_turned, section_instant, set_generators,
                      settle_sensed_gates, standing_above, start_transition, StartInstant, stated_suppression, suppress_fired,
                      unrounded)
from .kernels import dyadic_bits
from .lcp import constraint_residual, InstantProblem, InstantStats, solve_instant
from .mna import impulse_charges, impulse_fluxes, threshold_jump_loss
from .netlist import edges_at, gates_at, interior_edges
from .precise import pair_minus, pair_state
from .record import Recorder
from .schedule import PendingAction, Schedule
from .segments import anchor as anchor_modes, MODE_EVENTS
from .sliding_watch import enter_sliding, one_crossing, resume_sliding, slide_segment, SlidingWatch

OBSERVED_STEPS = 64              # base steps of an interval without guards that StateScales observes one by one


# the end of an interval: its time and state, the sensitivity, the state event found there or None, the increment of the state
# from the exact increments of the sub-steps (precise also for slow states), the arming of the guards (None: there are none)
# and the unrounded pair state (None: binary64 stepping)
IntervalResult = collections.namedtuple('IntervalResult', 't z Jz event dz armed pair')


class StateScales:
    """Trajectory scale observations and masks for the current compiled network.

    maximum: per state, the largest |x_i| over the start of the run, the ends of its intervals, the states after its
    jumps and the base steps passed inside the intervals: all of them where the configuration has guards, else those of
    observed_steps.  The same states count on both backends, with and without a record.  update forms the class
    and energy scales from it."""
    energy = 0.0
    kind_masks: tuple           # the states of the scale classes V, I, Q and signal (state_classes)
    current_sources: object
    voltage_sources: object
    tracking = False
    maximum = None
    viq = None
    signal = 0.0                # running maximum of the block states (scale class 'signal')
    diode_maximum = None
    generator_class = None      # {state index: 0 V / 1 I / 2 signal} of the generator states

    def init_for_run(self, net, options, z):
        """the scales a run starts from at the state z"""
        if not self.tracking:
            self.maximum = np.zeros(net.n)
        self.kind_masks = state_classes(net.x_kind, self.generator_class)
        self.voltage_sources = np.array([net.el_kind.get(name) == 'V' for name in net.u_names])
        self.current_sources = np.array([net.el_kind.get(name) == 'I' for name in net.u_names])
        self.update(net, z)
        # per-run current scale of the near-ideal diodes (largest on-state current seen)
        self.diode_maximum = np.zeros(net.nd) if options.near_ideal and net.nd and net.d_ni.any() else None

    def track(self, Z):
        """take one state or the rows of states Z ([x; ...]) into the running maximum"""
        x = np.abs(Z[..., :len(self.maximum)])
        np.maximum(self.maximum, x if x.ndim == 1 else x.max(axis=0, initial=0.0), out=self.maximum)

    def update(self, net, z):
        """circuit voltage / current / charge scales: max |V sources|, |C voltages| (V), max
        |I sources|, |L currents| (A), max |charge states| (C) seen in the run, and the stored-
        energy scale E = sum 1/2 w_i xmax_i^2.  The current (charge) scale is at least the
        current of the smallest inductor (charge of the largest capacitance) holding E, so that
        states which are still near zero (start-up from rest) get a physical scale."""
        self.track(z)
        xm = self.maximum
        k = self.kind_masks
        u = np.abs(z[net.n:])
        V = max(xm[k[0]].max() if k[0].any() else 0.0, u[self.voltage_sources].max() if self.voltage_sources.any() else 0.0)
        I = max(xm[k[1]].max() if k[1].any() else 0.0, u[self.current_sources].max() if self.current_sources.any() else 0.0)
        Q = xm[k[2]].max() if k[2].any() else 0.0
        E = 0.5 * float(net.w_diag @ (xm * xm))
        if E > 0.0:
            if net.L_min > 0.0:
                I = max(I, math.sqrt(2.0 * E / net.L_min))
            if net.C_max > 0.0:
                Q = max(Q, math.sqrt(2.0 * E * net.C_max))
        if I == 0.0 and V > 0.0:
            I = V * 1e-3
        if V == 0.0 and I > 0.0:
            V = I * 1e3
        self.viq = np.array([V, I, Q, 0.0])
        self.energy = E
        self.signal = float(xm[k[3]].max()) if k[3].any() else 0.0

    def energy_scale_vector(self, net):
        """per-state magnitude that would hold the stored-energy scale of the run,
        sqrt(2 E / w_i) (0 for states without an energy weight)"""
        out = np.zeros(net.n)
        if self.energy > 0.0:
            m = net.w_diag > 0
            out[m] = np.sqrt(2.0 * self.energy / net.w_diag[m])
        return out

    def kind_scale_vector(self, net):
        """per-state circuit scale (V for capacitor voltages, A for inductor currents, C for
        charges) from the running scales of the run; zeros before the first run"""
        out = np.zeros(net.n)
        if self.viq is not None:
            for mask, scale in zip(self.kind_masks, (self.viq[0], self.viq[1], self.viq[2], self.signal)):
                out[mask] = scale
        return out

    def state_scale_vector(self, net):
        """natural per-state scale: running maximum of the state, at least the magnitude holding
        the stored-energy scale (states not yet excited) and _FLOOR of the circuit scale"""
        s = self.maximum.copy() if self.maximum is not None else np.zeros(net.n)
        s = np.maximum(s, self.energy_scale_vector(net))
        if self.viq is not None:
            s = np.maximum(s, CIRCUIT_SCALE_FLOOR * self.kind_scale_vector(net))
        return s


def observed_steps(done, count):
    """of the steps done + 1 .. done + count of an interval without guards those that StateScales observes, as offsets
    0 .. count - 1: the first OBSERVED_STEPS and the 2^j-th after them, which the C++ core passes on its way through a
    long interval by doublings"""
    after = np.arange(done + 1, done + count + 1) - OBSERVED_STEPS
    return np.flatnonzero((after <= 0) | (after & (after - 1) == 0))


def state_classes(kinds, generator_class):
    """the masks of the states in the scale classes V (capacitor voltages), I (inductor currents), Q (charges) and signal
    (block states, registers); a generator state is in the class of its consumer (generator_class)"""
    kinds = np.asarray(kinds, dtype=str)
    masks = kinds == 'C', kinds == 'L', (kinds == 'CQ') | (kinds == 'Dq'), (kinds == 'B') | (kinds == 'H')
    for i, c in (generator_class or {}).items():
        masks[(0, 1, 3)[c]][i] = True
    return masks


class LogicHook:
    """the logic network of a run: a settlement adds its delayed outputs to the schedule and the sampled blocks it clocks to
    clocked, whose registers are written after it (C++ LogicHook)"""
    __slots__ = ('disc', 'schedule', 'clocked')

    def __init__(self, disc, schedule):
        self.disc, self.schedule, self.clocked = disc, schedule, []

    def settle(self, t, prev, gv, gradient):
        self.disc.settle(t, prev, gv, self.schedule, gradient, self.clocked)

    def written(self, blocks):
        """the registers of these blocks, clocked by the scheduled changes of the instant, are written"""
        for block in blocks:
            if block in self.clocked:
                self.clocked.remove(block)


class TransientOperations:
    __slots__ = ('initial_state', 'sample_times', 'gates', 'pending', 'suppressed', 'run', 'edges_at',
                 'warn_stiff')

    def __init__(self, initial_state, sample_times, gates, pending, suppressed, run, edges_at, warn_stiff):
        self.initial_state = initial_state
        self.sample_times = sample_times
        self.gates = gates
        self.pending = pending
        self.suppressed = suppressed
        self.run = run
        self.edges_at = edges_at
        self.warn_stiff = warn_stiff


class RunContext:
    """What is constant during a run, with the operations on configurations that need nothing else (C++ RunContext): the
    compiled network and the elements of its circuit, the configuration cache, the timing, the triggers, the options, the
    source vector u and active (active elements in the network: the instantaneous solver checks the uniqueness of its
    answer).  The scales and the instrument with its counters are the simulator's: they outlive the run."""
    __slots__ = ('net', 'elements', 'cache', 'timing', 'triggers', 'options', 'u', 'active', 'scales', 'instrument', 'stats',
                 'configuration', 'dynamics')

    def __init__(self, net, elements, cache, timing, triggers, options, u, active, scales, instrument):
        self.net, self.elements, self.cache, self.timing = net, elements, cache, timing
        self.triggers, self.options, self.u, self.active = triggers, options, u, active
        self.scales, self.instrument, self.stats = scales, instrument, instrument.stats
        self.configuration = cache.lookup           # (key) -> configuration
        self.dynamics = cache.propagate             # (configuration) -> its base propagator

    # ------------------------------------------------------------------ keys and gates
    def scheduled_key(self, key, gv):
        """the key with the switches at the gates gv"""
        nsw = self.net.nsw
        return (*(int(v) for v in gv[self.net.sw_gate]), *key[nsw:]) if nsw else tuple(key)

    def initial_key(self, z, gv):
        net = self.net
        first = net.nsw + net.nd
        key = [0] * (first + net.ncq + net.nmode)
        for c in range(net.ncq):
            key[first + c] = net.cq_segment(c, z[net.cq_x[c]])
        return self.scheduled_key(key, gv)

    def gates_at(self, t):
        timing = self.timing
        return gates_at(timing.period, timing.initial, timing.edges, t, timing.clocks)

    def edges_at(self, t):
        timing = self.timing
        return edges_at(timing.period, timing.initial, timing.edges, t, timing.clocks)

    def edges_inside(self, t0, t1):
        timing = self.timing
        return interior_edges(timing.period, timing.initial, timing.edges, t0, t1, timing.clocks)

    def event_name(self, kind, el):
        return event_element_name(self.net, self.triggers, kind, el)

    # ------------------------------------------------------------------ guards
    def read(self, a, z):
        """the guards of configuration a at z (events.GuardReading) with the floors of the scales"""
        return GuardReading(a, z, self.scales.viq)

    def _monitored(self, a):
        return a.monitored_current_rows() if self.scales.diode_maximum is not None else None

    def knees(self, a):
        return event_knees(self.scales.diode_maximum, self._monitored(a))

    def observe_current(self, a, G):
        track_diode_currents(self.scales.diode_maximum, self._monitored(a), G)

    def bands(self, a, z):
        return constraint_bands(a.diode_rows(), self.scales.viq, self.timing.tolerance, z)

    def violations(self, a, z, key):
        net = self.net
        return constraint_violations(a.diode_rows() if net.nd else None, net.nsw, net.nd, net.d_xq, self.scales.viq,
                                     self.timing.tolerance, z, key)

    # ------------------------------------------------------------------ steps of an interval
    def bisection_levels(self, d):
        return self.cache.bisection_levels(d, self.timing.tolerance)

    def chunk_limit(self, d):
        options = self.options
        return self.cache.chunk_limit(d, options.h_base, options.chunk, options.chunk_max)

    def coarse_grid(self, a, d, z, span):
        """(s, propagator of the coarser grid or None) of an interval of configuration a (base propagator d) from z
        over span (choose_stride)"""
        nev = a.Cev.shape[0]
        if not nev or not span / d.h > tier_cost_steps(self.net.n, a.Cev.shape[1], nev):
            return 0.0, None
        tiers = self.cache.step_tiers(a, d)
        if tiers is None:
            return 0.0, None
        tolerance = GuardReading(a, z, self.scales.viq, self.knees(a)).tolerance
        s, j, error = choose_stride(tiers, d.h, d.L, z, tolerance, span)
        return (s, self.cache.stride(a, d, j, error)) if j > 0 else (0.0, None)

    # ------------------------------------------------------------------ scales
    def update_scales(self, z):
        self.scales.update(self.net, z)

    def state_scale_vector(self):
        return self.scales.state_scale_vector(self.net)

    # ------------------------------------------------------------------ the configuration at an instant
    def resolve(self, z, key, jump=False, exact=False, precise_z=None, precise_crossing=False, roots=(), contact_key=None,
                banded=(), field_z=None, allowance=NO_TRANSITION):
        """the configuration at an instant, from key: lcp.solve_instant (one complementarity solver).  jump: the solver
        decides the state jumps (a run start, a source step); exact: an exact state (a run start); precise_z .. field_z:
        lcp.InstantProblem; allowance: that of the transition (Allowance)"""
        stats = self.stats.get('lcp')
        if not isinstance(stats, InstantStats):
            stats = self.stats['lcp'] = InstantStats()
        problem = InstantProblem(self.configuration, self.net, self.scales.viq, self.timing.tolerance, jump,
                                 lambda a, z_: self.strict_jump_ok(a, z_, allowance), self.impulses, self.active, stats,
                                 exact=exact, precise_z=precise_z, roots=roots, contact_key=contact_key, banded=banded,
                                 field_z=field_z, field_of=self.cache.field_generator,
                                 flow_of=lambda a: a.precise_flow(self.net, self.cache), precise_crossing=precise_crossing)
        return solve_instant(problem, z, key)

    def impulses(self, key, z, zp):
        n = self.net.n
        return (impulse_charges(self.net, self.elements, key, z[:n], zp[:n]),
                impulse_fluxes(self.net, self.elements, key, z[:n], zp[:n]))

    def jump_allowance(self, a, z, allowance):
        """allowed violation of the constraints of configuration a at z without a state jump, and their
        scale.  The constraint rows are energy-normalized (|v|^2 / 2 = energy of the jump); scale:
        running maxima of the involved states over the run plus the sources, with an absolute floor
        at _FLOOR of the circuit voltage / current / charge scale (states near zero), the change
        of the constraint function across the bracket of the event that caused the configuration
        change (event-location tolerance, e.g. a CQ breakpoint swept within ps by a hard turn-on), and
        the rounding of the constraint rows (the relative rounding of this configuration's rows plus that of the
        rows of the configuration a transition leaves, config cons_rounding): the state arrives on the manifold of the
        rows it was propagated with, so a loop or cut-set both configurations hold shows the difference of their two
        roundings, up to the sum times the scale (a stiff configuration's null basis is computed to its dimension times eps
        times its condition: 2e-6 of the scale on a rectifier with 1e7 ohm off-diodes on coupled windings)"""
        net, scales = self.net, self.scales
        n = net.n
        size = np.abs(z[:n])
        if scales.maximum is not None:
            size = np.maximum(size, scales.maximum)
        size = np.maximum(size, scales.energy_scale_vector(net))
        sc = np.abs(a.cons_x) @ size + np.abs(a.cons_u) @ np.abs(z[n:])
        allow = 1e-8 * sc + 1e-300
        if scales.viq is not None:
            allow = allow + CIRCUIT_SCALE_FLOOR * (np.abs(a.cons_x) @ scales.kind_scale_vector(net))
        if allowance.bracket is not None:
            lo, hi = allowance.bracket
            allow = allow + 2.0 * np.abs(a.cons_x @ (hi[:n] - lo[:n]))
        rounding = a.cons_rounding + allowance.rounding
        if rounding:
            allow = allow + rounding * sc
        return allow, sc

    def refused_constraints(self, a, z, allowance):
        """the constraints of configuration a that the strict projection of a configuration change refuses at z: beyond the
        jump allowance and not the violation of a capacitor loop by rounding only (within loop_jump_rtol of
        its scale, e.g. 1.5e-8 at a CQ segment change in a loop of junction capacitances), which is projected (a charge
        redistribution of relative energy <= loop_jump_rtol^2); cut-sets stay strict.  (mask, residual, allowed, scale)"""
        v = constraint_residual(a, z)[0]
        allowed, scale = self.jump_allowance(a, z, allowance)
        refused = np.abs(v) > allowed
        rtol = self.options.loop_jump_rtol
        if rtol > 0 and refused.any():
            loop = np.array([kind == 'loop' for kind in a.cons_kind], dtype=bool)
            refused &= ~(loop & (np.abs(v) / (scale + 1e-300) <= rtol))
        return refused, v, allowed, scale

    def strict_jump_ok(self, a, z, allowance):
        """whether the constraints of configuration a can be enforced at z by the strict projection of a configuration
        change (project_state with strict=True) without raising.  The instantaneous solver uses it to tell a
        configuration that needs a state jump (not admissible during a run) from one whose constraints hold to rounding."""
        return a.cons_x is None or not self.refused_constraints(a, z, allowance)[0].any()

    def check_arrival(self, a, z):
        """check, do not repair: the residual of the constraints of configuration a (the one just
        propagated) on the state that arrives at a configuration change.  The propagators of a configuration are
        those of its minimal coordinates (config.py, kernels.project_propagator), so this residual is the rounding of
        the last step only; it is recorded relative to its rounding scale |C'||x| + |c'||u| (stats['drift_max'], a
        report) and the state is left as it is."""
        if a.cons_x is not None:
            v, scale = constraint_residual(a, z)
            self.stats['drift_max'] = max(self.stats.get('drift_max', 0.0), float(np.max(np.abs(v) / (scale + 1e-300))))


class Run:
    """Everything that changes during one run from t0 to t1 (C++ Run; run_core for the arguments).

    t, z, Jz, key, gv: time, state [x; u], sensitivity (None without), configuration and gates.  increments: z - z_start as
    the sum of the exact increments of all sub-steps and projections: x(t1) - x(t0) is then accurate to the rounding of the
    increments, not of the states (slow output capacitors: Floquet multiplier 1 - T/tau); None until the start is resolved.
    carry: what the next interval is handed.  suppress: the triggers that fired and wait for their function to come back to
    zero.  exit_guard: the guard on whose zero the sliding segment before ended.  section, nsec: the run stops at the nsec-th
    firing of this trigger; section_hit: (guard row, trigger) then.  border_log: a list to which the run adds its intervals,
    events and instants (periodic.border_candidates), or None.
    jacobian_bad: the sensitivity is not defined (tangent guard, unknown action time); jacobian_nonsmooth: simultaneous
    transitions whose orders disagree (the map has a kink where their times coincide), the sensitivity is the one-sided one
    of the realized order -- exact on that side, used by Newton as it is (information only).
    register_rounding: per state, the rounding bound of the register writes; source_jumps: [(t, J)] constraint projections at
    source steps.  stiffness: the largest propagation error estimate per base step of the configurations propagated;
    error_rate: their largest rounding rate (stiffness_span): binary64 tables lose up to eps |lambda|max per unit time along
    a conserved quantity (the doubling chain), tables from the exact stamps their error per base step over h.  pattern: the
    configurations in the order visited (switching pattern)."""
    __slots__ = ('context', 'read', 'rec', 'border_log', 't0', 't1', 't', 'z', 'Jz', 'key', 'gv', 'schedule', 'logic',
                 'section', 'nsec', 'hits', 'section_hit', 'fixed', 'z_start', 'increments', 'carry', 'suppress',
                 'suppress_start', 'key_start', 'sliding', 'exit_guard', 'cluster', 'idle', 'jacobian_bad',
                 'jacobian_nonsmooth', 'register_rounding', 'source_jumps', 'start_jumps', 'start_projections', 'start_energy',
                 'stiffness', 'error_rate', 'pattern')

    def __init__(self, context, x0, t0, t1, key0=None, jac=False, rec=None, gv0=None, section=None, pending0=None, nsec=1,
                 border_log=None):
        net, timing, sources = context.net, context.timing, context.timing.sources
        n = net.n
        self.context, self.read, self.rec, self.border_log = context, context.read, rec, border_log
        self.t0, self.t1, self.t = t0, t1, t0
        self.section, self.nsec, self.hits, self.section_hit = section, nsec, 0, None
        z = np.concatenate([np.asarray(x0, float).ravel(), context.u])
        if len(z) != net.N:
            raise PWLError('x0 has %d entries, the circuit has %d states %s' % (len(x0), n, net.x_names))
        self.z = z
        self.gv = context.gates_at(t0) if gv0 is None else np.array(gv0, dtype=np.int8)
        self.key = context.initial_key(z, self.gv) if key0 is None else context.scheduled_key(key0, self.gv)
        if sources is not None:
            # generator states from the closed form at t0 (anchored: not unknowns, not taken from x0)
            sources.anchor_into(z, t0, timing.tolerance)
        p0 = list(pending0 or [])
        columns = n + len(p0)
        self.Jz = self.fixed = None                     # fixed: the time gradient of a fixed instant
        if jac:
            self.Jz = np.zeros((net.N, columns))
            self.Jz[:n, :n] = np.eye(n)
            for rows in self.generator_rows():
                self.Jz[rows] = 0.0                     # d w / d x0 = 0
            self.fixed = np.zeros(columns)
        # the changes scheduled at the end of the run (gate edges, source knots, delayed actions) are the start of the next
        # one, whatever the rounding of the two times
        self.schedule = Schedule(context.edges_inside(t0, t1) if section is None else [], timing.tolerance, t1,
                                 t1 if section is not None else t1 - BOUNDARY_RTOL * timing.period,
                                 sources.cursor(t0, timing.tolerance) if sources is not None and sources.active else None)
        own = np.eye(len(p0), columns, n) if jac else [None] * len(p0)       # the time gradient of each action given
        for (tp, gate, value), gradient in zip(p0, own):
            self.schedule.insert(PendingAction(float(tp), int(gate), int(value), gradient))
        self.schedule.log = [(t0, p.t) for p in self.schedule.pending]
        self.logic = None if timing.discrete is None else LogicHook(timing.discrete, self.schedule)
        self.z_start = self.increments = self.key_start = None
        self.carry = Carry()
        self.suppress, self.suppress_start = set(), frozenset()
        self.sliding, self.exit_guard = SlidingWatch(context), None
        self.cluster, self.idle = EventCluster(context, t0, t1), 0
        self.jacobian_bad = self.jacobian_nonsmooth = False
        self.register_rounding = np.zeros(n)
        self.source_jumps, self.start_jumps, self.start_projections, self.start_energy = [], [], [], []
        self.stiffness = self.error_rate = 0.0
        self.pattern = []

    def generator_rows(self):
        """the states of each generator of the time-varying sources"""
        sources = self.context.timing.sources
        return [] if sources is None else [slice(off, off + g.dim) for off, g in sources.entries]

    def resolve(self, key, **decision):
        """the configuration at the state of the run, from key (RunContext.resolve)"""
        return self.context.resolve(self.z, key, **decision)

    def flow(self, a):
        """the rate of the state in configuration a"""
        return a.M @ self.z

    def written(self, rows):
        """the states `rows` were given values (a source event, a register write): their increments follow"""
        self.increments[rows] = self.z[rows] - self.z_start[rows]

    def write_registers(self, blocks, a, vectors=()):
        """the register writes of the sampled blocks `blocks`, which read the state in configuration a before any write;
        returns the vectors mapped as the state is"""
        disc = self.context.timing.discrete
        self.z, self.Jz, mapped = disc.write(blocks, a, self.z, self.Jz, vectors, self.register_rounding)
        self.written(disc.reg_index)
        return mapped

    def advance(self, end):
        """to the end of an interval (IntervalResult)"""
        self.t, self.Jz = end.t, end.Jz
        if end.pair is None:
            self.increments += end.dz
            self.z = self.z_start + self.increments
        else:
            self.z = end.pair[0].copy()
            # the increment from the run's start state, read from the pair state before rounding
            self.increments[:] = pair_minus(end.pair, pair_state(self.z_start))[0]
        self.context.update_scales(self.z)

    def shift(self, z, z_new):
        """the state moves by z_new - z, without time or as the end of a sliding segment"""
        self.increments += z_new - z
        self.z = self.z_start + self.increments

    def log_border(self, kind, a, *entry):
        """an entry of the border test's record: (kind, configuration, time, state, sensitivity, ...)"""
        if self.border_log is not None and self.Jz is not None:
            self.border_log.append((kind, a, self.t, self.z.copy(), self.Jz.copy(), *entry))


def consistent_start(run, exact, allowance=NO_TRANSITION):
    """the configuration at the start state is the instantaneous solver's decision, jumps included: the solver enters a
    configuration whose loop / cut-set constraints the start state violates only where the ideal pairs carry their impulses
    forward.  Such a start state is only an initial value (warm start, Newton iterate), never a state reached during a run,
    where a jump beyond the allowance is not admissible.  This projects the state onto the constraints of the chosen
    configuration (impulsive charge / flux redistribution) and re-solves at the projected state until the configuration is
    stable.  A jump into a configuration the solver entered by changing pair modes is reported in start_jumps (the pairs,
    resistive energy |C'x + c'u|^2 / 2), a jump of the ordinary start projection (no pair changed) in start_projections (the
    constraint); both in start_energy with the diode threshold loss V_F dQ: (element(s), resistive J, diode threshold J,
    total J) (transient: info['start_jumps'] and a warning).
    exact: the start state carries no event-location error (a time instant, not a section crossing located by the event
    search): the pairs are decided with the arithmetic bound (resolution 'exact', lcp module docstring) -- a crossing
    ahead of the start, however close, is a later instant located by its event function, not part of the start.
    allowance: that of the transition out of the configuration a continued run was left in."""
    context, net = run.context, run.context.net
    n, nsw = net.n, net.nsw
    key_in = run.key
    run.key = run.resolve(run.key, jump=True, exact=exact, allowance=allowance)
    a = context.configuration(run.key)
    if a.cons_x is None:
        return
    x_b = run.z[:n].copy()
    v0 = constraint_residual(a, run.z)[0]
    allowed = context.jump_allowance(a, run.z, allowance)[0]
    label = None
    if (np.abs(v0) > allowed).any():
        i = int(np.argmax(np.abs(v0) / allowed))
        label = '%s %s' % ({'loop': 'capacitor-loop', 'cut': 'inductor cut-set'}.get(a.cons_kind[i], 'constraint'),
                           a.cons_names[i])
        key_j = a.key
    e_res = 0.0
    for _ in range(40):
        v = constraint_residual(a, run.z)[0]
        e_res += 0.5 * float(v @ v)
        project_state(run, a, False)
        key = run.resolve(run.key, jump=True, exact=exact, allowance=allowance)
        if key == run.key:
            break
        run.key = key
        a = context.configuration(key)
        if a.cons_x is None:
            break
    if label is not None:
        try:
            e_vf = threshold_jump_loss(net, context.elements, key_j, x_b, run.z[:n])[0]
        except Exception:            # noqa: BLE001 -- a report, never a failure
            e_vf = float('nan')
        changed = [net.d_el[j].name for j in range(net.nd) if key_j[nsw + j] != key_in[nsw + j]]
        if changed:
            label = ', '.join(changed)
        (run.start_jumps if changed else run.start_projections).append((label, e_res))
        run.start_energy.append((label, e_res, e_vf, e_res + e_vf))
    context.update_scales(run.z)
    if run.start_jumps:
        context.stats['start_jumps'] = context.stats.get('start_jumps', 0) + 1


def event_element_name(net, triggers, kind, el):
    if kind in (EV_DON, EV_DOFF, EV_QOFF, EV_IRR):
        return net.d_el[el].name
    if kind in (EV_CQUP, EV_CQDN):
        return net.cq_el[el].name
    if kind in MODE_EVENTS:
        return net.seg[el].name
    return triggers[el].name


def initial_state_vector(n, defaults, state_names, indices, x0):
    if x0 is None:
        return defaults.copy()
    if isinstance(x0, dict):
        x = defaults.copy()
        for k, v in x0.items():
            if k in state_names:
                x[state_names.index(k)] = _V.real('x0', k, v)
            elif k in indices:
                x[indices[k]] = _V.real('x0', k, v)
            else:
                raise InputError('unknown state %r (states: %s)' % (k, state_names))
        return x
    x = _V.array('initial state', 'x0', x0).ravel().copy()
    if len(x) != n:
        raise InputError('x0 must have %d entries %s' % (n, state_names))
    return x


def sample_times(period, t0, t1, nsamp, T=None):
    T = period if T is None else T
    dt = T / nsamp
    k0 = int(math.ceil(t0 / dt - 1e-9))
    k1 = int(math.ceil(t1 / dt - 1e-9))
    ts = np.arange(k0, k1) * dt
    return ts[(ts >= t0) & (ts < t1)]


def suppressed_triggers(triggers, names):
    """trigger names (or event ids) -> set of trigger event ids: the guard rows the trigger's direction creates (a
    falling-only trigger has no rising row; an id of a row that does not exist would never be released and would come
    back as the trigger's name at the end, suppressing the real row of the next continued run)"""
    if not names:
        return frozenset()
    out = set()
    tn = [tr.name for tr in triggers]
    for nm in names:
        if isinstance(nm, tuple):
            out.add(nm)
            continue
        if nm not in tn:
            raise InputError('unknown trigger %r' % nm)
        k = tn.index(nm)
        if triggers[k].direction >= 0:
            out.add((EV_TRIG, k, 1))
        if triggers[k].direction <= 0:
            out.add((EV_TRIG, k, -1))
    return frozenset(out)


def opening_arming(reading, carry):
    """the arming of the guards where an interval opens at the state of the reading: that of a point, and of those that the
    carry holds armed the ones that its way to the start leaves so (Carry.since): every one where the flow goes on, else a
    trigger, and after a re-anchored smooth source a diode guard as well, that is clearly below zero or rising"""
    armed, carried, kinds = reading.point_arming(), carry.armed, reading.a.ev_kind
    if carried is None or len(carried) != len(kinds):
        return armed
    if carry.since == Carry.CONTINUED:
        return armed | carried
    keep = kinds == EV_TRIG
    if carry.since == Carry.SAME_FLOW:
        keep |= (kinds == EV_DON) | (kinds == EV_DOFF)
    return armed | (carried & keep & reading.approaching())


def located_event(run, a):
    """the end of an interval of no length at the zero of the guard that a sliding segment ended on, which is an event there;
    None where configuration a has no such guard"""
    row, run.exit_guard = a.ev_row.get(run.exit_guard), None
    if row is None:
        return None
    z = run.z
    crossed = np.zeros(a.Cev.shape[0], dtype=bool)
    crossed[row] = True
    armed = opening_arming(run.read(a, z), run.carry) | crossed
    zero = np.zeros_like(z)
    return IntervalResult(run.t, z, run.Jz, _Event(z.copy(), crossed, z.copy(), armed, zero), zero, armed, None)


def grid_end(t, span):
    """the end of an interval of a whole number of steps, span long, from t: rounded up so that no remainder of nearly a step
    is left to the dyadic levels (C++ grid_end)"""
    end = t + span
    while end - t < span:
        end = math.nextafter(end, math.inf)
    return end


def tier_cost_steps(n, N, nev):
    """The cost of a configuration's decay tiers in base steps of its interval (C++ tier_cost_steps): their Schur form
    with Schur vectors, reordering and coarse-step criterion, MODE_TIER_COST n^3 / 2 multiply-adds, against a base
    step's (n + 3 n_ev) N (the state rows, the guard rows, their scales and derivative rows).  An interval no longer
    than that does not consider a coarser grid: even a coarse grid from its start saves fewer steps."""
    return 0.5 * MODE_TIER_COST * float(n) ** 3 / (float(n + 3 * nev) * float(N))


def tier_content(tiers, k, z):
    """the bound at time 0 of tier k's part in every guard from state z = [x; u] (ConfigurationCache.step_tiers):
    gain_i (|l z|_2 + rounding labs |z| + wx |D^-1 x|_2 + wu |u|_2 + uerr |u|) (C++ choose_stride)"""
    n = len(tiers['dinv'])
    coefficient = (float(np.linalg.norm(tiers['l'][k] @ z)) + tiers['rounding'] * float(tiers['labs'][k] @ np.abs(z)) +
                   tiers['wx'][k] * float(np.linalg.norm(tiers['dinv'] * z[:n])) +
                   tiers['wu'][k] * float(np.linalg.norm(z[n:])) + float(tiers['uerr'][k] @ np.abs(z[n:])))
    return tiers['gain'][k] * coefficient


def _log_partial_exp(m, x):
    """log sum_{k<m} x^k / k! (x >= 0)"""
    if x <= 0.0 or m <= 1:
        return 0.0
    terms = [k * math.log(x) - math.lgamma(k + 1) for k in range(m)]
    top = max(terms)
    return top + math.log(sum(math.exp(t - top) for t in terms))


def decay_time(q, sigma, nu, m):
    """The first time s >= 0 from which q e^{-sigma t} sum_{k<m} (nu t)^k / k! <= 1 for all t >= s (C++ decay_time).
    Every term e^{-sigma t} t^k decreases for t >= k / sigma, so the bound decreases from t_m = (m - 1) / sigma: above 1
    there, s is its crossing (bisection, the upper end); else s = 0 if the sum of the terms' maxima over [0, t_m]
    (term k at k / sigma) keeps it within 1, t_m otherwise."""
    if not q > 0.0:
        return 0.0
    if math.isinf(q):
        return math.inf
    lq = math.log(q)
    if m <= 1 or nu <= 0.0:
        return lq / sigma if lq > 0.0 else 0.0

    def g(t):
        return lq - sigma * t + _log_partial_exp(m, nu * t)
    tm = (m - 1) / sigma
    if g(tm) <= 0.0:
        peaks = [k * math.log(nu * k / sigma) - k - math.lgamma(k + 1) if k else 0.0 for k in range(m)]
        top = max(peaks)
        return 0.0 if lq + top + math.log(sum(math.exp(p - top) for p in peaks)) <= 0.0 else tm
    lo, hi = tm, tm + max(lq, 1.0) / sigma
    while g(hi) > 0.0:
        lo, hi = hi, 2.0 * hi
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if g(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    return hi


def choose_stride(tiers, h0, levels, z, tolerance, span):
    """The grid of an interval of length span from state z (base step h0, levels L of its propagator; tolerance: the
    guards' event tolerances at z, GuardReading): (s, j, error), the base grid for s and the grid of 2^j base steps
    (table error per step `error`) after it; j = 0: the base grid throughout (C++ choose_stride).  The K tiers of
    ConfigurationCache.step_tiers count as decayed from the time each one's part in every guard is below
    MODE_CONTENT_MARGIN / K times that guard's event tolerance at z (their sum below MODE_CONTENT_MARGIN times it):
    |part_i(t)| <= tier_content_i e^{-sigma t} sum_{k<m} (nu t)^k / k! (decay_time).  The grid with the fewest steps
    is taken (a later start costs one dyadic start scan, L levels)."""
    if tiers is None or not span > 2.0 * h0:
        return 0.0, 0, 0.0
    K = len(tiers['rate'])
    tau = (MODE_CONTENT_MARGIN / K) * tolerance
    best = span / h0
    out = (0.0, 0, 0.0)
    S = 0.0
    for k in range(K):
        part = tier_content(tiers, k, z)
        q = 0.0
        for i in np.flatnonzero(part > 0.0):
            q = max(q, part[i] / tau[i]) if tau[i] > 0.0 else math.inf
        s = decay_time(q, tiers['rate'][k], tiers['nu'][k], int(tiers['size'][k]))
        S = max(S, s)
        if not S < span:
            break
        j = int(tiers['stride'][k])
        if j <= 0:
            continue
        # the coarse grid starts on a point of its own lattice from the interval start (a whole number of its
        # steps): its points and the dyadic points below them are points of the base grid
        H = math.ldexp(h0, j)
        Sq = math.ceil(S / H) * H
        if not Sq < span:
            continue
        cost = Sq / h0 + (span - Sq) / H + (levels if Sq > 0.0 else 0.0)
        if cost < best:
            best, out = cost, (Sq, j, float(tiers['error'][k]))
    return out


class Interval:
    """One interval as its stages share it (C++ Interval): configuration a on the grid of d from the state of the run, which
    stays as it is, to t_b or the first state event.

    Window: t_a, t_b; z_a the state at t_a; span = t_b - t_a = K h + rem with the base step h; L the finest dyadic level, Lb
    that of the time tolerance (a stiff transient can hold a complete excursion of a guard inside the tolerance: it is
    resolved on the levels beyond it).  Guards (open_guards): floor and knees of their event tolerances, suppressed (None:
    none).  Current point: z; dz = z - z_a from the exact increments; armed, the guards; steps, the base steps passed; path,
    the dyadic levels passed after them; Jz, the sensitivity after the base steps; grid, the states at the base steps as
    blocks of rows (None: no record).  event: the state event found, steps and path then lead to it.  trajectory: the pair
    trajectory of the precise flow and pair its current point (None: binary64 stepping)."""
    __slots__ = ('run', 'context', 'a', 'd', 't_a', 't_b', 'z_a', 'span', 'h', 'K', 'rem', 'L', 'Lb', 'floor', 'knees',
                 'suppressed', 'z', 'dz', 'armed', 'steps', 'path', 'Jz', 'grid', 'event', 'trajectory', 'pair')

    def __init__(self, run, a, d, t_b):
        self.run, self.context, self.a, self.d = run, run.context, a, d
        self.t_a, self.t_b, self.z_a = run.t, t_b, run.z
        self.span, self.h = t_b - run.t, d.h
        self.K = int(self.span / d.h)
        self.rem = self.span - self.K * d.h
        if self.rem < 0.0:
            self.K -= 1
            self.rem += d.h
        elif self.rem >= d.h:
            self.K += 1
            self.rem -= d.h
        self.L, self.Lb = d.L, run.context.bisection_levels(d)
        self.floor = self.knees = self.suppressed = None
        self.z, self.dz, self.armed = run.z, np.zeros_like(run.z), None
        self.steps, self.path = 0, []
        self.Jz = run.Jz
        self.grid = None if run.rec is None else [run.z[None, :]]
        self.event = self.trajectory = self.pair = None
        if d.precise is not None:
            start = unrounded(run.carry.pair, run.z)
            self.trajectory = d.precise.trajectory(run.z if start is None else start)
            self.pair = self.trajectory.opening

    def tail(self):
        """the dyadic levels of the remainder, the coarsest first"""
        return dyadic_bits(self.rem / self.h, self.L) if self.rem > 0.0 else []

    def tolerance(self, Z):
        """the event tolerances of the guards at a state or at rows of states"""
        return event_tolerance(np.abs(Z) @ self.a.Cabs.T, self.floor, self.knees)

    def move(self, inc):
        """the current point moves by the increment inc"""
        self.dz = self.dz + inc
        self.z = self.z_a + self.dz

    def transport(self, table):
        """the sensitivity over the table exp(M t) - I"""
        if self.Jz is not None:
            self.Jz = self.Jz + table @ self.Jz

    def keep(self, Z):
        """the states at the next base steps, as rows"""
        if self.grid is not None:
            self.grid.append(Z)


def open_guards(s):
    """read the guards where the interval opens: the floors and knees of their tolerances, which are armed, and which are
    suppressed: the triggers of the run that wait for their function to come back, and those already beyond the band in which
    an unarmed guard does not fire (a trigger whose condition holds fires only after re-arming)"""
    a, z, context, trajectory = s.a, s.z_a, s.context, s.trajectory
    value = scale = None
    if trajectory is not None:
        value = trajectory.observe(s.pair)[0]
        scale = trajectory.flow.guard_abs @ np.abs(s.pair[0])
    reading = GuardReading(a, z, context.scales.viq, context.knees(a), value, scale)
    s.floor, s.knees = reading.floor, reading.knees
    s.armed = opening_arming(reading, s.run.carry)
    if s.knees is not None and np.any(reading.tolerance < EVENT_RELATIVE_TOLERANCE * reading.scale + s.floor):
        context.stats['near_ideal'] = context.stats.get('near_ideal', 0) + 1
    suppressed = reading.above()
    if suppressed.any() and context.options.start_fire:
        # a diode function already beyond its threshold (state moved after the resolution, e.g. by the projection of a
        # configuration change) is not suppressed: (a) if the resolution judges that diode inconsistent it fires at
        # once; (b) else it fires when it leaves twice the resolution band
        diode = suppressed & ((a.ev_kind == EV_DOFF) | (a.ev_kind == EV_DON))
        if diode.any():
            context.stats['start_fire'] = context.stats.get('start_fire', 0) + 1
            suppressed &= ~diode
            later = diode & ~np.isin(a.ev_el, context.violations(a, z, a.key))
            if later.any():
                current, voltage = context.bands(a, z)
                elements = a.ev_el[later]
                band = np.where(a.ev_kind[later] == EV_DOFF, current[elements], voltage[elements])
                s.floor[later] = np.maximum(s.floor[later], 2.0 * band / UNARMED_THRESHOLD_FACTOR)
    for fid in s.run.suppress:
        row = a.ev_row.get(fid)
        if row is not None:
            suppressed[row] = True
    s.suppressed = suppressed if suppressed.any() else None


def locate_crossing(s, level, z_hi, dz_hi, path_hi, cap=None):
    """the event of the interval: the crossing between the current point (not crossed) and z_hi (crossed), one step of `level`
    apart or the time cap, found by bisection (events.bisect_event)"""
    context, a = s.context, s.a
    s.event, s.path = bisect_event(context.net.n, s.knees, context.options.bisect_rtol, context.state_scale_vector,
                                   a.bracket_rows(), s.d.dyadic_steps(), s.z, s.path, level, z_hi, path_hi, s.armed, s.Lb,
                                   s.suppressed, s.floor, s.z_a, s.dz, dz_hi, cap)
    s.armed = s.event.armed


def armed_before(s, G, TOL, k):
    """the arming of the guards before row k of the points that follow the current one, none of which has crossed up to it"""
    return first_crossing(G[:k], TOL[:k], s.armed, s.suppressed)[1] if k else s.armed


def maximum_after(s, Z, inc, G, D, TOL, level):
    """the first interior maximum that crosses between the current point and the points Z that the increments inc lead to from
    it, steps of `level` apart (events.interior_maximum); G, D: the guards and their rates, those of the current point first"""
    return interior_maximum(s.a.derivative_rows(), s.d.dyadic_steps(), np.vstack([s.z, Z]), np.vstack([s.dz, s.dz + inc]), G,
                            D, np.vstack([s.tolerance(s.z), TOL]), [level] * (len(D) - 1), s.armed, s.suppressed, s.Lb)


def scan_initial_dyadics(s):
    """the points h 2^-L, .., h/2 of the first step, read from its start: stiff transients right after a change"""
    a, h, L = s.a, s.h, s.L
    # levels L, L-1, ..., lmin with h 2^-l < span (time order), as a view
    lmin = 1 if s.span > 0.5 * h else max(1, int(math.floor(math.log2(h / s.span))) + 1)
    while lmin <= L and h * 2.0 ** (-lmin) >= s.span:
        lmin += 1
    cnt = L - lmin + 1
    if cnt <= 0:
        return
    lv = list(range(L, lmin - 1, -1))
    dZ = s.d.Erev[:cnt] @ s.z_a
    Z = s.z_a + dZ
    G = Z @ a.Cev.T
    TOL = s.tolerance(Z)
    k, armed = first_crossing(G, TOL, s.armed, s.suppressed)
    peak = None
    if s.context.options.hump:
        # scan intervals (Z[i-1], Z[i]) of level lv[i-1] = L - i + 1; only those
        # coarser than the time-resolution level Lb can hide a maximum that matters
        last = k if k >= 0 else cnt - 1
        j0 = max(L - s.Lb + 1, 0)
        if last - j0 >= 1:
            D = Z[j0:last + 1] @ a.CevM.T
            if ((D[:-1] > 0.0) & (D[1:] < 0.0)).any():
                peak = interior_maximum(a.derivative_rows(), s.d.dyadic_steps(), Z[j0:last + 1], dZ[j0:last + 1],
                                        G[j0:last + 1], D, TOL[j0:last + 1], lv[j0:last], armed_before(s, G, TOL, j0),
                                        s.suppressed, s.Lb)
    if peak is not None:
        # a maximum between Z[k-1] and Z[k]
        k = peak.interval + j0
        armed = armed_before(s, G, TOL, k)
    s.armed = armed
    if k > 0:
        s.z, s.dz, s.path = Z[k - 1], dZ[k - 1], [lv[k - 1]]
    if peak is not None:
        locate_crossing(s, lv[k - 1], peak.z, peak.dz, s.path + peak.path, peak.cap)
    elif k >= 0:
        locate_crossing(s, lv[max(k - 1, 0)], Z[k], dZ[k], [lv[k]])


def scan_standard_steps(s):
    """the base steps, vectorized in chunks (the chunk grows up to chunk_limit in configurations whose step is limited by a
    fast oscillatory mode)"""
    context, a, d, h = s.context, s.a, s.d, s.h
    options, scales = context.options, context.scales
    CevT, CevMT = a.Cev.T, a.CevM.T
    kc_lim = options.chunk
    kc_max = context.chunk_limit(d)
    g_prev = None
    d_prev = None
    while s.steps < s.K:
        kc = min(kc_lim, s.K - s.steps)
        P = d.powers(kc)
        inc = P @ s.z
        Z = s.z + inc
        G = Z @ CevT
        TOL = s.tolerance(Z)
        k, armed = first_crossing(G, TOL, s.armed, s.suppressed)
        context.observe_current(a, G[:(k + 1 if k >= 0 else kc)])
        peak = None
        if options.hump:
            last = k if k >= 0 else kc - 1
            D = np.empty((last + 2, len(s.armed)))
            D[0] = a.CevM @ s.z if d_prev is None else d_prev
            D[1:] = Z[:last + 1] @ CevMT
            turning = (D[:-1] > 0.0) & (D[1:] < 0.0)                # a maximum inside
            if turning.any():
                g0 = a.Cev @ s.z if g_prev is None else g_prev
                Gr = np.concatenate([g0[None, :], G[:last + 1]])
                # necessary condition for a maximum that can reach a threshold >= 0:
                # tangent-line bound with the factor-2 margin of interior_maximum
                ga, gb, da, db = Gr[:-1], Gr[1:], D[:-1], D[1:]
                with np.errstate(divide='ignore', invalid='ignore'):
                    s_ = np.clip((gb - ga - db * h) / (da - db), 0.0, h)
                if (turning & (2.0 * (ga + da * s_) - np.maximum(ga, gb) >= 0.0)).any():
                    peak = maximum_after(s, Z[:last + 1], inc[:last + 1], Gr, D, TOL[:last + 1], 0)
        if peak is not None:
            k = peak.interval - 1                    # a maximum before Z[k], after Z[k - 1] or the current point (k = 0)
            armed = armed_before(s, G, TOL, k)
        s.armed = armed
        passed = k if k >= 0 else kc                 # steps before the event
        if passed:
            s.transport(P[passed - 1])
            s.keep(Z[:passed])
            scales.track(Z[:passed])
            s.steps += passed
        if k >= 0:
            dz_hi = s.dz + inc[k]
            if k > 0:
                s.z, s.dz = Z[k - 1], s.dz + inc[k - 1]
            if peak is not None:
                locate_crossing(s, 0, peak.z, peak.dz, peak.path, peak.cap)
            else:
                locate_crossing(s, 0, Z[k], dz_hi, [0])
            return
        s.move(inc[-1])
        if kc_max > options.chunk:
            g_prev = G[-1]
            d_prev = D[-1] if options.hump else None
            if kc_lim < kc_max:
                kc_lim = min(2 * kc_lim, kc_max)


def scan_dyadic_remainder(s):
    """the binary sub-steps of the remainder; where a guard rises at its start and falls at its end they are passed again with
    the search for interior maxima in each"""
    a = s.a
    bits = s.tail()
    start = s.z, s.dz, s.armed
    pass_remainder(s, bits, False)
    if s.event is None and bits and s.context.options.hump:
        if ((a.CevM @ start[0] > 0.0) & (a.CevM @ s.z < 0.0)
                & (a.Cev @ s.z < UNARMED_THRESHOLD_FACTOR * s.tolerance(s.z))).any():
            s.z, s.dz, s.armed = start
            s.path = []
            pass_remainder(s, bits, True)


def pass_remainder(s, bits, maxima):
    """the binary sub-steps `bits` from the current point; maxima: with the search for interior maxima in each"""
    a, E = s.a, s.d.E
    if maxima:
        g = a.Cev @ s.z
        rate = a.CevM @ s.z
        tolerance = s.tolerance(s.z)
    for l in bits:
        inc = E[l] @ s.z
        dz = s.dz + inc
        z = s.z_a + dz
        gn = a.Cev @ z
        tn = s.tolerance(z)
        crossed = np.where(s.armed, gn >= 0, gn > UNARMED_THRESHOLD_FACTOR * tn)
        if s.suppressed is not None:
            crossed &= s.armed | ~s.suppressed
        crossed = crossed.any()
        if maxima:
            rn = a.CevM @ z
            if l < s.Lb and not crossed and \
                    ((rate > 0.0) & (rn < 0.0) & (g < UNARMED_THRESHOLD_FACTOR * tolerance) &
                     (gn < UNARMED_THRESHOLD_FACTOR * tn)).any():
                peak = maximum_after(s, z, inc, np.vstack([g, gn]), np.vstack([rate, rn]), tn, l)
                if peak is not None:
                    locate_crossing(s, l, peak.z, peak.dz, s.path + peak.path, peak.cap)
                    return
            g, rate, tolerance = gn, rn, tn
        if crossed:
            locate_crossing(s, l, z, dz, s.path + [l])
            return
        s.armed = s.armed | (gn < -tn)
        s.z, s.dz = z, dz
        s.path.append(l)


def advance_stiff_free(s):
    """the precise flow without guards: steps on the pair tables, the sensitivity on their high words"""
    trajectory = s.trajectory
    observed = set(observed_steps(0, s.K).tolist())
    for k in range(s.K):
        s.pair = trajectory.step(s.pair, 0)
        s.keep(s.pair[0][None, :])
        if k in observed:
            s.context.scales.track(s.pair[0])
        s.transport(s.d.E[0])
    s.steps = s.K
    s.path = s.tail()
    s.pair = trajectory.advance(s.pair, s.path)
    s.z, s.dz = s.pair[0].copy(), pair_minus(s.pair, trajectory.start)[0]


def advance_event_free(s):
    """binary64 stepping without guards"""
    d, chunk = s.d, s.context.options.chunk
    while s.steps < s.K:
        kc = min(chunk, s.K - s.steps)
        P = d.powers(kc)
        inc = P @ s.z
        Z = s.z + inc
        s.keep(Z)
        s.context.scales.track(Z[observed_steps(s.steps, kc)])
        s.move(inc[-1])
        s.transport(P[-1])
        s.steps += kc
    s.path = s.tail()
    for l in s.path:
        s.move(d.E[l] @ s.z)


def finish_interval(s, base, same_piece):
    """the end of the interval, at t_b or at its event: the sensitivity over the dyadic levels, the time, the recorder's
    piece"""
    d, event, trajectory = s.d, s.event, s.trajectory
    for l in s.path:
        s.transport(d.E[l])
    t_end = s.t_b
    if event is not None:
        if trajectory is None and d.physical is not None:
            # binary64 stepping on tables from the exact stamps: the verdicts at the crossing read the vector field of a
            # stiff configuration on the pair trajectory to it (the binary64 state's rounding along the fast modes,
            # carried through the stiff generator, would exceed the field of the surviving modes)
            event.field_z = d.physical.replay(s.z_a, s.a, s.steps, s.path)
        s.z, s.dz = event.z, event.dz
        t_end = min(s.t_b, s.t_a + s.steps * s.h + sum(s.h * 2.0 ** (-l) for l in s.path))
    if s.grid is not None:
        s.run.rec.piece(s.a, d, s.t_a, t_end, s.z_a, s.z, np.vstack(s.grid), s.steps, s.path,
                        precise_start=None if trajectory is None else trajectory.start, precise_end=s.pair,
                        base=base, continued=same_piece)
    return IntervalResult(t_end, s.z, s.Jz, event, s.dz, s.armed, s.pair)


def propagate_interval(run, a, d, t_b, base, same_piece):
    """propagate configuration 'a' on the grid of d from the state of the run (which stays as it is) to t_b or to the first
    state event.  Returns an IntervalResult.  base: the configuration's base propagator, d or the one d is a coarser grid of
    (the recorder's piece belongs to it); same_piece: the recorder's piece before goes on."""
    if t_b <= run.t:
        # no time passes: what is handed in is the end (a segment that ends at a scheduled instant hands its surfaces'
        # guards armed to the instant)
        return IntervalResult(run.t, run.z, run.Jz, None, np.zeros_like(run.z), run.carry.armed,
                              unrounded(run.carry.pair, run.z))
    s = Interval(run, a, d, t_b)
    if len(a.ev_kind):
        open_guards(s)
        if s.trajectory is not None:
            scan_stiff_guards(s)
        else:
            if run.context.options.scan:
                scan_initial_dyadics(s)
            if s.event is None:
                scan_standard_steps(s)
            if s.event is None:
                scan_dyadic_remainder(s)
    elif s.trajectory is not None:
        advance_stiff_free(s)
    else:
        advance_event_free(s)
    return finish_interval(s, base, same_piece)


def run_core(context, x0, t0, t1, key0=None, jac=False, rec=None, gv0=None, section=None, pending0=None, suppress0=None,
             nsec=1, border_log=None):
    """simulate from t0 to t1.  Returns dict(z, x, key, gv, Jz, t, n_ev, pending, ...).

    pending0: delayed trigger actions still pending at t0, [(t_abs, gate index, value), ...].
    With jac the sensitivity Jz = dz/d[x0, t_pending0] has one extra column per entry of
    pending0 (d z / d t_k: the action of entry k happens at t_k), and every action still
    pending at the end carries its time sensitivity d t / d[x0, t_pending0] (row vector).
    suppress0: trigger functions that fired just before t0 and have not re-armed (edge-
    triggered: a trigger fires once per crossing); out['suppress'] is the set at the end.
    key0: the configuration before the changes scheduled at t0 (the left limit; gv0 holds the gates after them).  The
    start of such a run is an instant like every other (StartInstant).  Without key0 the run starts afresh: nothing
    stands before t0, no guard is judged across its start.  A section run starts at a located crossing, whose actions gv0
    holds already.  section, nsec, border_log: Run."""
    if section is None:
        check_edge_density(context, t0, t1)
    run = Run(context, x0, t0, t1, key0, jac, rec, gv0, section, pending0, nsec, border_log)
    start_run(run, key0, gv0, suppress0)
    while True:
        a, end = run_interval(run)
        if end is None:
            continue
        if end.event is not None:
            if not state_event(run, a, end):
                break
        else:
            if border_log is not None:
                border_log.append(('instant', run.t))
            if run.t >= t1:
                break
            scheduled_instant(run, a, end)
    return end_run(run)


def start_run(run, key0, gv0, suppress0):
    """from the arguments of run_core to the state and configuration the first interval starts from"""
    context, t0 = run.context, run.t0
    continued = key0 is not None and run.section is None
    context.scales.init_for_run(context.net, context.options, run.z)
    start = z_left = None
    if continued:
        if run.logic is not None and gv0 is None:
            run.gv = left_limit_bits(run)[1]
        start = StartInstant(run, key0)
        run.gv = start.gates_after
        if run.logic is not None and not start.jump:
            run.logic.settle(t0, start.gv, run.gv, start.gradient)
        run.key = context.scheduled_key(start.key, run.gv)
        if start.timed:
            # the field before an action due at t0, carried through the projections of the start (the reset-map
            # saltation of input_jump)
            run.Jz = np.hstack([run.Jz, run.flow(start.configuration)[:, None]])
    else:
        if gv0 is not None:
            # a start from given gates at a source knot: the knot's jump is an instant of this run (the previous run ended at
            # its left limit), its trigger crossings are judged from the generators' left limits
            z_left = left_sources(run)
        if run.logic is not None:
            start_logic(run, gv0 is None, z_left)
            z_left = None                       # the logic network has judged the knot
    consistent_start(run, run.section is None,          # a section start is a located crossing: not exact
                     NO_TRANSITION if start is None or not start.changed else Allowance(start.configuration))
    run.key_start = run.key
    run.z_start, run.increments = run.z.copy(), np.zeros_like(run.z)
    run.suppress.update(suppress0 or ())
    opening = None if run.rec is None or not continued else EventBuffer()
    armed = None                # the arming a settlement of guards at t0 leaves
    if start is not None and start.changed:
        run.suppress.update(standing_above(start.configuration, start.z, run.read))
        armed = start_transition(run, start, opening)
    if run.logic is not None and run.logic.clocked:
        if start is not None and run.Jz is not None and start.gradient is None:
            run.jacobian_bad = True
        armed = flush(run, None if start is None else start.gradient, armed, opening)
    if z_left is not None:
        left = run.z.copy()
        for rows in run.generator_rows():
            left[rows] = z_left[rows]
        armed = input_jump(run, context.configuration(run.key), left, None, gradient=run.fixed)
    if run.logic is not None and gv0 is None and not continued:
        # a fresh start: the comparators read their inputs after the start's register writes (the configuration
        # follows their bits)
        before = run.gv.copy()
        a = context.configuration(run.key)
        if context.timing.discrete.comparator_levels(context.triggers, a, run.z, run.gv):
            run.logic.settle(t0, before, run.gv, run.fixed)
            armed = input_jump(run, a, run.z, None, gradient=run.fixed)
            armed = flush(run, None, armed)
    a = context.configuration(run.key)
    if armed is not None:
        # the first interval arms its guards as at any point, and those the settlement left with their crossing due
        run.carry.armed = armed | run.read(a, run.z).point_arming()
    if suppress0:
        # read at the left limit of a continued run, as the run before it reads its own set at its end
        run.suppress_start = (stated_suppression(suppress0, a, run.z, run.read) if start is None else
                              stated_suppression(suppress0, start.configuration, start.z_given, run.read))
    run.suppress.update(standing_above(a, run.z, run.read))
    if run.rec is not None:
        run.rec.begin(t0, run.t1, run.z, run.key, run.gv)
        if opening is not None:
            opening.replay(run.rec)
    if context.instrument.density_abort is not None:
        raise context.instrument.density_abort
    context.stats['n_runs'] += 1


def start_logic(run, fresh, z_left):
    """the discrete layer at the start of a run that is not continued: the scheduled edges at t0 act at the start of the run
    (start-inclusive: x0 holds the registers at t0-); a fresh start builds its left limit first (left_limit_bits); the edges
    at t0 then propagate through the logic network as at any instant.  z_left: the state with the generators at their left
    limits where t0 is a source knot, else None"""
    context, t0 = run.context, run.t0
    if fresh:
        before, run.gv = left_limit_bits(run)
    else:
        if context.timing.discrete.comparators and run.section is None:
            run.key = correct_comparators(run, run.key, run.z if z_left is None else z_left, run.gv)
        if z_left is not None:
            # given gates at a source knot: the comparators and the triggers take the knot's jump and the logic network
            # settles before the edges at t0 act
            a = context.configuration(run.key)
            run.key, fired, armed = settle_sensed_gates(run, a, run.key, run.gv, None, run.schedule, run.logic, run.fixed,
                                                        z_left=z_left, allowance=Allowance(a))
            suppress_fired(run.suppress, fired, armed, context.configuration(run.key))
        before = run.gv.copy()
        for gate, value in context.edges_at(t0):
            before[gate] = 1 - value
    run.logic.settle(t0, before, run.gv, run.fixed)
    run.key = context.scheduled_key(run.key, run.gv)


def run_interval(run):
    """one interval: from the present state in its configuration a to the next stop of the schedule or the first state event.
    Returns (a, its IntervalResult, without an event that is judged at the instant or the start after it), and None for the
    result where the search found a contact that is no crossing: the run goes on from it"""
    context = run.context
    t_stop = run.schedule.next_stop(run.t)
    a = context.configuration(run.key)
    d = context.dynamics(a)
    run.stiffness = max(run.stiffness, d.error)
    run.error_rate = max(run.error_rate, d.error / d.h if d.physical is not None else MACHINE_EPSILON * d.rho)
    # a trigger that fired stays suppressed while its function keeps rising (the
    # same crossing continues, e.g. a tank voltage still falling after the turn-on it
    # triggered); it is released when the function re-arms below zero, or stands back at zero without rising
    # (at the start or at the end of an interval: a later rise is a new crossing, e.g. the sliding mode of a
    # zero-hysteresis comparator)
    release_turned(run.suppress, a, run.z, run.read)
    # the held values of the configuration's modes (segments.anchor): the increment carries the move, and
    # the constraints of the configuration follow it (a capacitor on a block output)
    z, run.Jz = anchor_modes(context.net, a, run.z, run.Jz)
    if z is not run.z:
        run.increments += z - run.z
        run.z = z
        project_state(run, a, False)
    end = None if run.exit_guard is None else located_event(run, a)
    if end is None:
        # the border test's record of the orbit: every interval's configuration, start, sensitivity and the absolute floor of
        # its guards' event tolerances
        run.log_border('piece', a, guard_floor(a, context.scales.viq))
        end = propagate_to_stop(run, a, d, t_stop)
    if end is not None and end.event is not None and judged_later(run, a, end.event, t_stop):
        end = end._replace(event=None)
    return a, end


def judged_later(run, a, ev, t_stop):
    """whether the event ev of configuration a, found before the stop t_stop, belongs to what follows at its time: a guard
    that reaches zero at a scheduled instant whose changes jump z (a source step, a register
    write) is judged across that instant, from its left limit to its right limit (apply_instant), not as a
    state event before it: a sawtooth carrier that reaches a held duty of 1 at its reset ends no pulse; a passive diode
    transition coincident with the next run's opening gate edge is resolved with that edge by the start of that run"""
    if t_stop < run.t1 and t_stop - run.t <= run.schedule.width and instant_jumps(run, t_stop):
        return True
    return bool(run.t == run.t1 and run.section is None and run.context.edges_at(run.t)
                and all(a.ev_kind[i] in (EV_DON, EV_DOFF) for i in np.flatnonzero(ev.crossed)))


def propagate_to_stop(run, a, d, t_stop):
    """propagate configuration a (base propagator d) to t_stop or the first state event: the parts of the interval on its base
    and coarser grid and between the cuts of a record.  Returns the IntervalResult of the last part, None where what was found
    is a contact that is no crossing before t_stop"""
    context, options = run.context, run.context.options
    # the grid of the interval: the base grid, or from the time the oscillatory modes that set the base step have
    # decayed below the guards' event tolerances the grid of 2^j base steps (choose_stride).  A
    # recorded interval on two grids is one piece (its base part continued on the coarse grid).
    d_next, t_grid, d_base, same_piece = None, t_stop, d, False
    if t_stop - run.t > 2.0 * d.h:
        s_split, coarse = context.coarse_grid(a, d, run.z, t_stop - run.t)
        if coarse is not None:
            run.stiffness = max(run.stiffness, coarse.error)
            if s_split > 0.0:
                t_grid, d_next = grid_end(run.t, s_split), coarse       # the base part: a whole number of base steps
            else:
                d = coarse
    while True:
        start, t_in, t_part = run.z, run.t, t_grid
        if run.rec is not None and options.rec_steps_max:
            # the step states of a recorded interval are held until it ends: it is cut after rec_steps_max steps
            t_part = min(t_grid, grid_end(run.t, options.rec_steps_max * d.h))
        end = propagate_interval(run, a, d, t_part, d_base, same_piece)
        run.advance(end)
        if run.t > t_in and (not run.pattern or run.pattern[-1] != run.key):
            run.pattern.append(run.key)     # configurations with a dwell (not the passage of a cascade)
        if run.suppress and end.armed is not None:
            # functions that re-armed are not suppressed
            run.suppress = set(f for f in run.suppress if not (f in a.ev_row and end.armed[a.ev_row[f]]))
            release_turned(run.suppress, a, run.z, run.read)
        if end.event is not None or run.t >= t_stop:
            break
        # the same flow goes on: after a cut, or on the coarser grid
        run.carry = Carry(end.armed, Carry.CONTINUED, end.pair)
        same_piece = run.t >= t_grid
        if same_piece:
            d, d_next, t_grid = d_next, None, t_stop
    ev = end.event
    if ev is None:
        return end
    for contact in unresolved_contacts(a, ev, start, min(d.h, t_stop - run.t), context.state_scale_vector):
        ev.crossed[contact] = False
        run.suppress.add(a.ev_id[contact])
        run.log_border('contact', a, [int(contact)])       # a tangent contact: a border of the period map at the orbit
    if ev.crossed.any():
        return end
    if run.t >= t_stop:
        return end._replace(event=None)
    run.idle = run.idle + 1 if run.t == t_in else 0
    if run.idle > options.max_cascade:
        raise ChatteringError('the run does not leave t = %.12g s: the search of %s finds no crossing guard '
                              'again and again' % (run.t, context.net.describe_key(run.key)))
    run.carry = Carry(pair=end.pair)
    return None


class EventCluster:
    """The state events of a run and the cluster the last one belongs to: consecutive events at most 4 time tolerances apart
    (C++ EventCluster).

    n_ev, counts: the events of the run and their number per label (kind, element); limit, periods: the most events the run
    may have (max_events_period per period of its length).  Of the cluster: same, its events less one; times, its distinct
    event times, and first and last; recent, the labels of its events; visited, {(key, gates): entries}, and rep, the
    entries into a configuration visited before."""
    __slots__ = ('n_ev', 'counts', 'limit', 'periods', 'width', 'same', 'rep', 'visited', 'recent', 'first', 'last', 'times')

    def __init__(self, context, t0, t1):
        self.n_ev, self.counts = 0, collections.Counter()
        self.limit, self.periods = event_limit(context, t0, t1)
        self.width = 4.0 * context.timing.tolerance
        self.last = -INF
        self._begin(-INF)

    def _begin(self, t):
        self.same = self.rep = 0
        self.visited, self.recent = {}, []
        self.first, self.times = t, 1

    def add(self, t):
        """an event at t"""
        self.n_ev += 1
        if t - self.last <= self.width:
            self.same += 1
            self.times += t != self.last
        else:
            self._begin(t)
        self.last = t

    def enter(self, key, gv):
        """the configuration key with the gates gv is entered: whether the cluster was in it before"""
        state = (key, gv.tobytes())
        entries = self.visited.get(state, 0)
        self.visited[state] = entries + 1
        self.rep += entries > 0
        return entries > 0

    def kind(self):
        """which kind of chattering the cluster is: a cycle of
        configurations at one instant, or events accumulating at advancing times (sliding along a guard / Zeno-like)"""
        if self.times <= 1:
            return (' -- all at the same time t: the configurations cycle at one instant (the resolution at that '
                    'instant does not settle)')
        return (' -- %d distinct event times over %.4g s, each within 4 x the event tolerance (%.4g s) of the previous '
                'one: events accumulating at advancing times (sliding along a guard or Zeno-like), not a cycle at a '
                'single instant' % (self.times, self.last - self.first, self.width))


def state_event(run, a, end):
    """a state event at the end of an interval in configuration a: the actions of the guards that crossed and the scheduled
    gate changes of the instant in one configuration change (an intermediate configuration has no time to carry storage
    current), the register writes the logic network clocks, then the sliding segment that starts or goes on there.  Returns
    whether the run goes on: False at the section"""
    context, cluster, sliding, ev = run.context, run.cluster, run.sliding, end.event
    options = context.options
    before = dict(key_before=run.key, gv_before=run.gv.copy(), Jz=None if run.Jz is None else run.Jz.copy(), z=run.z.copy(),
                  t=run.t)
    run.log_border('event', a, [int(i) for i in np.flatnonzero(ev.crossed)])
    cluster.add(run.t)
    rows = count_crossing_labels(run, a, ev)
    scale = sliding.scale(context.state_scale_vector())
    check_event_limits(run)
    pair = anchor_source_corner(run, a, ev, end.pair) if run.schedule.source_due(run.t) else end.pair
    newkey, gv_old = apply_state_actions(run, a, rows)
    if run.section_hit is not None:
        section_instant(run, a)
        return False
    writes = []
    if run.schedule.gates_due(run.t):
        gv_state = run.gv.copy()
        writes = effective_writes(collect_due_gates(run), gv_state)
    gradient = event_time_gradient(run, a, ev, rows)
    if run.logic is not None:
        run.logic.settle(run.t, gv_old, run.gv, gradient)
    key_new, sensed, armed = project_event_transition(run, a, ev, rows, pair, newkey, gv_old, writes, gradient)
    # chattering guard: cycling between configurations at one instant (a zero-
    # hysteresis comparator, inconsistent devices).  Monotone cascades through
    # distinct configurations (fast C_oss relaxations through dense CQ breakpoints)
    # do not count.
    if cluster.enter(key_new, run.gv) and cluster.rep > options.max_same:
        raise ChatteringError(
            'chattering at t = %.12g s: %d events at one instant, %d of them '
            're-entering a configuration already visited at that instant, last '
            'ones %s [%s]%s' % (run.t, cluster.same + 1, cluster.rep, cluster.recent[-6:],
                                context.net.describe_key(run.key), cluster.kind()))
    suppress_fired(run.suppress, sensed, armed, context.configuration(key_new))
    if run.rec is not None:
        run.rec.event(run.t, 'gate' if writes else 'state', a, run.key, key_new, run.z, gv_old, run.gv,
                      [*((int(a.ev_kind[i]), int(a.ev_el[i])) for i in rows), *((k, e) for k, e, _ in sensed)])
    run.key = key_new
    if run.logic is not None and run.logic.clocked:
        if run.Jz is not None and gradient is None:
            run.jacobian_bad = True          # sampling at an instant without a defined time
        armed = flush(run, gradient, armed, run.rec)
    run.carry = Carry(armed, pair=pair)
    held, seg = sliding.held(run.t), None
    sliding.push(dict(before, key_after=run.key, gv=run.gv.copy(), suppress=set(run.suppress),
                      ids=one_crossing(a, rows, before['z'], run.read)), a, scale)
    if sliding.ready():
        # the segment starts at the first crossing of the alternations (the located state on the surfaces;
        # the reversals after it are the chattering of the ideal loops within the event resolution)
        seg, why = enter_sliding(run, scale)
        if seg is None:
            sliding.reason = why
    elif held:
        seg = resume_sliding(run, held)
    if seg is not None:
        slide_segment(run, seg)
    return True


def scheduled_instant(run, a, end):
    """the interval in configuration a ended at a scheduled instant (end): its changes together (apply_instant), then the
    writes of the blocks clocked by logic outputs; the arming of the guards is carried through these later jumps: a guard
    that a jump left on zero, falling, still crosses at a later one"""
    gradient, armed, same_flow, pair = apply_instant(run, a, end)
    if run.logic is not None and run.logic.clocked:
        if run.Jz is not None and gradient is None:
            run.jacobian_bad = True
        armed = flush(run, gradient, armed, run.rec)
    run.carry = Carry(armed, Carry.SAME_FLOW if same_flow else Carry.INSTANT, pair)
    run.sliding.instant(run.t, run.z, run.context.configuration(run.key))


def end_run(run):
    """the result of the run (run_core).  No projection of the final state onto its own configuration: the propagators keep
    it on the constraint manifold"""
    context, t = run.context, run.t
    n, sources = context.net.n, context.timing.sources
    if sources is not None and sources.active:
        # the generators end the run at their closed-form right limit at t: a step of a source at the
        # run end (e.g. a pulse edge at the orbit boundary) then gives w(t0 + T_orb) = W(t0) exactly, the period residual
        # of the anchored states is rounding.  Only the generator states: the step's projection, resolution and trigger
        # crossing belong to the next run (it starts with the same anchor), as the gate edges at t1 do.
        z = run.z.copy()
        sources.anchor_into(z, t, context.timing.tolerance)
        set_generators(run, z)
    context.stats['n_events'] += run.cluster.n_ev
    context.stats['t_simulated'] = context.stats.get('t_simulated', 0.0) + (t - run.t0)
    out = dict(z=run.z, x=run.z[:n].copy(), key=run.key, gv=run.gv, Jz=run.Jz, t=t, n_ev=run.cluster.n_ev,
               pending=[(max(p.t, t), *p[1:]) for p in run.schedule.pending],                # none is due before the end
               section_hit=run.section_hit, x_start=run.z_start[:n].copy(), key_start=run.key_start,
               dx=run.increments[:n].copy(), jac_bad=run.jacobian_bad, jac_nonsmooth=run.jacobian_nonsmooth,
               suppress=stated_suppression(run.suppress, context.configuration(run.key), run.z, run.read),
               delayed=run.schedule.log, suppress_start=run.suppress_start,
               start_jumps=run.start_jumps + run.start_projections, start_jump_energy=run.start_energy,
               stiffness=run.stiffness,
               # the largest rounding rate of the arithmetic used over the span of the run: the accumulated rounding
               # scale of the run
               stiffness_span=run.error_rate * abs(t - run.t0),
               pattern=tuple(run.pattern), source_jumps=run.source_jumps, register_rounding=run.register_rounding)
    if run.rec is not None:
        run.rec.end(t, run.z, run.key)
    return out


def state_name_list(names):
    return list(names)


def warn_stiff(what, s, precision):
    """Warn when the propagation error per base step of the arithmetic used (info['stiffness']) exceeds the warning
    threshold, or with precision='fast' the event tolerance: there the binary64 arithmetic can move event times and
    the decisions taken at them (the switching sequence) beyond the event tolerance."""
    if precision == 'fast' and s > EVENT_RELATIVE_TOLERANCE:
        warnings.warn('%s: stiff configurations, propagation error per base step = %.1e in binary64 '
                      "(precision='fast'), above the event tolerance %.0e: event times and the switching sequence "
                      "may be wrong; precision='required' propagates these configurations in the arithmetic they "
                      "need (docs/reference.md, info['stiffness'])" % (what, s, EVENT_RELATIVE_TOLERANCE))
    elif s > STIFFNESS_WARNING_THRESHOLD:
        warnings.warn('%s: stiff configurations, propagation error per base step = %.1e: the relative error of '
                      'the propagated state per base step in the arithmetic used (pwlsim.config: binary64 tables, '
                      "tables from the exact resistor stamps or the precise flow; docs/reference.md, "
                      "info['stiffness'])" % (what, s))


def transient_run(ops, gate_names, triggers, result_factory,
        t_end, x0=None, t0=0.0, key0=None, record=True, nsamp=200, gv0=None, pending0=None, suppress0=None):
    """simulate from t0 to t_end (gate schedule repeated with period T).  x0: vector or
    {state name: value} (others from the element initial conditions).  nsamp = uniform
    samples per period T.  record: True (or 'lazy', the same) or False.
    gv0: gate vector at t0+ ({gate: 0/1} or array; default: the
    schedule at t0+; a given gv0 is used as it is, the scheduled edges at exactly t0 are
    not applied on top of it); pending0: delayed trigger actions pending at t0,
    [(t_rel, gate, value), ...] with t_rel relative to t0 (e.g. res.info['pending'] of a
    steady state); suppress0: names of triggers that fired just before t0 (their crossing is
    not counted again); key0: the configuration before the edges at t0 (None: a fresh start).
    The Result has final_key, final_gv (gate vector at t_end+: the vector at the end of the
    run with the scheduled edges at exactly t_end applied, i.e. the gv0 of a continuation),
    final_pending ([(t_rel to t_end, gate, value)]) and final_suppress for continuing the run:
    transient(t2, t0=t_end, x0=res.x1, key0=res.final_key, gv0=res.final_gv,
    pending0=res.final_pending, suppress0=res.final_suppress) reproduces one run over
    (t0, t2).  With record=False the raw run dict is returned (states 'x', configuration
    'key', 'gv' = 'gv_next' = final_gv, 'gv_end' = the vector before the edges at t_end,
    'pending' with absolute times, 'suppress' as event ids)."""
    x = ops.initial_state(x0)
    rec = Recorder(ops.sample_times(t0, t_end, nsamp)) if record else None
    tt = time.perf_counter()
    gv = None if gv0 is None else ops.gates(gv0)
    p0 = [(t0 + t_, g_, v_) for (t_, g_, v_) in ops.pending(pending0)]
    sp = ops.suppressed(suppress0)
    out = ops.run(x, t0, t_end, key0=key0, rec=rec, gv0=gv, pending0=p0, suppress0=sp)
    # gate vector at t_end+: the run stops before the scheduled edges at exactly t_end (they
    # belong to the next interval, as the edges at t0 belong to this one).  In the raw dict of
    # record=False, 'gv' (and 'gv_next') is that vector, the gv0 of a continuation; 'gv_end'
    # the vector before the edges at t_end
    gv_next = np.array(out['gv'], dtype=np.int8).copy()
    for (gi, v) in ops.edges_at(out['t']):
        gv_next[gi] = v
    out['gv_end'] = out['gv']
    out['gv'] = gv_next
    out['gv_next'] = gv_next
    if out['start_jumps']:
        # also the jumps of the ordinary start projection (a start state that violates the
        # loop / cut-set constraints of its configuration); energies = what the jump dissipates: the
        # resistive part |C'x + c'u|^2 / 2 plus the forward-voltage loss V_F dQ of ideal conducting diodes
        warnings.warn('transient: the start state is not consistent with the ideal devices (loop / '
                      'cut-set constraints of its configuration, or no diode configuration accepts it); '
                      'impulsive (charge / flux conserving) jump(s) applied at t0: %s [(element(s), '
                      'dissipated energy J)] -- x0 of the Result is the state after the jump'
                      % [(d_, float('%.3g' % et_)) for (d_, er_, ev_, et_) in out['start_jump_energy']])
    if not record:
        return out
    ops.warn_stiff('transient', out['stiffness'])
    res = result_factory(rec, 'transient', info=dict(cpu_s=time.perf_counter() - tt,
                                                   events=out['n_ev'],
                                                   start_jumps=out['start_jumps'],
                                                   start_jump_energy=out['start_jump_energy'],
                                                   stiffness=out['stiffness'],
                                                   source_jumps=out.get('source_jumps', [])))
    res.final_key, res.final_gv = out['key'], gv_next
    res.final_pending = [(tp - out['t'], gate_names[gi], int(v))
                         for (tp, gi, v, dt) in out['pending']]
    res.final_suppress = sorted(set(triggers[f[1]].name for f in out['suppress']))
    return res


def left_limit_bits(run):
    """(prev, gv0) of a fresh start at the time of the run with its gates gv, those of the schedule and the clocks at t0+:
    prev, the left limit (the bits before the edges at t0, their combinational outputs, the comparator levels at z in the
    configuration of those bits, the outputs again), and gv0, gv with the comparator levels and logic outputs of
    that left limit (the gate vector a run settles from: its edges at t0 propagate from prev)"""
    context, disc = run.context, run.context.timing.discrete
    prev = np.array(run.gv, dtype=np.int8)
    for gate, value in context.edges_at(run.t):
        prev[gate] = 1 - value
    disc.fresh_start(prev)
    if disc.comparator_levels(context.triggers, context.configuration(context.scheduled_key(run.key, prev)), run.z, prev):
        disc.fresh_start(prev)
    out = np.array(run.gv, dtype=np.int8)
    for bit in disc.comparators:
        out[bit] = prev[bit]
    for node in disc.nodes:
        for bit in node.outs:
            out[bit] = prev[bit]
    return prev, out


def start_gates(context, x0, t0, gv0):
    """the gate vector a solve starts from at t0 with the state x0: from the schedule and clock bits at t0+ (gv0
    None: a fresh start) or from gv0 (the bits of an earlier orbit, sequential states kept), the left-limit
    comparator levels and combinational outputs of left_limit_bits; its runs settle the edges at t0 from there"""
    return left_limit_bits(Run(context, x0, t0, t0, gv0=gv0))[1]


class EventBuffer:
    """the events of the start of a run, held until its recorder has the state the run starts from"""

    def __init__(self):
        self.items = []

    def event(self, t, kind, a, key_old, key_new, z, gv_old, gv_new, fired):
        self.items.append((t, kind, a, key_old, key_new, z, np.array(gv_old), np.array(gv_new), fired))

    def replay(self, rec):
        for item in self.items:
            rec.event(*item)


def event_limit(context, t0, t1):
    """(the most state events of a run from t0 to t1, max_events_period per period of its length and at least one period; the
    periods)"""
    period, most = context.timing.period, context.options.max_events_period
    periods = max(1.0, (t1 - t0) / period) if period > 0 else 1.0
    return most * periods if most else INF, periods


def check_edge_density(context, t0, t1):
    """the edges of the clocks in (t0, t1) count against the event limits of the run (max_events_period per period,
    max_events): a clock with more is refused with EventDensityError before its edges are generated"""
    options = context.options
    lim, periods = event_limit(context, t0, t1)
    if options.max_events:
        lim = min(lim, options.max_events)
    for (bit, P, off, high) in context.timing.clocks:
        edges = 2.0 * (t1 - t0) / P
        if edges > lim:
            err_ = EventDensityError(
                'event density: the clock of bit %d (period %g s) has %.3g edges in the run (%g, %g), more than the '
                'limit %d (max_events_period = %d per period, max_events = %d): a clock this fast cannot be '
                'simulated edge by edge' % (bit, P, edges, t0, t1, int(lim), options.max_events_period,
                                            options.max_events))
            err_.record_counts(int(edges), periods, options.max_events_period, [(('clock', bit), int(edges))])
            raise err_


def density_cause(top):
    """the typical cause of an event density refusal, by the kind of its most frequent events"""
    if top and top[0][0][0] == EVENT_NAMES[EV_TRIG]:
        return ('Typical cause: a comparator loop that reverses its own input far faster than the period -- the '
                'relay cycle of a hysteresis band or a delay too narrow for the event budget (thousands of reversals '
                'per period).  As the band and the delay go to 0 the cycle converges to the Filippov sliding motion, '
                'with an error of the order of the band; a comparator without delay whose hysteresis lies below the '
                'unarmed band of its guard (UNARMED_THRESHOLD_FACTOR x its event tolerance) is integrated as that '
                'sliding motion: set the hysteresis to 0 for the sliding limit, widen the hysteresis or give the '
                'comparator its delay for a resolved cycle, or raise Simulator.max_events_period / '
                'PWLSIM_MAX_EVENTS_PERIOD knowingly')
    return ('Typical cause: an undamped high-Q LC loop (e.g. a commutation-loop inductance damped only by a diode) '
            'whose ringing crosses PWL capacitance-table breakpoints (C_oss / C_j) again and again: add the loop '
            'damping (resistance in parallel with the loop inductance), use fewer table segments, or raise '
            'Simulator.max_events_period / PWLSIM_MAX_EVENTS_PERIOD knowingly')


def check_event_limits(run):
    cluster, options = run.cluster, run.context.options
    if cluster.n_ev > cluster.limit:
        top = cluster.counts.most_common(6)
        err_ = EventDensityError(
            'event density: more than %d state events in %.3g period(s) of the run (%g, %g) '
            '(limit max_events_period = %d per period); most frequent: %s.  %s%s'
            % (int(cluster.limit), cluster.periods, run.t0, run.t1, options.max_events_period,
               ', '.join('%s %s x%d' % (k_[0], k_[1], c_) for k_, c_ in top), density_cause(top),
               '' if run.sliding.reason is None else
               '.  An alternation of comparators did not become a sliding segment: %s' % run.sliding.reason))
        err_.record_counts(cluster.n_ev, cluster.periods, options.max_events_period, top)
        run.context.instrument.refuse(err_)
        raise err_
    if cluster.same > options.max_cascade:
        raise ChatteringError('chattering at t = %.12g s: %d events at one instant '
                              '(cascade limit max_cascade), last ones %s [%s]%s'
                              % (run.t, cluster.same, cluster.recent[-6:], run.context.net.describe_key(run.key),
                                 cluster.kind()))
    if cluster.n_ev > options.max_events:
        raise ChatteringError('more than %d events in (%g, %g)' % (options.max_events, run.t0, run.t1))


def count_crossing_labels(run, a, ev):
    """the guards of configuration a that crossed at the event ev (their rows, returned) enter the counts of the run; a
    trigger fires once per crossing of its function: it is suppressed until it comes back (release_turned)"""
    rows = np.flatnonzero(ev.crossed)
    run.suppress.update(a.ev_id[i] for i in rows if a.ev_kind[i] in (EV_IRR, EV_TRIG))
    labels = [(EVENT_NAMES[a.ev_kind[i]], run.context.event_name(a.ev_kind[i], a.ev_el[i])) for i in rows]
    run.cluster.recent.append(labels)
    run.cluster.counts.update(labels)
    return rows
