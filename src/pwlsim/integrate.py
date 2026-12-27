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
from .errors import ChatteringError, EventDensityError, InputError, PWLError, SingularConfigError
from .events import (bisect_event, constraint_bands, constraint_violations, _Event, event_knees, event_tolerance,
                     first_crossing, guard_floor, GuardReading, interior_maximum, scan_stiff_guards, track_diode_currents,
                     unresolved_contacts)
from .instant import (anchor_source_corner, apply_state_actions, BOUNDARY_RTOL, Carry, collect_due_gates, consistent_start,
                      correct_comparators, Decision, effective_writes, event_time_gradient, Instant, instant_gradient,
                      instant_jumps, left_sources, network_before, project_state, release_turned,
                      resolve_instant, section_instant, set_generators, standing_above, start_instant, stated_suppression,
                      unrounded, write_steps)
from .kernels import dyadic_bits
from .lcp import constraint_residual, InstantProblem, InstantStats, solve_instant
from .mna import impulse_charges, impulse_fluxes
from .netlist import edges_at, gates_at, interior_edges
from .precise import pair_minus, pair_state
from .record import Recorder
from .run_state import RunState
from .schedule import PendingAction, Schedule
from .segments import anchor as anchor_modes, MODE_EVENTS
from .sliding_watch import enter_sliding, one_crossing, resume_sliding, slide_segment, SlidingWatch

PASSAGE_CONTENT = 1e-9           # of the amplitude that holds the stored energy: what transients shorter than the time resolution
                                 # may hold of a state for the instant to stand behind them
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
        # a scale below the rounding of the one the other stands for is none yet
        if I <= CIRCUIT_SCALE_FLOOR * V * 1e-3:
            I = V * 1e-3
        if V <= CIRCUIT_SCALE_FLOOR * I * 1e3:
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


class TransientOperations:
    __slots__ = ('initial_state', 'sample_times', 'run', 'edges_at', 'warn_stiff')

    def __init__(self, initial_state, sample_times, run, edges_at, warn_stiff):
        self.initial_state = initial_state
        self.sample_times = sample_times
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

    def gates_before(self, t, gv):
        """the gates gv with the scheduled edges at t undone"""
        before = np.array(gv, dtype=np.int8)
        for gate, value in self.edges_at(t):
            before[gate] = 1 - value
        return before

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

    def judged_rows(self, a, z):
        """the diode rows by which the pairs of configuration a are judged at z: behind its transients where the instantaneous
        solver judges it so (passage)"""
        behind = self.passage(a, z)[0]
        return a.diode_rows() if behind is None else behind[0].rows

    def bands(self, a, z):
        return constraint_bands(self.judged_rows(a, z), self.scales.viq, self.timing.tolerance, z)

    def violations(self, a, z, key):
        net = self.net
        return constraint_violations(self.judged_rows(a, z) if net.nd else None, net.nsw, net.nd, net.d_xq, self.scales.viq,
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
    def resolve(self, z, key, decision=None):
        """the configuration at an instant, from key: lcp.solve_instant (one complementarity solver)"""
        decision = decision or Decision()
        stats = self.stats.get('lcp')
        if not isinstance(stats, InstantStats):
            stats = self.stats['lcp'] = InstantStats()
        problem = InstantProblem(self.configuration, self.net, self.scales.viq, self.timing.tolerance, decision.jump,
                                 lambda a, z_: self.strict_jump_ok(a, z_, decision.bracket), self.impulses, self.active,
                                 stats, z, exact=decision.exact, precise_z=decision.precise_z, roots=decision.roots,
                                 contact_key=decision.contact_key, banded=decision.banded, field_z=decision.field_z,
                                 field_of=self.cache.field_generator,
                                 flow_of=lambda a: a.precise_flow(self.net, self.cache),
                                 precise_crossing=decision.precise_crossing,
                                 passage=None if decision.exact else
                                 lambda a, z_, wide: self.passage(a, z_, decision.bracket, wide))
        if decision.reached is not None:
            problem.start_from(decision.reached)            # in the place of z
        key = solve_instant(problem, key)
        decision.reached = problem.reached
        return key

    def passage(self, a, z, bracket=None, wide=True):
        """((precise.Passage of configuration a, the floors of its diode currents and voltages: CIRCUIT_SCALE_FLOOR of what
        their rows read from states at their scales) where the transients that are over within the time resolution hold no more
        of the state z (binary64 or pair) than the bracket (left, right) of a located event leaves open, and where wide than
        PASSAGE_CONTENT^2 of the stored energy besides, None without such transients or where they hold more; whether they
        hold more only for want of wide)"""
        passage = self.cache.passage(a, self.timing.tolerance)
        if passage is None:
            return None, False
        n, scales, state = self.net.n, self.scales, pair_state(z)
        root = self.net.metric(a.key)[2]
        allowed = 0.0 if bracket is None else 2.0 * float(np.linalg.norm(root @ (bracket[1][:n] - bracket[0][:n])))
        content = float(np.linalg.norm(root @ (passage.held @ state)[0]))
        if not content <= allowed + PASSAGE_CONTENT * math.sqrt(2.0 * scales.energy):
            return None, False
        if not wide and content > allowed:
            return None, True
        size = np.concatenate([np.maximum(scales.state_scale_vector(self.net), scales.kind_scale_vector(self.net)),
                               np.abs(state[0, n:])])
        return (passage, tuple(CIRCUIT_SCALE_FLOOR * (rows @ size) for rows in passage.rows[3:5])), False

    def impulses(self, key, z, zp):
        n = self.net.n
        return (impulse_charges(self.net, self.elements, key, z[:n], zp[:n]),
                impulse_fluxes(self.net, self.elements, key, z[:n], zp[:n]))

    def jump_allowance(self, a, z, bracket=None):
        """allowed violation of the constraints of configuration a at z without a state jump, and their
        scale.  The constraint rows are energy-normalized (|v|^2 / 2 = energy of the jump); scale:
        running maxima of the involved states over the run plus the sources, with an absolute floor
        at _FLOOR of the circuit voltage / current / charge scale (states near zero), and the change
        of the constraint function across the bracket (left, right) of the event that caused the configuration
        change (event-location tolerance, e.g. a CQ breakpoint swept within ps by a hard turn-on; None: no event)"""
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
        if bracket is not None:
            lo, hi = bracket
            allow = allow + 2.0 * np.abs(a.cons_x @ (hi[:n] - lo[:n]))
        return allow, sc

    def refused_constraints(self, a, z, bracket=None):
        """the constraints of configuration a that the strict projection of a configuration change refuses at z: beyond the
        jump allowance and not the violation of a capacitor loop by rounding only (within loop_jump_rtol of
        its scale, e.g. 1.5e-8 at a CQ segment change in a loop of junction capacitances), which is projected (a charge
        redistribution of relative energy <= loop_jump_rtol^2); cut-sets stay strict.  (mask, residual, allowed, scale)"""
        v = constraint_residual(a, z)[0]
        allowed, scale = self.jump_allowance(a, z, bracket)
        refused = np.abs(v) > allowed
        rtol = self.options.loop_jump_rtol
        if rtol > 0 and refused.any():
            loop = np.array([kind == 'loop' for kind in a.cons_kind], dtype=bool)
            refused &= ~(loop & (np.abs(v) / (scale + 1e-300) <= rtol))
        return refused, v, allowed, scale

    def strict_jump_ok(self, a, z, bracket=None):
        """whether the constraints of configuration a can be enforced at z by the strict projection of a configuration
        change (project_state with strict=True) without raising.  The instantaneous solver uses it to tell a
        configuration that needs a state jump (not admissible during a run) from one whose constraints hold to rounding."""
        return a.cons_x is None or not self.refused_constraints(a, z, bracket)[0].any()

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
    zero.  handed: the RunState of the next run where that starts at an instant before the end of this one (left_to_next).
    exit_guard: the guard on whose zero the sliding segment before ended.  section, nsec: the run stops at the nsec-th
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
    __slots__ = ('context', 'read', 'rec', 'border_log', 't0', 't1', 't', 'z', 'Jz', 'key', 'gv', 'schedule',
                 'section', 'nsec', 'hits', 'section_hit', 'fixed', 'z_start', 'increments', 'carry', 'suppress',
                 'suppress_start', 'handed', 'key_start', 'sliding', 'exit_guard', 'cluster', 'idle', 'jacobian_bad',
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
        beside, edges = BOUNDARY_RTOL * timing.period, []
        if section is None:
            edges = context.edges_inside(t0, t1)
            edges += [group for group in context.edges_inside(t1 - 2.0 * beside, t1 + 2.0 * beside) if t0 < group[0] < t1]
        self.schedule = Schedule(edges, timing.tolerance, t1, t1 if section is not None else t1 - beside,
                                 sources.cursor(t0, timing.tolerance) if sources is not None and sources.active else None)
        own = np.eye(len(p0), columns, n) if jac else [None] * len(p0)       # the time gradient of each action given
        for (tp, gate, value), gradient in zip(p0, own):
            self.schedule.insert(PendingAction(float(tp), int(gate), int(value), gradient))
        self.schedule.log = [(t0, p.t) for p in self.schedule.pending]
        self.z_start, self.increments, self.key_start = z.copy(), np.zeros_like(z), None
        self.carry = Carry()
        self.suppress, self.suppress_start, self.handed = set(), frozenset(), None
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

    def resolve(self, key, decision=None):
        """the configuration at the state of the run, from key (RunContext.resolve); a refusal names the time"""
        try:
            return self.context.resolve(self.z, key, decision)
        except SingularConfigError as err:
            raise SingularConfigError('%s (at t = %.12g)' % (err, self.t)) from None

    def flow(self, a):
        """the rate of the state in configuration a"""
        return a.M @ self.z

    def written(self, rows):
        """the states `rows` were given values (a source event, a register write): their increments follow"""
        self.increments[rows] = self.z[rows] - self.z_start[rows]

    def write_registers(self, clocked, vectors, pair):
        """the register writes of the sampled blocks clocked, each with the configuration it reads the state in, all of them
        before any write; returns the vectors mapped as the state is and the unrounded state pair (None: none) with the
        writes"""
        disc = self.context.timing.discrete
        self.z, self.Jz, vectors = disc.write(clocked, self.z, self.Jz, vectors, self.register_rounding)
        self.written(disc.reg_index)
        if pair is not None:
            rows = disc.reg_index[self.z[disc.reg_index] != pair[0, disc.reg_index]]
            pair = pair.copy()
            pair[0, rows], pair[1, rows] = self.z[rows], 0.0
        return vectors, pair

    def reach(self, a, pair):
        """the state of the run is the pair state that the solver reached at an instant, in configuration a; the sensitivity
        passes the transients of a like the state"""
        n = self.context.net.n
        self.increments[:n] += pair[0, :n] - self.z[:n]
        self.z = pair[0].copy()
        passage = self.context.cache.passage(a, self.context.timing.tolerance)
        if self.Jz is not None and passage is not None:
            self.Jz = self.Jz.copy()
            self.Jz[:n] -= (passage.held @ np.array([self.Jz, np.zeros_like(self.Jz)]))[0]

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
    (the recorder's piece belongs to it); same_piece: the recorder's piece before goes on.  Past the instant at which the next
    run starts no guard is searched."""
    if t_b <= run.t:
        # no time passes: what is handed in is the end (a segment that ends at a scheduled instant hands its surfaces'
        # guards armed to the instant)
        return IntervalResult(run.t, run.z, run.Jz, None, np.zeros_like(run.z), run.carry.armed,
                              unrounded(run.carry.pair, run.z))
    s = Interval(run, a, d, t_b)
    if len(a.ev_kind) and run.handed is None:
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
             nsec=1, border_log=None, left=False, armed=None, crossing=(), x_low=None):
    """simulate from t0 to t1.  Returns dict(z, x, key, gv, Jz, t, n_ev, pending, ...).

    pending0: delayed trigger actions still pending at t0, [(t_abs, gate index, value), ...].
    With jac the sensitivity Jz = dz/d[x0, t_pending0] has one extra column per entry of
    pending0 (d z / d t_k: the action of entry k happens at t_k), and every action still
    pending at the end carries its time sensitivity d t / d[x0, t_pending0] (row vector).
    suppress0: trigger functions that fired just before t0 and have not re-armed (edge-
    triggered: a trigger fires once per crossing); out['suppress'] is the set at the end.
    key0: the configuration before the changes scheduled at t0 (the left limit; gv0 holds the gates after them, with left
    those before them, as a run hands them over at its end).  The
    start of such a run is an instant like every other (start_run).  With gv0 alone that configuration is resolved.
    Without both the run starts afresh: nothing stands before t0, no guard is judged across its start.  A section run starts at
    a located crossing, whose actions gv0 holds already.  armed, crossing, x_low: of a state that a run reached (RunState),
    with left.  section, nsec, border_log: Run."""
    if section is None:
        check_edge_density(context, t0, t1)
    run = Run(context, x0, t0, t1, key0, jac, rec, gv0, section, pending0, nsec, border_log)
    start_run(run, x0, key0, gv0, suppress0, left, armed, crossing, x_low)
    while True:
        opened = run.t
        a, end = run_interval(run)
        if end is None:
            continue
        if end.event is not None:
            if not state_event(run, a, end):
                return end_run(run)
        else:
            if border_log is not None:
                border_log.append(('instant', run.t))
            if run.t >= t1:
                break
            scheduled_instant(run, a, end)
    if run.handed is None:
        run.handed = run_state(run, a, Carry(end.armed, Carry.CONTINUED if run.t > opened else run.carry.since,
                                              end.pair))
    return end_run(run)


def start_run(run, x0, key0, gv0, suppress0, left, armed, crossing, x_low):
    """from the arguments of run_core to the state and configuration the first interval starts from.  A run that continues from
    the configuration key0, or from gates given at a state whose network before the edges at t0 can be resolved
    (network_before; only where something reads that: a trigger, the discrete layer, the record), starts at an instant like
    every other (start_instant); one from a state that a run reached goes on as that run (resume) where the state still stands
    in the circuit (goes_on).  Else nothing stands before t0 (fresh_start)"""
    context, given = run.context, run.z
    context.scales.init_for_run(context.net, context.options, run.z)
    run.suppress.update(suppress0 or ())
    if key0 is not None and gv0 is None and context.timing.discrete is not None and run.section is None:
        run.gv = left_limit_bits(run)[1]
    opening = None if run.rec is None else EventBuffer()
    before = key0 if run.section is None else None
    if before is None and gv0 is not None and run.section is None and (
            context.triggers or context.timing.discrete is not None or run.rec is not None):
        before = network_before(run, context.gates_before(run.t, run.gv))
    resumed = before is not None and armed is not None and goes_on(run, before)
    if before is None:
        fresh_start(run, gv0 is None)
    elif resumed:
        a, rec, run.rec = context.configuration(tuple(before)), run.rec, opening
        resume(run, x0, a, armed, crossing, x_low)
        run.rec = rec
    else:
        instant = start_instant(run, before, left)
        a = instant.a
        run.suppress.update(standing_above(a, run.z if instant.z_left is None else instant.z_left, run.read))
        changes = instant.z_left is not None or bool(instant.clocked) or not np.array_equal(run.gv, instant.gv)
        resolve_instant(run, instant, opening if changes else None)
    if before is None or key0 is None:
        a, given = context.configuration(run.key), run.z
    if suppress0:
        # read at the left limit of a continued run, as the run before it reads its own set at its end
        run.suppress_start = stated_suppression(suppress0, a, given, run.read)
    a = context.configuration(run.key)
    if run.section is None and not resumed:
        # the first interval arms its guards as at any point, those the instant left with their crossing due and, by the side on
        # which the exact start decided them, the diodes
        reading = run.read(a, run.z)
        run.carry = Carry(opening_arming(reading, run.carry) | reading.point_arming(exact=True), Carry.CONTINUED, run.carry.pair)
    run.suppress.update(standing_above(a, run.z, run.read))
    if run.rec is not None:
        run.rec.begin(run.t0, run.t1, run.z, run.key, run.gv)
        opening.replay(run.rec)
    if context.instrument.density_abort is not None:
        raise context.instrument.density_abort
    context.stats['n_runs'] += 1


def goes_on(run, key):
    """whether the state of the run, which another run reached in configuration key, stands in this circuit as in that one's: the
    switches at the gates, the constraints to rounding, every pair within the bands of an instant, no segment beyond its ends and
    no comparator bit against its input.  Values of the circuit changed since then can contradict it: it is an initial value
    then"""
    context, left = run.context, left_sources(run)
    if context.scheduled_key(key, run.gv) != tuple(key):
        return False
    a, z = context.configuration(tuple(key)), run.z if left is None else left
    if not context.strict_jump_ok(a, z):
        return False
    disc, reading = context.timing.discrete, run.read(a, z)
    comparators = 0 if disc is None else 2 * len(disc.comparators)
    current, voltage = context.bands(a, z) if context.net.nd else ((), ())
    for (kind, el, _), value, beyond in zip(a.ev_id, reading.value, reading.above()):
        if not beyond:
            continue
        if kind in (EV_CQUP, EV_CQDN) or kind in MODE_EVENTS:
            return False
        if kind == EV_DON and value > voltage[el] or kind == EV_DOFF and value > current[el]:
            return False
        if kind == EV_TRIG and el < comparators:
            trigger = context.triggers[el]
            if run.gv[trigger.gate] != trigger.value and not run.schedule.waits(trigger.gate, trigger.value):
                return False
    return True


def handed_sources(run, x0, a, z):
    """the state z at the left limit of the start with the generator states of x0, as the run before it propagated them, where
    the closed forms of the laws in z give the same to the timing tolerance (configuration a: the rates)"""
    z, rate = z.copy(), np.abs(a.M @ z)
    for rows in run.generator_rows():
        given = x0[rows]
        if np.all(np.abs(given - z[rows]) <= EVENT_RELATIVE_TOLERANCE * np.abs(z[rows]) + rate[rows] * run.schedule.width):
            z[rows] = given
    return z


def resume(run, x0, a, armed, crossing, x_low):
    """the run goes on in configuration a from the state another run reached: what is due there, the changes scheduled and the
    crossings that are one instant with them, is taken as inside a run.  armed, crossing (event ids), x_low: RunState.  A
    guard that a changed value of the circuit has moved off its zero is not armed"""
    context, t, left = run.context, run.t, left_sources(run)
    run.key = run.key_start = a.key
    beside = BOUNDARY_RTOL * context.timing.period          # changes that close to the start belong to it, at their own time
    run.schedule.edges = context.edges_inside(t - 2.0 * beside, t + 2.0 * beside) + run.schedule.edges
    if left is not None:
        run.schedule.source.reopen(t, beside, left, run.z)
    set_generators(run, handed_sources(run, x0, a, run.z if left is None else left))
    reading, armed, crossing = run.read(a, run.z), set(armed), set(crossing)
    band = UNARMED_THRESHOLD_FACTOR * reading.tolerance + np.abs(reading.rate) * run.schedule.width
    crossed = np.array([event in crossing for event in a.ev_id], dtype=bool) & (np.abs(reading.value) <= band)
    held = np.array([event in armed for event in a.ev_id], dtype=bool) & (reading.value <= band) | crossed
    zero = np.zeros_like(run.z)
    pair = None if x_low is None else pair_state(run.z)
    if pair is not None:
        same = run.z[:len(x_low)] == x0              # not of a source with another law
        pair[1, :len(x_low)] = np.where(same, x_low, 0.0)
    event = _Event(run.z.copy(), crossed, run.z.copy(), held, zero) if crossed.any() else None
    end = IntervalResult(t, run.z, run.Jz, event, zero, held, pair)
    if event is not None and not judged_later(run, t):
        state_event(run, a, end)
    elif event is not None or run.schedule.next_stop(t) <= t:
        scheduled_instant(run, a, end)
    else:
        run.carry = Carry(held, Carry.CONTINUED, pair)


def fresh_start(run, fresh):
    """a start before which nothing stands: no guard is judged across it and no event is recorded.  The bits of its left limit
    are computed (fresh: all of them, left_limit_bits; else those given stand, but for a comparator that its input
    contradicts, and at a section, a located crossing, as they are), the logic network acts on the edges at t0, the
    initial value takes its configuration (consistent_start).  Then the blocks the edges clock write: x0 holds the registers
    at t0-, and they read the network before the edges, as inside a run, where x0 has one (network_before).  At a fresh start
    the comparators take the levels of their inputs after that"""
    context, disc, clocked = run.context, run.context.timing.discrete, []
    if disc is not None:
        if fresh:
            before, run.gv = left_limit_bits(run)
        else:
            if disc.comparators and run.section is None:
                run.key, clocked = correct_comparators(run, run.key, run.z, run.gv)
            before = context.gates_before(run.t, run.gv)
        disc.settle(run.t, before, run.gv, run.schedule, run.fixed)
        clocked = [block for block, _ in clocked] + disc.clocked(before, run.gv)
        left = network_before(run, before) if clocked else None
        run.key = context.scheduled_key(run.key, run.gv)
    consistent_start(run, run.section is None)          # a section start is a located crossing: not exact
    if disc is None:
        return
    if clocked:
        a = context.configuration(run.key)
        clocked = [(block, a if left is None else context.configuration(left)) for block in clocked]
        resolve_instant(run, Instant(a, run.gv.copy(), None, run.fixed, clocked=clocked), None)
    if fresh:
        before, a = run.gv.copy(), context.configuration(run.key)
        if disc.comparator_levels(context.triggers, a, run.z, run.gv):
            resolve_instant(run, Instant(a, before, None, run.fixed, run.z), None)


def run_interval(run):
    """one interval: from the present state in its configuration a to the next stop of the schedule or the first state event.
    Returns (a, its IntervalResult, without an event that is judged at the instant after it), and None for the result where the
    search found a contact that is no crossing, or a crossing that is left to the next run: the run goes on from it"""
    context = run.context
    t_stop = run.schedule.next_stop(run.t) if run.handed is None else run.t1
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
    if end is None or run.handed is not None:
        return a, end
    crossed = () if end.event is None else np.flatnonzero(end.event.crossed)
    if (len(crossed) or run.t < run.t1) and left_to_next(run):
        run.carry = Carry(end.armed, Carry.CONTINUED, end.pair)
        run.handed = run_state(run, a, run.carry, [a.ev_id[i] for i in crossed])
        return a, None
    if len(crossed) and judged_later(run, t_stop):
        end = end._replace(event=None)
    return a, end


def run_state(run, a, carry=None, crossing=()):
    """the state of the run in configuration a as it hands it over (RunState).  carry: the arming of its guards and the unrounded
    state (None: at a section, not known); crossing: the event ids of those that cross here"""
    context, net, armed, pair = run.context, run.context.net, None, None
    if carry is not None:
        pair = unrounded(carry.pair, run.z)
        held = carry.armed
        if held is None or carry.since != Carry.CONTINUED:
            # an instant without time after it: what the next interval would open with
            held = opening_arming(GuardReading(a, run.z, context.scales.viq, context.knees(a)), carry)
        armed = {a.ev_id[i] for i in np.flatnonzero(held)}.difference(crossing)
    names = net.run_names(context.triggers)
    pending = [(max(p.t - run.t, 0.0), net.gate_names[p.gate], p.value) for p in run.schedule.pending]
    x = run.z[:net.n]
    return RunState(names, run.t, x[:len(names[0])], x[len(names[0]):], run.key, run.gv, pending, run.suppress, armed, crossing,
                    None if pair is None else pair[1, :net.n])


def left_to_next(run):
    """whether the instant at the time of the run, a crossing or scheduled changes, is one with changes that are the start of the
    next run: within the timing tolerance, as inside a run.  The next run starts here then, and the flow of this one goes on
    to its end undisturbed"""
    schedule, last = run.schedule, run.t + run.schedule.width
    if run.section is not None or schedule.own_end > last:
        return False
    return (bool(run.context.edges_at(run.t1)) or any(schedule.own_end <= p.t <= last for p in schedule.pending)
            or schedule.source is not None and schedule.source.jump_due(run.t, schedule.own_end))


def judged_later(run, t_stop):
    """whether a state event at the time of the run, found before the stop t_stop, belongs to what follows at its time: a guard
    that reaches zero at a scheduled instant whose changes jump z (a source step, a register
    write) is judged across that instant, from its left limit to its right limit, not as a
    state event before it: a sawtooth carrier that reaches a held duty of 1 at its reset ends no pulse"""
    return t_stop < run.t1 and t_stop - run.t <= run.schedule.width and instant_jumps(run, t_stop)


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
    gv_old = run.gv.copy()
    newkey = apply_state_actions(run, a, rows)
    if run.section_hit is not None:
        section_instant(run, a)
        return False
    writes = []
    if run.schedule.gates_due(run.t):
        gv_state = run.gv.copy()
        writes = effective_writes(collect_due_gates(run), gv_state)
    # functions that cross at this event are actions of the event, not jumps of a sensed value
    resolve_instant(run, Instant(a, gv_old, ev.armed & ~ev.crossed, event_time_gradient(run, a, ev, rows), key=tuple(newkey),
                                 crossing=(ev, rows), steps=write_steps(writes), pair=pair), run.rec)
    # chattering guard: cycling between configurations at one instant (a zero-
    # hysteresis comparator, inconsistent devices).  Monotone cascades through
    # distinct configurations (fast C_oss relaxations through dense CQ breakpoints)
    # do not count.
    if cluster.enter(run.key, run.gv) and cluster.rep > options.max_same:
        raise ChatteringError(
            'chattering at t = %.12g s: %d events at one instant, %d of them '
            're-entering a configuration already visited at that instant, last '
            'ones %s [%s]%s' % (run.t, cluster.same + 1, cluster.rep, cluster.recent[-6:],
                                context.net.describe_key(a.key), cluster.kind()))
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
    """the interval in configuration a ended at a scheduled instant (end): its source events (generator states re-anchored from
    the closed form), clock and schedule edges and delayed actions act together (resolve_instant).  A pure re-anchor of a
    periodic law changes nothing else: the flow goes on.  Source events and edges have a fixed time, a delayed action
    carries its time gradient"""
    schedule, pair, z_left = run.schedule, end.pair, None
    if schedule.source_due(run.t):
        z, before = run.z.copy(), run.z
        if schedule.source.apply(run.t, z):
            z_left = before
        pair, = set_generators(run, z, pair)
    gv_old = run.gv.copy()
    writes = collect_due_gates(run)
    if z_left is None and np.array_equal(run.gv, gv_old):
        run.carry = Carry(end.armed, Carry.SAME_FLOW, pair)
    else:
        steps = [] if np.array_equal(run.gv, gv_old) else write_steps(effective_writes(writes, gv_old))
        resolve_instant(run, Instant(a, gv_old, end.armed, instant_gradient(run, steps), z_left, steps=steps, pair=pair), run.rec)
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
    # what the next run takes with the changes at its start (left_to_next): the edges change the gates, the actions stay pending
    for due, changes in run.schedule.edges[run.schedule.next_edge:]:
        for gate, value in changes if due < run.schedule.own_end else ():
            run.gv[gate] = value
    pending = [(max(p.t, t), *p[1:]) for p in run.schedule.pending]
    out = dict(z=run.z, x=run.z[:n].copy(), key=run.key, gv=run.gv, Jz=run.Jz, t=t, n_ev=run.cluster.n_ev, pending=pending,
               end_state=run_state(run, context.configuration(run.key)) if run.handed is None else run.handed,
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


def transient_run(ops, gate_names, triggers, result_factory, t_end, x0, t0, record, nsamp, start):
    """Simulator.transient on the Python backend.  start: the arguments of run_core for the start beside x0 and t0"""
    x = ops.initial_state(x0)
    rec = Recorder(ops.sample_times(t0, t_end, nsamp)) if record else None
    tt = time.perf_counter()
    out = ops.run(x, t0, t_end, rec=rec, **start)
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
    res.end_state = out['end_state']
    return res


def left_limit_bits(run):
    """(prev, gv0) of a fresh start at the time of the run with its gates gv, those of the schedule and the clocks at t0+:
    prev, the left limit (the bits before the edges at t0, their combinational outputs, the comparator levels at z in the
    configuration of those bits, the outputs again), and gv0, gv with the comparator levels and logic outputs of
    that left limit (the gate vector a run settles from: its edges at t0 propagate from prev)"""
    context, disc = run.context, run.context.timing.discrete
    prev = context.gates_before(run.t, run.gv)
    disc.combine(prev, delayed=True)
    if disc.comparator_levels(context.triggers, context.configuration(context.scheduled_key(run.key, prev)), run.z, prev):
        disc.combine(prev, delayed=True)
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
