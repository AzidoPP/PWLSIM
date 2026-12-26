"""One run of the engine from a state at t0 to t1 (C++ integrate.cpp, the same functions): RunContext, what is constant during
a run; Run, what changes; run_core, the loop over its intervals, state events and scheduled instants."""
import collections
import math
import numpy as np
import time
import warnings
from .constants import (
    EV_CQDN, EV_CQUP, EV_DOFF, EV_DON, EV_IRR, EV_QOFF, EV_TRIG, EVENT_NAMES,
)
from .segments import MODE_EVENTS, anchor as anchor_modes, mode_target
from .constants import (INF, MACHINE_EPSILON, CIRCUIT_SCALE_FLOOR, UNARMED_THRESHOLD_FACTOR, EVENT_RELATIVE_TOLERANCE,
                        STIFFNESS_WARNING_THRESHOLD, MODE_CONTENT_MARGIN, MODE_TIER_COST)
from .errors import (
    ChatteringError, ConsistencyError, EventDensityError, InputError, PWLError,
    SingularConfigError,
)
from .events import (GuardReading, _Event, bisect_event, constraint_bands, constraint_violations, crossing_time_gradient,
                     event_knees, event_tolerance, first_crossing, guard_floor, interior_maximum, scan_stiff_guards,
                     timing_guards, track_diode_currents, unresolved_contacts)
from .precise import pair_minus, pair_state
from .kernels import dyadic_bits
from .lcp import (InstantProblem, InstantStats, constraint_correction, constraint_residual, constraints_violated,
                  solve_instant)
from .mna import impulse_charges, impulse_fluxes, threshold_jump_loss
from .netlist import edges_at, gates_at, interior_edges
from . import validate as _V
from .schedule import PendingAction, Schedule
from .record import Recorder

BOUNDARY_RTOL = 1e-12            # of the period: a scheduled change this near the end of a run belongs to the next run
SIMULTANEOUS_STEP_LIMIT = 10     # steps of one simultaneous transition composed over all orders (2^steps subsets)
OBSERVED_STEPS = 64              # base steps of an interval without guards that StateScales observes one by one


class Carry:
    """What an interval is handed where it starts (C++ Carry).

    armed: the arming of the guards of its configuration, left by the interval or the instant before it; None: no history,
    the arming of a point.  since: what lies between that arming and the start: INSTANT, changes of an instant (a trigger
    stays armed while it is below zero or rising); SAME_FLOW, an instant that only re-anchored the source generators (the
    diode guards stay armed on the same terms); CONTINUED, nothing: the flow goes on (every guard stays armed).
    pair: the end of the interval before it as an unrounded pair state (None: binary64 stepping)."""
    INSTANT, SAME_FLOW, CONTINUED = range(3)
    __slots__ = ('armed', 'since', 'pair')

    def __init__(self, armed=None, since=INSTANT, pair=None):
        self.armed, self.since, self.pair = armed, since, pair


def unrounded(pair, z):
    """the pair state whose binary64 value is z: pair, or None where the state was moved since (or there is none)"""
    return pair if pair is not None and np.array_equal(pair[0], z) else None


# the end of an interval: its time and state, the sensitivity, the state event found there or None, the increment of the state
# from the exact increments of the sub-steps (precise also for slow states), the arming of the guards (None: there are none)
# and the unrounded pair state (None: binary64 stepping)
IntervalResult = collections.namedtuple('IntervalResult', 't z Jz event dz armed pair')


class Allowance:
    """What a transition out of configuration a adds to the jump allowance of the configurations it may enter
    (jump_allowance): the relative rounding of the constraint rows of a, and the change of the state across the bracket
    (left, right) of a located event."""
    __slots__ = ('rounding', 'bracket')

    def __init__(self, a=None, bracket=None):
        self.rounding, self.bracket = 0.0 if a is None else a.cons_rounding, bracket


NO_TRANSITION = Allowance()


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

    def interior_maximum(self, a, d, Rz, Rd, G, D, TOL, lev, armed0, supp, Lb):
        return interior_maximum(a.derivative_rows(), d.dyadic_steps(), Rz, Rd, G, D, TOL, lev, armed0, supp, Lb)

    def bisect(self, a, d, z_lo, path_lo, lev, z_hi, path_hi, armed, Lb, supp, tolc, knees,
               z0=None, dz_lo=None, dz_hi=None, cap=None):
        return bisect_event(self.net.n, knees, self.options.bisect_rtol, self.state_scale_vector, a.bracket_rows(),
                            d.dyadic_steps(), z_lo, path_lo, lev, z_hi, path_hi, armed, Lb, supp, tolc, z0, dz_lo, dz_hi, cap)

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


def project_state(run, a, strict, allowance=NO_TRANSITION):
    """enforce the algebraic constraints of configuration a (cut-sets / loops reduced by
    _reduce) on the state and the sensitivity of the run.  strict: a violation beyond rounding (and the allowance of the
    transition) means that the configuration change would need a state jump -> SingularConfigError."""
    if a.cons_x is None:
        return
    context, n = run.context, run.context.net.n
    if strict:
        refused, v, allow, sc = context.refused_constraints(a, run.z, allowance)
        if refused.any():
            i = int(np.argmax(np.abs(v) / allow))
            raise SingularConfigError(
                'configuration [%s] at t = %s requires a state jump: %s constraint on %s is '
                'violated (jump energy %.3g J, relative %.2e) -- an inductor current would be '
                'interrupted or capacitors with different voltages connected without '
                'resistance; add resistance (finite roff / nonzero ron / ESR)'
                % (context.net.describe_key(a.key), run.t,
                   {'loop': 'capacitor-loop', 'cut': 'inductor cut-set'}.get(
                       a.cons_kind[i], 'loop / cut-set'),
                   a.cons_names[i], 0.5 * v[i] ** 2, abs(v[i]) / (sc[i] + 1e-300)))
    else:
        v = constraint_residual(a, run.z)[0]
    if np.any(v != 0.0):
        move = constraint_correction(a, run.z, v)
        run.z = run.z.copy()
        run.z[:n] += move
        if run.increments is not None:
            run.increments[:n] += move
    if run.Jz is not None:
        run.Jz = run.Jz.copy()
        run.Jz[:n] = run.Jz[:n] - a.cons_P @ (a.cons_x @ run.Jz[:n])


def apply_saltation(Jz, before, after, gradient):
    """the sensitivity Jz across a change of the state's rate from before to after at a time with this gradient (a row over
    the columns of Jz)"""
    return Jz + np.outer(before - after, gradient)


def consistent_start(run, exact):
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
    ahead of the start, however close, is a later instant located by its event function, not part of the start."""
    context, net = run.context, run.context.net
    n, nsw = net.n, net.nsw
    key_in = run.key
    run.key = run.resolve(run.key, jump=True, exact=exact)
    a = context.configuration(run.key)
    if a.cons_x is None:
        return
    x_b = run.z[:n].copy()
    v0 = constraint_residual(a, run.z)[0]
    allowed = context.jump_allowance(a, run.z, NO_TRANSITION)[0]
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
        key = run.resolve(run.key, jump=True, exact=exact)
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


def opening_arming(reading, carried):
    """the arming of the guards where an interval opens at the state of the reading: that of a point, and the triggers that
    the arming handed in (carried) holds armed below zero or rising"""
    armed = reading.point_arming()
    if carried is not None:
        armed |= carried & (reading.a.ev_kind == EV_TRIG) & reading.approaching()
    return armed


def located_event(run, a):
    """the end of an interval of no length at the zero of the guard that a sliding segment ended on, which is an event there;
    None where configuration a has no such guard"""
    row, run.exit_guard = a.ev_row.get(run.exit_guard), None
    if row is None:
        return None
    z = run.z
    crossed = np.zeros(a.Cev.shape[0], dtype=bool)
    crossed[row] = True
    armed = opening_arming(run.read(a, z), run.carry.armed) | crossed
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


def propagate_interval(run, a, d, t_b, base, same_piece):
    """propagate configuration 'a' on the grid of d from the state of the run (which stays as it is) to t_b or to the first
    state event.  Returns an IntervalResult.  base: the configuration's base propagator, d or the one d is a coarser grid of
    (the recorder's piece belongs to it); same_piece: the recorder's piece before goes on."""
    ops, options, scales, stats = run.context, run.context.options, run.context.scales, run.context.stats
    n, t_a, z_a, Jz, rec, carry, suppress = run.context.net.n, run.t, run.z, run.Jz, run.rec, run.carry, run.suppress
    T_int = t_b - t_a
    carried = carry.armed
    if T_int <= 0.0:
        # no time passes: what is handed in is the end (a segment that ends at a scheduled instant hands its surfaces'
        # guards armed to the instant)
        return IntervalResult(t_a, z_a, Jz, None, np.zeros_like(z_a), carried, unrounded(carry.pair, z_a))
    h, E, L, reverse_levels = d.interval_steps()
    K = int(T_int / h)
    rem = T_int - K * h
    if rem < 0.0:
        K -= 1
        rem += h
    elif rem >= h:
        K += 1
        rem -= h
    Cev, Cabs, derivatives, kinds, elements, rows_by_id, scale_kinds, current_rows = a.interval_guards()
    nev = Cev.shape[0]
    # Within a stiff transient, a complete guard excursion can fit inside the
    # nominal time tolerance. Resolve the excursion on the local dyadic grid.
    Lb = ops.bisection_levels(d)
    grid = [z_a[None, :]] if rec is not None else None
    ev = None
    ksteps = 0
    path = None
    supp = None
    zero = np.zeros_like(z_a)
    dz_end = zero
    if nev and suppress:
        supp = np.zeros(nev, dtype=bool)
        for fid in suppress:
            r = rows_by_id.get(fid)
            if r is not None:
                supp[r] = True
        if not supp.any():
            supp = None
    hump = options.hump
    trajectory = armed = pair_end = None
    if d.precise is not None:
        start = unrounded(carry.pair, z_a)
        trajectory = d.precise.trajectory(z_a if start is None else start)
    if nev:
        CevT = Cev.T
        CabsT = Cabs.T
        CevMT = derivatives.T
        if trajectory is None:
            reading = GuardReading(a, z_a, scales.viq, ops.knees(a))
        else:
            reading = GuardReading(a, z_a, scales.viq, ops.knees(a), trajectory.observe(trajectory.opening)[0],
                                   trajectory.flow.guard_abs @ np.abs(trajectory.opening[0]))
        tolc, evcap = reading.floor, reading.knees
        # current scale of the near-ideal diodes: on-state currents at the standard grid
        # points (a conduction of at least one step h; turn-on cascades within a step keep the
        # classic tolerances)
        dtr = scales.diode_maximum is not None and len(current_rows) > 0
        armed = reading.point_arming()
        if carried is not None and len(carried) == nev:
            # A re-anchor of a smooth source does not re-decide the diode
            # modes. As for triggers, an armed guard in the zero band must
            # still be approaching its crossing to remain armed.
            keep = kinds == EV_TRIG
            if carry.since == Carry.SAME_FLOW:
                keep |= (kinds == EV_DON) | (kinds == EV_DOFF)
            if carry.since == Carry.CONTINUED:
                armed |= carried
            else:
                armed |= carried & keep & reading.approaching()
        if evcap is not None and np.any(reading.tolerance < EVENT_RELATIVE_TOLERANCE * reading.scale + tolc):
            stats['near_ideal'] = stats.get('near_ideal', 0) + 1
        above = reading.above()
        if above.any() and options.start_fire:
            # a diode function already beyond its threshold (state moved after the resolution, e.g. by
            # the projection of a configuration change) is not suppressed: (a) if the resolution judges that
            # diode inconsistent it fires at once; (b) else it fires when it leaves twice the resolution band
            dk_ = above & ((kinds == EV_DOFF) | (kinds == EV_DON))
            if dk_.any():
                stats['start_fire'] = stats.get('start_fire', 0) + 1
                vi_ = ops.violations(a, z_a, a.key)
                keep_ = dk_ & ~np.isin(elements, vi_) if len(vi_) else dk_
                if keep_.any():
                    bi_, bv_ = ops.bands(a, z_a)
                    el_ = elements[keep_]
                    bnd_ = np.where(kinds[keep_] == EV_DOFF, bi_[el_], bv_[el_])
                    tolc = np.array(tolc, dtype=float)
                    tolc[keep_] = np.maximum(tolc[keep_], 2.0 * bnd_ / UNARMED_THRESHOLD_FACTOR)
                above = above & ~dk_
        if above.any():
            # e.g. a trigger whose condition already holds: it fires only after re-arming
            supp = above if supp is None else (supp | above)
        if trajectory is not None:
            ev, path, armed, Jz, ksteps, z_end, dz_end, pair_end = scan_stiff_guards(
                trajectory, a, d, z_a, K, rem, armed, supp, tolc, evcap, options, scales, ops, grid, Jz, n, dtr)
        else:
            # ---- dyadic scan of the first step (stiff transients right after a change)
            if options.scan:
                ev, path, armed = scan_initial_dyadics(ops, a, d, z_a, zero, reverse_levels, armed, ev, path,
                    hump, (T_int, h, L, Lb), (CevT, CabsT, CevMT), (tolc, evcap, supp))
            if ev is None and K:
                ev, path, armed, Jz, ksteps, zk, dk = scan_standard_steps(ops, a, d, options, scales, grid, Jz,
                    ksteps, ev, path, armed, (z_a, zero), (K, h, Lb), (Cev, Cabs, derivatives, CevT, CabsT, CevMT),
                    (tolc, evcap, supp), (dtr, hump, nev))
            elif ev is None:
                zk, dk = z_a, zero
            # ---- remainder (binary sub-steps)
            if ev is None:
                ksteps = K
                bits = dyadic_bits(rem / h, L) if rem > 0.0 else []

                def rem_scan(with_hump, armed):
                    return scan_dyadic_remainder(zk, dk, Cev, derivatives, Cabs, tolc, evcap, bits, E, z_a, supp, Lb,
                        ops, a, d, with_hump, armed)

                armed0 = armed
                evp, rest = rem_scan(False, armed0)
                if evp is None and hump and bits:
                    # an interior maximum somewhere in the remainder: rescan per sub-step
                    pth_, zp_, dp_, armed_ = rest
                    d0 = derivatives @ zk
                    d1 = derivatives @ zp_
                    g1 = Cev @ zp_
                    t1 = event_tolerance(Cabs @ np.abs(zp_), tolc, evcap)
                    if ((d0 > 0.0) & (d1 < 0.0) & (g1 < UNARMED_THRESHOLD_FACTOR * t1)).any():
                        evp, rest = rem_scan(True, armed0)
                if evp is not None:
                    ev, path = evp
                else:
                    path, z_end, dz_end, armed = rest
        if ev is not None:
            armed = ev.armed
    elif trajectory is not None:
        state = trajectory.opening
        observed = set(observed_steps(0, K).tolist())
        for k in range(K):
            state = trajectory.step(state, 0)
            if grid is not None:
                grid.append(state[0][None, :])
            if k in observed:
                scales.track(state[0])
            if Jz is not None:
                Jz = Jz + E[0] @ Jz
        ksteps = K
        path = dyadic_bits(rem / h, L) if rem else []
        state = trajectory.advance(state, path)
        pair_end = state
        z_end = state[0].copy()
        dz_end = pair_minus(state, trajectory.start)[0]
    else:
        stepped = advance_event_free(d, options, scales, grid, Jz, z_a, zero, (h, E, L), (K, rem))
        z_end, dz_end, Jz, ksteps, path = stepped
    # ---- finish
    if ev is not None and trajectory is None and d.physical is not None:
        # binary64 stepping on tables from the exact stamps: the verdicts at the crossing read the vector field of a
        # stiff configuration on the pair trajectory to it (the binary64 state's rounding along the fast modes,
        # carried through the stiff generator, would exceed the field of the surviving modes)
        ev.field_z = d.physical.replay(z_a, a, ksteps, path)
    # ---- finish
    if Jz is not None:
        for l in path:
            Jz = Jz + E[l] @ Jz
    if ev is not None:
        z_end, dz_end, t_end = commit_state_crossing(ev, z_a, t_a, t_b, ksteps, h, path)
    else:
        t_end = t_b
    if grid is not None:
        if ev is not None and ksteps == 0:
            grid = [z_a[None, :]]
        Zg = np.vstack(grid)[:ksteps + 1]
        if trajectory is None:
            rec.piece(a, d, t_a, t_end, z_a, z_end, Zg, ksteps, path, base=base, continued=same_piece)
        else:
            rec.piece(a, d, t_a, t_end, z_a, z_end, Zg, ksteps, path,
                      precise_start=trajectory.start, precise_end=pair_end)
    return IntervalResult(t_end, z_end, Jz, ev, dz_end, armed, pair_end)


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
    consistent_start(run, run.section is None)          # a section start is a located crossing: not exact
    run.key_start = run.key
    run.z_start, run.increments = run.z.copy(), np.zeros_like(run.z)
    run.suppress = set(suppress0) if suppress0 else set()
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
            # given gates at a source knot: the comparators take the knot's jump and the logic network
            # settles before the edges at t0 act
            run.key = settle_sensed_gates(run, context.configuration(run.key), run.key, run.gv, None, run.schedule, run.logic,
                                          run.fixed, z_left=z_left)[0]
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
    pair = anchor_source_corner(run, a, end.pair) if run.schedule.source_due(run.t) else end.pair
    newkey, gv_old = apply_state_actions(run, a, rows)
    if run.section_hit is not None:
        section_instant(run, a)
        return False
    writes = []
    if run.schedule.gates_due(run.t):
        gv_state = run.gv.copy()
        writes = effective_writes(collect_due_gates(run), gv_state)
    gradient = None                 # that of the time of the event, for what the logic network does there
    if run.logic is not None:
        if run.Jz is not None:
            gradient = crossing_time_gradient(a.Cev[timing_guards(a, ev, rows, run.z)[0]], run.flow(a), run.Jz)
        run.logic.settle(run.t, gv_old, run.gv, gradient)
    key_new, sensed, armed = project_event_transition(run, a, ev, rows, pair, newkey, gv_old, writes)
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


def anchor_source_corner(run, a, pair):
    """a state event at a source corner (a knot due within the time tolerance whose re-anchoring leaves every guard
    value of the configuration unchanged to rounding: the law's derivative changes, its value does not):
    the generators take their right-limit law first, so that the instantaneous solver's derivative
    ladder decides with the law that follows the corner.  A value step keeps its order (the source event
    follows with its projection and trigger jump crossing).  pair: the unrounded state, returned for the state after it"""
    z = run.z.copy()
    run.context.timing.sources.anchor_into(z, run.t, run.schedule.width)
    if np.array_equal(z, run.z) or not np.all(np.abs(a.Cev @ (z - run.z)) <= 1e-12 * (a.Cabs @ np.abs(run.z))):
        return pair
    run.z = z
    pair = None if pair is None else pair.copy()
    for rows in run.generator_rows():
        run.written(rows)
        if pair is not None:
            pair[0, rows], pair[1, rows] = z[rows], 0.0
    return pair


def section_instant(run, a):
    """the run ends at its section, in configuration a: the sensitivity is projected onto it.  An action of the section
    trigger without delay belongs to the section instant: its gate write and, with a discrete layer, the settlement of the
    logic network and the register writes it clocks (an integrator reset by the section comparator); the projected state
    carries the section's time dependence, so the writes and the actions they schedule have no further time gradient"""
    row, index = run.section_hit
    project_section_crossing(run, a, row)
    trigger = run.context.triggers[index]
    if trigger.delay > 0.0:
        return
    before = run.gv.copy()
    run.gv[trigger.gate] = trigger.value
    if run.logic is not None:
        run.logic.settle(run.t, before, run.gv, run.fixed)
        flush(run, None, None, run.rec)


def flush(run, gradient, armed, rec=None):
    """the register writes of the blocks the settlements of the instant clocked, round by round: a write is a jump of its own
    (input_jump), after which the logic network may clock others.  gradient: that of the time of the instant (None: not
    known, or a fixed time); armed: the arming of the guards of the configuration at the instant (None: no history), carried
    through the writes and returned; rec: what records the events"""
    while run.logic.clocked:
        blocks, run.logic.clocked = run.logic.clocked, []
        a = run.context.configuration(run.key)
        timed = run.Jz is not None and gradient is not None and bool(np.any(gradient))
        z_left = run.z
        mapped = run.write_registers(blocks, a, (run.flow(a),) if timed else ())
        armed = input_jump(run, a, z_left, armed, (mapped[0], gradient) if timed else None, gradient, rec, record_jump=True)
        run.context.update_scales(run.z)
    return armed


def scheduled_instant(run, a, end):
    """the interval in configuration a ended at a scheduled instant (end): its changes together (apply_instant), then the
    writes of the blocks clocked by logic outputs; the arming of the guards is carried through these later jumps: a guard
    that a jump left on zero, falling, still crosses at a later one"""
    gradient, armed, same_flow = apply_instant(run, a, end)
    if run.logic is not None and run.logic.clocked:
        if run.Jz is not None and gradient is None:
            run.jacobian_bad = True
        armed = flush(run, gradient, armed, run.rec)
    run.carry = Carry(armed, Carry.SAME_FLOW if same_flow else Carry.INSTANT, end.pair)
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
        run.z = run.z.copy()
        sources.anchor_into(run.z, t, context.timing.tolerance)
        for rows in run.generator_rows():
            run.written(rows)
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


def advance_event_free(d, options, scales, grid, Jz, z_a, zero, step_grid, duration):
    h, E, L = step_grid
    K, rem = duration
    # ---- no event functions: plain propagation
    zk = z_a
    dk = zero
    kdone = 0
    while kdone < K:
        kc = min(options.chunk, K - kdone)
        Pk = d.powers(kc)
        inc = Pk @ zk
        Z = zk + inc
        if grid is not None:
            grid.append(Z)
        scales.track(Z[observed_steps(kdone, kc)])
        dk = dk + inc[-1]
        zk = z_a + dk
        if Jz is not None:
            Jz = Jz + Pk[kc - 1] @ Jz
        kdone += kc
    ksteps = K
    path = dyadic_bits(rem / h, L) if rem > 0.0 else []
    zp = zk
    dp = dk
    for l in path:
        dp = dp + E[l] @ zp
        zp = z_a + dp
    z_end = zp
    dz_end = dp
    return z_end, dz_end, Jz, ksteps, path


def scan_initial_dyadics(ops, a, d, z_a, zero, reverse_levels, armed, ev, path, hump, window,
        projections, bands):
    T_int, h, L, Lb = window
    CevT, CabsT, CevMT = projections
    tolc, evcap, supp = bands
    # levels L, L-1, ..., lmin with h 2^-l < T_int (time order), as a view
    lmin = 1 if T_int > 0.5 * h else max(1, int(math.floor(math.log2(h / T_int))) + 1)
    while lmin <= L and h * 2.0 ** (-lmin) >= T_int:
        lmin += 1
    cnt = L - lmin + 1
    lv = list(range(L, lmin - 1, -1)) if cnt > 0 else []
    if lv:
        dZs = reverse_levels[:cnt] @ z_a
        Zs = z_a + dZs
        G = Zs @ CevT
        TOL = event_tolerance(np.abs(Zs) @ CabsT, tolc, evcap)
        k, ab = first_crossing(G, TOL, armed, supp)
        hk = None
        if hump:
            # scan intervals (Zs[i-1], Zs[i]) of level lv[i-1] = L - i + 1; only those
            # coarser than the time-resolution level Lb can hide a maximum that matters
            kk = (k if k >= 0 else cnt - 1)
            j0 = max(L - Lb + 1, 0)
            if kk - j0 >= 1:
                Rz = Zs[j0:kk + 1]
                Dr = Rz @ CevMT
                if ((Dr[:-1] > 0.0) & (Dr[1:] < 0.0)).any():
                    _, arm0 = first_crossing(G[:j0 + 1], TOL[:j0 + 1], armed, supp) \
                        if j0 > 0 else (-1, armed)
                    hk = ops.interior_maximum(a, d, Rz, dZs[j0:kk + 1], G[j0:kk + 1], Dr,
                                    TOL[j0:kk + 1], lv[j0:kk], arm0, supp, Lb)
                    if hk is not None:
                        hk = (hk[0] + j0,) + tuple(hk[1:])
        if hk is not None:
            # maximum crossing between Zs[i-1] and Zs[i] (interval level lv[i-1])
            i, hp, zs_, dzs_, cap = hk
            _, ab2 = first_crossing(G[:i], TOL[:i], armed, supp)
            ev, path = ops.bisect(a, d, Zs[i - 1], [lv[i - 1]], lv[i - 1], zs_,
                                    [lv[i - 1]] + hp, ab2, Lb, supp, tolc, evcap,
                                    z0=z_a, dz_lo=dZs[i - 1], dz_hi=dzs_, cap=cap)
        elif k >= 0:
            if k == 0:
                ev, path = ops.bisect(a, d, z_a, [], lv[0], Zs[0], [lv[0]], ab, Lb,
                                        supp, tolc, evcap, z0=z_a, dz_lo=zero,
                                        dz_hi=dZs[0])
            else:
                ev, path = ops.bisect(a, d, Zs[k - 1], [lv[k - 1]], lv[k - 1], Zs[k],
                                        [lv[k]], ab, Lb, supp, tolc, evcap, z0=z_a,
                                        dz_lo=dZs[k - 1], dz_hi=dZs[k])
        else:
            armed = ab
    return ev, path, armed


def scan_standard_steps(ops, a, d, options, scales, grid, Jz, ksteps, ev, path, armed, origin, window,
        guards, bands, monitoring):
    z_a, zero = origin
    K, h, Lb = window
    Cev, Cabs, derivatives, CevT, CabsT, CevMT = guards
    tolc, evcap, supp = bands
    dtr, hump, nev = monitoring
    # ---- standard steps, vectorized in chunks (the chunk grows up to chunk_limit in
    # configurations whose step is limited by a fast oscillatory mode)
    zk = z_a
    dk = zero
    kdone = 0
    kc_lim = options.chunk
    kc_max = ops.chunk_limit(d)
    g_prev = None
    d_prev = None
    while ev is None and kdone < K:
        kc = min(kc_lim, K - kdone)
        Pk = d.powers(kc)
        inc = Pk @ zk
        Z = zk + inc
        G = Z @ CevT
        TOL = event_tolerance(np.abs(Z) @ CabsT, tolc, evcap)
        k, ab = first_crossing(G, TOL, armed, supp)
        if dtr:
            ops.observe_current(a, G[:(k + 1 if k >= 0 else kc)])
        hk = None
        if hump:
            kk = k if k >= 0 else kc - 1
            Dz = np.empty((kk + 2, nev))
            Dz[0] = derivatives @ zk if d_prev is None else d_prev
            Dz[1:] = Z[:kk + 1] @ CevMT
            sg = (Dz[:-1] > 0.0) & (Dz[1:] < 0.0)                # a maximum inside
            if sg.any():
                g0_ = Cev @ zk if g_prev is None else g_prev
                Gr = np.concatenate([g0_[None, :], G[:kk + 1]])
                # necessary condition for a maximum that can reach a threshold >= 0:
                # tangent-line bound with the factor-2 margin of interior_maximum
                ga, gb, da, db = Gr[:-1], Gr[1:], Dz[:-1], Dz[1:]
                with np.errstate(divide='ignore', invalid='ignore'):
                    s_ = np.clip((gb - ga - db * h) / (da - db), 0.0, h)
                if (sg & (2.0 * (ga + da * s_) - np.maximum(ga, gb) >= 0.0)).any():
                    Rz = np.vstack([zk[None, :], Z[:kk + 1]])
                    Rd = np.vstack([dk[None, :], dk[None, :] + inc[:kk + 1]])
                    Tr = np.vstack([event_tolerance(Cabs @ np.abs(zk), tolc, evcap)[None, :],
                                    TOL[:kk + 1]])
                    hk = ops.interior_maximum(a, d, Rz, Rd, Gr, Dz, Tr, [0] * (kk + 1), armed,
                                    supp, Lb)
        if hk is not None:
            i, hp, zs_, dzs_, cap = hk
            kev = i - 1                          # event between Z[kev - 1] (zk) and Z[kev]
            _, ab2 = first_crossing(G[:kev], TOL[:kev], armed, supp) if kev > 0 \
                else (-1, armed)
        elif k >= 0:
            kev = k
            ab2 = ab
        if hk is not None or k >= 0:
            if kev > 0:
                if Jz is not None:
                    Jz = Jz + Pk[kev - 1] @ Jz
                if grid is not None:
                    grid.append(Z[:kev])
                z_lo = Z[kev - 1]
                dz_lo = dk + inc[kev - 1]
            else:
                z_lo = zk
                dz_lo = dk
            scales.track(Z[:kev])
            ksteps = kdone + kev
            if hk is not None:
                ev, path = ops.bisect(a, d, z_lo, [], 0, zs_, hp, ab2, Lb, supp, tolc, evcap,
                                        z0=z_a, dz_lo=dz_lo, dz_hi=dzs_, cap=cap)
            else:
                ev, path = ops.bisect(a, d, z_lo, [], 0, Z[kev], [0], ab2, Lb, supp,
                                        tolc, evcap, z0=z_a, dz_lo=dz_lo, dz_hi=dk + inc[kev])
            break
        if Jz is not None:
            Jz = Jz + Pk[kc - 1] @ Jz
        if grid is not None:
            grid.append(Z)
        scales.track(Z)
        dk = dk + inc[-1]
        zk = z_a + dk
        kdone += kc
        armed = ab
        if kc_max > options.chunk:
            g_prev = G[-1]
            d_prev = Dz[-1] if hump else None
            if kc_lim < kc_max:
                kc_lim = min(2 * kc_lim, kc_max)
    return ev, path, armed, Jz, ksteps, zk, dk


def scan_dyadic_remainder(zk, dk, Cev, derivatives, Cabs, tolc, evcap, bits, E, z_a, supp, Lb, ops, a, d,
        with_hump, armed):
    """binary sub-steps from zk; with_hump: also interior maxima per sub-step"""
    zp = zk
    dp = dk
    pth = []
    if with_hump:
        gp = Cev @ zp
        gpd = derivatives @ zp
        tp = event_tolerance(Cabs @ np.abs(zp), tolc, evcap)
    for l in bits:
        incl = E[l] @ zp
        dn = dp + incl
        zn = z_a + dn
        gn = Cev @ zn
        tn = event_tolerance(Cabs @ np.abs(zn), tolc, evcap)
        cr = np.where(armed, gn >= 0, gn > UNARMED_THRESHOLD_FACTOR * tn)
        if supp is not None:
            cr &= armed | ~supp
        if with_hump:
            gnd = derivatives @ zn
            if l < Lb and not cr.any() and \
                    ((gpd > 0.0) & (gnd < 0.0) & (gp < UNARMED_THRESHOLD_FACTOR * tp) &
                     (gn < UNARMED_THRESHOLD_FACTOR * tn)).any():
                hk = ops.interior_maximum(a, d, np.vstack([zp, zn]), np.vstack([dp, dn]),
                                np.vstack([gp, gn]), np.vstack([gpd, gnd]),
                                np.vstack([tp, tn]), [l], armed, supp, Lb)
                if hk is not None:
                    i, hp, zs_, dzs_, cap = hk
                    return ops.bisect(a, d, zp, pth, l, zs_, pth + hp, armed,
                                        Lb, supp, tolc, evcap, z0=z_a, dz_lo=dp,
                                        dz_hi=dzs_, cap=cap), None
        if cr.any():
            return ops.bisect(a, d, zp, pth, l, zn, pth + [l], armed, Lb, supp,
                                tolc, evcap, z0=z_a, dz_lo=dp, dz_hi=dn), None
        armed = armed | (gn < -tn)
        zp, dp = zn, dn
        if with_hump:
            gp, tp, gpd = gn, tn, gnd
        pth.append(l)
    return None, (pth, zp, dp, armed)


def commit_state_crossing(ev, z_a, t_a, t_b, ksteps, h, path):
    z_end = ev.z
    dz_end = ev.dz if ev.dz is not None else z_end - z_a
    t_end = t_a + ksteps * h + sum(h * 2.0 ** (-l) for l in path)
    if t_end > t_b:
        t_end = t_b
    return z_end, dz_end, t_end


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


def left_sources(run):
    """the state with the generator states at their left limit at the start of the run where that differs (t0 is a source knot
    that the run before it left to this one), else None"""
    timing = run.context.timing
    if timing.sources is None or not timing.sources.active:
        return None
    left = run.z.copy()
    timing.sources.left_into(left, run.t, timing.tolerance, BOUNDARY_RTOL * timing.period)
    return None if np.array_equal(left, run.z) else left


def correct_comparators(run, key, z, gv):
    """the comparator bits of a gate vector given with a start state, at the left limit z of the start: a bit its input
    contradicts by more than the guard's event tolerance (a gate vector carried over from another state, as an orbit
    solver's iterate) takes the level of its input, and the logic network settles on it, as at a fresh start (a section
    start is a located crossing: its bits are the crossing's).  A delayed comparator whose write is pending has taken its
    crossing already and changes at the write's time.  gv is changed in place; returns the key of the bits"""
    context = run.context
    before = gv.copy()
    new, changed = _comparator_reading(context, run.read(context.configuration(key), z), gv, run.schedule)
    if changed:
        gv[:] = new
        run.logic.settle(run.t, before, gv, run.fixed)
        key = context.scheduled_key(key, gv)
    return key


class EventBuffer:
    """the events of the start of a run, held until its recorder has the state the run starts from"""

    def __init__(self):
        self.items = []

    def event(self, t, kind, a, key_old, key_new, z, gv_old, gv_new, fired):
        self.items.append((t, kind, a, key_old, key_new, z, np.array(gv_old), np.array(gv_new), fired))

    def replay(self, rec):
        for item in self.items:
            rec.event(*item)


class StartInstant:
    """The instant a continued run starts at (key0 given): the left limit and the changes scheduled there, to be judged as
    apply_instant judges those of an instant inside a run.

    Left limit: key, gv, configuration, z (the given state, generator states at their left limits where t0 is a source
    knot).  A gate stood where its switch stands in key0, whatever the schedule says (a trigger may have switched it
    before): one that the given gates hold at the other level changes at t0, with or without a scheduled edge.  A gate that
    drives no switch (a clock, a logic input) stood at the other level where it has an edge.  The bits of the discrete layer
    stand as given, the comparators where their inputs are at this limit (correct_comparators); where these bits move a
    switch away from key0 its diodes are resolved for them.
    Changes: gates_after (the gates after these changes and the delayed actions due at t0), bits (they differ), clocked (the
    sampled blocks these edges clock), jump (z jumps: a source event or a register write), steps (the effective writes,
    one per time gradient), gradient (that of the only step, None for several; zeros where everything is at the fixed time
    t0) and timed (it is not zero).  z_given: the given state with the generators as the run before it left them."""
    __slots__ = ('context', 'key', 'gv', 'z', 'z_given', 'Jz', 'gates_after', 'bits', 'clocked', 'source', 'jump', 'steps',
                 'gradient', 'timed', '_configuration')

    def __init__(self, run, key0):
        self.context = context = run.context
        self._configuration = None
        self.z_given, self.Jz = run.z, run.Jz
        left, gv = left_sources(run), run.gv
        self.source = left is not None
        self.z = left if self.source else run.z
        disc = context.timing.discrete
        scheduled = dict(context.edges_at(run.t))
        given = () if disc is None else disc.driven
        before = gv.copy()
        for gate, value in scheduled.items():
            before[gate] = 1 - value
        gates = context.net.sw_gate
        for j in range(len(gates) - 1, -1, -1):          # of several switches of a gate the first one counts
            if gates[j] in scheduled or gates[j] not in given:
                before[gates[j]] = key0[j]
        edges = [(gate, int(gv[gate])) for gate in range(len(gv)) if gate in scheduled or before[gate] != gv[gate]]
        self.key = self._standing(tuple(key0), before)
        if disc is not None and disc.comparators:
            correct_comparators(run, self.key, self.z, before)
            self.key = self._standing(self.key, before)
        self.gv = before
        after = before.copy()
        for gate, value in edges:
            after[gate] = value
        writes = [(gate, value, run.fixed) for gate, value in edges] + run.schedule.take_actions(run.t, after)
        self.gates_after = after
        self.bits = bool(np.any(after != before))
        self.steps = write_steps(effective_writes(writes, before)) if self.bits else []
        self.gradient = run.fixed if not self.steps else self.steps[0][2] if len(self.steps) == 1 else None
        self.timed = run.Jz is not None and self.gradient is not None and bool(np.any(self.gradient))
        self.clocked = disc.clocked(before, after) if disc is not None and self.bits else []
        self.jump = self.source or bool(self.clocked)

    def _standing(self, key, gates):
        """the configuration of the left limit with the switches at these gates: key where they stand there, otherwise its
        diodes and modes are resolved for them"""
        forced = self.context.scheduled_key(key, gates)
        return key if forced == key else self.context.resolve(self.z, forced, jump=True)

    @property
    def configuration(self):
        if self._configuration is None:
            self._configuration = self.context.configuration(self.key)
        return self._configuration

    @property
    def changed(self):
        return self.bits or self.jump


def start_transition(run, start, rec):
    """The instant a continued run starts at, from its left limit (start) to the configuration and the state that
    consistent_start resolved after the scheduled changes: the register writes of the blocks they clock, which read the left
    limit after the source events, then the guards judged across the instant, the logic network and the comparators
    (settle_sensed_gates, the rule of apply_instant; the left limit has the arming of a point), and the constraints of the
    configuration they lead to.  Where the start itself moved the state (a constraint the given state violates) the left
    value of a guard is the one before that move.  rec: what holds its event.  Returns the arming of the guards"""
    context, disc = run.context, run.context.timing.discrete
    a, gradient, jump = start.configuration, start.gradient, start.jump
    allowance = Allowance(a)
    if start.clocked:
        written, J_written, _ = disc.write(start.clocked, a, start.z_given, None if run.Jz is None else start_columns(start),
                                           (), run.register_rounding)
        run.z = run.z.copy()
        run.z[disc.reg_index] = written[disc.reg_index]
        run.written(disc.reg_index)
        if run.Jz is not None:
            run.Jz = run.Jz.copy()
            run.Jz[disc.reg_index] = J_written[disc.reg_index]
            if gradient is None:
                run.jacobian_bad = True        # registers written at an instant without one time gradient
    if jump:
        mark_jump_times(run, start.steps)
    key_new = (run.resolve(context.scheduled_key(run.key, run.gv), jump=True, allowance=allowance) if start.clocked else
               run.key)
    moved = jump or bool(run.start_jumps) or bool(run.start_projections)
    key_new, fired, armed = settle_sensed_gates(run, a, key_new, run.gv, None, run.schedule, run.logic, gradient,
                                                z_left=start.z if moved else None,
                                                gv_left=start.gv if jump and start.bits else None, allowance=allowance)
    suppress_fired(run.suppress, fired, armed, context.configuration(key_new))
    if run.Jz is not None and not jump and len(start.steps) > 1 and key_new != start.key:
        run.Jz = record_composition(run, *compose_simultaneous(run, a, start.steps, (start.key, start.gv, None), key_new,
                                                               allowance))
    if key_new != run.key or start.clocked:
        an = context.configuration(key_new)
        if jump:
            report_source_jump(run, an)
        project_state(run, an, not jump, allowance)
    if start.timed:
        run.Jz = apply_saltation(run.Jz[:, :-1], run.Jz[:, -1], run.flow(context.configuration(key_new)), gradient)
    if start.clocked:
        run.logic.written(start.clocked)
    if jump:
        context.update_scales(run.z)
    run.key = key_new
    if rec is not None and (start.bits or key_new != start.key or fired or not np.array_equal(run.gv, start.gv)):
        rec.event(run.t, 'gate', a, start.key, key_new, run.z, start.gv, run.gv, [(k, e) for k, e, _ in fired])
    return armed


def start_columns(start):
    """the sensitivity of the given state of a start, with the column of the field before a timed action"""
    if not start.timed:
        return start.Jz
    return np.hstack([start.Jz, (start.configuration.M @ start.z_given)[:, None]])


def release_turned(suppress, a, z, read, field=None):
    """drop from suppress the triggers whose function in configuration a is back at zero (within its event tolerance)
    and does not rise at z (field: the state's rate where it is not the configuration's own): its next rise is a new
    crossing.  One that turned above zero has not come back: it stays suppressed until it does"""
    for f_ in [f_ for f_ in suppress if f_[0] == EV_TRIG]:
        r_ = a.ev_row.get(f_)
        if r_ is not None and (a.CevM[r_] @ z if field is None else a.Cev[r_] @ field) <= 0.0:
            reading = read(a, z)
            if reading.value[r_] <= reading.tolerance[r_]:
                suppress.discard(f_)


def standing_above(a, z, read):
    """the triggers of configuration a whose function stands above the unarmed band at z: a run that starts there has their
    crossing behind it, and they wait for their function to come back to zero like one that fired in the run"""
    return [a.ev_id[i] for i in np.flatnonzero((a.ev_kind == EV_TRIG) & read(a, z).above())]


def suppress_fired(suppress, fired, armed, a):
    """the triggers that fired at an instant wait for their function to come back to zero, all but those that the instant
    left armed again (armed: the arming of the guards of the configuration a it ends in)"""
    for f_ in fired:
        r_ = a.ev_row.get(f_)
        if armed is not None and r_ is not None and armed[r_]:
            suppress.discard(f_)
        else:
            suppress.add(f_)


def stated_suppression(suppress, a, z, read):
    """the suppressed triggers a run that starts at z in configuration a has to be told: not those whose function has risen
    well above the unarmed band (a trigger that fired unarmed stands at its edge), which it finds by itself
    (standing_above).  The discrete state of an orbit holds this set, at both ends of the period"""
    out = []
    for f_ in suppress:
        r_ = a.ev_row.get(f_)
        if f_[0] != EV_TRIG:
            continue
        if r_ is not None:
            reading = read(a, z)
            if reading.value[r_] > 2.0 * UNARMED_THRESHOLD_FACTOR * reading.tolerance[r_]:
                continue
        out.append(f_)
    return frozenset(out)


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


def one_crossing(a, rows, z, read):
    """the trigger that stands for the guards `rows` of configuration a that fired in one step, as a list of one id: the
    first of them where they are triggers on one function of the state, their thresholds closer than the event loop
    resolves (trigger_partner: two comparators on one input); else an empty list"""
    if any(a.ev_kind[i_] != EV_TRIG for i_ in rows) or not len(rows):
        return []
    first = min(rows, key=lambda i_: a.ev_id[i_][1])
    d = np.array([a.Cev[i_] - a.Cev[first] for i_ in rows])
    if d.any():
        band = UNARMED_THRESHOLD_FACTOR * float(read(a, z).tolerance[first])
        if d[:, np.any(a.M != 0.0, axis=1)].any() or float(np.max(np.abs(d) @ np.abs(z))) > band:
            return []
    return [a.ev_id[first]]


def trigger_partner(a, fid, z, read, triggers):
    """the trigger whose guard in configuration a is the function of trigger fid with the opposite sign, up to a hysteresis
    the event loop cannot resolve: thresholds (constant coordinates: rows of M zero) closer than the unarmed band
    (UNARMED_THRESHOLD_FACTOR x the event tolerance, where a crossing is not told from rounding) are one surface, the
    comparator a zero-hysteresis one.  Of several (two comparators on one input) the one that writes the gate of fid back,
    which makes the alternation, then the one with the nearest threshold, then the first.  None where there is none."""
    row = a.ev_row[fid]
    c = a.Cev[row]
    gate, value = triggers[fid[1]].gate, triggers[fid[1]].value
    band = best = None
    for other, r_ in a.ev_row.items():
        if other[0] != EV_TRIG or other == fid:
            continue
        d = a.Cev[r_] + c
        distance = 0.0
        if d.any():
            if band is None:
                band = UNARMED_THRESHOLD_FACTOR * float(read(a, z).tolerance[row])
                const = ~np.any(a.M != 0.0, axis=1)
            distance = math.inf if d[~const].any() else float(np.abs(d) @ np.abs(z))
            if not distance <= band:
                continue
        rank = (triggers[other[1]].gate != gate or triggers[other[1]].value == value, distance)
        if best is None or rank < best[0]:
            best = rank, other
        if rank == (False, 0.0):
            break
    return None if best is None else best[1]


SLIDING_ENTRY = 2                  # alternating firings of one trigger pair (state still) that enter a sliding segment
SLIDING_ALTERNATIONS = 16          # ... and that are refused when no sliding segment can be formed
SLIDING_STATE_FRACTION = 1e-6      # still: no state moved by more than this fraction of its scale between them
SLIDING_FIRST_DWELLS = 4.0         # the crossing before the ready pair starts the alternation within this many dwells


class SlidingWatch:
    """sliding along trigger thresholds: a zero-hysteresis comparator whose action reverses its own input at the
    threshold (a reset-dominant latch whose set input is still asserted, a bang-bang loop without delay) fires its
    on / off triggers in alternation, each time as soon as its guard has left the arming band, while the state does
    not move.  Several such comparators chatter at once when the run reaches the intersection of their surfaces (two
    converters on one clock): their firings interleave.  The watch follows the event steps that consist of one crossing
    each (one_crossing), grouped by surface: a trigger and its partner, whose guard is the same function of the state with the
    opposite sign.  A group's steps alternate when each reverses the switching of the one before (the same elements and
    gates back to their former values); an alternation is still when every state is within SLIDING_STATE_FRACTION of
    its scale (state_scale_vector) of the group's previous step and its rate times the dwell since then within the same
    fraction (adjacent in time); the generator states of time sources, which move with time alone, are not judged.
    After SLIDING_ENTRY still alternations of a group the run enters a Filippov sliding segment (enter_sliding) on
    that surface and on every other surface whose group fired in the same still stretch;
    where none can be formed (a guard that is not the same function in all configurations, a surface that is not
    attractive, switchings that interact) the alternation goes on and after SLIDING_ALTERNATIONS it is refused
    (ChatteringError naming the pair and the reason; cpp: integrate.cpp SlidingWatch).  A relaxation oscillator
    alternates too, but its state moves by its swing between the firings.  Any other event step (several crossings,
    a device event, a step that does not continue from the previous one) starts the watch afresh."""
    __slots__ = ('groups', 'reason', 'last', 'read', 'width', 'triggers', 'judged')

    def __init__(self, context):
        self.read, self.width, self.triggers = context.read, context.timing.tolerance, context.triggers
        self.judged = np.array([kind != 'G' for kind in context.net.x_kind], dtype=bool)
        self.reset()
        self.reason = None

    def name(self, fid):
        return self.triggers[fid[1]].name

    def scale(self, state_scales):
        """the scales the stillness of an alternation is judged in: those of the states the switching drives, zero for the
        generator states, which move with time alone (not judged)"""
        return np.where(self.judged, state_scales, 0.0)

    def reset(self):
        self.groups = {}
        self.last = None

    @staticmethod
    def _flip(st):
        kb, ka = st['key_before'], st['key_after']
        gb, ga = st['gv_before'], st['gv']
        return (tuple((i, kb[i], ka[i]) for i in range(len(ka)) if kb[i] != ka[i]),
                tuple((i, int(gb[i]), int(ga[i])) for i in range(len(ga)) if gb[i] != ga[i]))

    @staticmethod
    def _reverses(f1, f0):
        return (tuple((i, a, b) for i, b, a in f0[0]) == f1[0] and tuple((i, a, b) for i, b, a in f0[1]) == f1[1]
                and bool(f1[0] or f1[1]))

    @staticmethod
    def _still(s0, s1, scale):
        pos, n = scale > 0.0, len(scale)
        if not pos.any():
            return True
        if float(np.max(np.abs(s1['z'][:n][pos] - s0['z'][:n][pos]) / scale[pos])) > SLIDING_STATE_FRACTION:
            return False
        # the ends agree; the dwell between the firings must be short as well: the state's rate times the dwell is
        # within the same fraction (a periodic orbit touching the threshold once per period returns to the same state
        # after a whole period)
        rate = np.abs(s1['rate'][:n])
        return float(np.max(rate[pos] * (s1['t'] - s0['t']) / scale[pos])) <= SLIDING_STATE_FRACTION

    def push(self, st, a, scale):
        """the event step just completed: dict(key_before, key_after, gv_before, gv, suppress, ids, Jz, z, t) with a the
        configuration before it (its guards and matrix), scale as given by scale().  The rate the state
        came with is that of a, or the mean motion of the segment that ended at the event"""
        prev = self.last
        arrived = prev is not None and 'arrival' in prev and st['t'] - prev['t'] <= self.width
        st = dict(st, rate=prev['arrival'] if arrived else a.M @ st['z'])
        if len(st['ids']) != 1 or (prev is not None and (st['key_before'] != prev['key_after'] or
                                                         not np.array_equal(st['gv_before'], prev['gv']))):
            self.reset()
            if len(st['ids']) != 1:
                return
        fid = st['ids'][0]
        partner = trigger_partner(a, fid, st['z'], self.read, self.triggers) if fid in a.ev_row else None
        if partner is None:
            self.reset()
            return
        gkey = frozenset((fid, partner))
        st['flip'] = self._flip(st)
        st['group'] = gkey
        self.last = st
        g = self.groups.get(gkey)
        if g is not None and g['alt'][-1]['ids'][0] != fid and self._reverses(st['flip'], g['alt'][-1]['flip']):
            g['count'] = g['count'] + 1 if self._still(g['alt'][-1], st, scale) else 0
            g['alt'] = (g['alt'] + [st])[-(SLIDING_ALTERNATIONS + 2):]
        else:
            g = self.groups[gkey] = dict(count=0, alt=[st])
        if g['count'] >= SLIDING_ALTERNATIONS:
            names = ' and '.join(sorted(self.name(x) for x in gkey))
            raise ChatteringError(
                'sliding at t = %.12g s: the triggers %s fire in alternation %d times while no state moves by more '
                'than %g of its scale -- a zero-hysteresis comparator whose action reverses its own input at the '
                'threshold, and no sliding segment can be formed: %s'
                % (st['t'], names, g['count'], SLIDING_STATE_FRACTION, self.reason))

    def carry(self, seg, left, t, z, key, gv):
        """after a segment: its surfaces that still hold (all but the one left at lam = 0 / 1) stay known to the watch
        at the exit state, so that the next entry includes them once any group chatters again (a segment that ends at
        another comparator's threshold re-enters on both surfaces, not on one at a time), and so does the alternation of
        the other groups (that comparator's, whose firings end one segment after the other); they are forgotten like any
        history when the next step does not continue from the exit configuration (a scheduled instant came first)"""
        surfaces = {s['group'] for s in seg['surf']}
        others = {gkey: g for gkey, g in self.groups.items() if gkey not in surfaces and not g['alt'][-1].get('carried')}
        self.reset()
        self.groups.update(others)
        for i, s in enumerate(seg['surf']):
            if i == left:
                continue
            st = dict(s['last'], z=np.asarray(z, float).copy(), t=t, rate=seg['rate'], Jz=None, carried=True,
                      since=s['since'])
            self.groups[s['group']] = dict(count=0, alt=[st])
        self.last = dict(key_after=tuple(key), gv=np.array(gv, copy=True), group=None, t=t, arrival=seg['rate'])

    def held(self, t):
        """the surfaces that a segment ended at t (within the time tolerance) left held: (group key, the time since which
        it is held)"""
        steps = [(gkey, g['alt'][-1]) for gkey, g in self.groups.items()]
        return [(gkey, st['since']) for gkey, st in steps if st.get('carried') and t - st['t'] <= self.width]

    def on_surface(self, gkey, a, z):
        """whether z lies on the surface of a group: its guards in configuration a within the band an alternation moves in
        (UNARMED_THRESHOLD_FACTOR x the event tolerance, and half of that for an unresolved hysteresis)"""
        reading = self.read(a, z)
        rows = [a.ev_row.get(fid) for fid in gkey]
        return all(r_ is not None and abs(reading.value[r_]) <= 1.5 * UNARMED_THRESHOLD_FACTOR * reading.tolerance[r_]
                   for r_ in rows)

    def instant(self, t, z, a):
        """a scheduled instant at t left the state z in configuration a: a surface whose segment ended there and on which
        the state still lies holds at the state after it (the time sources' generators re-anchored; a reference that
        stepped has moved the surface away); an alternation from before the instant is forgotten"""
        self.groups = {gkey: dict(count=0, alt=[dict(g['alt'][-1], z=np.array(z, dtype=float))])
                       for gkey, g in self.groups.items() if g['alt'][-1].get('carried') and g['alt'][-1]['t'] == t
                       and self.on_surface(gkey, a, z)}
        if not self.groups:
            self.last = None

    def ready(self):
        """the group of the last step has SLIDING_ENTRY - 1 still alternations"""
        if self.last is None or self.last['group'] is None:
            return False
        return self.groups[self.last['group']]['count'] >= SLIDING_ENTRY - 1

    def surfaces(self, scale):
        """the groups that enter the segment: the ready one first, then every group whose last step is still with
        respect to the last step (it chatters in the same stretch); each as (group key, its last step, its entry step:
        the first crossing of its alternation -- the step before its still run when that starts the alternation within
        SLIDING_FIRST_DWELLS of the run's first dwell)"""
        out = []
        last = self.last
        for gkey, g in sorted(self.groups.items(), key=lambda kv: kv[0] != last['group']):
            alt = g['alt']
            if gkey != last['group'] and not (self._still(alt[-1], last, scale) or alt[-1] is last):
                continue
            run = alt[-(g['count'] + 1):]
            entry = run[0]
            if len(alt) > len(run) and len(run) >= 2:
                s0 = alt[-(len(run) + 1)]
                if (run[0]['t'] - s0['t']) <= SLIDING_FIRST_DWELLS * max(run[1]['t'] - run[0]['t'], 0.0):
                    entry = s0
            out.append((gkey, alt[-1], entry))
        return out


def enter_sliding(run, scale):
    """the sliding segment of the chattering surfaces of the watch: (segment dict, None) or (None, reason).
    The ready surface is tried with every other surface that chatters in the same stretch, then alone.  Each surface:
    its trigger pair, the guard row of the trigger that fired last in its group (the same function in every
    configuration: an input that jumps with the switching has no single surface), the elements and gates its switching
    changes (its flip).  The 2^k configurations are the current one with every flip set to either side; flips that
    share an element or gate couple the surfaces (refused).  Side A_i of surface i is the side its last trigger fired
    from (that configuration drove the guard up).  The segment starts at the latest entry step (all surfaces reached),
    from its located state moved onto the surfaces, its sensitivity through the saltation of the crossing."""
    found = run.sliding.surfaces(scale)
    why = None
    for cand in [found] if len(found) == 1 else [found, found[:1]]:
        seg, why = _sliding_segment(run, run.sliding.last, cand)
        if seg is not None:
            return seg, None
    return None, why


def resume_sliding(run, held):
    """the segment that goes on after an event at the end of one, on the surfaces it left held, or None.  What the switching
    of a surface changes is read by firing the
    trigger of its pair whose gate does not hold the trigger's value yet: the logic network settles and the configuration
    is resolved at the state, which does not move.  None where a surface is not on zero any more, where its switching
    changes nothing, starts a delayed action or clocks a register, or where no segment is formed: the alternation of the
    comparators then decides"""
    context, triggers, key, gv = run.context, run.context.triggers, run.key, run.gv
    now = dict(key_after=key, gv=gv.copy(), z=run.z.copy(), Jz=run.Jz, t=run.t, suppress=set(run.suppress))
    a = context.configuration(key)
    cand = []
    for gkey, since in held:
        fid = next((f_ for f_ in sorted(gkey) if gv[triggers[f_[1]].gate] != triggers[f_[1]].value), None)
        if fid is None or triggers[fid[1]].delay > 0.0 or not run.sliding.on_surface(gkey, a, run.z):
            return None
        gv_new, trial, clocked = gv.copy(), run.schedule.copy(), []
        gv_new[triggers[fid[1]].gate] = triggers[fid[1]].value
        try:
            if run.logic is not None:
                context.timing.discrete.settle(run.t, gv, gv_new, trial, None, clocked)
            key_new = run.resolve(context.scheduled_key(key, gv_new))
        except PWLError:
            return None
        step = dict(now, key_before=key, key_after=key_new, gv_before=gv, gv=gv_new, ids=[fid], since=since)
        step['flip'] = SlidingWatch._flip(step)
        if clocked or len(trial.pending) != len(run.schedule.pending) or not any(step['flip']):
            return None
        cand.append((gkey, step, step))
    return _sliding_segment(run, now, cand)[0]


def broken_constraints(mode, configs, z, n):
    """the states of the first constraint of a configuration that a switching of the surfaces moves off it at z, or None.
    The mean motion keeps the constraints that all configurations have; one that some of them lack is broken where a
    switching moves the state off it, beyond the rounding of the two matrices whose difference the move is and beyond
    SLIDING_ADDITIVE_RTOL of the difference's terms"""
    from .sliding import SLIDING_ADDITIVE_RTOL
    size_z = np.maximum(mode.scale, np.abs(z))
    rows_of = [None if a.cons_x is None else np.hstack([a.cons_x, a.cons_u]) * size_z for a in configs]
    spans = [None if r_ is None else np.linalg.qr(r_.T)[0] for r_ in rows_of]      # orthonormal, of the constraint rows

    def common(b):
        """per constraint of configuration b, whether the constraints of every other configuration contain it"""
        v, kept = rows_of[b], np.ones(len(rows_of[b]), dtype=bool)
        for o, q in enumerate(spans):
            if o == b:
                continue
            if q is None:
                return np.zeros(len(v), dtype=bool)
            left = np.linalg.norm(v - (v @ q) @ q.T, axis=1)
            kept &= left <= (SLIDING_ADDITIVE_RTOL + configs[b].cons_rounding + configs[o].cons_rounding
                             ) * np.linalg.norm(v, axis=1)
        return kept
    D = mode._Dz(z)[:n]
    az = np.abs(z)
    size = np.column_stack([np.abs(d[:n]) @ az for d in mode.dM])
    terms = np.column_stack([(np.abs(mode.Ms[1 << i][:n]) + np.abs(mode.M0[:n])) @ az for i in range(mode.k)])
    for b, a in enumerate(configs):
        if a.cons_x is None:
            continue
        rows = np.abs(a.cons_x)
        off = np.abs(a.cons_x @ D) > (SLIDING_ADDITIVE_RTOL * (rows @ size)
                                      + (4 * len(z) * MACHINE_EPSILON + a.cons_rounding) * (rows @ terms))
        off &= ~common(b)[:, None]
        if np.any(off):
            return ', '.join(a.cons_names[int(np.argmax(off.any(axis=1)))])
    return None


def _sliding_segment(run, last, cand):
    """(the sliding segment on the surfaces cand = [(group key, last step, entry step)] after the step last, None) or (None,
    the reason why there is none) (enter_sliding)"""
    from .sliding import SlidingMode, SlidingCoupled
    context, n, k = run.context, run.context.net.n, len(cand)
    key = list(last['key_after'])
    gv = np.array(last['gv'], copy=True)
    used_k, used_g = set(), set()
    surf = []
    for gkey, st, entry in cand:
        fk, fg = st['flip']
        if any(i in used_k for i, _, _ in fk) or any(i in used_g for i, _, _ in fg):
            return None, ('the switchings of the chattering comparators change the same element or gate: the '
                          'surfaces are coupled and the field on their intersection is not determined by the circuit')
        used_k.update(i for i, _, _ in fk)
        used_g.update(i for i, _, _ in fg)
        # the surface's row: the pair's trigger of rising direction (id sign +1; else the lower trigger index), side
        # A_i the one it fires from (that configuration drives its guard up): lam_i is the share of the other side,
        # the same definition in every segment
        fid = max(gkey, key=lambda f_: (f_[2], -f_[1]))
        before = [(i, b) for i, b, _ in fk], [(i, b) for i, b, _ in fg]
        after = [(i, a_) for i, _, a_ in fk], [(i, a_) for i, _, a_ in fg]
        (kA, gA), (kB, gB) = (before, after) if st['ids'][0] == fid else (after, before)
        surf.append(dict(group=gkey, fid=fid, kA=kA, kB=kB, gA=gA, gB=gB, entry=entry, last=st))
    keys, gvs, configs = [], [], []
    for b in range(1 << k):
        kb, gb = list(key), gv.copy()
        for i, s in enumerate(surf):
            for j, v in (s['kB'] if b >> i & 1 else s['kA']):
                kb[j] = v
            for j, v in (s['gB'] if b >> i & 1 else s['gA']):
                gb[j] = v
        keys.append(tuple(kb))
        gvs.append(gb)
        try:
            configs.append(context.configuration(tuple(kb)))
        except SingularConfigError:
            return None, 'a combination of the chattering switchings has no solution (singular configuration)'
    C = []
    for s in surf:
        rows = [a_.Cev[a_.ev_row[s['fid']]] if s['fid'] in a_.ev_row else None for a_ in configs]
        if any(r_ is None for r_ in rows) or not all(np.array_equal(rows[0], r_) for r_ in rows[1:]):
            return None, ('the comparator input is not the same function of the state in the configurations of the '
                          'alternation (an algebraic input that jumps with the switching): no single sliding surface')
        # the surface: the middle of the pair's thresholds (they differ by a hysteresis below the unarmed band, or
        # coincide)
        partner = next(f_ for f_ in s['group'] if f_ != s['fid'])
        C.append(0.5 * (np.asarray(rows[0], float) - configs[0].Cev[configs[0].ev_row[partner]]))
    # the segment starts where the last of its surfaces was reached.  One that a segment left held was reached at its
    # 'since', and its step only records that it still holds: a new surface reached later has the state and sensitivity
    entry = max((s['entry'] for s in surf), key=lambda e: (e['t'], not e.get('carried')))
    reached = [s['entry'] for s in surf if not s['entry'].get('carried')]
    if entry.get('carried') and reached:
        latest = max(reached, key=lambda e: e['t'])
        if all(s['entry']['since'] <= latest['t'] for s in surf if s['entry'].get('carried')):
            entry = latest
    for s in surf:
        s['since'] = s['entry'].get('since', entry['t'])
    z = np.asarray(entry['z'], float)
    sc = np.ones(len(z))
    sc[:n] = np.maximum(context.state_scale_vector(), 1e-300)
    try:
        mode = SlidingMode([a_.M for a_ in configs], np.array(C), z, sc, context.timing.period)
    except (SlidingCoupled, ValueError) as e:
        return None, str(e)
    zs = mode.project(z)
    left_out = broken_constraints(mode, configs, zs, n)
    if left_out:
        return None, ('the mean motion leaves the constraint on %s that one of the alternating configurations sets: a '
                      'branch (a diode) conducts in part of every switching, which is not integrated as a segment'
                      % left_out)
    if not mode.attractive(zs):
        return None, ('the surfaces are not attractive from both sides (shares %s, c_i D_i z = %s)'
                      % (np.array2string(mode.lam(zs), precision=3), np.array2string(mode.gains(zs), precision=3)))
    Jz = None
    if run.Jz is not None:
        # a retained surface has no crossing of its own: the sensitivity of the run, whose part along the switchings is
        # the side the run was left on
        Jz = mode.saltation(zs) @ (run.Jz if entry['Jz'] is None else entry['Jz'])
    pair_ids = set()
    for s in surf:
        pair_ids |= set(s['group'])
    rows, metas, seen = [], [], set()
    for b, a_ in enumerate(configs):
        for fid, r_ in a_.ev_row.items():
            if fid in pair_ids:
                continue
            row = np.asarray(a_.Cev[r_], float)
            tag = (fid, row.tobytes())
            if tag in seen:
                continue
            seen.add(tag)
            rows.append(row)
            metas.append((fid, b, r_))
    # the functions watched along the segment, with the event loop's arming (events._first_cross): a guard below its
    # tolerance band is armed and fires at zero; one within or above it is unarmed and fires above
    # UNARMED_THRESHOLD_FACTOR times its tolerance (unless suppressed: it fired and keeps rising), until it has been
    # below the band: armed from there on, it fires at zero
    E, off, arms, watched = [], [], [], []         # watched: the guard of every function; arms: the one it arms

    def watch_function(row, offset, fid, arm=-1):
        E.append(row), off.append(offset), arms.append(arm), watched.append(fid)
    suppress_ = set(last['suppress'])
    if rows:
        readings = [run.read(a_, zs) for a_ in configs]
        for (fid, b, r_), row in zip(metas, rows):
            tol = float(readings[b].tolerance[r_])
            if readings[b].value[r_] >= -tol:
                if fid not in suppress_:
                    watch_function(-row, UNARMED_THRESHOLD_FACTOR * tol, fid)
                watch_function(row, tol, fid, len(E) + 1)
            watch_function(-row, 0.0, fid)
    exits = (np.array(E), np.array(off), np.array(arms)) if E else None
    return dict(mode=mode, z=zs, Jz=Jz, exits=exits, watched=watched, surf=surf, keys=keys, gvs=gvs,
                configs=configs, t=entry['t'], pair_ids=pair_ids, suppress=suppress_), None


def leave_mean_motion(run, a, rate, z, Jz, row):
    """the sensitivity where a segment ends at the zero of the guard `row`, as the run goes on from it in configuration a,
    one side of the switching: the motion changes there from the mean motion (rate) to the field of a, at a time with
    the gradient (row Jz) / (row rate) = (row J') / (row M_a z).  The crossing of the guard, taken with the field of a,
    and every time gradient read from it are then those of the mean motion"""
    gradient = crossing_time_gradient(row, rate, Jz)
    if gradient is None:
        run.jacobian_bad = True
        return Jz
    return apply_saltation(Jz, rate, a.M @ z, gradient)


def due_gradient(run, t_stop):
    """the time gradient of the delayed actions due at t_stop, None where they have none (a fixed time); marks the
    sensitivity where actions of different gradients are due together"""
    schedule = run.schedule
    due = [p_.gradient for p_ in schedule.pending if p_.t <= t_stop + schedule.width]
    if not any(g is not None and np.any(g) for g in due):
        return None
    if any(g is None or not np.array_equal(g, due[0]) for g in due) or schedule.edge_due(t_stop):
        run.jacobian_bad = True
        return None
    return due[0]


def slide_segment(run, seg):
    """propagate the sliding segment seg (enter_sliding), which replaces the alternation after its entry and the interval that
    opened there, to its exit, at most the next stop of the schedule; record it.
    All sides of a surface that holds stand for the same motion (the run
    resolves the instant and enters a new segment if the surfaces still hold), so the state alone chooses them, and one
    that returns after a period has the same bits: lam_i = 1 leaves surface i into its side B_i, a guard goes on from the
    first sides on which its function rises (it rises along their mean), every other surface is on its side A_i.  The
    surfaces' triggers are not suppressed at the exit; those of a surface left at lam_i = 0 / 1 are armed (a crossing
    that the next configuration's field starts at once fires at the exit instant).  A guard that ended the segment is the
    event there (located_event), after which the surfaces that still hold go on (resume_sliding)."""
    mode, surf, t = seg['mode'], seg['surf'], seg['t']
    blog = run.border_log
    while blog and (blog[-1][1 if blog[-1][0] == 'instant' else 2] > t or blog[-1][0] == 'piece' and blog[-1][2] == t):
        blog.pop()
    run.shift(run.z, seg['z'])
    t_stop = run.schedule.next_stop(t)
    # the sensitivity from the entry (through the saltation of the first crossing), not the chattering's
    tau, z_e, Jz, reason, flow, below = mode.propagate(seg['z'], max(t_stop - t, 0.0), seg['exits'], seg['Jz'])
    run.shift(run.z, z_e)
    if run.rec is not None:
        run.rec.sliding(mode, seg['configs'], t, t + tau, seg['z'], run.z, flow,
                        [tuple(run.sliding.name(f_) for f_ in sorted(s['group'])) for s in surf])
    b = 1 << reason[1] if reason is not None and reason[0] == 'lam1' else 0
    if reason is not None and reason[0] == 'guard':
        fid, row = seg['watched'][reason[1]], -seg['exits'][0][reason[1]]
        b = next((b_ for b_, c_ in enumerate(seg['configs']) if fid in c_.ev_row and np.array_equal(
            c_.Cev[c_.ev_row[fid]], row) and row @ (c_.M @ z_e) > 0.0), 0)
    a_x = seg['configs'][b]
    rate = seg['rate'] = mode.motion(z_e, seg['z'])
    if Jz is not None:
        if reason is not None and reason[0] == 'guard':
            Jz = leave_mean_motion(run, a_x, rate, z_e, Jz, -seg['exits'][0][reason[1]])
        elif reason is None:
            due = due_gradient(run, t_stop)
            if due is not None:
                Jz = apply_saltation(Jz, rate, a_x.M @ z_e, due)
        elif mode.grip_lost(z_e, seg['z']):
            run.jacobian_bad = True          # the field jumps where the switchings no longer move the surfaces
    armed = np.zeros(a_x.Cev.shape[0], bool)
    if reason is None:
        # the end of the interval (a scheduled instant): every surface sits on its threshold; armed, its trigger is
        # judged at the instant by the field after it (settle_sensed_gates: a guard on zero with its crossing due),
        # the Filippov decision of the instant, not after the arming band
        for s in surf:
            for fid in s['group']:
                r_ = a_x.ev_row.get(fid)
                if r_ is not None:
                    armed[r_] = True
    if reason is not None and reason[0] in ('lam0', 'lam1'):
        for fid in surf[reason[1]]['group']:
            r_ = a_x.ev_row.get(fid)
            if r_ is not None:
                armed[r_] = True
    below = {seg['watched'][j] for j in np.flatnonzero(below)}     # the guards that have been below their band
    for fid in below | ({seg['watched'][reason[1]]} if reason is not None and reason[0] == 'guard' else set()):
        r_ = a_x.ev_row.get(fid)
        if r_ is not None:
            armed[r_] = True
    run.suppress = seg['suppress'] - seg['pair_ids'] - below
    release_turned(run.suppress, a_x, z_e, run.read, rate)
    run.t, run.Jz, run.key, run.gv, run.carry = t + tau, Jz, seg['keys'][b], seg['gvs'][b].copy(), Carry(armed)
    run.context.update_scales(run.z)
    run.exit_guard = seg['watched'][reason[1]] if reason is not None and reason[0] == 'guard' else None
    left = reason[1] if reason is not None and reason[0] in ('lam0', 'lam1') else None
    run.sliding.carry(seg, left, run.t, run.z, run.key, run.gv)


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


def apply_state_actions(run, a, rows):
    """the actions of the guards `rows` of configuration a that crossed: the modes they change in the key returned, the gate
    writes of the triggers (in place) or their delayed actions.  Returns (the key, the gates before)"""
    context, gv = run.context, run.gv
    nsw, nd = context.net.nsw, context.net.nd
    newkey = list(run.key)
    gv_old = gv.copy()
    for i in rows:
        kind, el = a.ev_kind[i], a.ev_el[i]
        if kind == EV_DON:
            newkey[nsw + el] = 1
        elif kind == EV_DOFF or kind == EV_QOFF:
            newkey[nsw + el] = 0
        elif kind == EV_CQUP:
            newkey[nsw + nd + el] += 1
        elif kind == EV_CQDN:
            newkey[nsw + nd + el] -= 1
        elif kind in MODE_EVENTS:
            newkey[a.moff + el] = mode_target(a.ev_id[i])
        elif kind == EV_TRIG:
            trigger = context.triggers[el]
            at_section = run.section is not None and el == run.section and run.t > run.t0
            if at_section:
                run.hits += 1
                at_section = run.hits >= run.nsec      # period-nsec orbit: an intermediate section crossing before
            if trigger.delay > 0.0:
                gradient = None
                if run.Jz is not None:
                    gradient = crossing_time_gradient(a.Cev[i], run.flow(a), run.Jz)
                    if gradient is None:
                        run.jacobian_bad = True
                run.schedule.add(run.t, trigger.delay, trigger.gate, trigger.value, gradient)
            elif not at_section:
                gv[trigger.gate] = trigger.value
            if at_section:
                # autonomous period: stop at the Poincare section (zero delay: state
                # before the action, which the next period applies at its start; with a
                # delay the action is pending at the section)
                run.section_hit = (i, el)
    return newkey, gv_old


def project_event_transition(run, a, ev, rows, pair, newkey, gv_old, writes):
    """the configuration change of a state event ev in configuration a: newkey, the key with the modes its guards `rows`
    change; gv_old, the gates before the event; writes, the scheduled gate changes of the same instant (both in run.gv
    already); pair, the unrounded state.  The configuration is resolved and the sensed gates settle, the sensitivity passes
    the change, the state is projected onto the constraints of the new configuration.  Returns (its key, the triggers that
    fired by a jump of their input, the arming of the guards)"""
    context, z = run.context, run.z
    key, allowance = run.key, Allowance(a, (ev.zlo, z))
    candidate = context.scheduled_key(newkey, run.gv)
    if pair is None:
        # the Lie fields of the crossing's stiff candidates on the pair state of the crossing (its binary64 value
        # is this state to its rounding)
        key_new = run.resolve(candidate, field_z=ev.field_z, allowance=allowance)
    else:
        located = pair is ev.precise_z
        roots = {a.ev_el[i] for i in rows if a.ev_kind[i] in (EV_DON, EV_DOFF)}
        contact_key = a.key if located and len(rows) == 1 and rows[0] == ev.bracketed_guard else None
        key_new = run.resolve(candidate, precise_z=pair, roots=roots, contact_key=contact_key, precise_crossing=located,
                              allowance=allowance)
    # functions that cross at this event are actions of the event, not jumps of a sensed value
    armed = ev.armed & ~ev.crossed
    key_new, sensed, arm = settle_sensed_gates(run, a, key_new, run.gv, armed, run.schedule, run.logic, gv_start=gv_old,
                                               allowance=allowance)
    if any(context.triggers[el].delay > 0.0 for _, el, _ in sensed) and run.Jz is not None:
        run.jacobian_bad = True
    if key_new == key:
        return key_new, sensed, arm
    an = context.configuration(key_new)
    if run.Jz is not None and (writes or not field_continuous(a.M, an.M, z)):
        f_old, f_new = run.flow(a), run.flow(an)
        groups = []                   # (time gradient, guards) of the crossings, in the order they were realized
        for i in timing_guards(a, ev, rows, z):
            timing = crossing_time_gradient(a.Cev[i], f_old, run.Jz)
            if timing is None:
                run.jacobian_bad = True
                continue
            for other, members in groups:
                scale = np.maximum(np.abs(timing), np.abs(other))
                if np.all(np.abs(timing - other) <= math.sqrt(MACHINE_EPSILON) * scale):
                    members.append(i)
                    break
            else:
                groups.append((timing, [i]))
        if writes or len(groups) > 1:
            groups = join_equal_times(groups, np.maximum(np.abs(f_old), np.abs(f_new)), context.state_scale_vector())
        if writes or len(groups) > 1:
            steps = [(members, (), None) for _, members in groups] + write_steps(writes)
            if not any(timing.any() for timing, _ in groups) and not any(
                    gradient is None or np.any(gradient) for guards, _, gradient in steps if guards is None):
                pass                                            # everything at one fixed time
            elif any(guards is None and gradient is None for guards, _, gradient in steps):
                run.jacobian_bad = True                         # a write without a time gradient
            elif len(steps) == 1:
                run.Jz = apply_saltation(run.Jz, f_old, f_new, steps[0][2])
            else:
                run.Jz = record_composition(run, *compose_simultaneous(run, a, steps, (key, gv_old, armed), key_new, allowance))
        elif groups:
            run.Jz = apply_saltation(run.Jz, f_old, f_new, groups[0][0])
    enter_constraints(run, a, an, allowance)
    return key_new, sensed, arm


def enter_constraints(run, a, an, allowance):
    """the state arrives on the manifold of configuration a, just propagated, to the rounding of one step: that is checked,
    not repaired; the strict projection onto the constraints of configuration an follows"""
    if an.cons_x is not None:
        run.context.check_arrival(a, run.z)
        project_state(run, an, True, allowance)


def join_equal_times(groups, rate, scale):
    """the crossings (time gradient, guards) of an event with those of one time in one group; a fixed time has the
    gradient zero.  Two times are one where their gradients agree to sqrt(eps), or differ by a shift that, for a change of
    the start state by its scale (of a pending time by its own shift), moves the states at their largest rates (rate) by
    less than their rounding: guards that a sliding segment holds on zero up to a clock edge or a delayed action"""
    n = len(scale)
    ok = scale > 0.0
    speed = float(np.max(rate[:n][ok] / scale[ok])) if ok.any() else 0.0

    def nothing(shift):
        return (speed * float(np.abs(shift[:n]) @ scale) + float(np.sum(np.abs(shift[n:])))
                <= 4 * len(rate) * MACHINE_EPSILON)
    out = []
    for timing, members in groups:
        if nothing(timing):
            timing = np.zeros_like(timing)
        for other, joined in out:
            shift = timing - other
            shift[np.abs(shift) <= math.sqrt(MACHINE_EPSILON) * np.maximum(np.abs(timing), np.abs(other))] = 0.0
            if nothing(shift):
                joined.extend(members)
                break
        else:
            out.append((timing, list(members)))
    return out


def field_continuous(M_old, M_new, z):
    """the vector field does not jump at the transition state z: |M_new z - M_old z| within the rounding of the
    two products (4 N eps sum_j |M_ij z_j| each) in every component.  The saltation matrix of such a transition is
    the identity, I + (f_new - f_old) (c Jz) / (c f_old) with f_new = f_old, whatever the crossing rate c f_old: the
    trajectory does not bend there, so the transition time does not enter the derivative of the map (a diode
    turning off when its current, decaying towards zero, reaches the rounding level of the voltages it is the
    difference of; its crossing rate c f_old is then rounding as well, its sign and whether it is 0 arbitrary)."""
    az = np.abs(z)
    bound = (4 * z.size * MACHINE_EPSILON) * (np.abs(M_old) @ az + np.abs(M_new) @ az)
    return bool(np.all(np.abs(M_new @ z - M_old @ z) <= bound))


class _Unordered(Exception):
    """A step of a simultaneous transition whose order or time is not defined."""


def record_composition(run, Jz, status):
    if status == 'undefined':
        run.jacobian_bad = True
    elif status == 'one-sided':
        run.jacobian_nonsmooth = True
    return Jz


def compose_simultaneous(run, a, steps, start, target, allowance):
    """Sensitivity of simultaneous changes at one instant (storage state fixed), out of configuration a.

    steps: [(rows, writes, gradient)] in realized order, either a guard step (rows: crossing rows of 'a' with one
    common time, which follows the guard in the configuration the step leaves) or a write step (rows None; gate
    writes due at a time with the given gradient, zeros for a clock edge). Every order is composed over the
    subsets of steps, from start = (key, gates, arming) to the key target. An order is inadmissible where an intermediate
    configuration is singular or violates its own constraints at the state. Returns (Jz, status):
      'smooth'     every order is admissible, reaches 'target' and agrees to rounding; where no order is
                   admissible and every step is a write, the writes can only coincide: one flow change with their
                   mean time gradient (exact on the set of perturbations that keep their times equal);
      'one-sided'  every order is admissible and reaches 'target', but they disagree (the map is not
                   differentiable): the realized order;
      'undefined'  some order is inadmissible (its other side is not represented; the realized order is
                   returned), a step cannot be timed (tangent or absent guard, delayed sensed action, too many
                   steps), or an order misses the joint configuration."""
    Jz, count = run.Jz, len(steps)
    if count > SIMULTANEOUS_STEP_LIMIT:
        return Jz, 'undefined'
    full = (1 << count) - 1
    reached = {0: (*start, a, Jz, np.abs(Jz))}
    status = 'smooth'
    blocked = False
    for mask in sorted(range(full), key=lambda m: bin(m).count('1')):
        if mask not in reached:
            continue
        state = reached[mask]
        for s, step in enumerate(steps):
            bit = 1 << s
            if mask & bit:
                continue
            try:
                result = advance_step(run, a, step, state, target, allowance)
            except PWLError:
                blocked = True
                continue
            except _Unordered:
                return Jz, 'undefined'
            following = mask | bit
            known = reached.get(following)
            if known is None:
                reached[following] = result
            elif known[0] != result[0] or np.any(np.abs(known[4] - result[4])
                                                 > math.sqrt(MACHINE_EPSILON) * np.maximum(known[5], result[5])):
                status = 'one-sided'
    if full not in reached:
        if all(rows is None for rows, _, _ in steps):
            gradient = np.mean([gradient for _, _, gradient in steps], axis=0)
            return apply_saltation(Jz, run.flow(a), run.flow(run.context.configuration(target)), gradient), 'smooth'
        return Jz, 'undefined'
    key, _, _, _, J, _ = reached[full]
    if key != target:
        return Jz, 'undefined'
    return J, 'undefined' if blocked else status


def advance_step(run, a, step, state, target, allowance):
    """One step of a simultaneous transition: the configuration it reaches and the composed sensitivity."""
    context, triggers, net, z = run.context, run.context.triggers, run.context.net, run.z
    key, gv, armed, current, J, size = state
    rows, writes, gradient = step
    gv = gv.copy()
    candidate = list(key)
    if rows is not None:
        for i in rows:
            kind, el, _ = a.ev_id[i]
            if kind == EV_TRIG:
                if triggers[el].delay == 0.0:
                    gv[triggers[el].gate] = triggers[el].value
            elif kind != EV_IRR:
                position = (net.nsw + net.nd if kind in (EV_CQUP, EV_CQDN) else a.moff if kind in MODE_EVENTS else net.nsw) + el
                candidate[position] = target[position]
    for gate, value in writes:
        gv[gate] = value
    new = run.resolve(context.scheduled_key(candidate, gv), allowance=allowance)
    trial = Schedule()
    new, fired, armed = settle_sensed_gates(run, current, new, gv, armed, trial, None, allowance=allowance)
    if trial.pending:
        raise _Unordered('a delayed sensed action inside a simultaneous transition')
    if new == current.key:
        return new, gv, armed, current, J, size
    following = context.configuration(new)
    if new != target and constraints_violated(following, z):
        raise ConsistencyError('intermediate configuration violates its constraints')
    flow, flow_new = run.flow(current), run.flow(following)
    if rows is not None:
        row_index = current.ev_row.get(a.ev_id[rows[0]])
        if row_index is None:
            raise _Unordered('the guard of the step is not defined in this configuration')
        gradient = crossing_time_gradient(current.Cev[row_index], flow, J)
        if gradient is None:
            raise _Unordered('tangent guard')
    return (new, gv, armed, following, apply_saltation(J, flow, flow_new, gradient),
            size + np.abs(np.outer(flow - flow_new, gradient)))


def write_steps(writes):
    """Gate writes grouped by their time gradient: one step per independent time."""
    steps = []
    for gi, val, gradient in writes:
        for _, members, other in steps:
            if (gradient is None and other is None) or (
                    gradient is not None and other is not None and np.array_equal(gradient, other)):
                members.append((gi, val))
                break
        else:
            steps.append((None, [(gi, val)], gradient))
    return steps


def effective_writes(writes, gv):
    """Writes that change a gate (or share their gate with another write of the instant)."""
    targets = collections.Counter(gi for gi, _, _ in writes)
    return [w for w in writes if w[1] != gv[w[0]] or targets[w[0]] > 1]


def collect_due_gates(run):
    """apply the clock edges and delayed actions due at the time of the run to its gates (Schedule.take_gates, whose writes it
    returns); an action without a time gradient marks the sensitivity"""
    writes = run.schedule.take_gates(run.t, run.gv, run.fixed)
    if run.Jz is not None and any(gradient is None for _, _, gradient in writes):
        run.jacobian_bad = True
    return writes


def mark_jump_times(run, steps):
    """a jump of the state together with gate writes of different time gradients has no sensitivity"""
    if run.Jz is not None and len(steps) > 1 and any(np.any(g) for _, _, g in steps if g is not None):
        run.jacobian_bad = True


def _sliding_cycle(cycle, triggers, a):
    """whether a cycle of rounds of an instant [(key, triggers that fired and changed their gate)] is the alternation of
    zero-hysteresis comparator pairs: every round has such a trigger, none has a delay, and the partner of each (the
    trigger whose guard is the same function with the opposite sign, in configuration a) fires in the cycle too"""
    ids = [f_ for _, fs in cycle for f_ in fs]
    if not all(fs for _, fs in cycle) or len(ids) < 2 or any(triggers[f_[1]].delay > 0.0 for f_ in ids):
        return False
    for f_ in ids:
        r_ = a.ev_row.get(f_)
        if r_ is None or not any(g_ != f_ and g_ in a.ev_row and np.array_equal(a.Cev[a.ev_row[g_]], -a.Cev[r_])
                                 for g_ in ids):
            return False
    return True


def settle_sensed_gates(run, before, key, gv, armed, schedule, logic, delay_gradient=None, z_left=None, gv_left=None,
                        gv_start=None, allowance=NO_TRANSITION):
    """Resolve directed jumps of sensed outputs at a fixed storage state, that of the run.  gv, schedule: the gates and the
    actions ahead that the triggers and the logic network write (those of the run, or of a trial).

    z_left: the state before a scheduled jump of z itself (a source event: generator states re-anchored,
    the physical states projected); the left values are then the guards of 'before' at z_left and the jump is judged
    even when the configuration does not change (a guard on a stepping source crosses zero without any switch).

    armed: the arming of the guards of 'before' at the left limit from the
    propagation (None: no history, the rule of an interval start applies). A trigger fires when it is armed and its value in the new
    configuration is >= 0 while it is < 0 in the old one (a jump across zero; a crossing of the guard itself is
    a state event, not a jump), the crossing rule of a propagated trajectory; a value within the guard's zero band
    counts with the sign of its exact derivative. A guard of an intermediate
    configuration of a cascade at one instant arms when its value there is below its event tolerance.
    logic: the logic network, settled after the trigger writes of each round (LogicHook; None: no discrete layer).
    gv_start: the bits before the instant (the state it started from, for the comparators' re-read; default the bits at the
    call).  gv_left: the bits before the scheduled changes of the instant (its clock edges and delayed writes, already in
    gv): the first settlement of the logic network acts on them together with the comparators judged across the jump.
    allowance: that of the transition the instant makes (Allowance).
    Returns the key, the event ids of the triggers that fired and the arming of the guards of the
    configuration of the key (None where 'armed' was None and nothing changed)."""
    context, triggers, read, z, t = run.context, run.context.triggers, run.read, run.z, run.t
    fired = []
    visited = set()
    history = armed is not None
    key0 = before.key
    before0 = before
    gv0 = np.array(gv_start if gv_start is not None else (gv if gv_left is None else gv_left), copy=True)
    jumped = z_left is not None
    bits_in = gv_left is not None and not np.array_equal(gv_left, gv)
    if not triggers or (key == before.key and not jumped):
        if bits_in and logic is not None:
            # no guard to judge: the logic network acts on the scheduled bit changes of the instant
            gv_before = gv.copy()
            logic.settle(t, gv_left, gv, delay_gradient)
            if not np.array_equal(gv, gv_before):
                key = run.resolve(context.scheduled_key(key, gv), allowance=allowance)
                if triggers:
                    return settle_sensed_gates(run, before, key, gv, armed, schedule, logic, delay_gradient,
                                               allowance=allowance)
        return key, fired, armed
    comparators = logic is not None and bool(context.timing.discrete.comparators)
    zl = z if z_left is None else z_left
    reading = read(before, zl)
    left, tol_left, rates_left = reading.value, reading.tolerance, reading.rate
    if armed is None:
        armed = reading.point_arming()
    # a guard within its zero band is on the side of its exact derivative: one that lands on zero and leaves
    # downward is below zero (no crossing; a zero-hysteresis comparator whose input steps onto its threshold), and a
    # later jump of the same instant that lifts it fires
    below_left = reading.below()
    # a jump of z that lifts a guard sitting on zero crosses zero whatever its arming when the guard is not rising
    # (falling: an integrator reset by the comparator that just fired on it; stationary: a held register on its
    # threshold) or its trigger's gate does not hold the trigger's value yet (a rising guard on zero whose crossing
    # is still due: a duty register written at the carrier reset that ends its pulse)
    # Without a jump, a guard on zero that its propagation armed (it approached zero from below: history, not the
    # arming of a point) and whose trigger's gate does not hold the trigger's value yet has its crossing due at this
    # instant as well (a comparator reaching its threshold exactly at a clock edge).
    # A guard that rests on zero -- not moved by the jump beyond its tolerance and not rising after it -- crosses
    # nothing: the comparator keeps its bit (a zero-hysteresis comparator whose input sits on its threshold while an
    # unrelated source steps).
    zero = np.abs(left) <= tol_left
    moved = np.abs(before.Cev @ z - left) > tol_left if jumped else np.zeros(left.shape, dtype=bool)
    rates_right = before.CevM @ z if jumped else rates_left
    for event, i in before.ev_row.items():
        if event[0] == EV_TRIG and zero[i] and not below_left[i] and (jumped or (history and armed[i])):
            tr_ = triggers[event[1]]
            due = gv[tr_.gate] != tr_.value
            if (moved[i] and (rates_left[i] <= 0.0 or due)) or (due and rates_right[i] > 0.0):
                below_left[i] = True
    on_zero = (left >= -tol_left) & below_left if jumped else np.zeros(left.shape, dtype=bool)
    left = below_left
    first = jumped
    rounds = []        # (key, the triggers fired from it) of each round
    while first or key != before.key:
        first = False
        if key in visited:
            cycle = rounds[[k_ for k_, _ in rounds].index(key):]
            reading = read(context.configuration(key), z)
            rows = [reading.a.ev_row[f_] for _, fs in cycle for f_ in fs]
            reread = comparators and all(len(fs) == 1 for _, fs in cycle)
            on_zero_all = bool(np.all(np.abs(reading.value[rows]) <= reading.tolerance[rows]))
            if _sliding_cycle(cycle, triggers, before) and (reread or on_zero_all):
                # the configurations alternate through the triggers of zero-hysteresis comparator pairs only, their
                # functions on zero: each side's field drives the guard to the other side (attractive surfaces), the
                # instant continues a sliding motion.  It settles in the configuration the cycle closes on (reread: one
                # comparator whose input jumps with its own switching is judged below)
                armed = reading.clear_below()
                break
            names = ', '.join(sorted({triggers[el].name for _, actions in cycle for _, el, _ in actions}))
            raise ChatteringError('sensed gate changes cycle at t = %.12g s: %s' % (t, names))
        visited.add(key)
        rounds.append((key, []))
        after = context.configuration(key)
        gv_of_key = gv.copy()
        gv_before = gv_of_key if gv_left is None else gv_left
        gv_left = None
        reading = read(after, z)
        following, below = reading.clear_below(), reading.below()
        for event, i in before.ev_row.items():
            kind, el, _ = event
            if kind != EV_TRIG or not (armed[i] or on_zero[i]) or not left[i]:
                continue
            j = after.ev_row[event]
            if below[j]:
                following[j] = True
                continue
            following[j] = False
            trigger = triggers[el]
            fired.append(event)
            if trigger.delay > 0.0 or gv[trigger.gate] != trigger.value:
                rounds[-1][1].append(event)
            if trigger.delay > 0.0:
                schedule.add(t, trigger.delay, trigger.gate, trigger.value, delay_gradient)
            else:
                gv[trigger.gate] = trigger.value
        if logic is not None:
            logic.settle(t, gv_before, gv, delay_gradient)
        before, armed, left = after, following, below
        on_zero = np.zeros(len(below), dtype=bool)
        if np.array_equal(gv, gv_of_key):       # the gates the configuration stands for: settled
            break
        key = run.resolve(context.scheduled_key(key, gv), allowance=allowance)
    if comparators and (jumped or key != key0):
        # the comparators read their inputs in the configuration the instant settled on (event iteration on the
        # relations, as Modelica does): a switching that moves a comparator's own input across its threshold by a
        # jump (a comparator on the current of the switch it commands) changes its bit at this instant, and the
        # logic settles again, until the bits agree with their inputs.  Back at the state the instant started from,
        # no configuration of the instant is consistent: refused
        seen = {(key0, gv0.tobytes())}
        held0 = _comparator_reading(context, read(before0, zl), gv0)[0]
        while True:
            gv_b = gv.copy()
            changed = reread_comparators(context, read(context.configuration(key), z), gv, t, schedule,
                                         delay_gradient, (gv0, held0))
            if not changed:
                break
            fired.extend(changed)
            logic.settle(t, gv_b, gv, delay_gradient)
            key = run.resolve(context.scheduled_key(key, gv), allowance=allowance)
            state = (key, gv.tobytes())
            if state in seen:
                names = ', '.join(sorted(set(triggers[f_[1]].name.rsplit('.', 1)[0] for f_ in changed)))
                raise ChatteringError(
                    'inconsistent instant at t = %.12g s: the comparator %s reads an input that the switching it '
                    'commands moves across its threshold by a jump, and no configuration of the instant agrees with '
                    'its bit (an algebraic loop through the switching; with a delay the loop oscillates and its limit '
                    'depends on the delay): use a delay, hysteresis wider than the jump, or an input that does '
                    'not jump with the switching' % (t, names))
            seen.add(state)
            armed = read(context.configuration(key), z).clear_below()
    again = [f_ for f_ in fired if triggers[f_[1]].delay == 0.0 and gv[triggers[f_[1]].gate] != triggers[f_[1]].value]
    if len(fired) > 1 and again and armed is not None:
        # a trigger that fired at this instant and whose partner, the trigger of the opposite direction on the same
        # threshold, wrote its gate back, its function on zero and rising: the crossing is due again (a comparator held
        # on its threshold over the instant).  It fires as the next interval starts, where the run enters the sliding
        # segment.  A gate written back by anything else leaves the trigger as fired: once per crossing
        reading = read(context.configuration(key), z)
        armed = armed.copy()
        for f_ in again:
            r_ = reading.a.ev_row.get(f_)
            if r_ is not None and reading.rate[r_] > 0.0 and abs(reading.value[r_]) <= reading.tolerance[r_] and (
                    trigger_partner(reading.a, f_, z, read, triggers) in fired):
                armed[r_] = True
    return key, fired, armed


def _comparator_reading(context, reading, gv, schedule=None):
    """the comparator bits read from their inputs (a bit changes where its input contradicts it by more than the guard's
    event tolerance; one whose delayed write is still to come in the schedule stands): (bits, whether any changed)"""
    triggers = context.triggers
    margin = {e_[1]: float(reading.tolerance[i_]) for e_, i_ in reading.a.ev_row.items() if e_[0] == EV_TRIG}
    if schedule is not None:
        margin.update((i_, INF) for i_, tr in enumerate(triggers) if tr.delay > 0.0 and schedule.waits(tr.gate, tr.value))
    new = gv.copy()
    changed = context.timing.discrete.comparator_levels(triggers, reading.a, reading.z, new,
                                                        tol=lambda i_: margin.get(i_, 0.0))
    return new, changed


def reread_comparators(context, reading, gv, t, schedule, delay_gradient, start):
    """the comparator bits from their inputs, where an input contradicts its bit by more than
    the guard's event tolerance (a comparator on its threshold keeps its bit); start = (gv0, held0): the bits at the
    start of the instant and their reading there.  A comparator whose bit is still its starting one and whose input
    already contradicted it at the start is left to the propagation (a crossing of the flow inside its arming band);
    every other one is re-read.  A comparator without delay takes the level now, a delayed one gets its write
    scheduled (unless it is pending); returns the event ids of the triggers that act"""
    new, changed = _comparator_reading(context, reading, gv)
    if not changed:
        return []
    gv0, held0 = start
    out = []
    for k, bit in enumerate(context.timing.discrete.comparators):
        if new[bit] == gv[bit] or (gv[bit] == gv0[bit] and held0[bit] != gv0[bit]):
            continue
        idx = 2 * k if new[bit] == 1 else 2 * k + 1
        tr = context.triggers[idx]
        fid = (EV_TRIG, idx, 1 if tr.direction > 0 else -1)
        if tr.delay > 0.0:
            if schedule.waits(bit, new[bit]):
                continue
            schedule.add(t, tr.delay, bit, new[bit], delay_gradient)
        else:
            gv[bit] = new[bit]
        out.append(fid)
    return out


SOURCE_JUMP_REPORT_RTOL = 1e-12   # (diag) a constraint residual above this relative size at a source step is reported


def report_source_jump(run, a):
    """(diag) the energy of the constraints of configuration a that a jump of the inputs violates"""
    if a.cons_x is None:
        return
    v, scale = constraint_residual(a, run.z)
    if np.any(np.abs(v) > SOURCE_JUMP_REPORT_RTOL * (scale + 1e-300)):
        run.source_jumps.append((run.t, 0.5 * float(v @ v)))


def input_jump(run, a, z_left, armed, saltation=None, gradient=None, rec=None, record_jump=False, gv_left=None):
    """a jump of the input part of the state at a fixed instant (a source step, a register write), in configuration a, z_left
    the state before it: project the constraints of configuration a, re-resolve as an impulsive input, fire the armed
    triggers whose guards jumped across zero, enforce a new configuration's constraints.  armed: the arming of the guards of
    a at the left limit (None: no history); returns that of the guards of the new configuration.  saltation = (R f-, g):
    the jump happens at a time with gradient g (a register write at a crossing): Jz += (R f- - f+) g with R f-
    carried through the projections (the reset-map saltation).  gradient: that of the delayed actions the instant starts.
    gv_left: the bits before the scheduled bit changes of the instant (already in run.gv), settled by the logic network
    together with the comparators.  rec: what records the event."""
    context, key, allowance = run.context, run.key, Allowance(a)
    if saltation is not None:
        run.Jz = np.hstack([run.Jz, saltation[0][:, None]])
    gv_old = run.gv.copy() if gv_left is None else gv_left.copy()
    report_source_jump(run, a)
    project_state(run, a, False)
    # a source step is an impulsive input: the instantaneous solver decides the configuration including the jumps
    # it needs (an ideal pair carries its impulse forward), and the jump into the new configuration is reported like
    # the projection of the current one
    key_new = run.resolve(context.scheduled_key(key, run.gv), jump=True, allowance=allowance)
    key_new, sensed, armed = settle_sensed_gates(run, a, key_new, run.gv, armed, run.schedule, run.logic, gradient,
                                                 z_left=z_left, gv_left=gv_left, allowance=allowance)
    an = context.configuration(key_new)
    suppress_fired(run.suppress, sensed, armed, an)
    if key_new != key:
        report_source_jump(run, an)
        project_state(run, an, False)
    if saltation is not None:
        run.Jz = apply_saltation(run.Jz[:, :-1], run.Jz[:, -1], run.flow(an), saltation[1])
    if rec is not None and (key_new != key or sensed or not np.array_equal(run.gv, gv_old) or record_jump):
        rec.event(run.t, 'gate', a, key, key_new, run.z, gv_old, run.gv, [(k, e) for k, e, _ in sensed])
    run.key = key_new
    return armed


def instant_jumps(run, t):
    """whether the scheduled changes due at t jump the state: a source event that is a value step or a corner, or a clock edge
    / delayed write that clocks a sampled block"""
    schedule, disc = run.schedule, run.context.timing.discrete
    if schedule.source is not None and schedule.source.jump_due(t):
        return True
    return disc is not None and bool(disc.blocks) and bool(disc.clocked(run.gv, schedule.preview_gates(t, run.gv)))


def apply_instant(run, a, end):
    """the scheduled changes of an instant at the end of an interval in configuration a (end), applied together before any
    comparator or logic node acts on them:
    the source events (generator states re-anchored from the closed form; a pure re-anchor of a periodic law changes
    nothing else), the clock / schedule edges and delayed actions due, and the register writes of the
    sampled blocks those edges clock (every block reads z after the source events and before any write).  Then, once:
    the constraints of configuration a are projected (a capacitor across a stepping source: impulsive redistribution,
    energy in out['source_jumps']), the configuration is re-resolved, every armed trigger whose guard went across
    zero from the left limit of the instant to its right limit fires, and the logic network acts on the scheduled
    bit changes and the comparator changes together (a clock-set flip-flop with a comparator reset sees the
    comparator of the new carrier; a regular-sampled PWM sees the new carrier with the new duty, no pulse of zero
    width).  The writes of blocks clocked by logic outputs follow in later rounds (flush), each judged
    as its own jump.
    Jacobian: source events and clock edges have a fixed time; a delayed action carries its time gradient g: a
    configuration change adds (f- - f+) g, a register write at that time the reset-map saltation (R f- - f+) g.
    Returns (the time gradient of the instant, the arming of the guards of the resulting
    configuration, whether the flow continues unchanged)."""
    context, schedule, net = run.context, run.schedule, run.context.net
    z_left = run.z
    jump = False
    if schedule.source_due(run.t):
        run.z = run.z.copy()
        applied, jump = schedule.source.apply(run.t, run.z)
        generators = run.generator_rows()
        for k in applied:
            run.written(generators[k])
    gv_old = run.gv.copy()
    writes = collect_due_gates(run)
    bits = bool(np.any(run.gv != gv_old))
    steps = write_steps(effective_writes(writes, gv_old)) if bits else []
    gradient = steps[0][2] if len(steps) == 1 else None
    timed = run.Jz is not None and gradient is not None and bool(np.any(gradient))
    clocked = context.timing.discrete.clocked(gv_old, run.gv) if run.logic is not None and bits else []
    f_minus = None
    if clocked:
        if run.Jz is not None and gradient is None:
            run.jacobian_bad = True        # registers written at an instant without one time gradient
        mapped = run.write_registers(clocked, a, (run.flow(a),) if timed else ())
        f_minus = mapped[0] if timed else None
        jump = True
    if jump:
        if timed and f_minus is None:
            f_minus = run.flow(a)
        mark_jump_times(run, steps)
        armed = input_jump(run, a, z_left, end.armed, (f_minus, gradient) if timed else None, gradient if bits else None,
                           run.rec, record_jump=bool(clocked), gv_left=gv_old if bits else None)
        if clocked:
            run.logic.written(clocked)
        context.update_scales(run.z)
        return gradient, armed, False
    if not bits:
        return gradient, end.armed, True
    if run.logic is not None:
        run.logic.settle(run.t, gv_old, run.gv, gradient)
    key, allowance, decision = run.key, Allowance(a), {}
    state = unrounded(end.pair, run.z)
    if state is not None:
        # the current of a conducting pair of finite resistance is read from the state through its conductance:
        # at a gate edge after an extended interval it is decided on the unrounded state.  A blocking pair's
        # voltage left its threshold at a crossing located in binary64 time, an ideal pair's is held there by a
        # constraint projected in binary64: both keep the banded verdicts of the binary64 state.
        decision = dict(precise_z=state, banded=[j for j in range(net.nd) if not key[net.nsw + j] or not net.d_ni[j]])
    try:
        key_new = run.resolve(context.scheduled_key(key, run.gv), allowance=allowance, **decision)
    except SingularConfigError as err:
        # the configuration the edges of this instant need is singular: the message names the instant
        raise SingularConfigError('%s (at the gate edges at t = %.12g)' % (err, run.t)) from None
    key_new, sensed, armed = settle_sensed_gates(run, a, key_new, run.gv, end.armed, schedule, run.logic, gradient,
                                                 allowance=allowance)
    an = context.configuration(key_new)
    suppress_fired(run.suppress, sensed, armed, an)
    if key_new != key:
        if run.Jz is not None and not any(g is None for _, _, g in steps):
            if len(steps) > 1:
                run.Jz = record_composition(run, *compose_simultaneous(run, a, steps, (key, gv_old, end.armed), key_new,
                                                                       allowance))
            elif np.any(gradient):
                run.Jz = apply_saltation(run.Jz, run.flow(a), run.flow(an), gradient)
        enter_constraints(run, a, an, allowance)
    if run.rec is not None:
        run.rec.event(run.t, 'gate', a, key, key_new, run.z, gv_old, run.gv, [(k, e) for k, e, _ in sensed])
    run.key = key_new
    return gradient, armed, False


def project_section_crossing(run, a, row):
    """the sensitivity of the state at the section, the zero of guard `row` of configuration a, at the time it is reached; the
    times of the pending actions relative to the section (Poincare state)"""
    if run.Jz is None:
        return
    flow = run.flow(a)
    gradient = crossing_time_gradient(a.Cev[row], flow, run.Jz)
    if gradient is None:
        run.jacobian_bad = True
        return
    run.Jz = apply_saltation(run.Jz, flow, 0.0, gradient)
    run.schedule.pending = [p if p.gradient is None else p._replace(gradient=p.gradient - gradient)
                            for p in run.schedule.pending]


def count_crossing_labels(run, a, ev):
    """the guards of configuration a that crossed at the event ev (their rows, returned) enter the counts of the run; a
    trigger fires once per crossing of its function: it is suppressed until it comes back (release_turned)"""
    rows = np.flatnonzero(ev.crossed)
    run.suppress.update(a.ev_id[i] for i in rows if a.ev_kind[i] in (EV_IRR, EV_TRIG))
    labels = [(EVENT_NAMES[a.ev_kind[i]], run.context.event_name(a.ev_kind[i], a.ev_el[i])) for i in rows]
    run.cluster.recent.append(labels)
    run.cluster.counts.update(labels)
    return rows
