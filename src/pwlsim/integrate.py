import collections
import math
import numpy as np
import time
import warnings
from .constants import (
    EV_CQDN, EV_CQUP, EV_DOFF, EV_DON, EV_IRR, EV_QOFF, EV_TRIG, EVENT_NAMES,
)
from .segments import MODE_EVENTS, mode_target
from .constants import (INF, MACHINE_EPSILON, CIRCUIT_SCALE_FLOOR, UNARMED_THRESHOLD_FACTOR, EVENT_RELATIVE_TOLERANCE,
                        STIFFNESS_WARNING_THRESHOLD, MODE_CONTENT_MARGIN, MODE_TIER_COST)
from .errors import (
    ChatteringError, ConsistencyError, EventDensityError, InputError, PWLError,
    SingularConfigError,
)
from .events import _Event, first_crossing, event_tolerance, unresolved_contacts, scan_stiff_guards
from .precise import pair_minus, pair_state
from .events import _constraint_inconsistent as constraint_inconsistent
from .kernels import dyadic_bits
from . import validate as _V
from .record import Recorder

BOUNDARY_RTOL = 1e-12            # of the period: a scheduled change this near the end of a run belongs to the next run
SIMULTANEOUS_STEP_LIMIT = 10     # steps of one simultaneous transition composed over all orders (2^steps subsets)
OBSERVED_STEPS = 64              # base steps of an interval without guards that StateScales observes one by one


class IntervalState:
    """Crossing bracket, arming result and tolerance cap of the current interval.  armed_in: the arming of the
    guards carried into the next interval from the instant it starts at (the previous interval's end arming through
    the instant's jumps; None: no history, the arming of a point)."""
    armed_at_end: object
    armed_in = None
    same_flow = False
    continued = False      # the interval continues the previous one in the same configuration without an instant
    bracket = None
    left_rounding = 0.0         # cons_rounding of the configuration a transition leaves (jump_allowance)
    event_cap = None
    precise_start = None
    precise_end = None

    def __init__(self, resolution):
        self.resolution = resolution


class RunState:
    """Precise propagation increment, Jacobian validity and start diagnostics. jacobian_bad: the sensitivity
    is not defined (tangent guard, unknown action time); jacobian_nonsmooth: simultaneous transitions whose
    orders disagree (the map has a kink where their times coincide), the sensitivity is the one-sided one of the
    realized order -- exact on that side, used by Newton as it is (information only)."""
    jacobian_bad: bool
    jacobian_nonsmooth = False
    start_jumps: list
    start_projections: list
    start_energy: list
    increments = None
    busy = False
    density_abort = None
    register_rounding = None    # per state: rounding bound of the register writes of the run
    source_jumps = ()           # [(t, J)] constraint projections at source steps of the current run
    border_log = None           # a list: the run records its intervals / events / instants (periodic.border_candidates)


class StateScales:
    """Trajectory scale observations and masks for the current compiled network.

    maximum: per state, the largest |x_i| over the start of the run, the ends of its intervals, the states after its
    jumps and the base steps passed inside the intervals: all of them where the configuration has guards, else those of
    observed_steps.  The same states count on both backends, with and without a record.  update_scales forms the class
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

    def track(self, Z):
        """take one state or the rows of states Z ([x; ...]) into the running maximum"""
        x = np.abs(Z[..., :len(self.maximum)])
        np.maximum(self.maximum, x if x.ndim == 1 else x.max(axis=0, initial=0.0), out=self.maximum)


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


class IntervalOperations:
    __slots__ = ('bisection_levels', 'chunk_limit', 'bands', 'violations', 'observe_current',
                 'knees', 'interior_maximum', 'bisect')

    def __init__(self, bisection_levels, chunk_limit, bands, violations, observe_current, knees,
                 interior_maximum, bisect):
        self.bisection_levels = bisection_levels
        self.chunk_limit = chunk_limit
        self.bands = bands
        self.violations = violations
        self.observe_current = observe_current
        self.knees = knees
        self.interior_maximum = interior_maximum
        self.bisect = bisect


class RunOperations:
    __slots__ = ('configuration', 'dynamics', 'gates_at', 'edges_inside', 'initial_key', 'scheduled_key',
                 'source_vector', 'start', 'update_scales', 'interval', 'project', 'check_arrival', 'resolve',
                 'event_name', 'edges_at', 'anchor', 'state_scales', 'coarse', 'switch_gates')

    def __init__(self, configuration, dynamics, gates_at, edges_inside, initial_key, scheduled_key,
                 source_vector, start, update_scales, interval, project, check_arrival, resolve, event_name,
                 edges_at=None, anchor=None, state_scales=None, coarse=None, switch_gates=()):
        self.switch_gates = switch_gates      # the gate of every switch, in the order of the key
        # (a, d, z, span) -> (s, d_coarse or None): the grid after the modes that set the base step decayed
        # (Simulator._coarse_grid, choose_stride); None: the base grid throughout
        self.coarse = coarse
        self.edges_at = edges_at
        self.state_scales = state_scales      # () -> the run's state scale vector (state_scale_vector)
        self.anchor = anchor
        self.configuration = configuration
        self.dynamics = dynamics
        self.gates_at = gates_at
        self.edges_inside = edges_inside
        self.initial_key = initial_key
        self.scheduled_key = scheduled_key
        self.source_vector = source_vector
        self.start = start
        self.update_scales = update_scales
        self.interval = interval
        self.project = project
        self.check_arrival = check_arrival
        self.resolve = resolve
        self.event_name = event_name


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


def scheduled_key(nsw, switch_gates, key, gv):
    k = list(key)
    if nsw:
        k[:nsw] = [int(v) for v in gv[switch_gates]]
    return k


def initial_key(nsw, nd, ncq, charge_indices, charge_segment, scheduled, z, gv, nmode=0):
    key = [0] * (nsw + nd + ncq + nmode)
    for c in range(ncq):
        key[nsw + nd + c] = charge_segment(c, z[charge_indices[c]])
    return scheduled(key, gv)


def project_state(n, run_state, jump_allowance, loop_tolerance, describe_key,
        projection, a, z, Jz, strict, t=None):
    """enforce the algebraic constraints of configuration a (cut-sets / loops reduced by
    _reduce) on z (and on the sensitivity Jz).  strict: a violation beyond rounding means
    that the configuration change would need a state jump -> SingularConfigError."""
    if projection is None:
        return z, Jz
    Cx, Cu, projector, names, kinds = projection
    x = z[:n]
    u = z[n:]
    v = Cx @ x + Cu @ u
    if strict:
        allow, sc = jump_allowance(a, x, u)
        if np.any(np.abs(v) > allow) and loop_tolerance > 0:
            # a capacitor-loop constraint violated by rounding only (relative <= loop_jump_rtol,
            # e.g. 1.5e-8 at a CQ segment change in a loop of junction capacitances): projected (charge
            # redistribution of relative energy <= loop_jump_rtol^2) instead of raising; cut-sets stay strict
            rel = np.abs(v) / (sc + 1e-300)
            lp = np.array([k_ == 'loop' for k_ in kinds], dtype=bool)
            ok_ = (np.abs(v) <= allow) | (lp & (rel <= loop_tolerance))
            if np.all(ok_):
                allow = np.maximum(allow, np.abs(v))
        if np.any(np.abs(v) > allow):
            i = int(np.argmax(np.abs(v) / allow))
            raise SingularConfigError(
                'configuration [%s] at t = %s requires a state jump: %s constraint on %s is '
                'violated (jump energy %.3g J, relative %.2e) -- an inductor current would be '
                'interrupted or capacitors with different voltages connected without '
                'resistance; add resistance (finite roff / nonzero ron / ESR)'
                % (describe_key(a.key), t,
                   {'loop': 'capacitor-loop', 'cut': 'inductor cut-set'}.get(
                       kinds[i], 'loop / cut-set'),
                   names[i], 0.5 * v[i] ** 2, abs(v[i]) / (sc[i] + 1e-300)))
    if np.any(v != 0.0):
        z = z.copy()
        d1 = projector @ v
        d2 = projector @ (Cx @ (x - d1) + Cu @ u)   # second pass: rounding level
        dproj = -(d1 + d2)
        z[:n] = x + dproj
        if run_state.increments is not None:
            run_state.increments[:n] += dproj
    if Jz is not None:
        Jz = Jz.copy()
        Jz[:n] = Jz[:n] - projector @ (Cx @ Jz[:n])
    return z, Jz


def strict_jump_ok(n, jump_allowance, loop_tolerance, projection, a, z):
    """whether the constraints of configuration a can be enforced at z by the strict projection of a configuration
    change (project_state with strict=True) without raising: the violation within the jump allowance, or a
    capacitor-loop violation within loop_tolerance (relative).  The instantaneous solver uses it to tell a
    configuration that needs a state jump (not admissible during a run) from one whose constraints hold to rounding."""
    if projection is None:
        return True
    Cx, Cu, projector, names, kinds = projection
    x = z[:n]
    u = z[n:]
    v = np.abs(Cx @ x + Cu @ u)
    allow, sc = jump_allowance(a, x, u)
    if not np.any(v > allow):
        return True
    if loop_tolerance > 0:
        lp = np.array([k_ == 'loop' for k_ in kinds], dtype=bool)
        return bool(np.all((v <= allow) | (lp & (v / (sc + 1e-300) <= loop_tolerance))))
    return False


def check_arrival(n, stats, constraint_rows, a, z, Jz):
    """check, do not repair: the residual of the constraints of configuration a (the one just
    propagated) on the state that arrives at a configuration change.  The propagators of a configuration are
    those of its minimal coordinates (config.py, kernels.project_propagator), so this residual is the rounding of
    the last step only; it is recorded relative to its rounding scale |C'||x| + |c'||u| (stats['drift_max'], a
    report) and the state is left as it is."""
    Cx, Cu = constraint_rows
    v = Cx @ z[:n] + Cu @ z[n:]
    if v.size:
        sc = np.abs(Cx) @ np.abs(z[:n]) + np.abs(Cu) @ np.abs(z[n:]) + 1e-300
        r = float(np.max(np.abs(v) / sc))
        if r > stats.get('drift_max', 0.0):
            stats['drift_max'] = r
    return z, Jz


def jump_allowance(n, maximum, viq, bracket, energy_scales, kind_scales, constraint_rows, x, u, rounding=0.0):
    """allowed violation of the constraints of configuration a without a state jump, and their
    scale.  The constraint rows are energy-normalized (|v|^2 / 2 = energy of the jump); scale:
    running maxima of the involved states over the run plus the sources, with an absolute floor
    at _FLOOR of the circuit voltage / current / charge scale (states near zero), the change
    of the constraint function across the bracket of the event that caused the configuration
    change (event-location tolerance, e.g. a CQ breakpoint swept within ps by a hard turn-on), and
    the rounding of the constraint rows (rounding: the relative rounding of this configuration's rows plus that of the
    rows of the configuration a transition leaves, config cons_rounding): the state arrives on the manifold of the
    rows it was propagated with, so a loop or cut-set both configurations hold shows the difference of their two
    roundings, up to the sum times the scale (a stiff configuration's null basis is computed to its dimension times eps
    times its condition: 2e-6 of the scale on a rectifier with 1e7 ohm off-diodes on coupled windings)"""
    Cx, Cu = constraint_rows
    xm = np.maximum(np.abs(x), maximum) if maximum is not None else np.abs(x)
    xm = np.maximum(xm, energy_scales())
    sc = np.abs(Cx) @ xm + np.abs(Cu) @ np.abs(u)
    allow = 1e-8 * sc + 1e-300
    if viq is not None:
        allow = allow + CIRCUIT_SCALE_FLOOR * (np.abs(Cx) @ kind_scales())
    br = bracket
    if br is not None:
        allow = allow + 2.0 * np.abs(Cx @ (br[1][:n] - br[0][:n]))
    if rounding:
        allow = allow + rounding * sc
    return allow, sc


def state_scale_vector(n, maximum, viq, energy_scales, kind_scales):
    """natural per-state scale: running maximum of the state, at least the magnitude holding
    the stored-energy scale (states not yet excited) and _FLOOR of the circuit scale"""
    s = maximum.copy() if maximum is not None else np.zeros(n)
    s = np.maximum(s, energy_scales())
    if viq is not None:
        s = np.maximum(s, CIRCUIT_SCALE_FLOOR * kind_scales())
    return s


def energy_scale_vector(n, weights, energy):
    """per-state magnitude that would hold the stored-energy scale of the run,
    sqrt(2 E / w_i) (0 for states without an energy weight)"""
    w = weights
    E = energy
    out = np.zeros(n)
    if E > 0.0:
        m = w > 0
        out[m] = np.sqrt(2.0 * E / w[m])
    return out


def kind_scale_vector(n, viq, masks, signal=0.0):
    """per-state circuit scale (V for capacitor voltages, A for inductor currents, C for
    charges) from the running scales of the run"""
    out = np.zeros(n)
    if viq is None:
        return out                       # no run yet: no class scales (StateScales::kind_scale_vector)
    for mask, scale in zip(masks, (viq[0], viq[1], viq[2], signal)):
        out[mask] = scale
    return out


def update_scales(n, scales, weights, min_inductance, max_capacitance, z):
    """circuit voltage / current / charge scales: max |V sources|, |C voltages| (V), max
    |I sources|, |L currents| (A), max |charge states| (C) seen in the run, and the stored-
    energy scale E = sum 1/2 w_i xmax_i^2.  The current (charge) scale is at least the
    current of the smallest inductor (charge of the largest capacitance) holding E, so that
    states which are still near zero (start-up from rest) get a physical scale."""
    scales.track(z)
    xm = scales.maximum
    k = scales.kind_masks
    u = np.abs(z[n:])
    V = max(xm[k[0]].max() if k[0].any() else 0.0, u[scales.voltage_sources].max() if scales.voltage_sources.any() else 0.0)
    I = max(xm[k[1]].max() if k[1].any() else 0.0, u[scales.current_sources].max() if scales.current_sources.any() else 0.0)
    Q = xm[k[2]].max() if k[2].any() else 0.0
    E = 0.5 * float(weights @ (xm * xm))
    if E > 0.0:
        if min_inductance > 0.0:
            I = max(I, math.sqrt(2.0 * E / min_inductance))
        if max_capacitance > 0.0:
            Q = max(Q, math.sqrt(2.0 * E * max_capacitance))
    if I == 0.0 and V > 0.0:
        I = V * 1e-3
    if V == 0.0 and I > 0.0:
        V = I * 1e3
    scales.viq = np.array([V, I, Q, 0.0])
    scales.energy = E
    scales.signal = float(xm[k[3]].max()) if k[3].any() else 0.0


def consistent_start(n, nsw, nd, diodes, run_state, stats, lookup, try_lookup, resolve, violations,
        project, allow_jump, jump_loss, update, z, key, Jz):
    """the configuration at the start state is the instantaneous solver's decision, jumps included (the caller
    sets the resolution policy to allow them): the solver enters a configuration whose loop / cut-set constraints the
    start state violates only where the ideal pairs carry their impulses forward.  This projects the state onto the
    constraints of the chosen configuration (impulsive charge / flux redistribution) and re-solves at the projected
    state until the configuration is stable.  A jump into a configuration the solver entered by changing pair modes is
    reported in start_jumps (the pairs, resistive energy |C'x + c'u|^2 / 2), a jump of the ordinary start projection
    (no pair changed) in start_projections (the constraint); both in start_energy with the diode threshold loss
    V_F dQ (transient: info['start_jumps'] and a warning)."""
    run_state.start_jumps = []
    run_state.start_projections = []           # jumps of the ordinary start projection
    run_state.start_energy = []         # (element(s), resistive J, diode threshold J, total J)
    key_in = tuple(key)
    key = resolve(z, key)
    a0 = lookup(key)
    if a0.cons_x is not None:
        x_b = z[:n].copy()
        v0 = a0.cons_x @ z[:n] + a0.cons_u @ z[n:]
        allow0, _ = allow_jump(a0, z[:n], z[n:])
        big = np.abs(v0) > allow0
        lbl = None
        if big.any():
            i_ = int(np.argmax(np.abs(v0) / allow0))
            lbl = '%s %s' % ({'loop': 'capacitor-loop', 'cut': 'inductor cut-set'}.get(
                a0.cons_kind[i_], 'constraint'), a0.cons_names[i_])
            key_j = a0.key
        e_res = 0.0
        for _it in range(40):
            vv = a0.cons_x @ z[:n] + a0.cons_u @ z[n:]
            e_res += 0.5 * float(vv @ vv)
            z, Jz = project(a0, z, Jz, False)
            k2 = resolve(z, key)
            if k2 == key:
                break
            key = k2
            a0 = lookup(key)
            if a0.cons_x is None:
                break
        if lbl is not None:
            try:
                e_vf = jump_loss(key_j, x_b, z[:n])[0]
            except Exception:            # noqa: BLE001 -- a report, never a failure
                e_vf = float('nan')
            changed = [diodes[j].name for j in range(nd) if key_j[nsw + j] != key_in[nsw + j]]
            if changed:
                name = ', '.join(changed)
                run_state.start_jumps.append((name, e_res))
                run_state.start_energy.append((name, e_res, e_vf, e_res + e_vf))
            else:
                run_state.start_projections.append((lbl, e_res))
                run_state.start_energy.append((lbl, e_res, e_vf, e_res + e_vf))
        update(z)
    if run_state.start_jumps:
        stats['start_jumps'] = stats.get('start_jumps', 0) + 1
    return z, key, Jz


def run_with_increment(run_state, propagate, *args, **kw):
    """simulate from t0 to t1 (see _run_core); keeps the increment accumulator of an
    enclosing run intact."""
    dprev = run_state.increments
    try:
        return propagate(*args, **kw)
    finally:
        run_state.increments = dprev


def event_element_name(diodes, capacitors, triggers, kind, el, blocks=()):
    if kind in (EV_DON, EV_DOFF, EV_QOFF, EV_IRR):
        return diodes[el].name
    if kind in (EV_CQUP, EV_CQDN):
        return capacitors[el].name
    if kind in MODE_EVENTS:
        return blocks[el].name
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


def point_arming(kinds, g, tolerance, scale, derivatives, z):
    """Arming of guards at a point without propagation history: below the event tolerance, or, for a
    trigger, resolved below zero (beyond rounding) and rising (a restart near the root)."""
    armed = g < -tolerance
    close_trigger = (kinds == EV_TRIG) & ~armed & (g < -(4 * z.size * MACHINE_EPSILON) * scale)
    if close_trigger.any():
        armed |= close_trigger & (derivatives @ z > 0.0)
    return armed


def opening_arming(a, z, carried, floor):
    """the arming of the guards of configuration a where an interval opens at z: that of a point, and the triggers that
    the arming handed in (carried) holds armed below zero or rising"""
    g, scale = a.Cev @ z, a.Cabs @ np.abs(z)
    tolerance = event_tolerance(scale, floor(a), None)
    armed = point_arming(a.ev_kind, g, tolerance, scale, a.CevM, z)
    if carried is not None:
        armed |= carried & (a.ev_kind == EV_TRIG) & ((g < -tolerance) | (a.CevM @ z > 0.0))
    return armed


def located_event(a, z, guard, carried, floor):
    """the state event at z of a guard whose zero a sliding segment ended on, None where configuration a has no such
    guard"""
    row = a.ev_row.get(guard)
    if row is None:
        return None
    crossed = np.zeros(a.Cev.shape[0], dtype=bool)
    crossed[row] = True
    return _Event(z.copy(), crossed, z.copy(), opening_arming(a, z, carried, floor) | crossed, np.zeros_like(z))


def tier_cost_steps(n, N, nev):
    """The cost of a configuration's decay tiers in base steps of its interval (C++ tier_cost_steps): their Schur form
    with Schur vectors, reordering and coarse-step criterion, MODE_TIER_COST n^3 / 2 multiply-adds, against a base
    step's (n + 3 n_ev) N (the state rows, the guard rows, their scales and derivative rows).  An interval no longer
    than that does not consider a coarser grid: even a coarse grid from its start saves fewer steps."""
    return 0.5 * MODE_TIER_COST * float(n) ** 3 / (float(n + 3 * nev) * float(N))


def guard_tolerances(scales, knees, a, S):
    """The event tolerances of configuration a's guards from their summed absolute terms S: (floor, knees, tolerance)
    with the absolute floors, the near-ideal knees (knees(a) while the run tracks near-ideal diodes, else None) and
    event_tolerance of them -- the one definition of the event search of an interval (propagate_interval) and of its
    grid (choose_stride) (C++ guard_tolerances)."""
    floor = (CIRCUIT_SCALE_FLOOR * scales.viq[a.ev_sk]) if scales.viq is not None else np.zeros(a.Cev.shape[0])
    cap = knees(a) if scales.diode_maximum is not None else None
    return floor, cap, event_tolerance(S, floor, cap)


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
    guards' event tolerances at z, guard_tolerances): (s, j, error), the base grid for s and the grid of 2^j base steps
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


def propagate_interval(n, options, scales, interval_state, stats, ops,
        a, d, t_a, z_a, t_b, Jz, rec, suppress=None, base=None):
    """propagate configuration 'a' from (t_a, z_a) to t_b or to the first state event.
    Returns (t_end, z_end, Jz, event or None, dz) with dz = z_end - z_a accumulated from the
    exact increments of the sub-steps (precise also for slow states); interval_state.armed_at_end =
    arming status at the end.  base: the configuration's base propagator when d is a coarser grid of it (the
    recorder's piece belongs to the base propagator)."""
    T_int = t_b - t_a
    interval_state.armed_at_end = None
    precise_start, interval_state.precise_start = interval_state.precise_start, None
    carried, interval_state.armed_in = interval_state.armed_in, None
    same_flow, interval_state.same_flow = interval_state.same_flow, False
    continued, interval_state.continued = interval_state.continued, False
    if T_int <= 0.0:
        # no time passes: the arming handed in is the arming at the end (a segment that ends at a scheduled instant
        # hands its surfaces' guards armed to the instant)
        interval_state.armed_at_end = carried
        return t_a, z_a, Jz, None, np.zeros_like(z_a)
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
    trajectory = None
    if d.precise is not None:
        start = precise_start if precise_start is not None and np.array_equal(precise_start[0], z_a) else z_a
        trajectory = d.precise.trajectory(start)
    if nev:
        CevT = Cev.T
        CabsT = Cabs.T
        CevMT = derivatives.T
        g = trajectory.observe(trajectory.opening)[0] if trajectory is not None else Cev @ z_a
        # current scale of the near-ideal diodes: on-state currents at the standard grid
        # points (a conduction of at least one step h; turn-on cascades within a step keep the
        # classic tolerances)
        dtr = scales.diode_maximum is not None and len(current_rows) > 0
        S0_ = (trajectory.flow.guard_abs @ np.abs(trajectory.opening[0]) if trajectory is not None
               else Cabs @ np.abs(z_a))
        tolc, evcap, t0_ = guard_tolerances(scales, ops.knees, a, S0_)
        interval_state.event_cap = evcap
        armed = point_arming(kinds, g, t0_, S0_, derivatives, z_a)
        if carried is not None and len(carried) == nev:
            # A re-anchor of a smooth source does not re-decide the diode
            # modes. As for triggers, an armed guard in the zero band must
            # still be approaching its crossing to remain armed.
            carry = kinds == EV_TRIG
            if same_flow:
                carry |= (kinds == EV_DON) | (kinds == EV_DOFF)
            if continued:
                # the same flow continued on a coarser grid: the arming at the end of the previous grid holds
                armed |= carried
            else:
                armed |= carried & carry & ((g < -t0_) | (derivatives @ z_a > 0.0))
        if evcap is not None and np.any(t0_ < EVENT_RELATIVE_TOLERANCE * S0_ + tolc):
            stats['near_ideal'] = stats.get('near_ideal', 0) + 1
        above = g > UNARMED_THRESHOLD_FACTOR * t0_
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
            ev, path, armed, Jz, ksteps, z_end, dz_end, interval_state.precise_end = scan_stiff_guards(
                trajectory, a, d, z_a, K, rem, armed, supp, tolc, evcap, options, scales, ops, grid, Jz, n, dtr)
        else:
            # ---- dyadic scan of the first step (stiff transients right after a change)
            if options.scan:
                ev, path, armed = scan_initial_dyadics(ops, a, d, z_a, zero, reverse_levels, armed, ev, path,
                    hump, (T_int, h, L, Lb), (CevT, CabsT, CevMT), (tolc, evcap, supp))
            if ev is None and K:
                ev, path, armed, Jz, ksteps, zk, dk = scan_standard_steps(ops, a, d, options, scales, grid, Jz,
                    ksteps, ev, path, armed, (z_a, zero), (K, h, Lb, n), (Cev, Cabs, derivatives, CevT, CabsT, CevMT),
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
        interval_state.armed_at_end = ev.armed if ev is not None else armed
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
        interval_state.precise_end = state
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
            rec.piece(a, d, t_a, t_end, z_a, z_end, Zg, ksteps, path, base=d if base is None else base,
                      continued=continued)
        else:
            rec.piece(a, d, t_a, t_end, z_a, z_end, Zg, ksteps, path,
                      precise_start=trajectory.start, precise_end=interval_state.precise_end)
    return t_end, z_end, Jz, ev, dz_end


def run_core(layout, timing, triggers, options, scales, run_state, interval_state, stats, ops,
        x0, t0, t1, key0=None, jac=False, rec=None, gv0=None, section=None, pending0=None, suppress0=None, nsec=1):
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
    holds already."""
    n, nsw, nd, N, kinds, element_kinds, source_names, detector_mask, state_names, describe, moff = layout
    if section is None:
        check_edge_density(timing, options, t0, t1)
    z, gv, edges, key = prepare_run_start(ops, x0, t0, t1, key0, gv0, section, n, N, state_names)
    sources = timing.sources
    if sources is not None:
        # generator states from the closed form at t0 (anchored: not unknowns, not taken from x0)
        sources.anchor_into(z, t0, timing.tolerance)
    initialize_run_scales(scales, options, z, ops, n, nd, kinds, element_kinds, source_names, detector_mask)
    p0 = list(pending0 or [])
    np0 = len(p0)
    if jac:
        Jz = np.zeros((N, n + np0))
        Jz[:n, :n] = np.eye(n)
        if sources is not None:
            for off_, g_ in sources.entries:
                Jz[off_:off_ + g_.dim] = 0.0           # d w / d x0 = 0
    else:
        Jz = None
    run_state.source_jumps = []
    run_state.register_rounding = np.zeros(n)
    run_state.increments = None
    pending = []
    for k_, (tp_, gi_, val_) in enumerate(p0):
        dtd_ = None
        if jac:
            dtd_ = np.zeros(n + np0)
            dtd_[n + k_] = 1.0
        pending.append((float(tp_), int(gi_), int(val_), dtd_))
    pending.sort(key=lambda p: p[0])
    dlog = [(t0, float(p_[0])) for p_ in pending]   # (fired, due) of every delayed action
    continued = key0 is not None and section is None
    # a start from given gates (gv0) at a source knot: the knot's jump is an instant of this run (the
    # previous run ended at its left limit), its trigger crossings are judged from the generators' left limits
    z_left0 = None
    if gv0 is not None and not continued:
        z_left0 = left_sources(timing, z, t0)
    def guard_floor(c):
        # absolute floor of the event tolerance of the guards of configuration c (as in propagate_interval)
        return CIRCUIT_SCALE_FLOOR * scales.viq[c.ev_sk] if scales.viq is not None else np.zeros(len(c.ev_sk))

    disc = timing.discrete
    logic = None
    if disc is not None:
        def logic(t_, prev_, gv_, pending_, dlog_, grad_):
            disc.settle(t_, prev_, gv_, pending_, dlog_, grad_, deferred, withdrawn)
        logic.disc = disc
        deferred = []
        withdrawn = []            # pending actions cancelled by inertial nodes at the current instant
    fixed = np.zeros(n + np0) if jac else None      # the time gradient of a fixed instant
    start = None
    if continued:
        if disc is not None and gv0 is None:
            gv = left_limit_bits(disc, ops, triggers, key, z, gv, t0)[1]
        start = StartInstant(ops, timing, triggers, key0, z, gv, t0, Jz, pending, dlog, guard_floor, logic, run_state,
                             fixed)
        gv = start.gates_after
        if disc is not None and not start.jump:
            logic(t0, start.gv, gv, pending, dlog, start.gradient)
        key = tuple(ops.scheduled_key(start.key, gv))
        if start.timed:
            # the field before an action due at t0, carried through the projections of the start (the reset-map
            # saltation of input_jump)
            Jz = np.hstack([Jz, (start.configuration.M @ z)[:, None]])
    elif disc is not None:
        # the discrete layer at t0: the scheduled edges at t0 act at the start of the run (start-inclusive: x0
        # holds the registers at t0-); a fresh start builds its left limit first (left_limit_bits); the edges at t0
        # then propagate through the logic network as at any instant
        if gv0 is None:
            prev, gv = left_limit_bits(disc, ops, triggers, key, z, gv, t0)
        else:
            if disc.comparators and section is None:
                key = correct_comparators(ops, triggers, key, z if z_left0 is None else z_left0, gv, t0, pending, dlog,
                                          guard_floor, logic, fixed)
            if z_left0 is not None:
                # given gates at a source knot: the comparators take the knot's jump and the logic network
                # settles before the edges at t0 act
                key = settle_sensed_gates(
                    ops, ops.configuration(key), key, gv, z, t0, triggers, pending, dlog, (None, guard_floor),
                    delay_gradient=np.zeros(n + np0) if jac else None, z_left=z_left0,
                    logic=logic)[0]
                z_left0 = None
            prev = gv.copy()
            for gi_, v_ in ops.edges_at(t0):
                prev[gi_] = 1 - v_
        disc.settle(t0, prev, gv, pending, dlog, np.zeros(n + np0) if jac else None, deferred, withdrawn)
        key = tuple(ops.scheduled_key(key, gv))
    z, key, Jz = ops.start(z, key, Jz, section is None)     # a section start is a located crossing: not exact
    a0 = ops.configuration(key)
    x_start = z[:n].copy()
    # the state is carried as z_start + (sum of the exact increments of all sub-steps and
    # projections): x(t1) - x(t0) is then accurate to the rounding of the increments, not
    # of the states (slow output capacitors: Floquet multiplier 1 - T/tau)
    z_start = z.copy()
    run_state.increments = np.zeros_like(z)
    run_state.jacobian_bad = False
    run_state.jacobian_nonsmooth = False
    interval_state.armed_in = None
    interval_state.same_flow = False
    interval_state.continued = False
    interval_state.precise_start = None
    t = t0
    ie = 0
    suppress = set(suppress0) if suppress0 else set()
    start_armed = None          # the arming a settlement of guards at t0 leaves (start_transition, input_jump, flush)
    tol_t = timing.tolerance
    opening = None if rec is None or not continued else EventBuffer()
    if start is not None and start.changed:
        if triggers:
            suppress.update(standing_above(start.configuration, start.z, guard_floor))
        interval_state.left_rounding = start.rounding
        try:
            key, z, Jz, start_armed = start_transition(ops, t0, start, key, z, z_start, Jz, gv, run_state, triggers,
                                                       pending, dlog, guard_floor, suppress, opening, n, logic, disc,
                                                       deferred if disc is not None else None)
        finally:
            interval_state.left_rounding = 0.0

    if disc is not None:
        def flush(t_, key_, z_, Jz_, rec_, dtau, armed_=None):
            # the register writes of the blocks clocked at t_ (deferred by the settlements of the instant);
            # armed_: the arming of the guards of configuration key_ at this instant (None: no history)
            while deferred:
                blocks_ = list(deferred)
                deferred.clear()
                a_ = ops.configuration(key_)
                corr = Jz_ is not None and dtau is not None and bool(np.any(dtau))
                z_left = z_
                z_, Jz_, mapped = disc.write(blocks_, a_, z_, Jz_, (a_.M @ z_,) if corr else (),
                                             run_state.register_rounding)
                ri_ = disc.reg_index
                run_state.increments[ri_] = z_[ri_] - z_start[ri_]
                key_, z_, Jz_, armed_ = input_jump(ops, t_, key_, z_, z_left, Jz_, gv, a_, run_state, triggers,
                                                   pending, dlog, (armed_, guard_floor), suppress, rec_, n,
                                                   logic=logic, saltation=(mapped[0], dtau) if corr else None,
                                                   delay_gradient=dtau, record_jump=True)
                ops.update_scales(z_)
            return key_, z_, Jz_, armed_

        if deferred and start is not None:
            if Jz is not None and start.gradient is None:
                run_state.jacobian_bad = True
            key, z, Jz, start_armed = flush(t0, key, z, Jz, opening, start.gradient, start_armed)
        elif deferred:
            key, z, Jz, start_armed = flush(t0, key, z, Jz, None, None)
    if z_left0 is not None:
        zl_ = z.copy()
        for off_, g_ in sources.entries:
            zl_[off_:off_ + g_.dim] = z_left0[off_:off_ + g_.dim]
        key, z, Jz, start_armed = input_jump(ops, t0, key, z, zl_, Jz, gv, a0, run_state, triggers, pending, dlog,
                                             (None, guard_floor), suppress, None, n,
                                             delay_gradient=np.zeros(n + np0) if jac else None)
    if disc is not None and gv0 is None and not continued:
        # a fresh start: the comparators read their inputs after the start's register writes (the configuration
        # follows their bits)
        prev = gv.copy()
        if disc.comparator_levels(triggers, ops.configuration(key), z, gv):
            disc.settle(t0, prev, gv, pending, dlog, np.zeros(n + np0) if jac else None, deferred, withdrawn)
            key, z, Jz, start_armed = input_jump(ops, t0, key, z, z, Jz, gv, ops.configuration(key), run_state,
                                                 triggers, pending, dlog, (None, guard_floor), suppress, None, n,
                                                 logic=logic, delay_gradient=np.zeros(n + np0) if jac else None)
            if deferred:
                key, z, Jz, start_armed = flush(t0, key, z, Jz, None, None, start_armed)
    if start_armed is not None:
        # the first interval arms its guards as at any point, and those the settlement left with their crossing due
        a_ = ops.configuration(key)
        scale_ = a_.Cabs @ np.abs(z)
        interval_state.armed_in = start_armed | point_arming(
            a_.ev_kind, a_.Cev @ z, event_tolerance(scale_, guard_floor(a_), None), scale_, a_.CevM, z)
    suppress_start = frozenset()
    if suppress0:
        # read at the left limit of a continued run, as the run before it reads its own set at its end
        suppress_start = (stated_suppression(suppress0, ops.configuration(key), z, guard_floor) if start is None else
                          stated_suppression(suppress0, start.configuration, start.z_given, guard_floor))
    if triggers:
        suppress.update(standing_above(ops.configuration(key), z, guard_floor))
    if rec is not None:
        rec.begin(t0, t1, z, key, gv)
        if opening is not None:
            opening.replay(rec)
    if run_state.density_abort is not None:
        raise run_state.density_abort
    n_ev = 0
    ev_count = collections.Counter()      # (kind, element) -> events of this run (EventDensityError)
    n_per_run = max(1.0, (t1 - t0) / timing.period) if timing.period > 0 else 1.0
    ev_lim = options.max_events_period * n_per_run if options.max_events_period else INF
    same = 0           # events in the current cluster (consecutive events <= 4 tol_t apart)
    rep = 0            # events of the cluster that re-entered a configuration of the cluster
    visited = {}       # configuration (key, gates) -> entries within the cluster
    t_last = -INF
    t_first = -INF     # first event time of the cluster and its number of distinct event times
    n_times = 0
    recent = []
    sliding = SlidingWatch(lambda a_, z_: event_tolerance(a_.Cabs @ np.abs(z_), guard_floor(a_), None),
                           lambda f_: triggers[f_[1]].name, tol_t, triggers)
    still_mask = np.array([k_ != 'G' for k_ in kinds], dtype=bool)
    # the merged event stream of the time-varying sources (an event within tol_t of a gate edge / pending action
    # is applied at that instant)
    src = sources.cursor(t0, tol_t) if (sources is not None and sources.active) else None
    sec_hit = None
    stiff = 0.0         # largest propagation error estimate per base step of the configurations propagated
    error_rate = 0.0    # largest rounding rate of the configurations propagated (stiffness_span): binary64 tables lose
                        # up to eps |lambda|max per unit time along a conserved quantity (the doubling chain), tables
                        # from the exact stamps their error per base step over h
    nhit = 0            # firings of the section trigger (the run stops at the nsec-th)
    pattern = []        # the configurations of the run in the order visited (switching pattern)
    exit_guard = None   # the guard on whose zero the segment before ended
    idle = 0            # rounds of the loop since the time moved on that were no event
    # the changes scheduled at the end of the run (gate edges, source knots, delayed actions) are the start of the next
    # one, whatever the rounding of the two times
    t_own = t1 if section is not None else t1 - BOUNDARY_RTOL * timing.period
    stats['n_runs'] += 1

    while True:
        t_stop = t1
        if ie < len(edges) and edges[ie][0] < t_stop:
            t_stop = edges[ie][0]
        if pending and pending[0][0] < min(t_stop, t_own):
            t_stop = max(pending[0][0], t)
        if src is not None:
            ts_ = src.next_time
            # A run end is not a scheduled action. A knot strictly inside
            # the requested span must start its interval before that end.
            if ts_ < min(t_stop, t_own) and (t_stop == t1 or ts_ < t_stop - tol_t):
                t_stop = max(ts_, t)
        a = ops.configuration(key)
        d = ops.dynamics(a)
        stiff = max(stiff, d.error)
        error_rate = max(error_rate, d.error / d.h if d.physical is not None else MACHINE_EPSILON * d.rho)
        if rec is not None and options.rec_steps_max:
            # bound the step states held by a recorded interval (a long event-free stretch with an
            # oscillation-limited step); the split is an ordinary interval end without a configuration change
            t_cap = t + options.rec_steps_max * d.h
            if t_cap < t_stop:
                t_stop = t_cap
        # a trigger that fired stays suppressed while its function keeps rising (the
        # same crossing continues, e.g. a tank voltage still falling after the turn-on it
        # triggered); it is released when the function re-arms below zero, or stands back at zero without rising
        # (at the start or at the end of an interval: a later rise is a new crossing, e.g. the sliding mode of a
        # zero-hysteresis comparator)
        release_turned(suppress, a, z, guard_floor)
        if ops.anchor is not None:
            # the held values of the configuration's modes (segments.anchor): the increment carries the move, and
            # the constraints of the configuration follow it (a capacitor on a block output)
            za, Jz = ops.anchor(a, z, Jz)
            if za is not z:
                run_state.increments += za - z
                z = za
                interval_state.precise_start = None
                if a.cons_x is not None:
                    z, Jz = ops.project(a, z, Jz, False, t)
        blog = run_state.border_log
        ev = None if exit_guard is None else located_event(a, z, exit_guard, interval_state.armed_in, guard_floor)
        exit_guard, located = None, ev is not None
        if blog is not None and Jz is not None and not located:
            # the border test's record of the orbit (periodic.border_candidates): every interval's configuration,
            # start, sensitivity and the absolute floor of its guards' event tolerances
            blog.append(('piece', a, t, z.copy(), Jz.copy(), guard_floor(a)))
        # the grid of the interval: the base grid, or from the time the oscillatory modes that set the base step have
        # decayed below the guards' event tolerances the grid of 2^j base steps (choose_stride; C++ run_core).  A
        # recorded interval on two grids is one piece (its base part continued on the coarse grid).
        d_next, t_part, d_base = None, t_stop, d
        if ops.coarse is not None and t_stop - t > 2.0 * d.h and not located:
            s_split, coarse = ops.coarse(a, d, z, t_stop - t)
            if coarse is not None:
                stiff = max(stiff, coarse.error)
                if s_split > 0.0:
                    # the base part a whole number of base steps: its end rounded up so that no remainder of nearly
                    # a step is left to the dyadic levels
                    t_part, d_next = t + s_split, coarse
                    while t_part - t < s_split:
                        t_part = math.nextafter(t_part, math.inf)
                else:
                    d = coarse
        if located:
            interval_state.armed_at_end, interval_state.armed_in = ev.armed, None
            endpoint = interval_state.precise_start = None
        while not located:
            start = z
            t_in = t
            interval_state.precise_end = None
            t, z, Jz, ev, dz = ops.interval(a, d, t, z, t_part, Jz, rec, suppress, d_base)
            if t > t_in and (not pattern or pattern[-1] != tuple(key)):
                pattern.append(tuple(key))     # configurations with a dwell (not the passage of a cascade)
            endpoint = ev.precise_z if ev is not None else interval_state.precise_end
            interval_state.precise_start = endpoint
            if endpoint is None:
                run_state.increments += dz
                z = z_start + run_state.increments
            else:
                z = endpoint[0].copy()
                # the increment from the run's start state, read from the pair endpoint before rounding
                run_state.increments[:] = pair_minus(endpoint, pair_state(z_start))[0]
            ops.update_scales(z)
            if suppress and interval_state.armed_at_end is not None:
                # functions that re-armed are not suppressed
                suppress = set(f for f in suppress
                               if not (f in a.ev_row and interval_state.armed_at_end[a.ev_row[f]]))
                release_turned(suppress, a, z, guard_floor)
            if ev is not None or d_next is None or t < t_part:
                break
            # the same flow continues on the coarser grid with the arming at the end of the base grid
            interval_state.armed_in = interval_state.armed_at_end
            interval_state.continued = True
            d, d_next, t_part = d_next, None, t_stop
        if ev is not None and not located:
            for contact in unresolved_contacts(a, ev, start, min(d.h, t_stop - t), ops.state_scales):
                ev.crossed[contact] = False
                suppress.add(a.ev_id[contact])
                if blog is not None and Jz is not None:
                    # a tangent contact of a guard with zero: a border of the period map at the orbit
                    blog.append(('contact', a, t, z.copy(), Jz.copy(), [int(contact)]))
            if not ev.crossed.any() and t < t_stop:
                idle = idle + 1 if t == t_in else 0
                if idle > options.max_cascade:
                    raise ChatteringError('the run does not leave t = %.12g s: the search of %s finds no crossing guard '
                                          'again and again' % (t, describe(key)))
                continue
            if not ev.crossed.any():
                ev = None
        if ev is not None and t_stop < t1 and t_stop - t <= tol_t and instant_jumps(
                t_stop, tol_t, src, edges, ie, gv, pending, disc):
            # a guard that reaches zero at a scheduled instant whose changes jump z (a source step, a register
            # write) is judged across that instant, from its left limit to its right limit (apply_instant), not as a
            # state event before it: a sawtooth carrier that reaches a held duty of 1 at its reset ends no pulse
            ev = None
        if (ev is not None and t == t1 and section is None and ops.edges_at(t)
                and all(a.ev_kind[i] in (EV_DON, EV_DOFF) for i in np.flatnonzero(ev.crossed))):
            # A passive diode transition coincident with the next run's
            # opening gate edge is resolved with that edge by ops.start.
            ev = None
        if ev is not None:
            # ------------------------------------------------ state event(s)
            n_ev += 1
            key_pre, Jz_pre, z_pre, t_pre = tuple(key), (None if Jz is None else Jz.copy()), z.copy(), t
            if blog is not None and Jz is not None:
                blog.append(('event', a, t, z.copy(), Jz.copy(), [int(i_) for i_ in np.flatnonzero(ev.crossed)]))
            if t - t_last <= 4.0 * tol_t:
                same += 1
                if t != t_last:
                    n_times += 1
            else:
                same = 0
                rep = 0
                visited = {}
                recent = []
                t_first = t
                n_times = 1
            t_last = t
            idx, kinds, els = count_crossing_labels(ev, a, suppress, recent, ev_count, ops)
            # the stillness of an alternation is judged on the states the switching drives, each against its state
            # scale; the generator states of the time sources move with time alone (scale 0: not judged)
            sc_sl = np.where(still_mask, ops.state_scales(), 0.0)
            gv_pre = gv.copy()
            check_event_limits(n_ev, ev_lim, n_per_run, options, run_state, ev_count, t0, t1, same, t, recent,
                describe, key, cluster_kind(n_times, t - t_first, tol_t), sliding.reason)
            if src is not None and src.next_time <= t + tol_t:
                # a state event at a source corner (a knot due within tol_t whose re-anchoring leaves every guard
                # value of the configuration unchanged to rounding: the law's derivative changes, its value does not):
                # the generators take their right-limit law first, so that the instantaneous solver's derivative
                # ladder decides with the law that follows the corner.  A value step keeps its order (the source event
                # follows with its projection and trigger jump crossing).
                z_r = z.copy()
                sources.anchor_into(z_r, t, tol_t)
                if not np.array_equal(z_r, z) and np.all(np.abs(a.Cev @ (z_r - z)) <= 1e-12 * (a.Cabs @ np.abs(z))):
                    z = z_r
                    if endpoint is not None:
                        endpoint = endpoint.copy()
                        for off_, g_ in sources.entries:
                            ids = slice(off_, off_ + g_.dim)
                            endpoint[0, ids] = z[ids]
                            endpoint[1, ids] = 0.0
                        interval_state.precise_start = endpoint
                    for off_, g_ in sources.entries:
                        run_state.increments[off_:off_ + g_.dim] = z[off_:off_ + g_.dim] - z_start[off_:off_ + g_.dim]
            newkey, gv_old, nhit, sec_hit = apply_state_actions(triggers, gv, pending, dlog, run_state, Jz, a,
                z, nhit, sec_hit, (key, nsw, nd), (idx, kinds, els), (section, nsec, t, t0))
            if sec_hit is not None:
                Jz, pending = project_section_crossing(Jz, a, sec_hit, z, pending, run_state)
                tr_sec = triggers[sec_hit[1]]
                if tr_sec.delay <= 0.0:
                    # the section's own action belongs to the section instant: its gate write and, with a discrete
                    # layer, the settlement of the logic network and the register writes it clocks (an integrator
                    # reset by the section comparator); the projected state carries the section's time dependence,
                    # so the writes and the actions they schedule have no further time gradient
                    gv_sec = gv.copy()
                    gv[tr_sec.gate] = tr_sec.value
                    if disc is not None:
                        disc.settle(t, gv_sec, gv, pending, dlog,
                                    np.zeros(Jz.shape[1]) if Jz is not None else None, deferred, withdrawn)
                        if deferred:
                            key, z, Jz, _ = flush(t, key, z, Jz, rec, None)
                break
            # Solve all actions at this timestamp in one configuration. An
            # intermediate configuration has no time to carry storage current.
            writes = []
            if (ie < len(edges) and edges[ie][0] <= t + tol_t) or (pending and pending[0][0] <= t + tol_t):
                gv_state = gv.copy()
                ie = collect_due_gates(t, tol_t, edges, ie, gv, pending, Jz, run_state, writes)
                writes = effective_writes(writes, gv_state)
            joint = bool(writes)
            dtau_ev = None
            if disc is not None:
                if Jz is not None:
                    dtau_ev = event_time_gradient(a, ev, idx, z, Jz)
                disc.settle(t, gv_old, gv, pending, dlog, dtau_ev, deferred, withdrawn)
            key_new, z, Jz, sensed, arm = project_event_transition(
                ops, interval_state, run_state, a, ev, idx, z, Jz, t,
                (key, newkey, gv, gv_old, triggers, pending, dlog, nsw, nd, guard_floor, writes), logic)
            # chattering guard: cycling between configurations at one instant (a zero-
            # hysteresis comparator, inconsistent devices).  Monotone cascades through
            # distinct configurations (fast C_oss relaxations through dense CQ breakpoints)
            # do not count.
            ck_ = (key_new, gv.tobytes())
            cnt_ = visited.get(ck_, 0)
            visited[ck_] = cnt_ + 1
            if cnt_:
                rep += 1
                if rep > options.max_same:
                    raise ChatteringError(
                        'chattering at t = %.12g s: %d events at one instant, %d of them '
                        're-entering a configuration already visited at that instant, last '
                        'ones %s [%s]%s' % (t, same + 1, rep, recent[-6:],
                                            describe(key), cluster_kind(n_times, t - t_first, tol_t)))
            suppress_fired(suppress, sensed, arm, ops.configuration(key_new))
            if rec is not None:
                rec.event(t, 'gate' if joint else 'state', a, key, key_new, z, gv_old, gv,
                          [*zip(kinds.tolist(), els.tolist()), *((k, e) for k, e, _ in sensed)])
            key = key_new
            if disc is not None and deferred:
                if Jz is not None and dtau_ev is None:
                    run_state.jacobian_bad = True          # sampling at an instant without a defined time
                key, z, Jz, arm = flush(t, key, z, Jz, rec, dtau_ev, arm)
            interval_state.armed_in = arm
            if interval_state.precise_start is not None and not np.array_equal(z, endpoint[0]):
                interval_state.precise_start = None
            held, seg = sliding.held(t), None
            sliding.push(dict(key_before=key_pre, key_after=tuple(key), gv_before=gv_pre, gv=gv.copy(),
                              suppress=set(suppress),
                              ids=one_crossing(a, idx, z_pre, sliding.tolerance),
                              Jz=Jz_pre, z=z_pre, t=t_pre), a, sc_sl, n)
            if sliding.ready():
                # the segment starts at the first crossing of the alternations (the located state on the surfaces;
                # the reversals after it are the chattering of the ideal loops within the event resolution)
                seg, why = enter_sliding(ops, sliding, Jz, n, sc_sl, sliding.tolerance, timing.period)
                if seg is None:
                    sliding.reason = why
            elif held:
                seg = resume_sliding(ops, sliding, held, dict(key=tuple(key), gv=gv.copy(), z=z.copy(), Jz=Jz, t=t,
                                                              suppress=set(suppress)),
                                     triggers, pending, logic, n, sc_sl, sliding.tolerance, timing.period)
            if seg is not None:
                # the segment replaces the alternation after its entry and the interval that opened there
                while blog and (blog[-1][1 if blog[-1][0] == 'instant' else 2] > seg['t'] or
                                blog[-1][0] == 'piece' and blog[-1][2] == seg['t']):
                    blog.pop()
                interval_state.precise_start = None
                run_state.increments += seg['z'] - z
                z, t = z_start + run_state.increments, seg['t']
                t_stop_ = t1
                if ie < len(edges) and edges[ie][0] < t_stop_:
                    t_stop_ = edges[ie][0]
                if pending and pending[0][0] < min(t_stop_, t_own):
                    t_stop_ = max(pending[0][0], t)
                if src is not None and src.next_time < min(t_stop_, t_own):
                    t_stop_ = max(src.next_time, t)
                t, z, Jz, key, gv_slide, suppress, interval_state.armed_in = slide_segment(
                    seg, t, t_stop_, z, Jz, z_start, run_state, rec, ops, guard_floor,
                    lambda f_: triggers[f_[1]].name,
                    lambda: due_gradient(pending, edges, ie, t_stop_, tol_t, run_state))
                gv[:] = gv_slide
                exit_guard = seg['ended_by']
                sliding.carry(seg, seg['left'], t, z, key, gv)
            continue
        # ---------------------------------------------------- reached t_stop
        if blog is not None:
            blog.append(('instant', t))
        if t >= t1:
            break
        # the scheduled changes of the instant (source events, edges, delayed actions, the register writes they
        # clock) together; the arming of the guards is carried through the later jumps of the instant (writes of
        # blocks clocked by logic outputs): a guard that a jump left on zero, falling, still crosses at a later one
        interval_state.left_rounding = a.cons_rounding     # the jump allowance of the configurations of the instant
        try:
            ie, key, z, Jz, dtau_w, arm_end, same_flow = apply_instant(
                ops, t, tol_t, src, z_start, edges, ie, gv, pending, a, key, z, Jz, run_state, rec, triggers, dlog,
                (interval_state.armed_at_end, guard_floor), suppress, n, disc, deferred if disc is not None else None,
                logic, None if interval_state.precise_start is None else
                (interval_state.precise_start, nsw, nd, detector_mask))
        finally:
            interval_state.left_rounding = 0.0
        if disc is not None and deferred:
            if Jz is not None and dtau_w is None:
                run_state.jacobian_bad = True
            key, z, Jz, arm_end = flush(t, key, z, Jz, rec, dtau_w, arm_end)
        if endpoint is not None and not np.array_equal(z, endpoint[0]):
            interval_state.precise_start = None
        interval_state.armed_in = arm_end
        interval_state.same_flow = same_flow
        sliding.instant(t, z, ops.configuration(key))
    if sources is not None and sources.active:
        # the generators end the run at their closed-form right limit at t: a step of a source at the
        # run end (e.g. a pulse edge at the orbit boundary) then gives w(t0 + T_orb) = W(t0) exactly, the period residual
        # of the anchored states is rounding.  Only the generator states: the step's projection, resolution and trigger
        # crossing belong to the next run (it starts with the same anchor), as the gate edges at t1 do.
        z = z.copy()
        sources.anchor_into(z, t, tol_t)
        for off_, g_ in sources.entries:
            run_state.increments[off_:off_ + g_.dim] = z[off_:off_ + g_.dim] - z_start[off_:off_ + g_.dim]
    pending = [(max(tp_, t), gi_, val_, dtd_) for tp_, gi_, val_, dtd_ in pending]      # none is due before the end
    stats['n_events'] += n_ev
    stats['t_simulated'] = stats.get('t_simulated', 0.0) + (t - t0)
    # no projection of the final state onto its own configuration: the propagators keep it on the
    # constraint manifold
    out = dict(z=z, x=z[:n].copy(), key=key, gv=gv, Jz=Jz, t=t, n_ev=n_ev, pending=pending,
               section_hit=sec_hit, x_start=x_start, key_start=a0.key,
               dx=run_state.increments[:n].copy(), jac_bad=run_state.jacobian_bad,
               jac_nonsmooth=run_state.jacobian_nonsmooth,
               suppress=stated_suppression(suppress, ops.configuration(key), z, guard_floor), delayed=dlog,
               suppress_start=suppress_start,
               start_jumps=list(run_state.start_jumps) + list(run_state.start_projections),
               start_jump_energy=list(run_state.start_energy), stiffness=stiff,
               # the largest rounding rate of the arithmetic used over the span of the run: the accumulated rounding
               # scale of the run
               stiffness_span=error_rate * abs(t - t0),
               pattern=tuple(pattern), source_jumps=list(run_state.source_jumps),
               register_rounding=run_state.register_rounding.copy())
    if rec is not None:
        rec.end(t, z, key)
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
                                    [lv[i - 1]] + hp, ab2, Lb, supp, tolc,
                                    z0=z_a, dz_lo=dZs[i - 1], dz_hi=dzs_, cap=cap)
        elif k >= 0:
            if k == 0:
                ev, path = ops.bisect(a, d, z_a, [], lv[0], Zs[0], [lv[0]], ab, Lb,
                                        supp, tolc, z0=z_a, dz_lo=zero,
                                        dz_hi=dZs[0])
            else:
                ev, path = ops.bisect(a, d, Zs[k - 1], [lv[k - 1]], lv[k - 1], Zs[k],
                                        [lv[k]], ab, Lb, supp, tolc, z0=z_a,
                                        dz_lo=dZs[k - 1], dz_hi=dZs[k])
        else:
            armed = ab
    return ev, path, armed


def scan_standard_steps(ops, a, d, options, scales, grid, Jz, ksteps, ev, path, armed, origin, window,
        guards, bands, monitoring):
    z_a, zero = origin
    K, h, Lb, n = window
    Cev, Cabs, derivatives, CevT, CabsT, CevMT = guards
    tolc, evcap, supp = bands
    dtr, hump, nev = monitoring
    # ---- standard steps, vectorized in chunks (the chunk grows up to _chunk_limit in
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
                # tangent-line bound with the factor-2 margin of _hump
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
                ev, path = ops.bisect(a, d, z_lo, [], 0, zs_, hp, ab2, Lb, supp, tolc,
                                        z0=z_a, dz_lo=dz_lo, dz_hi=dzs_, cap=cap)
            else:
                ev, path = ops.bisect(a, d, z_lo, [], 0, Z[kev], [0], ab2, Lb, supp,
                                        tolc, z0=z_a, dz_lo=dz_lo, dz_hi=dk + inc[kev])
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
                                        Lb, supp, tolc, z0=z_a, dz_lo=dp,
                                        dz_hi=dzs_, cap=cap), None
        if cr.any():
            return ops.bisect(a, d, zp, pth, l, zn, pth + [l], armed, Lb, supp,
                                tolc, z0=z_a, dz_lo=dp, dz_hi=dn), None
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


def left_limit_bits(disc, ops, triggers, key, z, gv, t0):
    """(prev, gv0) of a fresh start at t0 with the gate vector gv of the schedule and the clocks at t0+: prev, the
    left limit (the bits before the edges at t0, their combinational outputs, the comparator levels at z in the
    configuration of those bits, the outputs again), and gv0, gv with the comparator levels and logic outputs of
    that left limit (the gate vector a run settles from: its edges at t0 propagate from prev)"""
    prev = np.array(gv, dtype=np.int8)
    for gi_, v_ in ops.edges_at(t0):
        prev[gi_] = 1 - v_
    disc.fresh_start(prev)
    if disc.comparator_levels(triggers, ops.configuration(tuple(ops.scheduled_key(key, prev))), z, prev):
        disc.fresh_start(prev)
    out = np.array(gv, dtype=np.int8)
    for b_ in disc.comparators:
        out[b_] = prev[b_]
    for nd_ in disc.nodes:
        for o_ in nd_.outs:
            out[o_] = prev[o_]
    return prev, out


def start_gates(ops, timing, triggers, x0, t0, gv0, n, N, state_names):
    """the gate vector a solve starts from at t0 with the state x0: from the schedule and clock bits at t0+ (gv0
    None: a fresh start) or from gv0 (the bits of an earlier orbit, sequential states kept), the left-limit
    comparator levels and combinational outputs of left_limit_bits; its runs settle the edges at t0 from there"""
    z, gv, _, key = prepare_run_start(ops, x0, t0, t0, None, gv0, None, n, N, state_names)
    sources = timing.sources
    if sources is not None:
        sources.anchor_into(z, t0, timing.tolerance)
    return left_limit_bits(timing.discrete, ops, triggers, key, z, gv, t0)[1]


def left_sources(timing, z, t):
    """z with the generator states at their left limit at the start t of a run where that differs (t is a source knot that
    the run before it left to this one), else None"""
    sources = timing.sources
    if sources is None or not sources.active:
        return None
    left = z.copy()
    sources.left_into(left, t, timing.tolerance, BOUNDARY_RTOL * timing.period)
    return None if np.array_equal(left, z) else left


def correct_comparators(ops, triggers, key, z, gv, t, pending, dlog, floor, logic, gradient):
    """the comparator bits of a gate vector given with a start state, at the left limit z of the start: a bit its input
    contradicts by more than the guard's event tolerance (a gate vector carried over from another state, as an orbit
    solver's iterate) takes the level of its input, and the logic network settles on it, as at a fresh start (a section
    start is a located crossing: its bits are the crossing's).  A delayed comparator whose write is pending has taken its
    crossing already and changes at the write's time.  gv is changed in place; returns the key of the bits"""
    a = ops.configuration(key)
    tol = event_tolerance(a.Cabs @ np.abs(z), floor(a), None)
    row = {e_[1]: i_ for e_, i_ in a.ev_row.items() if e_[0] == EV_TRIG}
    waiting = {(p_[1], p_[2]) for p_ in pending}
    prev = gv.copy()

    def margin(i_):
        if triggers[i_].delay > 0.0 and (triggers[i_].gate, triggers[i_].value) in waiting:
            return INF
        return float(tol[row[i_]]) if i_ in row else 0.0
    if logic.disc.comparator_levels(triggers, a, z, gv, tol=margin):
        logic(t, prev, gv, pending, dlog, gradient)
        key = tuple(ops.scheduled_key(key, gv))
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
    __slots__ = ('ops', 'key', 'gv', 'z', 'z_given', 'Jz', 'gates_after', 'bits', 'clocked', 'source', 'jump', 'steps',
                 'gradient', 'timed', '_configuration')

    def __init__(self, ops, timing, triggers, key0, z, gv, t, Jz, pending, dlog, floor, logic, run_state, fixed):
        self.ops = ops
        self._configuration = None
        self.z_given = z
        left = left_sources(timing, z, t)
        self.source = left is not None
        self.z = left if self.source else z
        scheduled = dict(ops.edges_at(t))
        given = () if logic is None else logic.disc.driven
        before = gv.copy()
        for gi, v in scheduled.items():
            before[gi] = 1 - v
        for j in range(len(ops.switch_gates) - 1, -1, -1):          # of several switches of a gate the first one counts
            gi = ops.switch_gates[j]
            if gi in scheduled or gi not in given:
                before[gi] = key0[j]
        edges = [(gi, int(gv[gi])) for gi in range(len(gv)) if gi in scheduled or before[gi] != gv[gi]]
        self.key = self._standing(tuple(key0), before)
        if logic is not None and logic.disc.comparators:
            correct_comparators(ops, triggers, self.key, self.z, before, t, pending, dlog, floor, logic, fixed)
            self.key = self._standing(self.key, before)
        self.gv = before
        after = before.copy()
        writes = []
        collect_due_gates(t, timing.tolerance, [(t, edges)], 0, after, pending, Jz, run_state, writes)
        self.gates_after = after
        self.bits = bool(np.any(after != before))
        self.steps = write_steps(effective_writes(writes, before)) if self.bits else []
        self.gradient = fixed if not self.steps else self.steps[0][2] if len(self.steps) == 1 else None
        self.timed = Jz is not None and self.gradient is not None and bool(np.any(self.gradient))
        self.clocked = logic.disc.clocked(before, after) if logic is not None and self.bits else []
        self.jump = self.source or bool(self.clocked)
        self.Jz = Jz

    def _standing(self, key, gates):
        """the configuration of the left limit with the switches at these gates: key where they stand there, otherwise its
        diodes and modes are resolved for them"""
        forced = tuple(self.ops.scheduled_key(key, gates))
        return key if forced == key else tuple(self.ops.resolve(self.z, forced, jump=True))

    @property
    def configuration(self):
        if self._configuration is None:
            self._configuration = self.ops.configuration(self.key)
        return self._configuration

    @property
    def changed(self):
        return self.bits or self.jump

    @property
    def rounding(self):
        return self.configuration.cons_rounding


def start_transition(ops, t, start, key, z, z_start, Jz, gv, run_state, triggers, pending, dlog, floor, suppress, rec, n,
                     logic, disc, deferred):
    """The instant a continued run starts at, from its left limit (start) to the configuration key and the state z that
    ops.start resolved after the scheduled changes: the register writes of the blocks they clock, which read the left limit
    after the source events, then the guards judged across the instant, the logic network and the comparators
    (settle_sensed_gates, the rule of apply_instant; the left limit has the arming of a point), and the constraints of the
    configuration they lead to.  Where the start itself moved the state (a constraint the given state violates) the left
    value of a guard is the one before that move.  Returns (key, z, Jz, the arming of the guards)"""
    a = start.configuration
    gradient = start.gradient
    jump = start.jump
    if start.clocked:
        written, J_written, _ = disc.write(start.clocked, a, start.z_given, None if Jz is None else start_columns(start),
                                           (), run_state.register_rounding)
        ri = disc.reg_index
        z = z.copy()
        z[ri] = written[ri]
        run_state.increments[ri] = z[ri] - z_start[ri]
        if Jz is not None:
            Jz = Jz.copy()
            Jz[ri] = J_written[ri]
            if gradient is None:
                run_state.jacobian_bad = True        # registers written at an instant without one time gradient
    if jump and Jz is not None and len(start.steps) > 1 and any(np.any(g_) for _, _, g_ in start.steps if g_ is not None):
        run_state.jacobian_bad = True                # a jump with delayed actions of different time gradients
    key_new = ops.resolve(z, ops.scheduled_key(key, gv), jump=True) if start.clocked else key
    moved = jump or bool(run_state.start_jumps) or bool(run_state.start_projections)
    key_new, fired, armed = settle_sensed_gates(ops, a, key_new, gv, z, t, triggers, pending, dlog, (None, floor), gradient,
                                                z_left=start.z if moved else None, logic=logic,
                                                gv_left=start.gv if jump and start.bits else None)
    suppress_fired(suppress, fired, armed, ops.configuration(key_new))
    if Jz is not None and not jump and len(start.steps) > 1 and key_new != start.key:
        Jz = record_composition(run_state, *compose_simultaneous(ops, a, z, Jz, start.steps, (start.key, start.gv, None),
                                                                 key_new, (t, triggers, None, None, floor)))
    if key_new != key or start.clocked:
        an = ops.configuration(key_new)
        if an.cons_x is not None:
            if jump:
                report_source_jump(run_state, an, z, n, t)
            z, Jz = ops.project(an, z, Jz, not jump, t)
    if start.timed:
        Jz = Jz[:, :-1] + np.outer(Jz[:, -1] - ops.configuration(key_new).M @ z, gradient)
    if start.clocked:
        for bi in start.clocked:
            if bi in deferred:
                deferred.remove(bi)
    if jump:
        ops.update_scales(z)
    if rec is not None and (start.bits or key_new != start.key or fired or not np.array_equal(gv, start.gv)):
        rec.event(t, 'gate', a, start.key, key_new, z, start.gv, gv, [(k, e) for k, e, _ in fired])
    return key_new, z, Jz, armed


def start_columns(start):
    """the sensitivity of the given state of a start, with the column of the field before a timed action"""
    if not start.timed:
        return start.Jz
    return np.hstack([start.Jz, (start.configuration.M @ start.z_given)[:, None]])


def prepare_run_start(ops, x0, t0, t1, key0, gv0, section, n, N, state_names):
    u = ops.source_vector()
    z = np.concatenate([np.asarray(x0, float).ravel(), u])
    if len(z) != N:
        raise PWLError('x0 has %d entries, the circuit has %d states %s'
                       % (len(x0), n, state_names))
    gv = ops.gates_at(t0) if gv0 is None else np.array(gv0, dtype=np.int8)
    edges = ops.edges_inside(t0, t1) if section is None else []
    if key0 is None:
        key = tuple(ops.initial_key(z, gv))
    else:
        key = tuple(ops.scheduled_key(key0, gv))
    return z, gv, edges, key


def initialize_run_scales(scales, options, z, ops, n, nd, kinds, element_kinds, source_names,
        detector_mask):
    if not scales.tracking:
        scales.maximum = np.zeros(n)
    scales.kind_masks = state_classes(kinds, scales.generator_class)
    scales.voltage_sources = np.array([element_kinds.get(nm) == 'V' for nm in source_names])
    scales.current_sources = np.array([element_kinds.get(nm) == 'I' for nm in source_names])
    ops.update_scales(z)
    # per-run current scale of the near-ideal diodes (largest on-state current seen)
    scales.diode_maximum = np.zeros(nd) if (options.near_ideal and nd and detector_mask.any()) else None


def trigger_reading(a, row, z, floor):
    """(value, event tolerance) of guard `row` of configuration a at z; floor(a): the guards' absolute floors"""
    return float(a.Cev[row] @ z), float(event_tolerance((a.Cabs[row] @ np.abs(z))[None], floor(a)[row][None], None)[0])


def release_turned(suppress, a, z, floor, field=None):
    """drop from suppress the triggers whose function in configuration a is back at zero (within its event tolerance)
    and does not rise at z (field: the state's rate where it is not the configuration's own): its next rise is a new
    crossing.  One that turned above zero has not come back: it stays suppressed until it does"""
    for f_ in [f_ for f_ in suppress if f_[0] == EV_TRIG]:
        r_ = a.ev_row.get(f_)
        if r_ is not None and (a.CevM[r_] @ z if field is None else a.Cev[r_] @ field) <= 0.0:
            value, tol = trigger_reading(a, r_, z, floor)
            if value <= tol:
                suppress.discard(f_)


def standing_above(a, z, floor):
    """the triggers of configuration a whose function stands above the unarmed band at z: a run that starts there has their
    crossing behind it, and they wait for their function to come back to zero like one that fired in the run"""
    above = a.Cev @ z > UNARMED_THRESHOLD_FACTOR * event_tolerance(a.Cabs @ np.abs(z), floor(a), None)
    return [a.ev_id[i] for i in np.flatnonzero((a.ev_kind == EV_TRIG) & above)]


def suppress_fired(suppress, fired, armed, a):
    """the triggers that fired at an instant wait for their function to come back to zero, all but those that the instant
    left armed again (armed: the arming of the guards of the configuration a it ends in)"""
    for f_ in fired:
        r_ = a.ev_row.get(f_)
        if armed is not None and r_ is not None and armed[r_]:
            suppress.discard(f_)
        else:
            suppress.add(f_)


def stated_suppression(suppress, a, z, floor):
    """the suppressed triggers a run that starts at z in configuration a has to be told: not those whose function has risen
    well above the unarmed band (a trigger that fired unarmed stands at its edge), which it finds by itself
    (standing_above).  The discrete state of an orbit holds this set, at both ends of the period"""
    out = []
    for f_ in suppress:
        r_ = a.ev_row.get(f_)
        if f_[0] != EV_TRIG:
            continue
        if r_ is not None:
            value, tol = trigger_reading(a, r_, z, floor)
            if value > 2.0 * UNARMED_THRESHOLD_FACTOR * tol:
                continue
        out.append(f_)
    return frozenset(out)


def cluster_kind(n_times, span, tol_t):
    """which kind of chattering a cluster of events (consecutive events <= 4 tol_t apart) is: a cycle of
    configurations at one instant, or events accumulating at advancing times (sliding along a guard / Zeno-like)"""
    if n_times <= 1:
        return (' -- all at the same time t: the configurations cycle at one instant (the resolution at that '
                'instant does not settle)')
    return (' -- %d distinct event times over %.4g s, each within 4 x the event tolerance (%.4g s) of the previous '
            'one: events accumulating at advancing times (sliding along a guard or Zeno-like), not a cycle at a '
            'single instant' % (n_times, span, 4.0 * tol_t))


def check_edge_density(timing, options, t0, t1):
    """the edges of the clocks in (t0, t1) count against the event limits of the run (max_events_period per period,
    max_events): a clock with more is refused with EventDensityError before its edges are generated"""
    n_per_run = max(1.0, (t1 - t0) / timing.period) if timing.period > 0 else 1.0
    lim = options.max_events_period * n_per_run if options.max_events_period else INF
    if options.max_events:
        lim = min(lim, options.max_events)
    for (bit, P, off, high) in timing.clocks:
        edges = 2.0 * (t1 - t0) / P
        if edges > lim:
            err_ = EventDensityError(
                'event density: the clock of bit %d (period %g s) has %.3g edges in the run (%g, %g), more than the '
                'limit %d (max_events_period = %d per period, max_events = %d): a clock this fast cannot be '
                'simulated edge by edge' % (bit, P, edges, t0, t1, int(lim), options.max_events_period,
                                            options.max_events))
            err_.record_counts(int(edges), n_per_run, options.max_events_period, [(('clock', bit), int(edges))])
            raise err_


def one_crossing(a, rows, z, tolerance):
    """the trigger that stands for the guards `rows` of configuration a that fired in one step, as a list of one id: the
    first of them where they are triggers on one function of the state, their thresholds closer than the event loop
    resolves (trigger_partner: two comparators on one input); else an empty list"""
    if any(a.ev_kind[i_] != EV_TRIG for i_ in rows) or not len(rows):
        return []
    first = min(rows, key=lambda i_: a.ev_id[i_][1])
    d = np.array([a.Cev[i_] - a.Cev[first] for i_ in rows])
    if d.any():
        band = UNARMED_THRESHOLD_FACTOR * float(tolerance(a, z)[first])
        if d[:, np.any(a.M != 0.0, axis=1)].any() or float(np.max(np.abs(d) @ np.abs(z))) > band:
            return []
    return [a.ev_id[first]]


def trigger_partner(a, fid, z, tolerance, triggers):
    """the trigger whose guard in configuration a is the function of trigger fid with the opposite sign, up to a hysteresis
    the event loop cannot resolve: thresholds (constant coordinates: rows of M zero) closer than the unarmed band
    (UNARMED_THRESHOLD_FACTOR x the event tolerance, where a crossing is not told from rounding) are one surface, the
    comparator a zero-hysteresis one.  Of several (two comparators on one input) the one that writes the gate of fid back,
    which makes the alternation, then the one with the nearest threshold, then the first.  None where there is none.
    tolerance(a, z): the guards' event tolerances"""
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
                band = UNARMED_THRESHOLD_FACTOR * float(tolerance(a, z)[row])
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
    __slots__ = ('groups', 'reason', 'last', 'tolerance', 'name', 'width', 'triggers')

    def __init__(self, tolerance, name, width, triggers):
        """tolerance(a, z): the event tolerances of the guards of configuration a at z; name(id): of a trigger; width: the
        time tolerance"""
        self.tolerance, self.name, self.width, self.triggers = tolerance, name, width, triggers
        self.reset()
        self.reason = None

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
    def _still(s0, s1, scale, n):
        pos = scale > 0.0
        if not pos.any():
            return True
        if float(np.max(np.abs(s1['z'][:n][pos] - s0['z'][:n][pos]) / scale[pos])) > SLIDING_STATE_FRACTION:
            return False
        # the ends agree; the dwell between the firings must be short as well: the state's rate times the dwell is
        # within the same fraction (a periodic orbit touching the threshold once per period returns to the same state
        # after a whole period)
        rate = np.abs(s1['rate'][:n])
        return float(np.max(rate[pos] * (s1['t'] - s0['t']) / scale[pos])) <= SLIDING_STATE_FRACTION

    def push(self, st, a, scale, n):
        """the event step just completed: dict(key_before, key_after, gv_before, gv, suppress, ids, Jz, z, t) with a the
        configuration before it (its guards and matrix), scale the state scale, n the state count.  The rate the state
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
        partner = trigger_partner(a, fid, st['z'], self.tolerance, self.triggers) if fid in a.ev_row else None
        if partner is None:
            self.reset()
            return
        gkey = frozenset((fid, partner))
        st['flip'] = self._flip(st)
        st['group'] = gkey
        self.last = st
        g = self.groups.get(gkey)
        if g is not None and g['alt'][-1]['ids'][0] != fid and self._reverses(st['flip'], g['alt'][-1]['flip']):
            g['count'] = g['count'] + 1 if self._still(g['alt'][-1], st, scale, n) else 0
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
        tol = self.tolerance(a, z)
        rows = [a.ev_row.get(fid) for fid in gkey]
        return all(r_ is not None and abs(float(a.Cev[r_] @ z)) <= 1.5 * UNARMED_THRESHOLD_FACTOR * float(tol[r_])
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

    def surfaces(self, scale, n):
        """the groups that enter the segment: the ready one first, then every group whose last step is still with
        respect to the last step (it chatters in the same stretch); each as (group key, its last step, its entry step:
        the first crossing of its alternation -- the step before its still run when that starts the alternation within
        SLIDING_FIRST_DWELLS of the run's first dwell)"""
        out = []
        last = self.last
        for gkey, g in sorted(self.groups.items(), key=lambda kv: kv[0] != last['group']):
            alt = g['alt']
            if gkey != last['group'] and not (self._still(alt[-1], last, scale, n) or alt[-1] is last):
                continue
            run = alt[-(g['count'] + 1):]
            entry = run[0]
            if len(alt) > len(run) and len(run) >= 2:
                s0 = alt[-(len(run) + 1)]
                if (run[0]['t'] - s0['t']) <= SLIDING_FIRST_DWELLS * max(run[1]['t'] - run[0]['t'], 0.0):
                    entry = s0
            out.append((gkey, alt[-1], entry))
        return out


def enter_sliding(ops, watch, Jz, n, scale, tolerance, period):
    """the sliding segment of the chattering surfaces of a SlidingWatch: (segment dict, None) or (None, reason).
    The ready surface is tried with every other surface that chatters in the same stretch, then alone.  Each surface:
    its trigger pair, the guard row of the trigger that fired last in its group (the same function in every
    configuration: an input that jumps with the switching has no single surface), the elements and gates its switching
    changes (its flip).  The 2^k configurations are the current one with every flip set to either side; flips that
    share an element or gate couple the surfaces (refused).  Side A_i of surface i is the side its last trigger fired
    from (that configuration drove the guard up).  The segment starts at the latest entry step (all surfaces reached),
    from its located state moved onto the surfaces, its sensitivity through the saltation of the crossing.
    tolerance(a, z): the event tolerance of the guards of configuration a at z; period: that of the timing."""
    from .sliding import SlidingMode, SlidingCoupled
    found = watch.surfaces(scale, n)
    sets = [found] if len(found) == 1 else [found, found[:1]]
    why = None
    for cand in sets:
        seg, why = _sliding_segment(ops, watch.last, cand, Jz, n, scale, tolerance, period, SlidingMode, SlidingCoupled)
        if seg is not None:
            return seg, None
    return None, why


def resume_sliding(ops, watch, held, now, triggers, pending, logic, n, scale, tolerance, period):
    """the segment that goes on after an event at the end of one, on the surfaces it left held, or None.  now: the state
    after the event, dict(key, gv, z, Jz, t, suppress).  What the switching of a surface changes is read by firing the
    trigger of its pair whose gate does not hold the trigger's value yet: the logic network settles and the configuration
    is resolved at the state, which does not move.  None where a surface is not on zero any more, where its switching
    changes nothing, starts a delayed action or clocks a register, or where no segment is formed: the alternation of the
    comparators then decides"""
    from .sliding import SlidingMode, SlidingCoupled
    key, gv, z = now['key'], now['gv'], now['z']
    a = ops.configuration(key)
    cand = []
    for gkey, since in held:
        fid = next((f_ for f_ in sorted(gkey) if gv[triggers[f_[1]].gate] != triggers[f_[1]].value), None)
        if fid is None or triggers[fid[1]].delay > 0.0 or not watch.on_surface(gkey, a, z):
            return None
        gv_new, waiting, clocked = gv.copy(), list(pending), []
        gv_new[triggers[fid[1]].gate] = triggers[fid[1]].value
        try:
            if logic is not None:
                logic.disc.settle(now['t'], gv, gv_new, waiting, [], None, clocked, [])
            key_new = tuple(ops.resolve(z, ops.scheduled_key(key, gv_new)))
        except PWLError:
            return None
        step = dict(now, key_before=key, key_after=key_new, gv_before=gv, gv=gv_new, ids=[fid], since=since)
        step['flip'] = watch._flip(step)
        if clocked or len(waiting) != len(pending) or not any(step['flip']):
            return None
        cand.append((gkey, step, step))
    return _sliding_segment(ops, dict(now, key_after=key), cand, now['Jz'], n, scale, tolerance, period, SlidingMode,
                            SlidingCoupled)[0]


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


def _sliding_segment(ops, last, cand, Jz, n, scale, tolerance, period, SlidingMode, SlidingCoupled):
    k = len(cand)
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
            configs.append(ops.configuration(tuple(kb)))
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
    sc[:n] = np.maximum(ops.state_scales(), 1e-300)
    try:
        mode = SlidingMode([a_.M for a_ in configs], np.array(C), z, sc, period)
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
    if Jz is not None:
        # a retained surface has no crossing of its own: the sensitivity of the run, whose part along the switchings is
        # the side the run was left on
        Jz = mode.saltation(zs) @ (Jz if entry['Jz'] is None else entry['Jz'])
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
        tols = {}
        for (fid, b, r_), row in zip(metas, rows):
            if b not in tols:
                tols[b] = tolerance(configs[b], zs)
            tol = float(tols[b][r_])
            g0 = float(row @ zs)
            if g0 >= -tol:
                if fid not in suppress_:
                    watch_function(-row, UNARMED_THRESHOLD_FACTOR * tol, fid)
                watch_function(row, tol, fid, len(E) + 1)
            watch_function(-row, 0.0, fid)
    exits = (np.array(E), np.array(off), np.array(arms)) if E else None
    return dict(mode=mode, z=zs, Jz=Jz, exits=exits, watched=watched, surf=surf, keys=keys, gvs=gvs,
                configs=configs, t=entry['t'], pair_ids=pair_ids, suppress=suppress_), None


def leave_mean_motion(run_state, a, rate, z, Jz, row):
    """the sensitivity where a segment ends at the zero of the guard `row`, as the run goes on from it in configuration a,
    one side of the switching: the motion changes there from the mean motion (rate) to the field of a, at a time with
    the gradient (row Jz) / (row rate) = (row J') / (row M_a z).  The crossing of the guard, taken with the field of a,
    and every time gradient read from it are then those of the mean motion"""
    den = row @ rate
    if abs(den) <= 1e-12 * (np.abs(row) @ np.abs(rate)):
        run_state.jacobian_bad = True
        return Jz
    return Jz + np.outer(a.M @ z - rate, (row @ Jz) / den)


def due_gradient(pending, edges, ie, t_stop, width, run_state):
    """the time gradient of the delayed actions due at t_stop (within width), None where they have none (a fixed time);
    marks the sensitivity where actions of different gradients are due together"""
    due = [p_[3] for p_ in pending if p_[0] <= t_stop + width]
    if not any(g is not None and np.any(g) for g in due):
        return None
    if any(g is None or not np.array_equal(g, due[0]) for g in due) or (
            ie < len(edges) and edges[ie][0] <= t_stop + width):
        run_state.jacobian_bad = True
        return None
    return due[0]


def slide_segment(seg, t, t_stop, z, Jz, z_start, run_state, rec, ops, floor, names=None, gradient=None):
    """propagate the sliding segment seg (enter_sliding) from t to its exit, at most t_stop; record it.  Returns
    (t, z, Jz, key, gv, suppress, armed) of the exit.  All sides of a surface that holds stand for the same motion (the run
    resolves the instant and enters a new segment if the surfaces still hold), so the state alone chooses them, and one
    that returns after a period has the same bits: lam_i = 1 leaves surface i into its side B_i, a guard goes on from the
    first sides on which its function rises (it rises along their mean), every other surface is on its side A_i.  The
    surfaces' triggers are not suppressed at the exit; those of a surface left at lam_i = 0 / 1 are armed (a crossing
    that the next configuration's field starts at once fires at the exit instant).  A guard that ended the segment is the
    event there (located_event), after which the surfaces that still hold go on (resume_sliding).  gradient(): that of
    the time of the delayed actions due at t_stop (due_gradient)."""
    mode, surf = seg['mode'], seg['surf']
    # the sensitivity from the entry (through the saltation of the first crossing), not the chattering's
    Jz = seg['Jz'] if Jz is not None else None
    tau, z_e, Jz, reason, flow, below = mode.propagate(seg['z'], max(t_stop - t, 0.0), seg['exits'], Jz)
    run_state.increments += z_e - z
    z_new = z_start + run_state.increments
    if rec is not None:
        rec.sliding(mode, seg['configs'], t, t + tau, seg['z'], z_new, flow,
                    [tuple(names(f_) if names else f_ for f_ in sorted(s['group'])) for s in surf])
    b = 1 << reason[1] if reason is not None and reason[0] == 'lam1' else 0
    if reason is not None and reason[0] == 'guard':
        fid, row = seg['watched'][reason[1]], -seg['exits'][0][reason[1]]
        b = next((b_ for b_, c_ in enumerate(seg['configs']) if fid in c_.ev_row and np.array_equal(
            c_.Cev[c_.ev_row[fid]], row) and row @ (c_.M @ z_e) > 0.0), 0)
    key, gv = seg['keys'][b], seg['gvs'][b]
    ops.update_scales(z_new)
    a_x = seg['configs'][b]
    rate = seg['rate'] = mode.motion(z_e, seg['z'])
    if Jz is not None:
        if reason is not None and reason[0] == 'guard':
            Jz = leave_mean_motion(run_state, a_x, rate, z_e, Jz, -seg['exits'][0][reason[1]])
        elif reason is None:
            due = gradient()
            if due is not None:
                Jz = Jz + np.outer(rate - a_x.M @ z_e, due)
        elif reason is not None and mode.grip_lost(z_e, seg['z']):
            run_state.jacobian_bad = True          # the field jumps where the switchings no longer move the surfaces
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
    seg['ended_by'] = seg['watched'][reason[1]] if reason is not None and reason[0] == 'guard' else None
    seg['left'] = reason[1] if reason is not None and reason[0] in ('lam0', 'lam1') else None
    suppress = seg['suppress'] - seg['pair_ids'] - below
    release_turned(suppress, a_x, z_e, floor, rate)
    return t + tau, z_new, Jz, key, gv.copy(), suppress, armed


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


def check_event_limits(n_ev, ev_lim, n_per_run, options, run_state, ev_count, t0, t1, same, t, recent,
        describe, key, kind, unformed):
    if n_ev > ev_lim:
        top = ev_count.most_common(6)
        err_ = EventDensityError(
            'event density: more than %d state events in %.3g period(s) of the run (%g, %g) '
            '(limit max_events_period = %d per period); most frequent: %s.  %s%s'
            % (int(ev_lim), n_per_run, t0, t1, options.max_events_period,
               ', '.join('%s %s x%d' % (k_[0], k_[1], c_) for k_, c_ in top), density_cause(top),
                '' if unformed is None else '.  An alternation of comparators did not become a sliding segment: %s' % unformed))
        err_.record_counts(n_ev, n_per_run, options.max_events_period, top)
        if run_state.busy:                 # sticky only inside a guarded public call
            run_state.density_abort = err_
        raise err_
    if same > options.max_cascade:
        raise ChatteringError('chattering at t = %.12g s: %d events at one instant '
                              '(cascade limit max_cascade), last ones %s [%s]%s'
                              % (t, same, recent[-6:], describe(key), kind))
    if n_ev > options.max_events:
        raise ChatteringError('more than %d events in (%g, %g)' % (options.max_events,
                                                                  t0, t1))


def apply_state_actions(triggers, gv, pending, dlog, run_state, Jz, a, z, nhit, sec_hit, configuration,
        crossings, section_request):
    key, nsw, nd = configuration
    idx, kinds, els = crossings
    section, nsec, t, t0 = section_request
    newkey = list(key)
    gv_old = gv.copy()
    trig = []
    for e_i, kd, el in zip(idx, kinds, els):
        if kd == EV_DON:
            newkey[nsw + el] = 1
        elif kd == EV_DOFF or kd == EV_QOFF:
            newkey[nsw + el] = 0
        elif kd == EV_CQUP:
            newkey[nsw + nd + el] += 1
        elif kd == EV_CQDN:
            newkey[nsw + nd + el] -= 1
        elif kd in MODE_EVENTS:
            newkey[a.moff + el] = mode_target(a.ev_id[e_i])
        elif kd == EV_TRIG:
            trig.append((e_i, el))
    for (e_i, ti) in trig:
        tr = triggers[ti]
        is_sec = section is not None and ti == section and t > t0
        if is_sec:
            nhit += 1
            if nhit < nsec:
                is_sec = False      # period-nsec orbit: an intermediate section crossing
        if tr.delay > 0.0:
            dtdx = None
            if Jz is not None:
                c = a.Cev[e_i]
                den = c @ (a.M @ z)
                if den != 0.0:
                    dtdx = -(c @ Jz) / den
                else:
                    run_state.jacobian_bad = True
            pending.append((t + tr.delay, tr.gate, tr.value, dtdx))
            pending.sort(key=lambda p: p[0])
            dlog.append((t, t + tr.delay))
        elif not is_sec:
            gv[tr.gate] = tr.value
        if is_sec:
            # autonomous period: stop at the Poincare section (zero delay: state
            # before the action, which the next period applies at its start; with a
            # delay the action is pending at the section)
            sec_hit = (e_i, ti)
    return newkey, gv_old, nhit, sec_hit


def project_event_transition(ops, interval_state, run_state, a, ev, idx, z, Jz, t, transition, logic=None):
    key, newkey, gv, gv_old, triggers, pending, dlog, nsw, nd, floor, writes = transition
    # the event bracket widens the jump allowance of the configurations the solver may enter (the allowance of the
    # strict projection below)
    interval_state.bracket = (ev.zlo, z)
    interval_state.left_rounding = a.cons_rounding
    try:
        candidate = ops.scheduled_key(newkey, gv)
        precise_z = interval_state.precise_start
        if precise_z is None:
            # the Lie fields of the crossing's stiff candidates on the pair state of the crossing (its binary64 value
            # is this state to its rounding)
            key_new = ops.resolve(z, candidate, field_z=ev.field_z)
        else:
            roots = {a.ev_el[i] for i in idx if a.ev_kind[i] in (EV_DON, EV_DOFF)}
            contact_key = (a.key if len(idx) == 1 and idx[0] == ev.bracketed_guard and
                           precise_z is ev.precise_z else None)
            key_new = ops.resolve(z, candidate, precise_z=precise_z, roots=roots, contact_key=contact_key,
                                  precise_crossing=precise_z is ev.precise_z)
        # functions that cross at this event are actions of the event, not jumps of a sensed value
        armed = ev.armed & ~ev.crossed
        key_new, sensed, arm = settle_sensed_gates(ops, a, key_new, gv, z, t, triggers, pending, dlog, (armed, floor),
                                                   logic=logic, gv_start=gv_old)
    finally:
        interval_state.bracket = None
        interval_state.left_rounding = 0.0
    if any(triggers[el].delay > 0.0 for _, el, _ in sensed) and Jz is not None:
        run_state.jacobian_bad = True
    if Jz is not None and key_new != key and (writes or not field_continuous(a.M, ops.configuration(key_new).M, z)):
        cand = [i for i in idx if a.ev_kind[i] != EV_IRR]
        # Preemptive requests near an event are resolved with that event, but
        # only guards at their roots can define independent event times.
        at_root = [i for i in cand
                   if a.Cev[i] @ ev.z >= -(4 * z.size * MACHINE_EPSILON) * (a.Cabs[i] @ np.abs(ev.z))]
        cand = at_root or cand
        f_old = a.M @ z
        groups = []
        if len(cand) > 1:
            # realized order: interpolated crossing fraction within the bracket
            gl = a.Cev[cand] @ ev.zlo
            gh = a.Cev[cand] @ z
            with np.errstate(divide='ignore', invalid='ignore'):
                fraction = np.where(gh - gl > 0, -gl / (gh - gl), 1.0)
            cand = [cand[k] for k in np.argsort(fraction, kind='stable')]
        for i in cand:
            row = a.Cev[i]
            den = row @ f_old
            if abs(den) <= 1e-12 * (a.Cabs[i] @ np.abs(f_old)):
                run_state.jacobian_bad = True
                continue
            timing = (row @ Jz) / den
            for other, members in groups:
                scale = np.maximum(np.abs(timing), np.abs(other))
                if np.all(np.abs(timing - other) <= math.sqrt(MACHINE_EPSILON) * scale):
                    members.append(i)
                    break
            else:
                groups.append((timing, [i]))
        if writes or len(groups) > 1:
            groups = join_equal_times(groups, np.maximum(np.abs(f_old), np.abs(ops.configuration(key_new).M @ z)),
                                      ops.state_scales())
        steps = [(members, (), None) for _, members in groups] + write_steps(writes)
        if writes or len(groups) > 1:
            if not any(timing.any() for timing, _ in groups) and not any(
                    gradient is None or np.any(gradient) for rows, _, gradient in steps if rows is None):
                pass                                            # everything at one fixed time
            elif any(rows is None and gradient is None for rows, _, gradient in steps):
                run_state.jacobian_bad = True                   # a write without a time gradient
            elif len(steps) == 1:
                Jz = Jz + np.outer(f_old - ops.configuration(key_new).M @ z, steps[0][2])
            else:
                Jz = record_composition(run_state, *compose_simultaneous(ops, a, z, Jz, steps,
                                        (key, gv_old, armed), key_new, (t, triggers, nsw, nd, floor)))
        elif cand:
            gl = a.Cev[cand] @ ev.zlo
            gh = a.Cev[cand] @ z
            with np.errstate(divide='ignore', invalid='ignore'):
                s = np.where(gh - gl > 0, -gl / (gh - gl), 1.0)
            es = cand[int(np.argmin(s))]
            c = a.Cev[es]
            f_new = ops.configuration(key_new).M @ z
            den = c @ f_old
            if abs(den) > 1e-12 * (np.abs(c) @ np.abs(f_old)) and den != 0.0:
                Jz = Jz + np.outer(f_new - f_old, (c @ Jz) / den)
            else:
                run_state.jacobian_bad = True
    if key_new != key:
        an = ops.configuration(key_new)
        if an.cons_x is not None:
            if a.cons_x is not None:
                # the state arrives on the manifold of the configuration just propagated (to the
                # rounding of one step): checked, not repaired
                z, Jz = ops.check_arrival(a, z, Jz)
            interval_state.bracket = (ev.zlo, z)
            interval_state.left_rounding = a.cons_rounding
            try:
                z, Jz = ops.project(an, z, Jz, True, t)
            finally:
                interval_state.bracket = None
                interval_state.left_rounding = 0.0
    return key_new, z, Jz, sensed, arm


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


def event_time_gradient(a, ev, idx, z, Jz):
    """d t / d [x0, pending times] of a state event: the earliest crossing row (smallest interpolated fraction
    in the bracket), -(c Jz) / (c f); None at a tangent crossing"""
    cand = [i for i in idx if a.ev_kind[i] != EV_IRR] or list(idx)
    if not cand:
        return None
    gl = a.Cev[cand] @ ev.zlo
    gh = a.Cev[cand] @ z
    with np.errstate(divide='ignore', invalid='ignore'):
        frac = np.where(gh - gl > 0, -gl / (gh - gl), 1.0)
    c = a.Cev[cand[int(np.argmin(frac))]]
    den = c @ (a.M @ z)
    if den == 0.0:
        return None
    return -(c @ Jz) / den


class _Unordered(Exception):
    """A step of a simultaneous transition whose order or time is not defined."""


def record_composition(run_state, Jz, status):
    if status == 'undefined':
        run_state.jacobian_bad = True
    elif status == 'one-sided':
        run_state.jacobian_nonsmooth = True
    return Jz


def compose_simultaneous(ops, a, z, Jz, steps, start, target, context):
    """Sensitivity of simultaneous changes at one instant (storage state z fixed).

    steps: [(rows, writes, gradient)] in realized order, either a guard step (rows: crossing rows of 'a' with one
    common time, which follows the guard in the configuration the step leaves) or a write step (rows None; gate
    writes due at a time with the given gradient, zeros for a clock edge). Every order is composed over the
    subsets of steps. An order is inadmissible where an intermediate configuration is singular or violates its
    own constraints at z. Returns (Jz, status):
      'smooth'     every order is admissible, reaches 'target' and agrees to rounding; where no order is
                   admissible and every step is a write, the writes can only coincide: one flow change with their
                   mean time gradient (exact on the set of perturbations that keep their times equal);
      'one-sided'  every order is admissible and reaches 'target', but they disagree (the map is not
                   differentiable): the realized order;
      'undefined'  some order is inadmissible (its other side is not represented; the realized order is
                   returned), a step cannot be timed (tangent or absent guard, delayed sensed action, too many
                   steps), or an order misses the joint configuration."""
    t, triggers, nsw, nd, floor = context
    count = len(steps)
    if count > SIMULTANEOUS_STEP_LIMIT:
        return Jz, 'undefined'
    full = (1 << count) - 1
    key0, gv0, armed0 = start
    reached = {0: (key0, gv0, armed0, a, Jz, np.abs(Jz))}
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
                result = advance_step(ops, a, z, step, state, target, (t, triggers, nsw, nd, floor))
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
            flow, flow_target = a.M @ z, ops.configuration(target).M @ z
            return Jz + np.outer(flow - flow_target, gradient), 'smooth'
        return Jz, 'undefined'
    key, _, _, _, J, _ = reached[full]
    if key != target:
        return Jz, 'undefined'
    return J, 'undefined' if blocked else status


def advance_step(ops, a, z, step, state, target, context):
    """One step of a simultaneous transition: the configuration it reaches and the composed sensitivity."""
    t, triggers, nsw, nd, floor = context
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
            elif kind in (EV_CQUP, EV_CQDN):
                candidate[nsw + nd + el] = target[nsw + nd + el]
            elif kind in MODE_EVENTS:
                candidate[a.moff + el] = target[a.moff + el]
            elif kind != EV_IRR:
                candidate[nsw + el] = target[nsw + el]
    for gi, val in writes:
        gv[gi] = val
    new = ops.resolve(z, ops.scheduled_key(candidate, gv))
    scheduled = []
    new, fired, armed = settle_sensed_gates(ops, current, new, gv, z, t, triggers, scheduled, [], (armed, floor))
    if scheduled:
        raise _Unordered('a delayed sensed action inside a simultaneous transition')
    if new == current.key:
        return new, gv, armed, current, J, size
    following = ops.configuration(new)
    if new != target and constraint_inconsistent(following, z):
        raise ConsistencyError('intermediate configuration violates its constraints')
    flow, flow_new = current.M @ z, following.M @ z
    if rows is not None:
        row_index = current.ev_row.get(a.ev_id[rows[0]])
        if row_index is None:
            raise _Unordered('the guard of the step is not defined in this configuration')
        row = current.Cev[row_index]
        den = row @ flow
        if abs(den) <= 1e-12 * (np.abs(row) @ np.abs(flow)):
            raise _Unordered('tangent guard')
        jump = np.outer(flow_new - flow, (row @ J) / den)
    else:
        jump = np.outer(flow - flow_new, gradient)
    return new, gv, armed, following, J + jump, size + np.abs(jump)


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


def collect_due_gates(t, width, edges, ie, gv, pending, Jz, run_state, writes):
    """Apply the clock edges and delayed actions of the instant t: due up to t + width (the timing tolerance), so
    that a delayed write whose due time is a rounding step after a clock edge acts at the edge's instant (its data
    and clock read at one left limit); writes receives (gate, value, time gradient): zeros for a clock edge, the
    action's gradient for a delayed action (None: unknown)."""
    fixed = None if Jz is None else np.zeros(Jz.shape[1])
    while ie < len(edges) and edges[ie][0] <= t + width:
        for (gi, val) in edges[ie][1]:
            gv[gi] = val
            writes.append((gi, val, fixed))
        ie += 1
    while pending and pending[0][0] <= t + width:
        tp, gi, val, dtdx = pending.pop(0)
        gv[gi] = val
        writes.append((gi, val, dtdx))
        if dtdx is None and Jz is not None:
            run_state.jacobian_bad = True
    return ie


def _below(values, tol, rates):
    """guards below zero: negative, or within the zero band and falling (the sign of the exact derivative)"""
    return (values < 0.0) | ((values <= tol) & (rates < 0.0))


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


def settle_sensed_gates(ops, before, key, gv, z, t, triggers, pending, dlog, arming, delay_gradient=None,
                        z_left=None, logic=None, gv_left=None, gv_start=None):
    """Resolve directed jumps of sensed outputs at a fixed storage state.

    z_left: the state before a scheduled jump of z itself (a source event: generator states re-anchored,
    the physical states projected); the left values are then the guards of 'before' at z_left and the jump is judged
    even when the configuration does not change (a guard on a stepping source crosses zero without any switch).

    arming = (armed, floor): armed is the arming of the guards of 'before' at the left limit from the
    propagation (None: no history, the rule of an interval start applies); floor(c) the absolute tolerance
    floor of the guards of configuration c. A trigger fires when it is armed and its value in the new
    configuration is >= 0 while it is < 0 in the old one (a jump across zero; a crossing of the guard itself is
    a state event, not a jump), the crossing rule of a propagated trajectory; a value within the guard's zero band
    counts with the sign of its exact derivative. A guard of an intermediate
    configuration of a cascade at one instant arms when its value there is below its event tolerance.
    logic(t, gv_before, gv, pending, dlog, gradient): the settlement of the logic network after the trigger writes
    of each round (None: no discrete layer).  gv_start: the bits before the instant (the state it started from, for
    the comparators' re-read; default the bits at the call).  gv_left: the bits before the scheduled changes of the
    instant (its clock edges and delayed writes, already in gv): the first settlement of the logic network acts on them
    together with the comparators judged across the jump.
    Returns the key, the event ids of the triggers that fired and the arming of the guards of the
    configuration of the key (None where 'armed' was None and nothing changed)."""
    fired = []
    visited = set()
    armed, floor = arming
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
            logic(t, gv_left, gv, pending, dlog, delay_gradient)
            if not np.array_equal(gv, gv_before):
                key = ops.resolve(z, ops.scheduled_key(key, gv))
                if triggers:
                    return settle_sensed_gates(ops, before, key, gv, z, t, triggers, pending, dlog, arming,
                                               delay_gradient, logic=logic)
        return key, fired, armed
    zl = z if z_left is None else z_left
    left = before.Cev @ zl
    scale = before.Cabs @ np.abs(zl)
    tol_left = event_tolerance(scale, floor(before), None)
    if armed is None:
        armed = point_arming(before.ev_kind, left, tol_left, scale, before.CevM, zl)
    # a guard within its zero band is on the side of its exact derivative: one that lands on zero and leaves
    # downward is below zero (no crossing; a zero-hysteresis comparator whose input steps onto its threshold), and a
    # later jump of the same instant that lifts it fires
    rates_left = before.CevM @ zl
    below_left = _below(left, tol_left, rates_left)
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
            a_ = ops.configuration(key)
            values, tol = a_.Cev @ z, event_tolerance(a_.Cabs @ np.abs(z), floor(a_), None)
            rows = [a_.ev_row[f_] for _, fs in cycle for f_ in fs]
            reread = logic is not None and logic.disc.comparators and all(len(fs) == 1 for _, fs in cycle)
            if _sliding_cycle(cycle, triggers, before) and (reread or np.all(np.abs(values[rows]) <= tol[rows])):
                # the configurations alternate through the triggers of zero-hysteresis comparator pairs only, their
                # functions on zero: each side's field drives the guard to the other side (attractive surfaces), the
                # instant continues a sliding motion.  It settles in the configuration the cycle closes on (reread: one
                # comparator whose input jumps with its own switching is judged below)
                armed = values < -tol
                break
            names = ', '.join(sorted({triggers[el].name for _, actions in cycle for _, el, _ in actions}))
            raise ChatteringError('sensed gate changes cycle at t = %.12g s: %s' % (t, names))
        visited.add(key)
        rounds.append((key, []))
        after = ops.configuration(key)
        gv_of_key = gv.copy()
        gv_before = gv_of_key if gv_left is None else gv_left
        gv_left = None
        values = after.Cev @ z
        tol = event_tolerance(after.Cabs @ np.abs(z), floor(after), None)
        following = values < -tol
        below = _below(values, tol, after.CevM @ z)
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
                due = t + trigger.delay
                pending.append((due, trigger.gate, trigger.value, delay_gradient))
                dlog.append((t, due))
            else:
                gv[trigger.gate] = trigger.value
        if logic is not None:
            logic(t, gv_before, gv, pending, dlog, delay_gradient)
        before, armed, left = after, following, below
        on_zero = np.zeros(len(below), dtype=bool)
        if np.array_equal(gv, gv_of_key):       # the gates the configuration stands for: settled
            break
        key = ops.resolve(z, ops.scheduled_key(key, gv))
    disc_ = getattr(logic, 'disc', None)
    if disc_ is not None and disc_.comparators and (jumped or key != key0):
        # the comparators read their inputs in the configuration the instant settled on (event iteration on the
        # relations, as Modelica does): a switching that moves a comparator's own input across its threshold by a
        # jump (a comparator on the current of the switch it commands) changes its bit at this instant, and the
        # logic settles again, until the bits agree with their inputs.  Back at the state the instant started from,
        # no configuration of the instant is consistent: refused
        seen = {(tuple(key0), gv0.tobytes())}
        held0 = _comparator_reading(disc_, triggers, before0, zl, gv0, floor)[0]
        while True:
            a_ = ops.configuration(key)
            gv_b = gv.copy()
            changed = reread_comparators(disc_, triggers, a_, z, gv, t, pending, dlog, delay_gradient, floor,
                                         (gv0, held0))
            if not changed:
                break
            fired.extend(changed)
            if logic is not None:
                logic(t, gv_b, gv, pending, dlog, delay_gradient)
            key = ops.resolve(z, ops.scheduled_key(key, gv))
            state = (tuple(key), gv.tobytes())
            if state in seen:
                names = ', '.join(sorted(set(triggers[f_[1]].name.rsplit('.', 1)[0] for f_ in changed)))
                raise ChatteringError(
                    'inconsistent instant at t = %.12g s: the comparator %s reads an input that the switching it '
                    'commands moves across its threshold by a jump, and no configuration of the instant agrees with '
                    'its bit (an algebraic loop through the switching; with a delay the loop oscillates and its limit '
                    'depends on the delay): use a delay, hysteresis wider than the jump, or an input that does '
                    'not jump with the switching' % (t, names))
            seen.add(state)
            a_ = ops.configuration(key)
            armed = (a_.Cev @ z) < -event_tolerance(a_.Cabs @ np.abs(z), floor(a_), None)
    again = [f_ for f_ in fired if triggers[f_[1]].delay == 0.0 and gv[triggers[f_[1]].gate] != triggers[f_[1]].value]
    if len(fired) > 1 and again and armed is not None:
        # a trigger that fired at this instant and whose partner, the trigger of the opposite direction on the same
        # threshold, wrote its gate back, its function on zero and rising: the crossing is due again (a comparator held
        # on its threshold over the instant).  It fires as the next interval starts, where the run enters the sliding
        # segment.  A gate written back by anything else leaves the trigger as fired: once per crossing
        a_ = ops.configuration(key)
        armed = armed.copy()
        for f_ in again:
            r_ = a_.ev_row.get(f_)
            if r_ is None or not a_.CevM[r_] @ z > 0.0:
                continue
            value, tol = trigger_reading(a_, r_, z, floor)
            if abs(value) <= tol and trigger_partner(a_, f_, z, lambda b_, z_: event_tolerance(
                    b_.Cabs @ np.abs(z_), floor(b_), None), triggers) in fired:
                armed[r_] = True
    if fired and pending:
        pending.sort(key=lambda item: item[0])
    return key, fired, armed


def _comparator_reading(disc, triggers, a, z, gv, floor):
    """the comparator bits read from their inputs in configuration a at z (a bit changes where its input contradicts
    it by more than the guard's event tolerance): (bits, whether any changed)"""
    tol = event_tolerance(a.Cabs @ np.abs(z), floor(a), None)
    row = {e_[1]: i_ for e_, i_ in a.ev_row.items() if e_[0] == EV_TRIG}
    new = gv.copy()
    changed = disc.comparator_levels(triggers, a, z, new, tol=lambda i_: tol[row[i_]] if i_ in row else 0.0)
    return new, changed


def reread_comparators(disc, triggers, a, z, gv, t, pending, dlog, delay_gradient, floor, start):
    """the comparator bits from their inputs in configuration a at z, where an input contradicts its bit by more than
    the guard's event tolerance (a comparator on its threshold keeps its bit); start = (gv0, held0): the bits at the
    start of the instant and their reading there.  A comparator whose bit is still its starting one and whose input
    already contradicted it at the start is left to the propagation (a crossing of the flow inside its arming band);
    every other one is re-read.  A comparator without delay takes the level now, a delayed one gets its write
    scheduled (unless it is pending); returns the event ids of the triggers that act"""
    new, changed = _comparator_reading(disc, triggers, a, z, gv, floor)
    if not changed:
        return []
    gv0, held0 = start
    out = []
    for k, bit in enumerate(disc.comparators):
        if new[bit] == gv[bit] or (gv[bit] == gv0[bit] and held0[bit] != gv0[bit]):
            continue
        idx = 2 * k if new[bit] == 1 else 2 * k + 1
        tr = triggers[idx]
        fid = (EV_TRIG, idx, 1 if tr.direction > 0 else -1)
        if tr.delay > 0.0:
            if any(p_[1] == bit and p_[2] == new[bit] for p_ in pending):
                continue
            pending.append((t + tr.delay, bit, int(new[bit]), delay_gradient))
            dlog.append((t, t + tr.delay))
        else:
            gv[bit] = new[bit]
        out.append(fid)
    return out


SOURCE_JUMP_REPORT_RTOL = 1e-12   # (diag) a constraint residual above this relative size at a source step is reported


def report_source_jump(run_state, a, z, n, t):
    """(diag) the energy of the constraints of configuration a that a jump of the inputs violates at z"""
    v = a.cons_x @ z[:n] + a.cons_u @ z[n:]
    sc = np.abs(a.cons_x) @ np.abs(z[:n]) + np.abs(a.cons_u) @ np.abs(z[n:]) + 1e-300
    if np.any(np.abs(v) > SOURCE_JUMP_REPORT_RTOL * sc):
        run_state.source_jumps.append((t, 0.5 * float(v @ v)))


def input_jump(ops, t, key, z, z_left, Jz, gv, a, run_state, triggers, pending, dlog, arming, suppress, rec, n,
               logic=None, saltation=None, delay_gradient=None, record_jump=False, gv_left=None):
    """a jump of the input part of z at a fixed instant (a source step, a register write), z_left the state
    before it: project the constraints of configuration a, re-resolve as an impulsive input, fire the armed
    triggers whose guards jumped across zero, enforce a new configuration's constraints.  Returns (key, z, Jz, the
    arming of the guards of the new configuration).  saltation = (R f-, g):
    the jump happens at a time with gradient g (a register write at a crossing): Jz += (R f- - f+) g with R f-
    carried through the projections (the reset-map saltation).  gv_left: the bits before the scheduled bit changes
    of the instant (already in gv), settled by the logic network together with the comparators."""
    if saltation is not None:
        Jz = np.hstack([Jz, saltation[0][:, None]])
    gv_old = gv.copy() if gv_left is None else gv_left.copy()
    if a.cons_x is not None:
        report_source_jump(run_state, a, z, n, t)
        z, Jz = ops.project(a, z, Jz, False, t)
    # a source step is an impulsive input: the instantaneous solver decides the configuration including the jumps
    # it needs (an ideal pair carries its impulse forward), and the jump into the new configuration is reported like
    # the projection of the current one
    key_new = ops.resolve(z, ops.scheduled_key(key, gv), jump=True)
    key_new, sensed, armed = settle_sensed_gates(ops, a, key_new, gv, z, t, triggers, pending, dlog, arming,
                                                 delay_gradient, z_left=z_left, logic=logic, gv_left=gv_left)
    suppress_fired(suppress, sensed, armed, ops.configuration(key_new))
    if key_new != key:
        an = ops.configuration(key_new)
        if an.cons_x is not None:
            report_source_jump(run_state, an, z, n, t)
            z, Jz = ops.project(an, z, Jz, False, t)
    if saltation is not None:
        Jz = Jz[:, :-1] + np.outer(Jz[:, -1] - ops.configuration(key_new).M @ z, saltation[1])
    if rec is not None and (key_new != key or sensed or not np.array_equal(gv, gv_old) or record_jump):
        rec.event(t, 'gate', a, key, key_new, z, gv_old, gv, [(k, e) for k, e, _ in sensed])
    return key_new, z, Jz, armed


def instant_jumps(t, width, cursor, edges, ie, gv, pending, disc):
    """whether the scheduled changes due at t (within width) jump z: a source event that is a value step or a
    corner, or a clock edge / delayed write that clocks a sampled block"""
    if cursor is not None and cursor.jump_due(t):
        return True
    if disc is None or not disc.blocks:
        return False
    gv_after = gv.copy()
    k = ie
    while k < len(edges) and edges[k][0] <= t + width:
        for gi, val in edges[k][1]:
            gv_after[gi] = val
        k += 1
    for tp, gi, val, _ in pending:
        if tp > t + width:
            break
        gv_after[gi] = val
    return bool(disc.clocked(gv, gv_after))


def apply_instant(ops, t, width, cursor, z_start, edges, ie, gv, pending, a, key, z, Jz, run_state, rec, triggers,
                  dlog, arming, suppress, n, disc=None, deferred=None, logic=None, precise=None):
    """the scheduled changes of the instant t, applied together before any comparator or logic node acts on them:
    the source events (generator states re-anchored from the closed form; a pure re-anchor of a periodic law changes
    nothing else), the clock / schedule edges and delayed actions due up to t + width, and the register writes of the
    sampled blocks those edges clock (every block reads z after the source events and before any write).  Then, once:
    the constraints of configuration a are projected (a capacitor across a stepping source: impulsive redistribution,
    energy in out['source_jumps']), the configuration is re-resolved, every armed trigger whose guard went across
    zero from the left limit of the instant to its right limit fires, and the logic network acts on the scheduled
    bit changes and the comparator changes together (a clock-set flip-flop with a comparator reset sees the
    comparator of the new carrier; a regular-sampled PWM sees the new carrier with the new duty, no pulse of zero
    width).  The writes of blocks clocked by logic outputs follow in later rounds (the caller's flush), each judged
    as its own jump.
    Jacobian: source events and clock edges have a fixed time; a delayed action carries its time gradient g: a
    configuration change adds (f- - f+) g, a register write at that time the reset-map saltation (R f- - f+) g.
    Returns (ie, key, z, Jz, the time gradient of the instant, the arming of the guards of the resulting
    configuration, whether the flow continues unchanged)."""
    z_left = z
    jump = False
    if cursor is not None and cursor.next_time <= t + width:
        z = z.copy()
        applied, jump = cursor.apply(t, z)
        for k in applied:
            off, g = cursor.group.entries[k]
            run_state.increments[off:off + g.dim] = z[off:off + g.dim] - z_start[off:off + g.dim]
    gv_old = gv.copy()
    writes = []
    ie = collect_due_gates(t, width, edges, ie, gv, pending, Jz, run_state, writes)
    bits = bool(np.any(gv != gv_old))
    steps = write_steps(effective_writes(writes, gv_old)) if bits else []
    gradient = steps[0][2] if len(steps) == 1 else None
    timed = Jz is not None and gradient is not None and bool(np.any(gradient))
    clocked = disc.clocked(gv_old, gv) if (disc is not None and bits) else []
    f_minus = None
    if clocked:
        if Jz is not None and gradient is None:
            run_state.jacobian_bad = True        # registers written at an instant without one time gradient
        z, Jz, mapped = disc.write(clocked, a, z, Jz, (a.M @ z,) if timed else (), run_state.register_rounding)
        ri = disc.reg_index
        run_state.increments[ri] = z[ri] - z_start[ri]
        f_minus = mapped[0] if timed else None
        jump = True
    if jump:
        if timed and f_minus is None:
            f_minus = a.M @ z
        if Jz is not None and len(steps) > 1 and any(np.any(g_) for _, _, g_ in steps if g_ is not None):
            run_state.jacobian_bad = True        # a jump with delayed actions of different time gradients
        key, z, Jz, armed = input_jump(ops, t, key, z, z_left, Jz, gv, a, run_state, triggers, pending, dlog,
                                       arming, suppress, rec, n, logic=logic,
                                       saltation=(f_minus, gradient) if timed else None,
                                       delay_gradient=gradient if bits else None, record_jump=bool(clocked),
                                       gv_left=gv_old if bits else None)
        if clocked:
            for bi in clocked:
                if bi in deferred:
                    deferred.remove(bi)
        ops.update_scales(z)
        return ie, key, z, Jz, gradient, armed, False
    armed = arming[0]
    if bits:
        if logic is not None:
            logic(t, gv_old, gv, pending, dlog, gradient)
        try:
            if precise is not None and np.array_equal(z, precise[0][0]):
                # the current of a conducting pair of finite resistance is read from the state through its conductance:
                # at a gate edge after an extended interval it is decided on the unrounded state.  A blocking pair's
                # voltage left its threshold at a crossing located in binary64 time, an ideal pair's is held there by a
                # constraint projected in binary64: both keep the banded verdicts of the binary64 state.
                state, nsw, nd, finite = precise
                blocking = {j for j in range(nd) if not key[nsw + j] or not finite[j]}
                key_new = ops.resolve(z, ops.scheduled_key(key, gv), precise_z=state, banded=sorted(blocking))
            else:
                key_new = ops.resolve(z, ops.scheduled_key(key, gv))
        except SingularConfigError as err:
            # the configuration the edges of this instant need is singular: the message names the instant
            raise SingularConfigError('%s (at the gate edges at t = %.12g)' % (err, t)) from None
        key_new, sensed, armed = settle_sensed_gates(ops, a, key_new, gv, z, t, triggers, pending, dlog, arming,
                                                     gradient, logic=logic)
        suppress_fired(suppress, sensed, armed, ops.configuration(key_new))
        if Jz is not None and key_new != key and not any(g is None for _, _, g in steps):
            if len(steps) == 1:
                if np.any(gradient):
                    Jz = Jz + np.outer(a.M @ z - ops.configuration(key_new).M @ z, gradient)
            else:
                Jz = record_composition(run_state, *compose_simultaneous(ops, a, z, Jz, steps,
                                        (key, gv_old, arming[0]), key_new, (t, triggers, None, None, arming[1])))
        if key_new != key:
            an = ops.configuration(key_new)
            if an.cons_x is not None:
                if a.cons_x is not None:
                    z, Jz = ops.check_arrival(a, z, Jz)        # check (see above)
                z, Jz = ops.project(an, z, Jz, True, t)
        if rec is not None:
            rec.event(t, 'gate', a, key, key_new, z, gv_old, gv, [(k, e) for k, e, _ in sensed])
        key = key_new
    return ie, key, z, Jz, gradient, armed, not bits


def project_section_crossing(Jz, a, sec_hit, z, pending, run_state):
    if Jz is not None:
        c = a.Cev[sec_hit[0]]
        f = a.M @ z
        den = c @ f
        if den != 0.0:
            dT = -(c @ Jz) / den
            Jz = Jz + np.outer(f, dT)
            # times of pending actions relative to the section (Poincare state)
            pending = [(tp_, gi_, v_, (None if dt_ is None else dt_ - dT))
                       for (tp_, gi_, v_, dt_) in pending]
        else:
            run_state.jacobian_bad = True
    return Jz, pending


def count_crossing_labels(ev, a, suppress, recent, ev_count, ops):
    idx = np.nonzero(ev.crossed)[0]
    kinds = a.ev_kind[idx]
    els = a.ev_el[idx]
    for i_ in idx:
        k_ = a.ev_kind[i_]
        if k_ == EV_IRR:
            suppress.add(a.ev_id[i_])
        elif k_ == EV_TRIG:
            # edge-triggered: a trigger fires once per crossing of its function (see
            # the release rule at the top of the loop)
            suppress.add(a.ev_id[i_])
    recent.append([(EVENT_NAMES[k_], ops.event_name(k_, e_)) for k_, e_ in zip(kinds, els)])
    ev_count.update(recent[-1])
    return idx, kinds, els
