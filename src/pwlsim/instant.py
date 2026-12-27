"""An instant of a run (C++ instant.cpp, the same functions): a time at which gates, registers or source generators change, or
guards cross, and the configuration, the comparators, the logic network and the constraints have to agree again.  A state
event, a scheduled instant and the start of a run (start_instant) state what changes (Instant); resolve_instant treats
them alike: the network, the comparators and the logic network answer in this order, with the sensed gates
(settle_sensed_gates), the triggers that wait for their function to come back (release_turned, suppress_fired), the
sensitivity (change_sensitivity) and the constraints (project_state)."""
import collections
import math

import numpy as np

from .constants import (EV_CQDN, EV_CQUP, EV_DOFF, EV_DON, EV_IRR, EV_QOFF, EV_TRIG, INF, MACHINE_EPSILON,
                        UNARMED_THRESHOLD_FACTOR)
from .errors import ChatteringError, ConsistencyError, PWLError, SingularConfigError
from .events import crossing_time_gradient, timing_guards
from .lcp import constraint_correction, constraint_residual, constraints_violated
from .mna import threshold_jump_loss
from .precise import pair_state
from .schedule import Schedule
from .segments import MODE_EVENTS, mode_target

BOUNDARY_RTOL = 1e-12            # of the period: a scheduled change this near the end of a run belongs to the next run
SIMULTANEOUS_STEP_LIMIT = 10     # steps of one simultaneous transition composed over all orders (2^steps subsets)
SOURCE_JUMP_REPORT_RTOL = 1e-12   # (diag) a constraint residual above this relative size at a source step is reported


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


class Decision:
    """How the configuration at an instant is decided (C++ Decision; RunContext.resolve, lcp.InstantProblem).

    jump: the instantaneous solver decides state jumps (a run start, a source step).  exact: the state is exact (a run start:
    the pairs are decided with the arithmetic bound, a crossing ahead of the start is a later instant).  precise_z: the
    unrounded state (a pair state); precise_crossing: it is a located crossing (else a scheduled instant), with roots, the
    diodes whose guards located it, and contact_key, the configuration left where a single bracketed guard did; banded: the
    pairs that keep the verdicts of the binary64 state.  field_z: the pair state of a crossing on tables from the exact
    stamps.  bracket: the states (left, right) that bracket a located event (None: none), whose difference widens the jump
    allowance of the configurations the transition may enter (jump_allowance).  reached: the pair state behind the transients
    of the instant that the solver went on to (lcp.InstantProblem.follow); None: the state stands"""
    __slots__ = ('jump', 'exact', 'precise_z', 'precise_crossing', 'roots', 'contact_key', 'banded', 'field_z', 'bracket',
                 'reached')

    def __init__(self, jump=False, exact=False, precise_z=None, precise_crossing=False, roots=(), contact_key=None, banded=(),
                 field_z=None, bracket=None):
        self.jump, self.exact, self.precise_z, self.precise_crossing = jump, exact, precise_z, precise_crossing
        self.roots, self.contact_key, self.banded, self.field_z = roots, contact_key, banded, field_z
        self.bracket, self.reached = bracket, None

    def stood(self, z):
        """the pair state from which the solver starts, that of the binary64 state z"""
        return next((pair for pair in (self.precise_z, self.field_z) if pair is not None), pair_state(z))


class Instant:
    """What changes at one time and what stood before it (C++ Instant).

    start: a run starts here.  Its state is an initial value: exact, and moved onto the constraints of the configuration the
    changes lead to where it violates them (consistent_start).
    Left limit: a, the configuration; gv, the gates; armed, the arming of the guards of a (None: no history, that of a
    point); z_left, the state before a jump of the source generators (None: they do not jump).
    Changes: key, the configuration the crossed guards lead to; crossing, (the located event, its guards that crossed) or
    None; steps, the gate writes, one step per time gradient (write_steps); clocked, the sampled blocks that write their
    registers here, each with the configuration it reads the state in [(block, configuration)], beside those that the changed
    gates clock.  gradient: the time gradient of the instant, for the writes and the delayed actions it starts (None: not
    known, or no sensitivity).  pair: the unrounded state (None: binary64 stepping)."""
    __slots__ = ('a', 'gv', 'armed', 'gradient', 'z_left', 'key', 'crossing', 'steps', 'clocked', 'pair',
                 'start')

    def __init__(self, a, gv, armed, gradient=None, z_left=None, key=None, crossing=None, steps=(), clocked=(), pair=None,
                 start=False):
        self.a, self.gv, self.armed, self.gradient, self.z_left = a, gv, armed, gradient, z_left
        self.key = a.key if key is None else key
        self.crossing, self.steps, self.clocked, self.pair, self.start = crossing, steps, clocked, pair, start


def moves_time(gradient):
    """whether a time with this gradient moves with the start state (None: not known, or no sensitivity)"""
    return gradient is not None and bool(np.any(gradient))


def project_state(run, a, strict, bracket=None, reached=None, stood=None):
    """enforce the algebraic constraints of configuration a (cut-sets / loops reduced by
    _reduce) on the state and the sensitivity of the run.  strict: a violation beyond rounding (and the change across
    the bracket of the event, Decision) means that the configuration change would need a state jump -> SingularConfigError.
    reached: the pair state that the solver went on to at the instant (Decision.reached) from the pair state stood, which lies on
    these constraints and takes the place of the projection"""
    context, n = run.context, run.context.net.n
    if a.cons_x is None:
        if reached is not None:
            run.reach(a, reached, stood)
        return
    if strict:
        refused, v, allow, sc = context.refused_constraints(a, run.z if reached is None else reached[0], bracket)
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
    if reached is None and np.any(v != 0.0):
        move = constraint_correction(a, run.z)
        run.z = run.z.copy()
        run.z[:n] += move
        run.increments[:n] += move
    if run.Jz is not None:
        run.Jz = run.Jz.copy()
        run.Jz[:n] = run.Jz[:n] - a.cons_P @ (a.cons_x @ run.Jz[:n])
    if reached is not None:
        run.reach(a, reached, stood)


def enter_constraints(run, a, an, decision):
    """the state arrives on the manifold of configuration a, just propagated, to the rounding of one step: that is checked,
    not repaired; the strict projection onto the constraints of configuration an follows"""
    if an.cons_x is not None:
        run.context.check_arrival(a, run.z)
    project_state(run, an, True, decision.bracket, decision.reached, decision.stood(run.z))


def report_source_jump(run, a):
    """(diag) the energy of the constraints of configuration a that a jump of the inputs violates"""
    if a.cons_x is None:
        return
    v, scale = constraint_residual(a, run.z)
    if np.any(np.abs(v) > SOURCE_JUMP_REPORT_RTOL * (scale + 1e-300)):
        run.source_jumps.append((run.t, 0.5 * float(v @ v)))


def apply_saltation(Jz, before, after, gradient):
    """the sensitivity Jz across a change of the state's rate from before to after at a time with this gradient (a row over
    the columns of Jz)"""
    return Jz + np.outer(before - after, gradient)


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


def reread_comparators(context, reading, gv, t, schedule, delay_gradient, start, write):
    """the comparator bits from their inputs, where an input contradicts its bit by more than
    the guard's event tolerance (a comparator on its threshold keeps its bit); start = (gv0, held0): the bits at the
    start of the instant and their reading there.  A comparator whose bit is still its starting one and whose input
    already contradicted it at the start is left to the propagation (a crossing of the flow inside its arming band);
    every other one is re-read.  A comparator without delay takes the level now (write(bit, value)), a delayed one gets its
    write scheduled (unless it is pending); returns the event ids of the triggers that act"""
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
            write(bit, new[bit])
        out.append(fid)
    return out


def correct_comparators(run, key, z, gv):
    """the comparator bits of a gate vector given with a start state, at the left limit z of the start: a bit its input
    contradicts by more than the guard's event tolerance (a gate vector carried over from another state, as an orbit
    solver's iterate) takes the level of its input, and the logic network settles on it, as at a fresh start (a section
    start is a located crossing: its bits are the crossing's).  A delayed comparator whose write is pending has taken its
    crossing already and changes at the write's time.  gv is changed in place; returns the key of the bits and the sampled
    blocks they clock, with the configuration these read"""
    context, disc, before = run.context, run.context.timing.discrete, gv.copy()
    a = context.configuration(key)
    new, changed = _comparator_reading(context, run.read(a, z), gv, run.schedule)
    if changed:
        gv[:] = new
        disc.settle(run.t, before, gv, run.schedule, run.fixed)
        key = context.scheduled_key(key, gv)
    return key, [(block, a) for block in disc.clocked(before, gv)]


def still_armed(before, armed, reading, below):
    """the arming of the guards where the configuration changes at an instant from before to that of the reading: the guards
    clearly below zero, and of the triggers in armed (guards of before) those still below it (below: reading.below(), within
    the zero band the side of the exact derivative)"""
    out = reading.clear_below()
    for event, i in before.ev_row.items():
        if event[0] == EV_TRIG and armed[i]:
            row = reading.a.ev_row[event]
            out[row] |= below[row]
    return out


def settle_sensed_gates(run, instant, gv, schedule, disc, decision):
    """The configuration after the changes of an instant at a fixed storage state, that of the run, with the directed jumps of
    sensed outputs.  gv, schedule: the gates after the edges, the actions and the crossed triggers, and the actions ahead,
    which the triggers and the logic network write (those of the run, or of a trial).

    Where the state itself jumps (instant.z_left) the left values are the guards of the configuration left at z_left, and the
    jump is judged even when the configuration does not change (a guard on a stepping source crosses zero without any switch).

    A trigger fires when it is armed and its value in the new
    configuration is >= 0 while it is < 0 in the old one (a jump across zero; a crossing of the guard itself is
    a state event, not a jump), the crossing rule of a propagated trajectory; a value within the guard's zero band
    counts with the sign of its exact derivative. A guard of an intermediate
    configuration of a cascade at one instant arms when its value there is below its event tolerance.
    disc: the discrete layer (None: none, or a trial without it).  The combinational nodes without delay are part of the bits
    they read.  A switch is answered by the network, at once: it has no delay of its own;
    then the comparators read the network, and only where no switch and no comparator is left to be answered do the nodes with
    a state or a delay act, on all the changes since they acted last: a flip-flop clocked by an edge sees the reset that a
    comparator gives after that edge, whether a source, a register or a switch moved its input.  Where the network has no
    configuration before they act nothing stands between: they act with the switches.  A pulse has two edges, however short:
    they act on a change before a trigger takes it back.
    decision: how the configurations of the instant are decided, all of them at its one time; its state goes on behind the
    transients that are over within the time resolution (Decision.reached).
    Returns the key, the event ids of the triggers that fired, the arming of the guards of the configuration of the key (None
    where that of the instant was and nothing changed) and the sampled blocks that the comparators and the logic network
    clocked, each with the configuration that stood when they did: a block reads the left limit of its clock edge."""
    context, triggers, read, z, t = run.context, run.context.triggers, run.read, run.z, run.t
    before, armed, z_left, delay_gradient = instant.a, instant.armed, instant.z_left, instant.gradient
    fired, clocked = [], []
    history = armed is not None
    key0, gv0 = before.key, instant.gv
    # the bits that the logic network and the sampled blocks saw last (a start: the bits given may contradict the nodes)
    acted, sampled = None if instant.start else gv0, gv.copy()
    jumped = z_left is not None

    def at():
        """the state that the instant has reached"""
        return z if decision.reached is None else decision.reached[0]

    def waits():
        """whether the logic network has changes to act on"""
        return disc is not None and (acted is None or bool((gv != acted).any()))

    def clock():
        nonlocal sampled
        if disc.blocks:
            clocked.extend((block, before) for block in disc.clocked(sampled, gv))
            sampled = gv.copy()

    def act(key):
        nonlocal acted
        disc.settle(t, gv0 if acted is None else acted, gv, schedule, delay_gradient)
        acted = gv.copy()
        clock()
        return context.scheduled_key(key, gv)

    def write(gate, value):
        """the write of a trigger"""
        if waits() and gv[gate] != value and value == (gv0 if acted is None else acted)[gate]:
            act(key)
        gv[gate] = value

    def answered(key, stands=True, decided=True):
        """the configuration after the next answer to the bits (stands: the network stands in key already; decided: at the
        state of the instant)"""
        if disc is not None:
            disc.combine(gv)
            clock()
        moved = context.scheduled_key(key, gv)
        if stands and moved == key and waits():
            moved = act(key)
        if decided and moved == key:
            return key
        if waits():
            reached = decision.reached
            try:
                between = run.resolve(moved, decision)
                if context.strict_jump_ok(context.configuration(between), at(), decision.bracket):
                    return between
            except SingularConfigError:
                pass
            decision.reached = reached
            moved = act(key)
        return run.resolve(moved, decision)

    key = answered(instant.key, not jumped and instant.key == key0, False)
    decision.jump = instant.start               # the state jumps with the inputs, not with what the instant switches then
    first = jumped or key != key0 or waits()
    if not triggers:
        while waits():
            key = answered(key)
    if not triggers or not first:
        return key, fired, armed, clocked
    comparators = disc is not None and bool(disc.comparators)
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
    # a guard that the flow brought to zero at the instant crosses at a time of its own, whose gradient is not that of the
    # instant, where it depends on the state
    own_time = zero if run.Jz is None else zero & (before.Cev @ run.Jz).any(axis=1)
    left = below_left
    seen = None         # the states (key, gates) the comparators were read in
    while True:
        visited, rounds = set(), []        # rounds: (key, the triggers fired from it) of each
        while first or key != before.key:
            first = False
            if key in visited:
                cycle = rounds[[k_ for k_, _ in rounds].index(key):]
                reading = read(context.configuration(key), at())
                rows = [reading.a.ev_row[f_] for _, fs in cycle for f_ in fs]
                reread = comparators and all(len(fs) == 1 for _, fs in cycle)
                on_zero_all = bool(np.all(np.abs(reading.value[rows]) <= reading.tolerance[rows]))
                if _sliding_cycle(cycle, triggers, before) and (reread or on_zero_all):
                    # the configurations alternate through the triggers of zero-hysteresis comparator pairs only, their
                    # functions on zero: each side's field drives the guard to the other side (attractive surfaces), the
                    # instant continues a sliding motion.  It settles in the configuration the cycle closes on (reread: one
                    # comparator whose input jumps with its own switching is judged below)
                    before, armed, left = reading.a, reading.clear_below(), reading.below()
                    break
                names = ', '.join(sorted({triggers[el].name for _, actions in cycle for _, el, _ in actions}))
                raise ChatteringError('sensed gate changes cycle at t = %.12g s: %s' % (t, names))
            visited.add(key)
            rounds.append((key, []))
            after = context.configuration(key)
            reading = read(after, at())
            below = reading.below()
            waiting = (armed | on_zero) & left           # the triggers that fire where they are not below zero any more
            following = still_armed(before, waiting, reading, below)
            firing = [(event, i) for event, i in before.ev_row.items()
                      if event[0] == EV_TRIG and waiting[i] and not below[after.ev_row[event]]]
            before, armed, left = after, following, below
            for event, i in firing:
                trigger = triggers[event[1]]
                fired.append(event)
                if trigger.delay > 0.0 or gv[trigger.gate] != trigger.value:
                    rounds[-1][1].append(event)
                if trigger.delay > 0.0:
                    schedule.add(t, trigger.delay, trigger.gate, trigger.value, None if own_time[i] else delay_gradient)
                else:
                    write(trigger.gate, trigger.value)
            on_zero = own_time = np.zeros(len(below), dtype=bool)
            key = answered(key)
        if not comparators or not (jumped or seen or key != key0):
            break
        # the comparators read their inputs in the configuration the instant settled on (event iteration on the
        # relations, as Modelica does): a switching that moves a comparator's own input across its threshold by a
        # jump (a comparator on the current of the switch it commands) changes its bit at this instant, the logic
        # settles again and the triggers are judged across the switching it leads to, until the bits agree with their
        # inputs.  Back at the state the instant started from, no configuration of the instant is consistent: refused
        if seen is None:
            seen, settled = {(key0, gv0.tobytes())}, len(fired)
            held0 = _comparator_reading(context, read(instant.a, zl), gv0)[0]
        changed = reread_comparators(context, read(context.configuration(key), at()), gv, t, schedule,
                                     delay_gradient, (gv0, held0), write)
        if not changed:
            break
        fired.extend(changed)
        key = answered(key)
        state = (key, gv.tobytes())
        if state in seen:
            acting = {el // 2 for _, el, _ in fired[settled:] if el < 2 * len(disc.comparators)}
            names = ', '.join(sorted(triggers[2 * k_].name.rsplit('.', 1)[0] for k_ in acting))
            raise ChatteringError(
                'inconsistent instant at t = %.12g s: the comparator %s reads an input that the switching it '
                'commands moves across its threshold by a jump, and no configuration of the instant agrees with '
                'its bit (an algebraic loop through the switching; with a delay the loop oscillates and its limit '
                'depends on the delay): use a delay, hysteresis wider than the jump, or an input that does '
                'not jump with the switching' % (t, names))
        seen.add(state)
    again = [f_ for f_ in fired if triggers[f_[1]].delay == 0.0 and gv[triggers[f_[1]].gate] != triggers[f_[1]].value]
    if len(fired) > 1 and again and armed is not None:
        # a trigger that fired at this instant and whose partner, the trigger of the opposite direction on the same
        # threshold, wrote its gate back, its function on zero and rising: the crossing is due again (a comparator held
        # on its threshold over the instant).  It fires as the next interval starts, where the run enters the sliding
        # segment.  A gate written back by anything else leaves the trigger as fired: once per crossing
        reading = read(context.configuration(key), at())
        armed = armed.copy()
        for f_ in again:
            r_ = reading.a.ev_row.get(f_)
            if r_ is not None and reading.rate[r_] > 0.0 and abs(reading.value[r_]) <= reading.tolerance[r_] and (
                    trigger_partner(reading.a, f_, at(), read, triggers) in fired):
                armed[r_] = True
    return key, fired, armed, clocked


def effective_writes(writes, gv):
    """Writes that change a gate (or share their gate with another write of the instant)."""
    targets = collections.Counter(gi for gi, _, _ in writes)
    return [w for w in writes if w[1] != gv[w[0]] or targets[w[0]] > 1]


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


def collect_due_gates(run):
    """apply the clock edges and delayed actions due at the time of the run to its gates (Schedule.take_gates, whose writes it
    returns); an action without a time gradient marks the sensitivity"""
    writes = run.schedule.take_gates(run.t, run.gv, run.fixed)
    if run.Jz is not None and any(gradient is None for _, _, gradient in writes):
        run.jacobian_bad = True
    return writes


def mark_jump_times(run, steps):
    """a jump of the state together with gate writes of different time gradients has no sensitivity"""
    if run.Jz is not None and len(steps) > 1 and any(moves_time(g) for _, _, g in steps):
        run.jacobian_bad = True


def step_order_matters(a, an, z_left, z):
    """whether the order of a source step (z_left -> z) at a fixed time and a change from configuration a to an whose time moves
    has a part in the sensitivity: before the step the change bends the flow by (a.M - an.M) z_left, after it by
    (a.M - an.M) z.  The run takes the step first, so its sensitivity is that of a later change"""
    step = z - z_left
    bends = np.abs((a.M - an.M) @ step)
    return bool(np.any(bends > math.sqrt(MACHINE_EPSILON) * ((np.abs(a.M) + np.abs(an.M)) @ np.abs(step))))


def crossing_groups(run, instant, an):
    """the crossings of the instant grouped by their time, [(guards, (), time gradient)] in the order they were realized; one
    without a time gradient (tangent) marks the sensitivity.  an: the configuration the instant leads to"""
    ev, rows = instant.crossing
    a, flow = instant.a, run.flow(instant.a)
    groups = []
    for i in timing_guards(a, ev, rows, run.z):
        timing = crossing_time_gradient(a.Cev[i], flow, run.Jz)
        if timing is None:
            run.jacobian_bad = True
            continue
        for other, members in groups:
            if np.all(np.abs(timing - other) <= math.sqrt(MACHINE_EPSILON) * np.maximum(np.abs(timing), np.abs(other))):
                members.append(i)
                break
        else:
            groups.append((timing, [i]))
    if instant.steps or len(groups) > 1:
        rate = np.maximum(np.abs(flow), np.abs(run.flow(an)))
        groups = join_equal_times(groups, rate, run.context.state_scale_vector())
    return [(members, (), timing) for timing, members in groups]


def change_sensitivity(run, instant, an, bracket):
    """the sensitivity across the change to configuration an at a fixed state: the saltation at the one time of the crossings
    and the gate writes, or the composition of their orders where they have several"""
    a, steps = instant.a, instant.steps
    if instant.crossing is not None:
        if not steps and field_continuous(a.M, an.M, run.z):
            return
        steps = [*crossing_groups(run, instant, an), *steps]
    if any(gradient is None for _, _, gradient in steps):
        run.jacobian_bad = True                                 # a write without a time gradient
    elif not any(np.any(gradient) for _, _, gradient in steps):
        return                                                  # everything at one fixed time
    elif len(steps) == 1:
        run.Jz = apply_saltation(run.Jz, run.flow(a), run.flow(an), steps[0][2])
    else:
        run.Jz = record_composition(run, *compose_simultaneous(run, instant, steps, an.key, bracket))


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


def compose_simultaneous(run, instant, steps, target, bracket):
    """Sensitivity of simultaneous changes at one instant (storage state fixed), out of its left limit to the key target.

    steps: [(rows, writes, gradient)] in realized order, either a guard step (rows: crossing rows of the configuration left
    with one common time, which follows the guard in the configuration the step leaves) or a write step (rows None; gate
    writes due at a time with the given gradient, zeros for a clock edge). Every order is composed over the
    subsets of steps. An order is inadmissible where an intermediate
    configuration is singular or violates its own constraints at the state. Returns (Jz, status):
      'smooth'     every order is admissible, reaches 'target' and agrees to rounding; where no order is
                   admissible and every step is a write, the writes can only coincide: one flow change with their
                   mean time gradient (exact on the set of perturbations that keep their times equal);
      'one-sided'  every order is admissible and reaches 'target', but they disagree (the map is not
                   differentiable): the realized order;
      'undefined'  some order is inadmissible (its other side is not represented; the realized order is
                   returned), a step cannot be timed (tangent or absent guard, delayed sensed action, too many
                   steps), or an order misses the joint configuration."""
    a, Jz, count = instant.a, run.Jz, len(steps)
    if count > SIMULTANEOUS_STEP_LIMIT:
        return Jz, 'undefined'
    full = (1 << count) - 1
    reached = {0: (a.key, instant.gv, instant.armed, a, Jz, np.abs(Jz))}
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
                result = advance_step(run, a, step, state, target, bracket)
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


def advance_step(run, a, step, state, target, bracket):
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
    trial = Schedule()
    new, _, armed, _ = settle_sensed_gates(run, Instant(current, gv.copy(), armed, key=tuple(candidate)), gv, trial, None,
                                           Decision(bracket=bracket))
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


def decision_at(run, instant, bracket, jump):
    """how the configurations of the instant are decided (jump: the state jumps with its inputs).

    A state event: on the unrounded state, or else with the Lie fields of its stiff candidates on the pair state of the
    crossing (its binary64 value is this state to its rounding).

    A scheduled instant: where the state was not moved since the end of the interval, the current of a conducting pair of
    finite resistance, read from the state through its conductance, is decided on the unrounded state.  A blocking pair's
    voltage left its threshold at a crossing located in binary64 time, an ideal pair's is held there by a constraint projected
    in binary64: both keep the banded verdicts of the binary64 state"""
    if instant.start:
        return Decision(True, True, bracket=bracket)
    a, net, pair = instant.a, run.context.net, unrounded(instant.pair, run.z)
    if instant.crossing is not None:
        ev, rows = instant.crossing
        if pair is None:
            return Decision(jump, field_z=None if jump else ev.field_z, bracket=bracket)
        return Decision(jump, precise_z=pair, precise_crossing=True, bracket=bracket,
                        roots={a.ev_el[i] for i in rows if a.ev_kind[i] in (EV_DON, EV_DOFF)},
                        contact_key=a.key if len(rows) == 1 and rows[0] == ev.bracketed_guard else None)
    if pair is None:
        return Decision(jump, bracket=bracket)
    return Decision(jump, precise_z=pair, bracket=bracket,
                    banded=[j for j in range(net.nd) if not a.key[net.nsw + j] or not net.d_ni[j]])


def take_inputs(run, instant):
    """the inputs of the network jump: the generators have done so, the sampled blocks write their registers, all of them after
    the generators and reading the state before any write; then the constraints of the configuration left, whose inputs they
    are, are projected.  Where the time of the instant moves, the rate of the state before the jump, carried through the
    writes (R f-), becomes a column of the sensitivity: it passes the projections, and the new rate f+ closes the reset-map
    saltation (R f- - f+) g"""
    a, gradient, field = instant.a, instant.gradient, ()
    if instant.z_left is None:
        instant.z_left = run.z
    if run.Jz is not None:
        crossings = [] if instant.crossing is None else crossing_groups(run, instant, a)
        mark_jump_times(run, [*crossings, *instant.steps])
        if moves_time(gradient):
            field = (run.flow(a),)
    if instant.clocked:
        if run.Jz is not None and gradient is None:
            run.jacobian_bad = True        # registers written at an instant without one time gradient
        field, instant.pair = run.write_registers(instant.clocked, field, instant.pair)
    if field:
        run.Jz = np.hstack([run.Jz, field[0][:, None]])
    report_source_jump(run, a)
    project_state(run, a, False)


def resolve_instant(run, instant, rec):
    """The run passes an instant.  run.gv: the gates after the edges, the actions and the triggers that crossed.

    Round by round: the inputs of the network jump (take_inputs), the network, the comparators and the logic network
    answer (settle_sensed_gates), the triggers that fired wait for their function to come back, the sensitivity passes the
    change, the state is projected onto the constraints of the new configuration (strictly where it does not jump) and rec
    records the event.  The next round starts with the register writes of the blocks that comparators and logic nodes
    clocked, and with the jump of an initial value onto its constraints.  What the interval after the instant is handed goes
    to run.carry: the arming of the guards is carried through all rounds, a guard that a jump left on zero, falling, still
    crosses at a later one"""
    context, disc = run.context, run.context.timing.discrete
    # the state on both sides of a source step at an instant whose own time moves
    stepped = (instant.z_left, run.z) if instant.z_left is not None and moves_time(instant.gradient) else None
    if disc is not None:
        disc.combine(run.gv)
        instant.clocked = [*instant.clocked, *((block, instant.a) for block in disc.clocked(instant.gv, run.gv))]
    while True:
        a = instant.a
        jump = instant.z_left is not None or bool(instant.clocked)
        bracket = None if instant.crossing is None else (instant.crossing[0].zlo, run.z)
        if jump:
            take_inputs(run, instant)
        decision = decision_at(run, instant, bracket, jump)
        key, fired, armed, clocked = settle_sensed_gates(run, instant, run.gv, run.schedule, disc, decision)
        an, z_left = context.configuration(key), None
        suppress_fired(run.suppress, fired, armed, an)
        if instant.start:
            if key != a.key and jump:
                report_source_jump(run, an)
            elif key != a.key and run.Jz is not None:
                change_sensitivity(run, instant, an, bracket)
            run.key, given = key, run.z
            consistent_start(run, True, a.key, bracket)
            if run.key != key:
                key, an, armed = run.key, context.configuration(run.key), None
            if run.start_energy:
                z_left = given
        elif key != a.key or decision.reached is not None:
            if jump:
                # the jump into the new configuration is reported like the projection of the one left
                report_source_jump(run, an)
                project_state(run, an, False, reached=decision.reached, stood=decision.stood(run.z))
            else:
                if run.Jz is not None and key != a.key:
                    change_sensitivity(run, instant, an, bracket)
                enter_constraints(run, a, an, decision)
            if decision.reached is not None:
                instant.pair = decision.reached
        if jump:
            if stepped is not None:
                run.jacobian_nonsmooth |= step_order_matters(a, an, *stepped)
                stepped = None
            if moves_time(instant.gradient):
                run.Jz = apply_saltation(run.Jz[:, :-1], run.Jz[:, -1], run.flow(an), instant.gradient)
            context.update_scales(run.z)
        rows = () if instant.crossing is None else instant.crossing[1]
        if rec is not None and (len(rows) or instant.steps or instant.clocked or fired or key != a.key
                                or not np.array_equal(run.gv, instant.gv)):
            rec.event(run.t, 'state' if len(rows) and not instant.steps else 'gate', a, a.key, key, run.z, instant.gv, run.gv,
                      [*((int(a.ev_kind[i]), int(a.ev_el[i])) for i in rows), *((k, e) for k, e, _ in fired)])
        run.key = key
        run.carry = Carry(armed, pair=instant.pair)
        if not clocked and z_left is None:
            return
        instant = Instant(an, run.gv.copy(), armed, instant.gradient, z_left, clocked=clocked, pair=instant.pair)


def set_generators(run, z, *unrounded):
    """the generators of the time-varying sources take their states in z, at the time of the run: in its state and increments
    and in its unrounded states (pair states, None: none), of which copies with them are returned"""
    changed = [rows for rows in run.generator_rows() if not np.array_equal(z[rows], run.z[rows])]
    unrounded = [None if pair is None else pair.copy() for pair in unrounded]
    run.z = run.z.copy()
    for rows in changed:
        run.z[rows] = z[rows]
        run.written(rows)
        for pair in unrounded:
            if pair is not None:
                pair[0, rows], pair[1, rows] = z[rows], 0.0
    return unrounded


def anchor_source_corner(run, a, ev, pair):
    """a state event at a source corner (a knot due within the time tolerance whose re-anchoring leaves every guard
    value of the configuration unchanged to rounding: the law's derivative changes, its value does not):
    the generators take their right-limit law first (set_generators), so that the instantaneous solver's derivative
    ladder decides with the law that follows the corner.  A value step keeps its order (the source event
    follows with its projection and trigger jump crossing).  pair: the unrounded state, returned for the state after it"""
    z = run.z.copy()
    run.context.timing.sources.anchor_into(z, run.t, run.schedule.width)
    if np.all(np.abs(a.Cev @ (z - run.z)) <= 1e-12 * (a.Cabs @ np.abs(run.z))):
        pair, ev.field_z = set_generators(run, z, pair, ev.field_z)
    return pair


def apply_state_actions(run, a, rows):
    """the actions of the guards `rows` of configuration a that crossed: the modes they change in the key returned, the gate
    writes of the triggers (in place) or their delayed actions"""
    context, gv = run.context, run.gv
    nsw, nd = context.net.nsw, context.net.nd
    newkey = list(run.key)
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
    return newkey


def event_time_gradient(run, a, ev, rows):
    """the time gradient of the state event ev with the guards `rows` of configuration a, for the delayed actions and the
    register writes that start there: that of the earliest crossing, None where it defines no time (or without a
    sensitivity)"""
    if run.Jz is None:
        return None
    return crossing_time_gradient(a.Cev[timing_guards(a, ev, rows, run.z)[0]], run.flow(a), run.Jz)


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


def section_instant(run, a):
    """the run ends at its section, in configuration a: the sensitivity is projected onto it.  An action of the section
    trigger without delay belongs to the section instant: its gate write and, with a discrete layer, the answers to it (an
    integrator reset by the section comparator); the projected state carries the section's time dependence, so the writes and
    the actions they schedule have no further time gradient"""
    row, index = run.section_hit
    project_section_crossing(run, a, row)
    trigger = run.context.triggers[index]
    if trigger.delay > 0.0:
        return
    before = run.gv.copy()
    run.gv[trigger.gate] = trigger.value
    if run.context.timing.discrete is not None:
        resolve_instant(run, Instant(a, before, None, run.fixed), run.rec)


def instant_jumps(run, t):
    """whether the scheduled changes due at t jump the state: a source event that is a value step or a corner, or a clock edge
    / delayed write that clocks a sampled block"""
    schedule, disc = run.schedule, run.context.timing.discrete
    if schedule.source is not None and schedule.source.jump_due(t):
        return True
    if disc is None or not disc.blocks:
        return False
    after = schedule.preview_gates(t, run.gv)
    disc.combine(after)
    return bool(disc.clocked(run.gv, after))


def instant_gradient(run, steps):
    """the time gradient of an instant with these write steps: that of the only one, that of a fixed time without any, None
    where there are several"""
    return run.fixed if not steps else steps[0][2] if len(steps) == 1 else None


def left_sources(run):
    """the state with the generator states at their left limit at the start of the run where that differs (t0 is a source knot
    that the run before it left to this one), else None"""
    timing = run.context.timing
    if timing.sources is None or not timing.sources.active:
        return None
    left = run.z.copy()
    timing.sources.left_into(left, run.t, timing.tolerance, BOUNDARY_RTOL * timing.period)
    return None if np.array_equal(left, run.z) else left


def network_before(run, gates):
    """the key at the left limit of the start of a run whose switches stood at these gates, resolved at the given state with
    the sources at their left limits; None where the state has no network there (a current that only the edges at the start
    give a path)"""
    context, left = run.context, left_sources(run)
    z = run.z if left is None else left
    try:
        key = context.resolve(z, context.scheduled_key(run.key, gates), Decision(True, True))
        return key if context.strict_jump_ok(context.configuration(key), z) else None
    except (ConsistencyError, SingularConfigError):
        return None


def start_instant(run, key0, left):
    """The instant a run starts at that continues from the configuration key0: the left limit, and the changes scheduled there,
    which the gates of the run take.

    Left limit: the given state, with the generator states at their left limits where t0 is a source knot.  The gates given are
    those of the left limit (left) or those after the changes.  From the latter a gate stood where
    its switch stands in key0, whatever the schedule says (a trigger may have switched it before): one that the given gates
    hold at the other level changes at t0, with or without a scheduled edge.  A gate that drives no switch (a clock, a logic
    input) stood at the other level where it has an edge.  The bits of the discrete layer stand as given, the comparators where
    their inputs are at this limit (correct_comparators); where these bits move a switch away from key0 its diodes and modes
    are resolved for them.  The arming is that of a point; where the gates of the left limit are given, so are all triggers that
    fired: another one that stands on its zero, rising, has its crossing due here."""
    context, disc, gv = run.context, run.context.timing.discrete, run.gv
    z_left, before, clocked = left_sources(run), gv.copy() if left else context.gates_before(run.t, gv), []
    z = run.z if z_left is None else z_left

    def standing(key):
        forced = context.scheduled_key(key, before)
        return key if forced == key else context.resolve(z, forced, Decision(True))
    edges = context.edges_at(run.t)
    if not left:
        scheduled = {gate for gate, _ in edges}
        given = () if disc is None else disc.driven
        gates = context.net.sw_gate
        for j in range(len(gates) - 1, -1, -1):          # of several switches of a gate the first one counts
            if gates[j] in scheduled or gates[j] not in given:
                before[gates[j]] = key0[j]
        edges = [(gate, int(gv[gate])) for gate in range(len(gv)) if gate in scheduled or before[gate] != gv[gate]]
    run.key = standing(tuple(key0))
    if disc is not None and disc.comparators:
        _, clocked = correct_comparators(run, run.key, z, before)
        run.key = standing(run.key)
    run.gv = before.copy()
    for gate, value in edges:
        run.gv[gate] = value
    writes = [(gate, value, run.fixed) for gate, value in edges] + run.schedule.take_actions(run.t, run.gv)
    steps = [] if np.array_equal(run.gv, before) else write_steps(effective_writes(writes, before))
    armed = due_triggers(run, context.configuration(run.key), z) if left else None
    return Instant(context.configuration(run.key), before, armed, instant_gradient(run, steps), z_left, steps=steps,
                   clocked=clocked, start=True)


def due_triggers(run, a, z):
    """the arming of a point z in configuration a with the triggers that reached their zero there, within the timing tolerance
    before it, rise and have not fired; None without any"""
    reading = run.read(a, z)
    since = reading.value - reading.rate * run.schedule.width            # the values that long before
    reached = (reading.value >= -reading.tolerance) & (since <= reading.tolerance) & (reading.rate > 0.0)
    due = [i for i in np.flatnonzero(reached & (a.ev_kind == EV_TRIG)) if a.ev_id[i] not in run.suppress]
    if not due:
        return None
    armed = reading.point_arming()
    armed[due] = True
    return armed


def consistent_start(run, exact, entered=None, bracket=None):
    """The initial value of a run.  The configuration at the start state is the instantaneous solver's decision, jumps
    included: the solver enters a configuration whose loop / cut-set constraints the start state violates only where the ideal
    pairs carry their impulses forward.  Such a start state is only an initial value (warm start, Newton iterate), never a
    state reached during a run, where a jump beyond the allowance is not admissible.  This projects the state onto the
    constraints of the chosen configuration (impulsive charge / flux redistribution) and re-solves at the projected state until
    the configuration is stable.  A jump into a configuration the solver entered by changing pair modes is reported in
    start_jumps (the pairs, resistive energy |C'x + c'u|^2 / 2), a jump of the ordinary start projection (no pair changed) in
    start_projections (the constraint); both in start_energy with the diode threshold loss V_F dQ: (element(s), resistive J,
    diode threshold J, total J) (transient: info['start_jumps'] and a warning).
    exact: the start state carries no event-location error (a time instant, not a section crossing located by the event
    search): the pairs are decided with the arithmetic bound (resolution 'exact', lcp module docstring) -- a crossing
    ahead of the start, however close, is a later instant located by its event function, not part of the start.
    entered: the key from which the instant of the start led to that of the run, decided at its state (None: that of the run is
    still to be decided), bracket: that of the event it was left at.  The run counts its increments from the state projected
    (x_start, in the configuration key_start), those of the registers from the values given: their writes at the start are
    increments."""
    context, disc, given = run.context, run.context.timing.discrete, run.z_start
    decision = Decision(jump=True, exact=exact, bracket=bracket)
    if entered is None:
        entered, run.key = run.key, run.resolve(run.key, decision)
    a = context.configuration(run.key)
    if a.cons_x is not None:
        project_start(run, a, entered, decision)
    context.update_scales(run.z)
    if run.start_jumps:
        context.stats['start_jumps'] = context.stats.get('start_jumps', 0) + 1
    run.key_start, run.z_start, run.increments = run.key, run.z.copy(), np.zeros_like(run.z)
    if disc is not None:
        run.z_start[disc.reg_index] = given[disc.reg_index]
        run.written(disc.reg_index)


def project_start(run, a, entered, decision):
    """the projection of consistent_start onto the constraints of configuration a, from the key entered, with its report"""
    context, net = run.context, run.context.net
    n, nsw = net.n, net.nsw
    x_b = run.z[:n].copy()
    v0 = constraint_residual(a, run.z)[0]
    allowed = context.jump_allowance(a, run.z, decision.bracket)[0]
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
        key = run.resolve(run.key, decision)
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
        changed = [net.d_el[j].name for j in range(net.nd) if key_j[nsw + j] != entered[nsw + j]]
        if changed:
            label = ', '.join(changed)
        (run.start_jumps if changed else run.start_projections).append((label, e_res))
        run.start_energy.append((label, e_res, e_vf, e_res + e_vf))
