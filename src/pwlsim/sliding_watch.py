"""Sliding in a run (C++ sliding_watch.cpp, the same functions): the watch that recognises comparators that chatter on their
thresholds, the choice of the surfaces, the segment and its exit.  The motion itself is sliding.SlidingMode's."""
import numpy as np

from .constants import EV_TRIG, MACHINE_EPSILON, UNARMED_THRESHOLD_FACTOR
from .errors import ChatteringError, PWLError, SingularConfigError
from .events import crossing_time_gradient
from .instant import apply_saltation, Carry, release_turned, trigger_partner
from .sliding import SLIDING_ADDITIVE_RTOL, SlidingCoupled, SlidingMode

SLIDING_ENTRY = 2                  # alternating firings of one trigger pair (state still) that enter a sliding segment
SLIDING_ALTERNATIONS = 16          # ... and that are refused when no sliding segment can be formed
SLIDING_STATE_FRACTION = 1e-6      # still: no state moved by more than this fraction of its scale between them
SLIDING_FIRST_DWELLS = 4.0         # the crossing before the ready pair starts the alternation within this many dwells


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
    (ChatteringError naming the pair and the reason; C++: sliding_watch.cpp SlidingWatch).  A relaxation oscillator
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
        gv_new, trial, disc = gv.copy(), run.schedule.copy(), context.timing.discrete
        gv_new[triggers[fid[1]].gate] = triggers[fid[1]].value
        try:
            if disc is not None:
                disc.settle(run.t, gv, gv_new, trial, None)
            key_new = run.resolve(context.scheduled_key(key, gv_new))
        except PWLError:
            return None
        step = dict(now, key_before=key, key_after=key_new, gv_before=gv, gv=gv_new, ids=[fid], since=since)
        step['flip'] = SlidingWatch._flip(step)
        if (disc is not None and disc.clocked(gv, gv_new) or len(trial.pending) != len(run.schedule.pending)
                or not any(step['flip'])):
            return None
        cand.append((gkey, step, step))
    return _sliding_segment(run, now, cand)[0]


def broken_constraints(mode, configs, z, n):
    """the states of the first constraint of a configuration that a switching of the surfaces moves off it at z, or None.
    The mean motion keeps the constraints that all configurations have; one that some of them lack is broken where a
    switching moves the state off it, beyond the rounding of the two matrices whose difference the move is and beyond
    SLIDING_ADDITIVE_RTOL of the difference's terms"""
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
