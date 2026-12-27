"""The configuration at an instant: one complementarity solver.

Formulation.  The state z = [x; u] is fixed at the instant.  Every complementarity pair j (each diode) is in one of two
modes, and the modes of all pairs together with the scheduled switch states and the
charge segments form the configuration sigma.  In mode sigma the engine's MNA solve gives every pair's *basic variable*
as an affine function of z: the on-state current i_j (mode on, must be >= 0) or the off-state margin vf_j - v_j (mode
off, must be >= 0); the variable of the other mode is zero by the branch equation of the mode.  For an ideal pair
(r_off = inf) this is the linear complementarity problem 0 <= i_j  _|_  vf_j - v_j + r_on i_j >= 0 of the port network;
with a finite r_off the two branch lines of the engine's diode do not meet at the threshold and the pair is a relay with
a hysteresis of width vf R_th / r_off: inside it both modes are consistent and the mode of the starting key is kept
(continuity).  Whether sigma is consistent is decided *lexicographically* along the trajectory sigma would follow: the
sequence (y, y', y'', ..., y^(K)) of every basic variable, y^(k) = c_j(sigma) M_sigma^k z+, must be >=_lex 0 (first entry
outside its zero band positive; all entries inside their bands = the pair rests on its threshold, consistent).  This is
the leading-coefficient form of the rational complementarity problem of the instantaneous network (Laplace variable
s = 1/eps: the k-th derivative is the coefficient of eps^k), solved level by level only on the pairs that are still tied;
K = N (the augmented dimension: by Cayley-Hamilton, an exponential polynomial whose first N derivatives vanish is zero).

The state of the instant.  Transients of sigma that are over within the event-time tolerance belong to the instant, like the
redistribution onto its constraints, which is the limit of such a transient: a diode bridge on a winding that only 1e10 ohm ties to
ground is left with 1e-10 of the load current at a located turn-off, or with the leakage current of the configuration before,
and that current times the resistance is a voltage of the circuit's size for L / R = 1e-18 s.  sigma is sought at the state as it
stands, behind those transients only that hold no more than the location of the event leaves open.  Where the pivoting cycles
there, or its answer is consistent by the time resolution and not by the values of the pairs (InstantProblem.firm), it is
sought again behind all transients that hold next to nothing of the stored energy (RunContext.passage); one that holds more
carries a charge or a flux of the circuit, and its crossings are found by the event functions.  Where nothing is consistent
behind them either, the state as it stands decides, under the finer resolutions below.  Behind its transients sigma is
judged by the rows of its slow motion, which read the state as if they had passed (precise.Passage), and the state goes the way
of the pivots (InstantProblem.follow): a configuration is left with its constraints met and with that share of its transients
passed at which the guard of the pair that switches next is zero.  The next configuration is read in this state, and the
interval after the instant starts from the one reached in the end.  An exact state (a run start) holds no such residual: its
transients run their course.

z+ is z itself, or, when sigma's loop / cut-set constraints do not hold at z, the impulsive charge / flux redistribution
onto them (the engine's W-metric projection).  Such a jump is a decision of this solver only where the caller allows
jumps (run start, source step); there an ideal pair that carries an impulse in mode on must carry it forward (dQ_j >= 0)
and an ideal pair in mode off (r_off = inf) must take the impulsive voltage in reverse (flux <= 0): level -1 of the
ladder, judged only for jumps beyond the jump allowance.  During a run a configuration that needs a jump beyond the jump allowance is not admissible.

Zero bands.  Level 0: the resolution band of the instant (rounding band _RTOL_R sum |c||z| plus the distance the value
moves within the event-time tolerance, capped at 1e-6 of the circuit scale; the voltage band mapped onto the current of
an on-state diode): two crossings within the event-time tolerance are the same instant.  Levels >= 1: the rounding band
_RTOL_R |c| |M^k z|.  A pair whose decision cycles under these bands (e.g. where the caps make the bands of its two
modes cover different time windows) is decided with the arithmetic bound 4 N eps sum |c||.| (resolution 'exact': its
crossing is a separate instant, located by its event function, which judges the same value), and if it still cycles, a violation that
needs more than LCP_WINDOW_FACTOR event-time tolerances to leave its band counts as resting (resolution 'window': below
the time resolution, the event functions resolve the contact later).

Algorithm (least-index criss-cross in configuration space; Klafszky / Terlaky, den Hertog / Roos / Terlaky 1993: finite
for sufficient LCP matrices, which passive networks give).  From the starting key: r = the least violated pair; the
diagonal pivot flips r if that configuration is admissible (non-singular; within the jump allowance during a run), else
the exchange pivot flips r and the least s for which the pair flip is admissible; repeat until no pair is violated.  For
a P-matrix (strictly passive port network) every diagonal pivot is admissible and this is Murty's least-index method.
A start configuration that is not admissible is left by the least admissible single flip, else the least admissible
pair flip.  Each pivot costs one configuration build (cached).
The charge segments of the CQ elements and the modes of the mode blocks (state decided, segments module) are set by the
departure ladder of every configuration visited, alternating with the pair pivots; a mode set that recurs at the instant
is a ChatteringError naming the blocks.

Reports.  No admissible pivot: ConsistencyError (no consistent configuration, with the pairs).  A cycle that the
'exact' and 'window' resolutions do not remove, or the pivot budget: ConsistencyError (undecidable at this instant, with
the pairs of the cycle) after the last-stage search: the configurations of the cycling pairs, then of all pairs
(at most LCP_SEARCH_PAIRS), by fewest changes from the starting key, judged directly (counted).  In a network with
active elements (controlled sources, blocks), a pair whose port has a negative self-sensitivity (R + R_th < 0) or no
self-sensitivity (r = inf), or that rests on its threshold, is checked for the alternative mode: if the flipped configuration is also consistent and its trajectory differs, NonUniqueConfigError
names the pair (genuinely non-unique; not guessed).  For passive networks the trajectory is unique (Camlibel, Heemels,
Schumacher, linear passive complementarity systems), redundant ideal paths give several keys with one trajectory.
"""
import collections
import itertools
import math

import numpy as np

from .constants import (INF, MACHINE_EPSILON, PAIR_UNIT, CIRCUIT_SCALE_FLOOR, RESOLUTION_RELATIVE_TOLERANCE,
                        EV_CQUP, EV_CQDN)
from .errors import ChatteringError, ConsistencyError, NonUniqueConfigError, SingularConfigError
from .precise import lie_fields, pair_minus, pair_state, PairRows
from .segments import CLAMP, clamp_mode, departures as mode_departures

LCP_ARITH_FACTOR = 4.0          # (arith) resolution 'exact': bound k N eps sum |c||.| of a computed guard value
LCP_WINDOW_FACTOR = 1e3         # (tol) resolution 'window': a violation needing >= this many event-time tolerances to
                                # leave its band is below the time resolution of the instant
LCP_CONSTRAINT_RTOL = 1e-10     # (tol) a configuration's constraints hold at z (no projection needed) within this
                                # relative residual (constraints_violated)
LCP_SEARCH_PAIRS = 12           # (budget) the last-stage search covers at most this many cycling pairs (2^12 keys)
RES_INSTANT, RES_EXACT, RES_WINDOW = 0, 1, 2


def pivot_budget(npairs):
    """(budget) pivots of one criss-cross pass: a diagnostic limit, the method itself is finite"""
    return 8 * npairs + 64


class InstantStats(dict):
    """counters of the instantaneous solver (a dict, also readable as attributes): solves, pivots (diagonal and
    exchange), exchanges, exact / window (passes with the cycling pairs at the 'exact' / 'window' resolution),
    max_level (deepest derivative level that decided a pair), jumps (start / source-step configurations entered with a
    jump), checks (alternative modes examined in active networks), searched (instants that needed the last-stage
    search over the cycling pairs)"""
    FIELDS = ('solves', 'pivots', 'exchanges', 'exact', 'window', 'max_level', 'jumps', 'checks', 'searched')

    def __init__(self, *args, **kw):
        dict.__init__(self, *args, **kw)
        for k in self.FIELDS:
            self.setdefault(k, 0)

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None

    def __setattr__(self, name, value):
        self[name] = value


# =============================================================================================
# verdicts of one configuration
# =============================================================================================
def pair_verdicts(rows, nsw, nd, charge_states, viq, time_tolerance, z, key, resolution=None, lie=None, floors=None):
    """Lexicographic verdict of every pair of configuration `key` at the state z.

    rows = a.diode_rows() (M, current rows, voltage rows (with -vf), their absolute values, threshold sensitivity).
    resolution: None (all 'instant') or an int array per pair (RES_INSTANT / RES_EXACT / RES_WINDOW).
    lie: None (the Lie fields M^k z of the binary64 state) or an iterator of the fields M^k z, k = 1, 2, ..., read on
    a pair state with the generator from the exact stamps (a stiff configuration, ConfigurationCache.field_generator).
    floors: per pair the values of its current and its voltage that count as zero (None: CIRCUIT_SCALE_FLOOR of the circuit's
    current and voltage scale).
    Returns (sign, level, exit): sign +1 consistent, -1 violated, 0 resting on the threshold (all levels within their
    bands); level = the level that decided (0..K; K + 1 for resting); exit = for a violation decided at a level >= 1
    with the value inside its band, the time the value needs to leave the band (inf otherwise)."""
    sign = np.zeros(nd, dtype=int)
    level = np.zeros(nd, dtype=int)
    exit_ = np.full(nd, INF)
    if nd == 0:
        return sign, level, exit_
    M, current, voltage, abs_current, abs_voltage, sensitivity = rows
    N = z.size
    on = np.asarray(key[nsw:nsw + nd], dtype=bool)
    rec = np.zeros(nd, dtype=bool)
    sc = viq
    if np.any(charge_states >= 0):
        sel = charge_states >= 0
        q = np.zeros(nd)
        q[sel] = z[charge_states[sel]]
        # recovering = stored charge beyond the floor of the q = 0 guard: the pair conducts while its charge lasts
        rec = sel & (q > (CIRCUIT_SCALE_FLOOR * sc[2] if sc is not None else 0.0))
    C = np.where(on[:, None], current, -voltage)              # basic variable rows: i (on), vf - v (off)
    Cabs = np.where(on[:, None], abs_current, abs_voltage)
    az = np.abs(z)
    f = M @ z if lie is None else next(lie)
    y0 = C @ z
    dy = C @ f
    # level-0 band of the instant
    dt = time_tolerance
    if floors is None:
        floors = (CIRCUIT_SCALE_FLOOR * sc[1], CIRCUIT_SCALE_FLOOR * sc[0]) if sc is not None else (0.0, 0.0)
    ti = RESOLUTION_RELATIVE_TOLERANCE * (abs_current @ az) + floors[0]
    tv = RESOLUTION_RELATIVE_TOLERANCE * (abs_voltage @ az) + floors[1]
    capi = 1e-6 * sc[1] if sc is not None else 0.0
    capv = 1e-6 * sc[0] if sc is not None else 0.0
    bi = ti + np.minimum(np.abs(current @ f) * dt, capi)
    bv = tv + np.minimum(np.abs(voltage @ f) * dt, capv)
    bi = np.maximum(bi, bv * sensitivity)
    b0 = np.where(on, bi, bv)
    arith = LCP_ARITH_FACTOR * N * MACHINE_EPSILON
    if resolution is not None:
        ex = resolution == RES_EXACT
        if ex.any():
            b0 = np.where(ex, arith * (Cabs @ az), b0)
    sign[y0 > b0] = 1
    sign[y0 < -b0] = -1
    sign[on & rec] = 1
    tied = sign == 0
    fk = f
    k = 1
    yk = dy
    while tied.any() and k <= N:
        idx = np.nonzero(tied)[0]
        if k > 1:
            yk = C[idx] @ fk
        else:
            yk = dy[idx]
        ak = Cabs[idx] @ np.abs(fk)
        bk = RESOLUTION_RELATIVE_TOLERANCE * ak
        if resolution is not None:
            bk = np.where(resolution[idx] == RES_EXACT, arith * ak, bk)
        pos = yk > bk
        neg = yk < -bk
        sign[idx[pos]] = 1
        sign[idx[neg]] = -1
        level[idx[pos | neg]] = k
        if neg.any():
            # time to leave the band: y0 + y_k t^k / k! = -b0
            room = np.maximum(y0[idx[neg]] + b0[idx[neg]], 0.0)
            with np.errstate(divide='ignore', invalid='ignore'):
                exit_[idx[neg]] = (math.factorial(k) * room / -yk[neg]) ** (1.0 / k)
        tied[idx[pos | neg]] = False
        if not tied.any():
            break
        fk = M @ fk if lie is None else next(lie)
        k += 1
    level[tied] = k
    if resolution is not None:
        win = (resolution == RES_WINDOW) & (sign < 0) & (level >= 1)
        if win.any():
            ok = win & (exit_ >= LCP_WINDOW_FACTOR * time_tolerance)
            sign[ok] = 0
    return sign, level, exit_


def _physical_verdicts(flow, z, key, net, roots, viq, contact_key, time_tolerance, resolution=None, root_levels=1,
                       floors=None):
    """Complementarity at a located physical crossing or a scheduled instant on its pair state (2, N): the pair rows
    and the pair Lie fields of the configuration's generator from the exact stamps.  Bands:
    - level k: 4 N PAIR_UNIT (k + 1) |row| |M|^k envelope(z): the pair state carries a few units of PAIR_UNIT of its
      largest energy-coordinate component in every component (the step tables mix the components;
      precise.PreciseFlow.envelope), and every product adds PAIR_UNIT per term;
    - level 0 at a located crossing, and behind transients (the slow motion lags by up to it), also the time resolution
      of the instant, min(|C M z| time_tolerance, 1e-6 of the circuit's current / voltage scale) as for binary64
      states: a pair that reaches its threshold within the timing
      tolerance of the crossing is decided at it by its derivatives, so that crossings closer than the event resolution
      are one event in every precision setting (time_tolerance 0 at a scheduled instant: its time is exact, and a later
      crossing is located by the next interval); not for a pair at the resolution 'exact' or 'window', whose crossing
      is a separate instant;
    - a root (a pair whose guard located the crossing), read through a candidate's own rows: at its threshold to
      LCP_ARITH_FACTOR N eps of its scale (the binary64 evaluation bound of the guard rows the location used), at the
      levels below root_levels (InstantProblem.added_constraints);
    - floors, behind transients: the values of the pairs' currents and voltages that count as zero at level 0.
    A value inside its band at every level up to N rests on its threshold (sign 0)."""
    nd, size, n = net.nd, z.shape[1], net.n
    sign = np.zeros(nd, dtype=int)
    level = np.zeros(nd, dtype=int)
    on = np.asarray(key[net.nsw:net.nsw + nd], dtype=bool)
    Ydi, Ydv = flow.Ydi, flow.Ydv
    rows = PairRows(np.where(on[:, None], Ydi[0], -Ydv[0]), np.where(on[:, None], Ydi[1], -Ydv[1]))
    field, envelope = z, flow.envelope(z[0])
    root_error = LCP_ARITH_FACTOR * size * MACHINE_EPSILON
    caps = np.where(on, viq[1], viq[0]) * 1e-6 if viq is not None else np.zeros(nd)
    for j in np.flatnonzero(on & (net.d_xq >= 0)):
        if z[0][net.d_xq[j]] > (CIRCUIT_SCALE_FLOOR * viq[2] if viq is not None else 0.0):
            sign[j] = 1
    contact = None
    if contact_key is not None and len(roots) == 1:
        j = next(iter(roots))
        sw = net.nsw + j
        common_law = net.d_vf[j] == 0 or np.isinf(net.d_el[j].p['roff'])
        if key == contact_key or (common_law and key[:sw] + key[sw + 1:] == contact_key[:sw] + contact_key[sw + 1:]):
            contact = j
    generator = flow.generator
    values = (rows @ field)[0]
    scales = rows.abs @ envelope
    for k in range(size + 1):
        pending = np.flatnonzero(sign == 0)
        if not len(pending):
            break
        next_field = None
        if k < size:
            next_field = np.zeros_like(field)
            next_field[:, :n] = generator @ field
            next_envelope = np.zeros_like(envelope)
            next_envelope[:n] = generator.abs @ envelope
            next_values = (rows @ next_field)[0]
            next_scales = rows.abs @ next_envelope
        unit = 4 * size * PAIR_UNIT * (k + 1)
        for j in pending:
            if k == 0 and j == contact:
                continue
            band = max(root_error if k < root_levels and j in roots else 0.0, unit) * scales[j]
            if k == 0 and next_field is not None and (resolution is None or resolution[j] == RES_INSTANT):
                band += min(abs(next_values[j]) * time_tolerance, caps[j])
            if k == 0 and floors is not None:
                band += floors[0 if on[j] else 1][j]
            if abs(values[j]) > band:
                sign[j] = 1 if values[j] > 0 else -1
                level[j] = k
        if next_field is None or not np.any(sign == 0):
            break
        field, envelope = next_field, next_envelope
        values, scales = next_values, next_scales
    level[sign == 0] = size + 1
    return sign, level, np.full(nd, INF)

def violated_pairs(rows, nsw, nd, charge_states, viq, time_tolerance, z, key):
    """indices of the pairs of configuration `key` violated at z (resolution 'instant')"""
    if nd == 0:
        return np.zeros(0, dtype=int)
    sign, _, _ = pair_verdicts(rows, nsw, nd, charge_states, viq, time_tolerance, z, key)
    return np.nonzero(sign < 0)[0]


def charge_departures(a, z):
    """CQ segment departures at a breakpoint contact from the first resolved Lie derivative of the charge guard (the
    arithmetic bound 4 N eps sum |c z| at every order): yields (CQ index, +1 / -1)."""
    indices = np.flatnonzero((a.ev_kind == EV_CQUP) | (a.ev_kind == EV_CQDN))
    rows = a.Cev[indices]
    uncertainty = (4 * z.size * MACHINE_EPSILON) * (np.abs(rows) @ np.abs(z))
    indices = indices[np.abs(rows @ z) <= uncertainty]
    norm = np.linalg.norm(a.M, 1)
    if not len(indices) or norm == 0.0:
        return
    generator = a.M / norm
    for i in indices:
        derivative = a.Cev[i]
        for _ in range(z.size):
            derivative = derivative @ generator
            slope = derivative @ z
            error = (4 * z.size * MACHINE_EPSILON) * (np.abs(derivative) @ np.abs(z))
            if abs(slope) > error:
                if slope > 0.0:
                    yield a.ev_el[i], 1 if a.ev_kind[i] == EV_CQUP else -1
                break


def constraint_residual(a, z):
    """(residual v, scale) of the constraints C'x + c'u = 0 of configuration a (a.cons_x not None) at z = [x; u], the scale
    |C'||x| + |c'||u|"""
    n = a.cons_x.shape[1]
    v = a.cons_x @ z[:n] + a.cons_u @ z[n:]
    s = np.abs(a.cons_x) @ np.abs(z[:n]) + np.abs(a.cons_u) @ np.abs(z[n:])
    return v, s


def constraints_violated(a, z):
    """whether a constraint residual of configuration a exceeds LCP_CONSTRAINT_RTOL of its scale: a does not hold at z
    without a projection"""
    if a.cons_x is None:
        return False
    v, scale = constraint_residual(a, z)
    return bool(np.any(np.abs(v) > LCP_CONSTRAINT_RTOL * np.maximum(scale, 1e-300)))


def constraint_correction(a, z):
    """the move of x onto the constraints of a by the least energy (two passes).  Read through the rows of onto, in which a
    winding that its diodes block stands alone: its current is then zero, not the rounding of the other currents"""
    (P, _), (K, _) = a.onto
    n = len(P)
    d1 = P @ (K @ z)
    d2 = P @ (K[:, :n] @ (z[:n] - d1) + K[:, n:] @ z[n:])                 # second pass: rounding level
    return -(d1 + d2)


def trajectories_differ(a1, z1, a2, z2, n):
    """whether the trajectories of configuration a1 from z1 and a2 from z2 differ beyond rounding (states and their
    first N derivatives)"""
    tol = RESOLUTION_RELATIVE_TOLERANCE
    d = np.abs(z1[:n] - z2[:n])
    if np.any(d > tol * (np.abs(z1[:n]) + np.abs(z2[:n])) + 1e-300):
        return True
    if n == 0:
        return False                 # no states: no trajectory to tell apart
    f1, f2 = z1, z2
    for _ in range(z1.size):
        f1 = a1.M @ f1
        f2 = a2.M @ f2
        if np.any(np.abs(f1[:n] - f2[:n]) > tol * (np.abs(f1[:n]) + np.abs(f2[:n])) + 1e-300 *
                  (1.0 + np.abs(f1[:n]).max() + np.abs(f2[:n]).max())):
            return True
        if not (f1[:n].any() or f2[:n].any()):
            return False
    return False


# =============================================================================================
# the solver
# =============================================================================================
ST_SINGULAR, ST_JUMP, ST_OK = 0, 1, 2


Evaluation = collections.namedtuple('Evaluation', 'status a z sign level exit behind held')


class InstantProblem(object):
    """Everything the solver reads (one per call), and the state it reads it in.

    lookup(key) -> configuration (raises SingularConfigError); net: the compiled network; viq, time_tolerance: circuit
    scales and event tolerance; allow_jump: jumps are decided here (run start, source step); jump_ok(a, z) -> bool:
    during a run, whether the constraints of a can be enforced at z without a state jump (the strict test of the
    projection); impulses(key, z, zp) -> {diode index: forward charge} of the conducting ideal pairs for the jump
    z -> zp and {diode index: forward flux} of the blocking ideal pairs (r_off = inf); active: the network has active
    elements (non-uniqueness checks); stats: InstantStats; exact: the state is exact (a run start), every pair starts
    at the resolution 'exact'.
    z: the state; reached: the pair state the pivots have moved it to (None: it stands).  passage(a, z, wide) ->
    ((precise.Passage, floors of pair_verdicts) of a configuration that is judged behind its transients, None for one that is
    not; whether it is so only where wide).  wide: the pivoting cycles at the state as it stands; held: some configuration
    evaluated is judged behind its transients only then."""
    __slots__ = ('lookup', 'net', 'viq', 'time_tolerance', 'allow_jump', 'jump_ok', 'impulses', 'active', 'stats',
                 'exact', '_memo', 'z', 'reached', 'precise_z', 'roots', 'contact_key', 'banded', 'field_z', 'field_of', 'flow_of',
                 'precise_crossing', 'passage', 'wide', 'held')

    def __init__(self, lookup, net, viq, time_tolerance, allow_jump, jump_ok, impulses, active, stats, z, exact=False,
                 precise_z=None, roots=(), contact_key=None, banded=(), field_z=None, field_of=None, flow_of=None,
                 precise_crossing=False, passage=None):
        self.exact = exact
        self.lookup = lookup
        self.net = net
        self.viq = viq
        self.time_tolerance = time_tolerance
        self.allow_jump = allow_jump
        self.jump_ok = jump_ok
        self.impulses = impulses
        self.active = active
        self.stats = stats
        self._memo = {}
        self.z, self.reached, self.passage = z, None, passage
        self.wide = self.held = False
        self.contact_key = contact_key
        self.precise_z, self.roots = precise_z, roots
        self.banded = tuple(banded)
        # field_z: the pair state at a crossing of a configuration on tables from the exact stamps; field_of(a): the
        # generator from the exact stamps of a stiff configuration (None otherwise), whose Lie fields are read on it;
        # flow_of(a): the rows from the exact stamps of a configuration (config._Alg.precise_flow), for precise_z
        self.field_z, self.field_of, self.flow_of = field_z, field_of, flow_of
        self.precise_crossing = precise_crossing    # precise_z is a located crossing (else a scheduled instant)

    def start_from(self, state):
        """the solver goes on from the pair state another one reached at this instant"""
        self.reached, self.z = state, state[0].copy()
        if self.precise_z is None:
            self.field_z = state
        else:
            self.precise_z = state
        self._memo.clear()

    def standing(self):
        """the state as it stands, for back_to"""
        return self.z, self.reached, self.precise_z, self.field_z

    def back_to(self, standing, wide):
        """at the state that stood, judged behind its transients widely or not"""
        if self.z is not standing[0] or wide != self.wide:
            self.z, self.reached, self.precise_z, self.field_z = standing
            self.wide = wide
            self._memo.clear()

    def added_constraints(self, a):
        """the number of constraints of configuration a less that of contact_key, the configuration left (0 without one).  With
        as many the guard that located the crossing is on zero in both.  A diode that interrupts a winding, or closes a loop
        of capacitors, adds one: its voltage (its current) jumps at the crossing and is judged by its value.  One that
        releases a winding takes one away: its current leaves zero at the rate (v - vf) / L, on zero as v - vf is"""
        if self.contact_key is None:
            return 0
        left = self.lookup(self.contact_key)
        return (0 if a.cons_x is None else len(a.cons_x)) - (0 if left.cons_x is None else len(left.cons_x))

    def pair(self):
        """the state as a pair state"""
        return pair_state(self.z) if self.precise_z is None and self.field_z is None else \
            self.field_z if self.precise_z is None else self.precise_z

    def evaluate(self, key, resolution=None):
        """Evaluation of configuration key at the state.  status: ST_SINGULAR (a None), ST_JUMP (during
        a run the constraints of a need a state jump beyond the allowance; verdicts at the projected state, used only
        when nothing else is admissible so that the projection reports the jump as before), ST_OK.  z: the state on the
        constraints of a.  behind: passage(a, z)."""
        mk = (key, None if resolution is None else resolution.tobytes())
        memo = self._memo.get(mk)
        if memo is not None:
            return memo
        z = self.z
        try:
            a = self.lookup(key)
        except SingularConfigError:
            out = self._memo[mk] = Evaluation(ST_SINGULAR, None, z, None, None, None, None, False)
            return out
        net = self.net
        nsw, nd = net.nsw, net.nd
        status = ST_OK
        zc = z
        impulse = None
        if constraints_violated(a, z):
            zc = z.copy()
            zc[:a.cons_x.shape[1]] += constraint_correction(a, z)
            if not self.jump_ok(a, z):
                # a jump beyond the allowance (not the rounding of an event state): decided here at a run start or a
                # source step (the impulses must flow in the conducting direction), not admissible during a run
                # (ST_JUMP, its verdicts with the impulses: the jump an instant needs, reported by the projection)
                impulse = self.impulses(key, z, zc)
                if not self.allow_jump:
                    status = ST_JUMP
        behind, held = None, False
        if self.passage is not None:
            behind, held = self.passage(a, zc if zc is not z else self.pair(), self.wide)
            self.held |= held
        if nd:
            rows, floors = (a.diode_rows(), None) if behind is None else (behind[0].rows, behind[1])
            if self.precise_z is not None and zc is z:
                if behind is None:
                    added = self.added_constraints(a)
                    sign, level, exit_ = _physical_verdicts(self.flow_of(a), self.precise_z, key, net, self.roots, self.viq,
                                                             None if added else self.contact_key,
                                                             self.time_tolerance if self.precise_crossing else 0.0, resolution,
                                                             root_levels=2 if added < 0 else 1)
                else:
                    # the guard that located the crossing is not on zero behind the transients (a diode of small resistance
                    # between two capacitors carries their charging current then)
                    sign, level, exit_ = _physical_verdicts(behind[0].flow, self.precise_z, key, net, (), self.viq, None,
                                                             self.time_tolerance, resolution, floors=floors)
                if self.banded:
                    # these pairs keep the banded verdicts of the binary64 state
                    banded = list(self.banded)
                    s2, l2, e2 = pair_verdicts(rows, nsw, nd, net.d_xq, self.viq, self.time_tolerance,
                                               zc, key, resolution, floors=floors)
                    sign[banded], level[banded], exit_[banded] = s2[banded], l2[banded], e2[banded]
            else:
                lie = None
                if self.field_z is not None and zc is z:
                    generator = self.field_of(a) if behind is None else behind[0].flow.generator
                    if generator is not None:
                        lie = lie_fields(generator, self.field_z, net.n)
                sign, level, exit_ = pair_verdicts(rows, nsw, nd, net.d_xq, self.viq, self.time_tolerance,
                                                   zc, key, resolution, lie, floors)
            if impulse:
                # level -1: a conducting ideal pair carries its charge impulse forward (dQ >= 0), a blocking one
                # takes its flux impulse in the reverse direction (forward flux <= 0); each kind relative to its total
                for part, orient in ((impulse[0], 1.0), (impulse[1], -1.0)):
                    qs = sum(abs(q) for q in part.values())
                    for j, q in part.items():
                        if abs(q) > RESOLUTION_RELATIVE_TOLERANCE * qs:
                            sign[j] = 1 if orient * q > 0.0 else -1
                            level[j] = -1
        else:
            sign = level = np.zeros(0, dtype=int)
            exit_ = np.zeros(0)
        out = self._memo[mk] = Evaluation(status, a, zc, sign, level, exit_, behind, held)
        return out

    def status(self, key):
        return self.evaluate(key).status

    def firm(self, key, ev):
        """whether the configuration found at the state as it stands is consistent there by the values of its pairs, to the
        rounding with which a crossing is located: not where it has transients that did not pass and the time resolution,
        which covers what they do, made it so"""
        if not ev.held:
            return True
        nd = self.net.nd
        roots, self.roots = self.roots, range(nd)
        exact = self.evaluate(key, np.full(nd, RES_EXACT, dtype=int))
        self.roots = roots
        return not np.any(exact.sign < 0)

    def next_switch(self, key, ev):
        """(the violated pair of the evaluation ev of configuration key that switches first, the share of the transients that
        have passed then): the least index; behind transients the pair whose guard is the first to cross zero as they pass,
        at once where it is violated before them, at their end where its derivatives decide it"""
        violated = np.flatnonzero(ev.sign < 0)
        # a violation of the impulse level (a jump against the conducting direction) first: the jump problem is the leading
        # level of the lexicographic problem
        impulsive = violated[ev.level[violated] < 0]
        if len(impulsive) or ev.behind is None:
            return int(impulsive[0] if len(impulsive) else violated[0]), 1.0
        on = np.asarray(key[self.net.nsw:self.net.nsw + self.net.nd], dtype=bool)
        before, after = (np.where(on, rows[1] @ ev.z, -(rows[2] @ ev.z)) for rows in (ev.a.diode_rows(), ev.behind[0].rows))

        def share(j):
            if ev.level[j] != 0 or before[j] > 0.0 and not after[j] < 0.0:
                return 1.0
            return float(before[j] / (before[j] - after[j])) if before[j] > 0.0 else 0.0
        shares = [share(j) for j in violated]
        first = int(np.argmin(shares))
        return int(violated[first]), shares[first]

    def follow(self, ev, share=1.0, last=False):
        """the state goes the way of the configuration of the evaluation ev, which is left (last: in which the instant ends):
        onto its constraints, also by a jump where jumps are decided here and it is the last one, and behind this share of
        its transients.  The state stands where nothing moves it: a last configuration without transients is left to the
        projection of the run"""
        if self.reached is None and ev.behind is None and (last or ev.z is self.z):
            return
        a, state = ev.a, self.pair().copy()
        if a.cons_x is not None and (self.jump_ok(a, self.z) or last and self.allow_jump):
            p, k = (PairRows(*part) for part in a.onto)
            state[:, :p.hi.shape[0]] = pair_minus(state[:, :p.hi.shape[0]], p @ (k @ state))
        if ev.behind is not None:
            state = ev.behind[0].behind(state, share)
        self.start_from(state)


def _flip(key, nsw, js):
    k = list(key)
    for j in js:
        k[nsw + j] ^= 1
    return tuple(k)


def _first_admissible(problem, key, minimum, pivot=None):
    """the least-index single flip (of `pivot` only, when given), else the least pair flip (containing `pivot`), whose
    configuration has at least status `minimum`; None if there is none"""
    nsw, nd = problem.net.nsw, problem.net.nd
    singles = (pivot,) if pivot is not None else range(nd)
    for r in singles:
        cand = _flip(key, nsw, (r,))
        if problem.status(cand) >= minimum:
            return cand, (r,)
    if pivot is not None:
        pairs = ((pivot, s) for s in range(nd) if s != pivot)
    else:
        pairs = ((r, s) for r in range(nd) for s in range(r + 1, nd))
    for rs in pairs:
        cand = _flip(key, nsw, rs)
        if problem.status(cand) >= minimum:
            return cand, rs
    return None


class _Cycle(Exception):
    def __init__(self, pairs, singular=None):
        Exception.__init__(self)
        self.pairs = pairs
        self.singular = singular        # a singular diagonal target that forced an exchange pivot inside the cycle


def _criss_cross(problem, start, resolution):
    """one pass of the least-index criss-cross from `start`; returns (key, Evaluation) or raises _Cycle /
    ConsistencyError"""
    net = problem.net
    nsw, nd, ncq, nmode = net.nsw, net.nd, net.ncq, net.nmode
    stats = problem.stats
    key = tuple(start)
    seen = {}
    trail = []
    budget = pivot_budget(nd)
    cq_moves = 0
    mode_seen = set()
    res = resolution if resolution is not None and resolution.any() else None
    forced = []                         # (trail position, singular diagonal target that forced an exchange)

    def cycle(pos):
        sing = next((k_ for p_, k_ in forced if p_ >= pos), None)
        return _Cycle(sorted(set(trail[pos:])), sing)
    while True:
        ev = problem.evaluate(key, res)
        status, a, zc, sign, level = ev[:5]
        if status != ST_OK:
            # leave a configuration that is singular, or that needs a state jump during a run, by the least admissible
            # diagonal / exchange pivot; a configuration needing a jump is kept when nothing admissible is near (the
            # projection then reports the jump)
            found = _first_admissible(problem, key, ST_OK)
            if found is None and status == ST_SINGULAR:
                found = _first_admissible(problem, key, ST_JUMP)
            if found is not None:
                if key in seen:
                    raise cycle(seen[key])
                seen[key] = len(trail)
                key = found[0]
                trail.extend(found[1])
                stats.pivots += 1
                continue
            if status == ST_SINGULAR:
                # no pair state within two pivots makes it regular (e.g. an inductor current that a chain of ideal
                # diodes carries: every configuration with one of them open is a cut-set): the configurations of all
                # pairs by fewest changes (_search); only when none of them is consistent the singularity is not the
                # pairs' (a loop of ideal switches, a source loop) and the configuration's own SingularConfigError names
                # its elements
                if 0 < nd <= LCP_SEARCH_PAIRS:
                    found = _search(problem, key, list(range(nd)), resolution)
                    if found is not None:
                        return found
                try:
                    problem.lookup(key)
                except SingularConfigError as err:
                    raise SingularConfigError('%s (no configuration of the pairs within two pivots of [%s] is '
                                              'non-singular)' % (err, net.describe_key(key))) from None
        if (ncq or nmode) and cq_moves < 4 * (ncq + nmode) + 8:
            deps = list(charge_departures(a, zc)) if ncq else []
            if deps:
                k = list(key)
                for c, direction in deps:
                    k[nsw + nd + c] += direction
                key = tuple(k)
                cq_moves += 1
                continue
            deps = mode_departures(net, a, zc, problem.time_tolerance) if nmode else []
            if deps:
                k = list(key)
                for j, mode in deps:
                    k[net.moff + j] = mode
                key = tuple(k)
                if key in mode_seen:
                    raise ChatteringError('the modes of %s cycle at this instant [%s]'
                                          % ([net.seg[j].name for j, _ in deps], net.describe_key(key)))
                mode_seen.add(key)
                cq_moves += 1
                continue
        if nd == 0:
            return key, ev
        decided = level[sign != 0]
        if len(decided):
            stats.max_level = max(stats.max_level, int(decided.max()))
        viol = np.nonzero(sign < 0)[0]
        if not len(viol):
            return key, ev
        if key in seen:
            raise cycle(seen[key])
        seen[key] = len(trail)
        if len(seen) > budget:
            raise cycle(0)
        r, share = problem.next_switch(key, ev)
        problem.follow(ev, share)
        found = _first_admissible(problem, key, ST_OK, r)
        if found is not None and len(found[1]) == 1:
            # a degenerate diagonal (criss-cross: m_rr = 0): r stays violated after its own flip -> the exchange pivot
            # with the least s that leaves r satisfied, if there is one
            flipped = problem.evaluate(found[0], res)
            if flipped.sign is not None and flipped.sign[r] < 0:
                for s_ in range(nd):
                    if s_ == r:
                        continue
                    cand = _flip(key, nsw, (r, s_))
                    ec = problem.evaluate(cand, res)
                    if ec.status == ST_OK and ec.sign[r] >= 0:
                        found = (cand, (r, s_))
                        break
        if found is None:
            found = _first_admissible(problem, key, ST_JUMP, r)
        if found is not None and len(found[1]) > 1 and problem.status(_flip(key, nsw, (r,))) == ST_SINGULAR:
            forced.append((len(trail), _flip(key, nsw, (r,))))
        if found is None:
            # every pivot on r gives a singular configuration (e.g. an inductor cut-set without the index reduction):
            # the configuration the instant needs is singular (SingularConfigError, as the lookup would report it)
            name = net.d_el[r].name
            try:
                problem.lookup(_flip(key, nsw, (r,)))
            except SingularConfigError as err:
                raise SingularConfigError('%s (the instantaneous solver needs it: %s is violated in [%s] and no '
                                          'diagonal or exchange pivot on it gives a non-singular configuration)'
                                          % (err, name, net.describe_key(key))) from None
            raise ConsistencyError('no consistent configuration at this state: %s is violated in [%s] and no diagonal '
                                   'or exchange pivot on it gives a non-singular configuration' %
                                   (name, net.describe_key(key)), [name], key, [r])
        key = found[0]
        trail.extend(found[1])
        stats.pivots += 1
        if len(found[1]) > 1:
            stats.exchanges += 1


def _port_passive(diode, on, d_self):
    """certificate that the 1 x 1 pivot of a pair cannot produce a second consistent mode: in the present mode the
    self-sensitivity d_self = -1 / (R_mode + R_th) < 0 gives the port resistance R_th, and the other mode's
    R_other + R_th >= 0 (both branch lines of a passive port)"""
    if not d_self < 0.0:
        return False
    r_mode = diode.p['ron'] if on else diode.p['roff']
    r_other = diode.p['roff'] if on else diode.p['ron']
    if r_other == INF:
        return True
    r_th = -1.0 / d_self - r_mode
    return r_other + r_th >= 0.0


def _search(problem, key, pairs, resolution):
    """last stage, only where the criss-cross cycles under every resolution (outside the class it is proved finite
    for; seen at cold starts of ideal-diode charge pumps where every value is zero and the derivative levels decide):
    the configurations of the cycling pairs, then of all pairs (at most LCP_SEARCH_PAIRS), in the order of fewest
    changes from the starting key; the first one whose own verdicts show no violated pair (with the resolution reached,
    then with every searched pair at 'window') and no pending charge-segment departure.  When none is admissible, the
    first one that needs a state jump during the run (ST_JUMP) and is consistent at its projected state: the instant
    needs that jump (an ideal clamp closed onto a charged capacitor), which the strict projection of the run reports as
    the SingularConfigError of a required jump.  Counted in stats.searched.  Returns (key, Evaluation) or
    None."""
    net = problem.net
    nsw, nd = net.nsw, net.nd
    problem.stats.searched += 1
    sets = [sorted(pairs)]
    if len(pairs) < nd:
        sets.append(list(range(nd)))
    for wanted in (ST_OK, ST_JUMP):
        for pool in sets:
            if not pool or len(pool) > LCP_SEARCH_PAIRS:
                continue
            for widen in (False, True):
                res = resolution.copy()
                if widen:
                    res[np.asarray(pool, dtype=int)] = RES_WINDOW
                for size in range(0, len(pool) + 1):
                    for comb in itertools.combinations(pool, size):
                        cand = _flip(key, nsw, comb)
                        ev = problem.evaluate(cand, res if res.any() else None)
                        if ev.status != wanted or np.any(ev.sign < 0):
                            continue
                        if net.ncq and any(True for _ in charge_departures(ev.a, ev.z)):
                            continue
                        if net.nmode and mode_departures(net, ev.a, ev.z, problem.time_tolerance):
                            continue
                        return cand, ev
    # no configuration is consistent without a jump and none that needs one has consistent verdicts at its projected
    # state: when a configuration of the pools needs a state jump during the run (a switch closed onto a charged
    # capacitor), the instant needs an impulsive transition, which a run does not enter -- the first such
    # configuration (fewest changes) is returned and the run's strict projection reports the required jump.  The
    # verdicts of the pairs after an impulse the run refuses decide nothing about the refusal: with this the class of
    # the refusal does not depend on pair verdicts at the rounding of the projected state
    for pool in sets:
        if not pool or len(pool) > LCP_SEARCH_PAIRS:
            continue
        for size in range(0, len(pool) + 1):
            for comb in itertools.combinations(pool, size):
                cand = _flip(key, nsw, comb)
                ev = problem.evaluate(cand)
                if ev.status == ST_JUMP:
                    return cand, ev
    return None


def _check_unique(problem, key, ev):
    """in networks with active elements: the alternative mode of every pair whose port is not certified passive, or
    that rests on its threshold; NonUniqueConfigError when it is consistent with a different trajectory"""
    net = problem.net
    nsw, nd = net.nsw, net.nd
    for j in range(nd):
        if ev.sign[j] != 0 and _port_passive(net.d_el[j], key[nsw + j], ev.a.d_self[j]):
            continue
        cand = _flip(key, nsw, (j,))
        other = problem.evaluate(cand)
        if other.status != ST_OK or np.any(other.sign < 0):
            continue
        problem.stats.checks += 1
        if trajectories_differ(ev.a, ev.z, other.a, other.z, net.n):
            names = [net.d_el[j].name]
            raise NonUniqueConfigError(
                'non-unique configuration at this state: %s is consistent in both modes with different trajectories '
                '([%s] and [%s]); the port of %s is active (negative or undetermined self-sensitivity) and the '
                'network equations at this instant do not decide it' % (names[0], net.describe_key(key),
                                                                        net.describe_key(cand), names[0]),
                names, key, [j])


def _decide(problem, key):
    """(key, Evaluation) of the criss-cross pivoting from key, under the resolutions in turn while it cycles, each from the
    state as it stood; the search after the last one"""
    net, stats = problem.net, problem.stats
    nsw, nd = net.nsw, net.nd
    # an exact state (a run start) is decided with the arithmetic bound from the first stage: a crossing ahead of it
    # within the event-time tolerance is a later instant, located by its event function
    stage = RES_EXACT if problem.exact else RES_INSTANT
    resolution = np.full(nd, stage, dtype=int)
    standing = problem.standing()
    while True:
        try:
            return _criss_cross(problem, key, resolution)
        except _Cycle as cyc:
            problem.back_to(standing, problem.wide)
            if cyc.singular is not None:
                # the cycle runs through exchange pivots forced by a singular diagonal target: the configuration this
                # instant needs is that singular one (e.g. both rectifier diodes off without the index reduction)
                try:
                    problem.lookup(cyc.singular)
                except SingularConfigError as err:
                    names = [net.d_el[j].name for j in cyc.pairs]
                    raise SingularConfigError('%s (the instantaneous solver needs it: the pivoting among %s cycles '
                                              'through exchanges forced by this singular configuration)'
                                              % (err, names)) from None
            if stage == RES_WINDOW or not cyc.pairs:
                found = _search(problem, key, cyc.pairs, resolution)
                if found is None:
                    names = [net.d_el[j].name for j in cyc.pairs]
                    raise ConsistencyError('the configuration at this instant is undecidable: the pivoting cycles '
                                           'among %s under every resolution of the instant (instant bands, exact, '
                                           'time window) and no configuration of these pairs is consistent'
                                           % names, names, key, list(cyc.pairs))
                return found
            if stage == RES_INSTANT:
                stats.exact += 1
            else:
                stats.window += 1
            stage += 1
            resolution[np.asarray(cyc.pairs, dtype=int)] = stage


def solve_instant(problem, key):
    """the consistent configuration key at the state of the problem, starting from `key` (see the module docstring)"""
    net = problem.net
    nsw, nd, ncq = net.nsw, net.nd, net.ncq
    stats, z = problem.stats, problem.z
    stats.solves += 1
    key = list(key)
    for c in range(ncq):
        q = z[net.cq_x[c]]
        qs = 1e-12 * max(abs(q), np.abs(net.cq_q[c]).max())
        key[nsw + nd + c] = net.cq_segment(c, q, prev=key[nsw + nd + c], tol=qs)
    for j, sb in enumerate(net.seg):
        if sb.kind == CLAMP:
            key[net.moff + j] = clamp_mode(sb, z[sb.x])
    key = tuple(key)
    if nd == 0 and ncq == 0 and net.nmode == 0:
        return key
    found, standing = None, problem.standing()
    if problem.passage is not None:
        try:
            found = _criss_cross(problem, key, np.full(nd, RES_INSTANT, dtype=int))
            if not problem.firm(*found):
                found = None
        except _Cycle:
            pass
        if found is None and problem.held:
            # the state as it stands gives no answer, or one that takes its transients for passed: behind them
            problem.back_to(standing, True)
            try:
                found = _decide(problem, key)
                if found[1].status != ST_OK:
                    found = None
            except (ConsistencyError, SingularConfigError):
                pass
        if found is None:
            problem.back_to(standing, False)
    if found is None:
        found = _decide(problem, key)
    k, ev = found
    if problem.active and nd:
        _check_unique(problem, k, ev)
    if problem.allow_jump and ev.a is not None and k != key and constraints_violated(ev.a, z):
        stats.jumps += 1
    problem.follow(ev, last=True)
    return k
