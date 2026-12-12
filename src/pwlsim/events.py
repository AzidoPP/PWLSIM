from .kernels import dyadic_bits, expm_e, near_ideal_knee
import math
import numpy as np
from .constants import (EV_DOFF, EV_IRR, INF, MACHINE_EPSILON, CIRCUIT_SCALE_FLOOR, UNARMED_THRESHOLD_FACTOR,
    PAIR_UNIT, NEAR_IDEAL_NOISE_FACTOR, NEAR_IDEAL_CURRENT_FRACTION, EVENT_RELATIVE_TOLERANCE,
    RESOLUTION_RELATIVE_TOLERANCE)
from .errors import SingularConfigError
from .lcp import LCP_CONSTRAINT_RTOL, violated_pairs
from .precise import PairRows, pair_minus


def _tolg(S, tolc, cap):
    """rounding tolerance of event functions from their summed absolute terms S (vector over the
    functions, or points x functions): _RTOL_G S + floor; with cap (per function knee, inf
    where none) the near-ideal reduction _ni_knee -- bit-identical to the classic value where the knee
    is inf or above it"""
    if cap is None:
        return EVENT_RELATIVE_TOLERANCE * S + tolc
    return near_ideal_knee(EVENT_RELATIVE_TOLERANCE * S, S, NEAR_IDEAL_NOISE_FACTOR, cap) + tolc


def _first_cross(G, TOL, armed, supp=None):
    """first row k of G (points in time order) at which an event function crosses:
    armed functions cross at g >= 0, unarmed ones (|g| was within rounding of 0) at
    g > _KTRIG*tol unless suppressed (they fired at the previous event and did not re-arm);
    a function becomes armed once g < -tol.  Returns (k, armed status before row k) or
    (-1, armed status after the last row)."""
    if armed.all():
        anyc = (G >= 0).any(axis=1)
        if anyc.any():
            return int(anyc.argmax()), armed
        return -1, armed
    neg = G < -TOL
    cum = np.logical_or.accumulate(neg, axis=0)
    ab = np.empty_like(cum)
    ab[0] = armed
    if len(cum) > 1:
        ab[1:] = cum[:-1] | armed
    if supp is None:
        cross = np.where(ab, G >= 0, G > UNARMED_THRESHOLD_FACTOR * TOL)
    else:
        cross = np.where(ab, G >= 0, (G > UNARMED_THRESHOLD_FACTOR * TOL) & ~supp)
    anyc = cross.any(axis=1)
    if anyc.any():
        k = int(anyc.argmax())
        return k, ab[k]
    return -1, cum[-1] | armed


class _Event(object):
    """state event found inside an interval"""
    __slots__ = ('t', 'z', 'crossed', 'zlo', 'armed', 'dz', 'precise_z', 'precise_contact', 'bracketed_guard',
                 'field_z', 'precise_dt')


def _float_powers(u, count):
    """Pair powers u^0 .. u^count of a binary64 u (2, count + 1), by exact products in binary64 scalars."""
    hi, lo = [1.0], [0.0]
    h, l = 1.0, 0.0
    c = 134217729.0 * u
    uh = c - (c - u)
    ul = u - uh
    for _ in range(count):
        p = h * u
        c = 134217729.0 * h
        hh = c - (c - h)
        hl = h - hh
        e = ((hh * uh - p) + hh * ul + hl * uh) + hl * ul + l * u
        h = p + e
        l = e - (h - p)
        hi.append(h)
        lo.append(l)
    return np.array([hi, lo])


class _TaylorTile:
    """A tile of the Taylor level of the precise flow (|M|_1 w <= TAYLOR_NORM_LIMIT / 4): the pair Taylor terms of
    its state and the guard polynomials in its unit time u (0 <= u <= 1), read at the points j / grid of the grid
    of level L inside it (grid = 2^(L - level))."""

    def __init__(self, trajectory, left, level, L):
        self.trajectory = trajectory
        terms = trajectory.series(left, level).transpose(1, 2, 0)        # (2, N, K + 1)
        self.count = terms.shape[2] - 1
        self.states = PairRows(terms[0], terms[1])
        flow = trajectory.flow
        coef = flow.guards @ terms                                       # (2, nev, K + 1)
        self.coef = coef
        # pair rounding of the coefficients: the unit per product and sum over the size, per term, of the envelope of
        # each term (the pair states mix their components, precise.PreciseFlow.envelope)
        self.scale = (self.count + 1) * flow.size * PAIR_UNIT * (flow.guard_abs @ flow.envelope(terms[0]).sum(axis=1))
        self.rows = PairRows(coef[0], coef[1])
        self.grid = 1 << (L - level)

    def state(self, j):
        """Pair state at the grid point j."""
        return self.states @ _float_powers(math.ldexp(j, -self._bits()), self.count)

    def _bits(self):
        return self.grid.bit_length() - 1

    def first_crossing(self, rows, target, crossed_at):
        """The first grid point j (1 .. grid) at which crossed_at(j) holds for a guard, searched where the guard
        polynomials (rows: the guards that may cross, target: their crossing values) can reach their targets; None
        where the bounds exclude every crossing of these guards inside the tile."""
        K = self.count
        c = self.coef[0][rows]
        k = np.arange(K + 1, dtype=float)
        # binary64 evaluation of a polynomial value (Horner, K + 1 terms), the low words left out, and the pair
        # rounding of the coefficients themselves
        error = (4 * (K + 2) * MACHINE_EPSILON * np.abs(c).sum(axis=1) + np.abs(self.coef[1][rows]).sum(axis=1)
                 + self.scale[rows])
        curvature = np.abs(c) @ (k * (k - 1))                            # max |g''| on [0, 1]
        return self._search(c, curvature, error, target[rows], 0.0, 1.0, crossed_at)

    def _search(self, c, curvature, error, target, a, b, crossed_at):
        """The cells of [a, b] (65 binary64 values of the polynomials, the curvature bound between them, the
        evaluation error) in time order: a cell where a polynomial can reach its target is searched in its own cells,
        down to a width of 2^-26 or to where those polynomials stay within their evaluation error of the target;
        there the grid points are read (crossed_at) after the most likely first crossing (_probe) and bisected.  At a
        cell width of 2^-26 the curvature term (width^2 / 8) |g''| is below eps |g''| / 8, under the binary64 evaluation
        error itself (sum k (k - 1) |c_k| is of the order of sum |c_k| for |M| w <= 1/16): binary64 values cannot
        separate finer cells; 65 points per level are one vectorised evaluation."""
        u = np.linspace(a, b, 65)
        values = np.polynomial.polynomial.polyval(u, c.T)                # (rows, 65)
        delta = (b - a) / 64
        upper = np.maximum(values[:, :-1], values[:, 1:]) + (delta * delta / 8) * curvature[:, None] + error[:, None]
        possible = upper >= target[:, None]
        flat = (np.abs(values - target[:, None]) <= error[:, None]).all(axis=1)
        bits = self._bits()
        for index in np.flatnonzero(possible.any(axis=0)):
            inside = possible[:, index]
            x, y = u[index], u[index + 1]
            if delta > 2.0 ** -26 and not flat[inside].any():
                found = self._search(c[inside], curvature[inside], error[inside], target[inside], x, y, crossed_at)
                if found is not None:
                    return found
                continue
            lo = int(math.floor(math.ldexp(x, bits)))
            hi = min(self.grid, max(lo + 1, int(math.ceil(math.ldexp(y, bits)))))
            probe = self._probe(c[inside], target[inside], x, y)
            if probe is not None and lo < probe < hi and crossed_at(probe):
                hi = probe
            elif crossed_at(hi):
                if probe is not None and lo < probe < hi:
                    lo = probe
            else:
                continue
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if crossed_at(mid):
                    hi = mid
                else:
                    lo = mid
            return hi
        return None

    def _probe(self, c, target, x, y):
        """Grid point inside [x, y] where a guard polynomial is most likely to have crossed first: after its root
        (Newton from the secant) where its value changes sign across the cell, else at its interior maximum
        (Newton on the derivative); binary64 values.  None if neither applies."""
        P = np.polynomial.polynomial
        best = None
        for row, goal in zip(c, target):
            slope = P.polyder(row)
            gx, gy = P.polyval(x, row) - goal, P.polyval(y, row) - goal
            if gx < 0 <= gy:
                u, f, df = x - gx * (y - x) / (gy - gx), row, slope
            elif P.polyval(x, slope) > 0 > P.polyval(y, slope):
                u, f, df = 0.5 * (x + y), slope, P.polyder(slope)
                goal = 0.0
            else:
                continue
            for _ in range(4):
                d = P.polyval(u, df)
                if d == 0:
                    break
                u = min(y, max(x, u - (P.polyval(u, f) - goal) / d))
            best = u if best is None else min(best, u)
        if best is None:
            return None
        return int(math.ceil(math.ldexp(best, self._bits())))


def scan_stiff_guards(trajectory, a, d, z_a, K, rem, armed, supp, tolc, cap, options,
                      scales, ops, grid, Jz, n, dtr):
    """Guard scan of one interval of the precise flow on its pair states.  Tiles of the table levels (0 .. the
    Taylor level F) are stepped on the pair tables and searched as the binary64 scan does: a crossing at a tile's
    end or an interior maximum the bound of maximum_can_cross cannot exclude sends the search into both halves in
    time order.  The opening block of the interval is read at the ends of its doubling tiles (0 .. h 2^-F, then
    tiles doubling to the block end, all from the opening state in one product); a tile of the Taylor level is
    resolved by its Taylor series (_TaylorTile): the crossing is located at the first point of the grid of level
    L = d.L at which a guard has crossed."""
    L = d.L
    flow = trajectory.flow
    F = flow.top
    full = 1 << L
    origin = trajectory.start
    path = []
    event = None
    z = z_a
    completed = 0

    current_guard = options.near_ideal & ((a.ev_kind == EV_DOFF) | (a.ev_kind == EV_IRR))
    noise = _stiff_guard_roundoff(flow, d)

    # the arithmetic uncertainty of a guard value or slope read from a pair state: noise |row| envelope(z) (the state
    # carries a few units of PAIR_UNIT of its largest energy-coordinate component in every component,
    # precise.PreciseFlow.envelope)
    slope_abs = flow.guard_slopes.abs

    def sample(state, g=None, derivative=None):
        """(guard values, their slopes, event tolerances, arithmetic uncertainty of the values and of the slopes)"""
        if g is None:
            g, derivative = trajectory.observe(state)
        envelope = flow.envelope(state[0])
        return (g, derivative, event_tolerance(flow.guard_abs @ np.abs(state[0]), tolc, cap),
                noise * (flow.guard_abs @ envelope), noise * (slope_abs @ envelope))

    def crossing(g, tolerance):
        crossed = np.where(armed, g >= 0, g > UNARMED_THRESHOLD_FACTOR * tolerance)
        return crossed if supp is None else crossed & (armed | ~supp)

    def arm(observation):
        nonlocal armed
        g, _, tolerance, uncertainty = observation[:4]
        armed = armed | (g < -tolerance) | (current_guard & (g < -uncertainty))

    flow_bound = None

    def maximum_can_cross(state, observation, level, candidates):
        nonlocal flow_bound
        if flow_bound is None:
            # Each t in [0, h_l] is a sum of optional finer dyadic times and a residual at most h_F.
            identity = np.eye(state.shape[1])
            envelope = np.empty(F + 1)
            inflation = 1 + (state.shape[1] + 2) * MACHINE_EPSILON
            norm_m = np.abs(flow.generator.hi).sum(axis=0).max() * inflation
            envelope[F] = math.exp(math.ldexp(norm_m * d.h, -F))
            for j in range(F, 0, -1):
                norm = np.linalg.norm(identity + d.E[j], 1) * inflation
                envelope[j - 1] = envelope[j] * max(1., norm) * inflation
            flow_bound = envelope, norm_m, flow.guard_abs.max(axis=1)
        envelope, norm_m, row_norm = flow_bound
        field = np.zeros_like(state)
        field[:, :n] = flow.generator @ state
        curvature = float(np.abs((flow.generator @ field)[0]).sum())
        g, slope, _, uncertainty = observation[:4]
        dt = math.ldexp(d.h, -level)
        mag = np.abs(state[0]).sum()
        arithmetic = (2 * state.shape[1] + 2) * PAIR_UNIT
        curvature += arithmetic * norm_m ** 2 * mag
        slope_error = arithmetic * row_norm * norm_m * mag
        # Taylor remainder uses z''(t) = exp(M t) M^2 z(0).
        upper = g + uncertainty + dt * (np.maximum(0., slope + slope_error)
                                        + .5 * dt * envelope[level] * curvature * row_norm)
        return (candidates & ~(upper < 0.)).any()

    def hump(left_sample, right_sample):
        # a guard rising at the left end and falling at the right end beyond the arithmetic uncertainty of the slopes
        maximum = (left_sample[1] > left_sample[4]) & (right_sample[1] < -right_sample[4])
        if supp is not None:
            maximum &= armed | ~supp
        return options.hump and maximum.any(), maximum

    def make_event(left, right, right_sample, tick, level, tolerance=None):
        ev = _Event()
        crossed = crossing(right_sample[0], right_sample[2] if tolerance is None else tolerance)
        ev.precise_z = right
        ev.precise_dt = math.ldexp(d.h, -L)       # the grid step of the located crossing
        ev.precise_contact = trajectory, d, left
        hits = np.flatnonzero(crossed)
        gl = sample(left)[0]
        ev.bracketed_guard = (int(hits[0]) if len(hits) == 1 and gl[hits[0]] <= 0 <= right_sample[0][hits[0]]
                              else None)
        ev.z = right[0].copy()
        ev.zlo = left[0].copy()
        ev.dz = pair_minus(right, origin)[0]
        ev.crossed = crossed
        ev.armed = armed.copy()
        return ev, tick + (full >> level)

    def resolve(left, left_sample, tick):
        """A tile of the Taylor level whose right end has crossed or whose interior maximum is not excluded: its
        grid points are read with the event tolerances of the tile's left end (the band of the tile)."""
        tile = _TaylorTile(trajectory, left, F, L)
        relevant = np.ones(len(armed), dtype=bool) if supp is None else (armed | ~supp)
        target = np.where(armed, 0.0, UNARMED_THRESHOLD_FACTOR * left_sample[2])
        samples = {}

        def crossed_at(j):
            if j not in samples:
                state = tile.state(j)
                samples[j] = state, sample(state)
            observation = samples[j][1]
            return bool(crossing(observation[0], left_sample[2]).any())

        j = tile.first_crossing(np.flatnonzero(relevant), target, crossed_at)
        if j is None:
            return None
        right, right_sample = samples[j]
        before = tile.state(j - 1) if j > 1 else left
        arm(sample(before))
        return make_event(before, right, right_sample, tick + (j - 1) * (full >> L), L, left_sample[2])

    def search(left, left_sample, right, right_sample, level, tick):
        crossed = crossing(right_sample[0], right_sample[2])
        maybe, maximum = hump(left_sample, right_sample)
        maybe = maybe and maximum_can_cross(left, left_sample, level, maximum)
        if crossed.any() or maybe:
            if level < F:
                child = level + 1
                mid, g, slope = trajectory.step_observe(left, child)
                mid_sample = sample(mid, g, slope)
                found = search(left, left_sample, mid, mid_sample, child, tick)
                if found is not None:
                    return found
                return search(mid, mid_sample, right, right_sample, child, tick + (full >> child))
            found = resolve(left, left_sample, tick)
            if found is not None:
                return found
            if crossed.any():
                # the tile's end has crossed on the table step: its last grid point
                arm(sample(left))
                return make_event(left, right, right_sample, tick + (full >> level) - (full >> L), L)
        arm(right_sample)
        return None

    def opening(base, base_sample, last):
        """The doubling tiles of the opening block, 0 .. h 2^-F .. h 2^-last, read from the opening state at once;
        returns (event, tick, state, sample) with the state at h 2^-last when no guard crosses."""
        levels = list(range(F, last - 1, -1))
        ends, g, slope = trajectory.steps_observe(base, levels)
        envelope = flow.envelope(ends[0])
        guard_spread, slope_spread = flow.guard_abs @ envelope, slope_abs @ envelope
        tolerance = event_tolerance((flow.guard_abs @ np.abs(ends[0])).T, tolc, cap).T
        nonlocal armed
        # the tiles before the first one whose end has crossed or whose ends bracket a rising-falling guard are passed
        # at once: only their arming carries over (as search does on a tile without a crossing or an interior maximum)
        arming = (g < -tolerance) | (current_guard[:, None] & (g < -noise * guard_spread))
        armed_before = np.empty_like(arming)
        armed_before[:, 0] = armed
        if len(levels) > 1:
            armed_before[:, 1:] = armed[:, None] | np.logical_or.accumulate(arming, axis=1)[:, :-1]
        crossed = np.where(armed_before, g >= 0, g > UNARMED_THRESHOLD_FACTOR * tolerance)
        if supp is not None:
            crossed &= armed_before | ~supp[:, None]
        left_slope = np.column_stack((base_sample[1], slope[:, :-1]))
        left_spread = np.column_stack((base_sample[4], noise * slope_spread[:, :-1]))
        rising = options.hump & (left_slope > left_spread) & (slope < -noise * slope_spread)
        if supp is not None:
            rising &= armed_before | ~supp[:, None]
        flagged = np.flatnonzero(crossed.any(axis=0) | rising.any(axis=0))
        first = int(flagged[0]) if len(flagged) else len(levels)
        if first:
            armed = armed_before[:, first - 1] | arming[:, first - 1]
        tick = sum(full >> (F if index == 0 else levels[index] + 1) for index in range(first))
        left, left_sample = base, base_sample
        if first:
            index = first - 1
            left = ends[:, :, index]
            left_sample = (g[:, index], slope[:, index], tolerance[:, index], noise * guard_spread[:, index],
                           noise * slope_spread[:, index])
        for index, level in enumerate(levels):
            if index < first:
                continue
            right = ends[:, :, index]
            right_sample = (g[:, index], slope[:, index], tolerance[:, index], noise * guard_spread[:, index],
                            noise * slope_spread[:, index])
            width = F if index == 0 else level + 1
            found = search(left, left_sample, right, right_sample, width, tick)
            if found is not None:
                return found + (None, None)
            tick += full >> width
            left, left_sample = right, right_sample
        return None, tick, left, left_sample

    previous = trajectory.opening
    start_sample = sample(previous)
    # Resolved forward conduction arms the current zero crossing even when its
    # two terminal voltages nearly cancel in the conducting branch equation.
    armed = armed | (current_guard & (start_sample[0] < -start_sample[3]))
    tail = dyadic_bits(rem / d.h, L) if rem else []
    tick = 0
    for block in range(K + bool(tail)):
        is_full = block < K
        levels = [0] if is_full else list(tail)
        tick = 0
        if block == 0 and options.scan and levels and levels[0] <= F:
            # the first block opens on a change of configuration: its exponential layer is read on tiles doubling
            # away from the opening
            event, tick, right, right_sample = opening(previous, start_sample, levels[0])
            if event is not None:
                break
            previous, start_sample = right, right_sample
            levels = levels[1:]
        for level in levels:
            if level > F:
                # the remainder below the Taylor level: one Taylor tile read at its grid point
                break
            right, g, slope = trajectory.step_observe(previous, level)
            right_sample = sample(right, g, slope)
            found = search(previous, start_sample, right, right_sample, level, tick)
            if found is not None:
                event, tick = found
                break
            previous, start_sample = right, right_sample
            tick += full >> level
        else:
            level = None
        if event is None and level is not None and level > F:
            # the bits below the Taylor level: their sum is one point of the grid of a Taylor tile
            fine = sum(1 << (L - l) for l in levels if l > F)
            tile = _TaylorTile(trajectory, previous, F, L)
            j = fine >> 0
            # every point up to the remainder is searched like a crossing inside the tile
            relevant = np.ones(len(armed), dtype=bool) if supp is None else (armed | ~supp)
            target = np.where(armed, 0.0, UNARMED_THRESHOLD_FACTOR * start_sample[2])
            samples = {}

            def crossed_at(i):
                if i not in samples:
                    state = tile.state(i)
                    samples[i] = state, sample(state)
                return bool(crossing(samples[i][1][0], start_sample[2]).any())

            hit = tile.first_crossing(np.flatnonzero(relevant), target, crossed_at)
            if hit is not None and hit <= j:
                right, right_sample = samples[hit]
                before = tile.state(hit - 1) if hit > 1 else previous
                arm(sample(before))
                event, _ = make_event(before, right, right_sample, tick, L, start_sample[2])
                tick += (hit - 1) * (full >> L)
                tick += full >> L
                break
            right = tile.state(j) if j not in samples else samples[j][0]
            right_sample = sample(right)
            arm(right_sample)
            previous, start_sample = right, right_sample
            tick += j * (full >> L)
        if event is not None:
            break
        z = previous[0].copy()
        if is_full:
            completed += 1
            if dtr:
                ops.observe_current(a, start_sample[0])
            if scales.maximum is not None:
                np.maximum(scales.maximum, np.abs(z[:n]), out=scales.maximum)
            if grid is not None:
                grid.append(z[None, :])
            if Jz is not None:
                Jz = Jz + d.E[0] @ Jz
    if event is not None or tail:
        path = [level for level in range(L + 1) if tick & (full >> level)]
    dz = pair_minus(previous, origin)[0]
    return event, path, armed, Jz, completed, z, dz, previous if event is None else event.precise_z


class ResolutionPolicy:
    """Mode of the configuration resolution: allow_jump = the instantaneous solver decides state jumps (run start,
    source step); exact = the state is exact (a run start: no event-location error), the pairs are decided with the
    arithmetic bound (resolution 'exact', lcp module docstring) -- a crossing ahead of the start, however close, is a
    later instant located by its event function, not part of the start."""
    allow_jump = False
    exact = False


# Read flat pickles of the combined policy and propagation handoff.
IntervalState = ResolutionPolicy


def track_diode_currents(maxima, monitored, G):
    """running maximum (per run) of the on-state current of every diode with a finite r_on > 0:
    G = event-function values of configuration a at time points (rows) or one point; the on-diode
    current functions hold -i"""
    dm = maxima
    if dm is None:
        return
    current_rows, elements, _ = monitored
    if not len(current_rows):
        return
    v = -G[..., current_rows]
    if v.ndim > 1:
        if not v.shape[0]:
            return
        v = v.max(axis=0)
    el = elements
    dm[el] = np.maximum(dm[el], v)


def event_knees(maxima, monitored):
    """per-function knee of the near-ideal reduction of the event tolerances of configuration a (see
    the _NI_* constants and _ni_knee): _NI_THG I_j for the current functions (turn-off, recovery
    monitor) of the conducting diode j, inf elsewhere -- the turn-on (voltage) functions of
    non-conducting diodes keep the classic tolerance (their v_ak - vf has the scale of the node
    voltages, no cancellation); None when no conducting diode of a has a current scale yet"""
    dm = maxima
    if dm is None:
        return None
    current_rows, elements, count = monitored
    if not len(current_rows):
        return None
    Ij = dm[elements]
    ok = Ij > 0.0
    if not ok.any():
        return None
    cap = np.full(count, INF)
    cap[current_rows[ok]] = NEAR_IDEAL_CURRENT_FRACTION * Ij[ok]
    return cap


def constraint_bands(rows, viq, time_tolerance, z):
    """consistency bands of the configuration resolution (_violations, relax 1) in state z: b_i of the
    on-state current of every diode (incl. the current the voltage band drives through it), b_v of its v_ak - vf"""
    M, current, voltage, abs_current, abs_voltage, sensitivity = rows
    az = np.abs(z)
    f = M @ z
    sc = viq
    dt = time_tolerance
    ti = RESOLUTION_RELATIVE_TOLERANCE * (abs_current @ az) + (CIRCUIT_SCALE_FLOOR * sc[1] if sc is not None else 0.0)
    tv = RESOLUTION_RELATIVE_TOLERANCE * (abs_voltage @ az) + (CIRCUIT_SCALE_FLOOR * sc[0] if sc is not None else 0.0)
    capi = 1e-6 * sc[1] if sc is not None else 0.0
    capv = 1e-6 * sc[0] if sc is not None else 0.0
    bi = ti + np.minimum(np.abs(current @ f) * dt, capi)
    bv = tv + np.minimum(np.abs(voltage @ f) * dt, capv)
    return np.maximum(bi, bv * sensitivity), bv


def constraint_violations(rows, nsw, nd, charge_states, viq, time_tolerance, z, key):
    """indices of the pairs (diodes) whose mode in configuration `key` is inconsistent with z: the lexicographic verdict
    of the instantaneous solver (lcp.pair_verdicts, resolution 'instant')."""
    return violated_pairs(rows, nsw, nd, charge_states, viq, time_tolerance, z, key)


def _constraint_inconsistent(a, z):
    """Whether a configuration's ideal loop or cut-set constraint is violated."""
    if a.cons_x is None:
        return False
    n = a.cons_x.shape[1]
    residual = a.cons_x @ z[:n] + a.cons_u @ z[n:]
    scale = np.abs(a.cons_x) @ np.abs(z[:n]) + np.abs(a.cons_u) @ np.abs(z[n:])
    return bool(np.any(np.abs(residual) > LCP_CONSTRAINT_RTOL * np.maximum(scale, 1e-300)))


def try_configuration(lookup, k):
    try:
        return lookup(k)
    except SingularConfigError:
        return None


def interpolate_bracket(E, Cev, h, level, stop, z_lo, z_hi, path_lo, path_hi, z0, dz_lo, dz_hi, armed, supp,
                        tm, th, ta, thresholds, verify, counts):
    """Safeguarded secant / inverse-quadratic probes on the dyadic prefix tree of a regular bracket
    (PWLSIM_EVENT_SEARCH=interpolation|verified). Leaf j of the depth-d tree is the state after the binary
    digits of j taken as accepted low sub-steps from the coarsest level down - the bisection's own operands in
    its own order - so a probe at j is reached by one mat-vec per digit not yet cached. Up to five probes
    narrow the leaf interval to one leaf; then the bisection's decisions are replayed in their original order
    (arming updates at every accepted low; with verify also every crossed midpoint is checked), and any
    disagreement returns None (the plain bisection runs). Returns ((z_lo, dz_lo, off, path_lo),
    (z_hi, dz_hi, cap, path_hi), level + depth, armed, th, ta) or None."""
    depth = min(stop - level, 25)
    if depth < 5:
        return None
    nbin = 1 << depth
    active = np.isfinite(th)
    if not active.any():
        return None
    initial = th[active]
    scale = np.maximum(np.maximum(np.abs((Cev @ z_lo)[active] - initial), np.abs((Cev @ z_hi)[active] - initial)),
                       1e-300)

    def sign(z):
        return float(np.max(((Cev @ z)[active] - initial) / scale))
    fl, fr = sign(z_lo), sign(z_hi)
    if not (fl < 0 <= fr):
        return None
    counts['trials'] += 1
    track = z0 is not None
    cache = {0: (z_lo, dz_lo, 0.0, list(path_lo)), nbin: (z_hi, dz_hi, h * 2.0 ** (-level), list(path_hi))}

    def at(index):
        node = cache.get(index)
        if node is not None:
            return node
        bit = index & -index                    # the prefix without the lowest set digit
        lev = level + depth - (bit.bit_length() - 1)
        z, dz, offset, path = at(index - bit)
        inc = E[lev] @ z
        if track:
            dz = dz + inc
            z = z0 + dz
        else:
            z, dz = z + inc, None
        node = cache[index] = (z, dz, offset + h * 2.0 ** (-lev), path + [lev])
        counts['matvecs'] += 1
        return node
    left, right, third = 0, nbin, None
    for _ in range(5):
        if right - left <= 1:
            break
        x = left - fl * (right - left) / (fr - fl)
        if third is not None:
            c, fc = third
            den = ((fl - fr) * (fl - fc), (fr - fl) * (fr - fc), (fc - fl) * (fc - fr))
            if all(den):
                q = left * fr * fc / den[0] + right * fl * fc / den[1] + c * fl * fr / den[2]
                if left < q < right:
                    x = q
        if not np.isfinite(x):
            return None
        index = max(left + 1, min(right - 1, int(round(x))))
        f = sign(at(index)[0])
        if not np.isfinite(f):
            return None
        if f >= 0:
            third, right, fr = (right, fr), index, f
        else:
            third, left, fl = (left, fl), index, f
    if right - left != 1:
        return None
    low, high = 0, nbin                         # replay of the bisection's decisions, original order
    while high - low > 1:
        mid = (low + high) // 2
        crossed = mid >= right
        if verify or not crossed:
            gm = Cev @ at(mid)[0]
            if (gm >= th).any() != crossed:
                return None
            if not crossed and (gm < ta).any():
                armed = armed | (gm < -tm)
                una = ~armed if supp is None else (~armed & ~supp)
                th, ta = thresholds(armed, una)
        if crossed:
            high = mid
        else:
            low = mid
    lo, hi = at(left), at(right)
    if not (Cev @ hi[0] >= th).any():
        return None
    counts['hits'] += 1
    counts['levels'] += depth
    return lo, hi, level + depth, armed, th, ta


def bisect_event(n, event_cap, bisect_rtol, scale_vector,
        rows, steps, z_lo, path_lo, lev, z_hi, path_hi, armed, Lb, supp=None, tolc=0.0, z0=None, dz_lo=None, dz_hi=None, cap=None,
        search=None):
    """bisection on the exact solution (one mat-vec per halving).  The bracket starts at
    z_lo (not crossed) and ends at z_hi (crossed) a time 'cap' later (default h 2^-lev);
    candidates beyond the end of the bracket are skipped, so the bracket need not be one
    dyadic step (interior-maximum brackets).  Continues beyond the time tolerance (level Lb)
    until the change of every state across the bracket is below 1e-10 of that state's
    scale (fast transients sweeping CQ breakpoints / diode thresholds), at most to level L.
    With z0 (and dz_lo, dz_hi = z_lo - z0, z_hi - z0 computed as sums of increments) the
    states are formed as z0 + accumulated increment (precise slow-state changes)."""
    h, E, levels = steps
    Cev, Cabs, matrix = rows
    path_lo = list(path_lo)
    tm = _tolg(Cabs @ np.abs(z_lo), tolc, event_cap)    # tolerance fixed over the bracket
    thr = UNARMED_THRESHOLD_FACTOR * tm
    una = ~armed if supp is None else (~armed & ~supp)

    def thresholds(armed, una):
        # crossing: g >= 0 (armed), g > thr (unarmed, not suppressed); arming: g < -tm
        th = np.where(armed, 0.0, np.where(una, np.nextafter(thr, INF), INF))
        ta = np.where(armed, -INF, -tm)
        return th, ta

    th, ta = thresholds(armed, una)
    xsc = None
    if cap is None:
        cap = h * 2.0 ** (-lev)
    off = 0.0                  # time of z_lo after the bracket start
    track = z0 is not None
    counts = None
    if search is not None:
        # PWLSIM_EVENT_SEARCH (opt-in): 'bisection' only counts mat-vecs; 'interpolation' / 'verified' first
        # probe the regular bracket's dyadic leaves (interpolate_bracket), then the loop below continues
        mode, counts = search
        if mode in ('interpolation', 'verified') and cap == h * 2.0 ** (-lev):
            found = interpolate_bracket(E, Cev, h, lev, min(Lb, levels), z_lo, z_hi, path_lo, path_hi, z0, dz_lo,
                                        dz_hi, armed, supp, tm, th, ta, thresholds, mode == 'verified', counts)
            if found is not None:
                (z_lo, dz_lo, off, path_lo), (z_hi, dz_hi, cap, path_hi), lev, armed, th, ta = found
                una = ~armed if supp is None else (~armed & ~supp)
    for l in range(lev + 1, levels + 1):
        if l > Lb:
            if n == 0:
                break
            if xsc is None:
                xsc = np.maximum(np.maximum(np.abs(z_hi[:n]), np.abs(z_lo[:n])),
                                 scale_vector()) * bisect_rtol + 1e-300
            if np.all(np.abs(z_hi[:n] - z_lo[:n]) <= xsc):
                break
        tl = h * 2.0 ** (-l)
        if off + tl >= cap * (1.0 - 1e-15):
            continue                                  # beyond (or at) the bracket end
        inc = E[l] @ z_lo
        if counts is not None:
            counts['matvecs'] += 1
        if track:
            dm = dz_lo + inc
            zm = z0 + dm
        else:
            zm = z_lo + inc
        gm = Cev @ zm
        if (gm >= th).any():
            z_hi = zm
            path_hi = path_lo + [l]
            cap = off + tl
            if track:
                dz_hi = dm
        else:
            z_lo = zm
            path_lo.append(l)
            off += tl
            if track:
                dz_lo = dm
            if (gm < ta).any():
                armed = armed | (gm < -tm)
                una = ~armed if supp is None else (~armed & ~supp)
                th, ta = thresholds(armed, una)
    g = Cev @ z_hi
    tg = _tolg(Cabs @ np.abs(z_hi), tolc, event_cap)
    crossed = np.where(armed, g >= 0, g > UNARMED_THRESHOLD_FACTOR * tg)
    if supp is not None:
        crossed &= armed | ~supp
    # simultaneous crossings: armed functions within the resolution tolerance of zero that
    # are increasing cross at the same instant
    near = ~crossed & armed & (g >= -(RESOLUTION_RELATIVE_TOLERANCE / EVENT_RELATIVE_TOLERANCE) * tg)
    if near.any():
        f = matrix @ z_hi
        gd = Cev @ f
        crossed = crossed | (near & (gd > RESOLUTION_RELATIVE_TOLERANCE * (Cabs @ np.abs(f))))
    ev = _Event()
    ev.z = z_hi
    ev.crossed = crossed
    ev.zlo = z_lo
    ev.armed = armed
    ev.dz = dz_hi
    return ev, path_hi


def interior_maximum(rows, steps, Rz, Rd, G, D, TOL, lev, armed0, supp, Lb):
    """interior maxima of event functions between consecutive exact states (state events
    whose threshold excursion is shorter than one grid interval).  Rz[i] (i = 0..m) are
    states in time order, interval (i-1, i) is one dyadic step of level lev[i-1]; G, D are
    the event functions and their exact time derivatives at the rows, TOL the rounding
    tolerances.  A function that is below its threshold at both ends of an interval, rising
    at the left end and falling at the right end has a maximum inside; when the tangent-line
    bound of that maximum (with a factor 2 margin) reaches the threshold, the maximum is
    located by bisection on the exact derivative and its value is checked.  Returns
    (i, path, z_star, dz_star, cap) for the first interval i with a crossing maximum (the
    event lies between Rz[i-1] and the maximum, a time 'cap' after Rz[i-1]) or None."""
    Cev, derivatives = rows
    h, exponentials, _ = steps
    m = G.shape[0] - 1
    if m < 1:
        return None
    neg = G < -TOL
    cum = np.logical_or.accumulate(neg, axis=0) | armed0[None, :]
    thr = np.where(cum[:-1], 0.0, UNARMED_THRESHOLD_FACTOR * TOL[:-1])         # threshold seen from the left
    cand = (D[:-1] > 0.0) & (D[1:] < 0.0) & (G[:-1] < thr) & (G[1:] < thr)
    if supp is not None:
        cand &= ~supp[None, :] | cum[:-1]
    if not cand.any():
        return None
    dt = h * 2.0 ** (-np.asarray(lev, dtype=float))[:, None]
    g0, g1, d0, d1 = G[:-1], G[1:], D[:-1], D[1:]
    with np.errstate(divide='ignore', invalid='ignore'):
        s = np.clip((g1 - g0 - d1 * dt) / (d0 - d1), 0.0, dt)
    gt = g0 + d0 * s
    cand &= (2.0 * gt - np.maximum(g0, g1)) >= thr
    if not cand.any():
        return None
    E = exponentials
    CevM = derivatives
    for i, j in zip(*np.nonzero(cand)):
        l0 = int(lev[i])
        if l0 >= Lb:
            continue
        z = Rz[i]
        dz = Rd[i]
        path = []
        off = 0.0
        for l in range(l0 + 1, Lb + 1):
            inc = E[l] @ z
            zm = z + inc
            if CevM[j] @ zm > 0.0:
                z = zm
                dz = dz + inc
                path.append(l)
                off += h * 2.0 ** (-l)
        gmax = Cev[j] @ z
        thr_j = thr[i, j]
        if gmax >= thr_j and (gmax > 0.0 or thr_j > 0.0):
            return i + 1, path, z, dz, off
    return None


first_crossing = _first_cross
event_tolerance = _tolg


def _stiff_guard_roundoff(flow, d):
    # the pair unit of the precise flow (precise.PAIR_UNIT), over the products and steps that made a state
    return flow.size * PAIR_UNIT * max(1., d.normM * d.h, d.L)


def _unresolved_precise_contacts(crossing, limit):
    """Test the height of a candidate contact along its pair trajectory: a guard that crossed within its arithmetic
    uncertainty and does not rise beyond it before it turns (inside the Taylor tile from the crossing by its
    polynomial, then on tiles doubling up to `limit`) is a contact."""
    trajectory, d, left = crossing.precise_contact
    flow = trajectory.flow
    z = crossing.precise_z
    g0, slope0 = trajectory.observe(z)
    h, top = d.h, flow.top
    factor = _stiff_guard_roundoff(flow, d)
    uncertainty = factor * (flow.guard_abs @ flow.envelope(z[0]))
    fine = math.ldexp(h, -d.L)

    def peak_exceeds(i, lo, level):
        for finer in range(level + 1, top + 1):
            mid = trajectory.step(lo, finer)
            value, slope = trajectory.observe(mid)
            if value[i] > uncertainty[i]:
                return True
            if slope[i] > 0.:
                lo = mid
        tile = _TaylorTile(trajectory, lo, top, d.L)
        c = tile.coef[0][i]
        u = np.linspace(0.0, 1.0, 65)
        return bool(np.polynomial.polynomial.polyval(u, c).max() > uncertainty[i])

    for i in np.flatnonzero(crossing.crossed & (g0 <= uncertainty)):
        if slope0[i] <= 0.:
            # The crossing bracket is one tile of the finest grid. Its left
            # tangent bounds the unresolved height at a turning point inside.
            gl, dl = trajectory.observe(left)
            if max(g0[i], gl[i] + max(0., dl[i]) * fine) <= uncertainty[i]:
                yield i
            continue
        # inside the Taylor tile that starts at the crossing, then on tiles doubling away from it: a rising guard
        # beyond its band establishes a real excursion
        tile = _TaylorTile(trajectory, z, top, d.L)
        c = tile.coef[0][i]
        width = math.ldexp(h, -top)
        span = min(1.0, limit / width) if width > 0 else 1.0
        u = np.linspace(0.0, span, 65)
        values = np.polynomial.polynomial.polyval(u, c)
        if values.max() > uncertainty[i]:
            continue
        slopes = np.polynomial.polynomial.polyval(u, np.polynomial.polynomial.polyder(c))
        if (slopes <= 0.).any() or span < 1.0:
            yield i
            continue
        prev = tile.state(tile.grid)
        elapsed = width
        for level in range(top, 0, -1):
            step = math.ldexp(h, -level)
            if elapsed + step > limit:
                break
            nxt = trajectory.step(prev, level)
            value, slope = trajectory.observe(nxt)
            if value[i] > uncertainty[i]:
                break
            if slope[i] <= 0.:
                if not peak_exceeds(i, prev, level):
                    yield i
                break
            prev = nxt
            elapsed += step


def unresolved_contacts(configuration, crossing, start, limit, state_scale=None):
    """Find candidate roots whose local maximum is inside propagation roundoff.

    The roundoff of g = Cev z is set by the magnitudes the state components carried over the run (their propagation
    error accumulates from there), not only by their values at the interval start: an interval that starts at the
    contact itself has |start| ~ 0 in the touching components.  The scale therefore takes, per state component, the
    larger of |start| + |z - start| and the run's state scale (state_scale_vector)."""
    if hasattr(crossing, 'precise_contact'):
        yield from _unresolved_precise_contacts(crossing, limit)
        return
    a = configuration
    z = crossing.z
    f = a.M @ z
    ddz = a.M @ f
    indices = np.flatnonzero(crossing.crossed)
    mag = None
    for i in indices:
        row = a.Cev[i]
        curvature = row @ ddz
        if curvature >= 0.0:
            continue
        slope = row @ f
        turn = None if slope <= 0.0 else -slope / curvature
        if turn is not None and turn * 2.0 > limit:
            continue
        if mag is None:
            mag = np.abs(start) + np.abs(z - start)
            scale = state_scale() if callable(state_scale) else state_scale
            if scale is not None and len(scale):
                k = len(scale)
                np.maximum(mag[:k], scale, out=mag[:k])
        g = row @ z
        uncertainty = 8.0 * MACHINE_EPSILON * (a.Cabs[i] @ mag)
        if g > uncertainty:
            continue
        if turn is None:
            if g - 0.5 * slope * (slope / curvature) <= uncertainty:
                yield i
            continue
        if g + 0.5 * slope * turn > 4.0 * uncertainty:
            continue
        lo, hi = 0.0, 2.0 * turn
        if a.CevM[i] @ (z + expm_e(a.M, hi) @ z) > 0.0:
            continue
        for _ in range(12):
            mid = 0.5 * (lo + hi)
            if a.CevM[i] @ (z + expm_e(a.M, mid) @ z) > 0.0:
                lo = mid
            else:
                hi = mid
        maximum = g + row @ (expm_e(a.M, 0.5 * (lo + hi)) @ z)
        if maximum <= uncertainty:
            yield i


def start_configuration(policy, start, z, key, Jz, exact=True):
    """consistent configuration and state at the start of a run: the instantaneous solver decides the configuration
    including the state jumps the start state needs (policy.allow_jump: an impulse through an ideal pair is admissible
    only in its conducting direction, lcp module docstring), and `start` projects onto the constraints of the
    configurations it enters, iterated to a fixed point.  Such a start state is only an initial value (warm start,
    Newton iterate), never a state reached during a run, where a jump beyond the allowance is not admissible."""
    policy.allow_jump = True
    # exact: the start state carries no event-location error (a time instant, not a section crossing located by the
    # event search: there the start is the state of a located event and keeps the band of the instant)
    policy.exact = bool(exact)
    try:
        return start(z, key, Jz)
    finally:
        policy.allow_jump = False
        policy.exact = False
