from .kernels import dyadic_bits, expm_e, near_ideal_knee
from decimal import localcontext
import math
import numpy as np
from .constants import (EV_DOFF, EV_IRR, INF, MACHINE_EPSILON, CIRCUIT_SCALE_FLOOR, UNARMED_THRESHOLD_FACTOR,
    EXTENDED_UNIT, NEAR_IDEAL_NOISE_FACTOR, NEAR_IDEAL_CURRENT_FRACTION, EVENT_RELATIVE_TOLERANCE,
    RESOLUTION_RELATIVE_TOLERANCE)
from .errors import SingularConfigError
from .lcp import LCP_CONSTRAINT_RTOL, violated_pairs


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
    __slots__ = ('t', 'z', 'crossed', 'zlo', 'armed', 'dz', 'precise_z', 'precise_contact', 'bracketed_guard')


def scan_stiff_guards(trajectory, a, d, z_a, K, rem, armed, supp, tolc, cap, options,
                      scales, ops, grid, Jz, n, dtr):
    """Walk the finite-time state and project each guard before rounding its value."""
    L = d.L
    full = 1 << L
    previous = trajectory.start
    origin = previous
    path = []
    event = None
    z = z_a
    completed = 0

    current_guard = options.near_ideal & ((a.ev_kind == EV_DOFF) | (a.ev_kind == EV_IRR))
    noise = _stiff_guard_roundoff(trajectory, d)

    def sample(state):
        g, derivative = trajectory.observe(state)
        scale = trajectory.flow.guard_abs @ np.abs(np.asarray(state, dtype=float))
        tolerance = event_tolerance(scale, tolc, cap)
        return g, derivative, tolerance, noise * scale

    def crossing(g, tolerance):
        crossed = np.where(armed, g >= 0, g > UNARMED_THRESHOLD_FACTOR * tolerance)
        return crossed if supp is None else crossed & (armed | ~supp)

    flow_bound = None

    def maximum_can_cross(state, observation, level, candidates):
        nonlocal flow_bound
        flow = trajectory.flow
        if flow_bound is None:
            # Each t in [0, h_l] is a sum of optional finer dyadic times
            # and a residual at most h_L.
            identity = np.eye(len(state))
            envelope = np.empty(L + 1)
            inflation = 1 + (len(state) + 2) * MACHINE_EPSILON
            norm_m = np.linalg.norm(np.asarray(flow.M, dtype=float), 1) * inflation
            envelope[L] = math.exp(math.ldexp(norm_m * d.h, -L))
            for j in range(L, 0, -1):
                norm = np.linalg.norm(identity + d.E[j], 1) * inflation
                envelope[j - 1] = envelope[j] * max(1., norm) * inflation
            flow_bound = envelope, norm_m, flow.guard_abs.max(axis=1)
        envelope, norm_m, row_norm = flow_bound
        with localcontext() as context:
            context.prec = flow.precision
            field = flow.M @ state
            curvature = float(sum(abs(flow.M @ field)))
        g, slope, _, uncertainty = observation
        dt = math.ldexp(d.h, -level)
        mag = np.abs(np.asarray(state, dtype=float)).sum()
        arithmetic = (2 * len(state) + 2) * EXTENDED_UNIT
        curvature += arithmetic * norm_m ** 2 * mag
        slope_error = arithmetic * row_norm * norm_m * mag
        # Taylor remainder uses z''(t) = exp(M t) M^2 z(0).
        upper = g + uncertainty + dt * (np.maximum(0., slope + slope_error)
                                        + .5 * dt * envelope[level] * curvature * row_norm)
        return (candidates & ~(upper < 0.)).any()

    def search(left, left_sample, right, right_sample, level, tick):
        nonlocal armed
        gr, dr, tr, uncertainty = right_sample
        crossed = crossing(gr, tr)
        dl = left_sample[1]
        # A guard rising at one end and falling at the other may cross and
        # return before the right endpoint. Search the earlier half first.
        maximum = (dl > 0) & (dr < 0)
        if supp is not None:
            maximum &= armed | ~supp
        hump = (options.hump and maximum.any() and
                maximum_can_cross(left, left_sample, level, maximum))
        if (crossed.any() or hump) and level < L:
            child = level + 1
            mid = trajectory.step(left, child)
            mid_sample = sample(mid)
            found = search(left, left_sample, mid, mid_sample, child, tick)
            if found is not None:
                return found
            return search(mid, mid_sample, right, right_sample, child, tick + (full >> child))
        if crossed.any():
            ev = _Event()
            ev.precise_z = right
            ev.precise_contact = trajectory, d, left
            hits = np.flatnonzero(crossed)
            ev.bracketed_guard = (int(hits[0]) if len(hits) == 1 and left_sample[0][hits[0]] <= 0 <= gr[hits[0]]
                                  else None)
            ev.z = np.asarray(right, dtype=float)
            ev.zlo = np.asarray(left, dtype=float)
            ev.dz = np.asarray(right - origin, dtype=float)
            ev.crossed = crossed
            ev.armed = armed.copy()
            return ev, tick + (full >> level)
        armed = armed | (gr < -tr) | (current_guard & (gr < -uncertainty))
        return None

    start_sample = sample(trajectory.opening)
    # Resolved forward conduction arms the current zero crossing even when its
    # two terminal voltages nearly cancel in the conducting branch equation.
    armed = armed | (current_guard & (start_sample[0] < -start_sample[3]))
    tail = dyadic_bits(rem / d.h, L) if rem else []
    for block in range(K + bool(tail)):
        is_full = block < K
        levels = [0] if is_full else tail
        if block == 0 and options.scan and levels:
            first = levels[0]
            # The first block opens on a change of configuration. Resolve its
            # exponential layer with steps doubling away from the opening.
            levels = [L] + list(range(L, first, -1)) + levels[1:]
        tick = 0
        for level in levels:
            right = trajectory.step(previous, level)
            right_sample = sample(right)
            found = search(previous, start_sample, right, right_sample, level, tick)
            if found is not None:
                event, tick = found
                break
            previous, start_sample = right, right_sample
            tick += full >> level
        if event is not None:
            break
        z = np.asarray(previous, dtype=float)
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
    dz = np.asarray(previous - origin, dtype=float)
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


def _stiff_guard_roundoff(trajectory, d):
    # the unit of the extended arithmetic of both backends (precise.EXTENDED_UNIT)
    return len(trajectory.start) * EXTENDED_UNIT * max(1., d.normM * d.h, d.L)


def _unresolved_precise_contacts(crossing, limit):
    """Test the height of a candidate contact along its unrounded local trajectory."""
    trajectory, d, left = crossing.precise_contact
    z = crossing.precise_z
    g0, slope0 = trajectory.observe(z)
    h, depth = d.h, d.L
    # Error in the finest exponential is amplified by its repeated squarings.
    # Count those doublings and the row products in the arithmetic that made z.
    factor = _stiff_guard_roundoff(trajectory, d)
    scale = np.asarray(abs(trajectory.flow.guards) @ abs(z), dtype=float)
    uncertainty = factor * scale

    def peak_exceeds(i, lo, level):
        for fine in range(level + 1, depth + 1):
            mid = trajectory.step(lo, fine)
            value, slope = trajectory.observe(mid)
            if value[i] > uncertainty[i]:
                return True
            if slope[i] > 0.:
                lo = mid
        return False

    for i in np.flatnonzero(crossing.crossed & (g0 <= uncertainty)):
        if slope0[i] <= 0.:
            # The crossing bracket is already one finest tile. Its left
            # tangent bounds the unresolved height at a turning point inside.
            gl, dl = trajectory.observe(left)
            if max(g0[i], gl[i] + max(0., dl[i]) * math.ldexp(h, -depth)) <= uncertainty[i]:
                yield i
            continue
        prev = z
        # From the crossing examine a finest step, then double the elapsed
        # range. A rising guard beyond its band establishes a real excursion.
        elapsed = 0.
        for level in [depth] + list(range(depth, 0, -1)):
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
