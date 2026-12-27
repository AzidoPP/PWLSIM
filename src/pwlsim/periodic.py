import math
import numpy as np
import warnings
from .constants import INF, MACHINE_EPSILON, RESOLUTION_RELATIVE_TOLERANCE, _SHOOT_FLOOR, EV_TRIG
from .conserved import conservation_graph, held_quantities
from .errors import (
    ConvergenceError, EventDensityError, InputError, PWLError, StructureError, SymmetryError, UnstableOrbitError,
)
from .events import crossing_time_gradient
from .record import Recorder
from .run_state import RunState


def _cycle_period(seq, pmax=8):
    """smallest p >= 1 such that the last 2p entries of seq repeat with period p, else None"""
    for p in range(1, pmax + 1):
        if len(seq) >= 2 * p and all(seq[-1 - i] == seq[-1 - i - p] for i in range(p)):
            return p
    return None


class ShootingSteps:
    __slots__ = ('state', 'propagate', 'scales', 'correction', 'lookup', 'products', 'classes')

    def __init__(self, state, propagate, scales, correction, lookup=None, products=1, classes=None):
        self.state = state
        self.propagate = propagate
        self.scales = scales
        self.correction = correction
        self.lookup = lookup            # configuration of a key (its constraint rows cons_x)
        self.products = products        # step matrices composed into the monodromy of one period (its rounding)
        self.classes = classes          # per-state circuit scale of its class (V, A, C, signal) of the last run:
                                        # the unit of the globalisation measure (measure_scales)

    def drift_bound(self, oo):
        """the largest scaled residual along neutral directions that is rounding: the accumulated rounding of the
        period map (HELD_ROUNDING_FACTOR x stiffness_span) or of the composition of its step matrices"""
        return max(HELD_ROUNDING_FACTOR * float(oo.get('stiffness_span', 0.0)), self.products * MACHINE_EPSILON)

    def constraint_rows(self, key):
        """cons_x of configuration key (the rows the Newton step keeps, C' dx = 0), or None"""
        return None if self.lookup is None else self.lookup(key).cons_x

class DiscreteOrbit:
    __slots__ = ('gates', 'pending', 'pending_names', 'suppressed', 'describe', 'error')

    def __init__(self, gates, pending, pending_names, suppressed, describe, error):
        self.gates = gates
        self.pending = pending
        self.pending_names = pending_names
        self.suppressed = suppressed
        self.describe = describe
        self.error = error

class OrbitOutput:
    __slots__ = ('sample_times', 'warn', 'configuration_count')

    def __init__(self, sample_times, warn, configuration_count):
        self.sample_times = sample_times
        self.warn = warn
        self.configuration_count = configuration_count

class HalfWaveShooting:
    __slots__ = ('select', 'permute', 'retry', 'gates_at', 'edges_at')

    def __init__(self, select, permute, retry, gates_at, edges_at):
        self.select = select
        self.permute = permute
        self.retry = retry
        self.gates_at = gates_at
        self.edges_at = edges_at


def gates_after(edges, gates):
    """the gates after the scheduled changes edges [(gate, value)]"""
    out = np.array(gates, dtype=np.int8)
    for gate, value in edges:
        out[gate] = value
    return out


def gates_before(edges, gates, key, switch_gates):
    """the gates before the scheduled changes edges that led to `gates`: a gate stood where its switch stands in the
    configuration key before them (None: not known), else at the other level"""
    out = np.array(gates, dtype=np.int8)
    stood = {} if key is None else {gate: key[j] for j, gate in reversed(list(enumerate(switch_gates)))}
    for gate, value in edges:
        out[gate] = stood.get(gate, 1 - value)
    return out


def period_map(propagate, period, compiled, x0, t0, start, jac):
    """(x(T), the monodromy matrix dx(T)/dx(0), the raw run dict): Simulator.period_map; start: the arguments of
    integrate.run_core for the start beside x0 and t0"""
    o = propagate(x0, t0, t0 + period, jac=jac, **start)
    return o['x'], (o['Jz'][:compiled.network.n] if jac else None), o


def shooting_scales(net, state_scales, period):
    """per-state scales of the convergence test (r <= tol, e <= tol) and of the Newton system: the running maximum
    of each state, floored at _SHOOT_FLOOR of the circuit scale of its class (V for capacitor voltages and generator
    states, A for inductor currents, C for charges: StateScales.viq; the signal scale for block states and
    registers), so that a state whose own excursion is tiny (a capacitor across an inductor, a register near 0) is
    judged against the scale of the quantities it is computed from, not against itself (tiny_excursion_state stagnates
    at rounding without the floor).  The iteration's decisions use the globalisation measure instead (measure_scales)."""
    xm = state_scales.maximum
    sc = np.empty(net.n)
    kinds = np.array(net.x_kind)
    sv = state_scales.viq
    kscale = {'C': 0, 'L': 1, 'CQ': 2, 'Dq': 2, 'G': 0}
    for k in set(net.x_kind):
        sel = kinds == k
        if sv is None:
            fl = _SHOOT_FLOOR * xm[sel].max() if xm[sel].max() > 0 else 1e-300
        elif k in kscale:
            fl = _SHOOT_FLOOR * float(sv[kscale[k]])
        else:
            fl = _SHOOT_FLOOR * float(state_scales.signal)     # class 'signal' ('B', 'H')
        sc[sel] = np.maximum(xm[sel], max(fl, 1e-300))
    if sv is not None and sv[0] > 0:
        # an inductor current is resolved to the current that the rounding of the circuit
        # voltage scale drives through it in a period, eps V T / L: 1e-6 V T / L as a floor, so
        # that inductors carrying only leakage currents (all gates off: the DC rest state; an
        # idle winding behind an open switch) do not make the convergence test chase rounding
        # (rest state of a parallel-resonant converter: stagnation at |F| ~ 2e-15 A on a 1e-8 A scale)
        Lm = kinds == 'L'
        if Lm.any():
            lw = net.w_diag[Lm]
            with np.errstate(divide='ignore'):
                flL = np.where(lw > 0, 1e-6 * float(sv[0]) * period / lw, 0.0)
            sc[Lm] = np.maximum(sc[Lm], flL)
    return sc


def newton_correction(net, lookup, least_squares, J, F, key_start, delta=None, sc=None, conserved=None, products=0, drift_components=None):
    """(dx, drift) of the Newton step: solve (J - I) dx = -F.  With delta (pseudo-transient continuation):
    (I/delta - (J - I)) dx = F, i.e. a backward-Euler step of length delta of
    dx/dtau = x(T) - x: delta -> 0 behaves like period-by-period simulation, delta -> inf is
    Newton.  Solved in the scaled variables dx / sc (dimensionless); the algebraic
    constraints of the start configuration (C' dx = 0) are eliminated with an orthonormal
    null-space basis; least squares if singular.  The vector may be augmented beyond the n
    states (times of pending delayed trigger actions); the constraints act on the states.
    conserved = (C, g) (conserved.py): quantities C x that the period map keeps (multiplier exactly 1, a
    one-parameter family of orbits per row) are held, C dx = g (g: their value in the user's initial state minus
    the current one), by the bordered system [[A, w], [w^T, 0]] [y; mu] = [b; g] with w = (C sc)^T: w spans the
    left null space of the scaled A, so mu takes up the (rounding) residual of the conserved directions and the
    system is regular (without the border the singular system gives whatever null-space step the factorization
    produces).
    Each border row is normalised, w_k = C_k sc / |C_k sc| with g_k / |C_k sc|: the same equations, but
    C_k sc is a charge / flux in the units of the circuit (1e-8 C for pF capacitors at kV) against the dimensionless
    O(1) entries of the scaled A, and the least-squares solve (constraint null-space path) traded the held row away:
    C dx = 2.2e-12 C where g = 5.5e-16 C (an ideal half bridge driving a transformer with a floating core
    capacitance); the C++ LU / QR path cycled.
    Neutral directions (the Newton step, products > 0: the number of step matrices composed into J): a singular
    value of the scaled (bordered, constraint-projected) system below products x eps x max |J_s| is J - I = 0 to
    the rounding of J, a direction of multiplier 1 that no Newton step resolves (a lossless resonance, an ideal
    converter whose CCM map has slope 1).  The step has no component along such directions (truncated
    decomposition; a regular system is solved as it is) and drift = max |component of the scaled residual along
    them| (0.0 without any): a state drifting by that much per period has no periodic orbit within the current
    switching pattern, only plain periods follow it.  PTC steps (delta) return drift 0.0."""
    from scipy.linalg import qr as _qr
    n = net.n
    N_ = len(F)
    I = np.eye(N_)
    if delta is None:
        Am = J - I
        b = -F
    else:
        Am = I * (1.0 / delta) - (J - I)
        b = F
    S = np.ones(N_) if sc is None else np.asarray(sc, float)
    As = Am * (S[None, :] / S[:, None])
    bs = b / S
    p = 0
    if conserved is not None:
        Cc, g = conserved
        p = Cc.shape[0]
        Wc = np.zeros((p, N_))
        Wc[:, :n] = Cc * S[None, :n]
        nw = np.sqrt(np.sum(Wc * Wc, axis=1))
        nw[nw == 0.0] = 1.0
        Wc /= nw[:, None]
        Ab = np.zeros((N_ + p, N_ + p))
        Ab[:N_, :N_] = As
        Ab[:N_, N_:] = Wc.T
        Ab[N_:, :N_] = Wc
        As, bs = Ab, np.concatenate([bs, np.asarray(g, float) / nw])
    a = lookup(key_start)
    Nn = None
    if a.cons_x is not None:
        Cs = np.zeros((a.cons_x.shape[0], N_ + p))
        Cs[:, :n] = a.cons_x * S[None, :n]
        Q, R = _qr(Cs.T, mode='full')
        k = Cs.shape[0]
        Nn = Q[:, k:]
    if products and delta is None and N_:
        A_ = As if Nn is None else As @ Nn
        if not (np.all(np.isfinite(A_)) and np.all(np.isfinite(bs))):
            raise ConvergenceError('Newton step: non-finite Jacobian or residual')
        U, sv, Vt = np.linalg.svd(A_, full_matrices=False)
        floor = products * MACHINE_EPSILON * max(1.0, float(np.max(np.abs(Am * (S[None, :] / S[:, None]) + I))))
        weak = sv <= floor
        if weak.any():
            keep = ~weak
            c = U.T @ bs
            y = Vt[keep].T @ (c[keep] / sv[keep])
            drift = U[:N_, weak] @ c[weak]
            if drift_components is not None:
                drift_components.append(drift)
            y = y if Nn is None else Nn @ y
            return S * y[:N_], float(np.max(np.abs(drift))) if drift.size else 0.0
    if Nn is not None:
        return S * (Nn @ least_squares(As @ Nn, bs))[:N_], 0.0
    try:
        y = np.linalg.solve(As, bs)
        if np.all(np.isfinite(y)):
            return S * y[:N_], 0.0
    except np.linalg.LinAlgError:
        pass
    return S * least_squares(As, bs)[:N_], 0.0


def least_squares(A, b):
    """least-squares solution; numpy's SVD driver (gelsd) can fail ('SVD did not converge'),
    then the QR driver (gelsy) is used; non-finite input gives PWLError (a failed step for the
    solvers) instead of numpy's LinAlgError"""
    if not (np.all(np.isfinite(A)) and np.all(np.isfinite(b))):
        raise ConvergenceError('Newton step: non-finite Jacobian or residual')
    try:
        return np.linalg.lstsq(A, b, rcond=None)[0]
    except np.linalg.LinAlgError:
        from scipy.linalg import lstsq as _sl_lstsq
        try:
            return _sl_lstsq(A, b, lapack_driver='gelsy')[0]
        except Exception as err:            # noqa: BLE001 - reported as a failed step
            raise ConvergenceError('Newton step: least-squares solve failed (%s)' % err)


def discrete_structure(gate_names, triggers, gg, pss, sp):
    """readable discrete structure at a shooting origin / section: gate vector, pending
    delayed actions [(gate, value), ...], suppressed triggers"""
    names = gate_names
    return dict(gates=dict(zip(names, [int(v) for v in np.ravel(gg)])),
                pending=[(names[gi], int(v)) for (gi, v) in pss],
                suppress=sorted(set(triggers[f[1]].name for f in sp)))


def structure_error(period, what, seq, descs, n_per, origin=None):
    """StructureError for a discrete structure that does not settle (seq: hashable
    structures in the order seen, descs: their readable forms)"""
    p = _cycle_period(seq)
    where = ('the shooting origin s = %.6g T' % (origin / period)) if origin is not None \
        else 'the Poincare section'
    if p is not None and p >= 2:
        cyc = descs[-p:]
        how = ('it cycles with period %d (%s): the physical iteration is attracted by a '
               'period-%d pattern, so a period-1 orbit -- if one exists -- is unstable or has a '
               'different structure' % (p, '; '.join(
                   'gates %s, pending %s, suppressed %s' % (d['gates'], d['pending'],
                                                            d['suppress']) for d in cyc), p))
    else:
        how = 'it does not repeat (irregular pattern, last: %s)' % (
            '; '.join('gates %s, pending %s, suppressed %s' % (d['gates'], d['pending'],
                                                               d['suppress'])
                      for d in descs[-3:]))
    return StructureError(
        'the discrete structure %s (gates, pending delayed trigger actions, suppressed '
        'triggers at %s) does not settle in %d periods: %s -- start from a nearby orbit (x0 '
        'with its gv0 / pending0 / suppress0) or use continuation() / homotopy= in a '
        'parameter (e.g. the trigger delay with a setter) from a value at which the solve '
        'converges' % (what, where, n_per, how),
        structures=descs, cycle=p)


def autonomous_entry(solve,
        section, x0=None, gv0=None, t_max=None, tol=1e-09, max_iter=40, n_init=5, nsamp=1000, record=True, verbose=False, pending0=None, key0=None, suppress0=None, max_transient=3000, nper=1):
    """autonomous periodic orbit (see _steady_state_autonomous_core for the method).  When a
    start state x0 is given and the solve with n_init > 0 initial section-to-section periods
    fails (e.g. after a parameter step of an unregulated self-oscillating converter the physical
    transient collapses the oscillation: 'section trigger did not fire'), the solve is
    repeated once from x0 without initial periods (Newton from the given state);
    info['n_init_retry'] then holds the first error (if the retry fails too, the first error is
    raised, with the retry's error as attribute n_init_retry_error).  For larger steps use
    continuation(sim, param, target, start=..., x0=..., section=section, gv0=..., pending0=...)."""
    kw = dict(x0=x0, gv0=gv0, t_max=t_max, tol=tol, max_iter=max_iter, n_init=n_init,
              nsamp=nsamp, record=record, verbose=verbose, pending0=pending0, key0=key0,
              suppress0=suppress0, max_transient=max_transient, nper=nper)
    try:
        return solve(section, **kw)
    except (SymmetryError, InputError, EventDensityError):
        raise
    except (PWLError, np.linalg.LinAlgError) as err:
        if x0 is None or not n_init:
            raise
        kw['n_init'] = 0
        try:
            out = solve(section, **kw)
        except (PWLError, np.linalg.LinAlgError) as err2:
            # the first error is raised unchanged (its message format is parsed by callers); the
            # retry's error is attached
            err.n_init_retry_error = '%s: %s' % (type(err2).__name__, str(err2)[:240])
            raise err
        (out.info if record else out[2])['n_init_retry'] = '%s: %s' % (type(err).__name__,
                                                                       str(err)[:240])
        return out


def solve_driven_orbit(layout, timing, triggers, policy, tracked, instrument, shoot, discrete, outcomes,
        half_wave, make_result,
        x0=None, key0=None, tol=1e-09, max_iter=300, n_init=3, nsamp=1000, record=True, verbose=False, jacobian='exact', max_transient=3000, gv0=None, pending0=None, symmetry=False, origin='auto', suppress0=None, nper=1,
        orbit='stable', route='newton', left=False):
    """periodic steady state x(T) = x(0) by shooting (definition of the orbit returned, convergence test and
    iteration: Simulator._steady_state_core).  Returns a Result (record=True) or (x0, key, info).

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
    net = layout
    n = net.n
    T = timing.period
    sym = half_wave.select(symmetry)
    nper = int(nper)
    if nper < 1:
        raise InputError('steady_state: nper must be a positive integer')
    if nper > 1 and sym is not None:
        raise InputError('steady_state: nper > 1 cannot be combined with symmetry')
    Tp_ = nper * T                    # period of the orbit sought (period-nper orbit)
    Tm = 0.5 * T if sym is not None else Tp_
    now = instrument.clock.now
    t_start = now()
    sj0 = instrument.stats.get('start_jumps', 0)
    use_exact = jacobian == 'exact'
    if orbit not in ('stable', 'any'):
        raise InputError("steady_state: orbit must be 'stable' or 'any'")
    if route not in ('newton', 'evolve'):
        raise InputError("steady_state: route must be 'newton' or 'evolve'")
    cnt = dict(fd=0, ptc=0, picard=0, newton=0, newton_fail=0, transient=0, struct=0, settle=0, resettle=0,
               evolve=0, local=0, local_steps=0, classify_runs=0, border_candidates=0, border_screened=0)
    St = sym['S'].T if sym is not None else None
    if isinstance(origin, (tuple, list)) and len(origin) == 2 and origin[0] == 'auto':
        org = dict(s=float(origin[1]) % Tp_, auto=True, shifts=0)
    elif origin is None or (isinstance(origin, str) and origin == 'auto'):
        org = dict(s=0.0, auto=True, shifts=0)
    else:
        org = dict(s=float(origin) % Tp_, auto=False, shifts=0)

    def advance(oo):
        """discrete state at the start of the next map, before the changes there, from the end of run oo"""
        t_end, gvn = org['s'] + Tm, oo['gv']
        pe = [(tp - t_end, gi, v, dt) for (tp, gi, v, dt) in oo['pending']]
        kk = oo['key']
        if sym is not None:
            gvn = gvn[sym['gperm']]
            pe = [(tp, int(sym['ginv'][gi]), v, dt) for (tp, gi, v, dt) in pe]
            kk = half_wave.permute(sym, kk)
        psn = tuple((gi, v) for (_, gi, v, _) in pe)
        return kk, gvn, pe, psn, oo['suppress']

    def resid(oo, XX):
        """F = map(X) - X with the precise increments"""
        if sym is None:
            Fx = oo['dx']
        else:
            Fx = St @ oo['dx'] + (St @ oo['x_start'] - oo['x_start'])
        return Fx

    def run_map(XX, kk, gg, pss, jac_, sp, border_log=None):
        return driven_period_residual(n, org, shoot, Tm, advance, resid, half_wave, XX, kk, gg, pss, jac_, sp, border_log)

    def plain(XX, kk, gg, pss, sp):
        oo, Xs, Fx, Ft, Xe, kn, gn, pe, psn, spn = run_map(XX, kk, gg, pss, False, sp)
        return Xe, kn, gn, psn, spn

    def scales():
        sc = shoot.scales()
        if sym is not None:
            sc = np.maximum(sc, np.abs(sym['S']) @ sc)
        return sc

    def classes():
        cs = shoot.classes()
        if sym is not None:
            cs = np.maximum(cs, np.abs(sym['S']) @ cs)
        return cs

    def rephase(XX, kk, gg, pss, sp):
        return choose_shooting_origin(org, Tm, shoot, n, triggers, timing, half_wave, Tp_, XX, kk, gg,
            pss, sp)

    logged = [None]                      # the last evaluation that keeps its border log (one at a time)

    def evaluate(XX, kk, gg, pss, sp):
        oo = evaluate_driven_return(org, rephase, tracked, n, run_map, use_exact, cnt, discrete, sym,
            nper, scales, classes, T, XX, kk, gg, pss, sp,
            half_wave.edges_at(org['s']) if triggers else ())
        if 'border_log' in oo:
            if logged[0] is not None:
                logged[0].pop('border_log', None)
            logged[0] = oo
        rehold(oo)
        return oo

    def fd_jac(oo):
        return driven_difference_jacobian(tracked, run_map, n, oo)

    def jac(oo):
        return driven_map_jacobian(use_exact, n, sym, St, fd_jac, cnt, oo)

    graph = conservation_graph(net)
    x_user = np.array(net.x0_default if x0 is None else shoot.state(x0), float)
    held = {}
    settled = SettledPattern(policy, cnt, run_map)

    def hold(oo, at_value=True):
        """(C, g) of the conserved quantities, held at the user's value (conserved.held_quantities); with
        half-wave symmetry only those the symmetry map keeps (c S = c, exact).  On a settled switching
        pattern also those conserved along it (its configurations), held at the iterate's own value."""
        keep = None if sym is None else (lambda c: np.array_equal(c @ sym['S'], c))
        return held_quantities(graph, oo['x_start'], x_user, n, held, at_value, keep, orbit=settled.configs)

    def rehold(oo):
        # r of the equations the bordered system solves: F without its held components (held_residual)
        oo['conserved'] = hold(oo)
        oo['cons_x'] = shoot.constraint_rows(oo['key_start'])
        oo['r'], oo['r_held'] = held_residual(oo['F'], oo['sc'], oo['conserved'], oo['cons_x'])

    settled.rehold = rehold

    def motion_scales(oo):
        """The continuous drive T max_config |M| max_t |z| measures variation independently of DC bias.
        A pure reset has no continuous rate and keeps the scale of the discrete map."""
        peak = np.abs(oo['z'])
        peak[:n] = np.maximum(peak[:n], oo['xm'])
        drive = np.zeros(n)
        for key in dict.fromkeys(oo['pattern']):
            np.maximum(drive, np.abs(shoot.lookup(key).M[:n]) @ peak, out=drive)
        sc = oo['sc'].copy()
        moving = np.flatnonzero(drive > 0.)
        sc[moving] = np.minimum(sc[moving], Tm * drive[moving])
        return sc

    def correction(oo, J, F, at=None):
        # at: the trial whose residual F is (simplified correction of the line search): its conserved values.
        # Records in oo whether its residual drifts along a neutral direction (newton_correction) beyond rounding
        components = []
        dxn, drift = shoot.correction(J, F, oo['key_start'], sc=oo['sc'],
                                      conserved=(oo if at is None else at).get('conserved'), products=shoot.products,
                                      drift_components=components)
        estimate = float(np.max(np.abs(dxn) / oo['sc'])) if len(F) else 0.0
        if at is None:
            if drift:
                drift = float(np.max(np.abs(components[0]) * (oo['sc'] / motion_scales(oo))))
            oo['drift'] = drift if drift > shoot.drift_bound(oo) else 0.0
            if oo['r'] <= tol and estimate > tol:
                oo['motion_residual'] = residual_in_scales(F, motion_scales(oo), oo.get('conserved'), oo.get('cons_x'))
        return dxn, estimate

    eng = dict(n=0, last=None)

    def subharmonic(oo):
        return diagnose_driven_subharmonic(policy, sym, net, pend, key0, discrete, seed_gates, suppress0,
            scales, n, plain, pattern_resolution(tol, shoot.products), nper, oo)

    def failed(err):
        """an engine error of a trial evaluation (a rejected step): counted and remembered for
        the ConvergenceError message"""
        eng['n'] += 1
        eng['last'] = '%s: %s' % (type(err).__name__, str(err)[:240])

    seed_gates = discrete.gates(gv0) if gv0 is not None or org['s'] == 0.0 else half_wave.gates_at(org['s'])
    if not left:
        seed_gates = gates_before(half_wave.edges_at(org['s']), seed_gates, key0, net.sw_gate)
    X, key, gv, pss, sp, pend = seed_driven_orbit(discrete, org, net, shoot, plain, rephase,
        n_init, (x0, key0, seed_gates, pending0, suppress0), settled)
    products = shoot.products

    generator_states = np.array([k_ == 'G' for k_ in net.x_kind], bool)

    def probe(XX, jac_, oo):
        """(signature, J or None) of the map at XX from the discrete start of oo (classify_orbit); the run does not
        move the running state maxima of the solve"""
        saved = None if tracked.maximum is None else tracked.maximum.copy()
        try:
            op, Xs, Fx, Ft, Xe, kn, gn, pe, psn, spn = run_map(XX, oo['key0'], oo['gv0'], oo['pss'], jac_,
                                                              oo['sp0'])
        except PWLError:
            return None
        finally:
            tracked.maximum = saved
        sig = (op['pattern'], tuple(kn), np.asarray(gn, np.int8).tobytes(), tuple(psn))
        # the image of XX under the map (its residual added back, as driven_difference_jacobian)
        img = np.asarray(XX, float) + np.concatenate([Fx + (op['x_start'] - np.asarray(XX, float)[:n]),
                                                      Ft if Ft is not None else np.zeros(len(XX) - n)])
        if not jac_ or op['jac_bad'] or Ft is None or any(p_[3] is None for p_ in pe):
            return sig, None, img
        Jx = op['Jz'][:n]
        if sym is not None:
            Jx = St @ Jx
        rows = [Jx]
        if pe:
            rows.append(np.array([p_[3] for p_ in pe]).reshape(len(pe), len(XX)))
        return sig, np.vstack(rows), img

    def stability(oo):
        """classify_orbit of the evaluation oo (once per evaluation)"""
        if oo.get('floquet') is None:
            runs0 = instrument.stats['n_runs']
            cons = oo.get('conserved')
            held_ = cons[0] if cons is not None else None

            def report(J_):
                return floquet_report(np.asarray(J_), oo['sc'], products, half_wave=sym is not None, held=held_)
            exact = use_exact and not oo['jac_bad'] and all(p_[3] is not None for p_ in oo['pend_end'])
            J0 = jac(oo)
            sig0 = (oo['pattern'], tuple(oo['key_next']), np.asarray(oo['gv_next'], np.int8).tobytes(),
                    tuple((gi, v) for (_, gi, v, _) in oo['pend_end']))
            Xs_ = np.asarray(oo['X_start'], float)
            z0 = np.concatenate([Xs_[:n], np.asarray(oo['z'], float)[n:]])
            a_start = shoot.lookup(oo['key_start'])
            rows, resting, rest_guards = start_rows(a_start, z0, n)
            rest_guards = rest_guards + tracking_margins(net, a_start, z0, n, timing.tolerance)
            # the borders near the orbit from its own record: the evaluated run's border log, else one run with it
            cands = None
            blog = oo.pop('border_log', None)
            if blog is None:
                blog = []
                saved = None if tracked.maximum is None else tracked.maximum.copy()
                try:
                    run_map(Xs_, oo['key0'], oo['gv0'], oo['pss'], True, oo['sp0'], blog)
                except PWLError:
                    blog = None
                finally:
                    tracked.maximum = saved
            if blog:
                t_end = max([e_[1] for e_ in blog if e_[0] == 'instant'], default=None)
                if t_end is not None:
                    with np.errstate(over='ignore', invalid='ignore'):
                        # a flow that overflows over a sub-step gives non-finite samples: no candidate there
                        cands = border_candidates(blog, n, oo['sc'], BORDER_PROBE_TOLERANCES * tol, t_end, None)
                    cands = sorted(border_candidates_at_start(rest_guards, n, oo['sc'], generator_states) + cands,
                                   key=lambda c_: c_[0])
                    cnt['border_candidates'] += len(cands)
                    cands, dropped = screen_border_candidates(blog, cands, n, oo['sc'], BORDER_PROBE_TOLERANCES * tol)
                    cnt['border_screened'] += dropped
            fl = classify_orbit(J0, exact, bool(oo.get('jac_nonsmooth', False)), sig0, Xs_, n, oo['sc'], tol, report,
                                lambda XX, j_: probe(XX, j_, oo), rows, held_, generator_states | resting, cands)
            oo['floquet_J'] = fl.pop('_J_worst', None)
            oo['floquet'] = fl
            cnt['classify_runs'] += instrument.stats['n_runs'] - runs0
        return oo['floquet']

    def local(oo, hist_, ehist_, modes_):
        # the time evolution keeps every quantity conserved by the configurations it visits: the local attempt holds
        # those of the evaluated period's switching pattern at the iterate's value (orbit-only quantities such as the
        # charge of a node isolated by a switch that stays open), whatever the start mode; a polish step that changes
        # the converged iterate's pattern is not taken (polish_step), and the residual along the held quantities of
        # the solution is checked at the end (check_conserved_residual)
        prev = (settled.sig, settled.configs)
        settled.mark(pattern_signature(oo, oo['pss'], oo['gv0'], oo['sp0']))
        try:
            rehold(oo)
            return local_newton(oo, tol, max_iter, evaluate, jac, correction, failed, cnt, hist_, ehist_, modes_,
                                settled)
        finally:
            settled.sig, settled.configs = prev

    def pattern(seq_, oo):
        pp = period_pattern(seq_, oo['sc'][:n] if oo is not None else scales()[:n], n,
                            pattern_resolution(tol, shoot.products), evolving=True)
        return (pp[0] * nper, pp[1]) if pp else None

    search = dict(route=route, orbit=orbit, left=[], met=0, grazing=0, grazing_orbits=[], side=0, evolve_periods=0,
                  local_attempts=0, local_steps=0)
    X_seed = np.array(X, float)
    if route == 'evolve':
        tracked.tracking = True
        try:
            hist, ehist, modes = [], [], []
            X, o, eN = evolve_orbit((X, key, gv, pss, sp), max_transient, evaluate, plain, local, stability,
                                    orbit, cnt, failed, subharmonic, pattern, n, search, (hist, ehist, modes),
                                    names=net.x_names)
        finally:
            tracked.tracking = False
    else:
        X, o, eN, hist, ehist, modes = iterate_driven_orbit(tracked, shoot, outcomes, cnt, eng, net, n,
            evaluate, jac, correction, failed, plain, subharmonic, (X, key, gv, pss, sp),
            (tol, max_iter, max_transient, verbose), settled)
        fl = stability(o)
        if orbit == 'stable' and not orbit_acceptable(fl):
            # leave the unstable orbit: displaced along its unstable direction on the side of the start state, then
            # time evolution with local Newton attempts (evolve_orbit)
            search['left'].append(dict(mu_max=fl['mu_max'], mu_top=fl['mu_top'], origin=org['s'],
                                       x0=np.array(X[:n], float), iterations=len(hist) - 1,
                                       stability=fl['stability']))
            if settled.on:
                settled.unmark()
                settled.gave_up = True
            cons = o.get('conserved')
            # a grazing orbit is left along the growing direction of its worst side
            Jl = o['floquet_J'] if o.get('floquet_J') is not None else (o['J'] if o['J'] is not None else jac(o))
            Xd, side = escape_start(np.asarray(Jl), X, X_seed, o['ms'], held=cons[0] if cons is not None else None)
            search['side'] = side
            tracked.tracking = True
            try:
                X, o, eN = evolve_orbit((Xd, o['key_next'], o['gv0'], o['pss'], o['sp0']),
                                        max_transient - cnt['transient'], evaluate, plain, local, stability,
                                        orbit, cnt, failed, subharmonic, pattern, n, search, (hist, ehist, modes),
                                        first_block=True, names=net.x_names)
            finally:
                tracked.tracking = False
    search['evolve_periods'] = cnt['evolve']
    search['local_attempts'] = cnt['local']
    search['local_steps'] = cnt['local_steps']
    pattern_settled = settled.configs is not None
    if route == 'evolve' or search['left']:
        # an orbit reached by the time evolution: the quantities it holds are those of its own switching pattern
        settled.mark(pattern_signature(o, o['pss'], o['gv0'], o['sp0']))
    if settled.configs is not None and pattern_signature(o, o['pss'], o['gv0'], o['sp0']) != settled.sig:
        # a solution reached where the pattern is not compared (a transient block) may have left
        # the settled pattern; the quantities held along it are then not conserved on the solution's orbit: hold
        # the structural ones only, and the solution stands only if r stays <= tol
        settled.unmark()
        rehold(o)
        if o['r'] > tol:
            raise ConvergenceError('steady state: the solution left the settled switching pattern and its residual '
                                   'without the quantities held along that pattern is %.2e > tol' % o['r'])
        hist[-1] = max(hist[-1], o['r'])
    x = X[:n]
    taus = X[n:]
    info = dict(iterations=len(hist) - 1, residual=hist[-1], history=hist,
                error_estimate=eN if eN is not None else float('nan'), error_history=ehist,
                modes=modes, fd_jacobians=cnt['fd'], ptc_steps=cnt['ptc'],
                picard_steps=cnt['picard'], newton_steps=cnt['newton'],
                newton_failures=cnt['newton_fail'], transient_periods=cnt['transient'],
                structure_changes=cnt['struct'], settle_periods=cnt['settle'], pattern_changes=cnt['resettle'],
                start=settled.mode, pattern_settled=pattern_settled,
                start_jumps=instrument.stats.get('start_jumps', 0) - sj0,
                cpu_s=now() - t_start,
                configs=outcomes.configuration_count(), events_per_period=o['n_ev'],
                pending=discrete.pending_names(taus, o['pss']),
                gv0=dict(zip(net.gate_names, gates_after(half_wave.edges_at(org['s']), o['gv0']).tolist())),
                symmetry=sym is not None, nper=nper, orbit_search=search)
    held.clear()                                 # only the quantities held at the solution
    hold(o)
    info['conserved'] = sorted(held.items())     # [(quantity, value held)]
    # the residual component along the held quantities, not part of r (held_residual)
    info['conserved_residual'] = float(o.get('r_held', 0.0))
    # ... and it must be rounding (else ConvergenceError); its rounding scale
    info['conserved_rounding'] = float(o.get('stiffness_span', 0.0))
    check_conserved_residual(info['conserved_residual'], info['conserved_rounding'], tol, sorted(held))
    if sym is not None:
        info['events_per_period'] = 2 * o['n_ev']
    if eN is not None and eN > max(1e3 * tol, 1e-6):
        warnings.warn('steady state: residual %.2e converged but the Newton error estimate is '
                      '%.2e (non-smooth period map)' % (hist[-1], eN))
    info['floquet'] = stability(o)
    search['classify_runs'] = cnt['classify_runs']
    search['border_candidates'] = cnt['border_candidates']
    search['border_screened'] = cnt['border_screened']
    t1 = now()
    x_org = np.array(x, float).copy()

    def sym_verdict(Ff):
        """full-period check of the symmetric solution (sets info): closure residual of the
        full period and the distance to the full-period orbit, the full-period Newton
        correction (I - J_T)^-1 F_T with the monodromy J_T = J_G^2 of the symmetric half map
        G (the residual alone under-reports that distance by 1/(1 - mu) along slow modes)"""
        sc_ = o['sc'][:n]
        J_ = o['J'] if o['J'] is not None else jac(o)
        JG = J_[:n, :n]
        dxf, _ = shoot.correction(JG @ JG, Ff, o['key_start'], sc=sc_, conserved=hold(o, False))
        info['symmetry_residual'] = float(np.max(np.abs(Ff) / sc_)) if n else 0.0
        info['symmetry_error'] = float(np.max(np.abs(dxf) / sc_)) if n else 0.0
        return dxf

    def sym_reject(dxf):
        return recover_broken_symmetry(info, tol, symmetry, org, half_wave, x_org, o, max_iter, n_init,
            nsamp, record, verbose, jacobian, max_transient, dxf)

    if sym is not None and (not record or org['s'] != 0.0):
        of_ = shoot.propagate(x_org, org['s'], org['s'] + T, o['key_next'], gv0=o['gv0'], left=True)
        fb = sym_reject(sym_verdict(of_['dx']))
        if fb is not None:
            return fb
    info['origin'] = org['s']
    info['origin_state'] = dict(
        x0=np.array(x, float).copy(), key0=tuple(o['key_next']), gv0=dict(info['gv0']),
        pending0=discrete.pending_names(taus, o['pss']),
        suppress0=sorted(set(triggers[f[1]].name for f in o['sp0'])))
    kr, gr, spr = o['key_next'], o['gv0'], o['sp0']
    p0 = [(t_, gi, v) for t_, (gi, v) in zip(taus, o['pss'])]
    if org['s'] != 0.0:
        # transfer the converged orbit from the shooting origin s to t = 0 (= T)
        s0 = org['s']
        o2 = shoot.propagate(x, s0, Tp_, kr, gv0=gr, pending0=[(s0 + t_, gi, v) for (t_, gi, v) in p0],
                       suppress0=spr, left=True)
        x, kr, gr = o2['x'], o2['key'], o2['gv']
        p0 = [(tp - Tp_, gi, v) for (tp, gi, v, dt) in o2['pending']]
        spr = o2['suppress']
        info['pending'] = [(float(t_), net.gate_names[gi], int(v)) for (t_, gi, v) in p0]
        info['gv0'] = dict(zip(net.gate_names, gates_after(half_wave.edges_at(Tp_), gr).tolist()))
        info['cpu_transfer_s'] = now() - t1
    info['suppress'] = sorted(set(triggers[f[1]].name for f in spr))
    info['stiffness'] = o.get('stiffness', 0.0)
    return record_driven_solution(record, info, outcomes, shoot, discrete, o, n, make_result,
        (x, kr, gr, p0, spr), (Tp_, nsamp, now, t1, t_start), (sym, org, sym_reject, sym_verdict))


def solve_section_orbit(layout, timing, triggers, policy, tracked, instrument, shoot, discrete, outcomes,
        make_result,
        section, x0=None, gv0=None, t_max=None, tol=1e-09, max_iter=40, n_init=5, nsamp=1000, record=True, verbose=False, pending0=None, key0=None, suppress0=None, max_transient=3000, nper=1,
        orbit='stable'):
    """autonomous periodic orbit (no time-based gating): the period starts right after the
    trigger 'section' fired (its action applied; with a delay: its action pending) and ends
    when it fires again.  Newton on the Poincare map with the exact projected monodromy.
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
    (x, period, info)."""
    net = layout
    n = net.n
    names = [tr.name for tr in triggers]
    if section not in names:
        raise InputError('unknown trigger %r' % section)
    si = names.index(section)
    nper = int(nper)
    if nper < 1:
        raise InputError('steady_state_autonomous: nper must be a positive integer')
    t_max = (10 * timing.period if t_max is None else t_max) * nper
    gv = discrete.gates(gv0)
    pend = discrete.pending(pending0)
    pss = tuple((g_, v_) for (_, g_, v_) in pend)
    key = key0
    now = instrument.clock.now
    t_start = now()
    sj0 = instrument.stats.get('start_jumps', 0)
    cnt = dict(struct=0, picard=0, fd=0, newton=0, newton_fail=0)

    def run_sec(XX, kk, gg, ps_, jac_, sp):
        return propagate_to_section(shoot, n, t_max, si, nper, section, XX, kk, gg, ps_, jac_, sp)

    X = np.concatenate([shoot.state(x0), [p_[0] for p_ in pend]])
    sp = discrete.suppressed(suppress0)
    for i in range(n_init):
        oo, X, key, gv, pss, pe, sp = run_sec(X, key, gv, pss, False, sp)
    hist = []
    ehist = []

    def fd_jac(oo):
        return section_difference_jacobian(run_sec, oo)

    X, o, e = iterate_section_orbit(tracked, n, cnt, run_sec, discrete, nper, shoot, fd_jac, policy, section,
        net, hist, ehist, (X, key, gv, pss, sp), (tol, max_iter, max_transient, verbose))

    def probe(XX, jac_):
        saved = None if tracked.maximum is None else tracked.maximum.copy()
        try:
            op, Xe, kn, gn, psn, pe, spn = run_sec(XX, o['key0'], o['gv0'], o['pss'], jac_, o['sp0'])
        except PWLError:
            return None
        finally:
            tracked.maximum = saved
        sig = (op['pattern'], tuple(kn), np.asarray(gn, np.int8).tobytes(), tuple(psn))
        img = np.asarray(Xe, float) if psn == tuple(o['pss']) else None
        if not jac_ or op['jac_bad'] or psn != tuple(o['pss']) or any(p_[3] is None for p_ in pe):
            return sig, None, img
        rows = [op['Jz'][:n]]
        if pe:
            rows.append(np.array([p_[3] for p_ in pe]).reshape(len(pe), len(XX)))
        return sig, np.vstack(rows), img

    exact = not o['jac_bad'] and all(p_[3] is not None for p_ in o['pe'])
    try:
        J0 = o['J'] if (exact and o.get('J') is not None) else fd_jac(o)
    except PWLError:
        J0 = None
    if J0 is not None:
        sig0 = (o['pattern'], tuple(o['key']), np.asarray(o['gv'], np.int8).tobytes(),
                tuple((gi, v) for (_, gi, v, _) in o['pe']))
        Xs_ = np.asarray(o['X_start'], float)
        z0 = np.concatenate([Xs_[:n], np.asarray(o['z'], float)[n:]])
        a_sec = shoot.lookup(o['key_start'])
        rows, resting, _ = start_rows(a_sec, z0, n)
        # the Poincare map is defined on the section: its guard rows join the constraints a probe direction keeps
        # (a probe across the section re-crosses it at once: another map)
        sec_rows = [np.asarray(a_sec.Cev[a_sec.ev_row[(EV_TRIG, si, d_)]][:n], float)
                    for d_ in (1, -1) if (EV_TRIG, si, d_) in a_sec.ev_row]
        if sec_rows:
            rows = np.vstack(([rows] if rows is not None else []) + [np.array(sec_rows)])
        o['floquet'] = classify_orbit(
            J0, exact, bool(o.get('jac_nonsmooth', False)), sig0, Xs_, n, o['sc'], tol,
            lambda J_: floquet_report(np.asarray(J_), o['sc'], shoot.products), probe, rows, None,
            np.array([k_ == 'G' for k_ in net.x_kind], bool) | resting)
        o['floquet'].pop('_J_worst', None)
    return record_section_solution(o, X, e, n, net, tracked, triggers, instrument, outcomes, discrete, shoot,
        make_result, (hist, ehist, cnt), (now, t_start, sj0, tol, record, nsamp, t_max, si, nper, orbit))


def choose_shooting_origin(org, Tm, shoot, n, triggers, timing, half_wave, Tp_, XX, kk, gg, pss, sp):
    """move the shooting origin to a time at which the discrete state is determined: a
        scheduled edge of a trigger-driven gate (the schedule forces that gate whatever the
        history) that lies outside every interval in which a delayed action is pending, or
        else the middle of the longest interval without pending actions.  Two map periods
        are logged from the present origin (period-2 patterns of unstable orbits); with the
        half-period symmetry the intervals are folded onto T/2.  Returns the state at the
        new origin, or None."""
    s0 = org['s']
    p0 = [(s0 + XX[n + k_], gi, v) for k_, (gi, v) in enumerate(pss)]
    span = Tm
    start = dict(origin_start(half_wave, s0, kk, gg), pending0=p0, suppress0=sp)
    oo = shoot.propagate(XX[:n], s0, s0 + 2 * span, **start)
    busy = []
    for (tf, tdue) in oo['delayed']:
        if tdue - tf >= span:
            return None
        a_, b_ = (tf - s0) % span, (tdue - s0) % span
        busy += [(a_, b_)] if b_ >= a_ else [(a_, span), (0.0, b_)]
    busy.sort()
    merged = []
    for a_, b_ in busy:
        if merged and a_ <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b_)
        else:
            merged.append([a_, b_])

    def dist(t_):
        """distance of t_ (relative, mod span) from the pending intervals (< 0 inside)"""
        if not merged:
            return span
        d_ = INF
        for a_, b_ in merged:
            if a_ <= t_ <= b_:
                return -1.0
            d_ = min(d_, (a_ - t_) % span, (t_ - b_) % span)
        return d_
    tg = set(tr.gate for tr in triggers)
    cands = sorted(set(((te - s0) % span) for (te, gi, v) in timing.edges if gi in tg) |
                   set(((0.0 - s0) % span,) if any(gi in tg for (gi, v) in
                                                    half_wave.edges_at(0.0)) else ()))
    cands = [c_ for c_ in cands if dist(c_) > 4.0 * timing.tolerance]
    if cands:
        rel = max(cands, key=dist)
    elif merged:
        gaps = [(merged[k + 1][0] - merged[k][1], merged[k][1], merged[k + 1][0])
                for k in range(len(merged) - 1)]
        gaps.append((merged[0][0] + span - merged[-1][1], merged[-1][1],
                     merged[0][0] + span))
        g_len, g_a, g_b = max(gaps)
        if g_len <= 4.0 * timing.tolerance:
            return None
        rel = (0.5 * (g_a + g_b)) % span
    else:
        return None
    s_new = s0 + rel
    if rel == 0.0:
        return None
    o2 = shoot.propagate(XX[:n], s0, s_new, **start)
    pe = [(tp - s_new, gi, v) for (tp, gi, v, dt) in o2['pending']]
    org['s'] = s_new % Tp_
    org['shifts'] += 1
    Xn = np.concatenate([o2['x'], [p_[0] for p_ in pe]])
    return Xn, o2['key'], o2['gv'], tuple((gi, v) for (_, gi, v) in pe), o2['suppress']


def evaluate_driven_return(org, rephase, tracked, n, run_map, use_exact, cnt, discrete, sym, nper,
        scales, classes, T, XX, kk, gg, pss, sp, edges_at_origin):
    """one evaluation of the period map from XX (continued physically while the discrete structure changes); with
    exact sensitivities the evaluated run records its border log (oo['border_log']: the record the
    border test of this orbit reads, classify_orbit).  oo['key0'] is the configuration before the edges at the origin the
    accepted run was given: every further run of this evaluation starts from it.  Without one (edges_at_origin: those there
    that triggers are judged across) the end of the run gives it with the levels of their gates, the state being kept"""
    seq, descs = [], []
    for _s in range(40):
        if _s == 8 and org['auto'] and org['shifts'] < 4:
            # the structure does not settle at this origin (e.g. an action landing at the
            # boundary on an unstable orbit): shoot from a time without pending actions
            rp = rephase(XX, kk, gg, pss, sp)
            if rp is not None:
                XX, kk, gg, pss, sp = rp
                seq, descs = [], []
        tracked.maximum = np.abs(XX[:n]).copy()
        blog = [] if use_exact else None
        oo, Xs, Fx, Ft, Xe, kn, gn, pe, psn, spn = run_map(XX, kk, gg, pss, use_exact, sp, blog)
        sp = oo['suppress_start']
        if kk is None and edges_at_origin:
            kk, gg = kn, gates_after([(gate, gn[gate]) for gate, _ in edges_at_origin], gg)
            continue
        oo['key0'] = kk
        if Ft is not None:
            if blog:
                oo['border_log'] = blog
            break
        # pending actions created / executed across the period boundary (or triggers
        # still suppressed at the boundary) changed the discrete structure: continue
        # physically with the new structure
        cnt['struct'] += 1
        seq.append((tuple(pss), np.asarray(gg, np.int8).tobytes(), tuple(sorted(sp))))
        descs.append(discrete.describe(gg, pss, sp))
        XX, kk, gg, pss, sp = Xe, kn, gn, psn, spn
    else:
        seq.append((tuple(pss), np.asarray(gg, np.int8).tobytes(), tuple(sorted(sp))))
        descs.append(discrete.describe(gg, pss, sp))
        err_ = discrete.error('at the end of the period', seq, descs, 40, origin=org['s'])
        if sym is None and err_.cycle is not None and err_.cycle >= 2:
            # the structure repeats every p maps: the physical iteration is attracted
            # by a period-p pattern (ConvergenceError.subharmonic, as for the autonomous solver)
            err_.subharmonic = err_.cycle * nper
            err_.args = (err_.args[0] + '; the attracting period-%d pattern itself: steady_state(nper=%d)'
                         % (err_.subharmonic, err_.subharmonic),)
        raise err_
    tracked.track(oo['x'])
    npd = len(pss)
    oo['X_start'] = Xs
    oo['F'] = register_residual(np.concatenate([Fx, Ft]), oo, n)
    oo['X_end'] = Xe
    oo['pss'], oo['gv0'], oo['key_next'], oo['gv_next'], oo['pend_end'] = \
        tuple(pss), gg, kn, gn, pe
    oo['sp0'], oo['sp_next'] = sp, spn
    oo['sc'] = np.concatenate([scales(), np.full(npd, T)])
    oo['ms'] = np.concatenate([classes(), np.full(npd, T)])
    oo['xm'] = tracked.maximum.copy()
    oo['r'] = float(np.max(np.abs(oo['F']) / oo['sc'])) if len(oo['F']) else 0.0
    oo['J'] = None
    return oo


def diagnose_driven_subharmonic(policy, sym, net, pend, key0, discrete, gates, suppress0, scales, n, plain, tol, nper, oo):
    """period-p pattern (p = 2..8 maps) of the physical transient (only when the solve fails):
        48 plain maps continued from the state of evaluation oo, or from the default start x0 =
        element initial conditions when oo is None; returns (p in periods T, p-map residual, maps
        run) or None.  A clocked converter whose control law fires on ringing (a series-resonant converter
        with a gate-release trigger on the dwell ringing right after turn-on) has a period-2 attractor,
        and period-1 shooting cannot converge"""
    if not policy.diagnose_subharmonics or sym is not None:
        return None
    try:
        if oo is None:
            XX = np.concatenate([net.x0_default.copy(), [p_[0] for p_ in pend]])
            kk, gg, ps_, sp_ = key0, gates, tuple((g_, v_) for (_, g_, v_) in pend), discrete.suppressed(suppress0)
            sc_ = scales()
        else:
            XX, kk, gg = oo['X_end'], oo['key_next'], oo['gv_next']
            ps_ = tuple((gi, v) for (_, gi, v, _) in oo['pend_end'])
            sp_ = oo['sp_next']
            sc_ = oo['sc'][:n]
        seq = []
        for _j in range(48):
            XX, kk, gg, ps_, sp_ = plain(XX, kk, gg, ps_, sp_)
            seq.append((XX[:n].copy(), ps_, np.asarray(gg, np.int8).tobytes()))
            if _j == 23 and min(pattern_distance(seq, pp, sc_, n) for pp in range(2, 9)) > 1e-2:
                return None              # no period-p pattern emerging: stop early
    except PWLError:
        return None
    sc_ = np.maximum(sc_[:n], scales()[:n]) if n else sc_
    pp = period_pattern(seq, sc_, n, tol)
    return (pp[0] * nper, pp[1], len(seq)) if pp else None


def pattern_distance(seq, pp, sc_, n, *, whole=False):
    """largest scaled difference from the states pp maps earlier, over the last cycle or the entire record (seq: (x, pending,
    gates) per map), INF when their discrete states differ"""
    count = len(seq) - pp if whole else pp
    if len(seq) < 2 * pp:
        return INF
    same = all(seq[-1 - i][1:] == seq[-1 - i - pp][1:] for i in range(count))
    d_ = max(float(np.max(np.abs(seq[-1 - i][0] - seq[-1 - i - pp][0]) / sc_)) for i in range(count)) if n else 0.0
    return d_ if same else INF


def pattern_resolution(tol, products):
    """the 1-map distance up to which a sequence of period-end states counts as a period-1 orbit: tol, at least the
    rounding of the composed period map (products x eps, the neutral-direction floor of newton_correction).  Below it
    the floating-point maps of a period-1 orbit can settle on a rounding-level p-cycle (2-map distance exactly 0,
    1-map distance a few ulp), which is no period-p pattern"""
    return max(tol, products * MACHINE_EPSILON)


def period_pattern(seq, sc_, n, tol, *, evolving=False):
    """(p, p-map distance) of the period-p pattern (p = 2..8 maps) the sequence of period-end states has settled
    to: its p-map distance within max(1e3 tol, 1e-4) of the scales and the 1-map distance 100 times larger and
    100 times tol (a 1-map distance at the level of tol is a period-1 orbit whose p-map distance is rounding); None"""
    d1 = pattern_distance(seq, 1, sc_, n)
    for pp in range(2, 9):
        if 2 * pp > len(seq):
            break
        # Measure closure on the last cycle. During evolution the phases must also
        # stay distinct relative to the spread throughout the block of plain maps.
        dp = pattern_distance(seq, pp, sc_, n)
        if dp <= max(1e3 * tol, 1e-4):
            spread = pattern_distance(seq, pp, sc_, n, whole=True) if evolving else dp
            if d1 > 100.0 * max(spread, tol):
                return pp, dp
    return None


def floquet_report(J, sc, products, half_wave=False, held=None):
    """the stability of a converged orbit from its monodromy J (the exact period map Jacobian at the solution, over
    the Newton unknowns: states and the times of pending delayed actions): dict(mu_max, stability, mu_top, bound).
    Multipliers are the eigenvalues of J (half_wave: J is the half-period map G, the period's multipliers are those
    of G^2).  bound: the rounding of J, products x eps x max |J_s| of the scaled J (the floor of the neutral
    directions, newton_correction).  stability 'unstable' when |mu|max > 1 + bound (a Newton solution that a
    transient leaves: not an operating point the circuit reaches by itself), 'neutral' when within the bound of 1 (a
    conserved quantity, a circulating register, a lossless mode), else 'stable'.
    held: the rows C (p x n) of the quantities held in the Newton system (conserved by every configuration of the
    orbit: c^T J = c^T exactly, a multiplier 1 by construction whose computed value carries the rounding of J): the
    multipliers are those of J on the invariant subspace C v = 0 (Q^T J_s Q, Q an orthonormal basis of the null
    space of the scaled rows), 'held' = p of them left out.  A monodromy that is not finite: ConvergenceError."""
    N_ = J.shape[0]
    if N_ == 0:
        return dict(mu_max=0.0, stability='stable', mu_top=[], bound=0.0, held=0)
    S = np.asarray(sc, float)[:N_]
    Js = J * (S[None, :] / S[:, None])
    if not np.all(np.isfinite(Js)):
        raise ConvergenceError('steady state: the monodromy at the solution is not finite: its stability is undetermined')
    bound = max(products, 1) * MACHINE_EPSILON * max(1.0, float(np.max(np.abs(Js))))
    p = 0
    if held is not None and held.shape[0]:
        p = held.shape[0]
        Cs = np.zeros((p, N_))
        Cs[:, :held.shape[1]] = held * S[None, :held.shape[1]]
        Q = np.linalg.svd(Cs)[2][p:].T
        Js = Q.T @ Js @ Q
    if not Js.shape[0]:
        return dict(mu_max=0.0, stability='stable', mu_top=[], bound=float(bound), held=p)
    mod = np.abs(np.linalg.eigvals(Js))
    if half_wave:
        mod = mod * mod
    mod = np.sort(mod)[::-1]
    mu_max = float(mod[0])
    stability = 'unstable' if mu_max > 1.0 + bound else ('neutral' if mu_max >= 1.0 - bound else 'stable')
    return dict(mu_max=mu_max, stability=stability, mu_top=[float(v) for v in mod[:4]], bound=float(bound), held=p)


# The border test of an orbit (classify_orbit).  The period map of a switched circuit is piecewise smooth: its pieces
# are the start states that share one switching pattern (the configurations in the order visited).  Where a contact
# of the orbit is fragile -- a guard touching zero without crossing, a zero-duration contact, simultaneous events
# whose order flips -- the orbit sits on a border between pieces and the map has one-sided derivatives only.
BORDER_PROBE_TOLERANCES = 64.0   # outer probe distance in Newton tolerances (measure of the shooting scales)
BORDER_INNER_RATIO = 16.0        # outer / inner probe distance; one-sided Jacobians are extrapolated in sqrt(distance)
BORDER_SINGULAR_GROWTH = 2.0     # |J_inner| / |J_outer| above it: the one-sided derivative grows without bound
BORDER_EQUAL_RTOL = 1e-6         # rounding floor of the side comparison (scaled, relative); the sides are equal
                                 # within it plus the resolution of their one-sided derivatives: one smooth orbit


def probe_direction(n, sc, cons_x=None, held=None, fixed=None):
    """the fixed probe direction of the border test in the scaled coordinates x / sc: a pseudo-random vector (a 64-bit
    linear congruential sequence, the same in both backends), 0 on the fixed states (the generator states of the
    time-varying sources: their waveform is an input, not a state of the circuit to perturb), with the scaled
    constraint rows of the start configuration (C' dx = 0) and the held quantities removed, max norm 1"""
    v = np.empty(n)
    s = 0x2545F4914F6CDD1D
    for i in range(n):
        s = (s * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
        v[i] = ((s >> 11) * 2.0 ** -53) * 2.0 - 1.0
    if fixed is not None:
        v[np.asarray(fixed, bool)[:n]] = 0.0
    rows = []
    S = np.asarray(sc, float)[:n]
    for C in (cons_x, held):
        if C is not None and C.shape[0]:
            rows.append(np.asarray(C, float)[:, :n] * S[None, :])
    if rows:
        C = np.vstack(rows)
        _, sv, Vt = np.linalg.svd(C, full_matrices=False)
        B = Vt[sv > (sv[0] if sv.size else 0.0) * 1e-12]
        v = v - B.T @ (B @ v)
        if fixed is not None:
            v[np.asarray(fixed, bool)[:n]] = 0.0
    m = float(np.max(np.abs(v))) if n else 0.0
    return v / m if m > 0.0 else v


BORDER_SAMPLES = 16              # border_candidates: sub-steps per interval for the maximum of a guard
BORDER_REACH = 2.0               # classify_orbit: a candidate is probed when the probe reaches it within this factor


BORDER_MAX_ITER = 40             # interior_maximum: iterations of the search
BORDER_SCREEN = 4.0              # border_candidates: a guard is searched when its margin bound is within this factor
BORDER_END_SCREEN = 1e3          # ... a guard largest at an interval's end: margin within this many rho of its scale


def interior_maximum(M, c, Z, k, h, expm):
    """the time of the maximum of g(t) = c e^{M t} z_a in the bracket [(k - 1) h, (k + 1) h] around the sample k
    (Z[s] = e^{M s h} z_a, g(Z[k]) the largest sample): the root of g' = c M w(t), bracketed by the signs of g' at
    the neighbouring samples, by Newton steps on g' (g'' = c M^2 w) kept inside the bracket, a bisection where a step
    leaves it; one propagation e^{M dt} from the sample k per evaluation.  Without a sign change of g' at the bracket
    ends: golden section on g."""
    cM = c @ M
    cMM = cM @ M
    first, last = max(0, k - 1), min(k + 1, len(Z) - 1)
    lo, hi = first * h, last * h
    d_lo, d_hi = float(cM @ Z[first]), float(cM @ Z[last])
    if d_lo > 0.0 > d_hi:
        t, w = k * h, Z[k]
        for _ in range(BORDER_MAX_ITER):
            d1, d2 = float(cM @ w), float(cMM @ w)
            if d1 > 0.0:
                lo = t
            elif d1 < 0.0:
                hi = t
            else:
                return t
            t_new = t - d1 / d2 if d2 < 0.0 else 0.5 * (lo + hi)
            if not (lo < t_new < hi):
                t_new = 0.5 * (lo + hi)
            if abs(t_new - t) <= 1e-13 * h or hi - lo <= 1e-13 * h:
                return t_new
            t = t_new
            w = expm(M * (t - k * h)) @ Z[k]
        return t
    gr = 0.5 * (math.sqrt(5.0) - 1.0)
    x1, x2 = hi - gr * (hi - lo), lo + gr * (hi - lo)
    f1, f2 = float(c @ (expm(M * x1) @ Z[0])), float(c @ (expm(M * x2) @ Z[0]))
    for _ in range(BORDER_MAX_ITER):
        if f1 > f2:
            hi, x2, f2 = x2, x1, f1
            x1 = hi - gr * (hi - lo)
            f1 = float(c @ (expm(M * x1) @ Z[0]))
        else:
            lo, x1, f1 = x1, x2, f2
            x2 = lo + gr * (hi - lo)
            f2 = float(c @ (expm(M * x2) @ Z[0]))
    return 0.5 * (lo + hi)


def border_candidates(log, n, sc, rho, t_end, ncols):
    """the borders of the period map near an orbit, from the record of one run along it (integrate.Run.border_log:
    ('piece', a, t, z, Jz, floor) per interval (floor: the absolute floor of each guard's event tolerance), ('event',
    a, t, z, Jz, crossed rows) per state event, ('instant', t) per scheduled instant): [(distance, direction)] with direction the gradient of the border quantity with respect to
    the scaled start state (x / sc) and distance the quantity's margin over the 1-norm of that gradient (the scaled
    perturbation that reaches the border), for every quantity within rho of its border:
    - a guard that approaches zero inside an interval without crossing (its interior maximum g* < 0, margin -g*,
      gradient c Phi(t*)), or whose largest value is at the interval's end (a scheduled instant or another guard's
      event: margin -g(t_b), gradient c Phi(tau) plus g' grad t_b at an event);
    - two state events of the run, or the rows crossed at one event, whose times are within the perturbation of each
      other (margin the time difference, gradient grad t_j - grad t_i: their order flips across the border);
    - a state event within the perturbation of a scheduled instant or the period end (an edge, a delayed action).
    Event-time gradients: grad t = -(c Jz) / (c f) of the crossed row c, f = M z."""
    from scipy.linalg import expm
    S = np.asarray(sc, float)[:n]
    out = []

    def scaled(g):
        return np.asarray(g, float)[:n] * S

    def add(margin, g):
        gs = scaled(g)
        w = float(np.sum(np.abs(gs)))
        if w > 0.0 and margin <= rho * w:
            out.append((margin / w, gs))

    def add_time(margin, g, speed):
        # g: the gradient of a time or of the difference of two.  One that moves the states, at their largest scaled rate
        # (speed), by less than their rounding belongs to a fixed time (guards held on zero up to an edge): no border
        if speed * float(np.sum(np.abs(scaled(g)))) > 4 * (len(S) + 1) * MACHINE_EPSILON:
            add(margin, g)

    times = []                       # (t, gradient, largest scaled rate of the states) of every state event
    instants = [t_ for (k_, *rest) in log if k_ == 'instant' for t_ in rest]
    if log and log[0][0] == 'piece':
        instants.append(log[0][2])
    instants.append(t_end)
    for k, ent in enumerate(log):
        if ent[0] == 'contact':
            # a tangent contact the run resolved as no crossing: the guard at zero, its gradient c Jz
            _, a, t, z, Jz, rows = ent
            for r_ in rows:
                add(0.0, np.asarray(a.Cev[r_], float) @ Jz[:, :ncols])
            continue
        if ent[0] == 'event':
            _, a, t, z, Jz, rows = ent
            f = a.M @ z
            speed = float(np.max(np.abs(f[:n])[S > 0.0] / S[S > 0.0], initial=0.0))
            grads = [crossing_time_gradient(a.Cev[r_], f, Jz[:, :ncols]) for r_ in rows]
            grads = [g for g in grads if g is not None]
            for i_ in range(len(grads)):
                for j_ in range(i_ + 1, len(grads)):
                    add_time(0.0, grads[j_] - grads[i_], speed)
            if grads:
                times.append((t, grads[0], speed))
        elif ent[0] == 'piece':
            _, a, ta, za, Jza = ent[:5]
            tb = t_end
            nxt_ent = None
            for nxt in log[k + 1:]:
                if nxt[0] == 'contact':
                    continue
                tb = nxt[2] if nxt[0] in ('piece', 'event') else nxt[1]
                nxt_ent = nxt
                break
            tau = tb - ta
            if tau <= 0.0 or a.Cev.shape[0] == 0:
                continue
            # the interval opens at the run start, a scheduled instant or a state event; at a state event the crossed
            # guards and their partners (the same function with the opposite sign) sit on zero by construction
            prev_ent = next((p_ for p_ in reversed(log[:k]) if p_[0] != 'contact'), None)
            start_after_instant = prev_ent is None or (prev_ent[0] in ('instant', 'event') and
                                                       (prev_ent[1] if prev_ent[0] == 'instant' else prev_ent[2]) == ta)
            crossed_rows = []
            if prev_ent is not None and prev_ent[0] == 'event':
                for r_ in prev_ent[5]:
                    fid_ = prev_ent[1].ev_id[r_]
                    if fid_ in a.ev_row:
                        crossed_rows.append(np.asarray(a.Cev[a.ev_row[fid_]], float))
            h = tau / BORDER_SAMPLES
            E = expm(a.M * h)
            Z = [np.asarray(za, float)]
            for _ in range(BORDER_SAMPLES):
                Z.append(E @ Z[-1])
            G = np.array(Z) @ np.asarray(a.Cev, float).T          # (samples, guards)
            for j in range(G.shape[1]):
                g = G[:, j]
                c = np.asarray(a.Cev[j], float)
                # a value at the start within the resolution band of zero that falls at once is a touch there, not a
                # crossing
                tol0 = RESOLUTION_RELATIVE_TOLERANCE * float(np.abs(c) @ np.abs(Z[0]))
                touch0 = abs(g[0]) <= tol0 and g[1] < 0.0
                if np.any(np.sign(g[2:]) != np.sign(g[1:-1])) or (np.sign(g[1]) != np.sign(g[0]) and not touch0):
                    continue                                       # it crosses: an event of the run
                kmax = int(np.argmax(g))
                first, last = max(0, kmax - 1), min(kmax + 1, BORDER_SAMPLES)
                cM = c @ a.M
                inside = False
                if kmax in (0, BORDER_SAMPLES):
                    # A derivative sign at the end of the mesh is meaningful
                    # only to the rounding of the two length-N dot products.
                    nu = 2 * len(c) * (MACHINE_EPSILON / 2)
                    error_row = (nu / (1 - nu)) * (np.abs(c) @ np.abs(a.M))
                    inside = (cM @ Z[first] > error_row @ np.abs(Z[first]) and
                              cM @ Z[last] < -(error_row @ np.abs(Z[last])))
                if not inside and kmax == BORDER_SAMPLES and g[-1] < 0.0:
                    # the largest value at the interval's end (a scheduled instant or a state event of another guard):
                    # margin -g(t_b), gradient c Phi(tau) Jz_a plus, at a state event, g' grad t_b
                    if -g[-1] > BORDER_END_SCREEN * rho * float(np.abs(c) @ np.abs(Z[-1])):
                        continue
                    row = c
                    for _ in range(BORDER_SAMPLES):
                        row = row @ E
                    grad = row @ Jza[:, :ncols]
                    tg = event_time_gradient(nxt_ent)
                    if tg is not None:
                        grad = grad + float(c @ (a.M @ Z[-1])) * tg[:ncols]
                    add(-float(g[-1]), grad)
                    continue
                if not inside and kmax == 0 and (g[0] < 0.0 or touch0) and start_after_instant and \
                        not any(np.array_equal(c, cr) or np.array_equal(c, -cr) for cr in crossed_rows):
                    # the largest value at the start of an interval (the run start, a scheduled instant, a state event
                    # whose guards it is not): the jump of the instant lands the guard short of zero by -g(t_a); a
                    # perturbation that lifts it makes the instant fire the trigger (a jump crossing).  Margin -g(t_a),
                    # gradient c Jz_a
                    if -g[0] > BORDER_END_SCREEN * rho * float(np.abs(c) @ np.abs(Z[0])):
                        continue
                    add(max(-float(g[0]), 0.0), c @ Jza[:, :ncols])
                    continue
                if not inside and kmax in (0, BORDER_SAMPLES):
                    continue                                       # no interior approach
                # screen: the maximum exceeds the largest sample by at most h max |g'| over the bracket (g' at the
                # three samples); a guard whose margin stays beyond BORDER_SCREEN times the reach (gradient at the
                # sample) is no candidate and needs no search
                slope = max(abs(float(cM @ Z[s_])) for s_ in range(first, last + 1))
                row = c
                for _ in range(kmax):
                    row = row @ E
                if -g[kmax] - h * slope > BORDER_SCREEN * rho * float(np.sum(np.abs(scaled(row @ Jza[:, :ncols])))):
                    continue
                ts_ = interior_maximum(a.M, c, Z, kmax, h, expm)
                Et = expm(a.M * ts_)
                gm = float(c @ (Et @ za))
                # a maximum at or above zero between samples that do not change sign: a touch (margin 0)
                add(max(-gm, 0.0), c @ (Et @ Jza[:, :ncols]))
    times.sort(key=lambda p: p[0])
    for i_ in range(1, len(times)):
        (t0, g0, v0), (t1, g1, v1) = times[i_ - 1], times[i_]
        add_time(t1 - t0, g1 - g0, max(v0, v1))
    for t, g, speed in times:
        for ts_ in instants:
            add_time(abs(t - ts_), g, speed)
    out.sort(key=lambda p: p[0])
    return out


def event_time_gradient(ev):
    """grad t of a state event entry of the border log (that of its first crossed row that defines a time), None for
    any other entry"""
    if ev is None or ev[0] != 'event':
        return None
    _, a, _, z, Jz, rows = ev
    f = a.M @ z
    return next((g for g in (crossing_time_gradient(a.Cev[r_], f, Jz) for r_ in rows) if g is not None), None)


def screen_border_candidates(log, cands, n, sc, rho):
    """the candidates of border_candidates that a probe can reach: (kept, number left out).  A guard largest at the
    start of an interval is a candidate with the gradient c Jz_a of its value at the opening of the run along the
    orbit.  A perturbed run opens that interval at the same time when a scheduled instant or the run start opens it,
    at its own event time t_e + grad t_e dx when a state event does; the guard there is c (z_a + Jz_a dx), plus
    (c f_a) grad t_e dx at a state event, to first order (f_a = M z_a, the rate after the opening).  When that total
    gradient moves the guard over the probe radius (max-norm rho in the scales, the most favourable direction: rho
    times its scaled 1-norm, with the factor BORDER_REACH of classify_orbit) by less than its margin or its zero band,
    no probe crosses that border (a guard tied to the event, e.g. the voltage of a diode at the instant its current
    reaches zero): the candidate is left out.  The zero band is the run's own resolution of the guard at the opening:
    RESOLUTION_RELATIVE_TOLERANCE of its terms plus the absolute floor of its event tolerance (the piece entry's
    floor), the band in which the instant decides a value by its derivatives (a value within it that falls is below
    zero).  Every other candidate is kept as it is."""
    S = np.asarray(sc, float)[:n]
    total = {}
    prev, last = None, None              # the entry before this one that is not a contact
    for ent in log:
        prev = last
        if ent[0] != 'contact':
            last = ent
        if ent[0] != 'piece':
            continue
        if prev is None or (prev[0] == 'instant' and prev[1] == ent[2]):
            tg = 0.0                     # opened at a fixed time
        elif prev[0] == 'event' and prev[2] == ent[2]:
            tg = event_time_gradient(prev)
            if tg is None:
                continue
            tg = np.asarray(tg, float)[:n] * S
        else:
            continue
        _, a, _, za, Jza, floor = ent
        za = np.asarray(za, float)
        f = a.M @ za
        for j in range(a.Cev.shape[0]):
            c = np.asarray(a.Cev[j], float)
            raw = np.asarray(c @ Jza, float)[:n] * S
            reach = BORDER_REACH * rho * float(np.sum(np.abs(raw + float(c @ f) * tg)))
            band = RESOLUTION_RELATIVE_TOLERANCE * float(np.abs(c) @ np.abs(za)) + float(floor[j])
            key = raw.tobytes()
            prev_reach = total.get(key)
            total[key] = (reach, band) if prev_reach is None else (max(prev_reach[0], reach), min(prev_reach[1], band))
    kept = []
    for cand in cands:
        v = np.asarray(cand[1], float)
        hit = None if (len(cand) > 2 and cand[2]) else total.get(v.tobytes())
        if hit is not None and hit[0] < max(cand[0] * float(np.sum(np.abs(v))), hit[1]):
            continue
        kept.append(cand)
    return kept, len(cands) - len(kept)

def project_direction(v, n, sc, cons_x=None, held=None, fixed=None):
    """a scaled direction with the constraint rows of the start configuration and the held quantities removed and the
    fixed states zeroed (as probe_direction), max norm 1 (zero when nothing is left)"""
    v = np.array(v, float)[:n]
    if fixed is not None:
        v[np.asarray(fixed, bool)[:n]] = 0.0
    rows = []
    S = np.asarray(sc, float)[:n]
    for C in (cons_x, held):
        if C is not None and C.shape[0]:
            rows.append(np.asarray(C, float)[:, :n] * S[None, :])
    if rows:
        C = np.vstack(rows)
        _, sv, Vt = np.linalg.svd(C, full_matrices=False)
        B = Vt[sv > (sv[0] if sv.size else 0.0) * 1e-12]
        v = v - B.T @ (B @ v)
        if fixed is not None:
            v[np.asarray(fixed, bool)[:n]] = 0.0
    m = float(np.max(np.abs(v))) if n else 0.0
    return v / m if m > 0.0 else v * 0.0


def start_rows(a, z, n):
    """what the probe direction of the border test keeps fixed at the start of the map: (rows, resting, guards) with
    rows the constraint rows of the start configuration a (C' dx = 0; a probe off them is projected back by the
    start), resting the states that enter a guard of a which is zero at the start state z within the resolution band
    RESOLUTION_RELATIVE_TOLERANCE of its terms, and guards [(value, row over the states)] of those guards.  The start
    rests on such a guard: a perturbation across it changes the configuration of the start instant.  The fixed probe
    direction leaves these states alone; the border test probes each resting guard along its own row
    (border_candidates_at_start)."""
    rows = np.asarray(a.cons_x, float)[:, :n] if a.cons_x is not None and a.cons_x.shape[0] else None
    resting = np.zeros(n, bool)
    guards = []
    if a.Cev.shape[0]:
        g = a.Cev @ z
        sel = np.abs(g) <= RESOLUTION_RELATIVE_TOLERANCE * (a.Cabs @ np.abs(z))
        if sel.any():
            resting = np.any(a.Cev[sel][:, :n] != 0.0, axis=0)
            guards = [(float(g[j]), np.asarray(a.Cev[j][:n], float)) for j in np.flatnonzero(sel)]
    return rows, resting, guards


def tracking_margins(net, a, z, n, time_tolerance):
    """per rate limiter tracking its input at the start (configuration a, state z): (margin, row over the states) of
    its position check x - u against the band of the instant (segments.departures): a start beyond the band slews"""
    from .segments import RATE
    out = []
    for j, sb in enumerate(net.seg):
        if sb.kind != RATE or a.key[net.moff + j] != 0:
            continue
        u = np.asarray(a.seg_u[j], float)
        d = z[sb.x] - u @ z
        band = (RESOLUTION_RELATIVE_TOLERANCE * (abs(z[sb.x]) + np.abs(u) @ np.abs(z))
                + (max(sb.p) + abs(a.M[sb.x] @ z)) * time_tolerance)
        row = -u[:n].copy()
        row[sb.x] += 1.0
        out.append((max(band - abs(d), 0.0), row))
    return out


def border_candidates_at_start(guards, n, sc, generators):
    """the borders the start instant rests on (start_rows guards, tracking_margins): (distance, scaled row, True) per
    guard (value or margin, row) whose row
    reaches a state that is not a generator state; True marks a direction that is probed as it is (not projected onto
    the start constraints: crossing the guard changes the start configuration whose constraints they are)"""
    S = np.asarray(sc, float)[:n]
    out = []
    for val, row in guards:
        gs = np.asarray(row, float)[:n] * S
        gs[np.asarray(generators, bool)[:n]] = 0.0
        w = float(np.sum(np.abs(gs)))
        if w > 0.0:
            out.append((abs(val) / w, gs, True))
    return out


BORDER_FD_RATIO = 256.0          # side_difference_jacobian: step = the probe's offset / this (far inside the side)


def side_difference_jacobian(probe, Xb, sig_b, offset, S):
    """the one-sided Jacobian of the map at the probe Xb inside a side (pattern sig_b) by central differences in every
    unknown, steps h = offset / BORDER_FD_RATIO and h / 2 (offset: the probe radius per unknown, rho x its scale),
    Richardson-combined: (J, resolution) with the resolution the
    largest scaled difference of the two step sizes; None when a difference run fails or leaves the side's pattern
    (probe(X', False) -> (signature, J, image) or None)"""
    N_ = len(Xb)
    off = np.abs(np.asarray(offset, float)[:N_])
    Js = []
    for div in (BORDER_FD_RATIO, 2.0 * BORDER_FD_RATIO):
        J = np.zeros((N_, N_))
        for j in range(N_):
            h = off[j] / div
            e = np.zeros(N_)
            e[j] = h
            p, m = probe(Xb + e, False), probe(Xb - e, False)
            if p is None or m is None or p[0] != sig_b or m[0] != sig_b or len(p) < 3 or p[2] is None or m[2] is None:
                return None
            J[:, j] = (np.asarray(p[2], float) - np.asarray(m[2], float)) / (2.0 * h)
        Js.append(J)
    Sc = np.asarray(S, float)[:N_]
    J = (4.0 * Js[1] - Js[0]) / 3.0
    r = float(np.max(np.abs((Js[1] - Js[0]) * (Sc[None, :] / Sc[:, None]))))
    return J, r


def orbit_acceptable(fl):
    """whether a plain solve may return an orbit of this stability report: stable or neutral; on a border
    ('grazing': one-sided derivatives that differ beyond their resolution) exactly when every side is stable,
    neutral or inadmissible (a side with a growing direction is left by arbitrarily small perturbations on that
    side; an inadmissible side has no start state to leave by).  An undetermined side -- no one-sided derivative even
    by differences -- gives no evidence either way: not acceptable"""
    if fl['stability'] == 'grazing':
        return all(s_['stability'] in ('stable', 'neutral', 'inadmissible') for s_ in fl['sides'])
    return fl['stability'] != 'unstable'


GRAZING_ORBITS_LISTED = 8        # distinct grazing orbits an orbit search names in its report


def note_grazing(seen, fl):
    """add the one-sided largest multipliers of a grazing orbit (descending) to seen unless an entry equal to 1e-6
    (relative) is there; at most GRAZING_ORBITS_LISTED entries"""
    v = sorted((float(s_['mu_max']) for s_ in fl['sides']), key=lambda m_: -np.inf if m_ != m_ else m_,
               reverse=True)
    for w in seen:
        if len(w) == len(v) and all((a == b) or abs(a - b) <= 1e-6 * max(1.0, abs(a)) for a, b in zip(w, v)):
            return
    if len(seen) < GRAZING_ORBITS_LISTED:
        seen.append(v)


def classify_orbit(J0, exact, nonsmooth, sig0, X, n, sc, tol, report, probe, cons_x=None, held=None, fixed=None,
                   candidates=None):
    """stability report of a converged orbit X (Newton unknowns: states, then pending action times) with the border
    test.  J0: the solver's monodromy of the realized pattern sig0, exact (saltation matrices) when exact, else its
    finite-difference Jacobian (a tangent guard on the orbit); nonsmooth: the realized run had simultaneous events
    whose orders disagree.  report(J) -> floquet_report dict; probe(X', jac) -> (signature, J or None) of the map at
    X' (J: its exact Jacobian, None when the run has none), None when the run fails.

    The map is probed at X +- d, d = BORDER_PROBE_TOLERANCES tol sc u (u: probe_direction, states only).  Both
    probes in the pattern of X (a probe whose run raises an engine error counts as no evidence) and no disagreeing
    orders: the orbit is inside its piece to its own resolution, the report of J0.  Otherwise it is on a border:
    each side's Jacobian is the limit of the exact Jacobian of the map at X + s d' as d' -> 0 on that side,
    extrapolated from d' = d and d / BORDER_INNER_RATIO in sqrt(|d'|) (the duration of a contact grows as the
    square root of its depth); a side whose Jacobian grows by more than BORDER_SINGULAR_GROWTH between the two
    probes has an unbounded derivative (multiplier inf).  A side without exact Jacobians (a tangent guard on it) takes
    the exact J0 when the realized pattern is that side's, else it is 'undetermined'.  A side whose two probe runs both
    raise an engine error has no admissible start state: 'inadmissible', left out of the class and of
    orbit_acceptable.  No side determined, or the sides equal to BORDER_EQUAL_RTOL (the map is differentiable across
    the border): the report of J0 (of the sides' mean when J0 is not exact).  Else stability 'grazing' with sides =
    [{side, stability, mu_max, mu_top, singular}], mu_max the largest determined side's."""
    N_ = len(X)
    S = np.asarray(sc, float)[:N_]
    rho = BORDER_PROBE_TOLERANCES * tol
    reach = []          # per direction: its candidate's distance (None: the fixed direction, no record)
    if candidates is None:
        dirs = [probe_direction(n, S, cons_x, held, fixed)]
        reach = [None]
    else:
        # the borders the orbit's own record shows within the probe radius (border_candidates), nearest first
        # A candidate is probed only when the probe along its direction (the gradient with the start constraints and
        # held quantities removed, step rho) reaches its border to first order (with a factor BORDER_REACH of room):
        # the filter of border_candidates bounds the margin by the 1-norm of the gradient, what a perturbation of
        # max-norm rho in the most favourable direction could reach
        # A guard the start rests on (third entry True) is probed along its own row as it is.
        dirs = []
        for cand in candidates:
            dist, v = cand[0], cand[1]
            if len(cand) > 2 and cand[2]:
                m_ = float(np.max(np.abs(v[:n])))
                w = np.asarray(v[:n], float) / m_ if m_ > 0.0 else np.zeros(n)
            else:
                w = project_direction(v, n, S, cons_x, held, fixed)
            if not np.any(w):
                continue
            g1 = float(np.sum(np.abs(v)))
            if dist * g1 > BORDER_REACH * rho * abs(float(np.dot(v, w))):
                continue
            if not any(np.allclose(w, w0) or np.allclose(w, -w0) for w0 in dirs):
                dirs.append(w)
                reach.append(dist)
    d = None
    d_reach = None
    for k_, u in enumerate(dirs):
        d_ = np.zeros(N_)
        d_[:n] = rho * S[:n] * u
        plus, minus = probe(X + d_, False), probe(X - d_, False)
        if (plus is not None and plus[0] != sig0) or (minus is not None and minus[0] != sig0):
            d = d_
            d_reach = reach[k_] if k_ < len(reach) else None
            break
    if d is None:
        if not nonsmooth:
            return report(J0)
        d = np.zeros(N_)
        d[:n] = rho * S[:n] * (dirs[0] if dirs else probe_direction(n, S, cons_x, held, fixed))

    def scaled(J):
        return np.asarray(J, float) * (S[None, :] / S[:, None])

    sides, Js, res = [], [], []
    for side in (1, -1):
        outer, inner = probe(X + side * d, True), probe(X + side * d / BORDER_INNER_RATIO, True)
        if outer is None and inner is None:
            # both runs of this side raise an engine error: no admissible start lies there (a state the start
            # instant cannot hold), the side does not enter the classification
            sides.append(dict(side=side, stability='inadmissible', mu_max=float('nan'), mu_top=[], singular=False))
            Js.append(None)
            res.append(float('inf'))
            continue
        if inner is not None and inner[1] is None and exact and inner[0] == sig0:
            J = np.asarray(J0, float)        # the realized side: its exact monodromy at the orbit
            res.append(0.0)
        elif outer is None or inner is None or outer[1] is None or inner[1] is None:
            # no exact Jacobian on this side (a delayed action whose timing the probe moves, a tangent guard): the
            # one-sided derivative by central differences around a probe inside the side, with steps far inside its
            # distance to the border; 'undetermined' when no difference stays in the side's pattern
            # Use the same side of a second border as the exact-Jacobian path.
            use_inner = inner is not None and (outer is None or (
                inner[0] != outer[0] and not (inner[0] == sig0 and d_reach is not None)))
            base, f_ = (inner, 1.0 / BORDER_INNER_RATIO) if use_inner else (outer, 1.0)
            fd = side_difference_jacobian(probe, X + side * f_ * d, base[0], f_ * rho * np.asarray(S, float), S)
            if fd is None:
                sides.append(dict(side=side, stability='undetermined', mu_max=float('nan'), mu_top=[], singular=False))
                Js.append(None)
                res.append(float('inf'))
                continue
            J, r_fd = fd
            res.append(r_fd)
        else:
            Jo, Ji = np.asarray(outer[1], float), np.asarray(inner[1], float)
            if outer[0] == inner[0]:
                go, gi = float(np.max(np.abs(scaled(Jo)))), float(np.max(np.abs(scaled(Ji))))
                if gi > BORDER_SINGULAR_GROWTH * max(go, 1.0):
                    sides.append(dict(side=side, stability='unstable', mu_max=float('inf'), mu_top=[float('inf')],
                                      singular=True))
                    Js.append(None)
                    res.append(float('inf'))
                    continue
                r_ = float(np.sqrt(BORDER_INNER_RATIO))
                J = (r_ * Ji - Jo) / (r_ - 1.0)
                # resolution of the one-sided derivative: the correction the extrapolation made to the inner probe
                res.append(float(np.max(np.abs(scaled(J - Ji)))))
            elif inner[0] == sig0 and d_reach is not None:
                # a border from the orbit's record that the inner probe did not cross (the band of the instant moves
                # the crossing out, or the border lies between the probes): the side beyond it is the outer probe's
                J = Jo
                res.append(0.0)
            else:
                J = Ji                       # the outer probe crossed a further border: the inner one alone
                res.append(float(np.max(np.abs(scaled(Ji - Jo)))))
        f_ = report(J)
        sides.append(dict(side=side, stability=f_['stability'], mu_max=f_['mu_max'], mu_top=f_['mu_top'],
                          singular=False))
        Js.append(J)
    determined = [k for k in range(2) if sides[k]['stability'] not in ('undetermined', 'inadmissible')]
    if not determined:
        return report(J0)
    if Js[0] is not None and Js[1] is not None:
        # the sides agree within the resolution of the one-sided derivatives (and the rounding floor): one smooth
        # orbit; its report carries the sides so that the caller sees them
        A, B = scaled(Js[0]), scaled(Js[1])
        floor_ = BORDER_EQUAL_RTOL * max(1.0, float(np.max(np.abs(A))))
        if float(np.max(np.abs(A - B))) <= res[0] + res[1] + floor_:
            fl_s = report(J0) if exact else report(0.5 * (Js[0] + Js[1]))
            return dict(fl_s, sides=sides, probe=float(rho))
    worst = max(determined, key=lambda k: sides[k]['mu_max'])
    fl = report(Js[worst]) if Js[worst] is not None else dict(
        mu_max=sides[worst]['mu_max'], mu_top=sides[worst]['mu_top'], bound=0.0, held=0)
    # on a border (one-sided derivatives that differ beyond their resolution): the label is the sides' common class
    # when both are determined and agree (a border that does not change the verdict: 'stable', 'neutral' or
    # 'unstable'), 'grazing' when they differ or one is undetermined; the sides are listed either way (border True)
    classes_ = set(s_['stability'] for s_ in sides if s_['stability'] != 'inadmissible')
    label = classes_.pop() if len(classes_) == 1 and 'undetermined' not in classes_ else 'grazing'
    fl = dict(fl, mu_max=float(sides[worst]['mu_max']), stability=label, sides=sides, probe=float(rho))
    fl['_J_worst'] = Js[worst]
    return fl


def register_residual(F, oo, n):
    """F with the entries of the registers whose period residual is within the arithmetic rounding of their own
    map (run output 'register_rounding', DiscreteNet.write) set to 0: a held register is a fixed point of its
    discrete map exactly, to the rounding of the map that computes it, whatever the tolerance; a residual beyond that
    rounding stays and is judged in its scale like every state"""
    rr = oo.get('register_rounding')
    if rr is None or not np.any(rr):
        return F
    F = np.array(F, dtype=float)
    k = min(n, len(rr))
    small = (rr[:k] > 0.0) & (np.abs(F[:k]) <= rr[:k])
    F[:k][small] = 0.0
    return F


def residual_in_scales(F, sc, conserved=None, cons_x=None):
    """the residual measure r of an evaluation in the given scales: max |F_i| / sc_i, or, with held conserved
    quantities (C, g) (held_residual), the residual of the equations the bordered Newton system solves"""
    if conserved is None:
        return float(np.max(np.abs(F) / sc)) if len(F) else 0.0
    return held_residual(F, sc, conserved, cons_x)[0]


HELD_DIRECTION_FLOOR = 1e-6     # held_residual: smallest norm of what is left of a unit held row
                                # after the constraint normals / earlier rows are removed (else: no direction)
HELD_ROUNDING_FACTOR = 30.0     # check_conserved_residual: conserved_residual allowed up to this
                                # multiple of the accumulated rounding scale (stiffness_span) of the period map


def check_conserved_residual(r_held, span, tol, held, what='steady state'):
    """the part of F removed from r (held_residual, info['conserved_residual']) must be rounding.

    In exact arithmetic C_k F = 0 for every x only when C_k x is conserved by every configuration the orbit visits;
    the removed component is then the period map's rounding along a multiplier-1 direction.  Its scale: the doubling
    chain of e^{M h} loses up to about eps |lambda|max h per step (the stiffness indicator; integrate.warn_stiff:
    measured errors up to 30 x it), and the steps of a period add up, so eps |lambda|max (t1 - t0) of the map
    (run output stiffness_span, info['conserved_rounding']; a configuration on tables from the exact stamps contributes
    its error per base step over h in place of eps |lambda|max).  The per-step indicator alone is not a bound
    (t_ports P_under: conserved_residual 8.3e-7 = 4000 x it); the accumulated one is not a strict bound either
    (other rounding: jumps / projections at configuration changes): measured conserved_residual / span 5.2 (P_under,
    Python; 4.2 C++), <= 0.5 on the other t_ports ports and <= 4e-3 over ron 0.1 mOhm .. 1 Ohm of
    tests/core/test_held_residual.py, hence the factor 30 (also the measured worst case of the per-step indicator,
    docs/reference.md, info['stiffness']).  A held quantity that is not conserved (a conduction
    path the conservation graph does not see, an orbit leaving the configurations the quantity was found for) leaves
    a component C F that is not rounding; removing it from r would report an orbit that is not periodic as converged.
    Accepted: r_held <= max(tol, HELD_ROUNDING_FACTOR * span); above, ConvergenceError naming the held quantities.  Not detectable by any measure: a non-conservation below the rounding scale (a leak whose rate is
    below eps |lambda|max)."""
    if not held or not (r_held > tol):
        return
    bound = max(tol, HELD_ROUNDING_FACTOR * float(span))
    if r_held <= bound:
        return
    err = ConvergenceError(
        '%s: the residual along the held conserved quantities (%s) is %.2e, above rounding (bound %.2e = max(tol, '
        '%g x eps |lambda|max T = %.2e)): a held quantity is not conserved by this orbit (a conduction path the '
        'conservation graph does not contain, or an orbit outside the configurations it was found for) -- the '
        'converged state would not be periodic' % (what, ', '.join(str(k) for k in held), r_held, bound,
                                                     HELD_ROUNDING_FACTOR, float(span)))
    err.conserved_residual = float(r_held)
    raise err


def held_residual(F, sc, conserved, cons_x=None):
    """(r, r_held) of a residual F = x(T) - x(0) when conserved quantities (C, g) are held.

    The bordered Newton system (newton_correction) replaces, for each held quantity, the equation C_k F = 0 by
    C_k x = the held value: C_k (J - I) = 0 holds exactly, so C_k F = 0 for every x in exact arithmetic and no step
    can change it; the multiplier mu takes up its computed value, which is the period map's rounding along a
    direction with multiplier 1 (no restoring dynamics: t_ports two_corefloat -1.84e-16 C per period on a plate
    charge sum of 1e-8 C; without the holding, Newton reduces it only by moving the charge along the neutral orbit, to
    1.8e-5 C).  The convergence measure is therefore the residual of
    the solved equations: F / sc without its component along the directions no Newton step can change, and
    |g_k| / |w_k| (distance of C_k x to the held value in the scaled units, w_k = C_k sc).  In the scaled system a
    step dx (tangent to the start configuration's constraints cons_x, C' dx = 0) changes F / sc only within the
    complement of the constraint normals N = span(sc cons_x^T) and of w; inside that complement the unchangeable
    direction of quantity k is w_k with its N part removed (w_k^T A = 0 and n^T A dx = 0).  Those directions
    (orthonormalised) are removed from F / sc; the constraint-normal part of F itself stays in r as without held
    quantities.  r_held: max of the removed component (reported, info['conserved_residual']).
    Without held quantities r = max |F_i| / sc_i, r_held = 0."""
    if not len(F):
        return 0.0, 0.0
    Fr, rg, Fp = held_projection(F, sc, conserved, cons_x)
    return max(float(np.max(np.abs(Fr))), rg), (float(np.max(np.abs(Fp))) if Fp is not None else 0.0)


def held_projection(F, sc, conserved, cons_x=None):
    """(F / sc without its components along the held quantities' directions, the largest distance of a held quantity
    to its value in the scaled units, the removed component or None) -- the parts of held_residual; an unknown with
    sc_i = 0 enters with 0"""
    F = np.asarray(F, float)
    sc = np.asarray(sc, float)
    pos = sc > 0
    Fs = np.zeros(len(F))
    Fs[pos] = F[pos] / sc[pos]
    if conserved is None:
        return Fs, 0.0, None
    Cc, g = conserved
    p, n = Cc.shape
    N_ = len(Fs)
    Qn = None
    if cons_x is not None and cons_x.shape[0] > 0:
        Cs_T = np.zeros((N_, cons_x.shape[0]))
        Cs_T[:n] = (cons_x * sc[None, :n]).T
        Qn = np.linalg.qr(Cs_T, mode='reduced')[0]      # orthonormal basis of the constraint normals
    rg = 0.0
    basis = []
    for k in range(p):
        w = np.zeros(N_)
        w[:n] = Cc[k] * sc[:n]
        nw = float(np.sqrt(w @ w))
        if nw == 0.0:
            continue
        rg = max(rg, abs(float(g[k])) / nw)
        w /= nw
        if Qn is not None:
            w -= Qn @ (Qn.T @ w)
        for q in basis:                      # modified Gram-Schmidt: orthonormal basis of the held directions
            w -= (q @ w) * q
        nq = float(np.sqrt(w @ w))
        # a held row that lies (to rounding) in the span of the constraint normals or of the rows
        # before it adds no direction: what is left of the unit row is rounding, and normalising it would remove F
        # along an arbitrary direction (a real residual hidden).  Below HELD_DIRECTION_FLOOR it is skipped: that
        # part of F stays in r.
        if nq > HELD_DIRECTION_FLOOR:
            basis.append(w / nq)
    Fp = np.zeros(len(Fs))
    for q in basis:
        Fp += (q @ Fs) * q
    return Fs - Fp, rg, Fp


def large_step_ok(ot, o, r, es, e, lam):
    """section_newton_trial (autonomous solver): a step beyond 10 state scales counts only if the trial's residual,
    measured in the CURRENT iterate's scales (r_base), has halved and the simplified correction decreased: the trial's
    own scales (running maxima of the trial period) grow with such a step and make its residual small by themselves"""
    if lam * e <= 10.0:
        return True
    return residual_in_scales(ot['F'], o['sc'], ot.get('conserved'), ot.get('cons_x')) <= 0.5 * r and es <= (1.0 - 0.25 * lam) * e


def line_search_accepts(ot, o, r, es, e, lam):
    """section_newton_trial (autonomous solver): sufficient decrease of the residual, or natural monotonicity; a step
    beyond one state scale must not more than double the residual in its own nor in the current iterate's scales"""
    if ot['r'] <= (1.0 - 0.5 * lam) * r and large_step_ok(ot, o, r, es, e, lam):
        return True
    return es <= (1.0 - 0.25 * lam) * e and (
        lam * e <= 1.0 or (ot['r'] <= 2.0 * r and residual_in_scales(ot['F'], o['sc'], ot.get('conserved'), ot.get('cons_x')) <= 2.0 * r))


# ---- globalisation measure -------------------------------------------------------------------------------------
# Every decision of the iteration (acceptance and damping of a Newton step, the step length of the pseudo-transient
# continuation, the Anderson weights, stagnation) is taken in one measure: the RMS of the unknowns in the circuit
# scale of their class (capacitor voltages and voltage-class generator states in V, inductor currents in A, charges
# in C, block states and registers in the signal scale: kind_scale_vector, the class maxima of the iterate's own
# period; pending-action times in the period).  The measure has no floor and no per-state running maximum: a change
# of the unit of a class leaves every decision unchanged, and so does any constant of shooting_scales, whose
# per-state scales (running maximum, floored) serve only the convergence test r <= tol, e <= tol.  A class whose
# scale is 0 (no state of it excited anywhere in the period) is judged in the largest |v_i| of its unknowns on the
# vector the step is judged on (measure_scales).

NEWTON_LAMBDA_MIN = 2.0 ** -7    # smallest damping factor of a Newton step (then the step has failed)
NEWTON_TRIALS = 8                # trial evaluations of one damped Newton step at most
LOCAL_CONTRACTION = 0.5          # local Newton (evolve_orbit): every full step contracts the correction at least so
ESCAPE_DISPLACEMENT = 1e-3       # leaving an unstable orbit: displacement along its unstable direction (measure)
EVOLVE_BLOCK = 25                # evolve_orbit: plain periods between two local Newton attempts


def measure_scales(ms, v):
    """the scales of the globalisation measure for a step judged on the vector v: the class scales ms of the iterate,
    where a class scale is 0 the largest |v_i| over those unknowns (0 when that is 0 too: the unknowns stay out)"""
    s = np.array(ms, float)
    z = ~(s > 0.0)
    if z.any() and len(v):
        s[z] = float(np.max(np.abs(np.asarray(v, float)[z])))
    return s


def wnorm(v, s):
    """the globalisation measure of v: RMS of v_i / s_i over the unknowns (those with s_i = 0 enter with 0)"""
    v = np.asarray(v, float)
    if not len(v):
        return 0.0
    pos = s > 0.0
    q = v[pos] / s[pos]
    return float(np.sqrt(np.dot(q, q) / len(v)))


def global_residual(oo, s):
    """the period residual of an evaluation in the globalisation measure: F without its components along the held
    quantities (held_projection in the scales s), RMS, or the largest distance of a held quantity if larger"""
    Fr, rg, _ = held_projection(oo['F'], s, oo.get('conserved'), oo.get('cons_x'))
    if not len(Fr):
        return 0.0
    return max(float(np.sqrt(np.dot(Fr, Fr) / len(Fr))), rg)


def newton_damping_start(pred, dxN, s):
    """first damping factor of a Newton step (Deuflhard's predictor of the affine covariant damping strategy):
    min(1, lam_prev ||dx_prev|| ||dxbar|| / (||dxbar - dx|| ||dx||)), dxbar the simplified correction at the
    current iterate (old Jacobian, from the acceptance test of the previous step), dx the new correction; 1 without
    a previous step"""
    if pred is None or len(pred[0]) != len(dxN):
        return 1.0
    dxp, dxbar, lamp = pred
    den = wnorm(dxbar - dxN, s) * wnorm(dxN, s)
    if not den > 0.0:
        return 1.0
    return min(1.0, lamp * wnorm(dxp, s) * wnorm(dxbar, s) / den)


def driven_newton_trial(jac, evaluate, correction, failed, X, o, dxN, s, lam0=1.0, local=False):
    """one Newton step with affine covariant damping (Deuflhard, restricted monotonicity test): with the simplified
    correction dxbar = -(J_k - I)^-1 F(x_k + lam dx) (the old Jacobian, the trial's residual) the step is accepted
    when theta = ||dxbar|| / ||dx|| <= 1 - lam / 4 in the globalisation measure (scales s); otherwise lam goes to
    min(lam / 2, 1 / h) with the curvature estimate h = 2 ||dxbar - (1 - lam) dx|| / (lam^2 ||dx||), at most
    NEWTON_TRIALS evaluations and down to NEWTON_LAMBDA_MIN.  The test compares corrections, not residuals: it is
    invariant under any scaling of the residual, and the measure of the corrections has no floor.
    local=True (evolve_orbit): the full step only, accepted when theta <= LOCAL_CONTRACTION.
    Returns (lam, accepted evaluation or None, dxbar at it or None)."""
    nN = wnorm(dxN, s)
    if not nN > 0.0:
        # a null correction (J - I singular with the residual outside its range: a direction of multiplier 1
        # along which the state drifts) cannot reduce the residual: a failed Newton step, not an accepted one
        return 1.0, None, None
    J = jac(o)
    lam = 1.0 if local else max(min(1.0, lam0), NEWTON_LAMBDA_MIN)
    for _ in range(1 if local else NEWTON_TRIALS):
        try:
            ot = evaluate(X + lam * dxN, o['key_next'], o['gv0'], o['pss'], o['sp0'])
            if len(ot['F']) != len(o['F']):
                raise PWLError('structure change')
        except PWLError as err_:
            failed(err_)
            lam *= 0.5
            if lam < NEWTON_LAMBDA_MIN:
                break
            continue
        dxs, _ = correction(o, J, ot['F'], ot)
        theta = wnorm(dxs, s) / nN
        if theta <= (LOCAL_CONTRACTION if local else 1.0 - 0.25 * lam):
            return lam, ot, dxs
        h = 2.0 * wnorm(dxs - (1.0 - lam) * dxN, s) / (lam * lam * nN)
        lam = min(0.5 * lam, 1.0 / h) if h > 0.0 else 0.5 * lam
        if lam < NEWTON_LAMBDA_MIN:
            break
    return lam, None, None


def driven_picard_trial(cnt, X, o, pic, pic_best, evaluate, failed, s):
    """Anderson-accelerated period iteration (weights in the globalisation measure, scales s of the current
    iterate); returns (history, accepted evaluation or None)"""
    cnt['picard'] += 1
    sc = np.where(s > 0.0, s, 1.0)
    if pic and len(pic[-1][0]) != len(X):
        pic = []                         # structure changed: restart history
    pic.append((X.copy(), o['F'].copy()))
    pic = pic[-6:]
    cands = []
    if len(pic) >= 2:
        # Anderson: minimize || sum a_j F_j || (measure), sum a_j = 1
        Fm = np.array([p_[1] / sc for p_ in pic]).T
        dF = Fm[:, 1:] - Fm[:, :-1]
        try:
            gm = np.linalg.lstsq(dF, Fm[:, -1], rcond=None)[0]
            Xs_ = np.array([p_[0] + p_[1] for p_ in pic]).T
            dX = Xs_[:, 1:] - Xs_[:, :-1]
            cands.append(Xs_[:, -1] - dX @ gm)
        except np.linalg.LinAlgError:
            pass
    cands.append(None)                   # plain period-to-period step
    acc = None
    for ic, xc in enumerate(cands):
        try:
            if xc is None:
                ot = evaluate(o['X_end'], o['key_next'], o['gv_next'],
                              tuple((gi, v) for (_, gi, v, _) in o['pend_end']),
                              o['sp_next'])
            else:
                ot = evaluate(xc, o['key_next'], o['gv0'], o['pss'], o['sp0'])
        except PWLError as err_:
            failed(err_)
            continue
        # the plain period step is a physical transient step and is always
        # taken; the Anderson candidate only if it does not blow up
        if global_residual(ot, s) < 2.0 * pic_best or ic == len(cands) - 1:
            acc = ot
            break
    return pic, acc


def driven_ptc_trial(cnt, shoot, jac, evaluate, failed, X, o, delta, ptc_best, ptc_stall, mode, g_retry, g, s):
    """one step of the pseudo-transient continuation (I/delta - (J - I)) dx = F; delta follows the ratio of the
    period residuals in the globalisation measure (scales s of the current iterate, residual g there)"""
    cnt['ptc'] += 1
    J = jac(o)
    dx, _ = shoot.correction(J, o['F'], o['key_start'], delta=delta, sc=o['sc'], conserved=o.get('conserved'))
    to_picard = False
    try:
        ot = evaluate(X + dx, o['key_next'], o['gv0'], o['pss'], o['sp0'])
        if len(ot['F']) != len(o['F']):
            raise PWLError('structure change')
    except PWLError as err_:
        failed(err_)
        ot = None
    gt = global_residual(ot, s) if ot is not None else INF
    if ot is None or (gt > 2.0 * g and delta > 1e-3):
        delta *= 0.25
        to_picard = delta < 1e-3
    else:
        # switched evolution relaxation with a minimum growth of 2x per accepted
        # non-increasing step (slowly decaying residuals along slow modes would
        # otherwise keep delta ~ 1, i.e. period iteration)
        q = g / max(gt, 1e-300)
        delta = delta * (min(max(q, 2.0), 10.0) if q >= 1.0 else max(q, 0.5))
        delta = min(max(delta, 1e-2), 1e15)
        X, o = ot['X_start'], ot
        if gt < 0.9 * ptc_best:
            ptc_best = gt
            ptc_stall = 0
        else:
            ptc_stall += 1
        if delta > 1e8 or gt <= g_retry:
            mode = 'newton'
        to_picard = ptc_stall >= 20
    return X, o, delta, ptc_best, ptc_stall, mode, to_picard


def origin_start(half_wave, s, kk, gg):
    """the configuration and the gates a run from the shooting origin s is given: those before the changes there; without a
    configuration (the first run of a solve) the gates after them, from which the run resolves it"""
    return dict(key0=kk, gv0=gg if kk is not None else gates_after(half_wave.edges_at(s), gg), left=kk is not None)


def driven_period_residual(n, org, shoot, Tm, advance, resid, half_wave, XX, kk, gg, pss, jac_, sp, border_log=None):
    xx = XX[:n]
    s0 = org['s']
    p0 = [(s0 + XX[n + k_], gi, v) for k_, (gi, v) in enumerate(pss)]
    oo = shoot.propagate(xx, s0, s0 + Tm, jac=jac_, pending0=p0, suppress0=sp, border_log=border_log,
                         **origin_start(half_wave, s0, kk, gg))
    kn, gn, pe, psn, spn = advance(oo)
    Fx = resid(oo, XX)
    Xs = np.concatenate([oo['x_start'], XX[n:]])
    if psn == tuple(pss) and spn == oo['suppress_start'] and np.array_equal(gn, gg):
        Ft = np.array([p_[0] for p_ in pe], float) - XX[n:]
    else:
        Ft = None
    Xe = np.concatenate([oo['x_start'] + Fx, [p_[0] for p_ in pe]])
    return oo, Xs, Fx, Ft, Xe, kn, gn, pe, psn, spn


def driven_difference_jacobian(tracked, run_map, n, oo):
    """finite-difference Jacobian of the map from residual differences (precise for slow
        modes: the columns are built from the exact increments)"""
    XX = oo['X_start']
    N_ = len(XX)
    J = np.eye(N_)
    tracked.maximum = oo['xm'].copy()
    for j in range(N_):
        dxj = 1e-7 * oo['sc'][j]
        Xp = XX.copy()
        Xp[j] += dxj
        op, Xs, Fx, Ft, Xe, kn, gn, pe, psn, spn = run_map(Xp, oo['key0'], oo['gv0'],
                                                          oo['pss'], False, oo['sp0'])
        if Ft is None:
            Ft = np.zeros(N_ - n)
        Fp = np.concatenate([Fx + (op['x_start'] - Xp[:n]), Ft])
        J[:, j] += (Fp - oo['F']) / dxj
    return J


def driven_map_jacobian(use_exact, n, sym, St, fd_jac, cnt, oo):
    if oo['J'] is None:
        npd = len(oo['pss'])
        # simultaneous transitions whose orders disagree (jac_nonsmooth: the map has a kink where their
        # times coincide) keep the exact sensitivity of the realized order -- the product of the single saltations
        # along it, the map's derivative on the side the trajectory is on (at a tie an element of its generalized
        # Jacobian: semismooth Newton); a difference quotient straddles the kink and is neither.  Differences only
        # where no exact sensitivity exists (jac_bad: inadmissible order, tangent guard, unknown action time).
        good = use_exact and not oo['jac_bad'] and all(p_[3] is not None for p_ in oo['pend_end'])
        if good:
            Jx = oo['Jz'][:n]
            if sym is not None:
                Jx = St @ Jx
            rows = [Jx]
            if npd:
                rows.append(np.array([p_[3] for p_ in oo['pend_end']]).reshape(npd, n + npd))
            oo['J'] = np.vstack(rows)
        else:
            oo['J'] = fd_jac(oo)
            cnt['fd'] += 1
    return oo['J']


def recover_broken_symmetry(info, tol, symmetry, org, half_wave, x_org, o, max_iter, n_init, nsamp,
        record, verbose, jacobian, max_transient, dxf):
    """None: the symmetric solution is accepted (UserWarning when it is only an
        approximation); otherwise SymmetryError, or with symmetry='fallback' the full-period
        solution from the corrected state"""
    es, rs_ = info['symmetry_error'], info['symmetry_residual']
    if es <= max(1e3 * tol, 1e-6):
        if es > max(1e2 * tol, 1e-7):
            warnings.warn('steady state with half-period symmetry: the symmetric solution '
                          'is %.2e of the state scales from the periodic orbit (full-period '
                          'residual %.2e): the declared map holds only approximately at '
                          'this operating point' % (es, rs_))
        return None
    msg = ('the declared half-period symmetry does not hold at this operating point: the '
           'symmetric solution is %.2e of the state scales from the periodic orbit (full-'
           'period residual %.2e), e.g. a source or element changed after set_symmetry() '
           'or an asymmetric parasitic' % (es, rs_))
    if not (isinstance(symmetry, str) and symmetry == 'fallback'):
        raise SymmetryError(msg + "; solve without symmetry or with symmetry='fallback'")
    warnings.warn('steady state: %s -- solved over the full period' % msg)
    org_ = 'auto' if org['s'] == 0.0 else (('auto', org['s']) if org['auto'] else org['s'])
    out = half_wave.retry(
        x0=x_org + dxf, key0=o['key_next'], tol=tol, max_iter=max_iter, n_init=n_init,
        nsamp=nsamp, record=record, verbose=verbose, jacobian=jacobian,
        max_transient=max_transient, gv0=o['gv0'], left=True, symmetry=False, origin=org_,
        orbit=info['orbit_search']['orbit'])
    inf_ = out.info if record else out[2]
    inf_['symmetry_fallback'] = dict(symmetry_error=es, symmetry_residual=rs_,
                                     iterations=info['iterations'], cpu_s=info['cpu_s'])
    return out


def propagate_to_section(shoot, n, t_max, si, nper, section, XX, kk, gg, ps_, jac_, sp):
    p0 = [(XX[n + k_], gi, v) for k_, (gi, v) in enumerate(ps_)]
    oo = shoot.propagate(XX[:n], 0.0, t_max, kk, jac=jac_, gv0=gg, section=si, pending0=p0,
                   suppress0=sp, nsec=nper)
    if oo['section_hit'] is None:
        raise PWLError('section trigger %r did not fire within t_max = %g s'
                       % (section, t_max))
    ts = oo['t']
    gn = oo['gv'].copy()            # the section's own action is applied by the run at the section
    pe =[(tp - ts, gi, v, dt) for (tp, gi, v, dt) in oo['pending']]
    psn = tuple((gi, v) for (_, gi, v, _) in pe)
    Xe = np.concatenate([oo['x'], [p_[0] for p_ in pe]])
    return oo, Xe, oo['key'], gn, psn, pe, oo['suppress']


def evaluate_section_return(tracked, n, run_sec, cnt, discrete, nper, shoot, XX, kk, gg, ps_, sp):
    seq, descs = [], []
    for _s in range(40):
        tracked.maximum = np.abs(XX[:n]).copy()
        oo, Xe, kn, gn, psn, pe, spn = run_sec(XX, kk, gg, ps_, True, sp)
        sp = oo['suppress_start']
        oo['key0'] = kk
        if psn == tuple(ps_) and np.array_equal(gn, gg) and spn == sp:
            break
        cnt['struct'] += 1
        seq.append((tuple(ps_), np.asarray(gg, np.int8).tobytes(), tuple(sorted(sp))))
        descs.append(discrete.describe(gg, ps_, sp))
        XX, kk, gg, ps_, sp = Xe, kn, gn, psn, spn
    else:
        seq.append((tuple(ps_), np.asarray(gg, np.int8).tobytes(), tuple(sorted(sp))))
        descs.append(discrete.describe(gg, ps_, sp))
        err_ = discrete.error('at the section', seq, descs, 40)
        if err_.cycle is not None and err_.cycle >= 2:
            # the section structure repeats every p firings: the period-p
            # orbit of the section map (structure settled at every p-th firing)
            err_.subharmonic = err_.cycle * nper
            err_.args = (err_.args[0] + '; its period-%d orbit: steady_state_autonomous(section, '
                         'nper=%d)' % (err_.subharmonic, err_.subharmonic),)
        raise err_
    tracked.track(oo['x'])
    oo['X_start'] = np.concatenate([oo['x_start'], XX[n:]])
    oo['X_end'] = Xe
    oo['F'] = register_residual(Xe - oo['X_start'], oo, len(oo['x']))
    oo['pss'], oo['gv0'], oo['pe'], oo['sp0'] = tuple(ps_), gg, pe, sp
    oo['sc'] = np.concatenate([shoot.scales(), np.full(len(ps_), max(oo['t'], 1e-300))])
    oo['r'] = float(np.max(np.abs(oo['F']) / oo['sc'])) if len(oo['F']) else 0.0
    good = not oo['jac_bad'] and all(p_[3] is not None for p_ in pe)      # see driven_map_jacobian
    if good:
        rows = [oo['Jz'][:n]]
        if pe:
            rows.append(np.array([p_[3] for p_ in pe]).reshape(len(pe), len(XX)))
        oo['J'] = np.vstack(rows)
    else:
        oo['J'] = None
    return oo


def diagnose_section_subharmonic(policy, n, run_sec, tol, nper, o_list):
    """period-p pattern (p = 2..8 section maps) of the physical
            transient of a failed solve, as in steady_state: plain section-to-section maps from each
            state of o_list in turn (after the last transient block, the best and the last iterate):
            48 maps, up to 192 while a pattern is emerging (p-map residual < 1/100 of the 1-map
            residual); a pattern = the same discrete structure every p maps, p-map residual
            <= max(1e3 tol, 1e-4) and < 1/100 of the 1-map residual.  Returns (p in section
            firings, p-map residual, maps run) or None"""
    if not policy.diagnose_subharmonics:
        return None
    for oo in o_list:
        if oo is None:
            continue
        XX, kk, gg, ps_, sp_ = oo['X_end'], oo['key'], oo['gv0'].copy(), oo['pss'], oo['sp0']
        sc_ = oo['sc'][:n]
        seq = []

        def dist(pp):
            same = all(seq[-1 - i][1:] == seq[-1 - i - pp][1:] for i in range(pp))
            d_ = max(float(np.max(np.abs(seq[-1 - i][0] - seq[-1 - i - pp][0]) / sc_))
                     for i in range(pp)) if n else 0.0
            return d_ if same else INF
        def found():
            d1 = dist(1)
            emerging = None
            for pp in range(2, 9):
                if 2 * pp > len(seq):
                    break
                dp = dist(pp)
                if d1 > 100.0 * max(dp, tol):
                    if dp <= max(1e3 * tol, 1e-4):
                        return (pp * nper, dp, len(seq)), None
                    emerging = emerging or pp
            return None, emerging
        hit = None
        try:
            # 48 maps; up to 192 while a period-p pattern is emerging (p-map residual < 1/100 of
            # the 1-map residual) but not yet below the threshold (slow modes of the transient)
            for _j in range(192):
                oo_, XX, kk, gg, ps_, pe_, sp_ = run_sec(XX, kk, gg, ps_, False, sp_)
                seq.append((XX[:n].copy(), ps_, np.asarray(gg, np.int8).tobytes(),
                            tuple(sorted(sp_))))
                if _j == 23 and min(dist(pp) for pp in range(2, 9)) > 1e-2:
                    break                     # no period-p pattern emerging
                if _j >= 47 and (_j + 1) % 16 == 0:
                    hit, emerging = found()
                    if hit is not None or emerging is None:
                        break
        except PWLError:
            continue
        if len(seq) < 4:
            continue
        emerging = None
        if hit is None:
            hit, emerging = found()
        if hit is not None:
            return hit
        if emerging is not None:
            return None                   # emerging but not confirmed: the other starts would repeat it
    return None


def section_convergence_error(o_phys, o_best, o, subharmonic, eng, nper, hist, what):
    """ConvergenceError of the autonomous solver, with the attributes of every ConvergenceError and the
    period-k diagnosis"""
    cands = []
    for oo in (o_phys, o_best, o):
        if oo is not None and all(oo is not c_ for c_ in cands):
            cands.append(oo)
    sub = subharmonic(cands)
    # the message ends with the residual history (callers parse it after 'converged '); the
    # diagnosis goes before it, the last engine error into the attribute
    extra = []
    if eng['n']:
        extra.append('%d trial runs raised engine errors (attribute last_engine_error)' % eng['n'])
    if sub:
        extra.append('the transient approaches a period-%d pattern of the section map (%d-map '
                     'residual %.1e after %d maps): no period-%d orbit attracts here, its period-%d '
                     'orbit: steady_state_autonomous(section, nper=%d)'
                     % (sub[0], sub[0], sub[1], sub[2], nper, sub[0], sub[0]))
    if extra:
        msg_ = 'autonomous steady state (%s; %s) not converged %s' % (
            what, '; '.join(extra).replace('converged', 'conv.'), hist)
    else:
        msg_ = 'autonomous steady state not converged %s' % hist
    err_ = ConvergenceError(msg_)
    err_.engine_errors = eng['n']
    err_.last_engine_error = eng['last']
    err_.subharmonic = sub[0] if sub else None
    return err_


def section_difference_jacobian(run_sec, oo):
    XX = oo['X_start']
    N_ = len(XX)
    J = np.zeros((N_, N_))
    for j in range(N_):
        dxj = 1e-7 * oo['sc'][j]
        Xp = XX.copy()
        Xp[j] += dxj
        op, Xe, kn, gn, psn, pe, spn = run_sec(Xp, oo['key0'], oo['gv0'], oo['pss'],
                                               False, oo['sp0'])
        if psn != oo['pss']:
            raise PWLError('structure change in the finite-difference Jacobian')
        J[:, j] = (Xe - oo['X_end']) / dxj
    return J


def section_newton_trial(dx, X, o, ev, corr, failed, J, r, e):
    acc = None
    lam = 1.0
    if dx is not None:
        best = None
        for ls in range(12):
            try:
                ot = ev(X + lam * dx, o['key'], o['gv0'], o['pss'], o['sp0'])
                if len(ot['F']) != len(o['F']):
                    raise PWLError('structure change')
            except PWLError as err_:
                failed(err_)
                lam *= 0.5
                continue
            # sufficient decrease of the residual, or natural monotonicity (affine
            # invariant: after a correction of slow modes the residual of the fast
            # ones may grow for a while although the distance to the orbit has
            # decreased); steps up to 100 % of the state scales are trusted, larger
            # ones must not more than double the residual (line_search_accepts); the
            # fallback 'best' trial only among steps that pass the large-step rule
            _, es = corr(o, J, ot['F'], ot)
            if large_step_ok(ot, o, r, es, e, lam) and (best is None or ot['r'] < best[0]['r']):
                best = (ot, lam)
            if line_search_accepts(ot, o, r, es, e, lam):
                acc = ot
                break
            lam *= 0.5
        if acc is None and best is not None and best[0]['r'] < r:
            acc, lam = best           # any decrease (strongly damped step)
    return acc, lam


def section_transient_recovery(blk, tr_left, o, run_sec, ev, cnt):
    nb = min(blk, tr_left)
    XX, kk, gg, ps_, sp_ = o['X_end'], o['key'], o['gv0'], o['pss'], o['sp0']
    gg = gg.copy()
    for j in range(nb):
        oo_, XX, kk, gg, ps_, pe_, sp_ = run_sec(XX, kk, gg, ps_, False, sp_)
        cnt['picard'] += 1
    tr_left -= nb
    blk *= 2
    o = ev(XX, kk, gg, ps_, sp_)
    o_phys = o
    X = o['X_start']
    return blk, tr_left, o, o_phys, X


def pattern_signature(oo, pss, gg, sp):
    """the switching pattern of one map: its configurations in the order visited, with the discrete state it starts
    from (pending actions, gates, suppressed triggers)"""
    return (oo['pattern'], tuple(pss), np.asarray(gg, np.int8).tobytes(), tuple(sorted(sp)))


class SettledPattern:
    """Newton from a settled switching pattern (both reference tools do this: PLECS simulates until the
    switch positions repeat, 'circular topology', and goes back to it when they change during the iteration;
    SIMPLIS runs cycles before POP).  A pattern is settled when two consecutive maps visit the same configurations
    in the same order from the same discrete state (pattern_signature).  steady_start 'direct': nothing of this.

    settle: plain maps until the pattern repeats, at most n_settle (then the iteration goes on from where it is,
    unsettled: e.g. burst operation has no repeating pattern within the period).  configs: the configurations of the
    settled pattern (None while not settled) -- the visited set of the solution, so the quantities conserved along it
    (an ideal switch / diode open over the whole period) can be held (conserved.held_quantities, orbit=)."""

    def __init__(self, policy, cnt, run_map):
        self.mode = policy.steady_start
        self.n_settle = int(policy.n_settle)
        self.cnt = cnt
        self.run_map = run_map
        self.sig = None              # signature of the settled pattern
        self.configs = None          # its configurations (frozenset) while settled
        self.gave_up = False         # a settling phase ended without a repeat: no pattern control for this solve
        self.rehold = lambda oo: None    # recomputes an evaluation's held quantities (set by the solver)

    @property
    def on(self):
        return self.mode == 'settled'

    def mark(self, sig):
        self.sig = sig
        self.configs = frozenset(sig[0])

    def unmark(self):
        self.sig = None
        self.configs = None

    def settle(self, XX, kk, gg, pss, sp, prev=None, at_least=0, budget=None):
        """plain maps until two consecutive ones have the same signature (prev: that of the map that ended in XX);
        at least at_least maps; returns the discrete state reached and the number of maps run"""
        limit = max(self.n_settle, at_least) if budget is None else min(max(self.n_settle, at_least), budget)
        k = 0
        while k < limit:
            oo, Xs, Fx, Ft, Xe, kn, gn, pe, psn, spn = self.run_map(XX, kk, gg, pss, False, sp)
            self.cnt['settle'] += 1
            k += 1
            sig = pattern_signature(oo, pss, gg, oo['suppress_start'])
            XX, kk, gg, pss, sp = Xe, kn, gn, psn, spn
            if prev is not None and sig == prev and k >= at_least:
                self.mark(sig)
                break
            prev = sig
        return (XX, kk, gg, pss, sp), k


def seed_driven_orbit(discrete, org, net, shoot, plain, rephase, n_init, start, settled=None):
    x0, key0, gv, pending0, suppress0 = start
    pend = discrete.pending(pending0)
    pss = tuple((g_, v_) for (_, g_, v_) in pend)
    sp = discrete.suppressed(suppress0)
    if x0 is None:
        X = np.concatenate([net.x0_default.copy(), [p_[0] for p_ in pend]])
        key = key0
        if settled is not None and settled.on:
            # the n_init initial periods continue until the switching pattern repeats (n_settle at most)
            (X, key, gv, pss, sp), _ = settled.settle(X, key, gv, pss, sp, at_least=n_init)
            settled.gave_up = settled.sig is None
        else:
            for i in range(n_init):
                X, key, gv, pss, sp = plain(X, key, gv, pss, sp)
    else:
        X = np.concatenate([shoot.state(x0), [p_[0] for p_ in pend]])
        key = key0
    if pss and org['auto']:
        rp = rephase(X, key, gv, pss, sp)
        if rp is not None:
            X, key, gv, pss, sp = rp
    return X, key, gv, pss, sp, pend


def raise_driven_failure(o, n, subharmonic, o_best, cnt, it, stag, max_iter, tr_fail, hist, modes, eng,
        net, drift=0.0):
    sc = o['sc']
    worst = np.argsort(-np.abs(o['F'][:n]) / sc[:n])[:4]
    sub = subharmonic(o_best) or (subharmonic(o) if o is not o_best else None) or \
        subharmonic(None)
    err_ = ConvergenceError(
        'steady state not converged after %d iterations and %d transient periods '
        '(%s), residual history %s; largest scaled residuals: %s; modes %s -- '
        'far from the orbit with very slow modes (e.g. a voltage multiplier at '
        'very light load from rest): start from a nearby solution, e.g. '
        'continuation(sim, <load element>, <value>) / '
        'sim.steady_state_continuation(...), or '
        'steady_state(x0=res.x0, key0=res.key_start)%s%s%s'
        % (it, cnt['transient'],
           'stagnation' if stag else ('iteration limit' if it >= max_iter
                                      else ('engine error in the transient '
                                            'fallback' if tr_fail else
                                            'transient budget')),
           ['%.2e' % v for v in hist[-15:]],
           ', '.join('%s %.2e' % (net.x_names[i], abs(o['F'][i]) / sc[i])
                     for i in worst), ' '.join(modes[-15:]),
           ('; %d trial runs raised engine errors, last: %s' % (eng['n'], eng['last'])
            if eng['n'] else ''),
           ('; the transient approaches a period-%d pattern (%d-period residual '
            '%.1e after %d periods): no period-1 orbit attracts here -- its period-%d '
            'orbit: steady_state(nper=%d)' % (sub[0], sub[0], sub[1], sub[2], sub[0],
                                               sub[0]) if sub else ''),
           ('; the period map has a direction of multiplier 1 (J - I singular to rounding) along which the state '
            'drifts by %.2e of its scale per period: no periodic orbit within this switching pattern' % drift
            if drift else '')))
    err_.engine_errors = eng['n']
    err_.last_engine_error = eng['last']
    err_.subharmonic = sub[0] if sub else None
    raise err_


def iterate_driven_orbit(tracked, shoot, outcomes, cnt, eng, net, n, evaluate, jac, correction,
        failed, plain, subharmonic, seed, limits, settled=None):
    X, key, gv, pss, sp = seed
    tol, max_iter, max_transient, verbose = limits
    tracked.tracking = True
    hist, ehist, modes = [], [], []
    prev_sig = settled.sig if settled is not None else None     # settled by the seed periods
    tr_left = max_transient
    try:
        o = evaluate(X, key, gv, pss, sp)
        X = o['X_start']
        mode = 'newton'
        g_retry = INF
        pic = []
        pic_best = INF
        pic_stall = 0
        ptc_best = INF
        ptc_stall = 0
        delta = 1.0
        weak = 0
        refine = 0
        it = 0
        best_g = best_e = INF       # in the globalisation measure
        o_best = o
        best_it = 0
        eN = None
        polish = True
        fallback = 'ptc'
        tr_fail = False
        drift_last = 0.0            # the neutral drift of the last iterate with a Newton correction
        pred = None                 # (dx, dxbar, lam) of the last accepted Newton step (newton_damping_start)
        while True:
            if settled is not None and settled.on and not settled.gave_up and mode != 'transient':
                # the pattern of the accepted iterate against that of the one before: the same -> settled
                # (its configurations are the visited set: quantities conserved along it are held); changed -> plain
                # maps from this iterate until the pattern repeats, then Newton again (PLECS: back to the
                # 'circular topology' step).  The first iterate of a warm start is taken as settled until a step
                # shows otherwise (its quantities are then held at the start's values).  A settling phase that does
                # not end in a repeat within n_settle maps (burst operation, a period-k pattern) ends the pattern
                # control for this solve: Newton goes on as with steady_start 'direct'.
                sig = pattern_signature(o, o['pss'], o['gv0'], o['sp0'])
                if prev_sig is not None and sig != prev_sig:
                    settled.unmark()
                    cnt['resettle'] += 1
                    if tr_left > 0:
                        try:
                            (XX, kk, gg, ps_, sp_), k = settled.settle(
                                o['X_end'], o['key_next'], o['gv_next'],
                                tuple((gi, v) for (_, gi, v, _) in o['pend_end']), o['sp_next'], prev=sig,
                                budget=tr_left)
                            tr_left -= k
                            if settled.sig is None:
                                settled.gave_up = True
                            o = evaluate(XX, kk, gg, ps_, sp_)
                            X = o['X_start']
                            sig = pattern_signature(o, o['pss'], o['gv0'], o['sp0'])
                            if settled.sig is not None and sig != settled.sig:
                                settled.unmark()
                        except PWLError as err_:
                            failed(err_)
                            settled.unmark()
                            settled.gave_up = True
                    else:
                        settled.gave_up = True
                elif settled.sig is None:
                    settled.mark(sig)
                settled.rehold(o)
                prev_sig = sig
            r = o['r']
            if len(X) and (mode == 'newton' or r <= tol):
                dxN, eN = correction(o, jac(o), o['F'])
            else:
                dxN, eN = None, None
            # a residual along a direction of multiplier 1 (newton_correction) beyond rounding: no orbit within the
            # current pattern, whatever r says against the state's own scale
            drifting = dxN is not None and o.get('drift', 0.0) > 0.0
            if dxN is not None:
                drift_last = o.get('drift', 0.0)
            hist.append(r)
            ehist.append(eN if eN is not None else float('nan'))
            modes.append(mode)
            # the iterate in the globalisation measure: residual g, correction eW
            s_g = measure_scales(o['ms'], o['F'])
            g = global_residual(o, s_g)
            s_k = measure_scales(o['ms'], dxN) if dxN is not None else None
            eW = wnorm(dxN, s_k) if dxN is not None else None
            if g < 0.5 * best_g or (eW is not None and eW < 0.5 * best_e):
                best_it = it
            if g < best_g:
                o_best = o
            best_g = min(best_g, g)
            if eW is not None:
                best_e = min(best_e, eW)
            if verbose:
                print('  %-6s %3d  residual %.3e  error %s  events %d  configs %d%s'
                      % (mode, it, r, '%.3e' % eN if eN is not None else '    -    ',
                         o['n_ev'], outcomes.configuration_count(),
                         '  delta %.3g' % delta if mode == 'ptc' else ''))
            if r <= tol and (eN is None or eN <= tol) and not drifting:
                if eN is not None and refine < 8 and polish:
                    polish = False
                    X, o, eN = polish_step(X, o, dxN, eN, s_k, tol, evaluate, jac, correction, failed, settled,
                                           hist, ehist, modes)
                break
            if r <= tol and refine >= 6 and not drifting and o['motion_residual'] <= tol:
                break                     # correction not reducible further (estimate kept)
            # stagnation: no halving of r or e in 60 iterations; the physical transient of the fallback (plain
            # periods, which follow a constant drift per period to the orbit it ends in) is bounded by its budget
            # max_transient instead
            stag = it - best_it > 60 and fallback != 'transient'
            if (stag or (drifting and mode != 'transient')) and fallback != 'transient' and max_transient > 0:
                # last resort: physical transient (plain periods, no Jacobian) with a Newton
                # retry after every block; reaches every stable orbit, also out of basins
                # in which some rectifier / multiplier diodes stay reverse biased and only
                # slow discharge (load, leakage) brings the pattern back.  A drift along a neutral
                # direction goes there at once: Newton has no step along it and a pseudo-transient
                # step would extrapolate it
                fallback = 'transient'
                mode = 'transient'
                best_it = it
                stag = False
            if drifting and fallback == 'transient' and mode != 'transient' and tr_left > 0:
                mode = 'transient'
            if it >= max_iter or stag or (mode == 'transient' and tr_left <= 0):
                raise_driven_failure(o, n, subharmonic, o_best, cnt, it, stag, max_iter, tr_fail, hist, modes,
                    eng, net, drift_last)
            it += 1
            if mode == 'transient':
                blk = min(25, tr_left)
                XX, kk, gg, ps_, sp_ = o['X_end'], o['key_next'], o['gv_next'], \
                    tuple((gi, v) for (_, gi, v, _) in o['pend_end']), o['sp_next']
                try:
                    for j in range(blk):
                        XX, kk, gg, ps_, sp_ = plain(XX, kk, gg, ps_, sp_)
                        cnt['transient'] += 1
                    tr_left -= blk
                    o = evaluate(XX, kk, gg, ps_, sp_)
                except PWLError as err_:
                    failed(err_)
                    tr_left = 0
                    tr_fail = True
                    continue
                X = o['X_start']
                mode = 'newton'
                prev_sig = None                   # the pattern is compared from this iterate on
                continue
            if mode == 'newton':
                lam0 = newton_damping_start(pred, dxN, s_k) if dxN is not None else 1.0
                lam, acc, dxbar = driven_newton_trial(jac, evaluate, correction, failed, X, o, dxN, s_k, lam0)
                if acc is not None:
                    cnt['newton'] += 1
                    pred = (dxN, dxbar, lam)
                    weak = weak + 1 if lam < 0.25 else 0
                    if r <= tol:
                        refine += 1
                    X, o = acc['X_start'], acc
                    if weak < 3:
                        continue
                pred = None
                if r <= tol and acc is None and not drifting and o['motion_residual'] <= tol:
                    break                 # residual converged; correction not reducible
                # Newton failed (or three strongly damped steps in a row): pseudo-transient
                # continuation (implicit time stepping of the slow modes, step delta periods),
                # or more physical transient once the transient fallback is active
                cnt['newton_fail'] += 1
                weak = 0
                s_g = measure_scales(o['ms'], o['F'])
                g = global_residual(o, s_g)
                g_retry = 0.1 * g
                mode = fallback
                delta = 1.0
                ptc_best = g
                ptc_stall = 0
                continue
            pred = None
            if mode == 'picard':
                pic, acc = driven_picard_trial(cnt, X, o, pic, pic_best, evaluate, failed, s_g)
                if acc is None:
                    mode = 'ptc'
                    delta = 1.0
                    ptc_best = g
                    ptc_stall = 0
                    continue
                X, o = acc['X_start'], acc
                ga = global_residual(o, s_g)
                if ga < 0.9 * pic_best:
                    pic_best = ga
                    pic_stall = 0
                else:
                    pic_stall += 1
                if ga <= g_retry or o['r'] <= tol:
                    mode = 'newton'
                elif pic_stall >= 15:
                    mode = 'ptc'
                    delta = 1.0
                    ptc_best = ga
                    ptc_stall = 0
                continue
            # ---- pseudo-transient continuation step
            X, o, delta, ptc_best, ptc_stall, mode, to_picard = driven_ptc_trial(cnt, shoot, jac, evaluate,
                failed, X, o, delta, ptc_best, ptc_stall, mode, g_retry, g, s_g)
            if to_picard:
                # implicit stepping does not make progress (Jacobian unreliable across the
                # event-pattern changes): Anderson-accelerated period iteration
                gp = global_residual(o, s_g)
                mode = 'picard'
                pic_best = gp
                pic_stall = 0
                g_retry = min(g_retry, 0.1 * gp)
    finally:
        tracked.tracking = False
    return X, o, eN, hist, ehist, modes


def polish_step(X, o, dxN, eN, s, tol, evaluate, jac, correction, failed, settled, hist, ehist, modes):
    """one more full Newton step from a converged iterate (quadratic convergence: cheap digits; charge balance of
    slow capacitors) when the correction is above 1e-3 tol; taken when the new iterate still passes the convergence
    test and its correction is not larger in the globalisation measure (scales s of the step).  On a settled
    pattern the quantities held along it are conserved only on its configurations: a polish step whose switching
    pattern differs from that of the iterate it polishes is not taken (the iterate's own pattern, not the one marked
    where the settling or a local attempt started: near an orbit on a border of the map the converged iterates can
    sit on a neighbouring pattern, and comparing with the start's would refuse every polish there).
    Returns (X, o, eN)."""
    if not eN > 1e-3 * tol:
        return X, o, eN
    kept = o.get('border_log')          # a rejected trial leaves the iterate its border log
    try:
        ot = evaluate(X + dxN, o['key_next'], o['gv0'], o['pss'], o['sp0'])
        dxt, et = correction(ot, jac(ot), ot['F'])
        same = (settled is None or settled.configs is None or
                pattern_signature(ot, ot['pss'], ot['gv0'], ot['sp0']) == pattern_signature(o, o['pss'], o['gv0'],
                                                                                            o['sp0']))
        if (len(ot['F']) == len(o['F']) and ot['r'] <= tol and et <= tol and not ot.get('drift', 0.0) > 0.0
                and wnorm(dxt, s) <= wnorm(dxN, s) and same):
            hist.append(ot['r'])
            ehist.append(et)
            modes.append('polish')
            return ot['X_start'], ot, et
        ot.pop('border_log', None)
    except PWLError as err_:
        failed(err_)
    if kept is not None:
        o['border_log'] = kept
    return X, o, eN


def local_newton(o, tol, max_iter, evaluate, jac, correction, failed, cnt, hist, ehist, modes, settled=None):
    """Newton from the evaluated iterate o with full steps only, each of which must contract the correction,
    theta = ||dxbar|| / ||dx|| <= LOCAL_CONTRACTION in the globalisation measure (the start lies in the region
    where Newton converges to the orbit next to it); the convergence test and polish of the main iteration.
    Returns (X, o, eN) at convergence, None when a step does not contract, raises an engine error, leaves the
    discrete structure, or the residual drifts along a neutral direction."""
    cnt['local'] += 1
    X = o['X_start']
    for _ in range(max(1, max_iter)):
        dxN, eN = correction(o, jac(o), o['F'])
        r = o['r']
        hist.append(r)
        ehist.append(eN)
        modes.append('local')
        if o.get('drift', 0.0) > 0.0:
            return None
        s = measure_scales(o['ms'], dxN)
        if r <= tol and eN <= tol:
            return polish_step(X, o, dxN, eN, s, tol, evaluate, jac, correction, failed, settled, hist, ehist,
                               modes)
        _, acc, _ = driven_newton_trial(jac, evaluate, correction, failed, X, o, dxN, s, local=True)
        if acc is None:
            # the residual meets tol and the full step no longer contracts: the correction is at the resolution of
            # the map (event times, rounding), the iterate is the orbit to that resolution (the main iteration's
            # acceptance after its refinement steps)
            return (X, o, eN) if r <= tol and o['motion_residual'] <= tol else None
        cnt['local_steps'] += 1
        X, o = acc['X_start'], acc
    return None


def escape_start(J, X, X_seed, ms, held=None):
    """(start state, side) for leaving an unstable orbit X with monodromy J: X + side ESCAPE_DISPLACEMENT d with d
    the unstable direction (eigenvector of the multiplier of largest modulus, in the measure coordinates u = x / s,
    s the class scales (1 where a class has none); with held quantities C on the invariant subspace C v = 0 as in
    floquet_report; of a complex pair the real part after the phase that makes its largest component real and
    positive) normalised to 1 in the globalisation measure; side +1 / -1 towards the start state X_seed of the solve
    (+1 when orthogonal).  The branch of the unstable manifold the time evolution follows does not depend on the
    displacement once it is in the linear neighbourhood of the orbit."""
    X = np.asarray(X, float)
    N_ = len(X)
    s = np.array(ms, float)
    s[~(s > 0.0)] = 1.0
    Jm = np.asarray(J, float) * (s[None, :] / s[:, None])
    Q = None
    if held is not None and held.shape[0]:
        p = held.shape[0]
        Cs = np.zeros((p, N_))
        Cs[:, :held.shape[1]] = held * s[None, :held.shape[1]]
        Q = np.linalg.svd(Cs)[2][p:].T
        Jm = Q.T @ Jm @ Q
    mu, V = np.linalg.eig(Jm)
    k = int(np.argmax(np.abs(mu)))
    u = V[:, k] if Q is None else Q @ V[:, k]
    j = int(np.argmax(np.abs(u)))
    u = u * (np.conj(u[j]) / abs(u[j]))
    du = np.real(u)
    du = du / float(np.sqrt(np.dot(du, du) / N_))
    side = -1 if float(np.dot((np.asarray(X_seed, float) - X) / s, du)) < 0.0 else 1
    return X + side * ESCAPE_DISPLACEMENT * s * du, side


def steady_drift(seq, sc_):
    """the period-end states of an evolution block (seq: (x, pending, gates) per period) advance by one increment
    per period (every scaled increment within 1/10 of the last one's largest component, same gates, at least two
    increments). This finite sequence alone cannot distinguish a neutral drift from a slow contraction."""
    if len(seq) < 3 or any(s_[2] != seq[-1][2] for s_ in seq):
        return False
    d = np.diff(np.array([s_[0] for s_ in seq], float), axis=0) / sc_
    m = float(np.max(np.abs(d[-1])))
    return m > 0.0 and float(np.max(np.abs(d - d[-1]))) <= 0.1 * m


def aperiodic_note(seq, last, n, names=None):
    """(kind, text): the evidence of an evolution that settles on no periodic pattern within its budget, from the
    period-end states of the last block in the scales of the last evaluation: kind 'drift' (steady_drift: the
    message names the increment per period and the states that carry it) or 'aperiodic' (their spread, the closest
    k-period repetition, k = 1..8)"""
    if len(seq) < 4 or last is None or not n:
        return 'aperiodic', ''
    sc_ = last['sc'][:n]
    xs = np.array([s_[0] for s_ in seq], float) / sc_
    if steady_drift(seq, sc_):
        d = xs[-1] - xs[-2]
        worst = np.argsort(-np.abs(d), kind='stable')[:4]
        return 'drift', ('; nearly constant drift over the final block, largest scaled increments: %s' % ', '.join('%s %.2e' % (names[i] if names is not None else str(i), d[i])
                                                     for i in worst))
    spread = float(np.max(xs.max(axis=0) - xs.min(axis=0)))
    ks = [k for k in range(1, 9) if 2 * k <= len(xs)]
    dist = [float(np.max(np.abs(xs[k:] - xs[:-k]))) for k in ks]
    kb = int(np.argmin(dist))
    return 'aperiodic', (
        '; no periodic pattern: the period-end states of the last %d periods spread over %.2e of their scale, the '
        'closest k-period repetition is k = %d with %.2e (k = 1: %.2e), none within the pattern tolerance for k = '
        '2..8 (a non-periodic attractor, a periodic one beyond 8 periods, or an approach slower than the budget): '
        'transient() shows it' % (len(seq), spread, ks[kb], dist[kb], dist[0]))


def evolve_orbit(state, budget, evaluate, plain, local, stability, orbit, cnt, failed, subharmonic, pattern,
                 n_states, search, trace, first_block=False, names=None):
    """the orbit the time evolution from state reaches: plain periods, and before each block of EVOLVE_BLOCK of
    them (first_block: after the first block, for a start next to an unstable orbit, where the local Newton would
    return to it) a local Newton attempt (local_newton) from the evolved state; the first orbit it converges to
    that is acceptable (orbit='any': any orbit) is the result.  An orbit met on the way that is not acceptable is
    passed by (counted, search['met']).  Raises UnstableOrbitError when the budget of periods is spent or the
    period-end states of a block have settled on a period-k pattern, k >= 2 (pattern(seq, last evaluation)); it
    names that pattern (subharmonic = k), else the evidence of aperiodic_note (attractor = 'drift' | 'aperiodic';
    names: the state names).  Returns (X, o, eN)."""
    hist, ehist, modes = trace
    X, key, gv, pss, sp = state
    used = 0
    last = None
    seq = []
    attempt = not first_block
    while True:
        o = None
        if attempt:
            try:
                o = evaluate(X, key, gv, pss, sp)
            except PWLError as err_:
                failed(err_)
        attempt = True
        if o is not None:
            used += 1
            last = o
            res = local(o, hist, ehist, modes)
            if res is not None:
                fl = stability(res[1])
                if orbit == 'any' or orbit_acceptable(fl):
                    cnt['evolve'] += used
                    return res
                search['met'] += 1
                if fl['stability'] == 'grazing':
                    search['grazing'] += 1
                    note_grazing(search['grazing_orbits'], fl)
            X, key, gv, sp = o['X_end'], o['key_next'], o['gv_next'], o['sp_next']
            pss = tuple((gi, v) for (_, gi, v, _) in o['pend_end'])
        sub = pattern(seq, last) if len(seq) >= 16 else None
        if used >= budget or sub is not None:
            # the budget is spent, or the evolution has settled on a period-k pattern (k >= 2 periods: then it
            # reaches no period-1 orbit)
            cnt['evolve'] += used
            sub = (sub[0], sub[1], len(seq)) if sub is not None else subharmonic(last)
            kind, note = (None, '') if sub else aperiodic_note(seq, last, n_states, names)
            err = UnstableOrbitError(
                'steady state: no stable or neutral orbit reached by %d periods of time evolution %s%s -- '
                "steady_state(orbit='any') returns the orbit Newton reaches whatever its stability%s"
                % (used, ('from the unstable orbit left along its unstable direction (largest multiplier %.6g)'
                          % search['left'][0]['mu_max']) if search['left'] else 'from the start state',
                   ('; unstable orbits met on the way: %d%s' % (
                       search['met'], (' (%d of them grazing: on a border of the period map with a growing or undetermined side; '
                                       'one-sided largest multipliers of the distinct ones: %s)'
                                       % (search['grazing'], '; '.join(' / '.join('%.6g' % m_ for m_ in g_)
                                                                       for g_ in sorted(search['grazing_orbits']))))
                       if search['grazing'] else '')) if search['met'] else '',
                   ('; the transient approaches a period-%d pattern (%d-period residual %.1e after %d periods): '
                    'steady_state(nper=%d)' % (sub[0], sub[0], sub[1], sub[2], sub[0]) if sub else note)))
            err.unstable = list(search['left'])
            err.subharmonic = sub[0] if sub else None
            err.attractor = kind
            err.periods = used
            raise err
        seq = []
        for _ in range(min(EVOLVE_BLOCK, budget - used)):
            try:
                X, key, gv, pss, sp = plain(X, key, gv, pss, sp)
            except PWLError as err_:
                if isinstance(err_, EventDensityError):
                    raise                    # once per public call (EventDensityError)
                failed(err_)
                cnt['evolve'] += used
                if not search['left']:
                    raise                    # the circuit's own transient from the start fails: its error
                err = UnstableOrbitError(
                    'steady state: no stable or neutral orbit reached: the time evolution %s raised %s after %d '
                    'periods: %s' % ('from the unstable orbit left along its unstable direction (largest multiplier '
                                     '%.6g)' % search['left'][0]['mu_max'] if search['left'] else 'from the start state',
                                     type(err_).__name__, used, err_))
                err.unstable = list(search['left'])
                err.subharmonic = None
                err.periods = used
                raise err from err_
            used += 1
            seq.append((np.array(X, float)[:n_states], tuple(pss), np.asarray(gv, np.int8).tobytes()))
        modes.append('evolve')


def record_driven_solution(record, info, outcomes, shoot, discrete, o, n, make_result, start, sampling,
        validation):
    x, kr, gr, p0, spr = start
    Tp_, nsamp, now, t1, t_start = sampling
    sym, org, sym_reject, sym_verdict = validation
    if not record:
        # (x0, key, info) at t = 0 as for record=True (the orbit is transferred from a shifted
        # shooting origin; the discrete state at t = 0 is info['gv0'], 'pending', 'suppress')
        outcomes.warn('steady state', info['stiffness'])
        return x, kr, info
    rec = Recorder(outcomes.sample_times(0.0, Tp_, nsamp))
    ofin = shoot.propagate(x, 0.0, Tp_, kr, rec=rec, gv0=gr, pending0=p0, suppress0=spr, left=True)
    info['cpu_record_s'] = now() - t1
    info['cpu_total_s'] = now() - t_start
    info['period_residual'] = float(np.max(np.abs(ofin['dx']) / o['sc'][:n])) if n else 0.0
    info['stiffness'] = ofin['stiffness']
    outcomes.warn('steady state', info['stiffness'])
    if sym is not None and org['s'] == 0.0:
        fb = sym_reject(sym_verdict(ofin['dx']))
        if fb is not None:
            return fb
    res = make_result(rec, 'steady_state', info=info)
    res.final_key = ofin['key']
    res.key_start = kr
    res.end_state = end = ofin['end_state']
    res.start_state = RunState(end.names, 0.0, x[:len(end.x)], x[len(end.x):], kr, gr,
                               discrete.pending_names([p_[0] for p_ in p0], [p_[1:] for p_ in p0]), end.fired,
                               None if end.crossing else end.armed)
    au = res.audit()
    info['complementarity'] = au
    if not au['ok']:
        warnings.warn('steady state: diode complementarity violated on the recorded period '
                      '(%s v_ak - vf = %.3g V at t = %s; %s i = %.3g A at t = %s%s) -- a state '
                      'event was missed' % (au['v_diode'], au['v_excess'], au['v_t'],
                                            au['i_diode'], -au['i_negative'], au['i_t'],
                                            ('; %s conducts %.2e of its forward charge in the reverse '
                                             'direction' % (au['reverse_diode'], au['reverse_charge'])
                                             if au.get('reverse_charge', 0.0) > 1e-6 else '')))
    return res


def iterate_section_orbit(tracked, n, cnt, run_sec, discrete, nper, shoot, fd_jac, policy, section, net,
        hist, ehist, seed, limits):
    X, key, gv, pss, sp = seed
    tol, max_iter, max_transient, verbose = limits
    tracked.tracking = True
    try:
        def ev(XX, kk, gg, ps_, sp):
            oo = evaluate_section_return(tracked, n, run_sec, cnt, discrete, nper, shoot, XX, kk, gg, ps_, sp)
            # r of the equations the bordered system solves (held_residual)
            oo['conserved'] = hold(oo)
            oo['cons_x'] = shoot.constraint_rows(oo['key_start'])
            oo['r'], oo['r_held'] = held_residual(oo['F'], oo['sc'], oo['conserved'], oo['cons_x'])
            return oo

        def jac_of(oo):
            if oo['J'] is None:
                oo['J'] = fd_jac(oo)
                cnt['fd'] += 1
            return oo['J']

        graph = conservation_graph(net)
        x_user = np.array(X[:n], float)       # the seed: the user's state after transient periods (they conserve)
        held = cnt.setdefault('held', {})     # reported as info['conserved']

        def hold(oo):
            return held_quantities(graph, oo['x_start'], x_user, n, held)

        def corr(oo, J, F=None, at=None):
            """Newton correction dx = (I - J)^-1 F of oo (F: another residual with the same
            Jacobian, the simplified correction of the line search, at: its trial) and its scaled norm;
            conserved quantities held """
            F_ = oo['F'] if F is None else F
            dx_, _ = shoot.correction(J, F_, oo['key_start'], sc=oo['sc'], conserved=(oo if at is None else at)['conserved'])
            return dx_, (float(np.max(np.abs(dx_) / oo['sc'])) if len(dx_) else 0.0)

        eng = dict(n=0, last=None)

        def failed(err_):
            """an engine error of a trial evaluation (a rejected step), counted for the
            ConvergenceError (as in steady_state)"""
            eng['n'] += 1
            eng['last'] = '%s: %s' % (type(err_).__name__, str(err_)[:240])

        def subharmonic(o_list):
            return diagnose_section_subharmonic(policy, n, run_sec, pattern_resolution(tol, shoot.products), nper,
                                                o_list)

        def not_converged(what):
            return section_convergence_error(o_phys, o_best, o, subharmonic, eng, nper, hist, what)

        o = ev(X, key, gv, pss, sp)
        o_best = o
        o_phys = None             # evaluation right after the last block of plain transient periods
        o_seed = o                # the transient from the start state: its last evaluation
        X = o['X_start']
        it = 0
        refine = 0
        weak = 0
        polish = True
        tr_left = max_transient
        blk = 25
        e = float('nan')
        while True:
            r = o['r']
            if r < o_best['r']:
                o_best = o
            try:
                J = jac_of(o)
                dx, e = corr(o, J)
            except PWLError as err_:
                failed(err_)
                J, dx, e = None, None, float('nan')
            hist.append(r)
            ehist.append(e)
            if verbose:
                print('  newton %2d residual %.3e  error %.3e  T = %.9g' % (it, r, e, o['t']))
            if r <= tol and (dx is None or e <= tol):
                # polish: one more Newton step when it does not make things worse
                if dx is not None and e > 1e-3 * tol and polish and refine < 8:
                    polish = False
                    try:
                        ot = ev(X + dx, o['key'], o['gv0'], o['pss'], o['sp0'])
                        if len(ot['F']) == len(o['F']):
                            _, et = corr(ot, jac_of(ot))
                            if ot['r'] <= r and et <= e:
                                o, X, e = ot, ot['X_start'], et
                                hist.append(ot['r'])
                                ehist.append(et)
                    except PWLError as err_:
                        failed(err_)
                break
            if r <= tol and refine >= 6:
                break                     # correction not reducible further (estimate kept)
            if it >= max_iter:
                raise not_converged('iteration limit')
            it += 1
            acc, lam = section_newton_trial(dx, X, o, ev, corr, failed, J, r, e)
            if acc is not None:
                cnt['newton'] += 1
                weak = weak + 1 if lam < 0.25 else 0
                if r <= tol:
                    refine += 1
                o, X = acc, acc['X_start']
                if weak < 3:
                    continue
                if o['r'] <= tol:
                    # residual converged, correction reducible only by strongly damped steps:
                    # keep the estimate (no physical periods: they would leave an unstable orbit)
                    try:
                        _, e = corr(o, jac_of(o))
                    except PWLError:
                        e = float('nan')
                    hist.append(o['r'])
                    ehist.append(e)
                    break
            elif r <= tol:
                break                     # residual converged; correction not reducible
            # Newton failed (or three strongly damped steps in a row): plain Poincare periods
            # (physical transient) in growing blocks, then Newton again
            cnt['newton_fail'] += 1
            weak = 0
            if tr_left <= 0:
                raise not_converged('transient budget')
            try:
                blk, tr_left, o, o_phys, X = section_transient_recovery(blk, tr_left, o, run_sec, ev, cnt)
            except PWLError as err_:
                if o is o_seed:
                    raise
                # a Newton point from which the circuit does not come back to the section: the transient from the start
                # state goes on instead
                failed(err_)
                blk, tr_left, o, o_phys, X = section_transient_recovery(blk, tr_left, o_seed, run_sec, ev, cnt)
            o_seed = o
    finally:
        tracked.tracking = False
    return X, o, e


def record_section_solution(o, X, e, n, net, tracked, triggers, instrument, outcomes, discrete, shoot,
        make_result, history, sampling):
    hist, ehist, cnt = history
    now, t_start, sj0, tol, record, nsamp, t_max, si, nper, orbit = sampling
    Tp = o['t']
    info = dict(iterations=len(hist) - 1, residual=hist[-1], history=hist, period=Tp,
                error_estimate=e, error_history=ehist,
                cpu_s=now() - t_start, configs=outcomes.configuration_count(),
                pending=discrete.pending_names(X[n:], o['pss']),
                gv0=dict(zip(net.gate_names, [int(v) for v in o['gv0']])),
                structure_changes=cnt['struct'], picard_periods=cnt['picard'],
                fd_jacobians=cnt['fd'], newton_steps=cnt['newton'],
                newton_failures=cnt['newton_fail'], key=tuple(o['key']),
                conserved=sorted(cnt.get('held', {}).items()),
                conserved_residual=float(o.get('r_held', 0.0)),
                conserved_rounding=float(o.get('stiffness_span', 0.0)),
                suppress=sorted(set(triggers[f[1]].name for f in o['sp0'])),
                start_jumps=instrument.stats.get('start_jumps', 0) - sj0, nper=nper,
                stiffness=o.get('stiffness', 0.0))
    # the part of F removed from r must be rounding (else ConvergenceError)
    check_conserved_residual(info['conserved_residual'], info['conserved_rounding'], tol,
                             sorted(cnt.get('held', {})), 'autonomous steady state')
    if e == e and e > max(1e3 * tol, 1e-6):
        warnings.warn('autonomous steady state: residual %.2e converged but the Newton error '
                      'estimate is %.2e (non-smooth Poincare map)' % (hist[-1], e))
    if o.get('floquet') is not None:
        # the Poincare map's monodromy (the phase direction is projected out by the section), with the border test
        info['floquet'] = o['floquet']
        if orbit == 'stable' and not orbit_acceptable(info['floquet']):
            err = UnstableOrbitError(
                'autonomous steady state: the orbit Newton reached is %s (largest Floquet multiplier |mu| = '
                '%.6g): a solution of the periodic equations that a transient leaves -- '
                "steady_state_autonomous(orbit='any') returns it; a transient from the start state shows where the "
                'circuit goes' % ('unstable' if info['floquet']['stability'] == 'unstable' else
                                  'grazing (on a border of the Poincare map) with a growing or undetermined side',
                                  info['floquet']['mu_max']))
            err.unstable = [dict(mu_max=info['floquet']['mu_max'], mu_top=info['floquet']['mu_top'],
                                 x0=np.array(X[:n], float), period=Tp)]
            err.subharmonic = None
            err.periods = 0
            raise err
    if not record:
        return X[:n], Tp, info
    rec = Recorder(outcomes.sample_times(0.0, Tp, nsamp, T=Tp))
    p0 = [(t_, gi, v) for t_, (gi, v) in zip(X[n:], o['pss'])]
    ofin = shoot.propagate(X[:n], 0.0, t_max, o['key'], rec=rec, gv0=o['gv0'], section=si,
                     pending0=p0, suppress0=o['sp0'], nsec=nper)
    info['stiffness'] = ofin['stiffness']
    outcomes.warn('autonomous steady state', info['stiffness'])
    res = make_result(rec, 'autonomous', info=info)
    res.T = Tp
    res.key_start = ofin['key_start']
    res.final_key = ofin['key']
    res.end_state = end = ofin['end_state']
    res.start_state = RunState(end.names, 0.0, X[:len(end.x)], X[len(end.x):n], o['key'], o['gv0'],
                               discrete.pending_names(X[n:], o['pss']),
                               end.fired)
    return res
