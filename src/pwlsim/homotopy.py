import math
import numpy as np
from .constants import INF
from .errors import ConvergenceError, EventDensityError, InputError, PWLError, SymmetryError
from .instrument import ContinuationMonitor, with_continuation_clock
from .options import in_force


# =============================================================================================
# robust cold starts: continuation / homotopy, FHA initial state
# =============================================================================================
def _param_access(sim, param):
    """(get, set) for a continuation parameter: an element name (value of R, C, L, V, I) or a
    callable setter(value) (get then returns None)"""
    ckt = sim.ckt
    if callable(param):
        return (lambda: None), param
    if param not in ckt:
        raise InputError('continuation: unknown element %r' % param)
    el = ckt[param]
    if el.kind not in ('R', 'C', 'L', 'V', 'I'):
        raise InputError('continuation: %s is a %s; pass a setter function for other parameters'
                       % (param, el.kind))
    return (lambda: float(el.val)), (lambda v: ckt.set(param, v))


@with_continuation_clock
def _continuation_core(sim, param, target, start=None, x0=None, key0=None, steps=None,
                       scale='auto', max_halvings=10, record=True, verbose=False, section=None,
                       _instrument_clock=None, **kw):
    """steady state at param = target by natural-parameter continuation (homotopy in a circuit
    parameter) from a value at which the steady state converges.

    param    element name (R, C, L value or V / I source value; set with ckt.set) or a callable
             setter(value) (start must then be given)
    target   the value wanted
    start    value at which the march starts; None: try target directly first, and if that fails
             search target / 10, / 100, / 1000, then target x 10, x 100 (a heavier load, a
             smaller source) for a converging cold start; 'auto' skips the direct attempt
    steps    initial number of continuation steps (default: 2 per decade, at least 3); a failed
             step is halved (at most max_halvings times in a row), a step that converges in <= 4
             Newton iterations is enlarged x1.6
    scale    'log' (positive values, ratio > 3), 'lin', or 'auto'
    kw       passed to steady_state (tol, max_iter, symmetry, ...)
    Every step starts from the previous orbit (x0, key0, gates, pending actions and suppressed
    triggers at its shooting origin s, solved with origin=('auto', s) unless kw gives origin) and is
    solved with route='newton' unless kw gives a route (the step follows the branch by Newton from
    the previous orbit; orbit acceptance as in steady_state);
    a step whose solve raises any PWLError (ConvergenceError, StructureError,
    ChatteringError, SingularConfigError, an inconsistent warm start) is halved.  The last step
    is taken at exactly param = target.  Returns the Result at the target (record=True) or
    (x0, key, info); info['continuation'] lists the path (value, iterations, cpu, ok, error).  On
    failure the parameter is restored and ConvergenceError raised with the path and the last
    error.

    section  name of the section trigger: continuation of an AUTONOMOUS orbit (self-
             oscillating converters; steady_state_autonomous(section, ...) at every step, warm
             started from the previous orbit: x0, key0 = info['key'], gv0, pending0, suppress0 at the
             section, n_init = 0 and t_max = max(given t_max or 10 T, 6 x the previous period) unless
             kw gives them).  start must be given (x0 of an orbit at param = start, with gv0 /
             pending0 in kw as for steady_state_autonomous); a failed step is halved; when the step
             cannot be reduced further the branch ends there (fold of the self-oscillating branch,
             ConvergenceError naming the last converged value).
    Typical use: voltage multipliers / rectifiers with large output capacitance at very light load
    (ConvergenceError from a cold start: basins in which some diodes stay reverse biased until the
    load has discharged the overcharged stages), continuation in the load resistance from a heavier
    load; resonant converters near a jump of the conduction pattern, continuation in the input
    voltage or the frequency (setter = lambda f: sim.set_timing(1 / f, schedule(f)))."""
    get, set_ = _param_access(sim, param)
    v_orig = get()
    path = []
    clock = _instrument_clock
    t_all = clock.now()
    pname = param if not callable(param) else getattr(param, '__name__', 'parameter')

    carry_origin = 'origin' not in kw and section is None
    if section is not None and start is None:
        raise InputError('continuation of an autonomous orbit (section=%r) needs start (the parameter '
                       'value of the orbit x0)' % (section,))
    t_max_user = kw.pop('t_max', None) if section is not None else None
    per = dict(T=None)

    def solve(v, ws, rec_, probe=False):
        set_(v)
        t0 = clock.now()
        kk = dict(kw)
        if section is None:
            # a step follows the branch from the previous orbit: Newton from the warm start (route 'newton'; the
            # time evolution of route 'evolve' would spend periods on what Newton reaches from next to the orbit)
            kk.setdefault('route', 'newton')
        if probe:
            # direct attempt at the target: reduced budget (the march is the robust path)
            kk.setdefault('max_iter', 80)
            kk.setdefault('max_transient', 200)
        kk.update(ws)
        if kk.get('gv0') is not None:
            # the step changed the parameter: the comparator levels and combinational outputs of the warm start are
            # read again at its state (the sequential bits of the previous orbit are kept)
            org = kk.get('origin')
            t_org = float(org[1]) if isinstance(org, tuple) else (float(org) if isinstance(org, (int, float)) else 0.0)
            kk['gv0'] = sim._start_gates(kk.get('x0'), kk['gv0'], t_org)
        try:
            if section is None:
                out = sim.steady_state(record=rec_, **dict(kk, attractor=False))     # one branch: no period change
            else:
                kk.setdefault('n_init', 0)
                tm = t_max_user if t_max_user is not None else 10.0 * sim.T
                if per['T'] is not None:
                    tm = max(tm, 6.0 * per['T'])
                kk['t_max'] = tm
                out = sim.steady_state_autonomous(section, record=rec_, **kk)
        except (SymmetryError, InputError, EventDensityError):
            # a wrong symmetry declaration / invalid arguments are not cured by smaller steps
            if v_orig is not None:
                set_(v_orig)
            raise
        except (PWLError, np.linalg.LinAlgError) as err:
            # any engine error of a step (ConvergenceError / StructureError, ChatteringError,
            # SingularConfigError, ConsistencyError, numpy LinAlgError ...) counts as a
            # failed step: the step is halved, i.e. the solve restarts closer to the last orbit
            path.append(dict(value=v, ok=False, cpu=clock.now() - t0,
                             error='%s: %s' % (type(err).__name__, str(err)[:300])))
            if verbose:
                print('  continuation %s = %.6g: failed (%s)' % (pname, v, type(err).__name__))
            return None
        info = out.info if rec_ else out[2]
        if section is not None:
            per['T'] = info['period']
        path.append(dict(value=v, ok=True, iterations=info['iterations'],
                         cpu=clock.now() - t0))
        if verbose:
            print('  continuation %s = %.6g: %d it., %.2f s' % (pname, v, info['iterations'],
                                                               path[-1]['cpu']))
        return out

    def warm_of(out, rec_):
        """warm start of the next step from a solved one: the orbit at its shooting origin s
        (origin=('auto', s): delayed-trigger circuits keep a section at which the discrete
        structure is determined), else at t = 0; gates, pending actions, suppressed triggers"""
        info = out.info if rec_ else out[2]
        if section is not None:
            x_ = out.x0 if rec_ else out[0]
            ws = dict(x0=np.array(x_, float), key0=info['key'], gv0=info['gv0'])
            if info.get('pending'):
                ws['pending0'] = info['pending']
            if info.get('suppress'):
                ws['suppress0'] = info['suppress']
            return ws, info
        st = info.get('origin_state')
        if carry_origin and st is not None:
            ws = dict(x0=np.array(st['x0'], float), key0=st['key0'], gv0=st['gv0'],
                      origin=('auto', info['origin']))
            if st['pending0']:
                ws['pending0'] = st['pending0']
            if st['suppress0']:
                ws['suppress0'] = st['suppress0']
            return ws, info
        x_, k_ = (out.x0, out.key_start) if rec_ else (out[0], out[1])
        ws = dict(x0=x_, key0=k_, gv0=info['gv0'])
        if info.get('pending'):
            ws['pending0'] = info['pending']
        if info.get('suppress'):
            ws['suppress0'] = info['suppress']
        return ws, info

    monitor = ContinuationMonitor(clock, in_force(sim, 'continuation'), pname, target, t_all, path, INF)

    def fail(msg):
        monitor.log('fail', msg)
        if v_orig is not None:
            set_(v_orig)
        last = [p for p in path if not p['ok']]
        err = ConvergenceError('continuation in %s failed: %s; path %s%s'
                               % (pname, msg, [(p['value'], p['ok']) for p in path],
                                  ('; last error: %s' % last[-1]['error']) if last else ''))
        # the attributes of every ConvergenceError: failed steps, the last step's error
        # (the period-k diagnosis is off during the march)
        err.engine_errors = len(last)
        err.last_engine_error = last[-1]['error'] if last else None
        err.subharmonic = None
        raise err
    # ---- starting point
    ws0 = dict(x0=x0, key0=key0)
    if section is not None:
        for k_ in ('gv0', 'pending0', 'suppress0'):
            if k_ in kw:
                ws0[k_] = kw.pop(k_)
    if start is None or start == 'auto':
        if start is None:
            out = solve(target, ws0, record, probe=True)
            if out is not None:
                (out.info if record else out[2])['continuation'] = path
                monitor.log('ok_direct')
                return out
        cands = [target / 10.0, target / 100.0, target / 1000.0, target * 10.0, target * 100.0] \
            if target != 0 else []
        cur = None
        for c in cands:
            cur = solve(c, ws0, False)
            if cur is not None:
                start = c
                break
        if cur is None:
            fail('no converging start among %s' % cands)
    else:
        cur = solve(start, ws0, False)
        if cur is None:
            fail('no convergence at the start value %g' % start)
    ws, _ = warm_of(cur, False)
    use_log = (scale == 'log') or (scale == 'auto' and start > 0 and target > 0 and
                                   max(start / target, target / start) > 3.0)
    if use_log:
        u0, u1 = math.log(start), math.log(target)
    else:
        u0, u1 = float(start), float(target)
    if steps is None:
        steps = max(3, int(math.ceil(2 * abs(u1 - u0) / math.log(10)))) if use_log else 4
    du = (u1 - u0) / steps
    u = u0
    halv = 0
    monitor.begin(use_log, u0, u1)
    while True:
        last = abs(u1 - u) <= abs(du) * (1 + 1e-12)
        un = u1 if last else u + du
        # the last step lands exactly on the requested value (exp(log(target)) != target)
        v = target if last else (math.exp(un) if use_log else un)
        out = solve(v, ws, record if last else False)
        if out is None:
            halv += 1
            if halv > max_halvings:
                fail('step could not be reduced further at %g' % (math.exp(u) if use_log else u))
            message = monitor.rejected(last, u, u1, use_log)
            if message is not None:
                fail(message)
            # half of the step that failed (not of a longer nominal step: a failed last step is
            # not retried at the same value)
            du = 0.5 * math.copysign(min(abs(du), abs(u1 - u)), du)
            continue
        halv = 0
        ws, info = warm_of(out, record and last)
        u = un
        monitor.success(un)
        if last:
            info['continuation'] = path
            info['cpu_continuation_s'] = clock.now() - t_all
            monitor.log('ok')
            return out
        if path[-1]['iterations'] <= 4:
            du *= 1.6
