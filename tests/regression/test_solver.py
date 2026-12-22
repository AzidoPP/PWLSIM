# -*- coding: utf-8 -*-
"""pwlsim -- solver-level behaviour on converter circuits (LCC transient continuation, homotopy and
LinAlgError, SRC trigger-released SRC, current-fed converter n_init collapse, self-oscillating converter branch continuation of self-oscillating
orbits) and the precision indicator of stiff propagation.

P1  precision of the propagation in stiff circuits: the frozen Greinacher netlist with a series resistance
    R = 1e-2 .. 1e-7 ohm (half-decade grid) of the pump capacitor (R - C_j loop |lambda| ~ 1 / (R C_j) up to 2.6e18 1/s):
    the deviation of I_o from the R -> 0 limit plus the physical ESR law a R (a measured at R = 0.2 ... 0.025 ohm, its
    spread carried as an allowance) grows like eps |lambda|max h; info['stiffness'] is an upper bound of it with the
    factor 30, not a two-sided estimate (the error can be far smaller where the stiff modes are hardly excited), it
    grows as R falls, and warns above 1e-6; every point of the grid has a steady state (no ConvergenceError) with the
    switching sequence of the R -> 0 circuit (no rejected diode-off crossings); the tapped-primary converter netlist with an idle winding through 1e9 ohm (|lambda| 3.3e16): the end state
    of the longest piece vs a 60-digit mpmath exponential of the same matrix within 30 x info['stiffness'].
P2  steady_state(homotopy=...) and continuation() treat every failure class of a solve as a failed solve / step
    (numpy LinAlgError, ConsistencyError, SingularConfigError ...), not only ConvergenceError: a solve forced to raise
    LinAlgError at the target is recovered by the homotopy; a failing intermediate
    step is halved.
P3  SRC: SRC-DCM with the gate released by a state trigger on the tank current (frozen netlist): the trigger
    fires on the dwell ringing right after turn-on in every other half period -> period-2 attractor.  The plain
    solve returns that attractor (info['attractor'] period-2, span 2 T); steady_state(nper=2) converges to the same
    orbit; its mean output power equals the mean of the two periods of a 60-period transient.
P4  current-fed converter (frozen current-fed design A, autonomous orbit at 4 kV, sink stepped; its orbits are unstable,
    |mu| 1.04 .. 1.07, and every solve uses orbit='any'): at 4.75 kV the default n_init = 5
    transient periods collapse the oscillation and the solve retries from x0 without them (= n_init = 0 orbit);
    at 5 kV even n_init = 0 fails, continuation(..., section='on1') reaches the orbit (re-solve from it: 1
    iteration, period to 1e-10); steady_state_autonomous(nper=2) on that period-1 orbit: two section crossings
    per map, period 2 x, same power.
P5  LCC: chained one-period transients with gv0 = final_gv (frozen 14-stage LCC circuit, 39 V, 10 kV, 61.268 kHz)
    equal one two-period run.
"""

import time
import warnings

import numpy as np

import pwlsim as P
from tests.support import frozen as FX
from tests.support import internals
from tests.support import util as U
from tests.support.outcomes import events_signature


def scale_err(xa, xb):
    sc = np.maximum(np.abs(xb), 1e-3 * np.abs(xb).max())
    return float(np.max(np.abs(xa - xb) / sc))


# ------------------------------------------------------------------ P1
def test_p1_precision():
    print('P1 precision of the propagation in stiff circuits (info["stiffness"] = relative error per base step)')
    d = FX.load('doubler_jump_0p4171')
    sim = FX.load_sim(d, P)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        r0 = sim.steady_state(tol=1e-9)
    io0 = r0.avg('Vo.i')
    st0 = r0.info['stiffness']
    seq0 = events_signature(r0)                # an event with no change: a crossing the instant solver rejected

    def rel_io(R):
        se = FX.load_sim(FX.with_esr(d, 'C1', R), P)
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter('always')
            re = se.steady_state(tol=1e-9)
        return ((re.avg('Vo.i') - io0) / io0, re.info['stiffness'],
                any('stiff configurations' in str(w.message) for w in wl), events_signature(re))
    # the physical ESR effect a R (+ O(R^2)), from R = 0.2 ... 0.025 ohm where the R - C_j loop is not stiff
    # (indicator ~2e-9): a = the mean of f(R) / R; its uncertainty u_a = the spread of f(R) / R over these points
    # (rounding, convergence tolerance and any R^2 term together), carried into every point below as u_a R
    lin_pts = [rel_io(R)[0] / R for R in (2e-1, 1e-1, 5e-2, 2.5e-2)]
    lin, u_lin = float(np.mean(lin_pts)), float(np.max(lin_pts) - np.min(lin_pts))
    print('    physical ESR effect per ohm %.6e (spread %.1e over R = 0.2 ... 0.025 ohm)' % (lin, u_lin))
    # info['stiffness'] is the relative error per base step of the arithmetic used (binary64 tables: eps |M|_1 h or their
    # structural error; tables from the exact stamps or the extended flow where those miss the event tolerance); over
    # one period the orbit accumulates at most
    # T / h base steps of it.  Checked on a grid of stiffness ratios, half-decade steps of R, 1 / (R C_j) ~1e14 .. 1e19
    steps = d['T'] / d['h']
    sts = []
    for R in [10 ** (-x / 2.0) for x in range(4, 15)]:
        try:
            f, st, warned, seq = rel_io(R)
        except P.ConvergenceError as e:
            U.check_true('P1 R %.2e: steady state converges' % R, False, '%s: %s' % (type(e).__name__, str(e)[:200]))
            continue
        dev = abs(f - lin * R)
        sts.append(st)
        print('    R %.2e ohm: |I_o error| %.2e (+- %.1e from the ESR law), info stiffness %.2e, warning %s'
              % (R, dev, u_lin * R, st, warned))
        # f = I_o(R) / I_o(0) - 1 carries the errors of both orbits
        bound = steps * (st + st0) + u_lin * R
        U.check_true('P1 R %.2e: error within T / h x info stiffness of both orbits' % R, dev <= bound,
                     '%.2e <= %.2e' % (dev, bound))
        U.check_true('P1 R %.2e: warning iff stiffness > 1e-6' % R, warned == (st > 1e-6))
        # the switching sequence of the orbit is that of the R = 0 circuit: a series resistance that vanishes adds no
        # event (no diode-off crossing that the instant solver rejects); a rejected crossing in the stiff loop is a
        # decision on the rounding residue of the decayed fast mode, which flips under rounding-level changes of the
        # state and makes the period map discontinuous
        extra = [e_ for e_ in seq if e_ not in seq0]
        U.check_true('P1 R %.2e: switching sequence of the R -> 0 circuit' % R, seq == seq0,
                     '%d events vs %d, not in the R = 0 orbit: %s' % (len(seq), len(seq0), extra[:3]))
    U.check_true('P1 the reported error per base step stays within the event tolerance at every R',
                 all(s_ <= P.constants.EVENT_RELATIVE_TOLERANCE + P.constants.MACHINE_EPSILON for s_ in sts),
                 str(['%.2e' % s_ for s_ in sts]))
    # direct check against a 60-digit exponential (tapped-primary converter, idle winding through 1e9 ohm)
    import mpmath as mp
    d = FX.load('idle_winding_roff1e+09')
    sim = FX.load_sim(d, P)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        res = sim.steady_state(x0=np.array(d['states']['x0']), key0=tuple(d['states']['key0']))
    n, N = res.net.n, res.net.N
    sc = internals.scales(sim)
    ip = int(np.argmax([p.tb - p.ta for p in res.pieces]))
    p = res.pieces[ip]
    a = res.piece_configuration(p)
    tau = p.tb - p.ta
    mp.mp.dps = 60
    Mm = mp.matrix(N, N)
    for u in range(N):
        for v in range(N):
            Mm[u, v] = mp.mpf(a.M[u, v]) * tau
    Em = mp.expm(Mm)
    zm = np.array([float(mp.fsum(Em[u, v] * mp.mpf(p.za[v]) for v in range(N))) for u in range(n)])
    err = float(np.max(np.abs(p.zb[:n] - zm) / sc))
    st = res.info['stiffness']
    # the engine propagates the generator of the exact resistor stamps here (its binary64 tables miss the event
    # tolerance): against the exponential of the rounded generator a.M it differs by the rounding of a.M, whose
    # first-order effect per base step is eps |lambda|max h
    rounding = P.constants.MACHINE_EPSILON * float(np.max(np.abs(np.linalg.eigvals(a.M)))) * d['h']
    print('    tapped-primary converter R_off 1e9: longest piece (%.2f T): end state vs mpmath of the rounded generator '
          '%.2e of the scales (its rounding eps |lambda|max h = %.2e), info stiffness %.2e' % (tau / sim.T, err, rounding, st))
    U.check_true('P1 tapped-primary converter 1e9 ohm: reported error per base step %.1e within the event tolerance' % st,
                 st <= P.constants.EVENT_RELATIVE_TOLERANCE + P.constants.MACHINE_EPSILON)
    U.check_true('P1 tapped-primary converter 1e9 ohm: deviation %.1e from the rounded generator within its rounding '
                 'over the piece (%.1e)' % (err, rounding * tau / d['h']), err <= rounding * tau / d['h'])


# ------------------------------------------------------------------ P2
def cw_light(backend=None):
    """a voltage doubler with a light load (fast to solve)"""
    ckt = P.Circuit('dbl')
    ckt.V('Vin', 'p', '0', 100.0)
    ckt.SW('S1', 'p', 'a', ron=0.01, roff=1e9, gate='g1')
    ckt.SW('S2', 'a', '0', ron=0.01, roff=1e9, gate='g2')
    ckt.L('L', 'a', 'b', 20e-6)
    ckt.C('C1', 'b', 'm', 100e-9)
    ckt.D('D1', '0', 'm', vf=0.7, ron=0.05, roff=1e9)
    ckt.D('D2', 'm', 'o', vf=0.7, ron=0.05, roff=1e9)
    ckt.C('Co', 'o', '0', 1e-6)
    ckt.R('RL', 'o', '0', 1e4)
    T = 1 / 50e3
    return P.Simulator(ckt, T, P.halfbridge(T, dead=0.2e-6), backend=backend)


def test_p2_homotopy():
    print('P2 homotopy / continuation catch every failure class')
    results = {}
    for be in ('python', 'cpp') if P.cpp_available() else ('python',):
        # the time evolution of 25 periods is too short for the output capacitor at this load: the direct solve fails,
        # the march from a heavier load reaches the orbit by Newton steps from its neighbours
        direct = None
        try:
            cw_light(be).steady_state(max_transient=25)
        except P.UnstableOrbitError as e:
            direct = e
        res = cw_light(be).steady_state(max_transient=25, homotopy='RL')
        results[be] = res.avg('Co.v')
        path = res.info['continuation']
        U.check_true('P2 %s: the direct solve fails (%s), the homotopy in RL reaches the target (%s)'
                     % (be, type(direct).__name__, [(round(p_['value'], 1), p_['ok']) for p_ in path]),
                     direct is not None and len(path) > 1 and path[-1]['ok'] and path[-1]['value'] == 1e4)
        # two Newton steps reach the orbit from no start, whatever the resistor across the source: both attempts fail
        sim = cw_light(be)
        sim.ckt.R('Rp', 'p', '0', 1e3)
        error = None
        try:
            sim.steady_state(route='newton', max_iter=2, max_transient=0, homotopy='Rp')
        except P.ConvergenceError as e:
            error = e
        U.check_true('P2 %s: the homotopy fails too: both errors named, engine_errors the 5 failed starting values, the '
                     'last of them kept, chained to the error of the march' % be,
                     error is not None and 'homotopy in Rp failed too' in str(error) and error.engine_errors == 5
                     and error.last_engine_error.startswith('ConvergenceError')
                     and isinstance(error.__cause__, P.ConvergenceError), repr(error)[:160])
    sim = cw_light('python')                   # an error no circuit raises on demand: injected into the Python solver
    ref = sim.steady_state()
    for be, value in results.items():
        U.check('P2 %s: homotopy result = the direct steady state (V_o)' % be, value, ref.avg('Co.v'), rtol=1e-8)
    core = sim._steady_state_core
    calls = dict(n=0)

    def failing_core(*a, **k):
        calls['n'] += 1
        if calls['n'] == 1:
            raise np.linalg.LinAlgError('SVD did not converge in Linear Least Squares (forced)')
        return core(*a, **k)
    sim._steady_state_core = failing_core
    res = sim.steady_state(homotopy='RL')
    U.check_true('P2 direct solve raised LinAlgError, the homotopy took over (%d solves)' % calls['n'], calls['n'] > 1)
    U.check('P2 homotopy result = the direct steady state (V_o)', res.avg('Co.v'), ref.avg('Co.v'), rtol=1e-8)
    # a failing intermediate continuation step (ConsistencyError) is halved
    sim2 = cw_light()
    ss = sim2.steady_state
    bad = dict(n=0)

    def ss_fail(*a, **k):
        if abs(sim2.ckt['RL'].val - 10 ** 3.5) / 10 ** 3.5 < 1e-9:
            bad['n'] += 1
            raise P.ConsistencyError('forced failure of one step')
        return ss(*a, **k)
    sim2.steady_state = ss_fail
    out = P.continuation(sim2, 'RL', 1e4, start=1e3, steps=2)
    path = out.info['continuation']
    U.check_true('P2 continuation halved the failing step and reached the target (path %s)'
                 % [(round(p_['value'], 1), p_['ok']) for p_ in path], bad['n'] == 1 and path[-1]['ok'] and
                 any(not p_['ok'] for p_ in path))
    U.check('P2 continuation result = direct steady state', out.avg('Co.v'), ref.avg('Co.v'), rtol=1e-8)


# ------------------------------------------------------------------ P3
def test_p3_subharmonic():
    print('P3 SRC: gate release by a state trigger on the dwell ringing -> period-2 attractor')
    d = FX.load('src_triggered')
    sim = FX.load_sim(d, P)
    T = sim.T
    t0 = time.perf_counter()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            ra = sim.steady_state(tol=1e-9, max_iter=20, nsamp=200)
        err = None
    except P.ConvergenceError as e:
        ra, err = None, e
    att = ra.info.get('attractor') if ra is not None else None
    print('    plain solve: %s (%.1f s)' % (att if err is None else type(err).__name__, time.perf_counter() - t0))
    U.check_true('P3 plain solve returns the period-2 attractor (info attractor %s, span 2 T)' % (att,),
                 att is not None and att['periods'] == 2 and abs(ra.span - 2 * T) <= 1e-12 * T)
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        r2 = sim.steady_state(tol=1e-9, nsamp=200, nper=2)
    print('    nper=2: %d iterations (%.1f s), residual %.1e, error %.1e' % (r2.info['iterations'], time.perf_counter() - t0,
                                                                         r2.info['residual'], r2.info['error_estimate']))
    U.check('P3 nper=2: Result span = 2 T', r2.span, 2 * T, rtol=1e-12)
    U.check_true('P3 nper=2: info nper = 2, audit clean', r2.info['nper'] == 2 and r2.info['complementarity']['ok'])
    # reference: the physical transient (60 periods from rest), last two periods
    x = key = gv = pend = supp = None
    pw = []
    for k in range(60):
        res = sim.transient((k + 1) * T, t0=k * T, x0=x, key0=key, gv0=gv, pending0=pend, suppress0=supp, nsamp=10)
        if k >= 58:
            pw.append(res.power('Vo'))
        x, key, gv, pend, supp = res.x1, res.final_key, res.final_gv, res.final_pending, res.final_suppress
    print('    transient periods 58 / 59: P(Vo) %.6f / %.6f W; nper=2 orbit %.6f W' % (pw[0], pw[1], r2.power('Vo')))
    U.check('P3 nper=2 mean output power = mean of the transient\'s two periods', r2.power('Vo'), 0.5 * (pw[0] + pw[1]),
            rtol=1e-8)
    if ra is not None:
        U.check('P3 plain solve (attractor) mean output power = nper=2 orbit', ra.power('Vo'), r2.power('Vo'), rtol=1e-8)
    U.check_true('P3 the two periods differ (period 2, not 1): %.3f vs %.3f W' % (pw[0], pw[1]),
                 abs(pw[0] - pw[1]) > 1e-2 * abs(pw[0]))


# ------------------------------------------------------------------ P4
def test_p4_autonomous():
    print('P4 current-fed converter: autonomous orbit after a step of the output sink (current-fed design A)')
    d = FX.load('current_fed_ninit')
    o4 = d['states']['orbit4']
    # the orbits of this converter at 4 / 4.75 kV are unstable: a complex multiplier pair of modulus 1.037 / 1.074
    # (finite differences of the section-to-section map of plain transients, perturbations of 1e-6 and 1e-7 of
    # each state's scale on both sides of the orbit), so they are solved with orbit='any'
    kw = dict(gv0=o4['gv0'], pending0=o4['pending'], key0=tuple(o4['key']), t_max=d['states']['t_max'], orbit='any')
    x4 = np.array(o4['x0'])
    sim = FX.load_sim(d, P)
    sim.ckt.set('Vo', 4750.0)
    r = sim.steady_state_autonomous('on1', x0=x4, **kw)
    r0 = sim.steady_state_autonomous('on1', x0=x4, n_init=0, **kw)
    print('    4.75 kV: f %.4f kHz, retry note: %s' % (1 / r.info['period'] / 1e3, r.info.get('n_init_retry', '')[:60]))
    U.check_true('P4 4.75 kV: the n_init retry was used', 'n_init_retry' in r.info)
    U.check('P4 4.75 kV: period = the n_init = 0 orbit', r.info['period'], r0.info['period'], rtol=1e-11)
    U.check('P4 4.75 kV: output power = the n_init = 0 orbit', r.power('Vo'), r0.power('Vo'), rtol=1e-9)
    sim.ckt.set('Vo', 5000.0)
    try:
        sim.steady_state_autonomous('on1', x0=x4, n_init=0, **kw)
        direct = 'converged'
    except P.PWLError as e:
        direct = type(e).__name__
    print('    5 kV directly from the 4 kV orbit (n_init = 0): %s' % direct)
    U.check_true('P4 5 kV: the direct solve fails (the section is not reached from the 4 kV orbit)',
                 direct != 'converged')
    sim.ckt.set('Vo', 4000.0)
    t0 = time.perf_counter()
    kc = dict(kw)
    kc.pop('key0')
    kc.pop('t_max')
    r5 = P.continuation(sim, 'Vo', 5000.0, start=4000.0, x0=x4, key0=tuple(o4['key']), section='on1', **kc)
    path = [(p_['value'], p_['ok']) for p_ in r5.info['continuation']]
    print('    continuation 4 -> 5 kV: path %s (%.2f s), f %.4f kHz, P_o %.3f W' % (path, time.perf_counter() - t0,
                                                                                1 / r5.info['period'] / 1e3,
                                                                                r5.power('Vo')))
    U.check_true('P4 continuation reached 5 kV', path[-1] == (5000.0, True) and sim.ckt['Vo'].val == 5000.0)
    o = sim.steady_state_autonomous('on1', x0=r5.x0, key0=r5.info['key'], gv0=r5.info['gv0'],
                                    pending0=r5.info['pending'], n_init=0, t_max=6 * r5.info['period'], orbit='any')
    U.check_true('P4 re-solve from the 5 kV orbit: <= 1 iteration', o.info['iterations'] <= 1)
    U.check('P4 re-solve: period', o.info['period'], r5.info['period'], rtol=1e-10)
    U.check_true('P4 continuation requires start for autonomous orbits',
                 raises_pwl(lambda: P.continuation(sim, 'Vo', 5000.0, x0=x4, section='on1', **kc)))
    # period-2 solve of the (period-1) orbit: two section crossings per map; the same orbit traversed twice
    o2 = sim.steady_state_autonomous('on1', x0=r5.x0, key0=r5.info['key'], gv0=r5.info['gv0'],
                                     pending0=r5.info['pending'], n_init=0, t_max=6 * r5.info['period'], nper=2,
                                     orbit='any')
    U.check('P4 nper=2 on a period-1 orbit: period = 2 x period-1', o2.info['period'], 2 * r5.info['period'],
            rtol=1e-10)
    U.check('P4 nper=2: output power = period-1 orbit', o2.power('Vo'), r5.power('Vo'), rtol=1e-9)
    U.check_true('P4 nper=2: info nper', o2.info['nper'] == 2)


def raises_pwl(f):
    try:
        f()
    except P.PWLError:
        return True
    return False


# ------------------------------------------------------------------ P5
def test_p5_chained():
    print('P5 LCC: chained transients with gv0 = final_gv (frozen LCC circuit)')
    d = FX.load('lcc_gate_start')
    sim = FX.load_sim(d, P)
    Tp = sim.T
    a = sim.transient(2 * Tp, nsamp=8)
    b1 = sim.transient(Tp, nsamp=8)
    b2 = sim.transient(2 * Tp, t0=Tp, nsamp=8, x0=b1.x1, key0=b1.final_key, gv0=b1.final_gv,
                       pending0=b1.final_pending, suppress0=b1.final_suppress)
    e1 = -a.energy('Vin')
    e2 = -b1.energy('Vin') - b2.energy('Vin')
    print('    E_in single %.9g J, chained %.9g J' % (e1, e2))
    U.check('P5 chained input energy = single run', e2, e1, rtol=1e-11)
    U.check('P5 chained end state = single run', scale_err(b2.x1, a.x1), 0.0, atol=1e-11)
    U.check('P5 single-run input energy regression capture (0.0192737 J)', e1, d['states']['E_single'], rtol=1e-10)


if __name__ == '__main__':
    t_all = time.perf_counter()
    test_p1_precision()
    test_p2_homotopy()
    test_p3_subharmonic()
    test_p4_autonomous()
    test_p5_chained()
    print('  total %.1f s' % (time.perf_counter() - t_all))
    assert U.summary()
