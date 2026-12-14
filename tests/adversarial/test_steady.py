"""Periodic and autonomous steady states: unstable and period-2 orbits of peak-current control built from core
comparators and a latch (no slope compensation), the DCM / CCM boundary with its neutrally stable direction, a lossless
tank with and without a periodic orbit, a free-running relaxation oscillator, a burst (skip-cycle) orbit.  Every
reported orbit is checked for its closure by an independent transient from the reported start state; expected values
from closed forms, conservation laws (capacitor charge balance, energy balance) or a named refusal.

usage: python -B -m tests.adversarial.test_steady [test names]"""
from __future__ import annotations

import math

import numpy as np
from scipy.linalg import expm

from . import _harness as H
from ._harness import BE, INF, P, check, expect_error, quiet

KNOWN_DEFECTS = {}


def closure(sim, r, nper=1, scale=None):
    """|x(n T) - x(0)| / scale by a separate transient from the reported orbit start, its events located to the
    solve's event tolerance (info['bisect_rtol'])"""
    x0 = np.asarray(r.x0, float)
    own = vars(sim).get('bisect_rtol')
    sim.bisect_rtol = r.info.get('bisect_rtol', sim.bisect_rtol)
    try:
        tr = sim.transient(nper * sim.T, x0=r.x0, key0=r.key0 if hasattr(r, 'key0') else None, nsamp=4)
    finally:
        if own is None:
            vars(sim).pop('bisect_rtol', None)
        else:
            sim.bisect_rtol = own
    x1 = np.asarray(tr.x1, float)
    sc = scale if scale is not None else max(float(np.max(np.abs(x0))), 1e-300)
    return float(np.max(np.abs(x1 - x0))) / sc


def _pcm(be, D, Ipk=5.0, Vin=10.0, L=10e-6, T=1e-5):
    c = P.Circuit()
    c.V('Vin', 'in', '0', Vin)
    c.SW('S1', 'in', 'sw', 0.0, INF, 'q')
    c.D('D1', '0', 'sw', 0.0, 0.0, INF)
    c.L('L1', 'sw', 'o', L, i0=3.0)
    c.V('Vo', 'o', '0', D * Vin)
    c.Clock('ck', T, duty=0.01)
    c.Comparator('pk', 'L1.i', Ipk)
    c.Latch('q', 'ck', 'pk')
    return P.Simulator(c, T, {}, backend=be)


def _pcm_map(D, Ipk=5.0, Vin=10.0, L=10e-6, T=1e-5):
    """the exact 1-D period map of _pcm in A: a period that does not reach I_pk rises by m1 T (the latch stays set);
    one that reaches it at (I_pk - i) / m1 falls by m2 for the rest of the period, clamped at 0 by the diode (DCM)"""
    a, b = (Vin - D * Vin) / L * T, D * Vin / L * T          # m1 T, m2 T

    def f(i):
        if i + a < Ipk:
            return i + a
        return max(0.0, Ipk - b * (1.0 - (Ipk - i) / a))
    return f, a, b


def _pcm_side_slope(i, s, Ipk=5.0, a=None, b=None):
    """the one-sided derivative (s = +1 right, -1 left) of the exact map _pcm_map at i: 1 on the branch that does not
    reach I_pk, b / a on the branch that does, 0 where the diode clamps; on a border (i + a = I_pk, or the clamp
    reached exactly) the side picks the branch"""
    eps = 1e-12 * Ipk
    if i + a < Ipk - eps or (abs(i + a - Ipk) <= eps and s < 0):
        return 1.0
    y = Ipk - b * (1.0 - (Ipk - i) / a)
    if y < -eps or (abs(y) <= eps and s < 0):
        return 0.0
    return b / a


def _pcm_cycle_sides(cyc, a, b, Ipk=5.0):
    """the one-sided multipliers of the k-cycle cyc of the exact map (the composite map f^k at cyc[0], from each
    side): the product of the one-sided derivatives along the cycle, the side carried by the sign of each factor"""
    out = []
    for s0 in (1, -1):
        prod, s = 1.0, s0
        for v in cyc:
            d = _pcm_side_slope(v, s, Ipk, a, b)
            prod *= d
            if d == 0.0:
                break
            s = s if d > 0.0 else -s
        out.append(abs(prod))
    return out


def _pcm_cycle(f, i0, k):
    """the k values of the period-k cycle of f through i0"""
    out = [i0]
    for _ in range(k - 1):
        out.append(f(out[-1]))
    return out


def pcm_above_half_duty():
    """peak-current mode (clock pulse sets, comparator resets a reset-dominant latch), output held by a source, no
    slope compensation, D = 0.3 .. 0.9.  Closed form of the period-1 orbit: valley i_v = I_pk - m1 D T, multiplier
    -m2 / m1 = -D / (1 - D) (unstable above D = 0.5).
    - orbit='any' from a start on the period-1 branch (i_v - 0.05 A, n_init 0): that orbit, valley and multiplier
      against the closed form (the exact monodromy and the reported |mu|), closure by a transient, stability
      'unstable' above D = 0.5;
    - the plain solve from the circuit's start (i = 3 A, 3 initial periods) is defined for every D: D = 0.3 the stable
      orbit; above D = 0.5 the periodic attractor the time evolution settles to (D 0.55 .. 0.65: period 4; 0.7:
      period 6), returned as that orbit with info['attractor'] naming it, stable (multiplier 0: the diode clamps the
      falling current), through the closed-form cycle of the 1-D map.  D >= 0.75: the cycle passes I_pk at the start
      of a set pulse, where the current slides on I_pk while the pulse lasts (a Filippov segment, event 'sliding'):
      D 0.75 period 3, D 0.8 / 0.9 period 6 (3, 5, 0, 2, 4, 1 A at D 0.8: 3 A reaches I_pk exactly at the period
      end), every one 'stable' with the stable cycle of the map: the class and the multiplier (and the sides where the
      engine reports a border) follow the one-sided multipliers of the cycle of the exact map (a clamp to 0 on the
      cycle makes both 0)."""
    Vin, L, T, Ipk = 10.0, 10e-6, 1e-5, 5.0
    plain = {0.3: 'stable', 0.55: 4, 0.6: 4, 0.65: 4, 0.7: 6, 0.75: 3, 0.8: 6, 0.9: 6}
    out = []
    for D, want in plain.items():
        f, a, b = _pcm_map(D)
        iv = Ipk - a * D
        sim = _pcm(BE, D)
        r = sim.steady_state(tol=1e-11, orbit='any', n_init=0, x0={'L1.i': iv - 0.05})
        il = H.state(sim, r.x0, 'L1.i')
        # to the event-location resolution of the comparator instant (bisect_rtol 1e-10)
        check('valley D %g' % D, [il], [iv], scale=Ipk, rtol=1e-9)
        J = np.asarray(sim.period_map(r.x0)[1], float)
        check('multiplier D %g' % D, [J[0, 0]], [-D / (1 - D)], rtol=1e-12)
        fl = r.info['floquet']
        check('reported multiplier D %g' % D, [fl['mu_max']], [D / (1 - D)], rtol=1e-12)
        assert fl['stability'] == ('unstable' if D > 0.5 else 'stable'), fl
        e3 = closure(sim, r, scale=Ipk)
        assert e3 <= 1e-11, e3
        if want == 'stable':
            r = sim.steady_state(tol=1e-11)
            assert r.info['floquet']['stability'] == 'stable' and abs(H.state(sim, r.x0, 'L1.i') - iv) <= 1e-9
            out.append('D %g: stable valley' % D)
            continue
        rk = sim.steady_state(tol=1e-11)
        att = rk.info.get('attractor')
        assert att is not None and att['periods'] == want and att['kind'] == 'period-%d' % want, att
        fl = rk.info['floquet']
        if D >= 0.75:
            assert any(e.get('kind') == 'sliding' for e in rk.events), 'D %g: no sliding segment' % D
        ik = H.state(sim, rk.x0, 'L1.i')
        # the cycle of the exact map through the orbit's start
        cyc = _pcm_cycle(f, ik, want)
        assert abs(f(cyc[-1]) - ik) <= 1e-9 and len(set(round(v, 9) for v in cyc)) == want, (D, cyc)
        # the class from the closed form: the one-sided multipliers of the cycle of the exact map (a cycle point on
        # a border of the map gives two sides; the map is continuous, one state: the cycle is stable iff both are
        # below 1); the engine's multiplier and its sides, if it reports any, are those values
        mus = _pcm_cycle_sides(cyc, a, b, Ipk)
        assert max(mus) < 1.0, (D, mus)
        assert fl['stability'] == 'stable' and abs(fl['mu_max'] - max(mus)) <= 1e-8, (D, mus, fl)
        for s_ in fl.get('sides', []):
            assert min(abs(s_['mu_max'] - m_) for m_ in mus) <= 1e-8, (D, mus, fl)
        e4 = closure(sim, rk, nper=want, scale=Ipk)
        assert e4 <= 1e-11, e4
        out.append('D %g: attractor period-%d, stable through %s' % (D, want, ', '.join('%.4f' % v for v in cyc)))
    return '; '.join(out)


def _pcm_rc(be, hyst):
    """buck 12 V -> R 4 Ohm || C 100 uF, L 22 uH, 100 kHz clock with a 50 % pulse setting a reset-dominant latch,
    comparator i_L = 2.8 A (hysteresis hyst) resetting it"""
    c = P.Circuit()
    c.V('Vin', 'in', '0', 12.0)
    c.SW('S1', 'in', 'sw', 0.0, INF, 'q')
    c.D('D1', '0', 'sw', 0.0, 0.0, INF)
    c.L('L1', 'sw', 'o', 22e-6)
    c.C('C1', 'o', '0', 100e-6)
    c.R('R1', 'o', '0', 4.0)
    c.Clock('ck', 1e-5, duty=0.5)
    c.Comparator('pk', 'L1.i', 2.8, hysteresis=hyst)
    c.Latch('q', 'ck', 'pk', dominant='reset')
    return P.Simulator(c, 1e-5, {}, backend=be)


def pcm_wide_set_pulse():
    """peak-current buck whose set pulse is half the period wide (_pcm_rc).  Hysteresis 20 mV: the time evolution
    settles on no periodic pattern (a band around a period-2 pattern, the 2-period repetition about 1e-2 of the
    current's scale, the 1-period one 0.6): UnstableOrbitError with attractor 'aperiodic' and the evidence in the
    message.  Hysteresis 0: while the set pulse lasts a current reaching 2.8 A slides along the threshold (the
    comparator resets, the latch sets again at once): the transient runs through Filippov sliding segments (events
    'sliding', lam in [0, 1]) and the plain steady state returns the period-2 attractor (one segment per two
    periods), stable (tests/core/test_sliding.py checks the segments against an independent reference)."""
    sim = _pcm_rc(BE, 0.02)
    err = expect_error('hysteresis 20 mV, plain solve', (P.UnstableOrbitError,), sim.steady_state, max_transient=500)
    assert err.attractor == 'aperiodic' and 'closest k-period repetition' in str(err), err
    sim = _pcm_rc(BE, 0.0)
    tr = sim.transient(5e-4, nsamp=10)
    sl = [e for e in tr.events if e.get('kind') == 'sliding']
    assert sl and all(0.0 <= e['lam_min'][0] <= e['lam_max'][0] <= 1.0 for e in sl), sl
    r = sim.steady_state()
    att = r.info.get('attractor')
    assert att is not None and att['periods'] == 2 and r.info['floquet']['stability'] == 'stable', r.info
    return 'hysteresis 20 mV: aperiodic named; hysteresis 0: %d sliding segments in 0.5 ms, period-2 attractor' % len(sl)


def pcm_period_two():
    """the same converter at D = 0.7 with nper = 2 and orbit='any': the unstable period-2 orbit (one period reaching
    I_pk, one at full duty not reaching it) starts at i = I_pk - m2 (T - (I_pk - i_v2) / m1) ... closed form 3.8 A;
    closure by transient; its multipliers -7/3 x 1 (reported unstable)"""
    Vin, L, T, Ipk, D = 10.0, 10e-6, 1e-5, 5.0, 0.7
    m1, m2 = (Vin - D * Vin) / L, D * Vin / L
    # x: i at the start of the reaching period; rises to Ipk at t = (Ipk - x) / m1, falls to y = Ipk - m2 (T - t);
    # the next period does not reach: x = y + m1 T  ->  x = Ipk - m2 T + m2 (Ipk - x) / m1 + m1 T
    x = (Ipk - m2 * T + m2 * Ipk / m1 + m1 * T) / (1 + m2 / m1)
    sim = _pcm(BE, D)
    r = sim.steady_state(tol=1e-11, nper=2, orbit='any')
    il = H.state(sim, r.x0, 'L1.i')
    lo = x - m1 * T
    ok = [abs(il - x), abs(il - lo)]
    e1 = min(ok) / Ipk
    assert e1 <= 1e-9, (il, x, lo)
    e2 = closure(sim, r, nper=2, scale=Ipk)
    assert e2 <= 1e-11, e2
    check('period-2 multiplier', [r.info['floquet']['mu_max']], [m2 / m1], rtol=1e-12)
    assert r.info['floquet']['stability'] == 'unstable'
    return 'period-2 orbit through %.6f A (closed form %.6f / %.6f, %.1e), closure %.1e' % (il, x, lo, e1, e2)


def _boundary(be, Vo, i0):
    Vin, D, L, T = 10.0, 0.4, 10e-6, 1e-5
    c = P.Circuit()
    c.V('Vin', 'in', '0', Vin)
    c.SW('S1', 'in', 'sw', 0.0, INF, 'g')
    c.D('D1', '0', 'sw', 0.0, 0.0, INF)
    c.L('L1', 'sw', 'o', L, i0=i0)
    c.V('Vo', 'o', '0', Vo)
    return P.Simulator(c, T, {'g': [(0.0, D * T)]}, backend=be)


def ccm_dcm_boundary():
    """ideal buck at a fixed duty D against an output source V_o: V_o = D V_in is the boundary, every i(0) >= 0 is
    a periodic orbit (a neutral direction; from i(0) = 0 the diode current ends exactly at the period end); V_o
    below: the current grows by a fixed amount per period, no orbit (ConvergenceError); above: DCM, i(0) = 0"""
    out = []
    for i0 in (0.0, 1.0):
        sim = _boundary(BE, 4.0, i0)
        r = sim.steady_state(tol=1e-10)
        il = H.state(sim, r.x0, 'L1.i')
        assert il >= -1e-12, il
        e = closure(sim, r, scale=max(1.0, il))
        assert e <= 1e-12, e
        out.append('boundary from %g A: orbit through %.3g A, closure %.1e' % (i0, il, e))
    sim = _boundary(BE, 4.0 - 1e-3, 0.0)
    expect_error('below the boundary', (P.ConvergenceError,), sim.steady_state, tol=1e-10)
    sim = _boundary(BE, 4.0 + 0.1, 1.0)
    r = sim.steady_state(tol=1e-10)
    check('DCM start', [H.state(sim, r.x0, 'L1.i')], [0.0], scale=1.0)
    return '; '.join(out) + '; below: ConvergenceError; above (0.1 V): DCM'


def drift_to_dcm():
    """just above the boundary (V_o = D V_in + 1 mV / 10 mV) the CCM period map is i -> i - delta (delta = 1 mA /
    10 mA per period, slope exactly 1) down to the DCM orbit i = 0, which is unique and reached by plain periods
    within the default max_transient (3000): from i(0) = 50 mA and 1 A the steady state converges to i = 0 (the CCM
    map has a direction of multiplier 1: plain periods follow the drift)"""
    out = []
    for dv, i0 in ((1e-2, 1.0), (1e-3, 0.05), (1e-3, 1.0)):
        sim = _boundary(BE, 4.0 + dv, i0)
        tr = sim.transient(1100 * sim.T, nsamp=2)
        assert tr.value('L1.i', 'end') == 0.0, tr.value('L1.i', 'end')
        r = sim.steady_state(tol=1e-10)
        check('DCM orbit (dv %g, i0 %g)' % (dv, i0), [H.state(sim, r.x0, 'L1.i')], [0.0], scale=1.0)
        out.append('dv %g from %g A' % (dv, i0))
    return 'converged: ' + ', '.join(out)


def _tank(be, ratio):
    T = 1e-3
    w0 = 2 * math.pi * ratio / T
    L = 1e-3
    C = 1 / (w0 ** 2 * L)
    c = P.Circuit()
    c.V('V', 'in', '0', 1.0)
    c.SW('S1', 'in', 'x', 0.0, INF, 'g')
    c.SW('S2', 'x', '0', 0.0, INF, 'gn')
    c.L('L', 'x', 'o', L)
    c.C('C', 'o', '0', C)
    return P.Simulator(c, T, {'g': [(0, T / 2)], 'gn': [(T / 2, T)]}, backend=be), L, C, T


def _tiny_injection(be, Rinj, T=5e-6):
    c = P.Circuit()
    c.V('V1', 'a', '0', 4.0)
    c.R('R1', 'a', 'n1', 2.0)
    c.L('L1', 'n1', '0', 1e-3)
    c.C('C1', 'n1', '0', 0.4e-6)
    c.V('V2', 'b', '0', 4.0)
    c.SW('S1', 'b', 'x', 0.1, 1e9, 'g')
    c.R('Rinj', 'x', 'n1', Rinj)
    return P.Simulator(c, T, {'g': [(0.0, 0.3 * T)]}, backend=be)


def tiny_excursion_state():
    """4 V behind 2 Ohm into L 1 mH || C 0.4 uF, plus 4 V switched (30 % of T = 5 us) through R_inj = 4e5 .. 4e9 Ohm
    into the same node: a stable linear orbit (multipliers inside the unit circle), the capacitor voltage only
    ~1e-10 V at R_inj = 4e9 (1e-10 of the circuit's 4 V scale).  The steady state at the default tolerance must be
    found, its closure checked by a transient, and the charge balance of the node must hold: mean v(n1) = 0 (the
    inductor), so mean i_L = 4 V / 2 Ohm + mean injected current, to 1e-12 of the 2 A scale.  The same for a linear
    DC-driven circuit whose capacitor sits across an inductor (orbit v_C = 0)"""
    out = []
    for Rinj in (4e5, 4e7, 4e9):
        sim = _tiny_injection(BE, Rinj)
        r = sim.steady_state()
        e1 = closure(sim, r, scale=2.0)
        assert e1 <= 1e-12, e1
        # average node voltage is 0 (inductor); mean currents: 4 / 2 from V1, the switched source's mean injection
        i_inj = r.avg('Rinj.i')
        e2 = check('mean inductor current', [r.avg('L1.i')], [2.0 + i_inj], scale=2.0, rtol=1e-12)
        out.append('R_inj %.0e: closure %.1e, mean (%.1e)' % (Rinj, e1, e2))
    # a linear DC circuit (random seed 5078 of randckt): its orbit is the DC point, C1 sits across L2 (v = 0)
    c = P.Circuit()
    for nm, a, b, R in (('R1', 'n1', '0', 3.1077658484596333), ('R2', 'n2', '0', 24.7398489312969),
                        ('R3', 'n3', 'n2', 266.3761358062443), ('R4', 's1', 'n2', 2.831152984553471),
                        ('R5', 's2', 'n1', 0.7060646382500266)):
        c.R(nm, a, b, R)
    c.C('C1', 'n1', 'n2', 7.620186153564009e-06)
    c.L('L1', 'n3', 'n2', 6.055440894252958e-05)
    c.L('L2', 'n2', 'n1', 0.001366460474648563)
    c.V('V1', 'n3', 's1', 1.212093586534707)
    c.V('V2', '0', 's2', 1.8590672224333717)
    c.I('I1', 'n1', 'n3', -0.733414956651411)
    sim = P.Simulator(c, 5.771707917464751e-05, backend=BE)
    r = sim.steady_state()
    check('C1 across L2', [H.state(sim, r.x0, 'C1.v')], [0.0], scale=2.0, rtol=1e-12)
    out.append('linear DC circuit: v(C1) = 0')
    return '; '.join(out)


def lossless_tank_orbit():
    """an undamped LC tank (natural frequency 2.5 / T) driven by a square wave: multipliers on the unit circle but
    not 1, one periodic orbit, by the exact two-piece map; PLECS steady-state analysis (same circuit, ideal switches):
    i(0) = -0.0318309886 A, v(0) = 0.5 V, the closed form"""
    sim, L, C, T = _tank(BE, 2.5)
    r = sim.steady_state(tol=1e-11)
    A = np.array([[0, -1 / L], [1 / C, 0]])
    E = expm(A * T / 2)
    xa = np.array([0, 1.0])
    xs = np.linalg.solve(np.eye(2) - E @ E, E @ ((np.eye(2) - E) @ xa))
    got = [H.state(sim, r.x0, 'L.i'), H.state(sim, r.x0, 'C.v')]
    e1 = check('orbit', got, xs, rtol=1e-11)
    e2 = closure(sim, r, scale=1.0)
    assert e2 <= 1e-11, e2
    return 'orbit by the exact map (%.1e), closure %.1e' % (e1, e2)


def resonant_lossless_tank_refused():
    """the same tank with natural frequency exactly 3 / T: e^{A T} = I, the drive's third harmonic is resonant, the
    state grows by (0, -2 V) every period and no periodic orbit exists: ConvergenceError, from the default start and
    from x0 = 0 without initial periods (J - I is zero to rounding: no Newton step along it, the drift is reported).
    PLECS steady-state analysis on the same circuit: 'failed to converge after 100 iterations'."""
    sim, L, C, T = _tank(BE, 3.0)
    tr = sim.transient(T, nsamp=4)
    check('growth per period', [tr.value('C.v', 'end'), tr.value('L.i', 'end')], [-2.0, 0.0], scale=2.0, rtol=1e-12)
    expect_error('resonant tank, default start', (P.ConvergenceError,), sim.steady_state, tol=1e-9)
    expect_error('resonant tank, x0 = 0', (P.ConvergenceError,), sim.steady_state, tol=1e-9, x0=[0.0, 0.0],
                 n_init=0)
    return 'ConvergenceError'


def relaxation_oscillator():
    """free-running comparator (hysteresis 0.25 .. 0.75 of 1 V) with an RC: autonomous orbit of period 2 RC ln 3; the
    period converges to the closed form as the event-time tolerance (bisect_rtol) tightens, no plateau (each solve at
    tol = max(bisect_rtol, 1e-13), so that it locates its events to bisect_rtol: a solve uses min(bisect_rtol, tol))"""
    R, C = 1e3, 1e-6
    Tp = 2 * R * C * math.log(3)
    errs = []
    for br in (1e-8, 1e-10, 1e-12, 1e-14):
        c = P.Circuit()
        c.LogicSource('Lo', 'o', '0', 'qn', 0.0, 1.0)
        c.R('R', 'o', 'x', R)
        c.C('C', 'x', '0', C, v0=0.3)
        c.Comparator('q', 'v(x)', 0.5, hysteresis=0.5)
        c.Logic('qn', 'not', ['q'])
        sim = P.Simulator(c, 1e-3, {}, backend=BE)
        sim.bisect_rtol = br
        r = sim.steady_state_autonomous('q.on', tol=max(br, 1e-13))
        assert r.info['bisect_rtol'] == br, (br, r.info['bisect_rtol'])
        per = r.info.get('period', getattr(r, 'T', None))
        err = abs(per - Tp) / Tp
        assert err <= 10 * br + 1e-14, (br, err)
        errs.append(err)
        avg = r.avg('C.v')
        check('mean of the orbit', [avg], [0.5], rtol=1e-6 + 10 * br)
        # the autonomous solve reports the stability of its Poincare map on both backends (one state, pinned at the
        # section by the threshold: multiplier 0)
        fl = r.info['floquet']
        assert isinstance(fl, dict) and fl['stability'] == 'stable' and abs(fl['mu_max']) <= 1e-9, fl
    assert errs[-1] <= 1e-13, errs
    return 'period error at bisect_rtol 1e-8 .. 1e-14: %s' % ', '.join('%.1e' % e for e in errs)


def burst_orbit():
    """skip-cycle buck (peak-current latch, clock pulses blocked while the output is above a hysteresis band) at light
    load: the burst orbit spans an integer number of clock periods found from a long transient; the steady state over
    that many periods closes (transient check), and holds the capacitor charge balance avg(i_L) = avg(v_o) / R and
    the energy balance of the orbit"""
    Vin, L, Co, Rl, T = 12.0, 22e-6, 100e-6, 100.0, 1e-5
    c = P.Circuit()
    c.V('Vin', 'in', '0', Vin)
    c.SW('S1', 'in', 'sw', 0.0, INF, 'q')
    c.D('D1', '0', 'sw', 0.0, 0.0, INF)
    c.L('L1', 'sw', 'o', L)
    c.C('Co', 'o', '0', Co, v0=5.0)
    c.R('RL', 'o', '0', Rl)
    c.Clock('ck', T, duty=0.01)
    c.Comparator('ov', 'v(o)', 5.0, hysteresis=0.1)
    c.Logic('en', 'not', ['ov'])
    c.Logic('set', 'and', ['ck', 'en'])
    c.Comparator('pk', 'L1.i', 1.5)
    c.Latch('q', 'set', 'pk')
    sim = P.Simulator(c, T, {}, backend=BE)
    tr = sim.transient(2000 * T, nsamp=2)
    starts = sorted({round(e['t'] / T) for e in tr.events
                     for ch in e['changes'] if ch[0] == 'S1' and ch[2] == 1 and e['t'] > 1000 * T})
    # burst starts: switch turn-ons after a skipped period
    bursts = [k for i, k in enumerate(starts) if i > 0 and k - starts[i - 1] > 1]
    gaps = np.diff(bursts)
    assert len(gaps) >= 3 and np.all(gaps[-3:] == gaps[-1]), ('burst pattern not settled', list(gaps[-10:]))
    gaps = gaps[-1:]
    K = int(gaps[0])
    t_b = bursts[-1] * T
    r0 = sim.transient(t_b, nsamp=2)
    r = sim.steady_state(tol=1e-10, nper=K, x0=r0.x1, gv0=r0.final_gv)
    e1 = closure(sim, r, nper=K, scale=5.0)
    assert e1 <= 1e-9, e1
    e2 = check('charge balance', [r.avg('L1.i')], [r.avg('v(o)') / Rl], rtol=1e-9)
    b = r.balance()
    assert b['rel'] <= 1e-9, b
    return 'burst of period %d T: closure %.1e, charge balance %.1e, energy balance %.1e' % (K, e1, e2, b['rel'])


def _hardening_tank(be, amp=0.05, R=0.02, tiny=False):
    """a series L - R into a hardening PWL capacitor (q = v up to |v| = 1, slope 1/4 beyond) driven by a sine at
    1.3 x its small-signal resonance (period 2 pi / 1.3 s); tiny: 1 uF behind 1 GOhm from the tank node"""
    f = 1.3 / (2 * math.pi)
    c = P.Circuit()
    c.V('V1', 'in', '0', P.Sine(amp, f))
    c.R('R1', 'in', 'a', R)
    c.L('L1', 'a', 'b', 1.0)
    c.CQ('Cq', 'b', '0', [(-3.0, -1.5), (-1.0, -1.0), (1.0, 1.0), (3.0, 1.5)])
    if tiny:
        c.R('Rt', 'b', 't', 1e9)
        c.C('Ct', 't', '0', 1e-6)
    return P.Simulator(c, 1 / f, {}, backend=be)


def _settled_amplitude(sim, x0, periods=400):
    """v(b) amplitude of the orbit a transient of `periods` periods from x0 settles to"""
    tr = sim.transient(periods * sim.T, x0=x0, nsamp=4)
    return float(sim.transient(sim.T, x0=tr.x1, nsamp=400).peak('v(b)')['max'])


def hardening_multiplier():
    """Independent shooting in (i, q). Across q = +/-1 the vector field is continuous."""
    from scipy.linalg import expm
    from scipy.optimize import root

    # From q = -1 on the rising edge to +1 and back to +1 on the falling
    # edge, the state and sinusoid are negated in half a period.
    half = math.pi / 1.3

    def flow(k, offset, t):
        return expm(t * np.array([[-.02, -k, .05, 0., offset],
                                  [1., 0., 0., 0., 0.],
                                  [0., 0., 0., 1.3, 0.],
                                  [0., 0., -1.3, 0., 0.],
                                  [0., 0., 0., 0., 0.]]))

    def residual(x):
        current, phase, duration = x
        z = [current, -1., math.sin(phase), math.cos(phase), 1.]
        edge = flow(1., 0., duration) @ z
        end = flow(4., 3., half - duration) @ edge
        return [edge[1] - 1., end[1] - 1., end[0] + current]

    sol = root(residual, [1.5, math.pi/2, half/2], tol=1e-12)
    h = sol.x[2]
    assert 0 < h < half and np.max(np.abs(residual(sol.x))) < 1e-12, sol
    J = flow(4., 3., half - h)[:2, :2] @ flow(1., 0., h)[:2, :2]
    mu = np.max(np.abs(np.linalg.eigvals(J @ J)))
    assert mu > 1., sol
    return mu


def coexisting_orbits():
    """the hardening tank (_hardening_tank) has two stable orbits (v(b) amplitude 0.0724 V and 3.2687 V, |mu|
    0.953) and an unstable one between them (3.1306 V, multipliers 1.3168 and 0.6895).  What steady_state returns
    (Simulator._steady_state_core):
    - orbit='any' from a state next to the unstable orbit: the unstable orbit (Newton's own result, no warning);
    - route='newton' never returns it: from starts on either side of it along its unstable eigenvector (+-1e-2,
      +-3e-2) Newton reaches it, the solve leaves it on the side of the start (info['orbit_search'] side) and returns
      the stable orbit that a 400-period transient from that start settles to;
    - the plain solve (route 'evolve') returns the transient's orbit from every start (those four, v(C) = 0,
      charges 1.2 and 1.8), and route='newton' from v(C) = 0 and from charges 1.2 / 1.8 (Newton fails, the
      pseudo-transient continuation reaches it) the small orbit, as the transient does.
    Which orbit each method returns from which start is recorded in tests/core/data/orbit_choice_tools.csv (columns
    circuit, start, method, amplitude, orbit, note) for this tank (A) and a lightly damped hardening tank (B: the same
    with R1 = 0.002 Ohm; stable orbits 0.0725 / 3.3125 V with |mu| 0.995, the unstable one 3.0883 V with multiplier
    1.4971), from (i, q) = (0, 0), (0, 1.2), (0, 1.8), the unstable orbit's state and that state +-0.01 / +-0.03
    along its unstable eigenvector; methods: the plain solve (n_init 0 and 3), route='evolve', orbit='any', a 400 /
    4000-period transient, PLECS steady-state analysis (init cycles 0 / 3 / 20; Cq as the Saturable Capacitor and as
    a charge integrator with a v(q) look-up) and SIMPLIS POP (from the initial conditions, after 3 / 20 periods).
    The plain solve (route 'evolve') returns the transient's orbit from every start; from the unstable orbit's own
    state the side is decided by rounding (rows 'undetermined', tests/core/test_orbit_choice.py).  PLECS and SIMPLIS return the orbit their
    own shooting iteration reaches: the unstable one from most starts within 0.03 of it, and from (0, 1.2) / (0, 1.8)
    also the large or the unstable orbit where the transient settles to the small one; warm-up periods change the
    answer without making it the transient's.  Failures are rows with orbit 'none' and the tool's message."""
    import warnings
    sim = _hardening_tank(BE)
    out = []
    ru = sim.steady_state(x0={'L1.i': -1.362188, 'Cq.q': -1.143213}, n_init=0, orbit='any', tol=1e-11)
    fu = ru.info['floquet']
    assert fu['stability'] == 'unstable' and abs(float(ru.peak('v(b)')['max']) - 3.1306) < 1e-4, fu
    check('unstable multiplier', [fu['mu_max']], [hardening_multiplier()], rtol=1e-9)
    xu = np.asarray(ru.x0, float)
    J = np.asarray(sim.period_map(xu)[1], float)
    mu, V = np.linalg.eig(J[:2, :2])
    v = np.real(V[:, int(np.argmax(np.abs(mu)))])
    v /= np.max(np.abs(v))
    starts = [('side %+g' % e, xu + np.concatenate([e * v, np.zeros(len(xu) - 2)])) for e in (1e-2, -1e-2, 3e-2, -3e-2)]
    for nm, x0 in starts:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            r = sim.steady_state(x0=x0, n_init=0, tol=1e-10, route='newton')
            ra = sim.steady_state(x0=x0, n_init=0, tol=1e-10, orbit='any')
            re = sim.steady_state(x0=x0, n_init=0, tol=1e-10)
        assert not any('unstable' in str(x.message) for x in w), [str(x.message) for x in w]
        s = r.info['orbit_search']
        assert ra.info['floquet']['stability'] == 'unstable', ra.info['floquet']
        assert r.info['floquet']['stability'] == 'stable' and len(s['left']) == 1, (nm, r.info['floquet'], s)
        target = _settled_amplitude(sim, x0)
        got, gote = float(r.peak('v(b)')['max']), float(re.peak('v(b)')['max'])
        assert abs(got - target) < 1e-4 and abs(gote - target) < 1e-4, (nm, got, gote, target)
        out.append('%s: left |mu| %.4f side %+d -> %.4f V (transient %.4f, evolve %.4f, %d periods)'
                   % (nm, s['left'][0]['mu_max'], s['side'], got, target, gote, s['evolve_periods']))
    for q0 in (0.0, 1.2, 1.8):
        x0 = {'Cq.q': q0, 'L1.i': 0.0}
        r = sim.steady_state(x0=x0, tol=1e-10, route='newton')
        re = sim.steady_state(x0=x0, tol=1e-10)
        target = _settled_amplitude(sim, x0)
        got, gote = float(r.peak('v(b)')['max']), float(re.peak('v(b)')['max'])
        assert r.info['floquet']['stability'] == 'stable' and abs(got - 0.0724) < 1e-4, (q0, got)
        assert abs(gote - target) < 1e-4 and abs(target - 0.0724) < 1e-4, (q0, gote, target)
        out.append('q0 %g: %.4f V (evolve %.4f)' % (q0, got, gote))
    return '; '.join(out)


def _hardening_bridge(be):
    """a half bridge (ideal switches, +-Vdc, 50 % duty) driving the series L - R into the hardening PWL capacitor of
    _hardening_tank at 1.3 x its small-signal resonance; Vdc is the parameter walked"""
    w = 1.3
    T = 2 * math.pi / w
    c = P.Circuit()
    c.V('Vdc', 'p', '0', 0.1)
    c.V('Vn', '0', 'n', 0.1)
    c.SW('S1', 'p', 'x', 0.0, INF, 'g')
    c.SW('S2', 'x', 'n', 0.0, INF, 'gn')
    c.R('R1', 'x', 'a', 0.02)
    c.L('L1', 'a', 'b', 1.0)
    c.CQ('Cq', 'b', '0', [(-3.0, -1.5), (-1.0, -1.0), (1.0, 1.0), (3.0, 1.5)])
    return c, P.Simulator(c, T, {'g': [(0, T / 2)], 'gn': [(T / 2, T)]}, backend=be)


def hysteretic_walk():
    """a converter characteristic with a jump: the half bridge into the hardening tank (_hardening_bridge), Vdc walked
    up from 0.005 to 0.705 V and down again in steps of 0.01 V, each solve warm-started from the previous orbit.
    - every result is stable, and the default route and route='evolve' (the transient's orbit) agree at every step;
    - on the small branch (|v| < 1 V: the capacitor is linear, 1 F) the orbit start equals the closed form of the
      linear two-piece map (exact exponentials) to 1e-9;
    - walking up, the small branch holds while its closed-form amplitude stays below the knee (1 V: Vdc < 0.5499) and
      jumps to the large branch (> 4 V) within the next steps; walking down, the large branch holds far below that
      (to Vdc 0.055) and drops back to the linear small branch: a hysteresis of about 0.5 V of Vdc, with the jump
      points of the two directions where the branch the walk is on stops existing."""
    c, sim = _hardening_bridge(BE)
    T = sim.T
    A = np.array([[-0.02, -1.0], [1.0, 0.0]])            # x = [i, q]: L di/dt = u - R i - q, dq/dt = i (L = C = 1)
    E = expm(A * T / 2)
    Binv = np.linalg.solve(A, (E - np.eye(2)))           # int_0^{T/2} e^{A s} ds = A^-1 (E - I)

    def linear_start(v):
        b = Binv @ np.array([v, 0.0])                    # the response to +v over a half period
        # x1 = E x0 + b, x0 = E x1 - b  ->  x0 = (I + E E)^-1 (E b - b) ... with x0 = -x1 (odd orbit): x0 = -(E x0 + b)
        return np.linalg.solve(np.eye(2) + E, -b)

    vals = [round(0.005 + 0.01 * k, 5) for k in range(71)]
    out = {}
    worst = 0.0
    for direction, seq in (('up', vals), ('down', vals[::-1])):
        x0 = None
        amps = []
        for v in seq:
            c.set('Vdc', v)
            c.set('Vn', v)
            kw = dict(x0=x0, tol=1e-10, nsamp=60, n_init=0 if x0 is not None else 3)
            r = sim.steady_state(**kw)
            re_ = sim.steady_state(route='evolve', **kw)
            a, ae = float(r.peak('v(b)')['max']), float(re_.peak('v(b)')['max'])
            assert r.info['floquet']['stability'] == 'stable', (direction, v, r.info['floquet'])
            assert abs(a - ae) <= 1e-6 * max(1.0, a), (direction, v, a, ae)
            if a < 1.0:
                xl = linear_start(v)
                got = [H.state(sim, r.x0, 'L1.i'), H.state(sim, r.x0, 'Cq.q')]
                worst = max(worst, check('linear branch %s %g' % (direction, v), got, xl, scale=max(1e-3, a),
                                         rtol=1e-9))
            amps.append((v, a))
            x0 = r.x0
        out[direction] = amps
    up = out['up']
    j_up = next(k for k, (v, a) in enumerate(up) if a > 4.0)
    # Vdc at which the linear orbit's peak |q| (= |v(b)|) reaches the knee 1 V: the peak of the unit orbit over the
    # first half period, sampled densely on the closed form
    x1 = linear_start(1.0)
    peak1 = max(abs((expm(A * t) @ x1 + np.linalg.solve(A, expm(A * t) - np.eye(2)) @ np.array([1.0, 0.0]))[1])
                for t in np.linspace(0.0, T / 2, 4001))
    v_lin = 1.0 / peak1
    assert up[j_up - 1][1] < 1.05 and up[j_up][1] > 4.0, up[j_up - 2:j_up + 2]
    assert up[j_up - 1][0] <= v_lin + 0.02 and up[j_up][0] >= v_lin - 0.01, (up[j_up - 1:j_up + 1], v_lin)
    down = out['down']
    j_dn = next(k for k, (v, a) in enumerate(down) if a < 1.0)
    assert down[j_dn - 1][1] > 3.0 and down[j_dn][0] < up[j_up][0] - 0.4, (down[j_dn - 1:j_dn + 1], up[j_up])
    return ('up: small branch to Vdc %.3f (|v| %.3f), large from %.3f (%.3f V); down: large to %.3f (%.3f V), small '
            'from %.3f; linear branch vs closed form %.1e' % (up[j_up - 1][0], up[j_up - 1][1], up[j_up][0], up[j_up][1],
                                                              down[j_dn - 1][0], down[j_dn - 1][1], down[j_dn][0], worst))


def floquet_non_finite_refused():
    """a monodromy with a NaN or an infinite entry has no stability: ConvergenceError, not 'stable' (a NaN modulus
    fails both comparisons of the classification)"""
    from pwlsim.periodic import floquet_report
    for bad in (np.nan, np.inf):
        J = np.array([[0.5, bad], [0.0, 0.2]])
        expect_error('monodromy with %s' % bad, (P.ConvergenceError,), floquet_report, J, np.ones(2), 1)
    ok = floquet_report(np.array([[0.5, 1.0], [0.0, 0.2]]), np.ones(2), 1)
    assert ok['stability'] == 'stable' and abs(ok['mu_max'] - 0.5) < 1e-15, ok
    return 'NaN / inf refused, finite classified'


def globalisation_floor_independence():
    """the iteration's decisions do not depend on the floor of the convergence scales (pwlsim._SHOOT_FLOOR): the
    hardening tank with a tiny-excursion branch (1 uF behind 1 GOhm from the tank node: its voltage stays ~1e-9 of
    the circuit scale, so its convergence scale is the floor) solved from charge 1.2 (Newton fails, the
    pseudo-transient continuation follows) with the floor at 1e-3 (default), 1e-1 and 1e-5: the same sequence of
    iteration modes up to the iterate where the convergence test (which does use the floor) ends one of them, and
    the same orbit to tol.  The floor's measured purpose (convergence test only): without it (0) the
    tiny_excursion_state circuit at R_inj = 4e9 (a capacitor voltage of 1e-10 of the circuit scale) does not
    converge -- its residual is judged against its own rounding-level swing."""
    def sim_():
        return _hardening_tank(BE, tiny=True)
    old = P._SHOOT_FLOOR
    runs = {}
    try:
        for fl in (1e-3, 1e-1, 1e-5):
            P._SHOOT_FLOOR = fl
            r = sim_().steady_state(x0={'Cq.q': 1.2, 'L1.i': 0.0}, tol=1e-10)
            runs[fl] = (list(r.info['modes']), np.asarray(r.x0, float))
        P._SHOOT_FLOOR = 0.0
        e = None
        if BE == 'cpp':
            # the C++ period residual of that capacitor carries ~1e-17 V of rounding against its 1e-10 V swing
            # (the Python backend's happens to stay below tol there)
            e = expect_error('floor 0', (P.ConvergenceError,), _tiny_injection(BE, 4e9).steady_state, max_iter=60,
                             max_transient=200)
    finally:
        P._SHOOT_FLOOR = old
    m0, x0 = runs[1e-3]
    for fl, (m, x) in runs.items():
        k = min(len(m), len(m0)) - 1
        assert m[:k] == m0[:k], (fl, m, m0)
        check('orbit floor %g' % fl, x, x0, scale=2.0, rtol=1e-9)
    return 'modes %s identical for floors 1e-3 / 1e-1 / 1e-5; floor 0: %s' % (
        ''.join(c_[0] for c_ in m0), type(e).__name__ if e is not None else 'not checked on this backend')


TESTS = [pcm_above_half_duty, pcm_wide_set_pulse, pcm_period_two, ccm_dcm_boundary, drift_to_dcm, tiny_excursion_state,
         lossless_tank_orbit, resonant_lossless_tank_refused, relaxation_oscillator, burst_orbit, coexisting_orbits,
         globalisation_floor_independence, floquet_non_finite_refused, hysteretic_walk]

if __name__ == '__main__':
    H.main(TESTS, KNOWN_DEFECTS)
