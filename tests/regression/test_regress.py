# -*- coding: utf-8 -*-
"""Regression tests of pwlsim on the circuit classes of the verification scripts (tests/regression/verify_*.py).
One section per circuit class; each checks the engine's behaviour against an independent reference (closed form /
40-digit mpmath / long transient / ngspice / exact balance laws) where one exists.

  C1  zero / inconsistent start with capacitor loops + inductor cut-sets (start projection, state jumps)
  C2  diode configuration where the voltage band and the current band of one diode meet
  C3  scale invariance of the floating-node / cut-set rank tests
  C4  stable period-1 orbits at light load (globalised Newton)
  C5  slow output states (convergence judged with the Floquet factor)
  C6  light-load / grazing regime just below the rectifier conduction boundary
  C7  nonlinear PWL C_oss (CQ) inside capacitor loops
  M1  state events shorter than one grid step
  m1  accuracy of transformer / loop currents (eps / rcond of the MNA solve)
  m2  state-jump check at rounding level near a zero state
  m3  API: input errors, messages, triggers after structural changes
Exit code 1 if any check fails; the last line '-- N checks, M failed' is read by tests/regression/run_all.py.
"""
from tests.support.numeric import finite_max
import os
import sys
import math
import time
import warnings

import numpy as np

import pwlsim as P  # noqa: E402
import tests.support.element_defaults  # noqa: E402,F401  (element defaults of these tests)

from pwlx import toolpaths as TP  # noqa: E402

NGSPICE = TP.ngspice()     # Path or None
from tests.support.util import SPICE_DIR  # noqa: E402
CHECKS = []
SKIPPED = []


def check(name, value, ref, rtol=0.0, atol=0.0, note=''):
    err = abs(value - ref)
    rel = err / abs(ref) if ref != 0 else (float('inf') if err else 0.0)
    ok = bool(err <= atol + rtol * abs(ref))
    CHECKS.append((name, ok))
    print('  [%s] %-62s %+.10e ref %+.10e rel %.2e %s' % ('ok' if ok else 'FAIL', name, value, ref,
                                                         rel, note))
    return ok


def true(name, cond, info=''):
    ok = bool(cond)
    CHECKS.append((name, ok))
    print('  [%s] %-62s %s' % ('ok' if ok else 'FAIL', name, info))
    return ok


def attempt(fn, *a, **k):
    try:
        return fn(*a, **k), None
    except Exception as e:  # noqa
        return None, '%s: %s' % (type(e).__name__, str(e)[:240])


def raised(fn, *a, **k):
    """the exception fn(*a, **k) raises, else None"""
    try:
        fn(*a, **k)
    except Exception as e:  # noqa
        return e
    return None


# =============================================================================================
# circuits (same topology as the verification scripts)
# =============================================================================================
K_SIGMA = 190.3e-9


def tmodel(ck, name, prim, sec, N1, N2, AL=1688e-9):
    """T-model transformer: L_sigma/2 on both sides (referred k_sigma N^2 / 2), L_m = A_L N1^2 on
    the primary, ideal XF (inductor cut-set at the internal node)"""
    (pa, pb), (sa, sb) = prim, sec
    ck.L(name + '.Ls1', pa, name + '_p', K_SIGMA * N1 ** 2 / 2)
    ck.L(name + '.Lm', name + '_p', pb, AL * N1 ** 2)
    ck.XF(name, [(name + '_p', pb, N1), (name + '_s', sb, N2)])
    ck.L(name + '.Ls2', sa, name + '_s', K_SIGMA * N2 ** 2 / 2)


def lcc(Vo=4000.0, Vin=48.0, qv=None, rbus=0.0, cj_series=0.0, out='sink', Co=None, RL=None,
        cj=2e-12, scale=1.0):
    """full-bridge LCC, C_oss on the switches (linear 1 nF or PWL qv), T-model 20:1000, R_s,
    C_s = 13 pF, FB rectifier (vf 10 V, 50 Ohm, 1e10) with C_j across each diode, voltage sink
    (out='sink') or C_o || R_L ('rc').  scale multiplies every impedance (R, L x s; C / s)."""
    s = scale
    ck = P.Circuit('HV LCC')
    if rbus:
        ck.V('Vin', 'pv', '0', Vin)
        ck.R('Rbus', 'pv', 'p', rbus * s)
    else:
        ck.V('Vin', 'p', '0', Vin)
    body = dict(vf=0.8, ron=15e-3 * s, roff=1e8 * s)
    for q, d, so, g in (('Q1', 'p', 'a', 'g1'), ('Q2', 'a', '0', 'g2'), ('Q3', 'p', 'b', 'g3'),
                        ('Q4', 'b', '0', 'g4')):
        ck.mosfet(q, d, so, g, 8e-3 * s, coss=(1e-9 / s if qv is None else qv), body=body,
                  roff=1e8 * s)
    ck.C('Cr', 'a', 'a1', 100e-9 / s)
    ck.R('Rcr', 'a1', 'a2', 20e-3 * s)
    ck.R('Rp', 'a2', 'a3', 25e-3 * s)
    ck.L('T1.Ls1', 'a3', 'T1_p', K_SIGMA * 400 / 2 * s)
    ck.L('T1.Lm', 'T1_p', 'b', 1688e-9 * 400 * s)
    ck.XF('T1', [('T1_p', 'b', 20), ('T1_s', 's0', 1000)])
    ck.L('T1.Ls2', 's2', 'T1_s', K_SIGMA * 1e6 / 2 * s)
    ck.R('Rs', 's2', 'r1', 100.0 * s)
    ck.C('Cs', 'r1', 's0', 13e-12 / s)
    for nm, a, k in (('D5', 'r1', 'op'), ('D6', 's0', 'op'), ('D7', '0', 'r1'), ('D8', '0', 's0')):
        ck.D(nm, a, k, vf=10.0, ron=50.0 * s, roff=1e10 * s)
        if cj_series:
            ck.R('Rj' + nm[1], a, 'j' + nm[1], cj_series * s)
            ck.C('Cj' + nm[1], 'j' + nm[1], k, cj / s)
        else:
            ck.C('Cj' + nm[1], a, k, cj / s)
    if out == 'sink':
        ck.V('Vo', 'op', '0', Vo)
    else:
        ck.C('Co', 'op', '0', Co / s)
        ck.R('RL', 'op', '0', RL * s)
    return ck


def lcc_x0(sim, Vin, Vo, vo_state=None):
    """a start state on the capacitor-loop constraints (C_oss at V_in / 2, C_j at -V_o / 2)"""
    x = dict.fromkeys(sim.state_names, 0.0)
    net = sim.net
    for q in ('Q1', 'Q2', 'Q3', 'Q4'):
        if q + '.coss.v' in x:
            x[q + '.coss.v'] = Vin / 2
        else:
            ci = [e.name for e in net.cq_el].index(q + '.coss')
            x[q + '.coss.q'] = net.cq_q_of_v(ci, Vin / 2)
    for j in '5678':
        x['Cj%s.v' % j] = -Vo / 2
    if vo_state is not None:
        x['Co.v'] = vo_state
    return x


def src_cw(RL=2e6, cj=1e-12):
    """half-bridge SRC (20 uH, 330 nF) driving the T-model transformer and a 3-stage
    Cockcroft-Walton (6 x 10 nF, diodes 10 V / 20 Ohm / 1e10, C_j directly across each)"""
    ck = P.Circuit('SRC + CW3')
    ck.V('Vin', 'p', '0', 48.0)
    body = dict(vf=0.8, ron=15e-3, roff=1e8)
    ck.mosfet('Q1', 'p', 'a', 'g1', 8e-3, coss=1e-9, body=body, roff=1e8)
    ck.mosfet('Q2', 'a', '0', 'g2', 8e-3, coss=1e-9, body=body, roff=1e8)
    ck.L('Lr', 'a', 'a1', 20e-6)
    ck.R('Rlr', 'a1', 'a2', 20e-3)
    ck.C('Cr', 'a2', 'a3', 330e-9)
    tmodel(ck, 'T3', ('a3', '0'), ('s2', '0'), 20, 1000)
    ck.R('Rs', 's2', 'r1', 100.0)
    ck.C('Cs', 'r1', '0', 13e-12)
    for (cn, a, b) in (('C1', 'r1', 'n1'), ('C2', 'n2', '0'), ('C3', 'n1', 'n3'), ('C4', 'n4', 'n2'),
                       ('C5', 'n3', 'n5'), ('C6', 'n6', 'n4')):
        ck.C(cn, a, b, 10e-9)
    for (dn, a, k) in (('D1', '0', 'n1'), ('D2', 'n1', 'n2'), ('D3', 'n2', 'n3'), ('D4', 'n3', 'n4'),
                       ('D5', 'n4', 'n5'), ('D6', 'n5', 'n6')):
        ck.D(dn, a, k, vf=10.0, ron=20.0, roff=1e10)
        ck.C('Cj' + dn[1], a, k, cj)
    ck.R('RL', 'n6', '0', RL)
    return ck


def pushpull(RL=160e3):
    """buck-fed current-fed push-pull (star transformer as
    XF + leakage L + L_m on winding 0, C_r across the drains, FB rectifier with C_j, C_o || R_L)"""
    ck = P.Circuit('buck-fed push-pull')
    ck.V('Vin', 'vin', '0', 48.0)
    body = dict(vf=0.8, ron=15e-3, roff=1e8)
    ck.mosfet('Qb', 'vin', 'sw', 'gb', 10e-3, coss=0.5e-9, body=body, roff=1e8)
    ck.D('Db', '0', 'sw', vf=0.5, ron=10e-3, roff=1e8)
    ck.C('Cjb', '0', 'sw', 300e-12)
    ck.L('Lb', 'sw', 'lb1', 100e-6)
    ck.R('RLb', 'lb1', 'ct', 30e-3)
    ck.mosfet('Q1', 'd1', '0', 'g1', 8e-3, coss=1e-9, body=body, roff=1e8)
    ck.mosfet('Q2', 'd2', '0', 'g2', 8e-3, coss=1e-9, body=body, roff=1e8)
    ck.C('Cr', 'd1', 'd2', 33e-9)
    ck.L('T2.Llk0', 'ct', 'T2_0', 1.0e-6)
    ck.L('T2.Llk1', 'd2', 'T2_1', 1.0e-6)
    ck.L('T2.Llk2', 's2', 'T2_2', 0.18)
    ck.XF('T2', [('T2_0', 'd1', 10), ('T2_1', 'ct', 10), ('T2_2', 's0', 1000)])
    ck.L('T2.Lm', 'T2_0', 'd1', 372e-9 * 100)
    ck.R('Rs', 's2', 'r1', 100.0)
    ck.C('Cs', 'r1', 's0', 13e-12)
    for nm, a, k in (('D5', 'r1', 'op'), ('D6', 's0', 'op'), ('D7', '0', 'r1'), ('D8', '0', 's0')):
        ck.D(nm, a, k, vf=10.0, ron=50.0, roff=1e10)
        ck.C('Cj' + nm[1], a, k, 2e-12)
    ck.C('Co', 'op', '0', 22e-9)
    ck.R('RL', 'op', '0', RL)
    return ck


def pp_gates(T, D=0.6, dead=100e-9, ph=0.1):
    g = P.pushpull(T, duty=0.5, dead=dead, names=('g1', 'g2'))
    g['gb'] = [(ph * T, ph * T + D * T / 2), (ph * T + T / 2, ph * T + T / 2 + D * T / 2)]
    return g


def coss_qv():
    vv = np.array([0, 2, 5, 10, 15, 20, 25, 30, 35, 40, 50, 60, 80, 100.0])
    cc = 4e-9 / np.sqrt(1 + vv / 2.0) + 0.3e-9
    return P.qv_from_cv(vv, cc)


# =============================================================================================
def c1_zero_start():
    print('\n== C1 zero / inconsistent start: C_oss and C_j loops + T-model inductor cut-set')
    T = 1e-5
    g = P.fullbridge(T, dead=150e-9)
    sim = P.Simulator(lcc(), T, g)
    r0, e0 = attempt(sim.steady_state, x0=lcc_x0(sim, 48.0, 4000.0))
    sim2 = P.Simulator(lcc(), T, g)
    r1, e1 = attempt(sim2.steady_state)
    true('C1 LCC steady state from the default zero state', r1 is not None,
         e1 or '%d it' % r1.info['iterations'])
    if r0 is not None and r1 is not None:
        check('C1 I_o from the zero start = I_o from the loop-consistent start', r1.avg('Vo.i'),
              r0.avg('Vo.i'), rtol=1e-9)
        # value of the ngspice-validated orbit at this operating point (op1:
        # pwlsim 2.191448117e-02 A, ngspice agreement 2.9e-6)
        check('C1 I_o vs the ngspice-validated op1 value 2.191448117e-02 A', r1.avg('Vo.i'),
              2.191448117e-02, rtol=1e-8)
    sim3 = P.Simulator(lcc(), T, g)
    rt, et = attempt(sim3.transient, 3 * T)
    true('C1 transient() from the zero state', rt is not None, et or 'ok')
    # projector: energy-normalized constraint rows, C' P = I; one projection to rounding level
    net = sim3.net
    z = np.concatenate([net.x0_default, sim3._u()])
    key = tuple(sim3._initial_key(z, sim3._gates_at(0.0)))
    a = sim3._alg(key)
    CP = a.cons_x @ a.cons_P
    true('C1 projector C\'P = I (%d constraints: %s)' % (len(a.cons_kind), a.cons_kind),
         np.abs(CP - np.eye(len(CP))).max() < 1e-12, 'max |C\'P - I| %.1e'
         % np.abs(CP - np.eye(len(CP))).max())
    x, u = z[:net.n], z[net.n:]
    v0 = a.cons_x @ x + a.cons_u @ u
    x1 = x - a.cons_P @ v0
    v1 = a.cons_x @ x1 + a.cons_u @ u
    true('C1 one projection pass removes the violation to rounding',
         np.abs(v1).max() <= 1e-14 * np.abs(v0).max(), '|v| %.2e -> %.2e' % (np.abs(v0).max(),
                                                                            np.abs(v1).max()))
    Tc = 1 / 35e3
    sim4 = P.Simulator(src_cw(), Tc, P.halfbridge(Tc, 0.5, 150e-9))
    r4, e4 = attempt(sim4.steady_state)
    true('C1 SRC + 3-stage CW (C_j loops) from the zero state', r4 is not None,
         e4 or 'V_o %.4f V, %d it' % (r4.avg('v(n6)'), r4.info['iterations']))
    simp = P.Simulator(pushpull(), 1 / 50e3, pp_gates(1 / 50e3))
    r5, e5 = attempt(simp.steady_state)
    true('C1 buck-fed push-pull (Qb.coss-Cjb-Vin loop, centre-tap cut-set) from the zero state',
         r5 is not None, e5 or 'V_o %.4f V' % r5.avg('Co.v'))


def c2_bands():
    print('\n== C2 diode band consistency (pinned diode voltage at turn-on)')
    # capacitor directly across a 1 mOhm diode, charged by 1 A: just below vf the off state is
    # "at threshold, rising" while the on state carries -(vf - v_C)/r_on.  Original engine: both
    # configurations judged inconsistent -> PWLError (no consistent diode configuration).
    ck = P.Circuit('pinned diode')
    ck.I('I1', '0', 'a', 1.0)
    ck.C('C', 'a', '0', 1e-9)
    ck.R('R', 'a', '0', 1e3)
    ck.D('D', 'a', '0', vf=0.7, ron=1e-3, roff=1e9)
    sim = P.Simulator(ck, 1e-6, {})
    net = sim.net
    for delta in (1e-9, 1e-8, 1e-7):
        z = np.concatenate([[0.7 - delta], sim._u()])
        sim._xmax = np.abs(z[:net.n]).copy()
        kinds_ = np.array(net.x_kind)
        sim._kind_masks = (kinds_ == 'C', kinds_ == 'L', (kinds_ == 'CQ') | (kinds_ == 'Dq'))
        sim._uV = np.array([net.el_kind.get(nm) == 'V' for nm in net.u_names])
        sim._uI = np.array([net.el_kind.get(nm) == 'I' for nm in net.u_names])
        sim._update_scales(z)
        k_on = (1,)
        a_on = sim._alg(k_on)
        i_on = (a_on.Ydi @ z)[0]
        viol_on = sim._violations(a_on, z, k_on)
        k, err = attempt(sim._resolve, z, (0,))
        true('C2 v_C = vf - %.0e V: on state (i = %.2e A, di/dt > 0) consistent; resolve -> %s'
             % (delta, i_on, k if err is None else err[:60]), len(viol_on) == 0 and k == (1,))
    # full transient through the threshold: turn-on time vs the closed form
    # v(t) = I R (1 - exp(-t / RC)) = vf  ->  t_on = -RC ln(1 - vf / (I R))
    res = sim.transient(1e-6, x0={'C.v': 0.0})
    ton = [e['t'] for e in res.events if any(c[0] == 'D' and c[2] == 1 for c in e['changes'])]
    t_ex = -1e3 * 1e-9 * math.log(1 - 0.7 / 1e3)
    true('C2 transient through the threshold: one turn-on', len(ton) == 1, '%s' % ton)
    if ton:
        check('C2 turn-on time vs -RC ln(1 - vf/IR)', ton[0], t_ex, atol=2e-15)


def c3_scaling():
    print('\n== C3 rank test scale invariance (impedance scaling, small C_j)')
    T = 1e-5
    g = P.fullbridge(T, dead=150e-9)
    ref = None
    for s in (0.01, 0.1, 1.0, 10.0, 100.0):
        sim = P.Simulator(lcc(scale=s), T, g)
        r, e = attempt(sim.steady_state, x0=lcc_x0(sim, 48.0, 4000.0))
        if r is None:
            true('C3 LCC with every impedance x %g solves' % s, False,
                 e)
            continue
        io = r.avg('Vo.i') * s
        if ref is None:
            ref = io
        check('C3 LCC impedance x %-5g: s * I_o identical' % s, io, ref, rtol=1e-9)
    Tc = 1 / 35e3
    vos = []
    for cj in (1e-12, 1e-13, 1e-14):
        sim = P.Simulator(src_cw(cj=cj), Tc, P.halfbridge(Tc, 0.5, 150e-9))
        r, e = attempt(sim.steady_state, x0={'Q1.coss.v': 24.0, 'Q2.coss.v': 24.0})
        true('C3 SRC + CW with C_j = %g F solves' % cj,
             r is not None, e or 'V_o %.6f V' % r.avg('v(n6)'))
        if r is not None:
            vos.append(r.avg('v(n6)'))
    if len(vos) == 3:
        # C_j -> 0: V_o converges (first-order in C_j): the 0.01 pF value lies within 1/9 of the
        # step between 1 pF and 0.1 pF of the 0.1 pF value (geometric convergence, ratio <= 1/9)
        true('C3 V_o(C_j) converges as C_j -> 0 (%.3f, %.3f, %.3f V)' % tuple(vos),
             abs(vos[2] - vos[1]) <= abs(vos[1] - vos[0]) / 9.0 + 1e-6)


def c4_globalization():
    print('\n== C4 steady state where a stable period-1 orbit exists (light load)')
    T = 1 / 50e3
    sim = P.Simulator(pushpull(RL=160e3), T, pp_gates(T))
    x0, key = {'Qb.coss.v': 48.0}, None
    sols = {}
    for RL in (160e3, 250e3, 400e3, 1e6, 2e6):
        sim.ckt.set('RL', RL)
        r, e = attempt(sim.steady_state, x0=x0, key0=key)
        true('C4 push-pull R_L = %.0f k (continuation)' % (RL / 1e3), r is not None,
             e or '%d it, modes %s' % (r.info['iterations'], ' '.join(r.info['modes'])))
        if r is None:
            break
        sols[RL] = r
        x0, key = r.x0, r.key_start
    sim.ckt.set('RL', 400e3)
    r, e = attempt(sim.steady_state, x0={'Qb.coss.v': 48.0})
    true('C4 push-pull 400 k from a cold start', r is not None, e or 'ok')
    if r is not None:
        # independent reference: 3000 periods of transient from the
        # 250 k orbit: v_Co = 4147.512210 V (printed to 6 decimals), residual 3.5e-11
        check('C4 v_Co(0) at 400 k vs the 3000-period transient 4147.512210 V',
              r.value('Co.v', 'start'), 4147.512210, atol=2e-5)
        if 400e3 in sols:
            check('C4 cold start = continuation (v_Co(0))', r.value('Co.v', 'start'),
                  sols[400e3].value('Co.v', 'start'), rtol=1e-9)
    # light-load CW points (survey R6), cold start
    for f, RL, dead in ((56.0e3, 9.72e6, 131e-9), (44.2e3, 1.06e7, None)):
        Tc = 1 / f
        sim = P.Simulator(src_cw(RL=RL), Tc, P.halfbridge(Tc, 0.5, dead or 150e-9))
        r, e = attempt(sim.steady_state, x0={'Q1.coss.v': 24.0, 'Q2.coss.v': 24.0})
        true('C4 SRC + CW at R_L = %.3g Ohm, %.1f kHz, cold start' % (RL, f / 1e3), r is not None,
             e or 'V_o %.4f V, %d it (newton %d, ptc %d, picard %d)' % (
                 r.avg('v(n6)'), r.info['iterations'], r.info['newton_steps'],
                 r.info['ptc_steps'], r.info['picard_steps']))
        if r is not None:
            # the orbit is a fixed point of the period map and attracting: 100 further periods
            # of plain transient stay on it
            x = r.x0.copy()
            k = r.key_start
            for i in range(100):
                o = sim._run(x, 0.0, Tc, k)
                x, k = o['x'], o['key']
            sc = np.maximum(np.abs(r.x0), 1e-3 * np.abs(r.x0).max())
            d = float(np.max(np.abs(x - r.x0) / sc))
            true('C4   ... 100 periods of transient from the orbit stay on it (max scaled drift)',
                 d < 1e-8, '%.1e' % d)


def c5_charge_bound(sim, r, ntau, R):
    """bound of the relative charge balance cb = (<i_L> - <v_o>/R) / (<v_o>/R) of a steady state r of the buck with
    C_o || R (tau = R C_o = ntau T):
    1. orbit identity: KCL at the output node, i_L = C_o dv_o/dt + v_o / R, integrated over the recorded period gives
       <i_L> - <v_o>/R = C_o (v_o(T) - v_o(0)) / T, hence cb = ntau (v_o(T) - v_o(0)) / <v_o>;
    2. convergence test: the recorded period's residual is info['period_residual'] = max_i |x_i(T) - x_i(0)| / sc_i
       with the shooting scales sc (the running maximum of each state, floored; Simulator._scales() after the solve,
       never below the scale of the test), so |v_o(T) - v_o(0)| <= period_residual sc_v;
    3. rounding of the two averages: each is a sum over the n_p pieces of an output row (length N, the augmented
       dimension) times the piece's first integral tau z_a + Pt z_a (two more terms per row entry): a sum of
       m = n_p (N + 2) products, accurate to gamma_m = m eps / (1 - m eps) relative to the integral of the absolute
       value (Higham, Accuracy and Stability, eq. 3.5), which the rms bounds: gamma_m (rms(i_L) + rms(v_o) / R) /
       (<v_o> / R) for the difference of the two.
    cb <= ntau period_residual sc_v / <v_o> + gamma_m (rms(i_L) + rms(v_o) / R) / (<v_o> / R)."""
    i = r.observations.state_names.index('Co.v')
    sc_v = float(sim._scales()[i])
    vavg = r.avg('Co.v')
    eps = np.finfo(float).eps
    m = len(r.pieces) * (r.observations.dimension + 2)
    gam = m * eps / (1 - m * eps)
    return (ntau * r.info['period_residual'] * sc_v / vavg
            + gam * (r.rms('L.i') + r.rms('Co.v') / R) / (vavg / R))


def c5_slow_states():
    print('\n== C5 slow output states: DCM buck, C_o || 100 Ohm, tau = 1e6 / 1e8 periods')
    from scipy.optimize import brentq
    Vin, f = 48.0, 200e3
    T = 1 / f

    def buck(out, Co=None):
        ck = P.Circuit('buck DCM')
        ck.V('Vin', 'vin', '0', Vin)
        ck.SW('Qh', 'vin', 'sw', ron=15e-3, roff=1e9, gate='gh')
        ck.D('Df', '0', 'sw', vf=0.5, ron=10e-3, roff=1e8)
        ck.L('L', 'sw', 'o', 4e-6)
        if out == 'sink':
            ck.V('Vo', 'o', '0', 36.0)
        else:
            ck.C('Co', 'o', '0', Co)
            ck.R('Rload', 'o', '0', 100.0)
        return P.Simulator(ck, T, {'gh': [(0.0, 0.2 * T)]})

    sink = buck('sink')

    def g(vs):
        sink.ckt.set('Vo', vs)
        return sink.steady_state(record=True).avg('L.i') - vs / 100.0

    Vstar = brentq(g, 30.0, 40.0, xtol=1e-12, rtol=1e-14)
    print('  reference V_o* (voltage sink, charge-balance root) = %.9f V' % Vstar)
    for ntau in (1e6, 1e8):
        Co = ntau * T / 100.0
        ripple = 0.4 * T / Co / Vstar
        for x0 in (None, {'Co.v': 30.0}, {'Co.v': 40.0}):
            s = buck('rc', Co)
            r, e = attempt(s.steady_state, x0=x0)
            if r is None:
                true('C5 tau = %.0e T from %s' % (ntau, x0), False, e)
                continue
            cb = (r.avg('L.i') - r.avg('Co.v') / 100.0) / (r.avg('Co.v') / 100.0)
            check('C5 tau = %.0e T from %-14s V_o vs sink reference (tol 10 x ripple)'
                  % (ntau, x0), r.avg('Co.v'), Vstar, rtol=max(10 * ripple, 1e-7),
                  note='%d it, error estimate %.1e' % (r.info['iterations'],
                                                        r.info['error_estimate']))
            # charge balance at the residual the solve reached (derivation in c5_charge_bound)
            bound = c5_charge_bound(s, r, ntau, 100.0)
            true('C5   ... charge balance <i_L> = <v_o>/R within the orbit identity at the period residual (%.1e)'
                 % bound, abs(cb) <= bound, '%.1e' % cb)


def c6_grazing():
    print('\n== C6 HV LCC at 95 kHz near the rectifier conduction boundary (8456.3 V)')
    f = 95e3
    T = 1 / f
    g = P.fullbridge(T, dead=150e-9)
    res = {}
    for Vo in (8380.0, 8420.0, 8440.0, 8455.0, 8456.2, 8460.0):
        sim = P.Simulator(lcc(Vo=Vo), T, g)
        r, e = attempt(sim.steady_state, x0=lcc_x0(sim, 48.0, Vo))
        if r is None:
            true('C6 V_o = %.1f V steady state' % Vo, False, e)
            continue
        au = r.audit()
        true('C6 V_o = %.1f V: I_o %.6e A, complementarity audit clean' % (Vo, r.avg('Vo.i')),
             au['ok'], 'v excess %.1e V, i %.1e A' % (au['v_excess'], au['i_negative']))
        res[Vo] = r
    if 8420.0 in res:
        # ngspice reference (30 periods from the orbit, max step T/100000)
        check('C6 I_o at 8420 V vs ngspice 2.806657835e-04 A', res[8420.0].avg('Vo.i'),
              2.806657835e-04, rtol=2e-5)
    # transient from the 8380 V orbit into the 8420 V operating point
    if 8380.0 in res:
        sim = P.Simulator(lcc(Vo=8420.0), T, g)
        x = dict(res[8380.0].state('start'))
        for j in '5678':
            x['Cj%s.v' % j] -= (8420.0 - 8380.0) / 2
        rt, e = attempt(sim.transient, 50 * T, x0=x, key0=res[8380.0].key_start)
        true('C6 transient 50 T at 8420 V from the 8380 V orbit', rt is not None, e or 'ok')
    for Vg in (8440.0, 8455.0):
        sim = P.Simulator(lcc(Vo=Vg), T, g)
        o, e = attempt(sim.transient, 200 * T, x0=lcc_x0(sim, 48.0, Vg), record=False)
        true('C6 grazing transient 200 T at %.0f V' % Vg, o is not None, e or 'ok')
        if o is not None and Vg in res:
            r2, e2 = attempt(sim.steady_state, x0=o['x'], key0=o['key'])
            true('C6 steady state from transient end at %.0f V' % Vg, r2 is not None, e2 or 'ok')
            if r2 is not None:
                check('C6   ... steady state from the transient end = cold steady state (I_o)',
                      r2.avg('Vo.i'), res[Vg].avg('Vo.i'), rtol=1e-8, atol=1e-13)


def c7_pwl_coss():
    print('\n== C7 nonlinear (PWL) C_oss in capacitor loops: HV LCC, 8 variants')
    T = 1e-5
    g = P.fullbridge(T, dead=150e-9)
    qv = coss_qv()
    keep = None
    for rbus in (0.0, 2e-3):
        for cjs in (0.0, 5.0):
            vals = []
            for start in ('consistent', 'default'):
                sim = P.Simulator(lcc(qv=qv, rbus=rbus, cj_series=cjs), T, g)
                r, e = attempt(sim.steady_state,
                               x0=(lcc_x0(sim, 48.0, 4000.0) if start == 'consistent' else None))
                ok = r is not None
                true('C7 R_bus %g, C_j %s, %s start'
                     % (rbus, 'in loops' if not cjs else 'with 5 Ohm', start), ok,
                     e or 'I_o %.9e A, %d it, %d configs, %d events/T' % (
                         r.avg('Vo.i'), r.info['iterations'], r.info['configs'],
                         r.info['events_per_period']))
                if ok:
                    b = r.balance()
                    true('C7   ... energy balance incl. exact int v dq of the CQ', b['rel'] < 1e-9,
                         'rel %.1e' % b['rel'])
                    vals.append(r.avg('Vo.i'))
                    if rbus and cjs and start == 'consistent':
                        keep = (sim, r)
            if len(vals) == 2:
                check('C7   ... default start = consistent start (I_o)', vals[1], vals[0],
                      rtol=1e-9)
    if keep is not None:
        c7_ngspice(*keep, T=T, qv=qv)


def c7_ngspice(sim, res, T, qv):
    """independent check: ngspice with the PWL charge as a charge-defined capacitor
    C n+ n- Q='pwl(v(n+,n-), v_k, q_k ...)' (exact PWL q(v) at every time step), diodes as
    memoryless PWL B-sources, the T-model as coupled inductors (exact star matrix), switches
    as SW elements; started on the pwlsim orbit, 20 periods, the last one compared."""
    if NGSPICE is None:
        SKIPPED.append('C7 ngspice comparison')
        print('SKIP C7 ngspice comparison: %s' % TP.skip_reason('ngspice'))
        return
    import subprocess
    os.makedirs(SPICE_DIR, exist_ok=True)
    x0 = res.state('start')
    ck = sim.ckt
    lines = ['* pwlsim regression C7: HV LCC with PWL C_oss (test_regress.py)']
    # pwlsim continues the end segments with the end slopes; ngspice's pwl() holds the end
    # values (zero capacitance outside the table): extend the table to +-1 kV
    qa = np.array(qv, float)
    c0 = (qa[1, 1] - qa[0, 1]) / (qa[1, 0] - qa[0, 0])
    c1 = (qa[-1, 1] - qa[-2, 1]) / (qa[-1, 0] - qa[-2, 0])
    ext = [(-1000.0, qa[0, 1] + (-1000.0 - qa[0, 0]) * c0)] + [tuple(r_) for r_ in qa] + \
        [(1000.0, qa[-1, 1] + (1000.0 - qa[-1, 0]) * c1)]
    # v(q) with q in nC: the integrator node voltage is the charge in nC (1 nF integrator),
    # keeping it well above ngspice's absolute voltage tolerance
    pwinv = ', '.join('%.17g, %.17g' % (q * 1e9, v) for v, q in ext)
    for e in ck.elements:
        nm = e.name.replace('.', '_')
        if e.kind == 'V':
            lines.append('V%s %s %s DC %.17g' % (nm, e.n1, e.n2, e.val))
        elif e.kind == 'R':
            lines.append('R%s %s %s %.17g' % (nm, e.n1, e.n2, e.val))
        elif e.kind == 'C':
            lines.append('C%s %s %s %.17g IC=%.17g' % (nm, e.n1, e.n2, e.val, x0[e.name + '.v']))
        elif e.kind == 'CQ':
            # charge-state form: node q_<nm> integrates the branch current on 1 nF (v = charge
            # in nC), the terminal voltage is the inverse PWL v(q) (a behavioural V source)
            q0 = x0[e.name + '.q']
            lines.append('VA_%s %s mq_%s DC 0' % (nm, e.n1, nm))
            lines.append("B%s mq_%s %s V = pwl(v(q_%s), %s)" % (nm, nm, e.n2, nm, pwinv))
            lines.append('F%s 0 q_%s VA_%s 1' % (nm, nm, nm))
            lines.append('CQI_%s q_%s 0 1e-9 IC=%.17g' % (nm, nm, q0 * 1e9))
            lines.append('RQI_%s q_%s 0 1e18' % (nm, nm))
        elif e.kind == 'SW':
            # conductance log-interpolated over the 1 ps gate edge (half-on at the pwlsim edge
            # time); ngspice's abrupt SW element stalls on the ps commutation transients
            lgoff, lgon = math.log(1.0 / e.p['roff']), math.log(1.0 / e.p['ron'])
            lines.append('B%s %s %s I = v(%s,%s) * exp(%.17g + %.17g * min(max(v(G_%s), 0), 1))'
                         % (nm, e.n1, e.n2, e.n1, e.n2, lgoff, lgon - lgoff, e.p['gate']))
        elif e.kind == 'D':
            vf, ron, roff = e.p['vf'], e.p['ron'], e.p['roff']
            pts = (-1e5, -1e5 / roff, vf, vf / roff, vf + 1e3, 1e3 / ron + vf / roff)
            lines.append('B%s %s m_%s I = pwl(v(%s,%s), %s)' % (nm, e.n1, nm, e.n1, e.n2,
                                                               ', '.join('%.17g' % p for p in pts)))
            lines.append('VA_%s m_%s %s DC 0' % (nm, nm, e.n2))
    # transformer as coupled inductors: L1 = Ls1 + Lm, L2 = Ls2 + n^2 Lm, M = n Lm
    Ls1, Lm, Ls2 = ck['T1.Ls1'].val, ck['T1.Lm'].val, ck['T1.Ls2'].val
    n = 1000.0 / 20.0
    L1, L2, Mx = Ls1 + Lm, Ls2 + n * n * Lm, n * Lm
    lines.append('LT1_0 a3 b %.17g IC=%.17g' % (L1, x0['T1.Ls1.i']))
    lines.append('LT1_1 s2 s0 %.17g IC=%.17g' % (L2, x0['T1.Ls2.i']))
    lines.append('KT1 LT1_0 LT1_1 %.17g' % (Mx / math.sqrt(L1 * L2)))
    # gates (1 ps edges, threshold crossing at the pwlsim edge times)
    tr = 1e-12
    for gname, sch in sim.gates.items():
        a, b = sch[0]
        w = b - a
        a = a - math.floor(a / T) * T
        lines.append('VG_%s G_%s 0 PULSE(0 1 %.17g %.3g %.3g %.17g %.17g)' % (gname, gname,
                                                                           a - tr / 2, tr, tr,
                                                                           w - tr, T))
    nper = 20
    # trapezoidal rule: gear (and trap below reltol 1e-4) stall at the ps body-diode -> channel
    # commutation of the behavioural sources ('timestep too small')
    lines.append('.options reltol=1e-4 abstol=1e-12 vntol=1e-9 chgtol=1e-20 method=trap itl4=500')
    lines.append('.control')
    lines.append('set filetype=ascii')
    lines.append('set wr_singlescale')
    lines.append('set wr_vecnames')
    lines.append('option numdgt=15')
    lines.append('tran %.6g %.17g %.17g %.6g uic' % (T / 20000, nper * T, (nper - 1) * T,
                                                     T / 20000))
    lines.append('wrdata regress_c7_pwlcoss.dat i(VVin) i(VVo) i(LT1_0) v(a)')
    lines.append('quit')
    lines.append('.endc')
    lines.append('.end')
    cir = os.path.join(SPICE_DIR, 'regress_c7_pwlcoss.cir')
    with open(cir, 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    t0 = time.perf_counter()
    p = subprocess.run([str(NGSPICE), '-b', os.path.basename(cir)], cwd=SPICE_DIR, capture_output=True,
                       text=True, timeout=3600)
    with open(cir[:-4] + '.log', 'w', encoding='utf-8', errors='replace') as fh:
        fh.write(p.stdout + '\n---- stderr ----\n' + p.stderr)
    dat = cir[:-4] + '.dat'
    if p.returncode != 0 or not os.path.exists(dat):
        true('C7 ngspice run', False, p.stdout[-300:])
        return
    with open(dat) as fh:
        head = fh.readline().split()
    d = np.loadtxt(dat, skiprows=1)
    col = {h: d[:, j] for j, h in enumerate(head)}
    t = col['time']
    m = t >= (nper - 1) * T - 1e-18

    def avg(y):
        return np.trapz(y[m], t[m]) / (t[m][-1] - t[m][0])

    def rms(y):
        return math.sqrt(np.trapz(y[m] ** 2, t[m]) / (t[m][-1] - t[m][0]))

    print('  ngspice: %d periods in %.1f s (netlist spice/engine_tests/regress_c7_pwlcoss.cir)'
          % (nper, time.perf_counter() - t0))
    ipc = [k_ for k_ in col if k_.lower() == 'i(lt1_0)'][0]
    check('C7 ngspice (charge-state PWL C_oss): P_in', -48.0 * avg(col['i(VVin)']),
          -res.power('Vin'), rtol=2e-6)
    check('C7 ngspice: I_o avg', avg(col['i(VVo)']), res.avg('Vo.i'), rtol=2e-6)
    check('C7 ngspice: primary current rms', rms(col[ipc]), res.rms('T1.Ls1.i'), rtol=2e-6)
    pk = res.peak('v(a)')
    check('C7 ngspice: v_a max (body diode of Q1 in the dead time)', col['v(a)'][m].max(),
          pk['max'], rtol=5e-4)
    # the trapezoidal rule overshoots by ~7 mV at the body-diode turn-on kink; compare the clamp
    # level 2 ns after the pwlsim minimum (exact solution: no overshoot)
    tt = t[m] - (nper - 1) * T
    tw, yw = res.wave('v(a)')
    tc = pk['t_min'] + 2e-9
    check('C7 ngspice: body-diode clamp level of v_a 2 ns after its minimum',
          float(np.interp(tc, tt, col['v(a)'][m])), float(np.interp(tc, tw, yw)), atol=1e-3)


def m1_short_excursions():
    print('\n== M1 threshold excursions shorter than one grid step (undamped LC tank, R = 1 uOhm)')
    import mpmath as mp
    mp.mp.dps = 40
    fL = 100e3
    w = 2 * math.pi * fL
    Lv = 100e-6
    Cv = 1 / (w * w * Lv)
    v0, vf, R = 100.0, 0.7, 1e-6
    a = mp.mpf(R) / (2 * Lv)
    wd = mp.sqrt(1 / (mp.mpf(Lv) * Cv) - a ** 2)

    def v(t):
        return -v0 * mp.e ** (-a * t) * (mp.cos(wd * t) + a / wd * mp.sin(wd * t))

    missed = 0
    worst = 0.0
    n = 0
    for eps in (1e-3, 1e-4, 1e-5, 1e-6):
        lev = v0 * (1 - eps)
        t_ex = float(mp.findroot(lambda t: v(t) - lev, (mp.pi / wd * 0.5, mp.pi / wd),
                                 solver='bisect'))
        for ph in (0.0, 0.13, 0.29, 0.47, 0.71, 0.88):
            ck = P.Circuit('graze')
            ck.C('C', 'a', '0', Cv, v0=v0)
            ck.L('L', 'a', 'b', Lv)
            ck.R('R', 'b', '0', R)
            ck.D('D', 'a', 'k', vf=vf, ron=1.0, roff=1e12)
            ck.V('Vb', 'k', '0', lev - vf)
            sim = P.Simulator(ck, (1.0 + ph) / fL, {})
            res = sim.transient(1.0 / fL, x0={'C.v': -v0, 'L.i': 0.0})
            on = [e['t'] for e in res.events if any(c[0] == 'D' and c[2] == 1 for c in e['changes'])]
            n += 1
            if not on:
                missed += 1
            else:
                worst = finite_max(worst, abs(on[0] - t_ex))
    true('M1 all turn-ons detected, excursion 2 sqrt(2 eps)/w >= 1.4e-8 s',
         missed == 0, '%d of %d missed' % (missed, n))
    true('M1 turn-on times vs the exact damped solution (40-digit mpmath)', worst < 2e-13,
         'max |t - t_exact| %.1e s' % worst)
    # the complementarity audit flags a missed event: interior-maximum detection disabled on
    # purpose (hump=False), grid phases scanned until the 1e-5 excursion falls between grid points
    found = None
    for ph in (0.0, 0.13, 0.29, 0.47, 0.71, 0.88):
        ck = P.Circuit('graze')
        ck.C('C', 'a', '0', Cv, v0=v0)
        ck.L('L', 'a', 'b', Lv)
        ck.R('R', 'b', '0', R)
        ck.D('D', 'a', 'k', vf=vf, ron=1.0, roff=1e12)
        ck.V('Vb', 'k', '0', v0 * (1 - 1e-5) - vf)
        sim = P.Simulator(ck, (1.0 + ph) / fL, {}, hump=False)
        res = sim.transient(1.0 / fL, x0={'C.v': -v0, 'L.i': 0.0}, nsamp=2000)
        on = [e for e in res.events if any(c[0] == 'D' and c[2] == 1 for c in e['changes'])]
        if not on:
            found = (ph, res.audit())
            break
    true('M1 (hump=False) a grid phase that misses the excursion exists', found is not None,
         'grid phase %s' % (found[0] if found else '-'))
    if found:
        au = found[1]
        true('M1 Result.audit() flags the missed event (off diode above vf)', not au['ok'],
             'v_ak - vf = %.3e V at t = %s' % (au['v_excess'], au['v_t']))


def m1_accuracy():
    print('\n== m1 accuracy of transformer / loop currents (HV LCC op1)')
    T = 1e-5
    sim = P.Simulator(lcc(), T, P.fullbridge(T, dead=150e-9))
    r = sim.steady_state()
    t, w0 = r.wave('T1.w0.i')
    t, w1 = r.wave('T1.w1.i')
    at = np.abs(20 * w0 + 1000 * w1).max() / max(np.abs(20 * w0).max(), 1e-300)
    true('m1 ideal-transformer ampere-turns sum N_k i_k / max N_k i_k', at < 1e-12,
         '%.1e' % at)
    b = r.balance()
    true('m1 energy balance', b['rel'] < 1e-10, 'rel %.1e' % b['rel'])


def m2_floor():
    print('\n== m2 strict state-jump check near a zero state (random extreme circuit seed x2005)')
    from . import verify_random as VR
    d, gates, T, nodes = VR.random_circuit(2005, extreme=True)
    sim = P.Simulator(d.ckt, T, gates)
    r, e = attempt(sim.transient, 4 * T, nsamp=400)
    true('m2 transient of the random extreme circuit',
         r is not None, e or '%d events, balance %.1e' % (len(r.events), r.balance()['rel']))


def m3_api():
    print('\n== m3 API')
    ck = P.Circuit('api')
    ck.V('V1', 'a', '0', 10.0)
    ck.SW('S1', 'a', 'b', ron=1.0, roff=1e9, gate='g')
    ck.R('R1', 'b', 'c', 100.0)
    ck.C('C1', 'c', '0', 1e-8)
    ck.L('L1', 'c', 'd', 1e-4)
    ck.R('R2', 'd', '0', 50.0)
    ck.D('D1', 'c', '0', vf=0.7, ron=0.1, roff=1e9)
    # input errors are InputError, a subclass of PWLError: the class is checked, not the class name in the message
    x = raised(ck.set, 'D1', 0.3)
    true('m3 set("D1", 0.3) raises PWLError', isinstance(x, P.PWLError), repr(x))
    ck.set('D1', vf=0.3)
    true('m3 set("D1", vf=0.3) changes vf', ck['D1'].p['vf'] == 0.3)
    x = raised(ck.set, 'nope', 1.0)
    true('m3 set() of an unknown element raises PWLError', isinstance(x, P.PWLError), repr(x))
    T = 1e-5
    sim = P.Simulator(ck, T, P.pwm(T, 0.5, 0.0, 0.0, 'g', None))
    res = sim.transient(2e-5)
    check('m3 "L1.i/2" = avg(L1.i) / 2', res.avg('L1.i/2'), res.avg('L1.i') / 2, rtol=1e-15)
    check('m3 "2*L1.i/4e-1 - 1e-3*C1.v" linear', res.avg('2*L1.i/4e-1 - 1e-3*C1.v'),
          5 * res.avg('L1.i') - 1e-3 * res.avg('C1.v'), rtol=1e-13)
    r, e = attempt(res.avg, 'L1.i/C1.v')
    true('m3 division by an output raises "nonlinear"', e is not None and 'nonlinear' in e, e or '')
    check('m3 v(gnd) = 0', res.avg('v(gnd)') + res.avg('v(0)'), 0.0, atol=0.0)
    r, e = attempt(res.switching, 'Q9')
    true('m3 switching() of an unknown element raises PWLError', e is not None and 'PWLError' in e,
         e or '')
    # a schedule entry for a gate the circuit does not have is refused at once, naming it and the circuit's gates;
    # a gate missing from the schedule -> warning naming the switch
    ck2 = P.Circuit('api2')
    ck2.V('V1', 'a', '0', 10.0)
    ck2.SW('S1', 'a', 'b', ron=1.0, roff=1e9, gate='g')
    ck2.R('R1', 'b', '0', 100.0)
    x = raised(P.Simulator, ck2, T, {'G': [(0.0, 5e-6)]})
    true("m3 schedule names an unknown gate 'G' -> InputError naming it and the circuit's gate 'g'",
         isinstance(x, P.InputError) and "'G'" in str(x) and "'g'" in str(x), repr(x))
    sim2 = P.Simulator(ck2, T, {})
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        sim2.transient(T)
        msgs = [str(x.message) for x in w]
    true('m3 switch gate missing from the schedule -> warning naming the switch',
         any('S1' in m_ and "'g'" in m_ for m_ in msgs), str(msgs)[:150])
    # trigger defined before a structural change keeps working
    ck3 = P.Circuit('api3')
    ck3.V('V1', 'a', '0', 10.0)
    ck3.SW('S1', 'a', 'b', ron=1.0, roff=1e9, gate='g')
    ck3.R('R1', 'b', 'c', 100.0)
    ck3.C('C1', 'c', '0', 1e-8)
    ck3.R('R2', 'c', '0', 1e6)
    sim3 = P.Simulator(ck3, T, {'g': 1})
    sim3.add_trigger('tr', 'C1.v', 'g', 0, direction=1, const=-5.0)
    ck3.R('Rextra', 'c', '0', 1e6)
    r, e = attempt(sim3.transient, 5e-5)
    n_tr = len([ev for ev in r.events if ev['kind'] == 'state']) if r is not None else 0
    true('m3 trigger after adding an element still fires', n_tr > 0,
         e or '%d state events' % n_tr)
    if r is not None:
        # closed form: v_C = V R'/(Rs+R') (1 - exp(-t/tau)), Rs = R1 + r_on(S1) = 101 Ohm,
        # R' = 1M || 1M, tau = C (Rs || R'); trigger at 5 V
        Rp, Rs = 0.5e6, 101.0
        vinf = 10.0 * Rp / (Rs + Rp)
        tau = 1e-8 * (Rs * Rp / (Rs + Rp))
        t_ex = -tau * math.log(1 - 5.0 / vinf)
        ts = [ev['t'] for ev in r.events if ev['kind'] == 'state']
        check('m3 trigger time vs closed form', ts[0], t_ex, atol=1e-14)


def main():
    t0 = time.perf_counter()
    sel = sys.argv[1:]
    for nm, fn in (('c1', c1_zero_start), ('c2', c2_bands), ('c3', c3_scaling),
                   ('c4', c4_globalization), ('c5', c5_slow_states), ('c6', c6_grazing),
                   ('c7', c7_pwl_coss), ('m1', m1_short_excursions), ('m1acc', m1_accuracy),
                   ('m2', m2_floor), ('m3', m3_api)):
        if sel and nm not in sel:
            continue
        fn()
    bad = [n for n, ok in CHECKS if not ok]
    print('\ntotal %.1f s' % (time.perf_counter() - t0))
    for n in bad:
        print('   FAILED: ' + n)
    print('-- %d checks, %d failed, %d skipped' % (len(CHECKS), len(bad), len(SKIPPED)))
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
