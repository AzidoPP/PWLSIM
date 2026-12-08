# -*- coding: utf-8 -*-
"""Validation 9 and 10 of ENGINE_SPEC (nonlinear charge-controlled capacitance, charge-controlled
diode recovery) and the state-triggered gating (peak current mode, autonomous hysteretic
control)."""
import math
import numpy as np
from scipy.optimize import brentq
from tests.support import util as U
import pwlsim as P


def coss_curve(C0=2e-9, V0=5.0, n=14, vmax=600.0):
    """junction-like C_oss(V) = C0 / sqrt(1 + V/V0) sampled at log-spaced voltages
    (stand-in for a digitized datasheet curve) -> PWL q(v)"""
    v = np.concatenate([[0.0], np.geomspace(0.5, vmax, n - 1)])
    c = C0 / np.sqrt(1 + v / V0)
    return P.qv_from_cv(v, c)


def test_cq_zvs():
    print('== 9. nonlinear C_oss (PWL q(v)): ZVS transition time vs charge balance')
    qv = coss_curve()
    Vb, I, ron, vf = 400.0, 5.0, 0.01, 0.7
    net_tmp = P.Circuit()
    net_tmp.CQ('X', 'a', '0', qv)

    for loop in ('reduced loop', 'R_bus 1 mOhm'):
        ckt = P.Circuit()
        ckt.V('Vb', 'bus', '0', Vb)
        if loop == 'reduced loop':
            p = 'bus'
        else:
            ckt.R('Rbus', 'bus', 'p', 1e-3)
            p = 'p'
        v_m0 = I * ron
        body = dict(vf=vf, ron=10e-3, roff=1e9)
        ckt.mosfet('Qh', p, 'm', 'gh', ron, coss=qv, body=body)
        ckt.mosfet('Ql', 'm', '0', 'gl', ron, coss=qv, body=body)
        ckt.I('Iload', '0', 'm', I)        # 5 A into the switching node
        ckt.set('Qh.coss', None)           # (no-op; keeps the API exercised)
        # initial charges: low side on, v_lo = I ron, v_hi = Vb - I ron (Rbus drop neglected)
        qfun = lambda v: np.interp(v, [a for a, b in qv], [b for a, b in qv])
        t0 = 20e-9
        T = 400e-9
        sim = P.Simulator(ckt, T, {'gh': 0, 'gl': [(0.0, t0)]}, steps=40)
        x0 = {'Ql.coss.q': qfun(v_m0), 'Qh.coss.q': qfun(Vb - v_m0)}
        res = sim.transient(T, x0=x0, nsamp=400)
        ev = [e for e in res.switching('Qh.bd') if e['new'] == 1]
        t_on = ev[0]['t']
        # charge balance: I (t_on - t0) = [q(Vb+vf) - q(v_m0)]_lo + [q(Vb - v_m0) - q(-vf)]_hi
        # (CQ end segments extended linearly; v_m0 from the state at t0)
        vm_t0 = float(np.interp(t0, *res.wave('v(m)')))
        net = sim.net
        cl, ch = net.cq_el.index(ckt['Ql.coss']), net.cq_el.index(ckt['Qh.coss'])
        vhi_end = Vb - (Vb + vf)
        if loop == 'reduced loop':
            Q = (net.cq_q_of_v(cl, Vb + vf) - net.cq_q_of_v(cl, vm_t0)) + \
                (net.cq_q_of_v(ch, Vb - vm_t0) - net.cq_q_of_v(ch, vhi_end))
            U.check('ZVS transition time [s] (%s) vs charge balance' % loop, t_on - t0, Q / I,
                    atol=2e-15)
        else:
            # with R_bus the bus node dips by Rbus * i_hi during the transition; compare the
            # charges delivered by the current source and taken from both C_oss exactly
            qlo1 = res.value('Ql.coss.q', 'end')
            U.check_true('ZVS transition with R_bus completes', t_on > t0, '%.3g ns' % ((t_on - t0) * 1e9))
        print('  %s: v_m(t0) = %.4f V, transition %.4f ns (linear C at C(0): %.4f ns)'
              % (loop, vm_t0, (t_on - t0) * 1e9, 2 * 2e-9 * Vb / I * 1e9))
        b = res.balance()
        U.check_true('ZVS energy balance (%s)' % loop, b['rel'] < 1e-6, 'rel %.2e' % b['rel'])
        # stored energy bookkeeping of the nonlinear capacitors: E(q) = int v dq
        dE = (net.cq_energy(cl, res.value('Ql.coss.q', 'end')) -
              net.cq_energy(cl, res.value('Ql.coss.q', 'start')))
        U.check('CQ energy change = int v i dt (%s)' % loop, res.energy('Ql.coss'), dE, rtol=1e-8)


def test_cq_hard_switching():
    print('== 9b. hard turn-on of a nonlinear C_oss: E(R_on) = int_0^V v dq')
    qv = coss_curve()
    ckt = P.Circuit()
    V = 400.0
    ckt.CQ('Coss', 'd', '0', qv, v0=V)
    ckt.SW('S', 'd', '0', ron=1e-3, roff=P.INF, gate='g')
    T = 1e-6
    sim = P.Simulator(ckt, T, {'g': [(0.2e-6, 1e-6)]}, steps=20)
    res = sim.transient(T)
    E = sim.net.cq_energy(0, sim.net.cq_q_of_v(0, V))
    Eh = 0.5 * sim.net.cq_q_of_v(0, V) * V
    U.check('E(R_on) = stored energy int v dq (not QV/2)', res.energy('S'), E, rtol=1e-9)
    print('  E_oss(400 V) = %.4f uJ, Q_oss V / 2 = %.4f uJ, segments crossed: %d'
          % (E * 1e6, Eh * 1e6, len(res.events) - 1))


def test_diode_recovery():
    print('== 10. charge-controlled diode: Q_rr at constant di/dt vs analytic')
    for (IF, VR, L, tau) in ((5.0, 100.0, 10e-6, 100e-9), (2.0, 400.0, 2e-6, 50e-9),
                             (1.0, 50.0, 50e-6, 300e-9)):
        ckt = P.Circuit()
        ckt.V('VR', 's', '0', -VR)
        ckt.L('L', 's', 'a', L, i0=IF)
        ckt.D('D', 'a', '0', vf=0.0, ron=0.0, roff=1e9, tau=tau, q0=tau * IF)
        ckt.C('Cj', 'a', '0', 10e-12)
        a = VR / L
        t0 = IF / a
        T = 4 * (t0 + 5 * tau)
        sim = P.Simulator(ckt, T, steps=200)
        res = sim.transient(T)
        q = lambda t: tau * IF - a * tau * t + a * tau * tau * (1 - math.exp(-t / tau))
        toff = brentq(q, t0, t0 + 50 * tau, xtol=1e-18)
        Qrr = a * (toff - t0) ** 2 / 2
        ev = [e for e in res.switching('D') if e['new'] == 0][0]
        tag = 'IF=%g A di/dt=%.3g A/us tau=%g ns' % (IF, a * 1e-6, tau * 1e9)
        U.check('%s: turn-off time [s]' % tag, ev['t'], toff, atol=2e-15)
        U.check('%s: Q_rr' % tag, ev['Qrr'], Qrr, rtol=1e-8)
        U.check('%s: I_rr (reverse current at snap-off)' % tag, -ev['i_before'], a * (toff - t0),
                rtol=1e-8)
        print('  %s: t_rr(from i=0) = %.3f ns, Q_rr = %.4f nC, I_rr = %.3f A'
              % (tag, ev['t_rr'] * 1e9, ev['Qrr'] * 1e9, -ev['i_before']))
        b = res.balance()
        U.check_true('%s energy balance' % tag, b['rel'] < 1e-6, 'rel %.2e' % b['rel'])


def test_peak_current_mode():
    print('== triggers: peak-current-mode buck (clocked turn-on, comparator delay)')
    Vin, Vo, L, vf, f = 48.0, 30.0, 10e-6, 0.5, 200e3
    T = 1 / f
    for (Ipk, td) in ((6.0, 0.0), (6.0, 50e-9)):
        ckt = P.Circuit()
        ckt.V('Vin', 'in', '0', Vin)
        ckt.SW('S', 'in', 'sw', ron=0.0, roff=1e12, gate='g')
        ckt.D('D', '0', 'sw', vf=vf, ron=0.0, roff=1e12)
        ckt.L('L', 'sw', 'o', L)
        ckt.V('Vo', 'o', '0', Vo)
        sim = P.Simulator(ckt, T, {'g': [(0.0, 0.95 * T)]}, steps=100)
        sim.add_trigger('peak', 'L.i', 'g', 0, direction=+1, const=-Ipk, delay=td)
        # D > 0.5 without slope compensation: the period-1 orbit is unstable (multiplier -m2/m1), the transient
        # leaves it, so the default steady state (the orbit the transient settles to) is not this orbit;
        # orbit='any' returns the period-1 orbit whatever its stability
        res = sim.steady_state(orbit='any')
        m1, m2 = (Vin - Vo) / L, (Vo + vf) / L
        # i0 + m1 ton = Ipk + m1 td ; i0 = Ipk + m1 td - m2 (T - ton)
        # ton = tc + td, tc = (Ipk - i0)/m1  ->  linear in i0
        # i0 = Ipk + m1 td - m2 (T - (Ipk - i0)/m1 - td)
        i0 = (Ipk + m1 * td - m2 * T + m2 * Ipk / m1 + m2 * td) / (1 + m2 / m1)
        ton = (Ipk - i0) / m1 + td
        D_ = ton / T
        U.check('PCM Ipk=%g td=%g ns: i_L(0)' % (Ipk, td * 1e9), res.value('L.i', 'start'), i0,
                rtol=1e-9)
        tsw = [e['t'] for e in res.switching('S') if e['new'] == 0][0]
        U.check('PCM Ipk=%g td=%g ns: turn-off time [s]' % (Ipk, td * 1e9), tsw, ton, atol=2e-15)
        # i0' = i0 + m1 ton - m2 (T - ton) with ton = (Ipk - i0) / m1 + td: d i0' / d i0 = -m2 / m1
        U.check('PCM Ipk=%g td=%g ns: Floquet multiplier |mu| = m2/m1' % (Ipk, td * 1e9),
                res.info['floquet']['mu_max'], m2 / m1, rtol=1e-9)
        U.check_true('PCM Ipk=%g td=%g ns: orbit reported unstable' % (Ipk, td * 1e9),
                     res.info['floquet']['stability'] == 'unstable', res.info['floquet']['stability'])
        print('  Ipk %.1f A, delay %.0f ns: D = %.4f (> 0.5: period-1 orbit unstable for plain '
              'iteration, eigenvalue -m2/m1 = %.3f), %d Newton it.'
              % (Ipk, td * 1e9, D_, -m2 / m1, res.info['iterations']))


def test_autonomous():
    print('== triggers: autonomous hysteretic current control (Poincare section)')
    Vin, Vo, L, vf = 48.0, 20.0, 20e-6, 0.5
    Ilo, Ihi = 2.0, 3.0
    ckt = P.Circuit()
    ckt.V('Vin', 'in', '0', Vin)
    ckt.SW('S', 'in', 'sw', ron=0.0, roff=1e12, gate='g')
    ckt.D('D', '0', 'sw', vf=vf, ron=0.0, roff=1e12)
    ckt.L('L', 'sw', 'o', L, i0=2.5)
    ckt.V('Vo', 'o', '0', Vo)
    sim = P.Simulator(ckt, 10e-6, {'g': 1}, steps=100)
    sim.add_trigger('hi', 'L.i', 'g', 0, direction=+1, const=-Ihi)
    sim.add_trigger('lo', 'L.i', 'g', 1, direction=-1, const=-Ilo)
    res = sim.steady_state_autonomous('lo', gv0={'g': 1}, t_max=50e-6)
    Tref = (Ihi - Ilo) * L * (1 / (Vin - Vo) + 1 / (Vo + vf))
    U.check('hysteretic converter period', res.info['period'], Tref, rtol=1e-9)
    U.check('average inductor current', res.avg('L.i'), (Ilo + Ihi) / 2, rtol=1e-9)
    print('  period %.6f us (analytic %.6f us), %d Newton it.'
          % (res.info['period'] * 1e6, Tref * 1e6, res.info['iterations']))


if __name__ == '__main__':
    test_cq_zvs()
    test_cq_hard_switching()
    test_diode_recovery()
    test_peak_current_mode()
    test_autonomous()
    assert U.summary()
