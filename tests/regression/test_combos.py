# -*- coding: utf-8 -*-
"""Feature combinations of converter circuits: nonlinear Coss in the full LCC, diode
reverse recovery inside a periodic steady state, coupled inductors (K) vs T-model (XF + L),
three-winding transformer (push-pull), long transient from the steady state."""
import math
import numpy as np
from tests.support import util as U
from tests.support import circuits as CC
from tests.support import internals
import pwlsim as P
from .test_devices import coss_curve


def test_lcc_nonlinear_coss():
    print('== FB LCC with PWL C_oss(V) on all four switches')
    ckt, gates, T, q = CC.lcc_fb(coss_qv=coss_curve(C0=2e-9, V0=5.0, vmax=100.0))
    sim = P.Simulator(ckt, T, gates, steps=200)
    with U.Timer() as tm:
        res = sim.steady_state()
    b = res.balance()
    print('  %d Newton it., %d events/period, %d configs, %.3f s, P_out %.2f W'
          % (res.info['iterations'], res.info['events_per_period'], sim.configuration_count(), tm.dt,
             res.power('Vo')))
    U.check_true('nonlinear-Coss LCC energy balance', b['rel'] < 1e-6, 'rel %.2e' % b['rel'])
    on = [e for e in res.switching('Q1') if e['new'] == 1][0]
    U.check_true('Q1 turns on with its body diode conducting (ZVS)', on['v_before'] < 0,
                 'v_ds = %.3f V' % on['v_before'])
    # stored energy bookkeeping of the CQ elements over a period: int v i = 0 at steady state
    for nm in ('Q1.coss', 'Q2.coss'):
        U.check('%s: int v i dt over a period / E_oss(V_in)' % nm, res.energy(nm) /
                sim.net.cq_energy(sim.net.cq_el.index(ckt[nm]), sim.net.cq_q_of_v(
                    sim.net.cq_el.index(ckt[nm]), q['Vin'])), 0.0, atol=1e-6)


def test_recovery_in_pss():
    print('== synchronous buck, hard turn-on into a recovering Si body diode (charge control)')
    Vin, Vo, L, f, dead = 48.0, 12.0, 10e-6, 200e3, 50e-9
    T = 1 / f
    ckt = P.Circuit()
    ckt.V('Vin', 'pin', '0', Vin)
    ckt.R('Rbus', 'pin', 'p', 5e-3)
    ckt.L('Lloop', 'p', 'p2', 5e-9)            # commutation loop inductance limits di/dt
    ckt.mosfet('Qh', 'p2', 'sw', 'gh', 10e-3, coss=200e-12, body=dict(vf=0.7, ron=10e-3, roff=1e8))
    ckt.mosfet('Ql', 'sw', '0', 'gl', 10e-3, coss=200e-12,
               body=dict(vf=0.7, ron=10e-3, roff=1e8, tau=60e-9))
    ckt.L('L', 'sw', 'o', L)
    ckt.V('Vo', 'o', '0', Vo)
    sim = P.Simulator(ckt, T, P.halfbridge(T, duty=0.25, dead=dead, names=('gh', 'gl')), steps=200)
    with U.Timer() as tm:
        res = sim.steady_state()
    b = res.balance()
    ev = [e for e in res.switching('Ql.bd') if e['new'] == 0 and e.get('Qrr', 0) > 0]
    print('  %d Newton it. (%d Picard, %d PTC), %d events/period, %.3f s'
          % (res.info['iterations'], res.info['picard_steps'], res.info['ptc_steps'],
             res.info['events_per_period'], tm.dt))
    U.check_true('recovery: steady state converged', res.info['residual'] <= 1e-9,
                 'residual %.1e' % res.info['residual'])
    U.check_true('recovery: Q_rr reported at the body-diode snap-off', len(ev) == 1,
                 'Q_rr = %.3f nC, t_rr = %.2f ns, I_rr = %.2f A'
                 % (ev[0]['Qrr'] * 1e9, ev[0]['t_rr'] * 1e9, -ev[0]['i_before']) if ev else 'none')
    zero, = [e['t'] for e in res.events if ('diode current zero (recovering)', 'Ql.bd') in e['triggered']]
    snap, = [e for e in res.switching('Ql.bd') if e['new'] == 0]
    U.check('recovery: duration from current reversal to snap-off', snap['t_rr'], snap['t'] - zero, atol=math.ulp(T))
    # q' = i - q/tau. Between current reversal and snap-off, q decreases
    # monotonically from q_peak to zero.
    t, charge = res.wave('Ql.bd.q')
    q_peak = charge[np.argmin(abs(t - zero))]
    U.check_true('recovery: extracted charge within recombination bounds',
                 q_peak * (1 - snap['t_rr'] / 60e-9) <= snap['Qrr'] <= q_peak)
    U.check_true('recovery: energy balance', b['rel'] < 1e-6, 'rel %.2e' % b['rel'])
    # forward stored charge just before the hard turn-on ~ tau * I_L(dead-time current)
    print('  losses [W]: %s' % {k: round(v, 4) for k, v in res.losses().items() if abs(v) > 1e-4})


def test_k_vs_tmodel():
    print('== coupled inductors (K) vs T-model (L_k1, L_m, ideal XF, L_k2): identical results')
    Lk1, Lm, Lk2, N1, N2 = 2e-6, 200e-6, 50e-6, 4.0, 10.0
    n = N2 / N1
    T = 1 / 100e3

    def base(ckt):
        ckt.V('Vin', 'p', '0', 50.0)
        ckt.SW('S1', 'p', 'a', 0.02, 1e6, 'g1')
        ckt.SW('S2', 'a', '0', 0.02, 1e6, 'g2')
        ckt.C('Cb', 'a', 'a1', 1e-6)
        ckt.R('Rp', 'a1', 'p1', 0.05)
        ckt.R('Rl', 's1', 's2', 30.0)
        ckt.C('Co', 's1', 's2', 47e-9)
        ckt.R('Rref', 's2', '0', 1e6)

    c1 = P.Circuit()
    base(c1)
    c1.L('Lk1', 'p1', 'pm', Lk1)
    c1.L('Lm', 'pm', '0', Lm)
    c1.XF('T', [('pm', '0', N1), ('x1', 's2', N2)])
    c1.L('Lk2', 'x1', 's1', Lk2)
    c2 = P.Circuit()
    base(c2)
    c2.L('L1', 'p1', '0', Lk1 + Lm)
    c2.L('L2', 's1', 's2', Lk2 + Lm * n * n)
    M = Lm * n
    c2.K('K12', ['L1', 'L2'], [[Lk1 + Lm, -M], [-M, Lk2 + Lm * n * n]])
    out = []
    for ckt in (c1, c2):
        sim = P.Simulator(ckt, T, P.halfbridge(T, dead=0.0), steps=200)
        out.append(sim.steady_state())
    r1, r2 = out
    U.check('K vs T-model: P(Rl)', r2.power('Rl'), r1.power('Rl'), rtol=1e-9)
    U.check('K vs T-model: primary current rms', r2.rms('L1.i'), r1.rms('Lk1.i'), rtol=1e-9)
    U.check('K vs T-model: secondary current rms', r2.rms('L2.i'), r1.rms('Lk2.i'), rtol=1e-9)
    U.check('K vs T-model: output voltage avg (= 0, ac coupled) rms', r2.rms('Co.v'),
            r1.rms('Co.v'), rtol=1e-9)
    for r in out:
        b = r.balance()
        U.check_true('K / T-model energy balance', b['rel'] < 1e-6, 'rel %.2e' % b['rel'])


def test_pushpull_three_winding():
    print('== push-pull with a centre-tapped primary (three-winding ideal transformer)')
    T = 1 / 50e3
    ckt = P.Circuit()
    ckt.V('Vin', 'ct', '0', 24.0)
    ckt.L('Lk1', 'ct', 'c1', 0.5e-6)
    ckt.L('Lk2', 'ct', 'c2', 0.5e-6)
    ckt.XF('T', [('c1', 'd1', 5.0), ('d2', 'c2', 5.0), ('s1', 's2', 50.0)])
    ckt.L('Lm', 'c1', 'd1', 2e-3)
    ckt.mosfet('Q1', 'd1', '0', 'g1', 20e-3, coss=500e-12, body=dict(vf=0.8, ron=20e-3, roff=1e7))
    ckt.mosfet('Q2', 'd2', '0', 'g2', 20e-3, coss=500e-12, body=dict(vf=0.8, ron=20e-3, roff=1e7))
    for nm, a, k in (('D1', 's1', 'op'), ('D2', 's2', 'op'), ('D3', '0', 's1'), ('D4', '0', 's2')):
        ckt.D(nm, a, k, 1.0, 0.5, 1e9)
        ckt.C('Cj' + nm[1], a, k, 20e-12)
    ckt.L('Lf', 'op', 'o', 200e-6)
    ckt.C('Co', 'o', '0', 10e-6, v0=200.0)
    ckt.R('Rl', 'o', '0', 400.0)
    sim = P.Simulator(ckt, T, P.pushpull(T, duty=0.45), steps=200)
    with U.Timer() as tm:
        res = sim.steady_state()
    b = res.balance()
    print('  %d it., %d events/period, %.3f s: V_o = %.3f V, P_o = %.2f W, eta = %.4f'
          % (res.info['iterations'], res.info['events_per_period'], tm.dt, res.avg('Co.v'),
             res.power('Rl'), res.power('Rl') / -res.power('Vin')))
    U.check_true('push-pull energy balance', b['rel'] < 1e-6, 'rel %.2e' % b['rel'])
    U.check('ideal transformer lossless: int sum v_k i_k dt / int |p_in| dt',
            res.energy('T') / -res.energy('Vin'), 0.0, atol=1e-9)
    # ampere-turn balance N1 i1 + N2 i2 + N3 i3 = 0 at all samples
    t, at = res.wave('5*T.w0.i + 5*T.w1.i + 50*T.w2.i')
    t, i1 = res.wave('T.w0.i')
    U.check('ampere-turn balance max |sum N i| / max |N1 i1|', np.abs(at).max() /
            (5 * np.abs(i1).max()), 0.0, atol=1e-12)


def test_long_transient():
    print('== 200 periods of transient from the steady state stay periodic (LCC)')
    ckt, gates, T, q = CC.lcc_fb()
    sim = P.Simulator(ckt, T, gates, steps=200)
    res = sim.steady_state()
    with U.Timer() as tm:
        tr = sim.transient(200 * T, x0=res.x0, key0=res.key_start, record=False)
    dx = np.max(np.abs(tr['x'] - res.x0) / np.maximum(np.abs(internals.state_maximum(sim)), 1e-3))
    print('  200 periods in %.2f s (%.1f ms/period)' % (tm.dt, tm.dt / 200 * 1e3))
    U.check('state after 200 periods vs PSS (max rel.)', dx, 0.0, atol=1e-8)


if __name__ == '__main__':
    test_lcc_nonlinear_coss()
    test_recovery_in_pss()
    test_k_vs_tmodel()
    test_pushpull_three_winding()
    test_long_transient()
    assert U.summary()
