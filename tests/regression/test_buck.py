# -*- coding: utf-8 -*-
"""Validation 2 of ENGINE_SPEC: buck converter, CCM and DCM, averages / ripple / losses vs
analytic solutions including R_on, inductor resistance, diode V_F and r_d.

(a) voltage-sink output: the inductor current is piecewise exponential; closed-form periodic
    solution (CCM) and diode-turn-off time (DCM).
(b) RC load (CCM): two-state periodic solution and exact integrals from 50-digit mpmath matrix
    exponentials of the hand-derived state equations (independent of the engine's MNA)."""
import math
import numpy as np
import mpmath as mp
from tests.support import util as U
import pwlsim as P

Vin, L, RL, ron, vf, rd, f, D = 48.0, 20e-6, 0.05, 0.02, 0.6, 0.03, 100e3, 0.3
T = 1.0 / f


def buck(load):
    ckt = P.Circuit('buck')
    ckt.V('Vin', 'in', '0', Vin)
    ckt.SW('S1', 'in', 'sw', ron=ron, roff=1e15, gate='g')
    ckt.D('D1', '0', 'sw', vf=vf, ron=rd, roff=1e15)
    ckt.L('L1', 'sw', 'x', L)
    ckt.R('RL', 'x', 'o', RL)
    if load[0] == 'V':
        ckt.V('Vo', 'o', '0', load[1])
    else:
        ckt.C('Co', 'o', '0', load[1])
        ckt.R('Rload', 'o', '0', load[2])
    return ckt


def vsink_analytic(Vo):
    t1, t2 = D * T, (1 - D) * T
    tau1, ii1 = L / (ron + RL), (Vin - Vo) / (ron + RL)
    tau2, ii2 = L / (rd + RL), -(vf + Vo) / (rd + RL)
    a1, a2 = math.exp(-t1 / tau1), math.exp(-t2 / tau2)

    def seg(i0, ii, tau, t):
        """int i dt and int i^2 dt for i = ii + (i0 - ii) e^{-s/tau}, s in [0, t]"""
        e = math.exp(-t / tau)
        q = i0 - ii
        I1 = ii * t + q * tau * (1 - e)
        I2 = ii * ii * t + 2 * ii * q * tau * (1 - e) + q * q * tau / 2 * (1 - e * e)
        return I1, I2

    i0 = (ii2 * (1 - a2) + a2 * ii1 * (1 - a1)) / (1 - a1 * a2)
    if i0 > 0:
        i1 = ii1 + (i0 - ii1) * a1
        A1, A2 = seg(i0, ii1, tau1, t1)
        B1, B2 = seg(i1, ii2, tau2, t2)
        return dict(mode='CCM', i0=i0, i1=i1, iL=(A1 + B1) / T, iin=A1 / T,
                    Psw=ron * A2 / T, Pd=(vf * B1 + rd * B2) / T, PRL=RL * (A2 + B2) / T)
    i1 = ii1 * (1 - a1)
    tz = tau2 * math.log((i1 - ii2) / (-ii2))
    A1, A2 = seg(0.0, ii1, tau1, t1)
    B1, B2 = seg(i1, ii2, tau2, tz)
    return dict(mode='DCM', i0=0.0, i1=i1, tz=t1 + tz, iL=(A1 + B1) / T, iin=A1 / T,
                Psw=ron * A2 / T, Pd=(vf * B1 + rd * B2) / T, PRL=RL * (A2 + B2) / T)


def test_vsink():
    print('== buck with voltage-sink output vs closed-form exponential solution')
    for Vo in (12.0, 13.5, 14.2, 20.0, 30.0):
        an = vsink_analytic(Vo)
        sim = P.Simulator(buck(('V', Vo)), T, {'g': [(0.0, D * T)]}, steps=200)
        res = sim.steady_state()
        tag = 'Vo=%4.1f %s' % (Vo, an['mode'])
        # off-state leakage of the 1e15-Ohm devices is included in the engine but not in the
        # closed form: (Vin + Vo) / 1e15 ~ 6e-14 A -> below the tolerances
        U.check('%s avg i_L' % tag, res.avg('L1.i'), an['iL'], rtol=1e-9)
        U.check('%s avg input current' % tag, res.avg('S1.i'), an['iin'], rtol=1e-9)
        U.check('%s i_L at turn-on (min)' % tag, res.value('L1.i', 'start'), an['i0'],
                atol=1e-8, rtol=1e-9)
        ev = res.switching('S1')
        imax = [e['i_before'] for e in ev if e['new'] == 0][0]
        U.check('%s i_L at turn-off (max)' % tag, imax, an['i1'], rtol=1e-9)
        U.check('%s switch conduction loss ron int i^2' % tag, res.power('S1'), an['Psw'],
                rtol=1e-8)
        U.check('%s diode loss vf int i + rd int i^2' % tag, res.power('D1'), an['Pd'], rtol=1e-8)
        U.check('%s inductor resistance loss' % tag, res.power('RL'), an['PRL'], rtol=1e-9)
        if an['mode'] == 'DCM':
            tz = [e['t'] for e in res.switching('D1') if e['new'] == 0][0]
            U.check('%s diode turn-off time [s]' % tag, tz, an['tz'], atol=2e-14)
        b = res.balance()
        U.check_true('%s energy balance' % tag, b['rel'] < 1e-6, 'rel %.2e' % b['rel'])


def test_rc_load():
    print('== buck with RC load (CCM) vs 50-digit mpmath solution of the hand-derived equations')
    mp.mp.dps = 50
    for (Co, Rl) in ((47e-6, 2.0), (2e-6, 4.0)):
        sim = P.Simulator(buck(('C', Co, Rl)), T, {'g': [(0.0, D * T)]}, steps=200)
        res = sim.steady_state()
        # x = [iL, vC]; on: L i' = Vin - (ron+RL) i - v ; off: L i' = -vf - (rd+RL) i - v
        # C v' = i - v/Rl.  Augmented z = [iL, vC, 1, int iL, int vC] for the averages.
        def Mon(on):
            r = (ron + RL) if on else (rd + RL)
            e = Vin if on else -vf
            M = mp.zeros(5, 5)
            M[0, 0] = -r / L; M[0, 1] = -1 / mp.mpf(L); M[0, 2] = e / L
            M[1, 0] = 1 / mp.mpf(Co); M[1, 1] = -1 / (mp.mpf(Co) * Rl)
            M[3, 0] = 1; M[4, 1] = 1
            return M
        E1 = mp.expm(Mon(True) * (D * T))
        E2 = mp.expm(Mon(False) * ((1 - D) * T))
        Ph = E2 * E1
        # periodic: x0 = Ph[:2,:2] x0 + Ph[:2,2]
        A = mp.matrix([[1 - Ph[0, 0], -Ph[0, 1]], [-Ph[1, 0], 1 - Ph[1, 1]]])
        bb = mp.matrix([Ph[0, 2], Ph[1, 2]])
        x0 = mp.lu_solve(A, bb)
        z0 = mp.matrix([x0[0], x0[1], 1, 0, 0])
        z1 = E1 * z0
        z2 = E2 * mp.matrix([z1[0], z1[1], 1, z1[3], z1[4]])
        iL_avg = float(z2[3] / T)
        vC_avg = float(z2[4] / T)
        tag = 'Co=%.0e Rl=%.0f' % (Co, Rl)
        U.check('%s avg i_L' % tag, res.avg('L1.i'), iL_avg, rtol=1e-9)
        U.check('%s avg v_o' % tag, res.avg('Co.v'), vC_avg, rtol=1e-9)
        U.check('%s v_o at t=0' % tag, res.value('Co.v', 'start'), float(x0[1]), rtol=1e-9)
        U.check('%s i_L at t=0 (min)' % tag, res.value('L1.i', 'start'), float(x0[0]), rtol=1e-9)
        U.check('%s i_L at turn-off (max)' % tag,
                [e['i_before'] for e in res.switching('S1') if e['new'] == 0][0], float(z1[0]),
                rtol=1e-9)
        # ripple of v_o: dense mpmath sampling of the exact solution vs engine samples
        ts = np.linspace(0, T, 401)[:-1]
        tv, vv = res.samples('Co.v')
        ref = []
        for t in tv:
            if t < D * T:
                z = mp.expm(Mon(True) * t) * z0
            else:
                z = mp.expm(Mon(False) * (t - D * T)) * mp.matrix([z1[0], z1[1], 1, 0, 0])
            ref.append(float(z[1]))
        ref = np.array(ref)
        U.check('%s v_o samples max deviation / v_o' % tag, np.abs(vv - ref).max() / vC_avg, 0.0,
                atol=1e-10)
        U.check('%s v_o ripple p-p (samples)' % tag, vv.max() - vv.min(), ref.max() - ref.min(),
                rtol=1e-7)
        b = res.balance()
        U.check_true('%s energy balance' % tag, b['rel'] < 1e-6, 'rel %.2e' % b['rel'])
        print('  %s: V_o = %.5f V, ripple %.4f mV p-p, eta = %.4f %%, %d Newton it.'
              % (tag, vC_avg, 1e3 * (ref.max() - ref.min()), 100 * res.power('Rload') /
                 (-res.power('Vin')), res.info['iterations']))


if __name__ == '__main__':
    test_vsink()
    test_rc_load()
    assert U.summary()
