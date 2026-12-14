# -*- coding: utf-8 -*-
"""pwlsim -- charge-controlled (tau) body diode under hard commutation in the standard MOSFET + C_oss cell.

A hard turn-on into a recovering body diode pins the low-side C_oss to the diode voltage through a mOhm path (the
recovering diode carries kA); the C_oss then relaxes within ~1 ps through its PWL q(v) table, whose geometric
breakpoints are crossed a few fs apart (40 fs = 4 tol_t at T = 10 us): a monotone cascade through distinct
configurations.  The chattering guard counts only re-entries of a configuration visited at the same instant
(cycling), with a separate cascade cap (max_cascade).

References (independent of the engine): with a current-source load, R_bus = 0 and r_off = inf every
interval of the commutation is a first-order linear ODE in the switching-node voltage v_x,
C_tot(v_x) dv_x/dt = alpha - beta v_x, with C_tot = C1(V_in - v_x) + C2(v_x) constant between the
breakpoints of either q(v) table -> piecewise exponential v_x, closed-form breakpoint times, closed-
form stored charge dq/dt = i_D - q/tau (two exponentials per segment), closed-form element energies.
Evaluated with mpmath (40 digits); the snap-off q = 0 by root finding on the closed form.
  R1  linear C_oss (1 nF), tau = 50 ns, 20 A
  R2  PWL C_oss with 121 breakpoints (junction law C0/sqrt(1 + v/V0), geometric 0.06..60 V) -- every breakpoint crossing is checked implicitly through
      the snap-off time, Q_rr and the energies
  R3  a steady state (synchronous buck, PWL C_oss, tau body diodes, R_bus = 0,
      r_on = r_d = 1 mOhm) and a phase-shifted full bridge at large shift (lagging-leg hard
      commutation of tau body diodes): converge, energy balance, complementarity audit, Q_rr bounds.
"""
from tests.support.numeric import finite_max
import math
import time
import numpy as np
import mpmath as mp
from tests.support import util as U
import pwlsim as P

mp.mp.dps = 40


def pwl_qv(C0=10e-9, V0=2.0, n=120, vmin=0.06, vmax=60.0):
    """q(v) = 2 C0 V0 (sqrt(1 + v/V0) - 1) at 0 and n geometric breakpoints (exact at the points)"""
    v = np.concatenate([[0.0], np.geomspace(vmin, vmax, n)])
    q = 2 * C0 * V0 * (np.sqrt(1 + v / V0) - 1)
    return [(float(a), float(b)) for a, b in zip(v, q)]


class Cap(object):
    """PWL q(v) table in mpmath: segment capacitances, end segments extended"""

    def __init__(self, qv):
        self.v = [mp.mpf(a) for a, b in qv]
        self.q = [mp.mpf(b) for a, b in qv]
        self.C = [(self.q[k + 1] - self.q[k]) / (self.v[k + 1] - self.v[k]) for k in range(len(qv) - 1)]

    def seg(self, v, direction):
        """segment index for voltage v, moving in 'direction' (+1 / -1) at a breakpoint"""
        K = len(self.v)
        for k in range(K - 1):
            lo = self.v[k] if k > 0 else -mp.inf
            hi = self.v[k + 1] if k < K - 2 else mp.inf
            if (lo < v < hi) or (v == lo and direction > 0) or (v == hi and direction < 0):
                return k
        raise ValueError('no segment')

    def bps(self):
        return self.v[1:-1]        # interior breakpoints (end segments extended)


def reference(Vin, IL, r1, r2, rd, vf, tau, cap1, cap2, ta, tb, tend):
    """closed-form commutation: phase 0 [0, ta) low-side channel on; 1 [ta, t_on) dead time, diode
    off (linear ramp); 2 [t_on, tb) diode on; 3 [tb, t_off) Q1 on + recovering diode; 4 [t_off, tend)
    Q1 on, diode off.  In every segment (constant C_tot) v_x = v_inf + A0 exp(-s/ts) and the diode
    current i_D = c0 + c1 exp(-s/ts).  Returns event times, Q_rr, I_rr and the element energies."""
    Vin, IL, r1, r2, rd, vf, tau = map(mp.mpf, (Vin, IL, r1, r2, rd, vf, tau))
    E = dict(Q1=mp.mpf(0), Q2=mp.mpf(0), D2=mp.mpf(0))
    out = dict(Qrr=mp.mpf(0))
    E['Q2'] += r2 * IL ** 2 * mp.mpf(ta)           # phase 0: v_x = -I_L r2

    def ctot(vx, d):
        return cap1.C[cap1.seg(Vin - vx, -d)] + cap2.C[cap2.seg(vx, d)]

    def next_bp(vx, vend, d):
        cands = [b for b in cap2.bps()] + [Vin - b for b in cap1.bps()]
        cands = [c for c in cands if (c - vx) * d > 0 and (vend - c) * d > 0]
        if not cands:
            return None
        return min(cands) if d > 0 else max(cands)

    def il(a, b, ts, s):                           # int_0^s (a + b e^{-u/ts}) du
        return a * s + b * ts * (1 - mp.exp(-s / ts))

    def iq(a, b, ts, s):                           # int_0^s (a + b e^{-u/ts})^2 du
        return a * a * s + 2 * a * b * ts * (1 - mp.exp(-s / ts)) +             b * b * ts / 2 * (1 - mp.exp(-2 * s / ts))

    def phase(vx, q, t, alpha, beta, q1_on, diode, stop, t_stop=None, track_rr=False):
        """C_tot dv/dt = alpha - beta v_x; diode: (gam, delt) with i_D = gam - delt v_x, or None;
        stop: 'time' (t_stop), 'qzero' (snap-off), 'von' (beta = 0 ramp to v_x = -vf)."""
        while True:
            if beta == 0:                          # linear ramp, no dissipation
                d = 1 if alpha > 0 else -1
                bp = next_bp(vx, -vf, d)
                vn = bp if bp is not None else -vf
                t += (vn - vx) * ctot(vx, d) / alpha
                vx = vn
                if bp is None:
                    return vx, q, t
                continue
            vinf = alpha / beta
            d = 1 if vinf > vx else -1
            ts = ctot(vx, d) / beta
            A0 = vx - vinf
            bp = next_bp(vx, vinf, d)
            s_seg = ts * mp.log(A0 / (bp - vinf)) if bp is not None else mp.inf
            if stop == 'time':
                s_seg = min(s_seg, mp.mpf(t_stop) - t)
            if diode is not None:
                gam, delt = diode
                c0, c1 = gam - delt * vinf, -delt * A0
                k_ = 1 / tau - 1 / ts

                def q_at(s, q=q, c0=c0, c1=c1, ts=ts, k_=k_):
                    return q * mp.exp(-s / tau) + c0 * tau * (1 - mp.exp(-s / tau)) +                         c1 * (mp.exp(-s / ts) - mp.exp(-s / tau)) / k_
            snap = False
            if stop == 'qzero':
                se = s_seg if s_seg < mp.inf else 100 * tau
                if q_at(se) <= 0:
                    s_seg = mp.findroot(q_at, (mp.mpf(0), se), solver='anderson')
                    snap = True
            # energies and reverse charge of the segment [0, s_seg]
            if q1_on:
                E['Q1'] += iq(Vin - vinf, -A0, ts, s_seg) / r1
            if diode is not None:
                E['D2'] += vf * il(c0, c1, ts, s_seg) + rd * iq(c0, c1, ts, s_seg)
                if track_rr:
                    lo = mp.mpf(0)
                    if c0 + c1 > 0 and c0 < 0:          # current zero inside the segment
                        sz = -ts * mp.log(-c0 / c1)
                        if sz < s_seg:
                            out['t_irr'] = t + sz
                            lo = sz
                        else:
                            lo = s_seg
                    if lo < s_seg:
                        out['Qrr'] -= il(c0, c1, ts, s_seg) - il(c0, c1, ts, lo)
                qn = mp.mpf(0) if snap else q_at(s_seg)
                if snap:
                    out['i_snap'] = c0 + c1 * mp.exp(-s_seg / ts)
            else:
                qn = q * mp.exp(-s_seg / tau)
            vx, q, t = (bp if (bp is not None and s_seg == ts * mp.log(A0 / (bp - vinf)))
                        else vinf + A0 * mp.exp(-s_seg / ts)), qn, t + s_seg
            if snap or (stop == 'time' and t >= mp.mpf(t_stop)):
                return vx, q, t

    vx, q, t = -IL * r2, mp.mpf(0), mp.mpf(ta)
    vx, q, t = phase(vx, q, t, -IL, mp.mpf(0), False, None, 'von')
    out['t_on'] = t
    vx, q, t = phase(vx, q, t, -IL - vf / rd, 1 / rd, False, (-vf / rd, 1 / rd), 'time', tb)
    out['q_tb'] = q
    vx, q, t = phase(vx, q, t, Vin / r1 - IL - vf / rd, 1 / r1 + 1 / rd, True, (-vf / rd, 1 / rd),
                     'qzero', track_rr=True)
    out['t_off'] = t
    vx, q, t = phase(vx, q, t, Vin / r1 - IL, 1 / r1, True, None, 'time', tend)
    out['vx_end'] = vx
    out['E'] = E
    return out


def build(Vin, IL, r1, r2, rd, vf, tau, coss, ta, tb, T):
    ckt = P.Circuit('hard commutation cell')
    ckt.V('Vin', 'p', '0', Vin)
    body = dict(vf=vf, ron=rd, roff=P.INF, tau=tau)
    ckt.mosfet('Q1', 'p', 'x', 'g1', r1, coss, body, roff=P.INF)
    ckt.mosfet('Q2', 'x', '0', 'g2', r2, coss, body, roff=P.INF)
    ckt.I('IL', 'x', '0', IL)                # load current drawn out of the switching node
    gates = {'g2': [(0.0, ta)], 'g1': [(tb, T)]}
    return ckt, gates


def case(label, coss, cap, tau=50e-9, IL=20.0, r1=2e-3, r2=2e-3, rd=5e-3, T=400e-9):
    Vin, vf = 48.0, 0.8
    ta, tb, tend = 20e-9, 80e-9, 200e-9
    ckt, gates = build(Vin, IL, r1, r2, rd, vf, tau, coss, ta, tb, T)
    sim = P.Simulator(ckt, T, gates, steps=200)
    if isinstance(coss, float):
        x0 = {'Q2.coss.v': -IL * r2, 'Q1.coss.v': Vin + IL * r2}
    else:
        qf = lambda v: float(np.interp(v, [a for a, b in coss], [b for a, b in coss])) if v >= 0 else \
            coss[1][1] / coss[1][0] * v
        x0 = {'Q2.coss.q': qf(-IL * r2), 'Q1.coss.q': qf(Vin + IL * r2)}
        # charge above the last breakpoint: extended last segment
        vlast, qlast = coss[-1]
        clast = (coss[-1][1] - coss[-2][1]) / (coss[-1][0] - coss[-2][0])
        if Vin + IL * r2 > vlast:
            x0['Q1.coss.q'] = qlast + clast * (Vin + IL * r2 - vlast)
    t0 = time.perf_counter()
    res = sim.transient(tend, x0=x0, nsamp=400)
    cpu = time.perf_counter() - t0
    ref = reference(Vin, IL, r1, r2, rd, vf, tau, cap, cap, ta, tb, tend)
    ev_on = [e for e in res.switching('Q2.bd') if e['new'] == 1]
    ev_off = [e for e in res.switching('Q2.bd') if e['new'] == 0]
    print('  %s: %d events, %.2f s; t_on %.6f ns, q(t_b) %.6f nC, t_off - t_b %.6f ps, '
          'Q_rr %.6f nC, I_rr %.3f A' % (label, len(res.events), cpu, float(ref['t_on']) * 1e9,
                                         float(ref['q_tb']) * 1e9, float(ref['t_off'] - tb) * 1e12,
                                         float(ref['Qrr']) * 1e9, -float(ref['i_snap'])))
    U.check('%s: diode turn-on in the dead time [s]' % label, ev_on[0]['t'], float(ref['t_on']),
            atol=1e-15)
    U.check('%s: snap-off time [s]' % label, ev_off[0]['t'], float(ref['t_off']), atol=1e-15)
    U.check('%s: recovered charge Q_rr' % label, ev_off[0]['Qrr'], float(ref['Qrr']), rtol=1e-9)
    U.check('%s: t_rr (current zero -> snap-off)' % label, ev_off[0]['t_rr'],
            float(ref['t_off'] - ref['t_irr']), atol=2e-15)
    U.check('%s: reverse current at snap-off I_rr' % label, -ev_off[0]['i_before'],
            -float(ref['i_snap']), rtol=1e-9)
    for nm, k in (('Q1', 'Q1'), ('Q2', 'Q2'), ('Q2.bd', 'D2')):
        U.check('%s: energy dissipated in %s [J]' % (label, nm), res.energy(nm), float(ref['E'][k]),
                rtol=1e-8)
    U.check('%s: turn-on loss E(Q1) + E(Q2.bd) during the commutation' % label,
            res.energy('Q1') + res.energy('Q2.bd'), float(ref['E']['Q1'] + ref['E']['D2']), rtol=1e-8)
    U.check('%s: v_x at the end' % label, res.value('v(x)', 'end'), float(ref['vx_end']), rtol=1e-9)
    b = res.balance()
    U.check_true('%s: energy balance' % label, b['rel'] < 1e-9, 'rel %.2e' % b['rel'])
    return res, ref


def test_r1_linear():
    print('== R1 hard commutation into a recovering tau body diode, linear C_oss 1 nF')
    C = 1e-9
    case('R1 linear C_oss', C, Cap([(0.0, 0.0), (1.0, C)]))


def test_r2_pwl():
    print('== R2 the same with a 121-point PWL C_oss, r_on = r_d = 1 mOhm, T = 10 us')
    qv = pwl_qv()
    res, ref = case('R2 PWL C_oss', qv, Cap(qv), r1=1e-3, r2=1e-3, rd=1e-3, T=10e-6)
    n_cq = sum(1 for e in res.events for c in e['changes'] if c[0].endswith('.coss'))
    U.check_true('R2: CQ breakpoint crossings resolved one by one', n_cq > 150, '%d crossings' % n_cq)
    # a monotone cascade, not chattering: longest chain of events closer than 4 tol_t
    ts = np.array([e['t'] for e in res.events])
    chain = mx = 0
    for dlt in np.diff(ts):
        chain = chain + 1 if dlt <= 4 * res.sim.tol_t else 0
        mx = finite_max(mx, chain)
    U.check_true('R2: the cascade exceeds max_same (chain > 60 events < 4 tol_t apart) without ChatteringError', mx > 60,
                 'longest chain %d events' % mx)


def test_r3_pss():
    print('== R3 steady states with tau body diodes under hard commutation')
    qv = pwl_qv(C0=9.9e-9, V0=6.0)
    T, Vin = 1e-5, 48.0
    for tau in (None, 68.6e-9):
        ckt = P.Circuit('sync buck')
        ckt.V('Vin', 'p', '0', Vin)
        body = dict(vf=0.8, ron=1e-3, roff=1e9, tau=tau)
        ckt.mosfet('Q1', 'p', 'x', 'g1', 1e-3, qv, body)
        ckt.mosfet('Q2', 'x', '0', 'g2', 1e-3, qv, body)
        ckt.L('L1', 'x', 'o', 10e-6)
        ckt.R('Ro', 'o', 'o1', 0.1)
        ckt.V('Vo', 'o1', '0', 22.0)
        sim = P.Simulator(ckt, T, P.halfbridge(T, duty=0.5, dead=60e-9))
        t0 = time.perf_counter()
        res = sim.steady_state()
        tag = 'sync buck, 121-point C_oss, R_bus 0, 1 mOhm, tau %s' % ('none' if tau is None else '68.6 ns')
        b = res.balance()
        print('  %s: %d it., %d events/period, %.2f s' % (tag, res.info['iterations'],
                                                         res.info['events_per_period'],
                                                         time.perf_counter() - t0))
        U.check_true('R3 %s: converged' % tag, res.info['residual'] <= 1e-9 and
                     res.info['error_estimate'] <= 1e-6, 'r %.1e e %.1e'
                     % (res.info['residual'], res.info['error_estimate']))
        U.check_true('R3 %s: energy balance' % tag, b['rel'] < 1e-8, 'rel %.2e' % b['rel'])
        U.check_true('R3 %s: complementarity audit' % tag, res.info['complementarity']['ok'],
                     str(res.info['complementarity']['worst']))
        if tau is not None:
            on1 = [e for e in res.switching('Q1') if e['new'] == 1][0]
            rec_all = [e for e in res.switching('Q2.bd') if e['new'] == 0 and e.get('Qrr', 0) > 0]
            # hard-commutation recovery right after the Q1 turn-on; the second one is the stored
            # charge removed through the Q2 channel at its (ZVS) turn-on after the second dead time
            off = [e for e in rec_all if on1['t'] < e['t'] < on1['t'] + 1e-9]
            print('  recoveries of Q2.bd: %s' % ', '.join('t = %.4f us Q_rr %.2f nC'
                                                        % (e['t'] * 1e6, e['Qrr'] * 1e9) for e in rec_all))
            t_, q_ = res.wave('Q2.bd.q')               # event points appear in the waveform
            qb = float(q_[np.nonzero(np.abs(t_ - on1['t']) <= 1e-18)[0][0]])
            il = res.value('L1.i', 'start')
            # Q_rr = q(t_irr) - int q/tau, q(t_irr) <= q(t_b) + I_L (t_irr - t_b)
            U.check_true('R3 %s: Q_rr reported, q_b (1 - t_rr/tau) < Q_rr <= q_b + I_L t_rr' % tag,
                         len(off) == 1 and qb * (1 - off[0]['t_rr'] / tau) - abs(il) * off[0]['t_rr']
                         < off[0]['Qrr'] <= qb + 2 * abs(il) * off[0]['t_rr'],
                         'Q_rr %.3f nC, q(t_b) %.3f nC, t_rr %.2f ps, I_rr %.0f A'
                         % (off[0]['Qrr'] * 1e9, qb * 1e9, off[0]['t_rr'] * 1e12, -off[0]['i_before']))
    # phase-shifted full bridge, large shift: lagging leg turns on into conducting tau body diodes
    T = 1 / 100e3
    ckt = P.Circuit('PS-FB')
    ckt.V('Vin', 'pin', '0', 48.0)
    ckt.R('Rbus', 'pin', 'p', 1e-3)
    body = dict(vf=0.8, ron=2e-3, roff=1e9, tau=60e-9)
    for q_, d_, s_, g_ in (('Q1', 'p', 'a', 'g1'), ('Q2', 'a', '0', 'g2'), ('Q3', 'p', 'b', 'g3'),
                           ('Q4', 'b', '0', 'g4')):
        ckt.mosfet(q_, d_, s_, g_, 2e-3, qv, body)
    ckt.L('Lr', 'a', 'a1', 2e-6)
    ckt.C('Cr', 'a1', 'a2', 1e-6)
    ckt.R('Rl', 'a2', 'b', 2.0)
    sim = P.Simulator(ckt, T, P.fullbridge(T, dead=50e-9, shift=0.42 * T / 2))
    t0 = time.perf_counter()
    res = sim.steady_state()
    b = res.balance()
    hard = [e for nm in ('Q1', 'Q2', 'Q3', 'Q4') for e in res.switching(nm) if e['new'] == 1
            and e['v_before'] > 1.0]
    rr = [e for nm in ('Q1.bd', 'Q2.bd', 'Q3.bd', 'Q4.bd') for e in res.switching(nm)
          if e['new'] == 0 and e.get('Qrr', 0) > 0]
    print('  PS-FB shift 0.42: %d it., %d events/period, %.2f s, %d hard turn-ons, %d recoveries'
          % (res.info['iterations'], res.info['events_per_period'], time.perf_counter() - t0,
             len(hard), len(rr)))
    U.check_true('R3 PS-FB at large shift with tau body diodes: converged, balanced, audited',
                 res.info['residual'] <= 1e-9 and b['rel'] < 1e-8 and res.info['complementarity']['ok'],
                 'rel %.1e' % b['rel'])
    U.check_true('R3 PS-FB: recovering body diodes snap off with Q_rr > 0', len(rr) >= 2,
                 ', '.join('%.0f nC' % (e['Qrr'] * 1e9) for e in rr))


if __name__ == '__main__':
    test_r1_linear()
    test_r2_pwl()
    test_r3_pss()
    assert U.summary()
