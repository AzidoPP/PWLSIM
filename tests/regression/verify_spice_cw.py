# -*- coding: utf-8 -*-
"""(a3) 3-stage Cockcroft-Walton multiplier driven by a half-bridge series-resonant converter vs
ngspice (independent device models, coupled-inductor transformer).

Circuit: Vin 48 V, half bridge Q1/Q2 (8 mOhm, 1e8, C_oss 1 nF, body diode 0.8 V/15 mOhm), L_r
20 uH + 20 mOhm, C_r 330 nF, HV transformer 20:1000 (star: L_sigma1 = 38.06 uH,
L_sigma2 = 95.15 mH, L_m = 675.2 uH), R_s 100 Ohm, C_s 13 pF, 3-stage CW (6 x 10 nF, 6 diodes
10 V / 20 Ohm / 1e10 with C_j 1 pF directly across each diode), load R_L from the top to ground.
Points: cw1 R_L = 2 MOhm, f = 35 kHz; cw2 R_L = 500 kOhm, f = 30 kHz.
Extra exact checks (steady state): average current of every CW diode = I_o (charge balance of
the ladder), average current of every stage capacitor = 0.
"""
import os
import sys
import time
import math
import numpy as np

from . import verify_common as V  # noqa: E402
P = V.P

B = V.Book('verify_pwlsim_spice_cw: SRC-driven 3-stage Cockcroft-Walton vs ngspice')
CW = [('C1', 'r1', 'n1'), ('C2', 'n2', '0'), ('C3', 'n1', 'n3'), ('C4', 'n4', 'n2'),
      ('C5', 'n3', 'n5'), ('C6', 'n6', 'n4')]
DI = [('D1', '0', 'n1'), ('D2', 'n1', 'n2'), ('D3', 'n2', 'n3'), ('D4', 'n3', 'n4'),
      ('D5', 'n4', 'n5'), ('D6', 'n5', 'n6')]


def build(Vin=48.0, RL=2e6, Cst=10e-9, Lr=20e-6, Cr=330e-9, cj=1e-12, sw_model='sw'):
    d = V.Dual('SRC + 3-stage CW', sw_model=sw_model)
    d.V('Vin', 'p', '0', Vin)
    d.mosfet('Q1', 'p', 'a', 'g1', 8e-3, 1e8, 1e-9, 0.8, 15e-3, 1e8, probe=True)
    d.mosfet('Q2', 'a', '0', 'g2', 8e-3, 1e8, 1e-9, 0.8, 15e-3, 1e8)
    d.L('Lr', 'a', 'a1', Lr)
    d.R('Rlr', 'a1', 'a2', 20e-3)
    d.C('Cr', 'a2', 'a3', Cr)
    d.xfmr('T3', [('a3', '0', 20, 190.3e-9 * 400 / 2), ('s2', '0', 1000, 190.3e-9 * 1e6 / 2)],
           1688e-9 * 400)
    d.R('Rs', 's2', 'r1', 100.0)
    d.C('Cs', 'r1', '0', 13e-12)
    for (cn, a, b) in CW:
        d.C(cn, a, b, Cst)
    for (dn, a, k) in DI:
        d.D(dn, a, k, 10.0, 20.0, 1e10)
        d.C('Cj' + dn[1], a, k, cj)
    d.R('RL', 'n6', '0', RL)
    return d


VECS = ['i(VVin)', 'i(VA_Q1)', 'i(LLr)', 'i(LT3_0)', 'i(LT3_1)', 'v(a)', 'v(a2)', 'v(a3)',
        'v(r1)', 'v(n1)', 'v(n2)', 'v(n3)', 'v(n4)', 'v(n5)', 'v(n6)'] + \
       ['i(VA_D%d)' % k for k in range(1, 7)]
METRICS = [
    ('P_in [W]', ('pin',), lambda d: -48.0 * d['i(VVin)']),
    ('I_in rms [A]', ('rms', 'Vin.i'), lambda d: d['i(VVin)']),
    ('i_Q1 rms [A]', ('rms', 'Q1.i'), lambda d: d['i(VA_Q1)']),
    ('i_Lr rms [A]', ('rms', 'Lr.i'), lambda d: d['i(LLr)']),
    ('i_Lr max [A]', ('max', 'Lr.i'), lambda d: d['i(LLr)']),
    ('i_Lr min [A]', ('min', 'Lr.i'), lambda d: d['i(LLr)']),
    ('i_s rms [A]', ('rms', 'T3.Llk1.i'), lambda d: d['i(LT3_1)']),
    ('v_Cr max [V]', ('max', 'v(a2) - v(a3)'), lambda d: d['v(a2)'] - d['v(a3)']),
    ('v_Cr min [V]', ('min', 'v(a2) - v(a3)'), lambda d: d['v(a2)'] - d['v(a3)']),
    ('v_r1 max [V]', ('max', 'v(r1)'), lambda d: d['v(r1)']),
    ('v_r1 min [V]', ('min', 'v(r1)'), lambda d: d['v(r1)']),
    ('v_n2 avg [V]', ('avg', 'v(n2)'), lambda d: d['v(n2)']),
    ('v_n4 avg [V]', ('avg', 'v(n4)'), lambda d: d['v(n4)']),
    ('v_o avg [V]', ('avg', 'v(n6)'), lambda d: d['v(n6)']),
    ('v_o max [V]', ('max', 'v(n6)'), lambda d: d['v(n6)']),
    ('v_o min [V]', ('min', 'v(n6)'), lambda d: d['v(n6)']),
] + [('i_D%d avg [A]' % k, ('avg', 'D%d.i' % k), (lambda kk: (lambda d: d['i(VA_D%d)' % kk]))(k))
     for k in range(1, 7)] + \
    [('i_D%d rms [A]' % k, ('rms', 'D%d.i' % k), (lambda kk: (lambda d: d['i(VA_D%d)' % kk]))(k))
     for k in (1, 6)]


def pw_metric(res, spec):
    k = spec[0]
    if k == 'pin':
        return -res.power('Vin')
    if k == 'avg':
        return res.avg(spec[1])
    if k == 'rms':
        return res.rms(spec[1])
    return res.peak(spec[1])[k]


def sp_metric(dat, fn, kind):
    t = dat['time']
    y = fn(dat)
    if kind in ('pin', 'avg'):
        return V.sp_avg(t, y)
    if kind == 'rms':
        return V.sp_rms(t, y)
    return y.max() if kind == 'max' else y.min()


def main():
    if V.NGSPICE is None:
        print('SKIP verify_pwlsim_spice_cw: %s' % V.TP.skip_reason('ngspice'))
        return
    summary = {}
    for tag, f, RL in (('cw1', 35e3, 2e6), ('cw2', 30e3, 500e3)):
        T = 1 / f
        print('\n--- %s: f = %g kHz, R_L = %g kOhm' % (tag, f / 1e3, RL / 1e3))
        d = build(RL=RL)
        g = P.halfbridge(T, 0.5, 150e-9, names=('g1', 'g2'))
        sim = P.Simulator(d.ckt, T, g)
        t0 = time.perf_counter()
        res, err = V.try_run(sim.steady_state, x0={'Q1.coss.v': 24.0, 'Q2.coss.v': 24.0})
        cpu = time.perf_counter() - t0
        if err:
            B.issue('critical', '%s steady_state failed' % tag, err[:300])
            continue
        bal = res.balance()
        Io = res.avg('RL.i')
        B.note('pwlsim: %d it., %.2f s, %d events/T, %d configs, V_o %.3f V, I_o %.5f mA, P_in '
               '%.3f W, balance rel %.1e' % (res.info['iterations'], cpu,
                                             res.info['events_per_period'], res.info['configs'],
                                             res.avg('v(n6)'), Io * 1e3, bal['P_in'], bal['rel']))
        # ---- exact ladder charge balance (pwlsim internal consistency)
        for (dn, a, k) in DI:
            B.check('%s <i_%s> = I_o (ladder charge balance)' % (tag, dn), res.avg(dn + '.i') +
                    res.avg('Cj%s.i' % dn[1]), Io, rtol=1e-7)
        for (cn, a, b) in CW:
            B.check('%s <i_%s> = 0 (capacitor charge balance) [A]' % (tag, cn), res.avg(cn + '.i'),
                    0.0, atol=1e-8 * Io)
        x1, J, raw = sim.period_map(res.x0, res.key_start)
        mu = np.sort(np.abs(np.linalg.eigvals(J)))[::-1]
        nB = int(min(max(math.ceil(math.log(1e-9) / math.log(max(mu[0], 1e-3))) + 5, 60), 4000))
        B.note('largest |Floquet multipliers| %s -> run B over %d periods'
               % (['%.5f' % m for m in mu[:4]], nB))
        x0 = res.state('start')
        xb = dict(x0)
        # perturbation consistent with every capacitor loop: shift the DC column node n2 by -3 %
        # (C2 and C4 share n2; the C_j across D2/D3 and the pump caps follow node potentials)
        nodes = dict(n1=0, n2=0, n3=0, n4=0, n5=0, n6=0)
        for k_ in nodes:
            nodes[k_] = res.value('v(%s)' % k_, 'start')
        dn_ = {k_: -0.03 * v_ for k_, v_ in nodes.items()}
        dn_['r1'] = 0.0
        dn_['0'] = 0.0
        for (cn, a, b) in CW:
            xb[cn + '.v'] += dn_[a] - dn_[b]
        for (dn, a, k) in DI:
            xb['Cj%s.v' % dn[1]] += dn_[a] - dn_[k]
        xb['Cr.v'] += 5.0
        for run, xs, nper in (('A', x0, 12), ('B', xb, nB)):
            cir = os.path.join(V.SPICE_DIR, 'cw_%s_%s.cir' % (tag, run))
            d.netlist(cir, T, g, xs, nper, VECS, nsave=2, tmax_div=20000, reltol=1e-5)
            rc, dt, outp = V.run_ngspice(cir, timeout=7200)
            B.note('ngspice %s (%d periods): rc %d, %.1f s' % (run, nper, rc, dt))
            if rc != 0 or not os.path.exists(cir[:-4] + '.dat'):
                B.issue('minor', 'ngspice run %s %s failed' % (tag, run), outp[-400:])
                continue
            dat = V.read_wrdata(cir[:-4] + '.dat')
            last = V.window(dat, (nper - 1) * T, nper * T)
            prev = V.window(dat, (nper - 2) * T, (nper - 1) * T)
            rows = []
            for name, spec, fn in METRICS:
                a_ = pw_metric(res, spec)
                b_ = sp_metric(last, fn, spec[0])
                bp = sp_metric(prev, fn, spec[0])
                e = abs(a_ - b_) / max(abs(b_), 1e-12)
                dr = abs(b_ - bp) / max(abs(b_), 1e-12)
                rows.append((name, a_, b_, e, dr))
                B.true('%s %s %-14s pwlsim %+.9e ngspice %+.9e rel %.2e (drift %.1e)'
                       % (tag, run, name, a_, b_, e, dr), e <= (3e-4 if 'Q1' in name or 'I_in' in name else 3e-5))
            # diode conduction edges in the last period
            nmis = 0
            emax = 0.0
            for (dn, a, k) in DI:
                tp = sorted(t for (t, s) in [(e['t'], e['new']) for e in res.switching(dn)])
                va = last['v(%s)' % a] if a != '0' else np.zeros_like(last['time'])
                vk = last['v(%s)' % k]
                ts = V.crossings(last['time'] - (nper - 1) * T, va - vk, 10.0)
                if len(ts) != len(tp):
                    nmis += 1
                elif len(tp):
                    emax = max(emax, max(np.min(np.abs(ts - t)) for t in tp))
            B.true('%s %s CW diode conduction edges: count mismatches %d, max |dt| %.3g ns (%.1e T)'
                   % (tag, run, nmis, emax * 1e9, emax / T), nmis == 0 and emax < 2e-5 * T)
            summary['%s_%s' % (tag, run)] = dict(rows=rows, ngspice_s=dt)
        summary[tag] = dict(cpu=cpu, info=res.info, balance=bal, mu=mu[:6])
    V.write_json(os.path.join(V.LOG_DIR, 'verify_pwlsim_spice_cw.json'), summary)
    B.summary()


if __name__ == '__main__':
    main()
