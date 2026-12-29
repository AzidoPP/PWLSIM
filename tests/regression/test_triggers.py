# -*- coding: utf-8 -*-
"""pwlsim -- delayed state-triggered gating with actions pending across the period boundary / the Poincare
section (steady_state and steady_state_autonomous carry them).

T1  peak-current-mode buck (D = 0.63: unstable period-1 orbit), comparator delay 50 ns; the schedule
    origin is moved so that the delayed turn-off straddles t = T.  Reference: closed form
    (linear current slopes).  The orbit is solved with orbit='any' (the transient leaves it for a
    period-2 pattern); the solver moves its shooting origin to a scheduled edge of the triggered gate
    and transfers the orbit back to t = 0.
T2  ZVS-triggered resonant half bridge with dead time: clocked turn-off, turn-on when v_ds falls
    through 2 V plus 30 ns delay.  References: (a) invariance under a shift of the schedule origin
    (also with the delayed turn-on pending at t = T), (b) the same circuit with purely time-based
    gates at the triggered turn-on instants (no triggers).
T3  self-oscillating current-fed parallel-resonant push-pull (choke, centre-tapped transformer with
    leakage and magnetizing inductance, primary tank capacitor, C_oss, body diodes): Q1 turns on
    when the tank voltage falls through +1 V, Q2 turns off 200 ns later (overlap), and vice versa.
    steady_state_autonomous with the overlap turn-off pending at the section.  References: (a) Newton
    from a rough start = long transient, (b) time-based gating at the orbit's switching instants,
    (c) ngspice 46 with its own self-oscillating XSPICE gate logic (comparators, edge pulses,
    set/reset flip-flop, 200 ns digital delay), maximum steps T/10000 ... T/40000: the orbit within 2e-4 from
    T/20000 on; ngspice
    switches at the first time point past each threshold crossing plus its fixed digital delay (a detection error of
    up to one step, first order and not monotone in the step); replayed by the engine at ngspice's own switching
    instants, the difference (ngspice's integration error) falls at Gear 2's order (t3_replay).
"""
from tests.support.numeric import finite_max
import os
import math
import time
import subprocess
import numpy as np
from tests.support import util as U
from tests.support.bars import TOOL_RESOLUTION
import pwlsim as P


# ----------------------------------------------------------------------------------------- T1
def test_t1_pcm():
    print('== T1 peak-current mode with comparator delay, delayed turn-off across t = T')
    Vin, Vo, L, vf, f = 48.0, 30.0, 10e-6, 0.5, 200e3
    T = 1 / f
    Ipk, td = 6.0, 50e-9
    m1, m2 = (Vin - Vo) / L, (Vo + vf) / L
    i0 = (Ipk + m1 * td - m2 * T + m2 * Ipk / m1 + m2 * td) / (1 + m2 / m1)   # i_L at the clock edge
    ton = (Ipk - i0) / m1 + td
    tc = (Ipk - i0) / m1
    for tag, phi in (('origin 0', 0.0), ('action at T + td/2', T - tc - td / 2),
                     ('action at T + td/1000', T - tc - 0.999 * td), ('trigger after T', T - tc + 0.3 * td)):
        ckt = P.Circuit()
        ckt.V('Vin', 'in', '0', Vin)
        ckt.SW('S', 'in', 'sw', ron=0.0, roff=1e12, gate='g')
        ckt.D('D', '0', 'sw', vf=vf, ron=0.0, roff=1e12)
        ckt.L('L', 'sw', 'o', L)
        ckt.V('Vo', 'o', '0', Vo)
        sim = P.Simulator(ckt, T, {'g': [(phi, phi + 0.95 * T)]}, steps=100)
        sim.add_trigger('peak', 'L.i', 'g', 0, direction=+1, const=-Ipk, delay=td)
        # the period-1 orbit is unstable (multiplier -m2/m1 = -1.69): the transient leaves it, so it is solved with
        # orbit='any' (the orbit Newton reaches whatever its stability)
        res = sim.steady_state(orbit='any')
        s = (T - phi) % T                     # time since the clock edge at t = 0
        iL0 = i0 + m1 * s if s < ton else i0 + m1 * ton - m2 * (s - ton)
        t_act = (phi + ton) % T
        U.check('T1 %s: i_L(0)' % tag, res.value('L.i', 'start'), iL0, rtol=1e-9)
        ev = [e['t'] for e in res.switching('S') if e['new'] == 0]
        U.check('T1 %s: turn-off time' % tag, ev[0], t_act, atol=1e-15)
        pend = res.info['pending']
        if phi + tc < T < phi + ton:
            U.check_true('T1 %s: action pending at t = 0' % tag, len(pend) == 1 and pend[0][1:] == ('g', 0),
                         str(pend))
            U.check('T1 %s: pending action time' % tag, pend[0][0], phi + ton - T, atol=1e-15)
        else:
            U.check_true('T1 %s: no action pending at t = 0' % tag, pend == [], str(pend))
        U.check_true('T1 %s: full period closes' % tag, res.info['period_residual'] < 1e-9,
                     '%.1e, origin %.4g us' % (res.info['period_residual'], res.info['origin'] * 1e6))


# ----------------------------------------------------------------------------------------- T2
def hb_zvs(phi, triggers=True, on_times=None, T=1e-5, td=30e-9, vth=2.0):
    ckt = P.Circuit('ZVS HB')
    ckt.V('Vin', 'pin', '0', 48.0)
    ckt.R('Rbus', 'pin', 'p', 5e-3)
    body = dict(vf=0.7, ron=10e-3, roff=1e9)
    ckt.mosfet('Q1', 'p', 'x', 'g1', 10e-3, 1e-9, body)
    ckt.mosfet('Q2', 'x', '0', 'g2', 10e-3, 1e-9, body)
    ckt.L('Lr', 'x', 'a', 10e-6)
    ckt.C('Cr', 'a', 'b', 1e-6)
    ckt.R('RL', 'b', '0', 1.5)
    if triggers:
        # clocked turn-off of Q1 at phi + T/2 and of Q2 at phi; the 'on' edges of the intervals come
        # after the triggered turn-ons and are only a fallback
        gates = {'g1': [(phi + 0.4 * T, phi + 0.5 * T)], 'g2': [(phi + 0.9 * T, phi + T)]}
    else:
        gates = {'g1': [(on_times[0], phi + 0.5 * T)], 'g2': [(on_times[1], phi + T)]}
    sim = P.Simulator(ckt, T, gates, steps=200)
    if triggers:
        sim.add_trigger('zvs1', 'Q1.v', 'g1', 1, direction=-1, const=-vth, delay=td)
        sim.add_trigger('zvs2', 'Q2.v', 'g2', 1, direction=-1, const=-vth, delay=td)
    return sim


def test_t2_zvs():
    print('== T2 ZVS-triggered half bridge (clocked turn-off, v_ds-triggered delayed turn-on)')
    T = 1e-5
    keys = ('rms Lr.i', 'avg Vin.i', 'P(RL)', 'peak Lr.i', 'P(Q1)', 'P(Q1.bd)')

    def metrics(r):
        return np.array([r.rms('Lr.i'), r.avg('Vin.i'), r.power('RL'), r.peak('Lr.i')['max'],
                         r.power('Q1'), r.power('Q1.bd')])
    ref = None
    for tag, phi in (('origin 0', 0.0), ('origin T/4', 0.25 * T), ('turn-on pending at T', T - 40e-9),
                     ('trigger at T - 18 ns', T - 60e-9)):
        sim = hb_zvs(phi)
        res = sim.steady_state()
        m = metrics(res)
        ons = [e for nm in ('Q1', 'Q2') for e in res.switching(nm) if e['new'] == 1]
        U.check_true('T2 %s: both turn-ons at negative v_ds (ZVS, body diode conducting)' % tag,
                     len(ons) == 2 and all(e['v_before'] < 0 for e in ons),
                     ', '.join('%.4f V' % e['v_before'] for e in ons))
        if ref is None:
            ref = m
            # (b) time-based gating at the triggered turn-on instants: the same orbit (no triggers)
            t_on = [[e['t'] for e in res.switching(nm) if e['new'] == 1][0] for nm in ('Q1', 'Q2')]
            sim_t = hb_zvs(0.0, triggers=False, on_times=t_on)
            rt = sim_t.steady_state()
            mt = metrics(rt)
            for k_, a_, b_ in zip(keys, m, mt):
                U.check('T2 triggered vs time-based gates at the same instants: %s' % k_, a_, b_, rtol=1e-10)
            U.check('T2 triggered vs time-based: state at t = 0 (max rel)',
                    float(np.max(np.abs(res.x0 - rt.x0) / np.maximum(np.abs(rt.x0), 1e-3))), 0.0, atol=1e-10)
        else:
            for k_, a_, b_ in zip(keys, m, ref):
                U.check('T2 %s vs origin 0: %s' % (tag, k_), a_, b_, rtol=TOOL_RESOLUTION)
        if tag == 'turn-on pending at T':
            pend = res.info['pending']
            U.check_true('T2 %s: Q1 turn-on pending at t = 0, solved at a shifted origin' % tag,
                         len(pend) == 1 and pend[0][1:] == ('g1', 1) and res.info['origin'] != 0.0,
                         '%s, origin %.4g us' % (pend, res.info['origin'] * 1e6))
        U.check_true('T2 %s: energy balance and full-period closure' % tag,
                     res.balance()['rel'] < 1e-9 and res.info['period_residual'] < 1e-9,
                     'rel %.1e, closure %.1e' % (res.balance()['rel'], res.info['period_residual']))


# ----------------------------------------------------------------------------------------- T3
Q = dict(Vin=24.0, Rin=20e-3, Lin=500e-6, Lk=0.1e-6, Lm=50e-6, Np=5.0, Ns=50.0, Cr=0.22e-6, ron=10e-3,
         roff=1e8, coss=1e-9, bd_vf=0.7, bd_ron=10e-3, bd_roff=1e8, RL=2000.0, Vh=1.0, td=200e-9)


def cfpp(q=Q, triggers=True, T=1 / 24e3, gates=None, steps=400):
    ckt = P.Circuit('CF-PRPP')
    ckt.V('Vin', 'in', '0', q['Vin'])
    ckt.R('Rin', 'in', 'in1', q['Rin'])
    ckt.L('Lin', 'in1', 'ct', q['Lin'])
    ckt.L('Lk1', 'ct', 'c1', q['Lk'])
    ckt.L('Lk2', 'ct', 'c2', q['Lk'])
    ckt.XF('T', [('c1', 'd1', q['Np']), ('d2', 'c2', q['Np']), ('s1', '0', q['Ns'])])
    ckt.L('Lm', 'c1', 'd1', q['Lm'])
    ckt.C('Cr', 'd1', 'd2', q['Cr'])
    body = dict(vf=q['bd_vf'], ron=q['bd_ron'], roff=q['bd_roff'])
    ckt.mosfet('Q1', 'd1', '0', 'g1', q['ron'], q['coss'], body, roff=q['roff'])
    ckt.mosfet('Q2', 'd2', '0', 'g2', q['ron'], q['coss'], body, roff=q['roff'])
    ckt.R('RL', 's1', '0', q['RL'])
    sim = P.Simulator(ckt, T, gates or {'g1': 0, 'g2': 0}, steps=steps)
    if triggers:
        Vh, td = q['Vh'], q['td']
        # Cr.v = v(d1) - v(d2): positive while Q2 conducts
        sim.add_trigger('zc_f', 'Cr.v', 'g1', 1, direction=-1, const=-Vh)          # falls through +Vh
        sim.add_trigger('zc_f_off', 'Cr.v', 'g2', 0, direction=-1, const=-Vh, delay=td)
        sim.add_trigger('zc_r', 'Cr.v', 'g2', 1, direction=+1, const=+Vh)          # rises through -Vh
        sim.add_trigger('zc_r_off', 'Cr.v', 'g1', 0, direction=+1, const=+Vh, delay=td)
    return sim


def cfpp_spice(q, x, h0, T_est, nper, nsave, name, tmax_div):
    """ngspice netlist: same linear elements and PWL switch / diode models; self-oscillating gate
    logic in XSPICE: adc_bridge comparators d_hi = [Cr.v > Vh], d_lo = [Cr.v < -Vh]; 1 ns pulses at
    their falling edges (the trigger events); h = D flip-flop set by zc_f, reset by zc_r;
    g1 = h OR h(t - td), g2 = NOT(h AND h(t - td)) (overlap td at both commutations)."""
    L = []
    w = L.append
    w('* %s: current-fed parallel-resonant push-pull, self-oscillating (XSPICE gate logic)' % name)
    w('Vin in 0 DC %.15g' % q['Vin'])
    w('Rin in in1 %.15g' % q['Rin'])
    w('Lin in1 ct %.15g IC=%.15g' % (q['Lin'], x['Lin.i']))
    w('Lk1 ct c1 %.15g IC=%.15g' % (q['Lk'], x['Lk1.i']))
    w('Lk2 ct c2 %.15g IC=%.15g' % (q['Lk'], x['Lk2.i']))
    w('Lm c1 d1 %.15g IC=%.15g' % (q['Lm'], x['Lm.i']))
    # ideal three-winding transformer: E (voltages) + F (ampere-turns) with 0-V current sensors
    w('E1 d2 x1 c1 d1 1.0')
    w('V1sen x1 c2 DC 0')
    w('E2 s1 x2 c1 d1 %.15g' % (q['Ns'] / q['Np']))
    w('V2sen x2 0 DC 0')
    w('F1 c1 d1 V1sen -1.0')
    w('F2 c1 d1 V2sen %.15g' % (-q['Ns'] / q['Np']))
    w('Cr d1 d2 %.15g IC=%.15g' % (q['Cr'], x['Cr.v']))
    for nm, d, g in (('Q1', 'd1', 'ag1'), ('Q2', 'd2', 'ag2')):
        w('S%s %s 0 %s 0 SWG' % (nm, d, g))
        w('S%sbd 0 %s_bdm 0 %s DBD' % (nm, nm, d))
        w('V%sbd %s_bdm %s DC %.15g' % (nm, nm, d, q['bd_vf']))
        w('C%s %s 0 %.15g IC=%.15g' % (nm, d, q['coss'], x['%s.coss.v' % nm]))
    w('RL s1 0 %.15g' % q['RL'])
    w('Bhi nhi 0 V = v(d1) - v(d2) - %.15g' % q['Vh'])
    w('Blo nlo 0 V = v(d2) - v(d1) - %.15g' % q['Vh'])
    w('Vzero za 0 DC 0')
    w('Aadc [nhi nlo za] [dhi dlo dz] adc1')
    w('.model adc1 adc_bridge(in_low=0 in_high=0 rise_delay=1e-12 fall_delay=1e-12)')
    w('Abhi dhi dhid bufd')
    w('Ablo dlo dlod bufd')
    w('.model bufd d_buffer(rise_delay=1e-9 fall_delay=1e-9 input_load=1e-12)')
    w('Anhi dhi ndhi inv1')
    w('Anlo dlo ndlo inv1')
    w('.model inv1 d_inverter(rise_delay=1e-12 fall_delay=1e-12 input_load=1e-12)')
    w('Apf [ndhi dhid] pf and1')
    w('Apr [ndlo dlod] pr and1')
    w('.model and1 d_and(rise_delay=1e-12 fall_delay=1e-12 input_load=1e-12)')
    w('Ah dz dz pf pr h hn dff1')
    w('.model dff1 d_dff(clk_delay=1e-12 set_delay=1e-12 reset_delay=1e-12 ic=%d rise_delay=1e-12 '
      'fall_delay=1e-12)' % h0)
    w('Ahd h hd buftd')
    w('.model buftd d_buffer(rise_delay=%.15g fall_delay=%.15g input_load=1e-12)' % (q['td'], q['td']))
    w('Ag1 [h hd] g1 or1')
    w('.model or1 d_or(rise_delay=1e-12 fall_delay=1e-12 input_load=1e-12)')
    w('Ag2 [h hd] g2 nand1')
    w('.model nand1 d_nand(rise_delay=1e-12 fall_delay=1e-12 input_load=1e-12)')
    w('Adac [g1 g2] [ag1 ag2] dac1')
    w('.model dac1 dac_bridge(out_low=0 out_high=1 out_undef=0.5 input_load=1e-12 t_rise=1e-12 '
      't_fall=1e-12)')
    w('.model SWG SW(Ron=%.15g Roff=%.15g Vt=0.5 Vh=0)' % (q['ron'], q['roff']))
    w('.model DBD SW(Ron=%.15g Roff=%.15g Vt=%.15g Vh=1e-4)' % (q['bd_ron'], q['bd_roff'], q['bd_vf']))
    w('.options reltol=1e-7 abstol=1e-12 vntol=1e-9 chgtol=1e-18 method=gear maxord=2 itl4=200')
    t_end = nper * T_est
    w('.control')
    w('set filetype=ascii')
    w('set wr_singlescale')
    w('option numdgt=15')
    w('tran %.6g %.15g %.15g %.6g uic' % (T_est / tmax_div, t_end, t_end - nsave * T_est, T_est / tmax_div))
    w('let vcr = v(d1) - v(d2)')
    w('wrdata %s.dat vcr i(Lin) v(s1) v(ag1) v(ag2) i(Lk1) i(Lk2) i(Lm) v(d1) v(d2)' % name)    # T3_COLUMNS
    w('quit')
    w('.endc')
    w('.end')
    return '\n'.join(L) + '\n'


T3_DIVS = (10000, 20000, 40000)    # ngspice maximum steps T / div of the ladder (at T/80000 the replay difference
                                    # reaches ngspice's floor, ~4e-9 of the input current: reltol 1e-7 / the 1 ps ramps)
T3_ORBIT_DIV = 20000                # the orbit is compared within 2e-4 from this step on (T/10000: prl 2.4e-4)
T3_COLUMNS = ('vcr', 'Lin.i', 'v(s1)', 'ag1', 'ag2', 'Lk1.i', 'Lk2.i', 'Lm.i', 'Q1.coss.v', 'Q2.coss.v')
T3_ORDER = 1.5                      # Gear 2 (global error ~ h^2): asserted with half an order of margin
T3_DIGITAL = 6.5e-12                # ngspice's fixed delay from the time point past the threshold to the switch:
                                    # adc_bridge, d_inverter, d_and, d_dff set + its output rise / fall delay (added
                                    # to the set delay, ngspice 46 manual 8.4 d_dff), d_or / d_nand (1 ps each) and
                                    # half the 1 ps dac_bridge ramp (the switch's Vt = 0.5)


def t3_replay(q, t, ng, div):
    """ngspice's run over its saved window replayed by the engine with time-based gates at ngspice's own switching
    instants (the 0.5 crossings of the dac_bridge ramps, linear between their breakpoints), from ngspice's state at the
    window start.  ngspice detects a comparator crossing only at its next analog time point (adc_bridge has no crossing
    location, ngspice 46 manual 8.3.2: 'no ramping time or delay is associated with the adc_bridge'; the same holds for
    a SW switch): checked here as a fixed delay T3_DIGITAL (or td + T3_DIGITAL) from that time point to every
    switching instant.  That detection error is up to one step at every crossing and depends on where the step grid
    falls, so ngspice's orbit differs from the engine's by a first-order term that is not monotone between two step
    sizes; with the switching instants taken from ngspice, what is left is ngspice's integration error (Gear 2) and
    quadrature of its printed points.  Returns the relative differences {end state, mean input current, mean load
    power} (the end state: largest difference over the states relative to each state's largest magnitude in the
    window)."""
    span = t[-1] - t[0]
    T_sim = 2.0 * t[-1]
    gates, edges = {}, {}
    for g, col in (('g1', 'ag1'), ('g2', 'ag2')):
        a = ng[col]
        on = a > 0.5
        j = np.nonzero(on[1:] != on[:-1])[0]
        tx = t[j] + (0.5 - a[j]) / (a[j + 1] - a[j]) * (t[j + 1] - t[j])
        edges[g] = list(zip(tx, on[j + 1]))
        iv, start = [], (0.0 if on[0] else None)
        for tt, up in edges[g]:
            if up:
                start = tt
            else:
                iv.append((start, tt))
                start = None
        if start is not None:
            iv.append((start, T_sim))
        gates[g] = iv
    # detection: the time point past each threshold crossing of v_Cr, then the switching instants it causes
    vcr, Vh, td = ng['vcr'], q['Vh'], q['td']
    lags = []
    for sign, g_on, g_off in ((+1, 'g1', 'g2'), (-1, 'g2', 'g1')):
        # +1: v_Cr falls through +Vh (zc_f: g1 on, g2 off after td); -1: rises through -Vh (zc_r: g2 on, g1 off)
        k = np.nonzero((sign * vcr[:-1] > Vh) & (sign * vcr[1:] <= Vh))[0]
        for t_det in t[k + 1]:
            ons = [tt for tt, up in edges[g_on] if up and tt >= t_det]
            offs = [tt for tt, up in edges[g_off] if not up and tt >= t_det + td]
            if ons and ons[0] < t_det + td:
                lags.append(ons[0] - t_det)
            if offs and offs[0] < t_det + 2 * td:
                lags.append(offs[0] - t_det - td)
    lags = np.array(lags)
    U.check_true('T3 ngspice (T/%d): every switching instant = the time point past the threshold + %.1f ps (+ td), '
                 'within the 1 ps dac ramp (%d instants, %.2f ... %.2f ps)'
                 % (div, T3_DIGITAL * 1e12, len(lags), lags.min() * 1e12, lags.max() * 1e12),
                 len(lags) >= 8 and np.all(np.abs(lags - T3_DIGITAL) <= 0.5e-12))
    sim = cfpp(q, triggers=False, T=T_sim, gates=gates, steps=int(400 * T_sim / span))
    x0 = {nm: float(ng[nm][0]) for nm in ('Lin.i', 'Lk1.i', 'Lk2.i', 'Lm.i', 'Q1.coss.v', 'Q2.coss.v')}
    x0['Cr.v'] = float(vcr[0])
    r = sim.transient(t[-1], t0=t[0], x0=x0, record=True, nsamp=20)
    x1 = r.state('end')
    st = finite_max(abs(x1[nm] - (ng[nm][-1] if nm != 'Cr.v' else vcr[-1])) /
             np.max(np.abs(ng[nm] if nm != 'Cr.v' else vcr)) for nm in list(x0))
    iin = abs(np.trapz(ng['Lin.i'], t) / span / r.avg('Lin.i') - 1)
    prl = abs(np.trapz(ng['v(s1)'] ** 2, t) / span / q['RL'] / r.power('RL') - 1)
    print('    replay at ngspice\'s switching instants (T/%d): end state %.2e, input current %.2e, load power %.2e'
          % (div, st, iin, prl))
    return dict(state=st, iin=iin, prl=prl)


def test_t3_cfpp():
    print('== T3 self-oscillating current-fed parallel-resonant push-pull (autonomous, pending overlap)')
    q = Q
    T0 = 1 / 24e3
    sim = cfpp(q)
    # start-up: energy in the tank, Q2 on
    x_kick = {'Cr.v': 60.0, 'Lin.i': 1.5, 'Lk2.i': 1.5}
    tr_long = sim.transient(80 * T0, x0=x_kick, gv0={'g2': 1}, record=True, nsamp=20)
    tr_short = sim.transient(3 * T0, x0=x_kick, gv0={'g2': 1}, record=True, nsamp=20)
    t0 = time.perf_counter()
    res = sim.steady_state_autonomous('zc_f', x0=tr_short.x1, gv0=tr_short.final_gv,
                                      pending0=tr_short.final_pending,
                                      suppress0=None, t_max=5 * T0, n_init=0)
    cpu = time.perf_counter() - t0
    Tp = res.info['period']
    print('  orbit: f = %.6f kHz, %d Newton it. from a 3-period start (%.2f s), pending at the section '
          '%s, gates %s' % (1e-3 / Tp, res.info['iterations'], cpu, res.info['pending'], res.info['gv0']))
    U.check_true('T3 autonomous: overlap turn-off of Q2 pending at the section (t = td)',
                 len(res.info['pending']) == 1 and res.info['pending'][0][1:] == ('g2', 0)
                 and abs(res.info['pending'][0][0] - q['td']) < 1e-15 and res.info['gv0'] == {'g1': 1, 'g2': 1},
                 str(res.info['pending']))
    U.check_true('T3 autonomous: Newton iterations from the rough start', res.info['iterations'] >= 2,
                 '%d' % res.info['iterations'])
    U.check_true('T3 autonomous: residual', res.info['residual'] <= 1e-9, '%.1e' % res.info['residual'])
    b = res.balance()
    U.check_true('T3 energy balance over the autonomous period', b['rel'] < 1e-9, 'rel %.1e' % b['rel'])
    # (a) the same orbit from the long transient (80 periods)
    res2 = sim.steady_state_autonomous('zc_f', x0=tr_long.x1, gv0=tr_long.final_gv,
                                       pending0=tr_long.final_pending, t_max=5 * T0)
    U.check('T3 period: rough-start Newton vs 80-period transient start', Tp, res2.info['period'], rtol=1e-11)
    U.check('T3 tank peak: rough-start Newton vs transient start', res.peak('Cr.v')['max'],
            res2.peak('Cr.v')['max'], rtol=1e-10)
    U.check('T3 load power: rough-start Newton vs transient start', res.power('RL'), res2.power('RL'), rtol=1e-10)
    # turn-ons at the comparator threshold: Q1 at the section (the period starts with its turn-on),
    # Q2 at the event zc_r inside the period
    U.check_true('T3 Q1 turns on at the section with v_ds = +Vh (comparator threshold)',
                 abs(res.value('Q1.v', 'start') - q['Vh']) < 0.05, '%.4f V' % res.value('Q1.v', 'start'))
    on = [e for e in res.switching('Q2') if e['new'] == 1]
    U.check_true('T3 Q2 turns on at v_ds = +Vh (comparator threshold)', len(on) == 1 and
                 abs(on[0]['v_before'] - q['Vh']) < 0.05, '%.4f V' % on[0]['v_before'] if on else 'none')
    # (b) time-based gates at the orbit's switching instants, period Tp: the same orbit (no triggers)
    t_r = [e['t'] for e in res.switching('Q2') if e['new'] == 1][0]
    gates = {'g1': [(0.0, t_r + q['td'])], 'g2': [(t_r, Tp + q['td'])]}
    simt = cfpp(q, triggers=False, T=Tp, gates=gates)
    rt = simt.steady_state()
    U.check('T3 autonomous vs time-based gating: tank peak', res.peak('Cr.v')['max'], rt.peak('Cr.v')['max'],
            rtol=1e-10)
    U.check('T3 autonomous vs time-based gating: input current', res.avg('Lin.i'), rt.avg('Lin.i'), rtol=1e-10)
    U.check('T3 autonomous vs time-based gating: load power', res.power('RL'), rt.power('RL'), rtol=1e-10)
    U.check('T3 autonomous vs time-based gating: state at the section (max rel)',
            float(np.max(np.abs(res.x0 - rt.x0) / np.maximum(np.abs(rt.x0), 1e-3))), 0.0, atol=1e-8)
    # (c) ngspice with its own self-oscillating gate logic, from the orbit state a quarter period
    # after the section (h = 1 settled: g1 on, g2 off)
    mid = sim.transient(0.25 * Tp, x0=res.x0, gv0=res.info['gv0'], pending0=res.info['pending'],
                        suppress0=res.info['suppress'], record=True, nsamp=20)
    U.check_true('T3 state a quarter period after the section: g1 on, g2 off, nothing pending',
                 list(mid.final_gv) == [1, 0] and mid.final_pending == [], str(mid.final_pending))
    xs = mid.state('end')
    if U.skip_without('ngspice', 'T3 vs ngspice self-oscillating'):
        return
    rep = []
    for div in T3_DIVS:
        name = 'v2_cfpp_%d' % div
        cir = os.path.join(U.SPICE_DIR, name + '.cir')
        os.makedirs(U.SPICE_DIR, exist_ok=True)
        with open(cir, 'w') as fh:
            fh.write(cfpp_spice(q, xs, 1, Tp, 40, 3, name, div))
        t0 = time.perf_counter()
        out, err = U.run_ngspice(cir, timeout=1800)
        dat = os.path.join(U.SPICE_DIR, name + '.dat')
        d = np.loadtxt(dat)
        os.remove(dat)
        t = d[:, 0]
        ng = dict(zip(T3_COLUMNS, d[:, 1:].T))
        vcr, iin, vs = ng['vcr'], ng['Lin.i'], ng['v(s1)']
        k = np.nonzero((vcr[:-1] > q['Vh']) & (vcr[1:] <= q['Vh']))[0]
        tc = t[k] + (q['Vh'] - vcr[k]) / (vcr[k + 1] - vcr[k]) * (t[k + 1] - t[k])
        a_, b_ = tc[-2], tc[-1]
        m = (t >= a_) & (t <= b_)
        tavg = lambda y: np.trapz(y[m], t[m]) / (t[m][-1] - t[m][0])
        e = dict(period=(b_ - a_) / Tp - 1, peak=vcr[m].max() / res.peak('Cr.v')['max'] - 1,
                 iin=tavg(iin) / res.avg('Lin.i') - 1, prl=tavg(vs ** 2) / q['RL'] / res.power('RL') - 1)
        print('  ngspice (max step T/%d, %d points saved, %.1f s): period %.9e s, rel. differences %s'
              % (div, len(t), time.perf_counter() - t0, b_ - a_, ', '.join('%s %+.2e' % kv for kv in e.items())))
        for k_, v_ in e.items():
            if div >= T3_ORBIT_DIV:
                U.check_true('T3 vs ngspice self-oscillating (T/%d): %s within 2e-4' % (div, k_), abs(v_) < 2e-4,
                             '%+.2e' % v_)
        rep.append(t3_replay(q, t, ng, div))
    # the ladder: the replay differences (ngspice's own integration error, the switching instants being the same)
    # must fall with the step at the order of Gear 2
    for k_ in rep[0]:
        es = [r_[k_] for r_ in rep]
        orders = [math.log(es[j] / es[j + 1], 2) / math.log(T3_DIVS[j + 1] / T3_DIVS[j], 2) for j in range(len(es) - 1)]
        U.check_true('T3 vs ngspice at its own switching instants, %s: difference falls at order >= %g per step '
                     'halving (%s)' % (k_, T3_ORDER, ' -> '.join('%.1e' % v_ for v_ in es)),
                     all(o_ >= T3_ORDER for o_ in orders), 'orders %s' % ['%.2f' % o_ for o_ in orders])


if __name__ == '__main__':
    test_t1_pcm()
    test_t2_zvs()
    test_t3_cfpp()
    assert U.summary()
