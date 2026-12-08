# -*- coding: utf-8 -*-
"""test_near_ideal: near-ideal diodes, start jumps, ConvergenceError attributes and input errors of pwlsim.

Reference values marked "stored" are in test_near_ideal.expected.json (orbits, currents and energies of a
reference engine on the same circuits; numbers only).

N1  near-ideal 3-diode Cockcroft-Walton ladder on the LCC tank (fixture cw3_ron0.001: r_on 1 mOhm = the default
    of Circuit.D, V_F 0): no reverse charge on the orbit; I_o(r_on) for r_on = 0.1 ohm ... 0.1 mOhm is linear in
    r_on (r_on 1 mOhm predicted from 0.1 ohm / 10 mOhm to 1e-7, 0.1 mOhm to 1e-6); r_on 0.1 ohm equal to the stored
    I_o; the stored orbit at r_on 1 mOhm, on which D1 conducts 1.2 % of its forward charge in reverse, is off by
    > 2 % and the audit rejects it; ngspice (independent device formulation, PWL B-source diodes) started on the
    r_on 1 mOhm orbit stays on it (I_o of periods 26-30, max step T/16000, within 5e-6).
N2  near-ideal event tolerances: the tightest settings (floor 1e1 eps sum |c z|, knee 1e-7 I_j) agree with the
    defaults (1e2, 1e-5) at r_on 0.1 mOhm to 1e-7.
N4  near-ideal normalised SRC-DCM (V_in 1 V, V_F 1e-3 ... 5e-5 with R_on = V_F / 10): every case solves, g equal to
    the stored value to 1e-9.
N5  PRC tank (ideal series L, shunt C), FB rectifier of V_F = 0 / r_on 1 mOhm diodes with C_j 0.1 / 1 / 10 pF into a
    voltage sink; ngspice started on the engine orbit (12 periods, max step T/16000): no silent error (deviation
    > 1e-6 => the audit fails), deviation below 3e-5; J equal to the stored value to 1e-9; at 1 pF the audit
    reports the sliding diode D1, whose stored orbit passes the audit while it is > 1e-5 off.
N3  circuits without near-ideal diodes give the stored orbits bit for bit: fixtures fb_tank_jump, lcc_tau_f188k,
    doubler_jump_0p4171, dcx_warm, cw3_ron10 and the Greinacher half-bridge workload W2 (cold start and a V_in step).
A1  ConvergenceError attributes engine_errors / last_engine_error / subharmonic at every raise site: class
    defaults (also StructureError); homotopy 'failed too' (attributes of both attempts, chained to the continuation's
    error); a failed continuation; a failed autonomous solve.
A2  period-k diagnosis of steady_state_autonomous on a synchronous hysteretic buck whose switching node drives a
    ringing sense tank (section trigger 'sec' = the sense voltage falling through -2 V, twice per period with the
    same gates / pending actions / suppressed triggers): ConvergenceError.subharmonic = 2 with the hint nper=2;
    steady_state_autonomous('sec', nper=2) = the period-1 orbit at the 'on' section (period, load power); a section
    trigger that fires at both edges (alternating structure): StructureError.subharmonic = 2, its nper=2 orbit =
    the same orbit.
A3  InputError (a PWLError): wrong x0 length / nper = 0 / unknown trigger are raised at once by
    steady_state(homotopy=), continuation() and steady_state_autonomous.
J1  start jumps of the ordinary start projection: ideal clamp (C1 = 2 nF to ground and C2 = 1 nF to a 10 V source at
    node a, V_F 0.7 V, r_on 0, L = 10 uH carrying 1 A, start v_a = -5 V): reported in info['start_jumps'] with the
    resistive energy (C1 + C2) 4.3^2 / 2 and warned; start_jump_energy adds the diode threshold loss
    V_F dQ = 0.7 V x 12.9 nC; their sum = the dissipation of the regularised relaxation (r_on 1e-7 ohm, 10 ps window,
    minus V_F i_L t of the inductor current); an ideal switch closed at t = 0 between 2 nF at 10.01 V and 1 nF at
    10 V: C1 C2 / (C1 + C2) dV^2 / 2; a consistent start: nothing reported, end state and event times as stored.
J2  start jumps of the diode resolution at warm starts (fixtures prc_vin_warm, lcc_warm, dcx_warm: body diodes with
    r_on = 0 jumped): info['start_jumps'] equal to the stored ones; the total of info['start_jump_energy'] = the
    r_on -> 0 limit of the energy dissipated by the relaxation with the jumped body diodes regularised (r_on 1e-6 /
    1e-7 ohm, 1 ps window, stored energies; Richardson extrapolation in r_on), and its V_F dQ part = V_F x the
    relaxation charge.
S1  sim.stats has drift_max / near_ideal before the first event.
Run: PYTHONIOENCODING=utf-8 python tests/regression/test_near_ideal.py   (~1-2 min; ngspice parts skipped without
ngspice)"""
import copy
import json
import math
import os
import subprocess
import sys
import time
import warnings

for _k in ('MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(_k, '1')
import numpy as np  # noqa: E402

from tests.support import util as U  # noqa: E402
import pwlsim as P  # noqa: E402
from tests.support import frozen as FX  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SPICE_DIR = os.path.join(os.path.dirname(U.SPICE_DIR), 'near_ideal')
NGSPICE = U.NGSPICE     # Path or None (pwlx.toolpaths)

with open(os.path.join(HERE, 'test_near_ideal.expected.json'), encoding='utf-8') as _f:
    REF = json.load(_f)


def as_tuple(x):
    return tuple(as_tuple(y) for y in x) if isinstance(x, list) else x


def quiet(f, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return f(*a, **k)


def t20(PM, ron):
    d = copy.deepcopy(FX.load('cw3_ron0.001'))
    for e in d['circuit']['elements']:
        if e['kind'] == 'D' and not e['name'].endswith('.bd'):
            e['p']['ron'] = ron
    return d, FX.load_sim(d, PM)


# ------------------------------------------------------------------ ngspice cross-check (exporter:
# PWL diodes as B-sources i = pwl(v_ak), gate-driven switches as SW with 1 ps PULSE gates,
# K by coupling factors; the engine state as UIC initial conditions)
def sp(name):
    return name.replace('.', '_').replace(':', '_')


def to_ngspice(d, x0, names, nper, path, tmax_div=16000, r_ideal=1e-6, reltol=1e-6, sink='Vo', vmax=1e5, vfwd=1e3):
    T = d['T']
    xs = dict(zip(names, x0))
    lines = ['* test_near_ideal: %s' % d.get('source', '')[:100]]
    models, gates = [], set()
    for e in d['circuit']['elements']:
        k, nm, a, b, v, p = e['kind'], e['name'], e['n1'], e['n2'], e['val'], e['p']
        if k == 'R':
            lines.append('R%s %s %s %.17g' % (sp(nm), a, b, v) if v > 0 else 'V%s %s %s DC 0' % (sp(nm), a, b))
        elif k == 'C':
            lines.append('C%s %s %s %.17g IC=%.17g' % (sp(nm), a, b, v, xs.get(nm + '.v', 0.0)))
        elif k == 'L':
            lines.append('L%s %s %s %.17g IC=%.17g' % (sp(nm), a, b, v, xs.get(nm + '.i', 0.0)))
        elif k == 'K':
            Lm = np.array(v, float)
            ln = p['lnames']
            for i in range(len(ln)):
                for j in range(i + 1, len(ln)):
                    lines.append('K%s_%d_%d L%s L%s %.17g' % (sp(nm), i, j, sp(ln[i]), sp(ln[j]),
                                                            Lm[i, j] / math.sqrt(Lm[i, i] * Lm[j, j])))
        elif k == 'V':
            lines.append('V%s %s %s DC %.17g' % (sp(nm), a, b, v))
        elif k == 'SW':
            mn = 'SWM_%s' % sp(nm)
            lines.append('S%s %s %s G_%s 0 %s' % (sp(nm), a, b, p['gate'], mn))
            models.append('.model %s SW(Ron=%.17g Roff=%.17g Vt=0.5 Vh=0)' % (mn, p['ron'], p['roff']))
            gates.add(p['gate'])
        elif k == 'D':
            ron = p['ron'] if p['ron'] > 0 else r_ideal
            roff, vf = p['roff'], p['vf']
            pts = (-vmax, -vmax / roff, vf, vf / roff, vf + vfwd, vfwd / ron + vf / roff)
            lines.append('B%s %s %s I = pwl(v(%s,%s), %s)' % (sp(nm), a, b, a, b, ', '.join('%.17g' % q for q in pts)))
        else:
            raise ValueError('element kind %s not supported by the exporter' % k)
    tr = 1e-12
    for g in sorted(gates):
        srcs = []
        for (a_, b_) in d['gates'].get(g, []):
            w = b_ - a_
            a_ = a_ - math.floor(a_ / T) * T
            td = a_ - tr / 2
            if td < 0:
                td += T
            srcs.append('PULSE(0 1 %.17g %.3g %.3g %.17g %.17g)' % (td, tr, tr, w - tr, T))
            t_off_prev = td + tr / 2 - T + w
            if t_off_prev > tr:
                srcs.append('PWL(0 1 %.17g 1 %.17g 0)' % (t_off_prev - tr / 2, t_off_prev + tr / 2))
        nodes = ['G_%s' % g] + ['G_%s_%d' % (g, i) for i in range(1, len(srcs))] + ['0']
        for i, s_ in enumerate(srcs):
            lines.append('VG_%s_%d %s %s %s' % (g, i, nodes[i], nodes[i + 1], s_))
    lines += sorted(set(models))
    lines.append('.options reltol=%g abstol=1e-12 vntol=1e-9 chgtol=1e-20 method=gear itl4=500' % reltol)
    lines += ['.control', 'set filetype=ascii', 'set wr_singlescale', 'set wr_vecnames', 'option numdgt=15',
              'save v%s#branch' % sp(sink).lower(),
              'tran %.6g %.17g 0 %.6g uic' % (T / tmax_div, nper * T, T / tmax_div)]
    dat = os.path.splitext(os.path.basename(path))[0] + '.dat'
    lines += ['wrdata %s i(v%s)' % (dat, sp(sink).lower()), 'quit', '.endc', '.end']
    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    return os.path.join(os.path.dirname(path), dat)


def ngspice_io(d, res, sim, ron, nper=30, tmax_div=16000):
    """per-period I_o of ngspice started on the orbit res (None without ngspice)"""
    if NGSPICE is None:
        return None
    os.makedirs(SPICE_DIR, exist_ok=True)
    cir = os.path.join(SPICE_DIR, 't20cw3_ron%.0e_%d.cir' % (ron, tmax_div))
    dat = to_ngspice(d, res.x0, sim.net.x_names, nper, cir, tmax_div=tmax_div)
    p = subprocess.run([str(NGSPICE), '-b', os.path.basename(cir)], cwd=os.path.dirname(cir), capture_output=True,
                       text=True, timeout=1800, errors='replace')
    if p.returncode != 0 or not os.path.exists(dat):
        return None
    a = np.loadtxt(dat, skiprows=1)
    t, y = a[:, 0], a[:, 1]
    T = d['T']
    out = []
    for k in range(nper):
        m = (t >= k * T - 1e-18) & (t <= (k + 1) * T + 1e-18)
        out.append(np.trapz(y[m], t[m]) / T)
    return np.array(out)


# ------------------------------------------------------------------ N1
def test_n1_t20_near_ideal():
    print('N1 near-ideal CW3 ladder (fixture cw3_ron0.001), r_on 0.1 ohm ... 0.1 mOhm')
    io = {}
    for ron in (1e-1, 1e-2, 1e-3, 1e-4):
        d, sim = t20(P, ron)
        res = quiet(sim.steady_state, tol=1e-9, nsamp=64)
        io[ron] = res.avg('Vo.i')
        au = res.info['complementarity']
        print('    r_on %.0e: I_o %.10f A, %d it., audit ok %s (worst %.1e, reverse charge %.1e), near-ideal tolerances '
              'used in %d evaluations' % (ron, io[ron], res.info['iterations'], au['ok'], au['worst'],
                                          au['reverse_charge'], sim.stats['near_ideal']))
        # bound 1e-7: an unarmed turn-off still fires _KTRIG = 100 (reduced) tolerances beyond i = 0, at r_on
        # 0.1 mOhm 1e4 eps sum |c z| ~ 2e-5 A: (2e-5 A)^2 / (2 |di/dt|) ~ 1e-9 of I_o T (measured 2.7e-9)
        U.check_true('N1 r_on %.0e: audit clean, reverse charge of conducting diodes %.1e <= 1e-7 of the forward charge'
                     % (ron, au['reverse_charge']), au['ok'] and au['reverse_charge'] <= 1e-7)
        if ron == 1e-3:
            d3, res3, sim3 = d, res, sim
        if ron == 1e-1:
            U.check('N1 r_on 0.1 ohm: I_o = stored', io[ron], REF['N1_io_ron0.1'], rtol=1e-12)
    a_ = (io[1e-2] - io[1e-1]) / (1e-2 - 1e-1)
    for ron, rt in ((1e-3, 1e-7), (1e-4, 1e-6)):
        pred = io[1e-2] + a_ * (ron - 1e-2)
        U.check('N1 r_on %.0e: I_o vs the linear r_on law through 0.1 ohm / 10 mOhm' % ron, io[ron], pred, rtol=rt)
    wrong = REF['N1_ron1e-3']
    print('    stored wrong orbit: I_o %.9f A (%+.2e vs this engine)' % (wrong['io'], wrong['io'] / io[1e-3] - 1))
    U.check_true('N1 the stored wrong orbit at r_on 1 mOhm is off by > 2 %% (%.4f mA)' % (wrong['io'] * 1e3),
                 abs(wrong['io'] / io[1e-3] - 1) > 0.02)
    # the stored wrong orbit recorded with this engine (one period from its x0 without the near-ideal tolerance
    # rule): the audit finds the reverse conduction
    sim3.near_ideal = False
    rr = quiet(sim3.transient, sim3.T, x0=np.array(wrong['x0']), key0=as_tuple(wrong['key_start']), nsamp=64)
    sim3.near_ideal = True
    au = rr.audit()
    print('    audit of the stored wrong orbit: ok %s, worst %.1f, reverse charge of %s %.2e of its forward charge'
          % (au['ok'], au['worst'], au['reverse_diode'], au['reverse_charge']))
    U.check_true('N1 the audit rejects the stored wrong orbit (D1 conducts > 1e-3 of its charge in reverse)',
                 (not au['ok']) and au['reverse_diode'] == 'D1' and au['reverse_charge'] > 1e-3)
    ng = ngspice_io(d3, res3, sim3, 1e-3)
    if ng is None:
        U.skip('N1 ngspice cross-check', U.TP.skip_reason('ngspice') or 'ngspice run produced no output')
    else:
        last = float(np.mean(ng[-5:]))
        print('    ngspice 30 periods from the orbit (max step T/16000): I_o periods 1-3 %s, 26-30 %.9f A; engine %.9f A '
              '(%.1e)' % (['%.7f' % v for v in ng[:3]], last, io[1e-3], last / io[1e-3] - 1))
        U.check('N1 r_on 1 mOhm: ngspice started on the orbit, I_o of periods 26-30', last, io[1e-3], rtol=5e-6)


# ------------------------------------------------------------------ N2
def test_n2_tight():
    print('N2 tightest near-ideal event tolerances at r_on 0.1 mOhm')
    d, sim = t20(P, 1e-4)
    r0 = quiet(sim.steady_state, tol=1e-9, nsamp=64)
    old = (P._NI_KG, P._NI_THG)
    try:
        P._NI_KG, P._NI_THG = 1e1, 1e-7
        d, sim = t20(P, 1e-4)
        r1 = quiet(sim.steady_state, tol=1e-9, nsamp=64)
    finally:
        P._NI_KG, P._NI_THG = old
    U.check('N2 r_on 0.1 mOhm: I_o with the tightest settings vs the defaults', r1.avg('Vo.i'), r0.avg('Vo.i'),
            rtol=1e-7)


# ------------------------------------------------------------------ N4
def src_circ(PM, k, M, vf, ron, coss):
    """normalised SRC-DCM netlist (series-resonant converter)"""
    ckt = PM.Circuit('n')
    ckt.V('Vin', 'pin', '0', 1.0)
    ckt.R('Rbus', 'pin', 'p', ron)
    body = dict(vf=vf, ron=ron, roff=1e9)
    for q, dn, sn, g in (('Q1', 'p', 'a', 'g1'), ('Q2', 'a', '0', 'g2'), ('Q3', 'p', 'b', 'g3'), ('Q4', 'b', '0', 'g4')):
        ckt.mosfet(q, dn, sn, g, ron=ron, coss=coss, body=body, roff=1e9)
    ckt.C('Cr', 'a', 'a1', 1.0)
    ckt.L('Lr', 'a1', 's1', 1.0)
    ckt.XF('TX', [('s1', 'b', 1.0), ('r1', 'r0', 1.0)])
    ckt.C('Cs', 'r1', 'r0', k)
    for nm, a_, k_ in (('D1', 'r1', 'op'), ('D2', 'r0', 'op'), ('D3', 'on', 'r1'), ('D4', 'on', 'r0')):
        ckt.D(nm, a_, k_, vf=vf, ron=ron, roff=1e9)
    ckt.V('Vo', 'op', 'on', M)
    ckt.R('Rgo', 'on', '0', 1e8)
    return ckt


def test_n4_src_vf_sweep():
    print('N4 near-ideal normalised SRC-DCM (SRC), V_F 1e-3 ... 5e-5, R_on = V_F / 10')
    st = FX.load('src_xf_vf1e-04')['states']
    k, M, F = st['k'], st['M'], st['F']
    T = 2 * math.pi / F
    t_on = 1.02 * st['th_fw']
    gates = {'g1': [(0, t_on)], 'g4': [(0, t_on)], 'g2': [(T / 2, T / 2 + t_on)], 'g3': [(T / 2, T / 2 + t_on)]}
    for vf in (1e-3, 5e-4, 2e-4, 1e-4, 5e-5):
        sim = P.Simulator(src_circ(P, k, M, vf, vf / 10, 1e-4), T, gates, steps=400)
        sim._ss_subharmonic = False
        try:
            res = quiet(sim.steady_state, tol=1e-10, max_iter=150, nsamp=400)
            g = res.power('Vo') / M / (4 * F / math.pi)
        except P.PWLError as e:
            g = None
            print('    V_F %.0e: %s' % (vf, type(e).__name__))
        g_ref = REF['N4_g']['%.0e' % vf]
        print('    V_F %.0e: g %s, stored %.10f' % (vf, None if g is None else '%.10f' % g, g_ref))
        U.check_true('N4 V_F %.0e: solves' % vf, g is not None)
        if g is not None:
            U.check('N4 V_F %.0e: g = stored' % vf, g, g_ref, rtol=1e-9)


# ------------------------------------------------------------------ N5
def prc(PM, cj, vf=0.0, ron=1e-3, roff=1e9, M=1.0):
    """PRC circuit (parallel-resonant converter): ideal PRC tank (series L, shunt C), FB rectifier of near-ideal diodes with
    junction capacitances into a voltage sink"""
    Vg, L, f0 = 100.0, 1e-3, 50e3
    Cc = 1 / ((2 * math.pi * f0) ** 2 * L)
    T = 1 / f0
    ckt = PM.Circuit("prc")
    ckt.V("Vg", "p", "0", Vg)
    for q, dn, sn, g in (("Q1", "p", "a", "g1"), ("Q2", "a", "0", "g2"), ("Q3", "p", "b", "g3"), ("Q4", "b", "0", "g4")):
        ckt.SW(q, dn, sn, ron=ron, roff=roff, gate=g)
    ckt.L("L", "a", "x", L)
    ckt.C("C", "x", "b", Cc)
    for nm, a_, k_ in (("D1", "x", "op"), ("D2", "b", "op"), ("D3", "on", "x"), ("D4", "on", "b")):
        ckt.D(nm, a_, k_, vf=vf, ron=ron, roff=roff)
        if cj:
            ckt.C("Cj" + nm, a_, k_, cj)
    ckt.V("Vo", "op", "on", M * Vg)
    ckt.R("Rref", "on", "0", 1e9)
    return PM.Simulator(ckt, T, PM.fullbridge(T, dead=0.0), steps=400), math.sqrt(L / Cc) / Vg


def ngspice_prc(sim, res, cj, nper=12, tmax_div=16000):
    """J per period of ngspice started on the orbit res (None without ngspice)"""
    if NGSPICE is None:
        return None
    os.makedirs(SPICE_DIR, exist_ok=True)
    cir = os.path.join(SPICE_DIR, 'prc_cj%.0e_%d.cir' % (cj, tmax_div))
    dat = to_ngspice(FX.dump_sim(sim), res.x0, sim.net.x_names, nper, cir, tmax_div=tmax_div)
    p = subprocess.run([str(NGSPICE), '-b', os.path.basename(cir)], cwd=os.path.dirname(cir), capture_output=True,
                       text=True, timeout=1800, errors='replace')
    if p.returncode != 0 or not os.path.exists(dat):
        return None
    a = np.loadtxt(dat, skiprows=1)
    t, y = a[:, 0], a[:, 1]
    T = sim.T
    out = []
    for k in range(nper):
        m = (t >= k * T - 1e-18) & (t <= (k + 1) * T + 1e-18)
        out.append(np.trapz(y[m], t[m]) / T)
    return np.array(out)


def test_n5_prc_cj():
    print('N5 PRC (V_F = 0 rectifier + C_j, r_on 1 mOhm) vs ngspice: no silent error above 1e-6')
    for cj in (1e-13, 1e-12, 1e-11):
        s, kJ = prc(P, cj)
        r = quiet(s.steady_state)
        au = r.info['complementarity']
        J = r.avg('Vo.i') * kJ
        stored = REF['N5']['%.0e' % cj]
        U.check_true('N5 C_j %.0e: a stored orbit exists' % cj, stored is not None)
        ok3 = None if stored is None else stored['audit_ok']
        if stored is not None:
            U.check('N5 C_j %.0e: orbit = stored (J)' % cj, J, stored['J'], rtol=1e-9)
        io = ngspice_prc(s, r, cj)
        if io is None:
            U.skip('N5 C_j %.0e ngspice cross-check' % cj, U.TP.skip_reason('ngspice') or 'ngspice run produced no output')
            continue
        Js = float(np.mean(io[-5:])) * kJ
        dev = J / Js - 1.0
        print('    C_j %.0e: engine J %.9f, ngspice (periods 8-12) %.9f, engine / ngspice - 1 = %+.2e; audit ok %s '
              '(worst %.3g, reverse charge %.2e of %s), stored orbit audit ok %s' % (cj, J, Js, dev, au['ok'], au['worst'],
                                                                     au['reverse_charge'], au['reverse_diode'], ok3))
        U.check_true('N5 C_j %.0e: no silent error (|dev| %.1e <= 1e-6 or the audit fails)' % (cj, abs(dev)),
                     abs(dev) <= 1e-6 or not au['ok'])
        U.check_true('N5 C_j %.0e: deviation from ngspice below 3e-5' % cj,
                     abs(dev) < 3e-5, '%.2e' % dev)
        if cj == 1e-12:
            U.check_true('N5 C_j 1e-12: the audit reports the sliding diode (reverse charge > 1e-6)',
                         au['reverse_charge'] > 1e-6 and au['reverse_diode'] == 'D1', str(au['reverse_charge']))
            if ok3 is not None:
                U.check_true('N5 C_j 1e-12: the stored orbit passes the audit while %.1e off' % dev,
                             ok3 and abs(dev) > 1e-5)


# ------------------------------------------------------------------ N3
def test_n3_bit_identity():
    print('N3 circuits without near-ideal diodes: bit-identical to the stored orbits')
    for name in ('fb_tank_jump', 'lcc_tau_f188k', 'doubler_jump_0p4171', 'dcx_warm', 'cw3_ron10'):
        d = FX.load(name)
        st = d['states']
        kw = dict(x0=np.array(st['x0']), key0=tuple(st['key0'])) if st.get('x0') is not None and 'key0' in st else {}
        r = quiet(FX.load_sim(d, P).steady_state, tol=1e-9, **kw)
        ref = REF['N3'][name]
        U.check_true('N3 %s: orbit bit-identical to the stored one' % name,
                     np.array_equal(r.x0, np.array(ref['x0'])) and r.info['iterations'] == ref['iterations'])
    # W2 Greinacher (half bridge, 20 uH + 10 nF, C_j), cold start and a V_in step
    for PM in (P,):
        T = 1 / 50e3
        ck = PM.Circuit('Greinacher')
        ck.V('Vin', 'p', '0', 1000.0)
        ck.SW('S1', 'p', 'h', 0.5, 1e9, 'g1')
        ck.SW('S2', 'h', '0', 0.5, 1e9, 'g2')
        ck.R('Rsrc', 'h', 'h1', 20.0)
        ck.L('Lsrc', 'h1', 'ac', 20e-6)
        ck.C('Ca1', 'ac', 'a1', 10e-9)
        ck.D('Da1', '0', 'a1', 1.0, 2.0, 1e10)
        ck.R('Rja1', '0', 'ja1', 10.0)
        ck.C('Cja1', 'ja1', 'a1', 5e-12)
        ck.D('Db1', 'a1', 'd1', 1.0, 2.0, 1e10)
        ck.R('Rjb1', 'a1', 'jb1', 10.0)
        ck.C('Cjb1', 'jb1', 'd1', 5e-12)
        ck.C('Cd1', '0', 'd1', 10e-9)
        ck.R('Rload', 'd1', '0', 200e3)
        s = PM.Simulator(ck, T, PM.halfbridge(T, dead=0.0, phase=T / 4))
        rc = quiet(s.steady_state)
        ck.set('Vin', 900.0)
        rw = quiet(s.steady_state, x0=rc.x0, key0=rc.key_start)
    U.check_true('N3 W2 Greinacher: cold and warm orbits bit-identical to the stored ones',
                 np.array_equal(rc.x0, np.array(REF['N3_W2']['cold'])) and
                 np.array_equal(rw.x0, np.array(REF['N3_W2']['warm'])))


# ------------------------------------------------------------------ A1
def test_a1_attributes():
    print('A1 ConvergenceError attributes at every raise site')
    for cls in (P.ConvergenceError, P.StructureError):
        e = cls('x')
        U.check_true('A1 %s class defaults engine_errors 0, last_engine_error None, subharmonic None' % cls.__name__,
                     e.engine_errors == 0 and e.last_engine_error is None and e.subharmonic is None)
    d = FX.load('cw3_ron10')

    def forced(*a, **k):
        err = P.ConvergenceError('forced failure of the direct solve')
        err.engine_errors, err.last_engine_error, err.subharmonic = 3, 'ConsistencyError: forced', 2
        raise err
    s = FX.load_sim(d, P)
    s._steady_state_core = forced
    try:
        quiet(s.steady_state, homotopy='Vin')
        e = None
    except P.ConvergenceError as e_:
        e = e_
    U.check_true('A1 homotopy failed too: ConvergenceError with engine_errors >= 3 (direct + march), the direct '
                 'solve\'s subharmonic 2, a last engine error, chained to the continuation error',
                 e is not None and e.engine_errors >= 3 and e.subharmonic == 2 and e.last_engine_error is not None
                 and isinstance(e.__cause__, P.ConvergenceError), repr(e)[:160] if e else 'no error')
    s = FX.load_sim(d, P)
    s.steady_state = forced
    try:
        quiet(P.continuation, s, 'Vin', 40.0, start=48.0, max_halvings=2)
        e = None
    except P.ConvergenceError as e_:
        e = e_
    U.check_true('A1 continuation failure: engine_errors = failed steps, last_engine_error = the last step\'s error, '
                 'subharmonic None', e is not None and e.engine_errors >= 1 and 'forced' in str(e.last_engine_error)
                 and e.subharmonic is None, repr(e)[:160] if e else 'no error')


# ------------------------------------------------------------------ A2
def hyst_buck(PM, vth=-2.0, both=False):
    """synchronous hysteretic buck (v(o) between 4 and 5.5 V) into C1 || R1; the switching node drives a sense tank
    L2-R2-C2 that rings twice through vth in every off time; section triggers: 'sec' = v(t) falling through vth (twice
    per period, same discrete structure), 'mid' (both=True) = v(o) crossing 4.75 V in both directions"""
    ck = PM.Circuit('sync hysteretic buck + ringing sense tank')
    ck.V('Vin', 'p', '0', 10.0)
    ck.SW('S1', 'p', 'x', ron=0.01, roff=1e9, gate='g')
    ck.SW('S2', 'x', '0', ron=0.01, roff=1e9, gate='gn')
    ck.L('L1', 'x', 'o', 10e-6)
    ck.C('C1', 'o', '0', 100e-9)
    ck.R('R1', 'o', '0', 300.0)
    ck.L('L2', 'x', 't1', 4e-6)
    ck.R('R2', 't1', 't', 5.0)
    ck.C('C2', 't', '0', 10e-9)
    ck.SW('Sa', 'o', 'oa', ron=1.0, roff=1e9, gate='aux')
    ck.R('Ra', 'oa', '0', 1e12)
    sim = PM.Simulator(ck, 5e-6, {}, steps=200)
    sim.add_trigger('on', 'v(o)', 'g', 1, direction=-1, const=-4.0)
    sim.add_trigger('on_lo', 'v(o)', 'gn', 0, direction=-1, const=-4.0)
    sim.add_trigger('off', 'v(o)', 'g', 0, direction=+1, const=-5.5)
    sim.add_trigger('off_lo', 'v(o)', 'gn', 1, direction=+1, const=-5.5)
    sim.add_trigger('sec', 'v(t)', 'aux', 1, direction=-1, const=-vth)
    if both:
        sim.add_trigger('mid', 'v(o)', 'aux', 1, direction=0, const=-4.75)
    return sim


def test_a2_autonomous_period_k():
    print('A2 period-k diagnosis of steady_state_autonomous (self-oscillating converter)')
    sim = hyst_buck(P)
    r1 = quiet(sim.steady_state_autonomous, 'on', x0={'C1.v': 4.5}, gv0={'g': 1, 'gn': 0, 'aux': 1})
    T1, P1 = r1.info['period'], r1.power('R1')
    print('    period-1 orbit at section on: period %.9g us, P(R1) %.9g W' % (T1 * 1e6, P1))
    tr = quiet(sim.transient, 4 * T1, x0=r1.x0, key0=r1.key_start, gv0=r1.info['gv0'], nsamp=50)
    nsec = sum(1 for ev in tr.events if any(tg[1] == 'sec' for tg in ev['triggered']))
    U.check_true('A2 the section trigger sec fires twice per period (%d firings in 4 periods)' % nsec, nsec == 8)
    t0 = time.perf_counter()
    try:
        quiet(sim.steady_state_autonomous, 'sec', x0=r1.x0, gv0=r1.info['gv0'], max_transient=200)
        e = None
    except P.ConvergenceError as e_:
        e = e_
    print('    section sec, nper 1: %s (%.1f s): subharmonic %s' % (type(e).__name__ if e else 'converged',
                                                                   time.perf_counter() - t0,
                                                                   getattr(e, 'subharmonic', None)))
    U.check_true('A2 sec, nper 1: ConvergenceError with subharmonic 2 and the hint nper=2, attributes present',
                 e is not None and e.subharmonic == 2 and 'nper=2' in str(e) and e.engine_errors >= 0
                 and hasattr(e, 'last_engine_error'))
    U.check_true('A2 the message ends with the residual history (parsed after \'converged \')',
                 e is not None and isinstance(eval(str(e).split('converged ')[1]), list))
    r2 = quiet(sim.steady_state_autonomous, 'sec', x0=r1.x0, gv0=r1.info['gv0'], nper=2)
    U.check('A2 sec, nper 2: period = the period-1 orbit at section on', r2.info['period'], T1, rtol=1e-9)
    U.check('A2 sec, nper 2: load power = that of the period-1 orbit', r2.power('R1'), P1, rtol=1e-9)
    sim = hyst_buck(P, both=True)
    try:
        quiet(sim.steady_state_autonomous, 'mid', x0=r1.x0, gv0=r1.info['gv0'])
        e = None
    except P.ConvergenceError as e_:
        e = e_
    U.check_true('A2 mid (both edges): StructureError, cycle 2, subharmonic 2, hint nper=2',
                 isinstance(e, P.StructureError) and e.cycle == 2 and e.subharmonic == 2 and 'nper=2' in str(e),
                 repr(e)[:120] if e else 'no error')
    r3 = quiet(sim.steady_state_autonomous, 'mid', x0=r1.x0, gv0=r1.info['gv0'], nper=2)
    U.check('A2 mid, nper 2: period = the period-1 orbit at section on', r3.info['period'], T1, rtol=1e-9)
    U.check('A2 mid, nper 2: load power = that of the period-1 orbit', r3.power('R1'), P1, rtol=1e-9)
    # attributes of the autonomous 'not converged' raise without a diagnosis (one iteration, unreachable tol)
    sim = hyst_buck(P)
    try:
        quiet(sim.steady_state_autonomous, 'on', x0=r1.x0 * (1 + 1e-6), gv0=r1.info['gv0'], max_iter=1, n_init=0,
              max_transient=0, tol=1e-300)
        e = None
    except P.ConvergenceError as e_:
        e = e_
    U.check_true('A2 autonomous not converged (iteration limit): attributes present, message unchanged '
                 '(no diagnosis)', e is not None and e.subharmonic is None and e.engine_errors == 0 and
                 str(e).startswith('autonomous steady state not converged ['), str(e)[:80] if e else 'no error')


# ------------------------------------------------------------------ A3
def test_a3_input_errors():
    print('A3 InputError raised at once')
    d = FX.load('cw3_ron10')
    s = FX.load_sim(d, P)
    n = len(s.state_names)
    for lab, kw in (('x0 of the wrong length', dict(x0=np.zeros(n - 1))), ('nper = 0', dict(nper=0))):
        t0 = time.perf_counter()
        try:
            quiet(s.steady_state, homotopy='Vin', **kw)
            e = None
        except P.PWLError as e_:
            e = e_
        U.check_true('A3 steady_state(homotopy=) with %s: InputError at once (%.2f s)' % (lab, time.perf_counter() - t0),
                     isinstance(e, P.InputError) and 'homotopy' not in str(e), repr(e)[:120] if e else 'no error')
    try:
        quiet(P.continuation, s, 'Vin', 40.0, start=48.0, x0=np.zeros(n - 1))
        e = None
    except P.PWLError as e_:
        e = e_
    U.check_true('A3 continuation with x0 of the wrong length: InputError, no step halving',
                 isinstance(e, P.InputError), repr(e)[:120] if e else 'no error')
    sim = hyst_buck(P)
    try:
        quiet(sim.steady_state_autonomous, 'nonexistent', x0={'C1.v': 4.5})
        e = None
    except P.PWLError as e_:
        e = e_
    U.check_true('A3 steady_state_autonomous with an unknown section trigger: InputError', isinstance(e, P.InputError))
    try:
        quiet(sim.steady_state_autonomous, 'on', x0={'C1.v': 4.5}, nper=0)
        e = None
    except P.PWLError as e_:
        e = e_
    U.check_true('A3 steady_state_autonomous nper = 0: InputError (no n_init retry)', isinstance(e, P.InputError) and
                 not hasattr(e, 'n_init_retry_error'))


# ------------------------------------------------------------------ J1
def clamp(PM, va0, ron=0.0, il0=1.0):
    ckt = PM.Circuit('clamp')
    ckt.V('Vb', 'b', '0', 10.0)
    ckt.C('C1', 'a', '0', 2e-9, v0=va0)
    ckt.C('C2', 'a', 'b', 1e-9, v0=va0 - 10.0)
    ckt.D('D', '0', 'a', vf=0.7, ron=ron, roff=PM.INF)
    ckt.L('L', 'a', '0', 10e-6, i0=il0)
    return PM.Simulator(ckt, 40e-6, None, steps=400)


def test_j1_start_jumps():
    print('J1 start jumps of the ordinary start projection')
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        r = clamp(P, -5.0).transient(20e-6, nsamp=400)
    j, je = r.info['start_jumps'], r.info['start_jump_energy']
    print('    start_jumps %s; start_jump_energy %s' % (j, je))
    U.check_true('J1 clamp start 4.3 V beyond the clamp: one jump reported, warned',
                 len(j) == 1 and len(je) == 1 and any('impulsive' in str(w.message) for w in wl))
    e_r = 0.5 * 3e-9 * 4.3 ** 2
    e_v = 0.7 * 3e-9 * 4.3
    U.check('J1 resistive energy (C1 + C2) 4.3^2 / 2', j[0][1], e_r, rtol=1e-12)
    U.check('J1 threshold loss V_F dQ = 0.7 V x 12.9 nC', je[0][2], e_v, rtol=1e-12)
    st = r.state('start')
    U.check('J1 v_C1 after the jump = -V_F', st['C1.v'], -0.7, atol=1e-12)
    tw = 1e-11
    rr = quiet(clamp(P, -5.0, ron=1e-7).transient, tw, nsamp=4)
    e_rel = rr.energy('D') - 0.7 * 1.0 * tw        # minus the inductor current's V_F i_L t over the window
    print('    regularised relaxation (r_on 1e-7 ohm, 10 ps): diode energy %.6e J (minus V_F i_L t: %.6e J), reported '
          'total %.6e J' % (rr.energy('D'), e_rel, je[0][3]))
    U.check('J1 total = dissipation of the r_on -> 0 relaxation', je[0][3], e_rel, rtol=1e-6)
    # an ideal switch closed at t = 0 between two capacitors at different voltages
    ck = P.Circuit('sw')
    ck.C('C1', 'a', '0', 2e-9, v0=10.01)
    ck.C('C2', 'b', '0', 1e-9, v0=10.0)
    ck.SW('S', 'a', 'b', ron=0.0, roff=P.INF, gate='g')
    ck.R('R', 'a', '0', 1e6)
    s = P.Simulator(ck, 1e-6, {'g': 1})
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        r = s.transient(1e-6, nsamp=10)
    j = r.info['start_jumps']
    U.check_true('J1 switch closed at t = 0 between 10.01 V / 10 V: one jump reported and warned', len(j) == 1 and
                 any('impulsive' in str(w.message) for w in wl), str(j))
    U.check('J1 its energy C1 C2 / (C1 + C2) dV^2 / 2', j[0][1], 0.5 * (2e-9 * 1e-9 / 3e-9) * 0.01 ** 2, rtol=1e-9)
    # consistent start: nothing reported, end state and event times as stored
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        r = clamp(P, -0.5, il0=0.2).transient(20e-6, nsamp=200)
    U.check_true('J1 consistent start: no jump, no warning', not r.info['start_jumps'] and
                 not any('impulsive' in str(w.message) for w in wl))
    ref = REF['J1_consistent']
    U.check_true('J1 consistent start: end state and event times bit-equal to the stored ones',
                 np.array_equal(r.x1, np.array(ref['x1'])) and [e['t'] for e in r.events] == ref['event_times'])


# ------------------------------------------------------------------ J2
def test_j2_warm_start_energy():
    print('J2 start-jump energies of the diode resolution (warm starts) vs the stored relaxation energies')
    for name in ('prc_vin_warm', 'lcc_warm', 'dcx_warm'):
        d = FX.load(name)
        sim = FX.load_sim(d, P)
        st = d['states']
        xw, kw_ = np.array(st['x0_warm']), tuple(st['key0_warm'])
        r = quiet(sim.transient, sim.T, x0=xw, key0=kw_, nsamp=20)
        j, je = r.info['start_jumps'], r.info['start_jump_energy']
        ref = REF['J2'][name]
        U.check_true('J2 %s: start_jumps (diode, resistive J) bit-equal to the stored ones' % name,
                     [list(x) for x in j] == ref['start_jumps'] and len(j) >= 1, str(j))
        U.check_true('J2 %s: start_jump_energy has one entry per jump, total = resistive + V_F dQ' % name,
                     len(je) == len(j) and all(a[0] == b[0] and a[1] == b[1] and a[3] == a[1] + a[2]
                                               for a, b in zip(je, j)))
        e_tot = sum(x[3] for x in je)
        e_vf = sum(x[2] for x in je)
        rel = {rreg: tuple(ref['relaxation']['%.0e' % rreg]) for rreg in (1e-6, 1e-7)}
        (e6, q6), (e7, q7) = rel[1e-6], rel[1e-7]
        e0 = e7 + (e7 - e6) / 9.0                # linear in r_on: Richardson extrapolation to r_on = 0
        q0 = q7 + (q7 - q6) / 9.0
        print('    %s: reported resistive %.6e J + V_F dQ %.6e J = %.6e J; relaxation r_on 1e-6 / 1e-7: %.6e / '
              '%.6e J (dev %.1e / %.1e), r_on -> 0: %.6e J' % (name, e_tot - e_vf, e_vf, e_tot, e6, e7,
                                                              e_tot / e6 - 1, e_tot / e7 - 1, e0))
        U.check_true('J2 %s: the relaxation energy tends to the reported total as r_on -> 0 (dev %.1e -> %.1e)'
                     % (name, abs(e_tot / e6 - 1), abs(e_tot / e7 - 1)),
                     abs(e_tot / e7 - 1) < 0.2 * abs(e_tot / e6 - 1) + 1e-9)
        U.check('J2 %s: total = r_on -> 0 limit of the relaxation dissipation' % name, e_tot, e0, rtol=5e-5)
        U.check('J2 %s: V_F dQ = V_F x the r_on -> 0 limit of the relaxation charge' % name, e_vf, q0, rtol=5e-5)


# ------------------------------------------------------------------ S1
def test_s1_stats():
    print('S1 stats keys')
    s = FX.load_sim(FX.load('cw3_ron10'), P)
    U.check_true('S1 stats drift_max / near_ideal exist before the first event',
                 s.stats['drift_max'] == 0.0 and s.stats['near_ideal'] == 0)


if __name__ == '__main__':
    t_all = time.perf_counter()
    print('engine', P.__file__)
    for f in (test_s1_stats, test_j1_start_jumps, test_j2_warm_start_energy, test_a3_input_errors,
              test_a1_attributes, test_n3_bit_identity, test_n2_tight, test_n4_src_vf_sweep, test_n5_prc_cj,
              test_a2_autonomous_period_k, test_n1_t20_near_ideal):
        t0 = time.perf_counter()
        try:
            f()
        except AssertionError as err:
            print('    FAILED: %s' % err)
        print('  (%s: %.1f s)' % (f.__name__, time.perf_counter() - t0), flush=True)
    print('  total %.1f s' % (time.perf_counter() - t_all))
    assert U.summary()
