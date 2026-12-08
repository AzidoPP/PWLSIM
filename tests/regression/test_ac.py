# -*- coding: utf-8 -*-
"""pwlsim -- ac_analysis (phasor analysis of the same netlist, FHA studies).

A1  LCC tank (series L_r, R_r, C_s; T-model transformer L_k1, R_p, L_m, ideal XF 1:n, R_s, L_k2;
    secondary parallel C_p with R_cp; FHA load R_e) vs the hand FHA (series / parallel impedance
    reduction, closed form); the same transformer as a coupled-inductor group (K) vs the T-model.
A2  time-domain sinusoidal steady state: an ideal half bridge (r_on = 0, r_off = inf: exact square
    wave) drives a linear network with a K-coupled transformer, an ideal 1:2 XF and a PWL
    capacitor (CQ) biased by a dc source with an ac swing inside one segment; harmonic k of the
    exact periodic steady state (Result.fourier) = ac_analysis at k f driven by harmonic k of the
    bridge voltage (k = 1, 3, 5, 7, 9).
A4  cq_capacitance: small-signal, charge- and energy-equivalent capacitance of a PWL q(v) table vs
    closed forms of the junction law at the breakpoints.
A5  the full FB LCC netlist (MOSFETs with C_oss and body diodes, FB rectifier with C_j, voltage
    sink) with states / replace (rectifier -> R_e, sink -> short): ac power balance
    P(source) = sum of the resistive losses (exact identity) and consistency with A1-type reduction.
"""
import os
import sys
import math
import warnings
import numpy as np
from tests.support import util as U
from tests.support import circuits as CC
import pwlsim as P


# ----------------------------------------------------------------------------------------- A1
def fha_tank(kform=False, q=None):
    q = q or dict(Rr=0.05, Lr=12e-6, Cs=330e-9, Lk1=1.2e-6, Rp=0.02, Lm=150e-6, N1=8.0, N2=400.0,
                  Rs=35.0, Lk2=3e-3, Rcp=5.0, Cp=150e-12, Re=60e3)
    ckt = P.Circuit('FHA LCC')
    ckt.R('Rr', 'a', 'a1', q['Rr'])
    ckt.L('Lr', 'a1', 'a2', q['Lr'])
    ckt.C('Cs', 'a2', 'a3', q['Cs'])
    if not kform:
        ckt.L('Lk1', 'a3', 'a4', q['Lk1'])
        ckt.R('Rp', 'a4', 'pm', q['Rp'])
        ckt.L('Lm', 'pm', 'b', q['Lm'])
        ckt.XF('T1', [('pm', 'b', q['N1']), ('s1', 's0', q['N2'])])
        ckt.R('Rs', 's1', 's2', q['Rs'])
        ckt.L('Lk2', 's2', 'r1', q['Lk2'])
    else:
        # coupled-inductor form of the same T model: primary L1 (a4 -> b) = Lk1 + Lm; secondary L2
        # (x2 -> s0, in the secondary loop s0 -> L2 -> x2 -> Rs -> r1 -> load -> s0) = Lk2 + n^2 Lm;
        # M = n Lm with these orientations (same port equations as the T model)
        n = q['N2'] / q['N1']
        ckt.R('Rp', 'a3', 'a4', q['Rp'])
        ckt.L('L1', 'a4', 'b', q['Lk1'] + q['Lm'])
        ckt.L('L2', 'x2', 's0', q['Lk2'] + n * n * q['Lm'])
        ckt.R('Rs', 'x2', 'r1', q['Rs'])
        ckt.K('K12', ['L1', 'L2'], [[q['Lk1'] + q['Lm'], n * q['Lm']],
                                     [n * q['Lm'], q['Lk2'] + n * n * q['Lm']]])
    ckt.R('Rcp', 'r1', 'cp', q['Rcp'])
    ckt.C('Cp', 'cp', 's0', q['Cp'])
    ckt.R('Re', 'r1', 's0', q['Re'])
    ckt.R('Rg', 's0', '0', 1e8)
    return ckt, q


def test_a1_fha():
    print('== A1 hand FHA of an LCC tank with the T-model transformer')
    ckt, q = fha_tank()
    f = np.array([40e3, 60e3, 80e3, 100e3, 140e3])
    w = 2 * np.pi * f
    V1 = 30.0 * np.exp(0.3j)                          # bridge fundamental (peak phasor)
    r = P.ac_analysis(ckt, f, drive={('a', 'b'): V1})
    n = q['N2'] / q['N1']
    # hand reduction: secondary load, reflected through the ideal transformer
    Zcp = q['Rcp'] + 1 / (1j * w * q['Cp'])
    Zload = 1 / (1 / Zcp + 1 / q['Re'])
    Zsec = q['Rs'] + 1j * w * q['Lk2'] + Zload       # seen by the secondary winding
    Zsec_p = Zsec / n ** 2                             # reflected to the primary
    Zm = 1j * w * q['Lm']
    Zp = q['Lk1'] * 1j * w + q['Rp'] + Zm * Zsec_p / (Zm + Zsec_p)
    Zin = q['Rr'] + 1j * w * q['Lr'] + 1 / (1j * w * q['Cs']) + Zp
    Iin = V1 / Zin
    Vpm = Iin * Zm * Zsec_p / (Zm + Zsec_p)            # winding voltage v(pm) - v(b)
    Is = Vpm * n / Zsec                                # secondary current (out of s1 into the load path)
    Vr = Is * Zload                                    # v(r1) - v(s0)
    U.check('A1 input impedance (max rel over 5 frequencies)',
            float(np.max(np.abs(r.zin('Vac0') - Zin) / np.abs(Zin))), 0.0, atol=1e-12)
    U.check('A1 tank current I(Lr) (max rel)', float(np.max(np.abs(r.i('Lr') - Iin) / np.abs(Iin))), 0.0,
            atol=1e-12)
    U.check('A1 secondary current I(Lk2) (max rel)', float(np.max(np.abs(r.i('Lk2') - Is) / np.abs(Is))), 0.0,
            atol=1e-12)
    U.check('A1 rectifier-input voltage v(r1) - v(s0) (max rel)',
            float(np.max(np.abs(r.value('v(r1) - v(s0)') - Vr) / np.abs(Vr))), 0.0, atol=1e-12)
    U.check('A1 load power Re |V|^2 / (2 R_e) (max rel)',
            float(np.max(np.abs(r.power('Re') - np.abs(Vr) ** 2 / (2 * q['Re'])) / (np.abs(Vr) ** 2 / (2 * q['Re'])))),
            0.0, atol=5e-12)
    U.check('A1 ideal-transformer ampere-turns N1 i1 + N2 i2 = 0 (max / N1|i1|)',
            float(np.max(np.abs(q['N1'] * r.value('T1.w0.i') + q['N2'] * r.value('T1.w1.i'))
                         / np.abs(q['N1'] * r.value('T1.w0.i')))), 0.0, atol=1e-13)
    # K-group form of the same transformer
    ck2, _ = fha_tank(kform=True)
    r2 = P.ac_analysis(ck2, f, drive={('a', 'b'): V1})
    U.check('A1 coupled inductors (K) vs T-model: input impedance (max rel)',
            float(np.max(np.abs(r2.zin('Vac0') - Zin) / np.abs(Zin))), 0.0, atol=1e-11)
    U.check('A1 K vs T-model: v(r1) - v(s0) (max rel)',
            float(np.max(np.abs(r2.value('v(r1) - v(s0)') - Vr) / np.abs(Vr))), 0.0, atol=1e-11)
    pin = 0.5 * np.real(V1 * np.conj(Iin))
    ploss = sum(r.power(nm) for nm in ('Rr', 'Rp', 'Rs', 'Rcp', 'Re', 'Rg'))
    U.check('A1 power balance: delivered = sum of resistive powers (max rel)',
            float(np.max(np.abs(ploss - pin) / pin)), 0.0, atol=5e-12)


# ----------------------------------------------------------------------------------------- A2
def test_a2_time_domain():
    print('== A2 time-domain sinusoidal steady state (harmonics of an ideal square-wave drive)')
    from .test_devices import coss_curve
    T = 1 / 50e3
    Vin = 10.0
    qv = coss_curve(C0=200e-9, V0=4.0, n=14, vmax=200.0)
    ckt = P.Circuit('AC vs TD')
    ckt.V('Vin', 'p', '0', Vin)
    ckt.SW('S1', 'p', 'h', ron=0.0, roff=P.INF, gate='g1')
    ckt.SW('S2', 'h', '0', ron=0.0, roff=P.INF, gate='g2')
    ckt.R('Rsrc', 'h', 'h1', 0.2)
    ckt.L('Lr', 'h1', 'a1', 20e-6)
    ckt.C('Cs', 'a1', 'pm', 1e-6)
    L1, L2, k = 200e-6, 5e-3, 0.98
    M = k * math.sqrt(L1 * L2)
    ckt.L('L1', 'pm', '0', L1)
    ckt.L('L2', 's1', 's2', L2)
    ckt.K('K12', ['L1', 'L2'], [[L1, M], [M, L2]])
    ckt.R('Rs', 's1', 's1a', 1.0)
    ckt.C('Cp', 's1a', 's2', 47e-9)
    ckt.R('Rl', 's1a', 's2', 50.0)
    ckt.R('Rg', 's2', '0', 1e6)
    ckt.XF('T2', [('s1a', 's2', 1.0), ('u1', '0', 2.0)])
    ckt.R('Ru', 'u1', '0', 200.0)
    # biased PWL capacitor: dc 20 V through R_b, ac coupled from h1 through C_c
    ckt.V('Vb', 'vb', '0', 20.0)
    ckt.R('Rb', 'vb', 'x', 1e3)
    ckt.C('Cc', 'h1', 'x', 10e-9)
    ckt.CQ('Cx', 'x', '0', qv, v0=20.0)
    sim = P.Simulator(ckt, T, P.halfbridge(T), steps=200)
    res = sim.steady_state(tol=1e-11)
    # the CQ stays inside one segment (linear circuit): check from the exact extrema
    vb = np.array([a for a, b in qv])
    s = int(np.searchsorted(vb, 20.0)) - 1
    pk = res.peak('Cx.v')
    U.check_true('A2 the PWL capacitor stays inside its segment [%.2f, %.2f] V' % (vb[s], vb[s + 1]),
                 vb[s] < pk['min'] and pk['max'] < vb[s + 1], 'v_x in [%.4f, %.4f] V' % (pk['min'], pk['max']))
    nh = 9
    ch = res.fourier('v(h)', nh)
    outs = ['Lr.i', 'v(x)', 'Cx.i', 'v(u1)', 'T2.w1.i', 'L2.i', 'Cp.v']
    four = {e: res.fourier(e, nh) for e in outs}
    worst = 0.0
    for kk in (1, 3, 5, 7, 9):
        r = P.ac_analysis(ckt, kk / T, drive={('h', '0'): 2 * ch[kk]}, bias={'Cx': 20.0})
        for e in outs:
            td = 2 * four[e][kk]
            ac = r.value(e)[0]
            err = abs(ac - td) / max(abs(td), 1e-300)
            worst = max(worst, err)
            U.check('A2 harmonic %d of %s: ac_analysis vs exact periodic steady state' % (kk, e), err, 0.0,
                    atol=2e-9)
    print('  worst relative difference %.1e' % worst)
    # power: sum over harmonics of the ac powers of R_l vs the exact time-domain power (Parseval,
    # 41 harmonics; the square-wave spectrum converges as 1/k^2 in power)
    nh2 = 41
    chh = res.fourier('v(h)', nh2)
    p = 0.0
    for kk in range(1, nh2 + 1, 2):
        r = P.ac_analysis(ckt, kk / T, drive={('h', '0'): 2 * chh[kk]}, bias={'Cx': 20.0})
        p += float(r.power('Rl')[0])
    U.check('A2 load power: sum of ac powers over odd harmonics <= 41 vs exact P(Rl)', p, res.power('Rl'),
            rtol=2e-4)


# ----------------------------------------------------------------------------------------- A3
def _exact_nodal(rec, xf_obj, f, V_p1, V_p2, Rload, Rref):
    """independent nodal analysis of the exact transformer model: windings (R + coupled L from
    rec['L'], rec['R']), exact capacitance network rec['caps'] (negative branches inserted
    directly), Rload sb-sa, Rref sa-0; p1, p2 driven.  Returns v(sa), v(sb)."""
    w = 2 * math.pi * f
    Lm = rec['L']
    Rp, Rs = rec['R']['R_p'], rec['R']['R_s']
    # unknown nodes
    caps = rec['caps']
    nodes = sorted(({n for k in caps for n in k} | {'sa', 'sb', 'X_p1i', 'X_sai', 'X_sbi'})
                   - {'0', 'p1', 'p2'})
    idx = {n: i for i, n in enumerate(nodes)}
    nn = len(nodes)
    A = np.zeros((nn + 2, nn + 2), complex)       # + 2 winding currents (primary, secondary)
    b = np.zeros(nn + 2, complex)
    known = {'0': 0.0, 'p1': V_p1, 'p2': V_p2}

    def y(n1, n2, yy):
        for p, q, s in ((n1, n1, 1), (n2, n2, 1), (n1, n2, -1), (n2, n1, -1)):
            if p in idx:
                if q in idx:
                    A[idx[p], idx[q]] += s * yy
                else:
                    b[idx[p]] -= s * yy * known[q]
    y('p1', 'X_p1i', 1 / max(Rp, 1e-9))
    y('sa', 'X_sai', 1 / max(Rs / 2, 1e-9))
    y('sb', 'X_sbi', 1 / max(Rs / 2, 1e-9))
    for (n1, n2), c in caps.items():
        y(n1, n2, 1j * w * c)
    y('sb', 'sa', 1 / Rload)
    y('sa', '0', 1 / Rref)
    # windings: primary X_p1i -> p2 (current ip), secondary X_sbi -> X_sai (current is)
    wind = [('X_p1i', 'p2'), ('X_sbi', 'X_sai')]
    for k_, (n1, n2) in enumerate(wind):
        r_ = nn + k_
        for node, s in ((n1, 1), (n2, -1)):
            if node in idx:
                A[idx[node], r_] += s
                A[r_, idx[node]] += s
            else:
                b[r_] -= s * known[node]
        for k2 in range(2):
            A[r_, nn + k2] -= 1j * w * Lm[k_, k2]
    sol = np.linalg.solve(A, b)
    return sol[idx['sa']], sol[idx['sb']]


def test_a4_cq_equivalents():
    print('== A4 cq_capacitance: small-signal, charge- and energy-equivalent C of a PWL table')
    C0, V0 = 2e-9, 5.0
    v = np.concatenate([[0.0], np.geomspace(0.5, 100.0, 13)])
    q = 2 * C0 * V0 * (np.sqrt(1 + v / V0) - 1)        # exact junction law at the breakpoints
    qv = list(zip(v.tolist(), q.tolist()))
    k = 7
    Vk = v[k]
    U.check('A4 charge-equivalent C at a breakpoint = Q(V)/V', P.cq_capacitance(qv, Vk, 'charge'), q[k] / Vk,
            rtol=1e-14)
    E = sum(0.5 * (q[j + 1] - q[j]) * (v[j + 1] + v[j]) for j in range(k))   # PWL: int v dq exact
    U.check('A4 energy-equivalent C at a breakpoint = 2 E(V)/V^2 (E of the PWL table)',
            P.cq_capacitance(qv, Vk, 'energy'), 2 * E / Vk ** 2, rtol=1e-13)
    c_lo = (q[k] - q[k - 1]) / (v[k] - v[k - 1])
    c_hi = (q[k + 1] - q[k]) / (v[k + 1] - v[k])
    U.check('A4 small-signal C at a breakpoint = mean of the adjacent segments',
            P.cq_capacitance(qv, Vk, 'small'), 0.5 * (c_lo + c_hi), rtol=1e-14)
    vm = 0.5 * (v[k] + v[k + 1])
    U.check('A4 small-signal C inside a segment = segment slope', P.cq_capacitance(qv, vm), c_hi, rtol=1e-14)
    # C_Q > C_E > C(V) for a junction-type curve (known ordering, Kasper et al.)
    cq_, ce_, cs_ = (P.cq_capacitance(qv, 48.0, kk) for kk in ('charge', 'energy', 'small'))
    U.check_true('A4 C_Q(48 V) > C_E(48 V) > C(48 V) for a decreasing C(V)', cq_ > ce_ > cs_,
                 'C_Q %.3f nF, C_E %.3f nF, C %.3f nF' % (cq_ * 1e9, ce_ * 1e9, cs_ * 1e9))


# ----------------------------------------------------------------------------------------- A5
def test_a5_netlist_fha():
    print('== A5 ac_analysis on the full FB LCC netlist (states / replace), power balance')
    ckt, gates, T, q = CC.lcc_fb()
    Vo, Io = q['Vo'], 0.1
    Re = 8 * Vo / (math.pi ** 2 * Io)                  # FHA resistance of the FB rectifier
    f = np.linspace(80e3, 140e3, 7)
    V1 = 4 / math.pi * q['Vin']                        # fundamental of the bridge voltage (peak)
    rep = {'D5': ('R', Re), 'D8': 'short', 'D6': 'open', 'D7': 'open', 'Vo': 'short'}
    r = P.ac_analysis(ckt, f, drive={('a', 'b'): V1}, replace=rep)
    pin = 0.5 * np.real(V1 * np.conj(-r.i('Vac0')))
    names = [e.name for e in ckt.elements if e.kind in ('R', 'SW', 'D')]
    ploss = sum(r.power(nm) for nm in names)
    U.check('A5 power balance on the full netlist: source = sum of R, SW, D powers (max rel)',
            float(np.max(np.abs(ploss - pin) / pin)), 0.0, atol=1e-10)
    U.check_true('A5 reactive elements absorb no average power (max |P| / P_in)',
                 float(np.max(np.abs(sum(r.power(e.name) for e in ckt.elements if e.kind in ('L', 'C', 'CQ')))
                              / pin)) < 1e-10)
    i_re = r.i('D5')
    print('  FHA of the netlist: |Z_in| %s Ohm, P(R_e) %s W' % (np.round(np.abs(r.zin('Vac0')), 3),
                                                              np.round(r.power('D5'), 2)))
    U.check_true('A5 rectifier-equivalent current flows (R_e replaces D5)', np.all(np.abs(i_re) > 0))


if __name__ == '__main__':
    test_a1_fha()
    test_a2_time_domain()
    test_a4_cq_equivalents()
    test_a5_netlist_fha()
    assert U.summary()
