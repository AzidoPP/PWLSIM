# -*- coding: utf-8 -*-
"""pwlsim -- consistent starts and configuration resolution on converter circuits (PRC PRC with
C_j loops / warm start / rest state, second LCC, DCX, SRC, CW ladder, LCC with tau diodes).  Every case is a frozen netlist
(tests/regression/frozen/) or a self-contained circuit.

S1  impulsive start jump, closed form: half-bridge leg with ideal (r_on = 0) body diodes and C_oss, start state with
    the low-side C_oss beyond the clamp (v = -4 V, V_F = 0.8 V) and the load current charging the node: the engine
    applies the charge-conserving projection (unique here: x = (V + V_F, -V_F)) with a UserWarning, reports the jump
    energy (closed form C (dv)^2 = 1.024e-8 J), and the post-jump LC trajectory and the Q1.bd turn-on time match the
    closed form.
S2  warm starts after a source step (PRC 41.02 V, second LCC 39 V / 0.5 kV / 160 kHz with new C_oss, DCX 31.2 V): converge
    to the cold-start orbit (states, I_o of the cold start).
S3  PRC: ideal PRC tank, FB rectifier of vf = 0 diodes with C_j loops through the sink: solves; J(C_j) decreases
    monotonically from J(0) (2.5e-5 from the r_on-free closed form); vf -> 0 continuity: J(vf = 1e-6 .. 1e-2) ->
    J(vf = 0).
S4  all gates off (PRC rest state): converges to the DC leakage equilibrium (bridge nodes at V_in/2, winding terminals
    at V_o/2, inductor currents at leakage level).
S5  tau HV diodes at the rectifier conduction threshold (LCC at 188 / 195 / 210 kHz): converges, the blocked
    rectifier leaks V_o / R_off,eq (closed form of the DC resistance network).
S6  SRC: near-ideal normalised SRC-DCM (V_F 1e-4, R_on 1e-5): solves, g within the idealisation error of the
    closed form; V_F 1e-3: g = the stored value.
S7  CW ladder: 3-diode CW ladder with near-ideal diodes (r_on 1 mOhm, V_F 0): converges from the pre-charged and the default
    start to the same orbit; the r_on 10 ohm case gives the stored I_o.
"""
from tests.support.numeric import finite_max
import math
import time
import warnings

import numpy as np

from tests.support import util as U
import pwlsim as P
from tests.support import frozen as FX



def scale_err(xa, xb):
    sc = np.maximum(np.abs(xb), 1e-3 * np.abs(xb).max())
    return float(np.max(np.abs(xa - xb) / sc))


# ------------------------------------------------------------------ S1
def leg(PM):
    ckt = PM.Circuit('leg')
    ckt.V('Vb', 'p', '0', 40.0)
    body = dict(vf=0.8, ron=0.0, roff=PM.INF)                 # ideal: no leakage (exact closed form below)
    ckt.mosfet('Q1', 'p', 'a', 'g1', ron=10e-3, coss=1e-9, body=body, roff=PM.INF)
    ckt.mosfet('Q2', 'a', '0', 'g2', ron=10e-3, coss=1e-9, body=body, roff=PM.INF)
    ckt.L('L', 'a', 'm', 10e-6, i0=-2.0)         # 2 A from the midpoint into the switching node
    ckt.V('Vm', 'm', '0', 20.0)
    T = 10e-6
    return PM.Simulator(ckt, T, {'g1': [(0.5e-6, 4.5e-6)], 'g2': [(5.5e-6, 9.5e-6)]})


def test_s1_jump():
    print('S1 impulsive start jump (ideal body diode clamp), closed form')
    x0 = {'Q1.coss.v': 44.0, 'Q2.coss.v': -4.0, 'L.i': -2.0}
    sim = leg(P)
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        res = sim.transient(0.4e-6, x0=x0, nsamp=2000)
    st = res.state('start')
    U.check('S1 Q2.coss.v after the jump = -V_F', st['Q2.coss.v'], -0.8, atol=1e-12)
    U.check('S1 Q1.coss.v after the jump = V_bus + V_F', st['Q1.coss.v'], 40.8, atol=1e-12)
    U.check('S1 inductor current unchanged by the jump', st['L.i'], -2.0, atol=1e-15)
    jumps = res.info['start_jumps']
    U.check_true('S1 one jump of Q2.bd reported', len(jumps) == 1 and jumps[0][0] == 'Q2.bd', str(jumps))
    U.check('S1 jump energy = C (3.2 V)^2 (two C_oss of 1 nF, each moved by 3.2 V)', jumps[0][1], 1e-9 * 3.2 ** 2,
            rtol=1e-12)
    U.check_true('S1 UserWarning names the jump', any('impulsive' in str(w.message) for w in wl))
    # after the jump the body diode would carry -2 A (reverse): it is off at the threshold, and the load current
    # charges the two C_oss: v(a) = -V_F + 2 A / (2 nF) t until Q1.bd clamps at V_bus + V_F (41.6 ns later)
    U.check_true('S1 no diode on after the jump', not any(res.key0[sim.net.nsw:sim.net.nsw + sim.net.nd]),
                 str(res.key0))
    # closed form after the jump: node a with C1 + C2 = 2 nF to ac ground and L = 10 uH to the 20 V midpoint:
    # v_a - 20 = A cos(w t) + B sin(w t), A = -20.8 V, B = (2 A / 2 nF) / w; Q1.bd turns on at v_a = 40.8 V
    from scipy.optimize import brentq
    w = 1.0 / math.sqrt(10e-6 * 2e-9)
    A_, B_ = -20.8, (2.0 / 2e-9) / w
    va_cf = lambda t_: 20.0 + A_ * math.cos(w * t_) + B_ * math.sin(w * t_)
    t_on = brentq(lambda t_: va_cf(t_) - 40.8, 0.0, 1e-7, xtol=1e-22, rtol=1e-15)
    ev = [e['t'] for e in res.events if ('Q1.bd', 0, 1) in e['changes']]
    U.check('S1 Q1.bd turn-on time vs the closed form of the post-jump LC trajectory', ev[0], t_on, rtol=1e-9)
    t, va = res.samples('v(a)')
    sel = t < t_on
    U.check('S1 v(a) samples before the clamp vs the closed form', float(np.max(np.abs(va[sel] - np.array(
        [va_cf(t_) for t_ in t[sel]])))), 0.0, atol=1e-9)


# ------------------------------------------------------------------ S2
def test_s2_warm():
    print('S2 warm starts after a source step (PRC, second LCC, DCX)')
    for name, ckey in (('prc_vin_warm', 'I_o_cold'), ('lcc_warm', 'I_o_cold'), ('dcx_warm', 'I_o_cold')):
        d = FX.load(name)
        st = d['states']
        xw, kw_ = np.array(st['x0_warm']), tuple(st['key0_warm'])
        sim = FX.load_sim(d, P)
        t0 = time.perf_counter()
        rw = sim.steady_state(x0=xw, key0=kw_)
        tw = time.perf_counter() - t0
        rc = sim.steady_state()
        print('    %s: warm %d it (%.2f s), start_jumps %d; cold %d it' % (name, rw.info['iterations'], tw,
                                                                       rw.info['start_jumps'], rc.info['iterations']))
        U.check_true('S2 %s: an impulsive start jump was applied' % name, rw.info['start_jumps'] >= 1)
        U.check('S2 %s: warm orbit = cold orbit (max |dx| / scale)' % name, scale_err(rw.x0, rc.x0), 0.0, atol=1e-8)
        U.check('S2 %s: I_o warm vs cold-start regression capture' % name, rw.avg('Vo.i'), st[ckey], rtol=1e-8)


# ------------------------------------------------------------------ S3
def prc(PM, cj, vf=0.0, ron=1e-3, roff=1e9, M=1.0):
    """self-contained circuit"""
    Vg, L, f0 = 100.0, 1e-3, 50e3
    C = 1 / ((2 * math.pi * f0) ** 2 * L)
    T = 1 / f0
    ckt = PM.Circuit("prc")
    ckt.V("Vg", "p", "0", Vg)
    for q, dn, sn, g in (("Q1", "p", "a", "g1"), ("Q2", "a", "0", "g2"), ("Q3", "p", "b", "g3"), ("Q4", "b", "0", "g4")):
        ckt.SW(q, dn, sn, ron=ron, roff=roff, gate=g)
    ckt.L("L", "a", "x", L)
    ckt.C("C", "x", "b", C)
    for nm, a_, k_ in (("D1", "x", "op"), ("D2", "b", "op"), ("D3", "on", "x"), ("D4", "on", "b")):
        ckt.D(nm, a_, k_, vf=vf, ron=ron, roff=roff)
        if cj:
            ckt.C("Cj" + nm, a_, k_, cj)
    ckt.V("Vo", "op", "on", M * Vg)
    ckt.R("Rref", "on", "0", 1e9)
    return PM.Simulator(ckt, T, PM.fullbridge(T, dead=0.0), steps=400), math.sqrt(L / C) / Vg


def test_s3_cj_ideal():
    print('S3 PRC L1: vf = 0 rectifier diodes with C_j loops through the sink')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        sim, kJ = prc(P, 0.0)
        J0 = sim.steady_state().avg('Vo.i') * kJ
        U.check('S3 C_j = 0: J = 0.6816858 (r_on-free closed form 0.6816901)', J0, 0.6816858, atol=5e-8)
        prev = J0
        for cj in (1e-13, 1e-12, 1e-11):
            sim, _ = prc(P, cj)
            J = sim.steady_state().avg('Vo.i') * kJ
            print('    C_j %.0e: J = %.7f' % (cj, J))
            U.check_true('S3 C_j %.0e: J decreases monotonically with C_j (%.7f < %.7f)' % (cj, J, prev),
                         J < prev and J > J0 - 1e-3)
            prev = J
        # continuity in vf (vf -> 0): the near-ideal limit
        sim, _ = prc(P, 1e-12)
        Jz = sim.steady_state().avg('Vo.i') * kJ
        Js = []
        for vf in (1e-2, 1e-4, 1e-6):
            sim, _ = prc(P, 1e-12, vf=vf)
            Js.append(sim.steady_state().avg('Vo.i') * kJ)
        print('    C_j 1e-12: J(vf = 1e-2, 1e-4, 1e-6) = %s, J(vf = 0) = %.9f' % (['%.9f' % j for j in Js], Jz))
        U.check('S3 C_j 1e-12: J(vf = 1e-6) -> J(vf = 0)', Js[-1], Jz, atol=1e-6)
        U.check_true('S3 J(vf) approaches J(0) monotonically', abs(Js[0] - Jz) > abs(Js[1] - Jz) > abs(Js[2] - Jz)
                     or abs(Js[2] - Jz) < 1e-8)


# ------------------------------------------------------------------ S4
def test_s4_rest():
    print('S4 all gates off: DC rest state (PRC circuit)')
    d = FX.load('prc_vin_warm')
    sim = FX.load_sim(d, P)
    vin = sim.ckt['Vin'].val
    vo = sim.ckt['Vo'].val
    sim.set_timing(sim.T, {g: 0 for g in ('g1', 'g2', 'g3', 'g4')})
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        res = sim.steady_state()
    print('    %d iterations, residual %.1e, error %.1e' % (res.info['iterations'], res.info['residual'],
                                                          res.info['error_estimate']))
    st = res.state('start')
    for q in ('Q1', 'Q2', 'Q3', 'Q4'):
        U.check('S4 %s.coss.v = V_in / 2 (equal R_off of the legs)' % q, st[q + '.coss.v'], vin / 2, rtol=1e-6)
    U.check('S4 v(sa) = V_o / 2 (equal R_off of the stacks)', res.avg('v(sa)'), vo / 2, rtol=1e-6)
    U.check('S4 v(sb) = V_o / 2', res.avg('v(sb)'), vo / 2, rtol=1e-6)
    il = finite_max(abs(st[nm]) for nm in sim.net.x_names if nm.endswith('.i'))
    U.check_true('S4 inductor currents at leakage level (max %.2e A)' % il, il < 1e-6)


# ------------------------------------------------------------------ S5
def test_s5_tau():
    print('S5 tau HV diodes at the rectifier conduction threshold (LCC)')
    d185 = FX.load('lcc_tau_f185k')
    for name in ('lcc_tau_f188k', 'lcc_tau_f195k', 'lcc_tau_f210k'):
        d = FX.load(name)
        sim = FX.load_sim(d, P)
        vo = sim.ckt['Vo'].val
        roff = [e for e in d['circuit']['elements'] if e['name'] == 'D1'][0]['p']['roff']
        for lab, kw in (('default', {}), ('warm 185 kHz', dict(x0=np.array(d185['states']['x0']),
                                                                key0=tuple(d185['states']['key0'])))):
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                res = sim.steady_state(tol=1e-9, nsamp=64, **kw)
            # blocked FB rectifier: op -(D1 || D2)- sa = sb (winding: dc short) -(D3 || D4)- 0, every diode R_off
            U.check('S5 %s %s: I_o = -V_o / R_off (blocked rectifier, dc network)' % (name, lab), res.avg('Vo.i'),
                    -vo / roff, rtol=1e-6)
            U.check_true('S5 %s %s: converged (error %.1e), audit clean' % (name, lab, res.info['error_estimate']),
                         res.info['error_estimate'] <= 1e-9 and res.info['complementarity']['ok'])


# ------------------------------------------------------------------ S6
def test_s6_src_dcm():
    print('S6 SRC: near-ideal normalised SRC-DCM')
    for name in ('src_xf_vf1e-04', 'src_xf_vf1e-03'):
        d = FX.load(name)
        st = d['states']
        kw = dict(tol=1e-10, max_iter=150, nsamp=400)
        F, M, gcf = st['F'], st['M'], st['g_closed']
        sim = FX.load_sim(d, P)
        res = sim.steady_state(**kw)
        g = res.power('Vo') / M / (4 * F / math.pi)
        print('    %s: g = %.6f (closed form %.6f), %d iterations' % (name, g, gcf, res.info['iterations']))
        if name.endswith('1e-04'):
            # idealisation error ~ V_F / V (the V_F 1e-3 case is 8.5e-4 off)
            U.check('S6 V_F 1e-4, R_on 1e-5: g vs the lossless closed form', g, gcf, atol=2e-4)
            U.check_true('S6 audit clean', res.info['complementarity']['ok'])
            # physical check of the orbit: 200 transient periods from it stay on it (|mu|max 0.9895)
            o = sim.transient(200 * sim.T, x0=res.x0, key0=res.key_start, record=False)
            U.check('S6 V_F 1e-4: 200-period transient from the orbit, max |dx| / scale', scale_err(o['x'], res.x0),
                    0.0, atol=1e-8)
        else:
            U.check('S6 V_F 1e-3: g = the stored value 0.994965', g, 0.994965, atol=1e-6)


# ------------------------------------------------------------------ S7
def test_s7_cw3():
    print('S7 CW ladder: 3-diode CW ladder with near-ideal diodes')
    out = {}
    for name in ('cw3_ron0.001', 'cw3_ron10'):
        d = FX.load(name)
        pre = d['states']['pre']
        sinks = d['sinks']
        for lab, x0 in (('pre-charged', pre), ('default', None)):
            sim = FX.load_sim(d, P)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                res = sim.steady_state(x0=x0, tol=1e-9, nsamp=64)
            io = sum(res.avg(nm + '.i') for nm in sinks)
            out[(name, lab)] = io
            print('    %s %s: I_o %.9f A, %d iterations, audit %s' % (name, lab, io, res.info['iterations'],
                                                                     res.info['complementarity']['ok']))
            U.check_true('S7 %s %s: audit clean' % (name, lab), res.info['complementarity']['ok'])
        U.check('S7 %s: pre-charged and default starts reach the same orbit' % name, out[(name, 'default')],
                out[(name, 'pre-charged')], rtol=1e-7)
    U.check('S7 r_on 10 ohm: I_o regression capture (0.064707 A)', out[('cw3_ron10', 'default')],
            FX.load('cw3_ron10')['states']['I_o'], rtol=1e-7)


if __name__ == '__main__':
    t_all = time.perf_counter()
    print('engine', P.__file__)
    test_s1_jump()
    test_s2_warm()
    test_s3_cj_ideal()
    test_s4_rest()
    test_s5_tau()
    test_s6_src_dcm()
    test_s7_cw3()
    print('  total %.1f s' % (time.perf_counter() - t_all))
    assert U.summary()
