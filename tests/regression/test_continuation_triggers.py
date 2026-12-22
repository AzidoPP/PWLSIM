# -*- coding: utf-8 -*-
"""pwlsim -- transient continuation, delayed comparators, autonomous acceptance and symmetry checks.  References are
closed forms or exact self-consistency checks (a one-period transient from the returned orbit, the
full-period solve of the same netlist), never the code path under test.

X1  transient continuation: Result.final_gv is the gate vector at t_end+ (the scheduled edges at
    t_end applied); chained transients with gv0 = final_gv (+ key0, pending0, suppress0) equal one
    long transient: clocked PCM buck with slope compensation (blocks of T and of 1.7 T), full bridge
    with dead time (edges at t = kT).
X2  delayed comparator longer than T/2 on an unstable period-1 orbit (clocked PCM buck, D = 0.705, no
    slope compensation, multiplier -m2/m1 = -2.39): (a) the closed-form orbit is a periodic solution of
    the netlist; (b) from the default start the transient settles to no period-1 orbit: the plain
    solve returns the periodic attractor (period 2 / 3, info['attractor']) or names the drift of a
    current that escapes the comparator (UnstableOrbitError, attractor 'drift'), and Newton
    (orbit='any') raises StructureError, a ConvergenceError, with the detected cycle; (c) continuation() in the delay from 0.05 T reaches the closed form on four paths
    (failed steps halved, shooting origin carried); (d) steady_state(homotopy=...) in the delay; (e)
    steady_state(record=False) with a shifted shooting origin returns x0 at t = 0 (= record=True).  The
    unstable orbit is solved with orbit='any' throughout.
X3  steady_state_autonomous accepts on the residual AND the Newton correction: hysteretic buck into
    C_o || R_L (tau 145 and 1449 periods): charge balance avg i_L = avg v_o / R_L to 1e-8, the error
    estimate <= tol; self-oscillating current-fed push-pull with an RC output (tau 376 periods)
    started from a 30-period transient (V_o 0.3 % off): converges, charge balance to 1e-8.
X4  steady_state(symmetry=True) after a source change that breaks the declared symmetry (split-bus
    half-bridge LLC, one rail changed): SymmetryError (record True / False); symmetry='fallback'
    returns the full-period solution.
X5  info['symmetry_error'] (full-period Newton correction of the symmetric solution) vs the actual
    distance to the full-period orbit (DAB with an asymmetric C_oss 1e-4): within a factor 1.5; an
    exactly symmetric DAB is accepted without warning, a 1e-3 asymmetry raises SymmetryError.
X6  steady_state_autonomous: Result.key_start / final_key, info['key'] (also record=False); the
    one-period transient from (x0, key_start, gv0, pending0, suppress0) closes.
X7  ac_analysis: states / replace / bias given for elements they do not apply to raise PWLError.
X8  SweepPool / sweep default solve: points are absolute (values / timing set by earlier points of a
    worker are restored to the build() values): results independent of the chain grouping.
X11 continuation on a log path ends at exactly param = target.
"""
from tests.support.numeric import finite_max
import time
import warnings
import numpy as np
from tests.support import internals
from tests.support import util as U
import pwlsim as P

# ------------------------------------------------------------------ clocked PCM buck (X1, X2)
VIN, VO, VF, LL, FS = 40.0, 28.0, 0.7, 20e-6, 100e3
T = 1 / FS
M1, M2 = (VIN - VO) / LL, (VO + VF) / LL           # inductor slopes on / off [A/s]
DD = M2 / (M1 + M2)                                 # CCM duty (volt-second balance) = 0.705
PHI_OFF = DD * T
A_SC = 0.4                                          # slope compensation (X1): ramp Cr, reset each period
M_R = (M1 + M2) / A_SC - M1
CR, RR, TR_, IR = 1e-9, 1.0, 0.02 * T, 1e-3
KS = M_R * CR / IR


def pcm(td, phi, ipk, comp=False):
    """buck with ideal parts, gate on at phi (max duty 0.95), comparator i_L (+ ramp) = ipk turns it
    off after the delay td"""
    ckt = P.Circuit('pcm buck')
    ckt.V('Vin', 'in', '0', VIN)
    ckt.SW('S', 'in', 'sw', ron=0.0, roff=1e12, gate='g')
    ckt.D('D', '0', 'sw', vf=VF, ron=0.0, roff=1e12)
    ckt.L('L', 'sw', 'o', LL)
    ckt.V('Vo', 'o', '0', VO)
    gates = {'g': [(phi, phi + 0.95 * T)]}
    expr = 'L.i'
    if comp:
        ckt.I('Ir', '0', 'r', IR)
        ckt.C('Cr', 'r', '0', CR)
        ckt.SW('Sr', 'r', 'r1', ron=0.0, roff=1e15, gate='gr')
        ckt.R('Rr', 'r1', '0', RR)
        gates['gr'] = [(phi, phi + TR_)]
        expr = 'L.i + %.17g*Cr.v' % KS
    sim = P.Simulator(ckt, T, gates, steps=100)
    sim.add_trigger('peak', expr, 'g', 0, direction=+1, const=-ipk, delay=td)
    return sim


def pcm_orbit(td, phi, ipk):
    """closed-form period-1 CCM orbit without compensation: off at phi + D T (volt-second balance),
    so the crossing that switches this period off happened td earlier: t_c = D T - (td mod T) after
    an on edge, i0 = ipk - m1 t_c; i_L(0) and the actions pending at t = 0 (crossings phi + t_c + m T
    before 0 whose action phi + t_c + m T + td is after 0)"""
    tc = PHI_OFF - td % T
    i0 = ipk - M1 * tc
    assert 0.0 < tc and i0 > 0.0, (td, tc, i0)
    ip = i0 + M1 * PHI_OFF
    s0 = (-phi) % T
    il0 = i0 + M1 * s0 if s0 < PHI_OFF else ip - M2 * (s0 - PHI_OFF)
    pend = sorted(phi + tc + m * T + td for m in range(-30, 31) if phi + tc + m * T < 0.0 < phi + tc + m * T + td)
    return dict(il0=il0, ip=ip, pend=pend)


def chained(sim, t_blocks, nsamp=10):
    x, kk, gv, pend, sp = None, None, None, None, None
    t0 = 0.0
    e_in = 0.0
    for tb in t_blocks:
        tr = sim.transient(t0 + tb, t0=t0, x0=x, key0=kk, gv0=gv, pending0=pend, suppress0=sp, record=True,
                           nsamp=nsamp)
        x, kk, gv, pend, sp = tr.x1, tr.final_key, tr.final_gv, tr.final_pending, tr.final_suppress
        e_in += tr.energy('Vin')
        t0 += tb
    return x, e_in, tr


def test_x1_continuation():
    print('== X1 transient continuation with gv0 = final_gv (edges at the block boundary)')
    sim = pcm(0.05 * T, 0.0, 45.0, comp=True)
    one = sim.transient(12 * T, record=True, nsamp=10)
    x, e, tr = chained(sim, [T] * 12)
    U.check_true('X1 final_gv at t = kT is the schedule at kT+ (gate on edge applied)',
                 list(tr.final_gv) == [1, 1], str(list(tr.final_gv)))
    rel = float(np.max(np.abs(x - one.x1) / np.maximum(np.abs(one.x1), 1e-3)))
    U.check('X1 PCM buck: 12 chained 1-period transients vs one 12 T transient (max rel state)', rel, 0.0,
            atol=1e-12)
    U.check('X1 PCM buck: input energy chained vs one', e, one.energy('Vin'), rtol=1e-12)
    sim = pcm(0.6 * T, 0.5 * T, 45.0, comp=True)
    one = sim.transient(7 * 1.7 * T, record=True, nsamp=10)
    x, e, tr = chained(sim, [1.7 * T] * 7)
    rel = float(np.max(np.abs(x - one.x1) / np.maximum(np.abs(one.x1), 1e-3)))
    U.check('X1 PCM buck td 0.6 T: 7 chained 1.7 T blocks vs one transient (max rel state)', rel, 0.0, atol=1e-12)
    # full bridge with dead time into a series R-L-C load: the low-side turn-offs at t = kT
    ckt = P.Circuit('full bridge')
    ckt.V('Vin', 'p', '0', 48.0)
    body = dict(vf=0.8, ron=5e-3, roff=1e9)
    for q_, d_, s_, g_ in (('Q1', 'p', 'a', 'g1'), ('Q2', 'a', '0', 'g2'), ('Q3', 'p', 'b', 'g3'),
                           ('Q4', 'b', '0', 'g4')):
        ckt.mosfet(q_, d_, s_, g_, 10e-3, 1e-9, body)
    ckt.L('Lr', 'a', 'a1', 10e-6)
    ckt.C('Cr', 'a1', 'a2', 0.5e-6)
    ckt.R('Rl', 'a2', 'b', 2.0)
    Tb = 1 / 50e3
    sim = P.Simulator(ckt, Tb, P.fullbridge(Tb, dead=0.02 * Tb))
    one = sim.transient(6 * Tb, record=True, nsamp=10)
    x, e, tr = chained(sim, [Tb] * 6)
    U.check_true('X1 full bridge: final_gv at t = kT = schedule at 0+', np.array_equal(tr.final_gv, internals.gate_vector(sim)),
                 '%s vs %s' % (list(tr.final_gv), list(internals.gate_vector(sim))))
    # the integrals of this circuit (C_oss with 10 mOhm, body diodes with 1e9 ohm) resolve to about 30 x
    # info['stiffness'] = 30 eps |lambda|max h (3.3e-12 here): splitting the same run at T / 2, T or 3 T, or
    # running it on the other backend, moves the input energy by 3e-12 .. 3e-11
    U.check('X1 full bridge: 6 chained periods vs one 6 T transient, input energy', e, one.energy('Vin'),
            rtol=30 * one.info['stiffness'])
    rel = float(np.max(np.abs(x - one.x1) / np.maximum(np.abs(one.x1), 1e-3 * np.max(np.abs(one.x1)))))
    U.check('X1 full bridge: chained vs one, max rel state', rel, 0.0, atol=1e-10)
    # the raw dict of record=False carries the same vector ('gv' = 'gv_next'), chaining raw dicts is exact too
    out = sim.transient(Tb, record=False)
    U.check_true("X1 transient(record=False)['gv'] = ['gv_next'] = final_gv",
                 np.array_equal(out['gv_next'], tr.final_gv) and np.array_equal(out['gv'], tr.final_gv), '')
    o, xr = None, None
    for k in range(6):
        o = sim.transient((k + 1) * Tb, t0=k * Tb, x0=xr, key0=None if o is None else o['key'],
                          gv0=None if o is None else o['gv'], record=False)
        xr = o['x']
    rel = float(np.max(np.abs(xr - one.x1) / np.maximum(np.abs(one.x1), 1e-3 * np.max(np.abs(one.x1)))))
    U.check('X1 full bridge: 6 chained raw record=False blocks (gv0 = o[gv]) vs one transient', rel, 0.0, atol=1e-10)


def pcm_check(tag, res, r, tol_i=2e-9):
    il0 = res.value('L.i', 'start')
    U.check('%s: i_L(0) vs closed form' % tag, il0, r['il0'], rtol=tol_i)
    U.check('%s: i_L peak vs closed form' % tag, res.peak('L.i')['max'], r['ip'], rtol=tol_i)
    pe = res.info['pending']
    U.check_true('%s: pending actions at t = 0 = closed form' % tag,
                 len(pe) == len(r['pend']) and all(abs(p_[0] - q_) < 2e-15 for p_, q_ in zip(pe, r['pend'])),
                 '%s vs %s' % ([round(p_[0] * 1e6, 9) for p_ in pe], [round(q_ * 1e6, 9) for q_ in r['pend']]))


def test_x2_delays():
    print('== X2 long comparator delays on an unstable orbit (PCM buck without slope compensation)')
    ipk = 5.0
    for td_f, phi_f in ((0.6, 0.0), (0.6, 0.5), (1.3, 0.0)):
        td, phi = td_f * T, phi_f * T
        r = pcm_orbit(td, phi, ipk)
        sim = pcm(td, phi, ipk)
        tr = sim.transient(T, x0={'L.i': r['il0']}, pending0=[(tp, 'g', 0) for tp in r['pend']], record=True)
        U.check('X2a td %.2f T phi %.1f T: closed-form orbit closes over T' % (td_f, phi_f), tr.value('L.i', 'end'),
                r['il0'], rtol=2e-9)
        # the period-1 orbit is unstable (multiplier -m2/m1 = -2.39): the transient from the default start never
        # settles to it; the plain solve returns the attractor it settles to instead (td 0.6 T phi 0: period 2;
        # td 1.3 T: period 3), or, where the current escapes above i_pk at full duty (phi 0.5 T: no comparator crossing
        # any more, i_L grows by a fixed amount per period), UnstableOrbitError naming the drift; Newton's route
        # (orbit='any') from that start meets a discrete structure that cycles (StructureError with the cycle)
        want = {(0.6, 0.0): 2, (0.6, 0.5): 'drift', (1.3, 0.0): 3}[(td_f, phi_f)]
        err, res = None, None
        try:
            res = sim.steady_state()
        except P.PWLError as e_:
            err = e_
        if want == 'drift':
            U.check_true('X2b td %.2f T phi %.1f T: default start -> UnstableOrbitError (a ConvergenceError) naming '
                         'the drift' % (td_f, phi_f), isinstance(err, P.UnstableOrbitError) and
                         isinstance(err, P.ConvergenceError) and err.attractor == 'drift' and 'L.i' in str(err),
                         '%s %s' % (type(err).__name__, getattr(err, 'attractor', None)))
        else:
            att = res.info.get('attractor') if res is not None else None
            U.check_true('X2b td %.2f T phi %.1f T: default start -> the period-%d attractor, stable'
                         % (td_f, phi_f, want), att is not None and att['periods'] == want and
                         res.info['floquet']['stability'] == 'stable', '%s %s' % (type(err).__name__, att))
        err = None
        try:
            sim.steady_state(orbit='any')
        except P.PWLError as e_:
            err = e_
        U.check_true("X2b td %.2f T phi %.1f T: default start, orbit='any' -> StructureError (a ConvergenceError), "
                     "cycle found" % (td_f, phi_f), isinstance(err, P.StructureError) and
                     isinstance(err, P.ConvergenceError) and err.cycle is not None and err.cycle >= 2 and
                     len(err.structures) > 0, '%s cycle %s' % (type(err).__name__, getattr(err, 'cycle', None)))
    # continuation in the delay from 0.05 T (the four paths of the verification); every solve of the unstable
    # orbit with orbit='any'
    for phi_f, td_f, steps in ((0.5, 0.6, None), (0.0, 0.6, None), (0.5, 0.6, 1), (0.5, 0.68, 2)):
        td, phi = td_f * T, phi_f * T
        sim = pcm(0.05 * T, phi, ipk)
        r0 = sim.steady_state(orbit='any')
        U.check('X2c td 0.05 T phi %.1f T: Floquet multiplier |mu| = m2/m1' % phi_f, r0.info['floquet']['mu_max'],
                M2 / M1, rtol=1e-9)

        def set_td(v, sim=sim):
            sim.triggers[0].delay = v
        t0 = time.perf_counter()
        res = P.continuation(sim, set_td, td, start=0.05 * T, x0=r0.x0, key0=r0.key_start, steps=steps, orbit='any')
        path = res.info['continuation']
        print('  continuation phi %.1f T, 0.05 T -> %.2f T, steps %s: %d solves (%d failed, halved), %.2f s'
              % (phi_f, td_f, steps, len(path), sum(1 for p_ in path if not p_['ok']), time.perf_counter() - t0))
        U.check_true('X2c path phi %.1f T -> %.2f T: last step at exactly the target delay' % (phi_f, td_f),
                     sim.triggers[0].delay == td and path[-1]['value'] == td, '%r' % sim.triggers[0].delay)
        pcm_check('X2c continuation phi %.1f T td %.2f T steps %s' % (phi_f, td_f, steps), res,
                  pcm_orbit(td, phi, ipk))
    # homotopy in the delay through a setter (the direct solve raises StructureError)
    td, phi = 0.6 * T, 0.5 * T
    sim = pcm(td, phi, ipk)

    def set_td2(v, sim=sim):
        sim.triggers[0].delay = v
    res = sim.steady_state(homotopy=dict(param=set_td2, start=0.05 * T, target=td), orbit='any')
    pcm_check('X2d homotopy in the delay (0.05 T -> 0.6 T)', res, pcm_orbit(td, phi, ipk))
    # record=False with a shifted shooting origin
    sim = pcm(0.05 * T, 0.5 * T, ipk)
    ra = sim.steady_state(orbit='any')
    xb, kb, ib = sim.steady_state(record=False, orbit='any')
    U.check_true('X2e the shooting origin is shifted (on edge of the trigger-driven gate)',
                 abs(ra.info['origin'] - 0.5 * T) < 1e-15 and abs(ib['origin'] - 0.5 * T) < 1e-15,
                 '%.6g T' % (ra.info['origin'] / T))
    U.check('X2e record=False x0 (t = 0) = record=True x0', float(xb[0]), float(ra.x0[0]), rtol=1e-12)
    U.check('X2e x0 at t = 0 = closed form', float(xb[0]), pcm_orbit(0.05 * T, 0.5 * T, ipk)['il0'], rtol=2e-9)
    U.check_true('X2e record=False discrete state at t = 0 = record=True (gv0, pending, key)',
                 ib['gv0'] == ra.info['gv0'] and ib['pending'] == ra.info['pending'] and
                 tuple(kb) == tuple(ra.key_start), '%s %s %s' % (ib['gv0'], ib['pending'], kb))
    st = ib['origin_state']
    xo, ko, io = sim.steady_state(record=False, origin=('auto', ib['origin']), x0=st['x0'], key0=st['key0'],
                                  gv0=st['gv0'], pending0=st['pending0'] or None, suppress0=st['suppress0'] or None,
                                  orbit='any')
    U.check_true("X2e warm restart from info['origin_state'] with origin=('auto', s): 0-1 iterations",
                 io['iterations'] <= 1 and abs(float(xo[0]) / float(xb[0]) - 1) < 1e-10,
                 '%d it., x0 rel %.1e' % (io['iterations'], abs(float(xo[0]) / float(xb[0]) - 1)))


# ------------------------------------------------------------------ autonomous solver (X3, X6)
def hyst_buck(Co, RL=10.0):
    ckt = P.Circuit('hysteretic buck, RC load')
    ckt.V('Vin', 'in', '0', VIN)
    ckt.SW('S', 'in', 'sw', ron=1e-3, roff=1e9, gate='g')
    ckt.D('D', '0', 'sw', vf=0.7, ron=1e-3, roff=1e9)
    ckt.L('L', 'sw', 'o', LL)
    ckt.C('Co', 'o', '0', Co, v0=20.0)
    ckt.R('RL', 'o', '0', RL)
    sim = P.Simulator(ckt, 1e-5, {'g': 0}, steps=100)
    sim.add_trigger('hi', 'L.i', 'g', 0, direction=+1, const=-3.0, delay=1e-6)
    sim.add_trigger('lo', 'L.i', 'g', 1, direction=-1, const=-1.0, delay=0.5e-6)
    return sim


def so_rc(Co=4.7e-6, RL=2000.0):
    """self-oscillating current-fed parallel-resonant push-pull (comparator on the tank voltage, 60 ns
    turn-on / 300 ns turn-off delays: two actions pending at the section), FB rectifier into C_o || R_L"""
    NP, NS, LM, LK, LS = 10.0, 90.0, 100e-6, 0.5e-6, 50e-6
    ckt = P.Circuit('self-oscillating CF push-pull, RC output')
    ckt.V('Vin', 'in', '0', 24.0)
    ckt.R('Rin', 'in', 'in2', 20e-3)
    ckt.L('Lin', 'in2', 'ct', 200e-6)
    A = LM / (2 * NP) ** 2
    nv = np.array([NP, -NP, NS])
    Lmat = A * np.outer(nv, nv) + np.diag([LK, LK, LS])
    ckt.L('Lh1', 'ct', 'd1', Lmat[0, 0])
    ckt.L('Lh2', 'ct', 'd2', Lmat[1, 1])
    ckt.L('Lsc', 'r1', 's2', Lmat[2, 2])
    ckt.K('T', ['Lh1', 'Lh2', 'Lsc'], Lmat)
    ckt.C('Cr', 'd1', 'd2', 100e-9)
    body = dict(vf=0.75, ron=10e-3, roff=1e9)
    ckt.mosfet('Q1', 'd1', '0', 'g1', ron=20e-3, coss=0.5e-9, body=body, roff=1e9)
    ckt.mosfet('Q2', 'd2', '0', 'g2', ron=20e-3, coss=0.5e-9, body=body, roff=1e9)
    for dn, a, k in (('D1', 'r1', 'op'), ('D2', 's2', 'op'), ('D3', 'on', 'r1'), ('D4', 'on', 's2')):
        ckt.D(dn, a, k, vf=0.8, ron=0.5, roff=1e9)
    ckt.C('Co', 'op', 'on', Co, v0=300.0)
    ckt.R('RLo', 'op', 'on', RL)
    ckt.C('Cs1', 'r1', '0', 10e-12)
    ckt.C('Cs2', 's2', '0', 10e-12)
    ckt.R('Rref', 'on', '0', 1e6)
    sim = P.Simulator(ckt, 1 / 40e3, {'g1': 0, 'g2': 0}, steps=200)
    e = 'v(d1) - v(d2)'
    sim.add_trigger('f_on', e, 'g1', 1, direction=-1, delay=60e-9)
    sim.add_trigger('f_off', e, 'g2', 0, direction=-1, delay=300e-9)
    sim.add_trigger('r_on', e, 'g2', 1, direction=+1, delay=60e-9)
    sim.add_trigger('r_off', e, 'g1', 0, direction=+1, delay=300e-9)
    return sim


def test_x3_x6_autonomous():
    print('== X3 / X6 steady_state_autonomous: residual AND Newton correction, globalization, key_start')
    for Co in (100e-6, 1e-3):
        RL = 10.0
        sim = hyst_buck(Co, RL)
        tr = sim.transient(3e-5, x0={'L.i': 2.0, 'Co.v': 20.0}, gv0={'g': 1}, record=True, nsamp=20)
        r = sim.steady_state_autonomous('lo', x0=tr.x1, gv0=tr.final_gv, pending0=tr.final_pending,
                                        suppress0=tr.final_suppress, t_max=1e-4)
        tau_p = RL * Co / r.info['period']
        cb = abs(r.avg('v(o)') / (RL * r.avg('L.i')) - 1)
        U.check('X3 hysteretic buck tau %.0f P: charge balance avg i_L = avg v_o / R_L' % tau_p, cb, 0.0, atol=1e-8)
        U.check_true('X3 tau %.0f P: residual and error estimate <= tol' % tau_p,
                     r.info['residual'] <= 1e-9 and r.info['error_estimate'] <= 1e-9,
                     'r %.1e e %.1e, %d it.' % (r.info['residual'], r.info['error_estimate'], r.info['iterations']))
        # X6: configuration at the section; a one-period transient from the orbit's discrete state closes
        U.check_true('X6 Result.key_start / final_key / info key (tau %.0f P)' % tau_p,
                     isinstance(r.key_start, tuple) and isinstance(r.final_key, tuple) and
                     tuple(r.info['key']) == tuple(r.final_key), '%s %s %s' % (r.key_start, r.final_key, r.info['key']))
        tc = sim.transient(r.info['period'], x0=r.x0, key0=r.key_start, gv0=r.info['gv0'], pending0=r.info['pending'],
                           suppress0=r.info['suppress'], record=True, nsamp=20)
        sc = np.array([max(abs(r.peak(nm)['max']), abs(r.peak(nm)['min'])) for nm in sim.state_names])
        U.check('X6 tau %.0f P: one period from (x0, key_start, gv0, pending0, suppress0) closes' % tau_p,
                float(np.max(np.abs(tc.x1 - r.x0) / sc)), 0.0, atol=1e-8)
        xr, Tr, ir = sim.steady_state_autonomous('lo', x0=r.x0, gv0=r.info['gv0'], pending0=r.info['pending'],
                                                 suppress0=r.info['suppress'], key0=r.info['key'], t_max=1e-4,
                                                 record=False)
        U.check_true('X6 record=False: info key, %d iterations from the orbit' % ir['iterations'],
                     isinstance(ir['key'], tuple) and ir['iterations'] <= 3 and
                     float(np.max(np.abs(xr - r.x0) / sc)) < 1e-8, '%s' % (ir['key'],))
    sim = so_rc()
    ic = sim.state_names.index('Co.v')
    tr = sim.transient(30 / 40e3, x0={'Lin.i': 1.9, 'Cr.v': 0.5, 'Co.v': 300.0}, gv0={'g1': 0, 'g2': 1},
                       record=True, nsamp=20)
    t0 = time.perf_counter()
    r = sim.steady_state_autonomous('f_on', x0=tr.x1, key0=tr.final_key, gv0=tr.final_gv, pending0=tr.final_pending,
                                    suppress0=tr.final_suppress, t_max=3 / 40e3)
    cpu = time.perf_counter() - t0
    print('  self-oscillating push-pull, RC output: start V_o %.4f V, orbit %.6f V (%.2f %% off): %d it., %.1f s'
          % (tr.x1[ic], r.x0[ic], 100 * abs(tr.x1[ic] / r.x0[ic] - 1), r.info['iterations'], cpu))
    cb = abs(r.avg('v(op) - v(on)') / (2000.0 * (r.avg('D1.i') + r.avg('D2.i'))) - 1)
    U.check('X3 self-oscillating push-pull with RC output from a 30-period start: charge balance', cb, 0.0, atol=1e-8)
    U.check_true('X3 self-oscillating push-pull: converged within 20 Newton iterations', r.info['iterations'] <= 20,
                 '%d' % r.info['iterations'])


# ------------------------------------------------------------------ symmetry (X4, X5)
BODY = dict(vf=0.8, ron=10e-3, roff=1e9)


def hb_llc(vb=200.0):
    Tl = 1 / 120e3
    ckt = P.Circuit('HB LLC, split bus')
    ckt.V('Vp', 'p', '0', vb)
    ckt.V('Vn', '0', 'n', vb)
    ckt.mosfet('Q1', 'p', 'x', 'g1', ron=50e-3, coss=0.3e-9, body=BODY)
    ckt.mosfet('Q2', 'x', 'n', 'g2', ron=50e-3, coss=0.3e-9, body=BODY)
    ckt.L('Lr', 'x', 'y', 50e-6)
    ckt.C('Cr', 'y', 't', 47e-9)
    ckt.L('Lm', 't', '0', 300e-6)
    ckt.XF('T1', [('t', '0', 10.0), ('s1', 'ct', 2.0), ('ct', 's2', 2.0)])
    ckt.D('D1', 's1', 'o', vf=0.7, ron=5e-3, roff=1e9)
    ckt.D('D2', 's2', 'o', vf=0.7, ron=5e-3, roff=1e9)
    ckt.C('Co', 'o', 'ct', 20e-6)
    ckt.R('RL', 'o', 'ct', 2.0)
    ckt.R('Rg', 'ct', '0', 1e6)
    g = P.halfbridge(Tl, 0.5, dead=100e-9, names=('g1', 'g2'))
    sym = dict(pairs=[('Q1', 'Q2', 1), ('D1', 'D2')], nodes=[('s1', 's2')], negate=['Lr', 'Cr', 'Lm'])
    return ckt, Tl, g, sym


def dab(c3=1e-9):
    Td = 1e-5
    ckt = P.Circuit('DAB')
    ckt.V('Vin', 'pin', '0', 48.0)
    ckt.R('Rb', 'pin', 'p', 5e-3)
    for q_, d_, s_, g_ in (('Q1', 'p', 'a', 'g1'), ('Q2', 'a', '0', 'g2'), ('Q3', 'p', 'b', 'g3'),
                           ('Q4', 'b', '0', 'g4')):
        ckt.mosfet(q_, d_, s_, g_, ron=10e-3, coss=c3 if q_ == 'Q3' else 1e-9, body=BODY)
    ckt.L('L1', 'a', 'a1', 20e-6)
    ckt.L('Lm', 'a1', 'b', 1e-3)
    ckt.XF('T1', [('a1', 'b', 1.0), ('c1', 'd', 4.0)])
    ckt.L('L2', 'c', 'c1', 1e-6)
    for q_, d_, s_, g_ in (('Q5', 'q', 'c', 'g5'), ('Q6', 'c', 'ns', 'g6'), ('Q7', 'q', 'd', 'g7'),
                           ('Q8', 'd', 'ns', 'g8')):
        ckt.mosfet(q_, d_, s_, g_, ron=20e-3, coss=0.5e-9, body=BODY)
    ckt.R('Ro', 'q', 'qo', 10e-3)
    ckt.V('Vo', 'qo', 'ns', 150.0)
    ckt.R('Rg', 'ns', '0', 1e6)
    g = P.fullbridge(Td, dead=50e-9)
    sec = P.fullbridge(Td, dead=50e-9, names=('g5', 'g6', 'g7', 'g8'))
    phi = 0.12 * Td
    for k, v in sec.items():
        g[k] = [((a + phi) % Td, (a + phi) % Td + (b - a)) for (a, b) in v] if isinstance(v, list) else v
    sym = dict(pairs=[('Q1', 'Q3'), ('Q2', 'Q4'), ('Q5', 'Q7'), ('Q6', 'Q8')], nodes=[('a', 'b'), ('c', 'd')],
               negate=['L1', 'Lm', 'L2'])
    return ckt, Td, g, sym


def scales(res):
    names = res.sim.state_names
    sc = np.array([max(abs(res.peak(n_)['max']), abs(res.peak(n_)['min'])) for n_ in names])
    kinds = [n_.split('.')[-1] for n_ in names]
    for k in set(kinds):
        sel = np.array([kk == k for kk in kinds])
        sc[sel] = np.maximum(sc[sel], 1e-3 * sc[sel].max())
    return sc


def test_x4_x5_symmetry():
    print('== X4 symmetry broken by a source change after set_symmetry (split-bus HB LLC, V_p 200 -> 190 V)')
    ckt, Tl, g, sym = hb_llc()
    sim = P.Simulator(ckt, Tl, g, steps=200)
    sim.set_symmetry(**sym)
    rs = sim.steady_state(tol=1e-11, symmetry=True)
    U.check_true('X4 symmetric solution at the symmetric point: symmetry_error at rounding level',
                 rs.info['symmetry_error'] < 1e-9, '%.1e' % rs.info['symmetry_error'])
    ckt.set('Vp', 190.0)
    rf = sim.steady_state(tol=1e-11, x0=rs.x0)
    sc = scales(rf)
    for rec in (True, False):
        err = None
        try:
            sim.steady_state(tol=1e-11, symmetry=True, x0=rs.x0, key0=rs.key_start, record=rec)
        except P.PWLError as e_:
            err = e_
        U.check_true('X4 symmetry=True, record=%s: SymmetryError (not a non-periodic Result)' % rec,
                     isinstance(err, P.SymmetryError), '%s: %s' % (type(err).__name__, str(err)[:120]))
    for rec in (True, False):
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter('always')
            out = sim.steady_state(tol=1e-11, symmetry='fallback', x0=rs.x0, key0=rs.key_start, record=rec)
        x0, info = (out.x0, out.info) if rec else (out[0], out[2])
        U.check("X4 symmetry='fallback', record=%s: full-period solution (x0 vs direct full solve)" % rec,
                float(np.max(np.abs(x0 - rf.x0) / sc)), 0.0, atol=1e-9)
        U.check_true("X4 symmetry='fallback', record=%s: info symmetry False, symmetry_fallback, a warning" % rec,
                     info['symmetry'] is False and info['symmetry_fallback']['symmetry_error'] > 1e-3 and
                     any('symmetr' in str(w_.message) for w_ in wl), str(info.get('symmetry_fallback')))
    if True:
        r_ok = sim.steady_state(tol=1e-11, x0=rs.x0)      # the plain solver is unaffected
        U.check_true('X4 the full-period solver at the asymmetric point', r_ok.info['period_residual'] < 1e-9, '')
    print('== X5 symmetry_error vs the actual distance to the full-period orbit (DAB, asymmetric C_oss)')
    for c3, expect in ((1e-9, 'silent'), (1e-9 * (1 + 1e-4), 'warn'), (1e-9 * (1 + 1e-3), 'raise')):
        ckt, Td, g, sym = dab(c3)
        sim = P.Simulator(ckt, Td, g, steps=200)
        rf = sim.steady_state(tol=1e-12)
        sim.set_symmetry(**sym)
        err = None
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter('always')
            try:
                rsy = sim.steady_state(tol=1e-11, symmetry=True)
            except P.PWLError as e_:
                err = e_
        warned = any('symmetr' in str(w_.message) for w_ in wl)
        tag = 'X5 C_oss(Q3) x %.4f' % (c3 / 1e-9)
        if expect == 'raise':
            U.check_true('%s: SymmetryError' % tag, isinstance(err, P.SymmetryError), str(err)[:120])
            continue
        U.check_true('%s: accepted (%s)' % (tag, expect), err is None and warned == (expect == 'warn'),
                     'warned %s, %s' % (warned, err))
        dx = float(np.max(np.abs(rsy.x0 - rf.x0) / scales(rf)))
        se = rsy.info['symmetry_error']
        print('  %s: actual distance %.2e, symmetry_error %.2e, symmetry_residual %.2e'
              % (tag, dx, se, rsy.info['symmetry_residual']))
        if expect == 'warn':
            U.check_true('%s: symmetry_error = actual distance within a factor 1.5' % tag, dx / 1.5 <= se <= 1.5 * dx,
                         '%.2e vs %.2e' % (se, dx))
        else:
            U.check_true('%s: exact symmetry, symmetry_error and distance <= 1e-8' % tag, se <= 1e-8 and dx <= 1e-8,
                         '%.2e / %.2e' % (se, dx))


# ------------------------------------------------------------------ ac_analysis (X7)
def test_x7_ac_options():
    print('== X7 ac_analysis: options for elements they do not apply to')
    ckt, Tl, g, sym = hb_llc()
    drive = {('x', '0'): 1.0}
    ok = P.ac_analysis(ckt, [100e3], drive=drive, states={'Q1': 'ON', 'D1': 1}, replace={'RL': 3.0},
                       bias={})
    U.check_true('X7 valid call (state strings case-insensitive)', np.isfinite(abs(ok.v('o')[0])), '')
    bad = [('states on an inductor', dict(states={'Lr': 1})),
           ('states on a resistor', dict(states={'RL': 0})),
           ('replace on an ideal transformer', dict(replace={'T1': 'open'})),
           ('bias on a linear capacitor', dict(bias={'Cr': 10.0})),
           ('invalid state string', dict(states={'Q1': 'of'})),
           ('one element in states and replace', dict(states={'D1': 1}, replace={'D1': 2.0}))]
    for tag, kw in bad:
        try:
            P.ac_analysis(ckt, [100e3], drive=drive, **kw)
            raised, msg = False, ''
        except P.PWLError as e_:
            raised, msg = True, str(e_)
        U.check_true('X7 %s -> PWLError' % tag, raised, msg[:110])
    sim = so_rc()
    try:
        P.ac_analysis(sim.ckt, [40e3], drive={('d1', 'd2'): 1.0}, replace={'T': 'open'})
        raised, msg = False, ''
    except P.PWLError as e_:
        raised, msg = True, str(e_)
    U.check_true('X7 replace on a K element -> PWLError', raised, msg[:110])


# ------------------------------------------------------------------ SweepPool (X8)
def build_pool():
    ckt = P.Circuit('buck, RC load')
    ckt.V('Vin', 'in', '0', 48.0)
    ckt.mosfet('Q1', 'in', 'sw', 'g1', ron=10e-3, coss=None, body=dict(vf=0.7, ron=5e-3, roff=1e9))
    ckt.D('D', '0', 'sw', vf=0.5, ron=5e-3, roff=1e9)
    ckt.L('L', 'sw', 'o', 22e-6)
    ckt.C('Co', 'o', '0', 47e-6)
    ckt.R('RL', 'o', '0', 2.5)
    Tp = 1e-5
    return P.Simulator(ckt, Tp, {'g1': [(0.0, 0.4 * Tp)]}, steps=100)


def measure_pool(res, point):
    return dict(Vo=res.avg('Co.v'), Iin=-res.avg('Vin.i'))


def test_x8_pool():
    print('== X8 SweepPool default solve: absolute points (independent of the chain grouping)')
    pts = [{'Vin': 40.0}, {'RL': 5.0}, {'T': 2e-5, 'gates': {'g1': [(0.0, 0.8e-5)]}}, {},
           {'Q1': {'ron': 50e-3}}, {'RL': 4.0}]
    with P.SweepPool(build_pool, workers=1, measure=measure_pool) as pool:
        chain = pool.map(pts, groups=[list(range(len(pts)))])
        alone = pool.map(pts, groups=[[i] for i in range(len(pts))], warm=False)
        rev = pool.map(pts, groups=[list(range(len(pts)))[::-1]])
    ref = []
    for p_ in pts:                                  # sequential reference, one fresh circuit per point
        sim = build_pool()
        q = dict(p_)
        Tq, gq = q.pop('T', None), q.pop('gates', None)
        for k, v in q.items():
            sim.ckt.set(k, **v) if isinstance(v, dict) else sim.ckt.set(k, v)
        if Tq is not None:
            sim.set_timing(Tq, gq)
        ref.append(measure_pool(sim.steady_state(), p_))
    worst = 0.0
    for i, (a, b, c, r) in enumerate(zip(chain, alone, rev, ref)):
        for k in r:
            worst = finite_max(worst, abs(a[k] / r[k] - 1), abs(b[k] / r[k] - 1), abs(c[k] / r[k] - 1))
    U.check('X8 one chain / single-point chains / reversed chain vs fresh circuits (max rel V_o, I_in)', worst, 0.0,
            atol=1e-8)
    U.check_true('X8 the point after {Vin: 40} is solved at the build V_in (48 V)',
                 abs(chain[1]['Vo'] / ref[1]['Vo'] - 1) < 1e-8 and abs(chain[0]['Vo'] / chain[1]['Vo'] - 1) > 1e-3,
                 'V_o %.6f / %.6f' % (chain[0]['Vo'], chain[1]['Vo']))


# ------------------------------------------------------------------ continuation endpoint (X11)
def test_x11_log_endpoint():
    print('== X11 continuation on a log path ends at exactly the target')
    sim = build_pool()
    target = 102834146.10463224 * 1e-6             # 102.83... ohm: not a power of the start value
    res = P.continuation(sim, 'RL', target, start=2.5, steps=3)
    U.check_true('X11 R_L after the continuation is bit-equal to the target',
                 sim.ckt['RL'].val == target and res.info['continuation'][-1]['value'] == target,
                 '%r vs %r' % (sim.ckt['RL'].val, target))


if __name__ == '__main__':
    t_all = time.perf_counter()
    test_x1_continuation()
    test_x2_delays()
    test_x3_x6_autonomous()
    test_x4_x5_symmetry()
    test_x7_ac_options()
    test_x8_pool()
    test_x11_log_endpoint()
    print('  total %.1f s' % (time.perf_counter() - t_all))
    assert U.summary()
