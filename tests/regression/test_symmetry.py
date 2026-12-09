# -*- coding: utf-8 -*-
"""pwlsim -- half-period symmetry x(T/2) = S x(0) (set_symmetry + steady_state(symmetry=True)).

Proof of equality with the full-period solution on
  S1  FB LCC with T-model transformer, 4 x C_oss, dead time, FB rectifier with C_j (series R),
      parallel C on the secondary, voltage sink (leg exchange Q1<->Q3, Q2<->Q4, nodes a<->b,
      r1<->s0; tank elements negated);
  S2  the same with PWL C_oss(V) (CQ) on all four switches;
  S3  phase-shifted FB (shift > 0) with tau body diodes: the leg exchange is no symmetry there,
      the rail reflection is (Q1<->Q2, Q3<->Q4 with sign +1: v_ds1(t + T/2) = v_ds2(t));
  S4  declaration errors: asymmetric schedule, undeclared tank element, wrong sign (functional
      check), symmetric solve without a declaration.
Both solutions are computed with tol = 1e-11; compared: initial state, averages, rms values, peaks,
every element loss; the recorded full period of the symmetric solution closes (x(T) = x(0)); the
simulated time per steady state is ~T/2 per Newton iteration instead of T.
Criterion: equality to the engine's own reproducibility, measured per quantity and per operating
point by solving the same circuit at the same operating point on two other internal grids (steps
300 and 400 instead of 200 -- the exact solution is grid-free; the grid only changes how
near-simultaneous events are merged, where event functions are cut within their rounding band
(1e-10 of the summed terms) and the rounding of the quadratic integrals): every quantity within
max(2e-9, 3 x that floor), x(0) within max(5e-8, 3 x floor) of the state scales; the floor is the
largest difference of the two alternative grids from the steps-200 solution.  Mirrored events of the
two halves are ~1e-15 s apart; the least-damped Floquet mode (|mu| = 0.96 in S1) carries this into
x(0) as ~1e-8 of the magnetizing current.  The C_oss currents reproduce only to ~1e-6: while a
switch conducts, the C_oss pair of its leg and the bus form a stiff loop (m-Ohm), whose current is
computed from terms ~1e4 A for a current ~1e-4 A (|c||z|/|y| ~ 1e8); the quadratic integral then
has an absolute rounding error ~eps (|c||z|)^2 T ~ 1e-13 A^2 s per period (docs/reference.md, precision of the propagation), i.e.
1e-7...2e-6 of the C_oss mean square, depending on the operating point (V_in 40 V: up to 9e-7
between grids 200 / 300 / 400, measured) -- hence floors measured at each compared operating point.
"""
import time
import numpy as np
from tests.support import util as U
from tests.support import circuits as CC
import pwlsim as P
from .test_devices import coss_curve

PAIRS = [('Q1', 'Q3'), ('Q2', 'Q4'), ('D5', 'D6'), ('D7', 'D8'), ('Cj5', 'Cj6'), ('Cj7', 'Cj8')]
NODES = [('a', 'b'), ('r1', 's0'), ('j5', 'j6'), ('j7', 'j8')]
NEG = ['Lr', 'Cs', 'Lk1', 'Lm', 'Lk2', 'Cpar']


def state_scale(r):
    """scale of every state = its maximum over the period (the solver's error measure)"""
    names = r.sim.state_names
    sc = np.array([np.abs(r.samples(nm)[1]).max() for nm in names])
    kinds = np.array(r.net.x_kind)
    for k_ in set(kinds):
        sel = kinds == k_
        sc[sel] = np.maximum(sc[sel], 1e-3 * sc[sel].max())
    return names, sc


def quantities(r, exprs):
    q = {}
    for e in exprs:
        q['avg ' + e] = (r.avg(e), abs(r.rms(e)))
        q['rms ' + e] = (r.rms(e), abs(r.rms(e)))
        q['peak ' + e] = (r.peak(e)['max'], abs(r.peak(e)['max']))
    lf = r.losses()
    tot = sum(abs(v) for v in lf.values())
    for k_, v_ in lf.items():
        q['loss ' + k_] = (v_, tot)
    return q


def floors(rf, ralt, exprs):
    """grid-reproducibility floor of every compared quantity at the operating point of rf: the same
    exact solution computed on other internal grids (ralt: steps 300 and 400 instead of 200; tol
    1e-11) differs by event merging / event-value rounding / integral rounding only; the floor is the
    largest of these differences"""
    names, sc = state_scale(rf)
    q1 = quantities(rf, exprs)
    fl = dict(x0=0.0)
    for k_ in q1:
        fl[k_] = 0.0
    for ra in ralt:
        fl['x0'] = max(fl['x0'], float(np.max(np.abs(ra.x0 - rf.x0) / sc)))
        qa = quantities(ra, exprs)
        for k_ in q1:
            fl[k_] = max(fl[k_], abs(qa[k_][0] - q1[k_][0]) / max(q1[k_][1], 1e-300))
    return fl


def compare(tag, rf, rs, exprs, fl):
    """symmetric vs full-period solution: every quantity within max(2e-9, 3 x its floor) (the grid floor and the
    event-location floor of either solve);
    x(0) within max(5e-8, 3 x floor) of the state scales"""
    names, sc = state_scale(rf)
    err = np.abs(rs.x0 - rf.x0) / sc
    U.check_true('%s: x(0) symmetric vs full period (max |dx| / state scale)' % tag,
                 err.max() <= max(5e-8, 3 * fl['x0']), '%.1e (%s), grid floor %.1e'
                 % (err.max(), names[int(np.argmax(err))], fl['x0']))
    qf, qs = quantities(rf, exprs), quantities(rs, exprs)
    worst = (0.0, None)
    for k_ in qf:
        d = abs(qs[k_][0] - qf[k_][0]) / max(qf[k_][1], 1e-300)
        tol = max(2e-9, 3 * fl[k_])
        ok = d <= tol
        if not ok or d / tol > worst[0]:
            worst = (d / tol, k_)
        if not ok:
            U.check_true('%s: %s symmetric vs full' % (tag, k_), False,
                         'diff %.2e, grid floor %.2e' % (d, fl[k_]))
    U.check_true('%s: %d quantities (avg / rms / peak of %s, every element loss) symmetric vs full '
                 'within max(2e-9, 3 x grid floor)' % (tag, len(qf), ', '.join(exprs)), True,
                 'worst %s at %.2f of its tolerance' % (worst[1], worst[0]))
    U.check_true('%s: recorded full period of the symmetric solution closes' % tag,
                 rs.info['symmetry_residual'] < 1e-8, '%.1e' % rs.info['symmetry_residual'])


def solve_pair(tag, ckt, T, gates, sym_kw, exprs, vin2=40.0):
    sim_f = P.Simulator(ckt, T, gates, steps=200)
    sim_s = P.Simulator(ckt, T, gates, steps=200)
    sym = sim_s.set_symmetry(**sym_kw)
    print('  %s: functional check of the declared map %.1e' % (tag, sym['check_error']))
    out = []
    for sim, kw in ((sim_f, {}), (sim_s, dict(symmetry=True))):
        sim.stats['t_simulated'] = 0.0
        t0 = time.perf_counter()
        r = sim.steady_state(tol=1e-11, **kw)
        cpu1 = time.perf_counter() - t0
        # warm second solve (cached configurations): new input voltage, continuation
        ckt.set('Vin', vin2)
        st0 = sim.stats['t_simulated']
        t0 = time.perf_counter()
        r2 = sim.steady_state(x0=r.x0, key0=r.key_start, tol=1e-11, **kw)
        cpu2 = time.perf_counter() - t0
        sim_t2 = (sim.stats['t_simulated'] - st0) / T
        ckt.set('Vin', 48.0)
        out.append((r, r2, cpu1, cpu2, sim_t2))
    (rf, rf2, cf1, cf2, tf2), (rs, rs2, cs1, cs2, ts2) = out
    print('  %s: full period %.3f s / warm %.3f s (%.1f periods simulated), symmetric %.3f s / warm '
          '%.3f s (%.1f periods); Newton it. %d / %d' % (tag, cf1, cf2, tf2, cs1, cs2, ts2,
                                                       rf2.info['iterations'], rs2.info['iterations']))
    # grid-reproducibility floors at both operating points (alternative grids 300 and 400)
    alt1, alt2 = [], []
    for steps in (300, 400):
        sim_a = P.Simulator(ckt, T, gates, steps=steps)
        ra1 = sim_a.steady_state(tol=1e-11)
        ckt.set('Vin', vin2)
        ra2 = sim_a.steady_state(x0=ra1.x0, key0=ra1.key_start, tol=1e-11)
        ckt.set('Vin', 48.0)
        alt1.append(ra1)
        alt2.append(ra2)
    fl = floors(rf, alt1, exprs)
    fl2 = floors(rf2, alt2, exprs)
    # event-location floors: each solve against itself with its events located 100 times finer (an output with a
    # steep slope at an event, e.g. the rectifier current at a C_oss breakpoint, moves by more than bisect_rtol)
    for (sim, kw), (r, r2, _, _, _) in zip(((sim_f, {}), (sim_s, dict(symmetry=True))), out):
        sim.bisect_rtol = r.info['bisect_rtol'] / 100
        e1 = sim.steady_state(x0=r.x0, key0=r.key_start, tol=1e-11, **kw)
        ckt.set('Vin', vin2)
        e2 = sim.steady_state(x0=r2.x0, key0=r2.key_start, tol=1e-11, **kw)
        ckt.set('Vin', 48.0)
        del sim.bisect_rtol
        for f_, ref_, fine_ in ((fl, r, e1), (fl2, r2, e2)):
            for k_, v_ in floors(ref_, [fine_], exprs).items():
                f_[k_] = max(f_[k_], v_)
    compare(tag, rf, rs, exprs, fl)
    compare(tag + ' (V_in %g V, warm)' % vin2, rf2, rs2, exprs, fl2)
    # simulated time: Newton iterations over T/2 (+ one full recording period)
    U.check_true('%s: simulated time per warm solve (symmetric) < 0.75 x full period' % tag,
                 ts2 < 0.75 * tf2, '%.1f vs %.1f periods' % (ts2, tf2))
    return rf, rs


def test_s1_lcc():
    print('== S1 FB LCC, linear C_oss')
    ckt, gates, T, q = CC.lcc_fb()
    solve_pair('S1 LCC', ckt, T, gates, dict(pairs=PAIRS, nodes=NODES, negate=NEG),
               ['Lr.i', 'Lk2.i', 'Vo.i', 'Q1.i', 'Cs.v'])


def test_s2_lcc_pwl():
    print('== S2 FB LCC, PWL C_oss on all switches')
    ckt, gates, T, q = CC.lcc_fb(coss_qv=coss_curve(C0=2e-9, V0=5.0, vmax=100.0))
    solve_pair('S2 LCC PWL C_oss', ckt, T, gates, dict(pairs=PAIRS, nodes=NODES, negate=NEG),
               ['Lr.i', 'Lk2.i', 'Vo.i', 'Q1.i', 'Q1.bd.i', 'Q1.coss.i', 'Q2.coss.i'])


def test_s3_psfb():
    print('== S3 phase-shifted FB, rail reflection (Q1<->Q2, Q3<->Q4), tau body diodes')
    T = 1 / 100e3
    ckt = P.Circuit('PS-FB')
    ckt.V('Vin', 'pin', '0', 48.0)
    ckt.R('Rbus', 'pin', 'p', 1e-3)
    body = dict(vf=0.8, ron=5e-3, roff=1e9, tau=40e-9)
    for q_, d_, s_, g_ in (('Q1', 'p', 'a', 'g1'), ('Q2', 'a', '0', 'g2'), ('Q3', 'p', 'b', 'g3'),
                           ('Q4', 'b', '0', 'g4')):
        ckt.mosfet(q_, d_, s_, g_, 5e-3, 1e-9, body)
    ckt.L('Lr', 'a', 'a1', 3e-6)
    ckt.C('Cr', 'a1', 'a2', 2e-6)
    ckt.L('Lm', 'a2', 'b', 60e-6)
    ckt.XF('T1', [('a2', 'b', 2.0), ('s1', 's0', 40.0)])
    for nm, a_, k_ in (('D5', 's1', 'op'), ('D6', 's0', 'op'), ('D7', 'on', 's1'), ('D8', 'on', 's0')):
        ckt.D(nm, a_, k_, 1.0, 0.2, 1e9)
        ckt.C('Cj' + nm[1], a_, k_, 20e-12)
    ckt.V('Vo', 'op', 'on', 850.0)
    ckt.R('Rgo', 'on', '0', 1e8)
    gates = P.fullbridge(T, dead=80e-9, shift=0.25 * T / 2)
    sym = dict(pairs=[('Q1', 'Q2', 1), ('Q3', 'Q4', 1), ('D5', 'D6'), ('D7', 'D8'), ('Cj5', 'Cj6'),
                      ('Cj7', 'Cj8')], nodes=[('s1', 's0')], negate=['Lr', 'Cr', 'Lm'])
    solve_pair('S3 PS-FB', ckt, T, gates, sym, ['Lr.i', 'Vo.i', 'Q3.i', 'Q4.bd.i'], vin2=44.0)


def test_s4_errors():
    print('== S4 declaration errors')
    ckt, gates, T, q = CC.lcc_fb()

    def expect(name, fn, words):
        try:
            fn()
        except P.PWLError as e:
            msg = str(e)
            U.check_true('%s raises PWLError naming %s' % (name, words), all(w in msg for w in words),
                         msg[:160])
            return
        U.check_true('%s raises PWLError' % name, False, 'no exception')
    g_bad = P.fullbridge(T, dead=q['dead'])
    g_bad['g3'] = [(T / 2 + 2 * q['dead'], T)]           # leg B with twice the dead time
    expect('asymmetric schedule (dead time of leg B doubled)', lambda: P.Simulator(ckt, T, g_bad)
           .set_symmetry(pairs=PAIRS, nodes=NODES, negate=NEG), ['not half-period symmetric'])
    expect('tank element Lr not negated', lambda: P.Simulator(ckt, T, gates).set_symmetry(
        pairs=PAIRS, nodes=NODES, negate=[e for e in NEG if e != 'Lr']), ['not determined', 'Lr'])
    expect('wrong sign of the series capacitor (keep instead of negate)', lambda: P.Simulator(
        ckt, T, gates).set_symmetry(pairs=PAIRS, nodes=NODES, negate=[e for e in NEG if e != 'Cs'],
                                    keep=['Cs']), ['not a symmetry', 'mirrored'])
    expect('steady_state(symmetry=True) without set_symmetry',
           lambda: P.Simulator(ckt, T, gates).steady_state(symmetry=True), ['set_symmetry'])


if __name__ == '__main__':
    test_s1_lcc()
    test_s2_lcc_pwl()
    test_s3_psfb()
    test_s4_errors()
    assert U.summary()
