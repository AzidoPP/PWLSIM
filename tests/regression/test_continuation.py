# -*- coding: utf-8 -*-
"""pwlsim -- robust cold starts: continuation / homotopy and the FHA initial state.

C1  SRC-driven
    3-stage Cockcroft-Walton, f = 51.28 kHz, R_L = 20.57 MOhm, from rest.  steady_state raises
    ConvergenceError (basin in which 4 of 6 diodes stay reverse biased; ~1e4 periods to leave it
    physically).  continuation(sim, 'RL', R_L) and steady_state(homotopy='RL') converge
    automatically.  Reference: a physical transient of 600 periods at R_L = 20.57 MOhm from the
    orbit at 15.1 MOhm, extrapolated along the dominant Floquet multiplier (exact monodromy):
    the same orbit; plus period closure over 200 periods, energy balance, complementarity audit.
C2  FB LCC (T-model, C_oss, FB rectifier with C_j, voltage sink): fha_initial_state (FHA of the same
    netlist, rectifier replaced by R_e = 8 V_o / (pi^2 I_o) with I_o from the cold solution) gives
    a start from which Newton converges to the same orbit as from rest.
C3  continuation with a setter (switching frequency 100 -> 70 kHz through set_timing): equal to the
    direct solution at 70 kHz.
"""
import math
import time
import random
import numpy as np
from tests.support import util as U
from tests.support import circuits as CC
import pwlsim as P

F_CW, RL_CW, DEAD_CW = 51275.69144099609, 20566829.22092645, 1.0640909647028016e-07


def r6_case():
    """a light-load CW point of a seeded random survey of operating points (seed 7): the draws of its 120 LCC points
    come first, then the CW points"""
    rng = random.Random(7)
    for i in range(120):
        f = rng.uniform(40e3, 140e3)
        rng.uniform(300.0, 10000.0)
        rng.uniform(50e-9, 400e-9)
        rng.uniform(0.0, 0.35) * (0.5 / f) if rng.random() < 0.5 else 0.0
    for i in range(40):
        f = rng.uniform(25e3, 60e3)
        RL = math.exp(rng.uniform(math.log(2e5), math.log(5e7)))
        dead = rng.uniform(80e-9, 300e-9)
        if abs(f - 51.3e3) < 0.1e3 and abs(RL / 2.06e7 - 1) < 0.01:
            return f, RL, dead
    raise RuntimeError('the survey point is not in the sequence')


def test_c1_cw_light_load():
    print('== C1 light-load 3-stage Cockcroft-Walton from rest')
    f, RL, dead = r6_case()
    U.check('C1 replayed survey point: f', f, F_CW, rtol=1e-12)
    U.check('C1 replayed survey point: R_L', RL, RL_CW, rtol=1e-12)
    T = 1 / f
    x0 = {'Q1.coss.v': 24.0, 'Q2.coss.v': 24.0}            # as in the survey
    ckt = CC.src_multiplier(RL=RL)
    sim = P.Simulator(ckt, T, P.halfbridge(T, 0.5, dead))
    t0 = time.perf_counter()
    try:
        sim.steady_state(x0=x0, max_transient=300)
        failed = False
    except P.ConvergenceError:
        failed = True
    print('  plain steady_state from rest (300-period transient budget): %s after %.1f s'
          % ('ConvergenceError' if failed else 'converged', time.perf_counter() - t0))
    t0 = time.perf_counter()
    res = P.continuation(sim, 'RL', RL, x0=x0)
    cpu = time.perf_counter() - t0
    path = res.info['continuation']
    print('  continuation: %.1f s, path %s' % (cpu, [('%.4g' % p_['value'], p_['ok'], p_.get('iterations'))
                                                     for p_ in path]))
    U.check_true('C1 continuation converges automatically (start found, march to the target)',
                 path[-1]['ok'] and abs(path[-1]['value'] / RL - 1) < 1e-12 and
                 res.info['residual'] <= 1e-9, '%d steps' % len(path))
    vo = res.avg('v(n6)')
    print('  V_o = %.9f V' % vo)
    b = res.balance()
    U.check_true('C1 energy balance and complementarity audit', b['rel'] < 1e-9 and res.info['complementarity']['ok'],
                 'rel %.1e' % b['rel'])
    tr = sim.transient(200 * T, x0=res.x0, key0=res.key_start, record=False)
    sc = np.maximum(np.abs(res.x0), 1e-3 * np.abs(res.x0).max())
    U.check('C1 orbit closes over 200 further periods (max |dx| / scale)',
            float(np.max(np.abs(tr['x'] - res.x0) / sc)), 0.0, atol=1e-9)
    # steady_state(homotopy=...) : the same orbit from one call
    sim2 = P.Simulator(ckt, T, P.halfbridge(T, 0.5, dead))
    res2 = sim2.steady_state(x0=x0, homotopy='RL', max_transient=300)
    U.check('C1 steady_state(homotopy="RL"): V_o equal to continuation()', res2.avg('v(n6)'), vo, rtol=1e-10)
    # independent reference: physical transient from the 15.1 MOhm orbit, extrapolated along the
    # dominant Floquet multiplier of the exact monodromy
    J = sim.period_map(res.x0, res.key_start)[1]
    mu = np.linalg.eigvals(J)
    mu = mu[np.argsort(-np.abs(mu))]
    ckt.set('RL', 15.1e6)
    r15 = sim.steady_state(x0=res.x0, key0=res.key_start)
    ckt.set('RL', RL)
    x, k = r15.x0.copy(), r15.key_start
    i6 = sim.state_names.index('C6.v')
    blk, nblk = 50, 12
    vs = []
    t0 = time.perf_counter()
    for j in range(nblk):
        o = sim.replay(x, 0.0, blk * T, key0=k)
        x, k = o['x'], o['key']
        vs.append(x[i6])
    lam = float(np.real(mu[0])) ** blk
    v_inf = vs[-1] + (vs[-1] - vs[-2]) * lam / (1 - lam)
    print('  transient %d periods (%.1f s): C6.v %.9f, extrapolated with mu = %.6f: %.9f, Newton %.9f'
          % (blk * nblk, time.perf_counter() - t0, vs[-1], float(np.real(mu[0])), v_inf, res.x0[i6]))
    U.check('C1 output capacitor voltage: Newton vs extrapolated 600-period transient', res.x0[i6], v_inf,
            rtol=2e-9)
    U.check_true('C1 dominant Floquet multiplier real and < 1 (stable orbit, slow output mode)',
                 abs(mu[0].imag) < 1e-12 and 0.9 < mu[0].real < 1.0, '%.8f' % mu[0].real)


def test_c2_fha_start():
    print('== C2 FB LCC: FHA initial state from the same netlist')
    ckt, gates, T, q = CC.lcc_fb()
    sim = P.Simulator(ckt, T, gates)
    t0 = time.perf_counter()
    r0 = sim.steady_state()
    cpu0 = time.perf_counter() - t0
    Io = r0.avg('Vo.i')
    Re = 8 * q['Vo'] / (math.pi ** 2 * Io)
    V1 = -4j * q['Vin'] / math.pi                      # v_ab = +V_in on (0, T/2): (4 V/pi) sin(w t)
    x_f = P.fha_initial_state(sim, 1 / T, {('a', 'b'): V1},
                              replace={'D5': ('R', Re), 'D8': 'short', 'D6': 'open', 'D7': 'open',
                                       'Vo': 'short'})
    sim2 = P.Simulator(ckt, T, gates)
    t0 = time.perf_counter()
    r1 = sim2.steady_state(x0=x_f)
    cpu1 = time.perf_counter() - t0
    names = sim.state_names
    print('  from rest: %d it. (%.3f s, after 3 transient periods); from the FHA state: %d it. (%.3f s); '
          'i_Lr(0): FHA %.3f A, exact %.3f A; v_Cs(0): FHA %.2f V, exact %.2f V'
          % (r0.info['iterations'], cpu0, r1.info['iterations'], cpu1, x_f['Lr.i'],
             r0.x0[names.index('Lr.i')], x_f['Cs.v'], r0.x0[names.index('Cs.v')]))
    for e in ('Vo.i', 'Lr.i', 'Cs.v'):
        U.check('C2 FHA start vs cold start: rms %s' % e, r1.rms(e), r0.rms(e), rtol=1e-9)
    U.check_true('C2 Newton from the FHA state converges without fallback',
                 r1.info['newton_failures'] == 0 and r1.info['residual'] <= 1e-9,
                 'modes %s' % ' '.join(r1.info['modes']))


def test_c3_setter():
    print('== C3 continuation with a setter: switching frequency 100 -> 70 kHz')
    ckt, gates, T, q = CC.lcc_fb()
    sim = P.Simulator(ckt, T, gates)
    r100 = sim.steady_state()

    def set_f(fs):
        sim.set_timing(1 / fs, P.fullbridge(1 / fs, dead=q['dead']))
    res = P.continuation(sim, set_f, 70e3, start=100e3, x0=r100.x0, key0=r100.key_start)
    path = res.info['continuation']
    print('  path %s' % [('%.4g' % p_['value'], p_.get('iterations')) for p_ in path])
    simd = P.Simulator(ckt, 1 / 70e3, P.fullbridge(1 / 70e3, dead=q['dead']))
    rd = simd.steady_state()
    for e in ('Vo.i', 'Lr.i'):
        U.check('C3 frequency continuation vs direct solve at 70 kHz: avg/rms %s' % e, res.rms(e), rd.rms(e),
                rtol=1e-9)


if __name__ == '__main__':
    test_c1_cw_light_load()
    test_c2_fha_start()
    test_c3_setter()
    assert U.summary()
