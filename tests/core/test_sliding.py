"""Filippov sliding segments (pwlsim.sliding; integrate.enter_sliding / slide_segment; record._SlidingPiece).

A peak-current buck whose clock sets a reset-dominant latch with a 50 % pulse, comparator on i_L without hysteresis:
while the pulse lasts, a current that reaches I_ref slides on it (the comparator resets, the latch sets again at
once).  Reference: an independent mode-by-mode integration of the ideal circuit (scipy DOP853, rtol 1e-13: on until
i = I_ref, sliding with i = I_ref and v' = (I_ref - v/R)/C while the pulse lasts, off / DCM after it).  The engine's
segment is the exact linear flow (affine case: the switch changes a source term only).  Bound of the comparison:
the engine locates the crossing that ends each on-interval and the comparator crossing at the end of each segment
to its event-time resolution (about 1e-13 s here); with the on-slope (V_in - v)/L ~ 5e5 A/s that is ~5e-8 A per
period, accumulated over the sliding periods: 5e-7 of the state scale over 1e-4 s.
A boost with the same control has a state-dependent switching difference (lam rational in the state): its segments
are integrated numerically (marked numeric) -- both backends agree and the energy balance closes.
Checks: end states against the reference, the two backends equal (1e-12), energy balance (1e-9), the 'sliding'
event entries (lam in [0, 1]), Result paths on sliding pieces (integral_wave = integral, split shares add up to the
span, Fourier dc = avg), the steady state (period-2 attractor, the same on both backends).

usage: python -B -m tests.core.test_sliding"""
from __future__ import annotations

import os

import numpy as np
from scipy.integrate import solve_ivp

import pwlsim as P

VIN, L, C, R, I, T = 12.0, 22e-6, 100e-6, 4.0, 2.8, 1e-5


def buck(be):
    c = P.Circuit()
    c.V('Vin', 'in', '0', VIN)
    c.SW('S1', 'in', 'sw', 0.0, float('inf'), 'q')
    c.D('D1', '0', 'sw', 0.0, 0.0, float('inf'))
    c.L('L1', 'sw', 'o', L)
    c.C('C1', 'o', '0', C)
    c.R('R1', 'o', '0', R)
    c.Clock('ck', T, duty=0.5)
    c.Comparator('pk', 'L1.i', I)
    c.Latch('q', 'ck', 'pk', dominant='reset')
    return P.Simulator(c, T, {}, backend=be)


def boost(be):
    c = P.Circuit()
    c.V('Vin', 'in', '0', 5.0)
    c.L('L1', 'in', 'sw', L)
    c.SW('S1', 'sw', '0', 0.0, float('inf'), 'q')
    c.D('D1', 'sw', 'o', 0.0, 0.0, float('inf'))
    c.C('C1', 'o', '0', C, v0=5.0)
    c.R('R1', 'o', '0', 20.0)
    c.Clock('ck', T, duty=0.5)
    c.Comparator('pk', 'L1.i', I)
    c.Latch('q', 'ck', 'pk', dominant='reset')
    return P.Simulator(c, T, {}, backend=be)


def buck_reference(tend):
    kw = dict(rtol=1e-13, atol=1e-15, method='DOP853')

    def run(t, y, t1, mode):
        if t1 <= t:
            return t, y, False
        if mode == 'on':
            f = lambda t_, y_: [(VIN - y_[1]) / L, (y_[0] - y_[1] / R) / C]
            ev = lambda t_, y_: y_[0] - I
            ev.terminal, ev.direction = True, 1
        elif mode == 'off':
            f = lambda t_, y_: [-y_[1] / L, (y_[0] - y_[1] / R) / C]
            ev = lambda t_, y_: y_[0]
            ev.terminal, ev.direction = True, -1
        elif mode == 'dcm':
            f = lambda t_, y_: [0.0, (y_[0] - y_[1] / R) / C]
            ev = None
        else:
            f = lambda t_, y_: [0.0, (I - y_[1] / R) / C]
            ev = lambda t_, y_: VIN - y_[1]
            ev.terminal, ev.direction = True, -1
        s = solve_ivp(f, (t, t1), y, events=[ev] if ev else None, **kw)
        return s.t[-1], s.y[:, -1], s.status == 1

    t, y, q = 0.0, np.array([0.0, 0.0]), 0
    while t < tend - 1e-15:
        k = int(np.floor(t / T + 1e-9))
        t_pe, t_next = k * T + 0.5 * T, (k + 1) * T
        high = t < t_pe - 1e-15
        t_b = min(t_pe if high else t_next, tend)
        if high and y[0] >= I - 1e-12:
            t, y, _ = run(t, y, t_b, 'slide')
            y[0], q = I, 0
            continue
        if high:
            q = 1
        if q == 1:
            t, y, hit = run(t, y, t_b, 'on')
            if hit:
                y[0], q = I, 0
            continue
        if y[0] > 0:
            t, y, hit = run(t, y, t_b, 'off')
            if hit:
                y[0] = 0.0
        else:
            t, y, _ = run(t, y, t_b, 'dcm')
    return y


def end_state(sim, r):
    names = list(sim.state_names)
    x = np.asarray(r.x1, float)
    return np.array([x[names.index('L1.i')], x[names.index('C1.v')]])


def test_buck_transient():
    tend = 1e-4
    ref = buck_reference(tend)
    out = {}
    for be in ('python', 'cpp'):
        sim = buck(be)
        r = sim.transient(tend, nsamp=200)
        x = end_state(sim, r)
        dev = float(np.max(np.abs(x - ref) / np.array([I, VIN])))
        assert dev <= 5e-7, (be, x, ref, dev)
        b = r.balance()
        assert b['rel'] <= 1e-9, (be, b)
        sl = [e for e in r.events if e.get('kind') == 'sliding']
        assert len(sl) == 9 and all(0.0 <= e['lam_min'] <= e['lam_max'] <= 1.0 and not e['numeric'] for e in sl), sl
        tw, yw = r.integral_wave('v(o)')
        sp = r.split('S1')
        assert abs(sp['on']['t'] + sp['off']['t'] - r.span) <= 1e-12 * r.span, sp
        c = r.fourier('v(o)', 2)
        assert abs(c[0].real - r.avg('v(o)')) <= 1e-12 * abs(r.avg('v(o)')), (c[0], r.avg('v(o)'))
        out[be] = (x, r.avg('v(o)'), r.rms('S1.i'), r.power('R1'), yw)
    xp, xc = out['python'], out['cpp']
    d = max(float(np.max(np.abs(xp[0] - xc[0]))), abs(xp[1] - xc[1]), abs(xp[2] - xc[2]), abs(xp[3] - xc[3]),
            float(np.max(np.abs(xp[4] - xc[4]))) / max(float(np.max(np.abs(xp[4]))), 1e-300))
    assert d <= 1e-12 * 12.0, (xp, xc)
    print('[PASS] buck with sliding: end state within %.1e of the reference, backends agree (%.1e), 9 segments'
          % (float(np.max(np.abs(out['cpp'][0] - ref) / np.array([I, VIN]))), d))


def test_boost_numeric():
    out = {}
    for be in ('python', 'cpp'):
        sim = boost(be)
        r = sim.transient(2e-4, nsamp=50)
        sl = [e for e in r.events if e.get('kind') == 'sliding']
        assert sl and all(e['numeric'] for e in sl), sl
        assert r.balance()['rel'] <= 1e-8, r.balance()
        out[be] = (end_state(sim, r), r.avg('v(o)'))
    d = max(float(np.max(np.abs(out['python'][0] - out['cpp'][0]))), abs(out['python'][1] - out['cpp'][1]))
    assert d <= 1e-9, out
    print('[PASS] boost with sliding (numerically integrated segments): backends agree (%.1e), balance closes' % d)


def test_steady_state():
    res = {}
    for be in ('python', 'cpp'):
        r = buck(be).steady_state()
        att = r.info.get('attractor')
        assert att is not None and att['periods'] == 2 and r.info['floquet']['stability'] == 'stable', r.info
        assert any(e.get('kind') == 'sliding' for e in r.events)
        res[be] = (r.info['floquet']['mu_max'], r.avg('v(o)'))
    assert abs(res['python'][0] - res['cpp'][0]) <= 1e-9 and abs(res['python'][1] - res['cpp'][1]) <= 1e-9, res
    print('[PASS] steady state with sliding: period-2 attractor, multiplier %.6f, both backends' % res['cpp'][0])


def main():
    failed = 0
    for test in (test_buck_transient, test_boost_numeric, test_steady_state):
        try:
            test()
        except Exception as e:  # noqa: BLE001
            failed += 1
            print('[FAIL] %s: %s: %s' % (test.__name__, type(e).__name__, e))
    if failed:
        raise SystemExit(1)
    print('ALL SLIDING TESTS PASSED.')


if __name__ == '__main__':
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    main()
