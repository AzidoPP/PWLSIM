"""Filippov sliding segments (pwlsim.sliding; sliding_watch.enter_sliding / slide_segment; record.SlidingPiece).

A peak-current buck whose clock sets a reset-dominant latch with a 50 % pulse, comparator on i_L without hysteresis:
while the pulse lasts, a current that reaches I_ref slides on it (the comparator resets, the latch sets again at
once).  Reference: an independent mode-by-mode integration of the ideal circuit (scipy DOP853, rtol 1e-13: on until
i = I_ref, sliding with i = I_ref and v' = (I_ref - v/R)/C while the pulse lasts, off / DCM after it).  The engine's
segment is the exact linear flow (affine case: the switch changes a source term only), entered at the located
crossing and left at the clock's falling edge into the side the fields after the edge decide (the on-side current
rises through the threshold at once: the comparator resets the latch at the edge).  Bound of the comparison: the
engine locates every event until each state changes by less than bisect_rtol (1e-10) of its scale across the
bracket, at most four events per period: 10 bisect_rtol per period, 1e-8 of the state scale over the 10 periods.
A boost with the same control has a state-dependent switching difference (lam rational in the state): its segments
are integrated numerically (marked numeric) -- both backends agree and the energy balance closes.
Checks: end states against the reference, the two backends equal (bars.TOOL_RESOLUTION of the scale,
tests/support/bars.py), energy balance (1e-9), the 'sliding'
event entries (lam in [0, 1]), Result paths on sliding pieces (integral_wave = integral, split shares add up to the
span, Fourier dc = avg), the steady state (period-2 attractor, the same on both backends).
With slope compensation (comparator on i_L plus a sawtooth): a threshold touched once per period is no sliding
(the alternation must be adjacent in time), and a continued run whose comparator bit contradicts its input reads
the comparator (the steady state equals the transient's mean).

usage: python -B -m tests.core.test_sliding"""
from __future__ import annotations

from tests.support import bars
from tests.support.numeric import finite_max
import copy
import os
import pickle

import numpy as np
from scipy.integrate import solve_ivp

import pwlsim as P

VIN, L, C, R, I, T = 12.0, 22e-6, 100e-6, 4.0, 2.8, 1e-5


def buck(be, load=None, monitor=None):
    """the peak-current buck; load: a time source drawn from the output node (current source o -> 0); monitor: (it stands
    before the current comparator, its threshold above that one's) of a comparator on the same current, unused"""
    c = P.Circuit()
    c.V('Vin', 'in', '0', VIN)
    c.SW('S1', 'in', 'sw', 0.0, float('inf'), 'q')
    c.D('D1', '0', 'sw', 0.0, 0.0, float('inf'))
    c.L('L1', 'sw', 'o', L)
    c.C('C1', 'o', '0', C)
    c.R('R1', 'o', '0', R)
    if load is not None:
        c.I('Il', 'o', '0', load)
    c.Clock('ck', T, duty=0.5)
    if monitor is not None and monitor[0]:
        c.Comparator('mon', 'L1.i', I + monitor[1])
    c.Comparator('pk', 'L1.i', I)
    if monitor is not None and not monitor[0]:
        c.Comparator('mon', 'L1.i', I + monitor[1])
    c.Latch('q', 'ck', 'pk', dominant='reset')
    return P.Simulator(c, T, {}, backend=be)


SECOND = (1.5 * L, 2.0, 3.0)


def single(be, Ls, Is, Rs):
    c = P.Circuit()
    c.V('Vin', 'in', '0', VIN)
    c.SW('S1', 'in', 'sw', 0.0, float('inf'), 'q')
    c.D('D1', '0', 'sw', 0.0, 0.0, float('inf'))
    c.L('L1', 'sw', 'o', Ls)
    c.C('C1', 'o', '0', C)
    c.R('R1', 'o', '0', Rs)
    c.Clock('ck', T, duty=0.5)
    c.Comparator('pk', 'L1.i', Is)
    c.Latch('q', 'ck', 'pk', dominant='reset')
    return P.Simulator(c, T, {}, backend=be)


def dual(be):
    """two peak-current bucks (the second with L2 = 1.5 L, I2 = 2 A, R2 = 3 ohm) on one clock: both slide in the
    same pulse"""
    c = P.Circuit()
    for s, (Ls, Is, Rs) in (('1', (L, I, R)), ('2', SECOND)):
        c.V('Vin' + s, 'in' + s, '0', VIN)
        c.SW('S' + s, 'in' + s, 'sw' + s, 0.0, float('inf'), 'q' + s)
        c.D('D' + s, '0', 'sw' + s, 0.0, 0.0, float('inf'))
        c.L('L' + s, 'sw' + s, 'o' + s, Ls)
        c.C('C' + s, 'o' + s, '0', C)
        c.R('R' + s, 'o' + s, '0', Rs)
        c.Comparator('pk' + s, 'L%s.i' % s, Is)
    c.Clock('ck', T, duty=0.5)
    c.Latch('q1', 'ck', 'pk1', dominant='reset')
    c.Latch('q2', 'ck', 'pk2', dominant='reset')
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


def buck_comp(be, D, h):
    """the buck with slope compensation: comparator on i_L plus a sawtooth m_a (t mod T), m_a = V_in / (2 L),
    threshold I + m_a D T, hysteresis h; the load of the period-1 orbit at duty D"""
    ma = VIN / (2 * L)
    vo = D * VIN
    c = P.Circuit()
    c.V('Vin', 'in', '0', VIN)
    c.SW('S1', 'in', 'sw', 0.0, float('inf'), 'q')
    c.D('D1', '0', 'sw', 0.0, 0.0, float('inf'))
    c.L('L1', 'sw', 'o', L)
    c.C('C1', 'o', '0', C)
    c.R('R1', 'o', '0', vo / (I - vo * (1 - D) * T / L / 2))
    c.V('Vr', 'r', '0', P.PWL([0.0, T], [0.0, ma * T], period=T))
    c.Clock('ck', T, duty=0.5)
    c.Comparator('pk', {'L1.i': 1.0, 'Vr.v': 1.0}, I + ma * D * T, hysteresis=h)
    c.Latch('q', 'ck', 'pk', dominant='reset')
    return P.Simulator(c, T, {}, backend=be)


def buck_reference(tend, load=None, corners=()):
    """the buck's ideal modes integrated one by one (scipy DOP853, rtol 1e-13); load(t): a current drawn from the
    output node, piecewise smooth with its corners at the times `corners` (each integration is split there)"""
    kw = dict(rtol=1e-13, atol=1e-15, method='DOP853')
    il = load if load is not None else (lambda t_: 0.0)

    def run(t, y, t1, mode):
        if t1 <= t:
            return t, y, False
        if mode == 'on':
            f = lambda t_, y_: [(VIN - y_[1]) / L, (y_[0] - y_[1] / R - il(t_)) / C]
            ev = lambda t_, y_: y_[0] - I
            ev.terminal, ev.direction = True, 1
        elif mode == 'off':
            f = lambda t_, y_: [-y_[1] / L, (y_[0] - y_[1] / R - il(t_)) / C]
            ev = lambda t_, y_: y_[0]
            ev.terminal, ev.direction = True, -1
        elif mode == 'dcm':
            f = lambda t_, y_: [0.0, (y_[0] - y_[1] / R - il(t_)) / C]
            ev = None
        else:
            f = lambda t_, y_: [0.0, (I - y_[1] / R - il(t_)) / C]
            ev = lambda t_, y_: VIN - y_[1]
            ev.terminal, ev.direction = True, -1
        for tb in [c_ for c_ in corners if t < c_ < t1] + [t1]:
            s = solve_ivp(f, (t, tb), y, events=[ev] if ev else None, **kw)
            t, y = s.t[-1], s.y[:, -1]
            if s.status == 1:
                return t, y, True
        return t, y, False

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
        assert dev <= 10 * float(sim.bisect_rtol) * tend / T, (be, x, ref, dev)
        b = r.balance()
        assert b['rel'] <= 1e-9, (be, b)
        sl = [e for e in r.events if e.get('kind') == 'sliding']
        assert len(sl) == 9 and all(len(e['surfaces']) == 1 and 0.0 <= e['lam_min'][0] <= e['lam_max'][0] <= 1.0
                                    and not e['numeric'] for e in sl), sl
        tw, yw = r.integral_wave('v(o)')
        sp = r.split('S1')
        assert abs(sp['on']['t'] + sp['off']['t'] - r.span) <= 1e-12 * r.span, sp
        c = r.fourier('v(o)', 2)
        assert abs(c[0].real - r.avg('v(o)')) <= 1e-12 * abs(r.avg('v(o)')), (c[0], r.avg('v(o)'))
        out[be] = (x, r.avg('v(o)'), r.rms('S1.i'), r.power('R1'), yw)
    xp, xc = out['python'], out['cpp']
    d = max(float(np.max(np.abs(xp[0] - xc[0]))), abs(xp[1] - xc[1]), abs(xp[2] - xc[2]), abs(xp[3] - xc[3]),
            float(np.max(np.abs(xp[4] - xc[4]))) / max(float(np.max(np.abs(xp[4]))), 1e-300))
    # two backends: bars.TOOL_RESOLUTION of the 12 V scale (tests/support/bars.py)
    assert d <= bars.TOOL_RESOLUTION * 12.0, (xp, xc)
    print('[PASS] buck with sliding: end state within %.1e of the reference, backends agree (%.1e), 9 segments'
          % (float(np.max(np.abs(out['cpp'][0] - ref) / np.array([I, VIN]))), d))


def test_second_comparator_on_the_input():
    """a comparator on the input of the chattering one, its threshold closer than the event loop resolves: whichever is
    declared first, the motion slides as without it"""
    tend = 2.3 * T
    for be in ('python', 'cpp'):
        sim = buck(be)
        alone = sim.transient(tend, nsamp=2)
        x0, slides = end_state(sim, alone), sum(e['kind'] == 'sliding' for e in alone.events)
        for first in (True, False):
            for above in (1e-11, -1e-11, 1e-12, 0.0):
                sim = buck(be, monitor=(first, above))
                sim.max_events_period = 300
                r = sim.transient(tend, nsamp=2)
                n = sum(e['kind'] == 'sliding' for e in r.events)
                dev = float(np.max(np.abs(end_state(sim, r) - x0) / np.array([I, VIN])))
                assert n == slides and dev <= bars.TOOL_RESOLUTION, (be, first, above, n, slides, dev)
    print('[PASS] second comparator on the input of a chattering one: same motion in either order')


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


def test_integration_that_fails():
    """the boost sliding from 3.52 us on, beside a capacitor charged by a source in proportion to its own voltage: v = v0
    e^(a t) with a = 1.4e8 / s, 1 V at the entry; its rate a v passes the largest binary64 number, e^709.8, 4.9 us later, inside
    the segment.  No step reaches the end of the segment with a finite state: refused by name, on both backends"""
    a = 1.4e8
    for be in ('python', 'cpp'):
        for grows in (False, True):
            c = P.Circuit()
            c.V('Vin', 'in', '0', 5.0)
            c.L('L1', 'in', 'sw', L, i0=2.0)
            c.SW('S1', 'sw', '0', 0.0, float('inf'), 'q')
            c.D('D1', 'sw', 'o', 0.0, 0.0, float('inf'))
            c.C('C1', 'o', '0', C, v0=5.5)
            c.R('R1', 'o', '0', 20.0)
            c.C('Cz', 'z', '0', 1.0, v0=np.exp(-a * 3.52e-6))
            c.G('Gz', '0', 'z', {'v(z)': a if grows else -a})
            c.Clock('ck', T, duty=0.9)
            c.Comparator('pk', 'L1.i', I)
            c.Latch('q', 'ck', 'pk', dominant='reset')
            sim = P.Simulator(c, T, {}, backend=be)
            if not grows:
                r = sim.transient(0.9 * T, nsamp=2)
                assert [e['numeric'] for e in r.events if e['kind'] == 'sliding'] == [True] and np.all(np.isfinite(r.x1)), be
                continue
            try:
                sim.transient(0.9 * T, nsamp=2)
            except P.ChatteringError as e:
                assert 'the numerical integration of the motion fails 4.9' in str(e), (be, e)
            else:
                raise AssertionError('%s: a segment whose state is not finite was accepted' % be)
    print('[PASS] a sliding segment that no step can continue is refused, both backends')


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


def test_touch_once_per_period():
    """slope compensation without hysteresis: the settled orbit touches the threshold once per period (on, off at
    once); the touches of successive periods are a period apart, not a still alternation (no refusal, no segment
    formed from them), and the backends agree"""
    out = {}
    for be in ('python', 'cpp'):
        sim = buck_comp(be, 0.6, 0.0)
        r = sim.transient(3e-3, nsamp=2)
        out[be] = (end_state(sim, r), r.avg('v(o)'))
    d = max(float(np.max(np.abs(out['python'][0] - out['cpp'][0]))), abs(out['python'][1] - out['cpp'][1]))
    assert d <= 1e-9 * VIN, out
    assert abs(out['cpp'][0][1] - 0.6 * VIN) <= 0.02 * VIN, out
    print('[PASS] threshold touched once per period (slope compensation, no hysteresis): runs, backends agree (%.1e)'
          % d)


def test_continued_start_comparator():
    """a continued run whose gate vector contradicts its state (the comparator bit set while its input is far
    below the lower threshold) reads the comparator from its input; the orbit solver's iterates carry such gate
    vectors: the steady state is the converter's orbit, not the rest state with the latch held in reset"""
    for be in ('python', 'cpp'):
        sim = buck_comp(be, 0.75, 0.02)
        r = sim.transient(3e-3, nsamp=2)
        r = sim.transient(3e-3 + 20 * T, t0=3e-3, x0=r.x1, key0=r.final_key, gv0=r.final_gv,
                          pending0=r.final_pending, suppress0=r.final_suppress, nsamp=2)
        vo_tr = r.avg('v(o)')
        s = sim.steady_state()
        assert abs(s.avg('v(o)') - vo_tr) <= 2e-3 * vo_tr, (be, s.avg('v(o)'), vo_tr, s.info.get('gv0'))
        # at rest with the comparator bit set: its input (0) is far below the lower threshold
        r0 = sim.transient(T, x0=np.zeros(len(sim.state_names)), gv0={'ck': 1, 'pk': 1, 'q': 0}, nsamp=2)
        assert r0.value('L1.i', 'end') > 0.1, (be, r0.value('L1.i', 'end'))
    print('[PASS] continued run reads contradicted comparator bits: steady state equals the transient, both backends')


def chained(sim, cuts, tend):
    """the run 0 -> tend split at the cuts, each piece continued from the full continuation data of the one before"""
    r, t0 = None, 0.0
    for t1 in sorted(cuts) + [tend]:
        if r is None:
            r = sim.transient(t1, nsamp=2)
        else:
            r = sim.transient(t1, t0=t0, x0=r.x1, key0=r.final_key, gv0=r.final_gv, pending0=r.final_pending,
                              suppress0=r.final_suppress, nsamp=2)
        t0 = t1
    return r


def test_split_runs():
    """a run split anywhere -- inside a sliding segment, at its entry, at its exit (the clock's falling edge), at a
    clock edge, in the off phase -- and continued from the full continuation data ends where the single run ends.
    Bound: every cut can move the comparator crossings that follow by the event-time resolution (~1e-13 s, ~5e-8 A
    at the on-slope), 1e-8 of the state scale per cut"""
    tend = 7.290034831e-05
    worst = 0.0
    for be in ('python', 'cpp'):
        sim = buck(be)
        ref = sim.transient(tend, nsamp=2)
        x_ref = end_state(sim, ref)
        entry = [e['t'] for e in ref.events if e.get('kind') == 'sliding' and 3e-5 < e['t'] < 6e-5]
        assert len(entry) >= 2, entry
        cases = {'inside': [4.271082194e-05], 'off phase, then inside': [3.534833778333231e-05, 4.271082194e-05],
                 'entry': [entry[0]], 'exit': [4.5e-05], 'clock edge': [5e-05],
                 'all': [3.534833778333231e-05, entry[0], entry[1], 4.271082194e-05, 4.5e-05, 5e-05,
                         entry[-1] + 1e-7]}
        for name, cuts in cases.items():
            x = end_state(sim, chained(sim, cuts, tend))
            dev = float(np.max(np.abs(x - x_ref) / np.array([I, VIN])))
            assert dev <= 1e-8 * len(cuts), (be, name, x, x_ref, dev)
            worst = finite_max(worst, dev)
    print('[PASS] runs split inside / at the entry / at the exit of sliding segments and at clock edges equal the '
          'single run (%.1e of scale), both backends' % worst)


def test_staggered_sensitivity():
    """Independent converters have a block-diagonal period Jacobian in either order of slide entry."""
    for be in ('python', 'cpp'):
        sim = dual(be)
        names = list(sim.state_names)
        for i1, i2 in ((2.1, 1.4), (2.0, 1.7)):
            initial = {'L1.i': i1, 'L2.i': i2, 'C1.v': 5., 'C2.v': 5.}
            x = np.array([initial[name] for name in names])
            slides = [len(e['lam_min']) for e in sim.transient(T, x0=x).events if e.get('kind') == 'sliding']
            assert slides == [1, 2], slides
            _, J, run = sim.period_map(x)
            assert not run.get('jac_bad')
            ref = np.zeros_like(J)
            for index, params in (('1', (L, I, R)), ('2', SECOND)):
                one = single(be, *params)
                ids = [names.index(name.replace('1.', index + '.')) for name in one.state_names]
                ref[np.ix_(ids, ids)] = one.period_map(x[ids])[1]
            np.testing.assert_allclose(J, ref, rtol=1e-9, atol=1e-9)
            # Event resolution of order 1e-10 divided by the 1e-4 state perturbation.
            h = 1e-4
            fd = np.column_stack([(sim.period_map(x+d, jac=False)[0] - sim.period_map(x-d, jac=False)[0])/(2*h)
                                  for d in h*np.eye(len(x))])
            np.testing.assert_allclose(J, fd, rtol=1e-6, atol=1e-6)
    print('[PASS] staggered sliding sensitivity matches both independent maps and central differences')


def test_two_surfaces():
    """two converters on one clock slide on the intersection of their comparators' surfaces; they share no element,
    so the switchings act additively and the motion is the product of the two one-surface slidings: each converter
    of the pair ends where it ends alone (bound: the event-time resolution of the crossings, ~5e-8 A per period, 1e-6
    of the scale over 20 periods), the run split inside a two-surface segment equals the single run, the segments on
    two surfaces carry both shares, and the steady state's averages equal those of the two converters alone"""
    tend = 2e-4
    out = {}
    for be in ('python', 'cpp'):
        sim = dual(be)
        r = sim.transient(tend, nsamp=2)
        names = list(sim.state_names)
        x = np.asarray(r.x1, float)
        both = [e for e in r.events if e.get('kind') == 'sliding' and len(e['lam_min']) == 2]
        assert both and all(len(e['surfaces']) == 2 and min(e['lam_min']) >= 0.0 and max(e['lam_max']) <= 1.0
                            for e in both), both[:2]
        for s, prm in (('1', (L, I, R)), ('2', SECOND)):
            s1 = single(be, *prm)
            r1 = s1.transient(tend, nsamp=2)
            x1 = end_state(s1, r1)
            xd = np.array([x[names.index('L%s.i' % s)], x[names.index('C%s.v' % s)]])
            dev = float(np.max(np.abs(xd - x1) / np.array([prm[1], VIN])))
            assert dev <= 1e-6, (be, s, xd, x1, dev)
        t_cut = 0.5 * (both[3]['t'] + both[3]['t_end'])
        r2 = chained(sim, [t_cut], tend)
        dev = float(np.max(np.abs(np.asarray(r2.x1) - x) / np.maximum(np.abs(x), 1.0)))
        assert dev <= 1e-8, (be, dev)
        s = sim.steady_state()
        for s_, prm in (('1', (L, I, R)), ('2', SECOND)):
            s1 = single(be, *prm).steady_state()
            assert abs(s.avg('v(o%s)' % s_) - s1.avg('v(o)')) <= 1e-9 * VIN, (be, s_, s.avg('v(o%s)' % s_),
                                                                                s1.avg('v(o)'))
        out[be] = x
    d = float(np.max(np.abs(out['python'] - out['cpp'])))
    assert d <= 1e-9 * VIN, out
    print('[PASS] two converters sliding on two surfaces at once: each ends where it ends alone, split run equals the '
          'single run, backends agree (%.1e)' % d)


def test_comparator_on_switch_current():
    """a comparator on the current of the switch it commands (S1.i): its input jumps to zero when it turns the switch
    off.  Clock low at the crossing (5.14 us): the instant settles with the bit read from the input (0), the latch
    stays reset until the next clock edge -- a split run equals the single run.  Clock high at the crossing (the second
    period, 10.06 us): the bit read from the input sets the latch again, which turns the switch on, whose current
    sets the bit -- no configuration of the instant agrees with the bit: refused as an inconsistent instant, by the
    transient and the steady state alike, on both backends"""
    for be in ('python', 'cpp'):
        c = P.Circuit()
        c.V('Vin', 'in', '0', VIN)
        c.SW('S1', 'in', 'sw', 0.0, float('inf'), 'q')
        c.D('D1', '0', 'sw', 0.0, 0.0, float('inf'))
        c.L('L1', 'sw', 'o', L)
        c.C('C1', 'o', '0', C)
        c.R('R1', 'o', '0', R)
        c.Clock('ck', T, duty=0.5)
        c.Comparator('pk', 'S1.i', I)
        c.Latch('q', 'ck', 'pk', dominant='reset')
        sim = P.Simulator(c, T, {}, backend=be)
        r = sim.transient(9e-6, nsamp=2)
        gates = list(sim.net.gate_names)
        assert int(np.asarray(r.final_gv)[gates.index('pk')]) == 0, (be, r.final_gv)
        r1 = sim.transient(7e-6, nsamp=2)
        r1b = sim.transient(5.2e-6, nsamp=2)
        r2 = sim.transient(7e-6, t0=5.2e-6, x0=r1b.x1, key0=r1b.final_key, gv0=r1b.final_gv,
                           pending0=r1b.final_pending, suppress0=r1b.final_suppress, nsamp=2)
        assert float(np.max(np.abs(np.asarray(r2.x1) - np.asarray(r1.x1)))) <= 1e-12 * VIN, (be, r1.x1, r2.x1)
        for call in (lambda: sim.transient(2e-5, nsamp=2), lambda: sim.steady_state()):
            try:
                call()
            except P.ChatteringError as e:
                assert 'inconsistent instant' in str(e) and 'pk' in str(e), (be, e)
            else:
                raise AssertionError('%s: the inconsistent instant was accepted' % be)
    # two comparators whose switches move each other's inputs: v(a) = r / 2 crosses 0.5 V at 2 us ln 2 (r: 1 mA into
    # 1 nF through 1k + 1k); A closes SA (5 V onto b), B (v(b) > 2.5 V) shorts a.  At the crossing no bit pattern is
    # consistent ((1,1): v(a) = 0; (1,0): v(b) = 5 V; (0,1): v(b) = 0; (0,0): A due): refused, a bit flipped during the
    # instant being re-read like any other
    for be in ('python', 'cpp'):
        c = P.Circuit()
        c.I('I1', '0', 'r', 1e-3)
        c.C('C1', 'r', '0', 1e-9)
        c.R('R1', 'r', 'a', 1e3)
        c.R('R2', 'a', '0', 1e3)
        c.SW('SB', 'a', '0', 1e-3, float('inf'), 'B')
        c.Comparator('A', 'v(a)', 0.5)
        c.V('V2', 'p', '0', 5.0)
        c.SW('SA', 'p', 'b', 1e-3, float('inf'), 'A')
        c.R('R3', 'b', '0', 1e3)
        c.Comparator('B', 'v(b)', 2.5)
        try:
            P.Simulator(c, 1e-5, {}, backend=be).transient(2e-6, nsamp=2)
        except P.ChatteringError as e:
            assert 'inconsistent instant at t = 1.3862943612e-06' in str(e), (be, e)
        else:
            raise AssertionError('%s: no consistent bit pattern, accepted' % be)
    print('[PASS] comparator on its own switch current: bit read from its input at the instant, inconsistent instant '
          'refused (also two comparators moving each other), both backends')


def test_comparator_resting_on_threshold():
    """a zero-hysteresis comparator whose input is a DC source equal to its threshold, its bit given as 1 by a
    continued run start, its switch loading an RC; an unrelated pulse source steps four times in the run.  The input
    does not move at those instants: neither trigger crosses and the bit stays 1 to the end -- the switch conducts
    throughout, the capacitor decays towards V_d R5 / (R1 + R5) (closed form, 1e-12 of V_d)"""
    for be in ('python', 'cpp'):
        c = P.Circuit()
        c.V('Ve', 'e', '0', 2.5)
        c.Comparator('eq', 'v(e)', 2.5)
        c.V('Vd', 'd', '0', 5.0)
        c.R('R1', 'd', 'z', 1e3)
        c.C('C1', 'z', '0', 1e-6)
        c.SW('S3', 'z', 'w', 0.0, float('inf'), 'eq')
        c.R('R5', 'w', '0', 1e3)
        c.V('Vp', 'p', '0', P.Pulse(0.0, 1.0, delay=0.25e-3, width=0.25e-3, period=1e-3))
        c.R('Rp', 'p', '0', 1e3)
        sim = P.Simulator(c, 1e-3, {}, backend=be)
        gates = list(sim.net.gate_names)
        r1 = sim.transient(1.1e-3, nsamp=2)
        gv = {n: int(v) for n, v in zip(gates, np.asarray(r1.final_gv).tolist())}
        gv['eq'] = 1
        v0 = float(r1.value('C1.v', 'end'))
        r2 = sim.transient(3e-3, t0=1.1e-3, x0=r1.x1, gv0=gv, nsamp=2)
        assert int(np.asarray(r2.final_gv)[gates.index('eq')]) == 1, (be, r2.final_gv, r2.events)
        assert not [e for e in r2.events if e.get('triggered')], (be, r2.events)
        tau, vinf = 1e3 * 1e-6 / 2, 2.5
        v_ref = vinf + (v0 - vinf) * np.exp(-(3e-3 - 1.1e-3) / tau)
        assert abs(r2.value('C1.v', 'end') - v_ref) <= 1e-12 * 5.0, (be, r2.value('C1.v', 'end'), v_ref)
    print('[PASS] comparator resting on its threshold keeps its bit through unrelated source steps, both backends')


def test_time_varying_load():
    """sliding segments across the corners of a PWL load current (a corner inside a segment, the ramp between two
    corners, a corner at the clock's falling edge) and under a sine load: at a scheduled instant inside a segment the
    fields after it decide -- both sides still drive the current onto the threshold, the motion slides on from the
    instant (the segment restarts there, no chattering in between); at the falling edge the on-side field drives it
    through, the segment ends.  Reference: the ideal modes integrated one by one with the load (buck_reference),
    split at the corners; bound as in test_buck_transient"""
    tk = [0.0, 1.23e-5, 1.27e-5, 2.5e-5, 3.31e-5, 5.52e-5, 1e-4]
    ik = [0.0, 0.0, 0.6, 0.55, 0.6, -0.4, 0.3]
    A, f = 0.5, 37e3
    cases = (('pwl', P.PWL(tk, ik), lambda t_: float(np.interp(t_, tk, ik)), tk[1:-1], (1.23e-5, 1.27e-5, 3.31e-5)),
             ('sine', P.Sine(A, f), lambda t_: A * np.sin(2 * np.pi * f * t_), (), ()))
    tend = 6e-5
    worst = 0.0
    for name, src, il, corners, inside in cases:
        ref = buck_reference(tend, il, corners)
        out = {}
        for be in ('python', 'cpp'):
            sim = buck(be, src)
            r = sim.transient(tend, nsamp=2)
            x = end_state(sim, r)
            dev = float(np.max(np.abs(x - ref) / np.array([I, VIN])))
            assert dev <= 10 * float(sim.bisect_rtol) * tend / T, (be, name, x, ref, dev)
            worst = finite_max(worst, dev)
            sl = [e for e in r.events if e.get('kind') == 'sliding']
            for tc in inside:                # the segment ends at the corner and the next starts there
                assert any(e['t_end'] == tc for e in sl) and any(e['t'] == tc for e in sl), (be, name, tc, sl)
            out[be] = (x, [(e['t'], e['t_end']) for e in sl])
        # two backends: bars.TOOL_RESOLUTION of the VIN scale (tests/support/bars.py); segment counts exact
        assert np.max(np.abs(out['python'][0] - out['cpp'][0])) <= bars.TOOL_RESOLUTION * VIN, out
        assert len(out['python'][1]) == len(out['cpp'][1]), out
    print('[PASS] sliding under PWL / sine loads: continues across source corners, ends at the falling edge; within '
          '%.1e of the reference, both backends' % worst)


def test_lam_definition():
    """lam of every 'sliding' entry is the share of the side the comparator's rising trigger switches to (here the
    switch off), its range taken over the whole segment with both ends: on i_L = I the off share is 1 - v / V_in for
    the buck (peak-current latch and a bang-bang gate q = not pk alike) and V_in / v for the boost (closed forms of
    i_L' = 0; v monotone along each segment), 1e-12; the same on both backends"""
    def bang(be):
        c = P.Circuit()
        c.V('Vin', 'in', '0', VIN)
        c.SW('S1', 'in', 'sw', 0.0, float('inf'), 'q')
        c.D('D1', '0', 'sw', 0.0, 0.0, float('inf'))
        c.L('L1', 'sw', 'o', L)
        c.C('C1', 'o', '0', C)
        c.R('R1', 'o', '0', R)
        c.Comparator('pk', 'L1.i', I)
        c.Logic('q', 'not', ['pk'])
        return P.Simulator(c, T, {}, backend=be)
    worst, count = 0.0, {}
    for name, make, tend, off in (('buck', buck, 1e-3, lambda v: 1 - v / VIN),
                                  ('bang', bang, 2e-4, lambda v: 1 - v / VIN),
                                  ('boost', boost, 1e-3, lambda v: 5.0 / v)):
        for be in ('python', 'cpp'):
            sim = make(be)
            r = sim.transient(tend, nsamp=2)
            iv = list(sim.state_names).index('C1.v')
            sl = [e for e in r.events if e.get('kind') == 'sliding']
            assert sl, (name, be)
            for e in sl:
                p = r.pieces[e['piece']]
                ends = [off(float(r.state_at(p, s)[iv])) for s in (0.0, p.tb - p.ta)]
                d = max(abs(e['lam_min'][0] - min(ends)), abs(e['lam_max'][0] - max(ends)))
                assert d <= 1e-12, (name, be, e, ends)
                worst = finite_max(worst, d)
            count[name, be] = [(e['lam_min'][0], e['lam_max'][0]) for e in sl]
        # two backends: lam (a share in [0, 1]) within bars.TOOL_RESOLUTION (tests/support/bars.py); counts exact
        assert len(count[name, 'python']) == len(count[name, 'cpp']) and np.allclose(
            count[name, 'python'], count[name, 'cpp'], rtol=0, atol=bars.TOOL_RESOLUTION), name
    print('[PASS] lam = the off share at both ends of every segment (buck, bang-bang, boost), %.1e, both backends'
          % worst)


def delayed_reference(tend, d):
    """the buck with a comparator delay d (no hysteresis), event by event without pwlsim: the comparator's undelayed
    decision flips at every crossing of i = I and reaches its bit d later; the reset-dominant latch is evaluated at
    the clock edges and the bit writes; modes on / off / DCM integrated by scipy DOP853 (rtol 1e-13)"""
    kw = dict(rtol=1e-13, atol=1e-15, method='DOP853')
    t, y, pk, q, ck, raw, pend = 0.0, np.array([0.0, 0.0]), 0, 1, 1, 0, []
    edges = [k * T / 2 for k in range(1, int(2 * tend / T) + 2)]
    while t < tend:
        on = q == 1
        tb = min([tend] + [e for e in edges if e > t] + [p_[0] for p_ in pend])

        def f(t_, y_):
            di = (VIN - y_[1]) / L if on else (-y_[1] / L if y_[0] > 0 else 0.0)
            return [di, (y_[0] - y_[1] / R) / C]
        cross = lambda t_, y_: y_[0] - I
        cross.terminal, cross.direction = True, (-1 if raw else 1)
        zero = lambda t_, y_: y_[0]
        zero.terminal, zero.direction = True, -1
        sol = solve_ivp(f, (t, tb), y, events=[cross] + ([] if on else [zero]), **kw)
        t, y = sol.t[-1], sol.y[:, -1].copy()
        if sol.status == 1:
            if len(sol.t_events[0]):
                raw = 1 - raw
                pend.append((t + d, raw))
            else:
                y[0] = 0.0
            continue
        if t >= tend:
            break
        for e in edges:
            if e == t:
                ck = 1 if round(e / T * 2) % 2 == 0 else 0
        for p_ in [p_ for p_ in pend if p_[0] == t]:
            pk = p_[1]
            pend.remove(p_)
        q = 0 if pk else (1 if ck else q)
    return y


def test_comparator_delay():
    """a comparator with a delay d and no hysteresis in the same loop: the delayed loop oscillates around the
    threshold (on for d past each upward crossing, off for d past each downward one), a resolved relay cycle -- no
    sliding segment is formed; the run equals the delayed loop integrated event by event (delayed_reference) within
    10 bisect_rtol per located event, both backends alike (d = 50 ns and 10 ns, three periods)"""
    worst = 0.0
    for d in (5e-8, 1e-8):
        ref = delayed_reference(3e-5, d)
        out = {}
        for be in ('python', 'cpp'):
            c = P.Circuit()
            c.V('Vin', 'in', '0', VIN)
            c.SW('S1', 'in', 'sw', 0.0, float('inf'), 'q')
            c.D('D1', '0', 'sw', 0.0, 0.0, float('inf'))
            c.L('L1', 'sw', 'o', L)
            c.C('C1', 'o', '0', C)
            c.R('R1', 'o', '0', R)
            c.Clock('ck', T, duty=0.5)
            c.Comparator('pk', 'L1.i', I, delay=d)
            c.Latch('q', 'ck', 'pk', dominant='reset')
            sim = P.Simulator(c, T, {}, backend=be)
            r = sim.transient(3e-5, nsamp=2)
            assert not [e for e in r.events if e.get('kind') == 'sliding'], (be, d)
            n_ev = sum(1 for e in r.events if e.get('kind') == 'state')
            x = end_state(sim, r)
            dev = float(np.max(np.abs(x - ref) / np.array([I, VIN])))
            assert dev <= 10 * float(sim.bisect_rtol) * n_ev, (be, d, x, ref, dev, n_ev)
            worst = finite_max(worst, dev)
            out[be] = x
        # two backends: bars.TOOL_RESOLUTION of the VIN scale (tests/support/bars.py)
        assert np.max(np.abs(out['python'] - out['cpp'])) <= bars.TOOL_RESOLUTION * VIN, out
    # beside a sliding converter on the same clock: the delayed comparator's bit writes are scheduled instants inside
    # the other converter's segments, which continue across them; each converter ends where it ends alone
    def pair(be, parts):
        c = P.Circuit()
        for s, (Ls, Is, Rs, dl) in parts:
            c.V('Vin' + s, 'in' + s, '0', VIN)
            c.SW('S' + s, 'in' + s, 'sw' + s, 0.0, float('inf'), 'q' + s)
            c.D('D' + s, '0', 'sw' + s, 0.0, 0.0, float('inf'))
            c.L('L' + s, 'sw' + s, 'o' + s, Ls)
            c.C('C' + s, 'o' + s, '0', C)
            c.R('R' + s, 'o' + s, '0', Rs)
            c.Comparator('pk' + s, 'L%s.i' % s, Is, delay=dl)
            c.Latch('q' + s, 'ck', 'pk' + s, dominant='reset')
        c.Clock('ck', T, duty=0.5)
        return P.Simulator(c, T, {}, backend=be)
    parts = (('1', (L, I, R, 0.0)), ('2', (1.5 * L, 2.0, 3.0, 2e-8)))
    for be in ('python', 'cpp'):
        sim = pair(be, parts)
        r = sim.transient(5e-5, nsamp=2)
        names, x = list(sim.state_names), np.asarray(r.x1)
        assert sum(1 for e in r.events if e.get('kind') == 'sliding') > 100, be
        for s_, prm in parts:
            alone = pair(be, [(s_, prm)])
            ra = alone.transient(5e-5, nsamp=2)
            na, xa = list(alone.state_names), np.asarray(ra.x1)
            n_ev = sum(1 for e in ra.events if e.get('kind') == 'state')
            dev = finite_max(abs(x[names.index(k_ % s_)] - xa[na.index(k_ % s_)]) / sc_ for k_, sc_ in (('L%s.i', prm[1]),
                                                                                                ('C%s.v', VIN)))
            assert dev <= (1e-12 if prm[3] == 0.0 else 10 * float(sim.bisect_rtol) * n_ev), (be, s_, dev)
    print('[PASS] comparator with a delay: a resolved relay cycle, no sliding segment, within %.1e of the event-by-'
          'event reference; beside a sliding converter each ends where it ends alone, both backends' % worst)


def test_small_hysteresis():
    """a comparator hysteresis h the event loop cannot resolve -- its two thresholds closer than the unarmed band of
    the guard (UNARMED_THRESHOLD_FACTOR x the event tolerance, about 2e-8 of the 2.8 A threshold here) -- is a
    zero-hysteresis comparator: the run slides on the middle of the band and equals the run with h = 0 within h
    (h / I = 1e-9, 1e-8).  A resolvable band whose relay cycle needs more reversals than the event budget (h / I = 1e-6
    with max_events_period 200) is refused by its real reason: the relay cycle of a narrow band, whose h -> 0 limit
    is the sliding motion"""
    def sim_h(be, h):
        c = P.Circuit()
        c.V('Vin', 'in', '0', VIN)
        c.SW('S1', 'in', 'sw', 0.0, float('inf'), 'q')
        c.D('D1', '0', 'sw', 0.0, 0.0, float('inf'))
        c.L('L1', 'sw', 'o', L)
        c.C('C1', 'o', '0', C)
        c.R('R1', 'o', '0', R)
        c.Clock('ck', T, duty=0.5)
        c.Comparator('pk', 'L1.i', I, hysteresis=h)
        c.Latch('q', 'ck', 'pk', dominant='reset')
        return P.Simulator(c, T, {}, backend=be)
    for be in ('python', 'cpp'):
        s0 = sim_h(be, 0.0)
        x0 = end_state(s0, s0.transient(1e-4, nsamp=2))
        for rel in (1e-9, 1e-8):
            sim = sim_h(be, rel * I)
            r = sim.transient(1e-4, nsamp=2)
            assert sum(1 for e in r.events if e.get('kind') == 'sliding') == 9, (be, rel)
            dev = float(np.max(np.abs(end_state(sim, r) - x0) / np.array([I, VIN])))
            assert dev <= rel, (be, rel, dev)
        sim = sim_h(be, 1e-6 * I)
        sim.max_events_period = 200
        try:
            sim.transient(1e-4, nsamp=2)
        except P.EventDensityError as e:
            assert 'relay cycle of a hysteresis band' in str(e) and 'Filippov sliding motion' in str(e), (be, e)
        else:
            raise AssertionError('%s: the relay cycle beyond the event budget was not refused' % be)
    print('[PASS] hysteresis below the unarmed band slides (within h of h = 0); a resolvable narrow band beyond the event '
          'budget is refused as a relay cycle, both backends')


def test_mode_algebra():
    """the k-surface sliding flow (pwlsim.sliding.SlidingMode) on two independent one-state loops x_i' = +a_i (side
    A_i) or -b_i (side B_i) with surfaces x_i = 1: the shares are lam_i = a_i / (a_i + b_i), the weights of the four
    configurations their products, the field zero on the surfaces; a configuration that is not the sum of the single
    switchings' changes (an interaction term) is refused as coupled, and so is a pair of surfaces the switchings do
    not move independently (C D singular)"""
    from pwlsim.sliding import SlidingMode, SlidingCoupled, mix_weights
    a, b = np.array([3.0, 1.0]), np.array([1.0, 4.0])

    def M(bits, extra=0.0):
        m = np.zeros((3, 3))
        for i in range(2):
            m[i, 2] = -b[i] if bits >> i & 1 else a[i]
        if bits == 3:
            m[0, 2] += extra
        return m
    C = np.array([[1.0, 0.0, -1.0], [0.0, 1.0, -1.0]])
    z = np.array([1.0, 1.0, 1.0])
    mode = SlidingMode([M(k) for k in range(4)], C, z, np.ones(3))
    lam = mode.lam(z)
    assert mode.affine and np.allclose(lam, a / (a + b), rtol=0, atol=1e-15), lam
    assert np.allclose(mode.weights(z), mix_weights(lam), atol=1e-15)
    assert np.allclose(mode.weights(z), [(1 - lam[0]) * (1 - lam[1]), lam[0] * (1 - lam[1]), (1 - lam[0]) * lam[1],
                                         lam[0] * lam[1]], atol=1e-15)
    assert np.max(np.abs(mode.field(z))) <= 1e-15 and mode.attractive(z)
    def same(bits):
        """both switchings change both rates alike: C D singular"""
        m = np.zeros((3, 3))
        m[0, 2] = m[1, 2] = 1.0 - 2.0 * bin(bits).count('1')
        return m
    for bad in ([M(k, extra=0.5) for k in range(4)], [same(k) for k in range(4)]):
        try:
            SlidingMode(bad, C, z, np.ones(3))
        except SlidingCoupled as e:
            assert 'surfaces' in str(e), e
        else:
            raise AssertionError('coupled switchings accepted')
    # a surface the two sides drive away from (A down, B up): the convex share a / (a + b) lies in (0, 1), but the
    # surface repels (c D z > 0): not attractive.  A run cannot alternate there without delay -- each firing of a pair
    # happens where the field before it drives the guard across, so a still alternation is attractive up to its
    # stillness band (a tangency) -- the refusal covers that band
    def Mr(bits):
        m = np.zeros((2, 2))
        m[0, 1] = 1.0 if bits else -3.0
        return m
    rep = SlidingMode([Mr(0), Mr(1)], np.array([[1.0, -1.0]]), np.array([1.0, 1.0]), np.ones(2))
    assert np.allclose(rep.lam(np.array([1.0, 1.0])), [0.75], atol=1e-15) and not rep.attractive(np.array([1.0, 1.0]))
    print('[PASS] two-surface sliding: shares and product weights of independent loops, coupled switchings refused, '
          'a repelling surface not attractive')


def test_sliding_spectrum_and_competing_peaks():
    """A damped sinusoid with two almost equal maxima during one sliding segment."""
    span = 4e-6
    first, second = 6.5/32, .82
    w = 2*np.pi / ((second-first)*span)
    phi = np.pi/2 - w*first*span
    tmax = (np.arctan(w)-phi)/w
    peak = np.exp(-tmax)*np.sin(w*tmax+phi)

    def integral(frequency):
        z = (-1.+1j*frequency)*span
        return np.expm1(z)/z

    omega = 2*np.pi*np.arange(129)/span
    ref = (np.exp(1j*phi)*integral(w-omega) - np.exp(-1j*phi)*integral(-w-omega))/(2j)
    for be in ('python', 'cpp'):
        c = buck(be).ckt
        c.V('vtest', 'm', 0, P.Sine(1., w/(2*np.pi), phase=np.degrees(phi), damping=1.))
        c.R('rtest', 'm', 0, 1.)
        sim = P.Simulator(c, T, {}, backend=be)
        r = sim.transient(span, x0={'L1.i': I, 'C1.v': 5.}, nsamp=2)
        assert any(e.get('kind') == 'sliding' and e['t'] < tmax and e['t_end'] == span for e in r.events)
        got = r.peak('v(m)', exact=True)
        assert abs(got['max'] - peak) < 1e-10 and abs(got['t_max']-tmax) < 1e-7*span, got
        np.testing.assert_allclose(r.fourier('v(m)', 128), ref, atol=1e-10, rtol=0.)
    print('[PASS] sliding spectrum through harmonic 128 and competing maxima against a damped sinusoid')


def test_peak_between_uneven_nodes():
    """the peak search of a segment on panels with a narrow last one, for oscillations of half a period per panel: a peak
    beside an end of the segment or far from its node is found (against a dense evaluation)"""
    from pwlsim.record import SLIDING_QUAD_POINTS, smooth_extrema
    x = np.polynomial.legendre.leggauss(SLIDING_QUAD_POINTS)[0]
    rng, worst = np.random.default_rng(1), 0.0
    for _ in range(400):
        n = int(rng.integers(1, 5))
        edges = np.append(np.arange(n + 1.0), n + 10.0 ** rng.uniform(-4, 0))
        nodes = (edges[:-1, None] + np.diff(edges)[:, None] * 0.5 * (x + 1.0)).ravel()
        phase, decay, slope = rng.uniform(0, 2 * np.pi), rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3)

        def f(s):
            return np.exp(decay * s) * np.cos(np.pi * s + phase) + slope * s
        at = np.concatenate([[0.0], nodes, edges[-1:]])
        _, (low, high) = smooth_extrema(f, at, f(at), 1e-9 * edges[-1])
        y = f(np.linspace(0.0, edges[-1], 4001))
        worst = max(worst, float(y.max()) - high, low - float(y.min()))
    assert worst <= bars.TOOL_RESOLUTION, worst
    print('[PASS] peaks between uneven nodes: missed by at most %.1e' % worst)


def test_outputs_inside_segment():
    """state_at and the exact extrema inside a sliding segment: a PCM buck with a second LC stage (L1 22 uH, C1 10 uF,
    L2 10 uH, C2 100 uF, R 4 ohm) and one long set pulse (clock period 2 ms): from rest the switch is on until i1 = I,
    then i1 slides on I while the L2-C2-R stage rings (an interior maximum of i(L2) inside the segment, 3.24e-5 s;
    the run ends at 3.5e-5 s, before the segment exits at v_C1 = 0).
    Reference without pwlsim: the ON phase by the matrix exponential and a root of i1 = I, the segment as the linear
    network (v_C1, i_L2, v_C2) driven by the constant current I, exact flow; extrema by bounded minimisation.  Bounds:
    the entry time located to ~1e-15 s (slope 5e5 A/s), the flows exact: 1e-9 of the scale"""
    from scipy.linalg import expm
    from scipy.optimize import brentq, minimize_scalar
    L1_, C1_, L2_, C2_, T2, TE = 22e-6, 10e-6, 10e-6, 100e-6, 2e-3, 3.5e-5
    A_on = np.zeros((5, 5))
    A_on[0, 1], A_on[0, 4] = -1 / L1_, VIN / L1_
    A_on[1, 0], A_on[1, 2] = 1 / C1_, -1 / C1_
    A_on[2, 1], A_on[2, 3] = 1 / L2_, -1 / L2_
    A_on[3, 2], A_on[3, 3] = 1 / C2_, -1 / (R * C2_)
    z0 = np.array([0, 0, 0, 0, 1.0])
    t_in = brentq(lambda t: (expm(A_on * t) @ z0)[0] - I, 1e-7, 2e-5, xtol=1e-22, rtol=1e-15)
    z_in = expm(A_on * t_in) @ z0
    z_in[0] = I
    A_sl = A_on.copy()
    A_sl[0, :] = 0.0

    def ref(t):
        return expm(A_on * t) @ z0 if t <= t_in else expm(A_sl * (t - t_in)) @ z_in

    tt = np.concatenate([np.linspace(0.0, t_in, 200, endpoint=False), np.linspace(t_in, TE, 4001)])
    Zr = np.array([ref(t) for t in tt])
    seg = Zr[tt >= t_in]
    assert 0.0 < seg[:, 1].min() and seg[:, 1].max() < VIN     # the reference stays in the segment (0 < lam < 1)

    def ref_ext(col, sign):
        k = int(np.argmax(sign * Zr[:, col]))
        lo, hi = tt[max(k - 1, 0)], tt[min(k + 1, len(tt) - 1)]
        rm = minimize_scalar(lambda t: -sign * ref(t)[col], bounds=(lo, hi), method='bounded',
                             options=dict(xatol=1e-15))
        return sign * max(-rm.fun, sign * Zr[k, col])

    worst = 0.0
    for be in ('python', 'cpp'):
        c = P.Circuit()
        c.V('Vin', 'in', '0', VIN)
        c.SW('S1', 'in', 'sw', 0.0, float('inf'), 'q')
        c.D('D1', '0', 'sw', 0.0, 0.0, float('inf'))
        c.L('L1', 'sw', 'a', L1_)
        c.C('C1', 'a', '0', C1_)
        c.L('L2', 'a', 'o', L2_)
        c.C('C2', 'o', '0', C2_)
        c.R('R1', 'o', '0', R)
        c.Clock('ck', T2, duty=0.5)
        c.Comparator('pk', 'L1.i', I)
        c.Latch('q', 'ck', 'pk', dominant='reset')
        sim = P.Simulator(c, T2, {}, backend=be)
        r = sim.transient(TE, nsamp=50)
        sn = list(sim.state_names)
        cols = [sn.index(n) for n in ('L1.i', 'C1.v', 'L2.i', 'C2.v')]
        sc = np.array([I, VIN, I, VIN])
        last = r.pieces[-1]
        assert getattr(last, 'sliding', False), (be, last)
        for frac in (0.1, 0.5, 0.9):
            tau = frac * (last.tb - last.ta)
            z = np.asarray(r.state_at(last, tau), float)
            dev = float(np.max(np.abs(z[cols] - ref(last.ta + tau)[:4]) / sc))
            assert dev <= 1e-9, (be, frac, dev)
            worst = finite_max(worst, dev)
        for expr, col, scl in (('v(o)', 3, VIN), ('L2.i', 2, I)):
            pk = r.peak(expr)
            for key, sign in (('max', 1.0), ('min', -1.0)):
                dev = abs(pk[key] - ref_ext(col, sign)) / scl
                assert dev <= 1e-9, (be, expr, key, pk, dev)
                worst = finite_max(worst, dev)
    print('[PASS] state_at and exact extrema inside a sliding segment equal the reference (%.1e of scale), both '
          'backends' % worst)


def test_copies():
    """a pickled and a deep-copied result with sliding segments, exact (buck) and numerically integrated (boost), answers like
    the original.  A copy of a Python result holds the same data: rounding (1e-12).  One of a C++ result integrates the
    motion of its segments again, with the other method: bars.TOOL_RESOLUTION"""
    for make, expr, be, bound in ((buck, 'v(o)', 'python', 1e-12), (boost, 'D1.i', 'python', 1e-12),
                                  (buck, 'v(o)', 'cpp', bars.TOOL_RESOLUTION), (boost, 'D1.i', 'cpp', bars.TOOL_RESOLUTION)):
        r = make(be).transient(5 * T, nsamp=50)
        index = [i for i, p in enumerate(r.pieces) if getattr(p, 'sliding', False)]
        assert index, make.__name__

        def answers(res):
            peak = res.peak(expr)
            inside = [res.state_at(res.pieces[i], x * (res.pieces[i].tb - res.pieces[i].ta))
                      for i in index for x in (0.0, 0.3, 1.0)]
            return [np.array([res.avg(expr), res.rms(expr)]), np.array([peak[k] for k in ('min', 'max')]),
                    np.array([peak[k] for k in ('t_min', 't_max')]), res.fourier(expr, 5), np.array(inside)]
        expected = answers(r)
        for how, twin in (('pickle', pickle.loads(pickle.dumps(r))), ('deepcopy', copy.deepcopy(r))):
            for a, b in zip(answers(twin), expected):
                assert np.max(np.abs(a - b)) <= bound * np.max(np.abs(b)), (make.__name__, be, how, a, b)
    print('[PASS] pickled and copied results with sliding segments answer like the original, both backends')


def test_singular_gain():
    from pwlsim.sliding import SlidingMode
    from pwlsim.errors import ChatteringError

    # Both switching directions vanish at y = 0 while x is away from the guard x = 0.
    a = np.array([[0., 1.], [1., 0.]])
    b = np.array([[0., -1.], [1., 0.]])
    mode = SlidingMode([a, b], [[1., 0.]], [0., 1.], [1., 1.])
    try:
        mode.lam(np.array([1., 0.]))
    except ChatteringError as exc:
        assert 'C D singular' in str(exc)
    else:
        raise AssertionError('no share is defined there')
    # the move onto the surface, the continued field and its derivative are finite there
    assert np.allclose(mode.project(np.array([1., 0.])), 0.0, rtol=0, atol=1e-15)
    f, J = mode.continued(np.array([1., 0.]), -2.0, True)
    assert np.all(np.isfinite(f)) and np.all(np.isfinite(J))
    print('[PASS] singular sliding gain')


def test_continued_field():
    """SlidingMode.continued: the sliding field while every share lies in [0, 1], its derivative (central differences)
    inside and past the exits, on one surface and on two with state-dependent switching differences"""
    from pwlsim.sliding import SlidingMode, SLIDING_SHARE_MARGIN
    rng = np.random.default_rng(5)
    checked = {'inside': 0, 'past': 0}
    for k in (1, 2):
        N = k + 3
        C = np.eye(k, N)
        M0 = 0.3 * rng.normal(size=(N, N))
        M0[:k, -1] = 1.0
        M0[-1] = 0.0
        D = []
        for i in range(k):
            d = np.zeros((N, N))
            d[i, k], d[i, -1], d[k + 1, k] = -1.0, -2.0, 0.4            # side B_i drives surface i down
            D.append(d)
        Ms = [M0 + sum(D[i] for i in range(k) if b >> i & 1) for b in range(1 << k)]
        z0 = np.concatenate([np.zeros(k), 0.1 * np.ones(2), [1.0]])
        mode = SlidingMode(Ms, C, z0, np.ones(N))
        assert not mode.affine and mode.attractive(z0), mode.lam(z0)
        d0 = mode._cramer(z0)[1]
        for _ in range(60):
            z = z0 + np.concatenate([rng.normal(size=N - 1), [0.0]]) * rng.choice([0.1, 1.0, 3.0])
            f, J = mode.continued(z, d0, True)
            lam = mode.lam(z)
            if np.any(np.abs(lam + SLIDING_SHARE_MARGIN) < 1e-3) or np.any(np.abs(lam - 1 - SLIDING_SHARE_MARGIN) < 1e-3):
                continue                                                    # a corner of the continuation
            inside = np.all(lam >= 0.0) and np.all(lam <= 1.0)
            if inside:
                assert np.allclose(f, mode.field(z), rtol=0, atol=1e-12)
            h = 1e-6
            fd = np.column_stack([(mode.continued(z + h * e, d0)[0] - mode.continued(z - h * e, d0)[0]) / (2 * h)
                                  for e in np.eye(N)])
            assert np.max(np.abs(fd - J)) <= 1e-6 * max(1.0, np.max(np.abs(J))), (k, z, lam)
            checked['inside' if inside else 'past'] += 1
    assert min(checked.values()) >= 10, checked
    print('[PASS] continued sliding field: %(inside)d states inside, %(past)d past an exit' % checked)


def clamp(be, vin, extra=None):
    """an RC node pulled down by a switch (10 ohm) whose comparator holds it on a falling and rising triangle"""
    c = P.Circuit()
    c.V('v', 'in', '0', vin)
    c.R('r', 'in', 'out', 1e3)
    c.R('load', 'out', '0', 1e3)
    c.C('c', 'out', '0', 1e-7)
    c.Carrier('car', P.Triangle(0.0, 1.0, 1e-3))
    c.Comparator('cmp', 'v(out) - car', 0.0)
    c.SW('s', 'out', '0', 10.0, 1e6, 'cmp')
    if extra is not None:
        extra(c)
    return P.Simulator(c, 1e-3, {}, backend=be)


def test_exit_before_pole():
    """a segment whose share leaves [0, 1] shortly before the voltage across the chattering switch vanishes (the pole
    of the share): the node follows the triangle down until the closed switch cannot pull it any faster, at
    v_x = (Vin / r + C s) / g with s = 2 V/ms and g the conductance at the node, then relaxes to Vin / (r g), and
    after the next rising edge slides at the triangle's value again.  An output nothing reads (a limiter) and a source
    beside the loop change nothing"""
    r, C_, s, T_ = 1e3, 1e-7, 2e3, 1e-3
    g = 2 / r + 0.1                                     # r, load and the closed switch
    worst = 0.0
    beside = (None, lambda c: c.Limiter('lim', 'v(out)', 0, 1),
              lambda c: (c.V('v2', 'a', '0', P.Sine(1.0, 3.7e3)), c.R('r2', 'a', '0', 1.0)))
    for be in ('python', 'cpp'):
        for vin in (0.5, 1.0, 3.0, 5.0, 12.0, 40.0):
            for extra in beside:
                sim = clamp(be, vin, extra)
                vx, vend = (vin / r + C_ * s) / g, vin / (r * g)
                tx = T_ - vx / s
                end = sim.transient(T_, nsamp=4)
                ref = vend + (vx - vend) * np.exp(-(T_ - tx) * g / C_)
                left = [e['t_end'] for e in end.events if e['kind'] == 'sliding'][-1]
                later = sim.transient(1.4 * T_, nsamp=4)
                # half of Vin (the divider without the switch) above 1 V: the node reaches the triangle and stays on it
                follows = abs(later.value('v(out)', 'end') - 0.8) if vin >= 3.0 else 0.0
                worst = max(worst, abs(end.value('v(out)', 'end') - ref), abs(left - tx) * s, follows)
                sizes = (end.value('v(out)', 'end'), ref, left, tx, later.value('v(out)', 'end'))
                assert worst <= bars.TOOL_RESOLUTION, (be, vin, sizes)
    print('[PASS] exit shortly before the pole of the share: closed form %.1e V' % worst)


def test_guard_dips_inside_step():
    """an independent comparator whose input passes its threshold for 4.5 % of a sine period, five times during the
    segments: every crossing at its closed-form instant, and the node goes on sliding (the comparator that fires once
    beside the chattering one is no sliding surface)"""
    f, level = 5e3, 0.99
    half = np.arccos(level)
    want = np.array([(2 * np.pi * n + np.pi / 2 + side * half) / (2 * np.pi * f) for n in range(5) for side in (-1, 1)])
    worst = 0.0
    for be in ('python', 'cpp'):
        def extra(c):
            c.V('v2', 'a', '0', P.Sine(1.0, f))
            c.R('r2', 'a', '0', 1.0)
            c.Comparator('dip', 'v(a)', level)
        sim = clamp(be, 3.0, extra)
        events = sim.transient(1e-3, nsamp=4).events
        for t in (2e-4, 4.6e-4, 7e-4):
            follows = abs(sim.transient(t, nsamp=4).value('v(out)', 'end') - (2e3 * t if t < 5e-4 else 2.0 - 2e3 * t))
            assert follows <= bars.TOOL_RESOLUTION, (be, t, follows)
        got = [e['t'] for e in events if any(ch[0] == 'gate:dip' for ch in e['changes'])]
        assert len(got) == len(want), (be, got)
        worst = max(worst, float(np.max(np.abs(np.array(got) - want))) * f)
    assert worst <= bars.TOOL_RESOLUTION, worst
    print('[PASS] guard dips inside the segments found at their instants (%.1e of the period)' % worst)


def test_exit_where_the_grip_ends():
    """a current-controlled full bridge fed from a capacitor that a load current J discharges: the inductor current
    slides at I with equal shares, the capacitor voltage falls by J / C, and at v = 0 neither side moves the current any
    more (numerator and denominator of the share vanish together).  From there the run stays on one of the two sides
    (both are solutions): v = -/+ (I +/- J) Z sin(w t).  The state is continuous at the exit: one inductor, and two in
    parallel whose split a wrong move onto the surface would change"""
    V0, C_, L_ = 1.0, 1e-4, 1e-3
    worst = 0.0
    for be in ('python', 'cpp'):
        for parallel in (False, True):
            for I, J in ((0.2, 1.0), (0.7, 0.3), (0.53, 0.56)):
                c = P.Circuit()
                c.C('C1', 'p', '0', C_, v0=V0)
                c.I('J', 'p', '0', J)
                for name, a, b, bit in (('S1', 'p', 'a', 'n'), ('S2', 'a', '0', 'cmp'), ('S3', 'p', 'b', 'cmp'),
                                        ('S4', 'b', '0', 'n')):
                    c.SW(name, a, b, 0.0, float('inf'), bit)
                Le = L_ * (0.37 / 1.37 if parallel else 1.0)
                c.L('L1', 'a', 'b', L_, i0=0.95 * I * (0.27 if parallel else 1.0))
                if parallel:
                    c.L('L2', 'a', 'b', 0.37 * L_, i0=0.95 * I * 0.73)
                c.Comparator('cmp', {'L1.i': 1.0, 'L2.i': 1.0} if parallel else 'L1.i', I)
                c.Logic('n', 'not', ['cmp'])
                w, Z = 1.0 / np.sqrt(Le * C_), np.sqrt(Le / C_)
                cosine, sine = 0.95 * I + J, V0 / Z
                size, lead = np.hypot(cosine, sine), np.arctan2(sine, cosine)
                t_in = (lead - np.arccos((I + J) / size)) / w           # the current reaches I
                v_in = V0 * np.cos(w * t_in) - cosine * Z * np.sin(w * t_in)
                t_out = t_in + v_in * C_ / J
                t_end = 1.4 * t_out
                r = P.Simulator(c, 1e-3, {}, backend=be).transient(t_end, nsamp=3)
                left = [e['t_end'] for e in r.events if e['kind'] == 'sliding'][-1]
                v = r.value('C1.v', 'end')
                turn = np.sin(w * (t_end - t_out))
                error = min(abs(v + (I + J) * Z * turn), abs(v - (I - J) * Z * turn))
                worst = max(worst, error, abs(left - t_out) * J / C_, r.balance()['rel'])
                assert worst <= bars.TOOL_RESOLUTION, (be, parallel, I, J, v, error, left, t_out, r.balance()['rel'])
    print('[PASS] exit where neither side moves the surface: closed form and energy balance %.1e' % worst)


def test_surfaces_of_different_speed():
    """two clamps without a common element, one 1e14 times slower than the other: the ratio of their speeds is no
    coupling, both slide in one segment"""
    for be in ('python', 'cpp'):
        c = P.Circuit()
        c.V('v', 'in', '0', 3.0)
        for i, C_, v0 in ((1, 1e-12, 0.45), (2, 100.0, 0.5 * (1 - 1e-5))):
            c.R('r%d' % i, 'in', 'o%d' % i, 1e3)
            c.R('l%d' % i, 'o%d' % i, '0', 1e3)
            c.C('c%d' % i, 'o%d' % i, '0', C_, v0=v0)
            c.Comparator('q%d' % i, 'v(o%d)' % i, 0.5)
            c.SW('s%d' % i, 'o%d' % i, '0', 10.0, 1e6, 'q%d' % i)
        r = P.Simulator(c, 0.5, {}, backend=be).transient(0.5, nsamp=3)
        v = [r.value('v(o%d)' % i, 'end') for i in (1, 2)]
        assert max(abs(x - 0.5) for x in v) <= bars.TOOL_RESOLUTION and len(r.events) < 50, (be, v, len(r.events))
        assert any(len(e['lam_min']) == 2 for e in r.events if e['kind'] == 'sliding'), be
    print('[PASS] two surfaces of different speed slide together')


def test_threshold_touched_from_above():
    """the node leaves the threshold for a short dip of its supply and comes back: the trigger that fired on the way
    down fires again on the next one, although its function came back to zero without passing below it.  The run ends
    a sixth of a period after the last dip, long enough for the node to be back at the threshold"""
    f, count = 5e3, 0
    for be in ('python', 'cpp'):
        for eps in np.geomspace(1e-6, 3e-2, 60 if be == 'cpp' else 8):
            c = P.Circuit()
            c.V('v', 'in', '0', P.Sine(1.0 + eps, f, offset=2.0))
            c.R('r', 'in', 'out', 1e3)
            c.R('load', 'out', '0', 1e3)
            c.C('c', 'out', '0', 1e-7, v0=0.45)
            c.Comparator('cmp', 'v(out)', 0.5)
            c.SW('s', 'out', '0', 10.0, 1e6, 'cmp')
            v = P.Simulator(c, 1e-3, {}, backend=be).transient(9.9e-4, nsamp=2).value('v(out)', 'end')
            assert abs(v - 0.5) <= bars.TOOL_RESOLUTION, (be, eps, v)
            count += 1
    print('[PASS] threshold touched from above: the node held in %d runs' % count)


def test_segment_over_a_source_corner():
    """a segment that ends at the corner of the triangle it follows goes on with the slope after the corner: the node is
    on the triangle 0.1 ms after its tops at 0.5 and 1.5 ms"""
    count = 0
    for be in ('python', 'cpp'):
        for va, vb, vbs, fb, C1, C2, rc in ((2.1627, 3.8267, 0.8394, 3701.7, 1.1019e-07, 7.0299e-08, 334.38),
                                            (4.4866, -0.2671, 0.9031, 2620.0, 1.0584e-07, 6.764e-08, 201.91),
                                            (4.0441, 1.5195, 2.788, 2144.1, 2.7298e-07, 8.4722e-08, 374.57),
                                            (6.7127, 3.0211, 0.882, 3823.0, 2.5241e-07, 3.2306e-08, 132.28),
                                            (4.0733, -0.1532, 3.5027, 2062.8, 1.9338e-07, 9.1537e-08, 253.9)):
            c = P.Circuit()
            c.V('va', 'ia', '0', va)
            c.V('vb', 'ib', '0', P.Sine(vbs, fb, offset=vb))
            for i, C_, source in ((1, C1, 'ia'), (2, C2, 'ib')):
                c.R('r%d' % i, source, 'o%d' % i, 1e3)
                c.R('l%d' % i, 'o%d' % i, '0', 1e3)
                c.C('c%d' % i, 'o%d' % i, '0', C_, v0=-0.2)
            c.R('rc', 'o1', 'o2', rc)
            c.Carrier('car', P.Triangle(0.0, 1.0, 1e-3))
            c.Comparator('q', 'v(o1) - car', 0.0)
            c.SW('s', 'o1', '0', 10.0, 1e6, 'q')
            sim = P.Simulator(c, 1e-3, {}, backend=be)
            for t in (6e-4, 1.6e-3):
                v = sim.transient(t, nsamp=2).value('v(o1)', 'end')
                assert abs(v - 0.8) <= bars.TOOL_RESOLUTION, (be, va, t, v)
                count += 1
    print('[PASS] segments over a source corner follow the new slope in %d runs' % count)


def two_clamps(be, seed, event):
    """two independent clamps held on their thresholds and an event at t1 = 0.35 ms: 'up' / 'down' step the reference of
    clamp 1, 'source' and 'clock' touch neither.  Returns the errors of both nodes at the end of the run (closed form:
    clamp 2 follows its sine, node 1 the exponential to its new reference)"""
    rng = np.random.default_rng(seed)
    r1, r2, dr, t1, R1 = rng.uniform(.35, .55), rng.uniform(.35, .55), rng.uniform(.05, .25), 3.5e-4, 1e3
    C1, C2 = 10 ** rng.uniform(-8, -7, 2)
    after = r1 + {'up': dr, 'down': -dr}.get(event, 0.0)
    d, f = .3 * R1 * C1, rng.uniform(5e2, 1.5e3)
    c = P.Circuit()
    c.V('v', 'in', '0', 3.0)
    c.V('ref', 'rf', '0', P.Steps([t1], [after], initial=r1))
    c.V('sine', 'rs', '0', P.Sine(0.05, f, offset=r2))
    c.V('x', 'xx', '0', P.Steps([t1], [1.0], initial=0.0) if event == 'source' else 1.0)
    for name, node in (('ra', 'rf'), ('rb', 'rs'), ('rx', 'xx')):
        c.R(name, node, '0', 1e3)
    if event == 'clock':
        c.Clock('ck', 1e-2, offset=t1)
        c.SW('sx', 'xx', '0', 1.0, 1e6, 'ck')
    for i, C_ in ((1, C1), (2, C2)):
        c.R('r%d' % i, 'in', 'o%d' % i, R1)
        c.R('l%d' % i, 'o%d' % i, '0', R1)
        c.C('c%d' % i, 'o%d' % i, '0', C_, v0=0.0)
        c.SW('s%d' % i, 'o%d' % i, '0', 10.0, float('inf'), 'q%d' % i)
    c.Comparator('q1', {'c1.v': 1.0, 'ref.v': -1.0}, 0.0)
    c.Comparator('q2', {'c2.v': 1.0, 'sine.v': -1.0}, 0.0)
    r = P.Simulator(c, 1e-2, {}, backend=be).transient(t1 + d, nsamp=2)
    v1 = after
    if event == 'up':
        v1 = min(after, 1.5 - (1.5 - r1) * np.exp(-2 * d / (R1 * C1)))
    elif event == 'down':
        v1 = max(after, 3 / 102 + (r1 - 3 / 102) * np.exp(-102 * d / (R1 * C1)))
    v2 = r2 + 0.05 * np.sin(2 * np.pi * f * (t1 + d))
    return abs(r.value('c1.v', 'end') - v1), abs(r.value('c2.v', 'end') - v2)


def test_held_over_an_instant():
    """clamps held on their thresholds over a scheduled instant: each goes on as it would alone, whatever the instant
    changes and whatever the other one does there; also in a run continued at a register write"""
    count = 0
    for be in ('python', 'cpp'):
        for event in ('up', 'down', 'source', 'clock'):
            for seed in range(12 if be == 'cpp' else 3):
                e = two_clamps(be, seed, event)
                assert max(e) <= bars.TOOL_RESOLUTION, (be, event, seed, e)
                count += 1
        for seed in range(6 if be == 'cpp' else 2):
            rng = np.random.default_rng(seed)
            ref, t1 = rng.uniform(.35, .6), rng.uniform(1e-4, 4e-4)
            c = P.Circuit()
            c.V('v', 'in', '0', 3.0)
            c.R('r', 'in', 'o', 1e3)
            c.R('l', 'o', '0', 1e3)
            c.C('c', 'o', '0', 10 ** rng.uniform(-8, -7), v0=0.0)
            c.SW('s', 'o', '0', 10.0, float('inf'), 'q')
            c.Comparator('q', 'v(o)', ref)
            c.Clock('ck', 2 * t1, offset=t1)
            c.ZOH('z', 'v(o)', 'ck')
            sim = P.Simulator(c, 2 * t1, {}, backend=be)
            a = sim.transient(t1, nsamp=2)
            b = sim.transient(1.6 * t1, t0=t1, x0=a.x1, key0=a.final_key, gv0=a.final_gv, pending0=a.final_pending,
                              suppress0=a.final_suppress, nsamp=2)
            assert abs(b.value('v(o)', 'end') - ref) <= bars.TOOL_RESOLUTION, (be, seed)
            count += 1
    print('[PASS] clamps held over scheduled instants and over a cut at a register write: %d runs' % count)


def test_orbit_held_at_its_boundary():
    """a clamp held on its threshold at the period boundary, where its drive steps: the orbit is the threshold itself"""
    for be in ('python', 'cpp'):
        for delay in (0.0, 1e-4):
            c = P.Circuit()
            c.V('v', 'in', '0', P.Square(2.5, 3.5, 1e-3, delay=delay))
            c.R('r', 'in', 'o', 1e3)
            c.R('l', 'o', '0', 1e3)
            c.C('c', 'o', '0', 3e-8, v0=0.0)
            c.SW('s', 'o', '0', 10.0, float('inf'), 'q')
            c.Comparator('q', 'v(o)', 0.45)
            v = P.Simulator(c, 1e-3, {}, backend=be).steady_state(nsamp=2).value('v(o)', 'start')
            assert abs(v - 0.45) <= bars.TOOL_RESOLUTION, (be, delay, v)
    print('[PASS] orbit held on a threshold at the period boundary, both backends')


def test_branch_idle_in_part_of_the_switching():
    """a diode and a second inductor from the switched node of a held buck (mean of the node 1 V) to a source e2.  e2 =
    0.5 V: the diode conducts and the current grows with the mean voltage.  e2 = 1.5 V: it conducts in part of every
    switching only, no mean of the two configurations is the motion: refused, with the reason"""
    for be in ('python', 'cpp'):
        for e2 in (0.5, 1.5):
            c = P.Circuit()
            c.V('v', 'in', '0', 3.0)
            c.SW('hi', 'in', 'x', 0.0, float('inf'), 'on')
            c.SW('lo', 'x', '0', 0.0, float('inf'), 'q')
            c.L('L1', 'x', 'y1', 1e-3, i0=1.0)
            c.V('e1', 'y1', '0', 1.0)
            c.D('D2', 'x', 'd', 0.0, 0.0, float('inf'))
            c.L('L2', 'd', 'y2', 1e-3)
            c.V('e2', 'y2', '0', e2)
            c.Comparator('q', 'L1.i', 1.0)
            c.Logic('on', 'not', ['q'])
            sim = P.Simulator(c, 1e-3, {}, backend=be)
            sim.max_events_period = 500
            try:
                r = sim.transient(1e-3, nsamp=2)
            except P.ChatteringError as e:
                assert e2 == 1.5 and 'L2.i' in str(e) and 'conducts in part of every switching' in str(e), (be, e2, e)
                continue
            assert e2 == 0.5, (be, e2, r.value('L2.i', 'end'))
            assert abs(r.value('L2.i', 'end') - 0.5) <= bars.TOOL_RESOLUTION, (be, r.value('L2.i', 'end'))
    print('[PASS] a diode beside a held buck: conducting throughout, or refused by name')


def test_sensitivity_where_the_field_jumps():
    """the end of a segment at another comparator's threshold, the comparator with and without a delay: the sensitivity of
    the period map and its differences are the closed form"""
    for be in ('python', 'cpp'):
        for C2, G, Tp, delay in ((2e-6, 1.5e-3, 4e-4, 0.0), (4e-6, 1.2e-3, 9e-4, 0.0), (2e-6, 1.5e-3, 4e-4, 2e-5)):
            c = P.Circuit()
            c.V('v', 'in', '0', 3.0)
            c.R('r', 'in', 'a', 1e3)
            c.R('l', 'a', '0', 1e3)
            c.C('c1', 'a', '0', 1e-7, v0=0.4)
            c.C('c2', 'b', '0', C2, v0=0.1)
            c.R('l2', 'b', '0', 1e3)
            c.SW('s', 'a', 'b', 10.0, float('inf'), 'q')
            c.R('l3', 'a', 'd', 1 / G)
            c.SW('s3', 'd', '0', 0.0, float('inf'), 'w')
            c.Comparator('q', 'v(a)', 0.5)
            c.Comparator('w', 'v(b)', 0.25, delay=delay)
            sim = P.Simulator(c, Tp, {}, backend=be)
            ia, ib = [list(sim.state_names).index(k) for k in ('c1.v', 'c2.v')]
            x = np.zeros(2)
            x[ia], x[ib] = 0.4, 0.1
            tau, ti, to, tb = 1e3 * C2, 5e-5 * np.log(1.1), 2.0, 2.0 - 500 * G

            def exact(v):
                vi = v * np.exp(-ti / tau)
                ts = tau * np.log((vi - to) / (0.25 - to))
                vd = to + (0.25 - to) * np.exp(-delay / tau)
                return tb + (vd - tb) * np.exp(-(Tp - ti - ts - delay) / tau)
            y, J, run = sim.period_map(x)
            h = 1e-4
            e = np.eye(2)[ib] * h
            slope = (exact(0.1 + h) - exact(0.1 - h)) / (2 * h)
            step = (sim.period_map(x + e, jac=False)[0][ib] - sim.period_map(x - e, jac=False)[0][ib]) / (2 * h)
            assert abs(y[ib] - exact(0.1)) <= bars.TOOL_RESOLUTION, (be, C2, y[ib], exact(0.1))
            assert not run['jac_bad'] and abs(J[ib, ib] - slope) <= bars.TOOL_RESOLUTION, (be, C2, J[ib, ib], slope)
            assert abs(step - slope) <= bars.TOOL_RESOLUTION, (be, C2, step, slope)
    print('[PASS] sensitivity over the end of a segment at another threshold: the closed form, as are its differences')


def share_end(be, bridge, falling, inductances=(1e-3,)):
    """a triangle that one side of the switching soon cannot follow, up or down: a node with a second capacitor behind a
    resistor (state-dependent switching), or bridge legs whose inductors feed one capacitor (source terms only)"""
    c = P.Circuit()
    c.Carrier('car', P.Triangle(0.0, 1.0, 1e-3))
    error, level = ('%s + car', 1.0) if falling else ('%s - car', 0.0)
    if bridge:
        x0 = {'C.v': 3.5 if falling else 5.7 - 0.5 * len(inductances)}
        c.V('v', 'in', '0', 8.0)
        c.C('C', 'o', '0', 1e-4)
        c.I('J', 'o', '0', 1.5 * len(inductances) if falling else 0.0)
        for i, Lk in enumerate(inductances):
            s = str(i + 1)
            c.Comparator('q' + s, error % ('L%s.i' % s), level)
            c.Logic('n' + s, 'not', ['q' + s])
            c.SW('S' + s, 'in', 'sw' + s, 0.0, float('inf'), 'n' + s)
            c.SW('D' + s, 'sw' + s, '0', 0.0, float('inf'), 'q' + s)
            c.L('L' + s, 'sw' + s, 'o', Lk)
            x0['L%s.i' % s] = 0.9 if falling else 0.05
    else:
        x0 = {'c.v': 1.05 if falling else 0.3, 'c2.v': 1.0}
        c.V('v', 'in', '0', 1.0)
        c.R('r', 'in', 'out', 1e3)
        c.C('c', 'out', '0', 1e-6 if falling else 5e-7)
        c.R('r2', 'out', 'b', 1e3)
        c.C('c2', 'b', '0', 1e-6)
        c.SW('s', 'out', '0', 100.0, 1e6, 'cmp')
        c.Comparator('cmp', error % 'v(out)', level)
    return P.Simulator(c, 4.5e-4 if falling and not bridge else 3.5e-4, {}, backend=be), x0


def test_sensitivity_where_a_share_ends():
    """the end of a segment where a share reaches 0 or 1, on one surface and on two of which one goes on: the mean field
    M_0 z + sum lam_j D_j z is there the field of the side the run goes on with, the other shares solve the same
    equations with lam_i = 0 or 1, so the time of the end has no part in the sensitivity: it equals central differences"""
    worst = 0.0
    for be in ('python', 'cpp'):
        for bridge, inductances in ((False, (1e-3,)), (True, (1e-3,)), (True, (1e-3, 1.5e-3))):
            for falling in (False, True):
                sim, x0 = share_end(be, bridge, falling, inductances)
                names = list(sim.state_names)
                ids = [names.index(name) for name in x0]
                x = np.zeros(len(names))
                x[ids] = list(x0.values())
                segments = [e for e in sim.transient(sim.T, x0=x).events if e['kind'] == 'sliding']
                ends = [min(min(e['lam_min']), 1.0 - max(e['lam_max'])) for e in segments]
                where = (be, bridge, len(inductances), falling)
                assert sum(end <= 1e-6 for end in ends) == len(inductances) and segments[-1]['t_end'] < 0.95 * sim.T, (
                    where, [(e['t'], e['t_end'], e['lam_min'], e['lam_max']) for e in segments])
                J, run = sim.period_map(x)[1:]
                h = 1e-4
                fd = np.column_stack([(np.asarray(sim.period_map(x + d, jac=False)[0])
                                       - np.asarray(sim.period_map(x - d, jac=False)[0]))[ids] / (2 * h)
                                      for d in h * np.eye(len(x))[ids]])
                error = float(np.max(np.abs(np.asarray(J)[np.ix_(ids, ids)] - fd)))
                assert not run['jac_bad'] and error <= 1e-5, (where, error, np.asarray(J)[np.ix_(ids, ids)], fd)
                worst = max(worst, error)
    print('[PASS] sensitivity over the end of a share at 0 and 1 equals central differences: %.1e' % worst)

def test_sensitivity_of_clamps_with_a_second_comparator():
    """clamps whose load is switched by a second comparator with hysteresis, delay or a clocked flip-flop, over 1.6 ms:
    the sensitivity of the end state equals central differences wherever these agree for two step sizes"""
    T, count = 1e-3, 0
    for be in ('python', 'cpp'):
        rng = np.random.default_rng(3)
        for k in range(12 if be == 'python' else 120):
            c = P.Circuit()
            low, delay, r1 = rng.uniform(-1, 1.5), float(rng.choice([0, .1, .35])) * T, rng.uniform(.35, .8)
            c.V('v', 'in', '0', P.Square(low, 3.0, T, delay=delay) if k % 3 else 3.0)
            c.R('r', 'in', 'a', 1e3)
            c.R('l', 'a', '0', 1e3)
            c.C('c1', 'a', '0', 10 ** rng.uniform(-8, -7), v0=0.0)
            c.C('c2', 'b', '0', 10 ** rng.uniform(-6.7, -5.5))
            c.R('l2', 'b', '0', rng.uniform(300, 2000))
            c.SW('s', 'a', 'b', 10.0, float('inf'), 'q')
            c.Comparator('q', 'v(a)', r1)
            c.R('l3', 'a', 'd', rng.uniform(300, 1500))
            level = r1 * rng.uniform(.15, .6)
            if k % 2:
                c.Clock('ck', T / 4)
                c.FlipFlop('f', 'd', 'ck', d='w')
                c.Comparator('w', 'v(b)', level)
            else:
                c.Comparator('w', 'v(b)', level, hysteresis=10 ** rng.uniform(-2.5, -1.3),
                             delay=float(rng.choice([0, 2e-5, 3e-4])))
            c.SW('s3', 'd', '0', 0.0, float('inf'), 'f' if k % 2 else 'w')
            sim = P.Simulator(c, 1.6 * T, {}, backend=be)
            ids = [list(sim.state_names).index(name) for name in ('c1.v', 'c2.v')]
            x = np.zeros(len(sim.state_names))                 # the source's own states follow the time
            x[ids] = rng.uniform(0, .5, 2)
            J, run = sim.period_map(x)[1:]

            def differences(h):
                return np.column_stack([(np.asarray(sim.period_map(x + d, jac=False)[0])[ids]
                                         - np.asarray(sim.period_map(x - d, jac=False)[0])[ids]) / (2 * h)
                                        for d in h * np.eye(len(x))[ids]])
            near, far = differences(1e-6), differences(1e-5)
            if np.max(np.abs(near - far)) > 1e-4:           # an event order changes within the step
                continue
            exact = np.asarray(J)[np.ix_(ids, ids)]
            assert not run['jac_bad'] and np.max(np.abs(exact - near)) <= 1e-3, (be, k, exact, near)
            count += 1
    assert count > 100, count
    print('[PASS] sensitivity of clamps with a second comparator equals central differences: %d circuits' % count)


def test_register_write_beside_a_held_current():
    """a boost whose current a comparator holds at 1 A; a second comparator clocks a hold of the output, which loads the
    output: the write, whose own settlement moves the held comparator, leaves the current held"""
    T = 1e-4
    for be, seeds in (('python', range(4)), ('cpp', range(40))):
        for seed in seeds:
            rng = np.random.default_rng(seed)
            level, load = rng.uniform(32, 38), 10 ** rng.uniform(2.3, 3.6)
            c = P.Circuit()
            c.V('v', 'in', '0', 30.0)
            c.V('ir', 'r', '0', P.Sine(.15, 1 / T, offset=1.0, phase=40.0) if seed % 2 else 1.0)
            c.R('rr', 'r', '0', 1e3)
            c.L('L1', 'in', 'x', 5e-4, i0=.8)
            c.SW('lo', 'x', '0', .1, float('inf'), 'on')
            c.D('dh', 'x', 'y', 0.0, .1, float('inf'))
            c.C('C1', 'y', '0', 1e-6, v0=34.0)
            c.R('ry', 'y', '0', 100.0)
            c.Comparator('q', {'L1.i': 1.0, 'v(r)': -1.0}, 0.0)
            c.Logic('on', 'not', ['q'])
            c.L('L2', 'y', 'z', 1e-4)
            c.C('C2', 'z', '0', 5e-7, v0=31.0)
            c.R('rz', 'z', '0', 300.0)
            c.Comparator('w', 'v(z)', level, hysteresis=.05 * level)
            c.ZOH('hold', 'v(y)', 'w')
            c.E('e', 'zo', '0', 'hold.y0')
            c.R('rl', 'zo', 'y', load)
            r = P.Simulator(c, T, {}, backend=be).transient(T, nsamp=2)
            held = 1.0 + (.15 * np.sin(np.radians(40.0)) if seed % 2 else 0.0)
            assert abs(r.value('L1.i', 'end') - held) <= bars.TOOL_RESOLUTION, (be, seed, r.value('L1.i', 'end'), held)
    print('[PASS] a register write clocked beside a held current leaves it held: 44 circuits')


def bit_monitor(c):
    """a switch on the bit m"""
    c.V('vm', 'm1', '0', 1.0)
    c.SW('sm', 'm1', 'm2', 1e3, 1e9, 'm')
    c.R('rm', 'm2', '0', 1e3)


def test_ringing_beside_a_held_current():
    """an LC tank (Q = 2000, 3 to 300 kHz) rings beside a current held for 1 ms; the trigger on its voltage fires in the
    periods of the envelope above its threshold, and at the times it has without the held current"""
    def hits(be, f0, level, held):
        c = P.Circuit()
        if held:
            c.V('v', 'in', '0', 30.0)
            c.SW('hi', 'in', 'x', .05, float('inf'), 'on')
            c.SW('lo', 'x', '0', .05, float('inf'), 'q')
            c.L('L1', 'x', 'y', 1e-4, i0=1.0)
            c.R('ry', 'y', '0', 5.0)
            c.Comparator('q', 'L1.i', 1.0)
            c.Logic('on', 'not', ['q'])
        L, C = 1e-3, 1 / ((2 * np.pi * f0) ** 2 * 1e-3)
        c.L('Lr', 'a', 'b', L, i0=0.0)
        c.C('Cr', 'a', '0', C, v0=1.0)
        c.R('Rr', 'b', '0', np.sqrt(L / C) / 2000)
        bit_monitor(c)
        sim = P.Simulator(c, 1e-3, {'m': 0}, backend=be)
        sim.add_trigger('hit', 'Cr.v', 'm', 1, direction=1, const=-level)
        return [e['t'] for e in sim.transient(1e-3, nsamp=2).events for q in e['triggered'] if q[1] == 'hit']
    for be, frequencies in (('python', (3e3, 2e4)), ('cpp', (3e3, 1.2e4, 2e4, 1e5, 3.03e5))):
        for f0 in frequencies:
            for level in (.5, .95, .98):
                free, beside = (hits(be, f0, level, held) for held in (False, True))
                periods = np.arange(1, round(f0 * 1e-3) + 1)
                assert len(free) == np.sum(np.exp(-np.pi * periods / 2000) > level), (be, f0, level, len(free))
                assert len(beside) == len(free), (be, f0, level, len(free), len(beside))
                assert np.max(np.abs(np.subtract(free, beside))) <= bars.TOOL_RESOLUTION * 1e-3, (be, f0, level)
    print('[PASS] every crossing of a ringing guard beside a held current is found')


def test_surface_left_once_per_period():
    """a current of 1 A from 12 V into a node that rings between 7.9 V and 12.1 V: it cannot be held while the node is
    above 11.95 V, once per period; the mean current against a Runge-Kutta integration of the three equations"""
    for be in ('python', 'cpp'):
        for f0, mean in ((1e4, -9.244625e-05), (3.7e4, -1.578933e-05)):
            c = P.Circuit()
            c.V('v', 'in', '0', 12.0)
            c.SW('hi', 'in', 'x', .05, float('inf'), 'on')
            c.SW('lo', 'x', '0', .05, float('inf'), 'q')
            c.L('L1', 'x', 'y', 1e-3, i0=1.0)
            c.C('Cr', 'y', '0', 1 / ((2 * np.pi * f0) ** 2 * 1e-4), v0=12.1)
            c.L('Lr', 'y', 'm', 1e-4, i0=1.0)
            c.V('vm', 'm', '0', 10.0)
            c.Comparator('q', 'L1.i', 1.0)
            c.Logic('on', 'not', ['q'])
            r = P.Simulator(c, 1e-3, {}, backend=be).transient(1e-3, nsamp=2)
            segments = sum(e['kind'] == 'sliding' for e in r.events)
            assert segments == round(f0 * 1e-3), (be, f0, segments)
            assert abs(r.avg('L1.i') - 1.0 - mean) <= 1e-9, (be, f0, r.avg('L1.i') - 1.0, mean)
    print('[PASS] a held current left once per period of a ringing output')


def test_section_in_a_segment():
    """a relaxation oscillator fed by a held current of 1 A, a second held current beside it or not: period and multiplier
    in closed form for sections inside the held motion, at its end and at the action of a delayed comparator"""
    def oscillator(be, delay, second):
        c = P.Circuit()
        c.V('v', 'in', '0', 30.0)
        c.SW('hi', 'in', 'x', .05, float('inf'), 'on')
        c.SW('lo', 'x', '0', .05, float('inf'), 'q')
        c.L('L1', 'x', 'y', 2e-4, i0=1.0)
        c.Comparator('q', 'L1.i', 1.0)
        c.Logic('on', 'not', ['q'])
        c.C('C1', 'y', '0', 1e-6, v0=6.0)
        c.R('ry', 'y', '0', 20.0)
        c.SW('s', 'y', '0', 5.0, float('inf'), 'w')
        c.Comparator('w', 'v(y)', 10.0, hysteresis=4.0, delay=delay)
        c.E('e', 'e0', '0', 'v(y)')
        c.R('r3', 'e0', 'f', 100.0)
        c.C('C3', 'f', '0', 2e-7, v0=8.0)
        if second:
            c.SW('h2', 'in', 'x2', .05, float('inf'), 'on2')
            c.SW('l2', 'x2', '0', .05, float('inf'), 'p')
            c.L('L3', 'x2', 'z', 3e-4, i0=.5)
            c.Comparator('p', 'L3.i', .5)
            c.Logic('on2', 'not', ['p'])
            c.R('rz', 'z', '0', 10.0)
        bit_monitor(c)
        sim = P.Simulator(c, 1e-4, {'m': 0}, backend=be)
        sim.add_trigger('up', 'v(y)', 'm', 1, direction=1, const=-9.0)
        sim.add_trigger('down', 'v(y)', 'm', 0, direction=-1, const=-9.0)
        return sim
    for be in ('python', 'cpp'):
        for second in (False, True):
            for delay in (0.0, 1e-6):
                rise, fall = 2e-5, 4e-6
                high, low = 20 - 8 * np.exp(-delay / rise), 4 + 4 * np.exp(-delay / fall)
                period = rise * np.log((low - 20) / (high - 20)) + fall * np.log((high - 4) / (low - 4))
                for section in ('up', 'down', 'w.on', 'w.off'):
                    if be == 'python' and section in ('down', 'w.off'):
                        continue
                    r = oscillator(be, delay, second).steady_state_autonomous(section, nsamp=2, t_max=1e-3)
                    what = be, second, delay, section
                    assert abs(r.info['period'] / period - 1) <= bars.TOOL_RESOLUTION, (what, r.info['period'], period)
                    assert abs(r.info['floquet']['mu_max'] - np.exp(-period / 2e-5)) <= bars.TOOL_RESOLUTION, what
    print('[PASS] sections inside, at the end of and after a held motion: period and multiplier in closed form')


def test_diode_that_ends_a_held_motion():
    """one or two held currents into C || R, a diode between the node and a sine source: the diode turns on and off while
    the currents are held.  End value, average and mean square of the node are those of the same node fed by a current
    source"""
    def node(be, seed, held):
        rng = np.random.default_rng(seed)
        total, volts, C_ = rng.uniform(.5, 2), rng.uniform(4, 9), 10 ** rng.uniform(-7, -5.4)
        c = P.Circuit()
        if held:
            c.V('v', 'in', '0', 40.0)
            c.V('n', 'low', '0', -20.0)
        for i in range(held):
            c.SW('hi%d' % i, 'in', 'x%d' % i, .05, float('inf'), 'on%d' % i)
            c.SW('lo%d' % i, 'x%d' % i, 'low', .05, float('inf'), 'q%d' % i)
            c.L('L%d' % i, 'x%d' % i, 'y', (8e-4, 5.6e-4)[i], i0=total / held * (1 - 1e-3 * i))
            c.Comparator('q%d' % i, 'L%d.i' % i, total / held)
            c.Logic('on%d' % i, 'not', ['q%d' % i])
        if not held:
            c.I('i', '0', 'y', total)
        c.C('C', 'y', '0', C_, v0=volts * rng.uniform(.3, 1))
        c.R('R', 'y', '0', volts / total)
        c.V('vk', 'k', '0', P.Sine(volts * rng.uniform(.05, .3), rng.choice([5e3, 1e4, 3e4]),
                                   offset=volts * rng.uniform(.7, 1)))
        c.D('d', *(('y', 'k') if seed % 2 else ('k', 'y')), 0.0, volts / total * rng.uniform(.01, .3), float('inf'))
        sim = P.Simulator(c, 1e-4, {}, backend=be)
        sim.max_events_period = 800
        r = sim.transient(2e-4, nsamp=2)
        return np.array([r.value('C.v', 'end'), r.avg('C.v'), r.rms('C.v')])
    for be, seeds in (('python', range(6)), ('cpp', range(120))):
        for seed in seeds:
            for held in (1, 2):
                # two currents that are not reached at the same time: the second is 1e-3 low for about 1e-8 s
                bar = bars.TOOL_RESOLUTION * (10 if held == 1 else 1000)
                assert np.max(np.abs(node(be, seed, held) - node(be, seed, 0))) <= bar, (be, seed, held)
    print('[PASS] a diode that ends the held motion: 252 circuits as with a current source')


def test_start_beside_the_threshold():
    """a held current that starts 1e-12 to 1e-4 A above or below its reference is held"""
    count = 0
    for be in ('python', 'cpp'):
        rng = np.random.default_rng(1)
        c = P.Circuit()
        c.V('v', 'in', '0', 40.0)
        c.V('ref', 'r', '0', P.Sine(.2, 1e4, offset=1.3, phase=25.0))
        c.R('rr', 'r', '0', 1e3)
        c.SW('hi', 'in', 'x', .05, float('inf'), 'on')
        c.SW('lo', 'x', '0', .05, float('inf'), 'q')
        c.L('L', 'x', 'y', 5e-4)
        c.C('C', 'y', '0', 1e-6, v0=6.0)
        c.R('R', 'y', '0', 8.0)
        c.Comparator('q', {'L.i': 1.0, 'v(r)': -1.0}, 0.0)
        c.Logic('on', 'not', ['q'])
        sim = P.Simulator(c, 1e-4, {}, backend=be)
        start = np.array(sim.transient(1e-20, nsamp=2).x1)
        i = list(sim.state_names).index('L.i')
        for exponent in np.linspace(-12, -4, 9):
            for _ in range(4 if be == 'python' else 120):
                x = start.copy()
                x[i] = 1.3 + .2 * np.sin(np.radians(25.0)) + rng.choice([-1, 1]) * 10 ** (exponent + rng.uniform(-.5, .5))
                r = sim.transient(3e-7 if exponent < -5 else 3e-5, x0=x, nsamp=2)
                off = r.value('L.i', 'end') - r.value('v(r)', 'end')
                assert abs(off) <= bars.TOOL_RESOLUTION, (be, exponent, repr(x[i]), off)
                count += 1
    print('[PASS] a current that starts beside its reference is held: %d starts' % count)


def test_two_converters_beside_a_strapped_state():
    """two held inductor currents without a common element slide together also where a capacitor lies across the common
    source, or an inductor in series with a blocking ideal diode stands beside them (states whose rows are rounding)"""
    for be in ('python', 'cpp'):
        for beside in ('nothing', 'capacitor', 'inductor'):
            c = P.Circuit()
            c.V('v', 'in', '0', 40.0)
            for k, level, L_, R_, C_ in (('0', 1.0, 3e-4, 8.0, 1e-6), ('1', .7, 4e-4, 10.0, 2e-6)):
                c.SW('hi' + k, 'in', 'x' + k, .05, float('inf'), 'on' + k)
                c.SW('lo' + k, 'x' + k, '0', .05, float('inf'), 'q' + k)
                c.L('L' + k, 'x' + k, 'y' + k, L_, i0=0.0)
                c.C('C' + k, 'y' + k, '0', C_, v0=level * R_ / 2)
                c.R('R' + k, 'y' + k, '0', R_)
                c.Comparator('q' + k, 'L%s.i' % k, level)
                c.Logic('on' + k, 'not', ['q' + k])
            if beside == 'capacitor':
                c.C('Cin', 'in', '0', 1e-6, v0=40.0)
            if beside == 'inductor':
                c.V('vk', 'k', '0', 50.0)
                c.L('Lb', 'y0', 'b', 2e-5)
                c.D('db', 'b', 'k', 0.0, .1, float('inf'))
            sim = P.Simulator(c, 1e-4, {}, backend=be)
            sim.max_events_period = 100
            r = sim.transient(3e-4, nsamp=2)
            assert abs(r.value('L0.i', 'end') - 1.0) <= bars.TOOL_RESOLUTION, (be, beside)
            assert abs(r.value('L1.i', 'end') - .7) <= bars.TOOL_RESOLUTION, (be, beside)
            assert any(len(e['lam_min']) == 2 for e in r.events if e['kind'] == 'sliding'), (be, beside)
    print('[PASS] two converters slide together beside a state that a constraint holds')


def loop_load(seed):
    """a current of 1 A into a node with a delta of three capacitors and, behind it, a node joining three inductors: the
    element values, and the voltage of the node after 0.1 ms from the state equations"""
    from scipy.linalg import expm
    rng = np.random.default_rng(seed)
    v0 = rng.uniform(1, 3)
    C1, C2, C3 = 10 ** rng.uniform(-9, -5, 3)
    Ra, Rb = 10 ** rng.uniform(1, 5, 2)
    va, Lx, Ly, Lz, rz = v0 * C1 / (C1 + C2), 1e-3, 2e-3, 1e-3, 3.0
    A = np.zeros((5, 5))                                    # v(y), v(a), i(Lx), i(Lz), 1
    A[:2] = np.linalg.solve(np.array([[C3 + C1, -C1], [-C1, C2 + C1]]),
                            np.array([[-1 / v0 - 1 / Rb, 1 / Rb, -1, 0, 1], [1 / Rb, -1 / Rb - 1 / Ra, 0, 0, 0]]))
    s = 1 / Lx + 1 / Ly + 1 / Lz
    node = np.array([1 / Lx / s, 0, 0, rz / Lz / s, 0])
    A[2] = (np.array([1, 0, 0, 0, 0]) - node) / Lx
    A[3] = (node - np.array([0, 0, 0, rz, 0])) / Lz
    return dict(v0=v0, va=va, C1=C1, C2=C2, C3=C3, Ra=Ra, Rb=Rb, Lx=Lx, Ly=Ly, Lz=Lz, rz=rz), (
        expm(A * 1e-4) @ np.array([v0, va, 0, 0, 1.0]))[0]


def test_loop_and_cut_set_kept_by_the_switching():
    """a capacitor loop and an inductor cut-set that every configuration has, in the load of a current held at 1 A by its
    comparator: the held current drives the load as a source of 1 A does"""
    for be, seeds in (('python', range(10)), ('cpp', range(150))):
        for seed in seeds:
            for diode in (False, True):
                p, exact = loop_load(seed)
                c = P.Circuit()
                c.V('v', 'in', '0', 30.0)
                c.SW('hi', 'in', 'x', 0.05, float('inf'), 'on')
                if diode:
                    c.D('lo', '0', 'x', 0.0, 0.05, float('inf'))
                else:
                    c.SW('lo', 'x', '0', 0.05, float('inf'), 'q')
                c.L('L1', 'x', 'm', 1e-4, i0=1.0)
                c.R('rl', 'm', 'y', 0.05)
                c.C('c3', 'y', '0', p['C3'], v0=p['v0'])
                c.C('c1', 'y', 'a', p['C1'], v0=p['v0'] - p['va'])
                c.C('c2', 'a', '0', p['C2'], v0=p['va'])
                c.R('ry', 'y', '0', p['v0'])
                c.R('ra', 'a', '0', p['Ra'])
                c.R('rb', 'y', 'a', p['Rb'])
                c.L('Lx', 'y', 'n', p['Lx'])
                c.L('Ly', 'n', '0', p['Ly'])
                c.L('Lz', 'n', 'z', p['Lz'])
                c.R('rz', 'z', '0', p['rz'])
                c.Comparator('q', 'L1.i', 1.0)
                c.Logic('on', 'not', ['q'])
                got = P.Simulator(c, 1e-4, {}, backend=be).transient(1e-4, nsamp=2).value('v(y)', 'end')
                assert abs(got - exact) <= bars.TOOL_RESOLUTION * max(1.0, abs(exact)), (be, seed, diode, got, exact)
    print('[PASS] a capacitor loop and an inductor cut-set in the load of a held current: 320 circuits')


def main():
    failed = 0
    for test in (test_buck_transient, test_copies,
                 test_second_comparator_on_the_input, test_boost_numeric, test_integration_that_fails, test_steady_state,
                 test_touch_once_per_period,
                 test_continued_start_comparator, test_split_runs, test_comparator_on_switch_current,
                 test_comparator_resting_on_threshold, test_time_varying_load, test_lam_definition, test_comparator_delay,
                 test_small_hysteresis,
                 test_mode_algebra, test_singular_gain, test_continued_field, test_exit_before_pole,
                 test_guard_dips_inside_step, test_exit_where_the_grip_ends, test_surfaces_of_different_speed,
                 test_threshold_touched_from_above, test_segment_over_a_source_corner,
                 test_held_over_an_instant, test_orbit_held_at_its_boundary,
                 test_branch_idle_in_part_of_the_switching, test_sensitivity_where_the_field_jumps,
                 test_sensitivity_where_a_share_ends,
                 test_sensitivity_of_clamps_with_a_second_comparator, test_loop_and_cut_set_kept_by_the_switching,
                 test_register_write_beside_a_held_current, test_ringing_beside_a_held_current,
                 test_surface_left_once_per_period, test_section_in_a_segment, test_diode_that_ends_a_held_motion,
                 test_start_beside_the_threshold, test_two_converters_beside_a_strapped_state,
                 test_staggered_sensitivity, test_two_surfaces,
                 test_sliding_spectrum_and_competing_peaks,
                 test_peak_between_uneven_nodes, test_outputs_inside_segment):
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
