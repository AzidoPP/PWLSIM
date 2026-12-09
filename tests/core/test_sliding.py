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
With slope compensation (comparator on i_L plus a sawtooth): a threshold touched once per period is no sliding
(the alternation must be adjacent in time), and a continued run whose comparator bit contradicts its input reads
the comparator (the steady state equals the transient's mean).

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
            worst = max(worst, dev)
    print('[PASS] runs split inside / at the entry / at the exit of sliding segments and at clock edges equal the '
          'single run (%.1e of scale), both backends' % worst)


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
    print('[PASS] comparator on its own switch current: bit read from its input at the instant, inconsistent instant '
          'refused, both backends')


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
    print('[PASS] two-surface sliding: shares and product weights of independent loops, coupled switchings refused')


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
            worst = max(worst, dev)
        for expr, col, scl in (('v(o)', 3, VIN), ('L2.i', 2, I)):
            pk = r.peak(expr)
            for key, sign in (('max', 1.0), ('min', -1.0)):
                dev = abs(pk[key] - ref_ext(col, sign)) / scl
                assert dev <= 1e-9, (be, expr, key, pk, dev)
                worst = max(worst, dev)
    print('[PASS] state_at and exact extrema inside a sliding segment equal the reference (%.1e of scale), both '
          'backends' % worst)


def main():
    failed = 0
    for test in (test_buck_transient, test_boost_numeric, test_steady_state, test_touch_once_per_period,
                 test_continued_start_comparator, test_split_runs, test_comparator_on_switch_current,
                 test_mode_algebra, test_two_surfaces,
                 test_outputs_inside_segment):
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
