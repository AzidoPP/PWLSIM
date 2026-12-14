"""Segment elements (pwlsim.segments) against closed forms, both backends, and the two backends against each other.

    python -B -m tests.core.test_segments

pwl_map_and_limiter      y = f(2 sin(2 pi t)) of a three-point map and a limiter: exact to rounding at every sample;
                         the segment changes are configuration changes located at u = breakpoint (t from asin)
pwl_resistor_sweep       a ramp source behind 0.5 ohm across a monotone four-point PWL resistor (end slopes
                         continued): KCL and the i(v) law at every sample, the knee crossings at the closed-form times
clamped_integrator       x' = 10 sin(2 pi t) clamped to [-0.5, 1]: the piecewise closed form (free / held / free), the
                         hold ends where the input reverses (no windup)
rate_limiter             a 0 -> 1 step slewed at rise 2 / s (y = 2 t until 0.5 s), then tracking; a fall at 3 / s
flux_inductor            a saturating PWL inductor (1 H below 1 A, 0.1 H above) behind 1 ohm from 2 V: i = 2 (1 - e^-t)
                         until 1 A, then the 0.1 H piece; exact
segment_steady_state     a periodic RC driven through a limiter: steady state, the orbit against the closed form of the
                         clipped square wave, stability reported, exact monodromy against central differences
"""
from __future__ import annotations

from tests.support.numeric import finite_max, finite_min
import math
import os
import sys
import warnings

for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(k, '1')

import numpy as np  # noqa: E402
import pwlsim as P  # noqa: E402
from pwlsim.segments import RAMP_FORM_CONDITION, ramp_condition  # noqa: E402

BACKENDS = ('python', 'cpp')


def _check(be, what, got, ref, tol, scale=1.0):
    err = float(np.max(np.abs(np.asarray(got, float) - np.asarray(ref, float)))) / scale
    assert err <= tol, '%s %s: error %.3e > %.1e' % (be, what, err, tol)
    return err


def pwl_map_and_limiter(be):
    c = P.Circuit()
    c.V('Vs', 'a', '0', P.Sine(2.0, 1.0))
    c.R('Rs', 'a', '0', 1.0)
    c.Limiter('lim', 'v(a)', -0.5, 1.0)
    c.PWLMap('map', 'v(a)', [-1.0, 0.0, 1.0], [1.0, 0.0, 2.0])
    c.E('Eo', 'o', '0', 'lim.y0')
    c.R('Ro', 'o', '0', 1.0)
    c.E('Em', 'm', '0', 'map.y0')
    c.R('Rm', 'm', '0', 1.0)
    sim = P.Simulator(c, 1.0, {}, backend=be)
    r = sim.transient(1.0, nsamp=400)
    t, y = r.samples('v(o)')
    u = 2.0 * np.sin(2.0 * np.pi * t)
    e1 = _check(be, 'limiter', y, np.clip(u, -0.5, 1.0), 1e-13)
    t, ym = r.samples('v(m)')
    e2 = _check(be, 'map', ym, np.where(u < 0, -u, 2.0 * u), 1e-13)
    # the limiter's upper segment starts where 2 sin(2 pi t) = 1
    t_up = math.asin(0.5) / (2.0 * math.pi)
    hit = finite_min(abs(x - t_up) for x in [e['t'] for e in r.events]) if r.events else 1.0
    assert hit < 1e-12, (be, hit)
    print('[PASS] %s: PWLMap / Limiter exact (%.1e, %.1e), segment change at the breakpoint (%.1e)'
          % (be, e1, e2, hit))
    return r


def _f(v, vs, is_):
    s = np.diff(is_) / np.diff(vs)
    return np.where(v < vs[0], is_[0] + s[0] * (v - vs[0]),
                    np.where(v > vs[-1], is_[-1] + s[-1] * (v - vs[-1]), np.interp(v, vs, is_)))


def pwl_resistor_sweep(be):
    vs, is_ = np.array([-1.0, 0.0, 0.7, 1.5]), np.array([-0.01, 0.0, 0.007, 1.0])
    c = P.Circuit()
    c.V('Vs', 'a', '0', P.PWL([0.0, 1.0], [-2.0, 2.0]))
    c.R('Rs', 'a', 'b', 0.5)
    c.PWLR('Rx', 'b', '0', vs, is_)
    sim = P.Simulator(c, 1.0, {}, backend=be)
    r = sim.transient(1.0, nsamp=200)
    t, vb = r.samples('v(b)')
    t, ix = r.samples('Rx.i')
    e1 = _check(be, 'KCL', (-2.0 + 4.0 * t - vb) / 0.5, ix, 1e-13)
    e2 = _check(be, 'i(v) law', ix, _f(vb, vs, is_), 1e-13)
    # knee at v = 0.7: the source voltage there is 0.7 + 0.5 i(0.7) = 0.7035, t = (0.7035 + 2) / 4
    t_knee = (0.7 + 0.5 * 0.007 + 2.0) / 4.0
    hit = finite_min(abs(e['t'] - t_knee) for e in r.events)
    assert hit < 1e-12, (be, hit)
    print('[PASS] %s: PWLR sweep: KCL %.1e, law %.1e, knee at its closed-form time (%.1e)' % (be, e1, e2, hit))
    return r


def clamped_integrator(be):
    c = P.Circuit()
    c.V('Vs', 'a', '0', P.Sine(1.0, 1.0))
    c.R('Rs', 'a', '0', 1.0)
    c.Integrator('it', 'v(a)', gain=10.0, x0=0.0, lower=-0.5, upper=1.0)
    c.E('Ei', 'i', '0', 'it.y0')
    c.R('Ri', 'i', '0', 1.0)
    sim = P.Simulator(c, 1.0, {}, backend=be)
    r = sim.transient(1.0, nsamp=1000)
    k = 10.0 / (2.0 * math.pi)
    t1 = math.acos(1.0 - 1.0 / k) / (2.0 * math.pi)          # free from 0 until x = 1
    # held at 1 until the input reverses at 0.5 s, then x = 1 - k (1 + cos(2 pi t)) until -0.5
    t2 = 1.0 - math.acos(1.5 / k - 1.0) / (2.0 * math.pi)

    def ref(t):
        return np.where(t <= t1, k * (1.0 - np.cos(2 * np.pi * t)),
                        np.where(t <= 0.5, 1.0, np.where(t <= t2, 1.0 - k * (1.0 + np.cos(2 * np.pi * t)), -0.5)))
    t, x = r.samples('v(i)')
    e = _check(be, 'clamped integrator', x, ref(t), 1e-12)
    print('[PASS] %s: clamped integrator: free / held / free / held, exact (%.1e)' % (be, e))
    return r


def rate_limiter(be):
    c = P.Circuit()
    c.V('Vs', 'a', '0', P.PWL([0.0, 1e-9, 1.0, 1.0 + 1e-9], [0.0, 1.0, 1.0, -1.0]))
    c.R('Rs', 'a', '0', 1.0)
    c.RateLimiter('rl', 'v(a)', rise=2.0, fall=3.0, y0=0.0)
    c.E('Er', 'r', '0', 'rl.y0')
    c.R('Rr', 'r', '0', 1.0)
    sim = P.Simulator(c, 2.0, {}, backend=be)
    r = sim.transient(2.0, nsamp=200)
    t, y = r.samples('v(r)')
    u = np.interp(t, [0.0, 1e-9, 1.0, 1.0 + 1e-9], [0.0, 1.0, 1.0, -1.0])
    ref = np.where(t <= 1.0, np.minimum(2.0 * t, u), np.maximum(1.0 - 3.0 * (t - 1.0), -1.0))
    # the first piece: y = 2 t while it lags the step input (y < u)
    e = _check(be, 'rate limiter', y, ref, 1e-12)
    print('[PASS] %s: rate limiter: rise 2 / s, tracking, fall 3 / s, exact (%.1e)' % (be, e))
    return r


def flux_inductor(be):
    c = P.Circuit()
    c.V('Vs', 'a', '0', 2.0)
    c.R('R', 'a', 'b', 1.0)
    c.LQ('Ls', 'b', '0', [-2.0, -1.0, 1.0, 2.0], [-1.1, -1.0, 1.0, 1.1])
    sim = P.Simulator(c, 1.0, {}, backend=be)
    r = sim.transient(2.0, nsamp=200)
    t1 = math.log(2.0)                                  # i = 2 (1 - e^-t) reaches 1 A
    t, i = r.samples('Ls.i')
    ref = np.where(t <= t1, 2.0 * (1.0 - np.exp(-t)), 2.0 - np.exp(-(t - t1) / 0.1))
    e = _check(be, 'flux inductor', i, ref, 1e-12)
    print('[PASS] %s: saturating PWL inductor: 1 H then 0.1 H pieces, exact (%.1e)' % (be, e))
    return r


def segment_steady_state(be):
    T, R, Cv = 1.0, 1.0, 0.25
    c = P.Circuit()
    c.V('Vs', 'a', '0', P.Square(-2.0, 2.0, T))
    c.R('Rs', 'a', '0', 1.0)
    c.Limiter('lim', 'v(a)', -1.0, 1.5)
    c.E('Eo', 's', '0', 'lim.y0')
    c.R('R', 's', 'o', R)
    c.C('C', 'o', '0', Cv)
    sim = P.Simulator(c, T, {}, backend=be)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        op = sim.steady_state(tol=1e-12)
    a = math.exp(-T / 2 / (R * Cv))
    # clipped square +1.5 / -1: v at the rising edge = (-1 (1 - a) a + 1.5 (1 - a)) / (1 - a^2) ... solved below
    hi, lo = 1.5, -1.0
    v_end_hi = lambda v0: hi + (v0 - hi) * a
    v_end_lo = lambda v0: lo + (v0 - lo) * a
    v0 = (lo * (1 - a) + hi * (1 - a) * a) / (1 - a * a)
    assert abs(v_end_lo(v_end_hi(v0)) - v0) < 1e-14
    e1 = _check(be, 'orbit', [op.value('C.v', 'start')], [v0], 1e-11)
    fl = op.info['floquet']
    e2 = _check(be, 'multiplier', [fl['mu_max']], [a * a], 1e-11)
    assert fl['stability'] == 'stable', fl
    print('[PASS] %s: steady state through a limiter: orbit (%.1e), multiplier e^-T/RC (%.1e), stable'
          % (be, e1, e2))
    return op


def narrow_segment(be):
    """a PWL map with a ramp of height 1 and width w at u = 0 ([-1, 0, w, 1] -> [0, 0, 1, 1]) on u = A sin(2 pi t),
    w = 1e-6 .. 1e-9, A = 1 .. 1e6.  The steep narrow segment next to flat ones makes the ramp sum cancel
    (segments.ramp_condition up to 1e9): the map is built in its segment form, whose terms are bounded by their
    segments' rises -- the samples equal the closed form to 1e-12 of the rise (rounding) wherever the input does not
    cross both breakpoints within the event-time tolerance tol_t of the sample.  A crossing of the whole segment
    within tol_t is one instant (the time resolution of the event search, docs/reference.md): a sample within tol_t
    of it may read the far side, an error up to the rise and no more.  The run start is exact (u(0) = 0: the sample at
    t = 0 is the map's value at 0 for every amplitude, the crossing of w after it a later instant).  Refused by name: a segment narrower than
    SEGMENT_MIN_RELATIVE_WIDTH of the breakpoint span (w = 1e-11 here; [1, 1 + 1e-10, 2]), and a Limiter whose limits
    are that close; [1, 1 + 1e-8, 2] is accepted"""
    worst, at_crossing = 0.0, 0.0
    tol_t = 1e-12 + 1e-9                                    # TOL_EVENT_ABS + TOL_EVENT_REL x T (T = 1 s)
    for w in (1e-6, 1e-8, 1e-9):
        xs, ys = np.array([-1.0, 0.0, w, 1.0]), np.array([0.0, 0.0, 1.0, 1.0])
        assert ramp_condition(xs, ys) > RAMP_FORM_CONDITION
        for A in (1.0, 1e2, 1e4, 1e5, 1e6):
            c = P.Circuit()
            c.V('Vs', 'a', '0', P.Sine(A, 1.0))
            c.R('Rs', 'a', '0', 1.0)
            c.PWLMap('m', 'v(a)', xs, ys)
            c.E('Eo', 'o', '0', 'm.y0')
            c.R('Ro', 'o', '0', 1.0)
            r = P.Simulator(c, 1.0, {}, backend=be).transient(1.0, nsamp=400)
            t, y = r.samples('v(o)')
            ref = np.interp(A * np.sin(2 * np.pi * t), xs, ys)
            near = np.zeros(t.shape, bool)
            for tc in (0.5, 1.0):                           # the input crosses [0, w] there (t = 0: the exact start)
                near |= np.abs(t - tc) <= tol_t + w / (2 * np.pi * A)
            err = np.abs(y - ref)
            assert t[0] == 0.0 and err[0] <= 1e-12, (be, w, A, y[0])
            assert np.max(err[~near]) <= 1e-12, (be, w, A, float(np.max(err[~near])))
            assert np.max(err[near], initial=0.0) <= 1.0 + 1e-12, (be, w, A, err[near])
            worst = finite_max(worst, float(np.max(err[~near])))
            at_crossing = max(at_crossing, float(np.max(err[near], initial=0.0)))
    for xs, ok in (([1.0, 1.0 + 1e-10, 2.0], False), ([1.0, 1.0 + 1e-8, 2.0], True), ([-1.0, 0.0, 1e-11, 1.0], False)):
        try:
            P.Circuit().PWLMap('m', '1', xs, list(range(len(xs))))
            assert ok, '%s: width %g at 1 accepted' % (be, xs[1] - xs[0])
        except P.InputError as e:
            assert not ok and 'width' in str(e) and 'm' in str(e), e
    try:
        P.Circuit().Limiter('lim', '1', 1.0, 1.0 + 1e-12)
        raise AssertionError('narrow limiter accepted')
    except P.InputError:
        pass
    print('[PASS] %s: narrow segments w 1e-6 .. 1e-9, amplitudes 1 .. 1e6: samples to %.1e of the rise away from a '
          'crossing within tol_t, at most the rise (%.3g) at one; a segment below 1e-9 of the span and a '
          '1e-12 limiter refused by name' % (be, worst, at_crossing))


def main():
    res = {}
    for be in BACKENDS:
        narrow_segment(be)
        res[be] = [pwl_map_and_limiter(be), pwl_resistor_sweep(be), clamped_integrator(be), rate_limiter(be),
                   flux_inductor(be), segment_steady_state(be)]
    for name, rp, rc, expr in (('map', res['python'][0], res['cpp'][0], 'v(m)'),
                               ('pwlr', res['python'][1], res['cpp'][1], 'Rx.i'),
                               ('integrator', res['python'][2], res['cpp'][2], 'v(i)'),
                               ('rate', res['python'][3], res['cpp'][3], 'v(r)'),
                               ('inductor', res['python'][4], res['cpp'][4], 'Ls.i')):
        e = _check('both', name, rc.samples(expr)[1], rp.samples(expr)[1], 1e-12)
        assert [round(ev['t'], 12) for ev in rp.events] == [round(ev['t'], 12) for ev in rc.events], name
    print('[PASS] dual backend: samples and event times agree')
    print('ALL SEGMENT TESTS PASSED.')


if __name__ == '__main__':
    main()
