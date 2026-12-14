"""Mode blocks (pwlsim.segments): the clamped integrator and the rate limiter as block states whose modes are positions
of the configuration key, on both backends, against closed forms.

Tolerances: values to VALUE_RTOL of the waveform scale; event times to the engine's event-time tolerance
(Simulator.timing.tolerance, the bracket the event search locates a crossing to); the steady state to its Newton
tolerance (STEADY_TOL); the monodromy to MONODROMY_RTOL of its largest entry.

  integrator_limits       x' = 3 u clamped to [-1, 1.5] with u = 2, then a ramp down: entry at 0.25 (held at 1.5),
                          release where u reverses (1.5), the lower limit at 1.5 + sqrt(5/12); negative gain into the
                          lower limit; x0 at a limit with the input pushing out (held) and in (free at once)
  rate_limiter_ramp       a PWL input (slopes 5, 0, -1, -10, 0) through rise 2 / fall 3: slewing from t = 0, captured at
                          2.5, tracking a slope inside the limits, slewing down from the corner at 4, captured at 4 + 5/3
  rate_limiter_sine       sin(2 pi t) through rise = fall = 5: slewing and tracking phases, the capture times by brentq
                          on the closed form, the slew starts where |u'| = 5 (arccos), over two periods
  reset_coincident        Circuit.Reset onto both blocks at the instant of their mode event (entry into the limit, the
                          capture) and at an instant where the input steps (a source edge with the clock edge)
  periodic_chains         a square wave through each block into an RC: steady state against the closed-form orbit,
                          closure by a transient of 40 periods, the monodromy against its closed form (the saltation at
                          the entry / capture removes the block's own perturbation; its earlier effect on the RC is
                          e^-T/tau (e^t1/tau - 1)), Floquet multiplier e^-T/tau
  energy_and_kinds        the block states are kind 'B' ('<name>.x0'), no stored energy, no element in the losses
  validation              Integrator(lower=+inf), (upper=-inf), lower >= upper, NaN, x0 outside, a Reset value outside
                          the limits, RateLimiter rise / fall <= 0 or NaN: InputError (pwlsim.validate) naming the value
  adversarial             entry / capture at the instant of a source step, release at a source step, rise tiny (1e-9)
                          and huge (1e9, 1e12: below the time resolution the capture is the same instant), a tracking
                          loop of gain 0.5 and a chain of two rate limiters (the tracking set solved together), a loop
                          of gain 1 (SingularConfigError), a clamped integrator driving a capacitor through an E source
                          (a constraint with a block state: i_C = C x'), a tracking rate limiter in a capacitor loop
                          (refused, named)
  dual_backend            the samples and the mode-change instants of the two backends agree

usage: python -B -m tests.core.test_segment_blocks"""
from __future__ import annotations

from tests.support.numeric import finite_max
import math
import os
import sys
import warnings

import numpy as np
from scipy.optimize import brentq


import pwlsim as P  # noqa: E402

BACKENDS = ('python', 'cpp')
VALUE_RTOL = 1e-12       # closed-form waveforms, relative to the waveform scale
STEADY_TOL = 1e-12       # Newton tolerance of the periodic steady states, and their check
MONODROMY_RTOL = 1e-12   # the monodromy against its closed form, relative to its largest entry


def _only(sim, be):
    st = sim.backend_stats()
    other = 'cpp' if be == 'python' else 'python'
    assert st[other] == 0 and not st['fallback'], (be, st)


def _check(be, what, got, ref, scale=None, rtol=VALUE_RTOL):
    got, ref = np.asarray(got, float), np.asarray(ref, float)
    assert got.shape == ref.shape, (be, what, got.shape, ref.shape)
    sc = float(np.max(np.abs(ref))) if scale is None else scale
    sc = sc if sc > 0 else 1.0
    err = float(np.max(np.abs(got - ref))) / sc if got.size else 0.0
    assert err <= rtol, (be, what, err)
    return err


def _modes(r, name):
    """[(t, old mode, new mode)] of the recorded mode changes of a block"""
    return [(ev['t'], old, new) for ev in r.events for (nm, old, new) in ev['changes'] if nm == name]


def _check_modes(be, what, r, name, ref, tol):
    got = _modes(r, name)
    assert [(o, n) for _, o, n in got] == [(o, n) for _, o, n in ref], (be, what, got, ref)
    err = max([abs(a[0] - b[0]) for a, b in zip(got, ref)] or [0.0])
    assert err <= tol, (be, what, err, tol, got, ref)
    return err


def _dc(c, name, node, value):
    c.V(name, node, '0', value)
    c.R('R' + name, node, '0', 1.0)


# --------------------------------------------------------------------------------------------- clamped integrator
def integrator_limits(be):
    c = P.Circuit('clamp')
    _dc(c, 'Vu', 'u', P.PWL([0.0, 1.0, 3.0], [2.0, 2.0, -6.0]))
    c.Integrator('I', 'v(u)', gain=3.0, x0=0.0, lower=-1.0, upper=1.5)
    sim = P.Simulator(c, 3.0, {}, backend=be)
    r = sim.transient(3.0, nsamp=600)
    _only(sim, be)
    tol = sim.timing.tolerance
    t3 = 1.5 + math.sqrt(5.0 / 12.0)
    t, y = r.samples('I.y0')
    ref = np.where(t <= 0.25, 6.0 * t, np.where(t <= 1.5, 1.5, np.where(t <= t3, 1.5 - 6.0 * (t - 1.5) ** 2, -1.0)))
    e1 = _check(be, 'clamped integrator', y, ref)
    e2 = _check_modes(be, 'clamp events', r, 'I', [(0.25, 0, 1), (1.5, 1, 0), (t3, 0, 2)], tol)
    held = y[(t > 0.25) & (t < 1.5)]
    assert np.all(held == 1.5) and np.all(y[t > t3] == -1.0), (be, 'held values exact')
    kinds = dict(zip(sim.state_names, sim.state_kinds))
    assert kinds.get('I.x0') == 'B', (be, kinds)
    # a negative gain into the lower limit; x0 at a limit, pushed out (held) and in (free at once)
    out = []
    for gain, x0, u, ref_fn in ((-3.0, 0.0, 2.0, lambda t: np.maximum(-6.0 * t, -1.0)),
                                (3.0, 1.5, 2.0, lambda t: np.full_like(t, 1.5)),
                                (3.0, 1.5, -2.0, lambda t: np.maximum(1.5 - 6.0 * t, -1.0)),
                                (3.0, -1.0, -2.0, lambda t: np.full_like(t, -1.0))):
        c = P.Circuit('clamp2')
        _dc(c, 'Vu', 'u', u)
        c.Integrator('I', 'v(u)', gain=gain, x0=x0, lower=-1.0, upper=1.5)
        sim = P.Simulator(c, 1.0, {}, backend=be)
        r2 = sim.transient(1.0, nsamp=200)
        t, y = r2.samples('I.y0')
        out.append(_check(be, 'clamp gain %g x0 %g u %g' % (gain, x0, u), y, ref_fn(t)))
    print('[PASS] %s: clamped integrator: entry 0.25, release 1.5, lower limit at its closed-form time (%.1e, events '
          '%.1e), held values exact; negative gain, x0 at a limit (%.1e)' % (be, e1, e2, max(out)))
    return r


# --------------------------------------------------------------------------------------------- rate limiter
def rate_limiter_ramp(be):
    c = P.Circuit('rate')
    tk, vk = [0.0, 1.0, 3.0, 4.0, 4.5, 6.0], [0.0, 5.0, 5.0, 4.0, -1.0, -1.0]
    _dc(c, 'Vu', 'u', P.PWL(tk, vk))
    c.RateLimiter('R', 'v(u)', rise=2.0, fall=3.0, y0=0.0)
    sim = P.Simulator(c, 6.0, {}, backend=be)
    r = sim.transient(6.0, nsamp=1200)
    _only(sim, be)
    tol = sim.timing.tolerance
    t4 = 4.0 + 5.0 / 3.0
    t, y = r.samples('R.y0')
    u = np.interp(t, tk, vk)
    ref = np.where(t <= 2.5, 2.0 * t, np.where(t <= 4.0, u, np.where(t <= t4, 4.0 - 3.0 * (t - 4.0), -1.0)))
    e1 = _check(be, 'rate limiter ramp', y, ref)
    e2 = _check_modes(be, 'rate events', r, 'R', [(2.5, 1, 0), (4.0, 0, 2), (t4, 2, 0)], tol)
    print('[PASS] %s: rate limiter on a ramp: slewing, capture at 2.5, tracking, slewing from the corner at 4, capture at '
          '4 + 5/3 (%.1e, events %.1e)' % (be, e1, e2))
    return r


def _rate_limited_sine(R, t_end):
    """closed-form phases of sin(2 pi t) through rise = fall = R from y(0) = 0: [(t_start, t_end, kind, y_start)],
    kind 'track' or +1 / -1 (slewing up / down)"""
    w = 2.0 * math.pi
    u = lambda t: math.sin(w * t)                               # noqa: E731
    phases = []
    t0, kind, y0 = 0.0, 1, 0.0                                  # u'(0) = w > R: slewing up at once
    while t0 < t_end:
        if kind == 'track':
            # tracking ends where u' = -R (falling) or +R (rising) next: w cos(w t) = -+R
            a, b = math.acos(-R / w) / w, (2.0 * math.pi - math.acos(R / w)) / w
            cands = [(k + a, -1) for k in range(int(t0) - 1, int(t_end) + 2)] + \
                    [(k + b, 1) for k in range(int(t0) - 1, int(t_end) + 2)]
            t1, nxt = min((tc, s) for tc, s in cands if tc > t0 + 1e-9)
            phases.append((t0, t1, 'track', u(t0)))
            t0, kind, y0 = t1, nxt, u(t1)
        else:
            line = lambda t, t0=t0, y0=y0, s=kind: u(t) - (y0 + s * R * (t - t0))      # noqa: E731
            # the gap opens (sign -kind ...) and closes again: scan for the sign change back
            tt = t0 + 1e-6
            while kind * line(tt) > 0.0:
                tt += 1e-3
            lo = tt - 1e-3
            t1 = brentq(line, max(lo, t0 + 1e-9), tt, xtol=1e-15, rtol=4 * np.finfo(float).eps)
            phases.append((t0, t1, kind, y0))
            t0, kind, y0 = t1, 'track', u(t1)
    return phases


def rate_limiter_sine(be):
    R, T_end = 5.0, 2.0
    c = P.Circuit('sine')
    _dc(c, 'Vu', 'u', P.Sine(1.0, 1.0))
    c.RateLimiter('R', 'v(u)', rise=R, fall=R, y0=0.0)
    sim = P.Simulator(c, 1.0, {}, backend=be)
    r = sim.transient(T_end, nsamp=500)
    _only(sim, be)
    tol = sim.timing.tolerance
    phases = [ph for ph in _rate_limited_sine(R, T_end) if ph[0] < T_end]
    t, y = r.samples('R.y0')
    ref = np.empty_like(t)
    for k, tk in enumerate(t):
        for (a, b, kind, y0) in phases:
            if a <= tk <= b or (b >= T_end and tk >= a):
                ref[k] = math.sin(2 * math.pi * tk) if kind == 'track' else y0 + kind * R * (tk - a)
                break
    e1 = _check(be, 'rate limiter sine', y, ref)
    code = {'track': 0, 1: 1, -1: 2}
    ref_modes = [(a, code[prev[2]], code[kind]) for prev, (a, b, kind, y0) in zip(phases, phases[1:])]
    e2 = _check_modes(be, 'sine events', r, 'R', ref_modes, tol)
    print('[PASS] %s: rate limiter on a sine: %d slewing / tracking phases, captures by brentq, slew starts by arccos '
          '(%.1e, events %.1e)' % (be, len(phases), e1, e2))
    return r


# --------------------------------------------------------------------------------------------- resets
def reset_coincident(be):
    errs = []
    # the clock edge at 0.25 = the entry into the upper limit: the write wins (x := 0, free again)
    c = P.Circuit('reset_i')
    _dc(c, 'Vu', 'u', 2.0)
    c.Integrator('I', 'v(u)', gain=3.0, x0=0.0, lower=-1.0, upper=1.5)
    c.Clock('ck', 1.0, offset=0.25)
    c.Reset('rst', 'I', 'ck', value=0.0)
    sim = P.Simulator(c, 1.0, {}, backend=be)
    r = sim.transient(2.4, nsamp=480)
    _only(sim, be)
    t, y = r.samples('I.y0')
    ref = np.where(t < 0.25, 6.0 * t, np.minimum(6.0 * np.mod(t - 0.25, 1.0), 1.5))
    errs.append(_check(be, 'reset at the entry instant', y, ref))
    errs.append(_check_modes(be, 'reset clamp modes', r, 'I', [(0.5, 0, 1), (1.25, 1, 0), (1.5, 0, 1), (2.25, 1, 0)],
                             sim.timing.tolerance))
    # the clock edge at 0.5 = the rate limiter's capture: the write wins (slewing again from -1)
    c = P.Circuit('reset_r')
    _dc(c, 'Vu', 'u', 1.0)
    c.RateLimiter('R', 'v(u)', rise=2.0, fall=3.0, y0=0.0)
    c.Clock('ck', 2.0, offset=0.5)
    c.Reset('rst', 'R', 'ck', value=-1.0)
    sim = P.Simulator(c, 2.0, {}, backend=be)
    r2 = sim.transient(4.0, nsamp=400)
    _only(sim, be)
    t, y = r2.samples('R.y0')
    ph = np.mod(t - 0.5, 2.0)
    ref = np.where(t < 0.5, 2.0 * t, np.minimum(-1.0 + 2.0 * ph, 1.0))
    errs.append(_check(be, 'reset at the capture instant', y, ref))
    errs.append(_check_modes(be, 'reset rate modes', r2, 'R', [(1.5, 1, 0), (2.5, 0, 1), (3.5, 1, 0)],
                             sim.timing.tolerance))
    # the clock edge with a source edge: the held integrator's input steps to -2 and the write sets x = 1 at t = 1
    c = P.Circuit('reset_edge')
    _dc(c, 'Vu', 'u', P.PWL([0.0, 1.0, 1.0], [2.0, 2.0, -2.0]))
    c.Integrator('I', 'v(u)', gain=3.0, x0=0.0, lower=-1.0, upper=1.5)
    c.Clock('ck', 4.0, offset=1.0)
    c.Reset('rst', 'I', 'ck', value=1.0)
    c.RateLimiter('R', 'v(u)', rise=8.0, fall=0.5, y0=2.0)
    c.Reset('rsr', 'R', 'ck', value=0.5)
    sim = P.Simulator(c, 2.0, {}, backend=be)
    r3 = sim.transient(2.0, nsamp=400)
    _only(sim, be)
    t, y = r3.samples('I.y0')
    ref = np.where(t <= 0.25, 6.0 * t, np.where(t < 1.0, 1.5, np.maximum(1.0 - 6.0 * (t - 1.0), -1.0)))
    errs.append(_check(be, 'reset with a source edge (clamp)', y, ref))
    t, y = r3.samples('R.y0')
    ref = np.where(t < 1.0, 2.0, np.maximum(0.5 - 0.5 * (t - 1.0), -2.0))      # samples at an instant: right limits
    errs.append(_check(be, 'reset with a source edge (rate)', y, ref))
    print('[PASS] %s: Reset at the entry / capture instant and with a source edge on both blocks (%.1e)'
          % (be, finite_max(errs)))
    return r


# --------------------------------------------------------------------------------------------- periodic
def _rc_integral(pieces, T, tau):
    """int_0^T (1/tau) e^-(T-s)/tau x(s) ds of a piecewise linear x = a + b s on [s0, s1]"""
    tot = 0.0
    for s0, s1, a, b in pieces:
        F = lambda s: math.exp((s - T) / tau) * (a + b * s - b * tau)       # noqa: E731
        tot += F(s1) - F(s0)
    return tot


def _chain(be, block):
    T, tau, t1 = 1.0, 0.3, 0.25
    c = P.Circuit('chain_' + block)
    _dc(c, 'Vs', 's', P.Square(-1.0, 1.0, T))
    if block == 'clamp':
        c.Integrator('B', 'v(s)', gain=8.0, x0=-1.0, lower=-1.0, upper=1.0)
        pieces = [(0.0, 0.25, -1.0, 8.0), (0.25, 0.5, 1.0, 0.0), (0.5, 0.75, 5.0, -8.0), (0.75, 1.0, -1.0, 0.0)]
    else:
        c.RateLimiter('B', 'v(s)', rise=8.0, fall=5.0, y0=-1.0)
        pieces = [(0.0, 0.25, -1.0, 8.0), (0.25, 0.5, 1.0, 0.0), (0.5, 0.9, 3.5, -5.0), (0.9, 1.0, -1.0, 0.0)]
    c.E('Eb', 'b', '0', 'B.y0')
    c.R('Rv', 'b', 'v', 1.0)
    c.C('Cv', 'v', '0', tau)
    sim = P.Simulator(c, T, {}, backend=be)
    a = math.exp(-T / tau)
    v0 = _rc_integral(pieces, T, tau) / (1.0 - a)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        op = sim.steady_state(tol=STEADY_TOL)
    _only(sim, be)
    e1 = _check(be, block + ' orbit', [op.value('Cv.v', 'start'), op.value('B.y0', 'start')], [v0, -1.0],
                rtol=STEADY_TOL)
    fl = op.info['floquet']
    e2 = _check(be, block + ' multiplier', [fl['mu_max']], [a], rtol=MONODROMY_RTOL)
    assert fl['stability'] == 'stable', (be, fl)
    # closure by transient: 40 periods from rest reach the orbit
    tr = sim.transient(40 * T, nsamp=8)
    names = sim.state_names
    iv, ib = names.index('Cv.v'), names.index('B.x0')
    e3 = _check(be, block + ' closure', [tr.x1[iv], tr.x1[ib]], [v0, -1.0], rtol=STEADY_TOL)
    # the monodromy: the block's perturbation acts on the RC until the entry / capture at t1, then the saltation
    # removes it
    _, J = sim.period_map(op.x0)[:2]
    J = np.asarray(J)
    sub = J[np.ix_([iv, ib], [iv, ib])]
    ref = np.array([[a, a * (math.exp(t1 / tau) - 1.0)], [0.0, 0.0]])
    e4 = _check(be, block + ' monodromy', sub, ref, scale=float(np.max(np.abs(ref))), rtol=MONODROMY_RTOL)
    return op, finite_max(e1, e3), e2, e4


def periodic_chains(be):
    out = []
    for block in ('clamp', 'rate'):
        op, eo, em, ej = _chain(be, block)
        out.append(op)
        print('[PASS] %s: %s chain: steady state and transient closure on the closed-form orbit (%.1e), multiplier '
              'e^-T/tau (%.1e), monodromy with the saltation (%.1e)' % (be, block, eo, em, ej))
    return out


# --------------------------------------------------------------------------------------------- reports
def energy_and_kinds(be):
    c = P.Circuit('energy')
    _dc(c, 'Vu', 'u', P.Sine(1.0, 1.0))
    c.Integrator('I', 'v(u)', gain=10.0, lower=-0.5, upper=0.5)
    c.RateLimiter('R', 'v(u)', rise=3.0, fall=3.0)
    sim = P.Simulator(c, 1.0, {}, backend=be)
    r = sim.transient(1.0, nsamp=100)
    _only(sim, be)
    kinds = dict(zip(sim.state_names, sim.state_kinds))
    assert kinds.get('I.x0') == 'B' and kinds.get('R.x0') == 'B', (be, kinds)
    assert not any(n.startswith(('I.', 'R.')) and k != 'B' for n, k in kinds.items()), (be, kinds)
    assert r.stored_energy(which='end') == 0.0 and r.stored_energy(which='start') == 0.0, be
    names = set(r.losses())
    assert not any(n == 'I' or n == 'R' or n.startswith(('I.', 'R.')) for n in names), (be, sorted(names))
    print('[PASS] %s: mode blocks are kind B (I.x0, R.x0), no stored energy, not in the losses / power balance' % be)


def validation(be):
    def refused(build, words):
        c = P.Circuit('v')
        _dc(c, 'Vu', 'u', 1.0)
        try:
            build(c)
            P.Simulator(c, 1.0, {}, backend=be).transient(1.0, nsamp=4)
        except P.InputError as err:
            msg = str(err)
            assert all(w in msg for w in words), (be, msg, words)
            return msg
        raise AssertionError('%s: not refused: %s' % (be, words))
    nan = float('nan')
    cases = [
        (lambda c: c.Integrator('I', 'v(u)', lower=math.inf), ('I', 'lower', 'inf')),
        (lambda c: c.Integrator('I', 'v(u)', upper=-math.inf), ('I', 'upper', '-inf')),
        (lambda c: c.Integrator('I', 'v(u)', lower=1.0, upper=0.5), ('I', 'lower', 'upper')),
        (lambda c: c.Integrator('I', 'v(u)', lower=1.0, upper=1.0), ('I', 'lower', 'upper')),
        (lambda c: c.Integrator('I', 'v(u)', lower=nan, upper=1.0), ('I', 'lower', 'NaN')),
        (lambda c: c.Integrator('I', 'v(u)', lower=-1.0, upper=nan), ('I', 'upper', 'NaN')),
        (lambda c: c.Integrator('I', 'v(u)', gain=nan, upper=1.0), ('I', 'gain', 'NaN')),
        (lambda c: c.Integrator('I', 'v(u)', x0=2.0, lower=-1.0, upper=1.0), ('I', 'x0', 'must lie in')),
        (lambda c: c.Integrator('I', 'v(u)', x0=-2.0, upper=1.0, lower=-1.0), ('I', 'x0', 'must lie in')),
        (lambda c: (c.Integrator('I', 'v(u)', lower=-1.0, upper=1.0), c.Clock('ck', 0.5),
                    c.Reset('rst', 'I', 'ck', value=1.5)), ('rst', 'value', 'limits')),
        (lambda c: c.RateLimiter('R', 'v(u)', rise=0.0, fall=1.0), ('R', 'rise')),
        (lambda c: c.RateLimiter('R', 'v(u)', rise=1.0, fall=-1.0), ('R', 'fall')),
        (lambda c: c.RateLimiter('R', 'v(u)', rise=nan, fall=1.0), ('R', 'rise', 'NaN')),
        (lambda c: c.RateLimiter('R', 'v(u)', rise=1.0, fall=1.0, y0=nan), ('R', 'y0', 'NaN')),
    ]
    for build, words in cases:
        refused(build, words)
    print('[PASS] %s: %d refusals with InputError naming the value (infinite limits on the wrong side, lower >= upper, '
          'NaN, x0 / Reset value outside, rates <= 0)' % (be, len(cases)))


# --------------------------------------------------------------------------------------------- adversarial
def adversarial(be):
    errs = []

    def run(c, T, t_end, nsamp):
        sim = P.Simulator(c, T, {}, backend=be)
        r = sim.transient(t_end, nsamp=nsamp)
        _only(sim, be)
        return sim, r
    # entry into the upper limit at the instant the input steps to -2 (0.25): released at once
    c = P.Circuit('a1')
    _dc(c, 'Vu', 'u', P.PWL([0.0, 0.25, 0.25], [2.0, 2.0, -2.0]))
    c.Integrator('I', 'v(u)', gain=3.0, lower=-1.0, upper=1.5)
    sim, r = run(c, 1.0, 1.0, 400)
    t, y = r.samples('I.y0')
    t2 = 0.25 + 2.5 / 6.0
    errs.append(_check(be, 'entry at a source step', y, np.where(t <= 0.25, 6.0 * t,
                                                               np.maximum(1.5 - 6.0 * (t - 0.25), -1.0))))
    # capture at the instant the input steps to 0 (0.5): slewing down at once
    c = P.Circuit('a2')
    _dc(c, 'Vu', 'u', P.PWL([0.0, 0.5, 0.5], [1.0, 1.0, 0.0]))
    c.RateLimiter('R', 'v(u)', rise=2.0, fall=3.0)
    sim, r = run(c, 1.0, 1.0, 400)
    t, y = r.samples('R.y0')
    errs.append(_check(be, 'capture at a source step', y, np.where(t <= 0.5, 2.0 * t,
                                                                 np.maximum(1.0 - 3.0 * (t - 0.5), 0.0))))
    # tiny and huge rates
    for rise, ref_fn in ((1e-9, lambda t: 1e-9 * t), (1e9, lambda t: np.minimum(1e9 * t, 1.0)),
                         (1e12, lambda t: np.where(t > 0, 1.0, 0.0))):
        c = P.Circuit('a3')
        _dc(c, 'Vu', 'u', 1.0)
        c.RateLimiter('R', 'v(u)', rise=rise, fall=rise)
        sim, r = run(c, 1.0, 1.0, 100)
        t, y = r.samples('R.y0')
        errs.append(_check(be, 'rise %g' % rise, y[1:], ref_fn(t[1:]), scale=1.0))
        if rise == 1e9:
            ch = _modes(r, 'R')
            assert len(ch) == 1 and abs(ch[0][0] - 1e-9) <= sim.timing.tolerance, (be, ch)
    # a tracking loop of gain 0.5 (u = s - 0.5 y: y = s / 1.5) and a chain of two rate limiters
    c = P.Circuit('a4')
    _dc(c, 'Vs', 's', P.PWL([0.0, 2.0], [1.5, 2.1]))
    c.RateLimiter('L', 'v(s) - 0.5 * L.y0', rise=1.0, fall=1.0, y0=1.0)
    c.RateLimiter('A', 'v(s)', rise=1.0, fall=1.0, y0=1.5)
    c.RateLimiter('B', 'A.y0', rise=1.0, fall=1.0, y0=1.5)
    sim, r = run(c, 2.0, 2.0, 200)
    t, y = r.samples('L.y0')
    s = 1.5 + 0.3 * t
    errs.append(_check(be, 'tracking loop of gain 0.5', y, s / 1.5))
    errs.append(_check(be, 'chained rate limiters', r.samples('B.y0')[1], s))
    assert _modes(r, 'L') == [] and _modes(r, 'B') == [], be
    # a loop of gain 1: no unique tracking solution
    c = P.Circuit('a5')
    _dc(c, 'Vs', 's', 1.0)
    c.RateLimiter('L', 'v(s) + L.y0', rise=1.0, fall=1.0, y0=0.0)
    try:
        run(c, 1.0, 1.0, 4)
        raise AssertionError('%s: a tracking loop of gain 1 was accepted' % be)
    except P.SingularConfigError as err:
        assert "'L'" in str(err) and 'gain 1' in str(err), (be, str(err))
    # a clamped integrator driving a capacitor through an E source (a constraint holding a block state)
    c = P.Circuit('a6')
    _dc(c, 'Vu', 'u', P.PWL([0.0, 1.0, 3.0], [2.0, 2.0, -6.0]))
    c.Integrator('I', 'v(u)', gain=3.0, lower=-1.0, upper=1.5)
    c.E('Eo', 'o', '0', 'I.y0')
    c.C('Co', 'o', '0', 1e-3)
    sim, r = run(c, 3.0, 3.0, 600)
    t, i = r.samples('Co.i')
    t3 = 1.5 + math.sqrt(5.0 / 12.0)
    uu = np.interp(t, [0.0, 1.0, 3.0], [2.0, 2.0, -6.0])
    free = (t < 0.25) | ((t > 1.5) & (t < t3))
    ref = np.where(free, 1e-3 * 3.0 * uu, 0.0)
    keep = np.min(np.abs(t[:, None] - np.array([0.25, 1.5, t3])[None, :]), axis=1) > 1e-6
    errs.append(_check(be, 'capacitor on a clamped integrator', i[keep], ref[keep], scale=6e-3))
    # a tracking rate limiter across a capacitor: refused, named
    c = P.Circuit('a7')
    _dc(c, 'Vu', 'u', 1.0)
    c.RateLimiter('R', 'v(u)', rise=10.0, fall=10.0)
    c.E('Eo', 'o', '0', 'R.y0')
    c.C('Co', 'o', '0', 1e-3)
    try:
        run(c, 1.0, 1.0, 4)
        raise AssertionError('%s: a tracking rate limiter in a capacitor loop was accepted' % be)
    except P.SingularConfigError as err:
        assert 'R.x0' in str(err) and 'tracking rate limiter' in str(err), (be, str(err))
    print('[PASS] %s: adversarial: entry / capture at a source step, rates 1e-9 / 1e9 / 1e12, tracking loop and chain, '
          'loop of gain 1 refused, capacitor on a clamped integrator, tracking rate limiter in a capacitor loop '
          'refused (%.1e)' % (be, finite_max(errs)))


def main():
    res = {}
    for be in BACKENDS:
        res[be] = [integrator_limits(be), rate_limiter_ramp(be), rate_limiter_sine(be), reset_coincident(be)]
        periodic_chains(be)
        energy_and_kinds(be)
        validation(be)
        adversarial(be)
    for k, (name, expr) in enumerate((('clamp', 'I.y0'), ('ramp', 'R.y0'), ('sine', 'R.y0'), ('reset', 'I.y0'))):
        rp, rc = res['python'][k], res['cpp'][k]
        _check('both', name, rc.samples(expr)[1], rp.samples(expr)[1], scale=max(1.0, np.max(np.abs(rp.samples(expr)[1]))))
        mp_, mc_ = _modes(rp, expr[0]), _modes(rc, expr[0])
        assert [(o, n) for _, o, n in mp_] == [(o, n) for _, o, n in mc_], (name, mp_, mc_)
        assert max([abs(a[0] - b[0]) for a, b in zip(mp_, mc_)] or [0.0]) <= 1e-12, (name, mp_, mc_)
    print('[PASS] dual backend: samples and mode-change instants agree')
    print('ALL SEGMENT BLOCK TESTS PASSED.')


if __name__ == '__main__':
    main()
