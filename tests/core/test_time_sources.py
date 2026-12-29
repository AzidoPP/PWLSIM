"""Time-varying sources inside the exact engine.

A time-varying V / I source (or a Carrier signal) is d + c . w with generator states w (kind 'G', after the block
states, w' = S w, re-anchored from the closed form at knots and period boundaries).  References: closed forms, or
40-digit mpmath integrals / exponentials of independently written source formulas (never the engine's own law code);
tolerance 1e-12 relative to the waveform scale unless stated.

  - sine into RC: waveform, exact average / rms / integral / peak, and the periodic steady state (H = 1/(1 + jwRC)); a
    source period 2/3 T (nper auto = 2), an explicit nper not a multiple, incommensurate (QuasiPeriodicError) and snap;
  - damped sine (with delay and phase) into a series RLC (40-digit matrix exponential);
  - SPICE EXP into RC, PWL (corners and a step) into RC, a periodic pulse current into RC (mpmath integrals);
  - capacitor directly across a sine source (i_C = C dv/dt from the constraint with generator columns; start jump);
  - capacitor across a stepping square-wave source: the step's impulsive redistribution 1/2 C dV^2 is reported;
  - comparator against a triangle carrier (crossing times t = D T / 2 and T - D T / 2), trailing-edge PWM with a
    sawtooth carrier (t_on at the carrier's reset step = a jump crossing, t_off = T (v_c - low) / (high - low));
  - a step of a sensed source without a configuration change fires its trigger at the step, also delayed;
  - a switched RL with a PWL input whose corner lies inside a switching interval and whose step coincides with a
    gate edge; its exact monodromy; a sine input at the commensurate ratio 3/2 (nper auto 3) in steady state;
  - half-wave rectifier (ideal diode) with RC filter fed by a sine: steady state, turn-off at tan(wt) = -wRC,
    turn-on by root finding, average, peak, conduction angle;
  - aperiodic sources in steady state: refused, held (aperiodic='hold'), settled one-shot laws accepted; idle
    sources held at t = 0; autonomous orbits refuse periodic sources;
  - 1e6-period sine run: phase error at the end vs closed form;
  - set() of a law with the same structure does not rebuild; another frequency does;
  - Tabulated (order 1 and 3) with its stated error; AM; pulse / square / sawtooth / triangle / steps / piecewise
    polynomial values against their formulas;
  - a run from the start of an orbit whose source by its law has not begun there: refused with the source's name, by every
    call that takes the state; from the end of the orbit, or whole periods later, it stays on the orbit;
  - refusals (symmetry, read-only generator states).

usage: python -B -m tests.core.test_time_sources"""
from __future__ import annotations

from tests.support.numeric import finite_max
import math
import os
import sys
import warnings

import numpy as np
import mpmath as mp


import pwlsim as P  # noqa: E402

mp.mp.dps = 40


def _check(what, got, ref, scale=None, rtol=1e-12):
    got, ref = np.asarray(got, float), np.asarray(ref, float)
    sc = np.max(np.abs(ref)) if scale is None else scale
    err = float(np.max(np.abs(got - ref))) / sc
    assert err <= rtol, (what, err, got, ref)
    return err


# ------------------------------------------------------------------ independent source formulas (SPICE definitions)
def f_sin(t, vo, va, f, td=0.0, th=0.0, ph=0.0):
    t = mp.mpf(t)
    if t < td:
        return mp.mpf(vo)
    return vo + va * mp.e ** (-(t - td) * th) * mp.sin(2 * mp.pi * f * (t - td) + mp.radians(ph))


def f_pwl(t, ts, vs):
    t = mp.mpf(t)
    if t < ts[0]:
        return mp.mpf(vs[0])
    for k in range(len(ts) - 1, -1, -1):
        if t >= ts[k]:
            if k + 1 < len(ts) and ts[k + 1] > ts[k]:
                return vs[k] + (vs[k + 1] - vs[k]) * (t - ts[k]) / (ts[k + 1] - ts[k])
            return mp.mpf(vs[k])
    return mp.mpf(vs[-1])


def f_exp(t, v1, v2, td1, tau1, td2, tau2):
    t = mp.mpf(t)
    if t < td1:
        return mp.mpf(v1)
    v = v1 + (v2 - v1) * (1 - mp.e ** (-(t - td1) / tau1))
    if t >= td2:
        v += (v1 - v2) * (1 - mp.e ** (-(t - td2) / tau2))
    return v


def f_pulse(t, v1, v2, td, tr, tf, pw, per):
    t = mp.mpf(t)
    if t < td:
        return mp.mpf(v1)
    r = (t - td) % per if per else t - td
    if r < tr:
        return v1 + (v2 - v1) * r / tr
    if r < tr + pw:
        return mp.mpf(v2)
    if r < tr + pw + tf:
        return v2 + (v1 - v2) * (r - tr - pw) / tf
    return mp.mpf(v1)


def first_order(u, tau, k, v0, t, breaks=()):
    """x(t) of x' = -x / tau + k u(s), x(0) = v0 (mpmath, breakpoints of u)"""
    t = mp.mpf(t)
    pts = [mp.mpf(0)] + sorted(mp.mpf(b) for b in breaks if 0 < b < t) + [t]
    acc = mp.mpf(0)
    for a, b in zip(pts[:-1], pts[1:]):
        acc += mp.quad(lambda s: mp.e ** (-(t - s) / tau) * u(s), [a, b])
    return v0 * mp.e ** (-t / tau) + k * acc


def _rc(value, R=1e3, C=1e-6, T=None, steps=200):
    ck = P.Circuit('rc')
    ck.V('V1', 'a', '0', value)
    ck.R('R1', 'a', 'b', R)
    ck.C('C1', 'b', '0', C)
    return ck, P.Simulator(ck, T, steps=steps)


# ====================================================================================================================
def sine_rc():
    R, C, A, f, off, ph = 1e3, 1e-6, 2.0, 50.0, 0.5, 30.0
    T = 1.0 / f
    ck, sim = _rc(P.Sine(A, f, offset=off, phase=ph), R, C, T)
    assert sim.state_kinds == ('C', 'G', 'G') and sim.state_names == ['C1.v', 'V1.w0', 'V1.w1'], sim.state_names
    r = sim.transient(3 * T, nsamp=40)
    tau = R * C
    u = lambda s: f_sin(s, off, A, f, 0.0, 0.0, ph)
    ts, ys = r.samples('C1.v')
    ref = [first_order(u, tau, 1 / tau, 0.0, t, [k * T / 2 for k in range(7)]) for t in ts[::5]]
    e1 = _check('sine RC samples', ys[::5], ref, scale=A)
    span = 3 * T
    vC = lambda s: first_order(u, tau, 1 / tau, 0.0, s)
    avg_ref = mp.quad(vC, mp.linspace(0, span, 7)) / span
    e2 = _check('avg C1.v', [r.avg('C1.v')], [avg_ref], scale=A)
    e3 = _check('rms V1.v', [r.rms('V1.v')], [math.sqrt(off ** 2 + A ** 2 / 2)])
    iR = lambda s: (u(s) - vC(s)) / R
    e4 = _check('integral R1.i', [r.integral('R1.i')], [mp.quad(iR, mp.linspace(0, span, 13))],
                scale=A / R * span)
    # peak of v_C over the last period: root of v_C' = (u - v_C) / tau
    vmax = r.peak('C1.v')['max']
    tg = ts[int(np.argmax(ys))]
    tpk = mp.findroot(lambda s: u(s) - vC(s), tg)
    e5 = _check('peak max', [vmax], [vC(tpk)], scale=A)
    print('[PASS] sine into RC: waveform %.1e, avg %.1e, rms %.1e, integral %.1e, peak %.1e (rel.)'
          % (e1, e2, e3, e4, e5))


def sine_rc_steady():
    R, C, A, f, off, ph = 1e3, 1e-6, 2.0, 50.0, 0.5, 30.0
    tau = R * C
    w = 2 * math.pi * f
    H = 1.0 / (1.0 + 1j * w * tau)
    v0 = off + A * abs(H) * math.sin(math.radians(ph) + np.angle(H))
    for ratio, nper_ref in ((1.0, 1), (1.5, 2)):
        ck, sim = _rc(P.Sine(A, f, offset=off, phase=ph), R, C, ratio / f)
        r = sim.steady_state(tol=1e-12)
        assert r.info['nper_auto'] == nper_ref and abs(r.info['orbit_period'] - nper_ref * ratio / f) < 1e-15, r.info
        _check('steady v(0)', [r.x0[0]], [v0], scale=A)
        _check('steady avg', [r.avg('C1.v')], [off], scale=A)
    try:
        sim.steady_state(nper=3)
        raise AssertionError('nper=3 accepted for a 2/3 source ratio')
    except P.InputError as err:
        assert 'not a multiple' in str(err), err
    r4 = sim.steady_state(nper=4, tol=1e-12)
    _check('steady nper 4', [r4.x0[0]], [v0], scale=A)
    # incommensurate: T = sqrt(2) / f
    ck, sim = _rc(P.Sine(A, f, offset=off, phase=ph), R, C, math.sqrt(2) / f)
    try:
        sim.steady_state()
        raise AssertionError('incommensurate accepted')
    except P.QuasiPeriodicError as err:
        assert err.ratios and 'quasi-periodic' in str(err), err
    r = sim.steady_state(snap={'rtol': 1e-3, 'q_max': 100}, tol=1e-12)
    sn = r.info['snapped_sources'][0]
    p_, q_ = map(int, r.info['source_ratios'][0][2].split('/'))
    assert abs(sn[2] - math.sqrt(2) / f * p_ / q_) < 1e-15 and sn[3] <= 1e-3, r.info
    fs = 1.0 / sn[2]
    Hs = 1.0 / (1.0 + 1j * 2 * math.pi * fs * tau)
    _check('snapped v(0)', [r.x0[0]], [off + A * abs(Hs) * math.sin(math.radians(ph) + np.angle(Hs))], scale=A)
    assert abs(ck['V1'].p['law'].gens[0].f - f) == 0.0, 'snap must not change the circuit'
    print('[PASS] steady state with a sine: nper auto 1 / 2 (source period 2/3 T), nper=3 refused, nper=4 ok, '
          'incommensurate refused, snapped to %s (%.1e)' % (r.info['source_ratios'][0][2], sn[3]))


def square_rc_steady():
    # a source step exactly at the orbit boundary: the generators end every run at their right limit (D1 d), so the
    # period residual of the anchored states is 0; closed form v(0) = V a / (1 + a), a = e^{-T / (2 tau)}
    T, tau, V = 1e-3, 0.4e-3, 5.0
    ck, sim = _rc(P.Square(0.0, V, T), 400.0, 1e-6, T)
    r = sim.steady_state(tol=1e-12)
    a = math.exp(-T / (2 * tau))
    e = _check('square steady', [r.x0[0]], [V * a / (1 + a)], scale=V)
    assert r.info['iterations'] <= 3, r.info
    print('[PASS] square wave into RC, steady state with the step at the orbit boundary: %.1e (%d iterations)'
          % (e, r.info['iterations']))


def delayed_square_steady():
    # a delayed periodic law in a steady state is its established repeating waveform (the delay only fixes its phase):
    # Square(delay = 0.3 T) rises at 0.3 T + k T, the orbit starting at 0 is in the low phase, v(0) = v(rise)
    # e^{0.3 T / tau} with v(rise) = V a / (1 + a) of the undelayed square; the element keeps its own law afterwards
    T, tau, V = 1e-3, 0.4e-3, 5.0
    ck, sim = _rc(P.Square(0.0, V, T, delay=0.3 * T), 400.0, 1e-6, T)
    law = ck.elements[0].p['law']
    r = sim.steady_state(tol=1e-12)
    a = math.exp(-T / (2 * tau))
    e = _check('delayed square steady', [r.x0[0]], [V * a / (1 + a) * math.exp(0.3 * T / tau)], scale=V)
    assert ck.elements[0].p['law'] is law
    print('[PASS] delayed square wave into RC, steady state of the phased law: %.1e' % e)


def damped_rlc():
    R, L, C, A, f, td, th, ph = 2.0, 1e-3, 10e-6, 1.5, 2e3, 1e-4, 800.0, 40.0
    ck = P.Circuit('rlc')
    ck.V('V1', 'a', '0', P.Sine(A, f, phase=ph, delay=td, damping=th))
    ck.R('R1', 'a', 'b', R)
    ck.L('L1', 'b', 'c', L)
    ck.C('C1', 'c', '0', C)
    sim = P.Simulator(ck, 1e-3)
    r = sim.transient(2e-3, nsamp=20)
    w = 2 * mp.pi * f
    M = mp.matrix([[-R / L, -1 / L, 1 / L, 0], [1 / C, 0, 0, 0], [0, 0, -th, w], [0, 0, -w, -th]])
    z0 = mp.matrix([0, 0, A * mp.sin(mp.radians(ph)), A * mp.cos(mp.radians(ph))])
    ts, ys = r.samples('C1.v')
    ref = [(mp.expm(M * (t - td)) * z0)[1] if t >= td else 0 for t in ts]
    e = _check('damped RLC', ys, ref, scale=float(finite_max(abs(x) for x in ref)))
    print('[PASS] damped sine (delay, phase) into series RLC: %.1e' % e)


def exp_rc():
    v1, v2, td1, tau1, td2, tau2 = -1.0, 2.0, 1e-3, 0.5e-3, 3e-3, 1e-3
    ck, sim = _rc(P.Exp(v1, v2, td1, tau1, td2, tau2), 1e3, 1e-6, 1e-3)
    r = sim.transient(6e-3, x0={'C1.v': v1}, nsamp=10)
    u = lambda s: f_exp(s, v1, v2, td1, tau1, td2, tau2)
    ts, ys = r.samples('C1.v')
    ref = [first_order(u, 1e-3, 1e3, v1, t, [td1, td2]) for t in ts]
    e = _check('EXP RC', ys, ref, scale=2.0)
    vs = r.samples('V1.v')[1]
    e2 = _check('EXP value', vs, [u(t) for t in ts], scale=2.0)
    print('[PASS] SPICE EXP into RC: %.1e (source value %.1e)' % (e, e2))


def pwl_rc():
    tp, vp = [0.0, 1e-3, 1e-3, 2.5e-3, 4e-3], [0.0, 1.0, 0.5, 2.0, 2.0]
    ck, sim = _rc(P.PWL(tp, vp), 1e3, 1e-6, 1e-3)
    r = sim.transient(5e-3, nsamp=10)
    u = lambda s: f_pwl(s, tp, vp)
    ts, ys = r.samples('C1.v')
    ref = [first_order(u, 1e-3, 1e3, 0.0, t, tp) for t in ts]
    e = _check('PWL RC', ys, ref, scale=2.0)
    print('[PASS] PWL (two corners, a step) into RC: %.1e' % e)


def pulse_current():
    v1, v2, td, tr, tf, pw, per = 0.0, 1e-3, 1e-4, 1e-4, 2e-4, 3e-4, 1e-3
    R, C = 1e3, 1e-6
    ck = P.Circuit('ic')
    ck.I('I1', '0', 'a', P.Pulse(v1, v2, td, tr, tf, pw, per))
    ck.R('R1', 'a', '0', R)
    ck.C('C1', 'a', '0', C)
    sim = P.Simulator(ck, per)
    r = sim.transient(3 * per, nsamp=10)
    u = lambda s: f_pulse(s, v1, v2, td, tr, tf, pw, per)
    brk = [k * per + d for k in range(4) for d in (td, td + tr, td + tr + pw, td + tr + pw + tf)]
    ts, ys = r.samples('C1.v')
    ref = [first_order(u, R * C, 1 / C, 0.0, t, brk) for t in ts]
    e = _check('pulse current RC', ys, ref, scale=1.0)
    _check('pulse I1.i', r.samples('I1.i')[1], [u(t) for t in ts], scale=v2)
    print('[PASS] periodic pulse current (rise, width, fall) into RC: %.1e' % e)


def cap_across_sine():
    A, f, ph, C, R = 1.0, 1e3, 30.0, 1e-6, 100.0
    ck = P.Circuit('cs')
    ck.V('V1', 'a', '0', P.Sine(A, f, phase=ph))
    ck.C('C1', 'a', '0', C)
    ck.R('R1', 'a', '0', R)
    sim = P.Simulator(ck, 1.0 / f)
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        r = sim.transient(2.0 / f, nsamp=16)
    assert r.info['start_jumps'] and any('start state' in str(x.message) for x in wl), r.info
    _check('start jump', [r.x0[0]], [A * math.sin(math.radians(ph))])
    w = 2 * math.pi * f
    ts, ic = r.samples('C1.i')
    e = _check('i_C = C dv/dt', ic, [C * A * w * math.cos(w * t + math.radians(ph)) for t in ts],
               scale=C * A * w)
    iv = r.samples('V1.i')[1]
    e2 = _check('source current', iv, [-(C * A * w * math.cos(w * t + math.radians(ph)) +
                                              A * math.sin(w * t + math.radians(ph)) / R) for t in ts],
                scale=A / R + C * A * w)
    print('[PASS] capacitor across a sine source: i_C = C dv/dt %.1e, source current %.1e, start jump to '
          'A sin(phi)' % (e, e2))


def cap_step():
    C, R, T = 1e-6, 1e3, 1e-3
    ck = P.Circuit('cstep')
    ck.V('V1', 'a', '0', P.Square(0.0, 1.0, T))
    ck.C('C1', 'a', '0', C)
    ck.R('R1', 'a', '0', R)
    sim = P.Simulator(ck, T)
    r = sim.transient(2 * T, x0={'C1.v': 1.0}, nsamp=8)
    sj = r.info['source_jumps']
    assert [round(t / T, 9) for t, _ in sj] == [0.5, 1.0, 1.5], sj
    _check('jump energy', [e_ for _, e_ in sj], [0.5 * C] * 3)
    ts, ys = r.samples('C1.v')
    _check('C follows', ys, [1.0 if (t % T) < T / 2 else 0.0 for t in ts])
    print('[PASS] capacitor across a stepping source: 3 jumps of 1/2 C dV^2 reported')


def _events(r, gate):
    out = []
    for ev in r.events:
        for nm, a, b in ev['changes']:
            if nm == 'gate:' + gate:
                out.append((ev['t'], b))
    return out


def _switched_load(ck):
    ck.V('Vs', 's', '0', 1.0)
    ck.R('Rs', 's', 'x', 1e3)
    ck.SW('S1', 'x', '0', 1.0, 1e6, gate='g')


def comparator_triangle():
    T, D = 1e-4, 0.3
    ck = P.Circuit('pwm')
    ck.Carrier('car', P.Triangle(0.0, 1.0, T))
    ck.V('Vc', 'c', '0', D)
    ck.R('Rc', 'c', '0', 1e3)
    _switched_load(ck)
    sim = P.Simulator(ck, T, gates={'g': 0})
    sim.add_trigger('on', 'car - v(c)', 'g', 1, direction=-1)
    sim.add_trigger('off', 'car - v(c)', 'g', 0, direction=1)
    r = sim.transient(3 * T, nsamp=20)
    ev = _events(r, 'g')
    ref = []
    for k in range(3):
        ref += [(k * T + T - D * T / 2, 1), ((k + 1) * T + D * T / 2, 0)]
    ref = [x for x in ref if x[0] < 3 * T]
    assert [v for _, v in ev] == [v for _, v in ref], (ev, ref)
    e = _check('crossing times', [t for t, _ in ev], [t for t, _ in ref], scale=T, rtol=1e-10)   # event location: bisect_rtol 1e-10
    car = r.samples('car')
    _check('carrier values', car[1], [2 * (t % T) / T if (t % T) < T / 2 else 2 - 2 * (t % T) / T
                                         for t in car[0]])
    print('[PASS] comparator vs triangle carrier: %d crossings at D T / 2, T - D T / 2 (%.1e T)'
          % (len(ev), e))


def sawtooth_pwm():
    T, D = 1e-4, 0.3
    ck = P.Circuit('saw')
    ck.Carrier('car', P.Sawtooth(0.0, 1.0, T))
    ck.V('Vc', 'c', '0', D)
    ck.R('Rc', 'c', '0', 1e3)
    _switched_load(ck)
    sim = P.Simulator(ck, T, gates={'g': 0})
    sim.add_trigger('on', 'car - v(c)', 'g', 1, direction=-1)      # the carrier's reset step (a jump crossing)
    sim.add_trigger('off', 'car - v(c)', 'g', 0, direction=1)
    r = sim.transient(3.5 * T, x0=None, nsamp=20)
    ev = _events(r, 'g')
    ref = [(k * T, 1) for k in range(1, 4)]
    ref = sorted(ref + [(k * T + D * T, 0) for k in range(1, 4)])
    assert [v for _, v in ev] == [v for _, v in ref], (ev, ref)
    e = _check('trailing edge', [t for t, _ in ev], [t for t, _ in ref], scale=T, rtol=1e-10)   # event location: bisect_rtol 1e-10
    print('[PASS] trailing-edge PWM, sawtooth carrier: on at the reset step (jump crossing), off at '
          'T (v_c - low) / (high - low) (%.1e T)' % e)


def step_sensed():
    for delay in (0.0, 2e-4):
        ck = P.Circuit('step')
        ck.V('V1', 'a', '0', P.Steps([1e-3], [1.0], initial=-1.0))
        ck.R('Ra', 'a', '0', 1e3)
        _switched_load(ck)
        sim = P.Simulator(ck, 1e-3, gates={'g': 0})
        sim.add_trigger('t', 'v(a)', 'g', 1, direction=1, delay=delay)
        r = sim.transient(2e-3, nsamp=10)
        ev = _events(r, 'g')
        assert len(ev) == 1 and ev[0][1] == 1 and abs(ev[0][0] - (1e-3 + delay)) <= 1e-18, (delay, ev)
    print('[PASS] a step of a sensed source without a configuration change fires its trigger at the step '
          '(zero delay and delayed)')


def _rl_switch(value, T):
    ck = P.Circuit('rl')
    ck.V('V1', 'a', '0', value)
    ck.SW('S1', 'a', 'b', 0.1, 1e4, gate='g')
    ck.L('L1', 'b', '0', 1e-3)
    ck.R('R1', 'b', '0', 50.0)
    return ck, P.Simulator(ck, T, gates=P.pwm(T, 0.5, hi='g', lo=None))


def _rl_reference(u, T, t1, i0, brk):
    """i_L of the switched RL: i' = -a i + b u, (a, b) by the switch state (on in [kT, kT + T/2))"""
    L, R1 = mp.mpf('1e-3'), mp.mpf(50)
    pts = sorted(set([mp.mpf(0), mp.mpf(t1)] + [mp.mpf(k * T / 2) for k in range(int(2 * t1 / T) + 1)] +
                     [mp.mpf(b) for b in brk if 0 < b < t1]))
    i = mp.mpf(i0)
    a_prod = mp.mpf(1)
    for ta, tb in zip(pts[:-1], pts[1:]):
        if tb > t1:
            break
        on = int(mp.floor(2 * ((ta + tb) / 2) / T)) % 2 == 0
        Rs = mp.mpf('0.1') if on else mp.mpf('1e4')
        g = 1 / Rs + 1 / R1
        a, b = 1 / (L * Rs * g), 1 / (L * Rs * g)
        # i' = (v_b) / L, v_b = (u / Rs - i) / g  ->  i' = -i / (L g) + u / (L Rs g)
        a = 1 / (L * g)
        e = mp.e ** (-a * (tb - ta))
        i = e * i + b * mp.quad(lambda s: mp.e ** (-a * (tb - s)) * u(s), [ta, tb])
        a_prod *= e
    return i, a_prod


def rl_pwl_switch():
    T = 1e-3
    tp, vp = [0.0, 0.25e-3, 0.5e-3, 0.5e-3, 1.6e-3], [0.0, 2.0, 1.0, -1.0, 3.0]
    ck, sim = _rl_switch(P.PWL(tp, vp), T)
    r = sim.transient(2 * T, nsamp=10)
    u = lambda s: f_pwl(s, tp, vp)
    ts, ys = r.samples('L1.i')
    ref = [_rl_reference(u, T, t, 0.0, tp)[0] for t in ts[1:]]
    e = _check('RL PWL', ys[1:], ref, scale=float(finite_max(abs(x) for x in ref)))
    # monodromy of the physical state over [0, 2T]: product of the piece exponentials (linear circuit)
    x, J, _ = sim.period_map(r.x0, jac=True)
    _, aprod = _rl_reference(u, T, T, 0.0, tp)
    e2 = _check('monodromy', [J[0, 0]], [aprod], scale=1.0)     # the monodromy's natural scale is O(1)
    assert np.all(J[1:, :] == 0.0) and np.all(J[:, 1:] == 0.0), J
    print('[PASS] switched RL, PWL corner inside an on-interval and a step at the gate edge: %.1e; exact '
          'monodromy %.1e, generator rows / columns 0' % (e, e2))


def rl_sine_commensurate():
    T = 1e-3
    fs = 1.0 / (1.5 * T)
    ck, sim = _rl_switch(P.Sine(2.0, fs, offset=1.0, phase=10.0), T)
    r = sim.steady_state(tol=1e-12)
    assert r.info['nper_auto'] == 3, r.info
    u = lambda s: f_sin(s, 1.0, 2.0, fs, 0.0, 0.0, 10.0)
    b, a = _rl_reference(u, T, 3 * T, 0.0, [k * 1.5 * T for k in range(3)])
    e = _check('RL sine steady', [r.x0[0]], [b / (1 - a)], scale=abs(float(b)))
    print('[PASS] switching stage with a sine at source period 3/2 T: nper auto 3, x0 %.1e' % e)


def rectifier_rc():
    A, f, R, C = 10.0, 50.0, 1e3, 10e-6
    T = 1.0 / f
    ck = P.Circuit('rect')
    ck.V('V1', 'a', '0', P.Sine(A, f))
    ck.D('D1', 'a', 'b', 0.0, 0.0, P.INF)
    ck.C('C1', 'b', '0', C)
    ck.R('R1', 'b', '0', R)
    sim = P.Simulator(ck, T)
    r = sim.steady_state(tol=1e-12)
    w = 2 * mp.pi * f
    tau = R * C
    t_off = (mp.pi - mp.atan(w * tau)) / w
    v_off = A * mp.sin(w * t_off)
    t_on = mp.findroot(lambda t: A * mp.sin(w * t) - v_off * mp.e ** (-(t + T - t_off) / tau), (mp.mpf(0), T / 4),
                       solver='anderson')
    v0 = v_off * mp.e ** (-(T - t_off) / tau)
    _check('rect v(0)', [r.x0[0]], [v0], scale=A, rtol=1e-11)
    ev = [e_['t'] for e_ in r.events if any(c[0] == 'D1' for c in e_['changes'])]
    e1 = _check('on / off times', sorted(ev), [t_on, t_off], scale=T, rtol=1e-10)
    def vC(t):
        if t < t_on:
            return v_off * mp.e ** (-(t + T - t_off) / tau)
        if t < t_off:
            return A * mp.sin(w * t)
        return v_off * mp.e ** (-(t - t_off) / tau)
    avg_ref = mp.quad(vC, [0, t_on, t_off, T]) / T
    e2 = _check('rect avg', [r.avg('C1.v')], [avg_ref], scale=A, rtol=1e-11)
    e3 = _check('rect peak', [r.peak('C1.v')['max']], [A], rtol=1e-11)
    cond = float(w * (t_off - t_on) * 180 / mp.pi)
    print('[PASS] half-wave rectifier + RC (ideal diode) fed by a sine, steady state: on / off times %.1e T, '
          'avg %.6f V (%.1e), peak %.1e, conduction angle %.4f deg' % (e1, r.avg('C1.v'), e2, e3, cond))


def aperiodic():
    tp, vp = [0.0, 1e-3], [0.0, 1.0]
    ck, sim = _rc(P.PWL(tp, vp), 1e3, 1e-6, 1e-3)
    try:
        sim.steady_state()
        raise AssertionError('aperiodic accepted')
    except P.InputError as err:
        assert 'aperiodic' in str(err), err
    r = sim.steady_state(aperiodic='hold', tol=1e-12)
    assert r.info['held_sources'] == [('V1', 'aperiodic', 0.0)], r.info
    _check('held at 0', [r.x0[0]], [0.0], scale=1.0)
    r = sim.steady_state(origin=2e-3, tol=1e-12)              # settled one-shot law: constant from 2 ms on
    assert r.info['held_sources'] == [('V1', 'settled', 2e-3)], r.info
    _check('settled', [r.x0[0]], [1.0])
    ck, sim = _rc(P.Sine(2.0, 1e3, offset=0.5, phase=30.0, idle_in_steady_state=True), 1e3, 1e-6, 1e-3)
    r = sim.steady_state(tol=1e-12)
    _check('idle held', [r.x0[0]], [0.5 + 2.0 * math.sin(math.radians(30.0))])
    assert r.info['held_sources'][0][1] == 'idle_in_steady_state', r.info
    # the hold is undone after the solve: a transient sees the running source again
    rt = sim.transient(1e-3, x0={'C1.v': 0.0})
    assert abs(rt.value('V1.v', 'end') - (0.5 + 2.0 * math.sin(2 * math.pi + math.radians(30.0)))) < 1e-12
    ck, sim = _rc(P.Sine(2.0, 1e3), 1e3, 1e-6, 1e-3)
    try:
        sim.steady_state_autonomous(0)
        raise AssertionError('autonomous with a periodic source accepted')
    except P.InputError as err:
        assert 'time base' in str(err), err
    print('[PASS] aperiodic source refused / held / settled accepted, idle source held at t = 0, autonomous '
          'orbit refuses a periodic source')


def long_phase():
    f, A = 50.0, 1.0
    N = 1000000
    ck, sim = _rc(P.Sine(A, f, phase=17.0), 1e3, 1e-6, 1.0 / f, steps=8)
    t1 = N / f
    out = sim.transient(t1, record=False)
    t_end = out['t']
    th = 2 * mp.pi * f * mp.mpf(t_end) + mp.radians(17)
    # the capacitor after N periods (transient decayed): A |H| sin(theta + angle H); its error is A |H| times the phase
    # error of the propagated generator inside the last period (the generator's end state itself is the closed form)
    wt = 2 * math.pi * f * 1e-3
    Hm, Ha = 1 / math.hypot(1, wt), -math.atan(wt)
    ref = A * Hm * mp.sin(th + Ha)
    err = abs(out['x'][0] - float(ref)) / (A * Hm)
    assert err <= 1e-12 and abs(t_end - t1) == 0.0, (err, t_end)
    print('[PASS] %d-period sine run: capacitor at the end vs closed form %.1e (phase error in rad)' % (N, err))


def set_no_rebuild():
    ck, sim = _rc(P.Sine(2.0, 1e3), 1e3, 1e-6, 1e-3)
    r1 = sim.transient(1e-3)
    v = ck.version
    ck.set('V1', P.Sine(3.0, 1e3, offset=0.25, phase=45.0, delay=1e-4))
    assert ck.version == v, 'same structure must not rebuild'
    r2 = sim.transient(2e-3)
    u = lambda s: f_sin(s, 0.25, 3.0, 1e3, 1e-4, 0.0, 45.0)
    ts, ys = r2.samples('C1.v')
    _check('after set', ys[::20], [first_order(u, 1e-3, 1e3, 0.0, t, [1e-4]) for t in ts[::20]], scale=3.0)
    ck.set('V1', P.Sine(3.0, 2e3))
    assert ck.version != v, 'another frequency is a structural change'
    r3 = sim.transient(1e-3)
    _check('after rebuild', [r3.value('V1.v', 'end')], [0.0], scale=3.0)
    print('[PASS] set() of a law with the same structure keeps the compiled network; a new frequency rebuilds')


def change_source_structure():
    c = P.Circuit()
    c.V("v", "x", 0, P.Sine(2., 1.))
    c.R("r", "x", 0, 1.)
    sim = P.Simulator(c, 1.)
    for value, expected in ((P.Sine(2., 1.), 2.), (3., 3.), (P.Sine(4., 1.), 4.)):
        c.set("v", value)
        result = sim.transient(.25)
        np.testing.assert_allclose(result.value("r.i", "end"), expected, rtol=1e-12)
    print("[PASS] source generator removal and restoration")


def tabulated():
    g = lambda t: math.exp(-((t - 2e-3) / 5e-4) ** 2)
    gm = lambda t: mp.e ** (-((t - mp.mpf('2e-3')) / mp.mpf('5e-4')) ** 2)
    for order in (1, 3):
        law = P.Tabulated(g, 0.0, 5e-3, rtol=1e-6, order=order)
        info = law.info['tabulation_error']
        assert info['max_sampled_error'] <= 1e-6 and info['order'] == order, info
        ck, sim = _rc(law, 1e3, 1e-6, 1e-3)
        r = sim.transient(5e-3, nsamp=10)
        ts, ys = r.samples('C1.v')
        ref = [first_order(gm, 1e-3, 1e3, 0.0, t, [2e-3]) for t in ts]
        err = float(finite_max(abs(a - b) for a, b in zip(ys, ref)))
        assert err <= 2e-6, (order, err, info)
        print('[PASS] Tabulated order %d: %d segments, sampled error %.1e, RC response error %.1e (<= 2 rtol)'
              % (order, info['segments'], info['max_sampled_error'], err))
    law = P.Tabulated(lambda t: math.sin(2 * math.pi * t / 1e-3) ** 2, period=1e-3, rtol=1e-6, order=1,
                      d2_bound=2 * (2 * math.pi / 1e-3) ** 2)
    gb = law.info['tabulation_error']['guaranteed_bound']
    assert gb <= 1e-6, law.info
    xs = np.linspace(0.0, 3e-3, 3001)
    assert finite_max(abs(law.value(x) - math.sin(2 * math.pi * x / 1e-3) ** 2) for x in xs) <= gb, law.info
    print('[PASS] Tabulated with a second-derivative bound: refined to the guaranteed bound %.1e (periodic)' % gb)


def am_source():
    vo, vmo, vma, fm, fc, td = 0.5, 2.0, 1.8, 2e3, 20e3, 1e-4
    ck = P.Circuit('am')
    ck.V('V1', 'a', '0', P.AM(vo, vmo, vma, fm, fc, td, phase_m=20.0, phase_c=5.0))
    ck.R('R1', 'a', '0', 1.0)
    sim = P.Simulator(ck, 1.0 / fm)
    r = sim.transient(2.0 / fm, nsamp=97)
    ts, ys = r.samples('V1.v')
    ref = [vo + ((vmo + vma * mp.sin(2 * mp.pi * fm * (t - td) + mp.radians(20))) *
                 mp.sin(2 * mp.pi * fc * (t - td) + mp.radians(5)) if t >= td else 0) for t in ts]
    e = _check('AM', ys, ref, scale=vmo + vma)
    print('[PASS] AM (three exact sines): %.1e' % e)


def law_values():
    T = 1e-3
    laws = {
        'pulse': (P.Pulse(-1.0, 2.0, 1e-4, 1e-4, 2e-4, 3e-4, T), lambda t: f_pulse(t, -1, 2, 1e-4, 1e-4, 2e-4, 3e-4, T)),
        'square': (P.Square(0.0, 1.0, T, duty=0.3, delay=5e-5), lambda t: 0 if t < 5e-5 else (1 if ((t - 5e-5) % T) < 0.3 * T else 0)),
        'saw': (P.Sawtooth(-1.0, 1.0, T), lambda t: -1 + 2 * (t % T) / T),
        'tri': (P.Triangle(0.0, 1.0, T, duty=0.25), lambda t: ((t % T) / (0.25 * T)) if (t % T) < 0.25 * T else
                (1 - ((t % T) - 0.25 * T) / (0.75 * T))),
        'steps': (P.Steps([2e-4, 6e-4], [1.0, -2.0], initial=0.5, period=T), lambda t: 0.5 if t < 0 else
                  (-2.0 if (t % T) < 2e-4 or (t % T) >= 6e-4 else 1.0)),
        'ppoly': (P.PiecewisePoly([0.0, 4e-4], [[0.0, 1e3, 2e6, 6e9], [1.0, 0.0]], period=T),
                  lambda t: ((lambda r: 1e3 * r + 1e6 * r ** 2 + 1e9 * r ** 3)(t % T) if (t % T) < 4e-4 else 1.0)),
        'pwl_rep': (P.PWL([0.0, 3e-4, 7e-4], [0.0, 1.0, 1.0], period=T, delay=1e-4),
                    lambda t: 0.0 if t < 1e-4 else f_pwl((t - 1e-4) % T, [0.0, 3e-4, 7e-4], [0.0, 1.0, 1.0])),
    }
    ck = P.Circuit('laws')
    for k, (law, _) in laws.items():
        ck.V('V' + k, k, '0', law)
        ck.R('R' + k, k, '0', 1.0)
    sim = P.Simulator(ck, T)
    r = sim.transient(3 * T, nsamp=113)
    worst = 0.0
    for k, (law, fn) in laws.items():
        ts, ys = r.samples('V%s.v' % k)
        ref = [float(fn(t)) for t in ts]
        e = _check(k, ys, ref, scale=max(1.0, finite_max(abs(x) for x in ref)))
        worst = finite_max(worst, e)
    print('[PASS] pulse / square / sawtooth / triangle / periodic steps / piecewise polynomial / repeated PWL '
          'values: %.1e' % worst)


def user_generators():
    # Generator(S, c, w0): a damped oscillator plus a decaying exponential in a non-canonical basis
    al, w, lam = 300.0, 2 * math.pi * 1e3, -500.0
    B = np.array([[-al, w, 0.0], [-w, -al, 0.0], [0.0, 0.0, lam]])
    Q = np.array([[1.0, 0.3, -0.2], [0.5, 1.0, 0.4], [-0.1, 0.2, 1.0]])
    S = Q @ B @ np.linalg.inv(Q)
    w0, cc = np.array([0.2, -0.7, 1.1]), np.array([1.0, -0.5, 0.25])
    ck, sim = _rc(P.Generator(S, cc, w0, delay=1e-4) + 0.1, 1e3, 1e-6, 1e-3)
    r = sim.transient(2e-3, nsamp=8)
    Sm = mp.matrix(S.tolist())
    u = lambda s: mp.mpf('0.1') + ((mp.matrix([cc.tolist()]) * (mp.expm(Sm * (s - mp.mpf('1e-4'))) *
                                                               mp.matrix(w0.tolist())))[0] if s >= 1e-4 else 0)
    ts, ys = r.samples('V1.v')
    e1 = _check('Generator(S) value', ys, [u(t) for t in ts], scale=1.0)
    ys2 = r.samples('C1.v')[1]
    e2 = _check('Generator(S) RC', ys2[::4], [first_order(u, 1e-3, 1e3, 0.0, t, [1e-4]) for t in ts[::4]],
                scale=1.0)
    # ExpPoly: t e^{-t/tau} (Jordan chain of length 2), and Sine before='phase'
    law = P.ExpPoly([('poly', -2e3, 1)], [1.0, 0.0], [0.0, 1.0]) + P.Sine(1.0, 1e3, phase=30.0, delay=2e-4,
                                                                         before='phase')
    ck, sim = _rc(law, 1e3, 1e-6, 1e-3)
    r = sim.transient(1e-3, nsamp=10)
    ts, ys = r.samples('V1.v')
    ref = [t * math.exp(-2e3 * t) + (0.5 if t < 2e-4 else math.sin(2 * math.pi * 1e3 * (t - 2e-4) + math.pi / 6))
           for t in ts]
    e3 = _check('ExpPoly + Sine before=phase', ys, ref, scale=1.0)
    try:
        P.Generator([[0.0, 1.0], [0.0, 0.0]], [1.0, 0.0], [0.0, 1.0])
        raise AssertionError('defective S accepted')
    except P.InputError:
        pass
    print('[PASS] Generator(S, c, w0) in a non-canonical basis: value %.1e, RC %.1e; ExpPoly t e^(-t/tau) and '
          'Sine before=phase %.1e; defective S refused' % (e1, e2, e3))


def wave_order():
    # Result.wave at an output jump that coincides with a uniform sample: left limit, right limit, sample (a monotone
    # pair: a sample sorted first would show an interpolating reader a crossing half a sample early)
    c = P.Circuit('w')
    c.V('vg', 'g', '0', P.Pulse(0.0, 1.0, 0.0, 0.0, 0.0, 5e-6, 10e-6))
    c.R('r', 'g', '0', 1.0)
    sim = P.Simulator(c, 10e-6)
    r = sim.transient(20e-6, nsamp=2)
    t, y = r.wave('vg.v')
    got = [(round(a * 1e6, 9), b) for a, b in zip(t, y)]
    ref = [(0.0, 1.0), (0.0, 1.0), (5.0, 1.0), (5.0, 0.0), (5.0, 0.0), (10.0, 0.0), (10.0, 1.0), (10.0, 1.0),
           (15.0, 1.0), (15.0, 0.0), (15.0, 0.0), (20.0, 0.0)]
    assert got == ref, got
    print('[PASS] Result.wave keeps an output jump at a sample instant a monotone pair')


def orbit_start_before_a_delay():
    """an orbit repeats its sources from t = 0 on, a run follows their laws: with a delay the two differ until it is over,
    unless the part of the law that the delay leaves out is at rest too"""
    from pwlx.control import transient_steps
    from pwlx.simplis_bridge import PWM, ExportError, pwl_sine_response
    T = 1e-5
    laws = {'sawtooth': (P.Sawtooth(0.0, 1.0, T, delay=.5 * T), 'start'),
            'sine': (P.Sine(1.0, 1 / T, phase=20.0, delay=T / 3, before='phase'), 'start'),
            'long delay': (P.Sawtooth(0.0, 1.0, T, delay=2.5 * T), 'start end'),
            'pulse left out': (P.Pulse(0.0, 1.0, delay=1.5 * T, width=.25 * T, period=T), 'start'),
            'settled step': (P.Steps([.2 * T], [2.0], initial=1.0), 'start'),
            'pulse': (P.Pulse(0.0, 1.0, delay=.5 * T, width=.25 * T, period=T), ''),
            'no delay': (P.Sawtooth(0.0, 1.0, T), ''),
            'phase': (P.Sine(1.0, 1 / T, delay=-T / 3), '')}

    def refused(call, *words):
        try:
            call()
        except P.InputError as e:
            assert all(w in str(e) for w in words), str(e)
            return True
        return False
    for name, (law, waits) in laws.items():
        _, sim = _rc(law, C=1e-8, T=T)
        orbit = sim.steady_state(nsamp=2, origin=.5 * T if name == 'settled step' else 'auto')
        for state, which in ((orbit.start_state, 'start'), (orbit.end_state, 'end'), (orbit.start_state.replace(t=3 * T), '')):
            calls = (lambda: sim.transient(state.t + T, start=state, nsamp=2).x1, lambda: sim.period_map(start=state)[0],
                     lambda: sim.replay(t1=state.t + T, start=state)['x'])
            for call in calls:
                if which in waits.split():
                    assert refused(call, 'the source V1', 'end_state', 't = %.12g s on' % law.gens[0].begins), (name, which)
                else:
                    _check('%s from the %s' % (name, which or 'start, later'), call()[:1], orbit.x1[:1], 1.0, 1e-9)
        assert refused(lambda: transient_steps(sim, [(T, {})], start=orbit)) == ('start' in waits), name
        if name != 'settled step':
            sim.steady_state(start=orbit.start_state, nsamp=2)       # a solve repeats the law
    # a run cut before the delay goes on: its state is not one of an orbit
    _, sim = _rc(laws['sawtooth'][0], C=1e-8, T=T)
    cut = sim.transient(T, start=sim.transient(.2 * T, nsamp=2).end_state, nsamp=2)
    _check('cut before the delay', cut.x1, sim.transient(T, nsamp=2).x1, 1.0, 1e-9)
    # a study of single periods from t = 0
    for law, ok in ((P.Sawtooth(0.0, 1.0, T), True), (laws['sawtooth'][0], False), (P.Sawtooth(0.0, 1.0, 2 * T), False)):
        c, _ = _rc(law, C=1e-8, T=T)
        c.V('Vg', 'g', '0', 1.0)
        c.SW('S1', 'g', 'n', 1.0, P.INF, 'g1')
        c.SW('S2', 'n', '0', 1.0, P.INF, 'g2')
        c.R('Rn', 'n', '0', 1e3)
        mod = PWM(T, .5)
        try:
            pwl_sine_response(P.Simulator(c, T, mod.schedule()[1]), mod, 'v(n)', 10, 1e-3, n_skip=1, n_meas=1)
            assert ok, law
        except ExportError as e:
            assert not ok and 'V1' in str(e), (law, e)
    print('[PASS] the start of an orbit with a delayed source is refused as the start of a run, its end is not')


def refusals():
    ck, sim = _rc(P.Sine(1.0, 1e3), 1e3, 1e-6, 1e-3)
    try:
        sim.set_symmetry()
        raise AssertionError('symmetry accepted')
    except P.SymmetryError:
        pass
    try:
        sim.transient(1e-3, x0={'V1.w0': 1.0})
        raise AssertionError('generator state set')
    except P.InputError as err:
        assert 'read-only' in str(err)
    try:
        P.PWL([0.0, 1.0], [1.0])
        raise AssertionError('bad PWL accepted')
    except P.InputError:
        pass
    try:
        ck.V('Vf', 'q', '0', lambda t: t)
        raise AssertionError('a Python function accepted as a source value')
    except TypeError:
        pass
    w = P.FM(0.0, 1.0, 10e3, 1e3, 2.0, rtol=1e-7)
    assert w.info['tabulation_error']['max_sampled_error'] <= 1e-7 and w.periods() == [1e-3], w.info
    print('[PASS] symmetry refused, generator states read-only, malformed law refused, FM tabulated (period '
          '1 / fm)')


def main():
    sine_rc()
    sine_rc_steady()
    square_rc_steady()
    delayed_square_steady()
    damped_rlc()
    exp_rc()
    pwl_rc()
    pulse_current()
    cap_across_sine()
    cap_step()
    comparator_triangle()
    sawtooth_pwm()
    step_sensed()
    rl_pwl_switch()
    rl_sine_commensurate()
    rectifier_rc()
    aperiodic()
    set_no_rebuild()
    change_source_structure()
    tabulated()
    am_source()
    law_values()
    orbit_start_before_a_delay()
    refusals()
    wave_order()
    user_generators()
    long_phase()
    print('ALL TIME-VARYING SOURCE TESTS PASSED.')


if __name__ == '__main__':
    main()
