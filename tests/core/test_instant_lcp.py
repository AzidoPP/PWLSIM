"""The configuration at an instant from one complementarity solver.

Every class of instant against a closed form (40-digit mpmath where a root or an integral is needed) or an independent
construction:

  - single ideal-diode turn-on (current source into C, ideal clamp: t_on = C vf / I0, then i_D = I0);
  - single turn-off (inductor freewheeling through R and an ideal diode: i = 0 at (L/R) ln(1 + i0 R / vf));
  - simultaneous commutation in a bridge (two diagonal ideal diodes switch together; on / off instants by root finding
    of the closed-form RC decay and sine, both halves of the period);
  - diode + switch at the same instant (ideal buck in DCM against a stiff output: the freewheel diode takes the
    inductor current at the gate edge, turns off at its zero, piecewise-linear closed form);
  - more than 6 diodes at once: a 12-diode six-phase bridge with a resistive load from the all-off start (singular:
    left by a pair flip), commutations at the phase crossings (4 diodes per instant, value ties decided by the first
    derivative), output = max - min - 2 vf exactly, average by quadrature;
  - an ideal-diode loop with an inductor (two diodes in series around L: both turn off together at L i0 / (2 vf));
  - a capacitive loop closed by an ideal diode at the start: the solver enters it with a forward charge impulse (charge
    conserved, v1 - v2 = vf, reported energy = energy balance), the same diode started 'on' with a backward impulse is
    put off (no jump);
  - grazing: an LC tank whose peak touches an ideal clamp exactly (level-2 decision at the start, no conduction for
    three periods, closed-form cosine);
  - a degenerate tie decided by the first derivative (at the threshold, rising: on at once), by the second (above:
    grazing, off), and by the third (C-L-C ladder fed by a current source: value, slope and curvature of the diode
    voltage zero, third derivative positive: on at t = 0, i_D = I0 (1 - cos w t) exactly);
  - an event exactly at a source corner (PWL ramp reaching vf at its corner: continues up -> on at the corner,
    turns down -> stays off);
  - a crossing half an event-time tolerance after another instant (gate edge) where the capped bands of the pair's
    two modes cover different time windows: the instant bands cycle, the arithmetic bound keeps the diode on and its
    own event function turns it off at the closed-form zero;
  - band-gap states: one diode, every state from 1e-16 V to 1e-2 V on both sides of its threshold gives a configuration, the
    physical side from 1e-12 of the circuit's voltage on;
  - a genuinely non-unique configuration (negative-resistance port through a controlled source): reported as
    NonUniqueConfigError with the pair, not guessed.

usage: python -B -m tests.core.test_instant_lcp"""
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
INF = P.INF


def _check(what, got, ref, scale=None, rtol=1e-12):
    got, ref = np.asarray(got, float), np.asarray(ref, float)
    assert got.shape == ref.shape, (what, got, ref)
    sc = np.max(np.abs(ref)) if scale is None else scale
    err = float(np.max(np.abs(got - ref))) / sc if got.size else 0.0
    assert err <= rtol, (what, err, got, ref)
    return err


def _events(r, element):
    """(t, new state) of every change of `element` in the record"""
    out = []
    for e in r.events:
        for c in e['changes']:
            if c[0] == element:
                out.append((e['t'], c[2]))
    return out


def _quiet(fn, *a, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return fn(*a, **kw)


# ------------------------------------------------------------------ single turn-on / turn-off
def single_turn_on():
    I0, C, vf = 1e-3, 1e-6, 0.7
    ck = P.Circuit('on')
    ck.I('I1', '0', 'a', I0)
    ck.C('C1', 'a', '0', C)
    ck.D('D1', 'a', '0', vf, 0.0, INF)
    sim = P.Simulator(ck, 1e-3)
    r = sim.transient(2e-3, nsamp=20)
    ev = _events(r, 'D1')
    e1 = _check('turn-on time', [t for t, _ in ev], [C * vf / I0], scale=1e-3, rtol=1e-10)
    e2 = _check('clamped current', [r.value('D1.i', 'end'), r.value('C1.v', 'end')], [I0, vf], scale=1.0)
    print('[PASS] single turn-on (ideal clamp of a charged C): t_on = C vf / I0 (%.1e), then i_D = I0 (%.1e)'
          % (e1, e2))


def single_turn_off():
    L, R, vf, i0 = 1e-3, 10.0, 0.7, 1.0
    ck = P.Circuit('off')
    ck.L('L1', 'a', '0', L, i0=i0)
    ck.D('D1', '0', 'm', vf, 0.0, INF)
    ck.R('R1', 'm', 'a', R)
    sim = P.Simulator(ck, 1e-3)
    r = sim.transient(1e-3, nsamp=20)
    t_off = float(L / R * mp.log(1 + mp.mpf(i0) * R / vf))
    ev = _events(r, 'D1')
    e1 = _check('turn-off time', [t for t, _ in ev], [t_off], scale=1e-3, rtol=1e-10)
    e2 = _check('current after', [r.value('L1.i', 'end')], [0.0], scale=i0)
    print('[PASS] single turn-off (L freewheeling through R + ideal diode): t = (L/R) ln(1 + i0 R / vf) (%.1e), '
          'i_L = 0 after (cut-set) (%.1e)' % (e1, e2))


# ------------------------------------------------------------------ bridge: simultaneous commutation
def bridge():
    A, f, vf, C, R, v0 = 10.0, 50.0, 0.7, 10e-6, 1e3, 3.0
    T = 1.0 / f
    ck = P.Circuit('bridge')
    ck.V('V1', 'p', 'n', P.Sine(A, f))
    ck.R('Rg', 'n', '0', 1e6)                       # floating source referenced through 1 MOhm
    ck.D('D1', 'p', 'o', vf, 0.0, INF)
    ck.D('D2', 'n', 'o', vf, 0.0, INF)
    ck.D('D3', 'm', 'p', vf, 0.0, INF)
    ck.D('D4', 'm', 'n', vf, 0.0, INF)
    ck.C('C1', 'o', 'm', C, v0=v0)
    ck.R('RL', 'o', 'm', R)
    sim = P.Simulator(ck, T)
    r = sim.transient(T, nsamp=50)
    w = 2 * mp.pi * f
    tau = mp.mpf(R) * C

    # closed form of the four instants: on when |v_s| = 2 vf + v_C (v_C decaying with tau), off when the bridge
    # current C dv/dt + v/R through the conducting pair reaches 0 (tan(w t) = -w tau in each half)
    def decay(vstart, tstart):
        return lambda t: vstart * mp.e ** (-(t - tstart) / tau)
    t1 = mp.findroot(lambda t: A * mp.sin(w * t) - 2 * vf - v0 * mp.e ** (-t / tau), (mp.mpf(0), T / 4),
                     solver='anderson')
    t2 = mp.findroot(lambda t: C * A * w * mp.cos(w * t) + (A * mp.sin(w * t) - 2 * vf) / R, (T / 4, T / 2),
                     solver='anderson')
    v2 = A * mp.sin(w * t2) - 2 * vf
    d2 = decay(v2, t2)
    t3 = mp.findroot(lambda t: -A * mp.sin(w * t) - 2 * vf - d2(t), (T / 2, 3 * T / 4), solver='anderson')
    t4 = mp.findroot(lambda t: -C * A * w * mp.cos(w * t) + (-A * mp.sin(w * t) - 2 * vf) / R, (3 * T / 4, T),
                     solver='anderson')
    ev = {d: _events(r, d) for d in ('D1', 'D2', 'D3', 'D4')}
    # the bottom diodes carry the conduction intervals; the top pair (resting at zero current while the source floats
    # through Rg) swaps at the source zero T / 2 in ONE event, a value tie decided by the source's slope
    got = [ev['D4'][0][0], ev['D4'][1][0], ev['D3'][0][0], ev['D3'][1][0]]
    ref = [t1, t2, t3, t4]
    e1 = _check('bridge instants', got, ref, scale=T, rtol=1e-10)
    swap = [e for e in r.events if {c[0] for c in e['changes']} == {'D1', 'D2'}]
    assert len(swap) == 1 and abs(swap[0]['t'] - T / 2) <= 1e-10 * T, r.events
    assert dict((c[0], c[2]) for c in swap[0]['changes']) == {'D1': 0, 'D2': 1}, swap
    e3 = _check('series pair charge', [r.integral('D1.i') + r.integral('D2.i')],
                [r.integral('D3.i') + r.integral('D4.i')], scale=C * A, rtol=1e-11)
    v4 = -A * mp.sin(w * t4) - 2 * vf
    e2 = _check('bridge end voltage', [r.value('C1.v', 'end')], [v4 * mp.e ** (-(T - t4) / tau)], scale=A,
                rtol=1e-10)
    print('[PASS] bridge rectifier (4 ideal diodes, C || R, floating sine): conduction instants by closed form '
          '(%.1e T), the top pair swaps at the source zero in one event (value tie, slope decides), series charge '
          '(%.1e), end voltage (%.1e)' % (e1, e3, e2))


# ------------------------------------------------------------------ switch + diode at one instant
def switch_and_diode():
    Vin, Vo, vf, L, T, D = 12.0, 5.0, 0.5, 100e-6, 10e-6, 0.4
    ck = P.Circuit('buck')
    ck.V('Vin', 'in', '0', Vin)
    ck.SW('S1', 'in', 'sw', 0.0, INF, gate='g')
    ck.D('D1', '0', 'sw', vf, 0.0, INF)
    ck.L('L1', 'sw', 'o', L)
    ck.V('Vo', 'o', '0', Vo)
    sim = P.Simulator(ck, T, P.pwm(T, D, hi='g', lo=None))
    r = sim.transient(2 * T, nsamp=40)
    ipk = (Vin - Vo) * D * T / L
    tz = D * T + ipk * L / (Vo + vf)
    ev = _events(r, 'D1')
    got = [t for t, _ in ev]
    ref = [D * T, tz, T + D * T, T + tz]
    e1 = _check('diode instants', got, ref, scale=T, rtol=1e-10)
    s_ev = [t for t, _ in _events(r, 'S1')]
    assert s_ev[0] == got[0] and s_ev[2] == got[2], (s_ev, got)     # the diode takes over at the gate edge itself
    q = r.integral('D1.i')
    e2 = _check('freewheel charge', [q], [2 * 0.5 * ipk * (tz - D * T)], scale=ipk * T, rtol=1e-11)
    print('[PASS] switch + diode at one instant (ideal buck, DCM): the diode turns on at the gate edge, off at '
          'the current zero (%.1e T), freewheel charge (%.1e)' % (e1, e2))


# ------------------------------------------------------------------ more than 6 diodes: six-phase bridge
def six_phase_bridge():
    A, f, vf, R = 10.0, 50.0, 0.7, 10.0
    T = 1.0 / f
    ck = P.Circuit('sixphase')
    for k in range(6):
        ck.V('V%d' % k, 'p%d' % k, '0', P.Sine(A, f, phase=-60.0 * k))
        ck.D('Dt%d' % k, 'p%d' % k, 'P', vf, 0.0, INF)
        ck.D('Db%d' % k, 'N', 'p%d' % k, vf, 0.0, INF)
    ck.R('RL', 'P', 'N', R)
    ck.C('Cx', 'x', '0', 1e-9)          # one physical state, unrelated (keeps the network non-trivial)
    ck.R('Rx', 'x', '0', 1.0)
    sim = P.Simulator(ck, T)
    t0 = T / 24.0                      # inside a conduction interval (no crossing at t0)
    r = sim.transient(t0 + T, t0=t0, nsamp=60)
    w = 2 * mp.pi * f
    # crossings of the maximum: phases k and k+1 equal at w t = 60 k + 30 + 90 (mod 180) degrees, i.e. every 60 deg
    cross = sorted(float(((mp.mpf(60) * k + 120) % 360) / 360 * T) for k in range(6))
    cross = [c if c > t0 else c + T for c in cross]
    cross = sorted(cross)
    times = sorted({e['t'] for e in r.events})
    e1 = _check('commutation instants', times, cross, scale=T, rtol=1e-10)
    for e in r.events:
        assert len(e['changes']) == 4, (e['t'], e['changes'])
    # output = max - min - 2 vf at every instant: its average by quadrature
    def vout(t):
        v = [A * mp.sin(w * t - mp.pi / 3 * k) for k in range(6)]
        return max(v) - min(v) - 2 * vf
    pts = [mp.mpf(t0)] + [mp.mpf(c) for c in cross] + [mp.mpf(t0 + T)]
    avg = mp.fsum(mp.quad(vout, [a_, b_]) for a_, b_ in zip(pts[:-1], pts[1:])) / T
    e2 = _check('six-phase average', [r.avg('RL.v')], [avg], scale=A, rtol=1e-11)
    on = [d for d in ('Dt%d' % k for k in range(6)) if r.value(d + '.i', 'end') > 0]
    print('[PASS] 12-diode six-phase bridge from all-off (singular start): 4 diodes per commutation at the phase '
          'crossings (%.1e T), average max - min - 2 vf (%.1e), conducting top at the end %s'
          % (e1, e2, on))


# ------------------------------------------------------------------ ideal-diode loop with an inductor
def inductor_diode_loop():
    L, vf, i0 = 1e-3, 0.7, 2.0
    ck = P.Circuit('loop')
    ck.L('L1', 'a', 'b', L, i0=i0)
    ck.D('D1', 'b', 'c', vf, 0.0, INF)
    ck.D('D2', 'c', 'a', vf, 0.0, INF)
    ck.R('Rc', 'c', '0', 1e3)
    sim = P.Simulator(ck, 1e-3)
    r = sim.transient(2e-3, nsamp=20)
    t_off = L * i0 / (2 * vf)
    # the loop current stops at t_off: one event (the other diode may rest 'on' at zero current: several keys, one
    # trajectory)
    times = sorted({e['t'] for e in r.events})
    e1 = _check('loop turn-off', times, [t_off], scale=1e-3, rtol=1e-10)
    e2 = _check('loop current', [r.value('L1.i', 'end'), r.value('D1.i', 'end'), r.value('D2.i', 'end')],
                [0.0, 0.0, 0.0], scale=i0)
    print('[PASS] L in a loop of two ideal diodes: the loop current stops at L i0 / (2 vf) (%.1e), i_L = i_D = 0 (%.1e)'
          % (e1, e2))


# ------------------------------------------------------------------ capacitive loop closed at the start: jump
def capacitive_jump():
    C1, C2, vf, R = 2e-6, 1e-6, 0.7, 1e3
    ck = P.Circuit('jump')
    ck.C('C1', 'a', '0', C1, v0=10.0)
    ck.C('C2', 'b', '0', C2, v0=0.0)
    ck.D('D1', 'a', 'b', vf, 0.0, INF)
    ck.R('R1', 'b', '0', R)
    sim = P.Simulator(ck, 1e-3)
    r = _quiet(sim.transient, 1e-3, nsamp=20)
    v1 = (C1 * 10.0 + C2 * vf) / (C1 + C2)
    v2 = v1 - vf
    st = r.state('start')
    e1 = _check('after the jump', [st['C1.v'], st['C2.v']], [v1, v2], scale=10.0)
    tau = R * (C1 + C2)
    e2 = _check('decay', [r.value('C2.v', 'end')], [v2 * math.exp(-1e-3 / tau)], scale=10.0)
    j = r.info['start_jumps']
    je = r.info['start_jump_energy']
    e_before = 0.5 * C1 * 100.0
    e_after = 0.5 * C1 * v1 ** 2 + 0.5 * C2 * v2 ** 2
    assert len(j) == 1 and j[0][0] == 'D1', j
    e3 = _check('jump energy balance', [je[0][3]], [e_before - e_after], rtol=1e-12)
    assert not _events(r, 'D1')                 # on from the start (after the jump) to the end: no events
    # the same diode started 'on' while the jump would carry charge backwards: off, no jump
    ck2 = P.Circuit('nojump')
    ck2.C('C1', 'a', '0', C1, v0=0.0)
    ck2.C('C2', 'b', '0', C2, v0=10.0)
    ck2.D('D1', 'a', 'b', vf, 0.0, INF)
    ck2.R('R1', 'b', '0', R)
    sim2 = P.Simulator(ck2, 1e-3)
    r2 = _quiet(sim2.transient, 1e-4, key0=(1,), nsamp=10)
    assert not r2.info['start_jumps'], (r2.info['start_jumps'])
    st2 = r2.state('start')
    e4 = _check('no backward jump', [st2['C1.v'], st2['C2.v']], [0.0, 10.0], scale=10.0)
    print('[PASS] capacitive loop closed by an ideal diode at the start: forward charge impulse, v1 - v2 = vf, '
          'charge conserved (%.1e), decay (%.1e), energy balance (%.1e); a backward impulse is refused (%.1e)'
          % (e1, e2, e3, e4))


# ------------------------------------------------------------------ grazing and derivative ties
def grazing_tank():
    L, C, V0 = 1e-6, 1e-6, 1.0
    w = 1.0 / math.sqrt(L * C)
    T = 2 * math.pi / w
    ck = P.Circuit('graze')
    ck.C('C1', 'a', '0', C, v0=V0)
    ck.L('L1', 'a', '0', L)
    ck.D('D1', 'a', 'k', V0, 0.0, INF)          # clamp at exactly the tank's peak
    ck.R('Rk', 'k', '0', 1.0)
    sim = P.Simulator(ck, T)
    r = sim.transient(3 * T, nsamp=40)
    assert not _events(r, 'D1'), (_events(r, 'D1'))
    e1 = _check('tank after 3 periods', [r.value('C1.v', 'end'), r.value('L1.i', 'end')], [V0, 0.0],
                scale=V0, rtol=1e-11)
    e2 = _check('no conduction', [r.integral('D1.i')], [0.0], scale=V0 * math.sqrt(C / L) * T)
    print('[PASS] grazing: LC tank whose peak touches an ideal clamp (start tie decided at level 2, touches at '
          'every period): no conduction (%.1e), closed-form cosine (%.1e)' % (e2, e1))


def derivative_ties():
    vf = 1.0
    # level 1: at the threshold and rising -> on at once
    ck = P.Circuit('tie1')
    ck.I('I1', '0', 'a', 1e-3)
    ck.C('C1', 'a', '0', 1e-6, v0=vf)
    ck.D('D1', 'a', '0', vf, 0.0, INF)
    sim = P.Simulator(ck, 1e-3)
    r = sim.transient(1e-4, nsamp=10)
    assert r.final_key[0] == 1 and not _events(r, 'D1'), (r.final_key, _events(r, 'D1'))
    _check('tie level 1', [r.value('D1.i', 'start'), r.value('C1.v', 'end')], [1e-3, vf], scale=1.0)
    # level 3: C1 - L1 - C2 ladder, diode across C2 at vf, i_L = 0, v_a = vf: value, slope, curvature of v_b are 0,
    # the third derivative I0 / (C1 L1 C2) > 0 -> on at t = 0; then i_D = I0 (1 - cos w t), w = 1 / sqrt(L1 C1)
    I0, C1, L1, C2 = 1e-3, 1e-6, 1e-3, 1e-6
    w = 1.0 / math.sqrt(L1 * C1)
    ck3 = P.Circuit('tie3')
    ck3.I('I1', '0', 'a', I0)
    ck3.C('C1', 'a', '0', C1, v0=vf)
    ck3.L('L1', 'a', 'b', L1)
    ck3.C('C2', 'b', '0', C2, v0=vf)
    ck3.D('D1', 'b', '0', vf, 0.0, INF)
    sim3 = P.Simulator(ck3, 1e-3)
    te = 0.5 * math.pi / w
    r3 = sim3.transient(te, nsamp=10)
    assert r3.final_key[0] == 1 and not _events(r3, 'D1'), (r3.final_key, _events(r3, 'D1'))
    e3 = _check('tie level 3', [r3.value('D1.i', 'end'), r3.value('C2.v', 'end')],
                [I0 * (1 - math.cos(w * te)), vf], scale=1.0)
    lv = sim3.stats['lcp']['max_level']
    assert lv >= 3, (sim3.stats['lcp'])
    print('[PASS] degenerate ties: level 1 (at the threshold, rising: on at once), level 3 (C-L-C ladder: value, '
          'slope, curvature zero, third derivative > 0: on at t = 0, i_D = I0 (1 - cos w t), %.1e; deepest level %d)'
          % (e3, lv))


# ------------------------------------------------------------------ event exactly at a source corner
def source_corner():
    vf, R = 1.0, 1e3
    for up in (True, False):
        ck = P.Circuit('corner')
        ck.V('V1', 's', '0', P.PWL([0.0, 1e-3, 2e-3], [0.0, vf, 2 * vf if up else 0.0]))
        ck.R('R1', 's', 'a', R)
        ck.D('D1', 'a', '0', vf, 0.0, INF)
        ck.C('Cx', 'x', '0', 1e-9)
        ck.R('Rx', 'x', '0', 1.0)
        sim = P.Simulator(ck, 2e-3)
        r = sim.transient(2e-3, nsamp=20)
        ev = _events(r, 'D1')
        if up:
            e1 = _check('on at the corner', [t for t, _ in ev], [1e-3], scale=1e-3, rtol=1e-10)
            e2 = _check('charge after the corner', [r.integral('D1.i')], [0.5 * 1e-3 * vf / R], rtol=1e-11)
        else:
            assert not ev, ev
            assert r.integral('D1.i') == 0.0
    print('[PASS] event at a source corner: a PWL ramp reaching vf at its corner turns the clamp on at the corner '
          '(%.1e, charge %.1e) when it continues up, not at all when it turns down' % (e1, e2))


# ------------------------------------------------------------------ crossing inside the time window of another instant
def window_cycle():
    """a gate edge half an event-time tolerance before a diode's current zero, in a circuit whose current scale
    (1000 A in an unrelated inductor) is large against its voltage scale (1 V): the capped level-0 bands of the two
    modes cover different time windows (the on-mode current band holds the 0.1 mA left, the off-mode voltage band does
    not hold the 0.1 mV the off mode would show), so the instant bands cycle; the arithmetic resolution keeps the
    diode on (its current is positive) and its own event function turns it off at the zero, t = tau ln 2.5"""
    vf, R, ron, C, I0 = 0.7, 0.5, 0.5, 1e-9, 0.2
    tau = (R + ron) * C
    t2 = float(tau * mp.log(mp.mpf('2.5')))         # u = v - vf = -I0 tau / C + (1 - vf + I0 tau / C) e^(-t / tau)
    T = 1e-3
    ck = P.Circuit('window')
    ck.V('Vb', 'b', '0', 1.0)
    ck.R('Rb', 'b', 'l', 1e-3)
    ck.L('Lb', 'l', '0', 1.0, i0=1000.0)
    ck.SW('S1', 'b', 'sx', 0.0, INF, gate='g')
    ck.R('Rs', 'sx', '0', 1.0)
    ck.C('Cs', 's', '0', C, v0=1.0)
    ck.I('Is', 's', '0', I0)
    ck.R('R1', 's', 'a', R)
    ck.D('D1', 'a', '0', vf, ron, INF)
    sim = P.Simulator(ck, T, {'g': [(t2 - 0.5e-12, 0.5 * T)]})
    tol = sim.timing.tolerance
    assert tol == 1e-12, tol
    r = sim.transient(1e-8, nsamp=4, x0={'Lb.i': 1000.0, 'Cs.v': 1.0})
    st = sim.stats['lcp']
    assert st['exact'] >= 1, st                 # the instant bands cycled at the gate edge
    s_ev = [t for t, _ in _events(r, 'S1')]
    d_ev = _events(r, 'D1')
    assert len(d_ev) == 1 and d_ev[0][0] not in s_ev, (s_ev, d_ev)     # not switched at the gate edge
    # located by what the diode's capacitor resolves, not by the 5e5 J of the unrelated inductor
    e1 = _check('turn-off at the current zero', [d_ev[0][0]], [t2], scale=tol, rtol=1e-3)
    assert r.info['late_event'] is None, r.info['late_event']
    q = float(0.3 * tau - I0 * t2)                    # charge through D1 up to the zero (1 Ohm)
    e2 = _check('diode charge', [r.integral('D1.i')], [q], rtol=1e-6)
    print('[PASS] crossing half a time tolerance after a gate edge with bands of different windows: cycle resolved '
          'by the arithmetic bound (diode kept on), turn-off at its own zero (%.2f tol_t), charge %.1e'
          % (e1, e2))


# ------------------------------------------------------------------ band-gap states
def band_gap():
    E, vf, C, RL = 10.0, 0.7, 1e-6, 1e3
    count = 0
    for ron, rth in ((0.0, 1e-3), (1e-3, 1e-3), (1.0, 1.0), (1e-3, 1e6)):
        c = P.Circuit('gap')
        c.V('E', 's', '0', E)
        c.R('Rth', 's', 'a', rth)
        c.D('D', 'a', 'k', vf, ron, INF)
        c.C('C', 'k', '0', C, v0=0.0)
        c.R('RL', 'k', '0', RL)
        sim = P.Simulator(c, 1e-3)
        for margin in np.geomspace(1e-16, 1e-2, 29):
            for side in (1, 0):
                for key0 in ((0,), (1,)):
                    x0 = [E - vf - (margin if side else -margin)]
                    rr = _quiet(sim.transient, 1e-12, x0=x0, key0=key0, nsamp=2)
                    if margin >= 1e-12 * E and int(rr.key0[0]) != side:
                        raise AssertionError((ron, rth, margin, side, key0, rr.key0))
                    count += 1
    print('[PASS] band-gap scan (one diode, 1e-16 .. 1e-2 V on both sides of its threshold, both start modes, 4 '
          '(r_on, R_th) pairs): a configuration for every state, the physical side from 1e-12 of the source on (%d '
          'starts)' % count)


# ------------------------------------------------------------------ genuinely non-unique: reported
def nonunique():
    ck = P.Circuit('negres')
    # v_a = -1 + 2 i_D: Thevenin -1 V behind -2 Ohm; diode r_on 1 Ohm, vf 0: off (v_D = -1 < 0) and on (i = 1 A) are
    # both consistent, the capacitor current differs
    ck.E('E1', 'a', '0', {'D1.i': 2.0, '1': -1.0})
    ck.D('D1', 'a', 'b', 0.0, 1.0, 1e6)
    ck.C('C1', 'b', '0', 1e-6)
    sim = P.Simulator(ck, 1e-3)
    try:
        sim.transient(1e-4, nsamp=2)
    except P.NonUniqueConfigError as err:
        assert err.diodes == ['D1'], err.diodes
        msg = str(err)
    else:
        raise AssertionError('the non-unique configuration was not reported')
    assert isinstance(sim.stats.get('lcp', {}).get('checks', 1), int)
    print('[PASS] a genuinely non-unique configuration (negative-resistance port: both modes consistent with '
          'different trajectories) is reported: %s...' % (msg[:90]))


def before_any_run():
    """the configuration at a state asked for before the first run, when the circuit has no scales yet: diodes with and without
    a state, ideal, with a stored charge; the same after a run"""
    def circuit(level, storage, ron=0.1, roff=1e9, tau=None):
        c = P.Circuit()
        c.V('E', 'a', 0, level)
        c.D('D', 'a', 'b', 0.7, ron, roff, tau)
        c.R('R', 'b', 0, 1.0)
        if storage:
            c.C('C', 'b', 0, 1e-6)
        return c
    for storage in (False, True):
        for diode in ({}, dict(ron=0.0, roff=math.inf), dict(tau=1e-7)):
            for level, on in ((5.0, 1), (0.5, 0), (-5.0, 0)):
                sim = P.Simulator(circuit(level, storage, **diode), 1e-5)
                z = np.r_[np.zeros(sim.net.n), sim.source_vector()]
                for start in ((0,), (1,)):
                    assert sim.consistent_key(z, start) == (on,), (storage, diode, level, start)
                sim.transient(1e-5, nsamp=2)
                assert sim.consistent_key(z, (1 - on,)) == (on,), (storage, diode, level, 'after a run')
    print('[PASS] the configuration at a state is found before the first run as after it')


def main():
    only = sys.argv[1:] or None
    tests = (single_turn_on, single_turn_off, bridge, switch_and_diode, six_phase_bridge, inductor_diode_loop,
             capacitive_jump, grazing_tank, derivative_ties, source_corner, window_cycle, band_gap, nonunique,
             before_any_run)
    for t in tests:
        if only is None or t.__name__ in only:
            t()
    print('ALL INSTANT-SOLVER TESTS PASSED.')


if __name__ == '__main__':
    main()
