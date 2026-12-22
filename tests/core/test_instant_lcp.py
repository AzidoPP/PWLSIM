"""The configuration at an instant from one complementarity solver, both backends.

Every class of instant against a closed form (40-digit mpmath where a root or an integral is needed) or an independent
construction; both backends, and the two against each other:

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
  - band-gap states: one diode, every state k * band around its threshold
    gives a configuration, the physical side outside the band;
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
from tests.support import internals  # noqa: E402
from tests.support.outcomes import assert_backends_kept, end_signature, events_signature  # noqa: E402

BACKENDS = ('python', 'cpp')
mp.mp.dps = 40
RESULTS = {}        # (test, quantity) -> {backend: value}
RUNS = {}           # backend -> recorded results, in the order of the tests
SIXPHASE = {}       # backend -> the record of six_phase_bridge, compared on its own
INF = P.INF


def _only(sim, be, result=None):
    """only backend be ran; a recorded result is kept for dual_backend"""
    st = sim.backend_stats()
    other = 'cpp' if be == 'python' else 'python'
    assert st[other] == 0 and not st['fallback'], (be, st)
    if result is not None:
        RUNS.setdefault(be, []).append(result)


def _check(be, what, got, ref, scale=None, rtol=1e-12):
    got, ref = np.asarray(got, float), np.asarray(ref, float)
    assert got.shape == ref.shape, (be, what, got, ref)
    sc = np.max(np.abs(ref)) if scale is None else scale
    err = float(np.max(np.abs(got - ref))) / sc if got.size else 0.0
    assert err <= rtol, (be, what, err, got, ref)
    return err


def _keep(test, name, be, value):
    RESULTS.setdefault((test, name), {})[be] = np.asarray(value, float)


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
def single_turn_on(be):
    I0, C, vf = 1e-3, 1e-6, 0.7
    ck = P.Circuit('on')
    ck.I('I1', '0', 'a', I0)
    ck.C('C1', 'a', '0', C)
    ck.D('D1', 'a', '0', vf, 0.0, INF)
    sim = P.Simulator(ck, 1e-3, backend=be)
    r = sim.transient(2e-3, nsamp=20)
    _only(sim, be, r)
    ev = _events(r, 'D1')
    e1 = _check(be, 'turn-on time', [t for t, _ in ev], [C * vf / I0], scale=1e-3, rtol=1e-10)
    e2 = _check(be, 'clamped current', [r.value('D1.i', 'end'), r.value('C1.v', 'end')], [I0, vf], scale=1.0)
    _keep('on', 't', be, [t for t, _ in ev])
    print('[PASS] %s: single turn-on (ideal clamp of a charged C): t_on = C vf / I0 (%.1e), then i_D = I0 (%.1e)'
          % (be, e1, e2))


def single_turn_off(be):
    L, R, vf, i0 = 1e-3, 10.0, 0.7, 1.0
    ck = P.Circuit('off')
    ck.L('L1', 'a', '0', L, i0=i0)
    ck.D('D1', '0', 'm', vf, 0.0, INF)
    ck.R('R1', 'm', 'a', R)
    sim = P.Simulator(ck, 1e-3, backend=be)
    r = sim.transient(1e-3, nsamp=20)
    _only(sim, be, r)
    t_off = float(L / R * mp.log(1 + mp.mpf(i0) * R / vf))
    ev = _events(r, 'D1')
    e1 = _check(be, 'turn-off time', [t for t, _ in ev], [t_off], scale=1e-3, rtol=1e-10)
    e2 = _check(be, 'current after', [r.value('L1.i', 'end')], [0.0], scale=i0)
    _keep('off', 't', be, [t for t, _ in ev])
    print('[PASS] %s: single turn-off (L freewheeling through R + ideal diode): t = (L/R) ln(1 + i0 R / vf) (%.1e), '
          'i_L = 0 after (cut-set) (%.1e)' % (be, e1, e2))


# ------------------------------------------------------------------ bridge: simultaneous commutation
def bridge(be):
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
    sim = P.Simulator(ck, T, backend=be)
    r = sim.transient(T, nsamp=50)
    _only(sim, be, r)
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
    e1 = _check(be, 'bridge instants', got, ref, scale=T, rtol=1e-10)
    swap = [e for e in r.events if {c[0] for c in e['changes']} == {'D1', 'D2'}]
    assert len(swap) == 1 and abs(swap[0]['t'] - T / 2) <= 1e-10 * T, (be, r.events)
    assert dict((c[0], c[2]) for c in swap[0]['changes']) == {'D1': 0, 'D2': 1}, (be, swap)
    e3 = _check(be, 'series pair charge', [r.integral('D1.i') + r.integral('D2.i')],
                [r.integral('D3.i') + r.integral('D4.i')], scale=C * A, rtol=1e-11)
    v4 = -A * mp.sin(w * t4) - 2 * vf
    e2 = _check(be, 'bridge end voltage', [r.value('C1.v', 'end')], [v4 * mp.e ** (-(T - t4) / tau)], scale=A,
                rtol=1e-10)
    _keep('bridge', 'instants', be, got)
    print('[PASS] %s: bridge rectifier (4 ideal diodes, C || R, floating sine): conduction instants by closed form '
          '(%.1e T), the top pair swaps at the source zero in one event (value tie, slope decides), series charge '
          '(%.1e), end voltage (%.1e)' % (be, e1, e3, e2))


# ------------------------------------------------------------------ switch + diode at one instant
def switch_and_diode(be):
    Vin, Vo, vf, L, T, D = 12.0, 5.0, 0.5, 100e-6, 10e-6, 0.4
    ck = P.Circuit('buck')
    ck.V('Vin', 'in', '0', Vin)
    ck.SW('S1', 'in', 'sw', 0.0, INF, gate='g')
    ck.D('D1', '0', 'sw', vf, 0.0, INF)
    ck.L('L1', 'sw', 'o', L)
    ck.V('Vo', 'o', '0', Vo)
    sim = P.Simulator(ck, T, P.pwm(T, D, hi='g', lo=None), backend=be)
    r = sim.transient(2 * T, nsamp=40)
    _only(sim, be, r)
    ipk = (Vin - Vo) * D * T / L
    tz = D * T + ipk * L / (Vo + vf)
    ev = _events(r, 'D1')
    got = [t for t, _ in ev]
    ref = [D * T, tz, T + D * T, T + tz]
    e1 = _check(be, 'diode instants', got, ref, scale=T, rtol=1e-10)
    s_ev = [t for t, _ in _events(r, 'S1')]
    assert s_ev[0] == got[0] and s_ev[2] == got[2], (be, s_ev, got)     # the diode takes over at the gate edge itself
    q = r.integral('D1.i')
    e2 = _check(be, 'freewheel charge', [q], [2 * 0.5 * ipk * (tz - D * T)], scale=ipk * T, rtol=1e-11)
    _keep('buck', 'instants', be, got)
    print('[PASS] %s: switch + diode at one instant (ideal buck, DCM): the diode turns on at the gate edge, off at '
          'the current zero (%.1e T), freewheel charge (%.1e)' % (be, e1, e2))


# ------------------------------------------------------------------ more than 6 diodes: six-phase bridge
def six_phase_bridge(be):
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
    sim = P.Simulator(ck, T, backend=be)
    t0 = T / 24.0                      # inside a conduction interval (no crossing at t0)
    r = sim.transient(t0 + T, t0=t0, nsamp=60)
    _only(sim, be)
    SIXPHASE[be] = r
    w = 2 * mp.pi * f
    # crossings of the maximum: phases k and k+1 equal at w t = 60 k + 30 + 90 (mod 180) degrees, i.e. every 60 deg
    cross = sorted(float(((mp.mpf(60) * k + 120) % 360) / 360 * T) for k in range(6))
    cross = [c if c > t0 else c + T for c in cross]
    cross = sorted(cross)
    times = sorted({e['t'] for e in r.events})
    e1 = _check(be, 'commutation instants', times, cross, scale=T, rtol=1e-10)
    for e in r.events:
        assert len(e['changes']) == 4, (be, e['t'], e['changes'])
    # output = max - min - 2 vf at every instant: its average by quadrature
    def vout(t):
        v = [A * mp.sin(w * t - mp.pi / 3 * k) for k in range(6)]
        return max(v) - min(v) - 2 * vf
    pts = [mp.mpf(t0)] + [mp.mpf(c) for c in cross] + [mp.mpf(t0 + T)]
    avg = mp.fsum(mp.quad(vout, [a_, b_]) for a_, b_ in zip(pts[:-1], pts[1:])) / T
    e2 = _check(be, 'six-phase average', [r.avg('RL.v')], [avg], scale=A, rtol=1e-11)
    on = [d for d in ('Dt%d' % k for k in range(6)) if r.value(d + '.i', 'end') > 0]
    _keep('sixphase', 'avg', be, r.avg('RL.v'))
    print('[PASS] %s: 12-diode six-phase bridge from all-off (singular start): 4 diodes per commutation at the phase '
          'crossings (%.1e T), average max - min - 2 vf (%.1e), conducting top at the end %s'
          % (be, e1, e2, on))


# ------------------------------------------------------------------ ideal-diode loop with an inductor
def inductor_diode_loop(be):
    L, vf, i0 = 1e-3, 0.7, 2.0
    ck = P.Circuit('loop')
    ck.L('L1', 'a', 'b', L, i0=i0)
    ck.D('D1', 'b', 'c', vf, 0.0, INF)
    ck.D('D2', 'c', 'a', vf, 0.0, INF)
    ck.R('Rc', 'c', '0', 1e3)
    sim = P.Simulator(ck, 1e-3, backend=be)
    r = sim.transient(2e-3, nsamp=20)
    _only(sim, be, r)
    t_off = L * i0 / (2 * vf)
    # the loop current stops at t_off: one event (the other diode may rest 'on' at zero current: several keys, one
    # trajectory)
    times = sorted({e['t'] for e in r.events})
    e1 = _check(be, 'loop turn-off', times, [t_off], scale=1e-3, rtol=1e-10)
    e2 = _check(be, 'loop current', [r.value('L1.i', 'end'), r.value('D1.i', 'end'), r.value('D2.i', 'end')],
                [0.0, 0.0, 0.0], scale=i0)
    _keep('loop', 't', be, times)
    print('[PASS] %s: L in a loop of two ideal diodes: the loop current stops at L i0 / (2 vf) (%.1e), i_L = i_D = 0 (%.1e)'
          % (be, e1, e2))


# ------------------------------------------------------------------ capacitive loop closed at the start: jump
def capacitive_jump(be):
    C1, C2, vf, R = 2e-6, 1e-6, 0.7, 1e3
    ck = P.Circuit('jump')
    ck.C('C1', 'a', '0', C1, v0=10.0)
    ck.C('C2', 'b', '0', C2, v0=0.0)
    ck.D('D1', 'a', 'b', vf, 0.0, INF)
    ck.R('R1', 'b', '0', R)
    sim = P.Simulator(ck, 1e-3, backend=be)
    r = _quiet(sim.transient, 1e-3, nsamp=20)
    _only(sim, be, r)
    v1 = (C1 * 10.0 + C2 * vf) / (C1 + C2)
    v2 = v1 - vf
    st = r.state('start')
    e1 = _check(be, 'after the jump', [st['C1.v'], st['C2.v']], [v1, v2], scale=10.0)
    tau = R * (C1 + C2)
    e2 = _check(be, 'decay', [r.value('C2.v', 'end')], [v2 * math.exp(-1e-3 / tau)], scale=10.0)
    j = r.info['start_jumps']
    je = r.info['start_jump_energy']
    e_before = 0.5 * C1 * 100.0
    e_after = 0.5 * C1 * v1 ** 2 + 0.5 * C2 * v2 ** 2
    assert len(j) == 1 and j[0][0] == 'D1', (be, j)
    e3 = _check(be, 'jump energy balance', [je[0][3]], [e_before - e_after], rtol=1e-12)
    assert not _events(r, 'D1')                 # on from the start (after the jump) to the end: no events
    # the same diode started 'on' while the jump would carry charge backwards: off, no jump
    ck2 = P.Circuit('nojump')
    ck2.C('C1', 'a', '0', C1, v0=0.0)
    ck2.C('C2', 'b', '0', C2, v0=10.0)
    ck2.D('D1', 'a', 'b', vf, 0.0, INF)
    ck2.R('R1', 'b', '0', R)
    sim2 = P.Simulator(ck2, 1e-3, backend=be)
    r2 = _quiet(sim2.transient, 1e-4, key0=(1,), nsamp=10)
    _only(sim2, be, r2)
    assert not r2.info['start_jumps'], (be, r2.info['start_jumps'])
    st2 = r2.state('start')
    e4 = _check(be, 'no backward jump', [st2['C1.v'], st2['C2.v']], [0.0, 10.0], scale=10.0)
    _keep('jump', 'v', be, [st['C1.v'], st['C2.v']])
    print('[PASS] %s: capacitive loop closed by an ideal diode at the start: forward charge impulse, v1 - v2 = vf, '
          'charge conserved (%.1e), decay (%.1e), energy balance (%.1e); a backward impulse is refused (%.1e)'
          % (be, e1, e2, e3, e4))


# ------------------------------------------------------------------ grazing and derivative ties
def grazing_tank(be):
    L, C, V0 = 1e-6, 1e-6, 1.0
    w = 1.0 / math.sqrt(L * C)
    T = 2 * math.pi / w
    ck = P.Circuit('graze')
    ck.C('C1', 'a', '0', C, v0=V0)
    ck.L('L1', 'a', '0', L)
    ck.D('D1', 'a', 'k', V0, 0.0, INF)          # clamp at exactly the tank's peak
    ck.R('Rk', 'k', '0', 1.0)
    sim = P.Simulator(ck, T, backend=be)
    r = sim.transient(3 * T, nsamp=40)
    _only(sim, be, r)
    assert not _events(r, 'D1'), (be, _events(r, 'D1'))
    e1 = _check(be, 'tank after 3 periods', [r.value('C1.v', 'end'), r.value('L1.i', 'end')], [V0, 0.0],
                scale=V0, rtol=1e-11)
    e2 = _check(be, 'no conduction', [r.integral('D1.i')], [0.0], scale=V0 * math.sqrt(C / L) * T)
    _keep('graze', 'v', be, [r.value('C1.v', 'end')])
    print('[PASS] %s: grazing: LC tank whose peak touches an ideal clamp (start tie decided at level 2, touches at '
          'every period): no conduction (%.1e), closed-form cosine (%.1e)' % (be, e2, e1))


def derivative_ties(be):
    vf = 1.0
    # level 1: at the threshold and rising -> on at once
    ck = P.Circuit('tie1')
    ck.I('I1', '0', 'a', 1e-3)
    ck.C('C1', 'a', '0', 1e-6, v0=vf)
    ck.D('D1', 'a', '0', vf, 0.0, INF)
    sim = P.Simulator(ck, 1e-3, backend=be)
    r = sim.transient(1e-4, nsamp=10)
    _only(sim, be, r)
    assert r.final_key[0] == 1 and not _events(r, 'D1'), (be, r.final_key, _events(r, 'D1'))
    _check(be, 'tie level 1', [r.value('D1.i', 'start'), r.value('C1.v', 'end')], [1e-3, vf], scale=1.0)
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
    sim3 = P.Simulator(ck3, 1e-3, backend=be)
    te = 0.5 * math.pi / w
    r3 = sim3.transient(te, nsamp=10)
    _only(sim3, be, r3)
    assert r3.final_key[0] == 1 and not _events(r3, 'D1'), (be, r3.final_key, _events(r3, 'D1'))
    e3 = _check(be, 'tie level 3', [r3.value('D1.i', 'end'), r3.value('C2.v', 'end')],
                [I0 * (1 - math.cos(w * te)), vf], scale=1.0)
    lv = sim3.stats['lcp']['max_level']
    assert lv >= 3, (be, sim3.stats['lcp'])
    _keep('tie3', 'i', be, [r3.value('D1.i', 'end')])
    print('[PASS] %s: degenerate ties: level 1 (at the threshold, rising: on at once), level 3 (C-L-C ladder: value, '
          'slope, curvature zero, third derivative > 0: on at t = 0, i_D = I0 (1 - cos w t), %.1e; deepest level %d)'
          % (be, e3, lv))


# ------------------------------------------------------------------ event exactly at a source corner
def source_corner(be):
    vf, R = 1.0, 1e3
    for up in (True, False):
        ck = P.Circuit('corner')
        ck.V('V1', 's', '0', P.PWL([0.0, 1e-3, 2e-3], [0.0, vf, 2 * vf if up else 0.0]))
        ck.R('R1', 's', 'a', R)
        ck.D('D1', 'a', '0', vf, 0.0, INF)
        ck.C('Cx', 'x', '0', 1e-9)
        ck.R('Rx', 'x', '0', 1.0)
        sim = P.Simulator(ck, 2e-3, backend=be)
        r = sim.transient(2e-3, nsamp=20)
        _only(sim, be, r)
        ev = _events(r, 'D1')
        if up:
            e1 = _check(be, 'on at the corner', [t for t, _ in ev], [1e-3], scale=1e-3, rtol=1e-10)
            e2 = _check(be, 'charge after the corner', [r.integral('D1.i')], [0.5 * 1e-3 * vf / R], rtol=1e-11)
            _keep('corner', 'q', be, [r.integral('D1.i')])
        else:
            assert not ev, (be, ev)
            assert r.integral('D1.i') == 0.0
    print('[PASS] %s: event at a source corner: a PWL ramp reaching vf at its corner turns the clamp on at the corner '
          '(%.1e, charge %.1e) when it continues up, not at all when it turns down' % (be, e1, e2))


# ------------------------------------------------------------------ crossing inside the time window of another instant
def window_cycle(be):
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
    sim = P.Simulator(ck, T, {'g': [(t2 - 0.5e-12, 0.5 * T)]}, backend=be)
    tol = sim.timing.tolerance
    assert tol == 1e-12, (be, tol)
    r = sim.transient(1e-8, nsamp=4, x0={'Lb.i': 1000.0, 'Cs.v': 1.0})
    _only(sim, be, r)
    st = sim.stats['lcp']
    assert st['exact'] >= 1, (be, st)                 # the instant bands cycled at the gate edge
    s_ev = [t for t, _ in _events(r, 'S1')]
    d_ev = _events(r, 'D1')
    assert len(d_ev) == 1 and d_ev[0][0] not in s_ev, (be, s_ev, d_ev)     # not switched at the gate edge
    e1 = _check(be, 'turn-off at the current zero', [d_ev[0][0]], [t2], scale=tol, rtol=1.0)
    q = float(0.3 * tau - I0 * t2)                    # charge through D1 up to the zero (1 Ohm)
    e2 = _check(be, 'diode charge', [r.integral('D1.i')], [q], rtol=1e-6)
    _keep('window', 'q', be, [r.integral('D1.i')])
    print('[PASS] %s: crossing half a time tolerance after a gate edge with bands of different windows: cycle resolved '
          'by the arithmetic bound (diode kept on), turn-off at its own zero (%.2f tol_t), charge %.1e'
          % (be, e1, e2))


# ------------------------------------------------------------------ band-gap states
def band_gap(be):
    E, vf, C, RL = 10.0, 0.7, 1e-6, 1e3
    worst = 0
    for ron, rth in ((0.0, 1e-3), (1e-3, 1e-3), (1.0, 1.0), (1e-3, 1e6)):
        c = P.Circuit('gap')
        c.V('E', 's', '0', E)
        c.R('Rth', 's', 'a', rth)
        c.D('D', 'a', 'k', vf, ron, INF)
        c.C('C', 'k', '0', C, v0=0.0)
        c.R('RL', 'k', '0', RL)
        sim = P.Simulator(c, 1e-3, backend=be)
        sim.transient(1e-9, nsamp=2)
        # the threshold band of the off configuration at the threshold state
        # the band of the instant in the margin x = E - vf - v_C of the diode: the larger of the voltage band bv of
        # the off configuration and the current band bi of the on configuration divided by the sensitivity of its
        # diode current to x
        u = sim.source_vector()
        z0 = np.r_[[E - vf], u]
        _, bv = internals.constraint_bands(sim, (0,), z0)
        bi_on, _ = internals.constraint_bands(sim, (1,), z0)
        sens = float(internals.diode_rows(sim, (1,))[5][0])
        b = max(float(bv[0]), float(bi_on[0]) / sens if sens > 0 else 0.0, 1e-15)
        for k in np.arange(-3.0, 3.0001, 0.25):
            x0 = [E - vf - k * b]
            for key0 in ((0,), (1,)):
                rr = _quiet(sim.transient, 1e-9, x0=x0, key0=key0, nsamp=2, record=True)
                got = int(rr.key0[0])
                side = 1 if k > 1.0 else (0 if k < -1.0 else None)
                if side is not None and got != side:
                    raise AssertionError((be, ron, rth, k, key0, got))
                worst += 1
    print('[PASS] %s: band-gap scan (one diode, states k x band around its threshold, k = -3 .. 3, both start '
          'modes, 4 (r_on, R_th) pairs): a configuration for every state, the physical side outside the band (%d '
          'starts)' % (be, worst))


# ------------------------------------------------------------------ genuinely non-unique: reported
def nonunique(be):
    ck = P.Circuit('negres')
    # v_a = -1 + 2 i_D: Thevenin -1 V behind -2 Ohm; diode r_on 1 Ohm, vf 0: off (v_D = -1 < 0) and on (i = 1 A) are
    # both consistent, the capacitor current differs
    ck.E('E1', 'a', '0', {'D1.i': 2.0, '1': -1.0})
    ck.D('D1', 'a', 'b', 0.0, 1.0, 1e6)
    ck.C('C1', 'b', '0', 1e-6)
    sim = P.Simulator(ck, 1e-3, backend=be)
    try:
        sim.transient(1e-4, nsamp=2)
    except P.NonUniqueConfigError as err:
        assert err.diodes == ['D1'], (be, err.diodes)
        msg = str(err)
    else:
        raise AssertionError('%s: the non-unique configuration was not reported' % be)
    assert isinstance(sim.stats.get('lcp', {}).get('checks', 1), int)
    print('[PASS] %s: a genuinely non-unique configuration (negative-resistance port: both modes consistent with '
          'different trajectories) is reported: %s...' % (be, msg[:90]))


def dual_backend():
    count, worst = assert_backends_kept(RESULTS, RUNS, rel=1e-11)
    print('[PASS] dual backend: %d quantities, largest relative difference %.1e; %d recorded runs with the same outcome'
          % (count, worst, len(RUNS.get('cpp', []))))
    if len(SIXPHASE) == 2:
        same_but_for_empty_pieces(SIXPHASE['python'], SIXPHASE['cpp'])


def same_but_for_empty_pieces(a, b):
    """The one record compared without its pieces of zero length.  Its last commutation falls on the end of the sine
    period, t = T, where the C++ backend records a piece of zero length in the old configuration and the Python backend
    records none."""
    assert events_signature(a) == events_signature(b) and end_signature(a) == end_signature(b), 'six-phase bridge'
    keys = [[tuple(int(v) for v in r.piece_configuration(p).key) for p in r.pieces if p.tb > p.ta] for r in (a, b)]
    assert keys[0] == keys[1], ('six-phase bridge: pieces', keys)
    print('[PASS] dual backend: six-phase bridge, same events, end and pieces of non-zero length')


def main():
    only = sys.argv[1:] or None
    tests = (single_turn_on, single_turn_off, bridge, switch_and_diode, six_phase_bridge, inductor_diode_loop,
             capacitive_jump, grazing_tank, derivative_ties, source_corner, window_cycle, band_gap, nonunique)
    for be in BACKENDS:
        for t in tests:
            if only is None or t.__name__ in only:
                t(be)
    dual_backend()
    print('ALL INSTANT-SOLVER TESTS PASSED.')


if __name__ == '__main__':
    main()
