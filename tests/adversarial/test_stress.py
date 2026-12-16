"""Numerical stress: a long run against the periodic orbit and the energy balance, thousands of events per period
against their closed-form instants, restart determinism (the same run twice, a run split at arbitrary instants and
at event instants), tolerance sweeps (the reported convergence matches the closure of an independent transient, the
results converge as the tolerance tightens, no plateau).

usage: python -B -m tests.adversarial.test_stress [test names]"""
from __future__ import annotations

import math
import time

import mpmath as mp
import numpy as np

from tests.support import bars
from . import _harness as H
from ._harness import BE, INF, P, check, quiet

mp.mp.dps = 40

KNOWN_DEFECTS = {}


def _buck(be, ron=0.05, rd=0.02):
    T = 1e-5
    c = P.Circuit()
    c.V('Vin', 'in', '0', 24.0)
    c.SW('S1', 'in', 'sw', ron, 1e6, 'g')
    c.D('D1', '0', 'sw', 0.4, rd, 1e6)
    c.L('L1', 'sw', 'x', 22e-6)
    c.R('RLs', 'x', 'o', 0.03)
    c.C('Co', 'o', '0', 47e-6)
    c.R('RL', 'o', '0', 6.0)
    return P.Simulator(c, T, {'g': [(0.0, 0.3 * T)]}, backend=be)


def long_run():
    """20000 periods (cpp; 3000 on the slower Python backend) of a stable buck from rest: the end state equals the
    periodic orbit (contraction per period about 0.97: the start error decays below 1e-12), the energy balance of the
    whole run closes"""
    sim = _buck(BE)
    T = sim.T
    n_per = 20000 if BE == 'cpp' else 3000
    t0 = time.perf_counter()
    r = sim.transient(n_per * T, nsamp=1)
    dt = time.perf_counter() - t0
    ss = sim.steady_state(tol=1e-12)
    x_end = np.asarray(r.x1, float)
    x_ss = np.asarray(ss.x0, float)
    # a long transient vs the orbit solver: bars.TOOL_RESOLUTION of the state's scale (tests/support/bars.py)
    e1 = check('end state vs orbit', x_end, x_ss, scale=float(np.max(np.abs(x_ss))), rtol=bars.TOOL_RESOLUTION)
    b = r.balance()
    assert b['rel'] <= 1e-10, b
    n_ev = len(r.events)
    assert n_ev >= 2 * n_per, n_ev
    return '%d events in %.1f s, end state vs orbit %.1e, balance %.1e' % (n_ev, dt, e1, b['rel'])


def many_events_per_period():
    """a relaxation oscillator (hysteresis 0.25 .. 0.75 V) with about 2000 cycles inside one 'period' T of the run:
    4000+ events; the k-th rising instant is t1 + (k - 1) P with P = 2 RC ln 3 and t1 = RC ln(0.75 / 0.45 ...) (closed
    form from v0); the last instant within 1e-9 of T (no drift growing with the event count beyond that)"""
    RC_ = 1e-6
    Pd = 2 * RC_ * math.log(3.0)
    T = 2000.5 * Pd
    c = P.Circuit()
    c.LogicSource('Lo', 'o', '0', 'qn', 0.0, 1.0)
    c.R('R', 'o', 'x', 1.0)
    c.C('C', 'x', '0', RC_, v0=0.5)
    c.Comparator('q', 'v(x)', 0.5, hysteresis=0.5)
    c.Logic('qn', 'not', ['q'])
    sim = P.Simulator(c, T, {}, backend=BE)
    t0 = time.perf_counter()
    r = sim.transient(T, nsamp=4)
    dt = time.perf_counter() - t0
    ups = [e['t'] for e in r.events if any(ch[0] == 'gate:q' and ch[2] == 1 for ch in e['changes'])]
    if not ups:
        ups = [e['t'] for e in r.events if any(ch[0] == 'q' and ch[2] == 1 for ch in e['changes'])]
    # from v0 = 0.5 the bit starts low (init 0 inside the band): charge to 0.75 first
    t1 = RC_ * math.log((1 - 0.5) / (1 - 0.75))
    ref = [t1 + k * Pd for k in range(len(ups))]
    assert len(ups) in (2000, 2001), len(ups)
    e = check('rising instants', ups, ref, scale=T, rtol=1e-9)
    return '%d events in %.1f s, %d rising instants against t1 + k P (%.1e T)' % (len(r.events), dt, len(ups), e)


def restart_determinism():
    """the same transient twice (same simulator, fresh simulator), split at 7 arbitrary instants and at event instants
    and continued from the final state / configuration / gates: the same event count, states and event instants within
    bars.TOOL_RESOLUTION of the scale (tests/support/bars.py; T for the instants)"""
    sim = _buck(BE)
    T = sim.T
    t_end = 40 * T
    r1 = sim.transient(t_end, nsamp=4)
    r2 = sim.transient(t_end, nsamp=4)
    r3 = _buck(BE).transient(t_end, nsamp=4)
    x1 = np.asarray(r1.x1)
    sc = float(np.max(np.abs(x1)))
    # repeated runs (warm and fresh caches): two computations, bars.TOOL_RESOLUTION (tests/support/bars.py)
    for again in (r2, r3):
        check('repeated run', np.asarray(again.x1), x1, scale=sc, rtol=bars.TOOL_RESOLUTION)
        assert len(again.events) == len(r1.events), (len(again.events), len(r1.events))
        check('repeated event instants', [e['t'] for e in again.events], [e['t'] for e in r1.events], scale=T,
              rtol=bars.TOOL_RESOLUTION)
    ev_t = [e['t'] for e in r1.events]
    worst = 0.0
    for cuts in ([3.3 * T, 7.77 * T, 11.1 * T, 19.0001 * T, 23.5 * T, 31.25 * T, 39.9 * T],
                 [ev_t[5], ev_t[17], ev_t[40], ev_t[-3]]):
        t, x, key, gv = 0.0, None, None, None
        for cut in cuts + [t_end]:
            rr = sim.transient(cut, t0=t, x0=x, key0=key, gv0=gv, nsamp=4)
            t, x, key, gv = cut, rr.x1, rr.final_key, rr.final_gv
        # a split run vs the whole run: bars.TOOL_RESOLUTION of the state's scale (tests/support/bars.py)
        worst = max(worst, check('split run', np.asarray(x), x1, scale=sc, rtol=bars.TOOL_RESOLUTION))
    return 'repeat and split runs %.1e' % worst


def steady_tolerance_sweep():
    """steady state of the buck at tol = 1e-6 .. 1e-13: the closure of an independent transient from the reported
    start stays within 10 x tol of the state scale (the claim matches), and the starts converge to the tightest one
    (no plateau: |x(tol) - x(1e-13)| <= 10 x tol)"""
    xs, out = {}, []
    for tol in (1e-6, 1e-8, 1e-10, 1e-12, 1e-13):
        sim = _buck(BE)
        r = sim.steady_state(tol=tol)
        x0 = np.asarray(r.x0, float)
        sc = float(np.max(np.abs(x0)))
        tr = sim.transient(sim.T, x0=r.x0, nsamp=2)
        cl = float(np.max(np.abs(np.asarray(tr.x1) - x0))) / sc
        assert cl <= 10 * tol, (tol, cl)
        xs[tol] = x0
        out.append('%.0e: %.1e' % (tol, cl))
    ref = xs[1e-13]
    sc = float(np.max(np.abs(ref)))
    for tol, x in xs.items():
        d = float(np.max(np.abs(x - ref))) / sc
        assert d <= 10 * tol + 1e-13, (tol, d)
    return 'closure per tol ' + ', '.join(out)


def event_tolerance_sweep():
    """inductor freewheeling through R and an ideal diode: the turn-off instant (L/R) ln(1 + i0 R / vf) converges as
    bisect_rtol tightens 1e-8 .. 1e-14 (error <= 10 x bisect_rtol, then rounding)"""
    L, R, vf, i0 = 1e-3, 10.0, 0.7, 1.0
    t_off = float(mp.mpf(L) / R * mp.log(1 + mp.mpf(i0) * R / vf))
    errs = []
    for br in (1e-8, 1e-10, 1e-12, 1e-14):
        c = P.Circuit()
        c.L('L1', 'a', '0', L, i0=i0)
        c.D('D1', '0', 'm', vf, 0.0, INF)
        c.R('R1', 'm', 'a', R)
        sim = P.Simulator(c, 1e-3, backend=BE)
        sim.bisect_rtol = br
        r = sim.transient(1e-3, nsamp=4)
        ev = H.events_of(r, 'D1')
        err = abs(ev[0][0] - t_off) / t_off
        assert err <= 10 * br + 1e-14, (br, err)
        errs.append(err)
    return 'turn-off error at bisect_rtol 1e-8 .. 1e-14: %s' % ', '.join('%.1e' % e for e in errs)


TESTS = [long_run, many_events_per_period, restart_determinism, steady_tolerance_sweep, event_tolerance_sweep]

if __name__ == '__main__':
    H.main(TESTS, KNOWN_DEFECTS)
