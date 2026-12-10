"""Numerically integrated sliding segments against an independent high-precision Filippov solution.

Circuit: the boost of tests/core/test_sliding.py (5 V in, L 22 uH, switch to ground gated by a reset-dominant latch
set by a 50 % clock at 100 kHz and reset by a comparator on the inductor current at 2.8 A without hysteresis, ideal
diode to C 100 uF (5 V at t = 0) || 20 ohm).  The switch changes the state matrix, so the engine integrates its
sliding segments numerically (events 'sliding' with numeric=True).  Reference: tests/core/_filippov_boost_reference.py
(fields from Kirchhoff's laws, mpmath at 40 digits, Taylor series of order 36, events located to the working
precision; no engine code).

Bars.  The engine locates every event until each state changes by less than bisect_rtol (1e-10) of its scale across
the bracket -- the scale of a state is at least the magnitude holding the run's stored energy (docs/reference.md;
here s_i = sqrt(2 E / L) for the inductor current, s_v = sqrt(2 E / C) for the capacitor voltage, E = C v^2 / 2 +
L i^2 / 2: s_i ~ 10 .. 30 A) -- and integrates a non-affine sliding segment with relative tolerance 1e-12.  One clock
period holds at most four located events (on -> off at i = I, the entry into sliding, the end of an off-interval,
DCM) and one numerically integrated segment; within a period the flow amplifies a state error by at most
exp(||A|| T) < 1.3.  Hence LOCAL = 10 x bisect_rtol of (s_i, s_v) bounds the error the engine adds in one period.
* local (both backends, 500 periods, 5 ms: the transient from rest into the period-2 orbit with a sliding segment in
  every other period): the engine is run period by period; the reference restarts from the engine's state at each
  clock edge k T, and at (k + 1) T the states differ by at most LOCAL; the sliding segments of the period (count,
  entry, exit, lam range) agree: an entry time within LOCAL x s_i / |di/dt| (di/dt of the mode before the entry), the
  exit (the clock's falling edge) to the rounding of the edge time, the range of lam (the share of the side the
  comparator's rising trigger switches to: the switch off) within LOCAL plus |dlam/dt| x the entry-time bar.
* global (from rest to 2e-4 s, 19 sliding segments): the end states differ by at most sum_k LOCAL x G_k, G_k the
  reference's own sensitivity of the end state to the state at k T (finite differences at 1e-20).
* the reference: its sliding flow against the closed form (C v v' = V_in I - v^2 / R exactly, so v^2 is affine in
  exp(-2 t / (R C))) within 1e-30, and a run at 34 digits / order 30 equal to 1e-25.

usage: python -B -m tests.core.test_sliding_reference
"""
from __future__ import annotations

import os

import mpmath as mp
import numpy as np

from tests.core import _filippov_boost_reference as R
from tests.core.test_sliding import boost

T, I, VIN, L = 1e-5, 2.8, 5.0, 22e-6
N_LOCAL = 500                 # periods of the local comparison (5 ms)
T_GLOBAL = 2e-4
LOCAL_EVENTS = 10             # bisect_rtol multiples a period may add (see the docstring)


def _local_bar(sim):
    return LOCAL_EVENTS * float(sim.bisect_rtol)


def _scales(x):
    """(s_i, s_v): the energy-equivalent scales of the two states"""
    e2 = 100e-6 * float(x[1]) ** 2 + L * float(x[0]) ** 2
    return np.array([max(I, (e2 / L) ** 0.5), max(VIN, (e2 / 100e-6) ** 0.5)])


def _dev(x, xr):
    """largest state difference in units of the scales"""
    return float(np.max(np.abs(np.asarray(x) - np.asarray(xr)) / _scales(xr)))


def _state(sim, r):
    names = list(sim.state_names)
    x = np.asarray(r.x1, float)
    return np.array([x[names.index('L1.i')], x[names.index('C1.v')]])


def _sliding(r):
    return [e for e in r.events if e.get('kind') == 'sliding']


def _lam_dev(e, s):
    """deviation of the engine's lam range from the reference's share of 'off' (mu): lam is the share of the side
    the comparator's rising trigger switches to (here the switch off), the same definition in every segment"""
    return max(abs(e['lam_min'][0] - float(s['mu_min'])), abs(e['lam_max'][0] - float(s['mu_max'])))


def _entry_rate(prev, s):
    """|di/dt| of the mode before a sliding entry, at the entry"""
    v = float(s['x0'][1])
    return VIN / L if prev['mode'] == 'on' else abs(VIN - v) / L


class _Tally:
    """worst ratio to its bar per check, and the first violation of each"""

    def __init__(self):
        self.worst, self.first = {}, {}

    def add(self, name, value, bar, where):
        ratio = value / bar if bar > 0 else (0. if value == 0 else np.inf)
        if ratio > self.worst.get(name, (0., None))[0]:
            self.worst[name] = (ratio, where)
        if ratio > 1 and name not in self.first:
            self.first[name] = where

    def summary(self):
        return ', '.join('%s %.2g' % (k, v[0]) for k, v in self.worst.items())

    def failures(self):
        return '; '.join('%s up to %.3g x its bar (worst at %s, first at %s)'
                         % (k, self.worst[k][0], self.worst[k][1], self.first[k]) for k in self.first)


def _segment_checks(tally, where, ev, segs, bar, t_scale):
    """sliding entries of the engine (ev) against the reference segments (segs, with their predecessors); bar in
    units of the state scales"""
    slides = [(segs[j - 1] if j else None, s) for j, s in enumerate(segs) if s['mode'] == 'slide']
    tally.add('sliding count', abs(len(ev) - len(slides)), 0.5, where)
    for e, (prev, s) in zip(ev, slides):
        rate = _entry_rate(prev, s) if prev is not None else VIN / L
        span = float(s['t1'] - s['t0'])
        lam_rate = abs(float(s['mu_max'] - s['mu_min'])) / span if span > 0 else 0.
        entry_bar = bar * _scales([float(v) for v in s['x0']])[0] / rate
        here = '%s t=%.10e' % (where, float(s['t0']))
        tally.add('entry time', abs(e['t'] - float(s['t0'])), entry_bar, here)
        tally.add('exit time', abs(e['t_end'] - float(s['t1'])), 8 * np.finfo(float).eps * t_scale, here)
        tally.add('lam range', _lam_dev(e, s), bar + lam_rate * entry_bar,
                  here + ' engine (%.9f, %.9f) reference mu (%.9f, %.9f)'
                  % (e['lam_min'][0], e['lam_max'][0], float(s['mu_min']), float(s['mu_max'])))


def test_reference_self_check():
    r = R.solve(T_GLOBAL)
    assert r['closed_form_dev'] <= mp.mpf('1e-30'), r['closed_form_dev']
    dps, order = R.DPS, R.ORDER
    try:
        R.DPS, R.ORDER = 34, 30
        r2 = R.solve(T_GLOBAL)
    finally:
        R.DPS, R.ORDER = dps, order
    d = max(abs(r['x'][0] - r2['x'][0]) / I, abs(r['x'][1] - r2['x'][1]) / abs(r['x'][1]))
    assert d <= mp.mpf('1e-25'), d
    assert [s['mode'] for s in r['segments']] == [s['mode'] for s in r2['segments']]
    print('[PASS] reference: sliding flow equals the closed form (%s), 34 digits / order 30 agree (%s)'
          % (mp.nstr(r['closed_form_dev'], 2), mp.nstr(d, 2)))


def test_local_periods():
    bad = []
    for be in ('python', 'cpp'):
        sim = boost(be)
        bar = _local_bar(sim)
        tally = _Tally()
        r = sim.transient(T, nsamp=2)
        x_prev = np.array([0.0, 5.0])
        n_slide = 0
        for k in range(N_LOCAL):
            if k:
                r = sim.transient((k + 1) * T, t0=k * T, x0=r.x1, key0=r.final_key, gv0=r.final_gv,
                                  pending0=r.final_pending, suppress0=r.final_suppress, nsamp=2)
            start = dict(t=k * T, x=list(x_prev), mode='on' if x_prev[0] < I else 'off')
            ref = R.solve((k + 1) * T, start=start)
            x = _state(sim, r)
            xr = np.array([float(v) for v in ref['x']])
            dev = _dev(x, xr)
            tally.add('state', dev, bar, '%s period %d: engine %r reference %r' % (be, k, x.tolist(), xr.tolist()))
            ev = _sliding(r)
            n_slide += len(ev)
            _segment_checks(tally, '%s period %d' % (be, k), ev, ref['segments'], bar, (k + 1) * T)
            x_prev = x
        print('[%s] %s, %d periods restarted from the engine state (bar %.0e of scale), %d sliding segments; worst '
              'ratio to the bar: %s' % ('FAIL' if tally.first else 'PASS', be, N_LOCAL, bar, n_slide, tally.summary()))
        if tally.first:
            bad.append(be + ': ' + tally.failures())
    assert not bad, ' | '.join(bad)


def test_global_from_rest():
    ref = R.solve(T_GLOBAL)
    xr = np.array([float(v) for v in ref['x']])
    # sensitivity of the end state to a relative state error at each clock edge (the reference's own flow,
    # finite differences of 1e-20)
    d = mp.mpf('1e-20')
    gain = []
    sc_end = _scales(xr)
    for k in range(int(round(T_GLOBAL / T))):
        a = R.solve(k * T) if k else dict(t=0, x=[mp.mpf(0), mp.mpf(5)], mode='on')
        sc = _scales([float(v) for v in a['x']])
        g = 0.
        for comp in (0, 1):
            with mp.workdps(R.DPS):             # the perturbation at the reference's precision
                x0 = list(a['x'])
                x0[comp] += d * mp.mpf(sc[comp])
                b = R.solve(T_GLOBAL, start=dict(t=a['t'], x=x0, mode=a['mode']))
                g += max(float(abs(b['x'][j] - ref['x'][j]) / d) / sc_end[j] for j in (0, 1))
        gain.append(g)
    bad = []
    for be in ('python', 'cpp'):
        sim = boost(be)
        bar = _local_bar(sim) * sum(gain)
        tally = _Tally()
        r = sim.transient(T_GLOBAL, nsamp=2)
        x = _state(sim, r)
        dev = _dev(x, xr)
        tally.add('end state', dev, bar, '%s engine %r reference %r' % (be, x.tolist(), xr.tolist()))
        _segment_checks(tally, be + ' from rest', _sliding(r), ref['segments'], bar, T_GLOBAL)
        print('[%s] %s from rest to %g s: end state within %.1e (bar %.1e = %g x sum of the sensitivities %.1f), '
              '%d sliding segments; worst ratio to the bar: %s'
              % ('FAIL' if tally.first else 'PASS', be, T_GLOBAL, dev, bar, _local_bar(sim), sum(gain),
                 len(_sliding(r)), tally.summary()))
        if tally.first:
            bad.append(be + ': ' + tally.failures())
    assert not bad, ' | '.join(bad)


def main():
    failed = 0
    for test in (test_reference_self_check, test_local_periods, test_global_from_rest):
        try:
            test()
        except Exception as e:  # noqa: BLE001
            failed += 1
            print('[FAIL] %s: %s: %s' % (test.__name__, type(e).__name__, str(e)[:600]))
    if failed:
        raise SystemExit(1)
    print('ALL SLIDING REFERENCE TESTS PASSED.')


if __name__ == '__main__':
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    main()
