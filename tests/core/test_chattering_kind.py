"""A zero-hysteresis trigger pair that reverses its own guard slides; the chattering guard names what it refuses.

The chattering guard counts events whose times are within 4 x the event tolerance of the previous one as one
"instant" (max_same re-entries of a configuration, max_cascade events).  Two different things reach it:
  - a cycle of configurations at one instant (the resolution at that time does not settle), and
  - events at advancing times that accumulate faster than the event tolerance (Zeno-like).
The message names the kind: "all at the same time t" or "<k> distinct event times over <span> s".

Sliding of a trigger pair is recognised before either guard (cpp/src/sliding.cpp): two triggers firing in
alternation, adjacent in time, with the state still, enter a Filippov sliding segment (docs/reference.md).

Case: a zero-hysteresis comparator (triggers 'up' / 'dn' at v(a) = 1 V switch a discharge path on / off) reaches
v(a) = 1 V and stays there: every crossing reverses the slope at once.  The record has one sliding segment from
the first crossing to the end of the run, v(a) = 1 V on it (to the rounding of the guard), lam = the on-share of the
discharge path S1 + R2 (the side the rising trigger 'up' switches to) from the current balance:
(V1 - 1) / R1 = lam 1 / (1 + R2), lam = 0.099 (the off-state leakage of S1 shifts it by 1e-8); its entry time and the average of
v(a) are the closed form of the charging before it.

usage: python -B -m tests.core.test_chattering_kind"""
from __future__ import annotations

import math

import pwlsim as P  # noqa: E402


def _run(be):
    c = P.Circuit('slide17')
    c.V('V1', 'in', '0', 10.0)
    c.R('R1', 'in', 'a', 1e3)
    c.C('C1', 'a', '0', 1e-9)
    c.SW('S1', 'a', 'b', 1.0, 1e9, gate='g')
    c.R('R2', 'b', '0', 10.0)
    sim = P.Simulator(c, 1e-5, {})
    sim.add_trigger('up', 'v(a)', 'g', 1, direction=1, const=-1.0)
    sim.add_trigger('dn', 'v(a)', 'g', 0, direction=-1, const=-1.0)
    r = sim.transient(1e-5, nsamp=10)
    return r


def test_sliding_segment():
    for be in ('cpp',):
        r = _run(be)
        sl = [e for e in r.events if e.get('kind') == 'sliding']
        assert len(sl) == 1 and 0.0 < sl[0]['t'] < 1e-5 and abs(sl[0]['t_end'] - 1e-5) <= 1e-15, (be, sl)
        # on the segment v(a) = 1 V: R1 carries (V1 - 1) / R1 = 9 mA, the path S1 + R2 carries lam x 1 V / 11 ohm
        lam = 9e-3 * (1.0 + 10.0) / 1.0
        # lam is the share of the side the rising trigger 'up' switches to: the discharge path on
        for v_ in (sl[0]['lam_min'][0], sl[0]['lam_max'][0]):
            assert abs(v_ - lam) <= 1e-6 * lam, (be, sl, lam)
        va = r.value('v(a)', 'end')
        assert abs(va - 1.0) <= 1e-12, (be, va)
        # before it C1 charges through R1 beside the open path, to final with tau
        G, Goff = 1e-3, 1.0 / (1e9 + 10.0)
        final, tau = 10.0 * G / (G + Goff), 1e-9 / (G + Goff)
        t1 = tau * math.log(final / (final - 1.0))
        assert abs(sl[0]['t'] - t1) <= 1e-12 * 1e-5, (be, sl[0]['t'], t1)
        mean = (final * t1 - tau * 1.0 + (1e-5 - t1) * 1.0) / 1e-5
        assert abs(r.avg('v(a)') - mean) <= 1e-12, (be, r.avg('v(a)'), mean)
    print('[PASS] sliding comparator: one segment from t = %.6g s, v(a) = 1 V, lam = %.6g' % (t1, lam))


def main():
    test_sliding_segment()
    print('ALL CHATTERING KIND TESTS PASSED.')


if __name__ == '__main__':
    main()
