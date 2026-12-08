"""A ChatteringError says which kind of chattering it is.

The chattering guard counts events whose times are within 4 x the event tolerance of the previous one as one
"instant" (max_same re-entries of a configuration, max_cascade events).  Two different things reach it:
  - a cycle of configurations at one instant (the resolution at that time does not settle), and
  - events at advancing times that accumulate faster than the event tolerance (sliding along a guard, Zeno-like).
The message names the kind: "all at the same time t" or "<k> distinct event times over <span> s".

Sliding of a trigger pair is recognised before either guard: two triggers firing in alternation 16 times while no
state moves by more than 1e-6 of its scale (integrate.SlidingWatch) is named as sliding with the pair.

Case: a zero-hysteresis comparator (triggers 'up' / 'dn' at v(a) = 1 V switch a discharge path on / off) slides
along v(a) = 1 V: every crossing reverses the slope at once, the crossings follow each other at ~2e-16 s.  Both
backends raise ChatteringError naming the sliding pair 'up' / 'dn'.

usage: python -B -m tests.core.test_chattering_kind"""
from __future__ import annotations

import os
import re
import sys


import pwlsim as P  # noqa: E402


def _message(be):
    c = P.Circuit('slide17')
    c.V('V1', 'in', '0', 10.0)
    c.R('R1', 'in', 'a', 1e3)
    c.C('C1', 'a', '0', 1e-9)
    c.SW('S1', 'a', 'b', 1.0, 1e9, gate='g')
    c.R('R2', 'b', '0', 10.0)
    sim = P.Simulator(c, 1e-5, {}, backend=be)
    sim.add_trigger('up', 'v(a)', 'g', 1, direction=1, const=-1.0)
    sim.add_trigger('dn', 'v(a)', 'g', 0, direction=-1, const=-1.0)
    try:
        sim.transient(1e-5, nsamp=10)
    except P.ChatteringError as e:
        other = 'cpp' if be == 'python' else 'python'
        assert sim.backend_stats()[other] == 0, '%s: the other backend ran' % be
        return str(e)
    raise AssertionError('%s: no ChatteringError' % be)


def test_sliding_is_named():
    msgs = {be: _message(be) for be in ('python', 'cpp')}
    for be, m in msgs.items():
        k = re.search(r'sliding at t = ([0-9.e+-]+) s: the triggers (\w+) and (\w+) fire in alternation (\d+) times', m)
        assert k and {k.group(2), k.group(3)} == {'up', 'dn'} and int(k.group(4)) == 16, (be, m)
        assert 0.0 < float(k.group(1)) < 1e-5, (be, m)
    print('[PASS] sliding comparator: both backends name the sliding pair (%s)' % msgs['cpp'][:80])


def main():
    test_sliding_is_named()
    print('ALL CHATTERING KIND TESTS PASSED.')


if __name__ == '__main__':
    main()
