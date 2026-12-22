"""The configuration at an instant does not decide a charge-controlled diode by the sign of a round-off stored charge.

A conducting diode with stored charge q > 0 is recovering (its current is not checked: reverse current is allowed
while the charge lasts).  A charge that is zero up to round-off (+-1e-29 C, e.g. after a q = 0 turn-off located
within the event tolerance) counts as zero within the floor of the engine's own q = 0 guard (CIRCUIT_SCALE_FLOOR x
charge scale), and a diode without stored charge is checked by its current like any diode: both signs give the same
event list on both backends.

Case: V1 = -2 V drives the tau diode D1 through 1 Ohm; the run starts with D1 conducting (key0) and q0 = +-1e-29 C, so its
on-state current is -2.7 A; a second tau diode D2 conducts forward with 1 nC (the circuit's charge scale, 1 nC; the
zero band is 1e-12 of it).

usage: python -B -m tests.core.test_resolution_charge_zero"""
from __future__ import annotations

import os
import sys


import pwlsim as P  # noqa: E402
from tests.support.outcomes import assert_same_outcome  # noqa: E402


def _circuit():
    c = P.Circuit('q0_sign')
    c.V('V1', 'in', '0', -2.0)
    c.R('R1', 'in', 'a', 1.0)
    c.D('D1', 'a', '0', vf=0.7, ron=0.01, roff=1e6, tau=1e-6)
    c.C('Cj', 'a', '0', 1e-12)
    # a second tau diode conducting forward with a stored charge of 1 nC: the circuit's charge scale
    c.V('V2', 'in2', '0', 2.0)
    c.R('R2', 'in2', 'b', 1.0)
    c.D('D2', 'b', '0', vf=0.7, ron=0.01, roff=1e6, tau=1e-6)
    return c


def _run(be, q0):
    sim = P.Simulator(_circuit(), 1e-6, {}, backend=be)
    names = list(sim.state_names)
    x0 = [0.0] * len(names)
    x0[names.index('D1.q')] = q0
    x0[names.index('D2.q')] = 1e-9
    r = sim.transient(1e-6, x0=x0, key0=(1, 1), nsamp=10)
    other = 'cpp' if be == 'python' else 'python'
    assert sim.backend_stats()[other] == 0, '%s: the other backend ran' % be
    return r


def test_sign_independent():
    """q0 = +1e-29 and -1e-29: same events and final configuration, on both backends"""
    out = {}
    for be in ('python', 'cpp'):
        for q0 in (1e-29, -1e-29):
            out[(be, q0)] = _run(be, q0)
    ref = out[('python', 1e-29)]
    for case, r in out.items():
        assert_same_outcome(ref, r, '%s q0 = %g' % case)
    # D1 without stored charge and at -2.7 A does not conduct; D2 (1 nC, +1.3 A) keeps conducting
    key = tuple(int(v) for v in ref.final_key)
    assert key == (0, 1) and not ref.events, (key, ref.events)
    print('[PASS] resolution independent of the sign of a round-off stored charge: configuration %r, no event' % (key,))


def main():
    test_sign_independent()
    print('ALL RESOLUTION CHARGE-ZERO TESTS PASSED.')


if __name__ == '__main__':
    main()
