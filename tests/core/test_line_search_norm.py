"""The Newton line search of steady_state accepts the same trials on both backends.

Both backends (periodic.py line_search_accepts / large_step_ok, periodic.cpp) measure a large step's trial residual
also in the CURRENT iterate's scales (r_base): a step beyond 10 state scales must halve it, a step beyond one state
scale must not more than double it.  The trial's OWN scales (running maxima of the trial period) grow with a large
step and make its residual small by themselves: in the case below a full step (lambda 1, step 3.5 scales) has a
residual of 0.75 in its own scales (base 0.78) and 2.66 in the base scales -- 3.4 times the base residual, so it is
rejected, and both backends take the same path.

Case: a gated half-bridge driving L + diode into an RC load with a node capacitance (period 10 us), steady state
from a start state of 1e-3 x a fixed random vector.

Charge pump: a diode whose current decays towards zero turns off when it reaches the rounding level of the voltages
it is computed from; its crossing rate c f is then rounding too (0 or a few ulp, depending on the last bit of a
state).  The vector field does not jump there, so the saltation matrix is the identity and the exact monodromy holds;
it must not be marked undefined (the finite-difference fallback then straddles the switching pattern and the Newton
correction is of order 1e8).  Reference: central differences of the period map.  The globalised Newton iteration
from a half-charged two-stage ladder then takes the same full steps on both backends, and every diode delivers the
load charge per period (charge balance of the ladder)."""
from __future__ import annotations

import math
import os
import sys


import numpy as np  # noqa: E402
import pwlsim as P  # noqa: E402

X0 = [0.0026522866971695454, -0.0008769082522563803, 0.0003735530621878692]


def _circuit():
    c = P.Circuit('rect')
    c.V('V1', 'in', '0', 10.0)
    c.SW('S', 'in', 'a', 0.1, 1e9, gate='clk')
    c.SW('S2', 'a', '0', 0.1, 1e9, gate='clkn')
    c.L('L', 'a', 'b', 1e-4)
    c.D('D1', 'b', 'out', 0.7, 0.01, 1e9)
    c.C('C2', 'out', '0', 1e-6)
    c.R('RL', 'out', '0', 1e3)
    c.C('Cb', 'b', '0', 1e-9)
    return c, {'clk': [(0.0, 0.5e-5)], 'clkn': [(0.5e-5, 1e-5)]}


def test_same_newton_path():
    """same iterations, modes and orbit on both backends"""
    out = {}
    for be in ('python', 'cpp'):
        ckt, gates = _circuit()
        sim = P.Simulator(ckt, 1e-5, gates, backend=be)
        r = sim.steady_state(tol=1e-9, x0=X0)
        other = 'cpp' if be == 'python' else 'python'
        assert sim.backend_stats()[other] == 0, '%s: the other backend ran' % be
        out[be] = (r.info['iterations'], list(r.info['modes']), np.asarray(r.x0, float))
    (ip, mp_, xp), (ic, mc, xc) = out['python'], out['cpp']
    assert ip == ic and mp_ == mc, (ip, ic, mp_, mc)
    assert np.max(np.abs(xp - xc) / np.maximum(np.abs(xp), 1e-3)) < 1e-7, (xp, xc)
    print('[PASS] same Newton path on both backends: %d iterations' % ic)


def _pump(be):
    """two-stage half-wave Cockcroft-Walton ladder (0.1 F stages, diodes 0 V / 0.25 mOhm / open), driven by
    +2 V on (0.1, 0.125) and -2 V on (0.6, 0.625) of a 1 s period, 0 V otherwise; the load draws 1 mC from the top
    on (0.30, 0.45)"""
    c = P.Circuit('pump')
    c.V('E', 'plus', '0', 2.0)
    c.V('N', '0', 'minus', 2.0)
    for sw, rail in (('H', 'plus'), ('Z', '0'), ('B', 'minus')):
        c.SW(sw, rail, 'drive', 0.0, math.inf, gate=sw)
    for j in (1, 2):
        pump, store = ('drive', '0') if j == 1 else ('p1', 's1')
        c.C('P%d' % j, 'p%d' % j, pump, 0.1)
        c.C('S%d' % j, 's%d' % j, store, 0.1)
        c.D('clamp%d' % j, store, 'p%d' % j, 0.0, 2.5e-4, math.inf)
        c.D('transfer%d' % j, 'p%d' % j, 's%d' % j, 0.0, 2.5e-4, math.inf)
    c.I('J', 'sink', '0', 0.001 / 0.15)
    c.SW('draw', 's2', 'sink', 0.0, math.inf, gate='draw')
    c.SW('bypass', '0', 'sink', 0.0, math.inf, gate='bypass')
    gates = {'H': [(0.1, 0.125)], 'B': [(0.6, 0.625)], 'Z': [(0.0, 0.1), (0.125, 0.6), (0.625, 1.0)],
             'draw': [(0.30, 0.45)], 'bypass': [(0.0, 0.30), (0.45, 1.0)]}
    return P.Simulator(c, 1.0, gates, steps=24, backend=be)


# the second Newton iterate of the two-stage pump from the half-charged start (P1, S1, P2, S2) and the one before
# it (whose end configuration is the iterate's start configuration): its clamp diode turns off at t = 0.6008 with a
# current of rounding size
PUMP_X1 = [2.4314105923322753, 3.5285894193308955, 4.0735353200762034, 2.976356502728387]
PUMP_X2 = [1.9764253574404385, 3.9240402861342245, 3.9476149286937856, 3.9399999999999986]


def test_rounding_level_turn_off():
    """the monodromy at the iterate is defined on both backends and equals central differences of the map"""
    for be in ('python', 'cpp'):
        sim = _pump(be)
        k1 = sim.replay(np.array(PUMP_X1), 0.0, 1.0, jac=True)['key']
        o = sim.replay(np.array(PUMP_X2), 0.0, 1.0, key0=k1, jac=True)
        assert not o['jac_bad'], '%s: Jacobian marked undefined' % be
        J = np.asarray(o['Jz'])[:4, :4]
        Jd = np.empty((4, 4))
        for j in range(4):
            h = 1e-6 * abs(PUMP_X2[j])
            xp, xm = np.array(PUMP_X2), np.array(PUMP_X2)
            xp[j] += h
            xm[j] -= h
            Jd[:, j] = (sim.replay(xp, 0.0, 1.0, key0=k1)['x'] - sim.replay(xm, 0.0, 1.0, key0=k1)['x']) / (2 * h)
        err = float(np.max(np.abs(J - Jd)))
        assert err < 1e-6, (be, err, J, Jd)
        print('[PASS] %s: pump turn-off at rounding-level current: exact monodromy defined, central differences '
              'agree (%.1e)' % (be, err))


def test_pump_newton_path():
    """the half-charged two-stage pump: full Newton steps, no failed step, the same iterates on both backends;
    each diode carries the load charge 1 mC per period"""
    out = {}
    seed = {'P1': 1.0, 'S1': 2.0, 'P2': 2.0, 'S2': 2.0}
    for be in ('python', 'cpp'):
        sim = _pump(be)
        r = sim.steady_state(x0=seed, origin=0, tol=1e-10, nsamp=40, route='newton', orbit='any')
        info = r.info
        assert info['newton_failures'] == 0 and info['ptc_steps'] == 0, (be, info['modes'])
        for d in ('clamp1', 'transfer1', 'clamp2', 'transfer2'):
            # a capacitor charge is resolved to C tol V = 0.1 F x 1e-10 x 4 V
            q = r.integral(d + '.i')
            assert abs(q - 1e-3) <= 4e-11, (be, d, q)
        out[be] = (info['iterations'], np.asarray(r.x0, float), info['history'])
    (ip, xp, hp), (ic, xc, hc) = out['python'], out['cpp']
    assert ip == ic, (ip, ic, hp, hc)
    assert np.max(np.abs(xp - xc)) < 1e-12, (xp, xc)
    print('[PASS] half-charged two-stage pump: %d full Newton steps on both backends, 1 mC per diode' % ic)


def main():
    test_same_newton_path()
    test_rounding_level_turn_off()
    test_pump_newton_path()
    print('ALL LINE-SEARCH NORM TESTS PASSED.')


if __name__ == '__main__':
    main()
