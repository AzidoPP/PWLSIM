"""A periodic steady state of a circuit with a conserved quantity holds that quantity at the value of the user's
initial state, on both backends.

The period map of a circuit with a node group no element can carry current into (in the configurations the orbit
visits) keeps the group's charge: it has a multiplier exactly 1 and every charge has its own periodic orbit, so the
plain Newton system is singular there.  The conserved quantities are found from the circuit graph (conserved.py,
periodic.cpp conserved_quantities), held by a bordered Newton system and reported in info['conserved'].

Cases: floating node m between C1 and C2 behind a switch (charge); two inductors in parallel (flux of their loop);
node m grounded by an ideal switch (roff = inf) -- it can conduct, so nothing is conserved in every configuration
and nothing is held (whether or not the gate schedule closes it).

usage: python -B -m tests.core.test_conserved_quantity"""
from __future__ import annotations

import os
import sys


import numpy as np  # noqa: E402
import pwlsim as P  # noqa: E402

T = 1e-5
C1, C2 = 1e-6, 2.2e-6


def floating(ground_switch=False):
    c = P.Circuit('floating')
    c.V('V1', 'in', '0', 10.0)
    c.SW('S', 'in', 'a', 0.1, 1e9, gate='clk')
    c.R('R1', 'a', '0', 100.0)
    c.C('C1', 'a', 'm', C1)
    c.C('C2', 'm', '0', C2)
    if ground_switch:
        c.SW('S2', 'm', '0', 1.0, float('inf'), gate='g2')
    return c


def parallel_inductors():
    c = P.Circuit('lloop')
    c.V('V1', 'in', '0', 10.0)
    c.SW('S', 'in', 'a', 0.1, 1e9, gate='clk')
    c.R('R1', 'a', '0', 100.0)
    c.L('L1', 'a', 'b', 1e-4)
    c.L('L2', 'a', 'b', 2.2e-4)
    c.R('R2', 'b', '0', 10.0)
    return c


def _solve(ckt, gates, be, x0, start=None):
    sim = P.Simulator(ckt, T, gates, backend=be)
    if start is not None:
        sim.steady_start = start          # 'settled' / 'direct'
    # the settled start is a start mode of route 'newton' (the time evolution of route 'evolve' settles by itself)
    r = sim.steady_state(tol=1e-9, x0=x0, route='newton' if start == 'settled' else None)
    other = 'cpp' if be == 'python' else 'python'
    assert sim.backend_stats()[other] == 0, '%s: the other backend ran' % be
    return sim, r


def _check(name, ckt, gates, x0, weights, expect_label):
    """both backends: the same orbit, the quantity sum w_i x_i kept at its initial value and reported"""
    xs = {}
    for be in ('python', 'cpp'):
        sim, r = _solve(ckt, gates, be, x0)
        x = np.asarray(r.x0, float)
        idx = [sim.state_names.index(k) for k in weights]
        w = np.array(list(weights.values()))
        x_init = np.array([x0.get(k, 0.0) for k in weights]) if x0 else np.zeros(len(weights))
        q0, q = float(w @ x_init), float(w @ x[idx])
        scale = float(np.abs(w) @ np.abs(x[idx])) + abs(q0)
        assert abs(q - q0) <= 1e-12 * scale, '%s %s: quantity %r, initial %r' % (name, be, q, q0)
        held = r.info.get('conserved')
        assert held and held[0][0] == expect_label and abs(held[0][1] - q0) <= 1e-15 * scale, \
            '%s %s: info conserved %r' % (name, be, held)
        xs[be] = x
    sc = np.maximum(np.abs(xs['python']), 1e-3 * np.max(np.abs(xs['python'])))
    d = float(np.max(np.abs(xs['cpp'] - xs['python']) / sc))
    assert d <= 1e-9, '%s: backends differ by %.3e (python %r, cpp %r)' % (name, d, xs['python'], xs['cpp'])
    print('[PASS] %s: quantity kept at %.6g on both backends (|cpp - py| %.1e)' % (name, q0, d))


def test_floating_charge():
    gates = {'clk': [(0.0, 0.5 * T)]}
    w = {'C1.v': -C1, 'C2.v': C2}
    _check('floating, default start', floating(), gates, None, w, 'charge of node group [m]')
    _check('floating, user start', floating(), gates, {'C1.v': 1000.0, 'C2.v': 2000.0}, w,
           'charge of node group [m]')


def test_flux_loop():
    gates = {'clk': [(0.0, 0.5 * T)]}
    _check('parallel inductors', parallel_inductors(), gates, {'L1.i': 0.3, 'L2.i': -0.1},
           {'L1.i': -1e-4, 'L2.i': 2.2e-4}, 'flux of loop [L2, L1]')     # L2 from a to b, L1 back


def test_structural_only():
    """node m grounded by an ideal switch (roff = inf) that closes for part of the period: it can conduct, nothing is
    conserved, nothing held, both backends agree"""
    xs = {}
    for be in ('python', 'cpp'):
        _, r = _solve(floating(True), {'clk': [(0.0, 0.5 * T)], 'g2': [(0.6 * T, 0.7 * T)]}, be,
                      {'C1.v': 1000.0, 'C2.v': 2000.0})
        assert r.info.get('conserved') == [], '%s: held %r' % (be, r.info.get('conserved'))
        xs[be] = np.asarray(r.x0, float)
    d = float(np.max(np.abs(xs['cpp'] - xs['python']) / np.maximum(np.abs(xs['python']), 1e-3)))
    assert d <= 1e-9, d
    print('[PASS] ideal ground switch: nothing held, backends agree (%.1e)' % d)


def test_orbit_conserved():
    """the same ideal switch never closed by the gate schedule: m floats along this orbit only
    (conserved in the configurations the orbit visits, not in every configuration).  Newton starts from a settled
    switching pattern (Simulator.steady_start = 'settled'; the default 'direct' does not hold it): the pattern's
    configurations are the visited
    set of the solution, so the charge of m is held (at the start's value: the first iterate of a warm start is taken
    as settled) and both backends give the same orbit -- the floating probe's orbit with the same charge, 3.4e-3 C
    (without the holding the singular Newton system leaves the choice to the rounding)."""
    xs = {}
    x0 = {'C1.v': 1000.0, 'C2.v': 2000.0}
    q0 = C2 * 2000.0 - C1 * 1000.0
    for be in ('python', 'cpp'):
        sim, r = _solve(floating(True), {'clk': [(0.0, 0.5 * T)], 'g2': []}, be, x0, start='settled')
        held = r.info.get('conserved')
        assert held and held[0][0] == 'charge of node group [m] (along the orbit)', '%s: held %r' % (be, held)
        x = np.asarray(r.x0, float)
        q = C2 * x[sim.state_names.index('C2.v')] - C1 * x[sim.state_names.index('C1.v')]
        assert abs(q - q0) <= 1e-12 * abs(q0) and abs(held[0][1] - q0) <= 1e-12 * abs(q0), \
            '%s: charge %r, held %r, start %r' % (be, q, held, q0)
        assert r.info.get('pattern_settled') is True and r.info.get('start') == 'settled', r.info
        xs[be] = x
    d = float(np.max(np.abs(xs['cpp'] - xs['python']) / np.maximum(np.abs(xs['python']), 1e-3)))
    assert d <= 1e-9, '%r %r' % (xs['python'], xs['cpp'])
    print('[PASS] ideal ground switch never closed: charge of m held along the orbit at %.6g, backends agree (%.1e)'
          % (q0, d))


def main():
    failed = 0
    for test in (test_floating_charge, test_flux_loop, test_structural_only, test_orbit_conserved):
        try:
            test()
        except Exception as e:  # noqa: BLE001
            failed += 1
            print('[FAIL] %s: %s: %s' % (test.__name__, type(e).__name__, e))
    if failed:
        raise SystemExit(1)
    print('ALL CONSERVED-QUANTITY TESTS PASSED.')


if __name__ == '__main__':
    main()
