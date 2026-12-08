"""A steady state with a held conserved quantity converges to the solver tolerance on both backends.

Circuit (a transformer port test reproduced as a netlist): an ideal half bridge (two switches,
ron 1 mOhm, roff 1 GOhm, no dead time) drives a transformer equivalent (series R, leakage L with parallel R,
magnetising L with core R, ideal 6:540 transformer) whose secondary floats: the secondary node group is joined to the
primary side and to ground only by capacitors, so its charge is conserved in every configuration and is held at the
user's value (0) by the bordered Newton system.

What the test checks:
1. The border rows of the held quantities are normalised (a charge in circuit units, 1e-8 C, against the
   dimensionless O(1) entries of the scaled Newton matrix would let the least-squares solve trade the held row away).
2. The convergence measure r is the residual of the equations the bordered system solves: F / sc without the held
   directions, plus |g| / |C sc|.  C (J - I) = 0 exactly, so no Newton step changes C F; its computed value is the
   period map's rounding along a direction with multiplier 1 (-1.84e-16 C per period on a plate charge sum of
   1.0e-8 C, larger the stiffer the switch: ron 1 mOhm -> 1 Ohm takes it 1.9e-8 -> 1.1e-11 in scaled units).  The
   removed part is reported as info['conserved_residual'].

test_unconserved_held_quantity: the removed part must be rounding, at most 30 x its rounding scale eps |lambda|max T
of the period map (info['conserved_rounding']); a held quantity that the circuit does not conserve (here: a leak
hidden from the conservation graph) is a ConvergenceError, not a converged orbit.

usage: python -B -m tests.core.test_held_residual"""
from __future__ import annotations

import os
import sys


import numpy as np  # noqa: E402
import pwlsim as P  # noqa: E402

T = 5e-5
# capacitors (name, n1, n2, C): the winding-capacitance network of the transformer equivalent
CAPS = [('Cas2', 'a', 's2', 4.836674760567816e-12), ('C0s2', '0', 's2', 4.836674760567816e-12),
        ('Cas1', 'a', 's1', 3.713960394737673e-12), ('C0s1', '0', 's1', 3.713960394737673e-12),
        ('Ca0', 'a', '0', 9.01470380625949e-13), ('Cs2s1', 's2', 's1', 4.3677315453766235e-12),
        ('Cs20', 's2', '0', 1.6207488612160756e-12), ('Cs10', 's1', '0', 1.9812358931611084e-12)]
GROUP = ('ra', 's1', 'l0', 'l1', 'sw', 's2')     # the floating secondary


def floating_secondary(ron=1e-3):
    c = P.Circuit('floating secondary')
    c.V('Vp', 'vp', '0', 12.0)
    c.V('Vn', '0', 'vn', 12.0)
    c.SW('S1', 'vp', 'a', ron=ron, roff=1e9, gate='g1')
    c.SW('S2', 'a', 'vn', ron=ron, roff=1e9, gate='g2')
    c.R('RP', 'a', 'pa', 0.011443727263998697)
    c.L('LlP', 'pa', 'pl', 1.0398870488564623e-06)
    c.R('RlP', 'pa', 'pl', 223.47396599459773)
    c.L('LkP', 'pl', 'pw', 2.426403113998412e-06)
    c.R('RS', 'ra', 's1', 22.781521485375205)
    c.L('LlS0', 'ra', 'l0', 0.0011527090681708152)
    c.R('RlS0', 'ra', 'l0', 7382.472906216358)
    c.L('LlS1', 'l0', 'l1', 0.0011527090681708152)
    c.R('RlS1', 'l0', 'l1', 11680.38770046643)
    c.L('LkS', 'l1', 'sw', 0.0015369454242277537)
    c.L('Lm', 'pw', '0', 4.4990587913777036e-05)
    c.R('Rcore', 'pw', '0', 1535.157001011715)
    c.XF('X', [('pw', '0', 6.0), ('sw', 's2', 540.0)])
    for nm, a, b, C in CAPS:
        c.C(nm, a, b, C)
    c.R('RL', 's1', 's2', 2e5)
    return c


def group_charge(sim, x):
    """plate charge of the secondary group (the held quantity) and the sum of |plate charges|"""
    q, s = 0.0, 0.0
    for nm, a, b, C in CAPS:
        ia, ib = a in GROUP, b in GROUP
        if ia == ib:
            continue
        v = x[sim.state_names.index(nm + '.v')]
        q += (C if ia else -C) * v
        s += abs(C * v)
    return q, s


def test_floating_secondary():
    gates = {'g1': [(0.0, 0.5 * T)], 'g2': [(0.5 * T, T)]}
    out = {}
    for be in ('python', 'cpp'):
        sim = P.Simulator(floating_secondary(), T, gates, backend=be)
        r = sim.steady_state(tol=1e-9, nsamp=200)
        other = 'cpp' if be == 'python' else 'python'
        assert sim.backend_stats()[other] == 0, '%s: the other backend ran' % be
        x = np.asarray(r.x0, float)
        q, s = group_charge(sim, x)
        held = r.info.get('conserved')
        assert held and held[0][0].startswith('charge of node group [') and held[0][1] == 0.0, '%s: %r' % (be, held)
        assert abs(q) <= 1e-12 * s, '%s: group charge %.3e C (plate charges %.3e C), held at 0' % (be, q, s)
        assert r.info['residual'] <= 1e-9 and r.info['error_estimate'] <= 1e-9, (be, r.info['residual'],
                                                                                  r.info['error_estimate'])
        cr = r.info.get('conserved_residual')
        assert cr is not None and np.isfinite(cr), '%s: conserved_residual %r' % (be, cr)
        cs = r.info.get('conserved_rounding')      # its rounding scale; the check allows 30 x
        assert cs is not None and 0.0 < cs and cr <= 30.0 * cs, '%s: conserved_rounding %r' % (be, cs)
        pin = -r.power('Vp') - r.power('Vn')
        out[be] = (x, pin, r.info['iterations'], cr, q / s)
    (xp, pp, ip, cp, qp), (xc, pc, ic, cc, qc) = out['python'], out['cpp']
    sc = np.maximum(np.abs(xp), 1e-3 * np.max(np.abs(xp)))
    d = float(np.max(np.abs(xc - xp) / sc))
    assert d <= 1e-8 and abs(pc / pp - 1) <= 1e-9, 'backends differ: states %.3e, power %.6g / %.6g' % (d, pp, pc)
    print('[PASS] floating secondary: converged on both backends (iterations %d / %d), group charge held at 0 '
          '(%.1e / %.1e of the plate charges), P_in %.6g W, |cpp - py| %.1e; conserved_residual %.2e / %.2e'
          % (ip, ic, qp, qc, pp, d, cp, cc))


def _hide_leak(net_names=('s2', 'vb')):
    """conservation graph without the resistor between the two nodes: the group looks floating although it is not"""
    import pwlsim.conserved as PC
    import pwlsim.periodic as PP
    orig = PC.conservation_graph

    def lying(net):
        g = orig(net)
        a, b = (net.nid[nm] for nm in net_names)
        g['charge_edges'] = [ce for ce in g['charge_edges'] if not ({ce[0], ce[1]} == {a, b} and ce[2] < 0)]
        return g
    PC.conservation_graph = lying           # C++ backend: _cpp_backend._set_conservation_graph imports it per engine
    PP.conservation_graph = lying           # Python backend: bound in periodic at import
    return lambda: (setattr(PC, 'conservation_graph', orig), setattr(PP, 'conservation_graph', orig))


def test_unconserved_held_quantity():
    """the component removed from r must be rounding.  A resistor RLEAK (1e11 Ohm) from the secondary
    group to a 100 V source is hidden from the conservation graph, so the solvers hold the group charge at 0 although
    the circuit does not conserve it.  The per-period charge through RLEAK is then a real residual along the held
    direction (conserved_residual 2.3e-6), not rounding (eps |lambda|max T = 1.9e-9 with ron 1 Ohm).  Expected:
    ConvergenceError naming the held quantity, both backends (a residual measure without the held component and no
    check would report this orbit as converged with the group charge held at 0).  (With ron 1 mOhm the rounding scale is 1.9e-6 and a leak of this size is not distinguishable from
    rounding: no measure can see a non-conservation below the precision of the period map.)"""
    gates = {'g1': [(0.0, 0.5 * T)], 'g2': [(0.5 * T, T)]}
    restore = _hide_leak()
    try:
        for be in ('python', 'cpp'):
            c = floating_secondary(ron=1.0)
            c.V('Vb', 'vb', '0', 100.0)
            c.R('RLEAK', 's2', 'vb', RLEAK)
            sim = P.Simulator(c, T, gates, backend=be)
            try:
                r = sim.steady_state(tol=1e-9, nsamp=200)
            except P.ConvergenceError as e:
                msg = str(e)
                assert 'held conserved quantities (charge of node group [' in msg and 'above rounding' in msg, \
                    '%s: ConvergenceError for another reason: %s' % (be, msg[:300])
                print('[PASS] %s: a held quantity that is not conserved is reported: %s' % (be, msg[:160]))
                continue
            raise AssertionError('%s: converged (residual %.2e, conserved_residual %.2e, held %r) although the held '
                                 'charge leaks through RLEAK' % (be, r.info['residual'],
                                                                r.info.get('conserved_residual', float('nan')),
                                                                r.info.get('conserved')))
    finally:
        restore()


RLEAK = 1e11


def main():
    failed = 0
    for test in (test_floating_secondary, test_unconserved_held_quantity):
        try:
            test()
        except Exception as e:  # noqa: BLE001
            failed += 1
            print('[FAIL] %s: %s: %s' % (test.__name__, type(e).__name__, str(e)[:600]))
    if failed:
        raise SystemExit(1)
    print('ALL HELD-RESIDUAL TESTS PASSED.')


if __name__ == '__main__':
    main()
