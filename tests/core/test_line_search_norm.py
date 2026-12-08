"""The Newton line search of steady_state accepts the same trials on both backends.

Both backends (periodic.py line_search_accepts / large_step_ok, periodic.cpp) measure a large step's trial residual
also in the CURRENT iterate's scales (r_base): a step beyond 10 state scales must halve it, a step beyond one state
scale must not more than double it.  The trial's OWN scales (running maxima of the trial period) grow with a large
step and make its residual small by themselves: in the case below a full step (lambda 1, step 3.5 scales) has a
residual of 0.75 in its own scales (base 0.78) and 2.66 in the base scales -- 3.4 times the base residual, so it is
rejected, and both backends take the same path.

Case: a gated half-bridge driving L + diode into an RC load with a node capacitance (period 10 us), steady state
from a start state of 1e-3 x a fixed random vector."""
from __future__ import annotations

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


def main():
    test_same_newton_path()
    print('ALL LINE-SEARCH NORM TESTS PASSED.')


if __name__ == '__main__':
    main()
