"""Single decisions of the instantaneous solver (pwlsim.lcp), each on a small circuit that shows it, both backends.

- A nonlinear capacitor that starts on a breakpoint of its charge curve and is discharged leaves into the lower segment
  at the start itself: no segment event follows, and the charge is the closed form of an RC network.
- A switch closed onto a charged capacitor needs an impulse whatever the diodes do.  Beside two parallel ideal diodes,
  whose sharing is undetermined, the refusal still names the jump (SingularConfigError), not the diodes.

usage: python -B -m tests.core.test_engine_lines_instant"""
import math

import pwlsim as P
from tests.support import bars

T = 1e-3
BACKENDS = ('python', 'cpp') if P.cpp_available() else ('python',)


def test_charge_segment_left_at_the_start():
    current, resistance, capacitance = 1e-5, 1e7, 1e-9          # the segment below 0 V has 1 nF
    c = P.Circuit('charge curve left at its breakpoint')
    c.I('I', 'a', 0, current)
    c.CQ('C', 'a', 0, [(-10., -10e-9), (0., 0.), (5., 10e-9), (20., 100e-9)], v0=0.0)
    c.R('R', 'a', 0, resistance)
    expected = capacitance * current * resistance * math.expm1(-T / (resistance * capacitance))
    for backend in BACKENDS:
        r = P.Simulator(c, T, {}, backend=backend).transient(T, nsamp=8)
        assert len(r.events) == 0, (backend, r.events)
        bars.assert_agree(r.x1[0], expected, backend + ' charge', scale=abs(expected))
    print('[PASS] a charge breakpoint is left at the start without an event')


def test_required_jump_is_named_beside_parallel_diodes():
    c = P.Circuit('capacitor shorted beside parallel diodes')
    c.C('Ca', 'a', 0, 2e-6, v0=-10.)
    c.C('Cb', 'b', 0, 2e-6, v0=-5.)
    c.C('Cc', 'c', 0, 1e-6, v0=-10.)
    c.R('R', 'b', 0, 1e3)
    c.D('D1', 'b', 'a', 0.0, 0.0, P.INF)
    c.D('D2', 'b', 'a', 0.0, 0.0, P.INF)
    c.SW('S', 'c', 0, 0.0, P.INF, 'g')
    for backend in BACKENDS:
        try:
            P.Simulator(c, T, {'g': [(.3 * T, .6 * T)]}, backend=backend).transient(T, nsamp=8)
        except P.SingularConfigError as err:
            assert 'requires a state jump' in str(err), (backend, str(err))
        else:
            raise AssertionError(backend + ': an ideal switch closed onto a charged capacitor was not refused')
    print('[PASS] the required jump is named beside parallel ideal diodes')


def main():
    test_charge_segment_left_at_the_start()
    test_required_jump_is_named_beside_parallel_diodes()
    print('ALL INSTANTANEOUS-SOLVER LINE TESTS PASSED.')


if __name__ == '__main__':
    main()
