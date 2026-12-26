"""The time gradient of a guard's zero crossing (events.crossing_time_gradient) and the guards that define the time of an
event (events.timing_guards).

An RC discharge x(t) = x0 exp(-t / tau) passes the level v at t = tau ln(x0 / v): d t / d x0 = tau / x0, the gradient of a
delayed trigger action on both backends.  A guard whose rate on the flow is the rounding of its terms defines no time.

    python -B -m tests.core.test_crossing_time"""
from types import SimpleNamespace

import numpy as np

import pwlsim as P
from pwlsim.constants import EV_DOFF, EV_IRR, EV_TRIG
from pwlsim.events import crossing_time_gradient, timing_guards


def test_delayed_action():
    tau, x0, level = 1e-6, 5.0, 2.0
    c = P.Circuit('discharge')
    c.C('C', 'a', '0', 1e-9, v0=x0)
    c.R('R', 'a', '0', 1e3)
    c.SW('S', 'a', 'b', 1.0, P.INF, gate='g')
    c.R('Rb', 'b', '0', 1e3)
    for backend in ('python', 'cpp'):
        sim = P.Simulator(c, 1e-5, {}, backend=backend)
        sim.add_trigger('low', 'v(a)', 'g', 1, direction=-1, const=-level, delay=5e-6)
        run = sim.replay(np.array([x0]), 0.0, 2e-6, jac=True)
        (due, _, value, gradient), = run['pending']
        assert value == 1 and abs(due - 5e-6 - tau * np.log(x0 / level)) < 1e-9 * tau, (backend, due)
        assert abs(gradient[0] - tau / x0) < 1e-9 * tau / x0, (backend, gradient)
        assert not run['jac_bad'], backend


def test_tangent():
    flow, J = np.array([1.0, 1.0, 0.0]), np.eye(3)
    assert np.allclose(crossing_time_gradient(np.array([2.0, -1.0, 1.0]), flow, J), [-2.0, 1.0, -1.0])
    for rate in (0.0, 1e-13):
        assert crossing_time_gradient(np.array([1.0 + rate, -1.0, 1.0]), flow, J) is None, rate


def test_order():
    """three guards of one event zero at 0.75, 0.25 and 0.5 of the bracket, one ahead of its zero, a recovery guard"""
    a = SimpleNamespace(Cev=np.array([[1.0, -0.75], [1.0, -0.25], [1.0, -0.5], [1.0, -2.0], [1.0, 0.0]]),
                        ev_kind=np.array([EV_TRIG, EV_DOFF, EV_TRIG, EV_DOFF, EV_IRR]))
    a.Cabs = np.abs(a.Cev)
    z = np.array([1.0, 1.0])
    event = SimpleNamespace(z=z, zlo=np.array([0.0, 1.0]))
    assert timing_guards(a, event, range(5), z) == [1, 2, 0]
    assert timing_guards(a, event, [3], z) == [3] and timing_guards(a, event, [4], z) == [4]


if __name__ == '__main__':
    test_delayed_action()
    test_tangent()
    test_order()
    print('ok')