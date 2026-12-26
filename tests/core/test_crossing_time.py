"""The time gradient of a guard's zero crossing (events.crossing_time_gradient) and the guards that define the time of an
event (events.timing_guards).

An RC discharge x(t) = x0 exp(-t / tau) passes the level v at t = tau ln(x0 / v): d t / d x0 = tau / x0, the gradient of a
delayed trigger action on both backends.  A guard whose rate on the flow is the rounding of its terms defines no time.

The precise flow reads the last bits of an interval, below its Taylor level, as one point of a Taylor tile: a crossing
before that point is found there, one behind it, inside the same tile, belongs to the run that goes on.

A tank voltage A sin(w t + phase) that exceeds a level only for 1/25 of the base step around its peak crosses it at the
peak time less acos(level / A) / w, wherever the peak lies: between two points of the start scan, inside the first or a
later base step, inside a binary sub-step of the remainder.

    python -B -m tests.core.test_crossing_time"""
from types import SimpleNamespace

import numpy as np

import pwlsim as P
from pwlsim.constants import EV_DOFF, EV_IRR, EV_TRIG
from pwlsim.events import crossing_time_gradient, timing_guards
from tests.support import internals


def discharge(x0):
    """x0 exp(-t / 1 us) at node a while the switch is open"""
    c = P.Circuit('discharge')
    c.C('C', 'a', '0', 1e-9, v0=x0)
    c.R('R', 'a', '0', 1e3)
    c.SW('S', 'a', 'b', 1.0, P.INF, gate='g')
    c.R('Rb', 'b', '0', 1e3)
    return c


def test_delayed_action():
    tau, x0, level = 1e-6, 5.0, 2.0
    c = discharge(x0)
    for backend in ('python', 'cpp'):
        sim = P.Simulator(c, 1e-5, {}, backend=backend)
        sim.add_trigger('low', 'v(a)', 'g', 1, direction=-1, const=-level, delay=5e-6)
        run = sim.replay(np.array([x0]), 0.0, 2e-6, jac=True)
        (due, _, value, gradient), = run['pending']
        assert value == 1 and abs(due - 5e-6 - tau * np.log(x0 / level)) < 1e-9 * tau, (backend, due)
        assert abs(gradient[0] - tau / x0) < 1e-9 * tau / x0, (backend, gradient)
        assert not run['jac_bad'], backend


def test_last_tile():
    tau, x0, h = 1e-6, 5.0, 1e-7
    tail = h * 2.0 ** -26
    end = 3 * h + tail
    c = discharge(x0)
    c.C('Cf', 'f', '0', 1e-9)                   # at rest, beside the discharge: |M| h = 1e6 asks for the precise flow
    c.R('Rf', 'f', '0', 1e-4)
    for backend in ('python', 'cpp'):
        for part in (0.25, 0.75, 1.5):          # of the tail: inside it, and behind it in the same tile
            crossing = 3 * h + part * tail
            sim = P.Simulator(c, 100 * h, {}, steps=100, precision='full', backend=backend)
            sim.add_trigger('low', 'v(a)', 'g', 1, direction=-1, const=-x0 * np.exp(-crossing / tau), delay=5e-6)
            run = sim.replay(np.array([x0, 0.0]), 0.0, end)
            if backend == 'python':             # the tail is below the Taylor level
                assert all(d.precise.top < 26 for _, d in internals.cached_dynamics(sim))
            assert bool(run['pending']) == (part < 1), (backend, part, run['pending'])
            if part > 1:
                run = sim.replay(run['x'], end, end + h)
            (due, _, value, _), = run['pending']
            assert value == 1 and abs(due - 5e-6 - crossing) < 1e-4 * tail, (backend, part, due - 5e-6 - crossing)


def test_interior_maximum():
    h, A, C = 1e-7, 10.0, 1e-9
    w = 2 * np.pi / (100 * h)
    c = P.Circuit('tank')
    c.C('C', 'a', '0', C, v0=0.0)
    c.L('L', 'a', '0', 1 / (w * w * C))
    c.SW('S', 'a', 'b', 1.0, P.INF, gate='g')
    c.R('Rb', 'b', '0', 1e3)
    half = 0.02 * h
    for backend in ('python', 'cpp'):
        for peak in (0.3, 0.8, 7.4, 10.3, 10.56):                        # in base steps; the run is 10.7 long
            phase = np.pi / 2 - w * peak * h
            sim = P.Simulator(c, 100 * h, {}, steps=100, backend=backend)
            sim.add_trigger('top', 'v(a)', 'g', 1, const=-A * np.cos(w * half), delay=5e-6)
            start = {'C.v': A * np.sin(phase), 'L.i': -C * w * A * np.cos(phase)}
            run = sim.replay(np.array([start[name] for name in sim.state_names]), 0.0, 10.7 * h)
            assert len(run['pending']) == 1, (backend, peak, run['pending'])
            assert abs(run['pending'][0][0] - 5e-6 - (peak * h - half)) < 1e-6 * h, (backend, peak, run['pending'])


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
    test_last_tile()
    test_interior_maximum()
    test_tangent()
    test_order()
    print('ok')