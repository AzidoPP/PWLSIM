"""The time gradient of a guard's zero crossing.

An RC discharge x(t) = x0 exp(-t / tau) passes the level v at t = tau ln(x0 / v): d t / d x0 = tau / x0, the gradient of a
delayed trigger action.

The precise flow reads the last bits of an interval, below its Taylor level, as one point of a Taylor tile: a crossing
before that point is found there, one behind it, inside the same tile, belongs to the run that goes on.

A tank voltage A sin(w t + phase) that exceeds a level only for 1/25 of the base step around its peak crosses it at the
peak time less acos(level / A) / w, wherever the peak lies: between two points of the start scan, inside the first or a
later base step, inside a binary sub-step of the remainder.

A switch that a comparator opens at half the voltage of a capacitor charged through r C: the crossing is located to the finest
step of the event search, T / 200 2^-50 = 4.4e-21 s here, in which a capacitor of r C = 1e-20 s still moves.  The open switch
holds the error: reported and warned of, with a bound of it, by every kind of run; none in precision='full', and none where the
capacitor stays connected and settles.

    python -B -m tests.core.test_crossing_time"""
import warnings

import numpy as np

import pwlsim as P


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
    sim = P.Simulator(c, 1e-5, {})
    sim.add_trigger('low', 'v(a)', 'g', 1, direction=-1, const=-level, delay=5e-6)
    run = sim.replay(np.array([x0]), 0.0, 2e-6, jac=True)
    (due, _, value, gradient), = run['pending']
    assert value == 1 and abs(due - 5e-6 - tau * np.log(x0 / level)) < 1e-9 * tau, due
    assert abs(gradient[0] - tau / x0) < 1e-9 * tau / x0, gradient
    assert not run['jac_bad']


def test_last_tile():
    tau, x0, h = 1e-6, 5.0, 1e-7
    tail = h * 2.0 ** -26
    end = 3 * h + tail
    c = discharge(x0)
    c.C('Cf', 'f', '0', 1e-9)                   # at rest, beside the discharge: |M| h = 1e6 asks for the precise flow
    c.R('Rf', 'f', '0', 1e-4)
    for part in (0.25, 0.75, 1.5):          # of the tail: inside it, and behind it in the same tile
        crossing = 3 * h + part * tail
        sim = P.Simulator(c, 100 * h, {}, steps=100, precision='full')
        sim.add_trigger('low', 'v(a)', 'g', 1, direction=-1, const=-x0 * np.exp(-crossing / tau), delay=5e-6)
        run = sim.replay(np.array([x0, 0.0]), 0.0, end)
        assert bool(run['pending']) == (part < 1), (part, run['pending'])
        if part > 1:
            run = sim.replay(run['x'], end, end + h)
        (due, _, value, _), = run['pending']
        assert value == 1 and abs(due - 5e-6 - crossing) < 1e-4 * tail, (part, due - 5e-6 - crossing)


def test_interior_maximum():
    h, A, C = 1e-7, 10.0, 1e-9
    w = 2 * np.pi / (100 * h)
    c = P.Circuit('tank')
    c.C('C', 'a', '0', C, v0=0.0)
    c.L('L', 'a', '0', 1 / (w * w * C))
    c.SW('S', 'a', 'b', 1.0, P.INF, gate='g')
    c.R('Rb', 'b', '0', 1e3)
    half = 0.02 * h
    for peak in (0.3, 0.8, 7.4, 10.3, 10.56):                        # in base steps; the run is 10.7 long
        phase = np.pi / 2 - w * peak * h
        sim = P.Simulator(c, 100 * h, {}, steps=100)
        sim.add_trigger('top', 'v(a)', 'g', 1, const=-A * np.cos(w * half), delay=5e-6)
        start = {'C.v': A * np.sin(phase), 'L.i': -C * w * A * np.cos(phase)}
        run = sim.replay(np.array([start[name] for name in sim.state_names]), 0.0, 10.7 * h)
        assert len(run['pending']) == 1, (peak, run['pending'])
        assert abs(run['pending'][0][0] - 5e-6 - (peak * h - half)) < 1e-6 * h, (peak, run['pending'])


def latched_charge(tau, holds=True):
    c = P.Circuit('latched charge')
    c.V('V1', 'a', '0', 1.0)
    c.SW('S', 'a' if holds else 'd', 'b', tau * 1e6, P.INF, 'q')
    c.C('C1', 'b' if holds else 'e', '0', 1e-6)
    if not holds:                                                   # the comparator's switch is beside the capacitor
        c.R('R1', 'a', 'e', tau * 1e6)
        c.R('Rd', 'd', '0', 1.0)
        c.R('Rb', 'b', '0', 1.0)
    c.Clock('ck', 1e-3, duty=0.3)
    c.Comparator('pk', 'C1.v', 0.5)
    c.Latch('q', 'ck', 'pk', dominant='reset')
    return c


def test_late_switching():
    def reported(sim, call):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            out = call(sim)
        words = [str(w.message) for w in caught]
        info = out if isinstance(out, dict) else out.info
        event = info['late_event']
        assert len(words) == (event is not None) and all(
            'acts late' in w and "'pk.on'" in w and 'C1.v' in w and "precision='full'" in w for w in words), (event, words)
        return (out['x'] if isinstance(out, dict) else out.x1)[0], event

    calls = {'transient': lambda s: s.transient(1e-3, nsamp=2), 'not recorded': lambda s: s.transient(1e-3, record=False),
             'period map': lambda s: s.period_map()[2]}
    for name, call in calls.items():
        for tau in (1e-10, 1e-12, 1e-14, 1e-15, 1e-16, 1e-18, 1e-20):
            v, event = reported(P.Simulator(latched_charge(tau), 1e-3, {}), call)
            late = abs(v - 0.5)
            assert late <= (event['size'] if event else 1e-6), (name, tau, late, event)
            if tau <= 1e-16:
                assert event['size'] < 1e4 * late and event['state'] == 'C1.v' and event['event'] == ('trigger', 'pk.on'), event
                assert abs(event['t'] - tau * np.log(2.0)) < 5e-21 + 1e-3 * tau, event
            if tau >= 1e-14:
                assert event is None, (tau, event)
            v, event = reported(P.Simulator(latched_charge(tau), 1e-3, {}, precision='full'), call)
            assert event is None and abs(v - 0.5) < 1e-9, (name, tau, v, event)
            v, event = reported(P.Simulator(latched_charge(tau, holds=False), 1e-3, {}), call)
            assert event is None and abs(v - 1.0) < 1e-9, (name, tau, v, event)
    # a periodic orbit: the capacitor is discharged in the rest of every period
    c = latched_charge(1e-19)
    c.SW('Sd', 'b', '0', 1.0, P.INF, 'gd')
    for record in (True, False):
        sim = P.Simulator(c, 1e-3, {'gd': [(0.5e-3, 0.9e-3)]})
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            orbit = sim.steady_state(nsamp=2, record=record)
        event = (orbit.info if record else orbit[2])['late_event']
        assert event and [w for w in caught if 'steady state' in str(w.message) and 'acts late' in str(w.message)], (record, event)


if __name__ == '__main__':
    test_late_switching()
    test_delayed_action()
    test_last_tile()
    test_interior_maximum()
    print('ok')