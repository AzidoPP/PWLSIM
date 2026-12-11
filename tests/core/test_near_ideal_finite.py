"""Finite-resistance states, diode transitions and transported charge against the 50-digit modal solution."""
import math

import pwlsim as P

from tests.repro import circuits, mp_reference, runner
from tests.repro.near_ideal import BACKENDS, pump_reference


def _close(actual, expected, scale, label):
    # Compare on the physical scale of the observable. Each trajectory composes a
    # handful of small modal solves, root refinements, and dot products in binary64.
    bound = 256 * math.ulp(scale)
    assert abs(actual - float(expected)) <= bound, (label, actual, float(expected), bound)


def _reference(case):
    elements, gates, period = case
    # These RC networks have real poles. The geometric grid resolves the brief
    # overshoot, while bisection determines each crossing at reference precision.
    return mp_reference.simulate(elements, period, gates, grid_ratio=1.03, n_uniform=80)


def _check(case, ref, kv=1.0, ki=1.0, kt=1.0, **kwargs):
    elements, gates, period = case
    diodes = {e[1] for e in elements if e[0] == 'D'}
    expected = [(name, mode) for _, name, mode, _ in ref['events']]
    for backend in BACKENDS:
        result = runner.run_engine(P, elements, gates, period, backend, **kwargs)
        assert 'error' not in result, result.get('tb')
        assert all(changes for t, changes in result['events'] if t < period), result['events']
        sequence = [(name, new) for t, changes in result['events'] if t < period
                    for name, _, new in changes if name in diodes]
        assert sequence == expected, (backend, sequence, expected)
        for name, value in ref['state'].items():
            _close(result['state'][name], value * kv, 10.0 * kv, (backend, name))
        # The initial 10 V on 1 uF sets the charge and energy scales.
        for name, value in ref['charge'].items():
            _close(result['charge'][name], value * ki * kt, 1e-5 * ki * kt, (backend, name, 'charge'))
        for name, value in ref['energy'].items():
            _close(result['energy'][name], value * kv * ki * kt, 5e-5 * kv * ki * kt, (backend, name, 'energy'))


def test_sweep():
    for exponent in range(-6, -13, -1):
        case = circuits.share2d(10.0 ** exponent)
        ref = _reference(case)
        _check(case, ref)
        if exponent == -6:
            for tol in (1e-11, 1.5e-11, 2e-11, 5e-11, 1e-10):
                _check(case, ref, tol_event=tol)
        if exponent == -12:
            factors = dict(kv=0.125, ki=8.0, kt=1024.0)
            _check(runner.scale(*case, **factors), ref, **factors)


def test_clamp():
    r = 2.0 ** -30
    for ratio, depth in ((4, 0.001), (1, 0.003), (1, 0.03)):
        peak, _ = circuits.dip2_peak(r, ratio * r)
        case = circuits.dip2(r, ratio * r, float(peak) * (1 - depth), r)
        ref = _reference(case)
        assert [(e[1], e[2]) for e in ref['events']] == [('Dcl', 1), ('Dcl', 0)]
        assert ref['charge']['Dcl'] > 0
        _check(case, ref)


def test_small_resistor():
    for r, load in ((1e-10, 1e4), (2.0 ** -33, 2.0 ** 13), (1e-11, 1e4)):
        elements, gates, period = circuits.dip(1e-9, r, 0., 1.)
        elements = [e for e in elements if e[1] not in ('Dcl', 'Vcl', 'Rl')]
        elements.append(('R', 'Rl', 'c', '0', load))
        case = elements, gates, period
        _check(case, _reference(case))


def test_pump():
    elements, gates, period = circuits.pump(1e-9)
    state, mean_voltage = pump_reference(elements, gates, period)
    for backend in BACKENDS:
        sim = P.Simulator(mp_reference.to_pwlsim(P, elements), period, gates, backend=backend)
        result = sim.steady_state()
        for name, value in state.items():
            _close(result.value(name + '.v', 'end'), value, 10., (backend, name))
            # The public periodic solver's default closure tolerance is 1e-9.
            assert abs(result.value(name + '.v', 'start') - float(value)) <= 1e-9 * 10., (backend, name, value)
        _close(result.avg('v(c1)'), mean_voltage, 10., (backend, 'mean c1 voltage'))


if __name__ == '__main__':
    test_sweep()
    test_clamp()
    test_small_resistor()
    test_pump()
