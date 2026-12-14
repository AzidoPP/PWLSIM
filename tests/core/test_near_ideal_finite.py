"""Finite-resistance states, currents, diode transitions and integrals against the 50-digit modal solution."""
from tests.support.numeric import finite_max
import math

import mpmath as mp
import pwlsim as P

from tests.repro import circuits, mp_reference, runner
from tests.repro.near_ideal import BACKENDS, pump_reference


def _close(actual, expected, scale, label):
    # Require 44 bits of accuracy on the physical scale, including sums across pieces.
    bound = 256 * math.ulp(scale)
    assert abs(actual - float(expected)) <= bound, (label, actual, float(expected), bound)


def _reference(case, **kwargs):
    elements, gates, period = case
    # These RC networks have real poles. The geometric grid resolves the brief
    # overshoot, while bisection determines each crossing at reference precision.
    return mp_reference.simulate(elements, period, gates, grid_ratio=1.03, n_uniform=80, **kwargs)


def _check_events(result, elements, ref, period, backend, kt=1.0):
    diodes = {e[1] for e in elements if e[0] == 'D'}
    expected = [(name, mode) for _, name, mode, _ in ref['events']]
    events = [e for e in result.events if e['t'] < period]
    assert all(e['changes'] for e in events), events
    actual = [(e['t'], name, new) for e in events for name, _, new in e['changes'] if name in diodes]
    sequence = [(name, new) for _, name, new in actual]
    assert sequence == expected, (backend, sequence, expected)
    for (t, name, mode), (target, *_rest) in zip(actual, ref['events']):
        _close(t, target * kt, period, (backend, name, mode, 'switching time'))


def _currents(elements, ref, kv):
    # All capacitors are grounded. Form each voltage difference before rounding
    # to binary64, including drops smaller than an ulp of the node voltage.
    v = {name: value * kv for name, value in ref['state'].items()}
    parts = {e[1]: e for e in elements}
    currents = {'S.i': (v['C1'] - v['Cb']) / parts['S'][4]}
    if 'R2' in parts:
        currents['R2.i'] = (v['Cb'] - v['Cc']) / parts['R2'][4]
    for name, cap in (('D1', 'Cc1'), ('D2', 'Cc2')):
        if name in parts:
            vf, ron, roff = parts[name][4:]
            on = ref['dmode'][name]
            currents[name + '.i'] = (v['Cb'] - v[cap] - (vf if on else 0)) / (ron if on else roff)
    return currents


def _check_currents(result, elements, ref, period, backend, kv=1.0, middle=None):
    # The switch is closed at 3T/4 and at the left limit of T.
    interior = _currents(elements, middle, kv) if middle is not None else {}
    for name, current in _currents(elements, ref, kv).items():
        times, values = result.wave(name)
        assert times[-1] == period
        _close(result.value(name, 'end'), current, abs(current), (backend, name, 'end'))
        _close(values[-1], current, abs(current), (backend, name, 'wave end'))
        if name in interior:
            sample, = values[times == 0.75 * period]
            _close(sample, interior[name], abs(interior[name]), (backend, name, 'wave at 3T/4'))


def _forward_peak(modal, row, duration):
    """Bisect the current derivative between two reference events in local time."""
    terms = [(a * mu, mu) for a, mu in zip(modal.coef(row), modal.mu)]

    def slope(t):
        return mp.re(mp.fsum(c * mp.exp(mu * t) for c, mu in terms))

    lo, hi = mp.mpf(0), duration
    assert slope(lo) > 0 > slope(hi)
    while True:
        mid = (lo + hi) / 2
        if mid == lo or mid == hi:
            return modal.value(row, mid)
        if slope(mid) > 0:
            lo = mid
        else:
            hi = mid


def _diode_peaks(case, ref):
    # In the two-diode and short-clamp cases the forward maxima fall between
    # the last turn-on and the first turn-off of the charge-sharing pulse.
    elements, gates, _ = case
    net = mp_reference.Net(elements)
    start = mp.mpf(gates['g'][0][0])
    z = mp.matrix([e[5] for e in net.caps] + [1])
    modes = {e[1]: False for e in net.diodes}
    for stop, name, on, _ in ref['events']:
        matrix, rows = net.solve_mode({'g': 1}, modes)
        modal = mp_reference.Modal(matrix, z)
        if all(modes.values()):
            return {d: _forward_peak(modal, rows[d][1], stop - start) for d in modes}
        z = mp.matrix(modal.state(stop - start))
        z[net.nx] = 1
        modes[name] = on
        start = stop
    raise AssertionError('No common conducting interval in the reference')


def _check_peaks(result, peaks, ref, period, backend):
    for name, peak in peaks.items():
        extrema = result.peak(name + '.i', exact=True)
        _close(extrema['max'], peak, peak, (backend, name, 'maximum current'))
        _close(extrema['min'], 0., peak, (backend, name, 'minimum current'))
    # The audit observes conducting starts and uniform samples. Resolve a
    # negative reading on the scale of the transported charge per period.
    audit = result.audit()
    assert audit['ok'], (backend, audit)
    scale = max(ref['charge'][name] for name in peaks) / period
    _close(audit['i_negative'], 0., scale, (backend, 'audit', audit))


def _check(case, ref, kv=1.0, ki=1.0, kt=1.0, middle=None, check_peaks=False, **kwargs):
    elements, gates, period = case
    peaks = _diode_peaks(case, ref) if check_peaks else None
    # C1 holds 10 V and Cb is empty until S closes. The uniform sample on
    # the edge is the right limit even if a later diode event rounds to T/2.
    closing_current = 10.0 * kv / next(e[4] for e in elements if e[1] == 'S')
    for backend in BACKENDS:
        result = runner.run_engine(P, elements, gates, period, backend, **kwargs)
        assert 'error' not in result, result.get('tb')
        _check_events(result['r'], elements, ref, period, backend, kt)
        _check_currents(result['r'], elements, ref, period, backend, kv, middle)
        if peaks is not None:
            _check_peaks(result['r'], peaks, ref, period, backend)
        times, values = result['r'].samples('S.i')
        sample, = values[times == period / 2]
        _close(sample, closing_current, closing_current, (backend, 'S.i', 'switch closing'))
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
        middle = _reference(case, t_end=0.75 * case[2])
        _check(case, ref, middle=middle, check_peaks=exponent == -12)
        if exponent == -6:
            for tol in (1e-11, 1.5e-11, 2e-11, 5e-11, 1e-10):
                _check(case, ref, tol_event=tol)
        if exponent == -12:
            factors = dict(kv=0.125, ki=8.0, kt=1024.0)
            _check(runner.scale(*case, **factors), ref, middle=middle, **factors)


def test_clamp():
    r = 2.0 ** -30
    for ratio, depth in ((4, 0.001), (1, 0.003), (1, 0.03)):
        peak, _ = circuits.dip2_peak(r, ratio * r)
        case = circuits.dip2(r, ratio * r, float(peak) * (1 - depth), r)
        ref = _reference(case)
        assert [(e[1], e[2]) for e in ref['events']] == [('Dcl', 1), ('Dcl', 0)]
        assert ref['charge']['Dcl'] > 0
        _check(case, ref, check_peaks=ratio == 4)


def test_small_resistor():
    for r, load in ((1e-10, 1e4), (2.0 ** -33, 2.0 ** 13), (1e-11, 1e4)):
        elements, gates, period = circuits.dip(1e-9, r, 0., 1.)
        elements = [e for e in elements if e[1] not in ('Dcl', 'Vcl', 'Rl')]
        elements.append(('R', 'Rl', 'c', '0', load))
        case = elements, gates, period
        _check(case, _reference(case), middle=_reference(case, t_end=0.75 * period))


def test_initial_current():
    # A one-ulp voltage difference sets a finite, nonzero initial current.
    v, r = 4.0, 1e-11
    u = math.nextafter(v, math.inf)
    elements = [('C', 'Cb', 'b', '0', 1e-6, u), ('R', 'R2', 'b', 'c', r),
                ('C', 'Cc', 'c', '0', 1e-6, v), ('R', 'Rl', 'c', '0', 1e4)]
    expected = (mp.mpf(u) - mp.mpf(v)) / r
    for backend in BACKENDS:
        out = runner.run_engine(P, elements, {}, 1e-3, backend)
        assert 'error' not in out, out.get('tb')
        result = out['r']
        _close(result.value('R2.i', 'start'), expected, expected, (backend, 'R2.i', 'start'))
        for _, values in (result.wave('R2.i'), result.samples('R2.i')):
            _close(values[0], expected, expected, (backend, 'R2.i', 'first sample'))


def test_pump():
    elements, gates, period = circuits.pump(1e-9)
    state, mean_voltage = pump_reference(elements, gates, period)
    # Continue the periodic diode modes through the opening of S at t = 0.
    seeded = [(*e[:5], state[e[1]]) if e[0] == 'C' else e for e in elements]
    modes = {'D1': state['Cb'] - state['Cc1'] > 0.5, 'D2': state['Cb'] - state['Cc2'] > 2.0}
    ref = _reference((seeded, gates, period), dmode0=modes)
    assert ref['dmode'] == modes
    for backend in BACKENDS:
        sim = P.Simulator(mp_reference.to_pwlsim(P, elements), period, gates, backend=backend)
        result = sim.steady_state()
        assert result.span == period
        _check_events(result, elements, ref, period, backend)
        _check_currents(result, elements, ref, period, backend)
        for name in ('S', 'D1', 'D2'):
            _close(result.integral(name + '.i'), ref['charge'][name], 1e-5, (backend, name, 'pump charge'))
            _close(result.energy(name), ref['energy'][name], 5e-5, (backend, name, 'pump energy'))
        for name, value in state.items():
            _close(result.value(name + '.v', 'end'), value, 10., (backend, name))
            # The public periodic solver's default closure tolerance is 1e-9.
            assert abs(result.value(name + '.v', 'start') - float(value)) <= 1e-9 * 10., (backend, name, value)
        _close(result.avg('v(c1)'), mean_voltage, 10., (backend, 'mean c1 voltage'))


def test_gate_edge_conducting_loop():
    # three diodes in a loop; the switch opens while D1 and D2 conduct through r: the configuration after the gate
    # edge is decided on the unrounded state of the extended interval (time and unit scalings at the smallest r)
    for r in (3e-7, 7e-11, 2e-12):
        base = circuits.three_diode_loop(r)
        cases = [(base, 1.0, 1.0, 1.0)]
        if r == 2e-12:
            cases += [(runner.scale(*base, kt=1e3, kv=1e-3), 1e3, 1e-3, 1.0), (runner.scale(*base, ki=1e3), 1.0, 1.0, 1e3)]
        ref = _reference(base)
        for (elements, gates, period), kt, kv, ki in cases:
            for backend in BACKENDS:
                result = runner.run_engine(P, elements, gates, period, backend)
                assert 'error' not in result, (r, kt, kv, ki, backend, result.get('error'))
                scale = finite_max(abs(float(v)) for v in ref['state'].values())
                for name, value in ref['state'].items():
                    _close(result['state'][name], value * kv, scale * kv, (backend, r, name))
                q = finite_max(abs(float(v)) for v in ref['charge'].values())
                for name, value in ref['charge'].items():
                    _close(result['charge'][name], value * ki * kt, q * ki * kt, (backend, r, name, 'charge'))
                e = finite_max(abs(float(v)) for v in ref['energy'].values())
                for name, value in ref['energy'].items():
                    _close(result['energy'][name], value * kv * ki * kt, e * kv * ki * kt, (backend, r, name, 'energy'))


if __name__ == '__main__':
    test_gate_edge_conducting_loop()
    test_sweep()
    test_clamp()
    test_small_resistor()
    test_initial_current()
    test_pump()
