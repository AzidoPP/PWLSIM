"""Rectifiers that reach ground only through a large resistance, both backends.

What a diode leaves in a floating winding at its turn-off (1e-10 of the load current, or the leakage current of the
configuration before) is a voltage of the size of the circuit across 1e10 ohm, for L / R = 1e-18 s.

  - a bridge on a floating sine source with an inductor: between two zeros its current has a closed form, whatever the
    resistance to ground;
  - transformers with two to four windings, bridges and single diodes, switches on the primary: data/
    floating_bridge_windings.json holds the circuits and their winding currents and capacitor voltages from the winding
    equations L di/dt = v on the set of conducting windings (diode modes by enumeration, matrix exponentials, zeros by
    root finding), which know no resistance to ground;
  - a transient that passes at an instant: conserved quantities, the slow motion and the state in pair arithmetic;
  - the sensitivity over such instants against differences, the energy balance and the periodic orbit.

usage: python -B -m tests.core.test_floating_rectifier"""
from __future__ import annotations

import json
import math
import warnings

import numpy as np
import pwlsim as P
from pwlsim import precise

from tests.support import internals
from tests.support.bars import TOOL_RESOLUTION, assert_agree
from tests.support.paths import REPO

BACKENDS = ('cpp', 'python')
V, F, PHASE, L, R, VF, RON, E = 8.287, 108.2e3, 131.9, 4.41e-9, 33e-3, 0.7, 20e-3, 2.486
BALANCE = 1e-9


def bridge(rg):
    c = P.Circuit('floating bridge')
    c.V('Vs', 'w', 'b', P.Sine(amplitude=V, freq=F, phase=PHASE))
    c.L('L', 'w', 'x', L)
    c.R('R', 'x', 'a', R)
    c.R('Rg', 'b', '0', rg)
    c.V('E', 'o', '0', E)
    for name, anode, cathode in (('Da', 'a', 'o'), ('Db', 'b', 'o'), ('Dc', '0', 'a'), ('Dd', '0', 'b')):
        c.D(name, anode, cathode, VF, RON, P.INF)
    return c


def bridge_current(times):
    """the current of R from the first zero of the drive on, while it flows from b to a (closed form)"""
    w, r, u = 2 * math.pi * F, R + 2 * RON, E + 2 * VF
    ph = math.radians(PHASE)
    start = (math.pi - ph + math.asin(u / V)) / w                 # |v| rises over E + 2 vf in the negative half wave

    def forced(t):
        return V * (r * math.sin(w * t + ph) - w * L * math.cos(w * t + ph)) / (r * r + (w * L) ** 2) + u / r
    return start, np.array([forced(t) - forced(start) * math.exp(-(t - start) * r / L) for t in times])


def run(circuit, period, gates, backend, periods, nsamp):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return P.Simulator(circuit, period, gates, backend=backend, precision='required').transient(periods * period, nsamp=nsamp)


def test_bridge():
    start, _ = bridge_current([])
    conducting = 0.6 * (0.5 - math.asin((E + 2 * VF) / V) / math.pi) / F
    for rg in (1e10, 3e9, 1e9, 1e8, 1e7, 1e6):
        for backend in BACKENDS:
            r = run(bridge(rg), 1e-5, {}, backend, 2, 1000)
            t, y = r.samples('R.i')
            part = (t > start) & (t < start + conducting)
            worst = assert_agree(y[part], bridge_current(t[part])[1], (rg, backend))
            balance = abs(r.balance()['rel'])
            assert balance < BALANCE, (rg, backend, balance)
            print('[PASS] one bridge, %.0e ohm to ground, %-6s: %.1e of the peak from the closed form, balance %.1e'
                  % (rg, backend, worst, balance))


def circuits():
    with open(REPO / 'tests' / 'core' / 'data' / 'floating_bridge_windings.json', encoding='utf-8') as f:
        return json.load(f)


def windings(data, rg):
    """the circuit of an entry of the data file with rg from its bridges to ground"""
    def value(x):
        if isinstance(x, dict):
            amplitude, freq, phase = x['sine']
            return P.Sine(amplitude=amplitude, freq=freq, phase=phase)
        return [value(y) for y in x] if isinstance(x, list) else {'inf': P.INF, 'RG': rg}.get(x, x)
    c = P.Circuit(data['name'])
    for kind, name, arguments, keywords in data['elements']:
        getattr(c, kind)(name, *(value(x) for x in arguments), **keywords)
    return c, {name: [tuple(span) for span in spans] for name, spans in data['gates'].items()}


def test_windings():
    # the resistances at which an instant of the circuit is decided behind its transients
    python = {0: (1e7,), 1: (1e8,), 2: (1e10, 1e8), 3: (1e7,), 4: (3e9,), 5: (1e10,), 6: (), 7: (1e9,),
              8: (1e7,)}
    for k, data in enumerate(circuits()):
        reference, scales = np.array(data['values']), np.array(data['scales'])
        for backend in BACKENDS:
            for rg in (1e10, 3e9, 1e9, 1e8, 1e7) if backend == 'cpp' else python[k]:
                circuit, gates = windings(data, rg)
                r = run(circuit, data['period'], gates, backend, 3, 37)
                y = np.array([r.samples(name)[1][data['index']] for name in data['columns']]).T
                # the resistance to ground takes a current of its own, which the reference does not have
                leakage = 10.0 * data['voltage'] / rg / scales[0]
                worst = float(np.max(np.abs(y - reference) / scales))
                balance = abs(r.balance()['rel'])
                assert worst <= TOOL_RESOLUTION + leakage, (data['name'], rg, backend, worst, leakage)
                assert balance < BALANCE, (data['name'], rg, backend, balance)
                print('[PASS] %s, %.0e ohm to ground, %-6s: %.1e of the scale from the winding equations, balance %.1e'
                      % (data['name'], rg, backend, worst, balance))


def test_passed_transient():
    """two capacitors joined by 1e-7 ohm (time constant 5e-14 s against a resolution of 1e-12 s): behind their transient they
    hold the same charge, to the pair rounding, at one voltage; with a load on one of them the voltage across the resistance
    is what the load draws through it from the other"""
    for load in (None, 50.):
        c = P.Circuit('charge redistribution')
        c.C('C1', 'a', 0, 1e-6)
        c.C('C2', 'b', 0, 1e-6)
        c.R('Rs', 'a', 'b', 1e-7)
        if load:
            c.R('R1', 'a', 0, load)
        c.D('D', 'b', 0, .7, .1, P.INF)
        sim = P.Simulator(c, 1e-3, {}, backend='python', precision='required')
        sim.transient(1e-3, x0={'C1': 0., 'C2': 0.}, nsamp=2)
        cache = internals.python_cache(sim)
        passage = cache.passage(cache.lookup((0,)), 1e-12)
        state = precise.pair_state(np.zeros(sim.net.N))
        state[0, :2], state[0, sim.net.n + sim.net.ic] = (.3 + 1e-9, .3), 1.
        behind = passage.behind(state)
        change = precise.pair_minus(behind[:, :2], state[:, :2])[0]
        drop = precise.pair_minus(behind[:, :1], behind[:, 1:2])[0, 0]
        if load:
            expected = -0.5 * 1e-7 * .3 / load       # half of the load current comes from C2
            assert abs(drop / expected - 1.) < 1e-6, (drop, expected)
        else:
            assert abs(change[0] + 5e-10) < 1e-16 and abs(change[0] + change[1]) < 1e-24, change
            assert abs(drop) < 1e-24, drop
    print('[PASS] behind a transient: charge kept, the slow voltage across the resistance %.6e V' % expected)


def test_sensitivity():
    """one period of the circuit with three windings from the state after two: the sensitivity to the capacitor voltages,
    carried over the instants, against central differences"""
    data = circuits()[2]
    circuit, gates = windings(data, 1e10)
    period = data['period']
    for backend in BACKENDS:
        sim = P.Simulator(circuit, period, gates, backend=backend, precision='required')
        x = sim.transient(2 * period, nsamp=2).end_state.x
        o = sim.replay(x, 0.0, period, jac=True)
        assert not o['jac_bad']
        for q in (q for q, name in enumerate(sim.state_names) if name.endswith('.v')):
            step = np.zeros(len(x))
            step[q] = 1e-4 * data['voltage']
            ahead, back = (sim.replay(x + sign * step, 0.0, period)['x'] for sign in (1.0, -1.0))
            worst = assert_agree(o['Jz'][:len(x), q], (ahead - back) / (2 * step[q]), (backend, q), scale=1.0)
            print('[PASS] %-6s: sensitivity to %s over a period with instants behind their transients, %.1e from differences'
                  % (backend, sim.state_names[q], worst))


def test_orbit():
    for backend in BACKENDS:
        sim = P.Simulator(bridge(1e10), 1.0 / F, {}, backend=backend, precision='required')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            orbit, later = sim.steady_state(nsamp=200), sim.transient(3.0 / F, nsamp=200)
        worst = assert_agree(orbit.samples('R.i')[1][:200], later.samples('R.i')[1][400:600], backend)
        assert abs(orbit.balance()['rel']) < BALANCE
        print('[PASS] %-6s: periodic orbit of the bridge at 1e10 ohm, %.1e from the third period of a run' % (backend, worst))


if __name__ == '__main__':
    test_bridge()
    test_windings()
    test_passed_transient()
    test_sensitivity()
    test_orbit()
    print('ALL FLOATING-RECTIFIER TESTS PASSED.')
