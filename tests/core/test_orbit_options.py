"""The options of a periodic solve, the two backends against each other: the period map and its Jacobian, record=False,
half-wave symmetry with its refusal and fallback, origin='auto' with a gate action pending at the origin, and an
autonomous orbit.  Every recorded orbit has the same discrete outcome on both backends.  The raw run dict of the period
map is that of replay() over the period, with the energies of its source steps and times that are not finite.

    python -B -m tests.core.test_orbit_options"""
import math

import numpy as np

import pwlsim as P
from tests.support import bars, internals
from tests.support.circuits import coupled_charge, greinacher, hysteretic_buck, lcc_fb
from tests.support.outcomes import compare_backends

SYMMETRY = dict(pairs=[('Q1', 'Q3'), ('Q2', 'Q4'), ('D5', 'D6'), ('D7', 'D8'), ('Cj5', 'Cj6'), ('Cj7', 'Cj8')],
                nodes=[('a', 'b'), ('r1', 's0'), ('j5', 'j6'), ('j7', 'j8')],
                negate=['Lr', 'Cs', 'Lk1', 'Lm', 'Lk2', 'Cpar'])


def near(got, want, bar, what):
    error = np.linalg.norm(np.asarray(got) - np.asarray(want))
    assert error <= bar * max(1.0, np.linalg.norm(np.asarray(want))), (what, error, got, want)


def same_states(got, want, scale, bar, what):
    error = float(np.max(np.abs(got - want) / scale))
    assert error < bar, (what, error, bar)


def same_power(a, b, expressions, what):
    """the C++ orbit b closes its energy balance and has the powers and averages of the Python orbit a"""
    ba, bb = a.balance(), b.balance()
    assert bb['rel'] < 1e-8, (what, bb['rel'])
    near(bb['P_in'], ba['P_in'], 1e-7, what + ' P_in')
    near(bb['P_diss'], ba['P_diss'], 1e-7, what + ' P_diss')
    for expr in expressions:
        near(b.avg(expr), a.avg(expr), 1e-7, '%s avg(%s)' % (what, expr))


def orbits(build, what, **options):
    """steady_state on both backends: (Python result, C++ result)"""
    got = compare_backends(lambda be: build(be).steady_state(**options), what)
    return got['python'], got['cpp']


def multiplier(be):
    ckt, gates, T, _ = greinacher(stages=2)
    return P.Simulator(ckt, T, gates, steps=64, backend=be)


def test_period_map_and_unrecorded():
    py, cpp = multiplier('python'), multiplier('cpp')
    a, b = (sim.period_map(np.zeros(sim.net.n), jac=True) for sim in (py, cpp))
    near(b[0], a[0], 1e-8, 'period map')
    near(b[1], a[1], 1e-6, 'period map Jacobian')
    a, b = orbits(multiplier, 'multiplier', nsamp=200)
    assert b.info['residual'] < 1e-9 and tuple(b.key_start) == tuple(a.key_start), (b.info['residual'], b.key_start)
    near(b.x0, a.x0, 1e-7, 'x0')
    same_power(a, b, ['Rload.v', 'Vin.i'], 'multiplier')
    (_, _, ia), (xb, _, ib) = (sim.steady_state(record=False) for sim in (py, cpp))
    near(xb, a.x0, 1e-7, 'x0 without a record')
    assert ib['iterations'] <= ia['iterations'] + 2, (ib['iterations'], ia['iterations'])
    assert py.backend_stats()['cpp'] == 0 and cpp.backend_stats()['python'] == 0
    print('[PASS] period map, its Jacobian and the orbit with and without a record')


def stepped_diode(be):
    """a stepping source across an ideal diode and a capacitor with its load: each step charges the capacitor at once"""
    ckt = P.Circuit('StepIntoDiode')
    ckt.V('V', 'a', '0', P.Steps([0.3e-3, 0.6e-3], [2.0, 5.0], initial=1.0))
    ckt.D('D', 'a', 'b', vf=0.0, ron=0.0, roff=math.inf)
    ckt.C('C', 'b', '0', 1e-6)
    ckt.R('R', 'b', '0', 1e3)
    ckt.SW('S', 'a', 'm', gate='g', ron=10.0, roff=math.inf)
    ckt.R('Rm', 'm', '0', 1e3)
    return P.Simulator(ckt, 1e-3, {'g': [(0.6e-3, 0.8e-3)]}, backend=be)


def test_raw_run_dict():
    # C (v+ - v-)^2 / 2 at each step: from 1.5 V decayed over 0.3 ms to 2 V, from 2 V to 5 V
    energies = [(0.3e-3, 0.5e-6 * (2.0 - 1.5 * math.exp(-0.3)) ** 2), (0.6e-3, 0.5e-6 * 3.0 ** 2)]
    for be in ('python', 'cpp'):
        sim = stepped_diode(be)
        x0 = np.zeros(sim.net.n)
        x0[0] = 1.5
        run, want = sim.period_map(x0)[2], sim.replay(x0, 0.0, sim.timing.period, jac=True)
        assert set(run) == set(want), (be, set(run) ^ set(want))
        assert be == 'python' or {'gv_next', 'gv_end'} <= set(run), set(run)
        for name in sorted(run):
            if isinstance(want[name], (float, np.ndarray)) or name == 'source_jumps':
                bars.assert_agree(run[name], want[name], '%s %s' % (be, name))
            else:
                assert run[name] == want[name], (be, name, run[name], want[name])
        near(np.array(run['source_jumps'])[:, 0] / 1e-3, [0.3, 0.6], 1e-12, be + ' times of the source steps')
        near(np.array(run['source_jumps'])[:, 1] / 1e-6, np.array(energies)[:, 1] / 1e-6, 1e-12, be + ' energies')
        # an action that never falls due stays pending with its time as given
        for due in (math.inf, math.nan):
            (time, gate, value, _), = sim.replay(x0, 0.0, sim.timing.period, pending0=[(due, 0, 1)])['pending']
            np.testing.assert_equal((time, gate, value), (due, 0, 1), be)
    print('[PASS] raw run dict of the period map: the fields of replay(), source-step energies, times not finite')


def bridge(be, vf5=None, check=True):
    """full-bridge LCC with its half-wave symmetry declared; vf5 gives one rectifier diode another forward voltage"""
    ckt, gates, T, _ = lcc_fb()
    if vf5 is not None:
        ckt.set('D5', vf=vf5)
    sim = P.Simulator(ckt, T, gates, steps=80, backend=be)
    declared = sim.set_symmetry(check=check, **SYMMETRY)
    if check:
        assert declared['check_error'] <= 1e-8, (be, declared['check_error'])
    return sim


def test_symmetry():
    options = dict(tol=1e-10, nsamp=200)
    full = orbits(bridge, 'full period', symmetry=False, **options)
    half = orbits(bridge, 'half period', symmetry=True, **options)
    assert half[1].info['symmetry'] is True and half[1].info['symmetry_error'] < 1e-7, half[1].info['symmetry_error']
    sim = bridge('python')
    sim.steady_state(symmetry=False, **options)
    scale = np.maximum(1e-12, internals.state_maximum(sim))
    for a, b in (full, half):
        same_states(b.x0, a.x0, scale, 1e-7, 'x0')
    same_power(*half, ['Vo.i', 'Lr.i', 'Cs.v'], 'half period')
    print('[PASS] symmetry: full and half period, symmetry error %.1e' % half[1].info['symmetry_error'])


def test_broken_symmetry():
    def broken(be):
        return bridge(be, vf5=25.0, check=False)
    got = compare_backends(lambda be: broken(be).steady_state(symmetry=True, tol=1e-10, nsamp=200), 'broken')
    assert all(isinstance(e, P.SymmetryError) for e in got.values()), got
    a, b = orbits(broken, 'fallback', symmetry='fallback', tol=1e-10, nsamp=200)
    assert b.info['symmetry'] is False and 'symmetry_fallback' in b.info, b.info
    same_power(a, b, ['Vo.i'], 'fallback')
    print('[PASS] broken symmetry: refused, or solved over the full period by symmetry=\'fallback\'')


def test_coupled_charge():
    def build(be):
        return P.Simulator(coupled_charge(switched=True), 20e-6, {'g1': [(0.0, 8e-6)]}, steps=64, backend=be)
    a, b = orbits(build, 'coupled charge', nsamp=120)
    sim = build('python')
    sim.steady_state(nsamp=120)
    same_states(b.x0, a.x0, internals.scales(sim), 1e-7, 'x0')
    same_power(a, b, ['Rload.v', 'D1.i', 'Cnl.q'], 'coupled charge')
    print('[PASS] coupled inductors with stored charge: orbit')


# peak-current-mode buck into a voltage source: the turn-off, delayed past the current peak, straddles t = T
VIN, VO, INDUCTANCE, VF, PERIOD, PEAK, DELAY = 48.0, 30.0, 10e-6, 0.5, 5e-6, 6.0, 50e-9


def peak_current_buck(be):
    rise, fall = (VIN - VO) / INDUCTANCE, (VO + VF) / INDUCTANCE
    start = (PEAK + rise * DELAY - fall * PERIOD + fall * PEAK / rise + fall * DELAY) / (1.0 + fall / rise)
    on = PERIOD - (PEAK - start) / rise - 0.5 * DELAY
    ckt = P.Circuit('OriginShiftPCM')
    ckt.V('Vin', 'in', '0', VIN)
    ckt.SW('S', 'in', 'sw', gate='g', ron=0.0, roff=1e12)
    ckt.D('D', '0', 'sw', vf=VF, ron=0.0, roff=1e12)
    ckt.L('L', 'sw', 'o', INDUCTANCE)
    ckt.V('Vo', 'o', '0', VO)
    sim = P.Simulator(ckt, PERIOD, {'g': [(on, on + 0.95 * PERIOD)]}, steps=100, backend=be)
    sim.add_trigger('peak', 'L.i', 'g', 0, direction=1, const=-PEAK, delay=DELAY)
    return sim


def test_origin_auto():
    options = dict(orbit='any', nsamp=120, origin='auto')
    a, b = orbits(peak_current_buck, 'origin auto', **options)
    assert b.info['origin'] != 0.0
    bars.assert_agree(b.info['origin'], a.info['origin'], 'origin', scale=PERIOD)
    assert len(b.info['pending']) == 1 and tuple(b.info['pending'][0][1:]) == ('g', 0), b.info['pending']
    bars.assert_agree(b.info['pending'][0][0], a.info['pending'][0][0], 'pending time', scale=PERIOD)
    sim = peak_current_buck('python')
    sim.steady_state(**options)
    same_states(b.x0, a.x0, internals.scales(sim), 1e-9, 'x0')
    same_power(a, b, ['L.i', 'S.i'], 'origin auto')
    print('[PASS] origin=\'auto\': origin %.6e s with the turn-off pending there' % b.info['origin'])


def test_autonomous():
    def build(be):
        return hysteretic_buck(be, ron=20e-3, i0=2.0, v0=11.9)
    got = compare_backends(lambda be: build(be).steady_state_autonomous('uv', nsamp=200), 'autonomous')
    a, b = got['python'], got['cpp']
    assert abs(b.T - a.T) <= 1e-8 * a.T, (b.T, a.T)
    sim = build('python')
    sim.steady_state_autonomous('uv', nsamp=200)
    same_states(b.x0, a.x0, internals.scales(sim), 1e-7, 'x0')
    same_power(a, b, ['v(out)', 'L1.i'], 'autonomous')
    (_, ta, _), (_, tb, _) = (build(be).steady_state_autonomous('uv', record=False) for be in ('python', 'cpp'))
    assert abs(tb - ta) <= 1e-8 * ta, (tb, ta)
    print('[PASS] autonomous orbit: period %.6e s with and without a record' % b.T)


def main():
    for test in (test_period_map_and_unrecorded, test_raw_run_dict, test_symmetry, test_broken_symmetry,
                 test_coupled_charge, test_origin_auto, test_autonomous):
        test()
    print('ALL ORBIT-OPTION TESTS PASSED.')


if __name__ == '__main__':
    main()
