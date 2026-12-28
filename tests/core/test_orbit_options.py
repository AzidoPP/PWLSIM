"""The options of a periodic solve against the circuit's own transient: the period map and its Jacobian, record=False, half-wave
symmetry with its refusal and fallback, origin='auto' with a gate action pending at the origin, and an autonomous orbit.  Every
orbit is the state its transient returns to after a period, and its averages are those of the transient's last period.  The raw
run dict of the period map is that of replay() over the period, with the energies of its source steps and times that are not
finite.  A continuation holds the sources that the solve it replaces held and reads the comparators on the circuit of each
step; no solve assigns a setting.

    python -B -m tests.core.test_orbit_options"""
import math

import numpy as np

import pwlsim as P
from pwlsim.options import OPTIONS
from tests.support import bars, internals
from tests.support.circuits import coupled_charge, greinacher, hysteretic_buck, lcc_fb

SYMMETRY = dict(pairs=[('Q1', 'Q3'), ('Q2', 'Q4'), ('D5', 'D6'), ('D7', 'D8'), ('Cj5', 'Cj6'), ('Cj7', 'Cj8')],
                nodes=[('a', 'b'), ('r1', 's0'), ('j5', 'j6'), ('j7', 'j8')],
                negate=['Lr', 'Cs', 'Lk1', 'Lm', 'Lk2', 'Cpar'])


def near(got, want, bar, what):
    error = np.linalg.norm(np.asarray(got) - np.asarray(want))
    assert error <= bar * max(1.0, np.linalg.norm(np.asarray(want))), (what, error, got, want)


def same_states(got, want, scale, bar, what):
    error = float(np.max(np.abs(got - want) / scale))
    assert error < bar, (what, error, bar)


def check_orbit(sim, r, expressions, what, bar=1e-7, start=None):
    """a period from the orbit's start returns to it with the averages of the orbit's record, whose energy balance closes"""
    x0 = r.x0 if start is None else start
    period = sim.transient(r.t0 + r.span, t0=r.t0, x0=x0, key0=r.key_start, gv0=r.info.get('gv0'), pending0=r.info.get('pending'),
                           nsamp=2)
    scale = internals.scales(sim)
    same_states(period.x1, x0, scale, bar, what + ': the state a period later')
    same_states(r.x1, x0, scale, bar, what + ': the end of the record')
    assert r.balance()['rel'] < 1e-8, (what, r.balance()['rel'])
    for expr in expressions:
        near(r.avg(expr), period.avg(expr), bar, '%s avg(%s)' % (what, expr))


def multiplier():
    ckt, gates, T, _ = greinacher(stages=2)
    return P.Simulator(ckt, T, gates, steps=64)


def test_period_map_and_unrecorded():
    sim = multiplier()
    x0 = np.asarray(sim.transient(3 * sim.T, nsamp=2).x1, float)
    x, J, _ = sim.period_map(x0, jac=True)
    near(x, sim.transient(sim.T, x0=x0, nsamp=2).x1, 1e-9, 'period map')
    scale, differences = internals.scales(sim), np.empty_like(J)
    for k in range(len(x0)):
        step = np.zeros(len(x0))
        step[k] = 1e-6 * scale[k]
        differences[:, k] = (sim.period_map(x0 + step, jac=False)[0] - sim.period_map(x0 - step, jac=False)[0]) / (2 * step[k])
    balance = scale[None, :] / scale[:, None]
    near(J * balance, differences * balance, 1e-6, 'period map Jacobian')
    r = sim.steady_state(nsamp=200)
    assert r.info['residual'] < 1e-9, r.info['residual']
    check_orbit(sim, r, ['Rload.v', 'Vin.i'], 'multiplier')
    x, _, info = sim.steady_state(record=False)
    near(x, r.x0, 1e-7, 'x0 without a record')
    assert info['iterations'] <= r.info['iterations'] + 2, (info['iterations'], r.info['iterations'])
    print('[PASS] period map, its Jacobian and the orbit with and without a record')


def stepped_diode():
    """a stepping source across an ideal diode and a capacitor with its load: each step charges the capacitor at once"""
    ckt = P.Circuit('StepIntoDiode')
    ckt.V('V', 'a', '0', P.Steps([0.3e-3, 0.6e-3], [2.0, 5.0], initial=1.0))
    ckt.D('D', 'a', 'b', vf=0.0, ron=0.0, roff=math.inf)
    ckt.C('C', 'b', '0', 1e-6)
    ckt.R('R', 'b', '0', 1e3)
    ckt.SW('S', 'a', 'm', gate='g', ron=10.0, roff=math.inf)
    ckt.R('Rm', 'm', '0', 1e3)
    return P.Simulator(ckt, 1e-3, {'g': [(0.6e-3, 0.8e-3)]})


def test_raw_run_dict():
    # C (v+ - v-)^2 / 2 at each step: from 1.5 V decayed over 0.3 ms to 2 V, from 2 V to 5 V
    energies = [(0.3e-3, 0.5e-6 * (2.0 - 1.5 * math.exp(-0.3)) ** 2), (0.6e-3, 0.5e-6 * 3.0 ** 2)]
    sim = stepped_diode()
    x0 = np.zeros(sim.net.n)
    x0[0] = 1.5
    run, want = sim.period_map(x0)[2], sim.replay(x0, 0.0, sim.timing.period, jac=True)
    assert set(run) == set(want), (set(run) ^ set(want))
    assert {'gv_next', 'gv_end'} <= set(run), set(run)
    for name in sorted(run):
        if isinstance(want[name], (float, np.ndarray)) or name == 'source_jumps':
            bars.assert_agree(run[name], want[name], '%s' % name)
        else:
            assert run[name] == want[name], (name, run[name], want[name])
    near(np.array(run['source_jumps'])[:, 0] / 1e-3, [0.3, 0.6], 1e-12, 'times of the source steps')
    near(np.array(run['source_jumps'])[:, 1] / 1e-6, np.array(energies)[:, 1] / 1e-6, 1e-12, 'energies')
    # an action that never falls due stays pending with its time as given
    for due in (math.inf, math.nan):
        (time, gate, value, _), = sim.replay(x0, 0.0, sim.timing.period, pending0=[(due, 0, 1)])['pending']
        np.testing.assert_equal((time, gate, value), (due, 0, 1))
    print('[PASS] raw run dict of the period map: the fields of replay(), source-step energies, times not finite')


def bridge(vf5=None, check=True):
    """full-bridge LCC with its half-wave symmetry declared; vf5 gives one rectifier diode another forward voltage"""
    ckt, gates, T, _ = lcc_fb()
    if vf5 is not None:
        ckt.set('D5', vf=vf5)
    sim = P.Simulator(ckt, T, gates, steps=80)
    declared = sim.set_symmetry(check=check, **SYMMETRY)
    if check:
        assert declared['check_error'] <= 1e-8, (declared['check_error'])
    return sim


def test_symmetry():
    options = dict(tol=1e-10, nsamp=200)
    sim = bridge()
    full, half = (sim.steady_state(symmetry=symmetry, **options) for symmetry in (False, True))
    assert half.info['symmetry'] is True and half.info['symmetry_error'] < 1e-7, half.info['symmetry_error']
    same_states(half.x0, full.x0, internals.scales(sim), 1e-7, 'x0')
    for r, what in ((full, 'full period'), (half, 'half period')):
        check_orbit(sim, r, ['Vo.i', 'Lr.i', 'Cs.v'], what)
    print('[PASS] symmetry: full and half period, symmetry error %.1e' % half.info['symmetry_error'])


def test_broken_symmetry():
    sim = bridge(vf5=25.0, check=False)
    try:
        sim.steady_state(symmetry=True, tol=1e-10, nsamp=200)
    except P.SymmetryError:
        pass
    else:
        raise AssertionError('a broken symmetry was not refused')
    r = sim.steady_state(symmetry='fallback', tol=1e-10, nsamp=200)
    assert r.info['symmetry'] is False and 'symmetry_fallback' in r.info, r.info
    check_orbit(sim, r, ['Vo.i'], 'fallback')
    print('[PASS] broken symmetry: refused, or solved over the full period by symmetry=\'fallback\'')


def test_coupled_charge():
    sim = P.Simulator(coupled_charge(switched=True), 20e-6, {'g1': [(0.0, 8e-6)]}, steps=64)
    check_orbit(sim, sim.steady_state(nsamp=120), ['Rload.v', 'D1.i', 'Cnl.q'], 'coupled charge')
    print('[PASS] coupled inductors with stored charge: orbit')


# peak-current-mode buck into a voltage source: the turn-off, delayed past the current peak, straddles t = T
VIN, VO, INDUCTANCE, VF, PERIOD, PEAK, DELAY = 48.0, 30.0, 10e-6, 0.5, 5e-6, 6.0, 50e-9


def peak_current_buck():
    rise, fall = (VIN - VO) / INDUCTANCE, (VO + VF) / INDUCTANCE
    start = (PEAK + rise * DELAY - fall * PERIOD + fall * PEAK / rise + fall * DELAY) / (1.0 + fall / rise)
    on = PERIOD - (PEAK - start) / rise - 0.5 * DELAY
    ckt = P.Circuit('OriginShiftPCM')
    ckt.V('Vin', 'in', '0', VIN)
    ckt.SW('S', 'in', 'sw', gate='g', ron=0.0, roff=1e12)
    ckt.D('D', '0', 'sw', vf=VF, ron=0.0, roff=1e12)
    ckt.L('L', 'sw', 'o', INDUCTANCE)
    ckt.V('Vo', 'o', '0', VO)
    sim = P.Simulator(ckt, PERIOD, {'g': [(on, on + 0.95 * PERIOD)]}, steps=100)
    sim.add_trigger('peak', 'L.i', 'g', 0, direction=1, const=-PEAK, delay=DELAY)
    return sim


def test_origin_auto():
    """the turn-off falls due half the delay after t = T; from the valley at the turn-on the current rises to the peak and on for
    the delay: the closed form of the current at the turn-on is the orbit's minimum"""
    sim = peak_current_buck()
    r = sim.steady_state(orbit='any', nsamp=120, origin='auto')
    assert r.info['origin'] != 0.0
    assert len(r.info['pending']) == 1 and tuple(r.info['pending'][0][1:]) == ('g', 0), r.info['pending']
    origin, due = r.info['origin'], r.info['pending'][0][0]
    # the current passes its peak half the delay before t = T: the action is due half the delay into the period
    bars.assert_agree(due, 0.5 * DELAY, 'pending time', scale=PERIOD)
    rise, fall = (VIN - VO) / INDUCTANCE, (VO + VF) / INDUCTANCE
    # one period: up by rise (on time) = down by fall (off time); the crest is the peak passed for the delay
    crest = PEAK + rise * DELAY
    valley = crest - PERIOD * rise * fall / (rise + fall)
    peak = r.peak('L.i')
    near([peak['max'], peak['min']], [crest, valley], 1e-7, 'crest and valley')
    print('[PASS] origin=\'auto\': origin %.6e s with the turn-off pending there' % origin)


def test_autonomous():
    sim = hysteretic_buck(ron=20e-3, i0=2.0, v0=11.9)
    r = sim.steady_state_autonomous('uv', nsamp=200)
    _, period, _ = sim.steady_state_autonomous('uv', record=False)
    assert abs(period - r.T) <= 1e-8 * r.T, (period, r.T)
    check_orbit(sim, r, ['v(out)', 'L1.i'], 'autonomous')
    # the period between the turn-offs of a long transient
    late = [e['t'] for e in sim.transient(60 * r.T, nsamp=2).events if ('gate:g1', 1, 0) in e['changes']]
    assert abs(late[-1] - late[-2] - r.T) <= 1e-7 * r.T, (late[-3:], r.T)
    print('[PASS] autonomous orbit: period %.6e s with and without a record' % r.T)


def failed_direct_solve(law, build=P.Simulator):
    """a two-stage multiplier with a load current of this law, whose direct solve needs more than the 8 iterations it is given
    and whose continuation in the load does not"""
    ckt, gates, T, _ = greinacher(stages=2)
    ckt.I('Ia', ckt['Rload'].n1, ckt['Rload'].n2, law)
    sim = build(ckt, T, gates, steps=64)
    return sim, sim.steady_state(aperiodic='hold', homotopy=dict(param='Rload', start=2e3), max_iter=8, max_transient=0, n_init=0,
                                 route='newton')


def test_homotopy_keeps_the_held_sources():
    """an aperiodic load current held at its value at t = 0, 1 mA: the homotopy reaches the orbit with 1 mA dc"""
    (_, want), (_, got) = (failed_direct_solve(law) for law in (1e-3, P.Exp(1e-3, 5e-3, 0.0, 1e-4, 1.0, 1e-4)))
    for r in (want, got):
        assert r.info['continuation'][-1]['ok'] and len(r.info['continuation']) > 1, r.info['continuation']
    assert got.info['held_sources'] == [('Ia', 'aperiodic', 0.0)], got.info['held_sources']
    bars.assert_agree([got.avg('Rload.v'), got.avg('Ia.i')], [want.avg('Rload.v'), 1e-3], 'orbit with a held source')
    print('[PASS] steady_state(aperiodic=\'hold\', homotopy=...) holds the source at every step')


def test_gates_of_a_continuation_step():
    """a comparator goes high from one step to the next, by its divider (another network) or by its reference (the same one):
    its level is read again on the circuit of the step, which is no clock edge for the flip-flop behind it"""
    for param, start, target in (('R', 500.0, 2000.0), ('Vr', 5.0, 3.0)):
        c = P.Circuit()
        c.V('V', 'a', 0, 10.0)
        c.R('R1', 'a', 'm', 1e3)
        c.R('R', 'm', 0, 500.0)
        c.V('Vr', 'r', 0, 5.0)
        c.Comparator('cmp', 'v(m)', 'v(r)')
        c.Logic('low', 'not', ['cmp'])
        c.Logic('one', 'or', ['cmp', 'low'])
        c.FlipFlop('q', 'd', 'cmp', d='one')
        c.LogicSource('out', 'h', 0, 'q', 0.0, 1.0)
        c.R('Rh', 'h', 'x', 1e3)
        c.C('Cx', 'x', 0, 1e-8)
        r = P.continuation(P.Simulator(c, 1e-3), param, target, start=start, steps=1, scale='lin')
        assert (r.info['gv0']['cmp'], r.info['gv0']['q']) == (1, 0), (param, r.info['gv0'])
    print('[PASS] a continuation step reads the comparators on its own circuit')


def test_a_solve_writes_no_setting():
    """a periodic solve with a tolerance below bisect_rtol, held sources and a homotopy assigns no setting of the simulator"""
    written = []

    class Watched(P.Simulator):
        def __setattr__(self, name, value):
            written.append(name)
            super().__setattr__(name, value)

    def build(*args, **kw):
        sim = Watched(*args, **kw)
        written.clear()
        return sim
    sim, r = failed_direct_solve(P.Exp(1e-3, 5e-3, 0.0, 1e-4, 1.0, 1e-4), build)
    before = {option.name: getattr(sim, option.name) for option in OPTIONS}
    fine = sim.steady_state(x0=r.x0, key0=r.key_start, aperiodic='hold', tol=1e-11)
    assert fine.info['bisect_rtol'] == 1e-11 and r.info['bisect_rtol'] == sim.bisect_rtol == 1e-10
    kept = {'_engine', '_src_group', '_tunables_used', 'net'}       # what the simulator derives from its circuit
    assert set(written) <= kept, set(written) - kept
    assert before == {option.name: getattr(sim, option.name) for option in OPTIONS}
    print('[PASS] periodic solves assign no setting of their simulator')


def main():
    for test in (test_period_map_and_unrecorded, test_raw_run_dict, test_symmetry, test_broken_symmetry,
                 test_coupled_charge, test_origin_auto, test_autonomous,
                 test_homotopy_keeps_the_held_sources, test_gates_of_a_continuation_step, test_a_solve_writes_no_setting):
        test()
    print('ALL ORBIT-OPTION TESTS PASSED.')


if __name__ == '__main__':
    main()
