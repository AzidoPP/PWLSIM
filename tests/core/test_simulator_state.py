"""What a Simulator keeps between calls: nothing derived from an earlier setting is used after the
setting changes, a simulator that has run is picklable, its copies keep the build values of a sweep and the settings of
the simulator they come from, a start gate mapping is accepted wherever a start gate vector is,
and every recorded piece names its configuration."""
import copy
import math
import pickle
import warnings

import numpy as np

import pwlsim as P
from pwlsim._core import cpp_timers
from tests.support.bars import assert_agree
from tests.support.outcomes import assert_same_outcome

BACKENDS = ('cpp',)


def ringing_buck(backend, precision, **settings):
    """a buck converter with a 160 MHz ring at its switch node (the coarse interval grid applies once the ring has
    decayed) and 1 nF behind 1 nOhm across its output, so that the precision setting decides whether a coarse grid
    keeps binary64 tables"""
    c = P.Circuit()
    c.V('vin', 'in', 0, 24.0)
    c.L('lp', 'in', 'a', 1e-9)
    c.SW('s', 'a', 'x', 1e-3, 1e6, 'g')
    c.C('cp', 'x', 'm', 1e-9)
    c.R('rp', 'm', 0, 1.0)
    c.D('d', 0, 'x', 0.7, 10e-3, math.inf)
    c.L('l', 'x', 'o', 22e-6)
    c.C('co', 'o', 0, 47e-6)
    c.R('rl', 'o', 0, 3.0)
    c.R('rf', 'o', 'f', 1e-9)
    c.C('cf', 'f', 0, 1e-9)
    return P.Simulator(c, 10e-6, {'g': [(0.0, 4e-6)]}, precision=precision, **settings)


def period(sim):
    """(end state of one period from rest, the base steps taken)"""
    cpp_timers(enable=True, reset=True)
    x = sim.period_map(np.zeros(len(sim.state_names)), jac=False)[0]
    steps = cpp_timers()['interval.base_steps'][0]
    cpp_timers(enable=False, reset=True)
    return x, steps


def test_settings_change():
    """precision and base step changed on one simulator: the grids and the period map of a fresh one"""
    warnings.simplefilter('ignore')
    for backend in BACKENDS:
        sim = ringing_buck(backend, 'fast')
        seen = {}
        for precision, h in (('fast', None), ('required', None), ('fast', None), ('fast', 1e-10), ('required', 1e-10)):
            sim.precision = precision
            if h is not None:
                sim.h_base = h
            fresh = ringing_buck(backend, precision, **({} if h is None else {'h': h}))
            (x, grids), (y, expected) = period(sim), period(fresh)
            what = '%s, precision %s, h %s' % (backend, precision, h)
            assert grids == expected, (what, grids, expected)
            assert_agree(x, y, what)
            seen[precision, h] = grids
        assert seen['fast', None] != seen['required', None], (backend, 'the settings do not differ in their grids')
        print('[PASS] %s: grids after a change of precision and base step equal those of a fresh simulator' % backend)


def test_pickle_after_a_run():
    warnings.simplefilter('ignore')
    for backend in BACKENDS:
        for precision in ('required', 'fast', 'full'):
            sim = ringing_buck(backend, precision)
            a = sim.transient(2e-5, nsamp=5)
            b = pickle.loads(pickle.dumps(sim)).transient(2e-5, nsamp=5)
            assert_same_outcome(a, b, '%s %s: pickled after a run' % (backend, precision))
        print('[PASS] %s: a simulator pickled after a run gives the same run' % backend)


COPIES = {'pickle': lambda sim: pickle.loads(pickle.dumps(sim)), 'deepcopy': copy.deepcopy, 'copy': copy.copy}


def divider(backend):
    c = P.Circuit()
    c.V('v', 'a', 0, 1.0)
    c.R('R1', 'a', 'b', 100.0)
    c.R('R2', 'b', 0, 100.0)
    c.C('c', 'b', 0, 1e-9)
    return P.Simulator(c, 1e-6, precision='required')


def test_copy_after_a_sweep_point():
    """a sweep point is absolute: after a point with R2 = 300 Ohm, the empty point on a copy of the simulator gives the
    divider as built, 1/2, not the 3/4 of the point before"""
    def mean(sim, point):
        with P.SweepPool(lambda: sim, workers=1, measure=lambda res, _: res.avg('c.v')) as pool:
            return pool.map([point])[0]
    for backend in BACKENDS:
        for name, copied in COPIES.items():
            sim = divider(backend)
            assert_agree(mean(sim, {'R2': 300.0}), 0.75, '%s: swept divider' % backend)
            assert_agree(mean(copied(sim), {}), 0.5, '%s, %s: divider as built' % (backend, name))
            assert_agree(mean(sim, {}), 0.5, '%s, %s: the simulator itself' % (backend, name))
    print('[PASS] pickle, deepcopy and copy keep the build values of a sweep, both backends')


def test_settings_after_a_copy():
    """a setting assigned after a copy applies to the simulator it is assigned to and to no other"""
    for name, copied in COPIES.items():
        sim = ringing_buck('cpp', 'fast')
        other = copied(sim)
        sim.precision = 'full'
        for owner, precision in ((sim, 'full'), (other, 'fast')):
            assert owner.precision == owner.options.arithmetic_setting() == precision, (name, precision)
    print('[PASS] a setting assigned after a copy takes effect on its own simulator')


def test_circuit_edit_after_a_copy():
    """copy.copy shares the circuit: an edit reaches both simulators; deepcopy and pickle have a circuit of their own"""
    for backend in BACKENDS:
        for name, copied in COPIES.items():
            sim = divider(backend)
            assert_agree(sim.steady_state().avg('c.v'), 0.5, '%s: divider as built' % backend)
            other = copied(sim)
            assert (other.ckt is sim.ckt) == (name == 'copy'), name
            sim.ckt.set('R2', 300.0)
            for owner, value in ((other, 0.75 if name == 'copy' else 0.5), (sim, 0.75)):
                assert_agree(owner.steady_state().avg('c.v'), value, '%s, %s: after the edit' % (backend, name))
    print('[PASS] an edit of the circuit reaches the simulators that share it, both backends')


def test_refusal_belongs_to_its_reduction_policy():
    """two inductors in series from a source: without reduction their common node has no equation of its own (refused), with
    reduction they are one inductor, i(t) = V t / (L1 + L2); the refusal does not outlive the change of the policy"""
    for backend in BACKENDS:
        c = P.Circuit()
        c.V('v', 'a', 0, 1.0)
        c.L('l1', 'a', 'b', 1.0)
        c.L('l2', 'b', 0, 3.0)
        sim = P.Simulator(c, 1.0, reduce=False)
        try:
            sim.transient(1.0)
        except P.SingularConfigError:
            pass
        else:
            raise AssertionError('%s: not refused without reduction' % backend)
        sim.reduce = True
        assert_agree(sim.transient(1.0).value('l1.i', 'end'), 0.25, '%s: current with reduction' % backend)
    print('[PASS] a singular configuration is refused only under the reduction policy it was found with, both backends')


def test_start_gates():
    for backend in BACKENDS:
        sim = ringing_buck(backend, 'required')
        x0 = np.zeros(len(sim.state_names))
        a, b = (sim.replay(x0, 5e-6, 9e-6, gv0=gates)['x'] for gates in ({'g': 1}, [1]))
        assert_agree(a, b, '%s: replay from a gate mapping and from a gate vector' % backend)
        assert abs(a[sim.state_names.index('l.i')]) > 1.0, 'the switch did not conduct'
    print('[PASS] replay takes the start gates as a mapping or a vector, both backends')


def test_sliding_piece_key():
    """a sliding piece names its two configurations, that on which the comparator has the switch off first, and gives both"""
    from tests.core import test_sliding
    r = test_sliding.buck('cpp').transient(7.29e-5, nsamp=2)
    pieces = [p for p in r.pieces if p.sliding]
    assert pieces and all(len(p.keys) == 1 for p in r.pieces if not p.sliding)
    for p in pieces:
        first, second = (r.piece_configuration(p, side) for side in (0, 1))
        assert (first.key, second.key) == p.keys and p.key == first.key, p.keys
        assert [i for i, (a, b) in enumerate(zip(*p.keys)) if a != b][0] == 0, ('the switch differs', p.keys)
        # the averaged motion at the entry lies between those of the two sides
        rates = [c.M @ p.za for c in (first, second)]
        rate = (r.state_at(p, 1e-6 * p.duration) - p.za) / (1e-6 * p.duration)
        i = r.sim.state_names.index('L1.i')
        assert min(x[i] for x in rates) < rate[i] < max(x[i] for x in rates), (rates, rate)
    print('[PASS] configuration keys of %d pieces, %d of them sliding' % (len(r.pieces), len(pieces)))


if __name__ == '__main__':
    test_settings_change()
    test_pickle_after_a_run()
    test_copy_after_a_sweep_point()
    test_settings_after_a_copy()
    test_circuit_edit_after_a_copy()
    test_refusal_belongs_to_its_reduction_policy()
    test_start_gates()
    test_sliding_piece_key()
