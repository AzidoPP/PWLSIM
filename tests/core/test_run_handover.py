"""The object a run hands to the run that continues it (pwlsim.RunState).

Checks, on both backends:
- a peak-current buck with a delayed comparator, cut at 13 times, its event times among them: both parts have the events and
  the end state of the uncut run;
- orbits of period 1 and 5 and one without a clock: the run from their start state is the orbit, the one from their end state
  its repetition, and a solve from the start state finds it again;
- a gate that a trigger moved before its scheduled edge: the edge changes nothing for what the gate clocks, where a run is
  cut at it or an orbit starts there; a clock edge between two cuts closer than the rounding of times acts once; a sampled
  duty of 0 at the reset of its carrier gives no pulse in a run cut there;
- the state of a run with a time-varying source goes on where the source got another law;
- pickle, print and changed copies; what a start cannot be given beside it; the state of another circuit refused by its names.

usage: python -B -m tests.core.test_run_handover"""
from __future__ import annotations

import copy
import pickle

import numpy as np

import pwlsim as P
from tests.support import bars

T = 1e-5
BACKENDS = ('python', 'cpp')


def events(*runs):
    return [(round(e['t'] / T, 7), e['kind'], sorted(map(tuple, e['changes'])), sorted(map(tuple, e['triggered'])))
            for r in runs for e in r.events]


def converter(be, delay=.6, slow=False, ramp=.4):
    """a buck of ideal parts, 40 V to 28 V, its switch closed by the schedule at every period and opened `delay`
    periods after the inductor current with a ramp has reached 45 A, or 43 A in two of five periods (slow)"""
    c = P.Circuit()
    c.V('vin', 'in', '0', 40.0)
    c.SW('s', 'in', 'x', 0.0, 1e12, 'g')
    c.D('d', '0', 'x', .7, 0.0, 1e12)
    c.L('L', 'x', 'o', 20e-6)
    c.V('vo', 'o', '0', 28.0)
    rise, fall = 12.0 / 20e-6, 28.7 / 20e-6
    c.V('ra', 'ra', '0', P.Sawtooth(0.0, ((rise + fall) / ramp - rise) * T, T))
    c.R('rr', 'ra', '0', 1e3)
    if slow:
        c.Clock('ck', 5 * T, duty=.4)
        c.LogicSource('ls', 'lv', '0', 'ck', 0.0, 2.0, rout=1.0)
        c.R('rl', 'lv', '0', 1e6)
    sim = P.Simulator(c, T, {'g': [(0.0, .95 * T)]}, backend=be)
    sim.add_trigger('peak', 'L.i + v(ra)' + ' + v(lv)' * slow, 'g', 0, const=-45.0, delay=delay * T)
    return sim


def oscillator(be):
    """an inductor current between 1 A and 2 A, up at 2 A/s and down at 1 A/s, turned round an eighth of a second after each
    threshold: a period of 1.5 s and the delays' part"""
    c = P.Circuit()
    c.V('v', 'bus', '0', 3.0)
    c.V('vo', 'out', '0', 1.0)
    c.SW('s', 'bus', 'x', 0.0, 1e6, 'q')
    c.D('d', '0', 'x', 0.0, 0.0, 1e6)
    c.L('L', 'x', 'out', 1.0, i0=1.25)
    sim = P.Simulator(c, 1.0, {'q': 0}, backend=be, steps=32)
    sim.add_trigger('upper', 'L.i', 'q', 0, const=-2.0, delay=.125)
    sim.add_trigger('lower', 'L.i', 'q', 1, direction=-1, const=-1.0, delay=.125)
    return sim


def test_cut_runs():
    for be in BACKENDS:
        sim = converter(be)
        end = 6 * T
        whole = sim.transient(end, nsamp=2)
        at = sorted({e['t'] for e in whole.events if T < e['t'] < 5 * T})
        cuts = [1.3 * T, 1.5 * T, 2 * T, 2.95 * T, 3.7 * T, *at[-8:]]
        assert len(cuts) == 13, (be, len(at))
        waiting = 0
        for cut in cuts:
            first = sim.transient(cut, nsamp=2)
            second = sim.transient(end, start=first.end_state, nsamp=2)
            waiting += bool(first.end_state.pending)
            assert events(whole) == events(first, second), (be, cut / T, events(whole), events(first, second))
            bars.assert_agree(second.x1, whole.x1, '%s cut at %.9g T' % (be, cut / T))
            raw = sim.replay(t1=end, start=sim.replay(np.zeros(len(sim.state_names)), 0.0, cut)['end_state'])
            bars.assert_agree(raw['x'], whole.x1, '%s replayed from %.9g T' % (be, cut / T))
            assert raw['end_state'].fired == whole.end_state.fired and raw['key'] == whole.final_key, (be, cut / T)
        assert waiting > 4, (be, waiting)
    print('[PASS] a run cut at %d times, 8 of them event times, goes on as the uncut one' % len(cuts))


def test_orbits():
    for be in BACKENDS:
        for name, orbit in (('period 1', converter(be, delay=.1).steady_state(nsamp=2)),
                            ('period 5', converter(be, delay=.1, slow=True).steady_state(nsamp=2)),
                            ('no clock', oscillator(be).steady_state_autonomous('lower', nsamp=2))):
            sim, first, last = orbit.sim, orbit.start_state, orbit.end_state
            what = '%s %s' % (be, name)
            if name == 'no clock':
                bars.assert_agree(orbit.span, 1.5 + .125 * (1 + 2 + 1 + .5), what)
            else:
                assert orbit.info['nper'] == int(name[-1]) and orbit.info['floquet']['mu_max'] < 1.0, what
            assert (first.t, last.t) == (0.0, orbit.t1) and first.key == orbit.key_start, what
            assert first.fired == last.fired and np.array_equal(first.gates, last.gates), (what, first, last)
            for state in (first, last):
                again = sim.transient(state.t + orbit.span, start=state, nsamp=2)
                bars.assert_agree(again.x1, orbit.x1, what)
                inside = [[e[1:] for e in events(r) if 0 < e[0] - r.t0 / T < r.span / T] for r in (again, orbit)]
                assert inside[0] == inside[1] and inside[0], (what, inside)
            if name == 'no clock':
                solved = sim.steady_state_autonomous('lower', start=first, n_init=0, nsamp=2)
            else:
                solved = sim.steady_state(start=last, nper=orbit.info['nper'], nsamp=2)
                bars.assert_agree(sim.period_map(start=first)[0], sim.replay(t1=T, start=first)['x'], what)
            bars.assert_agree(solved.x0, orbit.x0, what)
    print('[PASS] orbits of period 1 and 5 and one without a clock go on from both ends')


def cut_run(sim, cuts, end):
    """the runs of [0, end] cut at `cuts`"""
    out = [sim.transient(cuts[0], nsamp=2)]
    for t in [*cuts[1:], end]:
        out.append(sim.transient(t, start=out[-1].end_state, nsamp=2))
    return out


def ramped(name):
    c = P.Circuit(name)
    c.V('ramp', 'ra', '0', P.Sawtooth(0.0, 1.0, T))
    c.R('rr', 'ra', '0', 1e3)
    return c


def counted(sim, run):
    bits = dict(zip(sim.net.gate_names, run.final_gv))
    return sum(int(bits['n.b%d' % k]) << k for k in range(3))


def test_gate_moved_before_its_edge():
    """the schedule holds a gate for the second half of every period; a trigger clears it at 0.8 T already.  Its falling edges
    clock a counter, and a hold of the ramp: one count per period after that of the fresh start at t = 0, and 0.8 V, also where
    the run is cut at the scheduled edge and in the orbit, whose period starts there"""
    for be in BACKENDS:
        c = ramped('moved gate')
        c.Counter('n', 'g', 3, edge='fall')
        sim = P.Simulator(c, T, {'g': [(.5 * T, T)]}, backend=be)
        sim.add_trigger('early', 'v(ra)', 'g', 0, const=-.8)
        for cuts in ([T], [2 * T], [.9 * T, T, 1.5 * T, 3 * T]):
            whole, cut = sim.transient(3.3 * T, nsamp=2), cut_run(sim, cuts, 3.3 * T)
            assert events(whole) == events(*cut), (be, cuts, events(whole), events(*cut))
            assert counted(sim, whole) == counted(sim, cut[-1]) == 4, (be, cuts, whole.final_gv, cut[-1].final_gv)
        c = ramped('hold on a moved gate')
        c.ZOH('h', 'v(ra)', 'g', edge='fall')
        sim = P.Simulator(c, T, {'g': [(.5 * T, T)]}, backend=be)
        sim.add_trigger('early', 'v(ra)', 'g', 0, const=-.8)
        orbit = sim.steady_state(nsamp=2)
        held = sim.state_names.index('h.y0')
        bars.assert_agree([orbit.x0[held], orbit.x1[held]], [.8, .8], '%s orbit' % be)
        assert not orbit.start_state.gates[0] and orbit.info['gv0']['g'] == 0, (be, orbit.start_state)
    print('[PASS] a gate that a trigger moved before its scheduled edge')


def test_cuts_beside_a_clock_edge():
    """two cuts 1e-13 T apart around a clock edge"""
    for be in BACKENDS:
        c = P.Circuit()
        c.V('v', 'a', '0', 1.0)
        c.R('r', 'a', '0', 1.0)
        c.Clock('ck', T, offset=.375 * T, duty=.25)
        c.Counter('n', 'ck', 3)
        sim = P.Simulator(c, T, {}, backend=be)
        for k in (0, 1, 3):
            edge = (k + .375) * T
            cut = cut_run(sim, [edge - 5e-14 * T, edge + 5e-14 * T], (k + .5) * T)
            assert counted(sim, cut[-1]) == k + 1, (be, k, cut[-1].final_gv)
    print('[PASS] a clock edge between two cuts acts once')


def test_duty_of_zero_at_a_reset():
    """a clock samples the duty at every reset of the carrier, 0.4 and exactly 0 in turn; a counter counts the pulses"""
    for be in BACKENDS:
        c = ramped('duty zero')
        c.V('ref', 'ref', '0', P.Steps([.5 * T, 1.5 * T, 2.5 * T, 3.5 * T], [0.0, .6, 0.0, .3], initial=.4))
        c.R('rf', 'ref', '0', 1e3)
        c.Clock('ck', T)
        c.ZOH('d', 'v(ref)', 'ck')
        c.Comparator('pw', 'd.y0', 'v(ra)')
        c.Logic('npw', 'not', ['pw'])
        c.Counter('n', 'npw', 3)
        sim = P.Simulator(c, T, {}, backend=be)
        whole = sim.transient(4.5 * T, nsamp=2)
        for cuts in ([T], [3 * T], [T, 2 * T, 3 * T, 4 * T]):
            cut = cut_run(sim, cuts, 4.5 * T)
            assert events(whole) == events(*cut), (be, cuts, events(whole), events(*cut))
            assert counted(sim, whole) == counted(sim, cut[-1]), (be, cuts)
    print('[PASS] a sampled duty of 0 at the reset of the carrier')


def test_another_source_law():
    """a capacitor charged through R C = T by a sine, from T on by 3 V"""
    for be in BACKENDS:
        c = P.Circuit()
        c.V('v', 'a', '0', P.Sine(1.0, 1 / T, offset=.5))
        c.R('r', 'a', 'b', 1e3)
        c.C('c', 'b', '0', T / 1e3)
        sim = P.Simulator(c, T, {}, backend=be)
        state = sim.transient(T, nsamp=2).end_state
        assert state.state_names == ('c.v',) and len(sim.state_names) > 1, (be, state)
        c.set('v', 3.0)
        r = sim.transient(2 * T, start=state, nsamp=2)
        bars.assert_agree(r.value('c.v', 'end'), 3.0 + (state.x[0] - 3.0) * np.exp(-1.0), be)
    print('[PASS] a state holds no part of a source law')


def refused(call, *words):
    try:
        call()
    except P.InputError as err:
        assert all(word in str(err) for word in words), str(err)
        return
    raise AssertionError('not refused: %s' % (words,))


def test_object():
    for be in BACKENDS:
        sim = converter(be)
        fires = next(e['t'] for e in sim.transient(9 * T, nsamp=2).events if e['triggered'])
        state = sim.transient(fires + .01 * T, nsamp=2).end_state
        end = state.t + T
        for other in (pickle.loads(pickle.dumps(state)), copy.deepcopy(state)):
            assert other == state and hash(other) == hash(state) and repr(other) == repr(state)
            bars.assert_agree(sim.transient(end, start=other, nsamp=2).x1, sim.transient(end, start=state, nsamp=2).x1, be)
        assert all(word in repr(state) for word in ('L.i', 'g', 'peak (rising)', 'after')), repr(state)
        more = state.replace(x={'L.i': 1.0}, gates={'g': 0})
        assert more != state and more.x[0] == 1.0 and not more.gates[0] and more.t == state.t and state.x[0] != 1.0, (more, state)
        for change in (lambda: setattr(state, 't', 0.0), lambda: state.x.__setitem__(0, 1.0)):
            try:
                change()
            except (AttributeError, ValueError):
                continue
            raise AssertionError('a RunState was changed')
        for name, value in dict(x0=state.x, key0=state.key, gv0=state.gates, pending0=[], suppress0=[], t0=0.0).items():
            refused(lambda: sim.transient(end, start=state, **{name: value}), 'transient', 'start', name)
        refused(lambda: sim.steady_state(state.x, start=state), 'steady_state', 'x0')
        refused(lambda: sim.steady_state(start=state, origin=0.0), 'origin')
        refused(lambda: sim.period_map(state.x, start=state), 'period_map', 'x0')
        refused(lambda: sim.replay(t1=end, start=state, gv0=[1]), 'replay', 'gv0')
        refused(lambda: sim.transient(end, start=state.x), 'RunState')
        refused(lambda: state.replace(x={'C.v': 1.0}), 'C.v', 'L.i')
        refused(lambda: oscillator(be).transient(2.0, start=state), 'gates', 'q')
        c = P.Circuit()
        c.V('v', 'a', '0', 1.0)
        c.R('r', 'a', 'b', 1.0)
        c.C('c', 'b', '0', 1.0)
        refused(lambda: P.Simulator(c, T, {}, backend=be).transient(2 * T, start=state), 'states', 'L.i', 'c.v')
    print('[PASS] a RunState pickles, prints, does not change and is refused where it does not belong')


def main():
    failed = 0
    for test in (test_cut_runs, test_orbits, test_gate_moved_before_its_edge, test_cuts_beside_a_clock_edge,
                 test_duty_of_zero_at_a_reset, test_another_source_law, test_object):
        try:
            test()
        except Exception:
            import traceback
            traceback.print_exc()
            failed += 1
            print('[FAIL] %s' % test.__name__)
    if failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()