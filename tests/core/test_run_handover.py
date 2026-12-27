"""The object a run hands to the run that continues it (pwlsim.RunState).

Checks, on both backends:
- a peak-current buck with a delayed comparator, cut at 13 times, its event times among them: both parts have the events and
  the end state of the uncut run;
- orbits of period 1 and 5 and one without a clock: the run from their start state is the orbit, the one from their end state
  its repetition, and a solve from the start state finds it again;
- a gate that a trigger moved before its scheduled edge: the edge changes nothing for what the gate clocks, where a run is
  cut at it or an orbit starts there; a clock edge between two cuts closer than the rounding of times acts once; a sampled
  duty of 0 at the reset of its carrier gives no pulse in a run cut there;
- a current limit reached at the very instant of a gate edge, a diode that touches its threshold at a source corner, a trigger
  that fires with a delayed action: the crossing and the changes are one instant of one run where the run is cut there;
- circuits drawn at random, cut at the times of their own events and within the timing tolerance beside them;
- diodes of 1e-12 ohm at a source corner, decided on the unrounded state inside a run and in a run cut there;
- a diode whose threshold lies less than its event tolerance ahead of a start, handed over or stated by hand;
- the sensitivity of a cut run, the product of those of its parts, is that of the uncut one, a crossing at the cut included;
- a load step between two runs: the state is an initial value of the changed circuit;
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


def differing(whole, cut):
    """the events of the uncut run that the cut one does not have, and the other way round"""
    a, b = events(whole), events(*cut)
    return [e for e in a if e not in b][:3], [e for e in b if e not in a][:3]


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


def test_limit_at_an_edge():
    """the switch current reaches its limit at the instant p T of the gate's scheduled on-edge: the edge has the last word, the
    switch stays on"""
    p = .337
    for be in BACKENDS:
        c = ramped('limit at an edge')
        c.V('v', 'in', '0', 1.0)
        c.SW('s', 'in', 'x', 0.0, float('inf'), 'g')
        c.L('L', 'x', 'y', 1e-5)
        c.D('d', '0', 'x', .5, 0.0, float('inf'))
        c.V('vo', 'y', '0', .4)
        sim = P.Simulator(c, T, {'g': [(p * T, .95 * T)]}, backend=be)
        sim.add_trigger('on', 'v(ra)', 'g', 1, const=-.02)
        sim.add_trigger('lim', 's.i', 'g', 0, const=-.6 * (p - .02) * T / 1e-5)
        whole, cut = sim.transient(3.7 * T, nsamp=2), cut_run(sim, [(3 + p) * T], 3.7 * T)
        assert cut[0].end_state.crossing, (be, cut[0].end_state)
        assert events(whole) == events(*cut), (be, events(whole), events(*cut))
        bars.assert_agree(cut[-1].x1, whole.x1, be)
        assert np.array_equal(whole.final_gv, cut[-1].final_gv) and whole.final_gv[0] == 1, (be, cut[-1].final_gv)
    print('[PASS] a current limit reached at a gate edge')


def test_diode_at_a_corner():
    """a triangular source passes the clamp of a diode by 1e-9 V at its corner, for less than the timing tolerance: the
    crossing is judged with the corner and the diode stays off"""
    for be in BACKENDS:
        c = P.Circuit('diode at a corner')
        c.V('v', 's', '0', P.Triangle(0.0, 1.0, T))
        c.D('d', 's', 'k', 0.0, 1.0, float('inf'))
        c.V('vk', 'k', '0', 1.0 - 1e-9)
        sim = P.Simulator(c, T, {}, backend=be)
        whole, cut = sim.transient(.9 * T, nsamp=2), cut_run(sim, [.5 * T], .9 * T)
        changed = [[e for r in runs for e in r.events if e['changes']] for runs in ([whole], cut)]
        assert changed == [[], []], (be, changed)
    print('[PASS] a diode that touches its threshold at a source corner')


def test_crossing_with_an_action():
    """a trigger at 0.25 V of a ramp closes a switch 0.25 T later, when the ramp fires another trigger that opens it: the action,
    which is later in the order of an instant, has the last word"""
    for be in BACKENDS:
        c = ramped('crossing with an action')
        c.V('w', 'b', '0', 1.0)
        c.SW('s', 'b', 'd', 1e3, 1e9, 'm')
        c.C('c', 'd', '0', 1e-9)
        c.R('rl', 'd', '0', 1e3)
        sim = P.Simulator(c, T, {'m': 0}, backend=be)
        sim.add_trigger('up', 'v(ra)', 'm', 1, const=-.25, delay=.25 * T)
        sim.add_trigger('down', 'v(ra)', 'm', 0, const=-.5)
        whole = sim.transient(1.9 * T, nsamp=2)
        for cut_at in (.5 * T, 1.5 * T, np.nextafter(1.5 * T, 0.0)):
            cut = cut_run(sim, [cut_at], 1.9 * T)
            assert events(whole) == events(*cut), (be, cut_at / T, events(whole), events(*cut))
            bars.assert_agree(cut[-1].x1, whole.x1, be)
    print('[PASS] a trigger that fires with a delayed action')


def test_drawn_circuits_at_their_events():
    from tests.core.test_start_instant import drawn
    cuts = 0
    for be, count in (('cpp', 80), ('python', 6)):
        for seed in range(count):
            sim, _ = drawn(seed, be)
            end, rng = 2.6 * T, np.random.default_rng(seed)
            whole = sim.transient(end, nsamp=2)
            at = sorted({e['t'] for e in whole.events if .1 * T < e['t'] < 2.5 * T})
            beside = [0.0, 0.0, 1e-21, -1e-21, .5 * sim.timing.tolerance, -.5 * sim.timing.tolerance]
            pick = [t + float(rng.choice(beside)) for t in sorted(rng.choice(at, 2, replace=False))]
            cut = cut_run(sim, pick, end)
            cuts += len(pick)
            what = (be, seed, [t / T for t in pick])
            assert [e[1:] for e in events(whole)] == [e[1:] for e in events(*cut)], (what, differing(whole, cut))
            scale = np.maximum(np.max(np.abs([r.x1 for r in cut + [whole]]), axis=0), 1e-3)
            bars.assert_agree(cut[-1].x1 / scale, whole.x1 / scale, str(what), scale=1.0)
            assert cut[-1].end_state.fired == whole.end_state.fired, what
            assert np.array_equal(cut[-1].final_gv, whole.final_gv), what
    print('[PASS] circuits drawn at random, cut at %d of their events' % cuts)


def test_unrounded_state():
    """a source rises to 10 V and falls again.  Through a diode of 1e-12 ohm it charges a capacitor, through another one
    it feeds a clamp 2^-48 V below its peak: at the corner the currents are differences of voltages in their last digit"""
    t1 = 2.0 ** -13
    for be in BACKENDS:
        c = P.Circuit('corner')
        c.V('vs', 's', '0', P.PWL([0.0, t1, 2 * t1], [0.0, 10.0, 10.0 - 5000.0 * t1]))
        c.D('d1', 's', 'c', 0.0, 1e-12, float('inf'))
        c.C('c1', 'c', '0', 1e-6)
        c.R('rl', 'c', '0', 1e3)
        c.V('v2', 'k', '0', 10.0 - 2.0 ** -48)
        c.D('d2', 's', 'k', 0.0, 1e-12, float('inf'))
        sim = P.Simulator(c, 2 * t1, {}, backend=be)
        whole = sim.transient(2 * t1, nsamp=2)
        for at in (t1, .5 * t1, 1.5 * t1):
            cut = cut_run(sim, [at], 2 * t1)
            assert (cut[0].end_state.x_low is not None) and events(whole) == events(*cut), (be, at / t1, events(whole),
                                                                                          events(*cut))
            bars.assert_agree(cut[-1].x1, whole.x1, be)
    print('[PASS] a state in more than binary64')


def test_threshold_ahead_of_a_start():
    """a source rises 4 V per period from a knot at 0.5 V, the threshold of a diode lies `gap` above it: it turns on gap /
    slope after the knot in a run that starts there by hand, and in the uncut run and one cut at the knot, which resolve
    the knot to the bands of an instant (1e-8 V lies within them: on at the knot)"""
    for be in BACKENDS:
        for gap in (1e-6, 1e-8, 1e-10, 1e-12):
            c = P.Circuit('threshold ahead of a start')
            c.V('v', 's', '0', P.PWL([0.0, .5 * T, T], [0.0, .5, 2.5]))
            c.D('d', 's', 'k', 0.0, 1.0, float('inf'))
            c.V('vk', 'k', '0', .5 + gap)
            sim = P.Simulator(c, T, {}, backend=be)
            a = sim.transient(.5 * T, nsamp=2)
            runs = dict(uncut=sim.transient(.9 * T, nsamp=2), cut=sim.transient(.9 * T, start=a.end_state, nsamp=2),
                        key=sim.transient(.9 * T, t0=a.t1, x0=a.x1, key0=a.final_key, nsamp=2),
                        fresh=sim.transient(.9 * T, t0=a.t1, x0=a.x1, nsamp=2))
            for name, r in runs.items():
                on = [e['t'] - .5 * T for e in r.events if e['changes']]
                late = 0.0 if gap == 1e-8 and name in ('uncut', 'cut') else gap / 4 * T
                assert len(on) == 1 and abs(on[0] - late) <= sim.timing.tolerance, (be, name, gap, [t / T for t in on])
    print('[PASS] a diode whose threshold lies just ahead of a start')


def test_sensitivity_of_cut_runs():
    """d x(end) / d x(0) of circuits drawn at random, cut at one of their events with no action pending there; and of a capacitor
    that charges to 0.5 V, where a trigger connects a second one, at the instant of a gate edge in another circuit"""
    from tests.core.test_start_instant import drawn
    checked, edge = 0, np.log(2.0) + 3e-13             # within the timing tolerance after the crossing
    for be in BACKENDS:
        c = P.Circuit('crossing beside an edge')
        c.V('e', 'e', '0', 1.0)
        c.R('r', 'e', 'a', 1.0)
        c.C('c', 'a', '0', 1.0)
        c.SW('s', 'e', 'x', 0.0, float('inf'), 'g')
        c.R('rx', 'x', 'b', 1.0)
        c.C('cb', 'b', '0', 1.0)
        c.SW('so', 'e', 'o', 0.0, float('inf'), 'other')
        c.R('ro', 'o', 'q', 1.0)
        c.C('co', 'q', '0', 1.0)
        sim = P.Simulator(c, 4.0, {'g': 0, 'other': [(edge, 3.0)]}, backend=be)
        sim.add_trigger('t', 'v(a)', 'g', 1, const=-.5)
        first = sim.replay(np.zeros(3), 0.0, edge, jac=True)
        state = first['end_state']
        second, whole = sim.replay(t1=2.0, start=state, jac=True), sim.replay(np.zeros(3), 0.0, 2.0, jac=True)
        assert state.crossing and not (second['jac_bad'] or second['jac_nonsmooth']), (be, state)
        names, product = sim.state_names, second['Jz'][:3] @ first['Jz'][:3]
        bars.assert_agree(product, whole['Jz'][:3], '%s crossing beside an edge' % be)
        bars.assert_agree(product[names.index('cb.v'), names.index('c.v')], np.exp(-(2.0 - edge)), be)
    for be, count in (('cpp', 40), ('python', 4)):
        for seed in range(count):
            sim, _ = drawn(seed, be)
            n, end = len(sim.state_names), 2.3 * T
            x0 = sim.transient(.01 * T, nsamp=2).x0
            whole = sim.replay(x0, 0.0, end, jac=True)
            at = sorted({e['t'] for e in sim.transient(end, nsamp=2).events if .1 * T < e['t'] < 2.2 * T})
            for cut in at[::3]:
                first = sim.replay(x0, 0.0, cut, jac=True)
                state = first['end_state']
                second = sim.replay(t1=end, start=state, jac=True)
                if state.pending or any(r['jac_bad'] or r['jac_nonsmooth'] for r in (whole, first, second)):
                    continue
                checked += 1
                scale = np.maximum(np.abs(whole['x']), 1e-3)
                product = second['Jz'][:n] @ first['Jz'][:n]
                bars.assert_agree(product * scale / scale[:, None], whole['Jz'][:n] * scale / scale[:, None],
                                  '%s seed %d cut at %.9g T' % (be, seed, cut / T))
    assert checked > 60, checked
    print('[PASS] the sensitivity of runs cut at %d events and at a crossing beside a gate edge' % checked)


def test_values_changed_between_two_runs():
    """a rectifier into 1 V whose load voltage is set to 3 V between two runs: the diode that conducted at the end of the first
    blocks in the second, without a refusal; and one whose load resistance alone changes goes on conducting"""
    for be in BACKENDS:
        c = P.Circuit()
        c.V('v', 'a', '0', 2.0)
        c.D('d', 'a', 'x', 0.0, 1.0, float('inf'))
        c.R('r', 'x', 'k', 1.0)
        c.V('vk', 'k', '0', 1.0)
        sim = P.Simulator(c, T, {}, backend=be)
        state = sim.transient(T, nsamp=2).end_state
        assert state.key == (1,), (be, state)
        c.set('r', 3.0)
        bars.assert_agree(sim.transient(2 * T, start=state, nsamp=2).avg('d.i'), .25, be)
        c.set('vk', 3.0)
        r = sim.transient(2 * T, start=state, nsamp=2)
        assert r.final_key == (0,) and r.avg('d.i') == 0.0, (be, r.final_key, r.avg('d.i'))
    print('[PASS] element values changed between two runs')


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
    print('[PASS] a state where the source got another law')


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
                 test_duty_of_zero_at_a_reset, test_limit_at_an_edge, test_diode_at_a_corner, test_crossing_with_an_action,
                 test_drawn_circuits_at_their_events, test_unrounded_state,
                 test_threshold_ahead_of_a_start, test_sensitivity_of_cut_runs,
                 test_values_changed_between_two_runs, test_another_source_law, test_object):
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
