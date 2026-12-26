"""The instant a run starts at: a run cut there equals the uncut run, a periodic orbit equals the settled transient.

Checks, on both backends:
- a trigger that switches off the gate an edge has just switched on, at an instant that also steps a source: the switch
  is off after it;
- a run cut where a delayed periodic source begins, and one cut beside a gate edge, a source knot or a delayed action
  by the rounding of its time;
- a trigger whose function a gate edge at the start lifts over its threshold (a current limit at the turn-on) fires as
  inside a run, in a continued run and in a periodic orbit, with its event; a fresh start fires nothing;
- the orbit of such a circuit against closed forms: mean values, the Floquet multiplier, the exact sensitivity; with a
  shooting origin at another edge, without a start key, and as the start of a load step;
- a source step, a sampled block, a delayed action and a limit at one start;
- a source step onto the threshold of a trigger, rising on, at a start from given gates without a start key: one crossing,
  one delayed action, with and without a discrete layer;
- a sampled duty and a carrier reset at one start: the pulses counted, continued with the configuration and from the gates
  alone; a held sample of a node that its own clock edge switches, at every kind of start;
- the actions pending at a start in any order: each acts at its own time;
- circuits drawn at random, their edges, clocks, source steps, delays and cuts on one grid.

usage: python -B -m tests.core.test_start_instant"""
from __future__ import annotations

import os

import numpy as np

import pwlsim as P
from tests.support import bars

T = 1e-5
BACKENDS = ('python', 'cpp')


def continued(sim, r, end, **kw):
    """the run r ended, continued to `end` with its whole discrete state"""
    return sim.transient(end, t0=r.t1, x0=r.x1, key0=r.final_key, gv0=r.final_gv, pending0=r.final_pending,
                         suppress0=r.final_suppress, nsamp=2, **kw)


def parts(sim, cuts, end):
    """the runs of [0, end] cut at `cuts`"""
    out = [sim.transient(cuts[0], nsamp=2)]
    for t in list(cuts[1:]) + [end]:
        out.append(continued(sim, out[-1], t))
    return out


def events(*runs):
    return [(round(e['t'] / T, 9), e['kind'], sorted(map(tuple, e['changes'])), sorted(map(tuple, e['triggered'])))
            for r in runs for e in r.events]


def firings(name, *runs):
    return [round(e['t'] / T, 9) for r in runs for e in r.events for q in e['triggered'] if q[1] == name]


def test_edge_undone_beside_a_source_step():
    """the supply steps from 6 V to 12 V at the instant the switch into 1 ohm closes; its current limit of 5 A opens it at
    once, and it stays open until the next edge"""
    for be in BACKENDS:
        for step in (.25, .6):                          # with the edge; away from it
            c = P.Circuit()
            c.V('v', 'in', '0', P.Square(6.0, 12.0, T, delay=step * T))
            c.SW('s', 'in', 'x', 0.0, float('inf'), 'g')
            c.R('r', 'x', '0', 1.0)
            sim = P.Simulator(c, T, {'g': [(.25 * T, .75 * T)]}, backend=be)
            sim.add_trigger('lim', 's.i', 'g', 0, direction=1, const=-5.0)
            r = sim.transient(.5 * T, nsamp=2)
            assert firings('lim', r) == [.25], (be, step, r.events)
            assert r.value('s.i', 'end') == 0.0 and not r.final_gv[0], (be, step, r.value('s.i', 'end'))
    print('[PASS] an edge undone at an instant that steps a source: the switch is open after it')


def test_cut_where_a_source_begins():
    """a sawtooth held at 0 until 0.875 T: its value just before is 0, not the 1 V a repeating one would have, and a
    comparator on it does not set its latch where the run is cut there"""
    for be in BACKENDS:
        c = P.Circuit()
        c.V('v', 'a', '0', P.Sawtooth(0.0, 1.0, T, delay=.875 * T))
        c.R('r', 'a', '0', 1e3)
        c.Comparator('q', 'v(a)', .25)
        c.Latch('m', 'q', 'never')
        c.V('w', 'b', '0', 1.0)
        c.SW('s', 'b', 'd', 1e3, 1e9, 'm')
        c.C('c', 'd', '0', 1e-9)
        c.R('rl', 'd', '0', 1e3)
        sim = P.Simulator(c, T, {'never': 0}, backend=be)
        whole = sim.transient(1.5 * T, nsamp=2)
        cut = parts(sim, [.875 * T], 1.5 * T)
        assert events(whole) == events(*cut) and firings('q.on', *cut) == [1.125], (be, events(whole), events(*cut))
        bars.assert_agree(cut[-1].x1, whole.x1, '%s: end state' % be)
    print('[PASS] a run cut where a delayed periodic source begins')


def test_cut_beside_an_edge():
    """a switch edge at .375 T of every period and a cut at (k + .375) T, whose times differ by rounding: the edge acts
    once"""
    for be in BACKENDS:
        c = P.Circuit()
        c.V('v', 'in', '0', 1.0)
        c.SW('s', 'in', 'x', 1e3, 1e9, 'g')
        c.R('r', 'x', '0', 1e3)
        c.C('c', 'x', '0', 1e-9)
        c.Counter('n', 'g', 3)
        for k in range(3):
            c.LogicSource('l%d' % k, 'y%d' % k, '0', 'n.b%d' % k, 0.0, 2.0 ** k, rout=1.0)
            c.R('r%d' % k, 'y%d' % k, '0', 1e9)
        sim = P.Simulator(c, T, {'g': [(3 * (T / 8), 7 * (T / 8))]}, backend=be)
        for k in range(1, 6):
            for cut in ((k + .375) * T, k * T + 3 * (T / 8), (8 * k + 3) * T / 8, np.nextafter((k + .375) * T, 0.0),
                        np.nextafter((k + .375) * T, 1.0)):
                r = parts(sim, [cut], (k + .5) * T)[-1]
                count = sum(r.value('v(y%d)' % j, 'end') for j in range(3))
                assert round(count) == k + 1, (be, k, cut, count)
    print('[PASS] an edge at the cut of a run acts once, whatever the rounding of the two times')


def test_cut_beside_a_knot_or_an_action():
    """a square wave steps through a trigger's threshold and a delayed write follows it by .25 T; cut within rounding of
    either: every step and every write acts once"""
    for be in BACKENDS:
        rng = np.random.default_rng(3)
        for _ in range(60 if be == 'cpp' else 12):
            phase, k = rng.uniform(.05, .3), int(rng.integers(1, 4))
            c = P.Circuit()
            c.V('v', 'a', '0', P.Square(0.0, 1.0, T, delay=phase * T))
            c.R('r', 'a', '0', 1e3)
            c.V('w', 'b', '0', 1.0)
            c.SW('s', 'b', 'x', 1e3, 1e9, 'g')
            c.R('rl', 'x', '0', 1e3)
            sim = P.Simulator(c, T, {'g': 0}, backend=be)
            sim.add_trigger('up', 'v(a)', 'g', 1, direction=1, const=-.5, delay=.25 * T)
            sim.add_trigger('down', 'v(a)', 'g', 0, direction=-1, const=-.5)
            whole = sim.transient((k + .9) * T, nsamp=2)
            at = (k + phase + .25 * int(rng.integers(0, 2))) * T
            for cut in (at, np.nextafter(at, 0.0), np.nextafter(at, 1.0)):
                assert events(*parts(sim, [cut], (k + .9) * T)) == events(whole), (be, phase, k, cut)
    print('[PASS] a source step and a delayed action at the cut of a run act once')


def limited(be, phase=0.0, delay=0.0, drive=None, **kw):
    """a switch closed by the schedule for half a period into 1 ohm and an RC node, with a current limit of 5 A that the
    turn-on exceeds at once"""
    c = P.Circuit()
    c.V('v', 'in', '0', 10.0 if drive is None else drive)
    c.SW('s', 'in', 'x', 0.0, float('inf'), 'g')
    c.R('r', 'x', '0', 1.0)
    c.R('r1', 'x', 'y', 3e3)
    c.C('c', 'y', '0', 1e-9)
    sim = P.Simulator(c, T, {'g': [(phase * T, (phase + .5) * T)]}, backend=be, **kw)
    sim.add_trigger('lim', 's.i', 'g', 0, direction=1, const=-5.0, delay=delay)
    return sim


def rc_orbit(on):
    """(v(y) at the turn-on, its mean, the multiplier) of the RC node of `limited`: 3 kohm to 10 V for a time on, then
    3.001 kohm to ground"""
    ton, toff = 3e3 * 1e-9, 3001.0 * 1e-9
    a, b = np.exp(-on / ton), np.exp(-(T - on) / toff)
    v0 = 10.0 * (1 - a) * b / (1 - a * b)
    v1 = 10.0 + (v0 - 10.0) * a
    return v0, (10.0 * on + (v0 - 10.0) * ton * (1 - a) + v1 * toff * (1 - b)) / T, a * b


def test_limit_at_the_turn_on():
    """the run cut at every turn-on equals the uncut run; the orbit has the closed form of an on-time equal to the delay of
    the limit, wherever the schedule lies in the period, and its event at the start names the trigger"""
    for be in BACKENDS:
        for delay in (0.0, .125 * T):
            sim = limited(be, 0.0, delay)
            whole = sim.transient(3.75 * T, nsamp=2)
            cut = parts(sim, [T, 2 * T, 3 * T], 3.75 * T)
            assert events(whole) == events(*cut), (be, delay, events(whole), events(*cut))
            assert firings('lim', *cut) == [1.0, 2.0, 3.0], (be, delay, firings('lim', *cut))
            bars.assert_agree(cut[-1].x1, whole.x1, '%s: end state' % be, scale=10.0)
            v0, mean, mu = rc_orbit(delay)
            for phase in (0.0, .25):
                sim = limited(be, phase, delay)
                for start in ({}, dict(n_init=0), dict(x0={'c.v': 1.0}), dict(origin=.25 * T), dict(route='newton')):
                    r = sim.steady_state(nsamp=2, **start)
                    what = '%s delay %g phase %g %s' % (be, delay / T, phase, start)
                    assert firings('lim', r) == [phase], (what, r.events)
                    assert abs(r.avg('s.i') - 10.0 * delay / T) <= .02 * delay / T, (what, r.avg('s.i'))
                    bars.assert_agree(r.avg('v(y)'), mean, what, scale=10.0)
                    if phase == 0.0:
                        bars.assert_agree(r.x0, [v0], what, scale=10.0)
                    if delay:
                        bars.assert_agree(r.info['floquet']['mu_max'], mu, what)
                    x1, J, _ = sim.period_map(r.x0, key0=r.key_start)
                    bars.assert_agree(x1, r.x0, what, scale=10.0)
                    bars.assert_agree(J, [[mu]], what)
            first = [e for e in limited(be, 0.0, delay).steady_state(nsamp=2).events if e['t'] == 0.0]
            gates = [] if delay == 0.0 else [('gate:g', 0, 1), ('s', 0, 1)]
            assert len(first) == 1 and sorted(first[0]['changes']) == gates, (be, delay, first)
    print('[PASS] a current limit reached at the turn-on: cut runs, orbits and multipliers')


def test_fresh_start_fires_nothing():
    """a run without a state before it has nothing to be crossed from: a limit exceeded at its start waits for its
    function to come back"""
    for be in BACKENDS:
        sim = limited(be)
        r = sim.transient(1.25 * T, nsamp=2)
        assert firings('lim', r) == [1.0] and not [e for e in r.events if e['t'] == 0.0], (be, r.events)
        early = sim.transient(.25 * T, nsamp=2).value('s.i', 'end')
        assert abs(early - 10.0) <= .01, (be, early)
    print('[PASS] a fresh start judges no trigger')


def test_load_step_from_an_orbit():
    """transient_steps continues an orbit from its start, the turn-on limit included"""
    from pwlx.control import transient_steps
    for be in BACKENDS:
        sim = limited(be, 0.0, .125 * T)
        orbit = sim.steady_state(nsamp=2)
        first, second = transient_steps(sim, [(T, {}), (2 * T, {'r': 1.25})], start=orbit)
        assert firings('lim', first, second) == [0.0, 1.0], (be, first.events, second.events)
        bars.assert_agree(first.x1, orbit.x0, be, scale=10.0)
    print('[PASS] a load step from an orbit whose period starts with a firing')


def test_everything_at_one_start():
    """at the cut the supply steps from 4 V to 12 V, a clock samples the switch current (its value before the turn-on) and
    a delayed write is due, all with the edge that closes the switch and the limit that opens it"""
    for be in BACKENDS:
        for writes in (False, True):
            sim = limited(be, .25, 0.0, P.Square(4.0, 12.0, T, delay=.25 * T))
            c = sim.ckt
            c.Clock('ck', T, offset=.25 * T)
            c.ZOH('hold', 's.i', 'ck')
            c.E('e', 'h', '0', 'hold.y0')
            c.R('re', 'h', '0', 1e3)
            c.V('w', 'b', '0', 1.0)
            c.SW('sm', 'b', 'd', 1e3, 1e9, 'm')
            c.R('rm', 'd', '0', 1e3)
            sim = P.Simulator(c, T, dict(sim.gates, m=0), backend=be)
            sim.add_trigger('lim', 's.i', 'g', 0, direction=1, const=-5.0)
            if writes:
                sim.add_trigger('late', 'v.v', 'm', 1, direction=-1, const=-8.0, delay=.5 * T)
                sim.add_trigger('off', 'v.v', 'm', 0, direction=-1, const=-8.0, delay=.75 * T)
            end = 2.6 * T
            whole = sim.transient(end, nsamp=2)
            for cuts in ([1.25 * T], [.25 * T, 1.25 * T, 2.25 * T], [.75 * T, 1.0 * T, 1.25 * T, 1.5 * T]):
                cut = parts(sim, cuts, end)
                assert events(whole) == events(*cut), (be, writes, cuts, events(whole), events(*cut))
                bars.assert_agree(cut[-1].x1, whole.x1, be, scale=10.0)
            assert firings('lim', whole) == [.25, 1.25, 2.25], (be, whole.events)
            assert abs(whole.value('v(h)', 'end')) <= 1e-9, (be, whole.value('v(h)', 'end'))
    print('[PASS] a source step, a sampled block, a delayed action and a limit at the start of a run')


def test_step_onto_a_threshold():
    # v(p) = 1 V, from T / 2 on 2.8 V + (t - T / 2) 1e5 V/s: it crosses 2.8 V once, by the step, and does not come back
    for be in BACKENDS:
        for discrete in (True, False):
            c = P.Circuit('step')
            c.V('v', 'p', '0', P.PiecewisePoly([0.0, T / 2], [[1.0], [2.8, 1e5]]))
            c.R('r', 'p', '0', 1.0)
            c.SW('S', 'p', 'd', 0.0, P.INF, 'g')
            c.R('rd', 'd', '0', 1.0)
            if discrete:
                c.Logic('q', 'not', ['g'])
            sim = P.Simulator(c, T, {'g': 0}, backend=be)
            sim.add_trigger('up', 'v(p)', 'g', 1, const=-2.8, delay=T / 4)
            whole, half = sim.transient(0.6 * T, nsamp=2), sim.transient(T / 2, nsamp=2)
            r = sim.transient(0.6 * T, t0=T / 2, x0=half.x1, gv0=half.final_gv, nsamp=2)
            for name, run in (('uncut', whole), ('from T / 2', r)):
                assert [p[1:] for p in run.final_pending] == [('g', 1)], (be, discrete, name, run.final_pending)
                bars.assert_agree(run.final_pending[0][0], 0.15 * T, name, scale=T)
    print('[PASS] a source steps onto a threshold at the start: the trigger fires once, both backends')


def test_sampled_duty_at_a_carrier_reset():
    """a regular-sampled PWM: at every reset of the carrier a clock samples the duty, 0.4 and 0.6 or -0.1 in turn, and a
    counter counts the pulses of the comparator.  The new carrier meets the new duty: no pulse where that is -0.1, cut at the resets
    or not"""
    for be in BACKENDS:
        c = P.Circuit()
        c.V('ca', 'ca', '0', P.Sawtooth(0.0, 1.0, T))
        c.R('rc', 'ca', '0', 1e3)
        c.V('ref', 'ref', '0', P.Steps([.5 * T, 1.5 * T, 2.5 * T, 3.5 * T, 4.5 * T], [-.1, .6, -.1, .3, -.1], initial=.4))
        c.R('rf', 'ref', '0', 1e3)
        c.Clock('ck', T)
        c.ZOH('d', 'v(ref)', 'ck')
        c.Comparator('pw', 'd.y0', 'v(ca)')
        c.Logic('npw', 'not', ['pw'])
        c.Counter('n', 'npw', 3)
        sim = P.Simulator(c, T, {}, backend=be)
        whole = sim.transient(5.5 * T, nsamp=2)
        assert firings('pw.on', whole) == [2.0, 4.0], (be, events(whole))
        for keyed in (True, False):
            runs = [sim.transient(T, nsamp=2)]
            for t in (2 * T, 3 * T, 4 * T, 5 * T, 5.5 * T):
                r = runs[-1]
                runs.append(sim.transient(t, t0=r.t1, x0=r.x1, gv0=r.final_gv, pending0=r.final_pending,
                                          suppress0=r.final_suppress, nsamp=2, **(dict(key0=r.final_key) if keyed else {})))
            assert events(whole) == events(*runs), (be, keyed, events(whole), events(*runs))
            count = dict(zip(sim.net.gate_names, runs[-1].final_gv))
            assert (count['n.b0'], count['n.b1'], count['n.b2']) == (1, 1, 0), (be, keyed, count)
    print('[PASS] a sampled duty at the reset of its carrier: the pulses of a run cut there')


def test_sample_of_a_switched_node():
    """a clock edge raises a node from 0 V to 1 V and clocks a hold of it: 0 V, the left limit, at an edge inside a run and
    at the start of a fresh run, of a run continued with and without its configuration, and of an orbit.  With an inductor
    current that only the edge gives a path a fresh run has no network before it and holds the node after it"""
    for be in BACKENDS:
        def circuit(i0):
            c = P.Circuit()
            c.Clock('ck', T, duty=.4)
            c.LogicSource('l', 'y', '0', 'ck', 0.0, 1.0)
            c.R('ry', 'y', '0', 1.0)
            c.ZOH('h', 'v(y)', 'ck')
            if i0:
                c.L('L', 'x', '0', 1e-3, i0=i0)
                c.SW('s', 'x', '0', 1.0, float('inf'), 'ck')
            return P.Simulator(c, T, {}, backend=be)

        def held(r):
            return float(r.x1[r.sim.state_names.index('h.y0')])
        sim = circuit(0.0)
        a = sim.transient(T, nsamp=2)
        state = dict(t0=T, x0=a.x1, gv0=a.final_gv, nsamp=2)
        runs = dict(fresh=sim.transient(.2 * T, nsamp=2), uncut=sim.transient(1.2 * T, nsamp=2),
                    key=sim.transient(1.2 * T, key0=a.final_key, **state), gates=sim.transient(1.2 * T, **state),
                    orbit=sim.steady_state(nsamp=2))
        assert all(abs(held(r)) <= 1e-12 for r in runs.values()), (be, {k: held(r) for k, r in runs.items()})
        assert abs(held(circuit(1.0).transient(.2 * T, nsamp=2)) - 1.0) <= 1e-12, be
    print('[PASS] a hold of a node that its own clock edge switches reads the node before the edge at every start')


def test_pending_actions_in_any_order():
    """a switch closed by an action at T and opened by one at 2 T charges a capacitor for T"""
    for be in BACKENDS:
        c = P.Circuit()
        c.V('v', 'in', '0', 1.0)
        c.SW('s', 'in', 'a', 0.0, float('inf'), 'g')
        c.R('r', 'a', 'o', 1.0)
        c.C('co', 'o', '0', T)
        sim = P.Simulator(c, 5 * T, {'g': 0}, backend=be)
        sim.add_trigger('never', 'co.v', 'g', 0, const=-10.0)
        for actions in ([(T, 0, 1), (2 * T, 0, 0)], [(2 * T, 0, 0), (T, 0, 1)]):
            out = sim.replay([0.0], 0.0, 5 * T, pending0=actions)
            assert abs(out['x'][0] - (1.0 - np.exp(-1.0))) <= 1e-12 and not len(out['pending']), (be, actions, out['x'])
    print('[PASS] pending actions act at their own times, in whatever order they are given')


def test_sensitivity_across_the_start():
    """an action pending at the start, and one due there with the edge and the limit: the exact sensitivity of the run
    against differences"""
    for be in BACKENDS:
        c = limited(be).ckt
        c.V('w', 'b', '0', 1.0)
        c.SW('sm', 'b', 'd', 1e3, 1e9, 'm')
        c.C('cm', 'd', '0', 1e-9)
        c.R('rm', 'd', '0', 3e3)
        sim = P.Simulator(c, T, {'g': [(.25 * T, .75 * T)], 'm': 0}, backend=be)
        sim.add_trigger('lim', 's.i', 'g', 0, direction=1, const=-5.0)
        a = sim.transient(1.25 * T, nsamp=2)
        for due in (.05 * T, 0.0):
            def run(x, tau, jac=False):
                return sim.replay(np.array(x), 1.25 * T, 1.7 * T, key0=a.final_key, gv0=a.final_gv, jac=jac,
                                  pending0=sim.pending_actions([(1.25 * T + tau, 'm', 1)]))
            r = run(a.x1, due, True)
            steps = [(np.array(a.x1) + 1e-3 * np.eye(2)[k], due, 1e-3) for k in range(2)]
            fd = [(run(x, tau)['x'] - r['x']) / h for x, tau, h in steps]
            fd.append((run(a.x1, due + 1e-5 * T)['x'] - r['x']) / 1e-5)
            assert not r['jac_bad'] and not r['jac_nonsmooth'], (be, due)
            bars.assert_agree(np.array(r['Jz'][:2]) * [1.0, 1.0, T], np.array(fd).T, '%s due %g' % (be, due / T), rel=1e-3)
            assert abs(r['Jz'][1, 2]) * T > .01, (be, due, r['Jz'])
    print('[PASS] the sensitivity to the start state and to an action due at the start')


def drawn(seed, be):
    """a buck stage with a snubber, a current limit and further triggers, clocks and source steps, everything scheduled on
    the grid T / 8"""
    rng = np.random.default_rng(seed)
    at = lambda: int(rng.integers(0, 8)) * T / 8        # noqa: E731
    on, phase = int(rng.integers(1, 7)) * T / 8, at() if rng.random() < .5 else 0.0
    c = P.Circuit()
    c.V('vin', 'in', '0', 10.0 if rng.random() < .5 else P.Square(6.0, 12.0, T, delay=at()))
    c.SW('hi', 'in', 'x', 1e-2, 1e8, 'g')
    c.D('d', '0', 'x', .5, 1e-3, 1e8)
    c.L('L', 'x', 'y', 10 ** rng.uniform(-5.5, -4), i0=rng.uniform(0, 4))
    c.C('co', 'y', '0', 1e-6, v0=rng.uniform(0, 6))
    c.R('ro', 'y', '0', rng.uniform(1, 20))
    c.R('rs', 'x', 's', rng.uniform(1, 5))
    c.C('cs', 's', '0', 10 ** rng.uniform(-9.5, -8))
    c.V('vm', 'm1', '0', 1.0)
    c.SW('sm', 'm1', 'm2', 1e2, 1e8, 'm')
    c.C('cm', 'm2', '0', 1e-9)
    c.R('rm', 'm2', '0', 1e3)
    limit, triggers, gates = rng.uniform(.5, 5), [], {'m': [(0.0, .5 * T)]}
    if seed % 2:
        gates['g'] = [(phase, phase + on)] if phase + on <= T else [(phase, T), (0.0, phase + on - T)]
        c.Clock('ck', T, offset=at())
        c.ZOH('hold', 'hi.i', 'ck')
        c.E('eh', 'h', '0', 'hold.y0')
        c.R('rh', 'h', '0', 1e3)
        triggers += [('lim', 'hi.i', 'g', 0, 1, float(rng.choice([0.0, T / 8, .03 * T])), limit),
                     ('held', 'v(h)', 'm', 1, 1, 0.0, rng.uniform(.5, 3))]
    else:
        c.Clock('ck', T, offset=phase)
        c.V('ramp', 'ra', '0', P.Sawtooth(0.0, 1.0, T, delay=phase))
        c.R('rra', 'ra', '0', 1e3)
        c.Comparator('q', {'hi.i': 1.0, 'v(ra)': rng.uniform(0, 2)}, limit, delay=.02 * T)
        c.Latch('g', 'ck', 'q', dominant='reset')
        triggers.append(('over', 'hi.i', 'm', 0, 1, float(rng.choice([0.0, T / 8])), limit))
    sim = P.Simulator(c, T, gates, backend=be)
    for name, expr, gate, value, direction, delay, level in triggers:
        sim.add_trigger(name, expr, gate, value, direction=direction, delay=delay, const=-level)
    cuts = sorted(set((rng.integers(1, 20, int(rng.integers(1, 5))) * T / 8).tolist()))
    return sim, cuts


def test_drawn_circuits():
    fired = 0
    for be, count in (('cpp', 150), ('python', 16)):
        for seed in range(count):
            sim, cuts = drawn(seed, be)
            whole = sim.transient(2.6 * T, nsamp=2)
            cut = parts(sim, cuts, 2.6 * T)
            a, b = events(whole), events(*cut)
            assert [e[1:] for e in a] == [e[1:] for e in b], (be, seed, cuts, [e for e in a if e not in b],
                                                              [e for e in b if e not in a])
            assert np.allclose([e[0] for e in a], [e[0] for e in b], rtol=0, atol=bars.TOOL_RESOLUTION), (be, seed)
            scale = np.maximum(np.max(np.abs([r.x1 for r in cut + [whole]]), axis=0), 1e-3)
            bars.assert_agree(cut[-1].x1 / scale, whole.x1 / scale, '%s seed %d' % (be, seed), scale=1.0)
            assert (cut[-1].final_suppress, list(cut[-1].final_gv)) == (whole.final_suppress, list(whole.final_gv))
            fired += sum(any(e['t'] == r.t0 and e['triggered'] for e in r.events) for r in cut[1:])
    assert fired > 20, fired
    print('[PASS] circuits drawn at random: cut runs equal the uncut run, %d of them start with a firing' % fired)


def main():
    failed = 0
    for test in (test_edge_undone_beside_a_source_step, test_cut_where_a_source_begins, test_cut_beside_an_edge,
                 test_cut_beside_a_knot_or_an_action, test_limit_at_the_turn_on, test_fresh_start_fires_nothing,
                 test_load_step_from_an_orbit, test_everything_at_one_start, test_step_onto_a_threshold,
                 test_sampled_duty_at_a_carrier_reset, test_sample_of_a_switched_node, test_pending_actions_in_any_order,
                 test_sensitivity_across_the_start, test_drawn_circuits):
        try:
            test()
        except Exception as e:  # noqa: BLE001
            failed += 1
            print('[FAIL] %s: %s: %s' % (test.__name__, type(e).__name__, e))
    if failed:
        raise SystemExit(1)
    print('ALL START INSTANT TESTS PASSED.')


if __name__ == '__main__':
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    main()
