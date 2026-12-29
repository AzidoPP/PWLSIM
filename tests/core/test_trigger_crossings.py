"""A trigger fires once per crossing of its function, wherever a run starts, is cut or takes an event.

Checks:
- a function that crossed its threshold and stays above it (it overshoots and settles a little above, or runs along a
  flat top or through a dip that does not reach the threshold) fires once, also when it rises again;
- so does one whose gate another trigger writes back at the instant of its crossing, one that falls back through its
  threshold while a comparator elsewhere holds a node, and one of a run cut above the threshold whose event tolerance
  grows afterwards;
- a run cut between the crossing of a delayed comparator and its write equals the uncut run, and an orbit whose write
  lies across the period boundary has the averages of the closed form;
- a trigger that fired and whose function has settled far above its threshold is no part of the discrete state of an
  orbit: a two-level current oscillator beside it keeps its closed-form period;
- a function that waits above its threshold and dips below it between two points of the search, by 1e-8 to 1e-2 of its
  amplitude, fires where it comes back, one that turns above the threshold does not: against the roots of the closed form,
  with other edges and triggers in between, in every arithmetic;
- a ramp with a sine turns twice, 1e-3 to 0.2 rad about the point of its least slope, inside one step of the search: the
  trigger fires at the first of the three crossings between the turns, and one that waits is armed between them;
- the current of a balanced bridge is zero up to rounding: a comparator on it that fires is reported with its name; one on the
  zero of a current that has a size, and one on a signal of 1 pV beside 10 V, are not;
- a comparator just below the maximum of a slow voltage read behind a fast branch fires where the voltage reaches it.

usage: python -B -m tests.core.test_trigger_crossings"""
from __future__ import annotations

from tests.support import bars
import os
import warnings

import numpy as np

import pwlsim as P
from tests.core.test_record_pieces import FAST_BRANCHES, slow_maximum

T = 1e-3


def firings(result, name):
    return [e['t'] / T for e in result.events for q in e['triggered'] if q[1] == name]


def monitored(c):
    """a switch on the bit m from 1 V into 1 kohm: 1 mA while m is set"""
    c.V('vm', 'm1', '0', 1.0)
    c.SW('sm', 'm1', 'm2', 1.0, 1e9, 'm')
    c.R('rm', 'm2', '0', 1e3)


def test_settled_above():
    """a node crosses its threshold at 0.0033 T, overshoots and settles at 1 V, `off` above the threshold; an edge at t2
    lifts it and sets the bit that the crossing had reset: the trigger does not fire again"""
    count = 0
    for off in (1e-9, 5e-9, 1e-8, 3e-8, 1e-7):
        for t2 in np.linspace(3.0, 6.0, 13):
            c = P.Circuit()
            c.V('v', 'in', '0', 2.0)
            c.R('r1', 'in', 'n', 1e3)
            c.R('r2', 'n', '0', 1e3)
            c.C('c1', 'n', '0', 1e-8, v0=0.0)
            c.R('rc', 'n', 'k', 2e3)
            c.C('c2', 'k', '0', 1e-7, v0=5.0)
            c.V('vb', 'b', '0', 6.0)
            c.SW('s', 'b', 'n', 100.0, 1e12, 'p')
            monitored(c)
            gates = {'p': [(t2 * T, 9.9 * T)], 'm': [(t2 * T, 9.9 * T)]}
            sim = P.Simulator(c, 10 * T, gates)
            sim.add_trigger('over', 'c1.v', 'm', 0, direction=1, const=-(1.0 - off))
            r = sim.transient((t2 + 0.5) * T, nsamp=2)
            assert len(firings(r, 'over')) == 1, (off, t2, firings(r, 'over'))
            assert abs(r.value('sm.i', 'end') - 1 / 1001) <= bars.TOOL_RESOLUTION / 1e3, (off, t2)
            count += 1
    for level in (1e-9, 5e-9, 1.5e-8, 1e-7, 1e-5):
        for top, end in ((1 + level, 1 + level), (1 + 1e-3, 1.5)):       # a flat top; a dip
            c = P.Circuit()
            c.V('v', 'in', '0', P.PWL([0, .1 * T, .3 * T, .5 * T, .6 * T], [0, top, 1 + level, end, 2.0]))
            c.R('r', 'in', '0', 1e3)
            monitored(c)
            sim = P.Simulator(c, T, {'m': 1})
            sim.add_trigger('over', 'v.v', 'm', 0, direction=1, const=-1.0)
            times = firings(sim.transient(.8 * T, nsamp=2), 'over')
            assert len(times) == 1, (level, top, times)
            count += 1
    print('[PASS] a function that stays above its threshold fires once: %d runs' % count)


def test_gate_written_back_at_the_crossing():
    """a source steps onto the threshold of `up` (or a ppm beside it) and rises on; the switch that `up` closes lifts a
    node over the threshold of `trip`, which opens it again: one pulse, one count"""
    for level in (1 - 1e-6, 1.0, 1 + 1e-6):
        c = P.Circuit()
        c.V('a', 'a', '0', P.PWL([0, .3 * T, .3 * T, .8 * T], [0, 0, level, level + 1]))
        c.R('ra', 'a', '0', 1e3)
        c.V('vs', 's1', '0', 5.0)
        c.SW('ss', 's1', 's2', 1.0, 1e9, 'm')
        c.R('rs', 's2', '0', 1e3)
        c.Counter('n', 'm', 2)
        for bit, volts in (('n.b0', 1.0), ('n.b1', 2.0)):
            c.LogicSource('l' + bit, 'x' + bit, '0', bit, 0.0, volts, rout=1.0)
            c.R('r' + bit, 'x' + bit, '0', 1e6)
        sim = P.Simulator(c, T, {'m': 0})
        sim.add_trigger('up', 'a.v', 'm', 1, direction=1, const=-1.0)
        sim.add_trigger('trip', 'v(s2)', 'm', 0, direction=1, const=-2.0)
        r = sim.transient(.7 * T, nsamp=2)
        count = r.value('v(xn.b0)', 'end') + r.value('v(xn.b1)', 'end')
        assert len(firings(r, 'up')) == len(firings(r, 'trip')) == 1 and round(count) == 1, (level, count, r.events)
    print('[PASS] a gate written back at the instant of the crossing: one firing, one count')


def test_falling_through_beside_a_held_node():
    """a comparator holds v(a) at 0.5 V and feeds v(b), which rises through 0.3 V and 0.33 V and, after a step of the
    drive, falls back through both while v(a) is still held: every trigger fires once, on the way up"""
    for level, C2, low in ((.3, 2e-7, 1.5), (.25, 2e-7, 1.5), (.3, 5e-7, 1.5), (.2, 2e-7, 1.3)):
        c = P.Circuit()
        c.V('v', 'in', '0', P.PWL([0, .5 * T, .5 * T, T], [3, 3, low, low]))
        c.R('r', 'in', 'a', 1e3)
        c.R('l', 'a', '0', 1e3)
        c.C('c1', 'a', '0', 3e-8, v0=0.0)
        c.C('c2', 'b', '0', C2)
        c.R('l2', 'b', '0', 200.0)
        c.SW('s', 'a', 'b', 10.0, float('inf'), 'q')
        c.Comparator('q', 'v(a)', 0.5)
        monitored(c)
        sim = P.Simulator(c, T, {'m': 0})
        sim.add_trigger('first', 'v(b)', 'm', 1, direction=1, const=-level)
        sim.add_trigger('second', 'v(b)', 'm', 0, direction=1, const=-(level + .03))
        r = sim.transient(T, nsamp=2)
        assert r.value('v(b)', 'end') < level, (level, r.value('v(b)', 'end'))
        assert len(firings(r, 'first')) == len(firings(r, 'second')) == 1, (level, firings(r, 'first'))
        assert r.value('sm.i', 'end') < 1e-8, (level, r.value('sm.i', 'end'))
    print('[PASS] a function that falls back beside a held node fires on its way up only')


def test_tolerance_that_grows_after_a_cut():
    """v(a) - v(cm) crosses zero at 0.1 T and stays above it while the common mode, and with it the event tolerance of the
    difference, grows: the run cut at 0.25 T ends as the whole run does"""
    for common, above in ((1e3, 1e-6), (1e5, 1e-3)):
        c = P.Circuit()
        times = np.array([0, .1, .2, .3, .5, .6, .7, 1.]) * T
        cm = np.array([1, 1, 1, 1] + 4 * [common])
        c.V('cm', 'cm', '0', P.PWL(times, cm))
        c.R('rc', 'cm', '0', 1e3)
        c.V('a', 'a', '0', P.PWL(times, cm + np.array([-1e-3, 0, above, 1.01 * above, 1.02 * above, 1.03 * above,
                                                       1e-2 * common, 2e-2 * common])))
        c.R('ra', 'a', '0', 1e3)
        monitored(c)
        sim = P.Simulator(c, T, {'m': [(.55 * T, .999 * T)]})
        sim.add_trigger('over', {'v(a)': 1, 'v(cm)': -1}, 'm', 0, direction=1)
        whole = sim.transient(.9 * T, nsamp=2)
        a = sim.transient(.25 * T, nsamp=2)
        b = sim.transient(.9 * T, t0=.25 * T, x0=a.x1, key0=a.final_key, gv0=a.final_gv, pending0=a.final_pending,
                          suppress0=a.final_suppress, nsamp=2)
        for r in (whole, b):
            assert abs(r.value('sm.i', 'end') - 1 / 1001) <= bars.TOOL_RESOLUTION / 1e3, (common, r.events)
    print('[PASS] a crossing taken before a cut is not taken again when its event tolerance grows')


def test_write_across_a_cut():
    """a comparator with a delay of 0.1 T on a sine, its bit driving an RC node"""
    def build(phase):
        c = P.Circuit()
        c.V('v', 'a', '0', P.Sine(1.0, 1 / T, phase=phase))
        c.R('r', 'a', '0', 1e3)
        c.Comparator('q', 'v(a)', 0.0, delay=.1 * T)
        c.V('w', 'b', '0', 1.0)
        c.SW('s', 'b', 'd', 1e3, 1e9, 'q')
        c.C('c', 'd', '0', 1e-7)
        c.R('rl', 'd', '0', 1e3)
        return P.Simulator(c, T, {})

    def mean_current():
        """the mean switch current: half a period 1 kohm, half a period 1 Gohm in series with 1 kohm || 0.1 uF"""
        G1, G0, C = 2e-3, 1e-3 + 1e-9, 1e-7
        f1, f0, a1, a0 = 1e-3 / G1, 1e-9 / G0, np.exp(-G1 * .5 * T / C), np.exp(-G0 * .5 * T / C)
        v0 = (f0 * (1 - a0) + f1 * (1 - a1) * a0) / (1 - a0 * a1)
        v1 = f1 + (v0 - f1) * a1
        m1 = f1 * .5 + (v0 - f1) * (1 - a1) * C / G1 / T
        m0 = f0 * .5 + (v1 - f0) * (1 - a0) * C / G0 / T
        return (.5 - m1) * 1e-3 + (.5 - m0) * 1e-9
    sim = build(90.0)                       # the input falls through 0 at 0.25 T, the bit at 0.35 T
    whole = sim.transient(.7 * T, nsamp=2).value('v(d)', 'end')
    for cut in (.2, .26, .3, .34, .4):
        a = sim.transient(cut * T, nsamp=2)
        b = sim.transient(.7 * T, t0=cut * T, x0=a.x1, key0=a.final_key, gv0=a.final_gv, pending0=a.final_pending,
                          suppress0=a.final_suppress, nsamp=2)
        assert abs(b.value('v(d)', 'end') - whole) <= bars.TOOL_RESOLUTION, (cut, b.value('v(d)', 'end'), whole)
    for phase in (18.0, 100.0):                 # the bit rises at 0.05 T (crossing at -0.05 T), and inside the period
        r = build(phase).steady_state(nsamp=2)
        assert abs(r.avg('s.i') / mean_current() - 1) <= bars.TOOL_RESOLUTION, (phase, r.avg('s.i'))
    print('[PASS] a delayed write across a cut and across the period boundary')


def oscillator(p, monitor):
    """a current between two levels, (Ip - Il) (1 / m1 + 1 / m2) long, and two RC stages that settle during the ramp up"""
    c = P.Circuit()
    c.V('v1', 'a', '0', p['m1'] * 1e-5)
    c.SW('s1', 'a', 'x', 0.0, float('inf'), 'g')
    c.V('v2', 'b', '0', -p['m2'] * 1e-5)
    c.SW('s2', 'b', 'x', 0.0, float('inf'), 'gn')
    c.L('l', 'x', '0', 1e-5, i0=p['i0'])
    if monitor:
        c.V('vm', 'mi', '0', p['V'])
        c.SW('sm', 'mi', 'm0', p['r'], 1e8 * p['r'], 'g')
        c.R('rm0', 'm0', '0', 3 * p['r'])
        for i in (1, 2):
            c.R('rm%d' % i, 'm%d' % (i - 1), 'm%d' % i, p['r'])
            c.C('cm%d' % i, 'm%d' % i, '0', p['C'], v0=0.0)
            c.R('rl%d' % i, 'm%d' % i, '0', 5 * p['r'])
        c.V('vd', 'dd', '0', 1.0)
        c.SW('sd', 'dd', 'de', 10.0, 1e6, 'm')
        c.R('rd', 'de', '0', 1e3)
    sim = P.Simulator(c, 1e-5, {'g': 1, 'gn': 0, **({'m': 0} if monitor else {})})
    for name, d, level, v in (('up', 1, p['Ip'], 0), ('lo', -1, p['Il'], 1)):
        sim.add_trigger(name, 'l.i', 'g', v, direction=d, const=-level)
        sim.add_trigger(name + 'n', 'l.i', 'gn', 1 - v, direction=d, const=-level)
    if monitor:
        sim.add_trigger('mon', 'cm2.v', 'm', 1, direction=1, const=-.2 * p['V'])
        sim.add_trigger('mof', 'cm2.v', 'm', 0, direction=-1, const=-.1 * p['V'])
    return sim


def test_settled_trigger_in_an_orbit():
    count = 0
    rng = np.random.default_rng(7)
    for k in range(100):
        m1, mu, r = rng.uniform(.5, 2) * 1e5, rng.uniform(.3, 3), 10 ** rng.uniform(1, 3)
        p = dict(m1=m1, m2=mu * m1, Ip=rng.uniform(3, 9), r=r, C=1e-5 / r / rng.uniform(200, 3000),
                 V=rng.uniform(1, 400))
        D = mu / (1 + mu)
        p['i0'] = p['Ip'] - m1 * D * 1e-5 + rng.uniform(-.03, .03) * m1 * 1e-5 * D
        p['Il'] = p['Ip'] * rng.uniform(.3, .7)
        period = (p['Ip'] - p['Il']) * (1 / p['m1'] + 1 / p['m2'])
        r_ = oscillator(p, True).steady_state_autonomous('up', nsamp=2, gv0={'g': 1, 'gn': 0}, t_max=6e-4)
        assert abs(r_.info['period'] / period - 1) <= bars.TOOL_RESOLUTION, (k, r_.info['period'], period)
        assert not set(r_.info['suppress']) & {'mon', 'mof'}, (k, r_.info['suppress'])
        count += 1
    print('[PASS] an oscillator beside a settled trigger: %d orbits with their closed-form period' % count)


def test_below_a_slow_maximum():
    """thresholds 1e-2 .. 1e-6 below the maximum: the voltage of the state equations in 60 digits stands on the threshold at the
    event, before the maximum.  The guard, its rate and the states have to belong to one generator"""
    span, count = 1e-5, 0
    for L, shunt, load, _ in FAST_BRANCHES:
        _, output, turn = slow_maximum(L, shunt, load)
        top = float(output(turn))
        for below in (1e-2, 1e-4, 1e-6):
            for precision in ('required', 'full'):
                c = slow_maximum(L, shunt, load)[0]
                c.SW('S', 'q', '0', 1.0, 1e6, 'g')
                c.R('Rq', 'q', '0', 1.0)
                sim = P.Simulator(c, span, {'g': []}, precision=precision)
                sim.add_trigger('over', 'v(x)', 'g', 1, direction=1, const=-(1 - below) * top)
                times = [e['t'] for e in sim.transient(span, nsamp=2).events if e['triggered']]
                case = (L, shunt, load, below, precision, times)
                assert len(times) == 1 and times[0] < turn, case
                assert abs(float(output(times[0])) - (1 - below) * top) <= bars.TOOL_RESOLUTION * top, case
                count += 1
    print('[PASS] a comparator below a slow maximum behind a fast branch: %d runs' % count)


def two_tones(rng):
    """v(t) of two sines in t / T, its minima and maxima in (0, 3)"""
    p, q, a = rng.uniform(0, 2 * np.pi), rng.uniform(0, 2 * np.pi), rng.uniform(.1, .8)
    w = 2 * np.pi

    def v(t):
        return np.sin(w * t + p) + a * np.sin(3 * w * t + q)

    def slope(t):
        return w * np.cos(w * t + p) + 3 * w * a * np.cos(3 * w * t + q)
    fine = np.linspace(0.0, 3.0, 6001)
    return (p, q, a), v, roots(slope, fine), roots(lambda t: -slope(t), fine)


def roots(f, t):
    """the zeros at which f rises, one at most between two of the points t"""
    below = f(t) < 0
    at = np.flatnonzero(below[:-1] & ~below[1:])
    lo, hi = t[at], t[at + 1]
    for _ in range(60):
        mid = .5 * (lo + hi)
        left = f(mid) < 0
        lo, hi = np.where(left, mid, lo), np.where(left, hi, mid)
    return hi


def test_dip_between_two_points():
    rng = np.random.default_rng(5)
    count = fired = 0
    for n in range(160):
        (p, q, a), v, minima, maxima = two_tones(rng)
        turns = np.sort(np.concatenate([[0.0, 3.0], minima, maxima]))
        c = P.Circuit()
        law = P.Sine(1.0, 1 / T, phase=np.degrees(p)) + P.Sine(a, 3 / T, phase=np.degrees(q))
        c.V('v', 'in', '0', law)
        c.R('r', 'in', '0', 1e3)
        monitored(c)
        c.SW('g', 'm1', 'e', 1.0, P.INF, 'e')                    # edges elsewhere cut the grid of the search
        c.R('re', 'e', '0', 1e3)
        if n % 2:                                                # a stiff node: the precise flow with precision='full'
            c.C('cf', 'f', '0', 1e-9)
            c.R('rf', 'f', '0', 1e-7)
            c.R('rg', 'f', 'in', 1e3)
        edges = np.sort(rng.uniform(0, 1, 2)) * T
        sim = P.Simulator(c, T, {'m': 0, 'e': [tuple(edges)]}, steps=(200, 12, 5)[n % 3],
                          precision=('required', 'full')[n // 2 % 2])
        depth = 10.0 ** rng.uniform(-8, -2)
        inside = minima[(minima > .2) & (minima < 2.8)]
        level = v(inside[rng.integers(len(inside))])
        levels = {'dip': level + depth, 'above': level - depth, 'other': level + rng.uniform(0, 3) * depth}
        for name, at in levels.items():
            sim.add_trigger(name, 'v(in)', 'm', 1, direction=1, const=-at)
        r = sim.transient(3 * T, nsamp=2)
        for name, at in levels.items():
            want = roots(lambda t: v(t) - at, turns)
            got = np.array(firings(r, name))
            assert len(got) == len(want), (n, name, depth, got, want)
            # located to 1e-9 T; the slope vanishes with the depth of the dip
            assert np.all(np.abs(got - want) <= 1e-8), (n, name, depth, got - want)
            fired += len(want)
        count += 1
    print('[PASS] a dip below the threshold between two points arms the trigger: %d runs, %d crossings' % (count, fired))


def test_two_turns_inside_a_step():
    """v = A sin(w t) + b t with the least slope A w (cos(half) - 1) at w t = pi: a maximum and a minimum at pi -+ half.  A level
    between them is crossed upwards before the maximum and after the minimum"""
    w = 2 * np.pi
    count = 0
    for half in np.geomspace(1e-3, .2, 14):
        b = w * np.cos(half)

        def v(t):
            return b * t + np.sin(w * t)
        top, bottom = (np.pi - half) / w, (np.pi + half) / w
        for share in (.1, .5, .9):
            level = v(bottom) + share * (v(top) - v(bottom))
            want = roots(lambda t: v(t) - level, np.array([0.0, top, bottom, .9]))
            for steps in (25, 27, 41, 201):                          # the least slope lies in the middle of a step
                for stiff in (False, True):
                    c = P.Circuit()
                    c.V('v', 'in', '0', P.PWL([0, 2 * T], [0, 2 * b]) + P.Sine(1.0, 1 / T))
                    c.R('r', 'in', '0', 1e3)
                    monitored(c)
                    if stiff:
                        c.C('cf', 'f', '0', 1e-9)
                        c.R('rf', 'f', '0', 1e-7)
                        c.R('rg', 'f', 'in', 1e3)
                    sim = P.Simulator(c, T, {'m': 0}, steps=steps, precision='full' if stiff else 'required')
                    sim.add_trigger('up', 'v(in)', 'm', 1, direction=1, const=-level)
                    r = sim.transient(.9 * T, nsamp=2)
                    got = np.array(firings(r, 'up'))
                    # level and guard are resolved to about 1e-10 of 3 V; the slope between the turns is half^2 / 2
                    if v(top) - v(bottom) > 1e-8:
                        assert len(got) == 2 and np.all(np.abs(got - want) <= 1e-8 + 1e-9 / half ** 2), (half, share, steps, got, want)
                        count += 1
    print('[PASS] two turns inside a step: %d runs, the first and the last of three crossings' % count)


def test_function_that_is_zero():
    def bridge(imbalance):
        c = P.Circuit()
        c.V('v', 'in', '0', P.Sine(10.0, 1 / T))
        for node, r in (('a', 1e3), ('b', 1e3 * (1 + imbalance))):
            c.R('r' + node, 'in', node, r)
            c.C('c' + node, node, '0', 1e-7)
        c.L('l', 'a', 'b', 1e-2)
        c.R('d', 'a', 'b', 50.0)
        c.Comparator('zc', 'l.i', 0.0)
        return P.Simulator(c, T, {})

    def small_signal():
        c = P.Circuit()
        c.V('big', 'p', '0', P.Sine(10.0, 1 / T))
        c.R('rp', 'p', 'q', 1e3)
        c.C('cq', 'q', '0', 1e-7)
        c.V('v', 'in', '0', P.Sine(1e-12, 1 / T))
        c.R('r', 'in', 'a', 1e3)
        c.C('ca', 'a', '0', 1e-7)
        c.Comparator('zc', 'ca.v', 0.0)
        return P.Simulator(c, T, {})
    for sim, zero in ((bridge(0.0), True), (bridge(1e-9), False), (small_signal(), False)):
        for solve in (lambda: sim.transient(3 * T, nsamp=2), lambda: sim.transient(3 * T, record=False)):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                r = solve()
            event = (r if isinstance(r, dict) else r.info)['rounding_event']
            words = [str(w.message) for w in caught]
            if zero:
                assert event and event['trigger'] in ('zc.on', 'zc.off') and event['size'] < 1e-15, event
                assert len(words) == 1 and event['trigger'] in words[0] and 'zero up to rounding' in words[0], words
            else:
                assert event is None and not words, (event, words)
                assert isinstance(r, dict) or 5 <= len(firings(r, 'zc.on')) + len(firings(r, 'zc.off')) <= 7, r.events
    print('[PASS] a comparator that fires on the rounding of a zero is reported, one on a small signal is not')


def main():
    failed = 0
    for test in (test_settled_above, test_gate_written_back_at_the_crossing, test_falling_through_beside_a_held_node,
                 test_tolerance_that_grows_after_a_cut, test_write_across_a_cut, test_settled_trigger_in_an_orbit,
                 test_dip_between_two_points, test_two_turns_inside_a_step,
                 test_function_that_is_zero,
                 test_below_a_slow_maximum):
        try:
            test()
        except Exception as e:  # noqa: BLE001
            failed += 1
            print('[FAIL] %s: %s: %s' % (test.__name__, type(e).__name__, e))
    if failed:
        raise SystemExit(1)
    print('ALL TRIGGER CROSSING TESTS PASSED.')


if __name__ == '__main__':
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    main()
