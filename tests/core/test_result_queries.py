"""Queries of a recorded result, the two backends against each other: states, averages, rms values, peaks, waveforms,
integrals, end values, Fourier coefficients (both methods), products, energies, losses, balance, split, audit and the
data of the events.  Errors are relative to max(1, |python|) at the bar of each quantity.  Records whose answers have a
closed form are checked against it on both: one sliding segment, a pulse shorter than an ulp of the clock.

    python -B -m tests.core.test_result_queries"""
import numpy as np

import pwlsim as P
from tests.support.circuits import coupled_charge, greinacher, lcc_fb
from tests.support.outcomes import compare_backends


def near(got, want, bar, what, floor=1.0):
    error = np.linalg.norm(np.asarray(got) - np.asarray(want))
    assert error <= bar * max(floor, np.linalg.norm(np.asarray(want))), (what, error, got, want)


def check_expression(a, b, name, expr):
    """one output of the Python result a and the C++ result b"""
    def at(what):
        return '%s %s(%s)' % (name, what, expr)
    near(b.avg(expr), a.avg(expr), 1e-9, at('avg'))
    near(b.rms(expr), a.rms(expr), 1e-9, at('rms'))
    pa, pb = a.peak(expr), b.peak(expr)
    for key in ('min', 'max'):
        near(pb[key], pa[key], 1e-7, at('peak ' + key))
    (ta, ya), (tb, yb) = a.wave(expr), b.wave(expr)
    assert len(tb) == len(ta), at('wave points')
    near(yb, ya, 1e-7, at('wave'))
    near(b.integral_wave(expr)[1], a.integral_wave(expr)[1], 1e-8, at('integral_wave'))
    for which in ('start', 'end'):
        near(b.value(expr, which), a.value(expr, which), 1e-8, at(which + ' value'))
    ca, info = a.fourier(expr, 8, info=True)
    cb, info_b = b.fourier(expr, 8, info=True)
    near(cb, ca, 1e-8, at('fourier'))
    if info['parseval'] is not None:
        assert info_b['parseval'] is not None and abs(info_b['parseval'] - info['parseval']) < 1e-8, at('parseval')
    near(b.fourier(expr, 8, method='eform'), cb, 1e-8, at('fourier eform against auto'))


def check_events(a, b, name, scatter):
    """data of the first event, di/dt of the first and the last against the reference's own scatter, recovery charge"""
    if not a.events:
        return
    ea, eb = a.events[0], b.events[0]
    assert abs(eb['t'] - ea['t']) <= 1e-12, (name, eb['t'], ea['t'])
    for key in ('v_before', 'i_before', 'v_after', 'i_after'):
        near(eb[key], ea[key], 1e-8, '%s event %s' % (name, key))
    for k, spread in zip((0, -1), scatter):
        error = np.linalg.norm(b.events[k]['didt_before'] - a.events[k]['didt_before'])
        bar = max(1e-2 * max(1.0, np.linalg.norm(a.events[k]['didt_before'])), 8.0 * spread)
        print('  %s: di/dt of event %d: |cpp - python| %.3e, scatter of the reference %.3e' % (name, k, error, spread))
        assert error <= bar, (name, k, error, bar)
    if 'qrr' in a.events[-1]:
        assert abs(b.events[-1]['qrr']['D1']['Qrr'] - a.events[-1]['qrr']['D1']['Qrr']) < 1e-15, name


def check(name, build, periods, expressions, pair, switch, steps=None):
    """build(backend, steps) -> simulator; a second Python run with one step more per period (same exact solution,
    another rounding path) measures the scatter of di/dt just before an event"""
    def run(backend):
        sim = build(backend)
        return sim.transient(periods * sim.T, nsamp=150)
    got = compare_backends(run, name)
    a, b = got['python'], got['cpp']
    # di/dt just before an event is Y_i M z: in a stiff configuration |Y_i| |M| |z| >> |Y_i M z| and the value carries
    # the rounding of z amplified by that ratio
    scatter = [0.0, 0.0]
    if steps:
        sim = build('python', steps)
        other = sim.transient(periods * sim.T, nsamp=150)
        if len(other.events) == len(a.events) and a.events:
            scatter = [float(np.linalg.norm(other.events[k]['didt_before'] - a.events[k]['didt_before']))
                       for k in (0, -1)]
    assert abs(b.span - a.span) <= 1e-12, name
    near(b.x1, a.x1, 1e-8, name + ' end state')
    for expr in expressions:             # single outputs first, before anything asks for all of them
        check_expression(a, b, name, expr)
    near(b.integral_prod(*pair), a.integral_prod(*pair), 1e-9, name + ' integral_prod')
    near(b.stored_energy(which='end'), a.stored_energy(which='end'), 1e-10, name + ' stored energy')
    ba, bb = a.balance(), b.balance()
    near(bb['P_in'], ba['P_in'], 1e-8, name + ' P_in')
    near(bb['P_diss'], ba['P_diss'], 1e-8, name + ' P_diss')
    assert bb['rel'] < 1e-10, (name, bb['rel'])
    la, lb = a.losses(), b.losses()
    for element in (e.name for e in a.sim.ckt.elements if e.kind in ('R', 'SW', 'D')):
        near(lb[element], la[element], 1e-8, '%s loss of %s' % (name, element))
    sa, sb = a.split(switch)['on'], b.split(switch)['on']
    near(sb['t'], sa['t'], 1e-9, name + ' split time', floor=1e-12)
    near(sb['int_vi'], sa['int_vi'], 1e-8, name + ' split energy')
    assert b.audit(1e-6)['ok'] == a.audit(1e-6)['ok'], name
    check_events(a, b, name, scatter)
    print('[PASS] %s: result queries and event data' % name)


def multiplier(be, steps=64):
    ckt, gates, T, _ = greinacher(stages=2)
    return P.Simulator(ckt, T, gates, steps=steps, backend=be)


def full_bridge(be, steps=80):
    ckt, gates, T, _ = lcc_fb()
    return P.Simulator(ckt, T, gates, steps=steps, backend=be)


def coupled(be, steps=50):
    return P.Simulator(coupled_charge(), 1e-5, {}, steps=steps, backend=be)


def test_cancellation():
    """an RC charge a factor 1e-8 from its end value under a 100 V source: the small resistor voltage and the balance"""
    def run(backend):
        ckt = P.Circuit('StiffCancel')
        ckt.V('Vin', 'in', '0', 100.0)
        ckt.R('R1', 'in', 'n1', 1000.0)
        ckt.C('C1', 'n1', '0', 100e-6, v0=99.999999)
        return P.Simulator(ckt, 1e-8, {}, steps=10, backend=backend).transient(1e-8, nsamp=20)
    got = compare_backends(run, 'cancellation')
    a, b = got['python'], got['cpp']
    near(b.avg('R1.v'), a.avg('R1.v'), 1e-11, 'avg(R1.v)', floor=1e-30)
    ba, bb = a.balance(), b.balance()
    for key in ('P_in', 'P_diss', 'P_store_elements'):
        near(bb[key], ba[key], 1e-8, key, floor=0.0)
    assert abs(bb['tellegen']) / max(1e-30, bb['P_in']) < 1e-12, bb
    print('[PASS] cancelling terms: average, balance and Tellegen sum')


def test_losses_beside_a_logic_source():
    """a LogicSource is a source, not a dissipating element: the losses are those of the resistors and the switch, each
    under its own name.  Closed form: 5 V behind 1 ohm on 10 ohm and 10 V over 0.1 + 5 ohm, both for half the period"""
    def run(backend):
        ckt = P.Circuit('LogicSourceLosses')
        ckt.LogicSource('Drv', 'o', '0', 'g', 0.0, 5.0, rout=1.0)
        ckt.R('Ro', 'o', '0', 10.0)
        ckt.V('V1', 'in', '0', 10.0)
        ckt.SW('S1', 'in', 'a', 0.1, float('inf'), 'g')
        ckt.R('Ra', 'a', '0', 5.0)
        return P.Simulator(ckt, 1e-4, {'g': [(0.0, 5e-5)]}, backend=backend).transient(2e-4, nsamp=2)
    want = {'Ro': 0.5 * (5.0 / 11.0) ** 2 * 10.0, 'S1': 0.5 * (10.0 / 5.1) ** 2 * 0.1,
            'Ra': 0.5 * (10.0 / 5.1) ** 2 * 5.0}
    for backend, result in compare_backends(run, 'losses beside a LogicSource').items():
        losses = result.losses()
        assert set(losses) == set(want), (backend, losses)
        for name, value in want.items():
            near(losses[name], value, 1e-9, '%s loss of %s' % (backend, name))
            near(result.power(name), value, 1e-9, '%s power of %s' % (backend, name))
        near(result.balance()['P_diss'], sum(want.values()), 1e-9, backend + ' P_diss')
    print('[PASS] losses beside a LogicSource')


def test_one_sliding_segment():
    """a record that is one sliding segment: a buck whose inductor current stands at its peak-current threshold, so that the
    output capacitor is charged by the constant threshold current I, v = I R + (v0 - I R) e^(-t / RC), and the switch
    conducts the share v / Vin of the time.  Values and times of the extrema, both ends, averages and the Fourier scale
    (the mean magnitude of the output) of the output, of the switch current and of an output that changes its sign"""
    Vin, L, C, R, I, T = 12.0, 22e-6, 100e-6, 4.0, 2.8, 1e-5

    def run(backend):
        c = P.Circuit()
        c.V('Vin', 'in', '0', Vin)
        c.SW('S1', 'in', 'sw', 0.0, float('inf'), 'q')
        c.D('D1', '0', 'sw', 0.0, 0.0, float('inf'))
        c.L('L1', 'sw', 'o', L, i0=I)
        c.C('C1', 'o', '0', C, v0=6.0)
        c.R('R1', 'o', '0', R)
        c.Clock('ck', T, duty=0.5)
        c.Comparator('pk', 'L1.i', I)
        c.Latch('q', 'ck', 'pk', dominant='reset')
        sim = P.Simulator(c, T, {}, backend=backend)
        first = sim.transient(0.1 * T, nsamp=2)
        return sim.transient(0.4 * T, start=first.end_state, nsamp=4)
    for backend, r in compare_backends(run, 'one sliding segment').items():
        assert [e['kind'] for e in r.events] == ['sliding'] and len(r.pieces) == 1, (backend, r.events)
        final, start = I * R, r.x0[list(r.sim.state_names).index('C1.v')]
        nodes, weights = np.polynomial.legendre.leggauss(20)
        t, w = 0.5 * r.span * (nodes + 1.0), 0.5 * weights

        def v(s):
            return final + (start - final) * np.exp(-s / (R * C))
        middle = v(0.5 * r.span)                    # the output v - middle is zero there: two panels for its magnitude
        half = np.concatenate([0.5 * t, 0.5 * (t + r.span)])
        for expr, y in (('v(o)', v), ('S1.i', lambda s: I * v(s) / Vin), ('v(o) - %r' % middle, lambda s: v(s) - middle)):
            at = '%s one sliding segment, %s: ' % (backend, expr)
            peak = r.peak(expr)
            near([peak['min'], peak['max']], [y(0.0), y(r.span)], 1e-12, at + 'extrema')
            assert (peak['t_min'], peak['t_max']) == (r.t0, r.t1), (at, peak)
            near([r.value(expr, 'start'), r.value(expr, 'end')], [y(0.0), y(r.span)], 1e-12, at + 'ends')
            c, info = r.fourier(expr, 3, info=True)
            near(info['scale'], np.tile(0.5 * w, 2) @ np.abs(y(half)), 1e-12, at + 'scale')
            near(c, [w @ (y(t) * np.exp(-2j * np.pi * k * t / r.span)) for k in range(4)], 1e-12, at + 'coefficients')
    print('[PASS] one sliding segment: extrema with their times, ends, Fourier coefficients and scale')


def test_pulse_within_an_ulp():
    """a capacitor charged through r C = 1e-20 s at t = 0.5 ms (one ulp there: 1.1e-19 s) until a comparator opens the switch:
    the current is a pulse of the charge Q at one tick of the clock, its Fourier coefficients Q e^(-j k w t) / T"""
    T, C = 1e-3, 1e-6

    def run(backend):
        c = P.Circuit()
        c.V('V1', 'a', '0', 1.0)
        c.SW('S', 'a', 'b', 1e-14, float('inf'), 'q')
        c.C('C1', 'b', '0', C)
        c.Clock('ck', T, offset=0.5 * T, duty=0.3)
        c.Comparator('pk', 'C1.v', 0.5)
        c.Latch('q', 'ck', 'pk', dominant='reset')
        return P.Simulator(c, T, {}, backend=backend).transient(T, nsamp=4)
    for backend, r in compare_backends(run, 'pulse within an ulp').items():
        assert any(p.ta == p.tb for p in r.pieces), (backend, [(p.ta, p.tb) for p in r.pieces])
        charge = C * r.x1[0]
        near(r.fourier('S.i', 4) * T, charge * np.array([1, -1, 1, -1, 1]), 1e-9, backend + ' coefficients', floor=0.0)
        peak = r.peak('S.i')
        near(peak['max'], 1.0 / 1e-14, 1e-9, backend + ' largest current')
    print('[PASS] pulse shorter than an ulp of the clock: its Fourier coefficients')


def main():
    check('multiplier', multiplier, 10, ['Rload.v', 'Da1.i', 'Vin.i'], ('Da1.v', 'Da1.i'), 'Da1', steps=65)
    check('full-bridge LCC', full_bridge, 8, ['Lr.i', 'Cs.v', 'Vo.i'], ('Q1.v', 'Q1.i'), 'Q1', steps=81)
    check('coupled charge', coupled, 3, ['L1.i', 'Cnl.v', 'D1.i'], ('D1.v', 'D1.i'), 'D1')
    test_cancellation()
    test_losses_beside_a_logic_source()
    test_one_sliding_segment()
    test_pulse_within_an_ulp()
    print('ALL RESULT-QUERY TESTS PASSED.')


if __name__ == '__main__':
    main()
