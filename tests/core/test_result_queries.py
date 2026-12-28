"""Queries of a recorded result against its trajectory: states at 40 Gauss points per panel of every piece (Result.state_at, the
propagation alone), the output rows and generators of the configurations, and sums over them give the averages, rms values,
products, Fourier coefficients (both methods), cumulative integrals, energies, losses, balance and split; extrema, waveforms, end
values and the data of the events are held against the same trajectory.  Records whose answers have a closed form are checked
against it: one sliding segment, a pulse shorter than an ulp of the clock.

    python -B -m tests.core.test_result_queries"""
import numpy as np
from scipy.optimize import brentq

import pwlsim as P
from tests.support.circuits import coupled_charge, greinacher, lcc_fb

NODES, WEIGHTS = np.polynomial.legendre.leggauss(40)


def near(got, want, bar, what, floor=1.0):
    error = np.linalg.norm(np.asarray(got) - np.asarray(want))
    assert error <= bar * max(floor, np.linalg.norm(np.asarray(want))), (what, error, got, want)


def panel_ends(rates, stop):
    """0, the fastest time constant of the eigenvalues `rates`, twice that, ... up to stop; no panel longer than five periods of
    an oscillation that is still there"""
    ends = [0.0, min(1.0 / np.max(np.abs(rates), initial=1.0 / stop), stop)]
    while ends[-1] < stop:
        left = np.abs(rates.imag)[-rates.real * ends[-1] < 40.0]
        ends.append(min(ends[-1] + min(ends[-1], 10 * np.pi / np.max(left, initial=1.0 / stop)), stop))
    return np.array(ends)


class Trajectory:
    """the states of a result at the Gauss points of panels that start at the fastest time constant of each piece and double"""
    def __init__(self, result):
        self.result, self.pieces = result, []
        for p in result.pieces:
            view = result.piece_configuration(p)
            ends = panel_ends(np.linalg.eigvals(view.A), p.duration)
            half = 0.5 * np.diff(ends)
            tau = (ends[:-1, None] + half[:, None] * (1.0 + NODES)).ravel()
            self.pieces.append((p, view, tau, (half[:, None] * WEIGHTS).ravel(), result.state_at(p, tau)))

    def output(self, expr):
        """[(times, weights, values)] per piece"""
        c, c0 = self.result.output_coefficients(expr)
        return [(p.ta + tau, w, states @ (c @ view.Y) + c0) for p, view, tau, w, states in self.pieces]

    def integral(self, function, *expressions):
        """integral of function(times, *values)"""
        return sum(w @ function(t, *(v[k][2] for v in map(list, outputs)))
                   for outputs in [[self.output(e) for e in expressions]]
                   for k, (t, w, _) in enumerate(outputs[0]))


def check_expression(r, trajectory, name, expr):
    """one output of a result"""
    def at(what):
        return '%s %s(%s)' % (name, what, expr)
    integral = lambda f: trajectory.integral(f, expr)
    near(r.avg(expr), integral(lambda t, y: y) / r.span, 1e-9, at('avg'))
    near(r.rms(expr), np.sqrt(integral(lambda t, y: y * y) / r.span), 1e-9, at('rms'))
    parts = trajectory.output(expr)
    values = np.concatenate([y for _, _, y in parts])
    low, high = r.extrema(expr)
    size = max(1.0, np.max(np.abs(values)))
    assert low <= values.min() + 1e-9 * size and high >= values.max() - 1e-9 * size, (at('extrema'), low, high)
    peak = r.peak(expr)
    near([peak['min'], peak['max']], [low, high], 1e-7, at('peak'))
    # an extremum is a value of the trajectory: that at the time the query names, on one side of an instant there
    for key in ('min', 'max'):
        t = peak['t_' + key]
        sides = [float(r.values_at(p, expr, min(max(t - p.ta, 0.0), p.duration))) for p in r.pieces
                 if p.ta - 1e-9 * r.span <= t <= p.tb + 1e-9 * r.span]
        assert min(abs(v - peak[key]) for v in sides) <= 1e-6 * size, (at('time of the ' + key), peak, sides)
    times, y = r.wave(expr)
    ends = np.array([p.tb for p in r.pieces])
    inside = [k for k, t in enumerate(times) if np.min(np.abs(np.r_[r.t0, ends] - t)) > 1e-9 * r.span]
    owner = [int(np.searchsorted(ends, times[k])) for k in inside]
    near(y[inside], [float(r.values_at(r.pieces[j], expr, times[k] - r.pieces[j].ta)) for k, j in zip(inside, owner)], 1e-7,
         at('wave'))
    times, total = r.integral_wave(expr)
    whole = np.concatenate([[0.0], np.cumsum([w @ v for _, w, v in parts])])
    want, picked = [], [k for k in range(0, len(times), 25) if np.min(np.abs(np.r_[r.t0, ends] - times[k])) > 1e-9 * r.span]
    for k in picked:
        j = int(np.searchsorted(ends, times[k]))
        p, tau = r.pieces[j], times[k] - r.pieces[j].ta
        view, c = r.piece_configuration(p), r.output_coefficients(expr)
        panels = panel_ends(np.linalg.eigvals(view.A), tau)
        half = 0.5 * np.diff(panels)
        points = (panels[:-1, None] + half[:, None] * (1.0 + NODES)).ravel()
        want.append(whole[j] + (half[:, None] * WEIGHTS).ravel() @ (r.state_at(p, points) @ (c[0] @ view.Y) + c[1]))
    near(total[picked], want, 1e-8, at('integral_wave'))
    first, last = r.pieces[0], r.pieces[-1]
    near([r.value(expr, 'start'), r.value(expr, 'end')],
         [float(r.values_at(first, expr, 0.0)), float(r.values_at(last, expr, last.duration))], 1e-8, at('end values'))
    want = [integral(lambda t, y: y * np.exp(-2j * np.pi * k * (t - r.t0) / r.span)) / r.span for k in range(9)]
    for method in ('auto', 'eform'):
        near(r.fourier(expr, 8, method=method), want, 1e-8, at('fourier ' + method))


def check_events(r, name):
    """data of the events: voltages and currents of the switches and diodes on both sides and di/dt before, from the configurations at the instant"""
    seen, recovered = 0, []
    for e in r.events:
        k = e['piece']
        if not k or 'v_before' not in e:
            continue
        before, after = r.pieces[k - 1], r.pieces[k]
        for side, p, z in (('before', before, before.zb), ('after', after, after.za)):
            view = r.piece_configuration(p)
            rows = {q: np.array([view.Y[r.net.out_index['%s.%s' % (el.name, q)]] for el in (*r.net.sw_el, *r.net.d_el)]) for q in 'vi'}
            for q in 'vi':
                scale = np.max(np.abs(rows[q]) @ np.abs(z))
                near(e['%s_%s' % (q, side)], rows[q] @ z, 1e-9, '%s event %d %s_%s' % (name, k, q, side), floor=scale)
            if side == 'before':
                rate = rows['i'] @ (view.M @ z)
                scale = np.max(np.abs(rows['i']) @ (np.abs(view.M) @ np.abs(z)))
                near(e['didt_before'], rate, 1e-9, '%s event %d di/dt' % (name, k), floor=scale)
        seen += 1
        for diode, recovery in e.get('qrr', {}).items():
            # the charge that flows backwards from the last zero of the current to the turn-off
            charge = time = 0.0
            for p in reversed(r.pieces[:k]):
                current = lambda t: r.values_at(p, diode + '.i', t)
                grid = np.linspace(0.0, p.duration, 2001)
                forward = np.flatnonzero(current(grid) > 0.0)
                zero = 0.0
                if len(forward):
                    zero = brentq(lambda t: float(current(t)), grid[forward[-1]], grid[min(forward[-1] + 1, 2000)],
                                  xtol=1e-9 * p.duration, rtol=1e-14) if forward[-1] < 2000 else p.duration
                half = 0.5 * (p.duration - zero)
                charge -= half * WEIGHTS @ current(zero + half * (1.0 + NODES))
                time += 2 * half
                if len(forward):
                    break
            near(recovery['Qrr'], charge, 1e-7, '%s event %d recovery charge' % (name, k), floor=0.0)
            near(recovery['t_rr'], time, 1e-7, '%s event %d recovery time' % (name, k), floor=0.0)
            recovered.append(recovery['Qrr'])
    assert seen or not r.events, name
    return recovered


def check(name, build, periods, expressions, pair, switch):
    sim = build('cpp')
    r = sim.transient(periods * sim.T, nsamp=150)
    trajectory = Trajectory(r)
    for expr in expressions:             # single outputs first, before anything asks for all of them
        check_expression(r, trajectory, name, expr)
    near(r.integral_prod(*pair), trajectory.integral(lambda t, a, b: a * b, *pair), 1e-9, name + ' integral_prod')
    power = {e.name: trajectory.integral(lambda t, v, i: v * i, e.name + '.v', e.name + '.i') / r.span
             for e in sim.ckt.elements if e.kind in ('V', 'I', 'R', 'SW', 'D')}
    delivered = -sum(power[e.name] for e in sim.ckt.elements if e.kind in ('V', 'I'))
    losses, balance = r.losses(), r.balance()
    for element in (e.name for e in sim.ckt.elements if e.kind in ('R', 'SW', 'D')):
        near(losses[element], power[element], 1e-8, '%s loss of %s' % (name, element))
    near(balance['P_in'] - balance['P_sink'], delivered, 1e-8, name + ' P_in')
    near(balance['P_diss'], sum(losses.values()), 1e-8, name + ' P_diss')
    assert balance['rel'] < 1e-10, (name, balance['rel'])
    j = [e.name for e in (*r.net.sw_el, *r.net.d_el)].index(switch)
    v, i = trajectory.output(switch + '.v'), trajectory.output(switch + '.i')
    on = [k for k, (p, *_) in enumerate(trajectory.pieces) if p.key[j]]
    split = r.split(switch)['on']
    near(split['t'], sum(r.pieces[k].duration for k in on), 1e-9, name + ' split time', floor=1e-12)
    near(split['int_vi'], sum(v[k][1] @ (v[k][2] * i[k][2]) for k in on), 1e-8, name + ' split energy')
    assert r.audit(1e-6)['ok'], name
    recovered = check_events(r, name)
    print('[PASS] %s: result queries and event data, %d recovery charges' % (name, len(recovered)))


def multiplier(be, steps=64):
    ckt, gates, T, _ = greinacher(stages=2)
    return P.Simulator(ckt, T, gates, steps=steps)


def full_bridge(be, steps=80):
    ckt, gates, T, _ = lcc_fb()
    return P.Simulator(ckt, T, gates, steps=steps)


def coupled(be, steps=50):
    return P.Simulator(coupled_charge(), 1e-5, {}, steps=steps)


def test_cancellation():
    """an RC charge a factor 1e-8 from its end value under a 100 V source: the small resistor voltage and the balance"""
    ckt = P.Circuit('StiffCancel')
    ckt.V('Vin', 'in', '0', 100.0)
    ckt.R('R1', 'in', 'n1', 1000.0)
    ckt.C('C1', 'n1', '0', 100e-6, v0=99.999999)
    r = P.Simulator(ckt, 1e-8, {}, steps=10).transient(1e-8, nsamp=20)
    drop, x = 100.0 - 99.999999, 1e-8 / 0.1              # v(R1) = drop e^(-t / 0.1 s)
    mean, square = -np.expm1(-x) / x, -np.expm1(-2 * x) / (2 * x)
    near(r.avg('R1.v'), drop * mean, 1e-11, 'avg(R1.v)', floor=1e-30)
    b = r.balance()
    want = {'P_in': 100.0 * drop * mean / 1e3, 'P_diss': drop ** 2 * square / 1e3}
    want['P_store_elements'] = want['P_in'] - want['P_diss']
    for key, value in want.items():
        near(b[key], value, 1e-8, key, floor=0.0)
    assert abs(b['tellegen']) / max(1e-30, b['P_in']) < 1e-12, b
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
        return P.Simulator(ckt, 1e-4, {'g': [(0.0, 5e-5)]}).transient(2e-4, nsamp=2)
    want = {'Ro': 0.5 * (5.0 / 11.0) ** 2 * 10.0, 'S1': 0.5 * (10.0 / 5.1) ** 2 * 0.1,
            'Ra': 0.5 * (10.0 / 5.1) ** 2 * 5.0}
    for backend, result in {'cpp': run('cpp')}.items():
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
        sim = P.Simulator(c, T, {})
        first = sim.transient(0.1 * T, nsamp=2)
        return sim.transient(0.4 * T, start=first.end_state, nsamp=4)
    for backend, r in {'cpp': run('cpp')}.items():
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
        return P.Simulator(c, T, {}).transient(T, nsamp=4)
    for backend, r in {'cpp': run('cpp')}.items():
        assert any(p.ta == p.tb for p in r.pieces), (backend, [(p.ta, p.tb) for p in r.pieces])
        charge = C * r.x1[0]
        near(r.fourier('S.i', 4) * T, charge * np.array([1, -1, 1, -1, 1]), 1e-9, backend + ' coefficients', floor=0.0)
        peak = r.peak('S.i')
        near(peak['max'], 1.0 / 1e-14, 1e-9, backend + ' largest current')
    print('[PASS] pulse shorter than an ulp of the clock: its Fourier coefficients')


def main():
    check('multiplier', multiplier, 10, ['Rload.v', 'Da1.i', 'Vin.i'], ('Da1.v', 'Da1.i'), 'Da1')
    check('full-bridge LCC', full_bridge, 8, ['Lr.i', 'Cs.v', 'Vo.i'], ('Q1.v', 'Q1.i'), 'Q1')
    check('coupled charge', coupled, 3, ['L1.i', 'Cnl.v', 'D1.i'], ('D1.v', 'D1.i'), 'D1')
    test_cancellation()
    test_losses_beside_a_logic_source()
    test_one_sliding_segment()
    test_pulse_within_an_ulp()
    print('ALL RESULT-QUERY TESTS PASSED.')


if __name__ == '__main__':
    main()
