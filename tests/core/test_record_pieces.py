"""The kinds of a recorded piece against closed forms: one configuration in binary64, one on tables from the exact stamps and a
sliding segment answer the same questions, through the queries of the result and through a pickled and a copied result.

    python -B -m tests.core.test_record_pieces"""
import copy
import math
import pickle
import warnings

import numpy as np

import pwlsim as P
from tests.core import test_constraint_rounding as constraint_rounding
from tests.repro import circuits, mp_reference
from tests.support import frozen
from tests.support.bars import TOOL_RESOLUTION
from tests.support.circuits import lcc_fb

BAR = 1e-10        # of the scale of the output; the sums of 40 Gauss points per panel below are exact to rounding


def ringing(precision):
    """5 V switched to 10 ohm, 1 mH and 1 uF at rest: one piece, v and i of an underdamped oscillation"""
    V, R, L, C, T = 5.0, 10.0, 1e-3, 1e-6, 4e-4
    c = P.Circuit()
    c.V('V1', 'in', '0', V)
    c.SW('S1', 'in', 'a', 0.0, float('inf'), 'g')
    c.R('R1', 'a', 'b', R)
    c.L('L1', 'b', 'o', L)
    c.C('C1', 'o', '0', C)
    a, w = R / (2 * L), math.sqrt(1 / (L * C) - (R / (2 * L)) ** 2)

    def v(t):
        return V * (1 - np.exp(-a * t) * (np.cos(w * t) + a / w * np.sin(w * t)))

    def i(t):
        return V / (w * L) * np.exp(-a * t) * np.sin(w * t)
    result = P.Simulator(c, T, {'g': 1}, precision=precision).transient(T, nsamp=7)
    # the switch conducts throughout: (share of the time, voltage, current) of its on state
    return result, {'v(o)': v, 'S1.i': i, 'v(o) - 3*S1.i - 4.5': lambda t: v(t) - 3 * i(t) - 4.5}, (np.ones_like, np.zeros_like, i)


def held(precision):
    """a buck whose inductor current stands at its peak-current threshold I: the output capacitor charged by I, the switch
    conducting I for the share v / Vin of the time"""
    Vin, L, C, R, I, T = 12.0, 22e-6, 1e-6, 4.0, 2.8, 1e-5
    c = P.Circuit()
    c.V('Vin', 'in', '0', Vin)
    c.SW('S1', 'in', 'sw', 0.0, float('inf'), 'q')
    c.D('D1', '0', 'sw', 0.0, 0.0, float('inf'))
    c.L('L1', 'sw', 'o', L, i0=I)
    c.C('C1', 'o', '0', C, v0=3.0)
    c.R('R1', 'o', '0', R)
    c.Clock('ck', T, duty=0.9)
    c.Comparator('pk', 'L1.i', I)
    c.Latch('q', 'ck', 'pk', dominant='reset')
    sim = P.Simulator(c, T, {}, precision=precision)
    first = sim.transient(0.1 * T, nsamp=2)
    result = sim.transient(0.8 * T, start=first.end_state, nsamp=7)
    v0 = result.x0[list(sim.state_names).index('C1.v')]

    def v(t):
        return I * R + (v0 - I * R) * np.exp(-t / (R * C))
    return (result, {'v(o)': v, 'S1.i': lambda t: I * v(t) / Vin, 'v(o) - 3*S1.i - 4.5': lambda t: v(t) * (1 - 3 * I / Vin) - 4.5},
            (lambda t: v(t) / Vin, np.zeros_like, lambda t: np.full_like(t, I)))


def quadrature(f, stop, panels=60):
    x, w = np.polynomial.legendre.leggauss(40)
    h = stop / panels
    t = (np.arange(panels)[:, None] + 0.5 * (x + 1.0)) * h
    return float(np.sum(f(t.ravel()) * np.tile(0.5 * h * w, panels))) if stop else 0.0


def near(got, want, scale, what):
    error = float(np.max(np.abs(np.asarray(got) - np.asarray(want)))) / scale
    assert error <= BAR, (what, error, got, want)


def check_piece(result, outputs, switch, what):
    piece, = result.pieces
    tau, kw = piece.duration, 2 * math.pi / result.span * np.arange(1, 4)
    share, voltage, current = switch
    dense = np.linspace(0.0, tau, 200001)
    offsets = tau * np.array([0.0, 0.31, 0.77, 1.0])
    states = result.state_at(piece, offsets)
    for name, f in outputs.items():
        at = '%s %s: ' % (what, name)
        scale = float(np.max(np.abs(f(dense))))
        near(result.integral(name), quadrature(f, tau), scale * tau, at + 'integral')
        near(result.values_at(piece, name, offsets), f(offsets), scale, at + 'values')
        near(result.values_at(piece, name, offsets, states), f(offsets), scale, at + 'values of given states')
        near([result.value(name), result.value(name, 'end')], f(np.array([0.0, tau])), scale, at + 'ends')
        t, values = result.wave(name)
        near(values, f(t - result.t0), scale, at + 'wave')
        t, values = result.integral_wave(name)
        near(values, [quadrature(f, x - result.t0) for x in t], scale * tau, at + 'cumulative integral')
        peak = result.peak(name)
        # the largest of 200001 points lies within (w dt)^2 / 8 of the extremum
        for got, want in ((peak['min'], f(dense).min()), (peak['max'], f(dense).max())):
            assert abs(got - want) <= 1e-8 * scale, (at + 'peak', got, want)
        for k, w in enumerate(kw, 1):
            want = complex(quadrature(lambda t: f(t) * np.cos(w * t), tau), -quadrature(lambda t: f(t) * np.sin(w * t), tau))
            near(result.fourier(name, 3)[k] * result.span, want, scale * tau, at + 'coefficient')
    # products are averages of the products of the configurations: the switch carries its current for its share of the time
    size = float(np.max(np.abs(current(dense))))
    near(result.integral_sq('S1.i'), quadrature(lambda t: share(t) * current(t) ** 2, tau), size ** 2 * tau, what + ' square')
    near(result.integral_prod('v(o)', 'S1.i'), quadrature(lambda t: outputs['v(o)'](t) * share(t) * current(t), tau),
         12.0 * size * tau, what + ' product')
    on = result.split('S1')['on']
    for got, f, scale in ((on['t'], share, 1.0), (on['int_i'], lambda t: share(t) * current(t), size),
                          (on['int_i2'], lambda t: share(t) * current(t) ** 2, size ** 2), (on['int_vi'], voltage, 12.0 * size)):
        near(got, quadrature(f, tau), scale * tau, what + ' split')


def test_closed_forms():
    for circuit, precision, kind in ((ringing, 'fast', 'ordinary'), (ringing, 'full', 'stepped'), (held, 'required', 'sliding')):
        result, outputs, switch = circuit(precision)
        assert [p.kind for p in result.pieces] == [kind], result.pieces
        check_piece(result, outputs, switch, kind)
        for how, twin in (('pickled', pickle.loads(pickle.dumps(result))), ('copied', copy.deepcopy(result))):
            assert twin.code_stamp() == result.code_stamp(), (kind, how)
            assert [p.kind for p in twin.pieces] == [kind], (kind, how, twin.pieces)
            check_piece(twin, outputs, switch, '%s %s' % (kind, how))
            assert len(twin.events) == len(result.events), (kind, how)
            assert twin.summary().splitlines()[0] == result.summary().splitlines()[0], (kind, how)
            near(twin.stored_energy(which='start'), result.stored_energy(which='start'), result.stored_energy(), kind)
        print('[PASS] %s piece: integrals, values, extrema, coefficients and shares in closed form and by copies' % kind)


def test_offsets_of_a_piece():
    """an offset reaches from 0 to the piece's own duration, which exceeds the difference of its rounded ends by rounding"""
    for circuit in (ringing, held):
        result, _, _ = circuit('required')
        piece, = result.pieces
        near(result.state_at(piece, piece.duration), piece.zb, np.max(np.abs(piece.zb)), 'end state')
        near(result.state_at(piece, [0.0, piece.duration]), [piece.za, piece.zb], np.max(np.abs(piece.zb)), 'both ends')
        for outside in (-1e-9 * piece.duration, piece.duration * (1 + 1e-9), math.nan):
            try:
                result.state_at(piece, outside)
            except P.InputError as error:
                assert 'tau' in str(error), error
            else:
                raise AssertionError('an offset outside the piece: %r' % outside)
    circuit, gates, T, _ = lcc_fb()
    result = P.Simulator(circuit, T, gates, steps=100, precision='full').transient(3 * T, nsamp=2)
    assert any(p.duration > p.tb - p.ta for p in result.pieces), 'no piece whose duration exceeds the difference of its ends'
    for p in result.pieces:
        near(result.state_at(p, p.duration), p.zb, np.max(np.abs(p.zb)), 'end of piece %d' % p.index)
    print('[PASS] state_at over the whole duration of a piece')


def test_audit_of_a_copy():
    """two diodes in a charge pump behind 1 uohm, whose currents are read on the pair trajectory: the copy of a result judges the
    same readings, those of the precise flow to its pair ends"""
    elements, gates, period = circuits.pump(1e-9)
    result = P.Simulator(mp_reference.to_pwlsim(P, elements), period, gates, precision='required').steady_state()
    assert any(p.kind == 'precise' for p in result.pieces)
    twin = pickle.loads(pickle.dumps(result))
    mine, its = result.audit(), twin.audit()
    assert mine['ok'] and its['ok'] and mine['v_diode'] == its['v_diode'], (mine, its)
    for key, scale in (('worst', 1.0), ('i_negative', result.peak('D1.i')['max']), ('reverse_charge', 1.0)):
        near(its[key], mine[key], scale, 'audit of a copy: %s' % key)
    print('[PASS] audit of a copied result')


def test_products_of_almost_equal_outputs():
    """two capacitor discharges of 1 V whose rates differ by 2^-12: their difference, its square and its products with either
    voltage"""
    gap = 2.0 ** -12
    c = P.Circuit()
    for name, rate in (('a', 1.0), ('b', 1.0 + gap)):
        c.C('C' + name, name, '0', 1.0, v0=1.0)
        c.R('R' + name, name, '0', 1.0 / rate)
    result = P.Simulator(c, 1.0, {}).transient(1.0, nsamp=3)
    traces = {'v(a)': lambda t: np.exp(-t), 'v(b)': lambda t: np.exp(-(1 + gap) * t),
              'v(a) - v(b)': lambda t: -np.exp(-t) * np.expm1(-gap * t)}
    for x, f in traces.items():
        for y, g in traces.items():
            want = quadrature(lambda t: f(t) * g(t), 1.0)
            got = result.integral_prod(x, y)
            assert abs(got / want - 1.0) <= 1e-10, (x, y, got, want)
        assert abs(result.integral_sq(x) / quadrature(lambda t: f(t) ** 2, 1.0) - 1.0) <= 1e-10, x
    print('[PASS] products of almost equal outputs and of their difference')


def test_sampled_peak_of_a_cancelling_output():
    """two equal capacitors joined by 1 nohm: the current falls from 0.1 V / r to its share of the load; read from rounded node
    voltages of 5 V its smallest sample is off by 5 eps / r = 1e-6 A.  The sampled peak reads the samples as wave() does"""
    r, C = 1e-9, 1e-6
    c = P.Circuit()
    c.C('Ca', 'a', '0', C, v0=5.1)
    c.R('R', 'a', 'b', r)
    c.C('Cb', 'b', '0', C, v0=5.0)
    c.R('Rl', 'b', '0', 1e6)
    result = P.Simulator(c, 1e-6, {}, precision='required').transient(1e-6, nsamp=5)
    peak = result.peak('R.i', exact=False)
    assert abs(peak['max'] - 0.1 / r) <= 1e-6 * 0.1 / r, peak
    # afterwards half the current of the load comes from Ca
    assert abs(peak['min'] - 0.5 * 5.05e-6) <= 1e-9, peak
    assert abs(peak['min'] - min(result.wave('R.i')[1])) <= 1e-12, peak
    print('[PASS] sampled peak of a current through 1 nohm')


def test_coefficients_of_a_stiff_tank():
    """an undamped tank at the third harmonic whose capacitor is two halves joined by r: a mode at 1 / (r C / 2) up to 1e18 / s
    beside one on the axis, and a current through r that is 1e-12 of the terms v / r it is the difference of.  The
    coefficients against (M - j w)^-1 (e^{(M - j w) T} - 1) z0 in 60 digits: within the bounds the query reports and one
    rounding of the largest; the resolvent alone meets the mode on the axis"""
    import mpmath as mp
    T, C, V = 1e-5, 1e-6, 7.0
    L = 1 / ((6 * math.pi / T) ** 2 * 2 * C)
    for r in (1e-12, 1e-9, 1e-6):
        c = P.Circuit()
        c.C('Ca', 'a', '0', C, v0=V)
        c.R('R', 'a', 'b', r)
        c.C('Cb', 'b', '0', C, v0=V)
        c.L('L', 'a', '0', L)
        with mp.workdps(60):
            g, inv = 1 / mp.mpf(r), 1 / mp.mpf(C)
            M, z0 = mp.matrix([[-g * inv, g * inv, -inv], [g * inv, -g * inv, 0], [1 / mp.mpf(L), 0, 0]]), mp.matrix([V, V, 0])
            rows = {'Ca.v': mp.matrix([[1, 0, 0]]), 'R.i': mp.matrix([[g, -g, 0]]), 'L.i': mp.matrix([[0, 0, 1]])}
            wants = {name: [] for name in rows}
            for k in range(1, 7):
                S = M - 1j * mp.mpf(k * (2 * math.pi / T)) * mp.eye(3)
                integral = mp.lu_solve(S, (mp.expm(S * mp.mpf(T)) - mp.eye(3)) * z0) / mp.mpf(T)
                for name, row in rows.items():
                    wants[name].append(complex((row * integral)[0]))
        result = P.Simulator(c, T, {}, precision='full').transient(T, nsamp=5)
        assert all(p.kind in ('stepped', 'precise') for p in result.pieces)
        for name, want in wants.items():
            for method in ('auto', 'eform'):
                got, info = result.fourier(name, 6, method=method, info=True)
                error, largest = np.abs(got[1:] - want), np.abs(want).max()
                assert info['error_bound'] * info['scale'] <= 1e-5 * largest, (r, name, method, info)
                assert error.max() <= info['error_bound'] * info['scale'] + 4 * np.finfo(float).eps * largest, (
                    r, name, method, error / largest, info)
    print('[PASS] coefficients of an undamped tank with a mode of 1e18 / s')


def slow_maximum(L, shunt, load):
    """a capacitor of 2 V that charges a second one over 10 ohm: a maximum after 0.19 us, read behind an inductance L in series
    with a shunt and a large load, whose current settles within L / load.  (circuit, v(x) at a time, time of its maximum), the
    last two of the state equations in 60 digits"""
    import mpmath as mp
    C1, C2, R1, R2, V = 10e-9, 10e-9, 10.0, 100.0, 2.0
    c = P.Circuit()
    c.C('C1', 's', '0', C1, v0=V)
    c.R('R1', 's', 'a', R1)
    c.C('C2', 'a', '0', C2)
    c.R('R2', 'a', '0', R2)
    c.L('L', 'a', 'x', L)
    c.R('Rs', 'x', 'n', shunt)
    c.R('Rl', 'n', '0', load)
    with mp.workdps(60):
        c1, c2, g1, g2, l, r = (mp.mpf(C1), mp.mpf(C2), 1 / mp.mpf(R1), 1 / mp.mpf(R2), mp.mpf(L), mp.mpf(shunt) + mp.mpf(load))
        rates, modes = mp.eig(mp.matrix([[-g1 / c1, g1 / c1, 0], [g1 / c2, -(g1 + g2) / c2, -1 / c2], [0, 1 / l, -r / l]]))
        shares = mp.lu_solve(modes, mp.matrix([V, 0, 0]))
        terms = [(r * modes[2, k] * shares[k], rates[k]) for k in range(3)]

        def output(t, order=0):
            with mp.workdps(60):
                return mp.re(mp.fsum(a * rate ** order * mp.exp(rate * t) for a, rate in terms))
        turn = mp.findroot(lambda t: output(t, 1), (mp.mpf(1e-9), mp.mpf(1e-6)), solver='anderson', tol=1e-40)
    return c, output, turn


# inductance, shunt and load, and the kind of the piece with precision='full'
FAST_BRANCHES = (2.5e-6, 0.05, 1.6e8, 'precise'), (2.5e-6, 0.43, 1e9, 'precise'), (2.5e-6, 1e-6, 2.5e5, 'stepped'), \
                (2.5e-5, 1e-7, 2.5e5, 'stepped')


def test_slow_maximum_behind_a_fast_branch():
    """the slope of the voltage at a branch of 1e10 .. 1e15 / s is a difference of terms 1e5 .. 1e9 times itself: the states between
    the ends of the piece have to follow the generator that its rows belong to.  Values, maximum and minimum, by the exact and
    by the sampled method, against the state equations in 60 digits"""
    T = 1e-5
    for L, shunt, load, kind in FAST_BRANCHES:
        c, output, turn = slow_maximum(L, shunt, load)
        want = float(output(turn))
        for precision, bar in (('full', 1e-13), ('required', TOOL_RESOLUTION)):
            result = P.Simulator(c, T, precision=precision).transient(T, nsamp=2000)
            piece, = result.pieces
            assert precision == 'required' or piece.kind == kind, (L, load, piece.kind)
            offsets = np.geomspace(1e-20, T, 60)
            error = np.abs(result.values_at(piece, 'v(x)', offsets) - [float(output(t)) for t in offsets]).max()
            assert error <= bar * want, (L, shunt, load, precision, error)
            for exact in (True, False):
                up, down = result.peak('v(x)', exact=exact), result.peak({'v(x)': -1.0}, exact=exact)
                assert abs(up['max'] - want) <= bar * want and abs(down['min'] + want) <= bar * want, (
                    L, shunt, load, precision, exact, up, down, want)
                assert abs(up['t_max'] - turn) <= 1e-2 * turn, (L, shunt, load, precision, exact, up, turn)
    print('[PASS] slow maximum behind a fast branch')


def test_extrema_behind_a_fast_transient():
    """outputs that turn a few fs after an edge and then drift slowly: the slope of the drift is 1e-12 of the terms it is the
    difference of, below the error of the binary64 generator.  The extrema against the outputs at 400 geometrically spaced
    offsets of every piece, read on its trajectory"""
    T = 2e-5
    c = P.Circuit()
    c.V('Vg', 'p', '0', 100.0)
    for name, a, b, gate in (('Q1', 'p', 'a', 'g1'), ('Q2', 'a', '0', 'g2')):
        c.SW(name, a, b, ron=1e-3, roff=1e9, gate=gate)
    c.C('Cq', 'a', '0', 1e-12)
    c.L('L', 'a', 'x', 1e-4)
    c.C('C', 'x', 'm', 1e-6)
    c.D('D1', 'm', 'o', 1e-3, 1e-4, 1e9)
    c.D('D2', '0', 'm', 1e-3, 1e-4, 1e9)
    c.C('Cj', 'm', 'o', 1e-12)
    c.V('Vo', 'o', '0', 40.0)
    half_bridge = lambda: P.Simulator(c, T, P.halfbridge(T, dead=1e-7), steps=40, precision='full').steady_state(nsamp=8)
    rectifier = lambda: constraint_rounding.simulator(1e10).transient(constraint_rounding.T, nsamp=4)
    for run, names in ((rectifier, ('Ls2.v', 'Ls1.v', 'Lo.v')), (half_bridge, ('D1.v', 'D2.v', 'v(a)'))):
        result = run()
        for name in names:
            low, high = math.inf, -math.inf
            for p in result.pieces:
                offsets = np.append(0.0, np.geomspace(1e-9 * min(1e-9, p.duration), p.duration, 400)) if p.duration else np.zeros(1)
                values = result.values_at(p, name, offsets)
                low, high = min(low, values.min()), max(high, values.max())
            peak = result.peak(name)
            error = max(abs(peak['min'] - low), abs(peak['max'] - high)) / max(high, -low)
            assert error <= 1e-6, (name, peak, low, high)
    print('[PASS] extrema behind a transient of a few fs')


def test_extrema_of_a_small_part_of_a_large_output():
    """two capacitors joined by a few 10 uohm and charged from 25 V through 2 ohm beside an inductive load: the current of
    the first starts at 12.5 A and ends in a shallow minimum of -5 mA, where its slope is a difference of terms 1 / (r Ca) of
    the voltages and stands below their rounding.  The minimum against the root of the slope of the same circuit in 60
    digits, and against its own waveform"""
    import mpmath as mp
    V, Rs, Ca, Cb, L, Rl, T = 25.0, 2.0, 6e-8, 2e-7, 3e-4, 50.0, 1e-5
    largest = V / Rs
    for r in (4e-5, 2e-5):
        c = P.Circuit()
        c.V('V', 's', '0', V)
        c.R('Rs', 's', 'a', Rs)
        c.C('Ca', 'a', '0', Ca)
        c.R('R', 'a', 'b', r)
        c.C('Cb', 'b', '0', Cb)
        c.L('L', 'b', 'm', L)
        c.R('Rl', 'm', '0', Rl)
        with mp.workdps(60):
            v, rs, ca, cb, l, rl, g = (mp.mpf(x) for x in (V, Rs, Ca, Cb, L, Rl, 1))
            g /= mp.mpf(r)
            M = mp.matrix([[-(g + 1 / rs) / ca, g / ca, 0, v / rs / ca], [g / cb, -g / cb, -1 / cb, 0], [0, 1 / l, -rl / l, 0],
                           [0, 0, 0, 0]])
            z0, row = mp.matrix([0, 0, 0, 1]), ca * M[0, :]
            t = mp.findroot(lambda t: (row * M * mp.expm(M * t) * z0)[0], (mp.mpf(2e-6), mp.mpf(9e-6)), solver='anderson',
                            tol=1e-40)
            want = float((row * mp.expm(M * t) * z0)[0])
        result = P.Simulator(c, T, {}, precision='required', steps=200).transient(T, nsamp=3000)
        assert all(p.kind == 'ordinary' for p in result.pieces), r
        peak = result.peak('Ca.i')
        assert abs(peak['max'] - largest) <= 1e-12 * largest, (r, peak)
        assert abs(peak['min'] - want) <= 1e-12 * largest, (r, peak, want)
        assert peak['min'] <= min(result.wave('Ca.i')[1]) + 1e-12 * largest, (r, peak)
    print('[PASS] extrema of a small part of a large output')


def test_peak_of_an_output_that_is_zero():
    """the output of a converter whose secondary reaches ground through one 100 Mohm resistor alone: no current returns
    through it and its node stands at 0 V, while the diodes of 10 uohm beside it carry the load"""
    data = frozen.load('src_xf_vf1e-04')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = frozen.load_sim(data, P).steady_state(nsamp=64)
    assert any(p.kind in ('stepped', 'precise') for p in result.pieces)
    for exact in (True, False):
        peak = result.peak('v(on)', exact=exact)
        assert max(abs(peak['min']), abs(peak['max'])) <= 1e-12 * result.value('Vo.v'), (exact, peak)
    print('[PASS] peak of a node without current to ground')


if __name__ == '__main__':
    test_closed_forms()
    test_offsets_of_a_piece()
    test_audit_of_a_copy()
    test_products_of_almost_equal_outputs()
    test_sampled_peak_of_a_cancelling_output()
    test_coefficients_of_a_stiff_tank()
    test_slow_maximum_behind_a_fast_branch()
    test_extrema_behind_a_fast_transient()
    test_extrema_of_a_small_part_of_a_large_output()
    test_peak_of_an_output_that_is_zero()
