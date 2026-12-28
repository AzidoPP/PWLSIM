"""The three kinds of a recorded piece (record.RecordedPiece) against closed forms: one configuration in binary64, one on
tables from the exact stamps and a sliding segment answer the same questions, on the pieces of the records of both backends,
through the queries of their results and through a pickled and a copied result.

    python -B -m tests.core.test_record_pieces"""
import copy
import math
import pickle
import warnings

import numpy as np

import pwlsim as P
from pwlsim.record import OrdinaryPiece, PrecisePiece, SlidingPiece
from tests.core import test_constraint_rounding as constraint_rounding
from tests.repro import circuits, mp_reference
from tests.support import frozen

BAR = 1e-10        # of the scale of the output; the sums of 40 Gauss points per panel below are exact to rounding


def ringing(backend, precision):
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
    result = P.Simulator(c, T, {'g': 1}, backend=backend, precision=precision).transient(T, nsamp=7)
    # the switch conducts throughout: (share of the time, voltage, current) of its on state
    return result, {'v(o)': v, 'S1.i': i, 'v(o) - 3*S1.i - 4.5': lambda t: v(t) - 3 * i(t) - 4.5}, (np.ones_like, np.zeros_like, i)


def held(backend, precision):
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
    sim = P.Simulator(c, T, {}, backend=backend, precision=precision)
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
    states = np.array([result.state_at(piece, t) for t in np.minimum(offsets, piece.tb - piece.ta)])
    for name, f in outputs.items():
        y, at = result.expression(name), '%s %s: ' % (what, name)
        scale = float(np.max(np.abs(f(dense))))
        near(piece.linear(y), quadrature(f, tau), scale * tau, at + 'linear')
        near(result.integral(name), quadrature(f, tau), scale * tau, at + 'integral')
        near(piece.partial(y, offsets), [quadrature(f, t) for t in offsets], scale * tau, at + 'partial')
        near(piece.values(y, offsets, states), f(offsets), scale, at + 'values')
        near([piece.value(y, False), piece.value(y, True)], f(np.array([0.0, tau])), scale, at + 'ends')
        t, values = result.wave(name)
        near(values, f(t - result.t0), scale, at + 'wave')
        peak = result.peak(name)
        # the largest of 200001 points lies within (w dt)^2 / 8 of the extremum
        for got, want in ((peak['min'], f(dense).min()), (peak['max'], f(dense).max())):
            assert abs(got - want) <= 1e-8 * scale, (at + 'peak', got, want)
        for k, w in enumerate(kw, 1):
            want = complex(quadrature(lambda t: f(t) * np.cos(w * t), tau), -quadrature(lambda t: f(t) * np.sin(w * t), tau))
            near(result.fourier(name, 3)[k] * result.span, want, scale * tau, at + 'coefficient')
    # products are averages of the products of the configurations: the switch carries its current for its share of the time
    v, i = result.expression('v(o)'), result.expression('S1.i')
    size = float(np.max(np.abs(current(dense))))
    near(piece.product(i), quadrature(lambda t: share(t) * current(t) ** 2, tau), size ** 2 * tau, what + ' square')
    near(piece.product(v, i), quadrature(lambda t: outputs['v(o)'](t) * share(t) * current(t), tau), 12.0 * size * tau, what + ' product')
    near(result.integral_prod('v(o)', 'S1.i'), piece.product(v, i), 12.0 * size * tau, what + ' product of the result')
    on = result.split('S1')['on']
    for got, f, scale in ((on['t'], share, 1.0), (on['int_i'], lambda t: share(t) * current(t), size),
                          (on['int_i2'], lambda t: share(t) * current(t) ** 2, size ** 2), (on['int_vi'], voltage, 12.0 * size)):
        near(got, quadrature(f, tau), scale * tau, what + ' split')


def test_closed_forms():
    for circuit, precision, kind in ((ringing, 'fast', OrdinaryPiece), (ringing, 'full', PrecisePiece), (held, 'required', SlidingPiece)):
        for backend in ('python', 'cpp'):
            result, outputs, switch = circuit(backend, precision)
            what = '%s %s' % (backend, kind.__name__)
            assert [type(p) for p in result.pieces] == [kind], (what, result.pieces)
            check_piece(result, outputs, switch, what)
            for how, twin in (('pickled', pickle.loads(pickle.dumps(result))), ('copied', copy.deepcopy(result))):
                assert twin.backend == backend and twin.code_stamp() == result.code_stamp(), (what, how)
                assert [type(p) for p in twin.pieces] == [kind], (what, how, twin.pieces)
                check_piece(twin, outputs, switch, '%s %s' % (what, how))
                assert len(twin.events) == len(result.events), (what, how)
                assert twin.summary().splitlines()[0] == result.summary().splitlines()[0], (what, how)
                near(twin.stored_energy(which='start'), result.stored_energy(which='start'), result.stored_energy(), what)
        print('[PASS] %s: integrals, values, extrema, coefficients and shares in closed form, both backends and copies' % kind.__name__)


def test_audit_of_a_copy():
    """two diodes in a charge pump behind 1 uohm, whose currents are read on the pair trajectory: the copy of a result judges the
    same readings, those of the precise flow to its pair ends"""
    elements, gates, period = circuits.pump(1e-9)
    for backend in ('python', 'cpp'):
        result = P.Simulator(mp_reference.to_pwlsim(P, elements), period, gates, backend=backend, precision='required').steady_state()
        assert any(isinstance(p, PrecisePiece) and p.extended and p.end is not None for p in result.pieces), backend
        twin = pickle.loads(pickle.dumps(result))
        mine, its = result.audit(), twin.audit()
        assert mine['ok'] and its['ok'] and mine['v_diode'] == its['v_diode'], (backend, mine, its)
        for key, scale in (('worst', 1.0), ('i_negative', result.peak('D1.i')['max']), ('reverse_charge', 1.0)):
            near(its[key], mine[key], scale, '%s audit of a copy: %s' % (backend, key))
    print('[PASS] audit of a copied result, both backends')


def test_sampled_peak_of_a_cancelling_output():
    """two equal capacitors joined by 1 nohm: the current falls from 0.1 V / r to its share of the load; read from rounded node
    voltages of 5 V its smallest sample is off by 5 eps / r = 1e-6 A.  The sampled peak reads the samples as wave() does"""
    r, C = 1e-9, 1e-6
    for backend in ('python', 'cpp'):
        c = P.Circuit()
        c.C('Ca', 'a', '0', C, v0=5.1)
        c.R('R', 'a', 'b', r)
        c.C('Cb', 'b', '0', C, v0=5.0)
        c.R('Rl', 'b', '0', 1e6)
        result = P.Simulator(c, 1e-6, {}, backend=backend, precision='required').transient(1e-6, nsamp=5)
        peak = result.peak('R.i', exact=False)
        assert abs(peak['max'] - 0.1 / r) <= 1e-6 * 0.1 / r, (backend, peak)
        # afterwards half the current of the load comes from Ca
        assert abs(peak['min'] - 0.5 * 5.05e-6) <= 1e-9, (backend, peak)
        assert abs(peak['min'] - min(result.wave('R.i')[1])) <= 1e-12, (backend, peak)
    print('[PASS] sampled peak of a current through 1 nohm, both backends')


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
        for backend in ('python', 'cpp'):
            result = P.Simulator(c, T, {}, backend=backend, precision='full').transient(T, nsamp=5)
            assert all(isinstance(p, PrecisePiece) for p in result.pieces), backend
            for name, want in wants.items():
                for method in ('auto', 'eform'):
                    got, info = result.fourier(name, 6, method=method, info=True)
                    error, largest = np.abs(got[1:] - want), np.abs(want).max()
                    assert info['error_bound'] * info['scale'] <= 1e-5 * largest, (backend, r, name, method, info)
                    assert error.max() <= info['error_bound'] * info['scale'] + 4 * np.finfo(float).eps * largest, (
                        backend, r, name, method, error / largest, info)
    print('[PASS] coefficients of an undamped tank with a mode of 1e18 / s, both backends')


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
    half_bridge = lambda backend: P.Simulator(c, T, P.halfbridge(T, dead=1e-7), steps=40, precision='full',
                                              backend=backend).steady_state(nsamp=8)
    rectifier = lambda backend: constraint_rounding.simulator(1e10, backend).transient(constraint_rounding.T, nsamp=4)
    for run, names in ((rectifier, ('Ls2.v', 'Ls1.v', 'Lo.v')), (half_bridge, ('D1.v', 'D2.v', 'v(a)'))):
        for backend in ('python', 'cpp'):
            result = run(backend)
            for name in names:
                y, low, high = result.expression(name), math.inf, -math.inf
                for p in result.pieces:
                    offsets = np.append(0.0, np.geomspace(1e-9 * min(1e-9, p.duration), p.tb - p.ta, 400)) if p.tb > p.ta else np.zeros(1)
                    values = p.values(y, offsets, np.array([result.state_at(p, t) for t in offsets]))
                    low, high = min(low, values.min()), max(high, values.max())
                peak = result.peak(name)
                error = max(abs(peak['min'] - low), abs(peak['max'] - high)) / max(high, -low)
                assert error <= 1e-6, (backend, name, peak, low, high)
    print('[PASS] extrema behind a transient of a few fs, both backends')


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
        for backend in ('python', 'cpp'):
            result = P.Simulator(c, T, {}, backend=backend, precision='required', steps=200).transient(T, nsamp=3000)
            assert all(type(p) is OrdinaryPiece for p in result.pieces), (backend, r)
            peak = result.peak('Ca.i')
            assert abs(peak['max'] - largest) <= 1e-12 * largest, (backend, r, peak)
            assert abs(peak['min'] - want) <= 1e-12 * largest, (backend, r, peak, want)
            assert peak['min'] <= min(result.wave('Ca.i')[1]) + 1e-12 * largest, (backend, r, peak)
    print('[PASS] extrema of a small part of a large output, both backends')


def test_peak_of_an_output_that_is_zero():
    """the output of a converter whose secondary reaches ground through one 100 Mohm resistor alone: no current returns
    through it and its node stands at 0 V, while the diodes of 10 uohm beside it carry the load"""
    data = frozen.load('src_xf_vf1e-04')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = frozen.load_sim(data, P, backend='cpp').steady_state(nsamp=64)
    assert any(isinstance(p, PrecisePiece) for p in result.pieces)
    for exact in (True, False):
        peak = result.peak('v(on)', exact=exact)
        assert max(abs(peak['min']), abs(peak['max'])) <= 1e-12 * result.value('Vo.v'), (exact, peak)
    print('[PASS] peak of a node without current to ground, C++')


if __name__ == '__main__':
    test_closed_forms()
    test_audit_of_a_copy()
    test_sampled_peak_of_a_cancelling_output()
    test_coefficients_of_a_stiff_tank()
    test_extrema_behind_a_fast_transient()
    test_extrema_of_a_small_part_of_a_large_output()
    test_peak_of_an_output_that_is_zero()
