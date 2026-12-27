"""The constraint rows of loops and cut-sets are exact, whatever the ratio of the conductances around them: a cut-set that
two configurations both hold is the same row in both, its change between them projects nothing but the rounding of the state;
the voltage behind a large resistance is read from the current through it, not from the load currents of its cut-set;
a constraint that needs a real jump is refused.

Circuit: a phase-shifted bridge into a centre-tapped rectifier (coupled windings Lp, Ls1, Ls2; diodes with r_on 35 mOhm
and r_off up to 1e12 ohm; output choke Lo).  Ls1, Ls2 and Lo form an inductor cut-set in every configuration: closed form
i(Ls1) + i(Ls2) + i(Lo) = 0.

Checked: the row in every configuration of the diodes against the closed form; on both backends one period from rest runs,
the backends agree on the events and the end state (tests/support/bars.py), KCL of the cut-set holds at the end; a switch
that opens an inductor's only path is refused.

usage: python -B -m tests.core.test_constraint_rounding"""
import itertools
import warnings

import numpy as np

import pwlsim as P
from pwlsim import precise
from tests.support import bars, internals
from tests.support.outcomes import assert_same_outcome

T = 10e-6


def bridge(roff):
    c = P.Circuit('phase-shifted bridge, centre-tapped rectifier')
    c.V('Vin', 'bus', 0, 24.)
    for j in ('a', 'b'):
        c.SW(j + 'h', 'bus', j, .04, 1e7, j + 'h')
        c.SW(j + 'l', j, 0, .04, 1e7, j + 'l')
    c.R('cu', 'a', 'pp', .22)
    c.L('Lp', 'pp', 'b', 100e-6)
    for i in ('1', '2'):
        c.L('Ls' + i, 'sx' + i, 0, 25e-6)
        c.R('cu' + i, 'sx' + i, 'sec' + i, .09)
        c.D('D' + i, 'sec' + i, 'sw', .3, .035, roff)
    c.K('mag', ['Lp', 'Ls1', 'Ls2'], np.array([[100., 49.5, -49.5], [49.5, 25., -24.6], [-49.5, -24.6, 25.]]) * 1e-6)
    c.L('Lo', 'sw', 'out', 47e-6)
    c.C('Co', 'out', 0, 8e-6)
    c.R('load', 'out', 0, 6.)
    return c


def simulator(roff, backend):
    return P.Simulator(bridge(roff), T, P.fullbridge(T, shift=.18 * T, names=('ah', 'al', 'bh', 'bl')),
                       backend=backend)


def test_rows_are_exact():
    for roff in (1e7, 1e10, 1e12):
        sim = simulator(roff, 'python')
        cut = [sim.state_names.index(name) for name in ('Ls1.i', 'Ls2.i', 'Lo.i')]
        for bits in itertools.product((0, 1), repeat=2):
            a = sim.configuration((1, 0, 0, 1) + bits)
            assert a.constraint_kinds == ('cut',), (roff, bits, a.constraint_kinds)
            row = a.cons_x[0] / a.cons_x[0, cut[0]]
            assert np.all(np.abs(row[cut] - 1.0) <= 8 * np.finfo(float).eps), (roff, bits, row)
            assert not np.any(np.delete(row, cut)) and not np.any(a.cons_u), (roff, bits, row, a.cons_u)
    print('[PASS] the cut-set row is that of KCL in every configuration, r_off 1e7 .. 1e12 ohm')


def test_shared_cut_set_projects():
    for roff in (1e7, 1e10, 1e11, 1e12):
        runs = {}
        for backend in ('python', 'cpp') if P.cpp_available() else ('python',):
            sim = simulator(roff, backend)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                r = sim.transient(T, nsamp=64)
            runs[backend] = (sim, r)
            x = dict(zip(sim.state_names, r.x1))
            _, i_lo = r.wave('Lo.i')
            # KCL of the cut-set (closed form 0), against the choke current's scale
            bars.assert_agree(x['Ls1.i'] + x['Ls2.i'] + x['Lo.i'], 0.0, backend + ' cut-set', scale=np.max(np.abs(i_lo)))
        if len(runs) == 2:
            (sp, rp), (sc, rc) = runs['python'], runs['cpp']
            assert_same_outcome(rp, rc, 'backends')
            assert np.all(np.abs(rc.x1 - rp.x1) <= bars.TOOL_RESOLUTION * internals.scales(sp)), 'backends: end state'
        print('[PASS] shared cut-set, r_off %.0e ohm: one period from rest on %s, %d events'
              % (roff, sorted(runs), len(runs['python'][1].events)))


def behind_resistance(rg, backend, turns=(1.0, 2.0)):
    """an R-L primary at a dc source, its flux linked to a winding that only rg ties to ground"""
    c = P.Circuit('winding behind a resistance')
    c.V('V', 'p', 0, 10.)
    c.R('R', 'p', 'w', .5)
    c.L('Ls0', 'w', 'x0', 1e-6)
    c.L('Lm', 'x0', 0, 20e-6)
    c.L('Ls1', 'a', 'x1', 2e-6)
    c.XF('X', [('x0', 0, turns[0]), ('x1', 'b', turns[1])])
    c.R('Ra', 'a', 0, .1)
    c.R('Rg', 'b', 0, rg)
    return P.Simulator(c, T, {}, backend=backend)


def test_voltage_behind_a_large_resistance():
    """The winding current is the leakage current v / rg, the primary current ten orders of magnitude above it, and the
    transformer ties them in one cut-set (Ls0, Lm, Ls1).  Closed form without the leakage: v(b) = turns x Lm di / dt of the R-L
    primary.  It holds to 1e-9 where the voltage is read from the winding's own current; read from the difference of the
    primary currents it is known to eps x 20 A x rg = 4e-5 V."""
    ratio, tau = 20. / 21., 21e-6 / .5
    for backend in ('python', 'cpp') if P.cpp_available() else ('python',):
        for rg in (1e8, 1e10):
            sim = behind_resistance(rg, backend)
            t, v = sim.transient(5 * T, nsamp=50).samples('v(b)')
            bars.assert_agree(v[1:], -2. * ratio * 10. * np.exp(-t[1:] / tau), '%s, rg %.0e: v(b)' % (backend, rg), scale=20.)
        a = sim.configuration(())
        row = a.Y[sim.net.out_index['v(b)']]
        read = {name: float(x) for name, x in zip(sim.state_names, row) if abs(x) > 1.}
        assert set(read) == {'Ls1.i'} and abs(read['Ls1.i'] / rg - 1.) < 1e-9, read
    print('[PASS] the voltage behind 1e10 ohm is read from the winding current alone')


def test_rate_at_a_turn_on():
    """A diode in series with a winding turns on where v - vf = 0, and di / dt of the configuration after is (v - vf) / L with the
    series inductance L of the winding: the two configurations have to agree on its sign, however close to zero it was found.
    States with v - vf from 1 V down to 1e-24 V, the generators in pair arithmetic."""
    c = P.Circuit('winding behind a diode')
    c.V('V', 'p', 0, 10.)
    c.R('R', 'p', 'w', .5)
    c.L('Ls0', 'w', 'x0', 1.3e-6)
    c.L('Lm', 'x0', 0, 17e-6)
    c.L('Ls1', 'x1', 'a', 2.1e-6)
    c.XF('X', [('x0', 0, 7.), ('x1', 0, 3.)])
    c.D('D', 'a', 'o', .7, .02, P.INF)
    c.C('C', 'o', 0, 1e-6)
    c.R('Ro', 'o', 0, 50.)
    sim = P.Simulator(c, T, {}, backend='python')
    sim.transient(T, nsamp=4)
    net, cache = sim.net, internals.python_cache(sim)
    off, on = (cache.lookup(key).precise_flow(net, cache) for key in ((0,), (1,)))
    i, ls0, lm, vc = (net.x_names.index(name) for name in ('Ls1.i', 'Ls0.i', 'Lm.i', 'C.v'))
    z = precise.pair_state(np.zeros(net.N))
    z[0, net.n:] = 10., 1.                       # V and the constant input
    z[0, [ls0, lm]] = 2.                         # the cut-set Ls0, Lm holds while the diode blocks
    guard = precise.PairRows(*off.Ydv)
    ratios = []
    for volts in (1., 1e-8, 1e-16, 1e-24):
        for _ in range(3):                       # Newton on the capacitor voltage: v - vf falls by 1 V per volt
            z[:, vc] = precise.pair_minus(z[:, [vc]], precise.pair_state(np.array([volts]) - (guard @ z)[0]))[:, 0]
        ratios.append(float((guard @ z)[0, 0] / (on.generator @ z)[0, i]))
    series = 2.1e-6 + (3. / 7.) ** 2 / (1. / 1.3e-6 + 1. / 17e-6)
    assert np.all(np.abs(np.array(ratios) / series - 1.) < 1e-6), (ratios, series)
    print('[PASS] di/dt after a turn-on has the sign of v - vf before it, down to 1e-24 V')


def test_real_jump_refused():
    c = P.Circuit('inductor opened')
    c.V('V', 'p', 0, 10.)
    c.SW('S', 'p', 'a', 0.0, P.INF, 'g')
    c.L('L', 'a', 'b', 1e-3)
    c.R('R', 'b', 0, 10.)
    for backend in ('python', 'cpp') if P.cpp_available() else ('python',):
        sim = P.Simulator(c, T, {'g': [(0.0, T / 2)]}, backend=backend)
        try:
            sim.transient(T, nsamp=4)
        except P.SingularConfigError as err:
            assert 'inductor cut-set' in str(err), str(err)
        else:
            raise AssertionError(backend + ': an inductor current interrupted by an ideal switch was not refused')
    print('[PASS] an interrupted inductor current is refused')


def main():
    test_rows_are_exact()
    test_shared_cut_set_projects()
    test_voltage_behind_a_large_resistance()
    test_rate_at_a_turn_on()
    test_real_jump_refused()
    print('ALL CONSTRAINT-ROUNDING TESTS PASSED.')


if __name__ == '__main__':
    main()
