"""The constraint rows of loops and cut-sets are exact, whatever the ratio of the conductances around them: a cut-set that
two configurations both hold is the same row in both, its change between them projects nothing but the rounding of the state;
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
    test_real_jump_refused()
    print('ALL CONSTRAINT-ROUNDING TESTS PASSED.')


if __name__ == '__main__':
    main()
