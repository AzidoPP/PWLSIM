"""A loop or cut-set that two configurations both hold is violated at a configuration change by the rounding of their
two constraint rows only: the change projects, it does not refuse; a constraint that needs a real jump is refused.

Circuit: a phase-shifted bridge into a centre-tapped rectifier (coupled windings Lp, Ls1, Ls2; diodes with r_on 35 mOhm
and r_off 10 GOhm; output choke Lo).  Ls1, Ls2 and Lo form an inductor cut-set in every configuration.  With a diode off
the configuration is stiff (r_off against the leakage inductance): its MNA rows have condition ~1e12, and the null
basis the cut-set row comes from is computed to eps times that (mna._reduce_struct, kernels.left_null_space_rounding).
From rest the first event (D1 on, 1.5e-18 s after the start) arrives on the manifold of the off configuration's row;
the on configuration's row of the same cut-set differs from it by its rounding, here ~1e-5 of the state's scale --
far above the fixed 1e-8 of the scale the jump allowance has without the rows' rounding, far below the rounding bound
of the two rows (config cons_rounding, jump_allowance).

Checked, both backends: one period from rest runs (no SingularConfigError), the backends agree on the events and the
end state (tests/support/bars.py), KCL of the cut-set holds at the end; on the Python backend the strict check at the
first event sees a violation above the allowance without the rows' rounding and inside the allowance with it; a
switch that opens an inductor's only path is refused as before.

usage: python -B -m tests.core.test_constraint_rounding"""
import warnings

import numpy as np

import pwlsim as P
from pwlsim import integrate as I
from pwlsim import simulator as S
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


def test_shared_cut_set_projects():
    runs = {}
    for backend in ('python', 'cpp') if P.cpp_available() else ('python',):
        sim = simulator(1e10, backend)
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
    print('[PASS] shared cut-set: one period from rest on %s, %d events' % (sorted(runs), len(runs['python'][1].events)))


def test_rows_rounding_decides():
    seen = []
    original = S.Simulator._project

    def project(self, a, z, Jz, strict, t=None):
        if strict and a.cons_x is not None and not seen:
            n = self.net.n
            v = np.abs(a.cons_x @ z[:n] + a.cons_u @ z[n:])
            with_rows, sc = self._jump_allow(a, z[:n], z[n:])
            without, _ = I.jump_allowance(n, self.scales.maximum, self.scales.viq, self.interval_state.bracket,
                                          self._energy_scale_vec, self._kind_scale_vec, (a.cons_x, a.cons_u),
                                          z[:n], z[n:])
            seen.append((t, float(np.max(v / sc)), bool(np.any(v > without)), bool(np.all(v <= with_rows))))
        return original(self, a, z, Jz, strict, t)

    S.Simulator._project = project
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            simulator(1e10, 'python').transient(T, nsamp=4)
    finally:
        S.Simulator._project = original
    t, rel, beyond_fixed, inside = seen[0]
    print('  first strict check at t = %.3g s: violation %.2e of the scale; beyond the allowance without the rows\' '
          'rounding %s, inside the allowance with it %s' % (t, rel, beyond_fixed, inside))
    assert beyond_fixed and inside, seen[0]
    print('[PASS] the rounding of the constraint rows decides the jump')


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
    test_shared_cut_set_projects()
    test_rows_rounding_decides()
    test_real_jump_refused()
    print('ALL CONSTRAINT-ROUNDING TESTS PASSED.')


if __name__ == '__main__':
    main()
