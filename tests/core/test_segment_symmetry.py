"""Half-wave symmetry (Simulator.set_symmetry, steady_state(symmetry=True)) with segment elements, both backends.

    python -B -m tests.core.test_segment_symmetry

A full bridge switched by complementary schedules from a DC source drives L - R - E - (PWLR || C) between its legs;
the E source is 2 lim(L.i), a limiter [-1, 1] of the inductor current, the PWLR is odd (0.5 S inside +-1 V, 1 S
outside).  On the orbit the current and the load voltage cross +-1 twice per half period, so every ramp changes
state.  Under the half-period map the inputs of both elements change sign: the ramp of breakpoint x maps onto the
ramp of -x with the complementary state (input u > x <=> -u < -x).

odd_segments    set_symmetry(negate=[..., 'Rx', 'lim']): the ramp map (lim.m.d1 <-> lim.m.d2, Rx.d1 <-> Rx.d2,
                complemented), the functional check, and steady_state(symmetry=True) equal to the full-period solve:
                start state and start configuration, the waveforms of L.i, Cx.v, Rx.i and lim.y0 over the period,
                the closure residual (all to SAME_ORBIT_RTOL of the waveform scale); the two backends agree
refusals        named PWLError: a limiter whose image the node map does not determine (not declared), a PWLR
                declared odd whose breakpoints are not mirror images, a ramp pair declared directly instead of its
                element, a flux-defined PWL inductor (LQ) mapped with sign -1 (its charge segments are not
                mirrored)
"""
from __future__ import annotations

from tests.support.numeric import finite_max
import os
import sys
import warnings

for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(k, '1')

import numpy as np  # noqa: E402
import pwlsim as P  # noqa: E402

BACKENDS = ('python', 'cpp')
T = 1e-4
SAME_ORBIT_RTOL = 1e-12     # symmetric and full-period solve: same orbit, relative to the waveform scale
CHECK_LIMIT = 1e-8          # set_symmetry's functional check accepts a declaration up to this error
ODD_V, ODD_I = [-2.0, -1.0, 1.0, 2.0], [-1.5, -0.5, 0.5, 1.5]
DECLARATION = dict(pairs=[('Q1', 'Q3'), ('Q2', 'Q4')], nodes=[('a', 'b')], negate=['L', 'Cx', 'Rx', 'lim'])
WAVES = ('L.i', 'Cx.v', 'Rx.i', 'lim.y0')


def bridge(be, v_pts=ODD_V, i_pts=ODD_I, flux_inductor=False):
    c = P.Circuit()
    c.V('Vdc', 'in', '0', 80.0)
    c.SW('Q1', 'in', 'a', 0.0, np.inf, 'p')
    c.SW('Q4', 'b', '0', 0.0, np.inf, 'p')
    c.SW('Q3', 'in', 'b', 0.0, np.inf, 'n')
    c.SW('Q2', 'a', '0', 0.0, np.inf, 'n')
    if flux_inductor:
        c.LQ('L', 'a', 'c', [-2.0, -1.0, 1.0, 2.0], [-1.1e-3, -1e-3, 1e-3, 1.1e-3])
    else:
        c.L('L', 'a', 'c', 1e-3)
    c.R('R', 'c', 'e', 1.0)
    c.Limiter('lim', 'L.i', -1.0, 1.0)
    c.E('Eb', 'e', 'd', {'lim.y0': 2.0})
    c.PWLR('Rx', 'd', 'b', v_pts, i_pts)
    c.C('Cx', 'd', 'b', 2e-6)
    return P.Simulator(c, T, P.pwm(T, 0.5, hi='p', lo='n'), backend=be)


def _only(sim, be):
    st = sim.backend_stats()
    other = 'cpp' if be == 'python' else 'python'
    assert st[other] == 0 and not st['fallback'], (be, st)


def odd_segments(be):
    sim = bridge(be)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        full = sim.steady_state(tol=1e-12)
        crossings = sum(1 for e in full.events if e['kind'] == 'state')
        assert crossings == 8, (be, 'every ramp changes state twice per period', crossings)
        sym = sim.set_symmetry(**DECLARATION)
        assert sym['check_error'] <= CHECK_LIMIT, (be, sym['check_error'], sym.get('check_worst'))
        names = [e.name for e in sim.net.d_el]
        for a, b in (('lim.m.d1', 'lim.m.d2'), ('Rx.d1', 'Rx.d2')):
            ja, jb = names.index(a), names.index(b)
            assert sym['d'][ja] == jb and sym['d'][jb] == ja and sym['d_flip'][ja] == sym['d_flip'][jb] == 1, \
                (be, a, b, sym['d'], sym['d_flip'])
        half = sim.steady_state(symmetry=True, tol=1e-12)
    _only(sim, be)
    assert half.key_start == full.key_start, (be, 'start configuration', half.key_start, full.key_start)
    worst = 0.0
    for expr in WAVES:
        _, yf = full.samples(expr)
        _, yh = half.samples(expr)
        scale = float(np.max(np.abs(yf)))
        worst = finite_max(worst, float(np.max(np.abs(yh - yf))) / scale)
    scales = np.array([np.max(np.abs(full.samples(s)[1])) for s in sim.state_names])
    worst = finite_max(worst, float(np.max(np.abs(half.x0 - full.x0) / scales)),
                half.info['symmetry_residual'], half.info['symmetry_error'])
    assert worst <= SAME_ORBIT_RTOL, (be, worst)
    print('[PASS] %s: odd limiter and PWLR under the half-period map: ramps exchanged and complemented, symmetric '
          'solve = full-period solve (%.1e), same start configuration %s' % (be, worst, half.key_start))
    return half


def _refused(be, what, build, declaration, *needles):
    sim = build()
    try:
        sim.set_symmetry(**declaration)
    except P.PWLError as e:
        text = str(e)
        assert all(s in text for s in needles), (be, what, text)
        print('[PASS] %s: %s refused: %s' % (be, what, text))
        return
    raise AssertionError('%s: %s was not refused' % (be, what))


def refusals(be):
    negate = dict(DECLARATION)
    negate['negate'] = ['L', 'Cx', 'Rx']
    _refused(be, 'undeclared limiter', lambda: bridge(be), negate, 'segment element lim', 'not determined')
    _refused(be, 'PWLR with breakpoints that are not mirror images',
             lambda: bridge(be, [-2.0, -1.0, 1.5, 2.5], [-1.5, -0.5, 0.75, 1.75]), DECLARATION,
             'segment element Rx', '[-1.0, 1.5]', 'do not correspond')
    ramps = dict(DECLARATION)
    ramps['pairs'] = DECLARATION['pairs'] + [('Rx.d1', 'Rx.d2')]
    _refused(be, 'ramp pair declared directly', lambda: bridge(be), ramps,
             'Rx.d1 is a ramp of the segment element Rx', 'declare Rx')
    flux = dict(DECLARATION)
    flux['negate'] = ['L.flux', 'Cx', 'Rx', 'lim']
    _refused(be, 'flux-defined inductor with sign -1', lambda: bridge(be, flux_inductor=True), flux,
             'L.flux (CQ) can only be mapped with sign +1', 'not mirrored')


def main():
    halves = {}
    for be in BACKENDS:
        halves[be] = odd_segments(be)
        refusals(be)
    scale = np.max(np.abs(np.vstack([halves['python'].samples(s)[1] for s in WAVES])))
    e = finite_max(float(np.max(np.abs(halves['cpp'].samples(s)[1] - halves['python'].samples(s)[1]))) for s in WAVES)
    assert e <= SAME_ORBIT_RTOL * scale, e
    assert halves['cpp'].key_start == halves['python'].key_start
    print('[PASS] dual backend: symmetric orbits agree (%.1e)' % (e / scale))
    print('ALL SEGMENT SYMMETRY TESTS PASSED.')


if __name__ == '__main__':
    main()
