"""A configuration is propagated in its minimal coordinates, so the state never leaves the constraint manifold and
nothing has to be repaired at a switching instant.

Case (data/bridge_rectifier_loop_constraints.json): a hard-switched full bridge, transformer and diode rectifier with
junction capacitances, 36 V input, 5 kV output (first steady-state solve from a cold start), reduced to a transient over
the pieces that end at D3d's turn-off at t = 4.4569 us (state and
configuration recorded by the Python backend at the start of the D2d piece; n = 77 states, 46 capacitor-loop
constraints, the same 46 in every configuration of the run).

The constraint residual K z is an exact invariant of a configuration's flow (multiplier 1): propagating the redundant
state z = [x; u] would keep the rounding of every product in it and accumulate it (here 9.6e3 / 8.6e5 / 8.4e4
eps-scales at the three switchings), and a projection at the switching would move it onto the smallest capacitance
of the loop, D3d's junction capacitance, enough to turn D3d on and off 1.3 ps later.  Every propagator table is
that of the minimal coordinates (G = Pi Phi Pi, kernels.project_propagator / project_top): the arriving state is on
the manifold to the rounding of one step, and the map into the next configuration's coordinates moves the state by
rounding only (test_arrival_on_manifold, test_switching_moves_rounding_only, test_no_false_pair).

usage: python -B -m tests.core.test_manifold_propagation"""
from __future__ import annotations

from tests.support.numeric import finite_max
import os
import sys


import numpy as np  # noqa: E402
import pwlsim as P  # noqa: E402

from tests.support import frozen as F  # noqa: E402
from tests.support.outcomes import assert_same_outcome  # noqa: E402

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'bridge_rectifier_loop_constraints.json')
EPS = np.finfo(float).eps
ROUNDING = 64.0          # eps-scales: the rounding of a few products, not an accumulation


def _case():
    return F.load_case(DATA, P)


_RUNS = {}


def _run(be):
    if be not in _RUNS:
        d = _case()
        sim = P.Simulator(d['ckt'], d['T'], d['gates'], backend=be)
        r = sim.transient(d['t1'], t0=d['t0'], x0=d['x0'], key0=d['key0'], nsamp=d['nsamp'])
        other = 'cpp' if be == 'python' else 'python'
        assert sim.backend_stats()[other] == 0, '%s: the other backend ran' % be
        _RUNS[be] = (sim, r)
    return _RUNS[be]


def _switchings(sim, r):
    """(piece before, piece after, configuration before, configuration after) at every configuration change"""
    pieces = [pc for pc in r.pieces if pc.tb > pc.ta]
    out = []
    for p0, p1 in zip(pieces, pieces[1:]):
        k0 = tuple(r.piece_configuration(p0).key)
        k1 = tuple(r.piece_configuration(p1).key)
        if p0.tb == p1.ta and k0 != k1:
            out.append((p0, p1, sim.configuration(k0), sim.configuration(k1)))
    return out


def _residual(a, z):
    v = a.cons_x @ z[:len(a.cons_x[0])] + a.cons_u @ z[len(a.cons_x[0]):]
    s = np.abs(a.cons_x) @ np.abs(z[:len(a.cons_x[0])]) + np.abs(a.cons_u) @ np.abs(z[len(a.cons_x[0]):])
    return float(np.max(np.abs(v) / (EPS * s)))


def test_arrival_on_manifold():
    """at every switching: the constraints of the configuration just propagated hold on the arriving state to the
    rounding of a few products (relative to their rounding scale |C'||x| + |c'||u|)"""
    worst = {}
    for be in ('python', 'cpp'):
        sim, r = _run(be)
        sw = _switchings(sim, r)
        assert len(sw) >= 3, '%s: %d switchings' % (be, len(sw))
        worst[be] = max(_residual(a0, np.asarray(p0.zb, float)) for p0, _, a0, _ in sw)
    assert finite_max(worst.values()) <= ROUNDING, 'arrival residual up to %r eps-scales' % worst
    print('[PASS] arriving states on the constraint manifold (worst %r eps-scales)' % worst)


def test_switching_moves_rounding_only():
    """every switching of this run keeps the 46 capacitor-loop constraints (no new loop): the state the next piece
    starts from equals the arriving state to the rounding of the coordinate map (relative to the largest state, a
    loop voltage of ~5 kV)"""
    worst = {}
    for be in ('python', 'cpp'):
        sim, r = _run(be)
        n = sim.net.n
        for p0, p1, a0, a1 in _switchings(sim, r):
            assert a0.cons_x.shape == a1.cons_x.shape
            zb, za = np.asarray(p0.zb, float), np.asarray(p1.za, float)
            ratio = float(np.max(np.abs(za[:n] - zb[:n])) / (EPS * np.max(np.abs(zb[:n]))))
            worst[be] = finite_max(worst.get(be, 0.0), ratio)
    assert finite_max(worst.values()) <= ROUNDING, 'switching moved the state by up to %r eps-scales' % worst
    print('[PASS] switchings without a new constraint move the state by rounding only (worst %r eps)' % worst)


def _same_instant_reversals(events):
    out = []
    last = {}
    for ev in events:
        for name, old, new in ev['changes']:
            prev = last.get(name)
            if prev is not None and prev[0] == ev['t'] and prev[1] == new:
                out.append((name, ev['t']))
            last[name] = (ev['t'], old)
    return out


def test_no_false_pair():
    """both backends: D3d turns off once at its current zero, no change of D3d within 1 ns after it, no same-instant
    reversal of any element, the same event sequence on both backends"""
    d = _case()
    te = d['t_event']
    for be in ('python', 'cpp'):
        _, r = _run(be)
        ev = r.events
        rev = _same_instant_reversals(ev)
        assert not rev, '%s: same-instant reversals %r' % (be, rev)
        near = [(e['t'], new) for e in ev for name, _, new in e['changes']
                if name == 'D3d' and te - 1e-9 <= e['t'] <= te + 1e-9]
        assert len(near) == 1 and near[0][1] == 0, '%s: D3d changes around the turn-off %r' % (be, near)
        assert abs(near[0][0] - te) <= 1e-14, '%s: D3d off at %r, recorded event %r' % (be, near[0][0], te)
    assert_same_outcome(_run('python')[1], _run('cpp')[1], 'backends')
    print('[PASS] no false D3d on/off pair, the same outcome on both backends (%d events)' % len(ev))


def main():
    failed = 0
    for test in (test_arrival_on_manifold, test_switching_moves_rounding_only, test_no_false_pair):
        try:
            test()
        except AssertionError as e:
            failed += 1
            print('[FAIL] %s: %s' % (test.__name__, e))
    if failed:
        raise SystemExit(1)
    print('ALL MANIFOLD-PROPAGATION TESTS PASSED.')


if __name__ == '__main__':
    main()
