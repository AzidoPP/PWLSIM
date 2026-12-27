"""Public replay / restart views: schedule, pending actions, suppressed guards and event labels against the declared
circuit, a replay against the recorded run and the periodic orbit, reduction_blocks against the null spaces of the
matrix it describes; every returned container is the caller's own and unknown names are refused.

    python -B -m tests.integration.test_replay_views
"""
import os

for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'

import numpy as np  # noqa: E402
import pwlsim as P  # noqa: E402
from tests.support import bars  # noqa: E402
from tests.support.circuits import greinacher  # noqa: E402


def oscillator(delay=2e-4):
    c = P.Circuit()
    c.V("Vs", "in", "0", 1.)
    c.R("Rs", "in", "b", 1000.)
    c.SW("Charge", "b", "a", 0., np.inf, "g")
    c.R("Rsink", "a", "0", 2000.)
    c.C("C", "a", "0", 1e-6)
    c.V("One", "one", "0", 1.)
    c.SW("Flag", "one", "flag", 0., np.inf, "g")
    c.R("Rf", "flag", "0", 1e3)
    sim = P.Simulator(c, .004, {"g": 0}, steps=60, tol_event=1e-16)
    sim.add_trigger("low", "C.v", "g", 1, direction=-1, const=-.2, delay=delay)
    sim.add_trigger("high", "C.v", "g", 0, direction=1, const=-.5)
    return sim


def autonomous_orbit(sim, delay=2e-4):
    return sim.steady_state_autonomous("low", x0={"C.v": .2}, gv0={"g": 0}, pending0=[(delay, "g", 1)], tol=1e-11)


def driven():
    circuit, gates, t, _ = greinacher()
    return P.Simulator(circuit, t, gates, chunk=8, steps=80)


def three_gates():
    """period 1 s: g1 on in (1/4, 1/2), g2 in (1/2, 3/4), g3 from 3/4 to the period's end"""
    c = P.Circuit()
    c.V('V', 'a', 0, 1.)
    for k in (1, 2, 3):
        c.SW('S%d' % k, 'a', 'b%d' % k, 1., 1e6, gate='g%d' % k)
        c.R('R%d' % k, 'b%d' % k, 0, 1.)
    return P.Simulator(c, 1.0, {'g1': [(.25, .5)], 'g2': [(.5, .75)], 'g3': [(.75, 1.0)]})


def capacitor_loop():
    c = P.Circuit()
    c.V('V', 'a', 0, 1.)
    c.R('R', 'a', 'b', 1.)
    c.C('C1', 'b', 0, 1e-6)
    c.C('C2', 'b', 0, 2e-6)
    return P.Simulator(c, 1e-3, {})


def inductor_cut():
    c = P.Circuit()
    c.V('V', 'a', 0, 1.)
    c.R('R', 'a', 'b', 1.)
    c.L('L1', 'b', 'm', 1e-3)
    c.L('L2', 'm', 0, 2e-3)
    return P.Simulator(c, 1e-3, {})


def loop_and_cut():
    c = P.Circuit()
    c.V('V', 'a', 0, 1.)
    c.R('R', 'a', 'b', 1.)
    c.L('L1', 'b', 'm', 1e-3)
    c.L('L2', 'm', 'o', 2e-3)
    c.C('C1', 'o', 0, 1e-6)
    c.C('C2', 'o', 0, 2e-6)
    return P.Simulator(c, 1e-3, {})


def refused(call):
    try:
        call()
    except P.InputError:
        return True
    return False


def check_source_vector():
    sim = driven()
    net = sim.net
    u = sim.source_vector()
    result = sim.transient(sim.T, nsamp=20)
    # the u a run starts with is the input part of its augmented state
    assert np.array_equal(u, result.pieces[0].za[len(sim.state_names):])
    assert len(u) == len(net.u_names) and u[net.ui['Vin']] == greinacher()[3]['Vin'] and u[net.ic] == 1.
    kept = u.copy()
    u[:] = -7.
    assert np.array_equal(sim.source_vector(), kept)
    return 3


def check_gate_edges():
    sim = three_gates()
    g1, g2, g3 = (sim.net.gate_names.index(g) for g in ('g1', 'g2', 'g3'))
    at = {.25: [(g1, 1)], .5: [(g1, 0), (g2, 1)], .75: [(g2, 0), (g3, 1)], 0.: [(g3, 0)]}

    def plain(changes):
        return sorted((int(g), int(v)) for g, v in changes)
    checks = 0
    for t0, t1 in ((0., 1.), (-.5, 2.5), (.1, .1), (.3, 3.)):
        want = [(k + ph, sorted(at[ph])) for k in range(-1, 4) for ph in (0., .25, .5, .75) if t0 < k + ph < t1]
        got = sim.gate_edges(t0, t1)
        assert [(t, plain(changes)) for t, changes in got] == want, (t0, t1, got)
        assert len({id(changes) for _, changes in got}) == len(got)
        for _, changes in got:
            changes.append(None)
        got.append(None)
        assert [(t, plain(changes)) for t, changes in sim.gate_edges(t0, t1)] == want, (t0, t1)
        checks += 3
    for t in (0., .25, .37, .5, .75, 1., 1.37, 3.25):
        want = sorted(at.get(t % 1.0, []))
        got = sim.gate_edges_at(t)
        assert plain(got) == want, (t, got)
        got.append(None)
        assert plain(sim.gate_edges_at(t)) == want, t
        checks += 2
    return checks


def check_pending_and_suppressed():
    sim = oscillator()
    g = sim.net.gate_names.index('g')
    checks = 0
    for given, want in (([], []), (None, []), ([(3e-4, 'g', 1), (1e-4, g, 0)], [(1e-4, g, 0), (3e-4, g, 1)]),
                        ([(2e-4, 'g', 1.)], [(2e-4, g, 1)])):
        got = sim.pending_actions(given)
        assert got == want and got is not given, (given, got)
        assert all(type(t) is float and type(i) is int and type(v) is int for t, i, v in got)
        got.append(None)
        assert sim.pending_actions(given) == want
        checks += 3
    assert refused(lambda: sim.pending_actions([(1e-4, 'nope', 1)]))
    index = [tr.name for tr in sim.triggers].index
    low, high = (P.EV_TRIG, index('low'), -1), (P.EV_TRIG, index('high'), 1)     # the directions declared
    for given, want in (((), ()), (None, ()), (('low',), (low,)), (['high', 'low'], (high, low)),
                        ([(P.EV_TRIG, 0, 1)], ((P.EV_TRIG, 0, 1),))):
        got = sim.suppressed_guards(given)
        assert type(got) is frozenset and got == frozenset(want), (given, got)
        checks += 1
    assert refused(lambda: sim.suppressed_guards(('nope',)))
    return checks + 2


def check_replay_of_run():
    """a replay is the engine's continuation: it ends where the recorded run ends, and its Jacobian is the derivative
    of its end state"""
    recorded = driven()
    result = recorded.transient(2 * recorded.T, nsamp=20)
    sim = driven()
    x0 = np.array(result.x0, float)
    run = sim.replay(x0, 0., 2 * sim.T, None, jac=True)
    bars.assert_agree(run['x'], result.x1, 'end state')
    assert tuple(run['key']) == tuple(result.final_key) and run['t'] == result.t1
    bars.assert_agree(run['dx'], np.asarray(run['x']) - np.asarray(run['x_start']), 'increment',
                      scale=bars.scale_of(run['x']))
    assert not run['jac_bad']
    direction = 1e-6 * np.maximum(np.abs(x0), 1.)
    plus, minus = (driven().replay(x0 + s * direction, 0., 2 * sim.T, None)['x'] for s in (1., -1.))
    derivative = (np.asarray(plus) - np.asarray(minus)) / 2.
    bars.assert_agree(run['Jz'][:len(x0), :len(x0)] @ direction, derivative, 'Jacobian', rel=1e-5)
    kept = np.array(run['x'])
    run['x'][:] = -7.
    again = sim.replay(x0, 0., 2 * sim.T, None)
    assert again is not run
    bars.assert_agree(again['x'], kept, 'second replay')
    return 6


def check_replay_of_orbit():
    """from the orbit's start with its pending actions and suppressed guards to the next crossing of the section: one
    period, back at the start"""
    sim = oscillator()
    orbit = autonomous_orbit(sim)
    info = orbit.info
    gv = [info["gv0"][name] for name in sim.net.gate_names]
    pend = sim.pending_actions(info["pending"])
    index = [tr.name for tr in sim.triggers].index("low")
    run = sim.replay(orbit.x0, 0.0, 1.25 * orbit.span, orbit.key_start, jac=True, gv0=gv, pending0=pend,
                     suppress0=sim.suppressed_guards(info["suppress"]), section=index, nsec=info["nper"])
    named = sim.replay(orbit.x0, 0.0, 1.25 * orbit.span, orbit.key_start, gv0=gv, pending0=pend,
                       suppress0=sim.suppressed_guards(info["suppress"]), section="low", nsec=info["nper"])
    assert named['section_hit'] == run['section_hit'] and named['t'] == run['t']
    refused(lambda: sim.replay(orbit.x0, 0.0, orbit.span, orbit.key_start, gv0=gv, section="no such trigger"))
    assert run['section_hit'] is not None and run['pending']
    bars.assert_agree(run['t'], orbit.span, 'period')
    bars.assert_agree(run['x'], orbit.x0, 'closure')
    assert [(g, v) for _, g, v, _ in run['pending']] == [(g, v) for _, g, v in pend]
    bars.assert_agree([t - run['t'] for t, _, _, _ in run['pending']], [t for t, _, _ in pend], 'pending times',
                      scale=orbit.span)
    return 5, sim, orbit


def check_labels_and_keys(sim, orbit):
    """event labels name the declared trigger / diode; consistent_key returns the recorded configuration inside a
    piece, from that key and from the key with every diode changed"""
    checks = 0
    for k, trigger in enumerate(sim.triggers):
        assert sim.event_label(P.EV_TRIG, k) == ('trigger', trigger.name)
        checks += 1
    recorded = {tuple(label) for e in orbit.events for label in e["triggered"]}
    labels = {sim.event_label(k, e) for p in orbit.pieces for k, e, _ in orbit.piece_configuration(p).ev_id}
    assert recorded and recorded <= labels, (recorded, labels)
    d = driven()
    net = d.net
    for j, diode in enumerate(net.d_el):
        assert d.event_label(P.EV_DON, j) == ('diode on', diode.name)
        checks += 1
    result = d.transient(d.T, nsamp=20)
    for sim_, res in ((sim, orbit), (d, result)):
        nsw, nd = sim_.net.nsw, sim_.net.nd
        for piece in res.pieces:
            key = res.piece_configuration(piece).key
            z = res.state_at(piece, .5 * (piece.tb - piece.ta))
            assert sim_.consistent_key(z, key) == key, (piece.ta, key)
            other = tuple(1 - v if nsw <= i < nsw + nd else v for i, v in enumerate(key))
            assert sim_.consistent_key(z, other) == key, (piece.ta, key, other)
            checks += 2
    return checks + 1


def check_blocks(sim, key, kinds):
    """blocks of the configuration's matrix G: left null vectors and free directions that span its null spaces"""
    net = sim.net
    # as the small-signal adapter builds G for a key (switch / diode rows from the templates)
    switching = tuple(key[:net.nsw + net.nd])
    g = net.G0.copy()
    if switching:
        g[net.sw_rows] = net.sw_tpl[np.arange(len(switching)), np.asarray(switching)]
    blocks = P.reduction_blocks(net, g, key)
    assert tuple(sorted(b[0] for b in blocks)) == kinds, (blocks, kinds)
    # rows and columns scaled to unit maximum, so that the rank does not depend on the units
    largest = np.abs(g).max(axis=1, keepdims=True)
    scaled = g / np.where(largest > 0., largest, 1.)
    largest = np.abs(scaled).max(axis=0, keepdims=True)
    scaled = scaled / np.where(largest > 0., largest, 1.)
    assert sum(b[3].shape[1] for b in blocks) == len(g) - np.linalg.matrix_rank(scaled)
    checks = 2
    for _, rows, basis, full, free, dropped, _ in blocks:
        count = full.shape[1]
        assert np.all(np.abs(full.T @ g) <= 1e-12 * (np.abs(full).T @ np.abs(g)))
        assert np.all(np.abs(g @ free) <= 1e-12 * (np.abs(g) @ np.abs(free)))
        assert np.linalg.matrix_rank(full) == count and np.linalg.matrix_rank(free) == count
        outside = np.delete(full, rows, axis=0)
        assert np.array_equal(full[rows], basis) and not outside.any()
        assert np.allclose(basis[dropped], np.eye(count), rtol=0., atol=1e-15)
        checks += 5
    kept = len(blocks)
    blocks.append(None)
    assert len(P.reduction_blocks(net, g, key)) == kept
    return checks + 1


def main():
    checks = check_source_vector() + check_gate_edges() + check_pending_and_suppressed() + check_replay_of_run()
    count, osc, orbit = check_replay_of_orbit()
    checks += count
    checks += check_labels_and_keys(osc, orbit)
    for circuit, kinds in ((capacitor_loop, ('loop',)), (inductor_cut, ('cut',)), (loop_and_cut, ('cut', 'loop'))):
        sim = circuit()
        checks += check_blocks(sim, sim.transient(sim.T, nsamp=4).final_key, kinds)
    print(f'PASS public replay views: {checks} checks')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
