"""Public replay / restart views return the private values: thin wrappers byte for byte, replays on two fresh
simulators within bars.TOOL_RESOLUTION of each value's scale (tests/support/bars.py), discrete data exact.

    python -B -m tests.integration.test_replay_views

Simulator.replay = _run, pending_actions = _pend_list, suppressed_guards = _supp_ids, consistent_key = _resolve,
event_label = (_EV_NAMES[kind], _ev_elname), source_vector = _u, gate_edges = _edge_list, gate_edges_at =
_edges_at; package root reduction_blocks = _reduce_struct. Replays are compared on two fresh simulators (one per
spelling) so that cache warmth cannot hide a difference; returned containers must be the caller's own.
"""
import os
import sys
from pathlib import Path

for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'

import numpy as np  # noqa: E402
import pwlsim as P  # noqa: E402
from tests.support import bars  # noqa: E402
from tests.support.circuits import greinacher  # noqa: E402


def same(a, b, exact=True):
    """Recursive equality of run dictionaries, lists, tuples, sets and arrays.  exact: byte equality, for a public
    spelling that returns the private function's own value (one call, the same operations).  exact=False: two runs
    on two fresh simulators, floating-point values within bars.TOOL_RESOLUTION of their own scale
    (tests/support/bars.py); keys, counts, labels and other discrete data stay exact."""
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a, b = np.asarray(a), np.asarray(b)
        if a.dtype != b.dtype or a.shape != b.shape:
            return False
        if exact or a.dtype.kind not in 'fc':
            return a.tobytes() == b.tobytes()
        if a.dtype.kind == 'c':
            return bars.agree(np.abs(a - b), np.zeros(a.shape), bars.scale_of(np.abs(a), np.abs(b)))
        return bars.agree(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(same(a[k], b[k], exact) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(same(x, y, exact) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float):
        return np.float64(a).tobytes() == np.float64(b).tobytes() if exact else bars.agree(a, b)
    return type(a) is type(b) and a == b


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


def main():
    checks = 0
    # source vector: same bytes, a new array each call
    sim = driven()
    u = sim.source_vector()
    assert same(u, sim._u()) and u is not sim.source_vector()
    u[:] = -7.
    assert same(sim.source_vector(), sim._u())
    checks += 2

    # schedule views at the period wrap, at edges and between edges; inner lists are the caller's own
    T = sim.T
    for t0, t1 in ((0., T), (-.5 * T, 2.5 * T), (.1 * T, .1 * T), (.3 * T, 3. * T)):
        public, private = sim.gate_edges(t0, t1), sim._edge_list(t0, t1)
        assert same(public, private), (t0, t1)
        ids = [id(changes) for _, changes in public]
        assert len(set(ids)) == len(ids)
        checks += 2
    times = sorted({t for t, _ in sim._edge_list(-T, 2 * T)} | {0., T, .37 * T, 1.37 * T})
    for t in times:
        assert same(sim.gate_edges_at(t), sim._edges_at(t)), t
        checks += 1
    assert any(sim.gate_edges_at(t) for t in times)

    # pending actions / suppressed guards
    osc = oscillator()
    names = osc.net.gate_names
    for pending in ([], None, [(3e-4, 'g', 1), (1e-4, 0, 0)], [(2e-4, names[0], 1.)]):
        assert same(osc.pending_actions(pending), osc._pend_list(pending)), pending
        checks += 1
    for bad in ([(1e-4, 'nope', 1)],):
        for call in (osc.pending_actions, osc._pend_list):
            try:
                call(bad)
            except P.InputError:
                checks += 1
            else:
                raise AssertionError('unknown gate accepted')
    for names_ in ((), None, ('low',), ['high', 'low'], [(P.EV_TRIG, 0, 1)]):
        a, b = osc.suppressed_guards(names_), osc._supp_ids(names_)
        assert a == b and type(a) is type(b) is frozenset, names_
        checks += 1

    # replay = _run on two fresh simulators: driven (Jacobian) and autonomous section with pending + suppressed
    def driven_run(s, public):
        x0 = s._x_from(None)
        call = s.replay if public else s._run
        return call(x0, 0., 2 * s.T, None, jac=True)
    assert same(driven_run(driven(), True), driven_run(driven(), False), exact=False)
    checks += 1
    runs = []
    for public in (True, False):
        s = oscillator()
        orbit = autonomous_orbit(s)
        info = orbit.info
        gv = [info["gv0"][name] for name in s.net.gate_names]
        pend = (s.pending_actions if public else s._pend_list)(info["pending"])
        supp = (s.suppressed_guards if public else s._supp_ids)(info["suppress"])
        index = [tr.name for tr in s.triggers].index("low")
        call = s.replay if public else s._run
        run = call(orbit.x0, 0.0, 1.25 * orbit.span, orbit.key_start, jac=True, gv0=gv, pending0=pend,
                   suppress0=supp, section=index, nsec=info["nper"])
        assert run["section_hit"] is not None and run["pending"]
        runs.append((run, orbit))
    assert same(runs[0][0], runs[1][0], exact=False)
    checks += 1

    # event labels = the recorded ones; consistent_key = _resolve; reduction_blocks = _reduce_struct
    s = oscillator()
    orbit = autonomous_orbit(s)
    for piece in orbit.pieces:
        alg = orbit.piece_configuration(piece)
        for kind, element, sign in alg.ev_id:
            assert s.event_label(kind, element) == (P._EV_NAMES[kind], s._ev_elname(kind, element))
            checks += 1
        assert s.consistent_key(piece.za, alg.key) == s._resolve(piece.za, alg.key)
        checks += 1
    recorded = {tuple(label) for e in orbit.events for label in e["triggered"]}
    labels = {s.event_label(k, e) for p in orbit.pieces for k, e, _ in orbit.piece_configuration(p).ev_id}
    assert recorded and recorded <= labels, (recorded, labels)
    checks += 1
    d = driven()
    for sim_, result in ((d, d.transient(d.T, nsamp=20)), (s, orbit)):
        net = sim_.net
        for full in {result.piece_configuration(p).key for p in result.pieces}:
            # as the small-signal adapter builds G for a key (switch / diode rows from the templates)
            key = tuple(full[:net.nsw + net.nd])
            g = net.G0.copy()
            if key:
                g[net.sw_rows] = net.sw_tpl[np.arange(len(key)), np.asarray(key)]
            a, b = P.reduction_blocks(net, g, full), P._reduce_struct(net, g, full)
            assert same(a, b)
            checks += 1
    # a configuration with a capacitor loop has blocks; the public call returns them unchanged
    c = P.Circuit()
    c.V('V', 'a', 0, 1.)
    c.R('R', 'a', 'b', 1.)
    c.C('C1', 'b', 0, 1e-6)
    c.C('C2', 'b', 0, 2e-6)
    loop = P.Simulator(c, 1e-3, {})
    net = loop.net
    key = tuple(loop.transient(loop.T, nsamp=4).final_key)
    a, b = P.reduction_blocks(net, net.G0.copy(), key), P._reduce_struct(net, net.G0.copy(), key)
    assert a and same(a, b), a
    checks += 1
    print(f'PASS public replay views: {checks} checks against the private values')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
