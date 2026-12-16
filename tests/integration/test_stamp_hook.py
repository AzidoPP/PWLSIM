"""Post-allocation stamp hook (Simulator(..., stamp_hook=f)): same network as a _compile override, disabled = nothing.

    python -B -m tests.integration.test_stamp_hook

The reference is a Simulator subclass whose _compile override applies the same edits after Simulator._compile
(OverrideBranch below). The hook must give the same network rows (exact) and the same results (within
bars.TOOL_RESOLUTION of the signal's scale, tests/support/bars.py) over two compilation generations (a structural edit between two runs), run exactly once per compilation, see a fresh
cache generation, and leave a simulator without a hook unchanged (no instance attribute, same results as a
no-op hook).
"""
import os
import pickle
import sys
from pathlib import Path

for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'

import numpy as np  # noqa: E402
os.environ['PWLSIM_BACKEND'] = 'python'   # the checks read the Python backend's stamp-hook path
import pwlsim as P  # noqa: E402
from tests.support import bars  # noqa: E402
from tests.support.circuits import greinacher  # noqa: E402

CONTROLS = [('E', 'e', ('a', '0'), None, 2.)]     # v(b) = 2 v(a), the netlist module's voltage-controlled source


def stamp(net, controls):
    # edits applied after Simulator._compile: controlled-source rows of the netlist module
    for name, kind, nodes, sensor, gain in controls:
        row = net.nn + net.br[name]
        coeff = net.G0[row]
        if kind in ("f", "g"):
            coeff[:] = 0.
            coeff[row] = 1.
            net.rowV0[row] = False
            net.el_kind[name] = "I"
        if kind in ("e", "g"):
            plus, minus = nodes
            if plus != "0":
                coeff[net.nid[plus]] -= gain
            if minus != "0":
                coeff[net.nid[minus]] += gain
        else:
            coeff[net.nn + net.br[sensor]] -= gain


class OverrideBranch(P.Simulator):
    def __init__(self, circuit, period, gates, controls, **options):
        self.branch_controls = controls
        super().__init__(circuit, period, gates, **options)

    def _compile(self):
        super()._compile()
        stamp(self.net, self.branch_controls)


class Stamper:
    """A picklable hook that records what it saw."""
    def __init__(self, controls):
        self.controls, self.calls = controls, []

    def __call__(self, net):
        self.calls.append((net.version, len(net.G0)))
        stamp(net, self.controls)


def circuit():
    c = P.Circuit()
    c.V('V', 'a', 0, 1.)
    c.V('E', 'b', 0, 0.)
    c.R('Rs', 'b', 'c', 100.)
    c.C('C', 'c', 0, 1.e-6)
    return c


def same(a, b):
    """exact: network rows written by the same edits on the same compiled network (data, not a computation)"""
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def agree(a, b, scale=None):
    """two runs of one result: bars.TOOL_RESOLUTION of the signal's scale (tests/support/bars.py)"""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return a.shape == b.shape and bars.agree(a, b, scale)


def fingerprint(result, sim):
    net = sim.net
    vb, vc = result.wave('v(b)')[1], result.wave('C.v')[1]
    # avg(v(b)) and rms(Rs.i) against the v(b) / C.v swing (Rs.i = (v(b) - C.v) / Rs)
    scale = bars.scale_of(vb, vc)
    values = [(result.x1, None), (vb, None), (vc, None),
              (np.array([result.avg('v(b)'), 100. * result.rms('Rs.i')]), scale)]
    return values, [net.G0, net.rowV0], dict(net.el_kind)


def run_two_generations(sim, c):
    prints = []
    for generation in range(2):
        result = sim.transient(sim.T, nsamp=12)
        prints.append(fingerprint(result, sim))
        if generation == 0:
            c.R('extra', 'c', 0, 1.e6)          # structural edit: recompilation at the next call
    return prints


def test_native_hook():
    # A voltage stamp steps the capacitor through an RC with tau = 100 us.
    # A current stamp sinks 1 mA from 1 uF through 100 ohms for 100 us.
    for be in ("python", "cpp"):
        for stamp_kind, expected in (("e", (2., 2., 2.*(1.-np.exp(-1.)))),
                                     ("g", (-.1, -.2, -.1))):
            gain = 2. if stamp_kind == "e" else 1e-3
            controls = [("E", stamp_kind, ("a", "0"), None, gain)]
            sim = P.Simulator(circuit(), 1e-4, {}, stamp_hook=Stamper(controls), backend=be)
            result = sim.transient(sim.T)
            assert sim.backend_stats()[be] > 0 and not sim.backend_stats()["fallback"]
            np.testing.assert_allclose(
                [result.value("v(b)"), result.value("v(b)", "end"), result.value("C.v", "end")],
                expected, rtol=1e-12)
        print("PASS stamp hook with analytic RC and current drive", be)


def main():
    test_native_hook()
    checks = 0
    # 1. hook against the _compile override, two compilation generations, also for a current-defined row (f / g)
    for controls in (CONTROLS, [('E', 'g', ('a', '0'), None, 1.e-3)]):
        c_old, c_new = circuit(), circuit()
        old = OverrideBranch(c_old, 1.e-4, {}, controls)
        hook = Stamper(controls)
        new = P.Simulator(c_new, 1.e-4, {}, stamp_hook=hook)
        for (va, ma, ka), (vb, mb, kb) in zip(run_two_generations(old, c_old), run_two_generations(new, c_new)):
            assert ka == kb and all(same(x, y) for x, y in zip(ma, mb)), controls
            assert all(agree(x, y, s) for (x, s), (y, _) in zip(va, vb)), controls
            checks += len(va) + len(ma) + 1
        # once per compilation: construction, then the recompilation after the structural edit
        assert len(hook.calls) == 2 and hook.calls[0][0] != hook.calls[1][0], hook.calls
        assert new.net.version == c_new.version == hook.calls[1][0], hook.calls    # the hook saw the live network
        checks += 2
    if True:
        # 2. a source-only edit keeps the network: no new compilation, no hook call
        c = circuit()
        hook = Stamper(CONTROLS)
        sim = P.Simulator(c, 1.e-4, {}, stamp_hook=hook)
        sim.transient(sim.T, nsamp=12)
        c.set('V', 1.5)
        r = sim.transient(sim.T, nsamp=12)
        assert len(hook.calls) == 1, hook.calls
        assert abs(r.avg('v(b)') - 3.) < 1.e-9, r.avg('v(b)')
        checks += 2
        # 3. pickling carries the hook; unpickling does not call it again; results agree
        copy = pickle.loads(pickle.dumps(sim))
        assert len(copy.stamp_hook.calls) == 1 and len(hook.calls) == 1
        r1, r2 = sim.transient(sim.T, nsamp=12), copy.transient(copy.T, nsamp=12)
        assert agree(r1.x1, r2.x1) and agree(r1.wave('v(b)')[1], r2.wave('v(b)')[1])
        checks += 2

    # 4. the hook runs after allocation, on the new network, before any configuration of the generation
    seen = []

    def probe(net):
        sim = holder[0] if holder else None
        seen.append((net.version, net.N, None if sim is None else (sim.net is net, sim.configuration_count())))
    holder = []
    c = circuit()
    sim = P.Simulator(c, 1.e-4, {}, stamp_hook=probe)
    holder.append(sim)
    sim.transient(sim.T, nsamp=12)
    assert sim.configuration_count() > 0
    c.R('extra', 'c', 0, 1.e6)
    sim.transient(sim.T, nsamp=12)
    assert len(seen) == 2 and seen[1][2] == (True, 0), seen       # bound network, empty new generation
    checks += 2

    # 5. disabled path: no instance attribute, class default None, the same network rows and results as a no-op hook
    circuit_, gates, t, _ = greinacher()
    plain = P.Simulator(circuit_, t, gates, chunk=8, steps=80)
    assert 'stamp_hook' not in vars(plain) and P.Simulator.stamp_hook is None and plain.stamp_hook is None
    circuit2, gates2, t2, _ = greinacher()
    noop = P.Simulator(circuit2, t2, gates2, chunk=8, steps=80, stamp_hook=lambda net: None)
    a, b = plain.transient(t, nsamp=44), noop.transient(t2, nsamp=44)
    for expr in ('Lsrc.i', 'Ca1.v'):
        assert agree(a.wave(expr)[1], b.wave(expr)[1]), expr
    assert agree(a.x1, b.x1) and same(plain.net.G0, noop.net.G0) and same(plain.net.rowV0, noop.net.rowV0)
    checks += 4

    # 6. an overriding _compile still works and runs after the hook (the hook is part of Simulator._compile)
    order = []

    class Overrider(P.Simulator):
        def _compile(self):
            super()._compile()
            order.append('override')
    Overrider(circuit(), 1.e-4, {}, stamp_hook=lambda net: order.append('hook'))
    assert order == ['hook', 'override'], order
    checks += 1
    print(f'PASS stamp hook: {checks} checks (override rows and results over two generations, call count, '
          f'pickle, generation order, disabled path, overriders)')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
