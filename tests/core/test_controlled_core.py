"""Controlled sources as core elements.

Circuit.E / G / F / H write their control (a linear expression over outputs, or the SPICE forms) into the branch
row of the source when the network is compiled (mna._Net.control_rows).  The same rows written by the public
post-allocation hook (Simulator(..., stamp_hook=...), HookSimulator below) must give the same results within
bars.TOOL_RESOLUTION of the signal's scale (tests/support/bars.py) and the same event count.

Checks, each on both backends (closed forms to 1e-12 relative):
  - the four rows of tests/elements/THREEWAY.csv (VCVS 6 V, VCCS -2 V, CCVS -3 V, CCCS 3000 V) through the core API;
  - the controlled_feedback network of pwlx/netlist/tests/test_sources.py (G, E, F, H together);
  - multi-input control E = 2 v(a) - 3 R1.i + 0.5 with the constant as the source offset; set() of the offset
    without a rebuild; H / F with sensors that have no branch current (a resistor, an inductor);
  - core API vs stamp hook: a switched converter with E, G, F, H, transient and periodic steady state;
  - errors: unknown output in a control (InputError-class PWLError at compile), a source controlled by its own
    voltage (SingularConfigError), both backends.

usage: python -B -m tests.core.test_controlled_core"""
from __future__ import annotations

import os
import sys

import numpy as np


import pwlsim as P  # noqa: E402
from tests.support import bars  # noqa: E402

BACKENDS = ('python', 'cpp')


def close(a, b, rtol=1e-12):
    return abs(a - b) <= rtol * max(abs(b), 1e-300)


def _only(sim, be):
    st = sim.backend_stats()
    other = 'cpp' if be == 'python' else 'python'
    assert st[other] == 0 and not st['fallback'], (be, st)


def threeway_rows(be):
    cases = {'vcvs_dc': 6.0, 'vccs_dc': -2.0, 'ccvs_dc': -3.0, 'cccs_dc': 3000.0}
    for name, ref in cases.items():
        c = P.Circuit('g1-' + name)
        if name in ('vcvs_dc', 'vccs_dc'):
            c.V('Vin', 'in', '0', 2.0)
        else:
            c.V('Vsense', 'in', '0', 2.0)
            c.R('Rs', 'in', '0', 2.0)
        c.R('Load', 'out', '0', 1000.0)
        if name == 'vcvs_dc':
            c.E('E', 'out', '0', ('in', '0', 3.0))
        elif name == 'vccs_dc':
            c.G('G', 'out', '0', ('in', '0', 0.001))
        elif name == 'ccvs_dc':
            c.H('H', 'out', '0', 'Vsense', 3.0)
        else:
            c.F('F', 'out', '0', 'Vsense', 3.0)
        sim = P.Simulator(c, 1e-3, {}, steps=32, backend=be)
        v = float(sim.transient(1e-3, nsamp=8).value('v(out)', 'end'))
        _only(sim, be)
        assert close(v, ref), (be, name, v, ref)
    print('[PASS] %s: the four THREEWAY rows through Circuit.E / G / H / F' % be)


def controlled_feedback(be):
    c = P.Circuit('cfb')
    c.V('V1', 'in', '0', 4.0)
    c.R('R1', 'in', 'out', 2.0)
    c.R('R2', 'out', '0', 2.0)
    c.G('G1', 'out', '0', ('out', '0', 0.5))
    c.E('E1', 'cp', '0', ('out', '0', -2.0))
    c.R('R3', 'cp', '0', 4.0)
    c.F('F1', 'fp', '0', 'E1', 3.0)
    c.R('R4', 'fp', '0', 1.0)
    c.H('H1', 'hp', '0', 'V1', 2.0)
    c.R('R5', 'hp', '0', 10.0)
    sim = P.Simulator(c, 1e-3, {}, backend=be)
    r = sim.transient(1e-3, nsamp=4)
    _only(sim, be)
    v = 4.0 / 3.0
    vals = {'v(out)': v, 'v(cp)': -2 * v, 'E1.i': v / 2, 'v(fp)': -1.5 * v, 'v(hp)': -(4 - v)}
    for s, ref in vals.items():
        assert close(float(r.value(s, 'end')), ref), (be, s, r.value(s, 'end'), ref)
    print('[PASS] %s: controlled_feedback (G, E, F, H) closed forms' % be)


def multi_input(be):
    c = P.Circuit('multi')
    c.V('Va', 'a', '0', 1.5)
    c.R('R1', 'a', 'b', 1.0)
    c.R('R2', 'b', '0', 2.0)
    c.E('E1', 'out', '0', '2*v(a) - 3*R1.i + 0.5')
    c.R('Rload', 'out', '0', 1000.0)
    # sensors without a branch current: H on a resistor current, F on an inductor current
    c.L('L1', 'a', 'l', 1e-3, i0=0.25)
    c.R('RL', 'l', '0', 1e9)
    c.H('H1', 'h', '0', 'R2', 4.0)
    c.R('Rh', 'h', '0', 1.0)
    c.F('F1', 'f', '0', 'L1', 2.0)
    c.R('Rf', 'f', '0', 3.0)
    sim = P.Simulator(c, 1e-6, {}, backend=be)
    r = sim.transient(1e-9, nsamp=2)
    _only(sim, be)
    i1 = 1.5 / 3.0
    assert close(float(r.value('v(out)', 'end')), 2 * 1.5 - 3 * i1 + 0.5), (be, r.value('v(out)', 'end'))
    assert close(float(r.value('v(h)', 'end')), 4.0 * i1), (be, r.value('v(h)', 'end'))
    iL = float(r.value('L1.i', 'end'))                       # 0.25 A minus 1.5 V * 1 ns / 1 mH
    assert close(float(r.value('v(f)', 'end')), -2.0 * iL * 3.0), (be, r.value('v(f)', 'end'), iL)
    # the offset is a source value: set() changes it without a rebuild
    v0 = c.version
    c.set('E1', 1.5)
    assert c.version == v0
    r = sim.transient(1e-9, nsamp=2)
    assert close(float(r.value('v(out)', 'end')), 2 * 1.5 - 3 * i1 + 1.5), (be, r.value('v(out)', 'end'))
    # a new control is a structural change
    c.set('E1', control='v(b)')
    assert c.version == v0 + 1
    r = sim.transient(1e-9, nsamp=2)
    assert close(float(r.value('v(out)', 'end')), 2 * i1), (be, r.value('v(out)', 'end'))
    print('[PASS] %s: E = 2 v(a) - 3 R1.i + 0.5, offset by set(), H / F on resistor / inductor currents' % be)


def _converter(core, backend=None):
    """Buck with a freewheel diode, plus E (driving an RC), G (from the RC), H (on the input source) and F (on
    the E source).  core=True: Circuit.E/G/F/H; False: zero-volt branches whose rows the stamp hook writes."""
    c = P.Circuit('conv-core' if core else 'conv-hook')
    b = None if core else _HookBuilder(c)
    c.V('V1', 'in', '0', 10.0)
    c.SW('S1', 'in', 'sw', 0.01, 1e6, gate='g')
    c.D('D1', '0', 'sw', 0.3, 0.01, 1e6)
    c.L('L1', 'sw', 'out', 10e-6)
    c.C('C1', 'out', '0', 10e-6)
    c.R('R1', 'out', '0', 5.0)
    if core:
        c.E('E1', 'e', '0', ('out', '0', 0.5))
    else:
        b.VCVS('E1', 'e', '0', 'out', '0', 0.5)
    c.R('R2', 'e', 'f', 100.0)
    c.C('C2', 'f', '0', 1e-6)
    if core:
        c.G('G1', '0', 'g2', ('f', '0', 1e-3))
    else:
        b.VCCS('G1', '0', 'g2', 'f', '0', 1e-3)
    c.R('R3', 'g2', '0', 1e3)
    c.C('C3', 'g2', '0', 1e-6)
    if core:
        c.H('H1', 'h', '0', 'V1', 0.1)
        c.F('F1', 'fp', '0', 'E1', 2.0)
    else:
        b.CCVS('H1', 'h', '0', 'V1', 0.1)
        b.CCCS('F1', 'fp', '0', 'E1', 2.0)
    c.R('R4', 'h', '0', 1e3)
    c.R('R5', 'fp', '0', 100.0)
    T = 10e-6
    gates = P.pwm(T, 0.4, hi='g', lo=None)
    if core:
        return P.Simulator(c, T, gates, steps=50, backend=backend)
    return b.simulator(T, gates, steps=50, backend=backend)


class _HookBuilder:
    """Controlled branches as zero-volt sources whose rows a stamp hook rewrites after every compilation."""

    def __init__(self, circuit):
        self.circuit, self.controls = circuit, []

    def _branch(self, name, p, n, kind, nodes=(), sensor=None, gain=1.0):
        self.circuit.V(name, p, n, 0.0)
        self.controls.append((name, kind, tuple(nodes), sensor, float(gain)))

    def VCVS(self, name, p, n, cp, cn, gain):
        self._branch(name, p, n, 'e', (cp, cn), gain=gain)

    def VCCS(self, name, p, n, cp, cn, gm):
        self._branch(name, p, n, 'g', (cp, cn), gain=gm)

    def CCVS(self, name, p, n, sensor, r):
        self._branch(name, p, n, 'h', sensor=sensor, gain=r)

    def CCCS(self, name, p, n, sensor, k):
        self._branch(name, p, n, 'f', sensor=sensor, gain=k)

    def stamp(self, net):
        for name, kind, nodes, sensor, gain in self.controls:
            row = net.nn + net.br[name]
            coeff = net.G0[row]
            if kind in ('f', 'g'):
                coeff[:] = 0.
                coeff[row] = 1.
                net.rowV0[row] = False
                net.el_kind[name] = 'I'
            if kind in ('e', 'g'):
                plus, minus = nodes
                if plus != '0':
                    coeff[net.nid[plus]] -= gain
                if minus != '0':
                    coeff[net.nid[minus]] += gain
            else:
                coeff[net.nn + net.br[sensor]] -= gain

    def simulator(self, period, gates, **options):
        return P.Simulator(self.circuit, period, gates, stamp_hook=self.stamp, **options)


def hook_equivalence(be):
    out = {}
    for core in (True, False):
        sim = _converter(core, be)
        tr = sim.transient(40e-6, nsamp=16)
        ss = sim.steady_state(tol=1e-10)
        _only(sim, be)
        out[core] = (tr.x1, tr.wave('v(g2)')[1], tr.wave('F1.i')[1], ss.x0, ss.wave('v(h)')[1],
                     ss.avg('E1.i'), bars.scale_of(ss.wave('E1.i')[1]), len(tr.events))
    # two code paths (core API, stamp hook): bars.TOOL_RESOLUTION of the signal's scale (tests/support/bars.py);
    # the event count is discrete and exact
    assert out[True][-1] == out[False][-1], (be, out[True][-1], out[False][-1])
    labels = ('x1', 'v(g2)', 'F1.i', 'x0', 'v(h)')
    for what, a, b_ in zip(labels, out[True][:5], out[False][:5]):
        bars.assert_agree(a, b_, '%s %s' % (be, what))
    # avg(E1.i) against the steady-state waveform's peak, not against itself
    bars.assert_agree(out[True][5], out[False][5], '%s avg E1.i' % be, scale=out[True][6])
    print('[PASS] %s: switched converter with E, G, H, F: core API agrees with the stamp hook '
          '(transient, steady state)' % be)


def errors(be):
    c = P.Circuit('bad')
    c.V('V1', 'a', '0', 1.0)
    c.R('R1', 'a', '0', 1.0)
    c.E('E1', 'o', '0', '2*v(nowhere)')
    c.R('R2', 'o', '0', 1.0)
    try:
        P.Simulator(c, 1e-3, {}, backend=be)
    except P.PWLError as e:
        assert "unknown output 'v(nowhere)'" in str(e), str(e)
    else:
        raise AssertionError('unknown output accepted')
    c = P.Circuit('self')
    c.V('V1', 'a', '0', 1.0)
    c.R('R1', 'a', 'o', 1.0)
    c.E('E1', 'o', '0', 'E1.v')
    sim = P.Simulator(c, 1e-3, {}, backend=be)
    try:
        sim.transient(1e-3)
    except P.SingularConfigError as e:
        msg = str(e)
    else:
        raise AssertionError('self-controlled source accepted')
    print('[PASS] %s: unknown control output and a self-controlled source are refused (%s)' % (be, msg[:70]))


def main():
    for be in BACKENDS:
        threeway_rows(be)
        controlled_feedback(be)
        multi_input(be)
        hook_equivalence(be)
        errors(be)
    print('ALL CONTROLLED CORE TESTS PASSED.')


if __name__ == '__main__':
    main()
