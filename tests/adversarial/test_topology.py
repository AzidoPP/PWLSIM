"""Degenerate topologies: ideal loops and cut-sets, floating parts, nodes held only through open switches, coupled
inductors at and near k = 1, zero and extreme element values.  Expected values from closed forms (charge / flux
conservation, 50-digit mpmath for the coupled pair), expected refusals by their named error.

usage: python -B -m tests.adversarial.test_topology [test names]"""
from __future__ import annotations

import math

import mpmath as mp
import numpy as np

from . import _harness as H
from ._harness import BE, INF, P, check, expect_error, quiet

mp.mp.dps = 50

KNOWN_DEFECTS = {}


def parallel_voltage_sources_refused():
    for v2 in (1.0, 2.0):
        c = P.Circuit()
        c.V('V1', 'a', '0', 1.0)
        c.V('V2', 'a', '0', v2)
        c.R('R', 'a', '0', 1.0)
        err = expect_error('V || V (%g)' % v2, (P.SingularConfigError,),
                           P.Simulator(c, 1e-3, backend=BE).transient, 1e-3, nsamp=4)
        assert 'loop of voltage-defined branches' in str(err), str(err)
    return 'equal and unequal parallel ideal sources: SingularConfigError (voltage loop)'


def series_current_sources_refused():
    c = P.Circuit()
    c.I('I1', '0', 'a', 1.0)
    c.I('I2', 'a', '0', 2.0)
    c.R('R', 'b', '0', 1.0)
    c.C('C', 'b', '0', 1e-6)
    err = expect_error('I in series with I', (P.SingularConfigError,),
                       P.Simulator(c, 1e-3, backend=BE).transient, 1e-3, nsamp=4)
    assert 'cut-set' in str(err) and "'a'" in str(err), str(err)
    return 'current sources in series: SingularConfigError naming the cut-set node'


def floating_subnetwork_refused():
    c = P.Circuit()
    c.V('V1', 'a', '0', 1.0)
    c.R('R1', 'a', '0', 1.0)
    c.C('Cf', 'x', 'y', 1e-6, v0=2.0)
    c.R('Rf', 'x', 'y', 1e3)
    err = expect_error('floating RC', (P.SingularConfigError,),
                       P.Simulator(c, 1e-3, backend=BE).transient, 1e-3, nsamp=4)
    assert "floating node group ['x', 'y']" in str(err), str(err)
    return 'floating RC sub-network: SingularConfigError naming the group'


def capacitor_loop_start_charge():
    """C1 || C2 started at different voltages (and a source across a capacitor): the start projection conserves
    charge, v = (C1 v1 + C2 v2) / (C1 + C2), and dissipates 1/2 C1 C2 / (C1 + C2) dv^2"""
    C1, C2, v1, v2, R = 2e-6, 3e-6, 10.0, -4.0, 1e3
    c = P.Circuit()
    c.C('C1', 'a', '0', C1, v0=v1)
    c.C('C2', 'a', '0', C2, v0=v2)
    c.R('R', 'a', '0', R)
    r = quiet(P.Simulator(c, 1e-3, backend=BE).transient, 1e-3, nsamp=4)
    v = (C1 * v1 + C2 * v2) / (C1 + C2)
    st = r.state('start')
    e1 = check('loop start', [st['C1.v'], st['C2.v']], [v, v], scale=abs(v1))
    e2 = check('decay', [r.value('C1.v', 'end')], [v * math.exp(-1e-3 / (R * (C1 + C2)))], scale=abs(v1))
    lost = 0.5 * C1 * C2 / (C1 + C2) * (v1 - v2) ** 2
    e_start = 0.5 * C1 * v1 ** 2 + 0.5 * C2 * v2 ** 2
    e3 = check('stored energy after the projection', [r.stored_energy(which='start')], [e_start - lost],
               scale=e_start)
    return 'charge conserved (%.1e), decay (%.1e), energy after the jump (%.1e)' % (e1, e2, e3)


def inductor_cutset_start_flux():
    """L1 and L2 in series through a node no other element touches, started with different currents: the start
    projection conserves flux, i = (L1 i1 + L2 i2) / (L1 + L2)"""
    L1, L2, i1, i2, R = 1e-3, 4e-3, 2.0, -1.0, 5.0
    c = P.Circuit()
    c.L('L1', 'a', 'b', L1, i0=i1)
    c.L('L2', 'b', '0', L2, i0=i2)
    c.R('R', 'a', '0', R)
    r = quiet(P.Simulator(c, 1e-3, backend=BE).transient, 1e-3, nsamp=4)
    i = (L1 * i1 + L2 * i2) / (L1 + L2)
    st = r.state('start')
    e1 = check('cut-set start', [st['L1.i'], st['L2.i']], [i, i], scale=abs(i1))
    e2 = check('decay', [r.value('L1.i', 'end')], [i * math.exp(-1e-3 * R / (L1 + L2))], scale=abs(i1))
    return 'flux conserved (%.1e), decay (%.1e)' % (e1, e2)


def open_switch_interrupts_inductor():
    """an inductor whose only path is an ideal switch that opens: SingularConfigError at the edge, naming it"""
    c = P.Circuit()
    c.V('V1', 'a', '0', 1.0)
    c.SW('S', 'a', 'x', 0.0, INF, gate='g')
    c.R('Rx', 'x', 'y', 1.0)
    c.L('Ly', 'y', '0', 1e-3, i0=0.5)
    sim = P.Simulator(c, 1e-3, {'g': [(0.5e-3, 0.75e-3)]}, backend=BE)
    err = expect_error('interrupted inductor', (P.SingularConfigError,), sim.transient, 1e-3, nsamp=4)
    assert 't = 0.00075' in str(err) and 'Ly.i' in str(err), str(err)
    return 'SingularConfigError at the opening edge naming Ly.i'


def switch_closes_capacitor_loop():
    """two capacitors at different voltages connected by an ideal switch mid-run: a state jump the engine does not
    take inside a run -> SingularConfigError at the edge naming both capacitors"""
    c = P.Circuit()
    c.C('C1', 'a', '0', 1e-6, v0=2.0)
    c.R('Ra', 'a', '0', 1e6)
    c.SW('S', 'a', 'b', 0.0, 1e6, 'g')
    c.C('C2', 'b', '0', 1e-6, v0=0.0)
    c.R('Rb', 'b', '0', 1e6)
    sim = P.Simulator(c, 1e-3, {'g': [(0.5e-3, 1e-3)]}, backend=BE)
    err = expect_error('capacitor loop closed', (P.SingularConfigError,), sim.transient, 1e-3, nsamp=4)
    assert 't = 0.0005' in str(err) and 'C1.v' in str(err) and 'C2.v' in str(err), str(err)
    return 'SingularConfigError at the closing edge naming C1.v, C2.v'


def switch_loop_with_diode():
    """two ideal switches (ron = 0) in parallel, both on from 0.2 ms: a loop of zero-resistance branches, refused
    as SingularConfigError naming S1 and S2; the same with an ideal diode elsewhere in the circuit (n2 to ground)
    must give the same error (the loop does not involve the diode)"""
    for with_d in (False, True):
        c = P.Circuit()
        c.V('V', 'a', '0', 1.0)
        c.R('R1', 'a', 'n1', 1.0)
        c.SW('S1', 'n1', 'n2', 0.0, 1e6, 'g1')
        c.SW('S2', 'n1', 'n2', 0.0, 1e6, 'g2')
        c.R('R2', 'n2', '0', 1.0)
        if with_d:
            c.D('D', 'n2', '0', 0.3, 0.0, 1e6)
        sim = P.Simulator(c, 1e-3, {'g1': [(0.2e-3, 0.8e-3)], 'g2': [(0.0, 0.9e-3)]}, backend=BE)
        err = expect_error('S1 || S2 (diode %s)' % with_d, (P.SingularConfigError,), sim.transient, 1e-3, nsamp=4)
        assert "['S1', 'S2']" in str(err), str(err)
    return 'SingularConfigError naming S1, S2 with and without a diode'


def coupled_k1_refused():
    c = P.Circuit()
    c.V('V1', 'a', '0', 1.0)
    c.L('L1', 'a', '0', 1e-3)
    c.L('L2', 'b', '0', 1e-3)
    c.R('R', 'b', '0', 1.0)
    c.K('K', ['L1', 'L2'], [[1e-3, 1e-3], [1e-3, 1e-3]])
    err = expect_error('k = 1', (P.PWLError,), lambda: P.Simulator(c, 1e-3, backend=BE).transient(1e-3, nsamp=4))
    assert 'positive definite' in str(err), str(err)
    return 'singular inductance matrix refused (positive definite)'


def _coupled_exact(Lm_f, t):
    """[i1, i2](t) of Lm di/dt = [1 - i1, -i2], i(0) = 0, the float matrix entries taken exactly"""
    Lm = mp.matrix([[mp.mpf(Lm_f[0][0]), mp.mpf(Lm_f[0][1])], [mp.mpf(Lm_f[1][0]), mp.mpf(Lm_f[1][1])]])
    A = -(Lm ** -1)
    E = mp.expm(A * mp.mpf(t))
    i = mp.matrix([1, 0]) - E * mp.matrix([1, 0])
    return float(i[0]), float(i[1])


def _coupled_run(eps1, steps, indicator=False):
    L = 1e-3
    k = 1.0 - eps1
    Lm = [[L, k * L], [k * L, L]]
    c = P.Circuit()
    c.V('V1', 'a', '0', 1.0)
    c.R('Rs', 'a', 'p', 1.0)
    c.L('L1', 'p', '0', L)
    c.L('L2', 'b', '0', L)
    c.R('R', 'b', '0', 1.0)
    c.K('K', ['L1', 'L2'], Lm)
    import warnings
    threshold = P._STIFF_WARN
    if indicator:
        P._STIFF_WARN = 1e-300          # the indicator reported at every level
    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            r = P.Simulator(c, 1e-3, steps=steps, backend=BE).transient(1e-3, nsamp=4)
    finally:
        P._STIFF_WARN = threshold
    bound = cond = None
    for x in w:
        s = str(x.message)
        if 'propagation error per base step =' in s:
            bound = float(s.split('propagation error per base step =')[1].split(':')[0])
        if 'eps * cond(L) =' in s:
            cond = float(s.split('eps * cond(L) =')[1].split(' ')[1])
    i1x, i2x = _coupled_exact(Lm, 1e-3)
    got = [r.value('L1.i', 'end'), r.value('L2.i', 'end')]
    return (got, [i1x, i2x], bound, cond) if indicator else (got, [i1x, i2x], bound)


def near_unity_coupling():
    """1:1 coupled pair, k = 1 - 1e-3 / 1e-6 / 1e-9 (source behind 1 Ohm, 1 Ohm load): the slow mode is well
    determined by the matrix entries (mpmath on the same float entries); the engine within 1e-7 of the current scale"""
    worst = 0.0
    for eps1 in (1e-3, 1e-6, 1e-9):
        got, ref, _ = _coupled_run(eps1, 200)
        worst = max(worst, check('k = 1 - %g' % eps1, got, ref, scale=1.0, rtol=1e-7))
    return 'k = 1 - 1e-3 .. 1e-9 against mpmath: %.1e' % worst


def near_unity_coupling_precision():
    """k = 1 - 1e-12: the error against mpmath on the same float entries (1.5e-5 at 200 steps, 4.9e-5 at 1e5 steps)
    comes from the conditioning of the inductance matrix (cond 2e12), not from the step: the engine warns with the
    estimate eps * cond(L) = 4.4e-4, which bounds it, at 200 and 1e5 steps per period.  PLECS on the same circuit
    (RelTol 1e-10 / 1e-12): < 1e-12, 6e-12, 1.7e-10 and 5.5e-7 against the same reference at k = 1 - 1e-3, 1e-6, 1e-9,
    1e-12: also limited by the conditioning (inside the same bound), smaller than the engine's at 1 - 1e-12"""
    out = []
    for steps in (200, 100000):
        got, ref, ind, cond = _coupled_run(1e-12, steps, indicator=True)
        assert cond is not None, 'no conditioning warning'
        bound = max(30.0 * max(ind or 0.0, P._STIFF_WARN), cond)
        err = check('k = 1 - 1e-12, %d steps (indicator %.1e, bound %.1e)' % (steps, ind, bound), got, ref,
                    scale=1.0, rtol=bound)
        out.append('%d steps %.1e (bound %.1e)' % (steps, err, bound))
    return ', '.join(out)


def zero_resistor_is_a_short():
    c = P.Circuit()
    c.V('V1', 'a', '0', 1.0)
    c.R('R0', 'a', 'b', 0.0)
    c.R('R', 'b', '0', 2.0)
    r = P.Simulator(c, 1e-3, backend=BE).transient(1e-3, nsamp=4)
    e = check('R = 0', [r.value('v(b)', 'end'), r.value('R0.i', 'end')], [1.0, 0.5], scale=1.0)
    return 'R = 0 between two nodes: v and i exact (%.1e)' % e


def extreme_value_ratios():
    """element values 1e-12 .. 1e12 in one circuit: an RC of 1e-15 s feeding an RC of 1e6 s (ratio 1e21); the slow
    charge 1 - exp(-t / tau2) to the precision the engine's stiffness warning states (and 1e-6 at worst)"""
    import warnings
    out = []
    for (r1, c1, r2, c2) in ((1e-3, 1e-12, 1e9, 1e-3), (1e-6, 1e-9, 1e12, 1e0)):
        c = P.Circuit()
        c.V('V1', 'a', '0', 1.0)
        c.R('R1', 'a', 'b', r1)
        c.C('C1', 'b', '0', c1)
        c.R('R2', 'b', 'c', r2)
        c.C('C2', 'c', '0', c2)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            r = P.Simulator(c, 1.0, backend=BE).transient(1.0, nsamp=4)
        tau2 = mp.mpf(r2 + r1) * c2
        ex = float(-mp.expm1(-1 / tau2))
        bound = 1e-6
        for x in w:
            s = str(x.message)
            if 'eps * |lambda|max * h =' in s:
                bound = min(1e-6, 30 * float(s.split('eps * |lambda|max * h =')[1].split(':')[0]))
        e = check('ratio %.0e' % (r2 * c2 / (r1 * c1)), [r.value('C2.v', 'end')], [ex], rtol=bound)
        out.append('%.1e' % e)
    return 'time-constant ratios 1e21 / 1e27: %s' % ', '.join(out)


def flyback_polarity():
    """flyback through an ideal transformer XF (1:N, secondary reversed) with magnetising inductance and ideal
    devices (switch roff = inf, secondary diode ron = 0): during the on-time v_s = -N V_in (diode blocked); at the
    opening the magnetising current commutates to the secondary without a jump (i_s = i_m / N), falls at
    (V_o + v_f) / (N L_m), the diode turns off at its zero (DCM)"""
    Vin, Lm, N, Vo, vf, T, D = 10.0, 100e-6, 3.0, 30.0, 0.5, 10e-6, 0.3
    c = P.Circuit()
    c.V('Vin', 'in', '0', Vin)
    c.L('Lm', 'in', 'p', Lm)
    c.SW('S', 'p', '0', 0.0, INF, 'g')
    c.XF('X', [('in', 'p', 1.0), ('0', 's', N)])       # secondary reversed: v(0) - v(s) = N v(in, p)
    c.D('D', 's', 'o', vf, 0.0, INF)
    c.V('Vo', 'o', '0', Vo)
    sim = P.Simulator(c, T, {'g': [(0.0, D * T)]}, backend=BE)
    r = quiet(sim.transient, 2 * T, nsamp=20)
    ipk = Vin / Lm * D * T
    t_fall = ipk * N * Lm / (Vo + vf)
    ev = H.events_of(r, 'D')
    ref = [D * T, D * T + t_fall, T + D * T, T + D * T + t_fall]
    e1 = check('diode instants', [t for t, _ in ev], ref, scale=T, rtol=1e-10)
    q = r.integral('D.i')
    e2 = check('secondary charge', [q], [2 * 0.5 * (ipk / N) * t_fall], rtol=1e-10)
    e3 = check('magnetising current at the end', [r.value('Lm.i', 'end')], [0.0], scale=ipk)
    return 'diode on at the opening, off at t_fall = %.4g T (%.1e), charge (%.1e), i_m (%.1e)' % (
        t_fall / T, e1, e2, e3)


TESTS = [parallel_voltage_sources_refused, series_current_sources_refused, floating_subnetwork_refused,
         capacitor_loop_start_charge, inductor_cutset_start_flux, open_switch_interrupts_inductor,
         switch_closes_capacitor_loop, switch_loop_with_diode, coupled_k1_refused, near_unity_coupling, near_unity_coupling_precision,
         zero_resistor_is_a_short, extreme_value_ratios, flyback_polarity]

if __name__ == '__main__':
    H.main(TESTS, KNOWN_DEFECTS)
