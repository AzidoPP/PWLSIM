"""Linear blocks inside the exact engine.

Circuit.LTI / TF / Integrator add block states (kind 'B', appended after the physical states) and signal columns
(the block outputs '<blk>.y<k>', MNA unknowns with their own rows).  The block is part of z' = M z, so its responses
are as exact as the circuit's.  References are closed forms or 40-digit mpmath matrix exponentials of an
independent (unscaled) realisation; tolerance 1e-12 relative to the waveform scale, on both backends.

  - LTI 2nd order (complex poles) step response;
  - TF 1st-order low-pass driven by an exact sine (an undamped LC tank): closed form with its transient;
  - TF type II and type III (the control README's buck compensator, poles up to 48 kHz) step responses and a
    TF free response from x0 given in the unscaled controllable canonical form;
  - algebraic loops: two static gains in a loop (closed form), a unity-feedback integrator through a summing
    block; a singular loop (I - D singular) raises SingularConfigError;
  - a capacitor directly across a source controlled by a block state (constraint with a block state,
    reduction right-hand side -Cx Ddir z): i_C = C dy/dt exactly; an inconsistent start moves only the capacitor;
  - the neutrality assertion (Cx Ddir = 0 without blocks) on constraint circuits with stored-charge diodes;
  - a trigger on a block output fires at the closed-form time;
  - periodic steady state with a block state as a Newton unknown (closed-form periodic orbit of a low-pass of a
    switched square wave);
  - Simulator.state_kinds, refusal of symmetry=..., pwlsim.ac of an integrator block (1 / s);
  - type-III voltage-mode buck: TF block against the physical compensator of pwlx.control (unloaded through an E
    buffer, same H(s)): equal steady state and equal Floquet multipliers;
  - the block, carrier and discrete lists of an empty, a filled and a copied circuit.

usage: python -B -m tests.core.test_blocks"""
from __future__ import annotations

import math
import os
import sys
import warnings

import numpy as np
import mpmath as mp


import pwlsim as P  # noqa: E402
from pwlsim import mna as _mna  # noqa: E402

BACKENDS = ('python', 'cpp')
mp.mp.dps = 40


def _only(sim, be):
    st = sim.backend_stats()
    other = 'cpp' if be == 'python' else 'python'
    assert st[other] == 0 and not st['fallback'], (be, st)


def _at(r, expr, t):
    """sampled value at a time of the uniform sample grid (k T / nsamp)"""
    ts, ys = r.samples(expr)
    k = int(np.argmin(np.abs(ts - t)))
    assert abs(ts[k] - t) <= 1e-12 * max(abs(t), 1e-9), (expr, t, ts)
    return ys[k]


def _check(be, what, got, ref, scale=None, rtol=1e-12):
    got, ref = np.asarray(got, float), np.asarray(ref, float)
    sc = np.max(np.abs(ref)) if scale is None else scale
    err = float(np.max(np.abs(got - ref))) / sc
    assert err <= rtol, (be, what, err, got, ref)
    return err


def _lti_reference(A, B, C, D, x0, u, ts):
    """y(t) of x' = A x + B u (u constant), 40 digits: exp of [[A, B u], [0, 0]]."""
    n = len(A)
    M = mp.zeros(n + 1, n + 1)
    for i in range(n):
        for j in range(n):
            M[i, j] = mp.mpf(A[i][j])
        M[i, n] = mp.mpf(sum(B[i][k] * u[k] for k in range(len(u))))
    z0 = mp.matrix([mp.mpf(v) for v in x0] + [1])
    out = []
    for t in ts:
        z = mp.expm(M * mp.mpf(t)) * z0
        y = [sum(mp.mpf(C[r][i]) * z[i] for i in range(n)) + sum(mp.mpf(D[r][k]) * u[k] for k in range(len(u)))
             for r in range(len(C))]
        out.append([float(v) for v in y])
    return np.array(out)


def _source(c, value=1.0):
    c.V('Vu', 'u', '0', value)
    c.R('Ru', 'u', '0', 1e3)


def lti_step(be):
    w, zeta = 2 * math.pi * 2e3, 0.2
    A = [[0.0, 1.0], [-w * w, -2 * zeta * w]]
    B = [[0.0], [w * w]]
    C = [[1.0, 0.0], [0.0, 1.0 / w]]
    D = [[0.0], [0.5]]
    c = P.Circuit('lti')
    _source(c, 2.0)
    c.LTI('S', ['v(u)'], A, B, C, D, x0=[0.1, -50.0])
    sim = P.Simulator(c, 1e-3, {}, backend=be)
    r = sim.transient(1e-3, nsamp=8)
    _only(sim, be)
    ts = [1.25e-4, 3.75e-4, 7.5e-4, 8.75e-4]
    ref = _lti_reference(A, B, C, D, [0.1, -50.0], [2.0], ts)
    got = np.array([[_at(r, 'S.y0', t), _at(r, 'S.y1', t)] for t in ts])
    e = _check(be, 'lti step', got, ref)
    assert sim.state_kinds == ('B', 'B')
    print('[PASS] %s: LTI 2nd-order step from x0 (2 outputs, D term): max rel err %.1e' % (be, e))


def tf_sine(be):
    """u = V0 cos(w0 t) from an undamped LC tank, y' = wc (u - y), y(0) = 0."""
    L, Cc, V0 = 1e-3, 1e-6, 3.0
    w0 = 1.0 / math.sqrt(L * Cc)
    wc = 2 * math.pi * 3e3
    c = P.Circuit('tfsine')
    c.C('Ct', 't', '0', Cc, v0=V0)
    c.L('Lt', 't', '0', L)
    c.TF('H', 'v(t)', [1.0], [1.0 / wc, 1.0])
    sim = P.Simulator(c, 1e-3, {}, backend=be)
    r = sim.transient(1e-3, nsamp=8)
    _only(sim, be)
    a = wc * wc / (wc * wc + w0 * w0)
    b = wc * w0 / (wc * wc + w0 * w0)
    ts = np.array([1.25e-4, 2.5e-4, 6.25e-4, 8.75e-4])
    ref = V0 * (a * np.cos(w0 * ts) + b * np.sin(w0 * ts) - a * np.exp(-wc * ts))
    got = np.array([_at(r, 'H.y0', t) for t in ts])
    e = _check(be, 'tf sine', got, ref, scale=V0 * math.hypot(a, b))
    print('[PASS] %s: TF low-pass of an exact sine (LC tank): max rel err %.1e' % (be, e))


def _poly(roots_hz, gain=1.0):
    p_ = np.array([gain])
    for f in roots_hz:
        p_ = np.convolve(p_, [1.0 / (2 * math.pi * f), 1.0])
    return p_


def _ccf(num, den):
    """unscaled controllable canonical form (den monic), the reference realisation"""
    num, den = np.asarray(num, float), np.asarray(den, float)
    n = len(den) - 1
    a = den[::-1] / den[0]
    b = np.concatenate([np.zeros(n + 1 - len(num)), num])[::-1] / den[0]
    A = np.zeros((n, n))
    A[:-1, 1:] = np.eye(n - 1)
    A[-1] = -a[:n]
    B = np.zeros((n, 1))
    B[-1, 0] = 1.0
    C = (b[:n] - b[n] * a[:n]).reshape(1, n)
    D = np.array([[b[n]]])
    return A.tolist(), B.tolist(), C.tolist(), D.tolist()


def tf_compensators(be):
    cases = {
        'type II': (_poly([1500.0], 258.0), np.convolve([1.0, 0.0], _poly([22000.0]))),
        'type III': (_poly([1500.0, 3000.0], 258.0), np.convolve([1.0, 0.0], _poly([22000.0, 48000.0]))),
    }
    for name, (num, den) in cases.items():
        c = P.Circuit('tf')
        _source(c, 0.1)
        c.TF('H', 'v(u)', num, den)
        sim = P.Simulator(c, 1e-4, {}, backend=be)
        r = sim.transient(1e-3, nsamp=4)
        _only(sim, be)
        A, B, C, D = _ccf(num, den)
        ts = [2.5e-5, 5e-5, 2.5e-4, 9.75e-4]
        ref = _lti_reference(A, B, C, D, [0.0] * len(A), [0.1], ts)[:, 0]
        got = np.array([_at(r, 'H.y0', t) for t in ts])
        e = _check(be, name, got, ref)
        print('[PASS] %s: TF %s compensator step response: max rel err %.1e' % (be, name, e))
    # free response from x0 in the unscaled controllable canonical form (type III)
    num, den = cases['type III']
    x0 = [1e-3, -2.0, 5e3]
    c = P.Circuit('tfx0')
    _source(c, 0.0)
    c.TF('H', 'v(u)', num, den, x0=x0)
    sim = P.Simulator(c, 1e-4, {}, backend=be)
    r = sim.transient(2e-4, nsamp=4)
    A, B, C, D = _ccf(num, den)
    ts = [0.0, 2.5e-5, 1e-4, 1.75e-4]
    ref = _lti_reference(A, B, C, D, x0, [0.0], ts)[:, 0]
    got = np.array([_at(r, 'H.y0', t) for t in ts])
    e = _check(be, 'tf x0', got, ref)
    print('[PASS] %s: TF free response from x0 (unscaled canonical form): max rel err %.1e' % (be, e))


def algebraic_loops(be):
    # K1 = 3 (v(u) - K2), K2 = 0.5 K1  ->  K1 = 3 v / 2.5
    c = P.Circuit('aloop')
    _source(c, 2.0)
    c.LTI('K1', ['v(u)', 'K2.y0'], [], [], [], [[3.0, -3.0]])
    c.LTI('K2', ['K1.y0'], [], [], [], [[0.5]])
    sim = P.Simulator(c, 1e-3, {}, backend=be)
    r = sim.transient(1e-3, nsamp=2)
    _only(sim, be)
    _check(be, 'static loop', [r.value('K1.y0', 'end'), r.value('K2.y0', 'end')], [2.4, 1.2])
    # unity feedback around an integrator through a summing block: y = v (1 - exp(-k t))
    k = 5e3
    c = P.Circuit('iloop')
    _source(c, 2.0)
    c.LTI('S', ['v(u)', 'I.y0'], [], [], [], [[1.0, -1.0]])
    c.Integrator('I', 'S.y0', gain=k)
    sim = P.Simulator(c, 1e-3, {}, backend=be)
    r = sim.transient(1e-3, nsamp=8)
    ts = np.array([1.25e-4, 5e-4, 8.75e-4])
    _check(be, 'integrator loop', [_at(r, 'I.y0', t) for t in ts], 2.0 * (1 - np.exp(-k * ts)))
    # singular loop: K1 = v + K2, K2 = K1
    c = P.Circuit('sloop')
    _source(c, 2.0)
    c.LTI('K1', ['v(u)', 'K2.y0'], [], [], [], [[1.0, 1.0]])
    c.LTI('K2', ['K1.y0'], [], [], [], [[1.0]])
    sim = P.Simulator(c, 1e-3, {}, backend=be)
    try:
        sim.transient(1e-3)
    except P.SingularConfigError as e:
        assert 'algebraic loop of block outputs' in str(e), (be, str(e))
    else:
        raise AssertionError('singular algebraic loop accepted')
    print('[PASS] %s: algebraic loops (static gains, integrator feedback) exact; singular loop refused' % be)


def capacitor_on_block(be):
    """E1 = I.y0 = k t directly across C1 (no resistance): the loop constraint v_C = x_I contains a block state;
    the reduced row carries -Cx Ddir z, so i_C = C k exactly (a right-hand side 0 would give i_C = 0)."""
    k, Cv = 1e3, 1e-6
    c = P.Circuit('cap')
    _source(c, 1.0)
    c.Integrator('I', 'v(u)', gain=k)
    c.E('E1', 'o', '0', 'I.y0')
    c.C('C1', 'o', '0', Cv, v0=5.0)                          # inconsistent start: v_C jumps to x_I = 0
    sim = P.Simulator(c, 1e-3, {}, backend=be)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        r = sim.transient(1e-3, nsamp=4)
    assert any("capacitor-loop ['C1.v', 'I.x0']" in str(x.message) for x in w), (be, [str(x.message) for x in w])
    assert r.x0[0] == 0.0 and r.x0[1] == 0.0, (be, r.x0)       # C1 jumped to x_I = 0; x_I unchanged
    _only(sim, be)
    ts = np.array([2.5e-4, 5e-4, 7.5e-4])
    _check(be, 'v_C', [_at(r, 'C1.v', t) for t in ts], k * ts)
    _check(be, 'i_C', [_at(r, 'C1.i', t) for t in ts], [Cv * k] * 3)
    _check(be, 'x_I', [_at(r, 'I.x0', t) for t in ts], k * ts)
    # a block-controlled source in parallel with a voltage source: refused
    c = P.Circuit('par')
    _source(c, 1.0)
    c.Integrator('I', 'v(u)', gain=k)
    c.E('E1', 'o', '0', 'I.y0')
    c.V('V2', 'o', '0', 1.0)
    sim = P.Simulator(c, 1e-3, {}, backend=be)
    try:
        sim.transient(1e-3)
    except P.SingularConfigError:
        pass
    else:
        raise AssertionError('E controlled by a block in parallel with a V source accepted')
    print('[PASS] %s: capacitor across a block-controlled source: i_C = C dy/dt exact (D1 c), jump moves only '
          'the capacitor; source || block-controlled source refused' % be)


def neutrality():
    """Cx Ddir = 0 on every reduced configuration of circuits without blocks (Python backend computes the
    reduction the C++ core mirrors): capacitor loops and inductor cut-sets next to stored-charge diodes."""
    _mna.CHECK_D1C[0], _mna.CHECK_D1C[1] = True, 0
    try:
        c = P.Circuit('loops')
        c.V('V1', 'in', '0', 10.0)
        c.SW('S1', 'in', 'a', 0.0, math.inf, gate='g')       # ideal switch: C loop with the source when on
        c.C('C1', 'a', '0', 1e-6, v0=10.0)
        c.C('C2', 'a', '0', 2e-6, v0=10.0)
        c.D('D1', 'a', 'b', 0.6, 0.01, 1e6, tau=1e-6)
        c.L('L1', 'b', 'k', 1e-4)
        c.L('L2', 'k', '0', 2e-4)                            # L1, L2 in series: inductor cut-set at node k
        c.R('R1', 'b', '0', 50.0)
        c.SW('S2', 'b', '0', 1.0, 1e6, gate='h')
        gates = {'g': 1, 'h': [(2e-6, 6e-6)]}
        sim = P.Simulator(c, 1e-5, gates, backend='python')
        sim.transient(5e-5, nsamp=4)
    finally:
        _mna.CHECK_D1C[0] = False
    assert _mna.CHECK_D1C[1] > 0, 'no reduced configuration was checked'
    print('[PASS] neutrality of D1 c: Cx Ddir = 0 on %d reduced constraint sets (C loops, L cut-sets, tau diode)'
          % _mna.CHECK_D1C[1])


def trigger_on_block(be):
    k = 2e3
    c = P.Circuit('trig')
    _source(c, 1.0)
    c.Integrator('I', 'v(u)', gain=k)
    c.V('V2', 'p', '0', 1.0)
    c.SW('S1', 'p', 'q', 1.0, 1e9, gate='g')
    c.R('R2', 'q', '0', 1.0)
    sim = P.Simulator(c, 1e-3, {'g': 0}, backend=be)
    sim.add_trigger('on', 'I.y0', 'g', 1, direction=1, const=-0.7)
    r = sim.transient(1e-3, nsamp=4)
    _only(sim, be)
    t_ev = [ev['t'] for ev in r.events]
    assert len(t_ev) == 1 and abs(t_ev[0] - 0.7 / k) <= 1e-12 * (0.7 / k), (be, t_ev)
    print('[PASS] %s: trigger on a block output at t = 0.7 / k (err %.1e s)' % (be, abs(t_ev[0] - 0.7 / k)))


def periodic_with_block(be):
    """square wave 0 / U (duty D) into y' = wc (u - y): closed-form periodic orbit; the block state is a Newton
    unknown of the shooting"""
    U, D_, T, wc = 10.0, 0.3, 1e-4, 2 * math.pi * 2e3
    c = P.Circuit('pss')
    c.V('V1', 'in', '0', U)
    c.SW('S1', 'in', 'x', 0.0, math.inf, gate='g')
    c.SW('S2', 'x', '0', 0.0, math.inf, gate='h')
    c.R('R1', 'x', '0', 1e3)
    c.TF('H', 'v(x)', [1.0], [1.0 / wc, 1.0])
    sim = P.Simulator(c, T, P.pwm(T, D_, hi='g', lo='h'), backend=be)
    op = sim.steady_state(tol=1e-12)
    _only(sim, be)
    e1, e2 = math.exp(-wc * (1 - D_) * T), math.exp(-wc * T)
    ymin = U * (e1 - e2) / (1 - e2)                          # at t = 0 (start of the on-interval)
    ymax = U + (ymin - U) * math.exp(-wc * D_ * T)
    _check(be, 'pss orbit', [_at(op, 'H.y0', 0.0), _at(op, 'H.y0', D_ * T)], [ymin, ymax], rtol=1e-10)
    _check(be, 'pss avg', [op.avg('H.y0')], [U * D_], rtol=1e-10)
    print('[PASS] %s: periodic steady state with a block state (closed-form orbit, avg = U D)' % be)


def refusals(be):
    c = P.Circuit('sym')
    _source(c, 1.0)
    c.Integrator('I', 'v(u)')
    sim = P.Simulator(c, 1e-3, {}, backend=be)
    try:
        sim.set_symmetry(pairs=[], nodes=[])
    except P.SymmetryError as e:
        assert 'block states' in str(e)
    else:
        raise AssertionError('symmetry with block states accepted')
    # the AC of a block is its transfer function: the integrator 1 / s of the source voltage
    f = np.array([1e2, 1e3, 1e4])
    h = P.ac_analysis(c, f, drive={'Vu': 1.0}).value('I.y0')
    err = np.max(np.abs(h * 2j * np.pi * f - 1.0))
    assert err <= 1e-14, (be, 'ac of a block', err)
    print('[PASS] %s: symmetry refuses blocks; pwlsim.ac gives their transfer function' % be)


def _buck(variant, be):
    from pwlx.control.examples import BuckValues, buck_error_flux  # noqa: F401
    from pwlx.control.compensator import compensate
    from pwlx.control.modulation import voltage_pwm
    from pwlx.control.signals import linear
    q = BuckValues()
    c = P.Circuit('buck-' + variant)
    c.V('line', 'bus', '0', 12.0)
    c.V('reference', 'ref', '0', 5.0)
    c.SW('high', 'bus', 'sw', 0, math.inf, 'hi')
    c.SW('low', 'sw', '0', 0, math.inf, 'lo')
    c.L('power', 'sw', 'out', q.inductance)
    c.C('output', 'out', '0', q.capacitance)
    c.R('load', 'out', '0', 4.0)
    spec = q.compensator
    if variant == 'physical':
        c.E('err', 'e', '0', 'v(ref) - v(out)')          # unloaded sense (E buffer)
        feedback = compensate(c, 'amp', 'e', '0', spec, resistance=q.sense_resistance, integrator_inductance=1e-3)
    else:
        num = _poly(spec.zeros_hz, spec.integral_gain)
        den = np.convolve([1.0, 0.0], _poly(spec.poles_hz))
        c.TF('amp', 'v(ref) - v(out)', num, den)
        feedback = 'amp.y0'
    command = linear((1, feedback), (q.reference_feedforward, 'reference.v'))
    drive = voltage_pwm(c, 'mod', q.period, command, 'hi', complement='lo')
    return drive.simulator(c, q.period, steps=48, tol_event=q.period * 1e-13, backend=be)


def buck_lti_vs_physical(be):
    out = {}
    for variant in ('physical', 'lti'):
        sim = _buck(variant, be)
        op = sim.steady_state(tol=1e-11)
        _only(sim, be)
        _, J, _ = sim.period_map(op.x0, key0=op.key0, jac=True)
        mu = np.linalg.eigvals(J)
        mu = mu[np.argsort(-np.abs(mu))]
        out[variant] = (op.avg('output.v'), op.value('output.v', 'start'), mu[:3])
    (a1, v1, m1), (a2, v2, m2) = out['physical'], out['lti']
    _check(be, 'buck avg', [a2], [a1], rtol=1e-9)
    _check(be, 'buck v(0)', [v2], [v1], rtol=1e-9)
    assert np.max(np.abs(m1 - m2)) <= 1e-8, (be, m1, m2)
    T = 10e-6
    f = abs(np.angle(m2[1])) / (2 * math.pi * T)
    print('[PASS] %s: type-III buck, TF block vs physical compensator: avg %.9f V, v(0) %.9f V, multipliers '
          '%.8f, |%.6f| at %.3f kHz (both realisations equal to 1e-8)'
          % (be, a2, v2, abs(m2[0]), abs(m2[1]), f / 1e3))


def circuit_lists():
    """a circuit has the same attributes empty and filled; its copy has block, carrier and discrete lists of its own"""
    c = P.Circuit('lists')
    fields = set(vars(c))
    assert c.blocks == c.carriers == c.discrete == []
    empty = c.copy()
    _source(c)
    c.Integrator('I', 'v(u)')
    c.Carrier('car', P.Triangle(0.0, 1.0, 1e4))
    c.Clock('clk', 1e-4)
    assert set(vars(c)) == fields, set(vars(c)) ^ fields
    other = c.copy()
    other.Integrator('I2', 'v(u)')
    other.Clock('clk2', 1e-4)
    names = [[e.name for e in part] for part in (c.blocks, c.carriers, c.discrete)]
    assert names == [['I'], ['car'], ['clk']], names
    assert empty.blocks == empty.carriers == empty.discrete == []
    print('[PASS] block, carrier and discrete lists of an empty, a filled and a copied circuit')


def main():
    circuit_lists()
    for be in BACKENDS:
        lti_step(be)
        tf_sine(be)
        tf_compensators(be)
        algebraic_loops(be)
        capacitor_on_block(be)
        trigger_on_block(be)
        periodic_with_block(be)
        refusals(be)
        buck_lti_vs_physical(be)
    neutrality()
    print('ALL BLOCK TESTS PASSED.')


if __name__ == '__main__':
    main()
