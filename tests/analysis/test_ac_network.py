"""pwlsim.ac_analysis from the compiled network: closed forms of controlled sources and blocks, operating points of
switched / segment / mode elements, the refusals, and the state-space realisation of the configuration on each backend.

The AC is one Python analysis over the compiled network that both backends run (the C++ core receives the same
compiled matrices); the backend enters through the operating point, which is found by a run on each backend.
References: closed forms or nodal equations written out by hand here, never the engine's matrices."""
import math
import warnings

import numpy as np
import pwlsim as P

BACKENDS = ('python', 'cpp') if P.cpp_available() else ('python',)
F = np.geomspace(3.0, 3e5, 31)
S = 2j * np.pi * F


def close(name, got, want, rtol=1e-12):
    got, want = np.asarray(got, complex), np.asarray(want, complex)
    err = float(np.max(np.abs(got - want)) / max(np.max(np.abs(want)), 1e-300))
    assert err <= rtol, '%s: relative error %.3e > %.1e' % (name, err, rtol)
    return err


def refused(text, call):
    try:
        call()
    except P.PWLError as exc:
        assert text in str(exc), (text, str(exc))
        return str(exc)
    raise AssertionError('accepted, expected a refusal containing %r' % text)


# ------------------------------------------------------------------------------------------------ closed forms
def test_rc_rlc():
    """RC low pass and a series RLC: 1 / (1 + s R C), I = U / (R + s L + 1 / (s C))"""
    c = P.Circuit()
    c.V('E', 'p', '0', 3.0)
    c.R('R', 'p', 'x', 1e3)
    c.C('C', 'x', '0', 1e-7)
    e1 = close('rc', P.ac_analysis(c, F, drive={'E': 1.0}).v('x'), 1 / (1 + S * 1e-4))
    c = P.Circuit()
    c.V('E', 'p', '0', 0.0)
    c.R('R', 'p', 'a', 5.0)
    c.L('L', 'a', 'b', 1e-3)
    c.C('C', 'b', '0', 1e-6)
    r = P.ac_analysis(c, F, drive={'E': 2 - 1j})
    e2 = close('rlc', r.i('L'), (2 - 1j) / (5 + S * 1e-3 + 1 / (S * 1e-6)))
    print('PASS RC / RLC closed forms: %.1e, %.1e' % (e1, e2))


def test_sallen_key():
    """unity-feedback Sallen-Key low pass with a VCVS of gain K (E, classic SPICE form):
    H = K / (s^2 R1 R2 C1 C2 + s ((R1 + R2) C2 + R1 C1 (1 - K)) + 1)"""
    R1, R2, C1, C2, K = 1e3, 2.2e3, 47e-9, 10e-9, 1.5
    c = P.Circuit()
    c.V('Vi', 'i', '0', 1.0)
    c.R('R1', 'i', 'a', R1)
    c.R('R2', 'a', 'b', R2)
    c.C('C1', 'a', 'o', C1)
    c.C('C2', 'b', '0', C2)
    c.E('K', 'o', '0', ('b', '0', K))
    H = K / (S**2 * R1 * R2 * C1 * C2 + S * ((R1 + R2) * C2 + R1 * C1 * (1 - K)) + 1)
    err = close('sallen-key', P.ac_analysis(c, F, drive={'Vi': 1.0}).v('o'), H)
    print('PASS Sallen-Key with a VCVS: %.1e' % err)


def mfb(A):
    R1, R2, R3, C1, C2 = 10e3, 22e3, 4.7e3, 22e-9, 1e-9
    c = P.Circuit()
    c.V('Vi', 'i', '0', 0.0)
    c.R('R1', 'i', 'x', R1)
    c.R('R2', 'x', 'o', R2)
    c.C('C1', 'x', '0', C1)
    c.R('R3', 'x', 'n', R3)
    c.C('C2', 'n', 'o', C2)
    c.E('A', 'o', '0', {'v(n)': -A})
    return c, (R1, R2, R3, C1, C2)


def test_mfb_finite_gain():
    """multiple-feedback low pass around an opamp of finite gain A (E: v(o) = -A v(n)); reference: the nodal
    equations of x and n with v(o) = -A v(n), solved per frequency; A -> 1e12 approaches the ideal
    -R2/R1 / (s^2 R2 R3 C1 C2 + s C2 (R2 + R3 + R2 R3 / R1) + 1)"""
    worst = 0.0
    for A in (1e2, 1e5, 1e12):
        c, (R1, R2, R3, C1, C2) = mfb(A)
        got = P.ac_analysis(c, F, drive={'Vi': 1.0}).v('o')
        want = []
        for s in S:
            # KCL x: (vx - 1)/R1 + (vx - vo)/R2 + s C1 vx + (vx - vn)/R3 = 0;  KCL n: (vn - vx)/R3 + s C2 (vn - vo) = 0
            M = np.array([[1 / R1 + 1 / R2 + s * C1 + 1 / R3, -1 / R3 + A / R2],
                          [-1 / R3, 1 / R3 + s * C2 * (1 + A)]])
            vx, vn = np.linalg.solve(M, [1 / R1, 0.0])
            want.append(-A * vn)
        worst = max(worst, close('mfb A=%g' % A, got, want, 1e-11))
    ideal = -(R2 / R1) / (S**2 * R2 * R3 * C1 * C2 + S * C2 * (R2 + R3 + R2 * R3 / R1) + 1)
    close('mfb ideal limit', got, ideal, 1e-10)
    print('PASS multiple-feedback filter, finite-gain opamp: %.1e' % worst)


def test_gyrator():
    """gyrator of two G sources (i1 = g v2 into port 1, i2 = -g v1) loaded by C || R: port 1 is the inductor
    C / g^2 in series with 1 / (g^2 R): Z = (s C + 1/R) / g^2"""
    g, C, R = 2e-3, 1e-7, 5e4
    c = P.Circuit()
    c.I('J', '0', 'p', 0.0)
    c.G('G1', 'p', '0', {'v(q)': g})
    c.G('G2', 'q', '0', {'v(p)': -g})
    c.C('C', 'q', '0', C)
    c.R('R', 'q', '0', R)
    r = P.ac_analysis(c, F, drive={'J': 1.0})
    err = close('gyrator', r.v('p'), (S * C + 1 / R) / g**2)
    close('gyrator port current', r.i('G1'), g * r.v('q'))
    print('PASS gyrator: %.1e' % err)


def test_coupled_leakage():
    """coupled inductors with leakage (k = 0.93) and a resistive load, also driven through F / H readouts of the
    primary current: Zin = R1 + s L1 - (s M)^2 / (R2 + s L2)"""
    L1, L2, R1, R2, k = 1e-3, 4e-3, 0.5, 30.0, 0.93
    M = k * math.sqrt(L1 * L2)
    c = P.Circuit()
    c.V('E', 'p', '0', 0.0)
    c.R('R1', 'p', 'a', R1)
    c.L('L1', 'a', '0', L1)
    c.L('L2', 'b', '0', L2)
    c.R('R2', 'b', '0', R2)
    c.K('K', ['L1', 'L2'], [[L1, M], [M, L2]])
    c.H('Hs', 'h', '0', 'L1', 7.0)
    c.R('Rh', 'h', '0', 1.0)
    c.F('Fs', '0', 'f', 'L1', 0.5)
    c.R('Rf', 'f', '0', 2.0)
    r = P.ac_analysis(c, F, drive={'E': 1.0})
    zin = R1 + S * L1 - (S * M)**2 / (R2 + S * L2)
    err = close('coupled zin', r.zin('E'), zin)
    close('H readout', r.v('h'), 7.0 / zin)
    close('F readout', r.v('f'), 2.0 * 0.5 / zin)
    print('PASS coupled inductors with leakage, F / H readouts: %.1e' % err)


def test_type3_compensator():
    """type-3 compensator block (pwlx.control.compensator_block, a Circuit.LTI readout) on an error voltage:
    H = Ki / s (1 + s/wz1)(1 + s/wz2) / ((1 + s/wp1)(1 + s/wp2)); also read through an E source into a load"""
    from pwlx.control.compensator import Compensator, compensator_block
    spec = Compensator(2.5e3, (300.0, 1.2e3), (9e3, 40e3))
    c = P.Circuit()
    c.V('Ve', 'e', '0', 0.0)
    c.R('Re', 'e', '0', 1e3)
    out = compensator_block(c, 'comp', 'v(e)', spec)
    c.E('Eo', 'o', '0', {out: 1.0})
    c.R('Ro', 'o', '0', 10.0)
    z = [2 * np.pi * f for f in spec.zeros_hz]
    p = [2 * np.pi * f for f in spec.poles_hz]
    H = spec.integral_gain / S * (1 + S / z[0]) * (1 + S / z[1]) / ((1 + S / p[0]) * (1 + S / p[1]))
    r = P.ac_analysis(c, F, drive={'Ve': 1.0})
    err = close('type-3 block', r.value(out), H)
    close('type-3 through E', r.v('o'), H)
    print('PASS type-3 compensator block: %.1e' % err)


def test_lti_loop():
    """a PI block (Circuit.LTI) in a loop around an RC plant driven by an E source: closed loop
    T = C P / (1 + C P), C = kp + ki / s, P = 1 / (1 + s R C); the error is the block input 'v(r) - v(o)'"""
    kp, ki, R, Cc = 0.8, 3e3, 1e3, 1e-6
    c = P.Circuit()
    c.V('Vr', 'r', '0', 1.0)
    c.R('Rr', 'r', '0', 1e3)
    c.LTI('PI', ['v(r) - v(o)'], [[0.0]], [[ki]], [[1.0]], [[kp]])
    c.E('Eu', 'u', '0', {'PI.y0': 1.0})
    c.R('R', 'u', 'o', R)
    c.C('C', 'o', '0', Cc)
    Cs = kp + ki / S
    Pl = 1 / (1 + S * R * Cc)
    r = P.ac_analysis(c, F, drive={'Vr': 1.0})
    err = close('lti loop', r.v('o'), Cs * Pl / (1 + Cs * Pl))
    close('lti loop state', r.state('PI.x0'), ki / S * (1 - Cs * Pl / (1 + Cs * Pl)))
    print('PASS LTI block in a loop: %.1e' % err)


def test_ideal_transformer_and_loops():
    """ideal transformer (floating primary driven by a node-pair source): v2 = n v1, Zin = R / n^2; a capacitor
    across a driven source carries j w C U (improper response: a row of the pencil); two series capacitors across the
    source divide C1 / (C1 + C2) down to f = 0 (the limit of the conserved node charge)"""
    n, R = -2.25, 3.4
    c = P.Circuit()
    c.XF('X', [('a', 'b', 1.0), ('c', 'd', n)])
    c.R('load', 'c', 'd', R)
    c.R('ref', 'd', '0', 1e9)
    r = P.ac_analysis(c, F, drive={('a', 'b'): 1 - 0.6j})
    assert r.floating == [['a', 'b']], r.floating
    e1 = close('xf ratio', r.value('X.w1.v'), np.full(len(F), n * (1 - 0.6j)))
    close('xf zin', r.zin('Vac0'), np.full(len(F), R / n**2))
    c = P.Circuit()
    c.V('E', 'a', '0', 0.0)
    c.C('C', 'a', '0', 2e-6)
    c.C('C1', 'a', 'b', 1e-6)
    c.C('C2', 'b', '0', 3e-6)
    f = np.r_[0.0, F]
    r = P.ac_analysis(c, f, drive={'E': 1.0})
    e2 = close('capacitor across the source', r.i('C'), 2j * np.pi * f * 2e-6)
    close('capacitive divider down to f = 0', r.v('b'), np.full(len(f), 0.25))
    print('PASS ideal transformer, capacitor loop, f = 0 limit: %.1e, %.1e' % (e1, e2))


def test_refusals():
    """unbalanced current into a floating node, a pole at f = 0 that the drive excites (inductor across a source,
    integrator block), a loop of two different voltage sources, a sampled block"""
    c = P.Circuit()
    c.I('I', '0', 'x', 0.0)
    c.R('R', 'y', '0', 1.0)
    c.I('J', '0', 'y', 0.0)
    refused('unbalanced current injection into floating node group', lambda: P.ac_analysis(c, F, drive={'I': 1.0}))
    c = P.Circuit()
    c.V('E', 'a', '0', 0.0)
    c.L('L', 'a', '0', 1e-3)
    refused('f = 0 is a pole', lambda: P.ac_analysis(c, [0.0, 1.0], drive={'E': 1.0}))
    close('inductor at f > 0', P.ac_analysis(c, F, drive={'E': 1.0}).i('L'), 1 / (S * 1e-3))
    c = P.Circuit()
    c.V('E', 'a', '0', 0.0)
    c.R('R', 'a', '0', 1.0)
    c.Integrator('I1', 'v(a)', 2.0)
    refused('f = 0 is a pole', lambda: P.ac_analysis(c, [0.0], drive={'E': 1.0}))
    c = P.Circuit()
    c.V('E1', 'a', '0', 0.0)
    c.V('E2', 'a', '0', 0.0)
    refused('singular system', lambda: P.ac_analysis(c, F, drive={'E1': 1.0}))
    c = P.Circuit()
    c.V('E', 'a', '0', 0.0)
    c.R('R', 'a', '0', 1.0)
    c.Clock('clk', 1e-3)
    c.ZOH('h', 'v(a)', 'clk')
    refused('sampled blocks', lambda: P.ac_analysis(c, F, drive={'E': 1.0}))
    print('PASS refusals: floating injection, poles at f = 0, voltage-source loop, sampled block')


# ------------------------------------------------------------------------------------------------ configurations
def test_mode_blocks_and_keys():
    """clamped integrator: free gain / s (x0 inside the limits), held 0 (x0 at a limit or key mode 1); rate limiter:
    tracking 1, slewing 0 (key); a PWLMap in a named segment: its slope"""
    c = P.Circuit()
    c.V('E', 'a', '0', 0.0)
    c.R('R', 'a', '0', 1.0)
    c.Integrator('I1', 'v(a)', 3.0, x0=0.2, lower=-1.0, upper=1.0)
    c.RateLimiter('RL', 'v(a)', 1e3, 2e3)
    r = P.ac_analysis(c, F, drive={'E': 1.0})
    close('free integrator', r.value('I1.y0'), 3.0 / S)
    close('tracking rate limiter', r.value('RL.y0'), np.ones(len(F)))
    assert 'I1:free' in r.configuration and 'RL:tracking' in r.configuration, r.configuration
    r = P.ac_analysis(c, F, drive={'E': 1.0}, key=(1, 2))
    close('held integrator', r.value('I1.y0'), np.zeros(len(F)), 0.0)
    close('slewing rate limiter', r.value('RL.y0'), np.zeros(len(F)), 0.0)
    c = P.Circuit()
    c.V('E', 'a', '0', 0.0)
    c.R('R', 'a', '0', 1.0)
    c.PWLMap('M', 'v(a)', [-1.0, 0.0, 0.5, 1.0], [-3.0, 0.0, 1.0, 1.25])
    sim = P.Simulator(c, 1e-3)
    for x, slope in ((-0.4, 3.0), (0.3, 2.0), (0.8, 0.5)):
        c.set('E', x)
        key = sim.consistent_key(np.r_[np.zeros(sim.net.n), sim.source_vector()], (0,) * sim.net.nkey)
        close('PWLMap slope at %g' % x, P.ac_analysis(c, F, drive={'E': 1.0}, key=key).value('M.y0'),
              np.full(len(F), slope))
    # flux-defined inductor at i0 = 1.5 A: the incremental inductance of its segment (1 H), in parallel with R
    c = P.Circuit()
    c.I('J', '0', 'p', 0.0)
    c.R('R', 'p', '0', 3.0)
    c.LQ('Lq', 'p', '0', [-2.0, -1.0, 0.0, 1.0, 2.0], [-3.0, -2.5, 0.0, 2.5, 3.5], i0=1.5)
    sim = P.Simulator(c, 1e-3)
    key = sim.consistent_key(np.r_[sim.net.x0_default, sim.source_vector()], (0,) * sim.net.nkey)
    fl = np.geomspace(0.01, 10.0, 7)
    sl = 2j * np.pi * fl
    close('LQ incremental inductance', P.ac_analysis(c, fl, drive={'J': 1.0}, key=key).v('p'), 3.0 * sl / (3.0 + sl))
    print('PASS mode blocks (free / held, tracking / slewing), PWLMap and LQ segments by key')


def op_circuit():
    """a conducting diode, a closed switch, an E source, a TF block and an LC filter"""
    c = P.Circuit()
    c.V('Vin', 'in', '0', 5.0)
    c.D('D1', 'in', 'a', vf=0.7, ron=0.1, roff=1e9)
    c.R('Ra', 'a', '0', 100.0)
    c.R('R1', 'a', 'b', 10.0)
    c.L('L1', 'b', 'o', 1e-3)
    c.C('C1', 'o', '0', 10e-6)
    c.R('Rl', 'o', '0', 20.0)
    c.SW('S1', 'o', 'x', 1.0, 1e9, gate='g')
    c.R('Rx', 'x', '0', 50.0)
    c.E('E1', 'e', '0', ('o', '0', 2.0))
    c.R('Re', 'e', '0', 1e3)
    c.TF('T', 'v(o)', [1.0], [1e-4, 1.0])
    c.E('E2', 't', '0', {'T.y0': 1.0})
    c.R('Rt', 't', '0', 1e3)
    return c


def test_operating_point_both_backends():
    """DC operating point found by a run on each backend (diode on, switch on): AC at that configuration equals
    the backend's own state-space realisation C (sI - A)^-1 B + D of the configuration; nodal closed form of the
    output: v(o) / v(in) = Va Z / Zb, Va = (1/Rd) / (1/Rd + 1/Ra + 1/Zb), Zb = R1 + s L1 + Z,
    Z = 1 / (s C1 + 1/Rl + 1/(1 + Rx)), Rd = ron"""
    worst = 0.0
    keys = []
    for be in BACKENDS:
        c = op_circuit()
        sim = P.Simulator(c, 1e-3, {'g': 1}, backend=be)
        res = sim.steady_state(nsamp=2)
        keys.append(tuple(res.final_key))
        r = P.ac_analysis(c, F, drive={'Vin': 1.0}, operating_point=res)
        assert 'D1' in r.configuration.split('diodes on:')[1], r.configuration
        Z = 1 / (S * 10e-6 + 1 / 20.0 + 1 / 51.0)
        Zb = 10.0 + S * 1e-3 + Z
        Ho = (1 / 0.1) / (1 / 0.1 + 1 / 100.0 + 1 / Zb) * Z / Zb
        worst = max(worst, close('op point v(o) [%s]' % be, r.v('o'), Ho))
        close('op point E1 [%s]' % be, r.v('e'), 2 * Ho)
        close('op point TF readout [%s]' % be, r.v('t'), Ho / (1 + S * 1e-4))
        view = res.piece_configuration(res.pieces[-1])
        n = len(view.A)
        u = sim.net.ui['Vin']
        for out in ('v(o)', 'v(t)', 'L1.i', 'C1.i'):
            coef, _ = res.output_coefficients(out)
            row = coef @ view.Y
            Hs = np.array([row[:n] @ np.linalg.solve(s * np.eye(n) - view.A, view.M[:n, n + u]) + row[n + u]
                           for s in S])
            worst = max(worst, close('state space %s [%s]' % (out, be), r.value(out), Hs, 1e-11))
    assert len(set(keys)) == 1, keys
    print('PASS operating point on %s: AC = state-space realisation, closed form: %.1e' % ('/'.join(BACKENDS), worst))


def test_options():
    """replace / states / bias / node-pair drive keep their meaning; a driven replaced source is refused"""
    c = P.Circuit()
    c.V('E', 'p', '0', 0.0)
    c.D('D', 'p', 'x', vf=0.5, ron=2.0, roff=1e6)
    c.CQ('Q', 'x', '0', [(-1.0, -2e-6), (0.0, 0.0), (1.0, 1e-6), (2.0, 1.5e-6)])
    c.R('R', 'x', '0', 100.0)
    r = P.ac_analysis(c, F, drive={'E': 1.0}, states={'D': 'on'}, bias={'Q': 0.5})
    close('states and bias', r.v('x'), 1 / (1 + 2.0 * (1 / 100.0 + S * 1e-6)))
    r = P.ac_analysis(c, F, drive={'E': 1.0}, states={'D': 1}, bias={'Q': 0.0})
    close('bias at a breakpoint: mean slope', r.v('x'), 1 / (1 + 2.0 * (1 / 100.0 + S * 1.5e-6)))
    r = P.ac_analysis(c, F, drive={'E': 1.0}, replace={'D': 4.0, 'Q': ('C', 2e-6)})
    close('replace', r.v('x'), 1 / (1 + 4.0 * (1 / 100.0 + S * 2e-6)))
    refused('replaced', lambda: P.ac_analysis(c, F, drive={'E': 1.0}, replace={'E': 'short'}))
    print('PASS options: states, bias (breakpoint mean), replace, refusals')


TESTS = [test_rc_rlc, test_sallen_key, test_mfb_finite_gain, test_gyrator, test_coupled_leakage,
         test_type3_compensator, test_lti_loop, test_ideal_transformer_and_loops, test_refusals,
         test_mode_blocks_and_keys, test_operating_point_both_backends, test_options]


def run_all():
    failed = 0
    for t in TESTS:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('error', RuntimeWarning)
                t()
        except Exception as exc:
            failed += 1
            print('FAIL %s: %s: %s' % (t.__name__, type(exc).__name__, exc))
    print('%d passed, %d failed' % (len(TESTS) - failed, failed))
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(run_all())
