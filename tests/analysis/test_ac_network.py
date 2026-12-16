"""pwlsim.ac_analysis from the compiled network: closed forms of controlled sources and blocks, operating points of
switched / segment / mode elements, the refusals, and the state-space realisation of the configuration on each backend.

The AC is one Python analysis over the compiled network that both backends run (the C++ core receives the same
compiled matrices); the backend enters through the operating point, which is found by a run on each backend.
References: closed forms or nodal equations written out by hand here, never the engine's matrices."""
from tests.support import bars
from tests.support.numeric import available_backends, finite_max
import math
import warnings

import numpy as np
import pwlsim as P

BACKENDS = available_backends()
F = np.geomspace(3.0, 3e5, 31)
S = 2j * np.pi * F


def close(name, got, want, rtol=1e-12):
    got, want = np.asarray(got, complex), np.asarray(want, complex)
    err = float(np.max(np.abs(got - want)) / finite_max(np.max(np.abs(want)), 1e-300))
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
        worst = finite_max(worst, close('mfb A=%g' % A, got, want, 1e-11))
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


def test_poles_and_scales():
    """an undamped pole exactly at a requested frequency is refused (singular to working precision), 1e-9 beside it
    the closed form 1 / (j (w L - 1 / (w C))); a parallel tank of Q = 1e6 at its resonance: v = R I to Q eps (the
    rounding of the stored element values moves the resonance by that much); series capacitors with bleeders of
    1e9 .. 1e18 Ohm: the resistive ratio at f = 0 and the closed form above (no decision depends on the units); the
    same divider without bleeders keeps C1 / (C1 + C2) at 1e-15 Hz and at f = 0"""
    import mpmath as mp
    mp.mp.dps = 50
    c = P.Circuit()
    c.V('E', 'a', '0', 0.0)
    c.L('L', 'a', 'b', 1e-3)
    c.C('C', 'b', '0', 1e-6)
    f0 = 1 / (2 * math.pi * math.sqrt(1e-9))
    refused('singular system', lambda: P.ac_analysis(c, [f0], drive={'E': 1.0}))
    fd = f0 * (1 + 1e-9)
    want = 1 / mp.mpc(0, 2 * mp.pi * fd * mp.mpf(1e-3) - 1 / (2 * mp.pi * fd * mp.mpf(1e-6)))
    e1 = close('beside the pole', P.ac_analysis(c, [fd], drive={'E': 1.0}).i('L'), [complex(want)], 1e-6)
    R, L, C = 1e6 * math.sqrt(1e-6 / 1e-9), 1e-6, 1e-9
    c = P.Circuit()
    c.I('J', '0', 'p', 0.0)
    c.R('R', 'p', '0', R)
    c.L('L', 'p', '0', L)
    c.C('C', 'p', '0', C)
    w = 1 / math.sqrt(L * C)
    want = 1 / (1 / mp.mpf(R) + mp.mpc(0, mp.mpf(w) * mp.mpf(C) - 1 / (mp.mpf(w) * mp.mpf(L))))
    e2 = close('tank at resonance', P.ac_analysis(c, [w / (2 * math.pi)], drive={'J': 1.0}).v('p'), [complex(want)],
               1e7 * np.finfo(float).eps)
    worst = 0.0
    for Rb in (1e9, 1e12, 1e15, 1e18):
        c = P.Circuit()
        c.V('E', 'a', '0', 0.0)
        c.C('C1', 'a', 'b', 1e-6)
        c.C('C2', 'b', '0', 3e-6)
        c.R('R1', 'a', 'b', Rb)
        c.R('R2', 'b', '0', Rb)
        f = np.array([0.0, 1 / (2 * math.pi * Rb * 4e-6), 1.0, 1e3])
        s = 2j * np.pi * f
        worst = finite_max(worst, close('bleeders %g' % Rb, P.ac_analysis(c, f, drive={'E': 1.0}).v('b'),
                                 (1 / Rb + s * 1e-6) / (2 / Rb + s * 4e-6), 1e-14))
    c = P.Circuit()
    c.V('E', 'a', '0', 0.0)
    c.C('C1', 'a', 'b', 1e-6)
    c.C('C2', 'b', '0', 3e-6)
    close('divider near f = 0', P.ac_analysis(c, [0.0, 1e-15, 1e-9], drive={'E': 1.0}).v('b'), [0.25] * 3)
    print('PASS poles and scales: pole refused; beside it %.1e, Q = 1e6 tank %.1e, bleeders %.1e' % (e1, e2, worst))


def test_element_paths():
    """a single VCCS into a resistor (signed): v(o) = -g R v(a); a three-winding transformer 1 : 2 : -3 with loads,
    the winding currents from the ampere-turn balance; a switch off (roff) in a divider; a conducting diode with
    stored charge: q = i tau / (1 + s tau); three coupled windings at k = 1 - 1e-9 (impedance matrix R + s L solved
    per frequency); an inductor in series with a current source (a cut-set: v = s (L1 + L2) I); a time-varying source
    driven at its offset; a floating primary at f = 0"""
    worst = 0.0
    c = P.Circuit()
    c.V('E', 'a', '0', 0.0)
    c.R('Ra', 'a', '0', 1.0)
    c.G('G1', 'o', '0', ('a', '0', 3e-3))
    c.R('Ro', 'o', '0', 2e3)
    worst = finite_max(worst, close('vccs', P.ac_analysis(c, F, drive={'E': 1.0}).v('o'), np.full(len(F), -6.0)))
    c = P.Circuit()
    c.V('E', 'a', '0', 0.0)
    c.XF('X', [('a', '0', 1.0), ('c', '0', 2.0), ('d', '0', -3.0)])
    c.R('Rc', 'c', '0', 4.0)
    c.R('Rd', 'd', '0', 9.0)
    r = P.ac_analysis(c, [1.0], drive={'E': 1.0})
    ic, idd = -2.0 / 4.0, 3.0 / 9.0                      # winding currents into their first node
    worst = finite_max(worst, close('xf w1', r.value('X.w1.i'), [ic]), close('xf w2', r.value('X.w2.i'), [idd]),
                close('xf w0', r.value('X.w0.i'), [-(2.0 * ic - 3.0 * idd)]), close('xf v2', r.v('d'), [-3.0]))
    c = P.Circuit()
    c.V('E', 'a', '0', 0.0)
    c.SW('S', 'a', 'o', 1.0, 3e3)
    c.R('Ro', 'o', '0', 1e3)
    worst = finite_max(worst, close('switch off', P.ac_analysis(c, F, drive={'E': 1.0}).v('o'), np.full(len(F), 0.25)))
    tau = 1e-4
    c = P.Circuit()
    c.V('E', 'a', '0', 0.0)
    c.D('D', 'a', 'o', vf=0.6, ron=0.5, roff=1e9, tau=tau)
    c.R('Ro', 'o', '0', 9.5)
    r = P.ac_analysis(c, F, drive={'E': 1.0}, states={'D': 1})
    worst = finite_max(worst, close('diode charge', r.state('D.q'), 0.1 * tau / (1 + S * tau)))
    k = 1 - 1e-9
    Ls = np.array([1e-3, 2e-3, 0.5e-3])
    Lm = np.sqrt(np.outer(Ls, Ls)) * np.where(np.eye(3) > 0, 1.0, k)
    c = P.Circuit()
    c.V('E', 'a', '0', 0.0)
    for j, (n1, rl) in enumerate((('a', 0.0), ('b', 7.0), ('c', 3.0))):
        c.L('L%d' % j, n1, '0', Ls[j])
        if rl:
            c.R('R%d' % j, n1, '0', rl)
    c.K('K', ['L0', 'L1', 'L2'], Lm)
    r = P.ac_analysis(c, F, drive={'E': 1.0})
    want = []
    for s in S:
        # winding currents i (into the first node): v = s Lm i; v1 = -7 i1, v2 = -3 i2, v0 = 1
        M = s * Lm + np.diag([0.0, 7.0, 3.0])
        want.append(np.linalg.solve(M, [1.0, 0.0, 0.0])[1])
    worst = finite_max(worst, close('three windings k -> 1', r.i('L1'), want, 1e-6))
    c = P.Circuit()
    c.I('J', '0', 'a', 0.0)
    c.L('L1', 'a', 'b', 1e-3)
    c.L('L2', 'b', '0', 3e-3)
    worst = finite_max(worst, close('inductor cut-set', P.ac_analysis(c, F, drive={'J': 1.0}).v('a'), S * 4e-3))
    c = P.Circuit()
    c.V('E', 'a', '0', P.Sine(2.0, 50.0))
    c.R('R', 'a', 'o', 1e3)
    c.C('C', 'o', '0', 1e-7)
    worst = finite_max(worst, close('time-varying source', P.ac_analysis(c, F, drive={'E': 1.0}).v('o'), 1 / (1 + S * 1e-4)))
    c = P.Circuit()
    c.XF('X', [('a', 'b', 1.0), ('c', '0', 4.0)])
    c.R('Rl', 'c', '0', 8.0)
    r = P.ac_analysis(c, [0.0, 1.0], drive={('a', 'b'): 1.0})
    worst = finite_max(worst, close('floating primary at f = 0', r.zin('Vac0'), [0.5, 0.5]))
    print('PASS element paths (VCCS, 3-winding XF, switch off, diode charge, k -> 1, cut-set, source law, floating '
          'at f = 0): %.1e' % worst)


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
        worst = finite_max(worst, close('op point v(o) [%s]' % be, r.v('o'), Ho))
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
            worst = finite_max(worst, close('state space %s [%s]' % (out, be), r.value(out), Hs, 1e-11))
    assert len(set(keys)) == 1, keys
    print('PASS operating point on %s: AC = state-space realisation, closed form: %.1e' % ('/'.join(BACKENDS), worst))


def test_operating_point_definition():
    """on each backend: a switching orbit's Result is no operating point (refused by name); a CQ resting on a
    breakpoint at a DC operating point takes the mean of the two slopes, as with bias= at that voltage; a rate limiter
    tracking its own output (a loop of gain 1) is refused with the transient's reason"""
    for be in BACKENDS:
        c = P.Circuit()
        c.V('Vin', 'in', '0', 10.0)
        c.SW('S', 'in', 'x', 0.01, 1e6, gate='g')
        c.D('D', '0', 'x', vf=0.5, ron=0.01, roff=1e6)
        c.L('L', 'x', 'o', 1e-4)
        c.C('C', 'o', '0', 1e-5)
        c.R('R', 'o', '0', 5.0)
        orbit = P.Simulator(c, 1e-5, P.pwm(1e-5, 0.4, hi='g', lo=None), backend=be).steady_state(nsamp=4)
        refused('switching orbit', lambda: P.ac_analysis(c, [1e3], drive={'Vin': 1.0}, operating_point=orbit))
        c = P.Circuit()
        c.V('E', 'p', '0', 0.0)
        c.R('R', 'p', 'x', 2.0)
        c.CQ('Q', 'x', '0', [(-1.0, -2e-6), (0.0, 0.0), (1.0, 1e-6), (2.0, 1.5e-6)])
        dc = P.Simulator(c, 1e-3, backend=be).steady_state(nsamp=2)
        want = 1 / (1 + S * 2.0 * 1.5e-6)
        close('CQ on a breakpoint [%s]' % be, P.ac_analysis(c, F, drive={'E': 1.0}, operating_point=dc).v('x'), want)
        close('CQ bias on a breakpoint', P.ac_analysis(c, F, drive={'E': 1.0}, bias={'Q': 0.0}).v('x'), want)
    c = P.Circuit()
    c.V('E', 'a', '0', 0.0)
    c.R('R', 'a', '0', 1.0)
    c.RateLimiter('RL', 'RL.y0 + 0*v(a)', 1e3, 1e3)
    refused('loop of gain 1', lambda: P.ac_analysis(c, [1.0], drive={'E': 1.0}))
    print('PASS operating point definition on %s: orbit refused, CQ breakpoint mean, tracking loop named'
          % '/'.join(BACKENDS))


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


def test_runs_unaffected():
    """on each backend: a transient and a steady state of a Simulator, repeated, then after a structural change of its
    circuit, give the same results (within bars.TOOL_RESOLUTION of their scale) and the same work counts with AC calls on the circuit between them
    as without"""
    def buck():
        c = P.Circuit()
        c.V('Vin', 'in', '0', 12.0)
        c.SW('S', 'in', 'x', 0.01, 1e6, gate='g')
        c.D('D', '0', 'x', vf=0.5, ron=0.01, roff=1e6)
        c.L('L', 'x', 'o', 1e-4)
        c.C('C', 'o', '0', 1e-5)
        c.R('R', 'o', '0', 5.0)
        return c

    def runs(sim):
        counts = []
        out = []
        for run in (lambda: sim.transient(2e-4, nsamp=20), lambda: sim.steady_state(nsamp=8)):
            before = {k: sim.stats.get(k, 0) for k in ('n_runs', 'n_events', 'n_alg', 'n_dyn')}
            r = run()
            counts.append({k: sim.stats.get(k, 0) - v for k, v in before.items()})
            out.append(np.r_[r.x1, r.avg('v(o)'), r.avg('L.i'), len(r.events)])
        return out, counts

    T = 1e-5
    gates = P.pwm(T, 0.4, hi='g', lo=None)
    for be in BACKENDS:
        seq = []
        for with_ac in (True, False):
            c = buck()
            sim = P.Simulator(c, T, gates, backend=be)
            got = [runs(sim)]
            if with_ac:
                P.ac_analysis(c, F, drive={'Vin': 1.0}, states={'S': 1})
                P.ac_analysis(c, F, drive={'Vin': 1.0}, states={'D': 1})
            got.append(runs(sim))
            c.set('R', 3.0)                  # a structural change between AC calls
            if with_ac:
                P.ac_analysis(c, F, drive={'Vin': 1.0}, states={'S': 1})
            got.append(runs(sim))
            if with_ac:
                P.ac_analysis(c, F, drive={'Vin': 1.0})
            got.append(runs(sim))
            seq.append(got)
        for k, ((va, ca), (vb, cb)) in enumerate(zip(*seq)):
            # event counts (last entry) and work counts are discrete and exact; states and averages of two
            # simulators within bars.TOOL_RESOLUTION of their scale (tests/support/bars.py)
            assert all(a[-1] == b[-1] and bars.agree(a[:-1], b[:-1]) for a, b in zip(va, vb)), (be, k, va, vb)
            assert ca == cb, (be, k, ca, cb)
    print('PASS transient / steady state unaffected by AC calls on %s (results within the tool resolution, '
          'work counts)' % '/'.join(BACKENDS))


def test_both_forms():
    """the closed forms, refusals, poles, scales and element paths with every pencil factorised by the dense form and
    again by the sparse form (the size rule pwlsim.ac.DENSE_UNKNOWNS picks one of them per configuration)"""
    import pwlsim.ac as AC
    rule = AC.DENSE_UNKNOWNS
    try:
        for size, name in ((10 ** 9, 'dense'), (-1, 'sparse')):
            AC.DENSE_UNKNOWNS = size
            AC._NETWORKS.clear()
            for t in (test_rc_rlc, test_sallen_key, test_mfb_finite_gain, test_coupled_leakage, test_lti_loop,
                      test_ideal_transformer_and_loops, test_refusals, test_poles_and_scales, test_element_paths):
                t()
            print('PASS the same tests with the %s form' % name)
    finally:
        AC.DENSE_UNKNOWNS = rule
        AC._NETWORKS.clear()


TESTS = [test_rc_rlc, test_sallen_key, test_mfb_finite_gain, test_gyrator, test_coupled_leakage,
         test_type3_compensator, test_lti_loop, test_ideal_transformer_and_loops, test_refusals,
         test_poles_and_scales, test_element_paths, test_mode_blocks_and_keys, test_operating_point_both_backends,
         test_operating_point_definition, test_options, test_both_forms, test_runs_unaffected]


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
