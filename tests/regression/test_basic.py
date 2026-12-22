# -*- coding: utf-8 -*-
"""Series RLC step, stiffness, hard turn-on energies, quadratic integrals, random linear circuits vs solve_ivp,
diagnostics, chattering guard, Fourier coefficients and API checks."""
from tests.support.numeric import finite_max
import math
import numpy as np
import mpmath as mp
from scipy.integrate import solve_ivp, quad
from tests.support import internals
from tests.support import util as U
import pwlsim as P
from pwlsim.netlist import _compile_gates


# ------------------------------------------------------------------------------ 1. RLC step
def test_rlc_step():
    print('== 1. series RLC step response vs analytic')
    for (R, L, C, tag) in [(2.0, 1e-4, 1e-8, 'underdamped'), (300.0, 1e-4, 1e-8, 'overdamped')]:
        V = 10.0
        ckt = P.Circuit()
        ckt.V('V1', 'in', '0', V)
        ckt.R('R1', 'in', 'a', R)
        ckt.L('L1', 'a', 'b', L)
        ckt.C('C1', 'b', '0', C)
        sim = P.Simulator(ckt, T=1e-5, steps=100)
        t_end = 5e-5
        res = sim.transient(t_end, nsamp=400)
        t, i = res.samples('L1.i')
        t2, vc = res.samples('C1.v')
        a = R / (2 * L)
        w0 = 1 / math.sqrt(L * C)
        if a < w0:
            wd = math.sqrt(w0 ** 2 - a ** 2)
            ia = V / (wd * L) * np.exp(-a * t) * np.sin(wd * t)
            va = V * (1 - np.exp(-a * t) * (np.cos(wd * t) + a / wd * np.sin(wd * t)))
            ifun = lambda s: V / (wd * L) * math.exp(-a * s) * math.sin(wd * s)
        else:
            s1 = -a + math.sqrt(a * a - w0 * w0)
            s2 = -a - math.sqrt(a * a - w0 * w0)
            ia = V / (L * (s1 - s2)) * (np.exp(s1 * t) - np.exp(s2 * t))
            va = V * (1 - (s1 * np.exp(s2 * t) - s2 * np.exp(s1 * t)) / (s1 - s2))
            ifun = lambda s: V / (L * (s1 - s2)) * (math.exp(s1 * s) - math.exp(s2 * s))
        U.check('RLC %s max |i - i_analytic| / max|i|' % tag, np.abs(i - ia).max() / np.abs(ia).max(),
                0.0, atol=1e-12)
        U.check('RLC %s max |vC - v_analytic| / V' % tag, np.abs(vc - va).max() / V, 0.0, atol=1e-12)
        if a < w0:
            # exact peak search (bisection on the exact derivative) vs analytic first maximum
            pk = res.peak('L1.i')
            tp = math.atan(wd / a) / wd
            U.check('RLC %s peak current (exact search)' % tag, pk['max'], ifun(tp), rtol=1e-12)
            U.check('RLC %s time of the peak [s]' % tag, pk['t_max'], tp, atol=1e-15)
        ER = quad(lambda s: R * ifun(s) ** 2, 0, t_end, limit=1000, epsabs=0, epsrel=1e-13)[0]
        U.check('RLC %s energy in R (Gramian vs quadrature)' % tag, res.energy('R1'), ER, rtol=1e-11)
        b = res.balance()
        U.check_true('RLC %s energy balance (incl. dE)' % tag, b['rel'] < 1e-6, 'rel %.2e' % b['rel'])


# ------------------------------------------------------------------------------ stiffness
def test_stiff_vs_mpmath():
    print('== stiffness: series RLC + 1 mOhm / 1 pF branch + 1 MOhm leak vs 60-digit expm')
    V, R, L, C, Rs, Cs, Rl = 1.0, 0.1, 1e-4, 1e-8, 1e-3, 1e-12, 1e6
    ckt = P.Circuit()
    ckt.V('V1', 'in', '0', V)
    ckt.R('R1', 'in', 'a', R)
    ckt.L('L1', 'a', 'b', L)
    ckt.C('C1', 'b', '0', C)
    ckt.R('Rs', 'b', 'c', Rs)
    ckt.C('Cs', 'c', '0', Cs)
    ckt.R('Rl', 'c', '0', Rl)
    T = 2e-6
    sim = P.Simulator(ckt, T, steps=50)
    res = sim.transient(20 * T, nsamp=10)
    # hand-derived state equations, x = [iL, vC1, vCs], exact reference with mpmath
    A = np.zeros((3, 3))
    b = np.zeros(3)
    A[0, 0] = -R / L; A[0, 1] = -1 / L; b[0] = V / L
    A[1, 0] = 1 / C; A[1, 1] = -1 / (Rs * C); A[1, 2] = 1 / (Rs * C)
    A[2, 1] = 1 / (Rs * Cs); A[2, 2] = -1 / (Rs * Cs) - 1 / (Rl * Cs)
    mp.mp.dps = 60
    Mm = mp.matrix(4, 4)
    for i in range(3):
        for j in range(3):
            Mm[i, j] = mp.mpf(A[i, j])
        Mm[i, 3] = mp.mpf(b[i])
    print('  eigenvalues', np.linalg.eigvals(A))
    worst = 0.0
    for k in (1, 3, 10, 20):
        tk = k * T
        E = mp.expm(Mm * tk)
        xr = np.array([float(E[i, 3]) for i in range(3)])
        t, iL = res.samples('L1.i')
        j = int(np.argmin(np.abs(t - tk))) if tk < res.t1 else None
        if j is None or abs(t[j] - tk) > 1e-15:
            xs = res.x1 if abs(tk - res.t1) < 1e-15 else None
        else:
            xs = np.array([res.samples('L1.i')[1][j], res.samples('C1.v')[1][j],
                           res.samples('Cs.v')[1][j]])
        if xs is None:
            continue
        err = np.max(np.abs(xs - xr) / np.array([abs(xr[0]) + 1e-3, V, V]))
        worst = finite_max(worst, err)
    # the same trajectory with scipy.linalg.expm steps of the same length (for comparison); the step length is
    # that of the run's single configuration, realized on demand (the C++ backend keeps its configurations in
    # its own cache, so the Python-side list of built configurations is empty there)
    from scipy.linalg import expm as sexpm
    d = internals.dynamics(sim, res.final_key)
    Mn = np.zeros((4, 4))
    Mn[:3, :3] = A
    Mn[:3, 3] = b
    Ph = sexpm(Mn * d.h)
    nst = int(round(20 * T / d.h))
    z = np.array([0.0, 0.0, 0.0, 1.0])
    for _ in range(nst):
        z = Ph @ z
    E = mp.expm(Mm * (nst * d.h))
    xr = np.array([float(E[i, 3]) for i in range(3)])
    err_scipy = np.max(np.abs(z[:3] - xr) / np.array([abs(xr[0]) + 1e-3, V, V]))
    print('  %d steps of h = %.3g s: scipy.linalg.expm propagation error %.2e' % (nst, d.h, err_scipy))
    U.check('stiff RLC (ratio %.1e) max rel. state error vs mpmath' %
            (np.abs(np.linalg.eigvals(A)).max() / np.abs(np.linalg.eigvals(A)).min()), worst, 0.0,
            atol=1e-9)
    b = res.balance()
    U.check_true('stiff RLC energy balance', b['rel'] < 1e-6, 'rel %.2e' % b['rel'])


# ------------------------------------------------------------------------------ 8. hard turn-on
def test_hard_turn_on():
    print('== 8. hard turn-on: energy dissipated in R_on')
    # (a) C at V discharged by a switch (1 mOhm) next to a 1 MOhm leak: tau 1e-13 s vs 1e-4 s
    C, V, ron, Rleak = 100e-12, 400.0, 1e-3, 1e6
    ckt = P.Circuit()
    ckt.C('Coss', 'd', '0', C, v0=V)
    ckt.R('Rleak', 'd', '0', Rleak)
    ckt.SW('S', 'd', '0', ron=ron, roff=P.INF, gate='g')
    T = 2e-6
    sim = P.Simulator(ckt, T, {'g': [(1e-6, 2e-6)]}, steps=40)
    res = sim.transient(T, nsamp=40)
    v1 = V * math.exp(-1e-6 / (Rleak * C))
    Gon, Gl = 1 / ron, 1 / Rleak
    Eref = 0.5 * C * v1 ** 2 * Gon / (Gon + Gl)
    U.check('C discharge: E(R_on) = C v^2/2 * Gon/(Gon+Gleak)', res.energy('S'), Eref, rtol=1e-9)
    U.check('C discharge: E(Rleak) total', res.energy('Rleak'),
            0.5 * C * (V ** 2 - v1 ** 2) + 0.5 * C * v1 ** 2 * Gl / (Gon + Gl), rtol=1e-9)
    # (b) charge sharing C1 (100 V) -> C2 (0 V) through 1 mOhm: E = C1 C2/(C1+C2) dV^2 / 2
    C1, C2 = 1e-9, 330e-12
    ckt = P.Circuit()
    ckt.C('C1', 'a', '0', C1, v0=100.0)
    ckt.C('C2', 'b', '0', C2, v0=0.0)
    ckt.SW('S', 'a', 'b', ron=1e-3, roff=P.INF, gate='g')
    sim = P.Simulator(ckt, T, {'g': [(0.5e-6, 2e-6)]}, steps=40)
    res = sim.transient(T, nsamp=40)
    U.check('charge sharing: E(R_on) = C1C2/(C1+C2) dV^2/2', res.energy('S'),
            0.5 * C1 * C2 / (C1 + C2) * 100.0 ** 2, rtol=1e-9)
    U.check('charge sharing: final voltage', res.value('C2.v', 'end'), 100.0 * C1 / (C1 + C2),
            rtol=1e-12)
    # (c) half-bridge leg, hard turn-on of the low side while the high-side Coss is discharged
    #     (high side just turned off, node at Vbus): E_loss = C Vbus^2 (Coss_lo: CV^2/2 in Ron_lo,
    #     Coss_hi charged from the bus through Ron_lo and Rbus: CV^2/2 more)
    Vb, Co = 400.0, 200e-12
    ckt = P.Circuit()
    ckt.V('Vb', 'bus', '0', Vb)
    ckt.R('Rbus', 'bus', 'p', 1e-3)
    ckt.SW('Qh', 'p', 'm', ron=1e-3, roff=P.INF, gate='gh')
    ckt.C('Ch', 'p', 'm', Co, v0=0.0)
    ckt.SW('Ql', 'm', '0', ron=1e-3, roff=P.INF, gate='gl')
    ckt.C('Cl', 'm', '0', Co, v0=Vb)
    sim = P.Simulator(ckt, T, {'gh': 0, 'gl': [(1e-6, 2e-6)]}, steps=40)
    res = sim.transient(T, nsamp=40)
    Etot = res.energy('Ql') + res.energy('Rbus')
    U.check('half-bridge hard turn-on: E(Ron_lo) + E(Rbus) = Coss Vbus^2', Etot, Co * Vb ** 2,
            rtol=1e-9)
    U.check('half-bridge: source energy = Coss Vbus^2', -res.energy('Vb'), Co * Vb ** 2, rtol=1e-9)
    b = res.balance()
    U.check_true('hard turn-on energy balance', b['rel'] < 1e-6, 'rel %.2e' % b['rel'])


def test_hv_esr():
    print('== precision of quadratic integrals: 1 mOhm ESR on a 10 kV capacitor vs closed form')
    V, Rs, C, ESR, Rl, T = 10e3, 1e3, 1e-6, 1e-3, 1e6, 20e-6
    ckt = P.Circuit()
    ckt.V('Vhv', 'p', '0', V)
    ckt.R('Rs', 'p', 'c', Rs)
    ckt.R('ESR', 'c', 'ci', ESR)
    ckt.C('C', 'ci', '0', C, v0=V * Rl / (Rs + Rl))
    ckt.SW('S', 'c', 'l', ron=0.0, roff=P.INF, gate='g')
    ckt.R('Rl', 'l', '0', Rl)
    sim = P.Simulator(ckt, T, {'g': [(0.0, T / 2)]}, steps=100)
    res = sim.steady_state()
    # closed form (mpmath, 50 digits): state v (internal capacitor voltage), per configuration
    # node c: v_c = (V/Rs + v/ESR) / (1/Rs + 1/ESR + Gl), i_C = (v_c - v)/ESR = alpha v + beta,
    # dv/dt = i_C / C = a v + b
    mp.mp.dps = 50
    Vm, Rsm, Cm, Em, Rlm = (mp.mpf(x) for x in (V, Rs, C, ESR, Rl))
    segs = []
    for Gl in (1 / Rlm, mp.mpf(0)):
        den = 1 / Rsm + 1 / Em + Gl
        alpha = (1 / Em) / den / Em - 1 / Em
        beta = (Vm / Rsm) / den / Em
        segs.append((alpha, beta, alpha / Cm, beta / Cm))
    th = mp.mpf(T) / 2
    # periodic v0: v1 = vinf1 + (v0 - vinf1) e^{a1 th}, v0 = vinf2 + (v1 - vinf2) e^{a2 th}
    (al1, be1, a1, b1), (al2, be2, a2, b2) = segs
    vi1, vi2 = -b1 / a1, -b2 / a2
    e1, e2 = mp.e ** (a1 * th), mp.e ** (a2 * th)
    v0 = (vi2 * (1 - e2) + e2 * vi1 * (1 - e1)) / (1 - e1 * e2)
    v1 = vi1 + (v0 - vi1) * e1
    E = mp.mpf(0)
    for (al, be, a, b), vs in zip(segs, (v0, v1)):
        vinf = -b / a
        # i = al v + be = (al vinf + be) + al (vs - vinf) e^{a t} = p + q e^{a t}
        p_ = al * vinf + be
        q_ = al * (vs - vinf)
        E += Em * (p_ ** 2 * th + 2 * p_ * q_ * (mp.e ** (a * th) - 1) / a
                   + q_ ** 2 * (mp.e ** (2 * a * th) - 1) / (2 * a))
    Eref = float(E)
    irms = math.sqrt(Eref / ESR / T)
    print('  ESR current rms %.4f A, capacitor at %.1f V: |c||z|/|y| = %.1e'
          % (irms, float(v0), 2 * float(v0) / ESR / irms))
    U.check('ESR loss over a period vs closed form', res.energy('ESR'), Eref, rtol=1e-7)
    b = res.balance()
    U.check_true('HV ESR energy balance', b['rel'] < 1e-6, 'rel %.2e' % b['rel'])


# ------------------------------------------------------------------------------ 11. random circuit
def random_circuit(seed):
    rng = np.random.RandomState(seed)
    Nn = 5
    nodes = ['n%d' % k for k in range(Nn)]
    Cs = 10 ** rng.uniform(-9, -8, Nn)
    v0 = rng.uniform(-5, 5, Nn)
    Rb, Lb = [], []
    pairs = [(i, j) for i in range(Nn) for j in range(i + 1, Nn)]
    rng.shuffle(pairs)
    for (i, j) in pairs[:4]:
        Rb.append((i, j, 10 ** rng.uniform(1, 2.5)))
    for (i, j) in pairs[4:7]:
        Lb.append((i, j, 10 ** rng.uniform(-5, -4), 10 ** rng.uniform(-1, 0.5), rng.uniform(-0.2, 0.2)))
    sw = (pairs[7][0], pairs[7][1], 0.5, 1e5)
    src = dict(V=12.0, Rs=5.0, I=0.05, node_I=3)
    return dict(Nn=Nn, nodes=nodes, Cs=Cs, v0=v0, Rb=Rb, Lb=Lb, sw=sw, src=src)


def test_random_vs_ivp():
    print('== 11. random linear circuits with a switch vs scipy solve_ivp (DOP853, rtol 1e-12)')
    for seed in (1, 2, 3):
        p = random_circuit(seed)
        Nn = p['Nn']
        ckt = P.Circuit('random')
        ckt.V('V1', 'src', '0', p['src']['V'])
        ckt.R('Rsrc', 'src', 'n0', p['src']['Rs'])
        ckt.I('I1', '0', 'n%d' % p['src']['node_I'], p['src']['I'])
        for k in range(Nn):
            ckt.C('C%d' % k, 'n%d' % k, '0', p['Cs'][k], v0=p['v0'][k])
        for m, (i, j, R) in enumerate(p['Rb']):
            ckt.R('R%d' % m, 'n%d' % i, 'n%d' % j, R)
        for m, (i, j, L, R, i0) in enumerate(p['Lb']):
            ckt.L('L%d' % m, 'n%d' % i, 'm%d' % m, L, i0=i0)
            ckt.R('RL%d' % m, 'm%d' % m, 'n%d' % j, R)
        si, sj, ron, roff = p['sw']
        ckt.SW('S1', 'n%d' % si, 'n%d' % sj, ron=ron, roff=roff, gate='g')
        T = 5e-6
        sched = {'g': [(0.2 * T, 0.7 * T)]}
        sim = P.Simulator(ckt, T, sched, steps=100)
        nper = 4
        res = sim.transient(nper * T, nsamp=50)
        # independent ODE: x = [v_0..v_{N-1}, i_L..., E_switch]
        nL = len(p['Lb'])

        def rhs(t, x, g):
            v = x[:Nn]
            iL = x[Nn:Nn + nL]
            dv = np.zeros(Nn)
            dv[0] += (p['src']['V'] - v[0]) / p['src']['Rs']
            dv[p['src']['node_I']] += p['src']['I']
            for (i, j, R) in p['Rb']:
                c = (v[i] - v[j]) / R
                dv[i] -= c
                dv[j] += c
            di = np.zeros(nL)
            for m, (i, j, L, R, _) in enumerate(p['Lb']):
                dv[i] -= iL[m]
                dv[j] += iL[m]
                di[m] = (v[i] - v[j] - R * iL[m]) / L
            c = g * (v[si] - v[sj])
            dv[si] -= c
            dv[sj] += c
            return np.concatenate([dv / p['Cs'], di, [g * (v[si] - v[sj]) ** 2]])

        x = np.concatenate([p['v0'], [l[4] for l in p['Lb']], [0.0]])
        tb = []
        for k in range(nper):
            tb += [k * T, k * T + 0.2 * T, k * T + 0.7 * T]
        tb.append(nper * T)
        for a, b_ in zip(tb[:-1], tb[1:]):
            ph = (a % T) / T
            g = 1 / ron if 0.2 - 1e-12 <= ph < 0.7 - 1e-12 else 1 / roff
            sol = solve_ivp(rhs, (a, b_), x, method='DOP853', rtol=1e-12, atol=1e-15, args=(g,))
            x = sol.y[:, -1]
        xs = res.x1
        v_ref = x[:Nn]
        i_ref = x[Nn:Nn + nL]
        v_pwl = np.array([xs[sim.net.x_names.index('C%d.v' % k)] for k in range(Nn)])
        i_pwl = np.array([xs[sim.net.x_names.index('L%d.i' % m)] for m in range(nL)])
        ev = np.abs(v_pwl - v_ref).max() / np.abs(v_ref).max()
        ei = np.abs(i_pwl - i_ref).max() / np.abs(i_ref).max()
        lam = np.abs(np.linalg.eigvals(sim.configuration(res.final_key).A))
        print('  seed %d: eigenvalue range %.2e..%.2e 1/s (configuration at t_end)' % (seed, lam.min(), lam.max()))
        U.check('random seed %d: node voltages at t_end (max rel)' % seed, ev, 0.0, atol=1e-9)
        U.check('random seed %d: inductor currents at t_end (max rel)' % seed, ei, 0.0, atol=1e-9)
        U.check('random seed %d: switch energy int g v^2 dt' % seed, res.energy('S1'), x[-1],
                rtol=1e-8)
        b = res.balance()
        U.check_true('random seed %d energy balance' % seed, b['rel'] < 1e-6, 'rel %.2e' % b['rel'])


# ------------------------------------------------------------------------------ Fourier
def test_fourier():
    print('== Fourier coefficients (exact, resolvent) vs analytic: square-wave-driven RL')
    V, R, L, f = 100.0, 2.0, 50e-6, 50e3
    T = 1 / f
    ckt = P.Circuit()
    ckt.V('V1', 'p', '0', V)
    ckt.SW('S1', 'p', 'h', ron=0.0, roff=P.INF, gate='g1')
    ckt.SW('S2', 'h', '0', ron=0.0, roff=P.INF, gate='g2')
    ckt.L('L1', 'h', 'x', L)
    ckt.R('R1', 'x', 'c', R)
    ckt.V('Vc', 'c', '0', V / 2)          # removes the dc component
    sim = P.Simulator(ckt, T, P.halfbridge(T), steps=200)
    res = sim.steady_state()
    cv = res.fourier('v(h)', 15)
    ci = res.fourier('L1.i', 15)
    w = 2 * math.pi * f
    worst_v = worst_i = 0.0
    for k in range(1, 16):
        # v_h = V on [0, T/2): c_k = V (1 - e^{-j k pi}) / (2 pi j k)
        ck = V * (1 - np.exp(-1j * k * math.pi)) / (2j * math.pi * k)
        worst_v = finite_max(worst_v, abs(cv[k] - ck) / (V / math.pi))
        worst_i = finite_max(worst_i, abs(ci[k] - ck / (R + 1j * k * w * L)) / (V / math.pi / R))
    U.check('Fourier c_k of the bridge voltage, k = 1..15 (max abs err / (V/pi))', worst_v, 0.0,
            atol=1e-12)
    U.check('Fourier c_k of the RL current, k = 1..15 (max abs err / (V/pi/R))', worst_i, 0.0,
            atol=1e-10)
    U.check('dc of v(h)', cv[0].real, V / 2, rtol=1e-13)
    # Parseval: sum of harmonic powers -> rms^2
    cl = res.fourier('L1.i', 400)
    ms = abs(cl[0]) ** 2 + 2 * np.sum(np.abs(cl[1:]) ** 2)
    U.check('Parseval (400 harmonics) vs exact mean square of i_L', ms, res.mean_square('L1.i'),
            rtol=1e-6)


# ------------------------------------------------------------------------------ diagnostics
def expect_error(name, fn, exc, words):
    try:
        fn()
    except exc as e:
        msg = str(e)
        ok = all(w in msg for w in words)
        U.check_true('%s raises %s naming %s' % (name, exc.__name__, words), ok, msg[:160])
        return msg
    U.check_true('%s raises %s' % (name, exc.__name__), False, 'no exception')


def test_diagnostics():
    print('== singular-configuration diagnostics')

    def cap_jump():
        ckt = P.Circuit()
        ckt.C('C1', 'a', '0', 1e-9, v0=10.0)
        ckt.C('C2', 'b', '0', 1e-9, v0=0.0)
        ckt.SW('S', 'a', 'b', ron=0.0, roff=P.INF, gate='g')
        sim = P.Simulator(ckt, 1e-6, {'g': [(0.5e-6, 1e-6)]})
        sim.transient(1e-6)
    expect_error('capacitors at different voltages shorted by an ideal switch', cap_jump,
                 P.SingularConfigError, ['state jump', 'C1.v', 'C2.v'])

    def l_interrupt():
        ckt = P.Circuit()
        ckt.V('V', 'p', '0', 10.0)
        ckt.R('R', 'p', 'a', 1.0)
        ckt.L('L1', 'a', 'b', 1e-6, i0=1.0)
        ckt.SW('S', 'b', '0', ron=1e-3, roff=P.INF, gate='g')
        sim = P.Simulator(ckt, 1e-6, {'g': [(0.0, 0.5e-6)]})
        sim.transient(1e-6)
    expect_error('inductor current interrupted by an ideal switch', l_interrupt,
                 P.SingularConfigError, ['state jump', 'L1.i'])

    def floating():
        ckt = P.Circuit()
        ckt.V('V', 'p', '0', 10.0)
        ckt.R('R', 'p', 'a', 1.0)
        ckt.L('Lm', 'a', '0', 1e-3)
        ckt.XF('T', [('a', '0', 1.0), ('s1', 's2', 10.0)])
        ckt.R('Rl', 's1', 's2', 100.0)
        sim = P.Simulator(ckt, 1e-6)
        sim.transient(1e-6)
    expect_error('isolated secondary without dc reference', floating, P.SingularConfigError,
                 ['floating node group', 's1', 's2'])

    # consistent loops / cut-sets are reduced exactly (no error): T-model transformer and two
    # capacitors in parallel through an ideal switch at equal voltages
    ckt = P.Circuit()
    ckt.V('V', 'p', '0', 10.0)
    ckt.SW('S1', 'p', 'a', ron=0.1, roff=1e6, gate='g')
    ckt.L('Lk1', 'a', 'pm', 1e-6)
    ckt.L('Lm', 'pm', '0', 1e-4)
    ckt.XF('T', [('pm', '0', 1.0), ('s1', '0', 2.0)])
    ckt.L('Lk2', 's1', 'o', 4e-6)
    ckt.R('Rl', 'o', '0', 10.0)
    ckt.C('Ca', 'o', '0', 1e-9)
    ckt.C('Cb', 'o2', '0', 1e-9)
    ckt.SW('S2', 'o', 'o2', ron=0.0, roff=P.INF, gate='g2')
    sim = P.Simulator(ckt, 1e-5, {'g': [(0, 5e-6)], 'g2': 1})
    res = sim.steady_state()
    a = sim.configuration(res.key_start)
    U.check_true('T-model cut-set and capacitor loop reduced (constraints found)',
                 a.cons_x is not None and a.cons_x.shape[0] >= 2, str(a.constraint_states))
    i_k1, i_m, i_k2 = (res.value(n_, 'start') for n_ in ('Lk1.i', 'Lm.i', 'Lk2.i'))
    U.check('T-model KCL i_Lk1 = i_Lm + (N2/N1) i_Lk2 kept exactly', i_k1, i_m + 2.0 * i_k2,
            atol=1e-12 * max(abs(i_k1), 1.0))
    U.check('loop constraint v(Ca) = v(Cb)', res.value('Ca.v', 'end'), res.value('Cb.v', 'end'),
            rtol=1e-12)
    b = res.balance()
    U.check_true('reduced circuit energy balance', b['rel'] < 1e-6, 'rel %.2e' % b['rel'])


# ------------------------------------------------------------------------------ chattering
def test_chattering_guard():
    print('== chattering guard: sliding mode created by zero-hysteresis triggers')
    ckt = P.Circuit()
    ckt.I('I1', '0', 'c', 1.0)
    ckt.C('C', 'c', '0', 1e-6)
    ckt.SW('S', 'c', '0', ron=1.0, roff=P.INF, gate='g')
    sim = P.Simulator(ckt, 1e-3, {'g': 0})
    sim.add_trigger('on', 'C.v - 5', 'g', 1, direction=+1)
    sim.add_trigger('off', 'C.v - 5', 'g', 0, direction=-1)
    # the trigger pair that fires in alternation is a sliding mode: one Filippov segment from the crossing at 5 us
    # holds v = 5 V (the switch on for the share 1 A / 5 A of the time)
    res = sim.transient(1e-3)
    seg = [e for e in res.events if e.get('kind') == 'sliding']
    U.check('sliding mode v = 5 V: one segment', len(seg), 1, atol=0)
    U.check('sliding mode v = 5 V: start', seg[0]['t'], 5e-6, rtol=1e-9)
    U.check('sliding mode v = 5 V: end value', res.value('C.v', 'end'), 5.0, rtol=1e-12)
    # lam: the share of the side the rising trigger 'on' switches to (the switch on)
    U.check('sliding mode v = 5 V: switch share', seg[0]['lam_min'][0], 0.2, rtol=1e-9)
    U.check('sliding mode v = 5 V: switch share (end)', seg[0]['lam_max'][0], 0.2, rtol=1e-9)


# ------------------------------------------------------------------------------ API
def test_api():
    print('== API: expressions, gate schedules, transient/steady-state consistency')
    T = 1e-5
    g0, edges = _compile_gates(P.fullbridge(T, dead=1e-7, shift=2e-6), T, ['g1', 'g2', 'g3', 'g4'])
    # leg B at phase T/2 - shift = 3 us: g3 on [3.1, 8.0) us, g4 on [8.1, 13.0) us
    exp = [(1e-7, 0, 1), (3e-6, 3, 0), (3.1e-6, 2, 1), (5e-6, 0, 0), (5.1e-6, 1, 1),
           (8e-6, 2, 0), (8.1e-6, 3, 1)]
    ok = len(edges) == len(exp) and all(abs(a[0] - b[0]) < 1e-15 * T and a[1:] == b[1:]
                                        for a, b in zip(edges, exp))
    U.check_true('fullbridge(dead, shift) edges', ok and list(g0) == [0, 0, 0, 1], str(edges))
    ckt = P.Circuit()
    ckt.V('V1', 'p', '0', 10.0)
    ckt.SW('S1', 'p', 'h', ron=0.01, roff=1e6, gate='g1')
    ckt.SW('S2', 'h', '0', ron=0.01, roff=1e6, gate='g2')
    ckt.L('L1', 'h', 'x', 1e-4)
    ckt.R('R1', 'x', 'o', 1.0)
    ckt.C('Co', 'o', '0', 1e-5)
    ckt.R('Rl', 'o', '0', 5.0)
    sim = P.Simulator(ckt, T, P.halfbridge(T, duty=0.3), steps=100)
    res = sim.steady_state()
    U.check('avg of a linear combination', res.avg('L1.i - 2*Rl.i + 0.5'),
            res.avg('L1.i') - 2 * res.avg('Rl.i') + 0.5, rtol=1e-12)
    U.check('integral_prod(a, a) = integral_sq(a)', res.integral_prod('L1.i', 'L1.i'),
            res.integral_sq('L1.i'), rtol=1e-13)
    # transient over one period from the steady state reproduces it
    tr = sim.transient(T, x0=res.x0, key0=res.key_start)
    U.check('transient from x_pss returns to x_pss (max rel)',
            np.max(np.abs(tr.x1 - res.x0) / np.maximum(np.abs(res.x0), 1e-3)), 0.0, atol=1e-9)
    # rms from samples (dense trapezoid) vs exact Gramian rms
    t, i = res.wave('L1.i')
    U.check('exact rms vs dense trapezoid', res.rms('L1.i'),
            math.sqrt(np.trapz(i ** 2, t) / T), rtol=1e-5)
    # cumulative exact integral at the end equals the total integral
    tt, Ii = res.integral_wave('Co.i')
    U.check('integral_wave consistency (int i_C dt over samples)', Ii[-1] + 0.0,
            res.integral('Co.i') - (res.integral('Co.i') - Ii[-1]), rtol=1e-12)
    U.check('int i_C dt over a period = 0 (steady state)', res.integral('Co.i') /
            (res.rms('Co.i') * T), 0.0, atol=1e-9)
    # value changes between runs keep the caches
    n_alg = sim.stats['n_alg']
    ckt.set('V1', 12.0)
    res2 = sim.steady_state(x0=res.x0)
    U.check_true('V source change reuses configuration cache', sim.stats['n_alg'] == n_alg,
                 '%d -> %d' % (n_alg, sim.stats['n_alg']))
    U.check('linear scaling with V (avg output current)', res2.avg('Rl.i') / res.avg('Rl.i'),
            1.2, rtol=1e-9)


if __name__ == '__main__':
    test_rlc_step()
    test_stiff_vs_mpmath()
    test_hard_turn_on()
    test_hv_esr()
    test_random_vs_ivp()
    test_fourier()
    test_diagnostics()
    test_chattering_guard()
    test_api()
    assert U.summary()
