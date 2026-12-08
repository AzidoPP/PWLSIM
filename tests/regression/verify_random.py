# -*- coding: utf-8 -*-
"""(c) Random stress tests of pwlsim.

R1  random circuits (R, L, C, D, SW, V, I; random topologies; random multi-interval gate
    schedules with near-simultaneous edges) -- pwlsim transient vs ngspice transient from zero.
R2  invariance of the exact solution under changes of the internal grid (steps, chunk, n_osc,
    levels, scan), under a time shift of the whole gate schedule, and under impedance / time /
    voltage scaling, on the realistic converters of the ngspice tests.
R3  near-simultaneous events: full bridge with dead time 0 ... 1 ns across the 1e-12 T edge-merge
    threshold (continuity of the losses).
R4  grazing / diodes at threshold: (a) HV LCC with the voltage sink swept through the
    conduction boundary, complementarity AUDIT of every returned solution (off-diode v_ak <= vf
    and on-diode i >= 0 checked on 64 exact points per piece); (b) a tank whose peak exceeds the
    diode threshold by eps for a time shorter than the engine's grid step (missed-event test with
    the analytic first-crossing time).
R5  extreme element values (R_on 1 uOhm on 1 uF at 1 kV, r_off 1e15, T = 1 ns ... 1 s).
R6  crash-rate survey: random operating points (f, V_o, dead time, phase shift) of the HV LCC,
    the CW and the push-pull; failure classes counted, successful runs audited.
R7  PWL C_oss(V) on the HV LCC (8 variants), with and without the candidate fixes.
R8  reproducible diagnosis of 'no consistent diode configuration' (band values at the failure).
"""
import os
import sys
import time
import math
import random
import numpy as np

from . import verify_common as V  # noqa: E402
P = V.P

B = V.Book('verify_pwlsim_random: random stress, invariance, grazing, extreme values, crash survey')


# =============================================================================================
# complementarity audit of a Result (independent of the engine's event logic)
# =============================================================================================
def audit(res, npts=64):
    """max violation of the PWL diode complementarity over the period, evaluated on the exact
    state at npts points per piece: off diodes v_ak - vf <= 0, on diodes (no tau) i >= 0.
    Returns (worst voltage violation [V], diode, t), (worst current violation [A], diode, t)."""
    net = res.net
    nsw, nd = net.nsw, net.nd
    wv = (0.0, None, None)
    wi = (0.0, None, None)
    for p in res.pieces:
        a = res._algs[p.aid]
        L = p.tb - p.ta
        if L <= 0:
            continue
        taus = np.concatenate([np.linspace(0.0, L, npts + 1)[1:-1]])
        Z = np.array([res._state_at(p, tau) for tau in taus])
        for j, e in enumerate(net.d_el):
            on = a.key[nsw + j]
            if on:
                if e.p['tau'] is not None:
                    continue
                i = Z @ a.Ydi[j]
                k = int(np.argmin(i))
                if -i[k] > wi[0]:
                    wi = (-i[k], e.name, p.ta + taus[k])
            else:
                v = Z @ a.Ydv[j]
                k = int(np.argmax(v))
                if v[k] > wv[0]:
                    wv = (v[k], e.name, p.ta + taus[k])
    return wv, wi


# =============================================================================================
# R1 random circuits vs ngspice
# =============================================================================================
def logu(rng, a, b):
    return math.exp(rng.uniform(math.log(a), math.log(b)))


def random_circuit(seed, extreme=False, sw_model='sw'):
    rng = random.Random(seed)
    d = V.Dual('random %d' % seed, sw_model=sw_model)
    nn = rng.randint(4, 6)
    nodes = ['n%d' % k for k in range(1, nn + 1)]
    allnodes = nodes + ['0']
    T = 10e-6
    gates = {}
    cnt = dict(R=0, C=0, L=0, D=0, S=0)

    def R(a, b, lo=1e-1, hi=1e4):
        cnt['R'] += 1
        d.R('R%d' % cnt['R'], a, b, logu(rng, lo, hi))

    def Cap(a, b):
        cnt['C'] += 1
        d.C('C%d' % cnt['C'], a, b, logu(rng, 1e-9, 1e-6))

    def Ind(a, b):
        cnt['L'] += 1
        d.L('L%d' % cnt['L'], a, b, logu(rng, 1e-6, 1e-3))

    def Dio(a, b):
        cnt['D'] += 1
        ron = logu(rng, 1e-3, 1.0) if not extreme else logu(rng, 1e-6, 10.0)
        roff = logu(rng, 1e5, 1e9) if not extreme else logu(rng, 1e6, 1e14)
        d.D('D%d' % cnt['D'], a, b, rng.uniform(0.0, 2.0), ron, roff)

    def Sw(a, b):
        cnt['S'] += 1
        g = 'g%d' % cnt['S']
        ron = logu(rng, 1e-3, 1.0) if not extreme else logu(rng, 1e-6, 1.0)
        roff = logu(rng, 1e5, 1e9) if not extreme else logu(rng, 1e6, 1e14)
        d.SW('S%d' % cnt['S'], a, b, ron, roff, g)
        nint = rng.randint(1, 3)
        pts = sorted(rng.uniform(0, T) for _ in range(2 * nint))
        iv = [(pts[2 * k], pts[2 * k + 1]) for k in range(nint)]
        gates[g] = iv

    # spanning tree (connectivity), each tree edge a random element
    order = nodes[:]
    rng.shuffle(order)
    for k, nd in enumerate(order):
        other = '0' if k == 0 else rng.choice(order[:k] + ['0'])
        kind = rng.choice(['R', 'R', 'LR', 'S', 'D'])
        if kind == 'R':
            R(nd, other)
        elif kind == 'LR':
            mid = 'm%d_%d' % (seed, k)
            Ind(nd, mid)
            R(mid, other, 1e-2, 1e2)
        elif kind == 'S':
            Sw(nd, other)
        else:
            Dio(nd, other) if rng.random() < 0.5 else Dio(other, nd)
    # a dc path for every node (large R to ground) with probability 0.5
    for nd in nodes:
        if rng.random() < 0.5:
            R(nd, '0', 1e3, 1e7)
    # extra elements
    for _ in range(rng.randint(2, 4)):
        a, b = rng.sample(allnodes, 2)
        Cap(a, b)
    for _ in range(rng.randint(0, 2)):
        a, b = rng.sample(allnodes, 2)
        mid = 'x%d_%d' % (seed, cnt['L'])
        Ind(a, mid)
        R(mid, b, 1e-2, 1e2)
    for _ in range(rng.randint(1, 2)):
        a, b = rng.sample(allnodes, 2)
        Dio(a, b)
    for _ in range(rng.randint(0, 1)):
        a, b = rng.sample(allnodes, 2)
        Sw(a, b)
    # source: V with series R into a random node
    vs = rng.choice(nodes)
    d.V('V1', 'vs', '0', rng.uniform(5.0, 50.0))
    d.R('Rv', 'vs', vs, logu(rng, 0.05, 10.0))
    if rng.random() < 0.5:
        a, b = rng.sample(allnodes, 2)
        d.I('I1', a, b, rng.uniform(-1.0, 1.0))
        d.R('Ri', a, b, logu(rng, 10.0, 1e3))
    # near-simultaneous edges: tie an edge of one switch to another's with a tiny offset
    gl = sorted(gates)
    if len(gl) >= 2 and rng.random() < 0.7:
        g1, g2 = gl[0], gl[1]
        off = rng.choice([0.0, 1e-15, 1e-13 * T, 3e-12 * T, 1e-11 * T, 1e-9 * T])
        a0, b0 = gates[g1][0]
        a1, b1 = gates[g2][0]
        gates[g2][0] = (b0 + off, max(b1, b0 + off + 0.05 * T))
    return d, gates, T, list(nodes)


def _rebuild(seed, extreme, sw_model):
    import types
    d, gates, T, nodes = random_circuit(seed, extreme, sw_model)
    return d, gates, T, nodes


def r1_random_vs_ngspice(nseeds=16, extreme_seeds=6):
    print('\n--- R1: random circuits vs ngspice (transient from zero, 4 periods)')
    stats = dict(run=0, ok=0, pw_err=0, sp_err=0, mismatch=0)
    worst = []
    seeds = list(range(1001, 1001 + nseeds)) + [('x', s) for s in range(2001, 2001 + extreme_seeds)]
    for sd in seeds:
        extreme = isinstance(sd, tuple)
        seed = sd[1] if extreme else sd
        d, gates, T, nodes = random_circuit(seed, extreme)
        nper = 4
        stats['run'] += 1
        sim = P.Simulator(d.ckt, T, gates)
        res, err = V.try_run(sim.transient, nper * T, nsamp=400)
        if err:
            stats['pw_err'] += 1
            B.note('seed %s: pwlsim error %s' % (sd, err[:200]))
            if 'SingularConfig' not in err or 'state jump' in err:
                B.issue('major' if not extreme else 'minor',
                        'random circuit seed %s: pwlsim transient fails' % (sd,), err[:260])
            continue
        x0 = dict.fromkeys(sim.state_names, 0.0)
        cir = os.path.join(V.SPICE_DIR, 'random_%s.cir' % (('x%d' % seed) if extreme else seed))
        vecs = ['v(%s)' % n_ for n_ in nodes] + ['i(VV1)']
        d.netlist(cir, T, gates, x0, nper, vecs, nsave=nper, tmax_div=20000, reltol=1e-6)
        dat = None
        for rt_, swm_ in ((1e-6, 'sw'), (1e-4, 'sw'), (1e-5, 'bsrc'), (1e-4, 'bsrc')):
            dd, gates_, T_, nodes_ = _rebuild(seed, extreme, swm_)   # same circuit, other model
            dd.netlist(cir, T, gates, x0, nper, vecs, nsave=nper, tmax_div=20000, reltol=rt_)
            if os.path.exists(cir[:-4] + '.dat'):
                os.remove(cir[:-4] + '.dat')
            rc, dt, outp = V.run_ngspice(cir, timeout=900)
            if rc == 0 and os.path.exists(cir[:-4] + '.dat'):
                dd_ = V.read_wrdata(cir[:-4] + '.dat')
                if dd_['time'][-1] >= nper * T * (1 - 1e-9):
                    dat = dd_
                    break
                B.note('seed %s: ngspice (reltol %g, %s) stopped at t = %.4g s of %.4g s: %s'
                       % (sd, rt_, swm_, dd_['time'][-1], nper * T,
                          [l for l in outp.splitlines() if 'too small' in l][:1]))
        if dat is None:
            stats['sp_err'] += 1
            B.note('seed %s: ngspice failed with every setting' % (sd,))
            continue
        os.remove(cir[:-4] + '.dat')
        ts = dat['time']
        # per-period integrals of every node voltage and of the source current
        errs = []
        for k in range(nper):
            m = (ts >= k * T - 1e-15) & (ts <= (k + 1) * T + 1e-15)
            for n_ in nodes:
                vsp = np.trapz(dat['v(%s)' % n_][m], ts[m])
                tw, yw = res.wave('v(%s)' % n_)
                vmax = max(np.abs(yw).max(), 1e-3)
                # exact pwlsim integral over period k (cumulative integral at period ends)
                errs.append(abs(vsp - _pw_int(res, 'v(%s)' % n_, k * T, (k + 1) * T)) / (vmax * T))
            isp = np.trapz(dat['i(VV1)'][m], ts[m])
            imax = max(np.abs(res.wave('V1.i')[1]).max(), 1e-6)
            errs.append(abs(isp - _pw_int(res, 'V1.i', k * T, (k + 1) * T)) / (imax * T))
        e = max(errs)
        worst.append((sd, e))
        ok = e < 2e-4
        stats['ok' if ok else 'mismatch'] += 1
        B.true('R1 seed %-8s %2d elements, %3d events: max per-period integral error %.2e'
               % (sd, len(d.ckt.elements), len(res.events), e), ok)
        if not ok:
            B.issue('major', 'random circuit seed %s: pwlsim and ngspice disagree (%.2e)' % (sd, e),
                    'spice/verify_engine/random_%s.cir' % seed)
    B.note('R1 summary: %s' % stats)
    return stats, worst


def _pw_int(res, expr, t0, t1):
    """exact integral of expr over [t0, t1] (piece integrals plus partial pieces via the
    cumulative integral on the uniform samples is not exact; use pieces fully inside and exact
    Gauss quadrature on the partial pieces)"""
    c, c0 = res._coef(expr)
    tot = 0.0
    GX, GW = np.polynomial.legendre.leggauss(12)
    for p in res.pieces:
        a = max(p.ta, t0)
        b = min(p.tb, t1)
        if b <= a:
            continue
        r = c @ res._algs[p.aid].Y
        if a == p.ta and b == p.tb:
            tot += r @ p.Iz + c0 * (b - a)
        else:
            edges = np.linspace(a, b, 17)
            for u, v in zip(edges[:-1], edges[1:]):
                m, h = 0.5 * (u + v), 0.5 * (v - u)
                for x, w in zip(GX, GW):
                    tot += w * h * (r @ res._state_at(p, m + h * x - p.ta) + c0)
    return tot


# =============================================================================================
# R2 invariance
# =============================================================================================
def metrics_of(res, exprs):
    """[avg/rms_ref-normalisable values]: returns (values, scales) with the rms of each expression
    as the scale of both its average and its rms (zero-mean averages are compared absolutely)"""
    out = []
    for e in exprs:
        out.append(res.avg(e))
        out.append(res.rms(e))
    return np.array(out)


def mdiff(m, ref):
    sc = np.repeat(np.abs(ref[1::2]), 2)          # rms of each expression
    return float(np.max(np.abs(m - ref) / np.maximum(sc, 1e-300)))


def r2_invariance():
    print('\n--- R2: invariance under internal grid, time shift and scaling')
    from . import verify_spice_lcc as M
    from . import verify_spice_cw as CWm
    from . import verify_spice_pushpull as PP
    cases = []
    T = 1e-5
    d = M.build(4000.0)
    cases.append(('lcc_op1', lambda: M.build(4000.0).ckt, T, P.fullbridge(T, dead=150e-9),
                  lambda sim: M.consistent_x0(sim, 48.0, 4000.0),
                  ['Vin.i', 'Vo.i', 'T1.Llk0.i', 'D5.i', 'Q1.i', 'Q1.bd.i']))
    T2 = 1 / 50e3
    cases.append(('lcc_op2', lambda: M.build(2000.0).ckt, T2, P.fullbridge(T2, dead=150e-9),
                  lambda sim: M.consistent_x0(sim, 48.0, 2000.0),
                  ['Vin.i', 'Vo.i', 'T1.Llk0.i', 'D5.i', 'Q1.i']))
    T3 = 1 / 35e3
    cases.append(('cw1', lambda: CWm.build(RL=2e6).ckt, T3, P.halfbridge(T3, 0.5, 150e-9),
                  lambda sim: {'Q1.coss.v': 24.0, 'Q2.coss.v': 24.0},
                  ['Vin.i', 'RL.i', 'Lr.i', 'D1.i', 'D6.i']))
    T4 = 1 / 50e3
    cases.append(('pp1', lambda: PP.build(RL=160e3).ckt, T4, PP.gates(T4),
                  lambda sim: {'Qb.coss.v': 48.0}, ['Vin.i', 'Lb.i', 'RL.i', 'Q1.i', 'Db.i']))
    variants = [dict(), dict(steps=137), dict(steps=331), dict(steps=1000), dict(chunk=7),
                dict(n_osc=30), dict(levels=60), dict(scan=False)]
    for tag, mk, T, g, x0f, exprs in cases:
        ref = None
        for kw in variants:
            sim = P.Simulator(mk(), T, g, **kw)
            res, err = V.try_run(sim.steady_state, x0=x0f(sim))
            if err:
                B.issue('critical', '%s steady_state fails with Simulator(%s)' % (tag, kw), err[:250])
                continue
            m = metrics_of(res, exprs)
            if ref is None:
                ref = m
                continue
            e = mdiff(m, ref)
            B.true('R2 %s Simulator(%s) vs default: max diff of %d avg/rms (rel. to rms) %.2e'
                   % (tag, kw, len(m), e), e < 1e-7)
        # time shift of the whole schedule by 0.2371 T (orbit shifted; averages/rms invariant)
        sh = 0.2371 * T
        g2 = {k_: ([(a + sh, b + sh) for (a, b) in v_] if not np.isscalar(v_) else v_)
              for k_, v_ in g.items()}
        sim = P.Simulator(mk(), T, g2)
        res, err = V.try_run(sim.steady_state, x0=x0f(sim))
        if err:
            B.issue('critical', '%s steady_state fails after shifting the schedule by 0.2371 T' % tag,
                    err[:250])
        else:
            m = metrics_of(res, exprs)
            e = mdiff(m, ref)
            B.true('R2 %s schedule shifted by 0.2371 T: max diff (rel. to rms) %.2e' % (tag, e),
                   e < 1e-7)
    # scaling on the LCC: impedance x10, time x1e3, voltage x1e-3 (vf scaled too)
    base = cases[0]
    T = base[2]
    sim0 = P.Simulator(base[1](), T, base[3])
    r0 = sim0.steady_state(x0=base[4](sim0))
    m0 = metrics_of(r0, base[5])
    for kind, s in (('impedance', 10.0), ('time', 1e3), ('time', 1e-3), ('voltage', 1e-3),
                    ('voltage', 1e3)):
        ck = base[1]()
        for e in ck.elements:
            if kind == 'impedance':
                if e.kind == 'R':
                    ck.set(e.name, e.val * s)
                elif e.kind == 'L':
                    ck.set(e.name, e.val * s)
                elif e.kind == 'C':
                    ck.set(e.name, e.val / s)
                elif e.kind in ('SW', 'D'):
                    ck.set(e.name, None, ron=e.p['ron'] * s, roff=e.p['roff'] * s)
            elif kind == 'time':
                if e.kind in ('L', 'C'):
                    ck.set(e.name, e.val * s)
            else:
                if e.kind == 'V':
                    ck.set(e.name, e.val * s)
                elif e.kind == 'D':
                    ck.set(e.name, None, vf=e.p['vf'] * s)
        Ts = T * s if kind == 'time' else T
        gs = P.fullbridge(Ts, dead=150e-9 * (s if kind == 'time' else 1.0))
        sim = P.Simulator(ck, Ts, gs)
        x0 = base[4](sim)
        if kind == 'voltage':
            x0 = {k_: v_ * s for k_, v_ in base[4](sim).items()}
            x0 = {k_: v_ for k_, v_ in x0.items()}
            # consistent_x0 uses absolute Vin/Vo: rebuild for the scaled sources
            from . import verify_spice_lcc as M
            x0 = M.consistent_x0(sim, 48.0 * s, 4000.0 * s)
        res, err = V.try_run(sim.steady_state, x0=x0)
        if err:
            B.issue('critical', 'LCC scaled (%s x %g): steady_state fails' % (kind, s), err[:300])
            continue
        m = metrics_of(res, base[5])
        fac = {'impedance': 1.0 / s, 'time': 1.0, 'voltage': s}[kind]
        e = mdiff(m, m0 * fac)
        B.true('R2 lcc_op1 %s scaling x %g: max rel diff of scaled avg/rms %.2e' % (kind, s, e),
               e < 1e-6)
        if e >= 1e-6:
            B.issue('major', 'LCC result not invariant under %s scaling x %g (max rel diff %.2e)'
                    % (kind, s, e), 'verify_pwlsim_random.py R2')


# =============================================================================================
# R3 dead time across the edge-merge threshold
# =============================================================================================
def r3_deadtime():
    print('\n--- R3: full bridge hard switching, dead time 0 ... 1 ns (merge threshold 1e-12 T)')
    T = 1e-5
    out = []
    for dead in (0.0, 1e-18, 1e-17, 5e-18 * 1e1, 1e-16, 9e-17 * 1.0, 1e-15, 1e-14, 1e-13, 1e-12,
                 1e-11, 1e-10, 1e-9):
        ck = P.Circuit('FB hard')
        ck.V('Vin', 'p', '0', 400.0)
        body = dict(vf=0.8, ron=20e-3, roff=1e8)
        for q, dn, sn, g in (('Q1', 'p', 'a', 'g1'), ('Q2', 'a', '0', 'g2'), ('Q3', 'p', 'b', 'g3'),
                             ('Q4', 'b', '0', 'g4')):
            ck.mosfet(q, dn, sn, g, 50e-3, coss=200e-12, body=body, roff=1e8)
        ck.L('L', 'a', 'x', 50e-6)
        ck.R('R', 'x', 'b', 20.0)
        sim = P.Simulator(ck, T, P.fullbridge(T, dead=dead))
        res, err = V.try_run(sim.steady_state, x0={'Q1.coss.v': 200.0, 'Q2.coss.v': 200.0,
                                                    'Q3.coss.v': 200.0, 'Q4.coss.v': 200.0})
        if err:
            B.issue('major', 'FB with dead time %g s fails' % dead, err[:250])
            continue
        Psw = sum(res.power(q) for q in ('Q1', 'Q2', 'Q3', 'Q4'))
        out.append((dead, Psw, res.power('R'), res.info['events_per_period']))
        B.note('dead %.1e s: P_switches %.9f W, P_R %.9f W, events/T %d' % out[-1])
    if out:
        # the loss is a smooth (linear for small dead time) function of the dead time; check the
        # points around the edge-merge threshold 1e-12 T = 1e-17 s against the line through
        # dead = 0 and dead = 1e-12 s
        p0 = out[0][1]
        slope = [(p - p0) / d_ for (d_, p, _, _) in out if abs(d_ - 1e-12) < 1e-20][0]
        dev = max(abs(p - p0 - slope * d_) / abs(p0) for (d_, p, _, _) in out if d_ <= 1e-13)
        B.true('R3 switch loss linear in the dead time across the 1e-12 T merge threshold '
               '(slope %.3e W/s, max deviation %.2e of P)' % (slope, dev), dev < 1e-8)
        if dev >= 1e-8:
            B.issue('major', 'switching loss not continuous across the 1e-12 T edge-merge threshold',
                    'R3 deviation %.2e' % dev)


# =============================================================================================
# R4 grazing / diodes at threshold
# =============================================================================================
def r4_grazing():
    print('\n--- R4a: HV LCC at 95 kHz, voltage sink swept up to the rectifier conduction boundary')
    from . import verify_spice_lcc as M
    f = 95e3
    T = 1 / f
    # open-circuit rectifier-input peak at 95 kHz = 8476.28 V; conduction needs v_rect > V_o + 2 vf
    # -> boundary at V_o = 8456.3 V (the capacitor-holding regime is just below it)
    Vos = [8000.0, 8250.0, 8300.0, 8350.0, 8380.0, 8400.0, 8420.0, 8440.0, 8450.0, 8455.0, 8456.2,
           8460.0, 8480.0]
    out = {}
    for mode in ('original', 'candidate fixes'):
        ctx = V.candidate_fixes() if mode != 'original' else _nullctx()
        n_fail = n_viol = 0
        fails = []
        with ctx:
            for Vo in Vos:
                d = M.build(Vo)
                sim = P.Simulator(d.ckt, T, P.fullbridge(T, dead=150e-9))
                res, err = V.try_run(sim.steady_state, x0=M.consistent_x0(sim, 48.0, Vo))
                if err:
                    n_fail += 1
                    fails.append('Vo=%.0f %s' % (Vo, err.split(':')[0]))
                    continue
                (wv, dv, tv), (wi, di, ti) = audit(res)
                out[(mode, Vo)] = res
                B.note('[%s] Vo %.0f: I_o %.6e A, it %d, audit %.1e V (%s) / %.1e A (%s)'
                       % (mode, Vo, res.avg('Vo.i'), res.info['iterations'], wv, dv, wi, di))
                if wv > 1e-6 * Vo or wi > 1e-6:
                    n_viol += 1
                    B.issue('critical', 'steady state with violated diode complementarity (missed '
                            'event) at the LCC conduction boundary [%s]' % mode,
                            'Vo=%.0f: %s exceeds vf by %.4g V at t=%.4g s' % (Vo, dv, wv, tv))
        B.true('R4a [%s] %d/%d boundary points solved (failures: %s), %d with complementarity '
               'violations' % (mode, len(Vos) - n_fail, len(Vos), '; '.join(fails) or '-', n_viol),
               n_fail == 0 and n_viol == 0)
        if n_fail:
            B.issue('critical', 'HV LCC at 95 kHz, light-load band below the conduction boundary '
                    '(capacitor-holding regime): steady_state fails at %d of %d points [%s]'
                    % (n_fail, len(Vos), mode), 'verify_pwlsim_random.py R4a: %s' % '; '.join(fails))
    # ngspice reference at 8420 V, started from the candidate-fix orbit (30 periods, T/100000)
    Vo = 8420.0
    ref = out.get(('candidate fixes', Vo))
    if ref is not None:
        d = M.build(Vo)
        cir = os.path.join(V.SPICE_DIR, 'lcc_boundary_8420.cir')
        d.netlist(cir, T, P.fullbridge(T, dead=150e-9), ref.state('start'), 30, ['i(VVo)'],
                  nsave=2, tmax_div=100000, reltol=1e-6)
        rc, dt, outp = V.run_ngspice(cir, timeout=3000)
        if os.path.exists(cir[:-4] + '.dat'):
            dat = V.read_wrdata(cir[:-4] + '.dat')
            w1 = V.window(dat, 29 * T, 30 * T)
            w0 = V.window(dat, 28 * T, 29 * T)
            io1, io0 = V.sp_avg(w1['time'], w1['i(VVo)']), V.sp_avg(w0['time'], w0['i(VVo)'])
            B.note('ngspice at Vo = 8420 V (30 periods from the orbit, T/100000, %.0f s): I_o %.9e A '
                   '(previous period %.9e)' % (dt, io1, io0))
            B.check('R4a I_o at 8420 V: pwlsim (candidate fixes) vs ngspice', ref.avg('Vo.i'), io1,
                    rtol=2e-5)
            if ('original', Vo) not in out:
                B.note('the unmodified engine has no solution at 8420 V, where the true orbit carries '
                       'I_o = %.4e A' % io1)
    # transient at 8420 V from the converged 8350 V orbit (unmodified engine)
    sim0 = P.Simulator(M.build(8350.0).ckt, T, P.fullbridge(T, dead=150e-9))
    r0, err = V.try_run(sim0.steady_state, x0=M.consistent_x0(sim0, 48.0, 8350.0))
    if r0 is not None:
        sim = P.Simulator(M.build(Vo).ckt, T, P.fullbridge(T, dead=150e-9))
        x = dict(r0.state('start'))
        for j in '5678':
            x['Cj%s.v' % j] -= (Vo - 8350.0) / 2
        rt, err = V.try_run(sim.transient, 50 * T, x0=x, key0=r0.key_start)
        if err:
            B.issue('critical', 'transient() at the light-load boundary (HV LCC, 95 kHz, Vo 8420 V) '
                    'crashes', err[:250])
        else:
            B.note('transient at 8420 V from the 8350 V orbit: 50 periods OK')
        # with the candidate fixes, grazing points 8440 ... 8455 V still fail in transient
        with V.candidate_fixes():
            for Vg in (8440.0, 8455.0):
                simg = P.Simulator(M.build(Vg).ckt, T, P.fullbridge(T, dead=150e-9))
                rg, errg = V.try_run(simg.transient, 400 * T, x0=M.consistent_x0(simg, 48.0, Vg),
                                     record=False)
                if errg:
                    B.issue('critical', 'grazing contact (conduction interval -> 0) at Vo = %.0f V: '
                            'transient crashes even with both candidate fixes' % Vg, errg[:220])


class _nullctx(object):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def r4b_short_excursion():
    print('\n--- R4b: short threshold excursion (event shorter than the grid step)')
    # undamped LC tank (Q ~ 1e6) released from v0; diode + sink at V_b = v0 (1 - eps) - vf
    # in transient: the first peak exceeds the threshold for dt = (2/w) sqrt(2 eps)
    fL = 100e3
    w = 2 * math.pi * fL
    Lv = 100e-6
    Cv = 1 / (w * w * Lv)
    v0 = 100.0
    vf = 0.7
    missed = 0
    tested = 0
    for eps in (1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5):
        for ph in (0.0, 0.13, 0.29, 0.47, 0.71, 0.88):
            ck = P.Circuit('graze')
            ck.C('C', 'a', '0', Cv, v0=v0)
            ck.L('L', 'a', 'b', Lv)
            ck.R('R', 'b', '0', 1e-6)
            ck.D('D', 'a', 'k', vf=vf, ron=1.0, roff=1e12)
            ck.V('Vb', 'k', '0', v0 * (1 - eps) - vf)
            # period chosen so that the grid phase relative to the tank peak varies with ph
            Tsim = (1.0 + ph) / fL
            sim = P.Simulator(ck, Tsim, {})
            # the tank starts at its peak v0 (> threshold!): start instead from the opposite peak
            res, err = V.try_run(sim.transient, 1.0 / fL, x0={'C.v': -v0, 'L.i': 0.0})
            if err:
                B.note('eps %.0e ph %.2f: %s' % (eps, ph, err[:120]))
                continue
            tested += 1
            on = [e_ for e_ in res.events if any(c_[0] == 'D' and c_[2] == 1 for c_ in e_['changes'])]
            t_exp = (math.pi - math.acos(min(1.0, (v0 * (1 - eps)) / v0))) / w  # v(t)=-v0 cos(wt)
            if not on:
                missed += 1
                B.note('eps %.0e grid-phase %.2f: diode turn-on MISSED (analytic crossing at %.6e s, '
                       'excursion %.3e s, grid step %.3e s)' % (eps, ph, t_exp,
                                                                2 * math.sqrt(2 * eps) / w,
                                                                res.sim._dyn(res.sim._alg(
                                                                    res.key0)).h))
            else:
                B.note('eps %.0e grid-phase %.2f: turn-on at %.9e s (analytic %.9e s, diff %.2e s)'
                       % (eps, ph, on[0]['t'], t_exp, on[0]['t'] - t_exp))
    B.true('R4b missed threshold crossings: %d of %d' % (missed, tested), missed == 0)
    if missed:
        B.issue('major', 'state events whose excursion is shorter than one grid step are missed '
                '(grid = 24 points per oscillation): the diode never turns on',
                'verify_pwlsim_random.py R4b: %d of %d cases missed (eps = 1e-3 ... 1e-5 of the peak)'
                % (missed, tested))


# =============================================================================================
# R5 extreme values
# =============================================================================================
def r5_extreme():
    print('\n--- R5: extreme element values')
    # (a) 1 uF at 1 kV discharged by a 1 uOhm switch (tau = 1 ps) next to 1 MOhm, T = 1 ms
    ck = P.Circuit('extreme a')
    ck.V('V', 'p', '0', 1000.0)
    ck.R('Rc', 'p', 'c', 1e3)
    ck.C('C', 'c', '0', 1e-6)
    ck.SW('S', 'c', '0', ron=1e-6, roff=1e15, gate='g')
    ck.R('Rleak', 'c', '0', 1e6)
    T = 1e-3
    sim = P.Simulator(ck, T, {'g': [(0.6 * T, 0.6 * T + 1e-6)]})
    res, err = V.try_run(sim.steady_state)
    if err:
        B.issue('major', 'R5a extreme RC discharge fails', err[:200])
    else:
        # analytic: charging tau = (1k || 1M) * 1 uF, charging from 0 for 0.6T - ... (periodic)
        Rth = 1e3 * 1e6 / (1e3 + 1e6)
        Vth = 1000.0 * 1e6 / (1e3 + 1e6)
        tau = Rth * 1e-6
        ton = 1e-6
        toff = T - ton
        # during on: C discharges into 1 uOhm (tau 1 ps): v -> ~ Vth_on ~ 1000*1e-6/1e3 ~ 1e-6 V
        Ron = 1e-6
        Ron_eq = Ron * Rth / (Ron + Rth)
        Von = 1000.0 * (1 / (1 / 1e6 + 1 / Ron)) / (1e3 + 1 / (1 / 1e6 + 1 / Ron))
        tau_on = Ron_eq * 1e-6
        a_off = math.exp(-toff / tau)
        a_on = math.exp(-ton / tau_on)
        # v(after off) = Vth + (v0 - Vth) a_off ; v(after on) = Von + (v1 - Von) a_on = v0
        v0 = (Von * (1 - a_on) + a_on * Vth * (1 - a_off)) / (1 - a_on * a_off)
        v1 = Vth + (v0 - Vth) * a_off
        E_sw_exact = None
        B.check('R5a capacitor voltage before the 1 uOhm discharge', res.value('C.v', 'start')
                if False else max(res.peak('C.v')['max'], 0.0), v1, rtol=1e-7)
        # energy dissipated in the switch per period ~ 1/2 C (v1^2 - v0^2) (+ tiny source part)
        Esw = res.energy('S')
        B.check('R5a switch energy vs 1/2 C v^2 (source part < 1e-6)', Esw, 0.5 * 1e-6 * (v1 ** 2 - v0 ** 2),
                rtol=2e-6)
        B.note('R5a balance rel %.1e' % res.balance()['rel'])
    # (b) time scaling of a resonant circuit over 18 decades of T: identical normalized results
    base = None
    for T in (1e-9, 1e-6, 1e-3, 1.0, 1e3):
        ck = P.Circuit('SRC scaled')
        ck.V('Vin', 'p', '0', 100.0)
        body = dict(vf=0.7, ron=1e-2, roff=1e8)
        for q, dn, sn, g in (('Q1', 'p', 'a', 'g1'), ('Q2', 'a', '0', 'g2'), ('Q3', 'p', 'b', 'g3'),
                             ('Q4', 'b', '0', 'g4')):
            ck.mosfet(q, dn, sn, g, 0.05, coss=T * 1e-4, body=body, roff=1e8)
        ck.L('Lr', 'a', 'x', T * 10.0 / (2 * math.pi) / 0.9)
        ck.C('Cr', 'x', 'y', T / (2 * math.pi * 10.0) / 0.9)
        for dn_, a_, k_ in (('D1', 'y', 'o'), ('D2', 'b', 'o'), ('D3', '0', 'y'), ('D4', '0', 'b')):
            ck.D(dn_, a_, k_, vf=0.7, ron=1e-2, roff=1e9)
        ck.V('Vo', 'o', '0', 60.0)
        sim = P.Simulator(ck, T, P.fullbridge(T, dead=0.01 * T))
        res, err = V.try_run(sim.steady_state)
        if err:
            B.issue('major', 'R5b scaled SRC fails at T = %g s' % T, err[:200])
            continue
        m = np.array([res.avg('Vo.i'), res.rms('Lr.i'), res.power('Q1'), res.power('D1')])
        if base is None:
            base = m
        e = np.max(np.abs(m - base) / np.abs(base))
        B.true('R5b SRC at T = %g s: max rel diff vs T = 1 ns %.2e (tol_t = %.1e s)'
               % (T, e, sim.tol_t), e < 1e-7)
        if e >= 1e-7:
            B.issue('major', 'results depend on the absolute time scale (T = %g s vs 1 ns): %.2e'
                    % (T, e), 'R5b')


# =============================================================================================
# R6 crash-rate survey
# =============================================================================================
def r6_survey(n_lcc=120, n_cw=40, n_pp=30, seed=7):
    print('\n--- R6: crash-rate survey over random operating points')
    from . import verify_spice_lcc as M
    from . import verify_spice_cw as CWm
    from . import verify_spice_pushpull as PP
    rng = random.Random(seed)
    tally = {}
    examples = {}
    viol = []
    t_all = []

    all_fail = []

    def rec(cls, txt):
        tally[cls] = tally.get(cls, 0) + 1
        examples.setdefault(cls, txt)
        if not cls.endswith(' ok'):
            all_fail.append(txt[:150])

    for i in range(n_lcc):
        f = rng.uniform(40e3, 140e3)
        Vo = rng.uniform(300.0, 10000.0)
        dead = rng.uniform(50e-9, 400e-9)
        shift = rng.uniform(0.0, 0.35) * (0.5 / f) if rng.random() < 0.5 else 0.0
        T = 1 / f
        d = M.build(Vo)
        sim = P.Simulator(d.ckt, T, P.fullbridge(T, dead=dead, shift=shift))
        t0 = time.perf_counter()
        res, err = V.try_run(sim.steady_state, x0=M.consistent_x0(sim, 48.0, Vo))
        t_all.append(time.perf_counter() - t0)
        tagp = 'LCC f=%.1fk Vo=%.0f dead=%.0fns shift=%.2fus' % (f / 1e3, Vo, dead * 1e9, shift * 1e6)
        if err:
            rec('LCC ' + err.split(':')[0] + (' (no consistent config)' if 'no consistent' in err
                                             else ''), tagp + ': ' + err[:200])
            continue
        (wv, dv, tv), (wi, di, ti) = audit(res, npts=24)
        if wv > 1e-6 * max(Vo, 48.0) or wi > 1e-6:
            viol.append((tagp, wv, dv, wi, di))
            rec('LCC solved but complementarity violated', '%s: v_ak-vf %.3g V (%s), i %.3g A (%s)'
                % (tagp, wv, dv, -wi, di))
        else:
            rec('LCC ok', tagp)
    for i in range(n_cw):
        f = rng.uniform(25e3, 60e3)
        RL = math.exp(rng.uniform(math.log(2e5), math.log(5e7)))
        T = 1 / f
        d = CWm.build(RL=RL)
        sim = P.Simulator(d.ckt, T, P.halfbridge(T, 0.5, rng.uniform(80e-9, 300e-9)))
        t0 = time.perf_counter()
        res, err = V.try_run(sim.steady_state, x0={'Q1.coss.v': 24.0, 'Q2.coss.v': 24.0})
        t_all.append(time.perf_counter() - t0)
        tagp = 'CW f=%.1fk RL=%.3g' % (f / 1e3, RL)
        if err:
            rec('CW ' + err.split(':')[0] + (' (no consistent config)' if 'no consistent' in err
                                            else ''), tagp + ': ' + err[:200])
            continue
        (wv, dv, tv), (wi, di, ti) = audit(res, npts=24)
        if wv > 1e-6 * 1e4 or wi > 1e-6:
            rec('CW solved but complementarity violated', '%s: %.3g V (%s), %.3g A (%s)'
                % (tagp, wv, dv, -wi, di))
        else:
            rec('CW ok', tagp)
    for i in range(n_pp):
        f = rng.uniform(30e3, 70e3)
        RL = math.exp(rng.uniform(math.log(5e4), math.log(3e6)))
        D = rng.uniform(0.3, 0.8)
        T = 1 / f
        d = PP.build(RL=RL)
        sim = P.Simulator(d.ckt, T, PP.gates(T, D=D))
        t0 = time.perf_counter()
        res, err = V.try_run(sim.steady_state, x0={'Qb.coss.v': 48.0})
        t_all.append(time.perf_counter() - t0)
        tagp = 'PP f=%.1fk RL=%.3g D=%.2f' % (f / 1e3, RL, D)
        if err:
            rec('PP ' + err.split(':')[0] + (' (no consistent config)' if 'no consistent' in err
                                            else ''), tagp + ': ' + err[:200])
            continue
        (wv, dv, tv), (wi, di, ti) = audit(res, npts=24)
        if wv > 1e-6 * 1e4 or wi > 1e-6:
            rec('PP solved but complementarity violated', '%s: %.3g V (%s), %.3g A (%s)'
                % (tagp, wv, dv, -wi, di))
        else:
            rec('PP ok', tagp)
    for k_ in sorted(tally):
        B.note('R6 %-48s %4d   e.g. %s' % (k_, tally[k_], examples[k_][:230]))
    for txt in all_fail:
        B.note('R6 failing case: %s' % txt)
    n_tot = n_lcc + n_cw + n_pp
    n_ok = sum(v for k_, v in tally.items() if k_.endswith(' ok'))
    B.note('R6 cpu per steady state: median %.2f s, max %.2f s' % (float(np.median(t_all)),
                                                                   max(t_all)))
    B.true('R6 %d of %d random realistic operating points solved and audited clean' % (n_ok, n_tot),
           n_ok == n_tot)
    for k_ in sorted(tally):
        if not k_.endswith(' ok'):
            B.issue('critical', 'crash survey: %s in %d of %d random operating points'
                    % (k_, tally[k_], {'LCC': n_lcc, 'CW ': n_cw, 'PP ': n_pp}.get(k_[:3], n_tot)),
                    examples[k_][:300])
    return tally


# =============================================================================================
# R7 nonlinear (PWL) C_oss(V) on the HV LCC
# =============================================================================================
def r7_pwl_coss():
    print('\n--- R7: HV LCC with PWL C_oss(V) = 4 nF/sqrt(1 + V/2 V) + 0.3 nF (14 breakpoints)')
    from . import verify_spice_lcc as M
    p = M.PAR
    T = 1e-5
    g = P.fullbridge(T, dead=150e-9)
    vv = np.array([0, 2, 5, 10, 15, 20, 25, 30, 35, 40, 50, 60, 80, 100.0])
    cc = 4e-9 / np.sqrt(1 + vv / 2.0) + 0.3e-9
    qv = P.qv_from_cv(vv, cc)

    def build(rbus, cj_loops):
        d = V.Dual('lcc cq')
        c = d.ckt
        if rbus:
            c.V('Vin', 'pv', '0', p['Vin'])
            c.R('Rbus', 'pv', 'p', rbus)
        else:
            c.V('Vin', 'p', '0', p['Vin'])
        body = dict(vf=p['bvf'], ron=p['bron'], roff=p['broff'])
        for q, dn, sn, gg in (('Q1', 'p', 'a', 'g1'), ('Q2', 'a', '0', 'g2'), ('Q3', 'p', 'b', 'g3'),
                              ('Q4', 'b', '0', 'g4')):
            c.mosfet(q, dn, sn, gg, p['ron'], coss=qv, body=body, roff=p['roff'])
        c.C('Cr', 'a', 'a1', p['Cr'])
        c.R('Rcr', 'a1', 'a2', p['Rcr'])
        c.R('Rp', 'a2', 'a3', p['Rp'])
        d.xfmr('T1', [('a3', 'b', 20, p['Ls1']), ('s2', 's0', 1000, p['Ls2'])], p['Lm'])
        c.R('Rs', 's2', 'r1', p['Rs'])
        c.C('Cs', 'r1', 's0', p['Cs'])
        for nm, a_, k_ in (('D5', 'r1', 'op'), ('D6', 's0', 'op'), ('D7', '0', 'r1'),
                           ('D8', '0', 's0')):
            c.D(nm, a_, k_, vf=p['dvf'], ron=p['dron'], roff=p['droff'])
            if cj_loops:
                c.C('Cj' + nm[1], a_, k_, p['Cj'])
            else:
                c.R('Rj' + nm[1], a_, 'j' + nm[1], 5.0)
                c.C('Cj' + nm[1], 'j' + nm[1], k_, p['Cj'])
        c.V('Vo', 'op', '0', 4000.0)
        return c

    def x0c(sim):
        x0 = dict.fromkeys(sim.state_names, 0.0)
        net = sim.net
        for q in ('Q1', 'Q2', 'Q3', 'Q4'):
            ci = [e.name for e in net.cq_el].index(q + '.coss')
            x0[q + '.coss.q'] = net.cq_q_of_v(ci, 24.0)
        for j in '5678':
            x0['Cj%s.v' % j] = -2000.0
        return x0

    n_ok = n = 0
    for mode in ('original', 'candidate fixes'):
        ctx = V.candidate_fixes() if mode != 'original' else _nullctx()
        with ctx:
            for rbus in (0.0, 2e-3):
                for cjl in (True, False):
                    for start in ('consistent', 'default'):
                        sim = P.Simulator(build(rbus, cjl), T, g)
                        r, err = V.try_run(sim.steady_state,
                                           x0=(x0c(sim) if start == 'consistent' else None))
                        n += mode == 'original'
                        n_ok += (r is not None) and mode == 'original'
                        B.true('R7 [%s] Rbus %g, C_j loops %s, %s start: %s' % (
                            mode, rbus, cjl, start,
                            ('OK I_o %.6e, %d it, %d configs, %d events/T, %.2f s'
                             % (r.avg('Vo.i'), r.info['iterations'], r.info['configs'],
                                r.info['events_per_period'], r.info['cpu_total_s'])) if r
                            else err[:120]), r is not None)
    if n_ok < n:
        B.issue('critical', 'HV LCC with PWL (nonlinear) C_oss(V): steady_state fails in %d of %d '
                'variants (with/without bus resistance, with/without C_j loops, consistent/default '
                'start)' % (n - n_ok, n), 'verify_pwlsim_random.py R7')


# =============================================================================================
# R8 reproducible diagnosis of 'no consistent diode configuration' (tolerance-band mismatch)
# =============================================================================================
def _proto_lcc(Vin=48.0, Vo=4000.0, rbus=0.0, rj=0.0):
    """the HV LCC exactly as first built in this verification (element order matters for the
    rounding pattern that makes the failure appear)"""
    c = P.Circuit('lcc proto')
    if rbus > 0:
        c.V('Vin', 'pin', '0', Vin)
        c.R('Rbus', 'pin', 'p', rbus)
    else:
        c.V('Vin', 'p', '0', Vin)
    body = dict(vf=0.8, ron=15e-3, roff=1e8)
    for q, d, s, g in (('Q1', 'p', 'a', 'g1'), ('Q2', 'a', '0', 'g2'), ('Q3', 'p', 'b', 'g3'),
                       ('Q4', 'b', '0', 'g4')):
        c.mosfet(q, d, s, g, ron=8e-3, coss=1e-9, body=body, roff=1e8)
    c.C('Cr', 'a', 'a1', 100e-9)
    c.R('Rcr', 'a1', 'a2', 20e-3)
    c.R('Rp', 'a2', 'a3', 25e-3)
    ks = 190.3e-9
    c.L('Ls1', 'a3', 'pm', ks * 20 ** 2 / 2)
    c.L('Lm', 'pm', 'b', 1688e-9 * 20 ** 2)
    c.XF('T1', [('pm', 'b', 20), ('s1', 's0', 1000)])
    c.L('Ls2', 's2', 's1', ks * 1000 ** 2 / 2)
    c.R('Rs', 's2', 'r1', 100.0)
    c.C('Csx', 'r1', 's0', 13e-12)
    for d, a, k in (('D5', 'r1', 'op'), ('D6', 's0', 'op'), ('D7', '0', 'r1'), ('D8', '0', 's0')):
        c.D(d, a, k, vf=10.0, ron=50.0, roff=1e10)
        if rj > 0:
            c.R('Rj' + d[1], a, 'j' + d[1], rj)
            c.C('Cj' + d[1], 'j' + d[1], k, 2e-12)
        else:
            c.C('Cj' + d[1], a, k, 2e-12)
    c.V('Vo', 'op', '0', Vo)
    return c


def r8_band_diagnosis():
    print('\n--- R8: diagnosis of "no consistent diode configuration" (voltage band vs current band)')
    cases = [('LCC 70 kHz, Vo 3 kV (HV diode D6, r_on 50 Ohm)', dict(Vo=3000.0), True),
             ('LCC 70 kHz, Vo 4 kV, 2 mOhm bus R, 5 Ohm C_j series R (body diode, r_on 15 mOhm)',
              dict(rbus=2e-3, rj=5.0), False)]
    T = 1 / 70e3
    for tag, kw, cons in cases:
        for mode in ('original', 'candidate fixes'):
            ctx = V.candidate_fixes() if mode != 'original' else _nullctx()
            with ctx:
                sim = P.Simulator(_proto_lcc(**kw), T, P.fullbridge(T, dead=150e-9))
                net = sim.net
                orig = sim._resolve
                diag = []

                def res_(z, key, forced=(), _o=orig, _s=sim, _d=diag):
                    try:
                        return _o(z, key, forced)
                    except P.PWLError as e:
                        names = [x.name for x in _s.net.d_el]
                        a = _s._alg(tuple(key))
                        for j in _s._violations(a, z, tuple(key)):
                            for flip in (0, 1):
                                kk = list(key)
                                kk[_s.net.nsw + j] = flip
                                aa = _s._alg(tuple(kk))
                                f_ = aa.M @ z
                                _d.append('%s %s: i = %.4e A, v - vf = %.4e V, di/dt = %.3e A/s, '
                                          'dv/dt = %.3e V/s, violations %s' % (
                                              names[j], 'on ' if flip else 'off', (aa.Ydi @ z)[j],
                                              (aa.Ydv @ z)[j], (aa.Ydi @ f_)[j], (aa.Ydv @ f_)[j],
                                              [names[q] for q in _s._violations(aa, z, tuple(kk))]))
                        _d.append('circuit scales V %.4g V, I %.4g A; event time tolerance %.3g s'
                                  % (_s._scales_vi[0], _s._scales_vi[1], _s.tol_t))
                        raise
                sim._resolve = res_
                x0 = None
                if cons:
                    x0 = dict.fromkeys(sim.state_names, 0.0)
                    for q in ('Q1', 'Q2', 'Q3', 'Q4'):
                        x0[q + '.coss.v'] = 24.0
                    for j in '5678':
                        x0['Cj%s.v' % j] = -kw.get('Vo', 4000.0) / 2
                r, err = V.try_run(sim.steady_state, x0=x0)
                B.true('R8 [%s] %s: %s' % (mode, tag, ('solved, I_o %.6e A' % r.avg('Vo.i')) if r
                                           else err[:110]), r is not None)
                for ln in diag[:5]:
                    B.note('R8 [%s]   %s' % (mode, ln))
                if err and mode == 'original' and 'no consistent' in err:
                    B.issue('critical', '"no consistent diode configuration" at a diode turn-on: the '
                            'off state is judged "at threshold and rising" (voltage band from the '
                            'global V scale) while the on state is judged "current negative" '
                            '(current band from the global I scale); %s' % tag,
                            'verify_pwlsim_random.py R8: ' + ' | '.join(diag[:3]))


def main():
    if V.NGSPICE is None:
        print('SKIP verify_pwlsim_random: %s' % V.TP.skip_reason('ngspice'))
        return
    which = sys.argv[1:] or ['r1', 'r2', 'r3', 'r4', 'r5', 'r6', 'r7', 'r8']
    if 'r1' in which:
        r1_random_vs_ngspice()
    if 'r2' in which:
        r2_invariance()
    if 'r3' in which:
        r3_deadtime()
    if 'r4' in which:
        r4_grazing()
        r4b_short_excursion()
    if 'r5' in which:
        r5_extreme()
    if 'r6' in which:
        r6_survey()
    if 'r7' in which:
        r7_pwl_coss()
    if 'r8' in which:
        r8_band_diagnosis()
    B.summary()


if __name__ == '__main__':
    main()
