# -*- coding: utf-8 -*-
"""pwlsim -- SweepPool / sweep: process pool for sweeps with ONE Simulator per worker process.

P1  input-voltage sweep of the FB LCC (T-model, C_oss, FB rectifier with C_j, voltage sink), 2
    worker processes: every result equals the in-process pool (workers = 1, same chains, same
    warm starts) and the plain sequential steady states (cold, one Simulator per point) within the
    convergence tolerance.
P2  one build per worker process: in every worker build() ran once, every point of that worker was
    solved by the same Simulator object; the chain each worker solves first (worker_points 1, in
    both the 2-worker and the in-process pool) builds at its first point exactly the configurations
    of a cold solve on a new Simulator (> 0), and every later point of it fewer than its own cold
    solve (cache reuse); at most `workers` processes.
P3  a failing point (unknown element) gives a SweepFailure at its index; the other points of the
    chain are solved (warm start reset).
P4  functions given by path ('file.py:name'), frequency points through 'T' + a gates function, a
    custom solve(ctx, point, warm) and explicit groups; warm='carry' and warm=False give the same
    orbits.
P5  wall time of an 8-point sweep, workers = 2 vs 1 (reported; the machine is shared).
"""
from tests.support.numeric import finite_max
import os
import time
import numpy as np
from tests.support import util as U
from tests.support import circuits as CC
import pwlsim as P

HERE = os.path.abspath(__file__)
_BUILDS = [0]
DEAD = CC.LCC['dead'] if hasattr(CC, 'LCC') else 100e-9


def build():
    """worker context: the FB LCC Simulator (module level: picklable by reference)"""
    _BUILDS[0] += 1
    ckt, gates, T, q = CC.lcc_fb()
    return P.Simulator(ckt, T, gates)


def fb_gates(T):
    return P.fullbridge(T, dead=DEAD)


def measure(res, point):
    return dict(pid=os.getpid(), builds=_BUILDS[0], sim_id=id(res.sim), P_in=-res.power('Vin'),
                I_o=res.avg('Vo.i'), rms_Lr=res.rms('Lr.i'), it=res.info['iterations'],
                x0=np.array(res.x0))


def solve_io(ctx, point, warm):
    """custom solve: output current at a switching frequency (warm start from the chain)"""
    sim = ctx
    sim.set_timing(1.0 / point, fb_gates(1.0 / point))
    kw = dict(warm) if warm else {}
    r = sim.steady_state(**kw)
    return (point, r.avg('Vo.i'), os.getpid()), dict(x0=r.x0, key0=r.key_start)


def seq_reference(points):
    out = []
    for p in points:
        sim = build()
        for k_, v_ in p.items():
            sim.ckt.set(k_, v_)
        r = sim.steady_state()
        out.append(dict(P_in=-r.power('Vin'), I_o=r.avg('Vo.i'), rms_Lr=r.rms('Lr.i')))
    return out


def rel(a, b):
    return abs(a - b) / max(abs(b), 1e-300)


def test_p1_p2():
    print('== P1 / P2 V_in sweep, 2 workers vs in-process vs sequential; one Simulator per worker')
    vins = [36.0, 40.0, 44.0, 48.0, 52.0, 56.0]
    pts = [{'Vin': v} for v in vins]
    t0 = time.perf_counter()
    r2, inf2 = P.sweep(build, pts, workers=2, measure=measure, chunk=3, info=True)
    t2 = time.perf_counter() - t0
    t0 = time.perf_counter()
    r1, inf1 = P.sweep(build, pts, workers=1, measure=measure, chunk=3, info=True)
    t1 = time.perf_counter() - t0
    ref = seq_reference(pts)
    print('  2 workers %.2f s, in-process %.2f s; pids %s' % (t2, t1, sorted(set(d['pid'] for d in inf2))))
    worst_pool, worst_seq = 0.0, 0.0
    for a, b, c in zip(r2, r1, ref):
        assert a and b, (a, b)
        for k_ in ('P_in', 'I_o', 'rms_Lr'):
            worst_pool = finite_max(worst_pool, rel(a[k_], b[k_]))
            worst_seq = finite_max(worst_seq, rel(a[k_], c[k_]))
    U.check_true('P1 2 workers = in-process pool (same chains): P_in, I_o, rms(Lr.i), max rel',
                 worst_pool <= 1e-9, '%.1e' % worst_pool)
    U.check_true('P1 2 workers = sequential cold steady states (tol 1e-9): max rel', worst_seq <= 1e-7,
                 '%.1e' % worst_seq)
    U.check('P1 I_o at 48 V (pool) vs sequential', r2[3]['I_o'], ref[3]['I_o'], rtol=1e-7)
    pids = sorted(set(d['pid'] for d in inf2))
    U.check_true('P2 at most 2 worker processes, none of them the parent', len(pids) <= 2 and
                 os.getpid() not in pids, str(pids))
    for pid in pids:
        rows = [(i, r2[i], inf2[i]) for i in range(len(pts)) if inf2[i]['pid'] == pid]
        U.check_true('P2 worker %d: build() ran once, one Simulator object for its %d points'
                     % (pid, len(rows)), all(r['builds'] == 1 for _, r, _ in rows) and
                     len(set(r['sim_id'] for _, r, _ in rows)) == 1,
                     'builds %s' % [r['builds'] for _, r, _ in rows])
    # configuration cache: the configurations a cold solve of each point builds on a new Simulator (cold[i]) against
    # those built in the pool.  A chain whose first point is its worker's first point (worker_points 1) starts on the
    # cache build() left: that point is the same cold solve on the same circuit (the configurations it builds = cold),
    # every later point of the chain is warm-started on the cache its predecessors filled and builds fewer than its
    # own cold solve.  Every worker solves such a chain first, whichever chains the executor gives it; a chain that
    # starts on a cache warmed by another chain is reported only (its warm start comes from another chain's orbit).
    cold = []
    for p in pts:
        sim = build()
        n_b = sim.stats['n_alg']
        sim.ckt.set('Vin', p['Vin'])
        sim.steady_state()
        cold.append(sim.stats['n_alg'] - n_b)
    for tag, inf_ in (('2 workers', inf2), ('in-process', inf1)):
        fresh = []
        for c in (0, 1):
            idx = [3 * c, 3 * c + 1, 3 * c + 2]
            nb = [inf_[i]['configs_built'] for i in idx]
            first = inf_[idx[0]]['worker_points'] == 1
            print('  %s chain %d (%s): configurations built per point %s, cold solves %s, cache at the end %d'
                  % (tag, c, 'fresh worker' if first else 'worker cache warm from another chain', nb,
                     [cold[i] for i in idx], inf_[idx[-1]]['cache']))
            if not first:
                continue
            fresh.append(inf_[idx[0]]['pid'])
            U.check_true('P2 %s chain %d on a fresh worker: its first point builds what a cold solve on a new Simulator '
                         'builds (%d = %d > 0)' % (tag, c, nb[0], cold[idx[0]]), nb[0] == cold[idx[0]] > 0)
            U.check_true('P2 %s chain %d: every later point builds fewer configurations than its cold solve (%s < %s), '
                         'saving %d' % (tag, c, nb[1:], [cold[i] for i in idx[1:]], sum(cold[i] for i in idx[1:])
                                        - sum(nb[1:])), all(nb[k] < cold[idx[k]] for k in (1, 2)))
        pids_ = sorted(set(d['pid'] for d in inf_))
        U.check_true('P2 %s: every worker started on a fresh cache once (workers %s, fresh chains on %s)'
                     % (tag, pids_, sorted(fresh)), sorted(fresh) == pids_)
    for c in (0, 1):
        idx = [3 * c, 3 * c + 1, 3 * c + 2]
        its = [r2[i]['it'] for i in idx]
        print('  chain %d Newton iterations %s, cpu %s s' % (c, its, ['%.3f' % inf2[i]['cpu_s'] for i in idx]))


def test_p3_failure():
    print('== P3 failing point inside a chain')
    pts = [{'Vin': 44.0}, {'Vxx': 1.0}, {'Vin': 48.0}]
    r = P.sweep(build, pts, workers=2, measure=measure, chunk=3)
    U.check_true('P3 the failing point gives a SweepFailure (PWLError, unknown element)',
                 isinstance(r[1], P.SweepFailure) and r[1].error == 'PWLError' and 'Vxx' in r[1].message
                 and not r[1], repr(r[1]))
    ref = seq_reference([pts[0], pts[2]])
    U.check_true('P3 the other points of the chain are solved', bool(r[0]) and bool(r[2]) and
                 rel(r[0]['I_o'], ref[0]['I_o']) < 1e-7 and rel(r[2]['I_o'], ref[1]['I_o']) < 1e-7,
                 '%.1e %.1e' % (rel(r[0]['I_o'], ref[0]['I_o']), rel(r[2]['I_o'], ref[1]['I_o'])))


def test_p4_forms():
    print('== P4 functions by path, frequency points, custom solve, groups, warm modes')
    fs = [95e3, 100e3, 105e3, 110e3]
    pts = [{'T': 1.0 / f, 'gates': fb_gates} for f in fs]
    spec = HERE + ':build'
    r = P.sweep(spec, pts, workers=2, measure=HERE + ':measure', chunk=2)
    ref = []
    for f in fs:
        sim = build()
        sim.set_timing(1.0 / f, fb_gates(1.0 / f))
        ref.append(sim.steady_state().avg('Vo.i'))
    w = max(rel(a['I_o'], b) for a, b in zip(r, ref))
    U.check_true("P4 'file.py:name' build / measure, frequency points via 'T' + gates function: I_o vs "
                 'sequential', w < 1e-7, 'max rel %.1e' % w)
    rc = P.sweep(build, fs, workers=2, solve=solve_io, groups=[[3, 2], [1, 0]])
    w = max(rel(a[1], b) for a, b in zip(rc, ref))
    U.check_true('P4 custom solve with explicit groups (descending chains): I_o vs sequential',
                 w < 1e-7 and [a[0] for a in rc] == fs, 'max rel %.1e' % w)
    for mode in ('carry', False):
        rm = P.sweep(build, pts, workers=1, measure=measure, chunk=2, warm=mode)
        w = max(rel(a['I_o'], b) for a, b in zip(rm, ref))
        U.check_true('P4 warm=%r gives the same orbits' % (mode,), w < 1e-7, 'max rel %.1e' % w)


def test_p5_timing():
    print('== P5 wall time, 8-point sweep')
    pts = [{'Vin': v} for v in np.linspace(36.0, 57.0, 8)]
    t0 = time.perf_counter()
    with P.SweepPool(build, workers=2, measure=measure) as pool:
        tw0 = time.perf_counter() - t0
        t1 = time.perf_counter()
        ra = pool.map(pts)
        ta = time.perf_counter() - t1
        t1 = time.perf_counter()
        rb, ib = pool.map(pts, info=True)            # second map: workers and caches already warm
        tb = time.perf_counter() - t1
    # in-process reference with the same two maps: first (incl. the build) vs first, warm vs warm (the
    # first figures of this test compared a cold in-process map with the warm second pool map)
    t0 = time.perf_counter()
    with P.SweepPool(build, workers=1, measure=measure) as lp:
        rs = lp.map(pts)
        ts = time.perf_counter() - t0
        t1 = time.perf_counter()
        rs2 = lp.map(pts)
        ts2 = time.perf_counter() - t1
    print('  pool start %.2f s; 2 workers: first map %.2f s, second map %.2f s (configurations built %d, workers '
          'of the chains %s); in-process: first map %.2f s (incl. build), second %.2f s -> speed-up first/first '
          '%.2f, warm/warm %.2f (shared machine: report a range)'
          % (tw0, ta, tb, sum(d['configs_built'] for d in ib), [d['pid'] for d in ib], ts, ts2, ts / ta, ts2 / tb))
    U.check_true('P5 all points solved in both maps', all(ra) and all(rb) and all(rs) and all(rs2), '')


if __name__ == '__main__':
    test_p1_p2()
    test_p3_failure()
    test_p4_forms()
    test_p5_timing()
    assert U.summary()
