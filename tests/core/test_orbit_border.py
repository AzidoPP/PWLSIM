"""The monodromy of periodic orbits and the border test (periodic.classify_orbit), both backends.

1. saltation against differences: on cases with state-dependent events the exact monodromy of the engine (the
   product of propagators and saltation matrices) equals central differences of the engine's own period map
   (several step sizes; below some step the event-time resolution limits the differences), and the multiplier
   equals the closed form where one exists (peak-current mode: -D / (1 - D)).
2. a grazing orbit: a random circuit with a clamped integrator whose orbit touches its limit with a contact of zero
   duration.  Its period map is piecewise smooth there: on the contact side the clamp removes the integrator state
   (stable, 0.917), on the free side it does not (growing, 1.662).  orbit='any' classifies it 'grazing' with these
   two sides on both backends, whichever side the realized trajectory is on; the exact Jacobian at start states
   displaced into each side converges to the reported side as the displacement shrinks; inside each side the
   exact Jacobian equals the differences of the period map.  A plain solve does not return it: the time evolution
   reaches it and a second grazing orbit, each attracting from its contact side and left along its free side
   (UnstableOrbitError naming the grazing orbits, both backends).

usage: python -B -m tests.core.test_orbit_border"""
from __future__ import annotations

import os

for _v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[_v] = '1'

import warnings  # noqa: E402

import numpy as np  # noqa: E402
import pwlsim as P  # noqa: E402
from pwlsim.periodic import probe_direction  # noqa: E402

INF = float('inf')
BACKENDS = ('python', 'cpp')


def random_segment_circuit(seed):
    """random circuit with segment elements and mode blocks (resistive network driven by a sine, PWL resistors and
    inductors, limiters, PWL maps, rate limiters, clamped integrators, gated switches)"""
    rng = np.random.RandomState(seed)
    T = float(10 ** rng.uniform(-3, -1))
    nn = int(rng.randint(3, 6))
    nodes = ['n%d' % k for k in range(1, nn + 1)]
    c = P.Circuit()
    c.V('Vs', 'src', '0', P.Sine(float(rng.uniform(1, 5)), 1.0 / T))
    c.R('Rin', 'src', nodes[0], float(10 ** rng.uniform(-0.5, 1.5)))
    for k, nd in enumerate(nodes):
        other = '0' if k == 0 else str(rng.choice(['0'] + nodes[:k]))
        c.R('Rt%d' % k, nd, other, float(10 ** rng.uniform(0.5, 3)))
    count = {}

    def name(kind):
        count[kind] = count.get(kind, 0) + 1
        return '%s%d' % (kind, count[kind])
    gates = {}
    for _ in range(int(rng.randint(3, 8))):
        kd = str(rng.choice(['R', 'C', 'L', 'PWLR', 'PWLR', 'LQ', 'LIM', 'MAP', 'RATE', 'CLAMP', 'SW']))
        a, b = [str(x) for x in rng.choice(['0'] + nodes, size=2, replace=False)]
        if kd == 'R':
            c.R(name('R'), a, b, float(10 ** rng.uniform(0, 3)))
        elif kd == 'C':
            c.C(name('C'), a, b, float(10 ** rng.uniform(-0.5, 1.5) * T / 10))
        elif kd == 'L':
            c.L(name('L'), a, b, float(10 ** rng.uniform(0, 2) * T * 3))
        elif kd == 'PWLR':
            n = int(rng.randint(2, 6))
            vs = np.sort(rng.uniform(-4, 4, n))
            while n > 1 and np.min(np.diff(vs)) < 0.1:
                vs = np.sort(rng.uniform(-4, 4, n))
            rng.uniform(-3, 1, n)                      # (keeps the random sequence of the generator)
            sl = 10 ** rng.uniform(-3, 1, n - 1)
            ii = np.concatenate(([0.0], np.cumsum(sl * np.diff(vs))))
            ii = ii - np.interp(0.0, vs, ii) if vs[0] <= 0 <= vs[-1] else ii
            c.PWLR(name('Rp'), a, b, vs, ii)
        elif kd == 'LQ':
            i1 = float(10 ** rng.uniform(-2, 0))
            L1 = float(10 ** rng.uniform(0, 2) * T * 3)
            L2 = L1 * float(rng.uniform(0.05, 0.9))
            c.LQ(name('Lq'), a, b, [-3 * i1, -i1, i1, 3 * i1],
                 [-L1 * i1 - 2 * i1 * L2, -L1 * i1, L1 * i1, L1 * i1 + 2 * i1 * L2])
        elif kd in ('LIM', 'MAP', 'RATE', 'CLAMP'):
            nm = name(kd.lower()[:3])
            expr = 'v(%s)' % a if a != '0' else 'v(%s)' % b
            if kd == 'LIM':
                lo = float(rng.uniform(-3, -0.2))
                hi = float(rng.uniform(0.2, 3))
                c.Limiter(nm, expr, lo, hi)
            elif kd == 'MAP':
                n = int(rng.randint(2, 6))
                xs = np.sort(rng.uniform(-4, 4, n))
                while np.min(np.diff(xs)) < 0.1:
                    xs = np.sort(rng.uniform(-4, 4, n))
                c.PWLMap(nm, expr, xs, rng.uniform(-3, 3, n))
            elif kd == 'RATE':
                c.RateLimiter(nm, expr, float(10 ** rng.uniform(0, 2) / T), float(10 ** rng.uniform(0, 2) / T))
            else:
                c.Integrator(nm, expr, gain=float(10 ** rng.uniform(-0.5, 1) / T), x0=0.0,
                             lower=float(rng.uniform(-3, -0.1)), upper=float(rng.uniform(0.1, 3)))
            tgt = str(rng.choice(nodes))
            c.E('E_' + nm, 'o_' + nm, '0', nm + '.y0')
            c.R('Rl_' + nm, 'o_' + nm, tgt, float(10 ** rng.uniform(0.5, 2.5)))
        elif kd == 'SW':
            g = 'g%d' % (len(gates) + 1)
            x, y = sorted(rng.uniform(0, 1, 2))
            gates[g] = [(float(x * T), float(y * T))]
            c.SW(name('S'), a, b, float(10 ** rng.uniform(-1, 1)), 1e8, g)
    return c, T, gates


def pcm(backend, D, Ipk=5.0, Vin=10.0, L=10e-6, T=1e-5):
    """peak-current mode: clock pulse sets, comparator resets a reset-dominant latch; output held by a source"""
    c = P.Circuit()
    c.V('Vin', 'in', '0', Vin)
    c.SW('S1', 'in', 'sw', 0.0, INF, 'q')
    c.D('D1', '0', 'sw', 0.0, 0.0, INF)
    c.L('L1', 'sw', 'o', L, i0=3.0)
    c.V('Vo', 'o', '0', D * Vin)
    c.Clock('ck', T, duty=0.01)
    c.Comparator('pk', 'L1.i', Ipk)
    c.Latch('q', 'ck', 'pk')
    return P.Simulator(c, T, {}, backend=backend)


def rectifier(backend):
    """half-wave rectifier with an RC load and a series inductance: diode turn-on and turn-off every period"""
    c = P.Circuit()
    c.V('Vs', 'a', '0', P.Sine(10.0, 1e3))
    c.L('Ls', 'a', 'b', 1e-4)
    c.D('D1', 'b', 'o', 0.7, 0.05, 1e9)
    c.C('Co', 'o', '0', 20e-6)
    c.R('Ro', 'o', '0', 100.0)
    return P.Simulator(c, 1e-3, {}, backend=backend)


def period_jacobians(sim, x0, key0, steps):
    """exact monodromy at (x0, key0) and central differences of the period map for each relative step (scaled by
    max(|x0_i|, 1e-3 max|x0|))"""
    x0 = np.asarray(x0, float)
    n = x0.size
    o = sim.replay(x0, 0.0, sim.T, key0=key0, jac=True)
    assert not o['jac_bad'], 'tangent guard on the orbit'
    J = np.asarray(o['Jz'])[:n, :n]
    sc = np.maximum(np.abs(x0), 1e-3 * max(1e-300, float(np.max(np.abs(x0)))))
    out = []
    for h in steps:
        Jd = np.zeros((n, n))
        for j in range(n):
            d = h * sc[j]
            xp, xm = x0.copy(), x0.copy()
            xp[j] += d
            xm[j] -= d
            Jd[:, j] = (np.asarray(sim.replay(xp, 0.0, sim.T, key0=key0)['x'], float) -
                        np.asarray(sim.replay(xm, 0.0, sim.T, key0=key0)['x'], float)) / (2 * d)
        out.append(float(np.max(np.abs((Jd - J) * (sc[None, :] / sc[:, None])))) / max(1.0, float(np.max(np.abs(J)))))
    return J, out


def test_saltation_against_differences():
    """peak-current mode (D 0.3 and 0.7, closed-form multiplier -D / (1 - D)) and a rectifier: exact monodromy =
    central differences of the period map at steps 1e-3 .. 1e-7, <= 1e-6 at the best step (the difference falls with
    the step until the event-time resolution bisect_rtol divided by the step dominates: the peak-current map is
    linear on its piece, its best step is the largest)"""
    lines = []
    for be in BACKENDS:
        for D in (0.3, 0.7):
            sim = pcm(be, D)
            iv = 5.0 - (10.0 - 10.0 * D) / 10e-6 * 1e-5 * D
            r = sim.steady_state(tol=1e-11, orbit='any', n_init=0, x0={'L1.i': iv - 0.05})
            J, err = period_jacobians(sim, r.x0, None, (1e-3, 1e-5, 1e-7))
            mu = float(np.max(np.abs(np.linalg.eigvals(J))))
            assert abs(mu - D / (1 - D)) <= 1e-9, (be, D, mu)
            assert min(err) <= 1e-6, (be, D, err)
            lines.append('%s pcm D %.1f mu %.12f (closed form %.12f) differences %s'
                         % (be, D, mu, D / (1 - D), ' '.join('%.1e' % e for e in err)))
        sim = rectifier(be)
        r = sim.steady_state(tol=1e-11)
        J, err = period_jacobians(sim, r.x0, r.key0, (1e-3, 1e-5, 1e-7))
        assert min(err) <= 1e-6 and err[-1] <= err[0], (be, err)
        lines.append('%s rectifier differences %s' % (be, ' '.join('%.1e' % e for e in err)))
    print('[PASS] saltation = differences of the period map:\n   ' + '\n   '.join(lines))


GRAZING_SEED = 60078
SIDES = {1: 0.917006898, -1: 1.662188672}       # contact side (stable), free side (growing)


def test_grazing_orbit():
    """the grazing orbit of the random circuit: 'grazing' with the same sides on both backends from orbit='any';
    each side converges to the exact Jacobian of start states displaced into it; inside a side the exact Jacobian
    equals the differences of the map; a plain solve raises UnstableOrbitError naming grazing orbits"""
    c, T, gates = random_segment_circuit(GRAZING_SEED)
    report = []
    xs = {}
    for be in BACKENDS:
        sim = P.Simulator(c, T, gates, backend=be)
        r = sim.steady_state(tol=1e-10, nsamp=40, orbit='any')
        fl = r.info['floquet']
        assert fl['stability'] == 'grazing', (be, fl)
        got = {s['side']: s for s in fl['sides']}
        for side, mu in SIDES.items():
            assert abs(got[side]['mu_max'] - mu) <= 1e-6, (be, side, got[side])
        assert got[1]['stability'] == 'stable' and got[-1]['stability'] == 'unstable', (be, got)
        xs[be] = np.asarray(r.x0, float)
        report.append('%s sides %.9f / %.9f' % (be, got[1]['mu_max'], got[-1]['mu_max']))
        # the same orbit from route='evolve' with orbit='any' (realized on the contact side): the same report
        r2 = sim.steady_state(tol=1e-10, nsamp=40, orbit='any', route='evolve', x0=r.x0)
        fl2 = r2.info['floquet']
        assert fl2['stability'] == 'grazing', (be, fl2)
        for s in fl2['sides']:
            assert abs(s['mu_max'] - SIDES[s['side']]) <= 1e-6, (be, 'evolve', s)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            try:
                sim.steady_state(tol=1e-10, nsamp=40)
            except P.UnstableOrbitError as e:
                assert 'grazing' in str(e), (be, str(e)[:300])
            else:
                raise AssertionError('%s: the plain solve returned an orbit' % be)
    assert float(np.max(np.abs(xs['python'] - xs['cpp']))) <= 1e-9, (xs['python'] - xs['cpp'])
    # one-sided limits and the map inside each side (Python backend)
    sim = P.Simulator(c, T, gates, backend='python')
    x0 = xs['python']
    n = x0.size
    sc = np.maximum(np.abs(x0), 1e-3 * float(np.max(np.abs(x0))))
    u = probe_direction(n, sc)
    names = list(sim.state_names)
    mus, events = {}, {}
    for s_ in (1, -1):
        mus[s_] = []
        for dist in (1e-5, 1e-7, 1e-9):
            o = sim.replay(x0 + s_ * dist * sc * u, 0.0, T, jac=True)
            mus[s_].append(float(np.max(np.abs(np.linalg.eigvals(np.asarray(o['Jz'])[:n, :n])))))
            events[s_] = o['n_ev']
    assert events[1] != events[-1], events
    for s_ in (1, -1):
        # the side the probe direction reaches: the contact side has the two contact events more
        side = 1 if events[s_] > events[-s_] else -1
        errs = [abs(m - SIDES[side]) for m in mus[s_]]
        assert errs[-1] <= 1e-5 and errs[-1] <= errs[0], (s_, side, mus[s_])
        # inside the side, at a resolved distance: exact = central differences of the map
        xs_ = x0 + s_ * 1e-5 * sc * u
        J, err = period_jacobians(sim, xs_, None, (1e-8, 1e-10))
        assert min(err) <= 1e-5, (s_, err)
        report.append('side %+d (%s): exact multipliers at 1e-5 / 1e-7 / 1e-9 %s; differences inside %s'
                      % (side, 'contact' if side == 1 else 'free', ' '.join('%.7f' % m for m in mus[s_]),
                         ' '.join('%.1e' % e for e in err)))
    assert 'cla1.x0' in names
    print('[PASS] grazing orbit:\n   ' + '\n   '.join(report))


def touch_circuit(kind, d, backend):
    """an RC low-pass of a 1 kHz sine whose output peak (exact for the linear circuit) touches a bound at H = peak
    (1 + d): a Limiter with its output fed back through 0.5 ohm ('limiter'), or an ideal diode clamp to H ('clamp')"""
    T = 1e-3
    tau = 0.4 * T / (2 * np.pi) * 3
    pk = 1.0 / np.sqrt(1 + (2 * np.pi / T * tau) ** 2)
    H = pk * (1.0 + d)
    c = P.Circuit()
    c.V('Vs', 's', '0', P.Sine(1.0, 1 / T))
    c.R('Rs', 's', 'a', 1.0)
    c.C('C', 'a', '0', tau)
    if kind == 'limiter':
        c.Limiter('lim', 'v(a)', -H, H)
        c.E('El', 'o', '0', 'lim.y0')
        c.R('Rf', 'o', 'a', 0.5)
    else:
        c.V('Vh', 'h', '0', H)
        c.D('Dc', 'a', 'h', 0.0, 0.0, float('inf'))
    return P.Simulator(c, T, {}, backend=backend)


def test_touch_borders():
    """borders from the orbit's own record (periodic.border_candidates): a peak that touches a limiter bound or an
    ideal clamp exactly (d = 0; the record shows the guard's interior maximum at zero or a tangent contact) is
    classified on its border on both backends: its sides are reported (two determined sides, both stable) and the
    label is 'stable'; well inside (d = 1e-3) the orbit is smooth (no sides)"""
    out = []
    for kind in ('limiter', 'clamp'):
        for be in BACKENDS:
            r = touch_circuit(kind, 0.0, be).steady_state(orbit='any', route='newton')
            fl = r.info['floquet']
            sides = fl.get('sides') or []
            assert len(sides) == 2 and all(s['stability'] == 'stable' for s in sides), (kind, be, fl)
            # (the sides agree within the resolution of their one-sided derivatives here: the realized side's
            # multiplier is reported, within that resolution of the larger side's)
            mx = max(s['mu_max'] for s in sides)
            assert fl['stability'] == 'stable' and abs(fl['mu_max'] - mx) <= 1e-3 * mx, (kind, be, fl)
            r2 = touch_circuit(kind, 1e-3, be).steady_state(orbit='any', route='newton')
            assert not r2.info['floquet'].get('sides'), (kind, be, r2.info['floquet'])
            out.append('%s %s sides %s' % (kind, be, ['%.6g' % s['mu_max'] for s in sides]))
    print('[PASS] touch borders: ' + '; '.join(out))


def edge_circuit(d, backend):
    """a switched RC (gate on [0, T/2]) whose comparator on the capacitor closes a leak switch while v > threshold;
    threshold = the orbit's peak at the gate edge (leak off) x (1 + d)"""
    T, ton, tau, R, Rd, V = 1e-3, 0.5e-3, 2e-4, 1e3, 1e3, 10.0
    Cv = tau / R
    vinf, tau1 = V * Rd / (R + Rd), R * Rd / (R + Rd) * Cv
    a, b = ton / tau1, (T - ton) / (Rd * Cv)
    v_pk = vinf * (1 - np.exp(-a)) / (1 - np.exp(-a - b))
    c = P.Circuit()
    c.V('Vin', 'in', '0', V)
    c.SW('S1', 'in', 'x', 0.0, INF, 'g')
    c.R('R1', 'x', 'a', R)
    c.C('C', 'a', '0', Cv)
    c.R('Rd', 'a', '0', Rd)
    c.Comparator('cmp', 'C.v', v_pk * (1.0 + d))
    c.SW('S2', 'a', 'm', 1.0, INF, 'cmp')
    c.R('Rm', 'm', '0', 300.0)
    return P.Simulator(c, T, {'g': [(0.0, ton)]}, backend=backend)


def rate_circuit(backend):
    """two rate limiters in a chain on a cosine (the second follows the first), tracking at the shooting origin"""
    T = 1e-2
    c = P.Circuit()
    c.V('Vs', 's', '0', P.Cosine(1.0, 1 / T))
    c.R('Rs', 's', '0', 1.0)
    c.RateLimiter('ra', 'v(s)', 10.0 / T, 10.0 / T)
    c.RateLimiter('rb', 'ra.y0', 10.0 / T, 10.0 / T)
    c.E('Eb', 'o', '0', 'rb.y0')
    c.R('Ro', 'o', 'p', 1.0)
    c.C('Co', 'p', '0', 0.1 * T)
    return P.Simulator(c, T, {}, backend=backend)


def test_edge_and_start_borders():
    """borders the record shows at instants: (a) a comparator whose threshold lies 1e-11 below the capacitor's peak
    at a gate edge fires there for a zero-length pulse; the side without the pulse (perturbed down) has the
    multiplier of the orbit without the leak, the pulse side the leak's: the sides differ, both stable, label
    'stable'; the side beyond a border that lies between the two probes is the outer probe's.  1e-11 above the peak
    the comparator does not fire and the guard is largest at the gate edge (the end of an interval): the same two
    sides.  1e-3 above: no border in reach.  (b) rate limiters
    tracking at the shooting origin: the start rests on their position check; probed along it, the sides agree
    (the perturbation is absorbed): smooth, sides reported"""
    out = []
    for be in BACKENDS:
        fl0 = edge_circuit(1e-3, be).steady_state(orbit='any', route='newton', tol=1e-10).info['floquet']
        assert not fl0.get('sides'), (be, fl0)
        for d in (-1e-11, 1e-11):
            fl = edge_circuit(d, be).steady_state(orbit='any', route='newton', tol=1e-10).info['floquet']
            sides = fl.get('sides') or []
            assert len(sides) == 2 and all(s['stability'] == 'stable' for s in sides), (be, d, fl)
            mus = sorted(s['mu_max'] for s in sides)
            assert fl['stability'] == 'stable' and abs(mus[0] - fl0['mu_max']) <= 1e-6 * max(1.0, fl0['mu_max']) \
                and mus[1] > 10 * mus[0], (be, d, fl, fl0)
            out.append('edge %g %s sides %.6g / %.6g' % (d, be, mus[0], mus[1]))
        fr = rate_circuit(be).steady_state(orbit='any', route='newton', tol=1e-10).info['floquet']
        assert fr['stability'] == 'stable' and len(fr.get('sides') or []) == 2, (be, fr)
        assert abs(fr['sides'][0]['mu_max'] - fr['sides'][1]['mu_max']) <= 1e-6 * max(1.0, fr['mu_max']), (be, fr)
        out.append('rate %s sides %.6g' % (be, fr['mu_max']))
    print('[PASS] edge and start borders: ' + '; '.join(out))


def jump_circuit(d, backend, delay=0.0):
    """a border at the very start of an interval: S1 (gate on [0, T/2]) charges C (10 uF) through R1 1 k, Rd 1 k
    discharges it; S3 (gate on [0.6 T, T)) connects node a to b (Rb 10 k): v(b) jumps from 0 to v(a) at 0.6 T, where
    v(a) falls.  A comparator on v(b) (threshold v_a(0.6 T) of the orbit without it, x (1 + d); propagation delay
    'delay') closes S4, which charges node a from 100 V through 36 k: the added charge grows with the margin, the map
    of the margin has slope ~0.86 without the firing and ~3.3 with it (an unstable side).  v_a(0.6 T) in closed form:
    the orbit of the switched RC without the comparator"""
    T, R1, Rd, Rb, Cv, V = 1e-3, 1e3, 1e3, 1e4, 1e-5, 10.0
    tau_on = R1 * Rd / (R1 + Rd) * Cv
    vinf = V * Rd / (R1 + Rd)
    tau_h = (Rd * Rb / (Rd + Rb)) * Cv
    # v at the period start: v0 -> on for T/2 -> off (Rd) for 0.1 T -> off with Rb for 0.4 T -> v0
    a_on, a_1, a_2 = np.exp(-0.5 * T / tau_on), np.exp(-0.1 * T / (Rd * Cv)), np.exp(-0.4 * T / tau_h)
    v0 = vinf * (1 - a_on) * a_1 * a_2 / (1 - a_on * a_1 * a_2)
    v_te = (vinf + (v0 - vinf) * a_on) * a_1
    c = P.Circuit()
    c.V('Vin', 'in', '0', V)
    c.SW('S1', 'in', 'x', 0.0, INF, 'g')
    c.R('R1', 'x', 'a', R1)
    c.C('C', 'a', '0', Cv)
    c.R('Rd', 'a', '0', Rd)
    c.SW('S3', 'a', 'b', 0.0, INF, 'h')
    c.R('Rb', 'b', '0', Rb)
    c.Comparator('cmp', 'v(b)', v_te * (1.0 + d), delay=delay)
    c.V('Vc', 'vc', '0', 100.0)
    c.SW('S4', 'vc', 'k', 0.0, INF, 'cmp')
    c.R('Rc', 'k', 'a', 36e3)
    return P.Simulator(c, T, {'g': [(0.0, 0.5 * T)], 'h': [(0.6 * T, T)]}, backend=backend)


def test_jump_border():
    """an orbit whose comparator input jumps onto its threshold at a scheduled instant (the border at the very start
    of an interval): within the probe reach (d = 0, 1e-12, 1e-9) its sides are found, one of them unstable
    (multiplier ~3.3), and the plain steady state refuses it; with a propagation delay of 1 us the sides have no
    exact Jacobian and are determined by differences (the firing side ~1.49, the same as a finite-difference map of
    the transient), with the same verdict; 1e-6 above, no border in reach: the
    stable orbit without the firing (multiplier 0.857)"""
    out = []
    for be in BACKENDS:
        for delay in (0.0, 1e-6):
            for d in (0.0, 1e-12, 1e-9):
                fl = jump_circuit(d, be, delay).steady_state(orbit='any', route='newton', tol=1e-10).info['floquet']
                sides = fl.get('sides') or []
                assert fl['stability'] == 'grazing' and len(sides) == 2, (be, delay, d, fl)
                mus = sorted(s['mu_max'] for s in sides)
                lo, hi = (3.0, 3.6) if delay == 0.0 else (1.3, 1.7)
                assert 0.8 < mus[0] < 0.9 and lo < mus[1] < hi, (be, delay, d, fl)
                try:
                    jump_circuit(d, be, delay).steady_state(tol=1e-10)
                except P.UnstableOrbitError:
                    pass
                else:
                    raise AssertionError('%s delay %g d %g: an orbit with an unstable side was accepted' % (be, delay, d))
                out.append('%s %g %g sides %.4g / %.4g' % (be, delay, d, mus[0], mus[1]))
        fl = jump_circuit(1e-6, be).steady_state(tol=1e-10).info['floquet']
        assert fl['stability'] == 'stable' and not fl.get('sides') and abs(fl['mu_max'] - 0.857272) <= 1e-5, (be, fl)
    print('[PASS] jump borders: ' + '; '.join(out))


def test_side_rules():
    """the side rules of the border test on a one-dimensional map with a border at 0 (periodic.classify_orbit with
    its probe): G = 0.5 x on the right (no exact Jacobian there: determined by differences, stable) and 2 x on the left
    (exact, unstable): 'grazing' with an unstable side, not acceptable.  A right side whose difference runs leave its
    pattern: 'undetermined', not acceptable.  A left side whose Jacobian runs fail: 'inadmissible', the orbit acceptable
    on its determined stable side"""
    from pwlsim import periodic as PD
    sc, tol = np.ones(1), 1e-10
    report = lambda J: PD.floquet_report(np.asarray(J, float), sc, 1)

    def probe_for(left_fails=False, fine_right=False):
        def probe(XX, jac):
            x = float(XX[0])
            if x < 0.0:
                if left_fails and jac:
                    return None
                return 'L', np.array([[2.0]]) if jac else None, np.array([2.0 * x])
            sig = ('R', int(x / (PD.BORDER_PROBE_TOLERANCES * tol / 1e4))) if fine_right else 'R'
            return sig, None, np.array([0.5 * x])
        return probe
    out = {}
    for name, kw in (('plain', {}), ('undetermined', dict(fine_right=True)), ('inadmissible', dict(left_fails=True))):
        probe = probe_for(**kw)
        fl = PD.classify_orbit(np.array([[0.5]]), False, False, probe(np.zeros(1), False)[0], np.zeros(1), 1, sc, tol,
                               report, probe)
        out[name] = (fl['stability'], sorted(s['stability'] for s in fl.get('sides', [])), PD.orbit_acceptable(fl))
    assert out['plain'] == ('grazing', ['stable', 'unstable'], False), out
    assert out['undetermined'] == ('grazing', ['undetermined', 'unstable'], False), out
    assert out['inadmissible'] == ('stable', ['inadmissible', 'stable'], True), out
    print('[PASS] side rules: %s' % out)


def test_edge_cell_maximum():
    from types import SimpleNamespace
    from pwlsim import periodic as pd
    # g = -margin - (t - peak)^2. Its largest mesh sample is an endpoint.
    system = SimpleNamespace(M=np.array([[0., 1., 0.], [0., 0., 1.], [0., 0., 0.]]),
                             Cev=np.array([[1., 0., 0.]]))
    margin = 2e-9
    for peak in (.01, .99):
        initial = np.array([-margin - peak**2, 2*peak, -2.])
        log = [("piece", system, 0., initial, np.eye(3))]
        result = pd.border_candidates(log, 2, np.ones(2), 1e-8, 1., 2)
        assert len(result) == 1, result
        distance, normal = result[0]
        np.testing.assert_allclose(normal, [1., peak], rtol=1e-12)
        np.testing.assert_allclose(distance * (1.+peak), margin, atol=np.finfo(float).eps*4, rtol=0.)
    print("[PASS] maxima inside first and last guard cells")


def test_difference_across_two_borders():
    from pwlsim import periodic as pd
    tol = 1e-10
    threshold = pd.BORDER_PROBE_TOLERANCES * tol / 2

    def probe(x, jac):
        if x[0] < 0.:
            return "left", np.array([[.25]]), x*.25
        if x[0] < threshold:
            return "near", None, x*.5
        return "far", None, x*2. - 1.5*threshold

    report = lambda j: pd.floquet_report(j, np.ones(1), 1)
    fl = pd.classify_orbit(np.array([[.5]]), False, False, "near", np.zeros(1), 1,
                           np.ones(1), tol, report, probe)
    np.testing.assert_allclose(sorted(s["mu_max"] for s in fl["sides"]), [.25, .5], rtol=1e-12)
    print("[PASS] difference probe stays on the adjacent side")


def main():
    test_edge_cell_maximum()
    test_difference_across_two_borders()
    failed = 0
    for test in (test_saltation_against_differences, test_grazing_orbit, test_touch_borders,
                 test_edge_and_start_borders, test_jump_border, test_side_rules):
        try:
            test()
        except AssertionError as e:
            failed += 1
            print('[FAIL] %s: %s' % (test.__name__, e))
    if failed:
        raise SystemExit(1)
    print('ALL ORBIT-BORDER TESTS PASSED.')


if __name__ == '__main__':
    main()
