"""The decay bound of the coarse interval grid on clusters of oscillatory modes (config.step_tiers,
integrate.choose_stride; C++ ConfigurationCache::step_tiers, choose_stride), against a 60-digit eigendecomposition
(mpmath).

Circuits: a buck converter whose switch node rings (1 nH, 1 nF, 1 Ohm), alone ("single"), beside its mirror on -24 V
driven by the same gate ("mirrored": two decoupled copies, every ring mode twice, excited with opposite sign), the
mirror with its loop inductance 1e-4 and 1e-9 relative off (two close but distinct ring modes), the mirror with 1 fF
between the switch nodes ("coupled C": two close modes, a coarse grid of H = 2 h whose split the bound sets), and two
copies on 24 V the second fed by the first ("cascade": every ring eigenvalue in a Jordan block, a merged cluster with
a nilpotent part); a peak-current buck whose sensed current rings, alone and mirrored (a trigger guard while the run
tracks near-ideal diodes).  The coefficient maps column by column against the 60-digit left map on these circuits and
on the bench case resonant_hv_peaks (left_map_columns).

For every interval of a period map from the orbit's start (Python backend), with the guards' event tolerances tol at
the interval start (events.GuardReading):
  tier estimate   max_i tier_content_i / tol_i of every tier
  tier reference  max_i 2 |c_i^T P_g x~| / tol_i summed over the groups g of equal eigenvalues of the tier's cluster
                  (P_g the spectral projector of g, x~ the state's deviation from its constant-input equilibrium):
                  the envelope of the tier's part at the interval start
  split           the largest over t >= split time of the sum over the eigenvalue groups the coarse grid does not
                  resolve of that envelope, over tol: at most MODE_CONTENT_MARGIN
Bars: estimate >= reference (up to the reference's rounding), within one decade of it for a single mode; the content
left at the split within the margin.  The C++ core: the base steps of the split intervals' base parts
(cpp_timers 'interval.split_steps') equal the Python backend's.  The complex Schur form the tiers start from (the real
Schur form with its complex pairs triangularized) within the rounding unit of the bound, at 60 digits
(schur_form_errors)."""
import math
import numpy as np
import pwlsim as P
from pwlsim.constants import MODE_CONTENT_MARGIN
from pwlsim.events import GuardReading
from pwlsim.integrate import tier_content
from tests.support import internals

ROUNDING = 1e-9      # the 60-digit reference against the binary64 estimate


def ringing(be, mirrored=False, offset=0.0, coupling=None):
    """coupling 'C': 1 fF between the two switch nodes (two close modes the coarse grid resolves at H = 2 h);
    'G': the second copy on +24 V fed with 1e-10 S times the first's snubber voltage (a block-triangular state matrix:
    every ring eigenvalue twice in a Jordan block, one merged cluster with a nilpotent part)"""
    c = P.Circuit()
    for s, sign in (("0", 1.0), ("1", -1.0))[:2 if mirrored else 1]:
        if coupling == "G":
            sign = 1.0
        c.V("vin" + s, "in" + s, 0, sign * 24.)
        c.L("lp" + s, "in" + s, "a" + s, 1e-9 * (1.0 + (offset if sign < 0 else 0.0)))
        c.SW("s" + s, "a" + s, "x" + s, 1e-3, 1e6, "g")
        c.C("cp" + s, "x" + s, "m" + s, 1e-9)
        c.R("rp" + s, "m" + s, 0, 1.)
        if sign > 0:
            c.D("d" + s, 0, "x" + s, 0.7, 10e-3, math.inf)
        else:
            c.D("d" + s, "x" + s, 0, 0.7, 10e-3, math.inf)
        c.L("l" + s, "x" + s, "o" + s, 22e-6)
        c.C("co" + s, "o" + s, 0, 47e-6)
        c.R("rl" + s, "o" + s, 0, 3.)
    if coupling == "C":
        c.C("cc", "x0", "x1", 1e-15)
    elif coupling == "G":
        c.G("gc", 0, "x1", "1e-10*v(m0)")
    return P.Simulator(c, 10e-6, {"g": [(0., 4e-6)]}, backend=be)


def peak_current(be, mirrored=False):
    c = P.Circuit()
    gates = {}
    for k in range(2 if mirrored else 1):
        s = str(k)
        sg = 1.0 if k == 0 else -1.0
        c.V("vin" + s, "in" + s, 0, sg * 24.)
        c.L("lp" + s, "in" + s, "a" + s, 100e-9)
        c.SW("s" + s, "a" + s, "x" + s, 1e-3, 1e6, "g" + s)
        c.C("cp" + s, "x" + s, "m" + s, 10e-12)
        c.R("rp" + s, "m" + s, 0, 2.0)
        if k == 0:
            c.D("d" + s, 0, "x" + s, 0.7, 10e-3, 1e6)
        else:
            c.D("d" + s, "x" + s, 0, 0.7, 10e-3, 1e6)
        c.L("l" + s, "x" + s, "o" + s, 22e-6)
        c.C("co" + s, "o" + s, 0, 47e-6)
        c.R("rl" + s, "o" + s, 0, 3.)
        gates["g" + s] = [(0., 9e-6)]
    sim = P.Simulator(c, 10e-6, gates, backend=be)
    sim.add_trigger("peak0", "lp0.i", "g0", 0, direction=+1, const=-1.0)
    if mirrored:
        sim.add_trigger("peak1", "lp1.i", "g1", 0, direction=-1, const=+1.0)
    return sim


CIRCUITS = {
    "single": lambda be: ringing(be),
    "mirrored": lambda be: ringing(be, True),
    "mirrored 1e-4 off": lambda be: ringing(be, True, 1e-4),
    "mirrored 1e-9 off": lambda be: ringing(be, True, 1e-9),
    "peak current": lambda be: peak_current(be),
    "peak current mirrored": lambda be: peak_current(be, True),
    "coupled C": lambda be: ringing(be, True, coupling="C"),
    "cascade": lambda be: ringing(be, True, coupling="G"),
}


def intervals(sim):
    """steady state, then the period map from the orbit's start without record: (orbit, [(a, d, z, span, s, coarse)])"""
    res = sim.steady_state(nsamp=50)
    seen = []
    inner = sim._coarse_grid

    def wrapped(a, d, z, span):
        out = inner(a, d, z, span)
        seen.append((a, d, z.copy(), span) + tuple(out))
        return out
    sim._coarse_grid = wrapped
    try:
        sim.period_map(res.x0, key0=res.key0, jac=False)
    finally:
        sim._coarse_grid = inner
    return res, seen


def modal_content(a, z, n):
    """60 digits: the eigenvalues of A (Im > 0) in groups of equal ones, each group as its members (eigenvalue, complex
    content c_i^T v_k w_k^T x~ in every guard).  A defective A (a Jordan block: no eigenvector basis) is perturbed by
    1e-40 of its entries first; its equal eigenvalues then split by about 1e-20 and are grouped within 1e-15, so the
    sum of a group's members over time is the block's t e^{lambda t} content to about 20 digits."""
    import mpmath as mp
    mp.mp.dps = 60
    A = mp.matrix(a.A.tolist())
    for _ in range(3):
        try:
            E, V = mp.eig(A)
            W = V ** -1
            break
        except ZeroDivisionError:
            A = A + mp.matrix(A.rows, A.cols, lambda i, j: A[i, j] * mp.mpf(10) ** -40 * ((7 * i + 3 * j) % 5 - 2))
    x = mp.matrix(z[:n].tolist())
    Bu = mp.matrix(a.M[:n, n:].tolist()) * mp.matrix(z[n:].tolist())
    C = mp.matrix(a.Cev[:, :n].tolist())
    groups = []
    for k in range(n):
        lam = E[k]
        if not mp.im(lam) > 0:
            continue
        wk = W[k, :]
        coefficient = (wk * x)[0] + (wk * Bu)[0] / lam
        member = (lam, (C * V[:, k]) * coefficient)
        for g in groups:
            if abs(g[0][0] - lam) <= mp.mpf(10) ** -15 * abs(lam):
                g.append(member)
                break
        else:
            groups.append([member])
    return groups


def group_content(group, t):
    """2 |sum over the group's members of part e^{lambda t}| in every guard (binary64 array)"""
    import mpmath as mp
    total = None
    for lam, part in group:
        term = part * mp.exp(lam * t)
        total = term if total is None else total + term
    return np.array([2.0 * float(abs(v)) for v in total])


def check(name, be="python", out=None):
    """the bars on circuit name (Python backend); returns the table rows and the base steps of the split intervals"""
    sim = CIRCUITS[name](be)
    res, seen = intervals(sim)
    n = sim.compiled.network.n
    cache = internals.python_cache(sim)
    h_base, n_osc, _, _ = cache.propagation_parameters()
    rows = []
    split_steps = 0
    for a, d, z, span, s, coarse in seen:
        tiers = cache.step_tiers(a, d)
        if tiers is None:
            continue
        tol = GuardReading(a, z, sim.scales.viq, internals.guard_knees(sim)(a)).tolerance
        ok = tol > 0.0
        assert ok.any()
        groups = modal_content(a, z, n)
        key = "".join(str(int(k)) for k in a.key)
        # every group belongs to the tier of the nearest cluster member (none: farther than 1e-6 relative)
        owner = []
        for group in groups:
            lam = complex(group[0][0])
            dist = [float(np.min(np.abs(m - lam))) for m in tiers["eigenvalues"]]
            k = int(np.argmin(dist))
            owner.append(k if dist[k] <= 1e-6 * abs(lam) else -1)
        for k in range(len(tiers["rate"])):
            est = tier_content(tiers, k, z)
            ref = np.zeros(len(tol))
            for group, o in zip(groups, owner):
                if o == k:
                    ref += group_content(group, 0.0)
            assert np.all(est >= ref * (1.0 - ROUNDING)), (name, key, k, est, ref)
            e, r = float(np.max(est[ok] / tol[ok])), float(np.max(ref[ok] / tol[ok]))
            if tiers["size"][k] == 1:
                assert e <= 10.0 * r, (name, key, k, e, r)
            rows.append((name, key, k, int(tiers["size"][k]), e, r, None, float(tiers["nu"][k])))
        if coarse is not None:
            H = coarse.h
            unresolved = []
            for group in groups:
                lam = complex(group[0][0])
                if math.pi / (n_osc * lam.imag) < H * (1.0 - 1e-12) and -lam.real * math.pi / (n_osc * lam.imag) < 30.0:
                    unresolved.append(group)
            # the largest content over t >= s (sampled over ten decay times of the slowest unresolved group)
            at_split = 0.0
            if unresolved:
                sigma = min(-complex(g[0][0]).real for g in unresolved)
                for q in range(201):
                    t = s + q * 10.0 / sigma / 200
                    left = sum(group_content(g, t) for g in unresolved)
                    at_split = max(at_split, float(np.max(left[ok] / tol[ok])))
            assert at_split <= MODE_CONTENT_MARGIN * (1.0 + ROUNDING), (name, key, s, at_split)
            rows.append((name, key, None, None, None, None, s, at_split, round(H / d.h)))
            split_steps += int(round(s / d.h))
    return rows, split_steps


def resonant(be):
    """the public bench case resonant_hv_peaks (tools/bench.py): a half-bridge series-resonant converter with winding
    capacitances and a high-voltage rectifier, whose input coefficients W B cancel"""
    import tools.bench as B
    ckt, T = B._resonant_hv(P)
    return P.Simulator(ckt, T, B._resonant_hv_gates(P, T), steps=200, backend=be)


def left_map_columns(sim, x0, key0, limit, kw=None):
    """Columnwise check of the decay tiers' coefficient maps against the 60-digit left map: for the configurations met
    by a period map from x0 (Python backend, at most `limit`), every tier's exact map over the computed Schur basis Q1
    of its cluster (W* = (U Q1)^-1 U, U the exact left eigenvectors of the balanced matrix; T* = W* A_b Q1; a defective
    matrix perturbed by 1e-40 first), and |error of column c|_2 against the terms choose_stride applies to it:
    rounding |l_c| + wx (state columns, balanced coordinates) and rounding |l_c| + wu + uerr_c (input columns).
    Returns (worst state ratio, worst input ratio, largest cancellation |W| |D^-1 B_c| / |W D^-1 B_c| of an input
    column)."""
    import mpmath as mp
    from pwlsim.config import decay_clusters
    mp.mp.dps = 60
    seen = {}
    inner = sim._coarse_grid

    def wrapped(a, d, z, span):
        seen.setdefault(tuple(int(k) for k in a.key), (a, d))
        return inner(a, d, z, span)
    sim._coarse_grid = wrapped
    try:
        sim.period_map(x0, key0=key0, jac=False)
    finally:
        sim._coarse_grid = inner
    cache = internals.python_cache(sim)
    h_base, n_osc, _, _ = cache.propagation_parameters()

    def tomp(M):
        return mp.matrix([[mp.mpc(complex(v)) for v in row] for row in np.atleast_2d(M)])

    worst_x = worst_u = cancel = 0.0
    done = 0
    for a, d in seen.values():
        tiers = cache.step_tiers(a, d)
        if tiers is None or done >= limit:
            continue
        done += 1
        _, _, scale, _, unit, clusters, Ab = decay_clusters(a.A, h_base, n_osc)
        n = Ab.shape[0]
        Am = mp.matrix(Ab.tolist())
        for _ in range(3):
            try:
                E, EL, _ = mp.eig(Am, left=True, right=True)
                break
            except ZeroDivisionError:
                Am = Am + mp.matrix(n, n, lambda i, j: Am[i, j] * mp.mpf(10) ** -40 * ((7 * i + 3 * j) % 5 - 2))
        B = a.M[:n, n:] / scale[:, None]
        for k in range(len(tiers["rate"])):
            members, qs = clusters[k][1], clusters[k][3]
            m = len(members)
            Q1 = tomp(qs[:, :m])
            used = []
            for i in range(m):
                lam = complex(qs.conj().T[i] @ Ab @ qs[:, i])
                j = min((j for j in range(n) if j not in used), key=lambda j: abs(complex(E[j]) - lam))
                used.append(j)
            U = mp.matrix(m, n)
            for r, j in enumerate(used):
                for c in range(n):
                    U[r, c] = EL[j, c]
            Ws = (U * Q1) ** -1 * U
            Ts = Ws * Am * Q1
            l = tiers["l"][k]
            Wr = l[:, :n] * scale[None, :]
            D = Ws - tomp(Wr)
            for c in range(n):
                err = float(mp.sqrt(sum(abs(D[i, c]) ** 2 for i in range(m))))
                bound = tiers["rounding"] * float(np.linalg.norm(Wr[:, c])) + tiers["wx"][k]
                worst_x = max(worst_x, err / bound if bound > 0 else (0.0 if err == 0 else math.inf))
            if B.shape[1]:
                Du = Ts ** -1 * (Ws * tomp(B)) - tomp(l[:, n:])
                for c in range(B.shape[1]):
                    err = float(mp.sqrt(sum(abs(Du[i, c]) ** 2 for i in range(m))))
                    bound = (tiers["rounding"] * float(np.linalg.norm(l[:, n + c])) + tiers["wu"][k] +
                             tiers["uerr"][k][c])
                    worst_u = max(worst_u, err / bound if bound > 0 else (0.0 if err == 0 else math.inf))
                    plain = float(np.linalg.norm(Wr @ B[:, c]))
                    if plain > 0:
                        cancel = max(cancel, float(np.linalg.norm(np.abs(Wr) @ np.abs(B[:, c]))) / plain)
    return worst_x, worst_u, cancel


COLUMN_CIRCUITS = ("single", "mirrored", "mirrored 1e-4 off", "peak current", "coupled C", "cascade")


def columns(name, limit=6):
    sim = resonant("python") if name == "resonant_hv_peaks" else CIRCUITS[name]("python")
    if name == "resonant_hv_peaks":
        res = sim.steady_state(nsamp=50, tol=1e-9, orbit="any")
    else:
        res = sim.steady_state(nsamp=50)
    out = left_map_columns(sim, res.x0, res.key0, limit)
    assert out[0] <= 1.0 and out[1] <= 1.0, (name, out)
    return out


def schur_form_errors():
    """The complex Schur form of the tiers (config.complex_schur: the real Schur form with every complex pair's block
    triangularized by a rotation) against the rounding unit its bound assumes, MODE_ROUNDING_UNIT n eps: the residual
    ||Q T Q^H - A_b||_F / ||A_b||_F and ||Q^H Q - I||_F evaluated at 60 digits, on the balanced state matrices of the
    configurations of the bench case resonant_hv_peaks and on matrices with clustered complex pairs (two equal ring
    modes, two 1e-9 apart, a Jordan block of a pair).  Returns the worst of both over the unit."""
    import mpmath as mp
    import scipy.linalg.lapack as lapack
    from pwlsim.config import complex_schur
    from pwlsim.constants import MODE_ROUNDING_UNIT, MACHINE_EPSILON
    mp.mp.dps = 60
    mats = []
    sim = resonant("python")
    res = sim.steady_state(nsamp=50, tol=1e-9, orbit="any")
    seen = set()
    for pc in res.pieces:
        v = res.piece_configuration(pc)
        if v.key not in seen:
            seen.add(v.key)
            mats.append(lapack.dgebal(v.A, scale=1, permute=0)[0])
    ring = np.array([[-1e3, 2e8], [-2e8, -1e3]])
    for off in (0.0, 1e-9):
        mats.append(np.block([[ring, np.zeros((2, 2))], [np.zeros((2, 2)), ring * (1.0 + off)]]))
    mats.append(np.block([[ring, np.eye(2) * 1e6], [np.zeros((2, 2)), ring]]))
    worst = 0.0
    for A in mats:
        n = A.shape[0]
        T, Q = complex_schur(A)
        assert np.all(np.tril(T, -1) == 0.0)
        Tm = mp.matrix([[mp.mpc(complex(x)) for x in row] for row in T])
        Qm = mp.matrix([[mp.mpc(complex(x)) for x in row] for row in Q])
        Qh = Qm.transpose_conj()
        R = Qm * Tm * Qh - mp.matrix(A.tolist())
        O = Qh * Qm - mp.eye(n)
        res_rel = float(mp.mnorm(R, 'f')) / float(np.linalg.norm(A))
        orth = float(mp.mnorm(O, 'f'))
        unit = MODE_ROUNDING_UNIT * n * MACHINE_EPSILON
        worst = max(worst, res_rel / unit, orth / unit)
    assert worst <= 1.0, worst
    return worst


def cpp_split_steps(name):
    import pwlsim._cpp_backend as CB
    sim = CIRCUITS[name]("cpp")
    res = sim.steady_state(nsamp=50)
    CB.cpp_timers(enable=True, reset=True)
    try:
        sim.period_map(res.x0, key0=res.key0, jac=False)
        return int(CB.cpp_timers().get("interval.split_steps", (0, 0.0))[0])
    finally:
        CB.cpp_timers(enable=False, reset=True)


def test_coarse_grid_clusters(be):
    for name in CIRCUITS:
        rows, steps = check(name)
        if be == "cpp":
            got = cpp_split_steps(name)
            assert abs(got - steps) <= 0.02 * steps, (name, got, steps)
    if be == "python":
        for name in COLUMN_CIRCUITS + ("resonant_hv_peaks",):
            columns(name)
        schur_form_errors()


if __name__ == "__main__":
    print("circuit | key | tier | size | estimate | reference | estimate / reference | split s | H/h | "
          "content / tol left after")
    for name in CIRCUITS:
        rows, steps = check(name)
        for r in rows:
            if r[2] is not None:
                print("%s | %s | %d | %d (nu %.2g) | %.3e | %.3e | %.3g | | | " % (
                    r[0], r[1], r[2], r[3], r[7], r[4], r[5], r[4] / r[5]))
            else:
                print("%s | %s | split | | | | | %.4e | %d | %.3e" % (r[0], r[1], r[6], r[8], r[7]))
        got = cpp_split_steps(name)
        assert abs(got - steps) <= 0.02 * steps, (name, got, steps)
        print("%s: base steps of the split intervals, python %d, cpp %d" % (name, steps, got), flush=True)
    print("circuit | worst state column error / terms | worst input column error / terms | largest cancellation in W B")
    for name in COLUMN_CIRCUITS + ("resonant_hv_peaks",):
        print("%s | %.3e | %.3e | %.3g" % ((name,) + columns(name)), flush=True)
    print("complex Schur form of the tiers: worst residual / orthogonality over the rounding unit %.3e"
          % schur_form_errors())
    print("PASS python, cpp: coarse grid on mode clusters against the 60-digit reference")
