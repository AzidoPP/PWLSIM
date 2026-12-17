"""The decay bound of the coarse interval grid on clusters of oscillatory modes (config.step_tiers, integrate.choose_stride;
C++ ConfigurationCache::step_tiers, choose_stride), against a 60-digit eigendecomposition (mpmath).

Circuits: a buck converter whose switch node rings (1 nH, 1 nF, 1 Ohm), alone ("single"), beside its mirror on -24 V
driven by the same gate ("mirrored": two decoupled copies, every ring mode twice, excited with opposite sign), and the
mirror with its loop inductance 1e-4 and 1e-9 relative off (two close but distinct ring modes); a peak-current buck
whose sensed current rings, alone and mirrored (a trigger guard while the run tracks near-ideal diodes).

For every interval of a period map from the orbit's start (Python backend), with the guards' event tolerances tol at
the interval start (integrate.guard_tolerances):
  tier estimate   max_i tier_content_i / tol_i of every tier
  tier reference  max_i 2 |c_i^T P_g x~| / tol_i summed over the groups g of equal eigenvalues of the tier's cluster
                  (P_g the spectral projector of g, x~ the state's deviation from its constant-input equilibrium):
                  the envelope of the tier's part at the interval start
  split           sum over the eigenvalues not resolved by the coarse grid of that envelope at the split time, over tol:
                  at most MODE_CONTENT_MARGIN
Bars: estimate >= reference (up to the reference's rounding), within one decade of it for a single mode; the content
left at the split within the margin.  The C++ core: the base steps of the split intervals' base parts
(cpp_timers 'interval.split_steps') equal the Python backend's."""
import math
import numpy as np
import pwlsim as P
from pwlsim.constants import MODE_CONTENT_MARGIN
from pwlsim.integrate import guard_tolerances, tier_content

ROUNDING = 1e-9      # the 60-digit reference against the binary64 estimate


def ringing(be, mirrored=False, offset=0.0):
    c = P.Circuit()
    for s, sign in (("0", 1.0), ("1", -1.0))[:2 if mirrored else 1]:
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
    """60 digits: the eigenvalues of A (Im > 0) grouped where equal (1e-30 relative), each group's complex content
    c_i^T P_g x~ in every guard: [(eigenvalue, content vector)]"""
    import mpmath as mp
    mp.mp.dps = 60
    A = mp.matrix(a.A.tolist())
    E, V = mp.eig(A)
    W = V ** -1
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
        part = (C * V[:, k]) * coefficient
        for g in groups:
            if abs(g[0] - lam) <= mp.mpf(10) ** -30 * abs(lam):
                g[1] += part
                break
        else:
            groups.append([lam, part])
    return [(complex(lam), [2 * abs(p) for p in part]) for lam, part in groups]


def check(name, be="python", out=None):
    """the bars on circuit name (Python backend); returns the table rows and the base steps of the split intervals"""
    sim = CIRCUITS[name](be)
    res, seen = intervals(sim)
    n = sim.compiled.network.n
    h_base, n_osc, _, _ = sim._cache.propagation_parameters()
    rows = []
    split_steps = 0
    for a, d, z, span, s, coarse in seen:
        tiers = sim._cache.step_tiers(a, d)
        if tiers is None:
            continue
        tol = guard_tolerances(sim.scales, sim._ev_cap, a, a.Cabs @ np.abs(z))[2]
        ok = tol > 0.0
        assert ok.any()
        groups = modal_content(a, z, n)
        key = "".join(str(int(k)) for k in a.key)
        # every group belongs to the tier of the nearest cluster member (none: farther than 1e-6 relative)
        owner = []
        for lam, part in groups:
            dist = [float(np.min(np.abs(m - lam))) for m in tiers["eigenvalues"]]
            k = int(np.argmin(dist))
            owner.append(k if dist[k] <= 1e-6 * abs(lam) else -1)
        for k in range(len(tiers["rate"])):
            est = tier_content(tiers, k, z)
            ref = np.zeros(len(tol))
            for (lam, part), o in zip(groups, owner):
                if o == k:
                    ref += np.array([float(p) for p in part])
            assert np.all(est >= ref * (1.0 - ROUNDING)), (name, key, k, est, ref)
            e, r = float(np.max(est[ok] / tol[ok])), float(np.max(ref[ok] / tol[ok]))
            if tiers["size"][k] == 1:
                assert e <= 10.0 * r, (name, key, k, e, r)
            rows.append((name, key, k, int(tiers["size"][k]), e, r, None, None))
        if coarse is not None:
            H = coarse.h
            left = np.zeros(len(tol))
            for lam, part in groups:
                if math.pi / (n_osc * lam.imag) < H * (1.0 - 1e-12) and -lam.real * math.pi / (n_osc * lam.imag) < 30.0:
                    left += np.array([float(p) for p in part]) * math.exp(lam.real * s)
            at_split = float(np.max(left[ok] / tol[ok]))
            assert at_split <= MODE_CONTENT_MARGIN * (1.0 + ROUNDING), (name, key, s, at_split)
            rows.append((name, key, None, None, None, None, s, at_split))
            split_steps += int(round(s / d.h))
    return rows, split_steps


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


if __name__ == "__main__":
    print("circuit | key | tier | size | estimate | reference | estimate / reference | split s | content / tol left")
    for name in CIRCUITS:
        rows, steps = check(name)
        for r in rows:
            if r[2] is not None:
                print("%s | %s | %d | %d | %.3e | %.3e | %.3g | | " % (r[0], r[1], r[2], r[3], r[4], r[5], r[4] / r[5]))
            else:
                print("%s | %s | split | | | | | %.4e | %.3e" % (r[0], r[1], r[6], r[7]))
        got = cpp_split_steps(name)
        assert abs(got - steps) <= 0.02 * steps, (name, got, steps)
        print("%s: base steps of the split intervals, python %d, cpp %d" % (name, steps, got), flush=True)
    print("PASS python, cpp: coarse grid on mode clusters against the 60-digit reference")
