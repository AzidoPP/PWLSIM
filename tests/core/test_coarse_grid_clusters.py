"""The coarse interval grid on clusters of oscillatory modes (cpp/src/config.cpp step_tiers, integrate.cpp choose_stride): a run
leaves the base step once the modes that set it have decayed, checked against a 60-digit eigendecomposition (mpmath).

Circuits: a buck converter whose switch node rings (1 nH, 1 nF, 1 Ohm), alone ("single"), beside its mirror on -24 V
driven by the same gate ("mirrored": two decoupled copies, every ring mode twice, excited with opposite sign), the
mirror with its loop inductance 1e-4 and 1e-9 relative off (two close but distinct ring modes), the mirror with 1 fF
between the switch nodes ("coupled C": two close modes, a coarse grid of H = 2 h whose split the bound sets), and two
copies on 24 V the second fed by the first ("cascade": every ring eigenvalue in a Jordan block, a merged cluster with
a nilpotent part); a peak-current buck whose sensed current rings, alone and mirrored (a trigger guard while the run
tracks near-ideal diodes).

For every interval of the orbit's record, run again from its start state on its own: where the core leaves the base grid after s
(cpp_timers 'interval.split_steps' base steps), the content of the modes that no coarser grid resolves,
sum 2 |c_i^T P_g x~| e^(-sigma t) over the groups g of equal eigenvalues (P_g the spectral projector, x~ the state's deviation
from its constant-input equilibrium), stays for t >= s below 1e-3 of the event tolerance of every guard i; and the interval ends
where the matrix exponential of its configuration takes the start state.

    python -B -m tests.core.test_coarse_grid_clusters"""
import math

import numpy as np

import pwlsim as P
from pwlsim._core import cpp_timers
from tests.support import internals
from tests.support.bars import assert_agree

MARGIN = 1e-3        # of the event tolerance: what the decayed modes may still move a guard by
N_OSC = 12           # base steps per half period of the fastest resolved mode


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
    return P.Simulator(c, 10e-6, {"g": [(0., 4e-6)]})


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
    sim = P.Simulator(c, 10e-6, gates)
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


def modal_content(a, z, n):
    """60 digits: the eigenvalues of A (Im > 0) in groups of equal ones, each group as its members (eigenvalue, complex
    content c_i^T v_k w_k^T x~ in every guard).  A defective A (a Jordan block: no eigenvector basis) is perturbed by
    1e-40 of its entries first; its equal eigenvalues then split by about 1e-20 and are grouped within 1e-15, so the
    sum of a group's members over time is the block's t e^{lambda t} content to about 20 digits."""
    import mpmath as mp
    mp.mp.dps = 60
    A = mp.matrix(np.array(a.A).tolist())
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


def split_steps(sim, start, key, ta, tb):
    """(end state of the interval run on its own, base steps before it leaves the base grid; 0: it does not)"""
    gates = {name: key[sim.net.gate_names.index(name)] for name in sim.net.gate_names}
    cpp_timers(enable=True, reset=True)
    try:
        run = sim.replay(start, ta, tb, key0=key, gv0=gates)
        return run, int(cpp_timers().get("interval.split_steps", (0, 0.0))[0])
    finally:
        cpp_timers(enable=False, reset=True)


def propagated(M, duration, z):
    # e^(M t) z in 40 digits
    import mpmath as mp
    with mp.workdps(40):
        return np.array([float(v) for v in mp.expm(mp.matrix(M.tolist()) * mp.mpf(duration)) * mp.matrix(z.tolist())])


def check(name):
    """rows (configuration, split time, content over tolerance there and at half that time) of circuit `name`"""
    sim = CIRCUITS[name]("cpp")
    res = sim.steady_state(nsamp=50)
    n, rows = sim.net.n, []
    for p in res.pieces:
        if not p.duration:
            continue
        a, z = res.piece_configuration(p), p.za
        run, steps = split_steps(sim, z[:n], p.key, p.ta, p.tb)
        assert_agree(p.zb, propagated(a.M, p.duration, z), (name, p.index, 'end of the interval'))
        if not steps:
            continue
        h = internals.dynamics(sim, p.key)["h"]
        tolerance = P._RTOL_G * np.abs(a.Cev) @ np.abs(z)
        ok = tolerance > 0.0
        # a mode of a step below 2 h is resolved by no coarser grid
        fast = [g for g in modal_content(a, z, n) if math.pi / (N_OSC * float(g[0][0].imag)) < 2 * h * (1 - 1e-12)]
        assert fast, (name, p.index)
        sigma = min(-float(g[0][0].real) for g in fast)

        def content(t):
            return float(np.max(sum(group_content(g, t) for g in fast)[ok] / tolerance[ok]))
        left = max(content(steps * h + q * 10.0 / sigma / 50) for q in range(51))
        assert left <= MARGIN, (name, p.key, steps * h, left)
        rows.append(("".join(map(str, p.key)), steps * h, left, content(0.5 * steps * h)))
    return rows


if __name__ == "__main__":
    tiers = set()
    for circuit in CIRCUITS:
        for key, split, left, before in check(circuit):
            print("PASS %-22s %s: base grid left after %.3e s with %.1e of a tolerance in the fast modes (%.1e at half that time)"
                  % (circuit, key, split, left, before), flush=True)
            tiers.add(circuit)
    assert tiers == {name for name in CIRCUITS if not name.startswith("peak current")}, tiers
