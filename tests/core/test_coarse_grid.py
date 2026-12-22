"""The coarse grid of an interval (integrate.choose_stride, C++ choose_stride): once the lightly damped fast mode that
sets the base step has decayed below the guards' event tolerances, a run steps on 2^j base steps, a recorded run
included (a configuration interval on both grids is one piece).

A buck converter whose switch node rings with a parasitic loop (1 nH, 1 nF, 1 Ohm: 160 MHz, decaying in about 50 ns)
has a base step of 0.26 ns over a 10 us period.  The orbit's record and the period map from its start give the same
end state and the same events; every piece of the record opens at an event; its uniform samples, read from the grid
states of the record (on the coarse grid where a piece continues on it), agree with the composition of the base
propagator from the piece's start (Result.state_at) at the same points, and the cumulative integral
(Result.integral_wave) with the matrix exponential of the piece's configuration; the C++ core takes far fewer grid
steps than the base grid for the map and for the record."""
import math
import numpy as np
import scipy.linalg as la
import pwlsim as P
from tests.support.bars import assert_agree


def converter(be):
    c = P.Circuit()
    c.V("vin", "in", 0, 24.)
    c.L("lp", "in", "a", 1e-9)
    c.SW("s", "a", "x", 1e-3, 1e6, "g")
    c.C("cp", "x", "m", 1e-9)
    c.R("rp", "m", 0, 1.)
    c.D("d", 0, "x", 0.7, 10e-3, math.inf)
    c.L("l", "x", "o", 22e-6)
    c.C("co", "o", 0, 47e-6)
    c.R("rl", "o", 0, 3.)
    return P.Simulator(c, 10e-6, {"g": [(0., 4e-6)]}, backend=be)


# the base steps of one period on the base grid (n_osc = 12 steps per half period of the 160 MHz ring)
BASE_STEPS = 10e-6 / (math.pi / (12.0 * 2.0 * math.pi * 1.0 / (2.0 * math.pi * math.sqrt(1e-9 * 1e-9))))
OUTPUTS = ("l.i", "co.v", "cp.v", "lp.i", "v(x)", "d.i")


def base_steps(be, run):
    """(result of run(), base steps the C++ core took for it; None on the Python backend)"""
    if be != "cpp":
        return run(), None
    import pwlsim._cpp_backend as CB
    CB.cpp_timers(enable=True, reset=True)
    out = run()
    steps = CB.cpp_timers()["interval.base_steps"][0]
    CB.cpp_timers(enable=False, reset=True)
    return out, steps


def test_coarse_grid(be):
    sim = converter(be)
    res = sim.steady_state(nsamp=50)
    assert res.info["floquet"]["stability"] == "stable"
    epp = res.info["events_per_period"]
    n0 = sim.stats["n_events"]
    x1, steps = base_steps(be, lambda: sim.period_map(res.x0, key0=res.key0, jac=False)[0])
    events = sim.stats["n_events"] - n0
    assert events == epp, (events, epp)
    assert_agree(x1, res.x1, "end state of the period map against the record")
    assert_agree(x1, res.x0, "periodicity on the coarse grid")
    if steps is not None:
        assert steps < BASE_STEPS / 8, (steps, BASE_STEPS)
    return epp


def state_integral(M, z, span):
    """int_0^span e^{M s} z ds, from the exponential of [[M, 1], [0, 0]]"""
    N = len(z)
    augmented = np.zeros((2 * N, 2 * N))
    augmented[:N, :N], augmented[:N, N:] = M, np.eye(N)
    return la.expm(augmented * span)[:N, N:] @ z


def test_coarse_record(be, nsamp=200):
    """nsamp 200: samples on both grids of a piece continued on the coarse grid; 50: none before the continuation"""
    sim = converter(be)
    res = sim.steady_state(nsamp=nsamp)
    # one piece per configuration interval: each opens at an event of the record
    opened = sorted(e["piece"] for e in res.events)
    assert opened == list(range(len(res.pieces))), (opened, len(res.pieces))
    rec, steps = base_steps(be, lambda: sim.transient(sim.timing.period, x0=res.state(), key0=res.key0, nsamp=nsamp,
                                                      gv0=res.info.get("gv0"), pending0=res.info.get("pending")))
    assert_agree(rec.x1, res.x1, "a recorded period from the orbit's start against the orbit's record")
    if steps is not None:
        assert steps < BASE_STEPS / 8, (steps, BASE_STEPS)
    pieces = res.pieces
    generators = [res.piece_configuration(p).M for p in pieces]
    times = res.samples(OUTPUTS[0])[0]
    owner = [max(i for i, p in enumerate(pieces) if p.ta <= tq) for tq in times]
    whole = [state_integral(M, p.za, p.tb - p.ta) for M, p in zip(generators, pieces)]
    part = [state_integral(generators[k], pieces[k].za, tq - pieces[k].ta) for k, tq in zip(owner, times)]
    worst_state = worst_integral = 0.0
    for expr in OUTPUTS:
        t, y = res.samples(expr)
        c, c0 = res.output_coefficients(expr)
        reference = np.empty_like(y)
        for q, (tq, k) in enumerate(zip(t, owner)):
            p = pieces[k]
            z = res.state_at(p, tq - p.ta)
            reference[q] = c @ (res.piece_configuration(p).Y @ z) + c0
        scale = max(float(np.max(np.abs(reference))), 1e-300)
        assert_agree(y, reference, "samples of %s against the base propagator from each piece's start" % expr, scale)
        worst_state = max(worst_state, float(np.max(np.abs(y - reference))) / scale)
        rows = []
        for p in pieces:
            r = c @ res.piece_configuration(p).Y
            r[res.observations.constant_column] += c0
            rows.append(r)
        before = np.concatenate(([0.0], np.cumsum([r @ q for r, q in zip(rows, whole)])))
        reference = np.array([before[k] + rows[k] @ q for k, q in zip(owner, part)])
        worst_integral = max(worst_integral, assert_agree(res.integral_wave(expr)[1], reference,
                                                          "cumulative integral of %s" % expr))
    if nsamp == 200:
        blocks = [ip for *_, ip in res.samples_raw]
        assert len(blocks) > len(set(blocks)), "no piece continued on the coarse grid with samples on both grids"
    return len(pieces), worst_state, worst_integral


if __name__ == "__main__":
    for backend in ("python", "cpp"):
        e = test_coarse_grid(backend)
        print("PASS", backend, "coarse grid of a ringing switch node: %d events per period, record and map agree" % e)
        for nsamp in (200, 50):
            n, ws, wi = test_coarse_record(backend, nsamp)
            print("PASS", backend, "record on the coarse grid, %d samples: %d pieces, samples against the base "
                  "propagator %.1e, cumulative integrals %.1e" % (nsamp, n, ws, wi))
