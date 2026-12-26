"""Runs cut at an instant where the next run cannot know what stood before it.  Prints, per backend, the uncut run
against the same span cut there; both lines of a case must agree.

current_limit: the switch current reaches its limit at the very instant of the gate's scheduled on-edge.  Uncut, the
crossing and the edge are one instant and the switch stays on; cut there, the crossing ends the first run and the edge
opens the next.
moved_gate: a gate that drives logic only and that a trigger moved before its scheduled falling edge.  Uncut, that edge
changes nothing; cut there, the next run takes the gate to have stood at the other level and the counter counts.
touching_diode: a triangular source passes the clamp of a diode by 1e-9 V at its corner, for a time within the timing
tolerance.  Uncut, the crossing is judged with the corner and the diode stays off; cut there, it turns on at the end of the
first run and off at the start of the next.
diode_ahead: a ramp of 4 V per period reaches the threshold of a diode 2.5e-13 of the period after a knot.  Uncut, the diode turns
on at the knot; cut there, 1e-5 of the period after it, 100 times the timing tolerance of 1 ps.  The last figure of its lines
is that time.

    python -B -m tests.repro.run_cuts"""
import os

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import pwlsim as P

T = 1e-5


def ramp(c, delay=0.0):
    c.V("ramp", "ra", "0", P.Sawtooth(0.0, 1.0, T, delay=delay))
    c.R("rr", "ra", "0", 1e3)


def current_limit(be, p=0.337):
    c = P.Circuit("limit at an edge")
    ramp(c)
    c.V("v", "in", "0", 1.0)
    c.SW("s", "in", "x", 0.0, float("inf"), "g")
    c.L("L", "x", "y", 1e-5)
    c.D("d", "0", "x", 0.5, 0.0, float("inf"))
    c.V("vo", "y", "0", 0.4)
    sim = P.Simulator(c, T, {"g": [(p * T, 0.95 * T)]}, backend=be, precision="required")
    sim.add_trigger("on", "v(ra)", "g", 1, direction=1, const=-0.02)
    sim.add_trigger("lim", "s.i", "g", 0, direction=1, const=-0.6 * (p - 0.02) * T / 1e-5)
    return sim, (3 + p) * T, 4.7 * T


def moved_gate(be):
    c = P.Circuit("gate moved before its edge")
    ramp(c)
    c.Counter("n", "g", 3, edge="fall")
    for k in range(3):
        c.LogicSource("l%d" % k, "y%d" % k, "0", "n.b%d" % k, 0.0, 2.0 ** k, rout=1.0)
        c.R("r%d" % k, "y%d" % k, "0", 1e9)
    sim = P.Simulator(c, T, {"g": [(0.0, 0.5 * T)]}, backend=be, precision="required")
    sim.add_trigger("early", "v(ra)", "g", 0, direction=1, const=-0.3)
    return sim, 1.5 * T, 2.2 * T


def touching_diode(be):
    c = P.Circuit("diode at a corner")
    c.V("v", "s", "0", P.Triangle(0.0, 1.0, T))
    c.D("d", "s", "k", 0.0, 1.0, float("inf"))
    c.V("vk", "k", "0", 1.0 - 1e-9)
    return P.Simulator(c, T, {}, backend=be, precision="required"), 0.5 * T, 0.9 * T


def diode_ahead(be):
    c = P.Circuit("threshold ahead of a start")
    c.V("v", "s", "0", P.PWL([0.0, 0.5 * T, T], [0.0, 0.5, 2.5]))
    c.D("d", "s", "k", 0.0, 1.0, float("inf"))
    c.V("vk", "k", "0", 0.5 + 1e-12)
    return P.Simulator(c, T, {}, backend=be, precision="required"), 0.5 * T, 0.9 * T


def main():
    for case in (current_limit, moved_gate, touching_diode, diode_ahead):
        for be in ("python", "cpp"):
            sim, cut, end = case(be)
            whole = sim.transient(end, nsamp=2)
            a = sim.transient(cut, nsamp=2)
            b = sim.transient(end, t0=cut, x0=a.x1, key0=a.final_key, gv0=a.final_gv, pending0=a.final_pending,
                              suppress0=a.final_suppress, nsamp=2)
            for name, r, events in (("uncut", whole, whole.events), ("cut", b, a.events + b.events)):
                changed = [e["t"] for e in events if e["changes"]]
                print("%-14s %-6s %-6s gates %s  state %s  %d events%s" % (
                    case.__name__, be, name, [int(v) for v in r.final_gv], ["%.6g" % v for v in r.x1], len(changed),
                    "" if case is not diode_ahead else ", %.2g T after the knot" % ((changed[0] - cut) / T)))


if __name__ == "__main__":
    main()
