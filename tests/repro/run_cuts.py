"""Runs cut at an instant and continued from their end_state that differ from the uncut run.  Prints, per backend, the events of
both; the two lines of a case should agree.

touching_trigger: a source comes down to the threshold of a rising and a falling trigger exactly at a corner and rises again.  The
state of the source is the sum of its increments from the start of the run: its last digit, on which the two triggers judge the
touch, is another one in a run that starts at the cut.
beside_threshold: a source comes down to 3.6e-15 V below the threshold of a conducting diode at a corner and rises again.  The
diode turns off there and stands unarmed beside its threshold: it turns on 100 times its event tolerance above it, and that
tolerance follows the largest currents the run has seen, which a run that starts at the cut has not.  The figure is the time after
the corner in periods.

    python -B -m tests.repro.run_cuts"""
import os

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import pwlsim as P

T = 1e-3
INF = float("inf")


def touching_trigger(be):
    c = P.Circuit("trigger at a corner")
    c.V("v", "s", "0", P.PWL([0.0, 3 * T / 10, 4 * T / 10, T], [2.0, 1.0, 0.0, 5.0]))
    c.SW("sw", "s", "n", 0.0, INF, "g")
    c.R("r", "n", "0", 1.0)
    sim = P.Simulator(c, T, {"g": 0}, backend=be, precision="required")
    sim.add_trigger("up", "v(s)", "g", 1)
    sim.add_trigger("down", "v(s)", "g", 0, direction=-1)
    return sim, 3 * T / 10, 4 * T / 10


def beside_threshold(be):
    c = P.Circuit("diode beside its threshold")
    c.V("v", "s", "0", P.PWL([0.0, 3 * T / 8, T / 2, 7 * T / 8, T], [4.0, 1.0, 4.0, 3.0, 4.0]))
    c.R("rs", "s", "a", 1e-9)
    c.D("d1", "a", "c", 0.0, 1e-10, INF)
    c.C("c1", "c", "0", 1e-6)
    c.R("rl", "c", "0", 100.0)
    c.V("vk", "k", "0", 3.0000000000000036)
    c.D("d2", "s", "k", 0.0, 1e-9, INF)
    return P.Simulator(c, T, {}, backend=be, precision="required"), T / 2, 7 * T / 8


def main():
    for case in (touching_trigger, beside_threshold):
        for be in ("python", "cpp"):
            sim, cut, corner = case(be)
            whole = sim.transient(T, nsamp=2)
            first = sim.transient(cut, nsamp=2)
            for name, runs in (("uncut", (whole,)), ("cut", (first, sim.transient(T, start=first.end_state, nsamp=2)))):
                seen = ["%.2g %s" % ((e["t"] - corner) / T, "/".join(n for _, n in e["triggered"]) or e["changes"])
                        for r in runs for e in r.events if abs(e["t"] - corner) < 1e-3 * T]
                print("%-17s %-6s %-6s %s" % (case.__name__, be, name, ", ".join(seen) or "nothing"))


if __name__ == "__main__":
    main()
