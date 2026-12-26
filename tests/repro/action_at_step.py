"""A delayed action whose time moves with the start state, due exactly when a source steps.  C charges through R; the trigger
at 0.5 V closes, a quarter time constant later, the switch from the source w to a second RC; w steps from 1 V to 3 V at that time.
A start voltage a little higher closes the switch before the step, a lower one after it: the end voltage has two one-sided
derivatives.  Prints the sensitivity of the run with its flags beside both differences; it should be flagged as one-sided.

    python -B -m tests.repro.action_at_step"""
import os

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import math  # noqa: E402

import numpy as np  # noqa: E402

import pwlsim as P  # noqa: E402


def simulator(be):
    c = P.Circuit("action at a step")
    c.V("e", "e", "0", 1.0)
    c.R("r", "e", "a", 1.0)
    c.C("c", "a", "0", 1.0)
    c.V("w", "w", "0", P.Steps([math.log(2.0) + 0.25], [3.0], initial=1.0))
    c.SW("s", "w", "x", 0.0, float("inf"), "g")
    c.R("rx", "x", "b", 1.0)
    c.C("cb", "b", "0", 1.0)
    sim = P.Simulator(c, 4.0, {"g": 0}, backend=be, precision="required")
    sim.add_trigger("t", "v(a)", "g", 1, const=-0.5, delay=0.25)
    return sim


def main():
    for be in ("python", "cpp"):
        sim = simulator(be)
        x0 = np.zeros(len(sim.state_names))
        run = sim.replay(x0, 0.0, 2.0, jac=True)
        i, j = sim.state_names.index("cb.v"), sim.state_names.index("c.v")
        ends = [sim.replay(x0 + h * np.eye(len(x0))[j], 0.0, 2.0)["x"][i] for h in (1e-4, -1e-4)]
        print("%-6s d v(b) / d v(a): run %.4f, bad %s, one-sided %s; differences %.4f and %.4f" % (
            be, run["Jz"][i, j], run["jac_bad"], run["jac_nonsmooth"],
            (ends[0] - run["x"][i]) / 1e-4, (run["x"][i] - ends[1]) / 1e-4))


if __name__ == "__main__":
    main()
