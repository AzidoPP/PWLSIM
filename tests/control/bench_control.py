"""Single-process warm-cache timings: one analytic peak-current orbit on trigger cards and on logic cards, and the
sampled PI fixed point with its exact monodromy."""
from ._checks import near_error
import math
import platform
import sys
from time import perf_counter

import numpy as np
import scipy
import pwlsim as P
from pwlx.control import current_mode, guarded_current_mode, sampled_pwm


def timed(label, sim, evaluate):
    evaluate()
    rows = []
    for _ in range(3):
        calls = sim.stats["n_runs"]
        start = perf_counter()
        error, segments = evaluate()
        rows.append((perf_counter()-start, sim.stats["n_runs"]-calls, segments, error))
    seconds, calls, segments, _ = min(rows)
    print(f"{label} min3_s={seconds:.6f} native_runs={calls} pieces={segments} "
          f"worst_scaled={max(row[3] for row in rows):.3e}")
    if max(row[3] for row in rows) > 1e-9:
        raise AssertionError("benchmark disagrees with its analytic orbit")


def plant(t, valley):
    c = P.Circuit()
    c.V("line", "in", "0", 8)
    c.V("load", "out", "0", 3.2)
    c.SW("S", "in", "sw", 0, 1e6, "q")
    c.D("D", "0", "sw", 0, 0, 1e6)
    c.L("L", "sw", "out", 10e-6, i0=valley)
    return c


def main():
    t, cycles, peak = 3e-6, 64, 2.5
    valley = peak-(8-3.2)/10e-6*0.4*t
    mean = 0.5*(valley+peak)
    print(platform.node(), platform.platform(), sys.version.split()[0], np.__version__, scipy.__version__)
    print(f"{cycles} clocks, 4 uniform samples per clock, full integrals, cache primed")
    c = plant(t, valley)
    native = current_mode(c, "peak", t, "L.i", peak, "q", max_interval=0.88)
    sim = native.simulator(c, t, steps=48, tol_event=t*1e-13)

    def trigger_trace():
        r = sim.transient(cycles*t, nsamp=4)
        return near_error([r.avg("L.i"), r.x1[0]], [mean, valley], peak), len(r.pieces)
    timed("peak on triggers", sim, trigger_trace)

    c = plant(t, valley)
    guarded_current_mode(c, "peak", t, "L.i", peak, "q", max_interval=0.88)
    logic = P.Simulator(c, t, {}, steps=48, tol_event=t*1e-13)

    def logic_trace():
        r = logic.transient(cycles*t, nsamp=4)
        return near_error([r.avg("L.i"), r.x1[0]], [mean, valley], peak), len(r.pieces)
    timed("peak on logic cards", logic, logic_trace)

    sample, tau, ref, kp, ki = 0.1, 0.4, 0.42, 0.7, 1.6
    c = P.Circuit()
    c.V("source", "p", "0", 1)
    c.SW("high", "p", "sw", 0, math.inf, "hi")
    c.SW("low", "sw", "0", 0, math.inf, "lo")
    c.R("R", "sw", "out", 1)
    c.C("C", "out", "0", tau, v0=ref)
    a = math.exp(-sample/tau)
    duty = 1+tau/sample*math.log(a+(1-a)*ref)
    c.Clock("clk", sample)
    c.DiscretePID("pi", f"{ref} - C.v", "clk", ts=sample, kp=kp, ki=ki, lower=0, upper=1, antiwindup="track",
                  i0=duty)
    sampled_pwm(c, "pulse", sample, "pi.y0", "hi", clock="clk", complement="lo")
    pi = P.Simulator(c, sample, {})

    def fixed_point():
        orbit = pi.steady_state(tol=1e-11, nsamp=4)
        x = orbit.x0
        return near_error([x[pi.state_names.index("C.v")], orbit.avg("C.v")], [ref, duty], 1), len(orbit.pieces)
    timed("sampled PI fixed point and monodromy", pi, fixed_point)


if __name__ == "__main__":
    main()
