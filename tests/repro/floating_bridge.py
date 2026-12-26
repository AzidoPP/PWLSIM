"""A diode bridge whose circuit reaches ground only through a large resistance Rg: a floating sine source, an inductor and
a resistor feed a bridge into a dc source.  The current does not depend on Rg; between two zeros of the current it has a
closed form.  Prints, per backend and Rg, the largest deviation of the current while it first flows, or the refusal.

    python -B -m tests.repro.floating_bridge"""
import math
import os
import warnings

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np
import pwlsim as P

V, F, PHASE, L, R, VF, RON, E = 8.287, 108.2e3, 131.9, 4.41e-9, 33e-3, 0.7, 20e-3, 2.486


def bridge(rg):
    c = P.Circuit("floating bridge")
    c.V("Vs", "w", "b", P.Sine(amplitude=V, freq=F, phase=PHASE))
    c.L("L", "w", "x", L)
    c.R("R", "x", "a", R)
    c.R("Rg", "b", "0", rg)
    c.V("E", "o", "0", E)
    for name, anode, cathode in (("Da", "a", "o"), ("Db", "b", "o"), ("Dc", "0", "a"), ("Dd", "0", "b")):
        c.D(name, anode, cathode, VF, RON, float("inf"))
    return c


def current(times):
    """the current of R from the first zero of the drive on, while it flows from b to a (closed form)"""
    w, r, u = 2 * math.pi * F, R + 2 * RON, E + 2 * VF
    ph = math.radians(PHASE)
    start = (math.pi - ph + math.asin(u / V)) / w                 # |v| rises over E + 2 vf in the negative half wave

    def forced(t):
        return V * (r * math.sin(w * t + ph) - w * L * math.cos(w * t + ph)) / (r * r + (w * L) ** 2) + u / r
    return start, np.array([forced(t) - forced(start) * math.exp(-(t - start) * r / L) for t in times])


def main():
    start, _ = current([])
    conducting = 0.6 * (0.5 - math.asin((E + 2 * VF) / V) / math.pi) / F
    for rg in (1e10, 1e9, 1e8, 1e6):
        for be in ("python", "cpp"):
            sim = P.Simulator(bridge(rg), 1e-5, {}, backend=be, precision="required")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    t, y = sim.transient(2e-5, nsamp=1000).samples("R.i")
                except P.PWLError as x:
                    print("Rg %.0e  %-6s %s: %s" % (rg, be, type(x).__name__, str(x)[:110]))
                    continue
            part = (t > start) & (t < start + conducting)
            reference = current(t[part])[1]
            print("Rg %.0e  %-6s deviation %.1e of the peak"
                  % (rg, be, np.max(np.abs(y[part] - reference)) / np.max(np.abs(reference))))


if __name__ == "__main__":
    main()
