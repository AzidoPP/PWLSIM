"""An LC tank whose voltage peak touches an ideal clamp: the diode must never conduct (closed form: v = V0 cos(w t)
reaches the clamp V0 with zero slope and turns back, i_D = 0).  Prints, per backend, the (L, C, periods) whose run
turns the diode on at a touch, and the end state's deviation from V0 per period of the plain tank (the rounding of the
propagation decides on which side of the clamp a touch lands).

    python -B -m tests.repro.grazing_clamp"""
import math
import os
import warnings

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import pwlsim as P

V0 = 1.0
INDUCTANCES = (1e-6, 2e-6, 3.3e-6, 4.7e-6, 1e-5, 2.2e-5)
CAPACITANCES = (1e-6, 1.5e-6, 2.2e-6, 4.7e-7, 1e-7)
PERIODS = (1, 2, 3, 5)


def tank(L, C, be, clamp=True):
    ck = P.Circuit("graze")
    ck.C("C1", "a", "0", C, v0=V0)
    ck.L("L1", "a", "0", L)
    if clamp:
        ck.D("D1", "a", "k", V0, 0.0, math.inf)
        ck.R("Rk", "k", "0", 1.0)
    return P.Simulator(ck, 2 * math.pi * math.sqrt(L * C), backend=be)


def main():
    warnings.simplefilter("ignore")
    for be in ("python", "cpp"):
        fired, drift = [], []
        for L in INDUCTANCES:
            for C in CAPACITANCES:
                T = 2 * math.pi * math.sqrt(L * C)
                for k in PERIODS:
                    r = tank(L, C, be).transient(k * T, nsamp=40)
                    on = [e["t"] / T for e in r.events for c in e["changes"] if c[0] == "D1"]
                    if on:
                        fired.append((L, C, k, round(on[0], 6)))
                plain = tank(L, C, be, clamp=False).transient(5 * T, nsamp=4)
                drift.append((plain.value("C1.v", "end") - V0) / 5)
        print("%s: the diode conducts at a touch in %d of %d runs, e.g. %s" % (
            be, len(fired), len(INDUCTANCES) * len(CAPACITANCES) * len(PERIODS), fired[:3]))
        print("%s: end state - V0 per period of the plain tank: %.2e .. %.2e" % (be, min(drift), max(drift)))


if __name__ == "__main__":
    main()
