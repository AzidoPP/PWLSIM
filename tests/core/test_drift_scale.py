"""Charge accumulation cannot be periodic at any DC bias."""
import math
import numpy as np
import pwlsim as P


def test_capacitor(be):
    for initial in (0., 1e20):
        c = P.Circuit()
        c.I("i", 0, "x", 1.)
        c.C("c", "x", 0, 1., v0=initial)
        sim = P.Simulator(c, 1., backend=be)
        # The delivered charge is 1 C even when the total voltage rounds to the initial value.
        np.testing.assert_allclose(sim.transient(1.).integral("c.i"), 1., rtol=1e-12)
        with np.testing.assert_raises(P.ConvergenceError):
            sim.steady_state()


def test_no_load(be):
    # In DCM each on pulse stores at least (Vin D T)^2/(2L).
    # The diode only delivers charge to the capacitor and no load removes it.
    c = P.Circuit()
    c.V("v", "p", 0, 12.)
    c.L("l", "p", "x", 100e-6)
    c.SW("s", "x", 0, 0., math.inf, "g")
    c.D("d", "x", "o", 0., 0., math.inf)
    c.C("co", "o", 0, 470e-6)
    for route in ("newton", "evolve"):
        s = P.Simulator(c, 10e-6, {"g": [(0., 5e-6)]}, backend=be)
        with np.testing.assert_raises(P.ConvergenceError):
            s.steady_state(route=route, nsamp=2)


if __name__ == "__main__":
    for backend in ("python", "cpp"):
        test_capacitor(backend)
        test_no_load(backend)
        print("PASS", backend, "driven capacitor and unloaded boost")
