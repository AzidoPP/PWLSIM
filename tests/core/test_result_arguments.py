"""Public result and orbit setting domains, including the end points of a recorded piece."""
import math

import numpy as np
import pwlsim as P


def refused(name, call):
    try:
        call()
    except P.InputError as exc:
        assert name in str(exc), exc
    else:
        raise AssertionError(f"accepted invalid {name}")


def test_arguments():
    for be in ("python", "cpp"):
        c = P.Circuit()
        c.V("V", "in", 0, 5.)
        c.R("R", "in", "x", 1000.)
        c.C("C", "x", 0, 1e-6)
        sim = P.Simulator(c, .002, backend=be)
        result = sim.transient(sim.T)
        piece = result.pieces[0]
        span = piece.tb - piece.ta
        for t in (0., span):
            np.testing.assert_allclose(result.state_at(piece, t)[0], -5.*math.expm1(-t/.001), rtol=1e-12)
        for t in (math.nextafter(0., -1.), math.nextafter(span, math.inf), np.nan, [0.]):
            refused("tau", lambda: result.state_at(piece, t))
        for k in (-1, 2.5, np.nan):
            refused("nmax", lambda: result.fourier("v(x)", k))
        for period in (-1., 0., np.nan, np.inf):
            refused("T", lambda: result.fourier("v(x)", 1, T=period))
        # A partial-window coefficient uses the period of the full signal.
        np.testing.assert_allclose(result.fourier("v(in)", 0, T=2*sim.T), [2.5], rtol=1e-12)
        sim.steady_start = "invalid"
        refused("steady_start", lambda: sim.steady_state(route="newton"))
        print("PASS", be, "piece and Fourier arguments, steady start")


if __name__ == "__main__":
    test_arguments()
