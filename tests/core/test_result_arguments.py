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
    for be in ("cpp",):
        c = P.Circuit()
        c.V("V", "in", 0, 5.)
        c.R("R", "in", "x", 1000.)
        c.C("C", "x", 0, 1e-6)
        sim = P.Simulator(c, .002)
        result = sim.transient(sim.T)
        piece = result.pieces[0]
        span = piece.duration
        for t in (0., span):
            np.testing.assert_allclose(result.state_at(piece, t)[0], -5.*math.expm1(-t/.001), rtol=1e-12)
        np.testing.assert_allclose(result.state_at(piece, [0., span])[:, 0], [0., result.x1[0]], rtol=1e-12)
        for t in (math.nextafter(0., -1.), math.nextafter(span, math.inf), np.nan, [0., -span], [[0.]], "0"):
            refused("tau", lambda: result.state_at(piece, t))
        for k in (-1, 2.5, np.nan):
            refused("nmax", lambda: result.fourier("v(x)", k))
        for period in (-1., 0., np.nan, np.inf):
            refused("T", lambda: result.fourier("v(x)", 1, T=period))
        refused("method", lambda: result.fourier("v(x)", 1, method="fft"))
        for query in (lambda which: result.value("v(x)", which), lambda which: result.stored_energy(which=which), result.state):
            refused("which", lambda: query("mid"))
        for z in ([], np.zeros((1, 3)), [np.nan]):
            refused("z", lambda: result.stored_energy(z))
        np.testing.assert_allclose(result.stored_energy([2.]), 2e-6, rtol=1e-12)
        for ncand in (0, 1.5):
            refused("ncand", lambda: result.peak("v(x)", ncand=ncand))
        for rtol in (-1., np.nan, "1e-6"):
            refused("rtol", lambda: result.audit(rtol))
        for query in (result.split, result.switching):
            refused("not a switch or diode", lambda: query("R"))
        # A partial-window coefficient uses the period of the full signal.
        np.testing.assert_allclose(result.fourier("v(in)", 0, T=2*sim.T), [2.5], rtol=1e-12)
        sim.steady_start = "invalid"
        refused("steady_start", lambda: sim.steady_state(route="newton"))
        print("PASS", be, "arguments of a piece and of the queries, steady start")


if __name__ == "__main__":
    test_arguments()
