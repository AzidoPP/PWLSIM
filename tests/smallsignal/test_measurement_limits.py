"""Open terminal, zero-transfer notch, signed angular margins and a bound probe grid."""

from tests.support.numeric import finite_max
from ._support import np, run
from pwlx.smallsignal import SampledModel, Source, bode, linearize, margins
from pwlx.smallsignal.examples.buck_loop import example, probes
from .test_feedback import closed_form
from scipy.optimize import brentq
import pwlsim as P


def test_open_terminal_and_notch():
    """The clamped capacitor has infinite DC impedance and 1/(sC) elsewhere.
    A response f/1000-2 has an exact zero with undefined phase and two unity
    crossings at 1 and 3 kHz, with signed phase margins 0 and 180 degrees."""
    c = P.Circuit()
    c.V("V", "v", "0", 1.)
    cap = 1e-6
    c.C("C", "v", "0", cap, v0=1.)
    orbit = P.Simulator(c, 1e-5).steady_state(n_init=0)
    model = linearize(orbit, {"v": Source("V")}, {"v": "C.v", "i": "C.i"})
    z = model.impedance([0., 1500.], injection="v", voltage="v", current="i")
    assert np.isinf(abs(z[0]))
    f = np.array([500., 2000., 3500.])
    func = lambda hz: hz/1000-2.
    db, angles = bode(func(f))
    assert np.isneginf(db[1]) and np.isnan(angles[1])
    g1, g2 = margins(f, func(f), evaluate=func).unity_gain
    return finite_max(abs(z[1]*2j*np.pi*1500*cap-1), abs(g1.frequency/1000-1), abs(g2.frequency/3000-1),
               abs(g1.margin), abs(g2.margin-180)), 1e-10


def test_bound_loop_grid():
    """The type-II physical return crosses unity at the independently bracketed
    harmonic-sum root. Binding a grid captures that measurement definition even
    if the calling array is later reused at a different frequency scale."""
    _, full = example()
    grid = np.geomspace(100., 40000., 22)
    view = full.with_loop(probes(), grid)
    grid *= 100.
    hit, = view.margins().unity_gain
    root = brentq(lambda f: abs(closed_form(f, "II")[0])-1, 700., 1300.)
    expected = closed_form(root, "II")[0]
    return finite_max(abs(hit.frequency/root-1), abs(hit.margin-(180+np.degrees(np.angle(expected))))), 1e-9


def test_public_data_snapshot():
    """A sampled system with known H=1/(z-.5) owns its numerical data. Complex-Hz
    arguments have no interpretation on the frequency sweep. Ideal C current after
    engine cache eviction still equals sC times its source and comes from the old record."""
    a = np.array([[.5]])
    model = SampledModel(a, [[1.]], [[1.]], [[0.]], 1., ("u",), ("y",))
    a[0, 0] = .2
    try:
        model.response([1+1j])
    except ValueError as err:
        assert "real Hz" in str(err)
    else:
        raise AssertionError("complex Hz was silently rounded to the real axis")
    cap = 6.3e-6
    c = P.Circuit()
    c.V("V", "v", "0", 1.)
    c.C("C", "v", "0", cap, v0=1.)
    sim = P.Simulator(c, 1e-5)
    orbit = sim.steady_state(n_init=0)
    sim.clear_cache()
    h = linearize(orbit, {"line": Source("V")}, {"i": "C.i"}).transfer("line", "i", 6200.)
    return finite_max(abs(model.z_response(2.)[0, 0]-1/1.5), abs(h/(2j*np.pi*6200*cap)-1)), 1e-12


if __name__ == "__main__":
    raise SystemExit(bool(run(globals())))
