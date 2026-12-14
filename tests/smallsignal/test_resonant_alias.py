"""Distinguish true excitation poles from removable aliases of a periodic return."""

from tests.support.numeric import finite_max
from ._support import np, run
import pwlsim as P
from pwlx.smallsignal import SampledModel, Source, Threshold, linearize
from pwlx.smallsignal.examples.peak_current import current_mode


def test_integrator_carrier_alias():
    """The capacitor integrator has a true pole only at s=0. Its return multiplier
    equals one at every integer carrier image, but its current-source forcing over
    a whole sinusoidal period vanishes. Continuation must recover 1/(sC)."""
    period, cap = 20e-6, 1e-6
    c = P.Circuit()
    c.I("I", "0", "v", 0.)
    c.C("C", "v", "0", cap, v0=1.)
    orbit = P.Simulator(c, period).steady_state(x0=[1.], n_init=0)
    model = linearize(orbit, {"i": Source("I")}, {"v": "C.v"})
    worst = 0.
    f = np.array([-2., -1., 1., 3.])/period
    for k, h in model.sidebands(f, [-2, -1, 0, 2]).items():
        normalized = h[:, 0, 0]*(2j*np.pi*f*cap)
        worst = finite_max(worst, finite_max(abs(normalized-int(k == 0))))
    try:
        model.response(0.)
    except ValueError as err:
        assert "excites a Floquet pole" in str(err)
    else:
        raise AssertionError("a DC current cannot give a bounded capacitor voltage")
    return worst, 1e-9


def test_lc_alias_and_true_pole():
    """An undamped parallel LC has Z=sL/(1+s^2LC). At its natural frequency
    the current drives an unbounded mode. At fs-f0 the return has the identical
    negative-frequency multiplier, while the physical impedance is regular."""
    period, cap = 20e-6, 300e-9
    fs = 1/period
    f0 = fs/3
    ind = 1/(cap*(2*np.pi*f0)**2)
    c = P.Circuit()
    c.C("C", "v", "0", cap)
    c.L("L", "v", "0", ind)
    c.I("I", "0", "v", 0.)
    orbit = P.Simulator(c, period).steady_state(n_init=0)
    model = linearize(orbit, {"i": Source("I")}, {"v": "C.v"})
    f = np.array([fs-f0, fs+f0, 2*fs-f0, f0*(1+1e-6)])
    s = 2j*np.pi*f
    z = s*ind/(1+s*s*ind*cap)
    err = finite_max(abs(model.transfer("i", "v", f)/z-1))
    try:
        model.response(f0)
    except ValueError as error:
        assert "excites a Floquet pole" in str(error)
    else:
        raise AssertionError("current at the undamped LC resonance must grow the tank state")
    return err, 1e-9


def test_sidebands_beside_removable_poles():
    """A pair of unloaded switches samples a capacitor integrator as g(t)*v.
    The exact mixed gain is the rectangular-window coefficient divided by sC.
    The plain capacitor has zero image. Test offsets down to 1e-14 of a clock."""
    period, cap, duty = 20e-6, 1e-6, .31
    c = P.Circuit()
    c.I("I", "0", "v", 0.)
    c.C("C", "v", "0", cap, v0=1.)
    c.SW("Pass", "v", "tap", 0., np.inf, "hi")
    c.SW("Ground", "tap", "0", 0., np.inf, "lo")
    orbit = P.Simulator(c, period, P.pwm(period, duty, hi="hi", lo="lo")).steady_state(n_init=0)
    model = linearize(orbit, {"i": Source("I")}, {"cap": "v(v)", "tap": "v(tap)"})
    offsets = np.array([1e-6, -1e-7, 1e-9, -1e-12, 1e-14])
    f = (1+offsets)/period
    worst = 0.
    for k, h in model.sidebands(f, [-1, 0, 2]).items():
        flat = h[:, :, 0]*(2j*np.pi*f*cap)[:, None]
        p = duty*np.sinc(k*duty)*np.exp(-1j*np.pi*k*duty)
        worst = finite_max(worst, finite_max(abs(flat[:, 0]-int(k == 0))), finite_max(abs(flat[:, 1]-p)))
    return worst, 1e-9


def test_exact_flip_and_hidden_sampled_pole():
    """At D=1/2 a half-clock threshold tone excites the PCM flip pole. The hidden
    integrator of an unrelated sampled channel cancels from its measured rational transfer."""
    sim, guess = current_mode(.5, 0.)
    orbit = sim.steady_state(x0=guess, n_init=0)
    model = linearize(orbit, {"r": Threshold("peak")}, {"i": "L.i"})
    try:
        model.response(.5/sim.T)
    except ValueError as err:
        assert "excites a Floquet pole" in str(err)
    else:
        raise AssertionError("the half-clock pole is driven by the comparator input")
    f = (.5+np.array([1e-6, -1e-9, 1e-12]))/sim.T
    cycles = f*sim.T
    gap = -np.expm1(2j*np.pi*(cycles-.5))
    expected = 2*(gap-2)/(gap*2j*np.pi*cycles)
    near_error = finite_max(abs(model.transfer("r", "i", f)/expected-1))
    hidden = SampledModel(np.diag([1., .5]), [[1.], [1.]], [[0., 1.]], [[.25]], 1., ("u",), ("y",))
    return finite_max(near_error, abs(hidden.response(0.)[0, 0]-2.25)), 1e-11


if __name__ == "__main__":
    raise SystemExit(bool(run(globals())))
