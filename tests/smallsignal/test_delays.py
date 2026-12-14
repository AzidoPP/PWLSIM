"""Delayed comparator actions, augmented states and sideband transport."""

from tests.support.numeric import finite_max
from ._support import np, relative, run
from pwlx.smallsignal import Frequency, Threshold, floquet, linearize
from pwlx.smallsignal.examples.peak_current import current_mode
import pwlsim as P


def test_delayed_current_harmonics():
    """The current threshold samples its input at the trip, delay seconds before the
    physical switch edge. Transport contributes exp(-s delay), and shifting the
    clock origin gives the sideband factor exp(-j k W t_off). DC FM changes
    mean triangular ripple by m1*D/(2 fs^2), keeping the physical delay fixed."""
    duty, period, delay = .42, 10e-6, .35e-6
    fs = 1/period
    beta = 1/(1-duty)
    lam = 1-beta
    worst = 0.
    for phase in (0., (1-duty)*period + delay/2):
        sim, guess = current_mode(duty, 0., delay=delay, phase=phase)
        pending = [(delay/2, "g", 0)] if phase else []
        orbit = sim.steady_state(x0=guess, n_init=0, pending0=pending, gv0={"g": 1},
                                 origin=0, tol=1e-10)
        model = linearize(orbit, {"r": Threshold("peak"), "fm": Frequency()}, {"i": "L.i"})
        sampled = model.sampled()
        exact = floquet(orbit)
        worst = finite_max(worst, relative(sampled.A, exact.matrix))
        if phase:
            slope = 12*(1-duty)/18e-6
            expected_b = np.array([0., 1/slope])
        else:
            expected_b = [beta]
        worst = finite_max(worst, relative(sampled.B[:, 0], expected_b))
        ft = np.array([.012, .23, .49, .8, 1.37])
        z = np.exp(2j*np.pi*ft)
        for k in (-1, 0, 2):
            measured = model.transfer("r", "i", ft*fs, sideband=k)
            h = (beta*(z-1)*np.exp(-2j*np.pi*(ft*delay/period+k*(phase/period+duty)))
                 / ((z-lam)*2j*np.pi*(ft+k)))
            worst = finite_max(worst, finite_max(abs(measured/h-1)))
        dc_fm = model.transfer("fm", "i", 0.)
        worst = finite_max(worst, abs(dc_fm/(12*(1-duty)/18e-6*duty/(2*fs**2))-1))
    return worst, 1e-9


def test_multiperiod_delay():
    """A ramp of 1/T V/s trips at 0.2T. A delayed action 2.3T later closes a
    50% voltage pulse. The timing transfer of the 1 V pulse is exp(-s*2.3T)
    with sideband phase (-1)^k. Two actions remain pending at the strobe."""
    period, reset_r, cap = 10e-6, .12, 1e-6
    c = P.Circuit()
    c.V("V", "v", "0", 1.)
    c.SW("S", "v", "o", 0., np.inf, "g")
    c.R("R", "o", "0", 10.)
    c.C("Ramp", "r", "0", cap)
    c.I("I", "0", "r", cap/period)
    c.SW("Reset", "r", "0", reset_r, np.inf, "reset")
    gates = {"g": [(0., .91*period)], "reset": [(.8*period, period)]}
    sim = P.Simulator(c, period, gates, steps=32, tol_event=period*1e-14)
    decay = np.exp(-.2*period/(reset_r*cap))
    ramp0 = cap/period*reset_r + .8*decay/(1-decay)
    sim.add_trigger("trip", "Ramp.v", "g", 0, const=-.2-ramp0, delay=2.3*period)
    pending = [(.5*period, "g", 0), (1.5*period, "g", 0)]
    orbit = sim.steady_state(x0=[ramp0], n_init=0, pending0=pending, origin=0, tol=1e-10)
    model = linearize(orbit, {"r": Threshold("trip")}, {"out": "v(o)"})
    assert model.sampled().A.shape == (3, 3)
    f = np.array([.001, .15, .49, .99, 1.35])/period
    worst = 0.
    for k, h in model.sidebands(f, [-2, -1, 0, 1, 2]).items():
        expected = np.exp(-2j*np.pi*f*2.3*period)*(-1.)**k
        worst = finite_max(worst, finite_max(abs(h[:, 0, 0]/expected-1)))
    return worst, 1e-9


if __name__ == "__main__":
    raise SystemExit(bool(run(globals())))
