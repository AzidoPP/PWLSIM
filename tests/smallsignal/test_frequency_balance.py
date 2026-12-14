"""Independent references for the optional state-balance output reconstruction."""

from tests.support.numeric import finite_max
from ._support import np, run
from .test_autonomous import analytic, oscillator
from .test_resonant import rectified_reference
from pwlx.smallsignal import Threshold, linearize
from pwlx.smallsignal.examples.llc import example
from pwlx.smallsignal.examples.peak_current import current_mode


def test_state_balance_switched_tones():
    """Moving current trip, free-running phase with a held reference, and FM of
    a rectified tank exercise the Fourier state equation with jumps, variable
    coordinates and discontinuous observations."""
    sim, guess = current_mode(.44, 2e4)
    r = sim.steady_state(x0=guess, n_init=0)
    model = linearize(r, {"peak": Threshold("peak")}, {"i": "L.i"})
    ft = np.array([.031, .48, .5, .97, 1.13])
    beta = (12/18e-6)/(12*.56/18e-6+2e4)
    z = np.exp(2j*np.pi*ft)
    worst = 0.
    for k, h in model.sidebands(ft/sim.T, [-1, 0, 2], method="balance").items():
        expected = beta*np.exp(-2j*np.pi*k*.44)*np.exp(1j*np.pi*(ft+k))*np.sinc(ft+k)/(z-(1-beta))
        worst = finite_max(worst, finite_max(abs(h[:, 0, 0]/expected-1)))
    delay = 64e-6
    orbit = oscillator(delay)
    period, charge, da, dt, _, _ = analytic(delay)
    auto = linearize(orbit, {"h": Threshold("high")}, {"flag": "v(flag)"}, section="low")
    left = dt[0]/np.expm1(2j*np.pi*ft)
    for k, h in auto.sidebands(ft/period, [-1, 0, 1], hold=True, method="balance").items():
        s = 2j*np.pi*(ft+k)/period
        target = ((left+da[0])*np.exp(-s*(delay+charge)) - left*np.exp(-s*delay))/period
        worst = finite_max(worst, finite_max(abs(h[:, 0, 0]/target-1)))
    _, tank = example()
    f = [230., 7200., 52000.]
    _, ref = rectified_reference(115e3, 9., f, [-2, 0, 2])
    for k, expected in ref.items():
        h = tank.transfer("frequency", "dc", f, sideband=k, method="balance")
        worst = finite_max(worst, finite_max(abs(h/expected-1)))
    return worst, 1e-9


if __name__ == "__main__":
    raise SystemExit(bool(run(globals())))
