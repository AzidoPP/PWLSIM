"""Return ratios at a marginal closed-loop pole with divergent individual probe gains."""

from tests.support.numeric import finite_max
from ._support import np, run
from scipy.optimize import brentq
from pwlx.smallsignal import Injection, Source, floquet, linearize
from pwlx.smallsignal.examples.buck_loop import buck_loop, probes
from pwlx.smallsignal.examples.peak_current import current_mode
import pwlsim as P


def test_marginal_single_injection():
    """At the exact current-mode flip H=2(z-1)/[(z+1)sT] diverges. With a
    nonloading probe measured across -i and e-i, its return ratio is H/(1-H)
    and its finite limit is -1 at the pole."""
    base, guess = current_mode(.5, 0.)
    c = base.ckt
    c.V("Test", "e", "0", 0.)
    sim = P.Simulator(c, base.T, base.gates, steps=48, tol_event=1e-18)
    sim.add_trigger("peak", {"L.i": 1., "Test.v": -1.}, "g", 0, const=-7.)
    orbit = sim.steady_state(orbit="any", x0=guess, n_init=0)
    model = linearize(orbit, {"probe": Source("Test")},
                      {"returned": {"L.i": -1.}, "driven": {"Test.v": 1., "L.i": -1.}})
    point = Injection("probe", "returned", "driven")
    ft = np.array([.31, .49, .5, .51, .73])
    z = np.exp(2j*np.pi*ft)
    expected = 2*(z-1)/((z+1)*2j*np.pi*ft-2*(z-1))
    return finite_max(abs(model.loop_gain(point, ft/sim.T)/expected-1)), 1e-10


def test_marginal_dual_injection():
    """Locate the actual type-II buck's complex unit root. Its nonzero autonomous
    phasor satisfies equal terminal voltages and opposite arm currents at the intact
    probe. All normalized return ratios approach -1. The independent harmonic
    characteristic places this neutral frequency at 17.011092 kHz."""
    s, _ = buck_loop()
    seed = s.steady_state(orbit="any")
    def solve(scale):
        sim, outputs = buck_loop(gain_scale=scale)
        return sim.steady_state(orbit="any", x0=seed.x0, n_init=0, nsamp=2, tol=1e-11), outputs
    scale = brentq(lambda p: floquet(solve(p)[0]).radial_margin, 7.25, 7.29, xtol=3e-14)
    orbit, outputs = solve(scale)
    modes = floquet(orbit).transverse
    mu = modes[np.argmax(abs(modes))]
    f = abs(np.angle(mu))/(2*np.pi*orbit.span)
    model = linearize(orbit, {"series": Source("Vs"), "shunt": Source("Ip")}, outputs)
    try:
        model.response(f)
    except ValueError as error:
        assert "excites a Floquet pole" in str(error)
    else:
        raise AssertionError("the unnormalized physical probe excites the neutral pair")
    point = probes()
    ratios = np.array([model.loop_gain(pt, f) for pt in (point.voltage, point.current, point)])
    return finite_max(abs(ratios+1)), 1e-9, f"f={f:.6f} Hz"


if __name__ == "__main__":
    raise SystemExit(bool(run(globals())))
