"""Analytic period maps, including exact current-mode and section events."""

from tests.support.numeric import finite_max, finite_min
from ._support import np, run
from pwlx.smallsignal import boundaries, floquet, stability
import pwlsim as P


from pwlx.smallsignal.examples.peak_current import current_mode


def test_switched_rc_rl():
    """Two independent stores. Integrating their scalar decay laws in each gate state
    gives exp[-T(D/r1+(1-D)/r2)/C] and exp[-T(D*r1+(1-D)*r2)/L]."""
    period, cap, ind = 8e-6, 2e-6, 50e-6
    worst = 0.
    for duty in (.09, .37, .87):
        c = P.Circuit()
        c.V("V", "in", "0", 3.)
        c.C("C", "a", "0", cap)
        c.SW("Sc", "in", "a", 2., 21., "clk")
        c.L("L", "in", "b", ind)
        c.SW("Sl", "b", "0", 1.4, 9., "clk")
        sim = P.Simulator(c, period, {"clk": [(0, duty * period)]})
        f = floquet(sim.steady_state(orbit="any"))
        ref = np.sort([np.exp(-period * (duty / 2 + (1 - duty) / 21) / cap),
                       np.exp(-period * (duty * 1.4 + (1 - duty) * 9) / ind)])
        worst = finite_max(worst, finite_max(abs(np.sort(f.multipliers) / ref - 1)),
                    abs(f.radial_margin - (1 - ref[-1])), abs(f.decay_rate * period + np.log(ref[-1])))
    return worst, 1e-11


def test_peak_current_boundary():
    """Trip-time derivative is -1/(m1+ma). End-current derivative is
    1-(m1+m2)/(m1+ma). With Vo=D Vg, lambda=-1 at D=1/2+ma L/Vg."""
    worst = 0.
    for slope in (0., 4e4, 1.2e5):
        critical = .5 + slope * 18e-6 / 12.

        def spectrum(duty):
            sim, guess = current_mode(duty, slope)
            return floquet(sim.steady_state(orbit="any", x0=guess, n_init=0, tol=1e-11, nsamp=2))

        for duty in (critical - .045, critical, critical + .045):
            model = spectrum(duty)
            predicted = (slope - 12 * duty / 18e-6) / (slope + 12 * (1 - duty) / 18e-6)
            worst = finite_max(worst, finite_min(abs(model.multipliers - predicted)))
        hit, = boundaries([critical - .045, critical + .045], spectrum)
        assert (hit.kind, hit.direction) == ("period-doubling", "outward")
        worst = finite_max(worst, abs(hit.parameter - critical))
    return worst, 1e-9


def test_delayed_current_mode():
    """Across the sampling clock the stored timer adds one coordinate. A constant
    turn-off delay changes the DC peak, while the trip-time derivative is unchanged.
    The two eigenvalues are zero (overwritten timer) and -m2/m1."""
    duty, delay, period = .63, .35e-6, 10e-6
    phase = period - duty * period + delay / 2
    sim, guess = current_mode(duty, 0., delay=delay, phase=phase)
    orbit = sim.steady_state(orbit="any", x0=guess, n_init=0, gv0={"g": 1},
                             pending0=[(delay / 2, "g", 0)], origin=0, tol=1e-10)
    assert len(orbit.info["pending"]) == 1
    vals = np.sort(floquet(orbit).multipliers.real)
    return finite_max(abs(vals - [-duty / (1 - duty), 0.])), 1e-9


def test_autonomous_section():
    """RC relaxation oscillator. On: v -> 2/3 V with tau=2RC/3. Off:
    v -> 0 with tau=2RC. The independent RC decays by exp(-period/tau_y)
    while time translation of the entire orbit has multiplier +1."""
    c = P.Circuit()
    c.V("V", "in", "0", 1.)
    c.R("R", "in", "b", 1e3)
    c.SW("S", "b", "a", 0., np.inf, "g")
    c.R("R2", "a", "0", 2e3)
    c.C("C", "a", "0", 1e-6)
    c.R("Ry", "y", "0", 5e3)
    c.C("Cy", "y", "0", 1e-6)
    sim = P.Simulator(c, .004, {"g": 0}, steps=64, tol_event=1e-15)
    low, high = .2, .5
    sim.add_trigger("low", "C.v", "g", 1, direction=-1, const=-low)
    sim.add_trigger("high", "C.v", "g", 0, const=-high)
    orbit = sim.steady_state_autonomous("low", orbit="any", x0={"C.v": low}, gv0={"g": 1}, tol=1e-11)
    period = (2e-3 / 3 * np.log((2/3 - low) / (2/3 - high)) + 2e-3 * np.log(high / low))
    result = floquet(orbit, section="low")
    transverse, = result.transverse
    assert result.multipliers[0] == 1 and result.status == "stable"
    return finite_max(abs(orbit.span / period - 1), abs(transverse / np.exp(-period / .005) - 1)), 1e-10


def test_crossing_types():
    """A real pole 0.7+p crosses +1 at 0.3. A rotation through 0.37 rad
    with radius 1.5-p crosses inward at 0.5. The stable poles interchange
    proximity in modulus, so tracking only the dominant pole misses a crossing."""
    co, si = np.cos(.37), np.sin(.37)

    def evaluate(p):
        a = np.eye(3) * (.7 + p)
        a[1:, 1:] = np.array([[co, -si], [si, co]]) * (1.5 - p)
        return stability(a, 1.)

    hits = boundaries([.1, .3, .4, .6], evaluate)
    assert [(h.kind, h.direction) for h in hits] == [("saddle-node", "outward"),
                                                       ("Neimark-Sacker", "inward")]
    return finite_max(abs(h.parameter - x) for h, x in zip(hits, [.3, .5])), 1e-12


if __name__ == "__main__":
    raise SystemExit(bool(run(globals())))
