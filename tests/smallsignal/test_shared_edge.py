"""Single physical transition when a comparator controls two delayed complementary gates."""

from tests.support.numeric import finite_max
from ._support import np, run
import pwlsim as P
from pwlx.smallsignal import Parameter, Threshold, floquet, linearize, sampled_parameters


def paired(duty=.42, *, straddle=False, peak=7.):
    period, delay = 10e-6, .35e-6
    phase = (1-duty)*period + delay/2 if straddle else 0.
    c = P.Circuit()
    c.V("Vg", "g", "0", 12.)
    c.V("Vo", "o", "0", 12*duty)
    c.L("L", "s", "o", 18e-6)
    c.SW("H", "g", "s", 0., np.inf, "hi")
    c.SW("Lo", "s", "0", 0., np.inf, "lo")
    sim = P.Simulator(c, period, P.pwm(period, .94, phase=phase, hi="hi", lo="lo"),
                      steps=48, tol_event=1e-18)
    sim.add_trigger("hoff", "L.i", "hi", 0, const=-peak, delay=delay)
    sim.add_trigger("lon", "L.i", "lo", 1, const=-peak, delay=delay)
    m1 = 12*(1-duty)/18e-6
    x = peak - m1*(duty*period-delay) + m1*((-phase) % period)
    pending = [(delay/2, name, val) for name, val in (("hi", 0), ("lo", 1))] if straddle else []
    return sim, x, pending


def test_shared_gate_stability():
    """The actual inductor flow changes once. F'=1-(m1+m2)/m1=-D/(1-D).
    A tied pending pair adds one independent time displacement, with matrix
    [[1,M],[-1/m1,-M/m1]], M=m1+m2. The two timer records share a derivative."""
    duty = .42
    m1, total = 12*(1-duty)/18e-6, 12/18e-6
    worst = 0.
    for cross in (False, True):
        sim, x, pending = paired(straddle=cross)
        orbit = sim.steady_state(x0=[x], n_init=0, pending0=pending, origin=0, tol=1e-10)
        f = floquet(orbit)
        expected = np.array([[1., total], [-1/m1, -total/m1]]) if cross else np.array([[-duty/(1-duty)]])
        assert f.method == "shared-edge variational map" and f.matrix.shape == expected.shape
        worst = finite_max(worst, np.max(abs(f.matrix/expected-1)), abs(f.spectral_radius-duty/(1-duty)))
        ports = {"peak": (Threshold("hoff"), Threshold("lon"))}
        m = linearize(orbit, ports, {"i": "L.i"}).sampled()
        diff = sampled_parameters(orbit, {"peak": Parameter(7., lambda v: paired(straddle=cross, peak=v)[0])},
                                  {"i": "L.i"})
        expected_b = np.array([0., 1/m1] if cross else [total/m1])
        # The two rows have different units (A/A and s/A). Use their physical current and trip-time gains.
        scales = [total/m1, 1/m1] if cross else [total/m1]
        worst = finite_max(worst, finite_max(abs(m.B[:, 0]-expected_b)/scales), finite_max(abs(diff.B[:, 0]-expected_b)/scales))
    return worst, 1e-9


def test_shared_delay_spectrum():
    """The entire synchronous leg shifts by one delayed comparator time. Independent
    plateau integration gives H0=beta*(z-1)*exp(-s*td)/((z-lambda)*sT)."""
    sim, x, _ = paired()
    orbit = sim.steady_state(x0=[x], n_init=0, origin=0)
    model = linearize(orbit, {"r": (Threshold("hoff"), Threshold("lon"))}, {"i": "L.i"})
    ft = np.array([.014, .33, .5, 1.2])
    z = np.exp(2j*np.pi*ft)
    lam = -.42/.58
    h = (1-lam)*(z-1)*np.exp(-2j*np.pi*ft*.035)/((z-lam)*2j*np.pi*ft)
    try:
        linearize(orbit, {"one comparator": Threshold("lon")}, {"i": "L.i"})
    except ValueError as error:
        assert "independently perturbed" in str(error)
    else:
        raise AssertionError("independent timing could insert an ideal shoot-through state")
    return finite_max(abs(model.transfer("r", "i", ft/sim.T)/h-1)), 1e-9


if __name__ == "__main__":
    raise SystemExit(bool(run(globals())))
