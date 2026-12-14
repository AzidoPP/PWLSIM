"""Near-unity multipliers, stateless switching and cancellation at the clock."""

from tests.support.numeric import finite_max
from ._support import np, run
from pwlx.smallsignal import Edge, Source, boundaries, floquet, linearize, stability, stability_sensitivity
import pwlsim as P


def test_slow_rc():
    """For RC≫T, the periodic closure divides two quantities of order T/RC.
    The exact held column is -expm1(-T/RC). Continuous gain is 1/(1+sRC)
    and held gain is (1-a)/(z-a). The second RC prevents whole-matrix norms
    from treating the configuration as uniformly slow."""
    worst = 0.
    for tau in (1e4, 1e8, 1e12, 1e16):
        c = P.Circuit()
        c.V("Vg", "v", "0", 1.)
        c.R("R", "v", "o", tau)
        c.C("C", "o", "0", 1.)
        c.R("Rfast", "v", "a", .2)
        c.C("Cfast", "a", "0", 1.)
        sim = P.Simulator(c, 1.)
        orbit = sim.steady_state(x0=[1., 1.], n_init=0)
        model = linearize(orbit, {"line": Source("Vg")}, {"o": "C.v"})
        held = model.sampled()
        f = np.array([0., .12/tau, -.7/tau])
        s = 2j*np.pi*f
        inc = np.expm1(-1/tau)
        continuous = 1/(1+s*tau)
        sampled = -inc/(np.expm1(s)-inc)
        worst = finite_max(worst, finite_max(abs(model.transfer("line", "o", f)/continuous-1)),
                    finite_max(abs(held.response(f)[:, 0, 0]/sampled-1)), abs(held.map_increment[0, 0]/inc-1))
    return worst, 1e-11


def test_stateless_mixer():
    """A resistive PWM divider is an algebraic mixer. With no stored state, its
    line gain is the Fourier coefficient of its two conductance-divider levels.
    Duty gain is the voltage step times exp(-j 2pi kD), at every injection frequency."""
    duty, period, vg, r = .29, 1e-5, 5., 7.
    c = P.Circuit()
    c.V("Vg", "g", "0", vg)
    c.SW("S", "g", "o", 1.5, 18., "g")
    c.R("RL", "o", "0", r)
    sim = P.Simulator(c, period, {"g": [(0., duty*period)]})
    orbit = sim.steady_state(n_init=0)
    model = linearize(orbit, {"line": Source("Vg"), "duty": Edge(duty, period)}, {"o": "v(o)"})
    assert model.sampled().A.shape == (0, 0)
    on, off = r/(r+1.5), r/(r+18)
    f = np.array([0., .37, 2.1])/period
    worst = 0.
    for k, h in model.sidebands(f, [-1, 0, 2]).items():
        p = duty*np.sinc(k*duty)*np.exp(-1j*np.pi*k*duty)
        line = (off if k == 0 else 0.) + (on-off)*p
        edge = vg*(on-off)*np.exp(-2j*np.pi*k*duty)
        worst = finite_max(worst, np.max(abs(h[:, 0]/[line, edge]-1)))
    return worst, 1e-11


def test_weak_floquet_margin():
    """For one-second clocks and RC=10^8 through 10^20 seconds, radial margin is
    -expm1(-1/RC) and the Floquet exponent is -1/RC. The mode remains distinguishable
    from neutral even when the binary64 multiplier itself rounds to exactly one."""
    worst = 0.
    for tau in (1e8, 1e12, 1e16, 1e20):
        c = P.Circuit()
        c.V("V", "v", "0", 1.)
        c.R("R", "v", "o", tau)
        c.C("C", "o", "0", 1., v0=1.)
        f = floquet(P.Simulator(c, 1.).steady_state(n_init=0))
        assert f.status == "stable"
        worst = finite_max(worst, abs(f.radial_margin/(-np.expm1(-1/tau))-1),
                    abs(f.decay_rate*tau-1), abs(f.exponents[0]*tau+1))
    def family(p):
        delta = np.diag([(p-.42)*1e-19, -.35])
        return stability(np.eye(2)+delta, 1., map_increment=delta)
    hit, = boundaries([.1, .9], family)
    assert hit.kind == "saddle-node" and hit.direction == "outward"
    slope = stability_sensitivity(family, .2)
    return finite_max(worst, abs(hit.parameter-.42), abs(slope.margin_right/(-1e-19)-1)), 1e-9


if __name__ == "__main__":
    raise SystemExit(bool(run(globals())))
