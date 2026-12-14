"""Single-injection general feedback theorem for voltage and current links."""

from tests.support.numeric import finite_max
from ._support import np, run
from pwlx.smallsignal import Injection, Source, linearize
from pwlx.smallsignal.examples.buck_loop import buck_loop, probes
from .test_feedback import closed_form, network
import pwlsim as P


def test_resistive_general_feedback():
    """Source Rs feeds Rl through a zero-bias series probe. For voltage link
    d=g*r, KCL gives r=Vs/(1+g*rho), d=g*r, rho=Rs/Rl. For the current
    link the common voltage is fixed across both arms and Id=-g*Ir, giving
    v=g*Vs/(rho+g). Independently vary g in both exact node equations."""
    rs, rl, mix = 3., 7., .32
    c = P.Circuit()
    c.V("Vg", "src", "0", 1.)
    c.R("Rs", "src", "r", rs)
    c.V("Test", "d", "r", 0.)
    c.R("Rl", "d", "0", rl)
    c.I("Ip", "0", "d", 0.)
    r = P.Simulator(c, 1e-4).steady_state(n_init=0)
    model = linearize(r, {"normal": Source("Vg"), "series": Source("Test"), "shunt": Source("Ip")},
                      {"x": "v(d)", "r": "v(r)", "ix": "Rl.i", "ir": "Test.i",
                       "mix": {"v(r)": 1., "v(d)": mix}})
    voltage = model.general_feedback(Injection("series", "r", "x"), "normal", "mix", 123.)
    current = model.general_feedback(Injection("shunt", "ir", "ix", "current"), "normal", "x", 123.)
    rho = rs/rl
    worst = finite_max(abs(voltage.direct-1), abs(voltage.asymptotic-mix/rho),
                abs(current.direct), abs(current.asymptotic-1))
    for g in (0., .14, 1., 3.7):
        worst = finite_max(worst, abs(voltage.at_gain(g)-(1+mix*g)/(1+g*rho)), abs(current.at_gain(g)-g/(rho+g)))
    return worst, 1e-12


def test_pwm_general_feedback():
    """The terminated harmonic network seen at the voltage probe obeys
    vr=-Zo*Iload-Tv*vx. Observe vr+q*vx. Setting vx=g*vr yields the
    independent transfer -Zo*(1+qg)/(1+gTv), including direct and null returns."""
    sim, outputs = buck_loop("III")
    mix = .37
    outputs["mix"] = {"v(out)": 1., "v(sense)": mix}
    model = linearize(sim.steady_state(), {"load": Source("Sink"), "series": Source("Vs")}, outputs)
    f = np.array([250., 3500., 48000.])
    gft = model.general_feedback(probes().voltage, "load", "mix", f)
    _, tv, _, _ = closed_form(f, "III")
    _, _, _, zo, _ = network(2j*np.pi*f, "III")
    worst = finite_max(finite_max(abs(gft.direct/(-zo)-1)), finite_max(abs(gft.asymptotic/(-zo*mix/tv)-1)))
    for g in (.25, 1., 2.1):
        expected = -zo*(1+mix*g)/(1+g*tv)
        worst = finite_max(worst, finite_max(abs(gft.at_gain(g)/expected-1)))
    return worst, 1e-9


if __name__ == "__main__":
    raise SystemExit(bool(run(globals())))
