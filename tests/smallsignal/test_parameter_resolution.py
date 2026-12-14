"""Resolution and two-sided differentiability of held scalar factory parameters."""

from tests.support.numeric import finite_max
from ._support import np, run
from .test_simultaneous import independent_legs, leg_simulator
from pwlx.smallsignal import Parameter, sampled_parameters
import pwlsim as P


def test_sub_ulp_parameter():
    """T=C=1 micro in SI gives endpoint dV/dI=T/C=1 ohm. The separate 1-ohm
    branch gives dy_start/dI=1 on a 100 V DC offset. At a 2e-16 A step both
    absolute observations round to unchanged values in binary64."""
    def build(current):
        c = P.Circuit()
        c.I("Icap", "0", "c", current)
        c.C("C", "c", "0", 1e-6, v0=100.)
        c.I("Ires", "0", "r", current)
        c.R("R", "r", "0", 1.)
        return P.Simulator(c, 1e-6)
    orbit = build(0.).steady_state(n_init=0)
    p = Parameter(0., build, step=2e-16)
    model = sampled_parameters(orbit, {"amps": p}, {"y": "C.v + R.v"})
    assert 100.+p.step == 100. and model.differences["amps"].error.max() < 1e-10
    return finite_max(abs(model.B[0, 0]-1), abs(model.D[0, 0]-1)), 1e-10


def test_step_control_and_cusp():
    """A trial duty below zero has no pulse and must be shortened into the smooth
    branch. On that branch Bd=Eoff*T*(fon-foff). A resistor R0+|p| has incompatible
    one-sided slopes even though its central quotient alone is zero."""
    period, duty, cap = 20e-6, .025, 4e-6
    def build(d):
        c = P.Circuit()
        c.V("V", "p", "0", 2.)
        c.SW("S", "p", "o", 1., 30., "g")
        c.C("C", "o", "0", cap)
        c.R("R", "o", "0", 5.)
        return P.Simulator(c, period, {"g": [(0., d*period)] if d > 0 else 0})
    orbit = build(duty).steady_state()
    m = sampled_parameters(orbit, {"d": Parameter(duty, build, step=.1)}, {"y": "C.v"})
    assert m.differences["d"].step < duty
    xe = 2/1.2 + (orbit.x0[0]-2/1.2)*np.exp(-1.2*duty*period/cap)
    reference = period*(2-xe)*(1-1/30)/cap*np.exp(-(1/30+.2)*(1-duty)*period/cap)
    def kink(p):
        c = P.Circuit()
        c.I("I", "0", "o", 1.)
        c.R("R", "o", "0", 1+abs(p))
        return P.Simulator(c, 1.)
    try:
        sampled_parameters(kink(0.).steady_state(n_init=0), {"p": Parameter(0., kink, .1)}, {"v": "R.v"})
    except ValueError as error:
        assert "both sides" in str(error)
    else:
        raise AssertionError("absolute value has no two-sided derivative at zero")
    return abs(m.B[0, 0]/reference-1), 1e-9


def test_parameter_splits_commuting_edges():
    """Changing only the first reference separates the coincident comparator firings
    of two independent legs. Its endpoint derivative is 1/(1-D) in that leg and zero
    in the other lane, regardless of which leg switches first."""
    orbit = independent_legs()
    m = sampled_parameters(orbit, {"a": Parameter(5., lambda p: leg_simulator(peak_a=p)[0])},
                           {"ia": "La.i", "ib": "Lb.i"})
    return finite_max(abs(m.B[0, 0]*(1-.375)-1), abs(m.B[1, 0]), np.max(abs(m.D))), 1e-9


def test_representable_parameter_steps():
    """A 4.6-ULP trial at 1e8 rounds to nonuniform physical offsets. A 1-ohm
    transresistance must still differentiate to one. A positive resistor also
    has slope one when the initial trial reaches an inadmissible negative resistance."""
    baseline = 1e8
    def small_current(p):
        c = P.Circuit()
        c.I("I", "0", "v", p-baseline)
        c.R("R", "v", "0", 1.)
        return P.Simulator(c, 1.)
    def positive_resistance(p):
        c = P.Circuit()
        c.I("I", "0", "v", 1.)
        c.R("R", "v", "0", p)
        return P.Simulator(c, 1.)
    errors = []
    for build, nominal, step in ((small_current, baseline, 4.6*np.spacing(baseline)),
                                 (positive_resistance, .001, .01)):
        orbit = build(nominal).steady_state(n_init=0)
        m = sampled_parameters(orbit, {"p": Parameter(nominal, build, step)}, {"v": "R.v"})
        errors.append(abs(m.D[0, 0]-1))
    return finite_max(errors), 1e-11


if __name__ == "__main__":
    raise SystemExit(bool(run(globals())))
