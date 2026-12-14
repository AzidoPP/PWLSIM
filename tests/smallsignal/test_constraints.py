"""Charge and flux at ideal source constraints, including derivative readout and moving guards."""

from tests.support.numeric import finite_max
from ._support import np, relative, run
from pwlx.smallsignal import Source, Threshold, floquet, linearize
from pwlx.smallsignal.examples.peak_current import current_mode
import pwlsim as P


def test_dependent_parallel_storage():
    """Parallel capacitors share v. Project the arbitrary initial voltages by conserving
    C1*v1+C2*v2. The physical multiplier is exp(-T/(R(C1+C2))) and the projection adds zero."""
    period, r, c1, c2 = 1e-4, 9., 2e-6, 5e-6
    c = P.Circuit()
    c.V("V", "g", "0", 1.)
    c.R("R", "g", "o", r)
    c.C("A", "o", "0", c1, v0=1.)
    c.C("B", "o", "0", c2, v0=1.)
    orbit = P.Simulator(c, period).steady_state(x0=[1., 1.], n_init=0)
    model = linearize(orbit, {"g": Source("V")}, {"v": "A.v"})
    h = model.sampled()
    projection = np.array([[c1, c2], [c1, c2]])/(c1+c2)
    a = np.exp(-period/(r*(c1+c2)))*projection
    f = np.array([0., 1200., 5000.])
    return finite_max(relative(h.A, a), relative(h.C, projection[:1]), relative(floquet(orbit).matrix, a),
               finite_max(abs(model.transfer("g", "v", f)*(1+2j*np.pi*f*r*(c1+c2))-1))), 1e-11


def test_source_rate_and_step_impulse():
    """A voltage source across C gives i=C*s*u. A current source feeding series L,R
    gives v=(R+sL)*i. A held source's derivative spectrum is (1-z^-1)/T at every
    image, carrying C*deltaV of charge or L*deltaI of volt-seconds at each clock."""
    period, cap, ind, res = 100e-6, 2e-6, 3e-3, 2.
    c = P.Circuit()
    c.V("Vs", "p", "0", 1.)
    c.C("C", "p", "0", cap, v0=1.)
    c.I("Is", "0", "a", .5)
    c.L("L", "a", "b", ind, i0=.5)
    c.R("R", "b", "0", res)
    orbit = P.Simulator(c, period).steady_state(x0=[1., .5], n_init=0)
    model = linearize(orbit, {"v": Source("Vs"), "i": Source("Is")},
                      {"i": "C.i", "v": "v(a)", "source": "Vs.i"})
    h = model.sampled()
    worst = finite_max(relative(h.state_feedthrough, np.eye(2)), relative(h.clock_impulse, [[cap, 0], [0, ind], [-cap, 0]]))
    f = np.array([14., 500., .5/period, 1.21/period])
    s = 2j*np.pi*f
    for k in (-1, 0, 2):
        ohms = res+s*ind
        sinus = model.response(f, sideband=k)
        if k == 0:
            worst = finite_max(worst, finite_max(abs(sinus[:, 0, 0]/(s*cap)-1)), finite_max(abs(sinus[:, 1, 1]/ohms-1)))
        else:
            worst = finite_max(worst, finite_max(abs(sinus[:, 0, 0]/(s*cap))),
                        finite_max(abs(sinus[:, 1, 1]/ohms)))
        sk = s+2j*np.pi*k/period
        rate = -np.expm1(-s*period)/period
        held = model.response(f, sideband=k, hold=True)
        worst = finite_max(worst, finite_max(abs(held[:, 0, 0]/(cap*rate)-1)),
                    finite_max(abs(held[:, 1, 1]/((ind+res/sk)*rate)-1)), finite_max(abs(held[:, 2, 0]/(-cap*rate)-1)))
    return worst, 1e-10


def test_divider_storage_constraint():
    """Two series (R||C) stages across a source constrain v1+v2=u yet retain a
    differential relaxation mode. Terminal voltage divides by the two complex
    impedances and source current is -u/(Z1+Z2). The instantaneous division conserves charge."""
    r1, r2, c1, c2, period = 170., 510., 3e-6, 11e-6, 2e-4
    c = P.Circuit()
    c.V("Vs", "g", "0", 4.)
    for name, a, b, r, cap in (("1", "g", "o", r1, c1), ("2", "o", "0", r2, c2)):
        c.R("R"+name, a, b, r)
        c.C("C"+name, a, b, cap, v0=4*r/(r1+r2))
    orbit = P.Simulator(c, period).steady_state(n_init=0)
    model = linearize(orbit, {"line": Source("Vs")}, {"out": "v(o)", "source": "Vs.i"})
    f = np.array([0., 8., 90., 1000., 5000., 21000.])
    s = 2j*np.pi*f
    z1, z2 = r1/(1+s*r1*c1), r2/(1+s*r2*c2)
    actual = model.response(f)[:, :, 0]
    held = model.sampled()
    return finite_max(finite_max(abs(actual[:, 0]/(z2/(z1+z2))-1)), finite_max(abs(actual[:, 1]*(-(z1+z2))-1)),
               relative(held.state_feedthrough[:, 0], np.array([c2, c1])/(c1+c2))), 1e-10


def test_derivative_sensed_by_comparator():
    """An isolated clamped capacitor senses source rate. Its current raises a peak
    threshold by C*s*u. The entire threshold-to-current and switch-node responses
    must acquire exactly that factor at the input frequency, for every sideband."""
    duty, cap = .42, 2e-6
    base, guess = current_mode(duty, 0.)
    c = base.ckt
    c.V("Sense", "v", "0", 1.)
    c.C("Csense", "v", "0", cap, v0=1.)
    s = P.Simulator(c, base.T, base.gates, steps=48, tol_event=1e-18)
    s.add_trigger("peak", {"L.i": 1., "Csense.i": -1.}, "g", 0, const=-7.)
    orbit = s.steady_state(x0=guess, n_init=0)
    model = linearize(orbit, {"v": Source("Sense"), "peak": Threshold("peak")}, {"i": "L.i", "sw": "v(sw)"})
    ft = np.array([.045, .4, .5, 1.17])
    z = np.exp(2j*np.pi*ft)
    lam = -duty/(1-duty)
    worst = 0.
    for k, h in model.sidebands(ft/s.T, [-1, 0, 2]).items():
        sk = 2j*np.pi*(ft+k)/s.T
        hi = (1-lam)*(z-1)*np.exp(-2j*np.pi*k*duty)/((z-lam)*sk*s.T)
        y = np.column_stack([hi, 18e-6*sk*hi])
        worst = finite_max(worst, np.max(abs(h[:, :, 1]/y-1)),
                    np.max(abs(h[:, :, 0]/(y*(2j*np.pi*ft/s.T*cap)[:, None])-1)))
    try:
        model.response(.1/s.T, hold=True)
    except ValueError as err:
        assert "impulse in a switching guard" in str(err)
    else:
        raise AssertionError("a Dirac impulse in a comparator has no classical held derivative")
    return worst, 1e-9


def test_reconnecting_voltage_clamp():
    """A floating capacitor that is reconnected to an ideal AC source generally
    needs an impulsive reset at that switch. Its source-rate lift changes between modes."""
    c = P.Circuit()
    c.V("V", "v", "0", 1.)
    c.C("C", "o", "0", 1e-6, v0=1.)
    c.R("R", "v", "o", 10.)
    c.SW("Clamp", "v", "o", 0., np.inf, "clk")
    orbit = P.Simulator(c, 1e-5, {"clk": [(0., 4e-6)]}).steady_state(n_init=0)
    try:
        linearize(orbit, {"v": Source("V")}, {"current": "Clamp.i"})
    except ValueError as err:
        assert "impulsive reset map" in str(err)
        return 0., 0., "source lift changes from one to zero"
    raise AssertionError("the free capacitor voltage cannot follow an arbitrary source step without a reset")


if __name__ == "__main__":
    raise SystemExit(bool(run(globals())))
