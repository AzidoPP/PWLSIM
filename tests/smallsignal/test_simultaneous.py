"""Independent guards firing at a common nominal instant, and order-dependent observations."""

from tests.support.numeric import finite_max
from ._support import np, run
from pwlx.smallsignal import Threshold, floquet, linearize
import pwlsim as P


def leg_simulator(delay=0., mixed=None, peak_a=5., remote=0., mutual=0.):
    duty, period, peak = .375, 8e-6, 5.
    c = P.Circuit()
    c.V("Vin", "in", "0", 12.)
    c.V("Vo", "o", "0", 12*duty)
    gates, guess = {}, {}
    for name, ind in (("a", 16e-6), ("b", 24e-6)):
        c.L("L"+name, name, "o", ind)
        c.SW("H"+name, "in", name, 0., np.inf, "h"+name)
        c.SW("F"+name, name, "0", 0., np.inf, "f"+name)
        gates.update(P.pwm(period, .94, hi="h"+name, lo="f"+name))
        guess["L"+name+".i"] = peak-12*(1-duty)/ind*(duty*period-delay)
    if mutual:
        inductance = [[16e-6, mutual], [mutual, 24e-6]]
        c.K("Coupling", ["La", "Lb"], inductance)
        slopes = np.linalg.solve(inductance, np.full(2, 12*(1-duty)))
        guess = {name: peak-m*(duty*period-delay) for name, m in zip(("La.i", "Lb.i"), slopes)}
    if mixed:
        c.SW("SenseA", "in", "series", 1., 80., "ha")
        c.SW("SenseB", "series", "tap", 1., 80., "hb")
        c.R("Load", "tap", "0", 4.)
        if mixed == "state":
            c.C("Tap", "tap", "0", 1e-6)
            ratios = np.array([4/(2+4), 4/(160+4)])
            rates = np.array([.5+.25, 1/160+.25])/1e-6
            ea, eb = np.exp(-rates*period*np.array([duty, 1-duty]))
            guess["Tap.v"] = 12*(eb*ratios[0]*(1-ea)+ratios[1]*(1-eb))/(1-ea*eb)
    sim = P.Simulator(c, period, gates, steps=32, tol_event=period*1e-14)
    for name in ("a", "b"):
        expr = {"L"+name+".i": 1.}
        if name == "b" and remote:
            expr["La.i"] = remote
        threshold = peak_a if name == "a" else peak+remote*peak_a
        for gate, val in (("h", 0), ("f", 1)):
            sim.add_trigger(gate+name, expr, gate+name, val, const=-threshold, delay=delay)
    return sim, guess


def independent_legs(delay=0., mixed=None):
    sim, guess = leg_simulator(delay, mixed)
    return sim.steady_state(x0=guess, n_init=0, tol=1e-10)


def ports():
    return {name: (Threshold("h"+name), Threshold("f"+name)) for name in ("a", "b")}


def test_simultaneous_independent_legs():
    """Each leg has its own peak surface and lambda=-D/(1-D). Switch-node voltage
    equals L*d(i)/dt in the perturbation including the moving jump. Cross-channel
    responses vanish, even when every nominal crossing and delayed action coincides."""
    worst = 0.
    for delay in (0., .24e-6):
        orbit = independent_legs(delay)
        period, d = orbit.span, .375
        assert any(len(e["triggered"]) == 4 for e in orbit.events)
        lam = -d/(1-d)
        exact = np.eye(2)*lam
        fl = floquet(orbit)
        worst = finite_max(worst, np.max(abs(fl.matrix-exact)))
        model = linearize(orbit, ports(), {"ia": "La.i", "ib": "Lb.i", "va": "v(a)", "vb": "v(b)"})
        f = np.array([.045, .5, .81])/period
        s = 2j*np.pi*f
        for k, gain in model.sidebands(f, [-1, 0, 2]).items():
            z = np.exp(s*period)
            sk = s+2j*np.pi*k/period
            h = (1-lam)*(z-1)*np.exp(-s*delay-2j*np.pi*k*d)/((z-lam)*sk*period)
            for j, ind in enumerate((16e-6, 24e-6)):
                worst = finite_max(worst, finite_max(abs(gain[:, j, j]/h-1)), finite_max(abs(gain[:, j+2, j]/(ind*sk*h)-1)),
                            finite_max(abs(gain[:, j, 1-j])), finite_max(abs(gain[:, j+2, 1-j])))
    return worst, 1e-9


def test_order_dependent_readout():
    """Two commanded switches in series have different first and second voltage
    steps. Moving either guard alone changes the pulse area by a different slope
    on each side. KCL predicts a valid two-state map and a nonsmooth load readout."""
    orbit = independent_legs(mixed="algebraic")
    got = floquet(orbit)
    try:
        linearize(orbit, ports(), {"series": "Load.v"})
    except ValueError as err:
        assert "order-dependent" in str(err), str(err)
    else:
        raise AssertionError("reported a single transfer for an order-dependent output")
    return np.max(abs(got.matrix+np.eye(2)*.6)), 1e-10


def test_order_dependent_state():
    """The same series switches feed a capacitor. The two intermediate Thevenin
    fields differ from the end fields, so the endpoint derivative itself depends
    on which independent guard is displaced first."""
    orbit = independent_legs(mixed="state")
    sim = orbit.sim
    h = 1e-4
    a = orbit.x0.copy()
    a[0] += h
    b = orbit.x0.copy()
    b[0] -= h
    right = (sim.period_map(a, orbit.key_start, jac=False)[0][-1]-orbit.x1[-1])/h
    left = (orbit.x1[-1]-sim.period_map(b, orbit.key_start, jac=False)[0][-1])/h
    assert abs(right-left) > .1, (right, left)
    try:
        floquet(orbit)
    except ValueError as err:
        assert "order-dependent" in str(err), str(err)
    else:
        raise AssertionError("reported a single monodromy for unequal one-sided slopes")
    return 0., 0., f"measured one-sided dV/dI={left:.5g}/{right:.5g}"


def test_remote_and_magnetic_dependence():
    """A remote comparator reads the first winding's current. Mutual inductance
    couples its changed voltage into the other current slope. Both break
    independence despite separate switching nodes. Confirm unequal slopes of
    the nonlinear map before requiring the order diagnosis."""
    smallest = np.inf
    for options in ({"remote": .2}, {"mutual": 3e-6}):
        sim, x = leg_simulator(**options)
        orbit = sim.steady_state(x0=x, n_init=0, tol=1e-10)
        h = .0001
        direction = np.array([h, 0.])
        plus = sim.period_map(orbit.x0+direction, orbit.key_start, jac=False)[0]
        minus = sim.period_map(orbit.x0-direction, orbit.key_start, jac=False)[0]
        mismatch = finite_max(abs((plus-orbit.x1)/h-(orbit.x1-minus)/h))
        smallest = min(smallest, mismatch)
        try:
            floquet(orbit)
        except ValueError as error:
            assert "order-dependent" in str(error), error
        else:
            raise AssertionError("a remote electrical dependence was treated as independent")
    assert smallest > .01
    return 0., 0., f"minimum one-sided slope difference={smallest:.4g}"


if __name__ == "__main__":
    raise SystemExit(bool(run(globals())))
