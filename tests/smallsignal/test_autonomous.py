"""Analytic free-running frequency pulling, baseband and autonomous carrier sidebands."""

from tests.support.numeric import finite_max
from ._support import np, relative, run
from pwlx.smallsignal import Source, Threshold, floquet, linearize
import pwlsim as P


def oscillator(delay, *, transverse_input=False):
    c = P.Circuit()
    c.V("Vs", "in", "0", 1.)
    c.R("Rs", "in", "b", 1000.)
    c.SW("Charge", "b", "a", 0., np.inf, "g")
    c.R("Rsink", "a", "0", 2000.)
    c.C("C", "a", "0", 1e-6)
    c.C("Cy", "y", "0", 1e-6)
    c.R("Ry", "y", "0", 5100.)
    if transverse_input:
        c.I("Iy", "0", "y", 0.)
    c.V("One", "one", "0", 1.)
    c.SW("Flag", "one", "flag", 0., np.inf, "g")
    c.R("Rf", "flag", "0", 1e3)
    sim = P.Simulator(c, .004, {"g": 0}, steps=60, tol_event=1e-16)
    low, high = .2, .5
    sim.add_trigger("low", "C.v", "g", 1, direction=-1, const=-low, delay=delay)
    sim.add_trigger("high", "C.v", "g", 0, direction=1, const=-high)
    pending = [(delay, "g", 1)] if delay else []
    return sim.steady_state_autonomous("low", x0={"C.v": low}, gv0={"g": int(delay == 0)},
                                       pending0=pending, tol=1e-11)


def analytic(delay):
    off, on, level, low, high = 2e-3, 2e-3/3, 2/3, .2, .5
    valley = low*np.exp(-delay/off)
    charge = on*np.log((level-valley)/(level-high))
    discharge = off*np.log(high/low)
    period = delay + charge + discharge
    da = np.array([on/(level-high), on*level*(1/(level-valley)-1/(level-high))])
    dt = da + np.array([off/high, 0.])
    mean = (level*charge+(off-on)*(high-valley))/period
    dmean = (level*da + [off-on, level*charge] - mean*dt)/period
    dflag = (da - charge/period*dt)/period
    return period, charge, da, dt, dmean, dflag


def test_autonomous_frequency_pull():
    """Integrate the two RC exponentials and (optionally) one extra interval of
    continued discharge after the lower threshold. Use f'= -T'/T^2 and differentiate
    both cycle averages, including the derivative of their integration period."""
    worst = 0.
    for delay in (0., 64e-6):
        orbit = oscillator(delay)
        model = linearize(orbit, {"high": Threshold("high"), "supply": Source("Vs")},
                          {"cap": "C.v", "flag": "v(flag)"}, section="low")
        period, _, _, dt, cap, flag = analytic(delay)
        expected = np.array([cap, flag])
        dc = model.response(0.)
        worst = finite_max(worst, finite_max(abs(model.frequency_sensitivity()/(-dt/period**2)-1)),
                    np.max(abs(dc/expected-1)), relative(model.sampled().A, floquet(orbit, section="low").matrix))
        # At very low frequency the neutral phase motion has no baseband contribution.
        worst = finite_max(worst, np.max(abs(model.response(1e-12/period)/expected-1)))
    return worst, 1e-9


def test_autonomous_event_sidebands():
    """For threshold modulation the high-edge shift is l[k]+da/dh*u_high[k],
    and l[k+1]-l[k]=(dT/dh)*u_high[k] for consecutive low-edge displacements.
    Directly Fourier transform the two moving edges of the binary charge flag."""
    worst = 0.
    for delay in (0., 64e-6):
        orbit = oscillator(delay)
        period, charge, da, dt, _, _ = analytic(delay)
        model = linearize(orbit, {"high": Threshold("high")}, {"flag": "v(flag)"}, section="low")
        f = np.array([.045, .39, .9, 1.01, 1.26])/period
        s = 2j*np.pi*f
        high = delay+charge
        left = dt[0]*np.exp(s*high)/np.expm1(s*period)
        right = left + da[0]*np.exp(s*high)
        for k, response in model.sidebands(f, [-2, -1, 0, 1, 3]).items():
            sk = s+2j*np.pi*k/period
            expected = (-left*np.exp(-sk*delay)+right*np.exp(-sk*high))/period
            worst = finite_max(worst, finite_max(abs(response[:, 0, 0]/expected-1)))
    return worst, 1e-9


def test_autonomous_carrier_compatibility():
    """An independent RC port cannot pull the oscillator phase and has its ordinary
    impedance even when forced at the oscillator frequency. A high-threshold tone at
    that same frequency accumulates one coherent shift on every return."""
    orbit = oscillator(64e-6, transverse_input=True)
    m = linearize(orbit, {"i": Source("Iy"), "high": Threshold("high")},
                  {"rc": "Cy.v", "gate": "v(flag)"}, section="low")
    f = (1+np.array([0., -1e-8, 1e-12]))/orbit.span
    z = 5100/(1+2j*np.pi*f*5100e-6)
    worst = finite_max(abs(m.transfer("i", "rc", f)/z-1))
    for k in (-1, 0, 1):
        worst = finite_max(worst, finite_max(abs(m.transfer("i", "gate", f, sideband=k))))
    try:
        m.transfer("high", "gate", f[0])
    except ValueError as err:
        assert "secular phase" in str(err)
    else:
        raise AssertionError("the high-threshold drive is phase-resonant")
    return worst, 1e-9


if __name__ == "__main__":
    raise SystemExit(bool(run(globals())))
