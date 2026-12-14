"""Frequency control with a conventional capacitor-filtered full-wave LLC output."""

from tests.support.numeric import finite_max
from ._support import np, relative, run
from ._llc_reference import CR, LR, envelope, ode_cycle, ode_orbit
from pwlx.smallsignal.examples.llc import example, llc


def test_filtered_llc_ode():
    """Direct 4-state Radau solution. With q=ir-im the rectifier voltage is
    clip(Roff*q/2,-Vo,+Vo), and its net output current is
    max(|q|-2Vo/Roff,0)-2Vo/Roff. Shoot against exact half-wave symmetry.
    The held frequency derivative uses four independent perturbed-duration integrations."""
    fs, load, co, reverse = 115e3, 9., 25e-6, 1700.
    orbit, model = example(fs, load=load, output_cap=co, reverse=reverse)
    x = ode_orbit(fs, load, co, reverse, 2e-11)
    def observed(f):
        return ode_cycle(x, f, load, co, reverse, 2e-11)
    mean = observed(fs)[4]
    h = 40.
    wide = (observed(fs+h) - observed(fs-h))/(2*h)
    fine = (observed(fs+h/2) - observed(fs-h/2))/h
    expected = (4*fine-wide)/3
    err = finite_max(relative(orbit.x0, x), abs(orbit.avg("Load.v")/mean-1),
              relative(model.sampled().B[:, 0], expected[:4]))
    return err, 2e-8


def test_filtered_llc_envelope():
    """Retain two quadratures for each resonant store and the real output voltage.
    The frozen carrier gives Rac=8R/pi^2. With Q*(fs/fr-1), Q*fmod/fr and
    R*Cout*fr/Q fixed, the neglected waveform distortion falls as 1/Q."""
    fr, zr = 1/(2*np.pi*np.sqrt(LR*CR)), np.sqrt(LR/CR)
    errors = []
    for q in (4., 8., 16., 32.):
        fs = fr*(1+.3/q)
        load = zr*np.pi**2/(8*q)
        co = 1.5*q/(load*fr)
        freq = np.array([0., .1*fr/q, .3*fr/q])
        guess, approx = envelope(fs, load, co, freq)
        orbit, model = example(fs, load=load, output_cap=co)
        errors.append(np.r_[abs(orbit.avg("Load.v")/guess[-1]-1),
                            abs(model.transfer("frequency", "dc", freq)/approx-1)])
    orders = np.log2(np.asarray(errors[:-1])/errors[1:])
    return np.max(abs(orders-1)), .25, f"Q=4/32 maximum errors={finite_max(errors[0]):.3g}/{finite_max(errors[-1]):.3g}"


def test_filtered_llc_digital_transient():
    """Independently set the kth physical period to 1/(fs+a*cos(2pi*k/N)).
    The superperiod is the sum of these actual durations. Correlate after settling,
    subtract opposite injections to remove the even phase-origin term, and halve
    amplitude to measure the cubic remainder."""
    fs, nclock, co, reverse = 115e3, 24, 12e-6, 8000.
    orbit, model = example(fs, output_cap=co, reverse=reverse)
    orders = (-2, 0, 2)
    expected = np.array([model.transfer("frequency", "dc", fs/nclock, sideband=k, hold=True)
                         for k in orders])

    def measure(amp):
        periods = 1/(fs + amp*np.cos(2*np.pi*np.arange(nclock)/nclock))
        edges = np.r_[0., np.cumsum(periods)]
        middle = edges[:-1]+periods/2
        span = edges[-1]
        sim = llc(fs, output_cap=co, reverse=reverse)
        sim.set_timing(span, {"hi": list(zip(edges[:-1], middle)), "lo": list(zip(middle, edges[1:]))})
        x, key = orbit.x0, orbit.key_start
        for _ in range(16):
            end = sim.transient(span, x0=x, key0=key, record=False)
            if finite_max(abs(end["x"]-x)) < 2e-12:
                break
            x, key = end["x"], end["key"]
        else:
            raise AssertionError("FM transient did not settle")
        res = sim.transient(span, x0=end["x"], key0=end["key"], nsamp=2)
        coeff = res.fourier("Load.v", 2*nclock+1)
        return 2*np.array([coeff[1+k*nclock] if k >= 0 else coeff[-1-k*nclock].conj() for k in orders])

    gains = []
    for amp in (100., 50.):
        gains.append((measure(amp)-measure(-amp))/(2*amp))
    raw = finite_max(abs(gains[-1]/expected-1))
    extrapolated = (4*gains[1]-gains[0])/3
    return finite_max(abs(extrapolated/expected-1)), 4e-8, f"50 Hz peak raw={raw:.3g}"


if __name__ == "__main__":
    raise SystemExit(bool(run(globals())))
