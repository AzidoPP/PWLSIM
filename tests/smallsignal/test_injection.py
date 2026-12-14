"""Nonlinear transient sinusoidal injection, using independent time-domain correlation."""

from tests.support.numeric import finite_max
from ._support import np, run
from pwlx.smallsignal.examples.peak_current import current_mode
from pwlx.smallsignal import Threshold, linearize


def pwl_phasor(t, y, f):
    """Two-sided exponential integral of a linear interpolant, reported as a peak phasor.

    With midpoint y_m and slope dy/dt, integrate the even cosine term and the odd
    sine term over each subinterval. The latter uses the derivative of sinc.
    """
    dt = np.diff(t)
    u = np.pi * f * dt
    small = abs(u) <= .02
    dsinc = np.empty_like(u)
    dsinc[small] = -u[small]/3 + u[small]**3/30 - u[small]**5/840
    w = u[~small]
    dsinc[~small] = (w*np.cos(w)-np.sin(w))/w**2
    midtime = t[:-1] + dt/2
    midval = (y[:-1]+y[1:])/2
    terms = midval*np.sinc(u/np.pi) + .5j*np.diff(y)*dsinc
    return 2*np.sum(dt * terms * np.exp(-2j*np.pi*f*midtime))/(t[-1]-t[0])


def test_sinusoidal_current_injection():
    """An isolated lossless LC supplies an exact sinusoidal comparator reference.
    Current is piecewise linear, so its time-domain correlation with each complex
    tone uses only the measured waveform and physical switching times. A coherent
    record separates positive and negative-frequency images. The fundamental and
    mixed first-order lines have relative cubic-response error proportional to amplitude^2."""
    duty, slope, period = .44, 2.2e4, 10e-6
    frequency = 7/(48*period)
    carrier = 1 / period
    sim, guess = current_mode(duty, slope)
    orbit = sim.steady_state(x0=guess, n_init=0, tol=1e-11)
    model = linearize(orbit, {"peak": Threshold("peak")}, {"current": "L.i"})
    orders = (-1, 0, 1)
    expected = np.array([model.response(frequency, sideband=k)[0, 0] for k in orders])
    gains, errors = [], []
    for amplitude in (.04, .02, .01):
        tone, init = current_mode(duty, slope, sine=(frequency, amplitude))
        start = 48 * period
        warm = tone.transient(start, x0=init, record=False)
        res = tone.transient(start+48*period, t0=start, x0=warm["x"], key0=warm["key"], nsamp=4)
        t, y = res.wave("L.i")
        measured = np.array([pwl_phasor(t, y, frequency+k*carrier) for k in orders])/amplitude
        gains.append(measured)
        errors.append(abs(measured/expected-1))
    order = np.log2(np.asarray(errors[:-1])/errors[1:])
    assert np.max(abs(order-2)) < .01, order
    extrapolated = (4*gains[-1] - gains[-2])/3
    return np.max(abs(extrapolated/expected-1)), 1e-8, (
        f"0.01 A raw={finite_max(errors[-1]):.4g}, amplitude order={order.min():.4f}..{order.max():.4f}")


if __name__ == "__main__":
    raise SystemExit(bool(run(globals())))
