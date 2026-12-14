"""Harmonic response and subharmonic sidebands on the actual post-flip period-two orbit."""

from tests.support.numeric import finite_max
from ._support import np, run
from pwlx.smallsignal import Parameter, Threshold, linearize, sampled_parameters
from pwlx.smallsignal.examples.peak_current import current_mode


def test_period_two_sidebands():
    """The two trips leave perturbation plateaus A=beta*u(ta) and B=lambda*A+beta*u(tb).
    After the second freewheel current reaches zero, B decays at Roff/L. Its remainder
    at the strobe is below exp(-1e6). Integrate these plateaus at f+k/(2T).
    KVL gives the switch voltage as s_k*L times current, including moving-edge impulses."""
    duty, peak, vg, ind, reverse = .54, 2., 12., 18e-6, 1e9
    sim, _ = current_mode(duty, 0., peak=peak)
    period = sim.T
    low = -vg*duty/reverse
    orbit = sim.steady_state(x0=[low], nper=2, n_init=0, tol=1e-10)
    mod = linearize(orbit, {"peak": Threshold("peak")}, {"i": "L.i", "v": "v(sw)"})
    m1, m2 = vg*(1-duty)/ind, vg*duty/ind
    lam, beta = -m2/m1, 1+m2/m1
    ta = (peak-low)/m1
    high = peak-m2*(period-ta)
    tb = period+(peak-high)/m1
    tq = tb+peak/m2
    assert (2*period-tq)*reverse/ind > 1e6
    f = np.array([0., .03, .24, .5, 1.17])/period
    s = 2j*np.pi*f
    first = beta*np.exp(s*ta)
    second = lam*first + beta*np.exp(s*tb)
    worst = 0.
    def integral(w, duration):
        return -np.expm1(-w*duration)/w if w else duration
    for k, h in mod.sidebands(f, [-2, -1, 0, 1, 3]).items():
        shift = s+2j*np.pi*k/(2*period)
        for j, w in enumerate(shift):
            current = (first[j]*np.exp(-w*ta)*integral(w, tb-ta)
                       + second[j]*np.exp(-w*tb)*integral(w, tq-tb)
                       + second[j]*np.exp(-w*tq)*integral(w+reverse/ind, 2*period-tq))/(2*period)
            voltage = w*ind*current
            worst = finite_max(worst, abs(h[j, 0, 0]-current)/finite_max(1., abs(current)),
                        abs(h[j, 1, 0]-voltage)/finite_max(1., abs(voltage)))
    return worst, 1e-9


def test_period_two_held_parameter():
    """Sample the high valley. The next DCM interval erases the state, then the
    CCM clock maps the leakage floor to beta*Ipeak+lambda*Ifloor-m2*T.
    The two-clock endpoint has zero state derivative and reference gain beta."""
    duty, peak = .54, 2.
    sim, _ = current_mode(duty, 0., peak=peak)
    beta = 1/(1-duty)
    high = beta*peak + (1-beta)*(-12*duty/1e9) - 12*duty/18e-6*sim.T
    orbit = sim.steady_state(x0=[high], nper=2, n_init=0, tol=1e-10)
    p = Parameter(peak, lambda value: current_mode(duty, 0., peak=value)[0])
    held = sampled_parameters(orbit, {"peak": p}, {"i": "L.i"})
    return finite_max(abs(held.B[0, 0]/beta-1), abs(held.A[0, 0]), abs(held.period/(2*sim.T)-1)), 1e-9


if __name__ == "__main__":
    raise SystemExit(bool(run(globals())))
