"""Margin derivatives and a physical transition from a period-one to a period-two attractor."""

from tests.support.numeric import finite_max
from ._support import np, run
from pwlx.smallsignal import floquet, margin_sensitivity, stability, stability_sensitivity
from pwlx.smallsignal.examples.peak_current import current_mode


def test_boundary_sensitivity():
    """At the flip, lambda=(r-D)/(1-D+r), r=ma L/Vg. The radial margin equals
    1+lambda and its derivatives are -4 in duty and +4L/Vg in ramp slope.
    Implicit differentiation gives dDcrit/dma=L/Vg."""
    scale = 18e-6/12.
    slope = 4e4
    duty = .5 + slope*scale

    def evaluate(d, m):
        sim, guess = current_mode(d, m)
        return floquet(sim.steady_state(orbit="any", x0=guess, n_init=0, tol=1e-11, nsamp=2))

    dd = stability_sensitivity(lambda d: evaluate(d, slope), duty)
    dm = stability_sensitivity(lambda m: evaluate(duty, m), slope)
    predicted = -dm.margin_right/dd.margin_right
    return finite_max(abs(dd.margin_right/(-4)-1), abs(dm.margin_right/(4*scale)-1),
               abs(predicted/scale-1)), 1e-9


def test_tied_radial_margins():
    """The envelope of |-0.8-p| and |0.8-2p| has left/right derivatives -2 and 1."""
    def evaluate(p):
        return stability(np.diag([-.8-p, .8-2*p]), 1.)
    s = stability_sensitivity(evaluate, 0., step=.002)
    return finite_max(abs(s.margin_left-2), abs(s.margin_right+1)), 1e-10


def test_crossover_sensitivity():
    """Differentiate the explicit p/(1+s/wp)^3 crossovers at p=4: the gain
    crossover is fp sqrt(p^(2/3)-1) and phase crosses -180 at sqrt(3) fp."""
    fp, p = 1700., 4.
    response = lambda f, k: k/(1+1j*f/fp)**3
    slopes = margin_sensitivity(np.geomspace(100., 15000., 18), response, p)
    a, = slopes.unity_gain
    b, = slopes.negative_real
    u = np.sqrt(p**(2/3)-1)
    df = fp/(3*p**(1/3)*u)
    dpm = -np.degrees(3*df/fp/(1+u*u))
    dgm = -20/np.log(10)/p
    return finite_max(abs(a.frequency_derivative/df-1), abs(a.margin_derivative/dpm-1),
               abs(b.frequency_derivative)/fp, abs(b.margin_derivative/dgm-1)), 1e-9


def test_nonlinear_period_doubling():
    """Start 1 mA above the period-one valley. Both sides of D=1/2 initially follow
    lambda^k. Above it the freewheel current reaches the blocking branch on alternate
    periods. Its short L/Roff decay leaves Imin=-Vo/Roff, Imax=F_CCM(Imin). The
    derivative of the two-period map vanishes to floating-point precision."""
    worst = 0.
    for duty in (.46, .54):
        sim, guess = current_mode(duty, 0., peak=2.)
        orbit = sim.steady_state(orbit="any", x0=guess, n_init=0, tol=1e-11)
        x = orbit.x0[0]
        lam = -duty/(1-duty)
        predicted = floquet(orbit).multipliers[0]
        res = sim.transient(120*sim.T, x0=[x+.001], key0=orbit.key_start, nsamp=1)
        _, vals = res.samples("L.i")
        exact = x + .001*lam**np.arange(12)
        worst = finite_max(worst, finite_max(abs(vals[:12]-exact)), abs(predicted-lam))
        if duty < .5:
            worst = finite_max(worst, abs(vals[-1]-x))
        else:
            low = -12*duty/1e9
            high = (1-lam)*2 - 12*duty/18e-6*sim.T + lam*low
            worst = finite_max(worst, finite_max(abs(np.sort(vals[-2:])-[low, high])),
                        finite_max(abs(vals[-8:-2]-vals[-6:])))
            two = sim.steady_state(orbit="any", x0=[low], nper=2, n_init=0, tol=1e-10)
            worst = finite_max(worst, floquet(two).spectral_radius)
    return worst, 1e-9


if __name__ == "__main__":
    raise SystemExit(bool(run(globals())))
