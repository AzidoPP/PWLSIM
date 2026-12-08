"""Sample designs, finite-sample statistics and circuit estimates against independent laws."""
import math
import sys
from ._check import check, run
import numpy as np
from scipy.stats import qmc
from .circuits import buck_model
from pwlx.stats import (bootstrap_quantile, centered_discrepancy, evaluate_samples, halton,
                        importance_normal, latin_hypercube, monitor_iid, replicate_interval,
                        sample_design, sobol, wilson)


def test_digital_sequences():
    """Joe–Kuo D(6) and radical inverse agree with an independent implementation.
    A length-N power-of-two 1D prefix is {k/N}. Integrating squared CDF error
    over every gap gives 1/(3N²) for its centred discrepancy.
    """
    ms = qmc.Sobol(32, scramble=False, bits=52).random_base2(8)
    mh = qmc.Halton(11, scramble=False).random(256)
    errors = [check(sobol(256, 32), ms, 0, 1.), check(halton(256, 11), mh, 5e-16, 1.)]
    for generator in (sobol, halton):
        p = generator(64, 1)
        errors.append(check(centered_discrepancy(p), 1/(3*64**2), 1e-11))
        errors.append(check(generator(17, 5, seed=19, start=12), generator(29, 5, seed=19)[12:],
                            0, 1.))
    return max(errors)


def test_published_discrepancy():
    """Fang, Li & Sudjianto, Design and Modeling for Computer Experiments (2006):
    published two-dimensional six-run centred discrepancies .0081 and .0105
    (four decimals). The exact canonical Sobol/Halton designs are also checked
    against SciPy's independently implemented centred discrepancy at three dimensions.
    """
    p = np.arange(1., 7.)
    errors = []
    for order, reported in (([3, 6, 2, 5, 1, 4], .0081), ([5, 4, 3, 2, 1, 6], .0105)):
        x = (np.column_stack((p, order)) - .5)/6
        errors.append(check(centered_discrepancy(x), reported, .00005, 1.))
    for fn in (sobol, halton):
        x = fn(128, 3)
        errors.append(check(centered_discrepancy(x), qmc.discrepancy(x), 5e-14, 1.))
    return max(errors)


def test_latin_strata():
    """Any marginal stratified step function has exact integral under a Latin hypercube."""
    n, dim = 61, 7
    p = latin_hypercube(n, dim, seed=12)
    strata = np.floor(n*p).astype(int)
    return max(check(np.sort(strata, axis=0), np.tile(np.arange(n)[:, None], (1, dim)), 0, 1.),
               check((strata**2).mean(axis=0), np.full(dim, (n-1)*(2*n-1)/6), 1e-15))


def divider_cdf(g, a=.8, b=1.2, c=.8, d=1.2):
    """P(R2/(R1+R2)<=g) from the area R2 <= k*R1, k=g/(1-g).
    Integrate the clipped height in R2 over uniform R1, giving four positive squares.
    """
    if g <= 0 or g >= 1:
        return float(g >= 1)
    k = g/(1-g)
    def area(t):
        return max(k*b-t, 0.)**2 - max(k*a-t, 0.)**2
    return (area(c)-area(d))/(2*k*(b-a)*(d-c))


def test_divider_yield():
    """A fixed-size IID run checks yield vs the exact uniform-divider CDF using four
    binomial standard errors. Exchange symmetry gives median 0.5 and mean 0.5.
    Randomized Sobol is checked separately against the same two-dimensional integral.
    """
    spec = (.46, .535)
    exact = divider_cdf(spec[1]) - divider_cdf(spec[0])
    n = 8192
    u = sample_design("mc", n, 2, seed=4207)
    a, b = (.8+.4*u).T
    y = b/(a+b)
    c = monitor_iid(y, spec, [1024, n], seed=17, confidence=.999, resamples=255)
    if not (c.yield_interval[-1, 0] < exact < c.yield_interval[-1, 1] and
            c.quantile_interval[-1, 0] < .5 < c.quantile_interval[-1, 1]):
        raise AssertionError("analytic yield or median outside fixed-prefix interval")
    score = check(c.yield_fraction[-1], exact, 4., np.sqrt(exact*(1-exact)/n))
    a, b = (.8+.4*sobol(n, 2, seed=4207)).T
    q = b/(a+b)
    check(np.mean((q >= spec[0]) & (q <= spec[1])), exact, .002, 1.)
    return score


def test_intervals():
    """The Wilson endpoints solve the binomial score equation. With two independent
    estimates t_1 is Cauchy. The bootstrap median of {0,1,4} has masses 7,13,7 / 27.
    The middle 80 percent therefore spans [0,4].
    """
    z, n, k = 1.959963984540054, 50, 7
    ends = np.asarray(wilson(k, n))
    e = check(n*(k/n-ends)**2/(ends*(1-ends)), np.full(2, z*z), 1e-13)
    e = max(e, check(wilson(0, 10)[1], z*z/(10+z*z), 1e-14))
    lohi = replicate_interval([1., 3.], .8)
    e = max(e, check(lohi, 2 + np.array([-1, 1])*math.tan(.4*math.pi), 1e-10))
    return max(e, check(bootstrap_quantile([0, 1, 4], .5, seed=5, confidence=.8, resamples=1024),
                        [0., 4.], 0, 1.))


def rates():
    counts = 2**np.arange(5, 12)
    curves = {}
    for design in ("mc", "sobol", "halton"):
        errors = []
        for seed in range(192):
            # A linear divider with uniform supply has normalized output distributed as U(0,1).
            stream = sample_design(design, int(counts[-1]), 1, seed=seed)[:, 0]
            errors.append(np.cumsum(stream)[counts-1]/counts - .5)
        rmse = np.sqrt(np.mean(np.square(errors), axis=0))
        curves[design] = np.polyfit(np.log(counts), np.log(rmse), 1)[0]
    return curves


def test_convergence_rates():
    """For a uniform linear output MC variance = 1/(12N). A shifted 1D dyadic net
    has mean error uniform on [-1/(2N),1/(2N)] and variance 1/(12N²).
    Slopes are measured over 192 replicates and N=32..2048. Allow .08 sampling scatter.
    """
    r = rates()
    return check([r["mc"], r["sobol"], r["halton"]], [-.5, -1., -1.], .08, 1.)


def test_rare_failure():
    """Six-sigma Gaussian tail by tilting to a=6. Completing the square gives
    E_q[(wI)^2]=exp(a²) P(Z>6+a), and hence an independent standard error.
    """
    n, a = 32768, 6.
    tail = lambda b: math.erfc(b/math.sqrt(2))/2
    ref = tail(6)
    se = np.sqrt((np.exp(a*a)*tail(6+a) - ref*ref)/n)
    s = importance_normal(lambda z: z[:, 0] > 6., [a], n, seed=193)
    check(s.standard_error, se, .04)
    return check(s.probability, ref, 4., se)


def test_nearest_solved_orbit():
    """An RL buck has mean current Ud/R. An interleaved four-point schedule makes
    the nearest successful source different from the last. A negative L is a failed row.
    """
    m = buck_model()
    pts = np.tile(m.parameters.vector(), (5, 1))
    pts[:, 0] = [12., 18., 12.1, 13., 17.9]
    pts[3, 2] = -1.
    out = evaluate_samples(m, pts, workers=1)
    if set(out.failures) != {3} or not np.isnan(out.values[3]).all():
        raise AssertionError("failed sample lost its row")
    ok = [0, 1, 2, 4]
    return max(check(out.values[ok, 0], pts[ok, 0]*.37/3., 1e-12),
               check(out.warm_from, [-1, 0, 0, -1, 1], 0, 1.))


if __name__ == "__main__":
    raise SystemExit(run(sys.modules[__name__]))
