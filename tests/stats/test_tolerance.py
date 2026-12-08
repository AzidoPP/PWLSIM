"""Limits and independent moments for manufacturing tolerances in physical units."""
import sys
from ._check import check, run
import numpy as np
from scipy.integrate import quad
from .circuits import buck_model
from pwlx.stats import (Discrete, Normal, Tolerances, TruncatedNormal, Uniform, curvatures,
                        propagate)


def test_implicit_curvature():
    """For an RL buck y=dU/R, y_UU=0, y_UR=-d/R² and y_RR=2dU/R³.
    Periodic propagation and the shooting solve each round to double precision,
    then a second difference divides by h². The scaled bound is 1e-7.
    """
    model = buck_model()
    h = curvatures(model, selected=("U", "R"))
    U, R = h.linear.point
    d = model.parameters.named()["d"]
    H = np.array([[0., -d/R**2], [-d/R**2, 2*d*U/R**3]])
    natural = abs(h.linear.value[0])/np.outer([U, R], [U, R])
    radii = np.array([.01*U, .02*R])
    return max(check(h.d2value[0], H, 1e-7, np.where(H != 0, abs(H), natural)),
               check(h.nonlinearity(radii)[0], [0., .02], 1e-7, [1., .02]),
               check(h.quadratic_bound(radii)[0], .5*radii@abs(H)@radii, 1e-7))


def test_divider_budget():
    """A 3:2 resistive divider gives y=2*U/5. Two taps at 2/5 and 1/5
    see the same uncertain normal input. Cov(y_i,y_j)=k_i*k_j*sigma².
    A common-mode matched resistance has zero first-order effect on either ratio.
    """
    v, sigma = 10., .3
    G = np.array([[.4, -.8, 1.2], [.2, -.4, .6]])
    # The matched resistor variations are 3*z and 2*z ohm.
    tol = Tolerances((Normal(v, sigma), Normal(0., .01)),
                     [[1, 0], [0, 3], [0, 2]], [0., 3., 2.])
    a = propagate([v, 3, 2], [4, 2], G, tol)
    cov = np.outer([.4, .2], [.4, .2])*sigma**2
    gaussian = np.array([4., 2.])[:, None]+np.array([.4, .2])[:, None]*sigma*1.959963984540054*[-1, 1]
    return max(check(a.mean, [4., 2.], 1e-13), check(a.covariance, cov, 1e-13),
               check(a.driver_share, [[1., 0.], [1., 0.]], 1e-13, 1.),
               check(a.interval, gaussian, 1e-13))


def test_rc_product():
    """tau=R*C for independent R and C. E[tau]=mu_R*mu_C and
    Var(tau)=v_R*mu_C²+v_C*mu_R²+v_R*v_C. The Hessian reproduces the interaction.
    A truncated normal capacitance and binned resistance exercise non-Gaussian moments.
    """
    R = Discrete([1., 2., 4.], [.2, .5, .3])
    C = TruncatedNormal(1., .25, .6, 1.8)
    law = Tolerances((R, C))
    a = propagate([2., 1.], [2.], [[1., 2.]], law, hessian=[[[0., 1.], [1., 0.]]])
    weights = [.2, .5, .3]
    mR, eR2 = np.dot(weights, [1, 2, 4]), np.dot(weights, [1, 4, 16])
    def integral(k):
        return quad(lambda c: c**k*np.exp(-.5*((c-1)/.25)**2), .6, 1.8, epsabs=1e-14)[0]
    mC, eC2 = integral(1)/integral(0), integral(2)/integral(0)
    mean, var = mC*mR, eR2*eC2-(mC*mR)**2
    interact = (eC2-mC**2)*(eR2-mR**2)
    contributions = np.array([(eR2-mR**2)*mC**2, (eC2-mC**2)*mR**2])+interact/2
    return max(check(a.mean, [mean], 1e-12), check(a.covariance, [[var]], 1e-12),
               check(a.driver_share[0], contributions/var, 1e-12))


def test_skew_shared_driver():
    """Enumerate a common asymmetric three-bin driver and an independent two-bin trim.
    Their nine or fewer physical outcomes give the complete joint moments of two outputs.
    This checks mixed output covariance, skew, kurtosis and signed physical contributions.
    """
    x, px = np.array([-1., .4, 2.]), np.array([.11, .64, .25])
    z, pz = np.array([-2., 1.]), np.array([.35, .65])
    laws = Tolerances([Discrete(x, px), Discrete(z, pz)], [[1., .25], [-.8, .1]], [3., 1.])
    points = np.array([[3+a+.25*b, 1-.8*a+.1*b] for a in x for b in z])
    w = np.outer(px, pz).ravel()
    obs = np.array([[a*b+b*b, a*a-b] for a,b in points])
    a = propagate([0., 0.], [0., 0.], [[0., 0.], [0., -1.]], laws,
                  hessian=[[[0, 1], [1, 2]], [[2, 0], [0, 0]]])
    mean = w @ obs
    cov = ((obs-mean).T*w) @ (obs-mean)
    return max(check(a.mean, mean, 1e-13), check(a.covariance, cov, 1e-13),
               check(a.driver_share.sum(axis=1), [1., 1.], 1e-13))


def test_uniform_quotient():
    """For X=a+U[-t,t], Y=b+U[-t,t], E[X/Y]=a*atanh(t/b)/t and
    E[(X/Y)²]=(a²+t²/3)/(b²-t²). The quadratic surrogate omits fourth-order
    terms in the mean and variance. Halving the widths gives a ratio tending to 16.
    Compare the omitted leading coefficients against the geometric series.
    """
    a, b = 3., 2.
    errors = []
    for t in (.06, .03):
        laws = Tolerances([Uniform(a-t, a+t), Uniform(b-t, b+t)])
        y = propagate([a, b], [a/b], [[1/b, -a/b**2]], laws,
                      hessian=[[[0., -1/b**2], [-1/b**2, 2*a/b**3]]])
        mu = a*np.arctanh(t/b)/t
        var = (a*a+t*t/3)/(b*b-t*t) - mu*mu
        errors.append([abs(y.mean[0]-mu), abs(y.covariance[0,0]-var)])
    observed = np.array(errors[0])/errors[1]
    # Terms after t^4 change these ratios by O((.06/2)^2).
    return check(observed, [16., 16.], .002)


def test_bounded_linear_worst_case():
    """y=2*p1-p2+3 for independent asymmetric boxes is affine. Its extrema
    occur at opposite corners. Uniform variance is width²/12 per coordinate.
    """
    law = Tolerances([Uniform(-.5, 1.), Uniform(2., 5.)])
    b = propagate([0., 3.], [0.], [[2., -1.]], law)
    return max(check(b.linear_interval, [[-3., 3.]], 1e-14),
               check(b.rss, [np.sqrt((4*1.5**2+3**2)/12)], 1e-14))


def test_truncated_normal_resolution():
    """At 80 decimal digits integrate z^k exp(-z²/2) by parts. I0 follows
    from erfc and I_k=[-z^(k-1)exp(-z²/2)]_a^b+(k-1)I_(k-2).
    Centre those independent raw moments after normalization. Relative errors are
    scaled by variance^(k/2) for odd central moments near a symmetric zero.
    """
    import mpmath as mp

    deviations = []
    with mp.workdps(80):
        for a, b in ((-1e-5, 1e-5), (8., 8.0001), (39.999, 40.001), (30., np.inf)):
            l, h = mp.mpf(a), mp.mpf(b)
            norm = mp.sqrt(mp.pi/2)*(mp.erfc(l/mp.sqrt(2))-mp.erfc(h/mp.sqrt(2)))
            integrals = [norm]
            for k in range(1, 5):
                upper = 0 if mp.isinf(h) else h**(k-1)*mp.exp(-h*h/2)
                edge = l**(k-1)*mp.exp(-l*l/2)-upper
                integrals.append(edge + ((k-1)*integrals[k-2] if k > 1 else 0))
            raw = [i/norm for i in integrals]
            mean = raw[1]
            central = [sum(mp.binomial(k,j)*(-mean)**(k-j)*raw[j] for j in range(k+1))
                       for k in (2, 3, 4)]
            ref = np.array([float(v) for v in [mean, *central]])
            scale = [max(abs(ref[0]), np.sqrt(ref[1])), ref[1], ref[1]**1.5, ref[3]]
            deviations.append(check(TruncatedNormal(0., 1., a, b).moments, ref, 2e-12, scale))
    return max(deviations)


if __name__ == "__main__":
    raise SystemExit(run(sys.modules[__name__]))
