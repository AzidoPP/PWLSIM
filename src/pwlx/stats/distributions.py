"""Independent scalar drivers and affine combinations in physical units."""
from dataclasses import dataclass
import numpy as np
from scipy.special import ndtri
from scipy.stats import truncnorm


@dataclass(frozen=True)
class Uniform:
    low: float
    high: float

    def __post_init__(self):
        if not np.isfinite([self.low, self.high]).all() or self.low >= self.high:
            raise ValueError("a uniform distribution needs finite, increasing bounds")

    @property
    def moments(self):
        half = (self.high - self.low) / 2
        return self.low + half, half**2/3, 0., half**4/5

    @property
    def support(self):
        return self.low, self.high

    def ppf(self, u):
        return self.low + (self.high - self.low) * u


@dataclass(frozen=True)
class Normal:
    mean: float
    sigma: float

    def __post_init__(self):
        if not np.isfinite([self.mean, self.sigma]).all() or self.sigma <= 0:
            raise ValueError("a normal distribution needs a finite mean and positive sigma")

    @property
    def moments(self):
        return self.mean, self.sigma**2, 0., 3*self.sigma**4

    @property
    def support(self):
        return -np.inf, np.inf

    def ppf(self, u):
        return self.mean + self.sigma * ndtri(u)


@dataclass(frozen=True)
class TruncatedNormal(Normal):
    """Location and sigma of the underlying normal, with physical truncation bounds."""
    low: float
    high: float

    def __post_init__(self):
        super().__post_init__()
        if not self.low < self.high:
            raise ValueError("truncation bounds must increase")

    def _law(self):
        return truncnorm((self.low-self.mean)/self.sigma, (self.high-self.mean)/self.sigma,
                         loc=self.mean, scale=self.sigma)

    @property
    def moments(self):
        # Raw standard-normal moments lose precision when the retained interval is
        # narrow or far into one tail. Integrate about its mode in local units.
        width = self.high - self.low
        mode = float(np.clip(self.mean, self.low, self.high))
        z = (mode - self.mean)/self.sigma
        if width < self.sigma or abs(z) >= 5:
            scale = min(width, self.sigma/max(1., abs(z)))
            ratio = scale/self.sigma
            # Beyond this distance the density is below exp(-80) of its maximum.
            cutoff = (160 / (np.hypot(z, np.sqrt(160.)) + abs(z))) / ratio
            lo = max(-cutoff, (self.low-mode)/scale)
            hi = min(cutoff, (self.high-mode)/scale)
            nodes, weights = np.polynomial.legendre.leggauss(64)
            t = (hi+lo)/2 + (hi-lo)/2*nodes
            w = weights*np.exp(-(z*ratio)*t - .5*(ratio*t)**2)
            w /= w.sum()
            center = w @ t
            deviation = (t-center)*scale
            return mode+scale*center, *(w @ deviation**k for k in (2, 3, 4))
        m, v, skew, excess = self._law().stats(moments="mvsk")
        return m, v, skew*v**1.5, (3 + excess)*v**2

    @property
    def support(self):
        return self.low, self.high

    def ppf(self, u):
        return self._law().ppf(u)


class Discrete:
    def __init__(self, values, probabilities):
        v, p = np.asarray(values, float), np.asarray(probabilities, float)
        if (v.ndim != 1 or not v.size or p.shape != v.shape or not np.isfinite(v).all()
                or not np.isfinite(p).all() or np.any(p < 0) or abs(p.sum()-1) > 1e-12):
            raise ValueError("supply finite bins and nonnegative probabilities that sum to one")
        order = np.argsort(v[p > 0])
        self.values = v[p > 0][order]
        self.probabilities = p[p > 0][order] / p.sum()
        self.cdf = np.cumsum(self.probabilities)
        self.cdf[-1] = 1.

    @property
    def moments(self):
        m = self.probabilities @ self.values
        delta = self.values - m
        return (m, *(self.probabilities @ delta**k for k in (2, 3, 4)))

    @property
    def support(self):
        return self.values[0], self.values[-1]

    def ppf(self, u):
        return self.values[np.searchsorted(self.cdf, u, side="left")]


class Tolerances:
    """p = offset + loadings @ Z for independent, possibly asymmetric physical drivers Z.

    A column shared by several parameters models a common component or environment.
    One column per independent normal, multiplied by a covariance factor, gives
    correlated normal coordinates, including rank-deficient perfect matches.
    """

    def __init__(self, drivers, loadings=None, offset=None):
        self.drivers = tuple(drivers)
        k = len(self.drivers)
        if k == 0:
            raise ValueError("supply at least one driver")
        self.loadings = np.eye(k) if loadings is None else np.array(loadings, dtype=float, copy=True)
        if (self.loadings.ndim != 2 or self.loadings.shape[1] != k or not self.loadings.shape[0]
                or not np.isfinite(self.loadings).all()):
            raise ValueError("loadings must have a finite column per driver")
        n = self.loadings.shape[0]
        self.offset = np.zeros(n) if offset is None else np.array(offset, dtype=float, copy=True)
        if self.offset.shape != (n,) or not np.isfinite(self.offset).all():
            raise ValueError("offset must have one finite entry per physical coordinate")

    @property
    def moments(self):
        """Driver rows contain mean, variance, third central and fourth central moments."""
        return np.asarray([law.moments for law in self.drivers])

    @property
    def mean(self):
        return self.offset + self.loadings @ self.moments[:, 0]

    @property
    def covariance(self):
        return (self.loadings * self.moments[:, 1]) @ self.loadings.T

    def transform(self, unit):
        u = np.asarray(unit, float)
        if (u.ndim != 2 or u.shape[1] != len(self.drivers)
                or not np.all((u >= 0) & (u <= 1))):
            raise ValueError("expected rows in the unit cube with one column per driver")
        z = np.column_stack([law.ppf(u[:, i]) for i, law in enumerate(self.drivers)])
        if not np.isfinite(z).all():
            raise ValueError("an unbounded inverse CDF needs interior unit coordinates")
        return self.offset + z @ self.loadings.T
