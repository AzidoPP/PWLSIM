"""Moment propagation for real linear or quadratic response models."""
from dataclasses import dataclass
import numpy as np
from scipy.special import ndtri
from .distributions import Normal


def _real(values, name):
    arr = np.asarray(values)
    if np.iscomplexobj(arr) and np.any(arr.imag != 0):
        raise ValueError(f"{name} must be real; select a real measure of a complex coefficient")
    return np.asarray(arr.real, float)


@dataclass(frozen=True)
class Budget:
    linear_mean: np.ndarray
    linear_covariance: np.ndarray
    linear_interval: np.ndarray
    mean: np.ndarray
    covariance: np.ndarray
    physical_share: np.ndarray
    driver_share: np.ndarray
    interval: np.ndarray
    interval_method: str

    @property
    def rss(self):
        return np.sqrt(np.maximum(np.diag(self.linear_covariance), 0.))


def _support(values, slopes, drivers, means):
    interval = np.repeat(values[:, None], 2, axis=1)
    for j, law in enumerate(drivers):
        nz = slopes[:, j] != 0
        ends = np.asarray(law.support) - means[j]
        excursions = slopes[nz, j, None] * ends
        interval[nz] += np.sort(excursions, axis=1)
    return interval


def propagate(point, value, gradient, tolerances, *, hessian=None, coverage=.95):
    """Moments of y + G dp + dp.T H dp/2 about point, for p = offset + B Z.

    Arrays have axes (output, parameter[, parameter]). physical_share allocates
    linear variance as G_i (Cov(p) G)_i. driver_share allocates the quadratic
    surrogate's independent-driver variance, splitting pair interactions equally.
    Zero variance gives zero shares. coverage is the marginal content per output.
    """
    p, y = _real(point, "point"), np.atleast_1d(_real(value, "output"))
    G = np.atleast_2d(_real(gradient, "gradient"))
    B = tolerances.loadings
    shape = (len(y), B.shape[0], B.shape[0])
    H = np.zeros(shape) if hessian is None else _real(hessian, "hessian").reshape(shape)
    if (p.shape != (B.shape[0],) or y.ndim != 1 or G.shape != shape[:2]
            or not all(np.isfinite(a).all() for a in (p, y, G, H)) or not 0 < coverage < 1):
        raise ValueError("inconsistent or nonfinite Taylor model, or invalid coverage")
    if not np.allclose(H, H.swapaxes(1, 2), rtol=1e-12, atol=0):
        raise ValueError("each Hessian must be symmetric")

    m, v, m3, m4 = tolerances.moments.T
    dp = tolerances.offset + B @ m - p
    GB = G @ B
    linear_mean = y + G @ dp
    linear_cov = (GB * v) @ GB.T
    physical = G * ((GB * v) @ B.T)
    linear_var = np.diag(linear_cov)[:, None]
    physical_share = np.divide(physical, linear_var, out=np.zeros_like(physical), where=linear_var > 0)
    support = _support(linear_mean, GB, tolerances.drivers, m)

    shifted_gradient = G + H @ dp
    L = shifted_gradient @ B
    K = (B.T @ H) @ B
    D = .5 * K.diagonal(axis1=1, axis2=2)
    mean = linear_mean + .5*np.einsum("i,kij,j->k", dp, H, dp) + D @ v
    quadratic_var = np.maximum(0., m4 - v**2)
    cross = (L * m3) @ D.T
    cov = (L * v) @ L.T + cross + cross.T + (D * quadratic_var) @ D.T
    contributions = L**2*v + 2*L*D*m3 + D**2*quadratic_var
    for i in range(len(v)):
        for j in range(i):
            term = K[:, i, j] * np.sqrt(v[i]*v[j])
            cov += np.outer(term, term)
            contributions[:, i] += term**2 / 2
            contributions[:, j] += term**2 / 2

    var = np.maximum(np.diag(cov), 0.)
    driver_share = np.divide(contributions, var[:, None], out=np.zeros_like(contributions),
                             where=var[:, None] > 0)
    if not np.any(H) and all(type(d) is Normal for d in tolerances.drivers):
        z, method = -ndtri((1-coverage)/2), "Gaussian"
    else:
        z, method = 1/np.sqrt(1-coverage), "Chebyshev"
    interval = mean[:, None] + np.sqrt(var)[:, None]*np.array([-z, z])
    if not np.any(H):
        interval[:, 0] = np.maximum(interval[:, 0], support[:, 0])
        interval[:, 1] = np.minimum(interval[:, 1], support[:, 1])
    return Budget(linear_mean, linear_cov, support, mean, cov, physical_share, driver_share, interval, method)
