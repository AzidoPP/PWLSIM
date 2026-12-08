"""Yield, quantile and importance estimators with their sampling uncertainty."""
from dataclasses import dataclass
import operator
import numpy as np
from scipy.special import logsumexp, ndtri
from scipy.stats import t as student_t


def _confidence(value):
    if not 0 < value < 1:
        raise ValueError("confidence must lie strictly between zero and one")
    return value


def wilson(successes, n, confidence=.95):
    """Wilson score interval for an independent binomial count, including 0 and n."""
    k, n = operator.index(successes), operator.index(n)
    if not n > 0 or not 0 <= k <= n:
        raise ValueError("require 0 <= successes <= n and n > 0")
    z = -ndtri((1-_confidence(confidence))/2)
    p = k/n
    denom = 1 + z*z/n
    mid = (p + .5*z*z/n) / denom
    half = z/denom * np.sqrt((p*(1-p) + .25*z*z/n)/n)
    return (0. if k == 0 else mid-half, 1. if k == n else mid+half)


def bootstrap_quantile(values, probability, *, seed, confidence=.95, resamples=999):
    """IID percentile bootstrap interval, using linear empirical quantiles, in bounded batches."""
    x = np.asarray(values, float)
    b = operator.index(resamples)
    if x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all() or not 0 < probability < 1 or b < 2:
        raise ValueError("supply finite IID samples, an interior quantile and at least two resamples")
    alpha = (1-_confidence(confidence))/2
    rng = np.random.default_rng(seed)
    estimates = np.empty(b)
    batch = max(1, 250_000//len(x))
    for i in range(0, b, batch):
        size = min(batch, b-i)
        idx = rng.integers(len(x), size=(size, len(x)))
        estimates[i:i+size] = np.quantile(x[idx], probability, axis=1)
    return np.quantile(estimates, [alpha, 1-alpha])


def replicate_interval(estimates, confidence=.95):
    """Student interval for the mean of independent estimates or randomized QMC replicates."""
    x = np.asarray(estimates, float)
    if x.ndim != 1 or x.size < 2 or not np.isfinite(x).all():
        raise ValueError("at least two finite independent estimates are required")
    half = -student_t.ppf((1-_confidence(confidence))/2, len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))
    return np.array([x.mean()-half, x.mean()+half])


@dataclass(frozen=True)
class Convergence:
    count: np.ndarray
    mean: np.ndarray
    mean_interval: np.ndarray
    yield_fraction: np.ndarray
    yield_interval: np.ndarray
    quantile: np.ndarray
    quantile_interval: np.ndarray


def monitor_iid(values, spec, checkpoints, *, seed, probability=.5, confidence=.95, resamples=999):
    """Pointwise intervals at fixed prefixes of one IID scalar output stream (inclusive spec)."""
    x = np.asarray(values, float)
    counts = np.array([operator.index(n) for n in checkpoints], dtype=int)
    if (x.ndim != 1 or not np.isfinite(x).all() or not len(counts)
            or np.any(counts < 2) or np.any(counts > len(x)) or np.any(np.diff(counts) <= 0)
            or len(spec) != 2 or not spec[0] <= spec[1]):
        raise ValueError("invalid IID stream, spec or increasing checkpoints")
    means, mi, yields, yi, qs, qi = [], [], [], [], [], []
    streams = np.random.SeedSequence(seed).spawn(len(counts))
    for n, stream in zip(counts, streams):
        prefix = x[:n]
        passed = np.count_nonzero((prefix >= spec[0]) & (prefix <= spec[1]))
        means.append(prefix.mean())
        mi.append(replicate_interval(prefix, confidence))
        yields.append(passed/n)
        yi.append(wilson(passed, n, confidence))
        qs.append(np.quantile(prefix, probability))
        qi.append(bootstrap_quantile(prefix, probability, seed=stream, confidence=confidence,
                                     resamples=resamples))
    return Convergence(counts, *map(np.asarray, (means, mi, yields, yi, qs, qi)))


@dataclass(frozen=True)
class Importance:
    probability: float
    log_probability: float
    standard_error: float
    effective_samples: float
    failures: int


def importance_estimate(failed, log_weight):
    """Unnormalized importance mean E_proposal[1_fail * target/proposal].

    The support of the proposal must cover every target failure. The effective sample
    size uses all weights. With zero observed failures the standard error is unknown.
    """
    f, lw = np.asarray(failed), np.asarray(log_weight, float)
    if (f.dtype != bool or f.ndim != 1 or len(f) < 2 or lw.shape != f.shape
            or np.isnan(lw).any() or np.isposinf(lw).any() or not np.isfinite(lw).any()):
        raise ValueError("supply Boolean failures and log weights for at least two trials")
    n = len(f)
    shift = lw.max()
    w = np.exp(lw-shift)
    ess = w.sum()**2/(w@w)
    active = f & np.isfinite(lw)
    if not active.any():
        return Importance(0., -np.inf, np.nan, ess, int(f.sum()))
    scale = lw[active].max()
    y = np.zeros(n)
    y[active] = np.exp(lw[active]-scale)
    log_p = logsumexp(lw[active]) - np.log(n)
    sd = y.std(ddof=1)
    se = np.exp(scale + np.log(sd) - .5*np.log(n)) if sd else 0.
    return Importance(float(np.exp(log_p)), float(log_p), float(se), float(ess), int(f.sum()))


def importance_normal(failure, shift, n, *, seed):
    """Estimate a standard normal failure probability using proposal N(shift,I).

    failure receives rows of latent normal coordinates, so it may apply a physical
    covariance factor or inverse-CDF transform before testing the circuit spec.
    """
    mu = np.asarray(shift, float)
    n = operator.index(n)
    if mu.ndim != 1 or not mu.size or not np.isfinite(mu).all() or n < 2:
        raise ValueError("supply a finite tilt vector and at least two samples")
    x = np.random.default_rng(seed).standard_normal((n, len(mu))) + mu
    return importance_estimate(failure(x), .5*(mu@mu) - x@mu)
