"""Distribution-free median interval and empirical sign-test sensitivity for paired times."""
import math
import statistics


def gain(ratio):
    """Percent reduction in time for reference/candidate ratio."""
    return 100. * (1. - 1. / ratio)


def tail(n, threshold, p):
    return sum(math.comb(n, j) * p**j * (1-p)**(n-j) for j in range(threshold, n+1))


def inference(pairs, alpha=.05, power=.8):
    n = len(pairs)
    if n < 6:
        raise ValueError("six pairs are needed for a finite two-sided 95% sign interval")
    if any(min(a, b) <= 0 or not all(map(math.isfinite, (a, b))) for a, b in pairs):
        return dict(n=n, status="zero or nonfinite measurement")
    ratios = sorted(a/b for a,b in pairs)
    # Invert the two-sided sign test. k is the one-based lower order statistic.
    k = max(j for j in range(1, (n+1)//2+1) if 2*tail(n, n-j+1, .5) <= alpha)
    lo, hi = ratios[k-1], ratios[n-k]
    center = statistics.median(ratios)
    critical = n-k+1
    # True P(candidate faster) required for power at the upper critical count.
    lower, upper = .5, 1.
    for _ in range(50):
        mid = (lower+upper)/2.
        if tail(n, critical, mid) < power:
            lower = mid
        else:
            upper = mid
    # Translate a common multiplicative shift through the centered empirical noise.
    # At least ceil(n * upper) observations must be positive after the shift.
    noise_ratio = ratios[n-math.ceil(n*upper)] / center
    return dict(n=n, status="ok", median_ratio=center, median_gain_pct=gain(center),
                lo_pct=gain(lo), hi_pct=gain(hi), confidence=1-2*tail(n, critical, .5),
                critical_positive=critical, target_power=power, required_win_probability=upper,
                mde_pct=max(0., 100.*(1.-noise_ratio)))
