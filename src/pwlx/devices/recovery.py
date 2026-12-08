"""Charge-control snap recovery under a constant reverse current slew."""

from dataclasses import dataclass
import math

from scipy.optimize import brentq


@dataclass(frozen=True)
class SnapRecovery:
    trr: float
    irrm: float
    qrr: float


def _excess(x):
    """-log(1-x)-x. Its leading term x²/2 must survive small recovery fractions."""
    if x >= 1.:
        return math.inf
    if abs(x) <= .125:
        return x*x*math.fsum(x**k/(k+2) for k in range(20))
    return -math.log1p(-x)-x


def _fraction(ratio, inverse=False):
    # Forward: excess(x)=IF/(S*tau). Inverse: excess(x)/x=IF/(S*trr).
    if ratio == 0.:
        return 0.
    if ratio > 40.:
        return 1.
    upper = min(1., 2*ratio if inverse else math.sqrt(2*ratio))
    def residual(u):
        x = upper*u
        y = _excess(x)
        if inverse and x:
            y /= x
        return y/ratio-1.
    if residual(1.) <= 0:
        return upper
    return upper*brentq(residual, 0., 1., xtol=1e-15)


def _dwell_ratio(a, duration):
    """a−log(1+a*exp(−duration)), evaluated without cancellation at short dwell."""
    if not math.isfinite(a):
        return a
    k = a*math.exp(-duration)
    return a*(-math.expm1(-duration))+_excess(-k)


def snap_recovery(tau, forward_current, di_dt, *, forward_dwell=None):
    """Return trr (s), peak magnitude (A) and recovered charge (C).

    A steady forward dwell gives q=tau*IF. A finite forward_dwell in s gives
    q=tau*IF*(1-exp(-dwell/tau)) from depleted carriers. Current subsequently
    follows IF-S*t with S=di_dt>0 in A/s through snap-off. trr starts at current zero.
    """
    if (not all(math.isfinite(x) for x in (tau, forward_current, di_dt)) or
            tau <= 0 or di_dt <= 0 or forward_current < 0):
        raise ValueError("lifetime and slew must be positive and forward current nonnegative")
    if forward_dwell is not None and (not math.isfinite(forward_dwell) or forward_dwell < 0):
        raise ValueError("forward dwell must be finite and nonnegative")
    if forward_current == 0:
        return SnapRecovery(0., 0., 0.)
    a = (forward_current/di_dt)/tau
    ratio = a if forward_dwell is None else _dwell_ratio(a, forward_dwell/tau)
    x = _fraction(ratio)
    t = tau*x
    peak = di_dt*t
    return SnapRecovery(t, peak, peak*t/2)


def step_recovery(tau, stored_charge, reverse_current):
    """Negative current step from a stored charge in C. Return the delay, current magnitude and charge."""
    if (not all(math.isfinite(x) for x in (tau, stored_charge, reverse_current)) or
            tau <= 0 or stored_charge < 0 or reverse_current <= 0):
        raise ValueError("need positive lifetime and reverse current, and nonnegative stored charge")
    t = tau*math.log1p((stored_charge/reverse_current)/tau)
    return SnapRecovery(t, reverse_current if stored_charge else 0., reverse_current*t)


@dataclass(frozen=True)
class RecoveryFit:
    tau: float
    predicted: SnapRecovery
    relative_errors: dict
    time_condition: float = math.nan


def fit_recovery(forward_current, di_dt, *, qrr=None, trr=None, irrm=None, forward_dwell=None):
    """Fit one lifetime to one measured ramp condition. Units are A, A/s, C, s, A.

    The objective is the sum of squared log(prediction/measurement) over the
    supplied observations. Signed fractional residuals expose departures from the
    triangular snap model, including a measured soft tail. time_condition is the
    local |d log(tau)/d log(trr)| for the inferred equivalent snap duration.
    """
    if not all(math.isfinite(x) and x > 0 for x in (forward_current, di_dt)):
        raise ValueError("the reference forward current and slew must be positive")
    measured = {k: v for k, v in (("trr", trr), ("irrm", irrm), ("qrr", qrr)) if v is not None}
    if not measured or not all(math.isfinite(v) and v > 0 for v in measured.values()):
        raise ValueError("supply at least one finite, positive recovery observation")
    # Each log residual equals exponent*log(t/t_observed). Centre on a measured
    # duration so a single trr is preserved exactly, including ill-conditioned
    # finite-dwell inversions close to the forward-charge delivery limit.
    times = []
    if trr is not None:
        times.append((trr, 1.))
    if irrm is not None:
        times.append((irrm/di_dt, 1.))
    if qrr is not None:
        times.append((math.sqrt(2.)*(math.sqrt(qrr)/math.sqrt(di_dt)), 4.))
    pivot = times[0][0]
    offsets = [w*(math.log1p((u-pivot)/pivot) if abs(u-pivot) < pivot/2 else math.log(u)-math.log(pivot))
               for u,w in times]
    t = pivot*math.exp(math.fsum(offsets)/sum(w for _,w in times))
    r = (forward_current/di_dt)/t
    if forward_dwell is None:
        x = _fraction(r, inverse=True)
    else:
        if not math.isfinite(forward_dwell) or forward_dwell < 0:
            raise ValueError("forward dwell must be finite and nonnegative")
        d = forward_dwell/t
        # At infinite lifetime all delivered forward charge must be removed.
        # With x=t/tau the equation at x→0 has the sign of 1−r²−2rd.
        limit = .5-r*(r/2+d)
        if limit >= 0:
            raise ValueError("target reverse charge exceeds or reaches the finite-dwell delivery limit")
        def residual(x):
            if x == 0:
                return limit
            return (_excess(x)-_dwell_ratio(r*x, d*x))/(x*x)
        x = brentq(residual, 0., 1., xtol=math.ulp(0.))
    tau = t/x
    predicted = snap_recovery(tau, forward_current, di_dt, forward_dwell=forward_dwell)
    errors = {name: getattr(predicted, name)/value-1 for name, value in measured.items()}
    if x == 1.:
        sensitivity = 1.
    else:
        a = (forward_current/di_dt)/tau
        derivative = a
        if forward_dwell is not None:
            duration = forward_dwell/tau
            k = a*math.exp(-duration)
            if k > 0:
                derivative = a*(-math.expm1(-duration)) + (k/(1+k))*(k+duration)
        sensitivity = 1-(1-x)*(derivative/x)/x
    condition = 1/sensitivity if sensitivity > 0 else math.inf
    return RecoveryFit(tau, predicted, errors, condition)
