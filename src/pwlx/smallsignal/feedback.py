"""Closed-loop injection ratios, gain/phase margins, and Bode arrays."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from .sampled import frequencies as frequency_values


@dataclass(frozen=True)
class Injection:
    """Input and measured output labels. For current injection both arm currents point outward."""

    input: str
    returned: str
    driven: str
    kind: str = "voltage"

    def __post_init__(self):
        if self.kind not in ("voltage", "current"):
            raise ValueError("injection kind must be voltage or current")


@dataclass(frozen=True)
class DualInjection:
    """Series voltage and parallel current probes at the same physical interface."""

    voltage: Injection
    current: Injection

    def __post_init__(self):
        if self.voltage.kind != "voltage" or self.current.kind != "current" or self.voltage.input == self.current.input:
            raise ValueError("dual injection needs distinct series voltage and shunt current inputs")


def _ratio(numerator, denominator):
    if np.any(denominator == 0):
        raise ValueError("injection readout has zero denominator at a requested frequency")
    return numerator / denominator


def return_ratio(response, inputs, outputs, point):
    """Middlebrook return ratio with all sideband terminations and feedback in place."""
    def read(port):
        j = inputs.index(port.input)
        sign = -1 if port.kind == "voltage" else 1
        return sign*response[..., outputs.index(port.returned), j], response[..., outputs.index(port.driven), j]

    if isinstance(point, DualInjection):
        vr, vd = read(point.voltage)
        ir, id_ = read(point.current)
        # Cross-multiply (Tv Ti - 1)/(Tv + Ti + 2) to allow infinite single-probe ratios.
        return _ratio(vr*ir - vd*id_, vr*id_ + ir*vd + 2*vd*id_)
    numerator, denominator = read(point)
    return _ratio(numerator, denominator)


def pole_return_ratio(residue, finite, inputs, outputs, point):
    """Limit of the injection ratio using the first two Laurent coefficients at a closed pole."""
    def pair(probe):
        j = inputs.index(probe.input)
        sign = -1 if probe.kind == "voltage" else 1
        r, d = outputs.index(probe.returned), outputs.index(probe.driven)
        return np.array([sign*residue[r, j], sign*finite[r, j]]), np.array([residue[d, j], finite[d, j]])
    if not isinstance(point, DualInjection):
        r, d = pair(point)
        index = 0 if r[0] != 0 or d[0] != 0 else 1
        return _ratio(r[index], d[index])
    vr, vd = pair(point.voltage)
    ir, id_ = pair(point.current)
    if not np.any(residue):
        return return_ratio(finite, inputs, outputs, point)
    # Orders -2 and -1 suffice for an observable simple closed-loop pole.
    products = np.array([np.convolve(a, b)[:2] for a, b in ((vr, ir), (vd, id_), (vr, id_), (vd, ir))])
    numerator = products[0]-products[1]
    denominator = products[2]+products[3]+2*products[1]
    limit = 256*np.finfo(float).eps*np.sum(abs(products), axis=0)
    for i in (0, 1):
        if abs(denominator[i]) > limit[i]:
            return numerator[i]/denominator[i]
        if abs(numerator[i]) > limit[i]:
            raise ValueError("dual-injection return ratio has a pole")
    raise ValueError("dual injection needs a higher-order limit at this degenerate port")


@dataclass(frozen=True)
class FeedbackTransfer:
    """Single-injection general feedback theorem at the measured frequency channel."""

    closed: np.ndarray
    direct: np.ndarray
    return_ratio: np.ndarray
    numerator_slope: np.ndarray

    @property
    def asymptotic(self):
        """Transfer with the returned signal nulled (infinite gain of the probed link)."""
        return _ratio(self.numerator_slope, self.return_ratio)

    def at_gain(self, gain):
        """Transfer when the probed return-to-drive link is multiplied by gain."""
        gain = np.asarray(gain)
        if not np.all(np.isfinite(gain)):
            raise ValueError("link gain must be finite")
        return _ratio(self.direct+gain*self.numerator_slope, 1+gain*self.return_ratio)


def general_feedback(response, inputs, outputs, point, drive, output):
    """Null the driven signal with one auxiliary probe and retain the normal signal source."""
    if not isinstance(point, Injection) or point.input == drive:
        raise ValueError("single injection needs a probe and a distinct normal drive")
    source, test = inputs.index(drive), inputs.index(point.input)
    y, x = outputs.index(output), outputs.index(point.driven)
    closed = response[..., y, source]
    removed = response[..., y, test]*_ratio(response[..., x, source], response[..., x, test])
    direct = closed - removed
    ratio = return_ratio(response, inputs, outputs, point)
    # Keep the numerator derivative finite even at a zero return ratio.
    slope = ratio*closed + removed
    return FeedbackTransfer(closed, direct, ratio, slope)


@dataclass(frozen=True)
class Crossover:
    frequency: float
    margin: float
    phase: float


@dataclass(frozen=True)
class Margins:
    unity_gain: tuple       # margin in degrees
    negative_real: tuple    # margin in dB


def bode(gain):
    """Magnitude in dB and unwrapped phase on each nonzero finite frequency interval."""
    h = np.asarray(gain, dtype=complex)
    angle = np.angle(h)
    valid = np.isfinite(h) & (h != 0)
    if h.ndim and h.size and not np.all(valid):
        angle = np.where(valid, angle, np.nan)
        columns = angle.reshape(len(h), -1)
        for column in columns.T:
            good = np.flatnonzero(np.isfinite(column))
            for section in np.split(good, np.flatnonzero(np.diff(good) != 1)+1):
                if len(section):
                    column[section] = np.unwrap(column[section])
    elif h.ndim and h.size:
        angle = np.unwrap(angle, axis=0)
    elif not h.ndim and not valid:
        angle = np.nan
    with np.errstate(divide="ignore"):
        return 20*np.log10(abs(h)), np.rad2deg(angle)


def crossover_grid(values):
    f = frequency_values(values)
    if f.ndim != 1 or len(f) < 2 or np.any(f <= 0) or not np.all(np.diff(f) > 0):
        raise ValueError("crossovers require a positive strictly increasing frequency grid")
    return f


def margins(frequencies, loop, *, evaluate=None):
    """All isolated crossings on a positive increasing grid.

    Interpolate dB and unwrapped phase against log frequency. With evaluate(f), refine
    crossings on the complex response. The grid must resolve all crossings and phase turns.
    """
    f = crossover_grid(frequencies)
    h = np.asarray(loop, dtype=complex)
    if h.shape != f.shape or not np.all(np.isfinite(h)):
        raise ValueError("need one finite loop gain per grid frequency")
    db, phase = bode(h)
    logf = np.log(f)
    unity, negative = [], []

    def crossing(i, left, right, target, gain_crossing, notch=False):
        a, b = logf[i:i+2]
        if left == right or (left-target)*(right-target) > 0:
            return
        fraction = (target-left)/(right-left)
        if i and fraction == 0:
            return

        def value(t):
            if notch:
                linear = np.interp(t, [a, b], abs(h[i:i+2]))
                db0 = 20*np.log10(linear) if linear > 0 else -np.inf
                ph0 = phase[i] if h[i] != 0 else phase[i+1]
            else:
                db0 = np.interp(t, [a, b], db[i:i+2])
                ph0 = np.interp(t, [a, b], phase[i:i+2])
            if evaluate is None:
                return db0, ph0
            g = complex(evaluate(np.exp(t)))
            if g == 0:
                return -np.inf, ph0
            ang = np.rad2deg(np.angle(g))
            return 20*np.log10(abs(g)), ang + 360*round((ph0-ang)/360)

        if evaluate is None or fraction in (0., 1.):
            root = a + fraction*(b-a)
        elif gain_crossing:
            root = brentq(lambda t: abs(evaluate(np.exp(t)))-1, a, b)
        else:
            root = brentq(lambda t: value(t)[1]-target, a, b)
        level, angle = value(root)
        if gain_crossing:
            pm = angle % 360 - 180
            unity.append(Crossover(float(np.exp(root)), float(180 if pm == -180 else pm), float(angle)))
        else:
            negative.append(Crossover(float(np.exp(root)), float(-level), float(angle)))

    for i in range(len(f)-1):
        if h[i] == 0 or h[i+1] == 0:
            crossing(i, abs(h[i]), abs(h[i+1]), 1., True, notch=True)
            continue
        crossing(i, db[i], db[i+1], 0., True)
        lo, hi = sorted(phase[i:i+2])
        for k in range(int(np.ceil((lo+180)/360)), int(np.floor((hi+180)/360))+1):
            crossing(i, phase[i], phase[i+1], -180+360*k, False)
    return Margins(tuple(unity), tuple(negative))
