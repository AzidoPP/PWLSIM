"""Local parameter derivatives of orbital stability and feedback margins."""

from dataclasses import dataclass

import numpy as np

from .differentiation import central_difference
from .feedback import Margins, margins
from .stability import _mode_order


@dataclass(frozen=True)
class StabilitySensitivity:
    multipliers: np.ndarray
    derivatives: np.ndarray
    margin_left: float
    margin_right: float


def stability_sensitivity(evaluate, value, *, step=None, rtol=1e-7):
    """Differentiate simple transverse multipliers and the radial margin per parameter unit.

    evaluate(p) returns Stability. Left and right margin derivatives can differ when
    distinct eigenvalues tie for largest magnitude.
    """
    result = evaluate(value)
    modes = result.transverse
    if not len(modes):
        return StabilitySensitivity(modes.copy(), modes.copy(), 0., 0.)
    distances = np.maximum(abs(modes[:, None]-modes[None, :]),
                           abs(result.offsets[:, None]-result.offsets[None, :]))
    np.fill_diagonal(distances, np.inf)
    if np.any(distances <= result.resolution[:, None]+result.resolution[None, :]):
        raise ValueError("individual derivatives require simple transverse multipliers")
    near = abs(result.offsets) < .25
    def variation(p):
        other = evaluate(p)
        order = _mode_order(result.offsets, other.offsets)
        return np.where(near, other.offsets[order]-result.offsets, other.transverse[order]-modes)
    derivatives, _ = central_difference(variation, value, step, np.zeros_like(modes), rtol,
                                        magnitude_floor=np.where(near, abs(result.offsets), abs(modes)))
    radius = result.spectral_radius
    if radius == 0:
        speed = float(max(abs(derivatives)))
        return StabilitySensitivity(modes.copy(), derivatives, speed, -speed)
    dominant = abs(result.modal_margins-result.radial_margin) <= result.resolution
    slopes = np.real(np.conj(modes[dominant]) * derivatives[dominant]) / abs(modes[dominant])
    return StabilitySensitivity(modes.copy(), derivatives, float(-min(slopes)), float(-max(slopes)))


@dataclass(frozen=True)
class CrossoverSensitivity:
    frequency: float
    margin: float
    frequency_derivative: float
    margin_derivative: float


def margin_sensitivity(frequencies, response, value, *, step=None, rtol=1e-7):
    """Differentiate each simple loop crossover. response(f,p) returns the complex return ratio.

    Frequencies and their derivatives use Hz. Unity-gain margin derivatives are degrees
    per parameter unit. Negative-real margins use dB per parameter unit on the local phase branch.
    """
    evaluate = lambda f: response(f, value)
    base = margins(frequencies, evaluate(frequencies), evaluate=evaluate)

    def slopes(crossings, unity):
        result = []
        for hit in crossings:
            f = hit.frequency
            level = evaluate(f)
            hf, _ = central_difference(evaluate, f, .002*f, level, rtol)
            hp, _ = central_difference(lambda p: response(f, p), value, step, level, rtol)
            hf, hp = hf/level, hp/level
            normal = hf.real if unity else hf.imag
            if abs(normal) <= 64*np.finfo(float).eps*abs(hf):
                raise ValueError("a tangent crossover has no simple frequency derivative")
            df = -(hp.real if unity else hp.imag)/normal
            total = hp + hf*df
            dm = np.degrees(total.imag) if unity else -20/np.log(10)*total.real
            result.append(CrossoverSensitivity(f, hit.margin, float(df), float(dm)))
        return tuple(result)

    return Margins(slopes(base.unity_gain, True), slopes(base.negative_real, False))
