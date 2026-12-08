"""Case definitions and dimensionless, physically scaled error measurements."""
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Measurement:
    quantity: str
    error: float
    detail: str
    tolerance_floor: float = 0.


class Checks:
    """One infinity-norm error per physical quantity, including complex phasors."""

    def __init__(self):
        self.measurements = []

    def __call__(self, quantity, actual, reference, scale=None, *, rtol_floor=0., atol_floor=0.):
        actual = np.asarray(actual)
        reference = np.asarray(reference)
        if actual.shape != reference.shape:
            raise ValueError(f"{quantity}: obtained shape {actual.shape}, expected {reference.shape}")
        dtype = np.result_type(actual.dtype,reference.dtype,np.float64)
        if dtype.kind not in "fc":
            raise ValueError(f"{quantity}: expected numeric observations")
        observed = actual.astype(dtype,copy=False)
        expected = reference.astype(dtype,copy=False)
        if not expected.size or not np.all(np.isfinite(expected)):
            raise ValueError(f"{quantity}: the reference must be finite and nonempty")
        if scale is None:
            scale = float(np.max(np.abs(expected)))
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(f"{quantity}: supply a positive physical scale for a zero reference")
        errors = np.abs(observed - expected) / scale
        errors = np.where(np.isfinite(errors), errors, np.inf)
        index = np.unravel_index(np.argmax(errors), errors.shape)
        detail = f"got {actual[index]:.12g}, expected {reference[index]:.12g}, scale {scale:.8g}"
        if index:
            detail += f", index {index}"
        tolerance_floor = max(rtol_floor, atol_floor / scale)
        if tolerance_floor:
            detail += f", conditioned relative floor {tolerance_floor:.3e}"
        self.measurements.append(Measurement(quantity, float(errors[index]), detail, tolerance_floor))


@dataclass(frozen=True)
class Case:
    name: str
    formula: str
    measure: Callable[[Checks], None]
    tolerance: float = 1e-10
