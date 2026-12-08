"""Positive-real Foster impedance fits to measured series resistance versus frequency."""

from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import least_squares, nnls
from scipy.special import expit

from .assembly import circuit_macro


@dataclass(frozen=True)
class FosterBranch:
    """Series-inserted R||C or R||L cell, parameterized by resistance and pole frequency."""

    kind: str
    resistance: float
    corner_hz: float

    def __post_init__(self):
        if self.kind not in ("RC", "RL") or not all(math.isfinite(x) and x > 0 for x in
                                                    (self.resistance, self.corner_hz)):
            raise ValueError("a Foster cell needs RC or RL and positive finite R and pole frequency")

    def impedance(self, frequency):
        f = np.asarray(frequency, dtype=float)
        scale = np.maximum(np.abs(f), self.corner_hz)
        a, b = f/scale, self.corner_hz/scale
        term = b*(b-1j*a) if self.kind == "RC" else a*(a+1j*b)
        return self.resistance*term/(a*a+b*b)


@dataclass(frozen=True)
class ESRLadder:
    resistance: float
    branches: tuple = ()

    def __post_init__(self):
        if not math.isfinite(self.resistance) or self.resistance < 0:
            raise ValueError("series resistance must be finite and nonnegative")
        branches = tuple(self.branches)
        if not all(isinstance(b, FosterBranch) for b in branches):
            raise TypeError("expected FosterBranch instances")
        object.__setattr__(self, "branches", branches)

    def impedance(self, frequency):
        z = np.full_like(np.asarray(frequency), self.resistance, dtype=complex)
        for b in self.branches:
            z += b.impedance(frequency)
        return z


@dataclass(frozen=True)
class ESRFit:
    ladder: ESRLadder
    rms_relative: float
    max_relative: float
    refinement_converged: bool | None = None


def fit_esr(frequency, resistance, *, rc_hz=(), rl_hz=(), refine=False):
    """Fit ESR in ohm at positive frequencies in Hz.

    A nonnegative least-squares fit minimizes the sum of squared fractional ESR
    errors with equal weight at each measurement. The reactive part follows from
    the selected passive cells. With refine=True a local least-squares fit moves
    the supplied pole frequencies in log Hz, solving the positive amplitudes at
    each evaluation. An exactly constant trace gives a single resistor.
    """
    f, r = np.asarray(frequency, float), np.asarray(resistance, float)
    if (f.ndim != 1 or not len(f) or r.shape != f.shape or not np.all(np.isfinite(f)) or
            not np.all(np.isfinite(r)) or np.any(f <= 0) or np.any(r <= 0) or np.any(np.diff(f) <= 0)):
        raise ValueError("ESR needs increasing positive frequencies and one positive resistance per frequency")
    poles = [FosterBranch(kind, 1., v) for kind, values in (("RC", rc_hz), ("RL", rl_hz)) for v in values]
    if len(set(poles)) != len(poles):
        raise ValueError("repeat occurrences of the same cell and pole are redundant")
    if np.all(r == r[0]):
        return ESRFit(ESRLadder(r[0]), 0., 0.)
    # Use a representative resistance so the NNLS gradient is independent of the ohm scale.
    scale = np.median(r)
    log_f = np.log(f)[:, None]
    direction = np.array([1 if p.kind == "RL" else -1 for p in poles])
    def solve(log_poles):
        columns = expit(2*direction*(log_f-log_poles))
        weighted = np.column_stack((np.ones_like(f), columns))*(scale/r[:, None])
        coeff, _ = nnls(weighted, np.ones_like(r))
        return coeff*scale, weighted@coeff-1
    corners = np.array([p.corner_hz for p in poles])
    log_poles = np.log(corners)
    converged = None
    if refine and len(poles):
        fit = least_squares(lambda x: solve(x)[1], log_poles, xtol=1e-13, gtol=1e-13, ftol=1e-13,
                            bounds=(math.log(np.nextafter(0., 1.)), math.log(np.finfo(float).max)), max_nfev=200)
        log_poles = fit.x
        corners = np.exp(log_poles)
        converged = bool(fit.success)
    coeff, _ = solve(log_poles)
    # Each passive cell contributes at most R at any frequency. Removing all
    # coefficients below this floor changes ESR by at most 16 eps of min(data).
    floor = 16*np.finfo(float).eps*np.min(r)/max(1, len(poles))
    cells = tuple(FosterBranch(p.kind, a, hz) for a, p, hz in zip(coeff[1:], poles, corners) if a > floor)
    ladder = ESRLadder(coeff[0], cells)
    residual = ladder.impedance(f).real/r-1
    return ESRFit(ladder, float(np.sqrt(np.mean(residual**2))), float(np.max(np.abs(residual))), converged)


@circuit_macro
def add_esr_ladder(circuit, name, positive, negative, ladder):
    """Stamp consecutive passive Foster cells between two pins, in ohm, F and H."""
    parts = len(ladder.branches) + int(ladder.resistance > 0)
    if parts == 0:
        circuit.R(name, positive, negative, 0.)
        return
    pins = [positive, *[f"{name}.tap{k}" for k in range(1, parts)], negative]
    offset = int(ladder.resistance > 0)
    if offset:
        circuit.R(name, pins[0], pins[1], ladder.resistance)
    for k, b in enumerate(ladder.branches, 1):
        a, z = pins[k-1+offset:k+1+offset]
        prefix = f"{name}.cell{k}"
        circuit.R(prefix+".r", a, z, b.resistance)
        if b.kind == "RC":
            circuit.C(prefix+".c", a, z, 1/(2*math.pi*b.corner_hz*b.resistance))
        else:
            circuit.L(prefix+".l", a, z, b.resistance/(2*math.pi*b.corner_hz))
