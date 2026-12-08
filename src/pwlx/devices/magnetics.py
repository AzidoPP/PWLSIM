"""Reversible PWL magnetization and rate-independent coercive loss."""

from dataclasses import dataclass, field
import math

import numpy as np

from .assembly import circuit_macro
from .controls import Crossing, GateControls
from .monotone import MonotoneTable, sample_vector
from .tables import select_knots


MU0 = 4e-7*math.pi


@dataclass(frozen=True, eq=False)
class FluxCurve:
    """Monotone λ(i) in Wb·turn and A. Mirror a positive half-table, or use signed measurements."""

    current: np.ndarray
    linkage: np.ndarray
    _law: MonotoneTable = field(init=False, repr=False)

    def __post_init__(self):
        supplied = MonotoneTable(self.current, self.linkage)
        i, f = supplied.x, supplied.y
        law = MonotoneTable(np.r_[-i[:0:-1], i], np.r_[-f[:0:-1], f]) if i[0] == 0 else supplied
        object.__setattr__(self, "current", i)
        object.__setattr__(self, "linkage", f)
        object.__setattr__(self, "_law", law)

    @property
    def inductances(self):
        """Incremental inductance in H on each supplied interval."""
        return np.diff(self.linkage)/np.diff(self.current)

    def flux(self, current):
        return self._law.response(current)

    def current_at(self, linkage):
        return self._law.inverse(linkage)

    def energy(self, current):
        """Stored J, ∫i dλ, with zero reference at i=0."""
        return self._law.work(current)


def fit_bh(field, induction, *, turns, area, length, gap=0., segments=None):
    """Fit measured H (A/m), B (T) to a winding. Area is m², core length and gap are m.

    Equal core and gap areas, uniform fields and negligible fringing give
    Ni=length*H+gap*B/μ0 and λ=N*area*B. The fit minimizes squared linkage error
    integrated over current with measured endpoints retained.
    """
    if not all(math.isfinite(v) and v > 0 for v in (turns, area, length)) or not math.isfinite(gap) or gap < 0:
        raise ValueError("turns, area and core length must be positive and gap nonnegative")
    h = sample_vector(field, "field strength")
    b = sample_vector(induction, "flux density")
    if (h.shape != b.shape or not np.any((h == 0) & (b == 0)) or
            np.any(np.diff(h) <= 0) or np.any(np.diff(b) <= 0)):
        raise ValueError("reversible B-H data require increasing H and B and an explicit origin")
    data = FluxCurve((length*h+gap*b/MU0)/turns, turns*area*b)
    if segments is None:
        return data
    k = select_knots(data.current, data.linkage, segments)
    return FluxCurve(data.current[k], data.linkage[k])


def effective_permeability(mu_r, length, gap):
    """Relative permeability referred to core length, assuming equal areas and no fringing."""
    if not all(math.isfinite(x) for x in (mu_r, length, gap)) or min(mu_r, length) <= 0 or gap < 0:
        raise ValueError("relative permeability and core length must be positive and gap nonnegative")
    return 1/(1/mu_r + gap/length)


def _inductor_windows(curve):
    """Decompose positive differential L into a base plus active current intervals."""
    slopes = curve._law.slopes.copy()
    # Secants of rounded collinear data can differ by a few ulps. Group slopes
    # only within a 16-epsilon relative window, including the extrapolated slope.
    # Using the total flux/current increment preserves the group's overall linkage.
    order = np.argsort(slopes)
    sorted_l = slopes[order]
    di, df = np.diff(curve._law.x), np.diff(curve._law.y)
    first = 0
    while first < len(order):
        end = np.searchsorted(sorted_l, sorted_l[first]*(1+16*np.finfo(float).eps), side="right")
        indices = order[first:end]
        if len(indices) > 1:
            slopes[indices] = np.sum(df[indices])/np.sum(di[indices])
        first = end
    edges = np.r_[-np.inf, curve._law.x[1:-1], np.inf]
    levels = np.unique(slopes)
    windows = {}
    for low, high in zip(levels[:-1], levels[1:]):
        active = np.r_[False, slopes >= high, False]
        starts = np.flatnonzero(~active[:-1] & active[1:])
        stops = np.flatnonzero(active[:-1] & ~active[1:])
        for j, k in zip(starts, stops):
            bounds = (edges[j], edges[k])
            windows[bounds] = windows.get(bounds, 0.) + (high-low)
    return levels[0], windows


@dataclass(frozen=True)
class MagneticWinding:
    """Result expressions and gate controls for a two-terminal magnetic winding."""

    current: str
    voltage: dict
    controls: GateControls
    bias_energy: float


@circuit_macro
def add_saturating_inductor(circuit, name, positive, negative, curve, *, i0=0., direction_at_knee=0):
    """Stamp the exact reversible λ(i) law with series inductors and bypass switches.

    At an initial knee, direction_at_knee is the sign of the first applied winding
    voltage. A zero selects the adjacent unswitched (active-inductor) side.
    The base inductor carries port current. Bypassed inductors retain boundary current.
    """
    if not isinstance(curve, FluxCurve) or not math.isfinite(i0) or direction_at_knee not in (-1, 0, 1):
        raise ValueError("supply a FluxCurve, finite current and initial direction -1, 0 or 1")
    base, windows = _inductor_windows(curve)
    entries = list(windows.items())
    nodes = [positive, *[f"{name}.tap{k}" for k in range(len(entries))], negative]
    circuit.L(name, nodes[0], nodes[1], base, i0=i0)
    voltage = {name+".v": 1.}
    initial, crossings, bias = {}, [], 0.
    for k, ((a, b), increment) in enumerate(entries, 1):
        cell, gate = f"{name}.cell{k}", f"{name}.bypass{k}"
        circuit.L(cell, nodes[k], nodes[k+1], increment, i0=float(np.clip(i0, a, b)))
        circuit.SW(gate, nodes[k], nodes[k+1], 0., math.inf, gate)
        voltage[cell+".v"] = 1.
        bias += increment*float(np.clip(0., a, b))**2/2
        initial[gate] = int(i0 < a or i0 > b or (i0 == a and direction_at_knee < 0)
                            or (i0 == b and direction_at_knee > 0))
        for end, boundary, upward in (("lo", a, 0), ("hi", b, 1)):
            if math.isfinite(boundary):
                for suffix, direction, value in (("up", 1, upward), ("down", -1, 1-upward)):
                    crossings.append(Crossing(f"{gate}.{end}.{suffix}", name+".i", boundary, direction, gate, value))
    return MagneticWinding(name+".i", voltage, GateControls(initial, tuple(crossings)), bias)


@dataclass(frozen=True)
class CoerciveLoop:
    """Constant horizontal half-width (A) of the i–λ loop at fixed linkage."""

    current: float

    def __post_init__(self):
        if not math.isfinite(self.current) or self.current < 0:
            raise ValueError("coercive current must be finite and nonnegative")

    @classmethod
    def from_cycle_loss(cls, joules, linkage_low, linkage_high):
        span = linkage_high-linkage_low
        if not math.isfinite(span) or span <= 0:
            raise ValueError("the reference cycle requires a finite positive linkage excursion")
        return cls(joules/(2*span))


@circuit_macro
def add_hysteresis(circuit, name, positive, negative, loop):
    """Parallel coercive branch. Return the name whose absorbed energy is the loop loss.

    A full-wave ideal bridge feeds a constant current sink. Terminal current is
    Ic*sign(v) for nonzero v, with any current in [-Ic,Ic] possible at rest.
    """
    if not isinstance(loop, CoerciveLoop):
        raise TypeError("loop must be a CoerciveLoop")
    if loop.current == 0:
        return None
    high, low = name+".dc_pos", name+".dc_neg"
    for k, (a, b) in enumerate(((positive, high), (negative, high), (low, positive), (low, negative)), 1):
        circuit.D(f"{name}.d{k}", a, b, 0., 0., math.inf)
    circuit.I(name, high, low, loop.current)
    return name
