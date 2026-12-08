"""Rate-independent PWL magnetic minor loops from current-limited inductor cells."""

from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import nnls

from .assembly import circuit_macro
from .controls import Crossing, GateControls
from .magnetics import MU0, CoerciveLoop, FluxCurve, add_hysteresis
from .monotone import sample_vector
from .tables import select_knots


@dataclass(frozen=True)
class MajorLoopFit:
    """Reversible centreline, coercive half-width and full-cycle fit errors in A."""
    curve: FluxCurve
    coercive: CoerciveLoop
    zero_induction: float
    turns_area: float
    cycle_joules: float
    rms_current_error: float
    max_current_error: float

    def relative_linkage(self, induction):
        """Map absolute measured B in T to the winding's Wb·turn coordinate."""
        return self.turns_area*(np.asarray(induction)-self.zero_induction)


def fit_major_loop(induction, ascending_h, descending_h, *, turns, area, length, gap=0., segments=None):
    """Fit two measured H(B) branches and preserve their exact PWL loop area.

    B in T, H in A/m, geometry in SI. Branches share an increasing B grid.
    Average H at each B defines the reversible winding; its zero-current linkage
    is the energy origin. A constant coercive offset fits the integrated branch
    separation. Report the remaining branch-current shape error over both sweeps.
    """
    b, up, down = (sample_vector(x, name) for x, name in
                   ((induction,"B"),(ascending_h,"ascending H"),(descending_h,"descending H")))
    if b.shape != up.shape or b.shape != down.shape or np.any(np.diff(b) <= 0):
        raise ValueError("both H branches must share a strictly increasing induction grid")
    if not all(math.isfinite(v) and v > 0 for v in (turns, area, length)) or not math.isfinite(gap) or gap < 0:
        raise ValueError("turns, area and core length must be positive and gap nonnegative")
    centre = (length*(up/2+down/2)+gap*b/MU0)/turns
    if np.any(np.diff(centre) <= 0) or not centre[0] < 0 < centre[-1]:
        raise ValueError("the reversible winding current must increase and bracket zero")
    b_zero = np.interp(0., centre, b)
    grid = np.union1d(b, [b_zero])
    neutral = np.interp(grid, b, centre)
    neutral[grid == b_zero] = 0.
    scale = turns*area
    linkage = scale*(grid-b_zero)
    curve = FluxCurve(neutral, linkage)
    if segments is not None:
        selected = select_knots(neutral, linkage, segments)
        curve = FluxCurve(neutral[selected], linkage[selected])
    span = b[-1]-b[0]
    work = float(area*length*np.trapz(up-down,b))
    loop = CoerciveLoop.from_cycle_loss(work, 0., scale*span)
    predicted = curve.current_at(linkage)
    total_sq, maximum = 0., 0.
    for branch, offset in ((up,loop.current), (down,-loop.current)):
        measured = (length*np.interp(grid,b,branch)+gap*grid/MU0)/turns
        residual = predicted+offset-measured
        a, z = residual[:-1], residual[1:]
        total_sq += np.dot(np.diff(grid), a*a+a*z+z*z)/3
        maximum = max(maximum, np.max(np.abs(residual)))
    return MajorLoopFit(curve, loop, float(b_zero), scale, work, math.sqrt(total_sq/(2*span)), float(maximum))


@dataclass(frozen=True)
class StopCell:
    """Magnetic stop operator. The elastic range is L*Ilimit in Wb·turn."""

    elastic_linkage: float
    current_limit: float

    def __post_init__(self):
        if (not math.isfinite(self.elastic_linkage) or self.elastic_linkage < 0 or
                not math.isfinite(self.current_limit) or self.current_limit <= 0):
            raise ValueError("elastic linkage must be nonnegative and current limit positive")

    @property
    def inductance(self):
        return self.elastic_linkage/self.current_limit

    def cycle_loss(self, linkage_peak):
        """J per settled symmetric cycle about a fixed mean linkage."""
        return 4*self.current_limit*np.maximum(0., np.asarray(linkage_peak)-self.elastic_linkage)


@dataclass(frozen=True)
class StopLoop:
    """Parallel combination of magnetic stop cells. Branch currents add at the port."""

    cells: tuple

    def __post_init__(self):
        cells = tuple(self.cells)
        if not all(isinstance(cell, StopCell) for cell in cells):
            raise TypeError("a stop loop requires StopCell instances")
        object.__setattr__(self, "cells", cells)

    def cycle_loss(self, linkage_peak):
        a = np.asarray(linkage_peak)
        if not np.all(np.isfinite(a)) or np.any(a < 0):
            raise ValueError("cycle amplitude must be finite and nonnegative")
        return sum((cell.cycle_loss(a) for cell in self.cells), start=np.zeros_like(a, dtype=float))

    def state_after(self, linkage_history, initial=None):
        """A per cell after monotone legs between supplied linkage extrema in Wb·turn.

        The initial state is at the first coordinate. A zero-elastic-range cell has
        no stored current state and uses a zero placeholder.
        """
        f = np.asarray(linkage_history, dtype=float)
        if f.ndim != 1 or not len(f) or not np.all(np.isfinite(f)):
            raise ValueError("supply a finite sequence of flux linkage coordinates")
        state = self.initial_state(initial)
        for k, cell in enumerate(self.cells):
            if cell.elastic_linkage:
                for step in np.diff(f):
                    state[k] = np.clip(state[k]+step/cell.inductance, -cell.current_limit, cell.current_limit)
        return state

    def initial_state(self, currents):
        i = np.zeros(len(self.cells)) if currents is None else np.array(currents, dtype=float, copy=True)
        limits = np.array([c.current_limit if c.elastic_linkage else 0. for c in self.cells])
        if i.shape != limits.shape or not np.all(np.isfinite(i)) or np.any(np.abs(i) > limits):
            raise ValueError("specify one initial current within each cell's limits")
        return i


@dataclass(frozen=True)
class LoopFit:
    loop: StopLoop
    rms_relative: float
    max_relative: float


def fit_loop_loss(linkage_peak, energy_per_cycle, *, elastic_linkages):
    """Fit positive measured J/cycle against Wb·turn amplitude at fixed elastic ranges.

    Minimize squared fractional loss error by nonnegative least squares. A zero
    elastic range represents the constant coercive offset.
    """
    a, e, u = (np.asarray(x, dtype=float) for x in (linkage_peak, energy_per_cycle, elastic_linkages))
    if (a.ndim != 1 or u.ndim != 1 or e.shape != a.shape or not len(a) or not len(u)
            or not all(np.all(np.isfinite(v)) for v in (a, e, u)) or np.any(a <= 0) or np.any(e <= 0)
            or np.any(u < 0) or np.any(u >= np.max(a)) or np.any(np.diff(u) <= 0)):
        raise ValueError("supply positive measured amplitudes and losses and distinct increasing observable ranges")
    basis = 4*np.maximum(a[:, None]-u, 0.)
    scale = np.median(e/a)
    weights, _ = nnls(basis*(scale/e[:, None]), np.ones_like(a))
    cells = tuple(StopCell(x, scale*w) for x, w in zip(u, weights) if w > 0)
    model = StopLoop(cells)
    residual = model.cycle_loss(a)/e-1
    return LoopFit(model, float(np.sqrt(np.mean(residual**2))), float(np.max(np.abs(residual))))


@dataclass(frozen=True)
class MagneticLoss:
    controls: GateControls
    sources: tuple

    def joules(self, result):
        """Absorbed work of the cell sinks, excluding reversible inductor energy."""
        return math.fsum(result.energy(n) for n in self.sources)


@circuit_macro
def add_stop_loop(circuit, name, positive, negative, loop, *, currents=None):
    """Stamp parallel cells across a winding. Each clamp uses only SW, D, I and L.

    One current source and opposing diode set each current limit. A shunt holds
    that half of the limiter at zero voltage until its first boundary encounter.
    This supplies a consistent cold topology for every admissible initial state.
    """
    if not isinstance(loop, StopLoop):
        raise TypeError("loop must be a StopLoop")
    state = loop.initial_state(currents)
    gates, crossings, sources = {}, [], []
    for k, (cell, i0) in enumerate(zip(loop.cells, state), 1):
        label = f"{name}.cell{k}"
        limit = cell.current_limit
        if cell.elastic_linkage == 0:
            sources.append(add_hysteresis(circuit, label, positive, negative, CoerciveLoop(limit)))
            continue
        x, mid = label+".limit", label+".mid"
        circuit.L(label, positive, x, cell.inductance, i0=i0)
        for suffix, a, b, direction in (("pos", x, mid, 1), ("neg", negative, mid, -1)):
            part = label+"."+suffix
            circuit.I(part, a, b, limit)
            circuit.D(part+".d", b, a, 0., 0., math.inf)
            gate = part+".shunt"
            circuit.SW(gate, a, b, 0., math.inf, gate)
            gates[gate] = int(direction*i0 < limit)
            crossings.append(Crossing(part+".release", label+".i", direction*limit, direction, gate, 0))
            sources.append(part)
    return MagneticLoss(GateControls(gates, tuple(crossings)), tuple(sources))
