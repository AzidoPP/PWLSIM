"""Parameterized circuit construction, discrete event labels and public result measures."""
import numpy as np
import pwlsim as P


class SingularOrbit(ValueError):
    """The fixed point has no numerically unique tangent."""


def event_signature(result):
    """Post-edge initial mode, ordered interior event labels, and final mode.

    Event times are free to move. A period-end gate edge belongs to the next period.
    """
    events = tuple((e["kind"], tuple(map(tuple, e["changes"])), tuple(map(tuple, e["triggered"])))
                   for e in result.events if e["t"] > result.t0)
    return tuple(result.key0), events, tuple(result.key1)


def warm_start(result):
    """The start of a solve of a neighbouring circuit from an orbit: steady_state(**warm_start(orbit))."""
    return dict(start=result.start_state)


class PeriodicModel:
    """build(named_values) produces a Simulator (its own `precision=` statement). Each named measure maps Result to one
    scalar."""

    def __init__(self, parameters, build, measures, *, tol=1e-11, nsamp=16):
        self.parameters = parameters
        self.build = build
        self.measures = dict(measures)
        self.tol = float(tol)
        self.nsamp = int(nsamp)
        if not self.measures or not np.isfinite(self.tol) or self.tol <= 0 or self.nsamp < 1:
            raise ValueError("supply measures, a positive shooting tolerance and sample count")

    def simulator(self, values):
        return self.build(self.parameters.named(values))

    def solve(self, values=None, warm=None):
        sim = self.simulator(values)
        result = sim.steady_state(tol=self.tol, nsamp=self.nsamp, **(warm or {}))
        if not result.info["complementarity"]["ok"]:
            raise P.ConvergenceError("periodic orbit fails the diode complementarity audit")
        return result

    def measure(self, result):
        y = np.asarray([measure(result) for measure in self.measures.values()])
        if y.shape != (len(self.measures),) or y.dtype.kind not in "fciu" or not np.all(np.isfinite(y)):
            raise ValueError("each measure must return one finite real or complex scalar")
        return y


def state_at_phase(result, phase):
    """State vector at fixed normalized clock phase, including changes in the period."""
    if not 0 <= phase <= 1:
        raise ValueError("phase must lie in [0, 1]")
    if phase == 0:
        return result.x0.copy()
    if phase == 1:
        return result.x1.copy()
    if result.start_state is not None:
        start = {"start": result.start_state}
    elif result.sim.triggers:
        raise ValueError("this transient lacks its initial pending-action and re-arm history")
    else:
        start = {"t0": result.t0, "x0": result.x0, "key0": result.key0, "gv0": result.gv0}
    raw = result.sim.transient(result.t0 + result.span*phase, record=False, **start)
    return raw["x"]
