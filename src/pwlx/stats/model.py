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
    """Small, detached warm start at clock phase zero for a neighbouring circuit."""
    kw = dict(x0=result.x0.copy(), key0=tuple(result.key_start))
    if result.sim.triggers:
        kw.update(gv0=dict(result.info["gv0"]), pending0=list(result.info["pending"]),
                  suppress0=list(result.info["suppress"]))
    return kw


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
    start = {}
    if result.sim.triggers:
        if result.kind == "steady_state":
            start = {"gv0": result.info["gv0"], "pending0": result.info["pending"],
                     "suppress0": result.info["suppress"]}
        elif "pwlx_start" in result.info:
            start = result.info["pwlx_start"]
        else:
            raise ValueError("this transient lacks its initial pending-action and re-arm history")
    raw = result.sim.transient(result.t0 + result.span*phase, t0=result.t0, x0=result.x0,
                               key0=result.key_start if result.kind == "steady_state" else
                               result.info.get("pwlx_key", result.key0), record=False, **start)
    return raw["x"]
