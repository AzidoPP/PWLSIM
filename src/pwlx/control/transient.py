"""Piecewise-constant source and load steps with full public transient restart state."""
import math

from pwlx.analysis._common import restored


def transient_steps(sim, intervals, *, start=None, nsamp=64):
    """Run (absolute stop time [s], {V/I/R element: new value}) intervals in order.

    With a driven orbit as start, begin at its recorded clock origin. A transient
    start continues at its end. Each dictionary takes effect at the interval's left
    boundary. Return one Result per interval and leave the circuit at its last values.
    If a run fails, restore the supplied element values.
    """
    state = None if start is None else start.end_state if start.kind == "transient" else start.start_state
    spans = [(float(stop), dict(changes)) for stop, changes in intervals]
    previous, stepped = 0.0 if state is None else state.t, set()
    for stop, changes in spans:
        if not math.isfinite(stop) or stop <= previous:
            raise ValueError("interval end times must be finite and strictly increasing")
        previous = stop
        for name, value in changes.items():
            el = sim.ckt[name]
            if el.kind not in ("V", "I", "R") or not math.isfinite(value) or (el.kind == "R" and value < 0):
                raise ValueError(f"invalid source or load step for {name!r}")
            stepped.add(name)
    out = []
    with restored(sim.ckt, stepped, only_on_error=True):
        for stop, changes in spans:
            for name, value in changes.items():
                sim.ckt.set(name, value)
            out.append(sim.transient(stop, start=state, nsamp=nsamp))
            state = out[-1].end_state
    return out
