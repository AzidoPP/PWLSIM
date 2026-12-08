"""Piecewise-constant source and load steps with full public transient restart state."""
import math


def transient_steps(sim, intervals, *, start=None, nsamp=64):
    """Run (absolute stop time [s], {V/I/R element: new value}) intervals in order.

    With a driven orbit as start, begin at its recorded clock origin. A transient
    start continues at its end. Each dictionary takes effect at the interval's left
    boundary. Return one Result per interval and leave the circuit at its last values.
    If a run fails, restore the supplied element values.
    """
    if start is None:
        t, state = 0.0, {}
    elif hasattr(start, "final_gv"):
        t = start.t1
        state = dict(x0=start.x1, key0=start.final_key, gv0=start.final_gv,
                     pending0=start.final_pending, suppress0=start.final_suppress)
    else:
        t = start.t0
        state = dict(x0=start.x0, key0=start.key0, gv0=start.info["gv0"],
                     pending0=start.info["pending"], suppress0=start.info["suppress"])
    spans = [(float(stop), dict(changes)) for stop, changes in intervals]
    previous, original = t, {}
    for stop, changes in spans:
        if not math.isfinite(stop) or stop <= previous:
            raise ValueError("interval end times must be finite and strictly increasing")
        previous = stop
        for name, value in changes.items():
            el = sim.ckt[name]
            if el.kind not in ("V", "I", "R") or not math.isfinite(value) or (el.kind == "R" and value < 0):
                raise ValueError(f"invalid source or load step for {name!r}")
            original[name] = el.val
    out = []
    try:
        for stop, changes in spans:
            for name, value in changes.items():
                sim.ckt.set(name, value)
            r = sim.transient(stop, t0=t, nsamp=nsamp, **state)
            out.append(r)
            t = stop
            state = dict(x0=r.x1, key0=r.final_key, gv0=r.final_gv,
                         pending0=r.final_pending, suppress0=r.final_suppress)
    except Exception:
        for name, value in original.items():
            sim.ckt.set(name, value)
        raise
    return out
