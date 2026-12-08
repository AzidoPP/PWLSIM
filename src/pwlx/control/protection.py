"""Fault retry and sampled burst enable, as core cards (see guarded.py for the form)."""
import math

from .signals import linear, positive


def hiccup(ckt, name, fault, retry_time, *, trips=1, healthy=None):
    """Enable bit `name`: 0 for retry_time after the trips-th consecutive fault, 1 otherwise.

    Rising edges of the bit `fault` are counted modulo trips (counter `name.count`, cleared while the bit
    `healthy` is high); the fault edge that wraps the count to 0 starts the inhibit one-shot `name.inhibit`
    (`name.trip` = fault and count 0).  A fault edge during the inhibit time is counted too (with the switch off
    there is normally none).
    """
    positive(retry_time, "retry_time")
    if isinstance(trips, bool) or not isinstance(trips, int) or trips < 1:
        raise ValueError("trips must be a positive integer")
    count, inhibit = name + ".count", name + ".inhibit"
    bits = max(1, math.ceil(math.log2(trips)))
    ckt.Counter(count, fault, bits, modulus=trips, reset=healthy)
    ckt.Logic(name + ".zero", "nor", [f"{count}.b{k}" for k in range(bits)])
    ckt.Logic(name + ".trip", "and", [fault, name + ".zero"])
    ckt.OneShot(inhibit, name + ".trip", retry_time)
    ckt.Logic(name, "not", [inhibit])
    return dict(enable=name, count=count, inhibit=inhibit, trip=name + ".trip")


def burst_enable(ckt, name, signal, lower, upper, clock, *, init=0):
    """Sampled burst hysteresis, bit `name`: at each edge of the bit `clock` the signal (an expression) sampled
    at the left limit enables the burst below `lower` and inhibits it above `upper`; between them the bit holds.

    Comparators `name.low` (signal below lower) and `name.high` (signal above upper) are the set and reset inputs
    of an SR flip-flop clocked by `clock` (data read at the left limit of the edge).
    """
    if not (math.isfinite(lower) and math.isfinite(upper) and lower <= upper):
        raise ValueError("burst limits must be finite and ordered")
    ckt.Comparator(name + ".low", float(lower), linear((1, signal)))
    ckt.Comparator(name + ".high", linear((1, signal)), float(upper), init=1)
    ckt.FlipFlop(name, "sr", clock, s=name + ".low", r=name + ".high", init=init)
    return dict(enable=name, low=name + ".low", high=name + ".high")
