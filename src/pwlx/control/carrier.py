"""Periodic piecewise-linear voltage carriers with a finite return stroke in each idle bank."""
from dataclasses import dataclass
import math

from .signals import linear, positive, voltage


@dataclass(frozen=True)
class Carrier:
    """Voltage readout, gate schedule and a continuous rising clock guard at phase+kT."""
    signal: dict
    gates: dict
    clock: dict


def check_gate_names(name, gates):
    if {name+".a", name+".b"}.intersection(gates):
        raise ValueError("a power gate shares a carrier-bank gate name")


def ramp_source(ckt, name, period, *, low=0.0, high=1.0, shape="rising", phase=0.0):
    """High-impedance output at name+'.out', referenced to ground. Phase is in seconds.

    Two capacitors serve alternate half periods. Each resets against a diode while
    the other supplies the output. Carrier state initial values match the phase at
    time zero. Shapes are rising sawtooth, falling sawtooth and symmetric triangle.
    """
    t = positive(period, "period")
    if not (math.isfinite(low) and math.isfinite(high) and high > low and math.isfinite(phase)):
        raise ValueError("finite phase and ordered finite voltage rails required")
    mid = low + 0.5*(high-low)
    if shape == "rising":
        spans = ((low, mid), (mid, high))
    elif shape == "falling":
        spans = ((high, mid), (mid, low))
    elif shape == "triangle":
        spans = ((low, high), (high, low))
    else:
        raise ValueError("shape must be rising, falling or triangle")
    a, b = name + ".a", name + ".b"
    suffixes = ("bias", "C", "charge", "return", "discharge", "bypass", "zero", "select")
    for cell in (a, b):
        for suffix in suffixes:
            element = cell+"."+suffix
            if element in ckt:
                raise ValueError(f"carrier element {element!r} already exists")
    gates = {a: [(phase, phase + t/2)], b: [(phase + t/2, phase + t)]}
    for j, (start, end) in enumerate(spans):
        active, reset = ((a, b), (b, a))[j]
        cell = active
        base, tip, sink = cell + ".base", cell + ".tip", cell + ".sink"
        p, n = (tip, base) if end > start else (base, tip)
        amplitude = abs(end - start)
        frac = (-phase/t - j/2) % 1.0
        v0 = amplitude * (2*frac if frac < 0.5 else max(0.0, 3 - 4*frac))
        ckt.V(cell + ".bias", base, "0", start)
        ckt.C(cell + ".C", p, n, t, v0=v0)
        ckt.I(cell + ".charge", n, p, 2*amplitude)
        ckt.I(cell + ".return", sink, n, 6*amplitude)
        ckt.SW(cell + ".discharge", sink, p, 0, math.inf, reset)
        ckt.SW(cell + ".bypass", sink, n, 0, math.inf, active)
        ckt.D(cell + ".zero", n, p, 0, 0, math.inf)
        ckt.SW(cell + ".select", tip, name + ".out", 0, math.inf, active)
    # The first bank leaves its zero clamp at phase+kT. At the root this
    # expression has no cancellation between nonzero terminal voltages.
    clock = linear((1/abs(spans[0][1]-spans[0][0]), a + ".C.v"))
    return Carrier(voltage(name + ".out"), gates, clock)
