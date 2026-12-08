"""Exact grid selection for external simulators with one LIN/DEC sweep per deck."""
import math
from decimal import Decimal
from fractions import Fraction
from functools import reduce
from dataclasses import replace

from .grids import frequency_span
from .syntax import ExportError


def target_grid(analysis, target):
    a = analysis
    lo, hi = frequency_span(a.mode, a.values, a.pos, ExportError)
    if a.mode != "list" and lo != hi:
        if hi < lo:
            raise ExportError(a.pos, f"{target} requires ascending sweep endpoints")
        return a.mode.upper(), int(a.values[0]), lo, hi
    values = sorted(set(a.values if a.mode == "list" else [lo]))
    if len(values) == 1:
        # SIMPLIS requires two distinct LIN endpoints. The first is the requested point.
        return ("LIN", 2, values[0], values[0]*1.001) if target == "SIMPLIS" else ("LIN", 1, values[0], values[0])
    ratios = [Fraction(Decimal(str(v))) for v in values]
    den = math.lcm(*(r.denominator for r in ratios))
    ticks = [int(r*den) for r in ratios]
    step = reduce(math.gcd, (t-ticks[0] for t in ticks[1:]))
    count = (ticks[-1]-ticks[0])//step+1
    if count > 4096:
        raise ExportError(a.pos, f"{target} LIST needs separate decks; use write_frequency_decks")
    if target=="ngspice":
        # ngspice's endpoint test can omit the last of two noninteger points.
        # An extra interval puts every requested point inside the sweep.
        stop=float(ratios[-1]+Fraction(step,den))
        if math.isfinite(stop):
            return "LIN",count+1,values[0],stop
    return "LIN", count, values[0], values[-1]


def write_frequency_decks(deck, writer):
    """Yield (requested Hz, deck text) in original order, including repeated frequencies."""
    a = deck.analysis
    if a is None or a.kind != "ac" or a.mode != "list":
        raise ExportError(deck.pos, "frequency deck sets require .ac LIST")
    for frequency in a.values:
        single = replace(a, values=(frequency,))
        yield frequency, writer(replace(deck, analysis=single))
