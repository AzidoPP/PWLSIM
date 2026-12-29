"""Scheduled gate states with the engine's modulo and simultaneous-edge conventions."""
import math

from pwlsim.netlist import edge_band


def normal_gate(timing, period):
    """Return 0, 1 or disjoint on-intervals clipped to [0,T]."""
    if isinstance(timing, int):
        return timing
    eps = edge_band(period)

    def phase(x):
        t = x - math.floor(x / period) * period
        return 0. if t <= eps or t >= period-eps else t

    spans = []
    for a, b in timing:
        width = b - a
        if width >= period - eps:
            return 1
        if width <= eps:
            continue
        x, y = phase(a), phase(b)
        if x < y:
            spans.append((x, y))
        else:
            spans.append((x, period))
            if y:
                spans.append((0., y))
    merged = []
    for x, y in sorted(spans):
        if merged and x <= merged[-1][1] + eps:
            merged[-1] = (merged[-1][0], max(y, merged[-1][1]))
        else:
            merged.append((x, y))
    if not merged:
        return 0
    if len(merged) > 1 and merged[0][0] == 0. and merged[-1][1] == period:
        merged[-1] = (phase(merged[-1][0] - period), period)
    return 1 if merged == [(0., period)] else merged


def gate_changes(gates, period):
    """Return the right-limit state at zero and simultaneous changes strictly inside one period."""
    first, raw = {}, []
    for name, schedule in gates.items():
        spans = normal_gate(schedule, period)
        if isinstance(spans, int):
            first[name] = spans
            continue
        first[name] = int(spans[0][0] == 0.)
        for a, b in spans:
            if a > 0:
                raw.append((a, 1, name))
            if b < period:
                raw.append((b, 0, name))
    groups = []
    for t, value, name in sorted(raw):
        if not groups or t - groups[-1][0] > edge_band(period):
            groups.append((t, []))
        groups[-1][1].append((value, name))
    return first, [(t, {name: val for val, name in sorted(changes)}) for t, changes in groups]


def gate_intervals(gates, period):
    """Reconstruct the on-intervals after cross-gate edge snapping."""
    first, changes = gate_changes(gates, period)
    starts = {n: 0. if v else None for n, v in first.items()}
    intervals = {n: [] for n in first}
    for t, edges in changes:
        for n, v in edges.items():
            if v and starts[n] is None:
                starts[n] = t
            elif not v and starts[n] is not None:
                intervals[n].append((starts[n], t))
                starts[n] = None
    for n, start in starts.items():
        if start is not None:
            intervals[n].append((start, period))
        intervals[n] = normal_gate(intervals[n], period)
    return intervals


def fixed_states(deck, error):
    """Switch and diode configuration used by a fixed-bias phasor analysis."""
    schedules = deck.gates
    if deck.period and any(not isinstance(v, int) for v in schedules.values()):
        schedules = gate_intervals(schedules, deck.period)
    states = {}
    for d in deck.elements:
        if d.kind in ("s", "w", "d"):
            p = dict(d.params)
            value = schedules.get(d.refs[0], 0) if d.form == "gate" else int(p.get("init", 0))
            if not isinstance(value, int):
                raise error(d.pos, f"{d.name}: AC requires a fixed switch configuration")
            states[d.name] = value
    return states
