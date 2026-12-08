"""Check scheduled and comparator assignments against recorded right-hand gate states."""

import numpy as np


def verify_gate_trace(start, ends, states, assignments, tolerance):
    """Apply simultaneous state-triggered, scheduled and delayed assignments in engine order."""
    if not len(start):
        return
    ends = np.asarray(ends)
    period = ends[-1]
    events = [(t, -1, -1, 0) for t in (0., *ends[:-1])]
    events.extend(row for row in assignments if 0 <= row[0] < period-tolerance)
    events.sort(key=lambda row: row[0])
    gate = np.array(start, copy=True)
    cursor = 0
    while cursor < len(events):
        left = cursor
        t = events[cursor][0]
        while cursor < len(events) and events[cursor][0]-t <= tolerance:
            cursor += 1
        for _, priority, index, value in sorted(events[left:cursor], key=lambda row: row[1]):
            if priority >= 0:
                gate[index] = value
        interval = min(len(ends)-1, np.searchsorted(ends, t+tolerance, side="right"))
        if not np.array_equal(gate, states[interval]):
            raise ValueError(f"current gate/trigger timing disagrees with the recorded orbit at {t:.9g} s")
