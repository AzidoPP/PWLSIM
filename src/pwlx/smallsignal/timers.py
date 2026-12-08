"""Linear memory for fixed gate delays in a periodic event sequence."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Timer:
    names: tuple
    fire: int
    apply: int
    first: int
    depth: int
    targets: tuple

    @property
    def last(self):
        return self.first + self.depth - 1

    def capture(self, jx, ju, n, time_x, time_u):
        """Store this crossing and age its predecessors by one carrier recurrence."""
        jx[self.first:self.last+1] = 0.
        jx[self.first, :n] = time_x
        ju[self.first] = time_u
        stages = np.arange(self.first, self.last)
        jx[stages+1, stages] = 1.


def timer_plan(ends, firings, electrical_states, pending, tolerance):
    """Pair each repeated firing with its delayed action and identify observable timers at zero.

    A shared guard and delay displace all their target gates together. Each group has
    one time coordinate, including when the engine stores separate pending gate actions.
    """
    ends = np.asarray(ends)
    period = ends[-1]
    size = electrical_states
    capture = [[] for _ in ends]
    actions = [[] for _ in ends]
    active = []
    grouped = {}
    for index, name, delay, gate, value, signature in firings:
        grouped.setdefault((index, delay, signature), []).append((name, gate, value))
    for (index, delay, _), entries in grouped.items():
        fire = ends[index] % period
        age = delay/period
        if abs(age-round(age))*period <= tolerance:
            raise ValueError("delayed action coincides with its own recurring trigger")
        due = (fire+delay) % period
        if min(due, period-due) <= tolerance:
            due = period
        action = int(np.argmin(abs(ends-due)))
        if abs(ends[action]-due) > tolerance:
            raise ValueError("recorded orbit has no boundary at the delayed action time")
        depth = int(np.floor(age)) + 1
        names = tuple(name for name, _, _ in entries)
        targets = tuple((gate, value) for _, gate, value in entries)
        timer = Timer(names, index, action, size, depth, targets)
        capture[index].append(timer)
        actions[action].append(timer)
        # At the right-hand strobe an origin firing is the newest captured occurrence.
        most_recent = fire-period if fire > 0 else 0.
        for offset in range(depth):
            remaining = most_recent + delay - offset*period
            if remaining > tolerance:
                active.extend((remaining, gate, value, size+offset) for gate, value in targets)
        size += depth
    pending_slots = {}
    for i, (t, gate, value) in enumerate(pending):
        match = next((j for j, a in enumerate(active)
                      if abs(a[0]-t) <= tolerance and a[1:3] == (gate, value)), None)
        if match is None:
            raise ValueError("delayed-action history disagrees with the pending timers at the clock")
        slot = active.pop(match)[3]
        pending_slots.setdefault(slot, []).append(i)
    if active:
        raise ValueError("delayed-action history disagrees with the pending timers at the clock")
    keep = np.array([*range(electrical_states), *pending_slots], dtype=int)
    return size, capture, actions, keep, tuple(tuple(group) for group in pending_slots.values())
