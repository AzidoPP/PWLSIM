"""The scheduled changes of one run (C++ schedule.hpp)."""
import bisect
import collections

# a gate write at the time t; gradient: d t / d (the columns of the run's sensitivity), None where it is not known
PendingAction = collections.namedtuple('PendingAction', 't gate value gradient')


class Schedule:
    """What a run has ahead of it: the gate edges of the period schedule and the clocks, the delayed actions still to come
    and the events of the time-varying sources.  A change is due at an instant t when it lies at most width (the timing
    tolerance) after it, so that a delayed write a rounding step after a clock edge acts at the edge's instant.

    edges: [(t, [(gate, value), ...])] in time order; source: the cursor of the source events or None; end: that of the
    run; own_end: the changes from there on are the start of the next run; pending: the actions (PendingAction) in the order
    of their times, those of one time in the order they were added; log: (fired, due) of every delayed action."""
    __slots__ = ('edges', 'next_edge', 'source', 'width', 'end', 'own_end', 'pending', 'log', '_withdrawn')

    def __init__(self, edges=(), width=0.0, end=0.0, own_end=0.0, source=None):
        self.edges, self.next_edge, self.source = edges, 0, source
        self.width, self.end, self.own_end = width, end, own_end
        self.pending, self.log = [], []
        self._withdrawn = []            # (t, action) of the actions cancelled at the instant t (cancel)

    def next_stop(self, t):
        """where the interval that starts at t ends: the next change, or the end of the run.  A source event within width
        before a gate change is applied at the change; the end of a run is no change: an event before it ends the interval"""
        stop = self.end
        if self.next_edge < len(self.edges):
            stop = min(stop, self.edges[self.next_edge][0])
        if self.pending and self.pending[0].t < min(stop, self.own_end):
            stop = max(self.pending[0].t, t)
        if self.source is not None:
            event = self.source.next_time
            if event < min(stop, self.own_end) and (stop == self.end or event < stop - self.width):
                stop = max(event, t)
        return stop

    # ------------------------------------------------------------------ due changes
    def edge_due(self, t):
        return self.next_edge < len(self.edges) and self.edges[self.next_edge][0] <= t + self.width

    def gates_due(self, t):
        return self.edge_due(t) or bool(self.pending) and self.pending[0].t <= t + self.width

    def source_due(self, t):
        return self.source is not None and self.source.next_time <= t + self.width

    def take_gates(self, t, gv, fixed):
        """apply the edges and the actions due at t to the gates gv; returns the writes [(gate, value, time gradient)], an
        edge with the gradient `fixed` of a fixed time"""
        writes = []
        while self.edge_due(t):
            for gate, value in self.edges[self.next_edge][1]:
                gv[gate] = value
                writes.append((gate, value, fixed))
            self.next_edge += 1
        return writes + self.take_actions(t, gv)

    def take_actions(self, t, gv):
        """the actions due at t alone, as take_gates"""
        writes = []
        while self.pending and self.pending[0].t <= t + self.width:
            _, gate, value, gradient = self.pending.pop(0)
            gv[gate] = value
            writes.append((gate, value, gradient))
        return writes

    def preview_gates(self, t, gv):
        """the gates after the edges and actions due at t, which stay ahead"""
        after = self.copy()
        gates = gv.copy()
        after.take_gates(t, gates, None)
        return gates

    # ------------------------------------------------------------------ delayed actions
    def insert(self, action):
        bisect.insort_right(self.pending, action, key=lambda p: p.t)

    def add(self, t, delay, gate, value, gradient):
        """a write of value to gate the delay after t, fired at a time with this gradient"""
        self.insert(PendingAction(t + delay, gate, int(value), None if gradient is None else gradient.copy()))
        self.log.append((t, t + delay))

    def waits(self, gate, value=None):
        """whether an action on gate (one that writes value) is still to come"""
        return any(p.gate == gate and value in (None, p.value) for p in self.pending)

    def final_value(self, gate, gv):
        """the value the actions still to come leave on gate"""
        return next((p.value for p in reversed(self.pending) if p.gate == gate), int(gv[gate]))

    def drop(self, gate):
        self.pending = [p for p in self.pending if p.gate != gate]

    def cancel(self, t, gate):
        """drop the actions on gate at the instant t; restore gives them back as long as the instant lasts"""
        self._withdrawn = [w for w in self._withdrawn if w[0] == t] + [(t, p) for p in self.pending if p.gate == gate]
        self.drop(gate)

    def restore(self, t, gate, value):
        """put back an action that writes value to gate and was cancelled at this instant t; whether there was one"""
        for k, (since, action) in enumerate(self._withdrawn):
            if since == t and action.gate == gate and action.value == value:
                del self._withdrawn[k]
                self.insert(action)
                return True
        return False

    def copy(self):
        """the same changes ahead, to try an instant without taking it (the source events stay with the run)"""
        out = Schedule(self.edges, self.width, self.end, self.own_end)
        out.next_edge, out.pending, out._withdrawn = self.next_edge, list(self.pending), list(self._withdrawn)
        return out