"""The scheduled changes of a run (schedule.Schedule): what ends an interval, what is due at an instant, the order of the
delayed actions, an action cancelled and given back within one instant.  Both backends: a source step half a time tolerance
before a gate edge acts at the edge, also where a sliding segment ends there.

    python -B -m tests.core.test_schedule"""
import math

import numpy as np

import pwlsim as P
from pwlsim.schedule import Schedule
from tests.core.test_sliding import buck
from tests.support.outcomes import compare_backends


class Cursor:
    """source events at given times"""
    def __init__(self, *times):
        self.times = list(times)

    @property
    def next_time(self):
        return self.times[0] if self.times else math.inf


def test_next_stop():
    edges = [(2.0, [(0, 1)]), (5.0, [(0, 0)])]
    s = Schedule(edges, 0.1, 9.0, 8.99)
    assert s.next_stop(0.0) == 2.0
    s.add(0.0, 1.5, 1, 1, None)
    assert s.next_stop(0.0) == 1.5 and s.next_stop(1.6) == 1.6, 'an action that is late is due at once'
    for event, stop in ((1.0, 1.0), (1.95, 2.0), (2.05, 2.0), (3.0, 2.0)):
        assert Schedule(edges, 0.1, 9.0, 8.99, Cursor(event)).next_stop(0.0) == stop, event
    # an event before the end of the run ends the interval, also one so near the end that it belongs to the next run, which
    # starts there; one behind the end does not
    assert Schedule((), 0.1, 9.0, 8.99, Cursor(8.95)).next_stop(6.0) == 8.95
    assert Schedule((), 0.1, 9.0, 8.99, Cursor(8.995)).next_stop(6.0) == 8.995
    assert Schedule((), 0.1, 9.0, 8.99, Cursor(9.005)).next_stop(6.0) == 9.0


def test_due():
    s = Schedule([(1.0, [(0, 1)]), (3.0, [(0, 0)])], 0.1)
    gradient = np.array([2.0])
    s.add(0.0, 1.05, 1, 1, gradient)
    s.add(0.5, 0.55, 2, 1, None)                # the same time, added later
    s.add(0.0, 0.9, 1, 0, None)
    assert [(p.gate, p.value) for p in s.pending] == [(1, 0), (1, 1), (2, 1)]
    assert s.log == [(0.0, 1.05), (0.5, 1.05), (0.0, 0.9)]
    assert s.final_value(1, [0, 0, 0]) == 1 and s.final_value(0, [1, 0, 0]) == 1
    assert s.waits(1, 0) and s.waits(2) and not s.waits(0)
    gv = np.zeros(3, dtype=np.int8)
    assert s.gates_due(1.0) and s.preview_gates(1.0, gv).tolist() == [1, 1, 1]
    assert gv.tolist() == [0, 0, 0] and len(s.pending) == 3
    writes = s.take_gates(1.0, gv, 0.0)
    assert [(g, v) for g, v, _ in writes] == [(0, 1), (1, 0), (1, 1), (2, 1)] and gv.tolist() == [1, 1, 1]
    assert writes[0][2] == 0.0 and writes[2][2] == gradient and writes[3][2] is None
    assert not s.gates_due(1.0) and not s.pending and s.next_edge == 1


def test_cancel():
    s = Schedule((), 0.1)
    s.add(0.0, 2.0, 1, 1, None)
    s.cancel(1.0, 1)
    assert not s.pending
    assert not s.restore(1.0, 1, 0) and s.restore(1.0, 1, 1) and s.pending[0].t == 2.0
    s.cancel(1.0, 1)
    s.cancel(1.5, 1)
    assert not s.restore(1.0, 1, 1), 'the instant is over'


def test_source_step_at_an_edge():
    T, width = 1e-5, 1e-9 * 1e-5
    load = P.PWL([0.0, 0.5 * T - 0.5 * width, 0.5 * T - 0.5 * width, T], [0.1, 0.1, 0.4, 0.4])

    def run(backend):
        r = buck(backend, load).transient(3 * T, nsamp=4)
        before = [e for e in r.events if e['t'] < 1.4 * T]
        assert before[-1]['kind'] == 'sliding', 'no segment ends at the edge'
        assert any(e['kind'] == 'gate' and abs(e['t'] - 1.5 * T) < 0.1 * width for e in r.events), backend
        return r
    compare_backends(run, 'source step half a tolerance before a clock edge')


if __name__ == '__main__':
    test_next_stop()
    test_due()
    test_cancel()
    test_source_step_at_an_edge()
    print('ok')