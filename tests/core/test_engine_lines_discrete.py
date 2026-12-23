"""Single rules of the discrete layer, each on the smallest circuit whose result depends on it (both backends).

  - a trigger edge during the pulse of a one-shot is ignored, with retrigger=True it restarts the pulse;
  - blocks clocked at one instant read all registers before any of them is written: two holds that sample each other
    exchange their values at every clock edge;
  - an input that changes and changes back within the rounds of one instant leaves the pending action of an inertial
    delay due at its time.

The expected instants and values follow from the declared periods and widths alone.

usage: python -B -m tests.core.test_engine_lines_discrete"""
import pwlsim as P

BACKENDS = ('python', 'cpp')


def _run(c, period, stop, be):
    sim = P.Simulator(c, period, {}, backend=be)
    r = sim.transient(stop, nsamp=8)
    st = sim.backend_stats()
    assert st['cpp' if be == 'python' else 'python'] == 0 and not st['fallback'], (be, st)
    return r


def _edges(r, bit):
    """[(t, new value)] of the recorded changes of a bit"""
    return [(ev['t'], new) for ev in r.events for name, _, new in ev['changes'] if name == 'gate:' + bit]


def _check_edges(be, bit, got, expected, scale):
    assert [v for _, v in got] == [v for _, v in expected], (be, bit, got, expected)
    for (t, _), (t_ref, _) in zip(got, expected):
        assert abs(t - t_ref) <= 1e-9 * scale, (be, bit, got, expected)


def oneshot_running(be):
    """Trigger edges at (k + 1/4) T, width 2.5 T.  Not retriggerable: the edges at 1.25 T and 2.25 T fall into the
    pulse that ends at 2.75 T, the edge at 3.25 T starts the next one, which ends at 5.75 T.  Retriggerable: every
    edge restarts the pulse before it ends, so the output never falls."""
    T = 1e-4
    c = P.Circuit('oneshot')
    c.Clock('ck', T, offset=0.25 * T, duty=0.5)
    c.OneShot('once', 'ck', 2.5 * T)
    c.OneShot('again', 'ck', 2.5 * T, retrigger=True)
    r = _run(c, T, 6 * T, be)
    _check_edges(be, 'once', _edges(r, 'once'), [(0.25 * T, 1), (2.75 * T, 0), (3.25 * T, 1), (5.75 * T, 0)], T)
    _check_edges(be, 'again', _edges(r, 'again'), [(0.25 * T, 1)], T)
    print('[PASS] %s: a trigger edge during a one-shot pulse is ignored, or restarts it with retrigger=True' % be)


def registers_exchange(be):
    """Two holds on one clock, each sampling the other: a+ = b, b+ = a.  From (1, 3) the pair is (3, 1) after an odd
    number of edges and (1, 3) after an even one; a write read by the other block would make both equal."""
    T = 1e-4
    c = P.Circuit('exchange')
    c.Clock('ck', T, offset=0.5 * T)
    c.ZOH('a', 'b.y0', 'ck', y0=1.0)
    c.ZOH('b', 'a.y0', 'ck', y0=3.0)
    r = _run(c, T, 5 * T, be)
    ta, a = r.samples('a.y0')
    _, b = r.samples('b.y0')
    seen = 0
    for k in range(5):
        for t, va, vb in zip(ta, a, b):
            # the open interval after k edges: from (k - 1/2) T to (k + 1/2) T
            if abs(t - k * T) < 0.4 * T:
                expected = (1.0, 3.0) if k % 2 == 0 else (3.0, 1.0)
                assert abs(va - expected[0]) <= 1e-12 and abs(vb - expected[1]) <= 1e-12, (be, t / T, va, vb)
                seen += 1
    assert seen >= 5, (be, seen)
    print('[PASS] %s: two holds on one clock exchange their values at every edge' % be)


def reversal_at_one_instant(be):
    """x = b or p with b high on [0.7 T, T).  At T the bit b falls; its inverse clocks the hold h, whose write lifts the
    comparator p over its threshold: x falls and rises again in the rounds of one instant.  The inertial delay of
    0.4 T sees an input that is high from 0.7 T on, so its output rises at 1.1 T (a turn-on counted from the reversal
    would come at 1.4 T)."""
    T = 1e-4
    c = P.Circuit('reversal')
    c.V('Vu', 'u', '0', 1.0)
    c.R('Ru', 'u', '0', 1.0)
    c.Clock('b', 2 * T, offset=0.7 * T, duty=0.15)
    c.Logic('nb', 'not', ['b'])
    c.ZOH('h', 'v(u)', 'nb')
    c.Comparator('p', 'h.y0', 0.5)
    c.Logic('x', 'or', ['b', 'p'])
    c.Logic('late', 'buf', ['x'], delay=0.4 * T, inertial=True)
    r = _run(c, 2 * T, 2 * T, be)
    _check_edges(be, 'p', _edges(r, 'p'), [(T, 1)], T)
    _check_edges(be, 'late', _edges(r, 'late'), [(1.1 * T, 1)], T)
    print('[PASS] %s: an input reversed within one instant leaves the inertial turn-on due at its time' % be)


def main():
    for be in BACKENDS:
        oneshot_running(be)
        registers_exchange(be)
        reversal_at_one_instant(be)


if __name__ == '__main__':
    main()
