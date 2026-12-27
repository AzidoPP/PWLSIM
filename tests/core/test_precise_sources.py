"""A time-varying source inside a configuration of the precise flow, against its closed form, both backends.

A source rises from 0 to 10 V over t1 = 2^-13 s and then falls at 5000 V/s; it feeds C1 (1 uF, 1 kOhm load) through
D1 (r_on 1e-9 ohm: eps |M|_1 h ~ 0.2, the diode current read from the capacitor voltage needs the pair state of the
precise flow), which conducts throughout (the source falls slower than the load discharges C1).  The source passes the
clamp V2 = 10 V - 2^-24 (through D2, r_on 1e-9 ohm) 7.3e-13 s before its corner, three timing tolerances before the
knot: D2's voltage guard crosses inside the precise flow; at the corner D2 carries 2^-24 V / 1e-9 ohm = 60 A and turns off
where the falling source is back at the clamp, 1.2e-11 s after the corner.  The configuration at the corner is decided on the
pair state of the precise flow with the generator states after it, and the run continues from that state through every
instant, on both backends.

Reference: the closed forms of C1's voltage (D1 on under each ramp; D2 joins two ideal sources and does not reach C1)
and of the crossing times at 50 digits.  Checked: the switching sequence and times, C1's voltage at the end, the two
backends' event sequences (exact) and their event times, values and pair start states (within bars.TOOL_RESOLUTION
of their scale, tests/support/bars.py).

A source that touches the clamp at its corner (it passes it by 2^-48 V, 4e-20 s before the corner), in a run that ends there
(D2's guard is a state event) and in one that goes on (it is judged with the scheduled corner): the law after the corner
decides, under which the source falls: D2 does not switch.
- D1 with r_on 1e-12 ohm: its current (82 mA by the closed form) is far below the evaluation bound of the binary64 state
  (4 N eps times 20 V / 1e-12 ohm), the configuration is decided on the pair state with the new generator states;
- C1 as two capacitors joined by 1e-8 ohm, without D1: binary64 steps on tables from the exact stamps, the derivatives
  read on the pair state of the crossing, whose generator states follow the new law as well.

A diode whose threshold the source reaches 1.25e-13 s after another event of the precise flow, an eighth of the timing
tolerance: at the event the diode has 1e-9 V left, which its blocking law holds for a crossing within the time resolution and
its conducting law for 1 mA in the wrong direction.  The two are separate instants; the diode turns on within the band of an
unarmed guard (1e-7 of the 2 V it is read from, twice: 1e-10 s)."""
import os
import warnings

for _v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[_v] = '1'

import math  # noqa: E402

import mpmath as mp  # noqa: E402
import numpy as np  # noqa: E402

import pwlsim as P  # noqa: E402
from tests.support import bars, internals  # noqa: E402
from tests.support.outcomes import assert_same_outcome  # noqa: E402

INF = float('inf')
R_ON, C, R_LOAD, V, FALL = 1e-9, 1e-6, 1e3, 10.0, -5000.0
T1 = 2.0 ** -13
CLAMP_BELOW = 2.0 ** -24          # the source meets the clamp 7.3e-13 s before its corner
PERIOD = 2 * T1


def circuit(r_on=R_ON, below=CLAMP_BELOW):
    c = P.Circuit('corner')
    c.V('Vs', 's', '0', P.PWL([0.0, T1, PERIOD], [0.0, V, V + FALL * T1]))
    c.D('D1', 's', 'c', 0.0, r_on, INF)
    c.C('C1', 'c', '0', C, v0=0.0)
    c.R('Rl', 'c', '0', R_LOAD)
    c.V('V2', 'k', '0', V - below)
    c.D('D2', 's', 'k', 0.0, r_on, INF)
    return c


def joined_capacitors(below):
    c = P.Circuit('joined')
    c.V('Vs', 's', '0', P.PWL([0.0, T1, PERIOD], [0.0, V, V + FALL * T1]))
    c.V('V2', 'k', '0', V - below)
    c.D('D2', 's', 'k', 0.0, 1.0, INF)
    c.C('C1', 'a', '0', C, v0=1.0)
    c.R('R1', 'a', 'b', 1e-8)
    c.C('C2', 'b', '0', 3 * C, v0=1.0)
    c.R('Rl', 'b', '0', R_LOAD)
    return c


def reference(r_on=R_ON):
    """C1's voltage at PERIOD (closed form): v' = -a v + v_s / (r C), a = (R + r) / (r R C), v_s a ramp per phase."""
    mp.mp.dps = 50
    r, cap, load, v, t1, fall = (mp.mpf(x) for x in (r_on, C, R_LOAD, V, T1, FALL))
    a = (load + r) / (r * load * cap)

    def phase(start, value, slope, tau):
        """v(tau) from v(0) = start under the source value + slope tau."""
        particular = lambda s: ((value + slope * s) / a - slope / a ** 2) / (r * cap)  # noqa: E731
        return particular(tau) + (start - particular(0)) * mp.exp(-a * tau)

    v1 = phase(mp.mpf(0), mp.mpf(0), v / t1, t1)
    return phase(v1, v, fall, PERIOD - t1)


def run(backend):
    sim = P.Simulator(circuit(), PERIOD, {}, backend=backend)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = sim.transient(PERIOD, nsamp=8)
    return result, internals.precise_starts(result)


def test_corner_in_precise_flow():
    v_end = reference()
    seen = {}
    for backend in ('python', 'cpp'):
        result, starts = run(backend)
        events = result.events
        assert len(starts) == 4, (backend, 'the precise flow does not continue through the instants', len(starts))
        crossing = T1 - CLAMP_BELOW / (V / T1), T1 - CLAMP_BELOW / FALL
        switched = [(e['t'], c[0], c[2]) for e in events for c in e['changes']]
        assert [(name, new) for _, name, new in switched] == [('D2', 1), ('D2', 0)], (backend, events)
        for (t, name, new), target in zip(switched, crossing):
            assert abs(t - target) <= 4 * math.ulp(PERIOD), (backend, name, new, t, target)
        value = result.value('C1.v', 'end')
        bound = 256 * math.ulp(V)
        assert abs(value - float(v_end)) <= bound, (backend, value, float(v_end), bound)
        seen[backend] = result, value, starts
    (rp, vp, sp), (rc, vc, sc) = seen['python'], seen['cpp']
    # two backends: the same outcome; event times, C1's voltage and the pair start states within
    # bars.TOOL_RESOLUTION of their scale (the period, V, the state's magnitude; tests/support/bars.py)
    assert_same_outcome(rp, rc, 'backends')
    bars.assert_agree(vp, vc, 'C1.v end', scale=V)
    assert len(sp) == len(sc), 'pair starts: count'
    for a, b in zip(sp, sc):
        bars.assert_agree(a, b, 'pair start')
    print('[PASS] source corner inside the precise flow: D2 on at the clamp, off where the source is back at it, C1 %.15f V (closed form %.15f), '
          'both backends alike' % (vp, float(v_end)))


def test_touch_at_the_corner():
    touch = 2.0 ** -48
    cases = (('pair state', circuit(1e-12, touch), (1, 0)), ('exact stamps', joined_capacitors(touch), (0,)))
    for name, ckt, conducting in cases:
        for backend in ('python', 'cpp'):
            sim = P.Simulator(ckt, PERIOD, {}, backend=backend)
            r = sim.transient(T1, nsamp=2)
            # the touch and the corner are one instant, the first of a run that goes on
            assert not r.events and r.end_state.crossing, (name, backend, r.events, r.end_state)
            assert tuple(r.final_key) == conducting, (name, backend, r.final_key)
            rest = sim.transient(PERIOD, start=r.end_state, nsamp=2)
            assert not any(e['changes'] for e in rest.events) and tuple(rest.final_key) == conducting, (name, backend, rest.events)
            on = sim.transient(PERIOD, nsamp=2)
            assert not any(e['changes'] for e in on.events) and tuple(on.final_key) == conducting, (name, backend, on.events)
            if name == 'pair state':
                assert abs(on.value('C1.v', 'end') - float(reference(1e-12))) <= 256 * math.ulp(V), (backend, on.value('C1.v', 'end'))
            if name == 'exact stamps' and backend == 'python':
                assert all(d.physical is not None and d.precise is None for _, d in internals.cached_dynamics(sim))
    print('[PASS] a source that touches a clamp at its corner, at the end of a run and inside it: no switching, on the pair '
          'state and on tables from the exact stamps, both backends')


def test_two_crossings_within_the_time_resolution():
    span, slope, left = 1e-3, 8000.0, 1e-9
    c = P.Circuit('beside')
    c.V('Vs', 's', '0', P.PWL([0.0, span], [0.0, slope * span]))
    c.D('D1', 's', 'c', 0.0, 1e-6, INF)
    c.C('C1', 'c', '0', 1e-6, v0=0.0)
    c.R('Rl', 'c', '0', 1e3)
    c.V('V2', 'k', '0', 2.0 + left)
    c.D('D2', 's', 'k', 0.0, 1e-6, INF)
    c.SW('S', 's', 'n', 0.0, INF, 'g')
    c.R('Rn', 'n', '0', 1.0)
    for backend in ('python', 'cpp'):
        sim = P.Simulator(c, span, {'g': 0}, backend=backend)
        sim.add_trigger('level', 'v(s)', 'g', 1, const=-2.0)
        r = sim.transient(0.5 * span, nsamp=2)
        assert len(internals.precise_starts(r)) >= 3, backend
        events = [(e['t'], change) for e in r.events for change in e['changes'] if change[0] in ('S', 'D2')]
        assert [change for _, change in events] == [('S', 0, 1), ('D2', 0, 1)], (backend, events)
        for (t, _), target, late in zip(events, (2.0 / slope, (2.0 + left) / slope), (0.0, 1.1e-10)):
            assert -1e-15 <= t - target <= late + 1e-15, (backend, t, target)
    print('[PASS] a diode reaches its threshold within the time resolution after another event: two instants, both backends')


def main():
    test_corner_in_precise_flow()
    test_touch_at_the_corner()
    test_two_crossings_within_the_time_resolution()
    print('ALL PRECISE-SOURCE TESTS PASSED.')


if __name__ == '__main__':
    main()
