"""A time-varying source inside a configuration of the precise flow, against its closed form, both backends.

A source rises from 0 to 10 V over t1 = 2^-13 s and then falls at 5000 V/s; it feeds C1 (1 uF, 1 kOhm load) through
D1 (r_on 1e-9 ohm: eps |M|_1 h ~ 0.2, the diode current read from the capacitor voltage needs the pair state of the
precise flow), which conducts throughout (the source falls slower than the load discharges C1).  The source passes the
clamp V2 = 10 V - 2^-24 (through D2, r_on 1e-9 ohm) 7.3e-13 s before its corner, inside the timing tolerance of the
knot: D2's voltage guard crosses inside the precise flow, D2 conducts until the corner and turns off there; the run
continues from the pair state of the precise flow through both instants (the generator states re-anchored at the knot)
on both backends.

Reference: the closed forms of C1's voltage (D1 on under each ramp; D2 joins two ideal sources and does not reach C1)
and of the crossing time at 50 digits.  Checked: the switching sequence and times, C1's voltage at the end, the two
backends' event sequences (exact) and their event times, values and pair start states (within bars.TOOL_RESOLUTION
of their scale, tests/support/bars.py)."""
import os
import warnings

for _v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[_v] = '1'

import math  # noqa: E402

import mpmath as mp  # noqa: E402
import numpy as np  # noqa: E402

import pwlsim as P  # noqa: E402
from tests.support import bars  # noqa: E402

INF = float('inf')
R_ON, C, R_LOAD, V, FALL = 1e-9, 1e-6, 1e3, 10.0, -5000.0
T1 = 2.0 ** -13
CLAMP_BELOW = 2.0 ** -24          # the source meets the clamp 7.3e-13 s before its corner
PERIOD = 2 * T1


def circuit():
    c = P.Circuit('corner')
    c.V('Vs', 's', '0', P.PWL([0.0, T1, PERIOD], [0.0, V, V + FALL * T1]))
    c.D('D1', 's', 'c', 0.0, R_ON, INF)
    c.C('C1', 'c', '0', C, v0=0.0)
    c.R('Rl', 'c', '0', R_LOAD)
    c.V('V2', 'k', '0', V - CLAMP_BELOW)
    c.D('D2', 's', 'k', 0.0, R_ON, INF)
    return c


def reference():
    """C1's voltage at PERIOD (closed form): v' = -a v + v_s / (r C), a = (R + r) / (r R C), v_s a ramp per phase."""
    mp.mp.dps = 50
    r, cap, load, v, t1, fall = (mp.mpf(x) for x in (R_ON, C, R_LOAD, V, T1, FALL))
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
    events = [(e['t'], e['kind'], tuple(c[:3] for c in e.get('changes', ()))) for e in result.events]
    starts = [np.asarray(p._precise_start) for p in result.pieces if getattr(p, '_precise_start', None) is not None]
    return result, events, starts


def test_corner_in_precise_flow():
    v_end = reference()
    seen = {}
    for backend in ('python', 'cpp'):
        result, events, starts = run(backend)
        assert len(starts) == 3, (backend, 'the precise flow does not continue through the instants', len(starts))
        crossing = T1 - CLAMP_BELOW / (V / T1)                       # exact in binary64
        switched = [(t, c[0], c[2]) for t, _, cs in events for c in cs]
        assert [(name, new) for _, name, new in switched] == [('D2', 1), ('D2', 0)], (backend, events)
        for (t, name, new), target in zip(switched, (crossing, T1)):
            assert abs(t - target) <= 4 * math.ulp(PERIOD), (backend, name, new, t, target)
        value = result.value('C1.v', 'end')
        bound = 256 * math.ulp(V)
        assert abs(value - float(v_end)) <= bound, (backend, value, float(v_end), bound)
        seen[backend] = events, value, starts
    (ep, vp, sp), (ec, vc, sc) = seen['python'], seen['cpp']
    # two backends: event kinds and changes exact (discrete); event times, C1's voltage and the pair start states
    # within bars.TOOL_RESOLUTION of their scale (the period, V, the state's magnitude; tests/support/bars.py)
    assert [e[1:] for e in ep] == [e[1:] for e in ec], (ep, ec)
    bars.assert_agree([e[0] for e in ep], [e[0] for e in ec], 'event times', scale=PERIOD)
    bars.assert_agree(vp, vc, 'C1.v end', scale=V)
    assert len(sp) == len(sc), 'pair starts: count'
    for a, b in zip(sp, sc):
        bars.assert_agree(a, b, 'pair start')
    print('[PASS] source corner inside the precise flow: D2 on at the crossing, off at the corner, C1 %.15f V (closed form %.15f), '
          'both backends alike' % (vp, float(v_end)))


def main():
    test_corner_in_precise_flow()
    print('ALL PRECISE-SOURCE TESTS PASSED.')


if __name__ == '__main__':
    main()
