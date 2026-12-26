"""A recorded interval that rec_steps_max cuts goes on with the arming of its guards: a recorded run has the events of an
unrecorded one, and its record is split at the cuts.

Circuit: a capacitance table with one breakpoint at 1 V charged through a resistor towards 1 V + 4 event tolerances of the
charge.  The charge passes the breakpoint after ln(1 / excess) time constants, so slowly that several cuts lie within the
event tolerance below it.  The guard was armed on the way: it fires at the breakpoint; one armed afresh at the last cut would
wait for ten tolerances (UNARMED_THRESHOLD_FACTOR), which the charge never reaches.

usage: python -B -m tests.core.test_recorded_cut"""
import math

import pwlsim as P
from pwlsim.constants import EVENT_RELATIVE_TOLERANCE

R, C = 1e3, 1e-9
EXCESS = 4 * 2 * EVENT_RELATIVE_TOLERANCE         # of the charge at the breakpoint; the guard's terms are twice that charge


def run(backend, steps_max, record):
    c = P.Circuit('slow breakpoint')
    c.V('V', 'p', 0, 1.0 + EXCESS)
    c.R('R', 'p', 'a', R)
    c.CQ('X', 'a', 0, [(0.0, 0.0), (1.0, C), (2.0, 1.5 * C)], v0=0.0)
    sim = P.Simulator(c, 40 * R * C, steps=400, backend=backend)
    if steps_max:
        sim.rec_steps_max = steps_max
    return sim.transient(40 * R * C, nsamp=8, record=record)


def test_arming_over_a_cut():
    for backend in ('python', 'cpp') if P.cpp_available() else ('python',):
        assert run(backend, None, False)['n_ev'] == 1, backend + ': the unrecorded run'
        whole, cut = run(backend, None, True), run(backend, 1, True)
        for r in (whole, cut):
            (event,) = r.events
            # the breakpoint is passed when e^(-t / RC) = excess; the located time has the resolution of the guard there
            assert abs(event['t'] / (R * C) + math.log(EXCESS)) < 0.3, (backend, event['t'])
        assert len(cut.pieces) >= 400 > len(whole.pieces), (backend, len(cut.pieces), len(whole.pieces))
        print('[PASS] %s: one event at %.3f time constants, %d pieces cut, %d whole'
              % (backend, cut.events[0]['t'] / (R * C), len(cut.pieces), len(whole.pieces)))


def main():
    test_arming_over_a_cut()
    print('ALL RECORDED-CUT TESTS PASSED.')


if __name__ == '__main__':
    main()
