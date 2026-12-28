"""Peak-current boost with Filippov sliding (numerically integrated segments) against ngspice, SIMPLIS and PLECS.

Point boost-h0 of tests/xval/pcm_sliding.py: 5 V in, L 22 uH, the switch to ground gated by a reset-dominant latch
(100 kHz clock, 50 % set pulse), comparator on i_L at 2.8 A without hysteresis, ideal diode to 100 uF (5 V at t = 0)
|| 20 Ohm; from rest to 2e-4 s (a sliding segment in every period), window the last 10 periods.  No tool integrates
the segment: each runs the deck with a comparator hysteresis ladder h = 4, 2, 1, 0.5 mA and its first-order
Richardson limit h -> 0 is its value, the change of that limit between the last two pairs its bar.  Every quantity
(end state, window means, peak) passes the acceptance rule (tests.xval.metrics.three_way_verdict: IN / NEAR); the
engine's second route (precision='full') agrees to 1e-9.  A tool is left out only when it is absent (pwlx.toolpaths, PLECS server not answering);
with none the test is skipped, with one the engine must lie within ten times that tool's bar.  About 10 seconds.

usage: python -B -m tests.control.test_pcm_sliding_boost
"""
from ._checks import main
from .test_pcm_sliding_tools import _judge


def test_boost_sliding_numeric(check):
    _judge(check, "boost-h0")


if __name__ == "__main__":
    main(__name__)
