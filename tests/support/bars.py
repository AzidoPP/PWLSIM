"""Bars for comparing two computations of one engine result: two precision settings, two code paths of the engine, a circuit
and its relabelled copy, a run and its pickled or replayed copy, two platforms.

Such a pair differs by rounding, amplified by the problem (cancellation, stiff modes, event times).  Neither side is a
reference, so the bar is the accuracy an engineering use needs: the finest error bar the reference simulators reach in
their worse case, SIMPLIS's printed resolution of 1e-6 of a signal's scale (`tests/xval/README.md`, "How each error bar
is obtained"; ngspice's and PLECS's refinement changes on switched circuits are of that size or larger).  A real defect
(a wrong event, a lost state component, a wrong configuration) exceeds it by orders.  Closed forms and independent
references keep their own bars; discrete outcomes (event labels, counts, keys) are compared exactly."""
import numpy as np

TOOL_RESOLUTION = 1e-6


def scale_of(*values):
    """the signal's scale: the largest magnitude over the compared values"""
    return max((float(np.max(np.abs(np.asarray(v, dtype=float)))) if np.size(v) else 0.0) for v in values)


def deviation(a, b, scale=None):
    """largest |a - b| relative to the scale (default: scale_of(a, b)); 0 when both are zero"""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise AssertionError('shapes differ: %s vs %s' % (a.shape, b.shape))
    d = float(np.max(np.abs(a - b))) if a.size else 0.0
    s = scale_of(a, b) if scale is None else float(scale)
    return 0.0 if d == 0.0 else (d / s if s > 0.0 else np.inf)


def agree(a, b, scale=None, rel=TOOL_RESOLUTION):
    """whether a and b agree within rel of the scale"""
    return deviation(a, b, scale) <= rel


def assert_agree(a, b, what='', scale=None, rel=TOOL_RESOLUTION):
    d = deviation(a, b, scale)
    if not d <= rel:
        raise AssertionError('%s: deviation %.3g of the scale > %.3g' % (what, d, rel))
    return d
