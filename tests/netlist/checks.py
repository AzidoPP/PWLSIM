"""Shared reporting for the standalone netlist checks."""
import sys
import traceback
from pathlib import Path



class Skip(Exception):
    """Raised by a check that could not run (e.g. an external tool not reachable); reported as SKIP, not PASS."""


def run(checks):
    failed = 0
    for check in checks:
        try:
            worst = check()
            print(f"PASS {check.__name__}  worst={worst}", flush=True)
        except Skip as skip:
            print(f"SKIP {check.__name__}  {skip}", flush=True)
        except Exception as exc:
            failed += 1
            print(f"FAIL {check.__name__}  {type(exc).__name__}: {exc}", flush=True)
            traceback.print_exc()
    return bool(failed)


def close(value, reference, scale=None, tol=1e-12):
    import numpy as np
    a, b = np.asarray(value), np.asarray(reference)
    assert a.shape == b.shape, (a.shape, b.shape)
    if scale is None:
        scale = float(np.max(np.abs(b)))
    assert scale > 0
    err = float(np.max(np.abs(a - b))) / scale
    assert err <= tol, f"deviation {err:.4g} exceeds {tol:g} ({a} vs {b})"
    return err


def agree(a, b, scale=None, what="two computations"):
    """Two computations of one result (netlist path vs native API, a circuit vs its written-and-read copy) agree within
    bars.TOOL_RESOLUTION of the signal's scale (tests/support/bars.py); returns the deviation."""
    import numpy as np
    from tests.support import bars
    x, y = np.asarray(a), np.asarray(b)
    assert x.shape == y.shape, (x.shape, y.shape)
    if np.iscomplexobj(x) or np.iscomplexobj(y):
        # phasors: the distance |a - b| against the largest magnitude
        if scale is None:
            scale = bars.scale_of(np.abs(x), np.abs(y))
        return bars.assert_agree(np.abs(x - y), np.zeros(x.shape), what, scale=scale)
    return bars.assert_agree(x, y, what, scale=scale)


def bits(a, b):
    """Exact equality, for data that is the same by construction (values read back from their own text, matrices
    compiled from identical element data, closed forms that are exact in binary64)."""
    import numpy as np
    x, y = np.asarray(a), np.asarray(b)
    assert x.shape == y.shape and x.dtype == y.dtype, (x.shape, y.shape, x.dtype, y.dtype)
    assert x.tobytes() == y.tobytes(), f"bit mismatch {x} vs {y}"
