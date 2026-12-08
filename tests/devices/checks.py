"""Standalone analytical checks. Each test returns (dimensionless deviation, bound)."""

import os
from pathlib import Path
import sys
import traceback

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np


def error(actual, expected, scale=None):
    """Infinity norm of the difference divided by the specified physical scale."""
    expected = np.asarray(expected)
    if scale is None:
        scale = np.max(np.abs(expected))
    if np.any(np.asarray(scale) <= 0):
        raise ValueError("supply a positive scale for a zero reference")
    return float(np.max(np.abs((np.asarray(actual) - expected) / scale)))


def run(namespace):
    failures = 0
    for name, test in sorted(namespace.items()):
        if not name.startswith("test_") or not callable(test):
            continue
        try:
            worst, tolerance = test()
            ok = np.isfinite(worst) and 0 <= worst <= tolerance
            print(f"{'PASS' if ok else 'FAIL'} {name[5:]}  worst={worst:.6g}  tol={tolerance:.3g}",
                  flush=True)
            failures += int(not ok)
        except Exception as exc:
            print(f"FAIL {name[5:]}  worst=unavailable  {type(exc).__name__}: {exc}", flush=True)
            traceback.print_exc()
            failures += 1
    return failures
