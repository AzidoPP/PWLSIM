"""Single-process script runner and explicit reference-error checks."""
import inspect
from pathlib import Path
import sys
import traceback


import numpy as np


def check(actual, reference, tol, scale=None):
    """Maximum absolute discrepancy divided by the stated positive physical scale."""
    a, b = np.asarray(actual), np.asarray(reference)
    if a.shape != b.shape:
        raise AssertionError(f"shape {a.shape} differs from reference {b.shape}")
    if scale is None:
        scale = abs(b)
    if np.any(np.asarray(scale) <= 0):
        raise ValueError("give a positive scale for a zero reference")
    error = float(np.max(abs(a - b) / scale, initial=0.0))
    if not np.isfinite(error) or error > tol:
        raise AssertionError(f"worst deviation {error:.8g} exceeds {tol:.8g}")
    return error


def run(*modules):
    failures = 0
    for module in modules:
        for name, test in inspect.getmembers(module, inspect.isfunction):
            if name.startswith("test_"):
                try:
                    deviation = test()
                    print(f"PASS {name[5:]}  worst={deviation:.8g}", flush=True)
                except Exception as exc:
                    failures += 1
                    print(f"FAIL {name[5:]}  {exc}", flush=True)
                    traceback.print_exc()
    return int(failures != 0)
