"""Single-process script runner and numerical comparisons."""

import importlib
import os
from pathlib import Path
import sys
import traceback
import warnings

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np


def relative(actual, reference):
    """Largest absolute error divided by the largest magnitude of the reference."""
    actual, reference = np.asarray(actual), np.asarray(reference)
    return float(np.max(abs(actual - reference)) / np.max(abs(reference)))


def run(namespace):
    failed = 0
    for name, case in namespace.items():
        if not name.startswith("test_") or not callable(case):
            continue
        try:
            with warnings.catch_warnings(record=True) as emitted:
                error, tolerance, *detail = case()
            if emitted:
                message = " ".join(str(emitted[0].message).split())
                detail.append(f"{len(emitted)} warning(s), {message[:180]}")
            ok = np.isfinite(error) and 0 <= error <= tolerance
            print(f"{'PASS' if ok else 'FAIL'} {name[5:]}  worst={error:.6g}  "
                  f"tol={tolerance:.3g}  {' '.join(detail)}", flush=True)
            failed += int(not ok)
        except Exception:
            print(f"FAIL {name[5:]}  worst=unavailable", flush=True)
            traceback.print_exc()
            failed += 1
    return failed


def run_all():
    failed = 0
    for source in sorted(Path(__file__).parent.glob("test_*.py")):
        failed += run(vars(importlib.import_module(f"tests.smallsignal.{source.stem}")))
    return bool(failed)
