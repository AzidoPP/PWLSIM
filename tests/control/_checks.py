"""Single-process checks. Deviations are absolute differences divided by the stated scale."""
import os
import sys

from tests.support.paths import TMP as scratch

# Configure the test process before loading a BLAS consumer.
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"
scratch.mkdir(exist_ok=True)
for name in ("TMP", "TEMP", "TMPDIR"):
    os.environ[name] = str(scratch)

import numpy as np


def near_error(actual, expected, scale):
    actual, expected = np.asarray(actual), np.asarray(expected)
    if actual.shape != expected.shape:
        raise AssertionError(f"shape {actual.shape}, expected {expected.shape}")
    return float(np.max(np.abs(actual - expected) / scale, initial=0.0))


class Check:
    def __init__(self):
        self.worst = 0.0

    def near(self, actual, expected, *, scale=1.0, tol=1e-9, label=""):
        error = near_error(actual, expected, scale)
        self.worst = max(self.worst, error)
        if not np.isfinite(error) or error > tol:
            raise AssertionError(f"{label} deviation {error:.9g}, tolerance {tol:.9g}")

    def equal(self, actual, expected):
        if actual != expected:
            raise AssertionError(f"got {actual!r}, expected {expected!r}")


class Skip(Exception):
    """raised by a check that cannot run (an external tool absent): reported as SKIP, not PASS"""


def run(functions):
    failures = 0
    for case in functions:
        check = Check()
        try:
            case(check)
        except Skip as skip:
            print(f"SKIP {case.__name__} {skip}", flush=True)
        except Exception as exc:
            import traceback
            failures += 1
            print(f"FAIL {case.__name__} worst={check.worst:.3e} {type(exc).__name__}: {exc}", flush=True)
            traceback.print_exc(file=sys.stderr)
        else:
            print(f"PASS {case.__name__} worst={check.worst:.3e}", flush=True)
    return int(failures != 0)


def cases(module):
    return [func for name, func in vars(module).items() if name.startswith("test_") and callable(func)]


def main(namespace):
    raise SystemExit(run(cases(sys.modules[namespace])))
