"""Run the device reference circuits in this process."""
import os as _os
# precision profile of this suite (pwlsim.options): 'full', whatever the caller's environment
_os.environ["PWLSIM_EXTRAS"] = "full"
for _k in ("PWLSIM_EXACT_PEAKS", "PWLSIM_REFINE_MOMENTS", "PWLSIM_REFINE_SAMPLES"):
    _os.environ.pop(_k, None)

import argparse
import importlib
from pathlib import Path

from tests.support.engine import select

from .checks import run


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, help="source tree of the engine to test (default: the importable pwlsim)")
    args = parser.parse_args()
    code = select("tests.devices.run_all", args.engine)
    if code is not None:
        raise SystemExit(code)
    failures = 0
    for path in sorted(Path(__file__).parent.glob("test_*.py")):
        try:
            module = importlib.import_module(f"{__package__}.{path.stem}")
        except Exception as exc:
            print(f"FAIL {path.stem}  worst=unavailable  {type(exc).__name__}: {exc}", flush=True)
            failures += 1
            continue
        failures += run(vars(module))
    raise SystemExit(int(bool(failures)))
