"""Run every control check in this interpreter."""
import os as _os
# precision profile of this suite (pwlsim.options): 'full', whatever the caller's environment
_os.environ["PWLSIM_EXTRAS"] = "full"
for _k in ("PWLSIM_EXACT_PEAKS", "PWLSIM_REFINE_MOMENTS", "PWLSIM_REFINE_SAMPLES"):
    _os.environ.pop(_k, None)
from importlib import import_module
from pathlib import Path

from ._checks import cases, run


if __name__ == "__main__":
    tests = []
    for path in sorted(Path(__file__).parent.glob("test_*.py")):
        tests.extend(cases(import_module(f"{__package__}.{path.stem}")))
    raise SystemExit(run(tests))
