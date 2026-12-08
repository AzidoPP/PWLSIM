"""Run all netlist checks in this process; each test module can also run alone."""
import os as _os
# precision profile of this suite (pwlsim.options): 'full', whatever the caller's environment
_os.environ["PWLSIM_EXTRAS"] = "full"
for _k in ("PWLSIM_EXACT_PEAKS", "PWLSIM_REFINE_MOMENTS", "PWLSIM_REFINE_SAMPLES"):
    _os.environ.pop(_k, None)
import importlib
from pathlib import Path

from .checks import run


if __name__ == "__main__":
    modules = sorted(Path(__file__).parent.glob("test_*.py"))
    checks = [check for path in modules for check in importlib.import_module(f"{__package__}.{path.stem}").TESTS]
    raise SystemExit(run(checks))
