"""Execute all independent checks in this interpreter."""
import os as _os
# precision profile of this suite (pwlsim.options): 'full', whatever the caller's environment
_os.environ["PWLSIM_EXTRAS"] = "full"
for _k in ("PWLSIM_EXACT_PEAKS", "PWLSIM_REFINE_MOMENTS", "PWLSIM_REFINE_SAMPLES"):
    _os.environ.pop(_k, None)
import importlib
from pathlib import Path

from ._check import run


if __name__ == "__main__":
    scripts = sorted(Path(__file__).parent.glob("test_*.py"))
    raise SystemExit(run(*(importlib.import_module(f"{__package__}.{p.stem}") for p in scripts)))
