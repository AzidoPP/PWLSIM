import os as _os
# precision profile of this suite (pwlsim.options): 'full', whatever the caller's environment
_os.environ["PWLSIM_EXTRAS"] = "full"
for _k in ("PWLSIM_EXACT_PEAKS", "PWLSIM_REFINE_MOMENTS", "PWLSIM_REFINE_SAMPLES"):
    _os.environ.pop(_k, None)
from .test_analysis import run_all
from .test_ac_network import run_all as run_ac


if __name__ == "__main__":
    failed = [run_all(), run_ac()]
    raise SystemExit(1 if any(failed) else 0)
