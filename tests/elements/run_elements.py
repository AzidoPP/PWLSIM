"""Run the additive element checks."""
import os as _os
# precision profile of this suite (pwlsim.options): 'full', whatever the caller's environment
_os.environ["PWLSIM_EXTRAS"] = "full"
for _k in ("PWLSIM_EXACT_PEAKS", "PWLSIM_REFINE_MOMENTS", "PWLSIM_REFINE_SAMPLES"):
    _os.environ.pop(_k, None)

from .test_adversarial_api import main as adversarial_api_main
from .test_adversarial_discrete import main as adversarial_discrete_main
from .test_elements import main


if __name__ == "__main__":
    main()
    adversarial_discrete_main()
    adversarial_api_main()
