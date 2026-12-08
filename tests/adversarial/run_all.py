"""Gate runner of the adversarial core tests: every test module in its own process on the backend of
`PWLSIM_BACKEND` (cross-backend tests run both), result lines passed through (PASS / FAIL / XFAIL / XPASS / SKIP, see
_harness.py), exit code 1 when a module fails, crashes or reports an XPASS.  The long randomised campaign is
soak.py (not part of the gate).

usage: python -B -m tests.adversarial.run_all [module names without .py]"""
from __future__ import annotations
import os as _os
# precision profile of this suite (pwlsim.options): 'full', whatever the caller's environment
_os.environ["PWLSIM_EXTRAS"] = "full"
for _k in ("PWLSIM_EXACT_PEAKS", "PWLSIM_REFINE_MOMENTS", "PWLSIM_REFINE_SAMPLES"):
    _os.environ.pop(_k, None)

import os
import subprocess
import sys
import time

from tests.support.paths import REPO

MODULES = ('test_topology', 'test_events', 'test_sources', 'test_steady', 'test_properties', 'test_stress')


def main():
    chosen = sys.argv[1:] or MODULES
    env = os.environ.copy()
    for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        env[k] = '1'
    env['PYTHONIOENCODING'] = 'utf-8'
    bad = 0
    t_all = time.perf_counter()
    for name in chosen:
        t0 = time.perf_counter()
        p = subprocess.run([sys.executable, '-B', '-m', 'tests.adversarial.' + name], cwd=REPO, env=env,
                           capture_output=True, text=True, encoding='utf-8', errors='replace')
        lines = p.stdout.splitlines()
        for ln in lines:
            print(ln)
        if p.returncode:
            bad += 1
            if not any(ln.startswith(('FAIL', 'XPASS')) for ln in lines):
                print('FAIL %s  exit %d: %s' % (name, p.returncode, ' | '.join(p.stderr.splitlines()[-3:])))
        print('# %s: exit %d, %.1f s' % (name, p.returncode, time.perf_counter() - t0))
        sys.stdout.flush()
    print('# adversarial core suite: %.1f s' % (time.perf_counter() - t_all))
    return 1 if bad else 0


if __name__ == '__main__':
    raise SystemExit(main())
