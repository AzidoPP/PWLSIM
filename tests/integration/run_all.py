"""Run the engine suites serially and print one machine-readable check row per suite.

usage: python -B -m tests.integration.run_all [--engine <source tree>] [--suite NAME] [--native]"""
import os as _os
# precision profile of this suite (pwlsim.options): 'full', whatever the caller's environment
_os.environ["PWLSIM_EXTRAS"] = "full"
for _k in ("PWLSIM_EXACT_PEAKS", "PWLSIM_REFINE_MOMENTS", "PWLSIM_REFINE_SAMPLES"):
    _os.environ.pop(_k, None)

import argparse
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from tests.support.engine import environment as engine_environment
from tests.support.paths import REPO


SUITES = (
    ("witness", ("-m", "tests.witness.run_all")),
    ("analytic", ("-m", "tests.analytic.run_all")),
    ("devices", ("-m", "tests.devices.run_all")),
    ("control", ("-m", "tests.control.run_all")),
    ("netlist", ("-m", "tests.netlist.run_all")),
    ("smallsignal", ("-m", "tests.smallsignal.run_all")),
    ("stats", ("-m", "tests.stats.run_all")),
    ("end_to_end", ("-m", "tests.integration.test_end_to_end")),
    ("adversarial", ("-m", "tests.adversarial.run_all")),
    ("sweep", ("-m", "tests.sweep.run_all")),
    ("analysis", ("-m", "tests.analysis.run_all")),
    ("elements", ("-m", "tests.elements.run_elements")),
    # backend selection, fallback reporting and missing-library behaviour of the compiled path (the C++ core)
    ("native", ("-m", "tests.integration.test_backend_selection")),
    # opt-in storage / event-search modes and the stamp hook: Python-backend internals, byte-identical to the default
    ("options", ("-m", "tests.integration.test_event_search")),
    ("lazy_powers", ("-m", "tests.integration.test_lazy_powers")),
    ("stamp_hook", ("-m", "tests.integration.test_stamp_hook")),
    ("views", ("-m", "tests.integration.test_views")),
    ("replay_views", ("-m", "tests.integration.test_replay_views")),
    ("canonical_peaks", ("-m", "tests.integration.test_canonical_peaks")),
    ("block_dynamics", ("-m", "tests.integration.test_block_dynamics")),
    ("analysis_rc", ("-m", "pwlx.analysis.examples.rc_generic")),
    # the reference examples of examples/, run as scripts of the installed package
    ("examples", ("-m", "tests.integration.test_examples")),
)


def _counts(output):
    passed = len(re.findall(r"(?m)^PASS(?:\s|$)", output))
    passed += len(re.findall(r"(?m)^FIXED(?:\s|$)", output))
    failed = len(re.findall(r"(?m)^FAIL(?:\s|$)", output))
    failed += len(re.findall(r"(?m)^DEFECT(?:\s|$)", output))
    skipped = len(re.findall(r"(?m)^SKIP(?:\s|$)", output))     # a test whose external tool is missing: named, counted, not passed
    return passed, failed, skipped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, help="source tree of the engine (default: the importable pwlsim)")
    parser.add_argument("--native", action="store_true", help="PWLX_NATIVE=1: alias of the C++ backend")
    parser.add_argument("--suite", action="append", choices=[name for name, _ in SUITES])
    args = parser.parse_args()
    selected = set(args.suite or [name for name, _ in SUITES])
    environment = engine_environment(args.engine)
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        environment[name] = "1"
    environment["PYTHONIOENCODING"] = "utf-8"      # matches the decoding below
    if args.native:
        environment["PWLX_NATIVE"] = "1"
    rows = []
    print("# profile %s (pwlsim.options, set by every suite), backend %s" % (
        environment.get("PWLSIM_EXTRAS"), environment.get("PWLSIM_BACKEND") or ("cpp" if args.native else "auto")))
    print("suite | exit | pass | fail | skip | seconds")
    print("---|---:|---:|---:|---:|---:")
    for name, spec in SUITES:
        if name not in selected:
            continue
        started = time.perf_counter()
        # the suites' output is decoded as UTF-8 with replacement, not with the locale codec (a child running with
        # PYTHONIOENCODING=utf-8 printed text the locale codec could not decode and run_all crashed)
        completed = subprocess.run([sys.executable, "-B", *spec], cwd=REPO, env=environment,
                                   capture_output=True, text=True, encoding="utf-8", errors="replace")
        elapsed = time.perf_counter() - started
        passed, failed, skipped = _counts(completed.stdout)
        if not failed and (completed.returncode or not passed):
            failed = 1
        rows.append((name, completed.returncode, passed, failed, skipped, elapsed))
        print(f"{name} | {completed.returncode} | {passed} | {failed} | {skipped} | {elapsed:.3f}")
        if failed:
            lines = completed.stdout.splitlines()
            named = [line for line in lines[:-3] if line.lstrip().startswith(("FAIL", "XPASS", "ERROR"))]
            tail = named[:20] + lines[-3:]
            if completed.stderr:
                tail.extend(completed.stderr.splitlines()[-3:])
            for line in tail:
                print(f"{name} output | {line}")
    return int(any(row[3] for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
