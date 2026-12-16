"""The reference examples (examples/) run as scripts of the installed package, each in its own process started from
the scratch folder (not from the source tree), and pass their own checks.

usage: python -B -m tests.integration.test_examples"""
import subprocess
import sys

from tests.support.paths import REPO, TMP

SCRIPTS = ("buck_netlist.py", "buck_circuit.py", "buck_small_signal.py", "user_transformer/run.py",
           # the examples of the chapters under docs/, listed in docs/README.md
           "guide_quickstart.py", "guide_elements.py", "guide_control.py", "guide_runs.py", "guide_results.py",
           "guide_ac.py", "guide_errors.py", "guide_netlist.py", "guide_analysis.py", "guide_small_signal.py",
           "guide_library.py", "guide_sweep_stats.py", "guide_performance.py")


def main():
    TMP.mkdir(exist_ok=True)
    failed = 0
    for script in SCRIPTS:
        p = subprocess.run([sys.executable, "-B", str(REPO / "examples" / script)], cwd=TMP, capture_output=True,
                           text=True, encoding="utf-8", errors="replace")
        lines = [ln for ln in p.stdout.splitlines() if ln.startswith(("PASS", "FAIL"))]
        for ln in lines:
            print(ln)
        if p.returncode or not lines:
            failed += 1
            print("FAIL %s  exit %d: %s" % (script, p.returncode, " | ".join(p.stderr.splitlines()[-3:])))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
