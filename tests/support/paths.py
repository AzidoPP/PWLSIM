"""Places of the source tree used by the tests: REPO (the tree root, the working directory of `python -m tests...`
runs) and TMP (its ignored scratch folder), and the removal of a scratch folder."""
import os
import shutil
import stat
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TMP = REPO / "tmp"


def remove_tree(path):
    """delete a scratch folder of this run; SIMPLIS leaves read-only .t0 / .tc files in it, which shutil.rmtree cannot
    delete on Windows without clearing the read-only flag.  Returns the number of entries left (0 = removed)."""
    def onerror(func, p, exc):
        try:
            os.chmod(p, stat.S_IWRITE)
            func(p)
        except OSError:
            pass
    shutil.rmtree(path, onerror=onerror)
    if not os.path.exists(path):
        return 0
    return sum(len(f) + len(d) for _, d, f in os.walk(path)) or 1


def module_of(path):
    """dotted module name of a file of the source tree (tests/core/test_long_run.py -> tests.core.test_long_run)"""
    rel = Path(path).resolve().relative_to(REPO).with_suffix("")
    return ".".join(rel.parts)
