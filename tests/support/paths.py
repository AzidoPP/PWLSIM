"""Places of the source tree used by the tests: REPO (the tree root, the working directory of `python -m tests...`
runs) and TMP (its ignored scratch folder)."""
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TMP = REPO / "tmp"


def module_of(path):
    """dotted module name of a file of the source tree (tests/core/test_long_run.py -> tests.core.test_long_run)"""
    rel = Path(path).resolve().relative_to(REPO).with_suffix("")
    return ".".join(rel.parts)
