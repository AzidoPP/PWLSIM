"""Engine selection of the test runners and tools.  The engine under test is the importable pwlsim package (the
installed one, or a source tree's src/ first on PYTHONPATH).  `--engine <source tree>` runs the same command again in
a child process with that tree's src/ first on PYTHONPATH; the child checks where pwlsim came from."""
import os
from pathlib import Path
import subprocess
import sys

from .paths import REPO

MARK = "PWLSIM_ENGINE_SOURCE"


def source_of(tree):
    """the folder holding the pwlsim package of a source tree (<tree>/src) or of a package folder itself"""
    tree = Path(tree).resolve()
    for src in (tree / "src", tree):
        if (src / "pwlsim" / "__init__.py").is_file():
            return src
    raise SystemExit(f"no pwlsim package in {tree} (expected src/pwlsim/__init__.py)")


def environment(tree=None, base=None):
    """a child environment whose engine is the one of `tree` (unchanged when tree is None)"""
    env = dict(os.environ if base is None else base)
    if tree is not None:
        src = str(source_of(tree))
        rest = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p and p != src]
        env["PYTHONPATH"] = os.pathsep.join([src] + rest)
        env[MARK] = src
    return env


def origin():
    """the folder the imported pwlsim package came from (its parent: the src folder of a tree, or site-packages)"""
    import pwlsim
    return Path(pwlsim.__file__).resolve().parent.parent


def select(module, tree, argv=None):
    """None when this process runs the engine of `tree` (or tree is None): go on.  Otherwise the exit code of
    `python -B -m module argv` run with that engine (the caller returns it)."""
    if tree is None:
        return None
    src = source_of(tree)
    if os.environ.get(MARK) == str(src):
        if origin() != src:
            raise RuntimeError(f"pwlsim imported from {origin()}, selected {src}")
        return None
    argv = sys.argv[1:] if argv is None else argv
    return subprocess.call([sys.executable, "-B", "-m", module, *argv], cwd=REPO, env=environment(tree))
