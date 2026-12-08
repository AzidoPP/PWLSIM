"""Single-lane environment of the gate tools: scratch folder and thread count, the write boundary of a run, and the
engine under test (the importable pwlsim, or a source tree's src/ through --engine, tests.support.engine)."""
import os
from contextlib import contextmanager
from pathlib import Path
import shutil
import sys
import tempfile
import uuid

from tests.support.engine import origin, select  # noqa: F401  (re-exported for the tools)
from tests.support.paths import REPO, TMP

HERE = Path(__file__).resolve().parent


@contextmanager
def work_directory(parent):
    # Inherit the parent's ACL so the Windows sandbox token can reopen the directory.
    path = Path(parent) / ("harness-" + uuid.uuid4().hex)
    path.mkdir(parents=True)
    try:
        yield path
    finally:
        shutil.rmtree(path)


def environment(scratch):
    """one BLAS thread, no inherited engine cache / creep overrides, temporary files in `scratch`"""
    sys.dont_write_bytecode = True
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    for key in list(os.environ):
        if key.startswith("PWLSIM_CREEP") or key in (
                "PWLSIM_CACHE_MB", "PWLSIM_ALG_MB", "PWLSIM_MAX_EVENTS_PERIOD", "PWLSIM_REC_STEPS_MAX",
                "PWLSIM_PIECE_STEPS_FULL"):
            del os.environ[key]
    scratch = Path(scratch).resolve()
    scratch.mkdir(parents=True, exist_ok=True)
    for key in ("TMP", "TEMP", "TMPDIR"):
        os.environ[key] = str(scratch)
    tempfile.tempdir = str(scratch)


def restrict_writes(root, *extra_roots):
    """Enforce the output boundary of a run: file writes outside the given folders and child processes raise."""
    root = Path(root).resolve()
    allowed = (root, *(Path(p).resolve() for p in extra_roots))

    def target(path, fd=None, follow=True):
        if not isinstance(path, (str, bytes, os.PathLike)):
            return None
        p = Path(os.fsdecode(path))
        if not p.is_absolute() and isinstance(fd, int) and fd >= 0:
            p = Path(os.readlink(f"/proc/self/fd/{fd}")) / p
        return p.resolve() if follow else p.parent.resolve() / p.name

    def check(path, fd=None, follow=True):
        p = target(path, fd, follow)
        if p is not None and not any(p.is_relative_to(folder) for folder in allowed):
            raise PermissionError(f"harness write outside permitted output folders {allowed}: {p}")

    def audit(event, args):
        if event == "open":
            if args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND):
                check(args[0])
        elif event == "os.mkdir":
            if not target(args[0], args[2]).is_dir():
                check(args[0], args[2])
        elif event in ("os.remove", "os.rmdir"):
            check(args[0], args[1], follow=False)
        elif event in ("os.chmod", "os.utime"):
            check(args[0], args[-1])
        elif event == "os.truncate":
            check(args[0])
        elif event in ("os.rename", "os.link"):
            check(args[0], args[2], follow=event == "os.link")
            check(args[1], args[3], follow=False)
        elif event == "os.symlink":
            check(args[1], args[2], follow=False)
        elif event in ("subprocess.Popen", "os.system", "os.posix_spawn", "os.fork"):
            raise RuntimeError(f"unexpected child process: {event}")
    sys.addaudithook(audit)
