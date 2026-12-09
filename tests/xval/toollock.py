"""Machine-wide exclusive access to one reference-tool endpoint (a PLECS XML-RPC server is one simulator shared by
every process of the machine: two runs that load and simulate models on it at the same time make it refuse the
second with 'The server is busy').

The lock is an operating-system lock on one byte of a file in one folder of the machine (LockFileEx through
msvcrt.locking on Windows, flock elsewhere), keyed by the tool and its endpoint (URL or executable path,
normalised), so every source tree and every process that uses the same endpoint waits for the same file.  The
operating system releases the lock when its process ends, however it ends, so there is no stale lock to detect, and
the file is never deleted (no delete / open race).  The holder writes its pid, host, tree and start time to a
companion file '.owner' after it has the lock; a waiter reads it only to name the holder once, and gives up after
`wait` seconds with a message naming it.

Folder: PWLSIM_LOCK_DIR if set, else %LOCALAPPDATA%\\Temp\\pwlsim-locks on Windows (the user's temporary folder,
independent of a TEMP override of one shell) and /tmp/pwlsim-locks elsewhere.
"""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
import time


def lock_dir():
    env = os.environ.get("PWLSIM_LOCK_DIR")
    if env:
        return Path(env)
    if os.name == "nt" and os.environ.get("LOCALAPPDATA"):
        return Path(os.environ["LOCALAPPDATA"]) / "Temp" / "pwlsim-locks"
    if os.name != "nt":
        return Path("/tmp") / "pwlsim-locks"
    return Path(tempfile.gettempdir()) / "pwlsim-locks"


def endpoint_key(endpoint):
    """normalised endpoint: a URL in lower case without a trailing slash; a path resolved (case-folded on Windows)"""
    text = str(endpoint).strip()
    if "://" in text:
        return text.rstrip("/").lower()
    path = os.path.abspath(os.path.expanduser(text))
    return os.path.normcase(path)


def lock_path(tool, endpoint):
    digest = hashlib.sha256(endpoint_key(endpoint).encode("utf-8")).hexdigest()[:16]
    return lock_dir() / f"{tool}-{digest}.flock"


def owner_path(path):
    return path.with_suffix(".owner")


def _try_lock(fd):
    """True when this process now holds the lock of the open file fd, False when another process holds it"""
    if os.name == "nt":
        import msvcrt
        os.lseek(fd, 0, os.SEEK_SET)
        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        except OSError:
            return False
        return True
    import fcntl
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


def _unlock(fd):
    if os.name == "nt":
        import msvcrt
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    else:
        import fcntl
        fcntl.flock(fd, fcntl.LOCK_UN)


def holder(path):
    """the record the holder of the lock file wrote, or None (none written yet, or being rewritten)"""
    try:
        info = json.loads(owner_path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return info if isinstance(info, dict) else None


@contextmanager
def tool_lock(tool, endpoint, wait=3600., poll=0.5, tree=None, out=None):
    """Hold the machine-wide lock of (tool, endpoint) for the body.  Waits up to `wait` seconds for another holder
    (one message on `out`, default stderr, naming it); TimeoutError after that."""
    path = lock_path(tool, endpoint)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = out or sys.stderr
    fd = os.open(path, os.O_CREAT | os.O_RDWR)
    try:
        deadline = time.monotonic() + wait
        reported = False
        while not _try_lock(fd):
            info = holder(path) or {}
            who = (f"pid {info.get('pid')} (tree {info.get('tree')}) since {time.ctime(info.get('since', 0))}"
                   if info else "another process")
            if time.monotonic() > deadline:
                raise TimeoutError(f"{tool} at {endpoint_key(endpoint)} is held by {who}; waited {wait:g} s "
                                   f"(lock file {path})")
            if not reported:
                print(f"waiting for {tool} at {endpoint_key(endpoint)}: held by {who} (lock file {path})",
                      file=out, flush=True)
                reported = True
            time.sleep(poll)
        try:
            me = dict(pid=os.getpid(), host=socket.gethostname(), tree=str(tree or Path.cwd()), tool=tool,
                      endpoint=endpoint_key(endpoint), since=time.time())
            owner_path(path).write_text(json.dumps(me), encoding="utf-8")
            yield path
        finally:
            _unlock(fd)
    finally:
        os.close(fd)
