"""Machine-wide exclusive access to one reference-tool endpoint (a PLECS XML-RPC server is one simulator shared by
every process of the machine: two runs that load and simulate models on it at the same time make it refuse the
second with 'The server is busy').

The lock is a file created with O_CREAT | O_EXCL (atomic on every platform) in one folder of the machine, keyed by the
tool and its endpoint (URL or executable path, normalised), so every source tree and every process that uses the
same endpoint waits for the same file.  The file holds the owner's pid, its process start time, the host name and
the tree that took it; a file whose owner process no longer exists (or whose pid was reused by another process) is
stale and is removed.  A waiter reports once who holds the lock and gives up after `wait` seconds with a message
naming the owner.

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
    return lock_dir() / f"{tool}-{digest}.lock"


def _start_time(pid):
    try:
        import psutil
        return psutil.Process(pid).create_time()
    except ImportError:
        return None
    except Exception:  # noqa: BLE001 -- no such process / access denied: treated as gone below
        return -1.0


def _owner_alive(info):
    if info.get("host") != socket.gethostname():
        return True                         # a lock folder shared with another machine: trust its owner
    pid = int(info.get("pid", 0) or 0)
    if pid <= 0:
        return False
    started = _start_time(pid)
    if started is None:                     # no psutil: only the pid can be checked
        try:
            os.kill(pid, 0) if os.name != "nt" else None
        except OSError:
            return False
        return True
    if started < 0:
        return False
    recorded = info.get("started")
    return recorded is None or abs(started - float(recorded)) < 1e-3


def _read(path):
    """the owner record, or None while the file is empty / partly written"""
    try:
        info = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return info if isinstance(info, dict) and info.get("pid") else None


def _age(path):
    try:
        return time.time() - path.stat().st_mtime
    except OSError:
        return 0.


@contextmanager
def tool_lock(tool, endpoint, wait=3600., poll=0.5, tree=None, out=None):
    """Hold the machine-wide lock of (tool, endpoint) for the body.  Waits up to `wait` seconds for another owner
    (one message on `out`, default stderr, naming it); TimeoutError after that."""
    path = lock_path(tool, endpoint)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = out or sys.stderr
    me = dict(pid=os.getpid(), started=_start_time(os.getpid()), host=socket.gethostname(),
              tree=str(tree or Path.cwd()), tool=tool, endpoint=endpoint_key(endpoint), since=time.time())
    if me["started"] is not None and me["started"] < 0:
        me["started"] = None
    deadline = time.monotonic() + wait
    reported = False
    while True:
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            info = _read(path)
            if info is None:                # being written by its owner; empty for 30 s: its writer died
                if _age(path) > 30.:
                    try:
                        path.unlink()
                    except FileNotFoundError:
                        pass
                else:
                    time.sleep(poll)
                continue
            if not _owner_alive(info):
                try:
                    path.unlink()
                except FileNotFoundError:
                    pass
                continue
            if time.monotonic() > deadline:
                raise TimeoutError(f"{tool} at {endpoint_key(endpoint)} is held by pid {info.get('pid')} "
                                   f"(tree {info.get('tree')}) since {time.ctime(info.get('since', 0))}; "
                                   f"waited {wait:g} s (lock file {path})")
            if not reported:
                print(f"waiting for {tool} at {endpoint_key(endpoint)}: held by pid {info.get('pid')} "
                      f"(tree {info.get('tree')}) since {time.ctime(info.get('since', 0))} (lock file {path})",
                      file=out, flush=True)
                reported = True
            time.sleep(poll)
            continue
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(me, fh)
        break
    try:
        yield path
    finally:
        info = _read(path)
        if info is not None and info.get("pid") == me["pid"] and info.get("since") == me["since"]:
            try:
                path.unlink()
            except FileNotFoundError:
                pass
