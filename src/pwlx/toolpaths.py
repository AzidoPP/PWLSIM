"""Where the external reference tools (ngspice, SIMPLIS, PLECS) are installed: the one place that knows.

Resolution order of every tool:
  1. the environment variable (NGSPICE_EXE, SIMPLIS_EXE, PLECS_RPC, PLECS_SERVER_EXE);
  2. the JSON file named by PWLSIM_TOOLS_CONFIG, else the untracked file tools.local.json at the root of the engine's
     source tree (the folder that holds pyproject.toml, src/ and cpp/); its tracked template is
     tools.local.example.json (keys ngspice, simplis, plecs_rpc, plecs_server);
  3. PATH (ngspice_con / ngspice, simplis); PLECS has no PATH step.
A file path that does not exist counts as missing; a value in angle brackets (a template placeholder) counts as unset.

    ngspice(), simplis(), plecs_server(), simplis_examples()  -> pathlib.Path or None
    plecs_rpc()                                               -> URL string or None
    require(name)      the path / URL, or raises ToolMissing(name, searched)
    skip_reason(name)  None when the tool is found, else "ngspice not found (NGSPICE_EXE, tools.local.json, PATH)"
    version(name)      version / product string of ngspice, simplis or plecs (cached; None when unavailable)

A test whose tool is missing prints `SKIP <test name>: <skip_reason>` and returns; the gate counts those lines.
"""
from __future__ import annotations

import functools
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import xmlrpc.client

CONFIG_NAME = "tools.local.json"
TEMPLATE_NAME = "tools.local.example.json"

# name -> (environment variable, key of tools.local.json, PATH commands)
_TOOLS = {
    "ngspice": ("NGSPICE_EXE", "ngspice", ("ngspice_con", "ngspice")),
    "simplis": ("SIMPLIS_EXE", "simplis", ("simplis",)),
    "plecs_rpc": ("PLECS_RPC", "plecs_rpc", ()),
    "plecs_server": ("PLECS_SERVER_EXE", "plecs_server", ()),
}
_FILES = ("ngspice", "simplis", "plecs_server")      # tools whose value is a file path


class ToolMissing(RuntimeError):
    """A required external tool was not found; .tool is its name, .searched the places looked at."""

    def __init__(self, tool, searched):
        self.tool, self.searched = tool, tuple(searched)
        super().__init__(f"{tool} not found; searched {', '.join(self.searched)} "
                         f"(copy {TEMPLATE_NAME} to {CONFIG_NAME} and fill it in)")


def root() -> Path | None:
    """source tree root: the nearest parent of this file that holds pyproject.toml, src/ and cpp/ (None for a package
    installed outside its source tree)"""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").is_file() and (parent / "src").is_dir() and (parent / "cpp").is_dir():
            return parent
    return None


def config_path() -> Path | None:
    """the tool configuration file: $PWLSIM_TOOLS_CONFIG, else tools.local.json at the source tree root"""
    named = _set(os.environ.get("PWLSIM_TOOLS_CONFIG"))
    if named is not None:
        return Path(named)
    tree = root()
    return None if tree is None else tree / CONFIG_NAME


@functools.lru_cache(maxsize=None)
def _read_config(path: str, mtime: float) -> dict:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except ValueError as exc:
        raise RuntimeError(f"{path} is not valid JSON: {exc}") from exc
    return data if isinstance(data, dict) else {}


def _config() -> dict:
    path = config_path()
    if path is None:
        return {}
    try:
        return _read_config(str(path), path.stat().st_mtime)
    except OSError:
        return {}


def _set(value) -> str | None:
    """a configured value, or None when empty or a template placeholder"""
    if not isinstance(value, str):
        return None
    value = value.strip()
    return value if value and not (value.startswith("<") and value.endswith(">")) else None


def _places(name: str) -> tuple[str, ...]:
    env, _, commands = _TOOLS[name]
    return (env, CONFIG_NAME) + (("PATH",) if commands else ())


def _find(name: str):
    env, key, commands = _TOOLS[name]
    is_file = name in _FILES
    for value in (_set(os.environ.get(env)), _set(_config().get(key))):
        if value is None:
            continue
        if not is_file:
            return value
        if Path(value).is_file():
            return Path(value)
    for command in commands:
        found = shutil.which(command)
        if found and Path(found).is_file():
            return Path(found)
    return None


def ngspice() -> Path | None:
    return _find("ngspice")


def simplis() -> Path | None:
    return _find("simplis")


def plecs_rpc() -> str | None:
    """XML-RPC URL of a PLECS server (configured; whether it answers is Session.reachable's question)"""
    return _find("plecs_rpc")


def plecs_server() -> Path | None:
    """PLECS_server.exe: started by tests/elements/rerun_baseline.ps1 only when no server answers"""
    return _find("plecs_server")


def simplis_examples() -> Path | None:
    """<simplis install>/support/examples/SIMPLIS (simplis.exe sits in <install>/bin)"""
    exe = simplis()
    if exe is None:
        return None
    folder = exe.resolve().parent.parent / "support" / "examples" / "SIMPLIS"
    return folder if folder.is_dir() else None


_FINDERS = {"ngspice": ngspice, "simplis": simplis, "plecs_rpc": plecs_rpc, "plecs_server": plecs_server,
            "simplis_examples": simplis_examples}


def _finder(name: str):
    try:
        return _FINDERS[name]
    except KeyError:
        raise ValueError(f"unknown tool {name!r}; known: {', '.join(_FINDERS)}") from None


def _searched(name: str) -> tuple[str, ...]:
    return _places("simplis" if name == "simplis_examples" else name)


def require(name: str):
    """the path (URL for plecs_rpc) of a tool; raises ToolMissing naming the tool and the places searched"""
    found = _finder(name)()
    if found is None:
        raise ToolMissing(name, _searched(name))
    return found


def skip_reason(name: str) -> str | None:
    """None when the tool is found, else a short reason for a named SKIP line"""
    if _finder(name)() is not None:
        return None
    return f"{name} not found ({', '.join(_searched(name))})"


_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


@functools.lru_cache(maxsize=None)
def _version(name: str, where: str) -> str | None:
    if name == "ngspice":
        out = subprocess.run([where, "--version"], capture_output=True, timeout=15, creationflags=_NO_WINDOW,
                             cwd=tempfile.gettempdir()).stdout.decode(errors="replace")
        return next((ln.strip("* ").strip() for ln in out.splitlines() if "ngspice-" in ln), "unreported")
    if name == "simplis":
        m = re.fullmatch(r"SIMetrix(\d)(\d\d)", Path(where).resolve().parent.parent.name, re.I)
        return f"simplis (SIMetrix {m[1]}.{m[2]})" if m else "simplis"
    if name == "plecs_rpc":
        try:
            stats = xmlrpc.client.ServerProxy(where, allow_none=True).plecs.statistics()
        except (OSError, ValueError, xmlrpc.client.Error):
            return None
        return "PLECS " + ".".join(str(v) for v in stats.get("version", [])[:3])
    return None


def version(name: str, where=None) -> str | None:
    """ngspice: its banner line (`ngspice-46 : Circuit level simulation program`); simplis: `simplis (SIMetrix 8.40)`
    from the install folder; plecs: `PLECS 5.0.6` asked of the RPC server (None when it does not answer).  Cached.
    `where`: ask this executable / URL instead of the resolved one."""
    key = {"plecs": "plecs_rpc"}.get(name, name)
    if key not in ("ngspice", "simplis", "plecs_rpc"):
        raise ValueError(f"no version for {name!r}")
    where = where or _finder(key)()
    return None if where is None else _version(key, str(where))


if __name__ == "__main__":
    for tool in _FINDERS:
        print(f"{tool}: {_finder(tool)() or skip_reason(tool)}")
    sys.exit(0)
