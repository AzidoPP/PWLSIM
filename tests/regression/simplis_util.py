# -*- coding: utf-8 -*-
"""helpers for the verify_simplis_*.py scripts (adversarial verification of pwlx.simplis_bridge).

Deliberately independent of simplis_bridge: its own solver runner (subprocess in a fresh task-owned directory, kills
only the process it started, reports child processes of that PID read-only), its own parsers of the .t2 / .f2 / .init
/ .dbg / .err files (format from the SIMPLIS Reference Manual 8.40 ch. 7 and the files themselves).
Run directories: spice/verify_simplis/runs/<tag>_<stamp>/ (owned by verify:simplis)."""
import os
import sys
import re
import json
import time
import subprocess

import numpy as np

from tests.support.paths import TMP

RUNS = str(TMP / "spice" / "verify_simplis" / "runs")
from pwlx import toolpaths as TP  # noqa: E402

EXE = TP.simplis()     # Path or None (SIMPLIS_EXE, tools.local.json, PATH)


def available():
    return EXE is not None


def new_dir(tag):
    """fresh run directory under RUNS (never reused)"""
    os.makedirs(RUNS, exist_ok=True)
    base = os.path.join(RUNS, "%s_%s_%03d" % (tag, time.strftime("%Y%m%d_%H%M%S"), int(time.time() * 1e3) % 1000))
    d, k = base, 2
    while os.path.exists(d):
        d = "%s_%d" % (base, k)
        k += 1
    os.makedirs(d)
    return d


def children_of(pid):
    """PIDs whose parent is `pid` (read-only process listing; [] if none or the query fails)"""
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command",
                              "Get-CimInstance Win32_Process -Filter \"ParentProcessId=%d\" | "
                              "ForEach-Object { $_.ProcessId.ToString() + ' ' + $_.Name }" % int(pid)],
                             capture_output=True, text=True, timeout=60)
        return [ln.strip() for ln in out.stdout.splitlines() if ln.strip()]
    except Exception:  # noqa: BLE001
        return []


def pid_alive(pid):
    """read-only liveness query by PID (tasklist); True if a process with this PID exists"""
    out = subprocess.run(["tasklist", "/FI", "PID eq %d" % int(pid), "/NH", "/FO", "CSV"], capture_output=True,
                         text=True, timeout=60)
    return ('"%d"' % int(pid)) in out.stdout


def run_deck(text, out_dir, timeout=300.0, name="deck", watch_children=False):
    """write <name>.ckt into the (new, empty) out_dir and run 'simplis.exe <name>.ckt -f' there.
    Returns dict(rc, wall, timed_out, pid, children (seen while running, if watch_children), files, dir, path)."""
    assert os.path.isdir(out_dir) and not os.listdir(out_dir), out_dir
    path = os.path.join(out_dir, name + ".ckt")
    with open(path, "w", encoding="ascii", newline="\n") as fh:
        fh.write(text)
    t0 = time.perf_counter()
    kids = []
    with open(os.path.join(out_dir, "solver.log"), "wb") as log:
        p = subprocess.Popen([str(EXE), name + ".ckt", "-f"], cwd=out_dir, stdout=log, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL, creationflags=0x08000000)
        timed_out = False
        if watch_children:
            # poll the children of our own solver process while it runs (read-only)
            while True:
                try:
                    rc = p.wait(timeout=min(1.0, timeout))
                    break
                except subprocess.TimeoutExpired:
                    for c in children_of(p.pid):
                        if c not in kids:
                            kids.append(c)
                    if time.perf_counter() - t0 > timeout:
                        p.kill()
                        rc = p.wait()
                        timed_out = True
                        break
        else:
            try:
                rc = p.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                p.kill()               # our own process only
                rc = p.wait()
                timed_out = True
    wall = time.perf_counter() - t0
    files = sorted(os.listdir(out_dir))
    return dict(rc=rc, wall=wall, timed_out=timed_out, pid=p.pid, children=kids, files=files, dir=out_dir,
                path=path, stem=path)


# ----------------------------------------------------------------------------------------------- parsers
def read_t2(path):
    """SIMPLIS text table (.t2 / .f2): header '$$$ ... npts nvar', then index/name lines, then the numbers.
    Returns (names list incl. the abscissa, data array npts x (nvar+1))."""
    with open(path, "r", encoding="ascii", errors="replace") as fh:
        lines = fh.read().splitlines()
    h = lines[0].split()
    npts, nvar = int(h[2]), int(h[3])
    names = []
    k = 1
    # name lines: '<index> <name>' with index 0 .. nvar
    while len(names) < nvar + 1 and k < len(lines):
        f = lines[k].split()
        if len(f) >= 2 and f[0].isdigit() and int(f[0]) == len(names):
            names.append(" ".join(f[1:]))
        k += 1
    nums = np.array(" ".join(lines[k:]).split(), dtype=float)
    assert nums.size == npts * (nvar + 1), (path, nums.size, npts, nvar)
    return names, nums.reshape(npts, nvar + 1)


def read_init(path):
    """.init: lines '.INIT <name>=<value>' (17 digits for numbers)"""
    out = {}
    if not os.path.isfile(path):
        return out
    for ln in open(path, encoding="ascii", errors="replace"):
        s = ln.strip()
        if s.upper().startswith(".INIT") and "=" in s:
            k, v = s[5:].split("=", 1)
            try:
                out[k.strip()] = float(v)
            except ValueError:
                out[k.strip()] = v.strip()
    return out


def read_dbg(path):
    out = dict(succeeded=None, iterations=None, conv_exit=None, conv_required=None, failed=None, text="")
    if not os.path.isfile(path):
        return out
    txt = open(path, encoding="ascii", errors="replace").read()
    out["text"] = txt
    m = re.search(r"POP analysis succeeded after (\d+) iteration", txt)
    if m:
        out["succeeded"], out["iterations"] = True, int(m.group(1))
    m = re.search(r"POP analysis failed[^\n]*", txt)
    if m:
        out["failed"] = m.group(0).strip()
    m = re.search(r"convergence when exiting the POP analysis:\s*([-+0-9.eE]+?)\.?\s*$", txt, re.M)
    if m:
        out["conv_exit"] = float(m.group(1))
    m = re.search(r"Required POP convergence:\s*([-+0-9.eE]+)", txt)
    if m:
        out["conv_required"] = float(m.group(1))
    return out


def read_err(path):
    if not os.path.isfile(path):
        return ""
    return open(path, encoding="ascii", errors="replace").read()


def read_passes(path):
    """'PASS n: x' lines of the solver log (percent)"""
    if not os.path.isfile(path):
        return []
    txt = open(path, encoding="ascii", errors="replace").read()
    return [(int(a), float(b)) for a, b in re.findall(r"PASS\s+(\d+):\s*([-+0-9.eE]+)", txt)]


def outputs(r):
    """parsed outputs of a run_deck result"""
    st = r["stem"]
    o = dict(dbg=read_dbg(st + ".dbg"), err=read_err(st + ".err"), init=read_init(st + ".init"),
             passes=read_passes(os.path.join(r["dir"], "solver.log")))
    if os.path.isfile(st + ".t2"):
        o["t2"] = read_t2(st + ".t2")
    if os.path.isfile(st + ".f2"):
        o["f2"] = read_t2(st + ".f2")
    return o


def col(tab, name):
    names, data = tab
    return data[:, names.index(name)]


def save_json(path, obj):
    def conv(x):
        if isinstance(x, dict):
            return {str(k): conv(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [conv(v) for v in x]
        if isinstance(x, np.ndarray):
            return conv(x.tolist())
        if isinstance(x, (np.floating,)):
            return float(x)
        if isinstance(x, (np.integer,)):
            return int(x)
        if isinstance(x, complex):
            return [x.real, x.imag]
        return x
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(conv(obj), fh, indent=1)


RESULTS = []


def check(name, cond, info=""):
    """record a verification check (no assert: the scripts report all checks, then fail at the end)"""
    RESULTS.append((name, bool(cond), info))
    print("  %-70s %s  %s" % (name, "ok" if cond else "FAIL", info), flush=True)
    return bool(cond)


def finish(tag):
    nf = sum(1 for r in RESULTS if not r[1])
    print("-- %s: %d checks, %d failed" % (tag, len(RESULTS), nf), flush=True)
    return nf
