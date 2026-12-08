# -*- coding: utf-8 -*-
"""shared helpers for the pwlsim tests (plain scripts with asserts)"""
import os
import sys
import time
import subprocess

from pwlx import toolpaths as TP

from .paths import TMP

SPICE_DIR = str(TMP / 'spice' / 'engine_tests')    # ngspice decks and outputs of the regression tests

NGSPICE = TP.ngspice()     # Path or None (NGSPICE_EXE, tools.local.json, PATH)

RESULTS = []
SKIPPED = []     # (name, reason) of every SKIP line printed: a test whose external tool is missing
# PWLSIM_TEST_CONTINUE=1 records a failed check and goes on (summary() then fails at the end), so one run shows
# every failing check of a script instead of the first one only.
CONTINUE = os.environ.get('PWLSIM_TEST_CONTINUE', '') == '1'


def check(name, value, ref, rtol=None, atol=None):
    """record and assert |value - ref| <= atol + rtol*|ref|"""
    rtol = 0.0 if rtol is None else rtol
    atol = 0.0 if atol is None else atol
    err = abs(value - ref)
    rel = err / abs(ref) if ref != 0 else float('inf') if err else 0.0
    ok = err <= atol + rtol * abs(ref)
    RESULTS.append((name, value, ref, rel, ok))
    print('  %-52s %+.10e  ref %+.10e  rel %.2e  %s' % (name, value, ref, rel, 'ok' if ok else 'FAIL'))
    if not CONTINUE:
        assert ok, '%s: %r vs %r (rel %.3e)' % (name, value, ref, rel)
    return rel


def check_true(name, cond, info=''):
    RESULTS.append((name, cond, None, None, bool(cond)))
    print('  %-52s %s %s' % (name, 'ok' if cond else 'FAIL', info))
    if not CONTINUE:
        assert cond, name + ' ' + info


def skip(name, reason):
    """a test that cannot run here: prints `SKIP <name>: <reason>` (counted by the runners, never a pass or a failure)"""
    SKIPPED.append((name, reason))
    print('SKIP %s: %s' % (name, reason), flush=True)


def skip_without(tool, name):
    """True (after a named SKIP line) when the external tool `tool` (pwlx.toolpaths name) is not installed"""
    reason = TP.skip_reason(tool)
    if reason is not None:
        skip(name, reason)
    return reason is not None


class Timer(object):
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.dt = time.perf_counter() - self.t0


def run_ngspice(cir_path, timeout=900):
    """run ngspice in batch mode in the netlist directory; returns (stdout, stderr)."""
    exe = TP.require('ngspice')       # ToolMissing (a RuntimeError) naming the places searched; callers skip first
    d = os.path.dirname(cir_path)
    p = subprocess.run([str(exe), '-b', os.path.basename(cir_path)], cwd=d, capture_output=True,
                       text=True, timeout=timeout)
    return p.stdout, p.stderr


def read_wrdata(path, ncol):
    """ngspice wrdata ascii: columns t y1 t y2 ... -> t, [y1, y2, ...]"""
    import numpy as np
    d = np.loadtxt(path)
    t = d[:, 0]
    return t, [d[:, 2 * k + 1] for k in range(ncol)]


def parse_meas(stdout):
    """'name = value' lines of .meas output -> dict"""
    out = {}
    for line in stdout.splitlines():
        if '=' in line:
            k, _, v = line.partition('=')
            k = k.strip()
            tok = v.strip().split()
            if not tok:
                continue
            try:
                out[k] = float(tok[0])
            except ValueError:
                pass
    return out


def summary():
    n = len(RESULTS)
    bad = [r for r in RESULTS if not r[4]]
    print('-- %d checks, %d failed, %d skipped' % (n, len(bad), len(SKIPPED)))
    for r in bad:
        print('   FAILED: %s  value %r ref %r rel %r' % (r[0], r[1], r[2], r[3]))
    return not bad


import tests.support.legacy_defaults  # noqa: E402,F401  (element defaults of the tests in this folder)
