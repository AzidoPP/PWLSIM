"""Backend selection, fallback reporting and missing-library behaviour of pwlsim (the 'native' suite of run_all).

The compiled path of pwlsim is the C++ core (pwlsim/_native).  Checked here:
  - selection: Simulator(backend=...), set_backend(), PWLSIM_BACKEND, and PWLX_NATIVE=1 as the documented alias of
    the C++ backend (PWLSIM_BACKEND, when set, takes precedence); every call is counted by backend_stats(); the two
    backends give the same record;
  - fallback reporting: a C++-selected simulator that needs a Python-only feature runs on Python and says why in
    backend_stats()['fallback'];
  - missing library: with PWLSIM_CORE_LIB pointing to no file, cpp_available() is False, 'auto' runs on Python
    ('selected'), and an explicit 'cpp' request raises instead of silently using Python.
The environment cases run in child processes (the library is loaded once per process).

usage: python -B -m tests.integration.test_backend_selection"""
import json
import os
from pathlib import Path
import subprocess
import sys

from tests.support import bars
from tests.support.paths import TMP

import pwlsim as P  # noqa: E402

CHILD = r"""
import json, os, sys
import pwlsim as P
c = P.Circuit('rc')
c.V('V', 'a', '0', 1.0); c.R('R', 'a', 'b', 1e3); c.C('C', 'b', '0', 1e-6)
out = dict(available=P.cpp_available(), backend=P.get_backend())
try:
    sim = P.Simulator(c, 1e-3, {}, backend=None if sys.argv[1] == '-' else sys.argv[1])
    r = sim.transient(1e-3)
    out.update(stats=sim.backend_stats(), value=r.value('v(b)', 'end'))
except Exception as e:
    out.update(error=type(e).__name__)
print(json.dumps(out))
"""


def _child(env_update, backend='-'):
    env = {k: v for k, v in os.environ.items() if k not in ('PWLSIM_BACKEND', 'PWLX_NATIVE', 'PWLSIM_CORE_LIB')}
    env.update(env_update)
    out = subprocess.run([sys.executable, '-B', '-c', CHILD, backend], env=env,
                         capture_output=True, text=True, check=True).stdout
    return json.loads(out.strip().splitlines()[-1])


def _rc():
    c = P.Circuit('rc')
    c.V('V', 'a', '0', 1.0)
    c.R('R', 'a', 'b', 1e3)
    c.C('C', 'b', '0', 1e-6)
    return c


def test_selection():
    """explicit backends, set_backend and the environment select the backend; backend_stats counts each call; the
    two backends give the same record"""
    assert P.cpp_available(), 'the C++ core is not built (build.ps1 / build.sh)'
    values = {}
    for be in ('python', 'cpp'):
        sim = P.Simulator(_rc(), 1e-3, {}, backend=be)
        values[be] = sim.transient(1e-3).value('v(b)', 'end')
        st = sim.backend_stats()
        other = 'python' if be == 'cpp' else 'cpp'
        assert st[be] > 0 and st[other] == 0 and not st['fallback'], (be, st)
    # two backends: bars.TOOL_RESOLUTION of the 1 V source scale (tests/support/bars.py)
    bars.assert_agree(values['cpp'], values['python'], 'v(b) end', scale=1.0)
    saved = P.get_backend()
    try:
        for be in ('python', 'cpp'):
            P.set_backend(be)
            sim = P.Simulator(_rc(), 1e-3, {})
            sim.transient(1e-3)
            assert sim.backend_stats()[be] > 0, (be, sim.backend_stats())
    finally:
        P.set_backend(saved)
    env_cases = [({'PWLSIM_BACKEND': 'python'}, 'python'), ({'PWLSIM_BACKEND': 'cpp'}, 'cpp'),
                 ({'PWLX_NATIVE': '1'}, 'cpp'), ({'PWLX_NATIVE': '1', 'PWLSIM_BACKEND': 'python'}, 'python'),
                 ({}, 'cpp')]
    for env, expect in env_cases:
        out = _child(env)
        assert out['stats'][expect] > 0 and out['stats']['python' if expect == 'cpp' else 'cpp'] == 0, (env, out)
    print('PASS backend selection: explicit, set_backend, PWLSIM_BACKEND, PWLX_NATIVE=1 alias, default auto; '
          'records equal (%.3g)' % abs(values['cpp'] - values['python']))


def test_fallback_reporting():
    """a C++-selected simulator using a Python-only option runs on Python and reports the reason"""
    sim = P.Simulator(_rc(), 1e-3, {}, backend='cpp')
    sim.event_search = 'bisection'
    sim.transient(1e-3)
    st = sim.backend_stats()
    assert st['cpp'] == 0 and st['python'] > 0 and st['fallback'].get('event_search=bisection', 0) > 0, st
    print('PASS fallback reporting: %r' % (st,))


def test_missing_library():
    """no core library: not available, 'auto' runs on Python ('selected'), an explicit 'cpp' request raises"""
    missing = {'PWLSIM_CORE_LIB': str(TMP / 'no_such_core.dll')}
    auto = _child(missing)
    assert auto['available'] is False and auto['stats']['python'] > 0 and auto['stats']['cpp'] == 0, auto
    explicit = _child(missing, 'cpp')
    assert explicit.get('error') == 'RuntimeError', explicit
    alias = _child(dict(missing, PWLX_NATIVE='1'))
    assert alias.get('error') == 'RuntimeError', alias
    print('PASS missing library: auto -> Python, explicit cpp / PWLX_NATIVE=1 -> RuntimeError')


def main():
    failed = 0
    for test in (test_selection, test_fallback_reporting, test_missing_library):
        try:
            test()
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print('FAIL %s  %s: %s' % (test.__name__, type(exc).__name__, exc))
    return failed


if __name__ == '__main__':
    raise SystemExit(main())
