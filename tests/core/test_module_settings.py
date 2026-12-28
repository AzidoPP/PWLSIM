"""Compatibility: module-level settings assigned on the package (pwlsim.<NAME> = value).

User code may assign module constants, e.g. an independent check that re-solves with a 10 x finer event tolerance:
    PW.TOL_EVENT_ABS, PW.TOL_EVENT_REL = a0 / 10, r0 / 10
An assignment reaches the constants module (_compat); the settings act as follows (constants.TUNABLES / FIXED):
- TOL_EVENT_ABS / TOL_EVENT_REL take effect at the next solve of every Simulator (the timing tolerance is refreshed
  at every public call and goes to the core with the timing): info['tol_event'], info['tol_event_core'] (the value the core
  used), Result.code_stamp() 'tol_event' / 'settings';
- the other settings take effect at the next solve: the core receives them (pwl_set_tunables) before every call; the values of
  constants.py are the defaults of cpp/include/pwlsim/types.hpp;
- INF, BLAS_INFO, PWLSIM_VERSION, PACKAGE_VERSION raise AttributeError at assignment.

What the event tolerance controls (measured): the width within which events count as one instant and the
consistency bands of the configuration at an instant -- not the location of an isolated event, which is the root of
its event function refined to the state precision Simulator.bisect_rtol (default 1e-10).  A 10 x finer TOL_EVENT
leaves isolated event times unchanged (test_event_tolerance); the refinement that moves them is bisect_rtol (here
100 x finer: by ~1e-14 s)."""
from __future__ import annotations

import ctypes
import os
import re

for _v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[_v] = '1'

import pwlsim as PW  # noqa: E402
from pwlsim import _core, constants as K  # noqa: E402
from tests.support.numeric import finite_max  # noqa: E402
from tests.support.paths import REPO  # noqa: E402

T = 1e-3


def rc_rectifier():
    c = PW.Circuit('rc_rect')
    c.V('V1', 'in', '0', 10.0)
    c.SW('S', 'in', 'a', 0.1, 1e9, gate='g')
    c.R('Ra', 'a', '0', 1e3)
    c.C('Ca', 'a', '0', 1e-7)
    c.D('D1', 'a', 'o', 0.0, 1.0, 1e9)
    c.C('Co', 'o', '0', 1e-6)
    c.R('Rl', 'o', '0', 2e3)
    return c


def _sim():
    return PW.Simulator(rc_rectifier(), T, {'g': [(0.0, 0.3 * T)]})


def test_defaults_of_the_core():
    """the settings and event kinds of the package are the core's defaults, read as text from its header"""
    text = (REPO / 'cpp' / 'include' / 'pwlsim' / 'types.hpp').read_text(encoding='utf-8')
    defaults = re.findall(r'(?m)^inline double [A-Z_]+ = ([-+.\deE]+); *// (_\w+)$', text)
    assert [name for _, name in defaults] == list(K.CORE_TUNABLES), defaults
    for value, name in defaults:
        assert float(value) == getattr(K, name), (name, value)
    kinds = dict(re.findall(r'(?m)^    (EV_\w+) *= (\d+)', text))
    names = dict(re.findall(r'case (EV_\w+): *return "([^"]+)";', text))
    assert len(kinds) == len(K.EVENT_NAMES) == len(names), (kinds, names)
    for kind, number in kinds.items():
        assert getattr(K, kind) == int(number) and K.EVENT_NAMES[int(number)] == names[kind], kind
    print('[PASS] %d settings and %d event kinds as in the core' % (len(defaults), len(kinds)))


def test_fixed_names_refused():
    for n in K.FIXED:
        old = getattr(PW, n, None)
        try:
            setattr(PW, n, 1.0)
        except AttributeError as e:
            assert 'cannot be changed' in str(e), (n, str(e))
        else:
            setattr(PW, n, old)
            raise AssertionError('pwlsim.%s = ... accepted' % n)
        assert getattr(PW, n, None) is old or getattr(PW, n, None) == old, n
    print('[PASS] %d fixed names refused at assignment: %s' % (len(K.FIXED), ', '.join(sorted(K.FIXED))))


def test_settings_reach_the_solve():
    """an existing simulator: a setting assigned on the package is in force at its next solve -- the event tolerance in the
    timing and in the core (tol_event_core), the other settings in the core (pwl_get_tunables); info and stamp state them"""
    saved = {n: getattr(PW, n) for n in K.TUNABLES}
    new = {n: saved[n] * (0.1 if n.startswith('TOL_EVENT') else 0.5) for n in K.TUNABLES}
    sim, core = _sim(), (ctypes.c_double * len(K.CORE_TUNABLES))()
    try:
        before = sim.steady_state(tol=1e-10)
        for n, v in new.items():
            setattr(PW, n, v)
        after = sim.steady_state(tol=1e-10)
        assert _core.get_lib().pwl_get_tunables(core, len(core)) == 0
        assert {n: getattr(PW, n) for n in new} == new
    finally:
        for n, v in saved.items():
            setattr(PW, n, v)
    tol0 = min(saved['TOL_EVENT_ABS'], saved['TOL_EVENT_REL'] * T)
    tol1 = min(new['TOL_EVENT_ABS'], new['TOL_EVENT_REL'] * T)
    for r, tol in ((before, tol0), (after, tol1)):
        assert r.info['tol_event'] == r.info['tol_event_core'] == tol, (r.info['tol_event'], r.info['tol_event_core'], tol)
    assert after.info['settings'] == new, after.info['settings']
    assert '"tol_event":%r' % tol1 in after.code_stamp(), after.code_stamp()[-300:]
    assert dict(zip(K.CORE_TUNABLES, core)) == {n: new[n] for n in K.CORE_TUNABLES}, list(core)
    print('[PASS] settings in force at the next solve of an existing simulator (tolerance %.1e -> %.1e, and the %d core '
          'settings)' % (tol0, tol1, len(core)))


def test_event_tolerance():
    """the independent check, 10 x finer TOL_EVENT_ABS / REL: in force (reported), isolated event times unchanged (they
    are roots refined to bisect_rtol); bisect_rtol 100 x finer moves them by its order"""
    a0, r0 = PW.TOL_EVENT_ABS, PW.TOL_EVENT_REL
    times = {}
    for tag in ('default', 'fine', 'bisect'):
        sim = _sim()
        if tag == 'fine':
            PW.TOL_EVENT_ABS, PW.TOL_EVENT_REL = a0 / 10.0, r0 / 10.0
        if tag == 'bisect':
            sim.bisect_rtol = 1e-12
        try:
            r = sim.transient(3 * T)
            stamp = r.code_stamp()
        finally:
            PW.TOL_EVENT_ABS, PW.TOL_EVENT_REL = a0, r0
        times[tag] = [e['t'] for e in r.events]
        if tag == 'fine':
            assert ('"tol_event":%r' % (min(a0, r0 * T) / 10.0)) in stamp, stamp[-300:]
    d, f, b = times['default'], times['fine'], times['bisect']
    assert len(d) == len(f) == len(b) >= 6, (len(d), len(f), len(b))
    dt_fine = finite_max(abs(x - y) for x, y in zip(d, f))
    dt_bis = finite_max(abs(x - y) for x, y in zip(d, b))
    assert dt_fine <= 1e-13 * T, ('TOL_EVENT moved isolated events', dt_fine)
    assert 0.0 < dt_bis <= 1e-9 * T, ('bisect_rtol', dt_bis)
    print('[PASS] 10 x finer event tolerance in force, isolated event times unchanged (exact roots); bisect_rtol '
          '1e-12 moves them by %.1e s' % dt_bis)


def main():
    failed = 0
    for test in (test_defaults_of_the_core, test_fixed_names_refused, test_settings_reach_the_solve, test_event_tolerance):
        try:
            test()
        except Exception as e:  # noqa: BLE001
            failed += 1
            print('[FAIL] %s: %s: %s' % (test.__name__, type(e).__name__, e))
    if failed:
        raise SystemExit(1)
    print('ALL MODULE-SETTINGS TESTS PASSED.')


if __name__ == '__main__':
    main()
