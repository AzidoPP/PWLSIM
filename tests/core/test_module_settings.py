"""Compatibility: module-level settings assigned on the package (pwlsim.<NAME> = value).

User code may assign module constants, e.g. an independent check that re-solves with a 10 x finer event tolerance:
    PW.TOL_EVENT_ABS, PW.TOL_EVENT_REL = a0 / 10, r0 / 10
An assignment reaches the layer modules that bound the name (_compat); the settings act as follows
(constants.TUNABLES / FIXED):
- TOL_EVENT_ABS / TOL_EVENT_REL take effect at the next solve of every Simulator (the timing tolerance is refreshed
  at every public call; the C++ core receives it with the timing): info['tol_event'] (both backends),
  info['tol_event_core'] (the value the C++ core used), Result.code_stamp() 'tol_event' / 'settings';
- _RTOL_G, _RTOL_R, _FLOOR, _KTRIG, _NI_KG, _NI_THG, _STIFF_WARN, _FOURIER_RTOL take effect at the next solve: the
  Python layers read their module globals, the C++ core receives them (pwl_set_tunables) before every call;
- INF, _EPS, BLAS_INFO, PWLSIM_VERSION, PACKAGE_VERSION, _THETA, _PIV_TIE raise AttributeError at assignment.
The other module-level names user code can see are tables / internal
state (_EV_NAMES, _DYN_ARRAYS, _PH_DEPTH, _PH_NONE, _SWEEP_W, _NUMPY_PRELOADED, __all__).

What the event tolerance controls (measured): the width within which events count as one instant and the
consistency bands of the configuration at an instant -- not the location of an isolated event, which is the root of
its event function refined to the state precision Simulator.bisect_rtol (default 1e-10).  A 10 x finer TOL_EVENT
leaves isolated event times unchanged (test_event_tolerance); the refinement that moves them is bisect_rtol (here
100 x finer: by ~1e-14 s, both backends alike)."""
from __future__ import annotations

from tests.support.numeric import finite_max
import os
import sys

for _v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[_v] = '1'

import pwlsim as PW  # noqa: E402

# every module-level name of the package that user code may assign, by role
SETTINGS = ('TOL_EVENT_ABS', 'TOL_EVENT_REL', '_RTOL_G', '_RTOL_R', '_FLOOR', '_KTRIG', '_NI_KG', '_NI_THG',
                 '_STIFF_WARN', '_FOURIER_RTOL', '_THETA', '_PIV_TIE')
CONSTANTS = ('INF', '_EPS', 'BLAS_INFO', 'PWLSIM_VERSION')
INTERNAL_NAMES = ('_NUMPY_PRELOADED', '__all__', '_PH_DEPTH', '_PH_NONE', '_EV_NAMES', '_DYN_ARRAYS', '_SWEEP_W')
CANONICAL = {'_RTOL_G': 'EVENT_RELATIVE_TOLERANCE', '_RTOL_R': 'RESOLUTION_RELATIVE_TOLERANCE',
             '_FLOOR': 'CIRCUIT_SCALE_FLOOR', '_KTRIG': 'UNARMED_THRESHOLD_FACTOR', '_NI_KG': 'NEAR_IDEAL_NOISE_FACTOR',
             '_NI_THG': 'NEAR_IDEAL_CURRENT_FRACTION', '_STIFF_WARN': 'STIFFNESS_WARNING_THRESHOLD',
             '_FOURIER_RTOL': 'FOURIER_RELATIVE_TOLERANCE'}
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


def _sim(be):
    sim = PW.Simulator(rc_rectifier(), T, {'g': [(0.0, 0.3 * T)]}, backend=be)
    return sim


def test_the_list():
    """every listed module-level name has a role, and every setting is either a package tunable or refused"""
    names = set(SETTINGS) | set(CONSTANTS) | set(INTERNAL_NAMES)
    from pwlsim import constants as K
    for n in SETTINGS:
        assert (n in K.TUNABLES) != (n in K.FIXED), '%s: tunable %s, fixed %s' % (n, n in K.TUNABLES, n in K.FIXED)
    for n in CONSTANTS:
        assert n in K.FIXED, n
    print('[PASS] the %d module-level names: %d tunables, %d refused, %d tables / internal state'
          % (len(names), len(K.TUNABLES), len(K.FIXED), len(INTERNAL_NAMES)))


def test_fixed_names_refused():
    from pwlsim import constants as K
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
    """an EXISTING simulator: a setting assigned on the package is in force at its next solve -- the event tolerance
    in the Python timing, in the C++ core (tol_event_core) and in info / stamp; the other tunables in the Python
    layer that reads them and in the C++ core (core_tunables)"""
    from pwlsim import constants as K
    from pwlsim import _cpp_backend as CB
    saved = {n: getattr(PW, n) for n in K.TUNABLES}
    new = {n: saved[n] * (0.1 if n.startswith('TOL_EVENT') else 0.5) for n in K.TUNABLES}
    sims = {be: _sim(be) for be in ('python', 'cpp')}
    try:
        r0 = {be: s.steady_state(tol=1e-10) for be, s in sims.items()}
        for n, v in new.items():
            setattr(PW, n, v)
        r1 = {be: s.steady_state(tol=1e-10) for be, s in sims.items()}
        core = CB.core_tunables()
        mods = {'_RTOL_G': PW.events, '_RTOL_R': PW.events, '_FLOOR': PW.events, '_KTRIG': PW.events,
                '_NI_THG': PW.events, '_FOURIER_RTOL': PW.result, '_STIFF_WARN': PW.integrate}
    finally:
        for n, v in saved.items():
            setattr(PW, n, v)
    tol0 = min(saved['TOL_EVENT_ABS'], saved['TOL_EVENT_REL'] * T)
    tol1 = min(new['TOL_EVENT_ABS'], new['TOL_EVENT_REL'] * T)
    for be in ('python', 'cpp'):
        assert r0[be].info['tol_event'] == tol0 and r1[be].info['tol_event'] == tol1, \
            (be, r0[be].info['tol_event'], r1[be].info['tol_event'])
        assert r1[be].info['settings'] == new, (be, r1[be].info['settings'])
        assert ('"tol_event":%r' % tol1) in r1[be].code_stamp() or ('"tol_event":%s' % repr(tol1)) in \
            r1[be].code_stamp(), r1[be].code_stamp()[-300:]
    assert r0['cpp'].info['tol_event_core'] == tol0 and r1['cpp'].info['tol_event_core'] == tol1, \
        (r0['cpp'].info.get('tol_event_core'), r1['cpp'].info.get('tol_event_core'))
    for n in K.CORE_TUNABLES:
        assert core[n] == new[n], ('core', n, core[n], new[n])
    for n, m in mods.items():
        assert getattr(m, CANONICAL[n]) == saved[n], ('restored', n)
    print('[PASS] settings in force at the next solve of an existing simulator on both backends (tolerance %.1e -> '
          '%.1e, core received it and the %d core settings)' % (tol0, tol1, len(K.CORE_TUNABLES)))


def test_event_tolerance():
    """the independent check, 10 x finer TOL_EVENT_ABS / REL: in force (reported), isolated event times unchanged (they
    are roots refined to bisect_rtol); bisect_rtol 100 x finer moves them by its order, both backends alike"""
    a0, r0 = PW.TOL_EVENT_ABS, PW.TOL_EVENT_REL
    times = {}
    for be in ('python', 'cpp'):
        for tag in ('default', 'fine', 'bisect'):
            sim = _sim(be)
            if tag == 'fine':
                PW.TOL_EVENT_ABS, PW.TOL_EVENT_REL = a0 / 10.0, r0 / 10.0
            if tag == 'bisect':
                sim.bisect_rtol = 1e-12
            try:
                r = sim.transient(3 * T)
                stamp = r.code_stamp()
            finally:
                PW.TOL_EVENT_ABS, PW.TOL_EVENT_REL = a0, r0
            times[be, tag] = [e['t'] for e in r.events]
            if tag == 'fine':
                assert ('"tol_event":%r' % (min(a0, r0 * T) / 10.0)) in stamp, stamp[-300:]
    for be in ('python', 'cpp'):
        d, f, b = times[be, 'default'], times[be, 'fine'], times[be, 'bisect']
        assert len(d) == len(f) == len(b) >= 6, (be, len(d), len(f), len(b))
        dt_fine = finite_max(abs(x - y) for x, y in zip(d, f))
        dt_bis = finite_max(abs(x - y) for x, y in zip(d, b))
        assert dt_fine <= 1e-13 * T, (be, 'TOL_EVENT moved isolated events', dt_fine)
        assert 0.0 < dt_bis <= 1e-9 * T, (be, 'bisect_rtol', dt_bis)
        times[be] = dt_bis
    assert times['python'] == times['cpp'], (times['python'], times['cpp'])
    print('[PASS] 10 x finer event tolerance in force, isolated event times unchanged (exact roots); bisect_rtol '
          '1e-12 moves them by %.1e s on both backends' % times['cpp'])


def main():
    failed = 0
    for test in (test_the_list, test_fixed_names_refused, test_settings_reach_the_solve, test_event_tolerance):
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
