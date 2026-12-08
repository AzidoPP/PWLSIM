"""A configuration keeps its identity across a cache clear (C++ core).

The C++ configuration cache keys the propagators (Dyn) by a configuration number.  trim() clears the cache at a public
call when the algebraic budget is exceeded; records of earlier calls keep their configurations (the old generation)
and evaluate their pieces through the cache's propagators.  The number is a running counter over the life of the
engine, never reused, so a propagator key names exactly one configuration:
  (a) an old record evaluated after the clear uses its own configuration's propagator (exact peaks unchanged), and
  (b) an old record evaluated first does not hand its propagator to a configuration built after the clear (the next
      run's end state unchanged).
A shared number shows on the C++ backend as (a) changed exact peaks of record A and (b) a changed end state of run B;
the Python backend holds the propagator on the configuration object itself.

test_identity_across_trigger_change: the third path that empties the C++ configuration list,
ConfigurationCache::update_triggers() (run by CppEngine.sync when the trigger signature changed, e.g. a trigger edited
in place -- no clear_cache, no trim), is covered by the same running number; the cache_stats() counters 'clears' and
'trigger_clears' next to 'trims' show that exactly this path emptied the cache.

usage: python -B -m tests.core.test_config_identity"""
from __future__ import annotations

import os
import sys


import numpy as np  # noqa: E402
import pwlsim as P  # noqa: E402

T = 10e-6
GATES_A = {'g1': [(0.0, 0.4 * T)]}
GATES_B = {'g1': [(0.5 * T, 0.9 * T)]}


def _circuit():
    c = P.Circuit('identity17')
    c.V('V1', 'in', '0', 100.0)
    c.SW('S1', 'in', 'm', 0.05, 1e6, gate='g1')
    c.D('D1', '0', 'm', vf=0.7, ron=0.01, roff=1e6)
    c.L('L1', 'm', 'o', 20e-6)
    c.C('C1', 'o', '0', 2e-6)
    c.R('R1', 'o', '0', 10.0)
    c.C('Cs', 'm', '0', 1e-9)
    return c


def _sim(be, alg_mb=128.0):
    sim = P.Simulator(_circuit(), T, GATES_A, backend=be)
    sim.options.overrides['alg_mb'] = alg_mb
    return sim


def _peaks(r):
    out = []
    for e in ('v(m)', 'L1.i', 'v(o)', 'D1.i'):
        pk = r.peak(e, exact=True)
        out += [float(v) for _, v in sorted(pk.items()) if isinstance(v, (int, float))]
    return np.array(out)


def _check_backend(be):
    other = 'cpp' if be == 'python' else 'python'
    # (a) record A evaluated after a clear and another run
    sim = _sim(be, alg_mb=0.0)                       # every public call clears the configuration cache
    rA = sim.transient(3 * T, nsamp=20)
    pA0 = _peaks(rA)
    xB0 = 0.3 * np.asarray(rA.x1, float)
    sim.set_timing(T, GATES_B)
    sim.transient(3 * T, x0=xB0, nsamp=20)
    pA1 = _peaks(rA)
    da = float(np.max(np.abs(pA1 - pA0) / np.maximum(np.abs(pA0), 1e-30)))
    assert da <= 1e-12, '%s (a): record A changed by %.3e after a clear and run B' % (be, da)
    # (b) record A evaluated after a clear, then a run in the same generation
    sim = _sim(be, alg_mb=0.0)
    rA = sim.transient(3 * T, nsamp=20)
    sim.set_timing(T, GATES_B)
    sim.transient(1e-9, x0=xB0, nsamp=2)             # a public call that clears; one configuration is built
    sim.options.overrides['alg_mb'] = 128.0          # the next calls keep this generation
    _peaks(rA)                                       # A's propagators enter the cache of the new generation
    xB = np.asarray(sim.transient(3 * T, x0=xB0, nsamp=20).x1, float)
    ref = _sim(be)
    ref.set_timing(T, GATES_B)
    xBr = np.asarray(ref.transient(3 * T, x0=xB0, nsamp=20).x1, float)
    db = float(np.max(np.abs(xB - xBr) / np.maximum(np.abs(xBr), 1e-9)))
    assert db <= 1e-12, '%s (b): run B after the evaluation of record A differs from a fresh run by %.3e' % (be, db)
    assert sim.backend_stats()[other] == 0 and ref.backend_stats()[other] == 0, '%s: the other backend ran' % be
    return da, db


def test_identity_across_clear():
    for be in ('python', 'cpp'):
        da, db = _check_backend(be)
        print('[PASS] %s: record values after a cache clear unchanged (%.1e), run after an old record evaluation '
              'equal to a fresh run (%.1e)' % (be, da, db))


# ---- the third path that empties the C++ configuration list: ConfigurationCache::update_triggers(), run by
# CppEngine.sync when the trigger signature changed (a trigger object edited in place: no clear_cache, no trim).  The
# running configuration number covers it; checked here with the trims / clears / trigger_clears counters of cache_stats()
# showing that this path, and only this one, emptied the cache.
TIMES = (0.37 * T, 1.21 * T, 2.66 * T)               # interior times of record A (C++ core value at t)


def _trigger_sim(be):
    c = _circuit()
    c.SW('S2', 'o', '0', 1e6, 1e9, gate='g2')         # driven by the trigger only (never fires: v(o) < 100 V)
    sim = P.Simulator(c, T, GATES_A, backend=be)
    sim.options.overrides['alg_mb'] = 128.0           # no trim
    tr = sim.add_trigger('over', 'v(o)', gate='g2', value=1, direction=1, const=-1e4)
    return sim, tr


def _interior(r, be):
    """values of the outputs at interior times of the record: the C++ core evaluates them through the propagators
    of the record's configurations (pwl_result_value); the Python Result has no interior value (start / end only)"""
    if be != 'cpp':
        return np.zeros(0)
    import ctypes
    out = []
    for e in ('v(m)', 'L1.i', 'v(o)'):
        ca, c0 = r._coef_arr(e)
        for t in TIMES:
            v = ctypes.c_double()
            rc = r._lib.pwl_result_value(r._handle, ca.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), c0,
                                         float(t), ctypes.byref(v))
            assert rc == 0, rc
            out.append(v.value)
    return np.array(out)


def _counts(sim):
    s = sim.cache_stats()
    return s.get('trims'), s.get('clears'), s.get('trigger_clears')     # None on a core without these counters


def _rel(a, b):
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-30))) if len(a) else 0.0


def _check_trigger_path(be):
    other = 'cpp' if be == 'python' else 'python'
    xB0 = None
    # (a) record A evaluated after the trigger signature changed and another run
    sim, tr = _trigger_sim(be)
    rA = sim.transient(3 * T, nsamp=20)
    pA0, vA0 = _peaks(rA), _interior(rA, be)
    xB0 = 0.3 * np.asarray(rA.x1, float)
    c0 = _counts(sim)
    tr.const = -2e4                                   # trigger signature changes (in place: no clear_cache)
    sim.set_timing(T, GATES_B)
    sim.transient(3 * T, x0=xB0, nsamp=20)
    c1 = _counts(sim)
    if be == 'cpp' and c0[2] is not None:
        assert c1[0] == c0[0] and c1[1] == c0[1] and c1[2] == c0[2] + 1, \
            'cpp: expected exactly one trigger clear, counts (trims, clears, trigger_clears) %r -> %r' % (c0, c1)
    pA1, vA1 = _peaks(rA), _interior(rA, be)
    da = max(_rel(pA1, pA0), _rel(vA1, vA0))
    assert da <= 1e-12, '%s (a): record A changed by %.3e after a trigger change and run B' % (be, da)
    # (b) record A evaluated after the trigger change, then a run in the same generation
    sim, tr = _trigger_sim(be)
    rA = sim.transient(3 * T, nsamp=20)
    tr.const = -2e4
    sim.set_timing(T, GATES_B)
    c0 = _counts(sim)
    sim.transient(1e-9, x0=xB0, nsamp=2)             # a public call: the sync empties the cache (update_triggers)
    c1 = _counts(sim)
    if be == 'cpp' and c0[2] is not None:
        assert c1 == (c0[0], c0[1], c0[2] + 1), 'cpp (b): counts %r -> %r' % (c0, c1)
    _peaks(rA)                                       # A's propagators enter the cache of the new generation
    _interior(rA, be)
    xB = np.asarray(sim.transient(3 * T, x0=xB0, nsamp=20).x1, float)
    ref, rtr = _trigger_sim(be)
    rtr.const = -2e4
    ref.set_timing(T, GATES_B)
    xBr = np.asarray(ref.transient(3 * T, x0=xB0, nsamp=20).x1, float)
    db = float(np.max(np.abs(xB - xBr) / np.maximum(np.abs(xBr), 1e-9)))
    assert db <= 1e-12, '%s (b): run B after the evaluation of record A differs from a fresh run by %.3e' % (be, db)
    assert sim.backend_stats()[other] == 0 and ref.backend_stats()[other] == 0, '%s: the other backend ran' % be
    return da, db, c1


def test_identity_across_trigger_change():
    for be in ('python', 'cpp'):
        da, db, c = _check_trigger_path(be)
        print('[PASS] %s: after a trigger-signature change (counts trims / clears / trigger_clears %r): record peaks '
              'and interior values unchanged (%.1e), run after an old record evaluation equal to a fresh run (%.1e)'
              % (be, c, da, db))


def main():
    failed = 0
    for test in (test_identity_across_clear, test_identity_across_trigger_change):
        try:
            test()
        except Exception as e:  # noqa: BLE001
            failed += 1
            print('[FAIL] %s: %s: %s' % (test.__name__, type(e).__name__, str(e)[:600]))
    if failed:
        raise SystemExit(1)
    print('ALL CONFIGURATION IDENTITY TESTS PASSED.')


if __name__ == '__main__':
    main()
