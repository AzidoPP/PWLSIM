"""Run arguments refused by the one validation rule set (pwlsim.validate), the same way on both backends.

    python -B -m tests.core.test_run_arguments

max_iter = 0, a sample count beyond the C ABI's int32 or beyond what the process can allocate (1e12 samples: a named
InputError, not a MemoryError), an unknown side word of Result.value, a gate schedule for a gate the circuit does not
have, a gate interval longer than the period.
"""
from __future__ import annotations

import math
import os
import sys

for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(k, '1')

import pwlsim as P  # noqa: E402


def _buck(be, gates=None):
    c = P.Circuit()
    c.V('Vin', 'in', '0', 10.0)
    c.SW('S', 'in', 'sw', 0.01, math.inf, 'g')
    c.D('D', '0', 'sw', 0.0, 0.01, math.inf)
    c.L('L', 'sw', 'o', 10e-6)
    c.C('C', 'o', '0', 10e-6)
    c.R('R', 'o', '0', 5.0)
    return P.Simulator(c, 1e-5, gates if gates is not None else {'g': [(0.0, 4e-6)]}, backend=be)


def _refused(what, fn, *a, **kw):
    try:
        fn(*a, **kw)
    except P.InputError as e:
        return str(e)
    raise AssertionError('%s: not refused' % what)


def main():
    for be in ('python', 'cpp'):
        sim = _buck(be)
        m1 = _refused('max_iter 0', sim.steady_state, max_iter=0)
        assert 'max_iter' in m1, m1
        for n in (1e12, 2 ** 31):
            m2 = _refused('nsamp %g' % n, sim.steady_state, nsamp=n)
            assert 'nsamp' in m2, m2
            m3 = _refused('transient nsamp %g' % n, sim.transient, 1e-5, nsamp=n)
            assert 'nsamp' in m3, m3
        r = sim.transient(1e-5, nsamp=4)
        m4 = _refused('value middle', r.value, 'L.i', 'middle')
        assert "'start' or 'end'" in m4, m4
        assert r.value('L.i', 'end') == r.value('L.i', 'end')
        m5 = _refused('unknown gate', lambda: _buck(be, {'g': [(0.0, 4e-6)], 'h': [(0.0, 1e-6)]}).transient(1e-5))
        assert "'h'" in m5, m5
        # intervals beyond the period have one defined meaning (netlist._compile_gates): ends reduced modulo T, a
        # length >= T keeps the gate on for the whole period
        sw = lambda sch: [(round(e['t'] / 1e-5, 9), ch[2]) for e in _buck(be, {'g': sch}).transient(1e-5, nsamp=4).events
                          for ch in e['changes'] if ch[0] == 'S']       # edge times to 1e-9 T (the reduction mod T)
        assert sw([(1.2e-5, 1.6e-5)]) == sw([(2e-6, 6e-6)]), (sw([(1.2e-5, 1.6e-5)]), sw([(2e-6, 6e-6)]))
        assert sw([(0.0, 2e-5)]) == sw([(0.0, 1e-5)]), sw([(0.0, 2e-5)])
        print('[PASS] %s: max_iter 0, nsamp 1e12 / 2^31, Result.value side word, unknown gate refused by name; '
              'intervals beyond T reduced modulo T, length >= T on all period' % be)
    print('ALL RUN-ARGUMENT TESTS PASSED.')


if __name__ == '__main__':
    main()
