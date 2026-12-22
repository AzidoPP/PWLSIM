"""Checks of the lazy power prefix (PWLSIM_STORAGE=lazy-powers) against the eager tables.

    python -B -m tests.integration.test_lazy_powers

Builds the same circuit twice in one process (eager, then lazy) and requires byte-identical power rows, logical
widths, eviction charges, recorded results, peak queries and a pickle round trip of the lazy result.
"""
import os
import pickle
import sys
from pathlib import Path

for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'

import numpy as np  # noqa: E402
os.environ['PWLSIM_BACKEND'] = 'python'   # the checks read the Python backend's power tables (_LazyDyn)
import pwlsim as P  # noqa: E402
from tests.support import internals  # noqa: E402
from tests.support.circuits import greinacher  # noqa: E402


def solve(lazy):
    if lazy:
        os.environ['PWLSIM_STORAGE'] = 'lazy-powers'
    else:
        os.environ.pop('PWLSIM_STORAGE', None)
    circuit, gates, t, _ = greinacher()
    sim = P.Simulator(circuit, t, gates, chunk=8, steps=80)
    result = sim.transient(t, nsamp=44)
    os.environ.pop('PWLSIM_STORAGE', None)
    return sim, result


def peaks(result):
    return {name: result.peak(name) for name in ('Lsrc.i', 'Ca1.v', 'Cd1.v')}


def same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def main():
    eager_sim, eager = solve(False)
    lazy_sim, lazy = solve(True)
    checks = 0
    kinds = {type(d).__name__ for d in internals.built_dynamics(lazy_sim)}
    assert kinds == {'_LazyDyn'}, kinds
    for a_e, a_l in zip(internals.configurations(eager_sim), internals.configurations(lazy_sim)):
        if a_e.dyn is None or a_l.dyn is None:
            continue
        table = a_l.dyn.prefix_table
        assert a_l.dyn.power_width() == a_e.dyn.P.shape[0], 'logical width'
        assert table.logical_bytes() == a_e.dyn.P.nbytes, 'eviction charge'
        assert same(table.view, a_e.dyn.P[:table.used]), 'initialized rows'
        assert same(a_l.dyn.P, a_e.dyn.P), 'complete table'
        checks += 4
    for field in ('x0', 'x1', '_I1', '_I2'):
        assert same(getattr(eager, field), getattr(lazy, field)), field
        checks += 1
    reference = peaks(eager)
    for name, values in peaks(lazy).items():
        for key, value in values.items():
            assert same(value, reference[name][key]), (name, key)
            checks += 1
    lazy_sim.clear_cache()                      # retained record rebuilds its configurations on demand
    for name, values in peaks(lazy).items():
        for key, value in values.items():
            assert same(value, reference[name][key]), ('after clear', name, key)
            checks += 1
    _, again = solve(True)
    restored = pickle.loads(pickle.dumps(again))
    for name, values in peaks(restored).items():
        for key, value in values.items():
            assert same(value, reference[name][key]), ('pickled', name, key)
            checks += 1
    print(f'PASS lazy power prefix: {checks} byte comparisons against the eager tables')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
