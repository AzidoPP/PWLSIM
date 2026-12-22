"""Checks of the shared canonical basis (PWLSIM_CANONICAL_PEAKS=1) against the per-query form.

    python -B -m tests.integration.test_canonical_peaks

The per-query form (PWLSIM_CANONICAL_PEAKS=per-query) rebuilds every configuration's basis (fresh levels and base-width
powers) inside each peak() / state query. The shared form uses the live tables when they are the canonical ones
by construction, else a fresh basis kept with the Result. Required: peaks and states that agree within
bars.TOOL_RESOLUTION of their scale (tests/support/bars.py) between the two forms and across cache histories (fresh,
extended power tables, cleared cache, tiny cache budget with evictions, lazy power prefix, pickle round trip), the
live tables really reused (no fresh exponential while they
are resident), the per-Result store filled once per configuration and pickled empty.
"""
import os
import pickle
import sys
from pathlib import Path

for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'
for key in ('PWLX_NATIVE', 'PWLSIM_STORAGE', 'PWLSIM_CANONICAL_PEAKS'):
    os.environ.pop(key, None)

import numpy as np  # noqa: E402
import pwlsim as P  # noqa: E402
import pwlsim.result as R  # noqa: E402
from tests.support import bars, internals  # noqa: E402
from tests.support.circuits import greinacher  # noqa: E402

NAMES = ('Lsrc.i', 'Ca1.v', 'Cd1.v')
PERIOD = [None]
CALLS = {'expm': 0}
_expm = R.expm_e


def counted_expm(*args, **kwargs):
    CALLS['expm'] += 1
    return _expm(*args, **kwargs)


R.expm_e = counted_expm


def solve(mode, lazy=False, cache_mb=None):
    os.environ['PWLSIM_CANONICAL_PEAKS'] = mode
    if lazy:
        os.environ['PWLSIM_STORAGE'] = 'lazy-powers'
    circuit, gates, t, _ = greinacher()
    PERIOD[0] = t
    # the Python backend: the checks count its exponentials and read its power tables
    sim = P.Simulator(circuit, t, gates, chunk=8, steps=80, cache_mb=cache_mb, backend='python')
    result = sim.transient(t, nsamp=44)
    os.environ.pop('PWLSIM_CANONICAL_PEAKS', None)
    os.environ.pop('PWLSIM_STORAGE', None)
    return sim, result


def observe(result):
    """Peaks of three outputs and states at 7 interior times of every piece, each with its scale: extremum times
    against the period, extremum values against the output's swing, states against the state's magnitude."""
    out = {}
    period = PERIOD[0]
    for name in NAMES:
        values = result.peak(name)
        swing = bars.scale_of(values['min'], values['max'])
        for key, value in values.items():
            out[name, key] = (np.asarray(value, dtype=float), period if key.startswith('t_') else swing)
    for k, p in enumerate(result.pieces):
        for j, f in enumerate(np.linspace(0.0, 1.0, 7)):
            z = np.asarray(result.state_at(p, f * (p.tb - p.ta)), dtype=float)
            out['state', k, j] = (z, bars.scale_of(z))
    return out


def compare(label, got, ref):
    # two computations of one result (other cache histories, other bases): bars.TOOL_RESOLUTION of the value's
    # scale (tests/support/bars.py); the set of observed items (pieces, keys) is discrete and exact
    assert got.keys() == ref.keys(), label
    bad = [k for k in ref if got[k][0].shape != ref[k][0].shape
           or not bars.agree(got[k][0], ref[k][0], scale=ref[k][1])]
    assert not bad, (label, bad[:5])
    return len(ref)


def main():
    checks = 0
    _, base = solve('per-query')
    assert getattr(base.pieces, 'peak_basis', None) == 'per-query'
    reference = observe(base)

    sim, res = solve('1')
    assert getattr(res.pieces, 'peak_basis', True) is True
    resident = {p.aid for p in res.pieces if internals.record_configurations(res)[p.aid].dyn is not None}
    assert resident, 'no resident live table to reuse'
    CALLS['expm'] = 0
    checks += compare('fresh history', observe(res), reference)
    assert CALLS['expm'] == len({p.aid for p in res.pieces} - resident), ('live tables not reused', CALLS)
    assert getattr(res, 'canonical_store', None) is None, 'store used although the live tables were resident'
    checks += 1

    for a in internals.configurations(sim):    # history: oscillation-limited extension of every power table
        if a.dyn is not None:
            internals.extend_power_table(sim, a, 3 * a.dyn.power_width())
    assert any(a.dyn is not None and a.dyn.power_width() > 8 for a in internals.configurations(sim))
    checks += compare('extended tables', observe(res), reference)

    sim.clear_cache()                          # history: retained record, no live tables
    CALLS['expm'] = 0
    checks += compare('cleared cache', observe(res), reference)
    aids = {p.aid for p in res.pieces}
    assert CALLS['expm'] == len(aids), ('store must build each configuration once', CALLS, len(aids))
    CALLS['expm'] = 0
    checks += compare('cleared cache, second pass', observe(res), reference)
    assert CALLS['expm'] == 0, ('store not reused', CALLS)
    store = res.canonical_store
    assert 'canonical_store' not in vars(res), 'the store must stay outside vars(result)'
    assert set(store) == aids and store.nbytes == sum(d.E.nbytes + d.P.nbytes for d in store.values())
    checks += 3

    restored = pickle.loads(pickle.dumps(res))
    assert len(restored.canonical_store) == 0 and restored.canonical_store.nbytes == 0, 'pickled store'
    checks += compare('pickle round trip', observe(restored), reference) + 1

    tiny = R.CanonicalBases(1)                 # bound: only the newest basis is kept
    res.canonical_store = tiny
    checks += compare('one-entry store', observe(res), reference)
    assert len(tiny) == 1
    checks += 1

    _, small = solve('1', cache_mb=0.025)      # history: evictions during the run
    checks += compare('tiny cache budget', observe(small), reference)

    lsim, lres = solve('1', lazy=True)         # lazy power prefix as the live tables
    CALLS['expm'] = 0
    checks += compare('lazy powers', observe(lres), reference)
    lresident = {p.aid for p in lres.pieces if internals.record_configurations(lres)[p.aid].dyn is not None}
    assert CALLS['expm'] == len({p.aid for p in lres.pieces} - lresident), ('lazy live tables', CALLS)
    lsim.clear_cache()
    checks += compare('lazy powers, cleared', observe(lres), reference) + 1

    _, off = solve('0')                        # option off: no frozen inputs, no store
    assert getattr(off.pieces, 'peak_inputs', None) is None
    observe(off)
    assert getattr(off, 'canonical_store', None) is None
    checks += 2
    print(f'PASS shared canonical basis: {checks} comparisons / checks against the per-query form')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
