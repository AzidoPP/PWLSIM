"""Which periodic orbit each steady-state method of the engine returns from which start: the engine rows of
tests/core/data/orbit_choice_tools.csv, recomputed.

Two hardening tanks (tests/adversarial/test_steady.py _hardening_tank): A (R1 = 0.02 ohm: stable orbits 0.0724 /
3.2687 V, unstable 3.1306 V) and B (R1 = 0.002 ohm: 0.0725 / 3.3125 V, unstable 3.0883 V), from eight starts each
(the 'start' column, states printed to 6 digits): (0, 0), (0, 1.2), (0, 1.8), the unstable orbit's state ('saddle')
and that state +-0.01 / +-0.03 along its unstable eigenvector.  Methods: the plain solve (n_init 0 and 3),
route='evolve', orbit='any', a 400 (A) / 4000 (B) period transient.  The rows of the PLECS / SIMPLIS methods are
records of those tools and are not recomputed here.

Undetermined rows: from the saddle start every method that follows the time evolution (the plain solve, route
'evolve', the transient) leaves the unstable orbit on the side the rounding of the first periods decides -- the
start is the unstable orbit to its printed digits; the side differs between platforms.  Those rows are stored with
orbit 'undetermined'; the test checks what is determined there: the result is one of the two stable orbits and the
plain solve, route='evolve' and the transient end on the same one.  Every other engine row must reproduce its
stored orbit class (amplitude to 1e-3 V) on the C++ backend; the Python backend reproduces the C++ classes on A.

usage: python -B -m tests.core.test_orbit_choice [--update]   (--update rewrites the engine rows)"""
from __future__ import annotations

from tests.support.numeric import finite_max
import os

for _v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[_v] = '1'

import csv  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

from tests.adversarial.test_steady import _hardening_tank  # noqa: E402

TABLE = Path(__file__).resolve().parent / 'data' / 'orbit_choice_tools.csv'
ORBITS = {'A': (0.02, {'small': 0.0724, 'large': 3.2687, 'unstable': 3.1306}),
          'B': (0.002, {'small': 0.0725, 'large': 3.3125, 'unstable': 3.0883})}
METHODS = ('engine steady_state n_init=0', 'engine steady_state n_init=3', 'engine route=evolve n_init=0',
           'engine orbit=any n_init=0')
SADDLE_NOTE = ('start on the unstable orbit to its printed digits: the side the time evolution leaves it on is '
               'decided by rounding (differs between platforms); determined: a stable orbit, the same for the plain '
               'solve, route=evolve and the transient')


def _start(label):
    m = re.search(r'i0 (-?[0-9.]+), q0 (-?[0-9.]+)', label)
    return {'L1.i': float(m.group(1)), 'Cq.q': float(m.group(2))}


def _classify(circuit, amplitude):
    name, ref = min(ORBITS[circuit][1].items(), key=lambda kv: abs(kv[1] - amplitude))
    return name if abs(ref - amplitude) <= 1e-3 else 'other'


def _run(sim, method, x0):
    if method.startswith('engine transient'):
        periods = int(method.split()[2])
        tr = sim.transient(periods * sim.T, x0=x0, nsamp=4)
        last = sim.transient(sim.T, x0=tr.x1, nsamp=400)
        x1 = sim.transient(sim.T, x0=last.x1, nsamp=4).x1
        closure = finite_max(abs(a - b) for a, b in zip(x1, last.x1))
        return float(last.peak('v(b)')['max']), 'last-period closure %.1e' % closure
    kw = dict(x0=x0, tol=1e-10, n_init=3 if 'n_init=3' in method else 0)
    if 'route=evolve' in method:
        kw['route'] = 'evolve'
    if 'orbit=any' in method:
        kw['orbit'] = 'any'
    r = sim.steady_state(**kw)
    fl, s = r.info['floquet'], r.info['orbit_search']
    note = '%s |mu| %.4f; route %s, left [%s], side %+d, evolve %d periods' % (
        fl['stability'], fl['mu_max'], s['route'], ', '.join('|mu| %.4f' % L['mu_max'] for L in s['left']),
        s['side'], s['evolve_periods'])
    return float(r.peak('v(b)')['max']), note


def recompute(backend, circuits=('A', 'B')):
    """{(circuit, start, method): (amplitude, orbit class, note)} of the engine rows"""
    with open(TABLE, newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    starts = {}
    for row in rows:
        starts.setdefault((row['circuit'], row['start']), None)
    out = {}
    for circuit, start in starts:
        if circuit not in circuits:
            continue
        sim = _hardening_tank(backend, R=ORBITS[circuit][0])
        x0 = _start(start)
        for method in METHODS + ('engine transient %d T' % (400 if circuit == 'A' else 4000),):
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                amp, note = _run(sim, method, x0)
            out[(circuit, start, method)] = (amp, _classify(circuit, amp), note)
    return rows, out


def test_orbit_choice(update=False):
    rows, got = recompute('cpp')
    _, got_py = recompute('python', ('A',))       # the Python backend on A (its 400-period transients)
    bad = []
    for key, (amp, orbit, note) in got_py.items():
        if got[key][1] != orbit:
            bad.append(('backends', key, got[key][1], orbit))
    saddles = sorted({(c, s) for (c, s, _) in got if s.startswith('saddle (')})
    for c, s in saddles:
        tr = [k for k in got if k[0] == c and k[1] == s and k[2].startswith('engine transient')][0]
        evolving = [(c, s, m) for m in METHODS if 'orbit=any' not in m] + [tr]
        classes = {got[k][1] for k in evolving}
        if len(classes) != 1 or classes.pop() not in ('small', 'large'):
            bad.append(('saddle', c, s, [(k[2], got[k][1]) for k in evolving]))
    if update:
        for row in rows:
            key = (row['circuit'], row['start'], row['method'])
            if key in got:
                amp, orbit, note = got[key]
                undetermined = row['start'].startswith('saddle (') and 'orbit=any' not in row['method']
                row['amplitude'] = '' if undetermined else '%.4f' % amp
                row['orbit'] = 'undetermined' if undetermined else orbit
                row['note'] = SADDLE_NOTE if undetermined else note
        with open(TABLE, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
    else:
        for row in rows:
            key = (row['circuit'], row['start'], row['method'])
            if key not in got or row['orbit'] == 'undetermined':
                continue
            if got[key][1] != row['orbit']:
                bad.append(('stored', key, row['orbit'], got[key][1]))
    assert not bad, bad
    print('[PASS] orbit choice: %d engine rows reproduced (C++; A also on Python); %d saddle starts: one stable orbit for '
          'the plain solve, route=evolve and the transient' % (len(got), len(saddles)))


def test_transient_recurrence():
    """A close return at the tail of a nonperiodic block cannot end the evolution."""
    import numpy as np
    from pwlsim.periodic import period_pattern

    def identify(samples):
        return period_pattern([(np.array([x]), bit) for x, bit in samples], np.ones(1), 1, 1e-10, evolving=True)

    for k in range(2, 9):
        block = [(j / k, 0) for j in range(k)]
        nearby = [(v + 1e-5, bit) for v, bit in block]
        # Distinct phases can approach closure gradually during the block.
        initial = [(v + 5e-4, bit) for v, bit in block]
        assert identify(initial + nearby + block)[0] == k
        assert identify([(0., 0)] * k + nearby + block + nearby) is None
        assert identify(block + nearby + block[:-1] + [(block[-1][0], 1)]) is None
    print('[PASS] subharmonic detection throughout a block of states and gates')


def main():
    test_transient_recurrence()
    try:
        test_orbit_choice(update='--update' in sys.argv)
    except AssertionError as e:
        print('[FAIL] test_orbit_choice: %s' % (e,))
        raise SystemExit(1)
    print('ALL ORBIT-CHOICE TESTS PASSED.')


if __name__ == '__main__':
    main()
