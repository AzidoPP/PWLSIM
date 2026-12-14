"""Shared harness of the adversarial core tests.

Backend: `PWLSIM_BACKEND` (python / cpp / auto, auto = cpp when the core loads), resolved once as `BE`; tests that
compare the two backends run both regardless.  `OTHER` is the backend not under test.

Result lines (counted by tests/integration/run_all.py): `PASS <test>`, `FAIL <test>`, `XFAIL <test>` (a listed engine defect
that still fails as recorded), `XPASS <test>` (a listed defect that no longer fails: a failure of the record, update
the list and STATUS.md), `SKIP <test>: <reason>` (the test raised Skip: an external tool is not installed; counted as
skipped, not as passed, exit code unaffected).  A test listed in a module's KNOWN_DEFECTS maps to (row, exception type, message pattern) or a backend dict of such triples; the test asserts the correct behaviour, so it fails while the defect is there.
"""
from __future__ import annotations

from tests.support.numeric import available_backends
import math
import re
import os
import sys
import time
import traceback
import warnings

for _k in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np  # noqa: E402
import pwlsim as P  # noqa: E402
from pwlsim._cpp_backend import resolve_backend  # noqa: E402

INF = math.inf
BE = resolve_backend(None)
OTHER = 'python' if BE == 'cpp' else 'cpp'
BOTH = available_backends()


class Mismatch(AssertionError):
    pass


class Skip(Exception):
    """raised by a test that cannot run here (an external tool is missing); reported as `SKIP <test>: <reason>`"""


def check(what, got, ref, scale=None, rtol=1e-12):
    """max |got - ref| / scale <= rtol (scale: max |ref| unless given); returns the error"""
    got, ref = np.asarray(got, float), np.asarray(ref, float)
    if got.shape != ref.shape:
        raise Mismatch('%s: shape %s vs %s (%r vs %r)' % (what, got.shape, ref.shape, got, ref))
    sc = float(np.max(np.abs(ref))) if scale is None else float(scale)
    sc = sc if sc > 0 else 1.0
    err = float(np.max(np.abs(got - ref))) / sc if got.size else 0.0
    if not err <= rtol:
        raise Mismatch('%s: relative error %.3e > %.1e (got %r, expected %r)' % (what, err, rtol, got, ref))
    return err


def expect_error(what, kinds, fn, *a, **kw):
    """fn must raise one of `kinds` (a named engine error); returns the error"""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            out = fn(*a, **kw)
    except kinds as err:
        return err
    except Exception as err:  # noqa: BLE001
        raise Mismatch('%s: expected %s, raised %s: %s' % (
            what, '/'.join(k.__name__ for k in kinds), type(err).__name__, str(err)[:300])) from err
    raise Mismatch('%s: expected %s, returned %r' % (what, '/'.join(k.__name__ for k in kinds), _short(out)))


def _short(out):
    if hasattr(out, 'x0'):
        return 'Result(x0=%r, info residual=%r)' % (np.asarray(out.x0), out.info.get('residual'))
    return repr(out)[:200]


def quiet(fn, *a, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return fn(*a, **kw)


def only(sim, be):
    st = sim.backend_stats()
    other = 'cpp' if be == 'python' else 'python'
    if st[other] or st['fallback']:
        raise Mismatch('backend %s: the other path ran %r' % (be, st))


def events_of(r, element):
    """(t, new state) of every change of `element` in the record"""
    return [(e['t'], c[2]) for e in r.events for c in e['changes'] if c[0] == element]


def state(sim, x, name):
    return float(np.asarray(x, float)[sim.state_names.index(name)])


def run_tests(tests, known=None, argv=None):
    """run every test; prints one result line per test; returns the number of failures (FAIL + XPASS)"""
    known = known or {}
    only_names = set((argv if argv is not None else sys.argv[1:]) or ())
    missing = only_names - {test.__name__ for test in tests}
    if missing:
        raise ValueError(f'unknown tests: {sorted(missing)}')
    failed = 0
    for test in tests:
        name = test.__name__
        if only_names and name not in only_names:
            continue
        row = known.get(name)
        if isinstance(row, dict):           # a defect of one backend: {backend: STATUS row}
            row = row.get(BE)
        t0 = time.perf_counter()
        try:
            note = test()
        except Skip as skip:
            print('SKIP %s: %s' % (name, skip))
            sys.stdout.flush()
            continue
        except Exception as exc:  # noqa: BLE001
            dt = time.perf_counter() - t0
            msg = '%s: %s' % (type(exc).__name__, str(exc).replace('\n', ' ')[:400])
            if row and type(exc) is row[1] and re.search(row[2], str(exc)):
                print('XFAIL %s  [%s] %s  (%.1fs)' % (name, row[0], msg, dt))
            else:
                failed += 1
                print('FAIL %s  %s  (%.1fs)' % (name, msg, dt))
                if os.environ.get('ADV_TRACE'):
                    traceback.print_exc()
            sys.stdout.flush()
            continue
        dt = time.perf_counter() - t0
        if row:
            failed += 1
            print('XPASS %s  listed as STATUS row [%s] but passes: update KNOWN_DEFECTS and STATUS.md  (%.1fs)'
                  % (name, row, dt))
        else:
            print('PASS %s  %s  (%.1fs)' % (name, note or '', dt))
        sys.stdout.flush()
    return failed


def main(tests, known=None):
    print('backend under test: %s' % BE)
    raise SystemExit(1 if run_tests(tests, known) else 0)
