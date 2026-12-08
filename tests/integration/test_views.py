"""Public read-only views return the private values byte for byte and cannot be written.

    python -B -m tests.integration.test_views
"""
import os
import sys
from pathlib import Path

for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'

import numpy as np  # noqa: E402
import pwlsim as P  # noqa: E402
from tests.support.circuits import greinacher  # noqa: E402


def same(a, b):
    if a is None or b is None:
        return a is b
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def main():
    circuit, gates, t, _ = greinacher()
    sim = P.Simulator(circuit, t, gates, chunk=8, steps=80)
    result = sim.transient(t, nsamp=44)
    checks = 0
    for expr in ('Lsrc.i', 'Ca1.v', '2*Lsrc.i - Ca1.v'):
        c, c0 = result.output_coefficients(expr)
        d, d0 = result._coef(expr)
        assert same(c, d) and c0 == d0 and c is not d, expr
        checks += 1
    for piece in result.pieces:
        view, alg = result.piece_configuration(piece), result._algs[piece.aid]
        assert view.key == alg.key and view.ev_id == tuple(alg.ev_id)
        for name in ('M', 'A', 'Y', 'Cev', 'cons_x', 'cons_u', 'cons_P'):
            value = getattr(view, name)
            assert same(value, getattr(alg, name)), name
            if isinstance(value, np.ndarray):
                assert not value.flags.writeable, name
        tau = .625 * (piece.tb - piece.ta)
        assert same(result.state_at(piece, tau), result._state_at(piece, tau))
        checks += 3
    view, alg = sim.configuration(result.final_key), sim._alg(result.final_key)
    assert same(view.M, alg.M) and same(view.Y, alg.Y) and view.key == alg.key
    try:
        view.M[0, 0] = 1.
    except ValueError:
        checks += 1
    else:
        raise AssertionError('configuration view is writable')
    print(f'PASS public views: {checks} checks against the private values')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
