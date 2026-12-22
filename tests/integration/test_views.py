"""Public read-only views: what they return satisfies the definitions they state (output rows, the flow inside a
piece, the constraint projector), a returned container is the caller's own, and the arrays of a configuration view
cannot be written.

    python -B -m tests.integration.test_views
"""
import os

for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'

import numpy as np  # noqa: E402
from scipy.linalg import expm  # noqa: E402
import pwlsim as P  # noqa: E402
from tests.support import bars  # noqa: E402
from tests.support.circuits import greinacher  # noqa: E402

ARRAYS = ('M', 'A', 'Y', 'Cev', 'cons_x', 'cons_u', 'cons_P')


def capacitor_loop():
    """two capacitors in parallel behind a resistor: every configuration holds one constraint"""
    c = P.Circuit()
    c.V('V', 'a', 0, 1.)
    c.R('R', 'a', 'b', 1.)
    c.C('C1', 'b', 0, 1e-6)
    c.C('C2', 'b', 0, 2e-6)
    return P.Simulator(c, 1e-3, {})


def refused(call):
    try:
        call()
    except (P.InputError, ValueError):
        return True
    return False


def check_output_coefficients(sim, result):
    """y = c . Y z + c0 with the output rows of the piece's configuration is the expression of the states in z"""
    iL, vC = sim.state_names.index('Lsrc.i'), sim.state_names.index('Ca1.v')
    cases = (('Lsrc.i', lambda z: z[iL]), ('Ca1.v', lambda z: z[vC]), ('2*Lsrc.i - Ca1.v', lambda z: 2 * z[iL] - z[vC]))
    checks = 0
    for expr, value in cases:
        c, c0 = result.output_coefficients(expr)
        got, want = [], []
        for piece in result.pieces:
            z = piece.za
            got.append(c @ (result.piece_configuration(piece).Y @ z) + c0)
            want.append(value(z))
        bars.assert_agree(got, want, expr)
        kept = c.copy()
        c[:] = -7.
        again, again0 = result.output_coefficients(expr)
        assert again is not c and np.array_equal(again, kept) and again0 == c0, expr
        checks += 2
    assert refused(lambda: result.output_coefficients('nope.v'))
    return checks + 1


def check_read_only(view):
    checks = 0
    for name in ARRAYS:
        value = getattr(view, name)
        if value is None:
            continue
        assert not value.flags.writeable, name
        if value.size:
            try:
                value[(0,) * value.ndim] = 1.
            except ValueError:
                checks += 1
            else:
                raise AssertionError('%s of a configuration view is writable' % name)
    return checks


def check_pieces(sim, result):
    """a piece's view is the simulator's configuration of its key; its flow is exp(M tau); state_at follows it"""
    n = len(sim.state_names)
    checks = 0
    for piece in result.pieces:
        view = result.piece_configuration(piece)
        built = sim.configuration(view.key)
        assert view.key == built.key and view.ev_id == built.ev_id and len(view.Cev) == len(view.ev_id)
        bars.assert_agree(view.M, built.M, 'M')
        bars.assert_agree(view.Y, built.Y, 'Y')
        assert np.array_equal(view.A, view.M[:n, :n])
        assert np.array_equal(result.state_at(piece, 0.), piece.za)
        tau = .625 * (piece.tb - piece.ta)
        z = result.state_at(piece, tau)
        flow = expm(view.M * tau) @ piece.za
        for i, name in enumerate(sim.state_names):
            bars.assert_agree(z[i], flow[i], name, scale=max(abs(piece.za[i]), abs(flow[i]), 1.))
        kept = z.copy()
        z[:] = -7.
        assert np.array_equal(result.state_at(piece, tau), kept)
        checks += 7 + check_read_only(view)
    return checks


def check_constraints():
    """cons_x cons_P = I, and the recorded states satisfy cons_x x + cons_u u = 0"""
    sim = capacitor_loop()
    result = sim.transient(sim.T, nsamp=4)
    n = len(sim.state_names)
    view = sim.configuration(result.final_key)
    assert view.key == result.final_key and view.constraint_kinds == ('loop',)
    bars.assert_agree(view.cons_x @ view.cons_P, np.eye(len(view.cons_x)), 'cons_x cons_P')
    checks = 1 + check_read_only(view)
    for piece in result.pieces:
        view = result.piece_configuration(piece)
        residual = view.constraint_residual(piece.za[:n], piece.za[n:])
        bars.assert_agree(residual, np.zeros_like(residual), 'constraint', scale=1.)
        checks += 1 + check_read_only(view)
    return checks


def main():
    circuit, gates, t, _ = greinacher()
    sim = P.Simulator(circuit, t, gates, chunk=8, steps=80)
    result = sim.transient(t, nsamp=44)
    checks = check_output_coefficients(sim, result) + check_pieces(sim, result) + check_constraints()
    print(f'PASS public views: {checks} checks')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
