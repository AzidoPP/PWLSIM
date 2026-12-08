"""Read-only views of recorded pieces and compiled configurations (measure.py, the serialization tests)."""


def signal_intervals(result, expr):
    # Public views: the expression's output row, the piece's read-only configuration
    # and the exact within-piece state. The two endpoint states preserve the
    # correct sides of a discontinuity.
    coeff, constant = result.output_coefficients(expr)
    for piece in result.pieces:
        alg = result.piece_configuration(piece)
        row = coeff @ alg.Y

        def state(t, p=piece):
            if t == p.ta:
                return p.za
            if t == p.tb:
                return p.zb
            return result.state_at(p, t - p.ta)

        yield piece.ta, piece.tb, alg.M, row, constant, state


def compiled_matrices(sim, key):
    # Public read-only configuration view (M, A, Y) for the serialization check.
    alg = sim.configuration(key)
    return alg.M, alg.A, alg.Y
