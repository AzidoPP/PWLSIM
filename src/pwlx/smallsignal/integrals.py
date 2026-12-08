"""Exponential integrals of constant-configuration output rows."""

import numpy as np
from scipy.linalg import expm


def weighted_integral(generator, rows, duration, period, shift):
    """(1/T) integral of rows exp[(G-shift I)t] from 0 to duration, including resonance."""
    n, p = len(generator), len(rows)
    block = np.zeros((n + p, n + p), dtype=complex)
    block[:n, :n] = generator * duration
    block[np.arange(n), np.arange(n)] -= shift * duration
    block[n:, :n] = rows * (duration / period)
    return expm(block)[n:, :n]
