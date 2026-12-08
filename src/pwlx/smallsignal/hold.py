"""Physical clock-displacement contribution for a zero-order-held frequency input."""

import numpy as np
from scipy.linalg import expm


def moments(generator, rows, duration, period):
    """Zeroth and first moments of rows exp(Gt)/T, with time local to one interval."""
    n, p = len(generator), len(rows)
    block = np.zeros((n+2*p, n+2*p), complex)
    block[:n, :n] = generator*duration
    block[n:n+p, :n] = rows*(duration/period)
    block[n+p:, n:n+p] = np.eye(p)
    zero, complement = np.split(expm(block)[n:, :n], 2)
    return zero, duration*(zero-complement)


def phase_weight(s, shifted, period, dz):
    """shifted*T/(z-1)-1, with its cancellation-free low-frequency limit."""
    x = s*period
    if shifted == s and abs(x) < .01:
        return -x/2 + x*x/12 - x**4/720 + x**6/30240
    return shifted*period/dz - 1


def clock_integral(phase, start, shifted, period, weight, reference):
    """Integrate y0(t) exp(-shifted t) [weight + shifted t]/T on this interval.

    Integration by parts of the nominal waveform derivative includes all moving
    output steps. The constant reference drops out over the full periodic waveform.
    """
    n, p = phase.C.shape[1], len(phase.C)
    h = phase.duration
    # First evolve nominal flow and readout. Two accumulators give its zeroth and first moments.
    size = n+p
    generator = -shifted*np.eye(size, dtype=complex)
    generator[:n, :n] += phase.A
    generator[n:, :n] = phase.C
    zero, first = moments(generator, np.eye(size)[n:], h, period)
    initial = np.r_[phase.flow, phase.nominal_output-reference]
    zero, first = zero @ initial, first @ initial
    return np.exp(-shifted*start)*((weight+shifted*start)*zero + shifted*first)
