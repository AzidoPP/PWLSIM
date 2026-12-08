"""Frequency-balance reconstruction for weak harmonics of a periodic waveform."""

import numpy as np

from .integrals import weighted_integral


def _window(cycles, start, width):
    turns = cycles*width
    nearest = round(turns)
    if nearest and abs(turns-nearest) <= 8*np.finfo(float).eps*abs(turns):
        return 0.
    phase = cycles*(start+width/2)
    return width*np.sinc(turns)*np.exp(-2j*np.pi*(phase-round(phase)))


class StateBalance:
    """Integrate the residual against a reference A,C before solving for a state harmonic."""

    def __init__(self, first, period, f, orders, columns, hold):
        self.first, self.period, self.columns = first, period, columns
        self.base_b = first.B[:, columns]
        self.base_d = first.D[:, columns].astype(complex)
        if first.output_rate is not None and not hold:
            self.base_d += 2j*np.pi*f*first.output_rate[:, columns]
        self.cycles = {k: k + (f*period if hold else 0.) for k in orders}
        self.frequency = {k: f+k/period for k in orders}
        self.whole = {k: _window(v, 0., 1.) for k, v in self.cycles.items()}
        self.rhs = {k: self.base_b*w for k, w in self.whole.items()}

    def interval(self, k, ph, generator, readout, initial, pre, ju, start, shift, ph0, ph1):
        n, m = self.base_b.shape
        p = len(readout)
        relative = np.zeros((n+p, len(generator)), complex)
        relative[:n, :n] = ph.A-self.first.A
        if len(generator) > n+m:
            relative[:n, n+m:] = -np.eye(n)
        relative[n:, :n] = ph.C-self.first.C
        value = np.zeros((n+p, m), complex)
        if np.any(relative):
            value = ph0*weighted_integral(generator, relative, ph.duration, self.period, shift) @ initial
        window = _window(self.cycles[k], start/self.period, ph.duration/self.period)
        jump = (ph.jump_increment @ pre+ju)/self.period
        self.rhs[k] = self.rhs[k] + value[:n] + window*(ph.B[:, self.columns]-self.base_b) + ph1*jump
        return value[n:] + window*(readout[:, n:n+m]-self.base_d)

    def complete(self, k, direct):
        a = self.first.A
        result = direct + self.whole[k]*self.base_d
        if not len(a):
            return result
        s = 2j*np.pi*self.frequency[k]
        weights = abs(a)+abs(s)*np.eye(len(a))
        row = np.max(weights, axis=1)
        if np.any(row == 0):
            return None
        col = np.max(weights/row[:, None], axis=0)
        if np.any(col == 0):
            return None
        lhs = (s*np.eye(len(a))-a)/row[:, None]/col
        if np.linalg.cond(lhs) > 1/np.sqrt(np.finfo(float).eps):
            return None
        state = np.linalg.solve(lhs, self.rhs[k]/row[:, None])/col[:, None]
        return result + self.first.C @ state
