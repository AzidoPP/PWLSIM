"""Monotone, invertible piecewise-linear law and its conjugate work integral ∫x dy."""

from dataclasses import dataclass, field

import numpy as np


def sample_vector(values, name, *, minimum=2):
    a = np.array(values, dtype=float, copy=True)
    if a.ndim != 1 or len(a) < minimum or not np.all(np.isfinite(a)):
        raise ValueError(f"{name} needs at least {minimum} finite sample(s) in one dimension")
    return a


@dataclass(frozen=True, eq=False)
class MonotoneTable:
    x: np.ndarray
    y: np.ndarray
    slopes: np.ndarray = field(init=False, repr=False)
    work_at_knots: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        x, y = sample_vector(self.x, "independent coordinate"), sample_vector(self.y, "response")
        if x.shape != y.shape or np.any(np.diff(x) <= 0) or np.any(np.diff(y) <= 0):
            raise ValueError("table coordinates must have equal length and increase strictly")
        zero = np.flatnonzero((x == 0) & (y == 0))
        if len(zero) != 1:
            raise ValueError("a storage table requires an explicit (0, 0) sample")
        start = zero[0]
        with np.errstate(over="ignore", under="ignore"):
            slopes = np.diff(y)/np.diff(x)
            de = (x[:-1]/2+x[1:]/2)*np.diff(y)
        work = np.zeros_like(x)
        work[start+1:] = np.cumsum(de[start:])
        work[:start] = -np.cumsum(de[:start][::-1])[::-1]
        if not np.all(np.isfinite(work)) or not np.all(np.isfinite(slopes) & (slopes > 0)):
            raise ValueError("incremental slopes and stored energy must be representable as finite values")
        for name, values in (("x", x), ("y", y), ("slopes", slopes), ("work_at_knots", work)):
            values.setflags(write=False)
            object.__setattr__(self, name, values)

    @staticmethod
    def segment(grid, value, side="right"):
        return np.clip(np.searchsorted(grid, value, side=side)-1, 0, len(grid)-2)

    @staticmethod
    def nearer(grid, i, v):
        return np.where(np.abs(v-grid[i+1]) < np.abs(v-grid[i]), i+1, i)

    def response(self, value):
        v = np.asarray(value)
        i = self.segment(self.x, v)
        a = self.nearer(self.x, i, v)
        return self.y[a]+self.slopes[i]*(v-self.x[a])

    def inverse(self, value):
        v = np.asarray(value)
        i = self.segment(self.y, v)
        a = self.nearer(self.y, i, v)
        return self.x[a]+(v-self.y[a])/self.slopes[i]

    def work(self, value):
        v = np.asarray(value)
        i = self.segment(self.x, v)
        # Use the nearer endpoint to avoid subtracting large energies close to zero.
        a = self.nearer(self.x, i, v)
        return self.work_at_knots[a]+self.slopes[i]*(v-self.x[a])*(v/2+self.x[a]/2)

    def incremental(self, value):
        i = self.segment(self.x, value, "left")
        j = self.segment(self.x, value)
        return (self.slopes[i]+self.slopes[j])/2
