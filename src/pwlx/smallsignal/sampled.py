"""Discrete-time small-signal models sampled at the switching clock."""

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import eigvals, null_space
from scipy.linalg.lapack import dgebal

from .closure import ResonanceError, bounded_solution, clock_factor


def frequencies(values):
    raw = np.asarray(values)
    if np.iscomplexobj(raw) and np.any(raw.imag != 0):
        raise ValueError("frequencies must be real Hz")
    f = np.asarray(raw.real, dtype=float)
    if f.ndim > 1 or not np.all(np.isfinite(f)):
        raise ValueError("frequencies must be a finite scalar or vector in Hz")
    return f


def _channel(label, names):
    if label is None:
        if len(names) != 1:
            raise ValueError(f"select a channel from {names}")
        return 0
    return names.index(label)


def _reachable(a, b):
    """Orthonormal Krylov basis, reorthogonalized before deciding its numerical rank."""
    if not np.any(b):
        return np.empty((len(a), 0))
    v = b/np.max(abs(b))
    basis = v/np.linalg.norm(v)
    for _ in range(1, len(a)):
        image = a @ basis[:, [-1]]
        bound = np.linalg.norm(abs(a) @ abs(basis[:, [-1]]))
        for _ in range(2):
            image -= basis @ (basis.T @ image)
        norm = np.linalg.norm(image)
        if norm <= 8*len(a)*np.finfo(float).eps*bound:
            break
        basis = np.column_stack([basis, image/norm])
    return basis


@dataclass(frozen=True)
class SampledModel:
    """x[k+1]=Ax[k]+Bu[k], y[k]=Cx[k]+Du[k], with u held for period seconds."""

    A: np.ndarray
    B: np.ndarray
    C: np.ndarray
    D: np.ndarray
    period: float
    inputs: tuple
    outputs: tuple
    differences: dict = field(default_factory=dict)
    states: tuple | None = None
    map_increment: np.ndarray | None = field(default=None, repr=False)
    state_feedthrough: np.ndarray | None = field(default=None, repr=False)
    clock_impulse: np.ndarray | None = field(default=None, repr=False)

    def __post_init__(self):
        def real_matrix(value, name):
            array = np.asarray(value)
            if np.iscomplexobj(array) and np.any(array.imag != 0):
                raise ValueError(f"{name} must be real for a physical state map")
            array = np.array(array.real, dtype=float, copy=True)
            if not np.all(np.isfinite(array)):
                raise ValueError(f"{name} contains nonfinite entries")
            array.setflags(write=False)
            return array

        inputs, outputs = tuple(self.inputs), tuple(self.outputs)
        a = real_matrix(self.A, "A")
        if a.ndim != 2 or a.shape[0] != a.shape[1]:
            raise ValueError("A must be a square matrix")
        n, m, p = len(a), len(inputs), len(outputs)
        states = tuple(f"x[{i}]" for i in range(n)) if self.states is None else tuple(self.states)
        if (not m or not p or len(set(inputs)) != m or len(set(outputs)) != p
                or len(states) != n or len(set(states)) != n):
            raise ValueError("incompatible or duplicate state, input or output names")
        if not np.isfinite(self.period) or self.period <= 0:
            raise ValueError("period must be positive and finite")
        matrices = (("B", self.B, (n, m)), ("C", self.C, (p, n)), ("D", self.D, (p, m)),
                    ("map_increment", a-np.eye(n) if self.map_increment is None else self.map_increment, (n, n)),
                    ("state_feedthrough", np.zeros((n, m)) if self.state_feedthrough is None else self.state_feedthrough, (n, m)),
                    ("clock_impulse", np.zeros((p, m)) if self.clock_impulse is None else self.clock_impulse, (p, m)))
        for name, value, shape in matrices:
            matrix = real_matrix(value, name)
            if matrix.shape != shape:
                raise ValueError(f"{name} must have shape {shape}")
            object.__setattr__(self, name, matrix)
        object.__setattr__(self, "A", a)
        object.__setattr__(self, "inputs", inputs)
        object.__setattr__(self, "outputs", outputs)
        object.__setattr__(self, "states", states)
        object.__setattr__(self, "differences", dict(self.differences))

    @property
    def poles(self):
        """All state poles in the z plane, including hidden modes."""
        return np.linalg.eigvals(self.A)

    def _minimal_channel(self, u, y):
        d = self.D[y, u]
        system = np.block([[self.A, self.B[:, [u]]], [self.C[[y]], np.array([[d]])]])
        balanced, _, _, units, info = dgebal(system, scale=1, permute=0)
        if info:
            raise ValueError("unable to balance channel state units")
        a, b, c = balanced[:-1, :-1], balanced[:-1, [-1]], balanced[[-1], :-1]
        delta = self.map_increment*units[None, :-1]/units[:-1, None]
        if len(a):
            q = _reachable(a, b)
            if q.shape[1] < len(a):
                visible = c @ q
                visible[abs(visible) <= 8*len(a)*np.finfo(float).eps*(abs(c) @ abs(q))] = 0.
                a, b, c = q.T @ a @ q, q.T @ b, visible
                delta = q.T @ delta @ q
        if len(a):
            q = _reachable(a.T, c.T)
            if q.shape[1] < len(a):
                forced = q.T @ b
                forced[abs(forced) <= 8*len(a)*np.finfo(float).eps*(abs(q.T) @ abs(b))] = 0.
                a, b, c = q.T @ a @ q, forced, c @ q
                delta = q.T @ delta @ q
        return a, b, c, d, delta

    def zeros(self, *, input=None, output=None):
        """Finite SISO transfer zeros after controllability and observability reduction."""
        a, b, c, d, _ = self._minimal_channel(_channel(input, self.inputs), _channel(output, self.outputs))
        if not len(a):
            if d == 0:
                raise ValueError("zeros of an identically zero transfer are undefined")
            return np.array([], complex)
        if d != 0:
            return eigvals(a - b @ c / d)
        # For relative degree r, zero output requires Cx=...=CA^(r-1)x=0.
        # The first nonzero Markov coefficient determines the input on that subspace.
        constraints = []
        row, magnitude = c.copy(), abs(c)
        for _ in range(len(a)):
            scale = np.max(magnitude)
            if scale == 0:
                break
            row, magnitude = row/scale, magnitude/scale
            constraints.append(row.ravel())
            gain = (row @ b).item()
            rounding = 8*len(a)*np.finfo(float).eps*(magnitude @ abs(b)).item()
            if abs(gain) > rounding:
                basis = null_space(np.vstack(constraints))
                if basis.shape[1] != len(a)-len(constraints):
                    raise ValueError("channel zero dynamics are numerically unresolved")
                zero_dynamics = basis.T @ a @ basis - (basis.T @ b) @ (row @ a @ basis)/gain
                return eigvals(zero_dynamics)
            row, magnitude = row @ a, magnitude @ abs(a)
        raise ValueError("zeros of a numerically zero transfer are undefined")

    def z_response(self, z):
        """Transfer matrix C(zI-A)^−1 B + D. Last axes are output and input."""
        points = np.asarray(z, dtype=complex)
        if points.ndim > 1 or not np.all(np.isfinite(points)):
            raise ValueError("z must be a finite scalar or vector")
        return self._response(points, points-1)

    def _response(self, points, increments):
        h = np.empty((*points.shape, *self.D.shape), complex)
        for index in np.ndindex(points.shape):
            z, dz = points[index], increments[index]
            try:
                h[index] = self.C @ bounded_solution(self.A, self.map_increment, z, dz, self.B) + self.D
            except ResonanceError:
                # A driven hidden state can be unbounded while each measured transfer is finite.
                for y, u in np.ndindex(self.D.shape):
                    a, b, c, d, delta = self._minimal_channel(u, y)
                    h[index][y, u] = (c @ bounded_solution(a, delta, z, dz, b)).item() + d
        return h

    def response(self, f):
        """Stroboscopic transfer at z=exp(2 pi j f T), f in Hz."""
        return self._response(*clock_factor(frequencies(f), self.period))

    def step(self, count, *, input=None, amplitude=1.0):
        """Output deviations at k=0 through count for a held input step from rest."""
        if not isinstance(count, (int, np.integer)) or count < 0 or not np.isfinite(amplitude):
            raise ValueError("need a nonnegative integer count and a finite step amplitude")
        j = _channel(input, self.inputs)
        x = np.zeros(len(self.A))
        y = np.empty((count + 1, len(self.outputs)))
        for k in range(count + 1):
            y[k] = self.C @ x + self.D[:, j] * amplitude
            x = self.A @ x + self.B[:, j] * amplitude
        return y
