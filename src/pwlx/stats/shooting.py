"""The driven one-period map, including discrete clock history and pending action times."""
import numpy as np
import pwlsim as P

from .differences import ModeBoundary, differentiate
from .model import event_signature, SingularOrbit


class ClockSection:
    """Continuous coordinates and the fixed discrete branch at clock phase zero."""

    def __init__(self, result, nsamp):
        self.nsamp = nsamp
        self.key = tuple(result.key_start)
        self.mode = event_signature(result)
        self.physical_names = tuple(result.sim.state_names)
        self.nphysical = len(self.physical_names)
        self.triggered = bool(result.sim.triggers)
        pending = result.info.get("pending", ())
        self.queue = tuple((gate, value) for time, gate, value in pending)
        self.gates = np.array([result.info["gv0"][name] for name in result.sim.net.gate_names], result.gv0.dtype)
        self.suppress = tuple(result.info.get("suppress", ()))
        self.states = self.physical_names + tuple(f"pending[{i}] {g}={v} (s)"
                                                  for i, (g, v) in enumerate(self.queue))
        self.x = np.r_[result.x0, [t for t, g, v in pending]]
        self.default_start = not self.queue and not self.suppress
        if self.triggered and self.default_start:
            natural = result.sim.transient(result.T, x0=result.x0, key0=self.key, nsamp=nsamp)
            self.default_start = np.array_equal(natural.gv0, result.gv0)
        self.reference = self.record(result.sim, self.x)
        scale = np.array([np.max(abs(self.reference.wave(name)[1]), initial=0.)
                          for name in self.physical_names])
        scale[scale == 0] = 1.
        self.state_scale = np.r_[scale, np.full(len(self.queue), result.T)]

    def start(self, z):
        if np.shape(z) != self.x.shape:
            raise ValueError("incorrect number of shooting coordinates")
        if self.default_start:
            return {}
        times = z[self.nphysical:]
        if np.any(times < 0) or np.any(np.diff(times) < 0):
            raise ModeBoundary("a pending action moves across the clock origin or another action")
        return dict(gv0=self.gates, pending0=[(t, *pair) for t, pair in zip(times, self.queue)],
                    suppress0=self.suppress)

    def record(self, sim, z):
        if tuple(sim.state_names) != self.physical_names or bool(sim.triggers) != self.triggered:
            raise ModeBoundary("parameter changes the circuit state or trigger structure")
        start = self.start(z)
        rec = sim.transient(sim.T, x0=z[:self.nphysical], key0=self.key, nsamp=self.nsamp, **start)
        mode = event_signature(rec)
        if mode != self.mode:
            raise ModeBoundary(f"event sequence changes from {self.mode!r} to {mode!r}")
        if self.triggered:
            labels = tuple((g, v) for t, g, v in rec.final_pending)
            if (labels != self.queue or tuple(rec.final_suppress) != self.suppress
                    or not np.array_equal(rec.final_gv, self.gates)):
                raise ModeBoundary("clock-boundary gate, pending-action order or re-arm state changes")
            rec.info["pwlx_start"] = dict(gv0=self.gates.copy(), pending0=start.get("pending0", ()),
                                         suppress0=start.get("suppress0", ()))
        rec.info["pwlx_key"] = self.key
        audit = rec.audit()
        if not audit["ok"]:
            raise P.ConsistencyError(f"period-map probe fails diode complementarity: {audit}")
        return rec

    def endpoint(self, rec):
        return np.r_[rec.x1, [t for t, g, v in rec.final_pending]]

    def increment(self, sim, z, rec):
        """F(z)-z from the public raw run's accumulated increments and start projection.

        The recorded endpoint supplies labelled queue times. Subtracting two absolute
        energy states would discard digits when the period is short against a time constant.
        """
        x = z[:self.nphysical]
        if self.default_start:
            raw = sim.period_map(x, self.key, jac=False)[2]
        else:
            raw = sim.transient(sim.T, x0=x, key0=self.key, record=False, **self.start(z))
        times = np.array([t for t, g, v in rec.final_pending])
        return np.r_[(raw["x_start"]-x) + raw["dx"], times-z[self.nphysical:]]

    def residual_jacobian(self, sim, z):
        """Differentiate the augmented map residual when a full engine block is unavailable."""
        columns, errors = [], []
        for i, axis in enumerate(np.diag(self.state_scale)):
            def probe(t):
                state = z+t*axis
                return self.increment(sim, state, self.record(sim, state))
            d = differentiate(probe, .003, scale=self.state_scale)
            columns.append(d.value/self.state_scale[i])
            errors.append(d.error/self.state_scale[i])
        return np.column_stack(columns), np.column_stack(errors)

    def matrices(self, sim, z):
        """Physical M, an accurate I-M, its stencil error and the derivative source."""
        I = np.eye(len(z))
        if self.default_start:
            _, M, info = sim.period_map(z, self.key, jac=True)
            if info["jac_bad"] or info.get("jac_nonsmooth"):
                raise ModeBoundary("grazing or order-dependent simultaneous event makes the monodromy undefined")
            A = I-M
            if not len(z):
                return M, A, np.zeros_like(A), "engine"
            scaled = A * self.state_scale[None, :] / self.state_scale[:, None]
            sv = np.linalg.svd(scaled, compute_uv=False)
            if sv[-1] > np.sqrt(np.finfo(float).eps)*max(1., sv[0]):
                rounding = 4*np.finfo(float).eps*(abs(M)+abs(A))
                return M, A, rounding, "engine"
            residual, error = self.residual_jacobian(sim, z)
            return M, -residual, error, "compensated map residual"
        residual, error = self.residual_jacobian(sim, z)
        return I+residual, -residual, error, "augmented map differences"


class ShootingMap(ClockSection):
    """One nominal fixed point with the scaled implicit linear solve."""

    def __init__(self, model, point, result):
        super().__init__(result, model.nsamp)
        self.model, self.point = model, point
        self.jac, A, self.matrix_error, self.method = self.matrices(result.sim, self.x)
        self.scaled_matrix = A * self.state_scale[None, :] / self.state_scale[:, None]
        if len(A):
            sv = np.linalg.svd(self.scaled_matrix, compute_uv=False)
            scaled_error = self.matrix_error * self.state_scale[None, :] / self.state_scale[:, None]
            if sv[-1] <= 64*np.finfo(float).eps*sv[0] + np.linalg.norm(scaled_error, 2):
                raise SingularOrbit("I - monodromy is singular within the map derivative resolution")
        self.y = model.measure(self.reference)
        self.times = self.event_times(self.reference)
        self.residual = self.increment(result.sim, self.x, self.reference)

    def solve(self, rhs):
        if not len(self.x):
            return np.array(rhs, copy=True)
        scale = self.state_scale if np.ndim(rhs) == 1 else self.state_scale[:, None]
        return scale*np.linalg.solve(self.scaled_matrix, rhs/scale)

    @staticmethod
    def event_times(result):
        return np.array([e["t"] for e in result.events if e["t"] > result.t0])

    def observations(self, rec):
        return np.concatenate((self.model.measure(rec), self.event_times(rec)))
