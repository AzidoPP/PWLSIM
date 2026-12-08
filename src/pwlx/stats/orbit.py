"""Implicit derivatives of a driven, one-period circuit and its recorded observables."""
from dataclasses import dataclass
import numpy as np

from .differences import ModeBoundary, NonSmoothResponse, differentiate
from .parameters import displaced
from .shooting import ShootingMap


@dataclass(frozen=True)
class Sensitivity:
    """Rows follow the state, measure or event order. Columns follow parameter order.

    value_error and time_error estimate directional stencil error at the computed tangent.
    state_error transports the fixed-state stencil estimate through the implicit solve.
    step is the finest physical parameter step used for each (map, output) column.
    """

    parameters: tuple
    states: tuple
    outputs: tuple
    point: np.ndarray
    state: np.ndarray
    value: np.ndarray
    event_times: np.ndarray
    mode: tuple
    monodromy: np.ndarray
    jacobian_method: str
    dstate: np.ndarray
    dvalue: np.ndarray
    dtime: np.ndarray
    state_error: np.ndarray
    value_error: np.ndarray
    time_error: np.ndarray
    step: np.ndarray




def sensitivities(model, values=None, *, selected=None, step=4e-3, warm=None):
    """Solve (I - M) x_p = F_p once per parameter and follow that tangent for all measures.

    M includes state-event saltations. F_p probes keep the initial state fixed.
    The output probes propagate x +/- h*x_p over one period, including changes to the
    period, event times and integration limits. step is a fraction of Parameter.scale.
    """
    point = model.parameters.vector(values)
    base = ShootingMap(model, point, model.solve(point, warm))
    return _first_order(base, step, selected)


def _first_order(base, step, selected):
    model, point = base.model, base.point
    names = model.parameters.names if selected is None else tuple(selected)
    if not names or len(set(names)) != len(names) or not set(names) <= set(model.parameters.names):
        raise ValueError("select distinct known parameters")
    indices = [model.parameters.names.index(name) for name in names]
    n, m = len(base.x), len(names)
    ny, nt = len(base.y), len(base.times)
    fp, fp_error = np.empty((n, m)), np.empty((n, m))
    steps = np.empty((2, m))
    axes = np.diag(model.parameters.scales)[indices]
    obs0 = base.observations(base.reference)
    observation_names = tuple(model.measures) + tuple(f"event time {i}" for i in range(nt))

    for j, axis in enumerate(axes):
        k = indices[j]
        def fixed(t):
            sim = model.simulator(displaced(point, t*axis))
            return base.increment(sim, base.x, base.record(sim, base.x))

        try:
            diff = differentiate(fixed, step, baseline=base.residual, scale=base.state_scale)
        except ModeBoundary as exc:
            raise ModeBoundary(f"{names[j]} at {point[k]:g}: {exc}") from exc
        except NonSmoothResponse as exc:
            raise NonSmoothResponse(exc.indices, exc.order, names=base.states, parameter=names[j]) from exc
        fp[:, j] = diff.value / axis[k]
        fp_error[:, j] = diff.error / axis[k]
        steps[0, j] = diff.step * axis[k]

    dx = base.solve(fp)
    dx_err = abs(base.solve(np.eye(n))) @ (fp_error + base.matrix_error @ abs(dx))
    dy = np.empty((ny + nt, m), dtype=np.result_type(base.y, float))
    err = np.empty((ny + nt, m))

    for j, axis in enumerate(axes):
        k = indices[j]
        def along(t):
            sim = model.simulator(displaced(point, t*axis))
            return base.observations(base.record(sim, base.x + (t * axis[k]) * dx[:, j]))

        try:
            diff = differentiate(along, step, baseline=obs0, scale=abs(obs0))
        except ModeBoundary as exc:
            raise ModeBoundary(f"{names[j]} at {point[k]:g}: {exc}") from exc
        except NonSmoothResponse as exc:
            raise NonSmoothResponse(exc.indices, exc.order, names=observation_names, parameter=names[j]) from exc
        dy[:, j] = diff.value / axis[k]
        err[:, j] = diff.error / axis[k]
        steps[1, j] = diff.step * axis[k]

    return Sensitivity(names, base.states, tuple(model.measures), point[indices], base.x,
                       base.y, base.times, base.mode, base.jac, base.method, dx, dy[:ny], dy[ny:].real,
                       dx_err, err[:ny], err[ny:], steps)


@dataclass(frozen=True)
class Curvature:
    """Hessians in physical units for the selected coordinates, ordered as parameters."""

    linear: Sensitivity
    parameters: tuple
    d2state: np.ndarray
    d2value: np.ndarray
    d2time: np.ndarray
    state_error: np.ndarray
    value_error: np.ndarray
    time_error: np.ndarray

    def quadratic_bound(self, radii):
        """Absolute bound on the local quadratic term in a symmetric parameter box."""
        r = np.asarray(radii, float)
        if r.shape != (len(self.parameters),) or not np.all(np.isfinite(r) & (r >= 0)):
            raise ValueError("one finite nonnegative radius per selected parameter is required")
        return .5 * np.einsum("kij,i,j->k", abs(self.d2value), r, r)

    def nonlinearity(self, radii):
        """Ratio of diagonal quadratic to linear change at each single-parameter radius."""
        self.quadratic_bound(radii)
        r = np.asarray(radii)
        cols = [self.linear.parameters.index(name) for name in self.parameters]
        first = abs(self.linear.dvalue[:, cols]) * r
        second = .5 * abs(self.d2value.diagonal(axis1=1, axis2=2)) * r**2
        ratio = np.divide(second, first, out=np.zeros_like(second), where=first > 0)
        ratio[(first == 0) & (second > 0)] = np.inf
        return ratio


def curvatures(model, values=None, *, selected=None, step=.012, first_step=.004, warm=None):
    """Implicit second derivatives in selected directions, with a single nominal PSS.

    Along a physical direction v, let u=(x_p v,v). The orbit's acceleration solves
    (I-M) a = D²F[u,u]. A parabolic one-period probe (x+t*x_p v+t²*a/2, p+t*v)
    yields the total output curvature. Polarization recovers mixed derivatives.
    """
    point = model.parameters.vector(values)
    base = ShootingMap(model, point, model.solve(point, warm))
    first = _first_order(base, first_step, selected)
    names = first.parameters
    indices = [model.parameters.names.index(name) for name in names]
    scales = model.parameters.scales[indices]
    axes = np.diag(model.parameters.scales)[indices]
    ny, nt, n = len(base.y), len(base.times), len(base.x)
    k = len(names)
    H = np.zeros((n + ny + nt, k, k), dtype=np.result_type(base.y, float))
    err = np.zeros(H.shape)
    Ainv = base.solve(np.eye(n))
    obs0 = base.observations(base.reference)

    def directional(v):
        vel = first.dstate @ v[indices]

        def endpoint(t):
            sim = model.simulator(displaced(point, t*v))
            state = base.x + t*vel
            return base.increment(sim, state, base.record(sim, state))

        d = differentiate(endpoint, step, center=base.residual, scale=base.state_scale)
        acc = base.solve(d.value)

        def observe(t):
            x = base.x + t * (vel + .5*t*acc)
            return base.observations(base.record(model.simulator(displaced(point, t*v)), x))

        y = differentiate(observe, step, center=obs0, scale=abs(obs0))
        return np.r_[acc, y.value], np.r_[abs(Ainv) @ (d.error + base.matrix_error @ abs(acc)), y.error]

    for i, axis in enumerate(axes):
        H[:, i, i], err[:, i, i] = directional(axis)
        for j in range(i):
            combined, combined_error = directional(axis + axes[j])
            H[:, i, j] = H[:, j, i] = (combined - H[:, i, i] - H[:, j, j]) / 2
            err[:, i, j] = err[:, j, i] = (combined_error + err[:, i, i] + err[:, j, j]) / 2
    units = np.outer(scales, scales)
    H /= units
    err /= units
    return Curvature(first, names, H[:n].real, H[n:n+ny], H[n+ny:].real, err[:n], err[n:n+ny],
                     err[n+ny:])
