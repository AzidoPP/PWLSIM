"""Pseudo-arclength continuation of one-parameter periodic fixed points."""
from dataclasses import dataclass
import operator

import numpy as np
import pwlsim as P
from .differences import ModeBoundary, differentiate
from .model import SingularOrbit
from .shooting import ClockSection


@dataclass(frozen=True)
class BranchEvent:
    kind: str
    state: np.ndarray
    parameter: float
    multipliers: np.ndarray
    bracket_width: float


@dataclass(frozen=True)
class Branch:
    state: np.ndarray
    parameter: np.ndarray
    multipliers: np.ndarray
    events: tuple
    status: str


class _CorrectionError(ValueError):
    pass


def continue_branch(mapping, state, parameter, *, state_scale, parameter_scale, ds=.05,
                    steps=40, direction=1, tol=1e-11, event_tol=1e-9, detect_flip=True):
    """Trace F(x,p)=x in scaled (x,p) space, including a simple turn in p.

    mapping returns (F, F_x) or (F, F_x, F_p) in physical units. A missing parameter
    block is estimated from centred maps at fixed x. ds and event bracket_width are
    scaled Euclidean distances. A simple +1 crossing with a reversal of the parameter
    tangent identifies a fold. A -1 crossing identifies a period-doubling candidate.
    """
    x0 = np.asarray(state, float)
    sx = np.asarray(state_scale, float)
    sp, p0 = float(parameter_scale), float(parameter)
    steps = operator.index(steps)
    if (x0.ndim != 1 or not len(x0) or sx.shape != x0.shape or not np.isfinite(x0).all()
            or not np.all(np.isfinite(sx) & (sx > 0)) or not np.isfinite([p0, sp, ds, tol, event_tol]).all()
            or min(sp, ds, tol, event_tol) <= 0 or steps < 1 or direction not in (-1, 1)):
        raise ValueError("invalid fixed point, physical scales or continuation controls")
    n = len(x0)
    I = np.eye(n)
    def physical(z):
        return x0+sx*z[:-1], p0+sp*z[-1]

    def evaluate(z):
        x, p = physical(z)
        result = mapping(x, p)
        end, M = np.asarray(result[0], float), np.asarray(result[1], float)
        if end.shape != (n,) or M.shape != (n, n):
            raise ValueError("map endpoint or state Jacobian shape mismatch")
        if len(result) == 2:
            h = 2e-5*sp
            fp = (np.asarray(mapping(x, p+h)[0]) - np.asarray(mapping(x, p-h)[0]))/(2*h)
        else:
            fp = np.asarray(result[2], float)
        if fp.shape != x.shape or not all(np.isfinite(a).all() for a in (end, M, fp)):
            raise ValueError("nonfinite map blocks or incorrect parameter Jacobian shape")
        D = np.column_stack(((M-I)*sx[None, :], fp*sp))/sx[:, None]
        return (end-x)/sx, D, M

    def tangent(data, previous):
        _, s, vh = np.linalg.svd(data[1], full_matrices=True)
        if s[-1] <= 64*np.finfo(float).eps*max(1., s[0]):
            raise _CorrectionError("branch is not regular in extended state-parameter space")
        t = vh[-1]
        return -t if t @ previous < 0 else t

    def correct(predicted, normal):
        z = predicted.copy()
        data = evaluate(z)
        for _ in range(16):
            residual = np.r_[data[0], normal @ (z-predicted)]
            norm = np.linalg.norm(residual, np.inf)
            if norm <= tol:
                return z, data
            try:
                dz = np.linalg.solve(np.vstack((data[1], normal)), -residual)
            except np.linalg.LinAlgError as exc:
                raise _CorrectionError("singular arclength corrector") from exc
            for damping in (1., .5, .25, .125, .0625):
                trial = z + damping*dz
                candidate = evaluate(trial)
                err = max(np.linalg.norm(candidate[0], np.inf), abs(normal @ (trial-predicted)))
                if err < norm:
                    z, data = trial, candidate
                    break
            else:
                raise _CorrectionError("arclength corrector does not descend")
        raise _CorrectionError("arclength corrector exceeds its iteration limit")

    def sign(data, multiplier):
        return np.linalg.slogdet(data[2]-multiplier*I)[0]

    def locate(a, da, b, db, mu):
        sa, sb = sign(da, mu), sign(db, mu)
        if sa == 0:
            return a, da, 0.
        if sb == 0:
            return b, db, 0.
        for _ in range(64):
            width = np.linalg.norm(b-a)
            if width <= event_tol:
                break
            chord = (b-a)/width
            c, dc = correct((a+b)/2, chord)
            sm = sign(dc, mu)
            if sm == 0:
                return c, dc, 0.
            if sm == sa:
                a, da = c, dc
            else:
                b, db = c, dc
        width = np.linalg.norm(b-a)
        c, dc = correct((a+b)/2, (b-a)/width) if width else (a, da)
        return c, dc, width

    normal = np.zeros(n+1)
    normal[-1] = direction
    z, data = correct(np.zeros(n+1), normal)
    t = tangent(data, normal)
    points, spectra, found = [physical(z)], [np.linalg.eigvals(data[2])], []
    last_event = {}
    h, status = ds, "complete"
    failures = (_CorrectionError, ModeBoundary, SingularOrbit, P.ConvergenceError, P.SingularConfigError,
                P.ConsistencyError, P.ChatteringError)
    for _ in range(steps):
        while True:
            try:
                candidate, dc = correct(z+h*t, t)
                tc = tangent(dc, t)
                if np.linalg.norm(candidate-z) > 2*h or tc @ t < .35:
                    raise _CorrectionError("branch curvature needs a shorter step")
                events = []
                for mu in ((1, -1) if detect_flip else (1,)):
                    if sign(data, mu)*sign(dc, mu) <= 0:
                        root, dr, width = locate(z, data, candidate, dc, mu)
                        if mu in last_event and np.linalg.norm(root-last_event[mu]) < 2*event_tol:
                            continue
                        kind = ("period-doubling candidate" if mu == -1 else
                                ("fold" if t[-1]*tc[-1] <= 0 else "unit multiplier"))
                        x, p = physical(root)
                        events.append((mu, root, BranchEvent(kind, x, p, np.linalg.eigvals(dr[2]), width)))
                break
            except failures as exc:
                h /= 2
                if h < ds*2**-16:
                    status = f"{type(exc).__name__}: {exc}"
                    break
        if status != "complete":
            break
        z, data, t = candidate, dc, tc
        for mu, root, event in events:
            found.append(event)
            last_event[mu] = root
        points.append(physical(z))
        spectra.append(np.linalg.eigvals(data[2]))
        h = min(ds, h*1.4)
    return Branch(np.array([x for x, p in points]), np.array([p for x, p in points]),
                  np.asarray(spectra), tuple(found), status)


def _section(model, point, index, orbit, state_scale):
    section = ClockSection(orbit, model.nsamp)
    scales = np.asarray(state_scale, float)
    if scales.shape == (section.nphysical,):
        scales = np.r_[scales, np.full(len(section.queue), orbit.T)]
    if scales.shape != section.x.shape or not np.all(np.isfinite(scales) & (scales > 0)):
        raise ValueError("supply positive physical or augmented state scales")
    def simulator(p):
        v = point.copy()
        v[index] = p
        return model.simulator(v)
    return section, simulator, scales


def continue_periodic(model, name, *, values=None, state_scale, **options):
    """Trace the physical period map of a driven circuit, using the engine monodromy."""
    point = model.parameters.vector(values)
    j = model.parameters.names.index(name)
    orbit = model.solve(point)
    section, simulator, scales = _section(model, point, j, orbit, state_scale)
    def mapping(x, p):
        sim = simulator(p)
        rec = section.record(sim, x)
        return section.endpoint(rec), section.matrices(sim, x)[0]
    return continue_branch(mapping, section.x, point[j], state_scale=scales,
                           parameter_scale=model.parameters.scales[j], **options)


def continue_gain(model, tuning, output, *, values=None, state_scale, target_scale, **options):
    """Trace a level set of a circuit output with a free tuning coordinate.

    For physical state x, tuning f and target g, solve F(x,f)-x=0 and Y(x,f)-g=0
    together. Returned state is [x,f] and parameter is g. The augmented Jacobian
    describes this inverse operating condition. Its +1 event finds a fold in gain.
    Bare-circuit Floquet multipliers are obtained from continue_periodic.
    """
    point = model.parameters.vector(values)
    j = model.parameters.names.index(tuning)
    k = tuple(model.measures).index(output)
    orbit = model.solve(point)
    section, simulator, sx = _section(model, point, j, orbit, state_scale)
    sf = model.parameters.scales[j]
    if not np.isfinite(target_scale) or not target_scale > 0:
        raise ValueError("supply positive state and target scales")
    gain_step = sf/target_scale
    def gain(rec):
        y = model.measure(rec)[k]
        if np.imag(y) != 0:
            raise ValueError("the gain constraint needs a real scalar output")
        return float(np.real(y))

    def mapping(state, target):
        x, f = state[:-1], state[-1]
        sim = simulator(f)
        rec = section.record(sim, x)
        end, M = section.endpoint(rec), section.matrices(sim, x)[0]
        y = gain(rec)
        def tuning_probe(t):
            r = section.record(simulator(f+sf*t), x)
            return np.r_[section.endpoint(r), gain(r)]
        df = differentiate(tuning_probe, .003, scale=np.r_[sx, target_scale]).value/sf
        yx = np.empty(len(x))
        for i, axis in enumerate(np.diag(sx)):
            probe = lambda t: gain(section.record(sim, x+t*axis))
            yx[i] = differentiate(probe, .003, baseline=y, scale=target_scale).value/sx[i]
        J = np.empty((len(state), len(state)))
        J[:-1, :-1], J[:-1, -1] = M, df[:-1]
        J[-1, :-1], J[-1, -1] = -gain_step*yx, 1-gain_step*df[-1]
        return np.r_[end, f+gain_step*(target-y)], J, np.r_[np.zeros(len(x)), gain_step]

    return continue_branch(mapping, np.r_[section.x, point[j]], gain(orbit), state_scale=np.r_[sx, sf],
                           parameter_scale=target_scale, detect_flip=False, **options)
