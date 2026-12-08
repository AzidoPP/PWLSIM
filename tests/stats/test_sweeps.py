"""Adaptive surveys and DOE against exact mode surfaces, resolved load dynamics and polynomials."""
import itertools
import sys
from ._check import check, run
import numpy as np
from scipy.linalg import expm
from scipy.optimize import brentq
import pwlsim as P
from pwlx.stats import (Parameter, Parameters, PeriodicModel, adaptive_sweep, factorial,
                        fit_surface, sweep_periodic)


def loaded_buck():
    p = Parameters(Parameter("load", 6., "ohm", "load"))
    def build(v):
        c = P.Circuit()
        c.V("Vg", "in", "0", 12)
        c.SW("Q", "in", "a", 0, P.INF, "g")
        c.D("D", "0", "a", 0, 0, 2e3)
        c.L("L", "a", "b", .002)
        c.R("winding", "b", "o", .18)
        c.C("C", "o", "0", .0004)
        c.R("load", "o", "0", v["load"])
        return P.Simulator(c, .001, {"g": [(0, .0004)]}, steps=24, tol_event=2e-17)
    return PeriodicModel(p, build, {"v": lambda r: r.avg("C.v")})


def ccm_valley(R):
    """While the diode conducts the dynamics have one state matrix. For x=[i,v],
    L*i'=u-r*i-v and C*v'=i-v/R. In each interval the affine fixed point is
    xe=[u/(R+r),u*R/(R+r)]. The two propagators and periodicity give x0.
    """
    r, L, C = .18, .002, .0004
    A = np.array([[-r/L, -1/L], [1/C, -1/(R*C)]])
    Eon, Eoff = expm(A*.0004), expm(A*.0006)
    xe = np.array([12., 12.*R])/(R+r)
    return np.linalg.solve(np.eye(2)-Eoff@Eon, Eoff@(np.eye(2)-Eon)@xe)[0]


def test_load_boundary():
    """CCM/DCM begins at i_L(0)=0. The independent hand-stamped matrix exponential
    root includes the capacitor ripple, winding resistance and true resistive load.
    The diode blocking shunt has zero voltage while conducting; it preserves the boundary.
    """
    ref = brentq(ccm_valley, 4., 10., xtol=1e-14)
    a = sweep_periodic(loaded_buck(), ["load"], [(4., 10.)], atol=.02,
                       boundary_tol=2e-10, max_points=512)
    if len(a.boundaries) != 1 or any(c.status == "unresolved" for c in a.cells):
        raise AssertionError(f"unexpected transition brackets {a.boundaries}")
    l, h = (p[0] for p in a.boundaries[0])
    if h-l > 2e-10:
        raise AssertionError("electrical boundary bracket is too wide")
    return check((l+h)/2, ref, 1e-9)


def test_adaptive_plane():
    """The line x=0.37+0.2*y is an exact change of mode. A quadratic smooth
    component x² has midpoint interpolation error (xhi-xlo)²/4 in each cell.
    """
    def evaluate(p):
        x, y = p
        return [x*x+y, y], x > .37+.2*y
    out = adaptive_sweep(evaluate, [(0., 1.), (0., 1.)], atol=.003, boundary_tol=.04,
                         max_change=.4, max_points=4096)
    if not out.boundaries or not any(c.status == "smooth" for c in out.cells):
        raise AssertionError("missing smooth cells or transition")
    e = 0.
    for a, b in out.boundaries:
        axis = np.flatnonzero(np.asarray(a) != b)
        if len(axis) != 1 or np.max(np.abs(np.array(a)-b)) > .04:
            raise AssertionError("invalid boundary edge")
        if (a[0]-.37-.2*a[1])*(b[0]-.37-.2*b[1]) > 0:
            raise AssertionError("edge does not contain the analytic line")
    for c in out.cells:
        if c.status == "unresolved":
            raise AssertionError("unexpected budget exhaustion")
        if c.status == "smooth":
            err = (c.high[0]-c.low[0])**2/4
            if err > .003:
                raise AssertionError("requested interpolation tolerance exceeded")
            e = max(e, err)
    return e


def test_factorial_aliases():
    """The half-fraction D=ABC has I=ABCD. Main effects are orthogonal; AB=CD.
    On a complete 2³ cube all pair interactions are orthogonal to the intercept and mains.
    """
    z = factorial(3, generators=[(0, 1, 2)])
    matrix = np.column_stack((np.ones(len(z)), z))
    return max(check(matrix.T@matrix, 8*np.eye(5), 0, 1.),
               check(z[:, 0]*z[:, 1], z[:, 2]*z[:, 3], 0),
               check(factorial(2, bounds=[(2., 4.), (10., 11.)]),
                     list(itertools.product([2., 4.], [10., 11.])), 0))


def test_response_surface():
    """Scaled coefficients must reproduce an exact physical quadratic and its derivatives.
    For a cubic fitted with a quadratic, a leave-one-out refit independently checks PRESS.
    """
    x = np.array(list(itertools.product(np.linspace(-2, 2, 5), np.linspace(4, 8, 5))))
    def outputs(p):
        a, b = p.T
        return np.column_stack((2*a*b-b*b+.4, 3*a+a*a+b))
    v = np.array([[.72, 4.3], [-.9, 6.1]])
    s = fit_surface(x, outputs(x), validation=(v, outputs(v)))
    a, b = v[0]
    errs = [check(s.predict(v), outputs(v), 1e-12), check(s.fit_rmse, [0., 0.], 1e-12, 100.),
            check(s.validation_max, [0., 0.], 1e-12, 100.),
            check(s.gradient(v[0]), [[2*b, 2*a-2*b], [3+2*a, 1]], 1e-12),
            check(s.hessian(), [[[0, 2], [2, -2]], [[2, 0], [0, 0]]], 1e-12, 1.)]
    y = x[:, 0]**3 - .2*x[:, 1]**3
    model = fit_surface(x, y)
    e = []
    for j in range(len(x)):
        keep = np.arange(len(x)) != j
        e.append(fit_surface(x[keep], y[keep]).predict(x[j])[0] - y[j])
    errs.append(check(model.loo_rmse, [np.sqrt(np.mean(np.square(e)))], 1e-12))
    return max(errs)


if __name__ == "__main__":
    raise SystemExit(run(sys.modules[__name__]))
