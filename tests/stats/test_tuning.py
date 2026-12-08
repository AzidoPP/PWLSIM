"""Analytic target solutions and infeasible bounded least squares."""
import sys
from ._check import check, run
import numpy as np
from .circuits import tank_model
from pwlx.stats import tune, tune_periodic


def test_tune_resonant_elements():
    """For half-bridge harmonics k=1,3, Im(c_drive/c_R)=q_k=(kwL-1/(kwC))/R.
    L=R(3q3-q1)/(8w), C=1/[w*(wL-Rq1)]. The orbit measures use exact Fourier
    coefficients. This independently determines both physical component values.
    """
    m = tank_model()
    p = m.parameters.named()
    def measure(r, k):
        drive = r.fourier("v(a)", k)[k]
        load = r.fourier("R.v", k)[k]
        return (drive/load).imag
    m.measures = {"q1": lambda r: measure(r, 1), "q3": lambda r: measure(r, 3)}
    q1, q3, R, w = -.6, 10., p["R"], 2*np.pi*p["f"]
    L = R*(3*q3-q1)/(8*w)
    C = 1/(w*(w*L-R*q1))
    r = tune_periodic(m, ["L", "C"], {"q1": q1, "q3": q3}, [(.001, .009), (1e-5, 9e-5)],
                      output_scale=[1., 10.], tol=1e-10)
    if not r.met_targets:
        raise AssertionError(f"normalized residual {r.residual}, {r.status}")
    return max(check(r.point, [L, C], 1e-9), check(r.value, [q1, q3], 1e-9))


def test_unreachable_target():
    """Over [0,2]×{3}, y=p1+2*p2 cannot exceed 8. Squared error to 9 is
    minimized at (2,3) with residual -1. Solver convergence must report the miss.
    """
    r = tune(lambda p: (np.array([p[0]+2*p[1]]), np.array([[1., 2.]])),
             [1., 3.], [9.], [(0., 2.), (3., 3.)], output_scale=[1.], parameter_scale=[1., 1.])
    if r.met_targets or list(r.active) != [1, 2]:
        raise AssertionError("infeasible target or feasible box face misreported")
    return max(check(r.point, [2., 3.], 1e-12), check(r.residual, [-1.], 1e-12))


if __name__ == "__main__":
    raise SystemExit(run(sys.modules[__name__]))
