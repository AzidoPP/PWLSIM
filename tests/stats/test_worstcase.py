"""Interior and corner checks with explicit global derivative or curvature enclosures."""
import itertools
import sys
from ._check import check, run
import numpy as np

from .circuits import tank_model
from pwlx.stats import (Parameter, Parameters, PeriodicModel, box_extrema, corner_extrema,
                        quadratic_extrema, sensitivities)


def test_divider_vertices():
    """Ideal regulator setpoint Vref*(1+Rt/Rb) increases in reference and top
    resistance and decreases in bottom resistance over a strictly positive box.
    Exhaustive independent enumeration checks both pruned results and their coordinates.
    """
    box = np.array([[1.21, 1.29], [950., 1050.], [470., 530.]])
    def value(x):
        return x[0]*(1+x[1]/x[2])
    a, b, count = corner_extrema(value, box, signs=[1, 1, -1])
    full = np.array(list(itertools.product(*box)))
    truth = np.array([value(x) for x in full])
    if count != 2:
        raise AssertionError("global signs should leave two opposite corners")
    return max(check([a.value, b.value], [min(truth), max(truth)], 0),
               check(a.point, full[truth.argmin()], 0), check(b.point, full[truth.argmax()], 0))


def test_quadratic_faces():
    """f=(x+y-0.3)^2+2(z-0.15)^2 over [-1,1]^3. A whole line minimizes
    the first term, while the largest independent distances are 2.3 and 1.15.
    A second concave model has a stationary constrained maximum on the x=1 face.
    """
    g = np.array([-.6, -.6, -.6])
    H = np.array([[2, 2, 0], [2, 2, 0], [0, 0, 4]])
    lo, hi = quadratic_extrema(np.zeros(3), .135, g, H, [(-1, 1)]*3)
    a, b = quadratic_extrema([0., 0.], -4.09, [4., -.6], -2*np.eye(2), [(-1, 1)]*2)
    return max(check([lo.value, hi.value], [0., 2.3**2+2*1.15**2], 1e-13, 1.),
               check(lo.point[:2].sum(), .3, 1e-13), check(lo.point[2], .15, 1e-13),
               check(b.point, [1., -.3], 1e-13), check([a.value, b.value], [-10.69, -1.], 1e-13))


def test_global_gap():
    """f=(x^2-1)^2 on [-1.6,1.45]. Min=0 at +/-1, max at -1.6.
    The exact second derivative 12*x²-4 supplies a rigorous subbox enclosure.
    A capped search must give a gap covering the discrepancy or finish with a certificate.
    """
    def oracle(x):
        z = x[0]
        return (z*z-1)**2, np.array([4*z*(z*z-1)])
    def enclosure(l, h):
        return [[max(4., abs(12*l[0]**2-4), abs(12*h[0]**2-4))]]
    refmax = (1.6**2-1)**2
    e = 0.
    for limit in (1, 256):
        a = box_extrema(oracle, [(-1.6, 1.45)], hessian_bound=enclosure, tolerance=1e-10,
                        max_boxes=limit)
        for est, truth in ((a.minimum, 0.), (a.maximum, refmax)):
            if abs(est.value-truth) > est.gap+2e-14:
                raise AssertionError("reported global gap excludes exact extremum")
            if limit == 256 and est.status != "certified":
                raise AssertionError(f"missing certification, residual gap {est.gap}")
            e = max(e, check(est.value, truth, 1e-9, 1.))
    return e


def test_resonant_interior():
    """Series tank gain at its switching fundamental is G=(1+q²)^(-1/2),
    q=(wL-1/(wC))/R. Peak at L*=1/(w²C), and |G_LL| <= (w/R)^2 everywhere.
    Search uses the circuit's Fourier gain and implicit gradient. The certificate
    includes margins for the numerical value (1e-12) and the gradient (1e-6/H).
    """
    tank = tank_model()
    p = tank.parameters.named()
    w, R, C = 2*np.pi*p["f"], p["R"], p["C"]
    Lstar = 1/(w*w*C)
    limits = [[.8*Lstar, 1.13*Lstar]]
    m = PeriodicModel(Parameters(Parameter("L", p["L"], "H")),
                      lambda v: tank.build({**p, **v}),
                      {"gain": lambda r: np.pi*abs(r.fourier("R.v", 1)[1])/p["U"]})
    def oracle(x):
        s = sensitivities(m, x)
        return s.value[0], s.dvalue[0]
    found = box_extrema(oracle, limits, hessian_bound=[[(w/R)**2]], tolerance=2e-8,
                        value_error=1e-12, gradient_error=[1e-6])
    if found.maximum.status != "certified" or found.corner_max.value >= .99:
        raise AssertionError("corner search or peak certificate is inconsistent")
    fmin = 1/np.sqrt(1+((w*limits[0][0]-1/(w*C))/R)**2)
    return max(check(found.maximum.point, [Lstar], 1e-7), check(found.maximum.value, 1., 1e-10),
               check(found.minimum.value, fmin, 1e-10))


if __name__ == "__main__":
    raise SystemExit(run(sys.modules[__name__]))
