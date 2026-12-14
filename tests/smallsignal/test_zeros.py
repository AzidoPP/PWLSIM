"""Physical nonminimum-phase zeros and state-unit invariance of SISO zero dynamics."""

from tests.support.numeric import finite_max
from ._support import np, run
from ._converters import DUTY, L, T, converter
from pwlx.smallsignal import Edge, SampledModel, linearize


def test_zero_state_units():
    """The channel numerator of this two-state model is .65*z+.105, hence
    z=-.105/.65. Similarity changes state units without changing its transfer."""
    worst = 0.
    a = np.array([[.5, .2], [-.1, .1]])
    b, c = np.array([[1.], [.5]]), np.array([[.8, -.3]])
    for size in (1., 1e8, 1e16, 1e-15):
        scale = np.array([size, 1/size])
        model = SampledModel(a*scale[:, None]/scale[None, :], b*scale[:, None], c/scale, [[0.]],
                             1., ("u",), ("y",))
        root, = model.zeros()
        worst = finite_max(worst, abs(root+.105/.65))
    return worst, 1e-12


def test_finite_zeros_and_relative_degree():
    """Three uniform delays give H=z^-3, with three infinite zeros and no finite
    ones. Adding delayed feedforward b*z^-2 gives one finite zero -1/b. A
    directly measured hidden mode reduces to D alone."""
    a = np.array([[0., 1., 0.], [0., 0., 1.], [0., 0., 0.]])
    b = np.array([[0.], [0.], [1.]])
    co, si = np.cos(.72), np.sin(.72)
    q = np.array([[co, 0., -si], [0., 1., 0.], [si, 0., co]])
    worst = 0.
    for u in (0., .31):
        c = np.array([[1., u, 0.]])
        m = SampledModel(q @ a @ q.T, q @ b, c @ q.T, [[0.]], 1., ("u",), ("y",))
        roots = m.zeros()
        if u:
            assert len(roots) == 1
            worst = finite_max(worst, abs(roots[0]+1/u))
        else:
            assert len(roots) == 0
    hidden = SampledModel(.7*np.eye(2), [[1.], [1.]], [[1., -1.]], [[2.]], 1., ("u",), ("y",))
    assert len(hidden.zeros()) == 0
    return worst, 1e-12


def test_converter_rhp_zeros():
    """For the clocked two-state voltage channel the exact numerator is
    (z-a11)b2+a21*b1. As T decreases, log(z0)/T tends to R(1-D)^2/L for
    boost and R(1-D)^2/(LD) for inverting buck-boost."""
    r = 2.4
    worst, finest = 0., 0.
    for kind in ("boost", "buck-boost"):
        ref = r*(1-DUTY)**2/(L*(DUTY if kind == "buck-boost" else 1.))
        errors = []
        for factor in (.125, .0625, .03125, .015625, .0078125, .00390625):
            t = T*factor
            orbit = converter(kind, r, period=t).steady_state()
            model = linearize(orbit, {"d": Edge(DUTY, t)}, {"v": "C.v"}).sampled()
            zero, = model.zeros()
            b1, b2 = model.B[:, 0]
            exact = model.A[0, 0] - model.A[1, 0]*b1/b2
            assert zero.real > 1 and abs(zero.imag) < 1e-13
            worst = finite_max(worst, abs(zero/exact-1))
            errors.append(abs(np.log(zero)/(t*ref)-1))
        orders = np.log2(np.asarray(errors[:-1])/errors[1:])
        assert finite_max(abs(orders-1)) < .1, orders
        finest = finite_max(finest, errors[-1])
    assert finest < .005
    return worst, 1e-11, f"finest averaged RHP-zero rate error={finest:.4g}"


if __name__ == "__main__":
    raise SystemExit(bool(run(globals())))
