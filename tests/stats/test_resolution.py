"""Slow and nonisolated modes and numerical derivative resolution."""
import sys
from ._check import check, run
import numpy as np
import pwlsim as P
from pwlx.stats import (NonSmoothResponse, Parameter, Parameters, PeriodicModel, SingularOrbit,
                        sensitivities, state_at_phase)
from pwlx.stats.differences import differentiate
from .circuits import buck_model


def test_slow_rc_tangent():
    """For x'=k(U-x), F=U+(x-U)exp(-kT), the unique periodic solution is U.
    At kT=1e-12 subtraction of the rounded multiplier from one loses four digits.
    The accumulated map residual has derivative -expm1(-kT) with respect to U.
    """
    errs = []
    for k in (1e-9, 1e-12, 1e-16):
        def build(p):
            c = P.Circuit()
            c.V("U", "i", "0", p["U"])
            c.R("R", "i", "o", 1/k)
            c.C("C", "o", "0", 1., v0=4.)
            return P.Simulator(c, 1., steps=8)
        m = PeriodicModel(Parameters(Parameter("U", 4., "V")), build, {"mean": lambda r:r.avg("C.v")})
        s = sensitivities(m)
        if s.jacobian_method != "compensated map residual":
            raise AssertionError("slow residual block missing")
        errs += [check(s.dstate, [[1.]], 1e-9), check(s.dvalue, [[1.]], 1e-9)]
    return max(errs)


def test_nonisolated_storage():
    """An isolated ideal capacitor stores arbitrary initial charge. F(x)=x at every x,
    so no unique fixed-point derivative is determined by the periodic equation.
    """
    def build(p):
        c = P.Circuit()
        c.C("free", "a", "0", 1., v0=2.)
        c.V("u", "b", "0", p["U"])
        return P.Simulator(c, 1., steps=8)
    m = PeriodicModel(Parameters(Parameter("U", 1., "V")), build, {"v": lambda r:r.avg("free.v")})
    try:
        sensitivities(m)
    except SingularOrbit:
        return 0.
    raise AssertionError("a neutral fixed-point family was assigned a unique tangent")


def test_zero_rms_cusp():
    """The RMS of a constant voltage U is |U|. At U=0 its one-sided slopes are +/-1.
    Every symmetric first difference alone would incorrectly report a zero derivative.
    """
    def build(p):
        c = P.Circuit()
        c.V("U", "a", "0", p["U"])
        c.R("R", "a", "0", 1.)
        return P.Simulator(c, 1., steps=4)
    m = PeriodicModel(Parameters(Parameter("U", 0., "V", scale=1.)), build,
                      {"rms": lambda r: r.rms("R.v")})
    try:
        sensitivities(m)
    except NonSmoothResponse as exc:
        if exc.order != 1 or exc.parameter != "U" or "rms" not in str(exc):
            raise AssertionError("missing cusp identification")
        return 0.
    raise AssertionError("RMS at zero has no two-sided derivative")


def test_phase_at_moving_edge():
    """For i(t-phi T), the left and right phase derivatives at the gate edge
    are -T*i'_on and -T*i'_off. Their difference has magnitude T*U/L.
    """
    m = buck_model()
    phi = m.parameters.named()["phi"]
    m.measures = {"edge current": lambda r: state_at_phase(r, phi)[0]}
    try:
        sensitivities(m, selected=("phi",))
    except NonSmoothResponse:
        return 0.
    raise AssertionError("phase sample lies exactly on a moving slope discontinuity")


def test_step_control_and_error():
    """For sin(kt+.31), the exact first derivative is k cos(.31).
    Vary k across two decades. Richardson refinement must resolve a fast smooth
    variation and its estimated error must cover the measured bias up to rounding.
    """
    errors = []
    for k in (1., 7., 23., 80.):
        ref = k*np.cos(.31)
        d = differentiate(lambda t: np.sin(k*t+.31), .06, baseline=np.sin(.31), scale=1.)
        if k == 80 and d.step >= .06/4:
            raise AssertionError("high-curvature stencil did not refine")
        if abs(d.value-ref) > 3*d.error + 128*np.finfo(float).eps*abs(ref):
            raise AssertionError("analytic derivative exceeds estimated numerical resolution")
        errors.append(check(d.value, ref, 3e-8))
    return max(errors)


def test_second_order_cusp():
    """t|t| has equal first derivatives at zero and second one-sided limits +2 and -2."""
    try:
        differentiate(lambda t: t*abs(t), .01, center=0.)
    except NonSmoothResponse as exc:
        if exc.order != 2:
            raise AssertionError("this response has a first derivative at zero")
        return 0.
    raise AssertionError("nonexistent curvature was reported")


if __name__ == "__main__":
    raise SystemExit(run(sys.modules[__name__]))
