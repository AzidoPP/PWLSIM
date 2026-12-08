"""A buck with a voltage-sink load has a transition to a third, diode-off interval."""
import sys
from ._check import check, run
import numpy as np
from .circuits import diode_buck
from pwlx.stats import ModeBoundary, sensitivities


def critical_voltage():
    """At the boundary i(0)=0 and the conducting off-interval ends at T."""
    T, tau, d = .002, .003/2, .4
    return 12*np.exp(-(1-d)*T/tau)*(-np.expm1(-d*T/tau))/(-np.expm1(-T/tau))


def test_diode_event_tangent():
    """During diode blocking i tends to k=-V/(R+Roff) with time constant b=L/(R+Roff).
    At nominal load the idle interval exceeds 500*b, so i0=k to <1e-210 A.
    i_peak=k*A+(U-V)(1-A)/R with A=exp(-dT/tau). Freewheel duration
    z=tau*log(1+R*i_peak/V) ends at i=0. Integration of the three exponentials
    gives Q=(U-V)dT/R-V*z/R+k*(T-dT-z)+i0*(tau-b).
    """
    m = diode_buck()
    s = sensitivities(m)
    U, V = s.point
    d, T, tau = .4, .002, .0015
    R, idle_r = 2., 2002.
    A = np.exp(-d*T/tau)
    k, dk = -V/idle_r, np.array([0., -1/idle_r])
    b = .003/idle_r
    ip = k*A+(U-V)/R*(1-A)
    dip = dk*A+np.array([1., -1.])*(1-A)/R
    ratio = 1 + R*ip/V
    z = tau*np.log(ratio)
    dz = tau/ratio*R*(dip/V - np.array([0., ip/V**2]))
    idle = T*(1-d)-z
    mean = ((U-V)*d*T/R - V*z/R + k*(idle+tau-b))/T
    grad = (np.array([d*T, -d*T-z])/R + dk*(idle+tau-b) - (V/R+k)*dz)/T
    return max(check(s.value, [mean], 1e-9), check(s.event_times[-1], d*T+z, 1e-10),
               check(s.dtime[-1], dz, 1e-7), check(s.dvalue[0], grad, 1e-7))


def test_dcm_ccm_boundary_rejected():
    """At i_min=0 the diode turn-off time exists only on the blocking side."""
    m = diode_buck()
    vb = critical_voltage()
    try:
        sensitivities(m, {"V": vb})
    except ModeBoundary:
        return 0.
    raise AssertionError("a derivative was reported at the CCM/DCM boundary")


if __name__ == "__main__":
    raise SystemExit(run(sys.modules[__name__]))
