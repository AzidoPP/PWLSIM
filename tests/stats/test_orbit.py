"""Closed-form derivatives use physical units. Event location uses 2e-14 periods."""
import sys

from ._check import check, run
import numpy as np
from .circuits import buck_model, boost_model, tank_model
from pwlx.stats import sensitivities


def gradient_error(actual, reference, value, scales, tol=1e-7):
    """Relative for nonzero derivatives, normalized by |output|/scale at analytic zeros."""
    reference = np.asarray(reference)
    scale = np.where(reference != 0, abs(reference), abs(value) / scales)
    return check(actual, reference, tol, scale)


def test_buck_sensitivities():
    """RL buck with a delayed PWM pulse. Let a=R/(Lf), A=exp(-ad), B=exp(-a(1-d)).
    Periodicity gives i0=(U/R)(1-A)B exp(a phi)/(1-AB). Power balance gives
    I_rms²=(U/R)²[d-(1-A)(1-B)/(a(1-AB))]. Complex c1 is PWM c1 divided by R+jwL.
    Differentiate these identities using the product and logarithmic derivative rules.
    """
    model = buck_model()
    s = sensitivities(model)
    U, R, L, f, d, phi = s.point
    scales = model.parameters.scales
    a, w = R / (L * f), 2 * np.pi * f
    A, B = np.exp(-a * d), np.exp(-a * (1-d))
    E = A * B
    W = (1-A)*(1-B)/(a*(1-E))
    H = d - W
    i0 = U/R*(1-A)*B*np.exp(a*phi)/(1-E)
    k = d/np.expm1(a*d) - (1-d-phi) - 1/np.expm1(a)
    di = i0*np.array([1/U, (-1+a*k)/R, -a*k/L, -a*k/f, a/(1-A), a])
    w_a = W*(d/np.expm1(a*d) + (1-d)/np.expm1(a*(1-d)) - 1/a - 1/np.expm1(a))
    w_d = W*a*(1/np.expm1(a*d) - 1/np.expm1(a*(1-d)))
    rms = U/R*np.sqrt(H)
    dg = np.array([1/U, -1/R, 0., 0., 0., 0.])
    da = np.array([0., a/R, -a/L, -a/f, 0., 0.])
    dd = np.eye(6)[4]
    drms = rms*(dg + ((1-w_d)*dd - w_a*da)/(2*H))
    avg = U*d/R
    power = R*rms**2
    Z = R + 1j*w*L
    pulse = np.exp(-2j*np.pi*d)
    c1 = U*np.exp(-2j*np.pi*phi)*(1-pulse)/(2j*np.pi*Z)
    dc = c1*np.array([1/U, -1/Z, -1j*w/Z, -2j*np.pi*L/Z,
                       2j*np.pi*pulse/(1-pulse), -2j*np.pi])
    refs = (avg*dg + U/R*dd, drms, rms**2*np.eye(6)[1]+2*R*rms*drms, dc)
    ys = (avg, rms, power, c1)
    errors = [check(s.state, [i0], 1e-10), check(s.value, ys, 1e-10),
              gradient_error(s.dstate[0], di, i0, scales)]
    errors += [gradient_error(got, ref, v, scales) for got, ref, v in zip(s.dvalue, refs, ys)]
    for j, (phase, d_phase) in enumerate(((phi, 0), (phi+d, 1))):
        dt = np.array([0, 0, 0, -phase/f**2, d_phase/f, 1/f])
        errors.append(gradient_error(s.dtime[j], dt, phase/f, scales))
    return max(errors)


def test_boost_sensitivities():
    """CCM boost clamped to V. L i'=U-Ri on and L i'=U-V-Ri off.
    x0=(U-V*k)/R, k=(1-exp(-a(1-d)))/(1-exp(-a)), a=RT/L.
    The integrated inductor voltage gives Iavg=(U-V(1-d))/R. Differentiate directly.
    """
    m = boost_model()
    s = sensitivities(m)
    U, V, T, d = s.point
    R, L = 2., .005
    a = R*T/L
    k = -np.expm1(-a*(1-d))/-np.expm1(-a)
    dk = k*((1-d)/np.expm1(a*(1-d)) - 1/np.expm1(a))
    x = (U-V*k)/R
    g = np.array([1/R, -k/R, -V/L*dk, V/R*k*a/np.expm1(a*(1-d))])
    y = (U-V*(1-d))/R
    return max(check(s.state, [x], 1e-10), gradient_error(s.dstate[0], g, x, m.parameters.scales),
               gradient_error(s.dvalue[0], [1/R, -(1-d)/R, 0., V/R], y, m.parameters.scales))


def test_resonant_sensitivities():
    """Fundamental of a half-bridge series RLC tank: c1=U*R/(j*pi*Z),
    Z=R+j(wL-1/(wC)). Hence dc1/c1=dU/U+dR/R-dZ/Z.
    For the independent state check each half-cycle is an affine damped oscillation.
    With E=exp(A T/2), x0=(I+E)^-1 E [0,U] for x=[i,vC] (half-wave symmetry).
    """
    m = tank_model()
    s = sensitivities(m)
    U, R, L, C, f = s.point
    w = 2*np.pi*f
    Z = R + 1j*(w*L - 1/(w*C))
    c = U*R/(1j*np.pi*Z)
    dc = c*np.array([1/U, 1/R-1/Z, -1j*w/Z, -1j/(w*C*C*Z),
                     -2j*np.pi*(L+1/(w*w*C))/Z])
    alpha, h = R/(2*L), .5/f
    wd = np.sqrt(1/(L*C)-alpha**2)
    A = np.array([[-R/L, -1/L], [1/C, 0.]])
    E = np.exp(-alpha*h)*(np.cos(wd*h)*np.eye(2) + np.sin(wd*h)/wd*(A+alpha*np.eye(2)))
    x = np.linalg.solve(np.eye(2)+E, E @ [0., U])
    return max(check(s.state, x, 1e-10), check(s.dstate[:, 0], x/U, 1e-8),
               check(s.value, [c], 1e-10), check(s.dvalue[0], dc, 1e-7))


def test_resolved_orbit_richardson():
    """Independently re-solve the boost at +/-h and +/-h/2, then cancel O(h²).
    A 0.3% scale step keeps the O(h^4) bias and shooting-roundoff/h below 1e-7.
    """
    m = boost_model()
    s = sensitivities(m)
    errors = []
    for j in range(len(s.point)):
        h = .003 * m.parameters.scales[j]
        axis = np.eye(len(s.point))[j]
        def solved(t):
            r = m.solve(s.point + t*axis)
            return np.r_[r.x0, m.measure(r)]
        d1 = (solved(h)-solved(-h))/(2*h)
        d2 = (solved(h/2)-solved(-h/2))/h
        ref = (4*d2-d1)/3
        got = np.r_[s.dstate[:, j], s.dvalue[:, j]]
        scales = abs(np.r_[s.state, s.value])/m.parameters.scales[j]
        errors.append(check(got, ref, 1e-7, np.where(abs(ref) > 1e-8*scales, abs(ref), scales)))
    return max(errors)


if __name__ == "__main__":
    raise SystemExit(run(sys.modules[__name__]))
