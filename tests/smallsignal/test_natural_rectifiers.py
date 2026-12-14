"""Natural diode commutation with ideal transistor switches, leakage and charge storage."""

from tests.support.numeric import finite_max
from ._support import np, relative, run
from ._converters import C, DUTY, L, T, VG, converter, fields, reference
from pwlx.smallsignal import Edge, Source, floquet, linearize
from scipy.linalg import expm
from scipy.optimize import least_squares
import pwlsim as P


def diode_map(kind, load, rd, dcm, ron=0.):
    """On, freewheel and blocked-diode fields. In the idle state the transistor is
    open and the diode reverse resistance is in the inductor loop. At i=0 both
    diode fields have the same velocity, so the state saltation is the identity."""
    on, off = fields(kind, load)
    if kind != "buck":
        on[1, 1] -= 1/(rd*C)
    if kind == "buck-boost":
        on[1, 2] -= VG/(rd*C)
    idle = off.copy()
    idle[0, 0] = -rd/L
    off[0, 0] -= ron/L
    ea = expm(on*DUTY*T)
    if dcm:
        xi, _, _ = reference(kind, load, True)
        def residual(u):
            x = np.r_[u[:2], 1.]
            at_zero = expm(off*u[2]*T) @ ea @ x
            end = expm(idle*(1-DUTY-u[2])*T) @ at_zero
            return np.r_[end[:2]-x[:2], at_zero[0]]
        fit = least_squares(residual, [*xi, .21], bounds=([-np.inf, 0., 0.], [np.inf, np.inf, 1-DUTY]),
                            xtol=1e-14, ftol=1e-14, gtol=1e-14)
        assert finite_max(abs(residual(fit.x))) < 1e-10
        x, free = fit.x[:2], fit.x[2]
        tail = (expm(idle*(1-DUTY-free)*T) @ expm(off*free*T))[:2, :2]
    else:
        eb = expm(off*(1-DUTY)*T)
        full = eb @ ea
        x = np.linalg.solve(np.eye(2)-full[:2, :2], full[:2, 2])
        tail = eb[:2, :2]
    a = tail @ ea[:2, :2]
    edge = ea @ np.r_[x, 1.]
    bd = tail @ ((on-off) @ edge)[:2]*T
    return x, a, np.column_stack([bd, (np.eye(2)-a) @ x / VG])


def test_three_natural_diode_cells():
    """Independent affine KCL maps for buck, boost and inverting buck-boost in CCM
    and DCM. The transistor is exactly 0/infinite ohms. Only the unilateral diode
    has finite blocking resistance. The engine locates its zero-current event."""
    worst = 0.
    for dcm, load in ((False, 2.4), (True, 100.)):
        for kind in ("buck", "boost", "buck-boost"):
            for rd in (2200., 8800.):
                ron = 0. if dcm or kind == "buck" else .08
                x, a, b = diode_map(kind, load, rd, dcm, ron)
                sim = converter(kind, load, rectifier_reverse=rd, rectifier_on=ron)
                orbit = sim.steady_state(x0=x, n_init=0, tol=1e-10)
                count = sum(kind == "diode off (i=0)" for e in orbit.events for kind, name in e["triggered"])
                assert count == int(dcm)
                held = linearize(orbit, {"d": Edge(DUTY, T), "g": Source("Vg")}, {"v": "C.v"}).sampled()
                worst = finite_max(worst, relative(orbit.x0, x), relative(held.A, a),
                            relative(held.B[:, 0], b[:, 0]), relative(held.B[:, 1], b[:, 1]))
    return worst, 1e-9


def test_recorded_orbit_closure():
    """At t=0 the ideal boost transistor clocks on while its ideal rectifier previously
    conducted. An accepted index-reduction projection can clamp a charged output to
    zero. A valid periodic orbit must return to its actual recorded initial state."""
    x, a, _ = diode_map("boost", 2.4, 2200., False)
    sim = converter("boost", 2.4, rectifier_reverse=2200.)
    orbit = sim.steady_state(x0=x, n_init=0, tol=1e-10)
    if relative(orbit.x1, orbit.x0) > 1e-6:
        for analyse in (floquet, lambda r: linearize(r, {"v": Source("Vg")}, {"o": "C.v"})):
            try:
                analyse(orbit)
            except ValueError as err:
                assert "does not close" in str(err)
            else:
                raise AssertionError("a nonclosed recorded trajectory cannot define a Floquet response")
        return 0., 0., f"reported Newton={orbit.info['residual']:.3g}, recorded={orbit.info['period_residual']:.4g}"
    return finite_max(relative(orbit.x0, x), relative(floquet(orbit).matrix, a)), 1e-9


def test_diode_reverse_recovery():
    """A constant forward current IF builds q=IF*tau*(1-exp(-DT/tau)). A constant
    reverse current -IR removes it after tr=tau*log(1+q/(IR*tau)). A supply sine
    changes the turn-off time by dq(tr)/IR. Integrate the regular window current
    and add the measured current/voltage steps at the moving charge-zero crossing."""
    period, duty, tau, r, rd = 10e-6, .45, 1.4e-6, 4., 12000.
    vp, vn, vf = 5., -3., .6
    c = P.Circuit()
    c.V("Vp", "p", "0", vp)
    c.V("Vn", "n", "0", vn)
    c.SW("Hi", "p", "drive", 0., np.inf, "hi")
    c.SW("Lo", "n", "drive", 0., np.inf, "lo")
    c.R("R", "drive", "a", r)
    c.D("D", "a", "0", vf, 0., rd, tau=tau)
    sim = P.Simulator(c, period, P.pwm(period, duty, hi="hi", lo="lo"), steps=55, tol_event=1e-18)
    orbit = sim.steady_state(x0=[0.], n_init=1)
    model = linearize(orbit, {"v": Source("Vp")}, {"i": "D.i", "v": "D.v"})
    ip, ir = (vp-vf)/r, (vf-vn)/r
    charge = ip*tau*(-np.expm1(-duty*period/tau))
    tr = tau*np.log1p(charge/(ir*tau))
    edge = duty*period+tr
    logged, = [e["t"] for e in orbit.events if ("diode off (q=0)", "D") in e["triggered"]]
    worst = finite_max(abs(logged/edge-1), floquet(orbit).spectral_radius)
    s = 2j*np.pi*np.array([0., .09, .49, 1.37])/period
    time = np.exp(-tr/tau+s*duty*period)*(-np.expm1(-(s+1/tau)*duty*period))/(r*ir*(s+1/tau))
    for k, h in model.sidebands(s.imag/(2*np.pi), [-2, 0, 1]).items():
        weight = time*np.exp(-(s+2j*np.pi*k/period)*edge)/period
        window = duty*np.sinc(k*duty)*np.exp(-1j*np.pi*k*duty)
        current = window/r + (-ir-vn/(rd+r))*weight
        voltage = (vf-vn*rd/(rd+r))*weight
        worst = finite_max(worst, relative(h[:, 0, 0], current), relative(h[:, 1, 0], voltage))
    return worst, 1e-9


if __name__ == "__main__":
    raise SystemExit(bool(run(globals())))
