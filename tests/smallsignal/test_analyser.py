"""Clock-held signals, physical analyser images and both quadratures at the half clock."""

from tests.support.numeric import finite_max
from ._support import np, run
from ._converters import C, DUTY, L, T, VG, converter
from .test_autonomous import analytic, oscillator
from .test_injection import pwl_phasor
from pwlx.smallsignal import Edge, Frequency, Source, Threshold, linearize
from pwlx.smallsignal.examples.peak_current import current_mode
import pwlsim as P


def test_digital_pwm_spectrum():
    """A held duty sample moves the trailing edge with clock phase exp(-s_k DT).
    A held line sample produces a rectangle of width DT. Its Fourier transform
    is D*sinc((f+k fs)DT) with the half-pulse phase. Both pass through the LC filter."""
    load, esr = 2.4, .14
    orbit = converter("buck", load, esr=esr).steady_state()
    model = linearize(orbit, {"line": Source("Vg"), "duty": Edge(DUTY, T)}, {"v": "Load.v"})
    f = np.array([0., .2, .5, 1., 1.31, -.63])/T
    worst = 0.
    for k, h in model.sidebands(f, [-2, -1, 0, 1, 3], hold=True).items():
        shifted = f + k/T
        s = 2j*np.pi*shifted
        g = (1+s*esr*C)/(1+s*(L/load+esr*C)+s*s*L*C*(1+esr/load))
        expected = np.column_stack([g*DUTY*np.sinc(shifted*DUTY*T)*np.exp(-s*DUTY*T/2),
                                    g*VG*np.exp(-s*DUTY*T)])
        worst = finite_max(worst, np.max(abs(h[:, 0]/expected-1)))
    return worst, 1e-9


def divider():
    c = P.Circuit()
    c.V("Vg", "g", "0", 3.)
    c.SW("S", "g", "o", 0., np.inf, "clk")
    c.R("R", "o", "0", 1.)
    return P.Simulator(c, T, {"clk": [(0., DUTY*T)]}).steady_state(n_init=0)


def test_held_frequency_and_dc_image():
    """The digital FM clock edge shifts by -T^2/(z-1) per Hz and its trailing edge
    by an additional -D*T^2. Downconversion of a real carrier-frequency supply
    gives Re(U*p[-1]), the DC mean of a sinusoid sampled by the pulse window."""
    model = linearize(divider(), {"fm": Frequency(), "supply": Source("Vg")}, {"v": "v(o)"})
    ft = np.array([.04, .23, .5, .81, -.13])
    worst = 0.
    for k in (-1, 0, 2):
        edge = np.exp(-2j*np.pi*(ft+k)*DUTY)
        expected = 3*T*((1-edge)/np.expm1(2j*np.pi*ft) - DUTY*edge)
        h = model.transfer("fm", "v", ft/T, sideband=k, hold=True)
        worst = finite_max(worst, finite_max(abs(h/expected-1)))
    # Leading term at very low frequency is obtained by expanding both moving pulse edges.
    small = 1e-12
    leading = 3*T * (2j*np.pi*small) * (DUTY**2-DUTY)/2
    low = model.transfer("fm", "v", small/T, hold=True)
    worst = finite_max(worst, abs(low/leading-1))
    u = .7+.23j
    dc = model.real_tone(1/T, {"supply": u}, [-1])[-1][0]
    expected_dc = np.real(u*DUTY*np.sinc(DUTY)*np.exp(1j*np.pi*DUTY))
    carrier = model.real_tone(0., {"supply": u}, [1])[1][0]
    expected_carrier = 2*u.real*DUTY*np.sinc(DUTY)*np.exp(-1j*np.pi*DUTY)
    return finite_max(worst, abs(dc-expected_dc), abs(carrier-expected_carrier)), 1e-9


def test_autonomous_held_threshold():
    """Each section samples the new threshold. Low-edge displacements satisfy
    l[k+1]-l[k]=T' u[k]. The comparator receives the same held sample at the
    later high edge. Transform both displaced edges directly."""
    delay = 64e-6
    orbit = oscillator(delay)
    period, charge, da, dt, _, _ = analytic(delay)
    model = linearize(orbit, {"high": Threshold("high")}, {"flag": "v(flag)"}, section="low")
    f = np.array([.041, .41, .93, 1.16])/period
    s = 2j*np.pi*f
    left = dt[0]/np.expm1(s*period)
    right = left+da[0]
    worst = 0.
    for k, gain in model.sidebands(f, [-1, 0, 2], hold=True).items():
        sk = s+2j*np.pi*k/period
        want = (right*np.exp(-sk*(delay+charge))-left*np.exp(-sk*delay))/period
        worst = finite_max(worst, finite_max(abs(gain[:, 0, 0]/want-1)))
    return worst, 1e-9


def test_real_half_clock():
    """At fs/2 the positive and negative inputs fold onto the same physical line.
    For peak control the response is 2 H0 exp(-j pi D) cos(phi+pi D).
    At one quadrature it vanishes. Check both using a physical nonlinear LC reference."""
    duty, period = .42, 10e-6
    f = .5/period
    sim, guess = current_mode(duty, 0.)
    orbit = sim.steady_state(x0=guess, n_init=0)
    model = linearize(orbit, {"r": Threshold("peak")}, {"i": "L.i"})
    h0 = 2/((1-2*duty)*1j*np.pi)
    worst = raw = 0.
    for phi in (-np.pi*duty, np.pi/2-np.pi*duty):
        exact = 2*h0*np.exp(-1j*np.pi*duty)*np.cos(phi+np.pi*duty)
        predicted = model.real_tone(f, {"r": np.exp(1j*phi)})[0][0]
        worst = finite_max(worst, abs(predicted-exact)/abs(h0))
        measured = []
        for amp in (.002, .001):
            tone, x = current_mode(duty, 0., sine=(f, amp))
            x["Tone.v"] = amp*np.cos(phi)
            x["Lt.i"] = 1e-6*2*np.pi*f*amp*np.sin(phi)
            warm = tone.transient(64*period, x0=x, record=False)
            res = tone.transient(24*period, x0=warm["x"], key0=warm["key"], gv0=warm["gv"], nsamp=4)
            t, y = res.wave("L.i")
            measured.append(pwl_phasor(t, y, f)/amp)
        raw = finite_max(raw, abs(measured[-1]-exact)/abs(h0))
        worst = finite_max(worst, abs((4*measured[-1]-measured[0])/3-exact)/abs(h0))
    return worst, 1e-7, f"1 mA normalized raw error={raw:.3g}"


if __name__ == "__main__":
    raise SystemExit(bool(run(globals())))
