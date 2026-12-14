"""Analytic LLC carrier mixing, its first-harmonic limit, and physical phase modulation."""

from tests.support.numeric import finite_max
from ._support import np, run
from scipy.linalg import expm
from scipy.optimize import brentq
from pwlx.smallsignal.examples.llc import example, llc


LR, CR, LM, DRIVE = 22e-6, 100e-9, 110e-6, 12.


def gain(s, r):
    """Tank voltage divider after reflecting the two rectifier branches to the primary."""
    n = r*LM*CR*s**2
    d = ((LR*LM*CR*s + r*CR*(LR+LM))*s+LM)*s+r
    prime = (2*r*LM*CR*s - n/d*((3*LR*LM*CR*s+2*r*CR*(LR+LM))*s+LM)) / d
    return n/d, prime


def rising_zero(fs, r):
    """Solve half-wave symmetry in [ir, vc, im], then v_t=R(ir-im)=0 on the positive pulse."""
    m = np.zeros((4, 4))
    m[:3] = [[-r/LR, -1/LR, r/LR, DRIVE/LR], [1/CR, 0, 0, 0], [r/LM, 0, -r/LM, 0]]
    e = expm(m/(2*fs))
    x = np.r_[np.linalg.solve(np.eye(3)+e[:3, :3], -e[:3, 3]), 1.]
    row = np.array([r, 0., -r, 0.])
    v = lambda cycles: row @ (expm(m*cycles/fs) @ x)
    turn = brentq(v, 0., .5, xtol=1e-15)
    return turn if v(0.) < 0 else turn+.5


def detector(orders, rising):
    coeff = np.zeros(len(orders), complex)
    odd = orders % 2 != 0
    k = orders[odd]
    coeff[odd] = 2*np.exp(-2j*np.pi*k*rising)/(1j*np.pi*k)
    return coeff


def rectified_reference(fs, load, f, orders=(0,), limit=8191, first_harmonic=False):
    """A square wave has coefficient a_n=2V/(j pi n) for odd n. FM multiplies it by
    j2pi*n/s. The tank acts at s+jnW. The rectifier multiplies by sign(v_tank), whose
    Fourier coefficients are known from its rising zero. At DC use G'(jnW)."""
    r = 1/(1/load + 4/1e7)
    n = np.array([-1, 1]) if first_harmonic else np.arange(-limit, limit+1, 2)
    nfreq = 2j*np.pi*n*fs
    a = 2*DRIVE/(1j*np.pi*n)
    base, deriv = gain(nfreq, r)
    if first_harmonic:
        rising = (-.25 - np.angle(a[-1]*base[-1])/(2*np.pi)) % 1.
    else:
        rising = rising_zero(fs, r)
    dc = np.real(np.sum(detector(-n, rising)*a*base))
    result = {}
    for k in orders:
        weights = detector(k-n, rising) * a * (2j*np.pi)
        values = []
        for hz in f:
            s = 2j*np.pi*hz
            if s == 0:
                assert k == 0
                values.append(np.sum(weights*n*deriv))
            else:
                h, _ = gain(nfreq+s, r)
                # d|v|/dt=sign(v)*dv/dt. The nominal derivative at order k is jkW
                # times its voltage coefficient, which removes the differentiated Fourier tail.
                values.append(np.sum(weights*(n*(h-base) + k*base))/s)
        result[k] = np.array(values)
    return dc, result


def test_llc_frequency():
    """Compare FM of a true rectifying LLC with all carrier harmonics, their translated
    tank impedances, and an independently located rectifier zero crossing."""
    fs, load = 115e3, 9.
    orbit, model = example(fs, load=load)
    f = [0., 100., 2000., 18000., .49*fs, 1.17*fs]
    dc, reference = rectified_reference(fs, load, f)
    worst = finite_max(abs(orbit.avg("Load.v")/dc-1), finite_max(abs(model.transfer("frequency", "dc", f)/reference[0]-1)))
    for k in (-2, 2):
        _, ref = rectified_reference(fs, load, f[1:], [k])
        worst = finite_max(worst, finite_max(abs(model.transfer("frequency", "dc", f[1:], sideband=k)/ref[k]-1)))
    for k in (-1, 1, 3):
        s = 2j*np.pi*np.array(f[1:])
        ht, _ = gain(s+2j*np.pi*k*fs, 1/(1/load+4/1e7))
        tank = model.transfer("frequency", "tank", f[1:], sideband=k)
        worst = finite_max(worst, finite_max(abs(tank/(4*DRIVE*ht/s)-1)))
    return worst, 1e-9


def test_first_harmonic_envelope():
    """With Q=sqrt(Lr/Cr)/R rising, higher odd tank harmonics are suppressed
    as 1/Q. Hold Q*(fs/fr-1) and Q*fmod/fr fixed to retain detuning and bandwidth
    in tank-linewidth units. The two-sideband envelope then converges at first order."""
    fr, z = 1/(2*np.pi*np.sqrt(LR*CR)), np.sqrt(LR/CR)
    errors = []
    for q in (8., 16., 32., 64.):
        fs = fr * (1+.25/q)
        load = z/q
        _, model = example(fs, load=load)
        f = [0., .1*fr/q, .3*fr/q]
        _, approx = rectified_reference(fs, load, f, first_harmonic=True)
        errors.append(abs(model.transfer("frequency", "dc", f)/approx[0]-1))
    orders = np.log2(np.asarray(errors[:-1])/errors[1:])
    return np.max(abs(orders-1)), .2, f"Q=8/64 maximum errors={finite_max(errors[0]):.3g}/{finite_max(errors[-1]):.3g}"


def test_nonlinear_frequency_injection():
    """Independently integrate the instantaneous clock frequency: carrier phase in cycles
    is fs*t + a*sin(wt)/w. Root-find every half-cycle crossing, run the engine transient
    on that superperiod, and correlate the rectified voltage at the physical tone lines."""
    fs, nclock = 115e3, 20
    tone = fs/nclock
    omega = 2*np.pi*tone
    duration = nclock/fs
    orbit, model = example(fs)
    orders = (-2, 0, 2)
    expected = np.array([model.transfer("frequency", "dc", tone, sideband=k) for k in orders])
    measurements = []
    for amplitude in (120., 60., 30.):
        def half_edge(k):
            if k == 0 or k == 2*nclock:
                return k/(2*fs)
            return brentq(lambda t: fs*t+amplitude*np.sin(omega*t)/omega-k/2,
                          (k-.5)/(2*fs), (k+.5)/(2*fs), xtol=1e-20)

        edges = [half_edge(k) for k in range(2*nclock+1)]
        sim = llc(fs)
        sim.set_timing(duration, {"hi": list(zip(edges[::2], edges[1::2])),
                                  "lo": list(zip(edges[1::2], edges[2::2]))})
        warm = sim.transient(4*duration, x0=orbit.x0, key0=orbit.key_start, record=False)
        res = sim.transient(duration, x0=warm["x"], key0=warm["key"], gv0=warm["gv"], nsamp=2)
        coeff = res.fourier("Load.v", 2*nclock+1)
        measured = [coeff[1+k*nclock] if 1+k*nclock >= 0 else np.conj(coeff[-1-k*nclock]) for k in orders]
        measurements.append(2*np.array(measured)/amplitude)
    errors = np.abs(np.asarray(measurements)/expected-1)
    orders_measured = np.log2(errors[:-1]/errors[1:])
    assert np.max(abs(orders_measured-2)) < .04, orders_measured
    richardson = (4*measurements[-1]-measurements[-2])/3
    return finite_max(abs(richardson/expected-1)), 2e-8, f"30 Hz peak raw={finite_max(errors[-1]):.4g}"


if __name__ == "__main__":
    raise SystemExit(bool(run(globals())))
