"""Closed-loop two-port probes against passive network algebra and an independent PWM harmonic sum."""

from tests.support.numeric import finite_max
from ._support import np, run
from pwlx.smallsignal import bode, margins
from pwlx.smallsignal.examples.buck_loop import example, probes


def network(s, controller):
    """Thevenin buck filter, passive compensation-branch admittance, and exact controller."""
    if controller == "II":
        gain, zeros, poles = 500., (4000.,), (25000.,)
    else:
        gain, zeros, poles = 900., (3500., 6000.), (18000., 35000.)
    comp = gain / s
    yi = 1/(s*200.)
    for z in zeros:
        comp = comp*(1+s/(2*np.pi*z))
    for p in poles:
        comp = comp/(1+s/(2*np.pi*p))
        yi = yi + s/(s+2*np.pi*p)/1e5
    load_y = 1/2.4 + s*8e-6/(1+s*.06*8e-6)
    plant = 1/(1 + s*22e-6*load_y)
    zo = s*22e-6*plant
    loaded = plant/(1+zo*yi)
    return loaded, comp, yi, zo, plant


def closed_form(f, controller, harmonics=24000, gain_scale=1.):
    """Nonzero sidebands of the natural comparator terminate through the same loaded
    linear network. At phase D, the pulse factor cancels the sample phase. The
    nominal feedback slope at the edge adds sum G(jkW)(exp(j2pikD)-1). See THEORY."""
    period, duty, vg = 10e-6, .38, 12.
    sv = 2j*np.pi * np.asarray(f)
    k = np.r_[np.arange(-harmonics, 0), np.arange(1, harmonics+1)]
    sk = 2j*np.pi*k/period

    def block(s):
        loaded, comp, *_ = network(s, controller)
        return vg*loaded*comp

    ripple = block(sk) * (np.exp(2j*np.pi*k*duty)-1)
    alias = np.array([1+gain_scale*np.sum(ripple + block(s+sk)) for s in np.atleast_1d(sv)]).reshape(sv.shape)
    loaded, comp, yi, zo, plant = network(sv, controller)
    rho = zo*yi
    active = gain_scale*vg*plant*comp/alias
    dual = active/(1+rho)
    return dual, active+rho, (1+active)/rho, gain_scale*vg*loaded*comp


def check_loop(controller):
    _, model = example(controller)
    f = np.array([170., 1000., 8600., 27000., 49100., 62000.])
    dual, voltage, current, averaged = closed_form(f, controller)
    point = probes()
    errors = []
    for probe, ref in ((point, dual), (point.voltage, voltage), (point.current, current)):
        errors.append(finite_max(abs(model.loop_gain(probe, f)/ref-1)))
    # Doubling a symmetric sum measures its truncation at all probes.
    fine = closed_form(f, controller, harmonics=48000)[0]
    errors.append(finite_max(abs(fine/dual-1)))
    return finite_max(errors), 1e-9, (
        f"averaged deviation at 170 Hz={abs(dual[0]/averaged[0]-1):.3g}, "
        f"at 0.491 fs={abs(dual[-2]/averaged[-2]-1):.3g}")


def test_type_ii_loop():
    """Integral plus lead/lag controller, naturally sampled PWM, both loaded probes."""
    return check_loop("II")


def test_type_iii_loop():
    """Integral plus two zero/pole pairs, naturally sampled PWM, both loaded probes."""
    return check_loop("III")


def test_gain_phase_margins():
    """4/(1+s/wp)^3 has unity at fp*sqrt(4^(2/3)-1), and -180 degrees at
    sqrt(3)*fp where its magnitude is 1/2. Interpolation is also exact on
    a log-affine gain/phase grid."""
    fp = 1700.
    fn = lambda f: 4/(1+1j*f/fp)**3
    grid = np.geomspace(200., 15000., 14)
    result = margins(grid, fn(grid), evaluate=fn)
    gain, = result.unity_gain
    phase, = result.negative_real
    fc = fp*np.sqrt(4**(2/3)-1)
    pm = 180-3*np.degrees(np.arctan(fc/fp))
    worst = finite_max(abs(gain.frequency/fc-1), abs(gain.margin-pm), abs(phase.frequency/(fp*np.sqrt(3))-1),
                abs(phase.margin-20*np.log10(2)))
    f = np.array([1., 2., 4., 8., 16.])
    ang = -100 - 40*np.log2(f)
    h = (4/f)**2 * np.exp(1j*np.radians(ang))
    db, ph = bode(h)
    found = margins(f, h)
    assert len(found.unity_gain) == len(found.negative_real) == 1
    worst = finite_max(worst, finite_max(abs(ph-ang)), finite_max(abs(db-40*np.log10(4/f))),
                abs(found.negative_real[0].frequency-4), abs(found.unity_gain[0].margin))
    return worst, 1e-9


if __name__ == "__main__":
    raise SystemExit(bool(run(globals())))
