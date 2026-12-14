"""Independent harmonic transfer formulas for clocked and state-triggered switching."""

from tests.support.numeric import finite_max
from ._support import np, relative, run
from ._converters import C, DUTY, L, T, VG, converter, reference
from pwlx.smallsignal.examples.peak_current import current_mode
from pwlx.smallsignal import Edge, Source, Threshold, linearize


def test_buck_harmonics():
    """Ideal buck = pulse-width modulator followed by an LTI filter. Supply perturbation
    is multiplied by a rectangular window. A moving trailing edge contributes a voltage
    impulse Vg*T at DT. Each mixed spectral component sees the LC/ESR filter at f+k fs."""
    load, esr = 2.4, .14
    sim = converter("buck", load, esr=esr)
    orbit = sim.steady_state()
    model = linearize(orbit, {"line": Source("Vg"), "duty": Edge(DUTY, T)},
                      {"out": "Load.v", "switch": "v(s)"})
    f = np.array([-1.37, 0., .002, .21, .499, 1., 2.12]) / T
    worst = 0.
    for k, got in model.sidebands(f, [-3, -1, 0, 1, 4]).items():
        s = 2j * np.pi * (f + k / T)
        lpf = (1 + s * esr*C) / (1 + s*(L/load + esr*C) + s*s*L*C*(1+esr/load))
        mixer = DUTY * np.sinc(k * DUTY) * np.exp(-1j*np.pi*k*DUTY)
        edge = VG * np.exp(-2j*np.pi*k*DUTY)
        expected = np.array([mixer, edge])
        worst = finite_max(worst, relative(got[:, 1], expected),
                    finite_max(abs(got[:, 0, 0] / (lpf*mixer) - 1)),
                    finite_max(abs(got[:, 0, 1] / (lpf*edge) - 1)))
    return worst, 1e-9


def test_exact_held_lift():
    """At constant forcing, per-interval variational propagation recovers the hand
    duty and supply map derivatives, including the DCM zero-current saltation."""
    worst = 0.
    for dcm, load in ((False, 2.4), (True, 100.)):
        for kind in ("buck", "boost", "buck-boost"):
            x, a, b = reference(kind, load, dcm)
            orbit = converter(kind, load, dcm=dcm).steady_state(x0=x, n_init=0, tol=1e-11)
            model = linearize(orbit, {"duty": Edge(DUTY, T), "line": Source("Vg")},
                              {"i": "L.i", "v": "C.v"}).sampled()
            worst = finite_max(worst, relative(model.A, a), relative(model.B[:, 0], b[:, 0]),
                        relative(model.B[:, 1], b[:, 1]))
    return worst, 1e-9


def test_current_half_clock():
    """The perturbed CCM stiff-output current is constant on both sides of a trip.
    Integrating those two levels gives H0=beta*(z-1)/[(z-lambda)*sT].
    At fs/2 its magnitude is 1/[pi*(mc*(1-D)-1/2)], mc=1+ma/m1."""
    worst = 0.
    for duty, slope in ((.4, 0.), (.49, 0.), (.57, 6e4)):
        sim, guess = current_mode(duty, slope)
        orbit = sim.steady_state(x0=guess, n_init=0)
        model = linearize(orbit, {"r": Threshold("peak")}, {"i": "L.i"})
        m1 = VG * (1-duty) / 18e-6
        mc = 1 + slope / m1
        beta = 1/(mc * (1-duty))
        lam = 1 - beta
        ft = np.array([.031, .31, .48, .499, .5, .9, 1.21])
        z = np.exp(2j * np.pi * ft)
        for k, h in model.sidebands(ft/T, [-1, 0, 2]).items():
            expected = (beta*(z-1) * np.exp(-2j*np.pi*k*duty)
                        / ((z-lam)*2j*np.pi*(ft+k)))
            worst = finite_max(worst, finite_max(abs(h[:, 0, 0]/expected-1)))
        q = 1/(np.pi*(mc*(1-duty)-.5))
        worst = finite_max(worst, abs(abs(model.response(.5/T)[0, 0])/q-1))
    return worst, 1e-9


if __name__ == "__main__":
    raise SystemExit(bool(run(globals())))
