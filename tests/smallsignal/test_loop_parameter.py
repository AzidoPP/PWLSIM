"""Controller-gain sensitivity from the circuit versus independently re-solved harmonic crossovers."""

from functools import lru_cache

from ._support import np, run
from scipy.optimize import brentq
from pwlx.smallsignal import Source, linearize, margin_sensitivity
from pwlx.smallsignal.examples.buck_loop import buck_loop, probes
from .test_feedback import closed_form


def test_pwm_margin_sensitivity():
    """At four perturbed controller gains, independently re-solve the unity and
    negative-real frequencies of the loaded PWM harmonic sum. Its symmetric
    derivatives test both implicit crossover motion and dB/degree margin slopes."""
    @lru_cache(maxsize=16)
    def build(p):
        sim, outputs = buck_loop("II", gain_scale=p)
        orbit = sim.steady_state(tol=1e-10, nsamp=2)
        return linearize(orbit, {"series": Source("Vs"), "shunt": Source("Ip")}, outputs)
    def actual(f, p):
        return build(p).loop_gain(probes(), f)
    result = margin_sensitivity(np.geomspace(200., 35000., 24), actual, 1., step=.002)
    unity, = result.unity_gain
    phase, = result.negative_real
    got = np.array([unity.frequency_derivative, unity.margin_derivative,
                    phase.frequency_derivative, phase.margin_derivative])
    def solved(p):
        h = lambda f: closed_form(f, "II", harmonics=6000, gain_scale=p)[0]
        fc = brentq(lambda f: abs(h(f))-1, 700., 1400.)
        fp = brentq(lambda f: h(f).imag, 14000., 23000.)
        return np.array([fc, 180+np.degrees(np.angle(h(fc))), fp, -20*np.log10(abs(h(fp)))])
    wide = (solved(1.002)-solved(.998))/.004
    fine = (solved(1.001)-solved(.999))/.002
    expected = (4*fine-wide)/3
    # For a small crossover motion, use 1 Hz/unit as the absolute reference floor.
    return np.max(abs(got-expected)/np.maximum(abs(expected), 1.)), 1e-7, (
        f"unity slope={got[0]:.6g} Hz/unit, phase margin slope={got[1]:.6g} deg/unit")


if __name__ == "__main__":
    raise SystemExit(bool(run(globals())))
