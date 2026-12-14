"""Cycle-averaged readout, physical storage impulses and nonlinear converter step response."""

from tests.support.numeric import finite_max
from ._support import np, relative, run
from ._converters import DUTY, T, VG, converter, reference
from .test_autonomous import analytic, oscillator
from pwlx.smallsignal import Edge, Source, Threshold, linearize
import pwlsim as P


def test_mean_rc_and_charge():
    """Integrating a held RC step gives Cmean=tau*(1-exp(-T/tau))/T,
    Dmean=1-Cmean. A separate capacitor clamped directly to the same source
    draws C*deltaV/T mean current in the update cycle, and zero thereafter."""
    period, tau, clamped = 60e-6, 127e-6, 2e-6
    c = P.Circuit()
    c.V("V", "g", "0", 1.)
    c.R("R", "g", "o", 10.)
    c.C("C", "o", "0", tau/10, v0=1.)
    c.C("Clamped", "g", "0", clamped, v0=1.)
    orbit = P.Simulator(c, period).steady_state(n_init=0)
    m = linearize(orbit, {"line": Source("V")}, {"v": "C.v", "i": "Clamped.i"}).sampled(readout="mean")
    a = np.exp(-period/tau)
    v = 1-tau/period*(1-a)*a**np.arange(8)
    current = np.r_[clamped/period, np.zeros(7)]
    measured = m.step(7)
    return finite_max(relative(measured[:, 0], v), relative(measured[:, 1], current)), 1e-11


def test_mean_free_return():
    """On the lower-threshold section, changing the high threshold changes both
    the duration and integral of the next cycle. Differentiate their quotient
    in the closed RC flight-time solution, including one pending release timer."""
    delay = 64e-6
    orbit = oscillator(delay)
    _, _, _, _, dcap, dflag = analytic(delay)
    m = linearize(orbit, {"h": Threshold("high")}, {"v": "C.v", "flag": "v(flag)"},
                  section="low").sampled(readout="mean")
    expected = np.array([dcap[0], dflag[0]])
    return finite_max(abs(m.D[:, 0]/expected-1)), 1e-10


def test_converter_steps():
    """Start the nonlinear circuit exactly at the old orbit, step duty in both
    directions, and use signed differences of actual clock samples and cycle integrals.
    Halving the step removes the leading cubic response from the linear gain."""
    worst = raw = 0.
    periods = 12
    for kind in ("buck", "boost", "buck-boost"):
        for dcm, load in ((False, 2.4), (True, 100.)):
            x, _, _ = reference(kind, load, dcm)
            orbit = converter(kind, load, dcm=dcm).steady_state(x0=x, n_init=0, tol=1e-11)
            model = linearize(orbit, {"d": Edge(DUTY, T)}, {"v": "C.v"})
            predicted = np.column_stack([model.sampled(readout=readout).step(periods-1)[:, 0]
                                         for readout in ("start", "mean")])
            def step(offset):
                sim = converter(kind, load, duty=DUTY+offset, vg=VG, dcm=dcm)
                state, key, gv = orbit.x0, orbit.key_start, orbit.gv0
                samples = []
                for _ in range(periods):
                    r = sim.transient(T, x0=state, key0=key, gv0=gv, nsamp=1)
                    samples.append([r.value("C.v", "start"), r.avg("C.v")])
                    state, key, gv = r.x1, r.final_key, r.final_gv
                return np.array(samples)
            coarse = (step(.001)-step(-.001))/.002
            fine = (step(.0005)-step(-.0005))/.001
            raw = finite_max(raw, relative(fine, predicted))
            worst = finite_max(worst, relative((4*fine-coarse)/3, predicted))
    return worst, 1e-8, f"0.0005 duty raw={raw:.3g} over 12 clocks"


if __name__ == "__main__":
    raise SystemExit(bool(run(globals())))
