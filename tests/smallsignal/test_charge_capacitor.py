"""Switched-RC small signal with two actual charge/voltage segment crossings."""

from tests.support.numeric import finite_max
from ._support import np, run
from scipy.optimize import brentq
from pwlx.smallsignal import Source, floquet, linearize
import pwlsim as P


def test_charge_capacitor_harmonics():
    """Across a CQ breakpoint voltage and qdot are continuous, so its saltation
    on charge is one. Integrate the four scalar RC intervals explicitly. Each
    voltage perturbation is dq/Csegment, and the resistor senses (u-dv)/R."""
    period, duty, r, vg, knot = 80e-6, .45, 10., 5., 2.
    c1, c2 = 1e-6, 2.5e-6
    def cycle(v):
        t1 = r*c1*np.log((vg-v)/(vg-knot))
        t2 = duty*period-t1
        peak = vg + (knot-vg)*np.exp(-t2/(r*c2))
        t3 = r*c2*np.log(peak/knot)
        t4 = (1-duty)*period-t3
        return knot*np.exp(-t4/(r*c1)), (t1, t2, t3, t4)
    v = brentq(lambda v0: cycle(v0)[0]-v0, 0., knot, xtol=1e-15)
    _, durations = cycle(v)
    c = P.Circuit()
    c.V("Vs", "g", "0", vg)
    c.SW("High", "g", "b", 0., np.inf, "hi")
    c.SW("Low", "0", "b", 0., np.inf, "lo")
    c.R("R", "b", "a", r)
    c.CQ("Cq", "a", "0", [(0., 0.), (knot, c1*knot), (vg, c1*knot+c2*(vg-knot))], v0=v)
    sim = P.Simulator(c, period, P.pwm(period, duty, hi="hi", lo="lo"), steps=40, tol_event=period*1e-14)
    orbit = sim.steady_state(x0=[v*c1], n_init=0, tol=1e-11)
    caps = (c1, c2, c2, c1)
    decay = np.exp(-sum(h/(r*cap) for h, cap in zip(durations, caps)))
    worst = finite_max(abs(orbit.x0[0]/(v*c1)-1), abs(floquet(orbit).multipliers[0]/decay-1))
    model = linearize(orbit, {"v": Source("Vs")}, {"cap": "Cq.v", "current": "R.i"})
    freqs = np.array([0., .07, .49, 1.21])/period
    actual = model.sidebands(freqs, [-2, 0, 1])
    def integ(a, h):
        return np.expm1(a*h)/a if a != 0 else h
    for j, f in enumerate(freqs):
        s = 2j*np.pi*f
        a = [-1/(r*cap)-s for cap in caps]
        b = [1/r, 1/r, 0., 0.]
        forced, phi = 0., 1.
        for aj, bj, h in zip(a, b, durations):
            phi *= np.exp(aj*h)
            forced = np.exp(aj*h)*forced + bj*integ(aj, h)
        for k, data in actual.items():
            w = -2j*np.pi*k/period
            q = forced/(1-phi)
            t = hv = hi = 0.
            for aj, bj, h, cap in zip(a, b, durations, caps):
                integral = (q*integ(aj+w, h) + bj/aj*(integ(aj+w, h)-integ(w, h)))/cap
                phase = np.exp(w*t)/period
                hv += phase*integral
                hi += phase*(bj*integ(w, h)-integral/r)
                q = np.exp(aj*h)*q + bj*integ(aj, h)
                t += h
            worst = finite_max(worst, abs(data[j, 0, 0]-hv), r*abs(data[j, 1, 0]-hi))
    return worst, 1e-9


if __name__ == "__main__":
    raise SystemExit(bool(run(globals())))
