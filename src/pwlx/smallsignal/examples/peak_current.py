"""Peak-current-mode buck and the subharmonic boundary for a compensation ramp."""

import numpy as np
import pwlsim as P

from pwlx.smallsignal import boundaries, floquet


def current_mode(duty, slope, *, delay=0.0, phase=0.0, peak=7.0, sine=None):
    """Stiff-output CCM buck. The auxiliary capacitor charges linearly until 0.82 T."""
    vg, ind, period = 12., 18e-6, 10e-6
    c = P.Circuit()
    c.V("Vg", "in", "0", vg)
    c.V("Vo", "out", "0", vg * duty)
    c.L("L", "sw", "out", ind)
    c.SW("S", "in", "sw", 0., np.inf, "g")
    c.D("D", "0", "sw", 0., 0., 1e9)
    gates = {"g": [(phase, phase + .94 * period)]}
    expr = {"L.i": 1.}
    ramp0 = 0.
    if slope:
        cap, reset = 1e-6, .12
        c.C("Cs", "r", "0", cap)
        c.I("Ir", "0", "r", slope * cap)
        c.SW("Reset", "r", "0", reset, np.inf, "reset")
        gates["reset"] = [(phase + .82 * period, phase + period)]
        decay = np.exp(-.18 * period / (reset * cap))
        ramp0 = slope * cap * reset + slope * .82 * period * decay / (1 - decay)
        expr["Cs.v"] = 1.
    if sine is not None:
        frequency, amplitude = sine
        cap = 1e-6
        c.C("Tone", "tone", "0", cap, v0=amplitude)
        c.L("Lt", "tone", "0", 1/(cap*(2*np.pi*frequency)**2))
        expr["Tone.v"] = -1.
    sim = P.Simulator(c, period, gates, steps=48, tol_event=1e-18, precision='required')
    sim.add_trigger("peak", expr, "g", 0, const=-peak, delay=delay)
    m1 = vg * (1. - duty) / ind
    trip = duty * period - delay
    valley = peak - ramp0 - (m1 + slope) * trip
    offset = (-phase) % period
    it = valley + m1 * min(offset, duty * period) - vg * duty / ind * max(offset - duty * period, 0.)
    guess = {"L.i": it}
    if slope:
        if offset <= .82 * period:
            guess["Cs.v"] = ramp0 + slope * offset
        else:
            reset_limit = slope * cap * reset
            guess["Cs.v"] = reset_limit + (ramp0 + slope*.82*period - reset_limit) * np.exp(
                -(offset-.82*period)/(cap*reset))
    return sim, guess


def example(slope=4e4):
    def evaluate(duty):
        sim, initial = current_mode(duty, slope)
        # the boundary lies between stable and unstable orbits: take the one Newton reaches, whatever its stability
        return floquet(sim.steady_state(x0=initial, n_init=0, tol=1e-11, orbit="any"))

    return boundaries([.44, .63, .72], evaluate)


if __name__ == "__main__":
    for hit in example():
        print(f"{hit.kind} at duty {hit.parameter:.9f}, multiplier {hit.multiplier:.6g}")
        # the inductor current slopes m1 = Vg (1 - D) / L, m2 = Vg D / L give period doubling where m2 - m1 = 2 slope
        assert hit.kind == "period-doubling" and abs(hit.parameter - (.5 + 4e4 * 18e-6 / 12.)) < 1e-8
