"""Voltage-mode CCM buck with physical series/shunt probes and a type-II or type-III controller."""

import numpy as np
import pwlsim as P

from pwlx.smallsignal import DualInjection, Injection, Source, linearize


def buck_loop(controller="II", *, period=10e-6, duty=.38, vg=12., load=2.4, gain_scale=1.):
    """Return a simulator and its named readouts. V and A follow passive branch polarity."""
    if controller == "II":
        gain, zeros, poles = 500., (4000.,), (25000.,)
    elif controller == "III":
        gain, zeros, poles = 900., (3500., 6000.), (18000., 35000.)
    else:
        raise ValueError("controller must be II or III")
    gain *= gain_scale
    c = P.Circuit("Voltage-mode buck")
    c.V("Vg", "in", "0", vg)
    c.SW("High", "in", "sw", 0., np.inf, "hi")
    c.SW("Low", "sw", "0", 0., np.inf, "lo")
    c.L("L", "sw", "out", 22e-6)
    c.R("ESR", "out", "cap", .06)
    c.C("C", "cap", "0", 8e-6)
    c.R("Load", "out", "0", load)
    c.I("Sink", "out", "0", 0.)
    c.V("Vs", "sense", "out", 0.)       # positive series voltage raises the sensed potential
    c.I("Ip", "0", "sense", 0.)         # positive shunt current enters the probe node
    c.V("Ref", "ref", "0", vg*duty)
    c.L("Int", "ref", "sense", 200.)
    control = {"Int.i": gain * 200.}
    sense_current = {"Int.i": -1.}
    for j, pole in enumerate(poles):
        # Partial fractions of gain/s times the zero/pole factors. The RC input draws real current.
        residue = -gain/(2*np.pi*pole) * np.prod([1-pole/z for z in zeros])
        residue /= np.prod([1-pole/p for p in poles if p != pole])
        r, cap, node = f"Rf{j}", f"Cf{j}", f"filter{j}"
        c.R(r, "ref", node, 1e5)
        c.C(cap, node, "sense", 1/(2*np.pi*pole*1e5))
        control[cap+".v"] = residue
        sense_current[r+".i"] = -1.
    ramp_cap, reset_r, reset_phase = 1e-6, .12, .86
    c.C("Ramp", "r", "0", ramp_cap)
    c.I("RampI", "0", "r", ramp_cap/period)
    c.SW("Reset", "r", "0", reset_r, np.inf, "reset")
    decay = np.exp(-(1-reset_phase)*period/(reset_r*ramp_cap))
    ramp0 = ramp_cap/period*reset_r + reset_phase*decay/(1-decay)
    gates = P.pwm(period, .94, hi="hi", lo="lo")
    gates["reset"] = [(reset_phase*period, period)]
    sim = P.Simulator(c, period, gates, steps=48, tol_event=period*1e-14, precision='required')
    guard = {name: -coeff for name, coeff in control.items()}
    guard["Ramp.v"] = 1.
    for name, gate, state in (("upper off", "hi", 0), ("lower on", "lo", 1)):
        sim.add_trigger(name, guard, gate, state, const=-duty-ramp0)
    outputs = {"output": "v(out)", "sense": "v(sense)", "plant_current": "Vs.i",
               "sense_current": sense_current, "supply": "Vg.v", "draw": {"Vg.i": -1.},
               "port_current": {"Sink.i": -1.}}
    return sim, outputs


def probes():
    return DualInjection(Injection("series", "output", "sense"),
                         Injection("shunt", "plant_current", "sense_current", "current"))


def example(controller="II"):
    sim, outputs = buck_loop(controller)
    orbit = sim.steady_state()
    model = linearize(orbit, {"series": Source("Vs"), "shunt": Source("Ip"),
                              "line": Source("Vg"), "load": Source("Sink")}, outputs)
    return orbit, model


if __name__ == "__main__":
    _, model = example()
    for crossing in model.margins(probes(), np.geomspace(40., 40000., 32)).unity_gain:
        print(f"{crossing.frequency:.3f} Hz, phase margin {crossing.margin:.3f} degrees")
