"""Worked low-voltage converter circuits. SI units throughout."""
from dataclasses import dataclass
import math

import pwlsim as P

from .signals import linear
from .compensator import Compensator, compensate
from .modulation import constant_time, current_mode, voltage_pwm


def buck_error_flux(ckt, name, reference_node, switch_node, inductor, inductance, *, auxiliary):
    """Integral of V(ref)-V(out) from a buck inductor oriented switch_node -> out.

    L di/dt=V(sw)-V(out) and La dia/dt=V(ref)-V(sw). The winding draws
    current at the switch node; an ideal synchronous leg holds that node stiff.
    The winding has no terminal at the output.
    """
    ckt.L(name, reference_node, switch_node, auxiliary)
    return linear((inductance, inductor + ".i"), (auxiliary, name + ".i"))


@dataclass(frozen=True)
class BuckValues:
    period: float = 10e-6
    inductance: float = 47e-6
    capacitance: float = 33e-6
    sense_resistance: float = 47e3
    auxiliary_inductance: float = 0.01
    compensator: Compensator = Compensator(258, (1500, 3000), (22000, 48000))
    reference_feedforward: float = 1/12


def voltage_buck(line=12.0, load=4.0, reference=5.0, *, values=BuckValues()):
    """Synchronous voltage-mode buck with type III compensation and a current-step port.

    Set 'line', 'load', 'reference' or 'step' on the returned simulator's circuit.
    'step' is additional load current in A. Measure output voltage with 'output.v'.
    """
    q = values
    c = P.Circuit("Voltage-mode buck")
    c.V("line", "bus", "0", line)
    c.V("reference", "ref", "0", reference)
    c.SW("high", "bus", "sw", 0, math.inf, "hi")
    c.SW("low", "sw", "0", 0, math.inf, "lo")
    c.L("power", "sw", "out", q.inductance)
    c.C("output", "out", "0", q.capacitance)
    c.R("load", "out", "0", load)
    c.I("step", "out", "0", 0)
    integral = buck_error_flux(c, "flux", "ref", "sw", "power", q.inductance,
                              auxiliary=q.auxiliary_inductance)
    feedback = compensate(c, "amp", "ref", "out", q.compensator, resistance=q.sense_resistance,
                          error_integral=integral)
    command = linear((1, feedback), (q.reference_feedforward, "reference.v"))
    drive = voltage_pwm(c, "mod", q.period, command, "hi", complement="lo")
    return drive.simulator(c, q.period, steps=48, tol_event=q.period*1e-13, precision='required')


def peak_boost(line, bus_voltage, peak_command, slope=0.0, *, period=10e-6, inductance=10e-6,
               capacitance=None, load=None, rectifier_resistance=0.0):
    """Peak-current boost into a stiff bus or a loaded capacitor initially at bus_voltage.

    Supply both capacitance and load for a dynamic output. slope is the added ramp in A/s.
    """
    c = P.Circuit("Peak-current boost")
    c.V("line", "in", "0", line)
    if (capacitance is None) != (load is None):
        raise ValueError("supply capacitance and load together for a dynamic output")
    if capacitance is None:
        c.V("bus", "out", "0", bus_voltage)
    else:
        c.C("bus", "out", "0", capacitance, v0=bus_voltage)
        c.R("load", "out", "0", load)
    c.L("power", "in", "sw", inductance)
    c.SW("main", "sw", "0", 0, 1e6, "q")
    c.D("rectifier", "sw", "out", 0, rectifier_resistance, 1e6)
    ctl = current_mode(c, "peak", period, "power.i", peak_command, "q",
                       max_interval=0.93, slope=slope)
    return ctl.simulator(c, period, steps=64, tol_event=period*1e-13, precision='required')


def cot_buck(load, *, line=9.0, threshold=3.5, on_time=3e-6, inductance=48e-6,
             capacitance=None, esr=0.0):
    """Constant-on-time buck with resistive load and optional series-ESR output capacitor.

    The autonomous section is 'timer.start'. The measured voltage is v(out).
    """
    c = P.Circuit("Constant-on-time buck")
    c.V("line", "in", "0", line)
    c.SW("main", "in", "sw", 0, 1e6, "q")
    c.D("rectifier", "0", "sw", 0, 0, 1e6)
    c.L("power", "sw", "out", inductance, i0=1.1*threshold/load)
    c.R("load", "out", "0", load)
    if capacitance is None and esr != 0:
        raise ValueError("capacitor ESR requires an output capacitor")
    if capacitance is not None:
        node = "out"
        if esr:
            c.R("esr", "out", "storage", esr)
            node = "storage"
        c.C("output", node, "0", capacitance, v0=1.01*threshold)
    law = constant_time("timer", "v(out)", threshold, "q", on_time=on_time)
    return law.simulator(c, 3*on_time, steps=48, tol_event=on_time*1e-13, precision='required')
