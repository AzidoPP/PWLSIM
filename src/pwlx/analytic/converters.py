"""CCM converter fixtures and their separately written two-state Kirchhoff models."""
from dataclasses import dataclass

import numpy as np
import pwlsim as P


@dataclass(frozen=True)
class OperatingPoint:
    voltage: float = 8.0
    period: float = 0.125
    duty: float = 0.375
    inductance: float = 0.42
    capacitance: float = 0.13
    load: float = 4.0
    winding_r: float = 0.0
    switch_r: float = 0.0
    diode_r: float = 0.0
    drop: float = 0.0
    esr: float = 0.0
    turns: float = 1.5


def ccm_simulator(topology, p, *, reduce=True, reverse_r=np.inf, zero_current_switch=False, precision=None):
    """Build a signed two-state stage with its flyback inductance referred to the primary."""
    c = P.Circuit(topology)
    c.V("E", "in", "0", p.voltage)
    if topology == "buck":
        switch, diode, winding = ("in", "sw"), ("0", "sw"), ("sw", "out")
    elif topology == "boost":
        switch, diode, winding = ("sw", "0"), ("sw", "out"), ("in", "sw")
    elif topology == "inverting":
        switch, diode, winding = ("in", "sw"), ("out", "sw"), ("sw", "0")
    elif topology == "flyback":
        switch, diode, winding = ("sw", "0"), ("anode", "out"), ("in", "sw")
        c.XF("X", [("in", "sw", 1), ("0", "anode", p.turns)])
    else:
        raise ValueError(topology)
    c.SW("Q", *switch, p.switch_r, np.inf, gate="g")
    if zero_current_switch:
        c.SW("D", *diode, 0., np.inf, gate="rect")
    else:
        c.D("D", *diode, p.drop, p.diode_r, reverse_r)
    c.L("L", winding[0], "w", p.inductance)
    c.R("Cu", "w", winding[1], p.winding_r)
    pos, neg = ("0", "out") if topology == "inverting" else ("out", "0")
    c.R("load", pos, neg, p.load)
    c.R("esr", pos, "cap", p.esr)
    c.C("C", "cap", neg, p.capacitance)
    edge = p.duty*p.period
    gates = {"g": [(0., edge)]}
    if zero_current_switch:
        gates["rect"] = [(edge, p.period)]
    sim = P.Simulator(c, p.period, gates, steps=32, reduce=reduce, precision=precision)
    if zero_current_switch:
        sim.add_trigger("rectifier-zero", "L.i", "rect", 0, direction=-1)
    return sim


def ccm_intervals(topology, p):
    """Each interval contains A, b, duration, and rows for terminal observables on [iL,vC,1]."""
    intervals, outputs = [], []
    for on in (True, False):
        feed = float(on or topology == "boost")
        delivery = 1.0 if topology == "buck" else float(not on)
        if topology == "flyback":
            delivery /= p.turns
        diode_factor = float(not on) / (p.turns if topology == "flyback" else 1)
        path_r = p.winding_r + (p.switch_r if on else p.diode_r * diode_factor**2)
        divider = p.load / (p.load + p.esr)
        out = np.array([p.esr * divider * delivery, divider, 0.])
        current = np.array([1., 0., 0.])
        cap_i = delivery * current - out / p.load
        v_inductor = np.array([-path_r, 0., feed * p.voltage - diode_factor * p.drop]) - delivery * out
        rows = np.vstack((v_inductor / p.inductance, cap_i / p.capacitance))
        duration = (p.duty if on else 1 - p.duty) * p.period
        intervals.append((rows[:, :2], rows[:, 2], duration))
        output = {"L.i": current, "Cu.i": current, "C.i": cap_i, "esr.i": cap_i,
                  "load.v": out, "load.i": out / p.load, "E.i": -feed * current,
                  "Q.i": float(on) * current, "D.i": diode_factor * current,
                  "C.v": np.array([0., 1., 0.])}
        if topology == "flyback":
            output["X.w0.i"] = -float(not on) * current
            output["X.w1.i"] = diode_factor * current
        outputs.append(output)
    return intervals, outputs
