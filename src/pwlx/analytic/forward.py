"""Single-switch forward stage with a demagnetizing winding returning energy to the input."""
from dataclasses import dataclass

import numpy as np
import pwlsim as P

from pwlx.analytic.discontinuous import DiscontinuousOrbit
from pwlx.analytic.reference import bisect_zero


@dataclass(frozen=True)
class ForwardParts:
    voltage: float = 6.
    period: float = 0.2
    duty: float = 0.28
    secondary: float = 1.6
    reset: float = 1.25
    magnetizing: float = 0.48
    load: float = 3.
    output_c: float = 0.16
    output_l: float = 0.45
    forward_drop: float = 0.2
    output_esr: float = 0.


def reset_current(p, reverse_r):
    """Primary magnetizing ramp, reset ramp and post-reset leakage tail."""
    on = p.period*p.duty
    rise = p.voltage/p.magnetizing
    fall = rise/p.reset
    tau = p.magnetizing*p.reset**2/reverse_r
    valley = 0.
    if tau:
        def closure(valley):
            idle = p.period-on-(valley+rise*on)/fall
            return fall*tau*np.expm1(-idle/tau)-valley
        valley = bisect_zero(closure, -fall*tau, 0.)
    peak = valley+rise*on
    return DiscontinuousOrbit(p.voltage/p.reset, p.magnetizing, p.period, on, peak/fall, valley, peak,
                              rise, fall, tau, (1+p.reset)*p.voltage/reverse_r)


def simulator(p, reverse_reset, reverse_freewheel, output, v0, il0, im0, precision=None):
    c = P.Circuit()
    c.V("E", "p", "0", p.voltage)
    c.SW("Q", "s", "0", 0., np.inf, gate="g")
    c.XF("X", [("p", "s", 1.), ("0", "r", p.reset), ("sec", "0", p.secondary)])
    c.L("M", "p", "s", p.magnetizing, i0=im0)
    c.D("reset", "r", "p", 0., 0., reverse_reset)
    c.D("D", "sec", "sw", p.forward_drop, 0., np.inf)
    c.D("free", "0", "sw", 0., 0., reverse_freewheel)
    c.L("L", "sw", "out", p.output_l, i0=il0)
    if output is None:
        if p.output_esr:
            c.R("ESR","out","oc",p.output_esr)
        c.C("C", "oc" if p.output_esr else "out", "0", p.output_c, v0=v0)
    else:
        c.V("clamp", "out", "0", output)
    c.R("load", "out", "0", p.load)
    return P.Simulator(c, p.period, {"g": [(0., p.duty*p.period)]}, steps=37, precision=precision)


def output_modes(p,free_r):
    """Three output-filter arcs including the series voltage across capacitor ESR."""
    divider = p.load/(p.load+p.output_esr)
    terminal = np.array([p.output_esr*divider,divider])
    capacitor_i = np.array([1.,0.])-terminal/p.load
    off = np.stack((-terminal/p.output_l,capacitor_i/p.output_c))
    idle = off.copy()
    idle[0,0] -= free_r/p.output_l
    drive = p.secondary*p.voltage-p.forward_drop
    stages = ((off,np.array([drive/p.output_l,0.])),(off,np.zeros(2)),(idle,np.zeros(2)))
    return stages,terminal,capacitor_i
