"""Frequency-controlled LLC tank and a centre-tapped full-wave resistive output."""

import numpy as np
import pwlsim as P

from pwlx.smallsignal import Frequency, linearize


def llc(frequency=115e3, *, load=9., drive=12., output_cap=None, reverse=1e7, magnetizing=110e-6):
    """Return a clocked LLC with a resistive load and optional filter capacitance in farads."""
    c = P.Circuit("LLC")
    c.V("Positive", "p", "0", drive)
    c.V("Negative", "n", "0", -drive)
    c.SW("Upper", "p", "b", 0., np.inf, "hi")
    c.SW("Lower", "n", "b", 0., np.inf, "lo")
    c.L("Lr", "b", "s", 22e-6)
    c.C("Cr", "s", "t", 100e-9)
    if magnetizing is not None:
        c.L("Lm", "t", "0", magnetizing)
    c.XF("Turns", [("t", "0", 1), ("a", "0", 1), ("bneg", "0", -1)])
    c.D("Da", "a", "out", 0., 0., reverse)
    c.D("Db", "bneg", "out", 0., 0., reverse)
    c.R("Load", "out", "0", load)
    if output_cap is not None:
        c.C("Cout", "out", "0", output_cap)
    period = 1/frequency
    return P.Simulator(c, period, P.pwm(period, .5, hi="hi", lo="lo"),
                       steps=64, tol_event=period*1e-14, precision='required')


def example(frequency=115e3, *, load=9., output_cap=None, reverse=1e7, magnetizing=110e-6):
    orbit = llc(frequency, load=load, output_cap=output_cap, reverse=reverse,
                magnetizing=magnetizing).steady_state(tol=1e-10)
    model = linearize(orbit, {"frequency": Frequency()}, {"dc": "Load.v", "tank": "v(t)"})
    return orbit, model


if __name__ == "__main__":
    orbit, model = example()
    print(f"Mean rectified voltage {orbit.avg('Load.v'):.6g} V")
    for f in (0., 1000., 10000.):
        h = model.transfer("frequency", "dc", f)
        print(f"{f:g} Hz modulation: {h*1000:.6g} V/kHz")
