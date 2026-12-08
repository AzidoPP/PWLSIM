"""Engine runs of the core controlled sources and registered devices against closed forms."""

import sys
from pathlib import Path

import numpy as np


import pwlsim as P
from pwlx.devices import add_device


def check(name, value, expected, tol=1e-10):
    if not np.allclose(value, expected, rtol=tol, atol=tol):
        raise AssertionError(f"{name}: {value!r} != {expected!r}")


def _end(ckt, node, gates=None):
    return P.Simulator(ckt, 1e-3, gates or {}, steps=16).transient(1e-3, nsamp=8).value(f"v({node})", "end")


def _sensed(kind):
    """2 V across 2 Ohm (I(Vs) = -1 A, SPICE sign) and the controlled source of the given kind into 1 kOhm"""
    c = P.Circuit("controlled-" + kind)
    c.V("Vs", "sense", "0", 2.)
    c.R("Rs", "sense", "0", 2.)
    c.R("Load", "out", "0", 1000.)
    {"E": lambda: c.E("X", "out", "0", ("sense", "0", 3.)), "G": lambda: c.G("X", "out", "0", ("sense", "0", .001)),
     "F": lambda: c.F("X", "out", "0", "Vs", 3.), "H": lambda: c.H("X", "out", "0", "Vs", 3.)}[kind]()
    return _end(c, "out")


def controlled_checks():
    check("VCVS", _sensed("E"), 6.)                     # 3 x 2 V
    check("VCCS", _sensed("G"), -2.)                    # 1 mS x 2 V out of node out into 1 kOhm
    check("CCCS", _sensed("F"), 3000.)                  # 3 x (-1 A) from out to 0
    check("CCVS", _sensed("H"), -3.)                    # 3 Ohm x (-1 A)
    # unity-gain amplifier clamped at 1 V: the registered op-amp with ideal output-level diodes
    c = P.Circuit("limited")
    c.V("Vin", "in", "0", 2.)
    c.R("Load", "out", "0", 1000.)
    add_device(c, "opamp", "A", "in", "out", "out", "0", gain=1e6, vol=-1., voh=1.)
    check("limited amplifier", _end(c, "out"), 1.)


def semiconductor_checks():
    # zener: 5 V through 100 ohm; breakdown conducts, v = vz + rz i, i = (5 - vz) / (100 + rz); forward below
    vz, ron, vf = 3.3, .1, .7
    for vin in (5., -5.):
        ckt = P.Circuit("zener")
        ckt.V("Vin", "in", "0", vin)
        ckt.R("Rs", "in", "k", 100.)
        add_device(ckt, "zener", "Z", "0", "k", vf=vf, ron=ron, vz=vz, rz=ron, roff=1e9)
        knee = vz if vin > 0 else -vf
        i = (vin - knee) / (100. + ron)
        # roff = 1e9 of the blocking branch in parallel: relative effect < 1e-9 at these levels
        check(f"zener {vin:+g} V", _end(ckt, "k"), knee + ron * i, 1e-8)
    for vin in (5., -5.):
        ckt = P.Circuit("bidirectional")
        ckt.V("Vin", "in", "0", vin)
        add_device(ckt, "bidirectional_switch", "B", "in", "out", "gate", ron=.1, roff=1e9)
        ckt.R("Load", "out", "0", 100.)
        check(f"bidirectional switch on {vin:+g} V", _end(ckt, "out", {"gate": [(0., 1e-3)]}), vin * 100. / 100.2,
              1e-8)
    ckt = P.Circuit("bidirectional-off")
    ckt.V("Vin", "in", "0", 5.)
    add_device(ckt, "bidirectional_switch", "B", "in", "out", "gate", ron=.1, roff=1e9)
    ckt.R("Load", "out", "0", 100.)
    check("bidirectional switch off", _end(ckt, "out", {"gate": []}), 5. * 100. / (100. + 2e9), 1e-9)


def main():
    controlled_checks()
    semiconductor_checks()
    print("PASS elements: core controlled sources (4), clamped amplifier, zener and bidirectional switch vs "
          "closed forms")


if __name__ == "__main__":
    main()
