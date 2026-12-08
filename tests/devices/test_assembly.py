"""A rejected composite stamp leaves an existing circuit usable for a corrected build."""

from .checks import error, run
import numpy as np
import pwlsim as P
from pwlx.devices import (Channel, ChargeCurve, CoerciveLoop, FluxCurve, MosfetCaps,
                          add_mosfet, add_transformer)


def test_retry_after_rejected_macro():
    """A duplicate late capacitor and an invalid nested hysteresis model preserve
    the original netlist. The corrected device has the independent RL port impedance.
    """
    c = P.Circuit()
    c.V("bus", "p", 0, 0.)
    c.C("Q.gd", "p", 0, 10e-12)
    initial = c.summary()
    caps = MosfetCaps(*(ChargeCurve.linear(a) for a in (2e-9,.2e-9,1.5e-9)))
    try:
        add_mosfet(c, "Q", "p", 0, level=2, gate="g", gate_pin="pin", channel=Channel(.2), caps=caps)
    except ValueError:
        assert c.summary() == initial
    else:
        raise AssertionError("the late duplicate Q.gd needs to reject the complete macro")

    args = dict(magnetizing=FluxCurve([0., 1., 4.], [0., 120e-6, 141e-6]), leakage=[3e-6, 8e-6])
    ports = [("p",0,1.), ("s",0,2.)]
    try:
        add_transformer(c, "T", ports, hysteresis=object(), **args)
    except TypeError:
        assert c.summary() == initial
    else:
        raise AssertionError("an invalid core law should leave the prefix reusable")
    xf = add_transformer(c, "T", ports, hysteresis=CoerciveLoop(0.), **args)
    f = 10e3
    r = P.ac_analysis(c, f, {"bus":1}, states=xf.controls.initial)
    jw = 2j*np.pi*f
    return error(r.zin("bus"), 1/(1/(jw*123e-6)+jw*10e-12)), 1e-12


if __name__ == "__main__":
    raise SystemExit(int(bool(run(globals()))))
