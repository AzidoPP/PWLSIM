"""Generic DC, AC, transient, and waveform measurements."""

import numpy as np
import pwlsim as P

from pwlx.analysis import ac_dc, dc_operating_point, measure, transient


def circuit():
    c = P.Circuit("rc")
    c.V("Vin", "in", "0", 5.0)
    c.R("R", "in", "out", 1_000.0)
    c.C("C", "out", "0", 1e-6)
    return c


def main():
    c = circuit()
    dc = dc_operating_point(c, measures={"out": "v(out)"}, precision="required")
    assert abs(dc.values[0]["out"] - 5.0) < 1e-10
    run = transient(c, 0.01, nsamp=200, precision="required")
    ac = ac_dc(c, np.geomspace(1.0, 1e5, 40), drive={"Vin": 1.0},
               output="v(out)", source="Vin", precision="required")
    f3 = 1.0/(2*np.pi*1_000.0*1e-6)
    assert abs(float(ac.poles[0]) + f3) < 1e-7
    print(f"DC v(out) = {dc.values[0]['out']:.9g} V")
    print(f"AC pole = {ac.poles[0].real:.9g} Hz, expected {-f3:.9g} Hz")
    print(f"transient final = {run.raw.value('v(out)', 'end'):.9g} V")
    print(f"peak-to-peak = {measure(run.raw, 'peak_to_peak', 'v(out)'):.9g} V")
    print("PASS analysis rc_generic: DC v(out) and the AC pole against the closed forms")


if __name__ == "__main__":
    main()
