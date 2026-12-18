"""Steady state and small signal of an open-loop synchronous buck: line-to-output and duty-to-output transfer
functions from the exact periodic orbit (pwlx.smallsignal), against the averaged model far below the switching
frequency:  v_out / v_g = D H(s),  v_out / d = V_g H(s),  H(s) = 1 / (1 + s L / R + s^2 L C)  (r_on -> 0).

usage: python -B buck_small_signal.py"""
import numpy as np
import pwlsim as P
from pwlx.smallsignal import Edge, Source, floquet, linearize

T, D, VG, L, C, R = 20e-6, 0.4, 12.0, 100e-6, 10e-6, 4.0


def orbit():
    c = P.Circuit("open-loop buck")
    c.V("Vin", "in", "0", VG)
    c.SW("Supper", "in", "sw", 1e-6, P.INF, gate="hi")
    c.SW("Slower", "sw", "0", 1e-6, P.INF, gate="lo")
    c.L("L1", "sw", "out", L)
    c.C("C1", "out", "0", C)
    c.R("Rload", "out", "0", R)
    sim = P.Simulator(c, T, {"hi": [(0.0, D * T)], "lo": [(D * T, T)]}, precision='required')
    return sim.steady_state()


def main():
    res = orbit()
    multipliers = floquet(res).multipliers
    assert np.all(np.abs(multipliers) < 1.0), multipliers
    # inputs: the supply voltage, and the turn-off edge of the upper switch / turn-on of the lower one at phase D,
    # moved by T seconds per unit of duty
    model = linearize(res, {"line": Source("Vin"), "duty": Edge(D, T)}, {"output": "v(out)"})
    f = np.array([50.0, 200.0, 1000.0])
    s = 2j * np.pi * f
    h = 1.0 / (1.0 + s * L / R + s**2 * L * C)
    line = model.transfer("line", "output", f)
    duty = model.transfer("duty", "output", f)
    err_line = np.max(np.abs(line - D * h) / np.abs(D * h))
    err_duty = np.max(np.abs(duty - VG * h) / np.abs(VG * h))
    assert err_line < 1e-4 and err_duty < 1e-4, (err_line, err_duty)
    print("PASS steady state: Floquet multipliers %s" % np.array2string(np.abs(multipliers), precision=4))
    print("PASS small signal vs averaged model at %s Hz: line-to-output within %.1e, duty-to-output within %.1e"
          % (", ".join("%g" % x for x in f), err_line, err_duty))
    return line, duty


if __name__ == "__main__":
    main()
