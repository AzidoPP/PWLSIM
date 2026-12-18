"""Small signal of a closed voltage loop around an exact periodic orbit (pwlx.smallsignal): Floquet multipliers,
loop gain from a zero-DC series probe, line-to-output transfer, and the same quantities from the averaged model.

The plant is a buck converter whose duty command comes from a proportional controller: an E source forms
cmd = D0 + K (Vref - v(sense)), a comparator against a sawtooth carrier makes the gate.  examples/buck_small_signal.py
shows the open-loop transfer functions with a duty (Edge) input.

usage: python -B guide_small_signal.py"""
import numpy as np
import pwlsim as P
from pwlx.smallsignal import Injection, Source, floquet, linearize

T, VIN, L, C, R = 10e-6, 12.0, 100e-6, 10e-6, 4.0
K, VREF, D0 = 0.05, 4.8, 0.4


def plant():
    c = P.Circuit("proportional voltage loop")
    c.V("Vin", "in", "0", VIN)
    c.SW("Sh", "in", "sw", 1e-6, P.INF, gate="q")
    c.SW("Sl", "sw", "0", 1e-6, P.INF, gate="qn")
    c.L("L1", "sw", "out", L)
    c.C("C1", "out", "0", C)
    c.R("RL", "out", "0", R)
    c.V("Vi", "sense", "out", 0.0)                    # zero-DC series source: the loop-breaking point
    c.Carrier("car", P.Sawtooth(0.0, 1.0, T))
    # control expressions are linear in the outputs: cmd = D0 + K VREF - K v(sense)
    c.E("Ec", "cmd", "0", "%.17g - %.17g*v(sense)" % (D0 + K * VREF, K))
    c.Comparator("q", "v(cmd)", "car")                # q = 1 while cmd > carrier
    c.Logic("qn", "not", ["q"])
    return c


def main():
    orbit = P.Simulator(plant(), T, {}, precision='required').steady_state()
    multipliers = floquet(orbit).multipliers
    assert np.all(np.abs(multipliers) < 1.0)
    print("PASS %-26s largest Floquet multiplier %.4f, mean output %.4f V" % (
        "closed-loop orbit", np.abs(multipliers).max(), orbit.avg("v(out)")))
    # inputs: named ports; outputs: named linear expressions of the engine outputs
    model = linearize(orbit, {"probe": Source("Vi"), "line": Source("Vin")},
                      {"out": "v(out)", "sense": "v(sense)"})
    f = np.array([50.0, 200.0, 1000.0])                # Hz
    loop = model.loop_gain(Injection("probe", returned="out", driven="sense"), f)
    s = 2j * np.pi * f
    h = 1.0 / (1.0 + s * L / R + s * s * L * C)        # averaged filter, r_on -> 0
    t_avg = K * VIN * h                                 # averaged loop gain K Vin H(s)
    err = np.max(np.abs(loop / t_avg - 1.0))
    assert err < 1e-2, err
    print("PASS %-26s loop gain at %s Hz agrees with K Vin H(s) within %.1e relative" % ("loop_gain", f, err))
    audio = model.transfer("line", "out", f)           # closed-loop line-to-output, complex, per input unit
    audio_avg = D0 * h / (1.0 + t_avg)
    err = np.max(np.abs(audio / audio_avg - 1.0))
    assert err < 1e-2, err
    print("PASS %-26s closed-loop v(out) / Vin within %.1e of D H / (1 + T)" % ("transfer", err))


if __name__ == "__main__":
    main()
