"""Phasor (small-signal) analysis of a circuit in one configuration: ac_analysis, its ACResult, a switch / diode state
override, a first-harmonic start state for steady_state, and the equivalent capacitance of a PWL charge curve.

usage: python -B guide_ac.py"""
import math

import numpy as np
import pwlsim as P


def check(name, value, expected, rtol=1e-9):
    assert abs(value - expected) <= rtol * max(abs(expected), 1e-30), (name, value, expected)
    print("PASS %-26s %.9g (expected %.9g)" % (name, value, expected))


def main():
    R, C, L = 100.0, 1e-6, 1e-3
    c = P.Circuit("RLC low-pass")
    c.V("Vin", "in", "0", 0.0)                    # the DC value does not enter a phasor analysis
    c.R("R1", "in", "a", R)
    c.L("L1", "a", "out", L)
    c.C("C1", "out", "0", C)
    f = np.array([100.0, 1e3, 5e3])               # frequencies in Hz (>= 0); peak phasors
    ac = P.ac_analysis(c, f, drive={"Vin": 1.0})  # 1 V peak at the source Vin
    s = 2j * math.pi * f
    h = 1.0 / (1.0 + s * R * C + s * s * L * C)
    check("transfer v(out)/Vin", abs(ac.transfer("v(out)", "Vin")[1]), abs(h[1]))
    assert np.allclose(ac.value("v(out)"), h, rtol=1e-9)
    z = R + s * L + 1.0 / (s * C)
    assert np.allclose(ac.zin("Vin"), z, rtol=1e-9)
    print("PASS ACResult              v(out) = %s V at %s Hz" % (np.array2string(np.abs(ac.value("v(out)")), precision=5), f))
    check("power in R1 at 1 kHz", ac.power("R1")[1], 0.5 * abs(1.0 / z[1]) ** 2 * R)

    # a diode is off in a phasor analysis unless the state is given: states={'D1': 'on'} replaces it by its on-line
    d = P.Circuit("diode in series")
    d.V("Vin", "in", "0", 0.0)
    d.D("D1", "in", "a", 0.7, 2.0, P.INF)
    d.R("R1", "a", "0", 8.0)
    off = P.ac_analysis(d, [1e3], drive={"Vin": 1.0})
    on = P.ac_analysis(d, [1e3], drive={"Vin": 1.0}, states={"D1": "on"})
    check("diode off: v(a)", abs(off.value("v(a)")[0]), 0.0)
    check("diode on:  v(a)", abs(on.value("v(a)")[0]), 8.0 / 10.0)

    # a PWL capacitor takes its incremental capacitance at a bias voltage
    qv = [(0.0, 0.0), (10.0, 1e-9), (100.0, 1.5e-9)]       # 100 pF below 10 V, then 5.6 pF
    check("cq_capacitance (small)", P.cq_capacitance(qv, 5.0), 1e-10)
    check("cq_capacitance (charge)", P.cq_capacitance(qv, 50.0, "charge"), (1e-9 + 40.0 * (0.5e-9 / 90.0)) / 50.0)

    # a first-harmonic start state for steady_state of a driven, switched circuit: here the same RLC driven by a
    # square wave bridge voltage; the phasor solution is the first harmonic of the orbit
    Tsw = 1e-4
    q = P.Circuit("RLC on a square wave")
    q.V("Vin", "in", "0", P.Square(low=-1.0, high=1.0, period=Tsw))
    q.R("R1", "in", "a", R)
    q.L("L1", "a", "out", L)
    q.C("C1", "out", "0", C)
    sim = P.Simulator(q, Tsw, precision='required')
    r = sim.steady_state()
    w = 2.0 * math.pi / Tsw
    zq = R + 1j * w * L + 1.0 / (1j * w * C)
    i1 = 4.0 / math.pi / zq                              # first harmonic of the current: 4 V / pi over Z
    c1 = r.fourier("L1.i", 1)[1]
    check("fundamental of the orbit", 2.0 * abs(c1), abs(i1), rtol=1e-9)
    x0 = P.fha_initial_state(sim, 1.0 / Tsw, {"Vin": -4j / math.pi})   # {state name: value} for steady_state(x0=...)
    assert set(x0) >= {"L1.i", "C1.v"}
    r2 = sim.steady_state(x0=x0)
    check("start from the FHA state", r2.rms("L1.i"), r.rms("L1.i"), rtol=1e-9)


if __name__ == "__main__":
    main()
