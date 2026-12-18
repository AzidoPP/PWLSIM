"""Reading a Result: exact averages, rms values, peaks, waveforms, Fourier coefficients, power and energy, switching
events and the provenance stamp.  The first circuit has closed forms for every quantity; the second is a switching
converter whose events and balance are read.

usage: python -B guide_results.py"""
import cmath
import math

import numpy as np
import pwlsim as P


def check(name, value, expected, rtol=1e-9):
    assert abs(value - expected) <= rtol * max(abs(expected), 1e-30), (name, value, expected)
    print("PASS %-26s %.9g (expected %.9g)" % (name, value, expected))


def linear_quantities():
    A, f, R, L = 10.0, 1e3, 5.0, 1e-3
    c = P.Circuit("series RL on a sine")
    c.V("Vs", "in", "0", P.Sine(amplitude=A, freq=f))
    c.R("R1", "in", "x", R)
    c.L("L1", "x", "0", L)
    T = 1.0 / f
    r = P.Simulator(c, T, precision='required').steady_state()  # a periodic source: the orbit spans its period
    w = 2.0 * math.pi * f
    Z = complex(R, w * L)
    I = A / abs(Z)                                     # peak current
    assert abs(r.avg("L1.i")) < 1e-12 * I
    check("rms", r.rms("L1.i"), I / math.sqrt(2.0))
    check("mean_square", r.mean_square("L1.i"), I * I / 2.0)
    check("integral_prod", r.integral_prod("R1.i", "R1.v") / r.span, I * I * R / 2.0)
    check("power in R1", r.power("R1"), I * I * R / 2.0)
    check("energy in R1 over T", r.energy("R1"), I * I * R / 2.0 * T)
    pk = r.peak("L1.i")
    check("peak max", pk["max"], I)
    check("peak min", pk["min"], -I)
    # Fourier: c_k = (1/T) integral y exp(-j k w t) dt, k = 0 .. nmax; the sine source is A sin(wt), phase 0
    c1 = r.fourier("L1.i", 3)[1]
    expected = A / Z / (2j)                            # the phasor A/Z of a sine drive, as a complex amplitude / 2
    check("fourier |c1|", abs(c1), abs(expected))
    check("fourier arg c1", cmath.phase(c1), cmath.phase(expected), rtol=1e-9)
    check("harmonic rms 1", r.harmonic_rms("L1.i", 3)[1], I / math.sqrt(2.0))
    assert abs(r.fourier("L1.i", 3)[3]) < 1e-12 * I
    # waveforms: samples are uniform in time (nsamp per period, default 1000); wave() adds both sides of each event
    t, i = r.samples("L1.i")
    assert len(t) == 1000 and abs(t[1] - t[0] - T / 1000.0) < 1e-18
    k = int(np.argmax(i))
    assert abs(i[k] - I) < 2e-4 * I
    t2, q = r.integral_wave("L1.i")                    # exact cumulative integral at the sample times
    assert abs(q[-1] - r.integral("L1.i")) < 1e-3 * I * T
    print("PASS %-26s %d uniform samples, peak sample %.6f A, exact peak %.6f A" % ("samples", len(t), i[k], I))
    # values at the ends of the record and the state vector
    check("value at start", r.value("L1.i", "start"), r.x0[0])
    check("value at end", r.value("L1.i", "end"), r.x1[0], rtol=1e-9)
    assert r.state()["L1.i"] == r.x0[0] and "L1.i" in r.state("end")
    # expressions: linear combinations of outputs, with coefficients
    check("expression rms", r.rms("R1.v + L1.v"), A / math.sqrt(2.0))


def converter_quantities():
    T = 20e-6
    c = P.Circuit("buck")
    c.V("Vin", "in", "0", 12.0)
    c.SW("Sh", "in", "sw", 0.01, P.INF, gate="hi")
    c.SW("Sl", "sw", "0", 0.01, P.INF, gate="lo")
    c.L("L1", "sw", "out", 100e-6)
    c.C("C1", "out", "0", 10e-6)
    c.R("RL", "out", "0", 4.0)
    r = P.Simulator(c, T, {"hi": [(0.0, 0.4 * T)], "lo": [(0.4 * T, T)]}, precision='required').steady_state()
    b = r.balance()
    assert b["rel"] < 1e-9
    print("PASS %-26s P_in %.6f W = P_diss %.6f W (relative residual below 1e-9)" % ("power balance", b["P_in"], b["P_diss"]))
    loss = r.losses()                                   # average dissipation in every R, SW, D element
    check("losses add up", sum(loss.values()), b["P_diss"], rtol=1e-9)
    # one conduction interval of Sh: its on-state integrals divide by the span for averages
    on = r.split("Sh")["on"]
    check("Sh on-time", on["t"], 0.4 * T)
    check("Sh conduction loss", on["int_vi"] / r.span, loss["Sh"], rtol=1e-9)
    # events: one record per scheduled or state-driven change of configuration
    kinds = sorted({e["kind"] for e in r.events})
    assert kinds == ["gate"], kinds
    ev = r.switching("Sh")                              # the changes of one switch or diode, with v / i around them
    assert [e["new"] for e in ev] == [1, 0]
    assert ev[0]["t"] == 0.0 and ev[1]["t"] == 0.4 * T
    check("Sh turn-off current", ev[1]["i_before"], r.peak("L1.i")["max"], rtol=1e-9)
    assert ev[1]["i_after"] == 0.0
    rows = r.event_table(elements=["Sh"])
    assert len(rows) == 2 and rows[0][1] == "gate"
    audit = r.audit()
    assert audit["ok"]
    print("PASS %-26s %d pieces, %d events, complementarity audit ok" % ("record", len(r.pieces), len(r.events)))
    # provenance: what computed this result
    stamp = r.code_stamp()
    assert stamp.startswith("pwlsim-exec:")
    print("PASS %-26s a string starting with pwlsim-exec:" % "code stamp")


def main():
    linear_quantities()
    converter_quantities()


if __name__ == "__main__":
    main()
