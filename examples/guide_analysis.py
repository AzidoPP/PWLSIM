"""The analysis layer (pwlx.analysis): one-call analyses of a Circuit or Simulator -- operating point, DC sweep, AC,
periodic steady state, transient, time-domain frequency response, a converter report and a load step -- each result
checked against a closed form.

usage: python -B guide_analysis.py"""
import math

import numpy as np
import pwlsim as P
import pwlx.analysis as A


def check(name, value, expected, rtol=1e-9):
    assert abs(value - expected) <= rtol * max(abs(expected), 1e-30), (name, value, expected)
    print("PASS %-26s %.9g (expected %.9g)" % (name, value, expected))


T = 20e-6
GATES = {"hi": [(0.0, 0.4 * T)], "lo": [(0.4 * T, T)]}


def buck():
    c = P.Circuit("buck")
    c.V("Vin", "in", "0", 12.0)
    c.SW("Sh", "in", "sw", 0.01, P.INF, gate="hi")
    c.SW("Sl", "sw", "0", 0.01, P.INF, gate="lo")
    c.L("L1", "sw", "out", 100e-6)
    c.C("C1", "out", "0", 10e-6)
    c.R("RL", "out", "0", 4.0)
    return c


def static_and_ac():
    d = P.Circuit("diode and resistor")
    d.V("V1", "a", "0", 10.0)
    d.R("R1", "a", "b", 1e3)
    d.D("D1", "b", "0", 0.7, 1.0, P.INF)
    # DCResult: every admissible switch branch
    op = A.dc_operating_point(d, measures={"vb": "v(b)"}, precision='required')
    check("operating point v(b)", op.values[0]["vb"], 0.7 + (10.0 - 0.7) / 1001.0)
    assert op.metadata["states"][0] == {"D1": True}              # the diode conducts
    sweep = A.dc_sweep(d, "V1", [0.0, 0.5, 1.0, 5.0], measures={"vb": "v(b)"}, precision='required')
    check("dc_sweep at V1 = 5", sweep.forward_measurements["vb"][-1], 0.7 + (5.0 - 0.7) / 1001.0)
    assert np.allclose(sweep.reverse_measurements["vb"], sweep.forward_measurements["vb"][::-1])
    rc = P.Circuit("RC")
    rc.V("Vin", "in", "0", 0.0)
    rc.R("R1", "in", "out", 1e3)
    rc.C("C1", "out", "0", 1e-6)
    f = np.array([100.0, 1000.0])
    ac = A.ac_analysis(rc, f, drive={"Vin": 1.0}, output="v(out)", source="Vin", precision='required')
    h = 1.0 / (1.0 + 2j * math.pi * f * 1e-3)
    assert np.allclose(ac.transfer("v(out)", "Vin"), h, rtol=1e-9)
    gain_db, phase_deg = ac.bode("v(out)", "Vin")
    check("AC gain at 1 kHz [dB]", gain_db[1], 20.0 * math.log10(abs(h[1])))
    check("AC pole [Hz]", float(ac.poles[0].real), -1.0 / (2.0 * math.pi * 1e-3))


def time_domain():
    c = buck()
    r = A.periodic(c, period=T, gates=GATES, measures={"vout": "v(out)"}, outputs=["v(out)"], precision='required')
    check("periodic v(out)", r.scalars["vout"], 0.4 * 12.0 * 4.0 / 4.01)
    t, v = r.waveforms["v(out)"]
    check("sampled mean (trapezoid)", A.average(r.raw, "v(out)"), r.raw.avg("v(out)"), rtol=1e-3)
    pp = A.peak_to_peak(r.raw, "v(out)")
    assert 0.1 < pp < 0.2
    rep = A.steady_state_report(r.raw, expressions=["v(out)"], input_port="Vin", output_port="RL")
    assert rep.balance["rel"] < 1e-9 and 0.99 < rep.efficiency < 1.0
    print("PASS %-26s efficiency %.5f, ripple v(out) %.4f V, losses %s W" % (
        "steady_state_report", rep.efficiency, rep.ripple["v(out)"],
        {k: round(v, 5) for k, v in rep.losses.items()}))
    tr = A.transient(c, 100e-6, period=T, gates=GATES, measures={"vend": lambda res: res.value("v(out)", "end")},
                     precision='required')
    assert 0.0 < tr.scalars["vend"] < 12.0
    # a load step from 4 ohm to 2 ohm after the steady state; 2 ms is many time constants of the output filter
    step = A.load_step(c, "RL", 4.0, 2.0, 2e-3, period=T, gates=GATES, precision='required')
    c2 = buck()
    c2.set("RL", 2.0)
    settled = A.periodic(c2, period=T, gates=GATES, precision='required').raw  # the periodic orbit at the new load
    check("load step settles", step.raw.value("v(out)", "end"), settled.value("v(out)", "end"), rtol=1e-6)


def frequency_response():
    rc = P.Circuit("RC")
    rc.V("Vin", "in", "0", 0.0)
    rc.R("R1", "in", "out", 1e3)
    rc.C("C1", "out", "0", 1e-6)
    f = np.array([50.0, 159.1549, 1000.0])
    fra = A.time_fra(rc, f, source="Vin", output="v(out)", cycles=2, samples_per_cycle=16, rtol=1e-9,
                     precision='required')
    exact = 1.0 / (1.0 + 2j * math.pi * f * 1e-3)
    assert np.all(np.abs(fra.raw.gain / exact - 1.0) < 1e-6)
    print("PASS %-26s measured by injection into the time domain, within 1e-6 of 1/(1 + j w tau)" % "time_fra")


def test_plan():
    # a test plan: rows "name | analysis | measure | limit | key=value ..."; extra key=value fields are parameters
    # that analyse() receives (as floats); a measure is looked up in the result's scalars, else result.avg(...)
    def analyse(parameters):
        c = buck()
        c.set("RL", parameters["RL"])
        return A.periodic(c, period=T, gates=GATES, measures={"vout": "v(out)"}, precision='required')

    plan = "nominal | periodic | vout | 4.78 <= x <= 4.80 | RL=4\nheavy | periodic | vout | x > 4.79 | RL=1"
    result = A.run_plan(plan, analyse=analyse)
    assert [row["pass"] for row in result.rows] == [True, False]
    check("plan row nominal", result.rows[0]["value"], 0.4 * 12.0 * 4.0 / 4.01)
    print("PASS %-26s %d rows, %d passed: %s" % ("run_plan", len(result.rows), result.passed, result.rows[1]["reason"]))


def main():
    static_and_ac()
    time_domain()
    frequency_response()
    test_plan()


if __name__ == "__main__":
    main()
