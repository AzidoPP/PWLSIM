"""Building circuits: one small circuit per element family, each solved exactly and checked against a closed form.

Every circuit is a pwlsim.Circuit; a Simulator with a period T turns it into runs.  Circuits without switching use a
DC steady state (the period only sets the output sampling of the record).  Units are SI throughout.

usage: python -B guide_elements.py"""
import math

import pwlsim as P
from pwlx.devices import add_device

T = 1e-3        # period of the simulator [s]; the circuits below have no gate schedule


def dc(c, **kw):
    """DC steady state of a circuit without switching: a Result over one period T"""
    return P.Simulator(c, T, precision='required').steady_state(**kw)


def check(name, value, expected, rtol=1e-9):
    assert abs(value - expected) <= rtol * max(abs(expected), 1e-30), (name, value, expected)
    print("PASS %-22s %.9g (closed form %.9g)" % (name, value, expected))


def passives():
    c = P.Circuit("divider")                    # the title is free text
    c.V("V1", "in", "0", 10.0)                  # V(name, n+, n-, value): v(n+) - v(n-) = value
    c.R("R1", "in", "mid", 3e3)                 # R(name, n1, n2, ohm)
    c.R("R2", "mid", "0", 1e3)
    c.C("C1", "mid", "0", 1e-6, v0=0.0)         # C(name, n1, n2, farad, v0=0): v0 = v(n1) - v(n2) at t = 0
    c.L("L1", "mid", "x", 1e-3, i0=0.0)         # L(name, n1, n2, henry, i0=0): i0 flows n1 -> n2 at t = 0
    c.R("R3", "x", "0", 1e3)
    r = dc(c)
    # the inductor is a short at DC: R2 || R3 against R1
    check("divider v(mid)", r.value("v(mid)"), 10.0 * 500.0 / 3500.0)
    check("inductor current", r.avg("L1.i"), 10.0 * 500.0 / 3500.0 / 1e3)


def sources_and_laws():
    c = P.Circuit("laws")
    c.V("Vs", "a", "0", P.Sine(amplitude=2.0, freq=1e3, offset=1.0))
    c.R("R1", "a", "0", 100.0)
    c.I("Ib", "0", "b", 0.01)                   # I(name, n+, n-, value): flows n+ -> source -> n-
    c.R("R2", "b", "0", 50.0)
    c.V("Vp", "p", "0", P.Pulse(v1=0.0, v2=5.0, delay=0.0, rise=0.0, fall=0.0, width=0.25e-3, period=1e-3))
    c.R("R3", "p", "0", 1.0)
    r = P.Simulator(c, T, precision='required').steady_state()  # sources with period 1 ms: the orbit spans one period
    check("sine offset avg", r.avg("v(a)"), 1.0)
    check("sine rms", r.rms("v(a)"), math.sqrt(1.0 + 2.0**2 / 2.0))
    check("current source v(b)", r.avg("v(b)"), 0.01 * 50.0)
    check("pulse avg", r.avg("v(p)"), 5.0 * 0.25)


def switches_and_diodes():
    # buck stage with a diode: gates are named bits scheduled by the Simulator
    c = P.Circuit("diode buck")
    c.V("Vin", "in", "0", 12.0)
    c.SW("S1", "in", "sw", 0.0, P.INF, gate="g")     # SW(name, n1, n2, ron, roff, gate): ideal when ron=0, roff=inf
    c.D("D1", "0", "sw", 0.0, 0.0, P.INF)            # D(name, anode, cathode, vf, ron, roff, tau=None)
    c.L("L1", "sw", "out", 100e-6)
    c.C("C1", "out", "0", 100e-6)
    c.R("RL", "out", "0", 2.0)
    Tsw = 10e-6
    sim = P.Simulator(c, Tsw, {"g": [(0.0, 0.4 * Tsw)]}, precision='required')
    r = sim.steady_state()
    # ideal elements; the load draws a continuous inductor current here: v_out = D V_in
    check("diode buck v(out)", r.avg("v(out)"), 0.4 * 12.0, rtol=1e-6)
    off = [e for e in r.switching("D1") if e["new"] == 0]
    assert off, "the diode must turn off once per period"
    print("PASS diode events       D1 turns off at t = %.6g s of the period" % off[0]["t"])


def magnetics():
    c = P.Circuit("transformers")
    c.V("Vs", "p", "0", P.Square(low=-10.0, high=10.0, period=T))
    # ideal two-winding transformer: v_k / N_k equal, sum N_k i_k = 0; windings (n1, n2, turns), i_k enters n1
    c.XF("X1", [("p", "0", 1.0), ("s", "0", 4.0)])
    c.R("RL", "s", "0", 80.0)
    # two coupled inductors: K gives the full inductance matrix in henry (self values on the diagonal)
    c.V("Vc", "c", "0", 5.0)
    c.R("Rs", "c", "a", 1.0)
    c.L("La", "a", "0", 1e-3)
    c.L("Lb", "b", "0", 4e-3)
    c.K("K1", ["La", "Lb"], [[1e-3, 1.5e-3], [1.5e-3, 4e-3]])    # k = 1.5e-3 / sqrt(1e-3 * 4e-3) = 0.75
    c.R("Rb", "b", "0", 10.0)
    r = P.Simulator(c, T, precision='required').steady_state()
    check("ideal XF v(s)", r.rms("v(s)"), 40.0)
    check("XF load power", r.power("RL"), 40.0**2 / 80.0)
    check("coupled L at DC", r.avg("La.i"), 5.0)       # inductors are shorts at DC, Rs only limits the primary


def controlled_sources():
    c = P.Circuit("controlled")
    c.V("V1", "in", "0", 2.0)
    c.R("R0", "in", "0", 1e3)
    c.E("E1", "e", "0", "3*v(in) + 1")                # voltage source, linear expression of outputs
    c.R("Re", "e", "0", 1e3)
    c.G("G1", "0", "g", "0.002*v(in)")                # current source: flows n+ -> n- through the element
    c.R("Rg", "g", "0", 500.0)
    c.F("F1", "0", "f", "V1", 10.0)                   # current gain times the current of the sensing element V1
    c.R("Rf", "f", "0", 100.0)
    c.H("H1", "h", "0", "R0", 50.0)                   # v(h) = 50 * i(R0)
    c.R("Rh", "h", "0", 100.0)
    r = dc(c)
    check("E v(e)", r.avg("v(e)"), 7.0)
    check("G v(g)", r.avg("v(g)"), 0.002 * 2.0 * 500.0)
    # V1 delivers 2 mA into R0: its branch current i(V1) flows from n+ through the source to n-, so it is -2 mA
    check("F v(f)", r.avg("v(f)"), 10.0 * (-2e-3) * 100.0)
    check("H v(h)", r.avg("v(h)"), 50.0 * 2e-3)


def segment_elements():
    c = P.Circuit("segments")
    c.V("V1", "in", "0", P.Sine(amplitude=3.0, freq=1e3))
    c.R("Rin", "in", "0", 1e3)
    c.Limiter("LIM", "v(in)", -1.0, 2.0)               # y = min(max(u, lower), upper)
    c.PWLMap("MAP", "v(in)", [-3.0, 0.0, 3.0], [0.0, 0.0, 6.0])   # PWL function through (xs, ys)
    r = P.Simulator(c, T, precision='required').steady_state()
    # the limiter output over one sine period: time share of the three segments of arcsin(1/3), arcsin(2/3)
    a_lo, a_hi = math.asin(1.0 / 3.0), math.asin(2.0 / 3.0)
    lo_time = 2.0 * a_lo / (2.0 * math.pi)             # fraction of the period below -1 V
    hi_time = (math.pi - 2.0 * a_hi) / (2.0 * math.pi)  # fraction above 2 V
    # mean of the clipped sine: integral of min(max(3 sin x, -1), 2) / (2 pi)
    n = 200000
    ref = sum(min(max(3.0 * math.sin(2.0 * math.pi * (k + 0.5) / n), -1.0), 2.0) for k in range(n)) / n
    assert abs(r.avg("LIM.y0") - ref) < 1e-6 and lo_time > 0 and hi_time > 0
    print("PASS limiter mean       %.9g (quadrature %.9g)" % (r.avg("LIM.y0"), ref))
    ref = sum(max(3.0 * math.sin(2.0 * math.pi * (k + 0.5) / n), 0.0) * 2.0 for k in range(n)) / n
    assert abs(r.avg("MAP.y0") - ref) < 1e-6
    print("PASS pwl map mean       %.9g (quadrature %.9g)" % (r.avg("MAP.y0"), ref))


def device_models():
    # a registered device is a subcircuit of the engine's elements: add_device(circuit, kind, name, *pins, **params)
    c = P.Circuit("device")
    c.V("Vbus", "bus", "0", 100.0)
    c.R("Rload", "bus", "c", 10.0)
    add_device(c, "igbt", "Q1", "c", "0", "g", vce0=1.2, rce=0.02, dvf=1.5, dron=0.01)
    sim = P.Simulator(c, T, {"g": 1}, precision='required')                  # constant gate: always on
    r = sim.steady_state()
    i_c = (100.0 - 1.2) / (10.0 + 0.02)
    check("igbt on-state v(c)", r.avg("v(c)"), 1.2 + 0.02 * i_c)


def main():
    for f in (passives, sources_and_laws, switches_and_diodes, magnetics, controlled_sources, segment_elements,
              device_models):
        f()


if __name__ == "__main__":
    main()
