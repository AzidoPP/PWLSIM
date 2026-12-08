"""Small driven circuits for independent checks. All timing is in seconds."""
import pwlsim as P
from pwlx.stats import Parameter, Parameters, PeriodicModel


def buck_parameters():
    return Parameters(Parameter("U", 12., "V", "Vg"), Parameter("R", 3., "ohm", "R"),
                      Parameter("L", .012, "H", "L"), Parameter("f", 500., "Hz"),
                      Parameter("d", .37, "cycle"), Parameter("phi", .12, "cycle"))


def buck_sim(p):
    c = P.Circuit()
    c.V("Vg", "in", "0", p["U"])
    c.SW("H", "in", "a", 0, P.INF, "hi")
    c.SW("S", "a", "0", 0, P.INF, "lo")
    c.L("L", "a", "b", p["L"])
    c.R("R", "b", "0", p["R"])
    T = 1 / p["f"]
    return P.Simulator(c, T, P.halfbridge(T, p["d"], phase=p["phi"] * T, names=("hi", "lo")),
                       steps=16, tol_event=T * 2e-14)


def buck_model():
    return PeriodicModel(buck_parameters(), buck_sim,
                         {"mean": lambda r: r.avg("L.i"), "rms": lambda r: r.rms("L.i"),
                          "power": lambda r: r.power("R"),
                          "c1": lambda r: r.fourier("L.i", 1)[1]})


def boost_model():
    parameters = Parameters(Parameter("U", 9., "V"), Parameter("V", 12., "V"),
                            Parameter("T", .001, "s"), Parameter("d", .45, "cycle"))

    def build(p):
        c = P.Circuit()
        c.V("U", "in", "0", p["U"])
        c.L("L", "in", "b", .005)
        c.R("R", "b", "sw", 2.)
        c.SW("S", "sw", "0", 0, 1e3, "g")
        c.D("D", "sw", "out", 0, 0, P.INF)
        c.V("V", "out", "0", p["V"])
        return P.Simulator(c, p["T"], {"g": [(0, p["T"] * p["d"])]}, steps=16,
                           tol_event=p["T"] * 2e-14)

    return PeriodicModel(parameters, build, {"avg": lambda r: r.avg("L.i")})


def diode_buck():
    parameters = Parameters(Parameter("U", 12., "V"), Parameter("V", 7., "V"))

    def build(p):
        c = P.Circuit()
        c.V("U", "in", "0", p["U"])
        c.SW("H", "in", "a", 0, P.INF, "g")
        c.D("D", "0", "a", 0, 0, 2e3)
        c.L("L", "a", "b", .003)
        c.R("R", "b", "o", 2.)
        c.V("V", "o", "0", p["V"])
        return P.Simulator(c, .002, {"g": [(0, .0008)]}, steps=24, tol_event=4e-17)

    return PeriodicModel(parameters, build, {"avg": lambda r: r.avg("L.i")})


def tank_model():
    parameters = Parameters(Parameter("U", 8., "V"), Parameter("R", 3., "ohm"),
                            Parameter("L", .004, "H"), Parameter("C", 2e-5, "F"),
                            Parameter("f", 480., "Hz"))

    def build(p):
        c = P.Circuit()
        c.V("U", "in", "0", p["U"])
        c.SW("H", "in", "a", 0, P.INF, "hi")
        c.SW("S", "a", "0", 0, P.INF, "lo")
        c.L("L", "a", "b", p["L"])
        c.C("C", "b", "o", p["C"])
        c.R("R", "o", "0", p["R"])
        T = 1 / p["f"]
        return P.Simulator(c, T, P.halfbridge(T, .5, names=("hi", "lo")), steps=30,
                           tol_event=T * 2e-14)

    return PeriodicModel(parameters, build, {"c1": lambda r: r.fourier("R.v", 1)[1]})
