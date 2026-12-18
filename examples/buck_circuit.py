"""The synchronous buck of buck_netlist.py written as pwlsim.Circuit code: the same steady state.

usage: python -B buck_circuit.py"""
import pwlsim as P

from buck_netlist import solve as from_netlist

T, D = 20e-6, 0.4


def buck():
    c = P.Circuit("synchronous buck")
    c.V("Vin", "in", "0", 12.0)
    c.SW("Supper", "in", "sw", 0.01, P.INF, gate="hi")
    c.SW("Slower", "sw", "0", 0.01, P.INF, gate="lo")
    c.L("L1", "sw", "out", 100e-6)
    c.C("C1", "out", "0", 10e-6)
    c.R("Rload", "out", "0", 4.0)
    return c


def main():
    sim = P.Simulator(buck(), T, {"hi": [(0.0, D * T)], "lo": [(D * T, T)]}, precision='required')
    res = sim.steady_state()
    vout = res.avg("C1.v")
    exact = D * 12.0 * 4.0 / (4.0 + 0.01)
    assert abs(vout - exact) <= 1e-9 * exact, (vout, exact)
    balance = res.balance()
    assert balance["rel"] < 1e-9, balance
    netlist = from_netlist()["vout"]
    assert abs(vout - netlist) <= 1e-12 * vout, (vout, netlist)
    print("PASS buck from Circuit code: mean output %.9f V, the netlist's within 1e-12, energy balance %.1e"
          % (vout, balance["rel"]))
    return vout


if __name__ == "__main__":
    main()
