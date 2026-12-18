"""The smallest complete use of the engine: build a circuit, set a period and gate schedule, solve the periodic steady
state, read an exact average.

usage: python -B guide_quickstart.py"""
import pwlsim as P

c = P.Circuit("buck")                                     # 1: a circuit; nodes are strings, '0' is ground
c.V("Vin", "in", "0", 12.0)
c.SW("Sh", "in", "sw", 0.0, P.INF, gate="hi")             # ideal switch: ron = 0, roff = inf
c.SW("Sl", "sw", "0", 0.0, P.INF, gate="lo")
c.L("L1", "sw", "out", 100e-6)
c.C("C1", "out", "0", 10e-6)
c.R("RL", "out", "0", 4.0)
T = 20e-6                                                 # 2: switching period [s] and the gate schedule
sim = P.Simulator(c, T, {"hi": [(0.0, 0.4 * T)], "lo": [(0.4 * T, T)]}, precision='required')
res = sim.steady_state()                                  # 3: periodic steady state (Newton on the period map)
vout = res.avg("v(out)")                                  # 4: exact average over the period [V]
assert abs(vout - 0.4 * 12.0) < 1e-9
print("PASS quickstart: mean output %.9f V (D Vin = 4.8 V), inductor peak %.6f A" % (vout, res.peak("L1.i")["max"]))
