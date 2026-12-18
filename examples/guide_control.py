"""Gate schedules and control: scheduled gates, state-triggered gates, a comparator PWM against a carrier, and a
sampled digital voltage loop (PID, hold, sawtooth modulator).

usage: python -B guide_control.py"""
import pwlsim as P


def check(name, value, expected, rtol=1e-9):
    assert abs(value - expected) <= rtol * max(abs(expected), 1e-30), (name, value, expected)
    print("PASS %-26s %.9g (expected %.9g)" % (name, value, expected))


def scheduled_gates():
    """gates={gate: [(t_on, t_off), ...]}: high on [t_on, t_off) of every period; the helpers return such dicts"""
    T = 20e-6
    g = P.pwm(T, 0.4)                      # {'g1': [(0, 8e-6)], 'g2': [(8e-6, 2e-5)]}: one half-bridge leg
    assert g["g1"] == [(0.0, 0.4 * T)] and abs(g["g2"][0][0] - 0.4 * T) < 1e-18
    c = P.Circuit("buck from pwm()")
    c.V("Vin", "in", "0", 12.0)
    c.SW("Sh", "in", "sw", 0.0, P.INF, gate="g1")
    c.SW("Sl", "sw", "0", 0.0, P.INF, gate="g2")
    c.L("L1", "sw", "out", 100e-6)
    c.C("C1", "out", "0", 10e-6)
    c.R("RL", "out", "0", 4.0)
    r = P.Simulator(c, T, g, precision='required').steady_state()
    check("scheduled buck v(out)", r.avg("v(out)"), 0.4 * 12.0)
    # dead time: each gate's on-edge moves later by 'dead' seconds (both switches are open in between)
    gd = P.pwm(T, 0.4, dead=0.5e-6)
    assert abs(gd["g1"][0][0] - 0.5e-6) < 1e-18


def triggered_gates():
    """add_trigger(name, expr, gate, value, direction, delay, const): when expr + const crosses 0 in 'direction'
    (+1 rising, -1 falling, 0 either), the gate takes 'value' after 'delay'"""
    Vin, Vo, L, T, Ipk = 12.0, 5.0, 10e-6, 10e-6, 3.0
    c = P.Circuit("peak current mode buck")
    c.V("Vin", "in", "0", Vin)
    c.SW("S", "in", "sw", 0.0, P.INF, gate="g")
    c.D("D", "0", "sw", 0.0, 0.0, P.INF)
    c.L("L", "sw", "o", L)
    c.V("Vo", "o", "0", Vo)                          # a stiff output keeps the closed form short
    # the clock turns the switch on at t = 0; the schedule's off edge at 0.95 T is a fallback only
    sim = P.Simulator(c, T, {"g": [(0.0, 0.95 * T)]}, precision='required')
    sim.add_trigger("peak", "L.i", "g", 0, direction=+1, const=-Ipk)     # L.i - Ipk rising through 0: gate := 0
    r = sim.steady_state()
    m1, m2 = (Vin - Vo) / L, Vo / L                  # slopes with the switch on / off
    t_on = m2 * T / (m1 + m2)
    off = [e["t"] for e in r.switching("S") if e["new"] == 0]
    check("turn-off at the peak", off[0], t_on, rtol=1e-8)
    check("peak current", r.peak("L.i")["max"], Ipk, rtol=1e-9)


def comparator_pwm():
    """Carrier + Comparator + Logic: the gate bits are produced inside the circuit, so the Simulator gets no
    schedule; the period T only fixes the sampling of the record and the orbit"""
    T, D = 10e-6, 0.4
    c = P.Circuit("comparator PWM buck")
    c.V("Vin", "in", "0", 12.0)
    c.V("Vc", "cmd", "0", D)                         # the duty command, 0 .. 1
    c.Carrier("car", P.Sawtooth(0.0, 1.0, T))        # output 'car' = waveform(t), readable in expressions
    c.Comparator("q", "v(cmd)", "car")               # bit q = 1 while v(cmd) > car
    c.Logic("qn", "not", ["q"])                      # complementary bit
    c.SW("Sh", "in", "sw", 0.0, P.INF, gate="q")
    c.SW("Sl", "sw", "0", 0.0, P.INF, gate="qn")
    c.L("L1", "sw", "out", 100e-6)
    c.C("C1", "out", "0", 10e-6)
    c.R("RL", "out", "0", 4.0)
    r = P.Simulator(c, T, {}, precision='required').steady_state()
    check("comparator PWM v(out)", r.avg("v(out)"), D * 12.0, rtol=1e-8)


def sampled_loop():
    """a clocked PID computes the duty from the sampled output error, a ZOH holds it for a period and a sawtooth
    comparator turns it into the gate: the held registers are states of the periodic orbit"""
    T = 10e-6
    c = P.Circuit("digital buck")
    c.V("Vin", "in", "0", 12.0)
    c.SW("S1", "in", "sw", 0.0, P.INF, gate="q")
    c.SW("S2", "sw", "0", 0.0, P.INF, gate="qn")
    c.L("L1", "sw", "out", 20e-6)
    c.C("C1", "out", "0", 20e-6)
    c.R("RL", "out", "0", 2.0)
    c.Clock("clk", T)                                # bit high on [0, T/2) of every period
    c.DiscretePID("pi", "5 - v(out)", "clk", ts=T, kp=0.01, ki=300.0, lower=0.0, upper=1.0)
    c.ZOH("d", "pi.y0", "clk")                       # the duty command held between clock edges
    c.Carrier("car", P.Sawtooth(0.0, 1.0, T))
    c.Comparator("q", "d.y0", "car")
    c.Logic("qn", "not", ["q"])
    sim = P.Simulator(c, T, {}, precision='required')
    r = sim.steady_state()
    # at the clock edge (the end of the period) the sampled error is zero: the integrator has settled
    check("sampled output error", r.value("v(out)", "end"), 5.0, rtol=1e-6)
    print("PASS %-26s duty command %.6f, mean output %.6f V" % ("digital loop", r.avg("d.y0"), r.avg("v(out)")))


def main():
    scheduled_gates()
    triggered_gates()
    comparator_pwm()
    sampled_loop()


if __name__ == "__main__":
    main()
