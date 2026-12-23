"""A cards (core discrete layer) on the engine route: closed forms, hierarchy, canonical round trip, writer forms."""
import math

import numpy as np
from .checks import close, run

from pwlsim import get_backend, set_backend

from pwlx.netlist import elaborate, parse, simulator, write, write_ngspice, write_simplis
from pwlx.netlist.syntax import ExportError
from tests.xval.plecs_model import build_model

BACKENDS = ("python", "cpp")


def _transient(text, stop, nsamp=8, period=None):
    out = {}
    for be in BACKENDS:
        previous_backend = get_backend()
        set_backend(be)
        try:
            sim = simulator(elaborate(parse(text + f"\n.tran {stop!r}")), steps=64)
            out[be] = (sim, sim.transient(stop, nsamp=nsamp))
            st = sim.backend_stats()
            assert st["fallback"] == {} and st["python" if be == "cpp" else "cpp"] == 0, st
        finally:
            set_backend(previous_backend)
    return out


def _mid(res, expr, Ts, K):
    ts, ys = res.samples(expr)
    return np.array([ys[int(np.argmin(np.abs(ts - (k + 0.5) * Ts)))] for k in range(K)])


def lowpass_card():
    """DTF 1-pole low-pass of a 2 V input, clocked at 0.1 ms: the difference equation, read at the output node"""
    a, Ts, K = .8, 1e-4, 10
    text = (f"Vu u 0 2\nRu u 0 1\nAck CLOCK {Ts!r}\nAf DTF u 0 y ack ({1 - a!r}) (1 {-a!r})\nRy y 0 1k\n"
            f".period {Ts!r}")
    ref, y = [], 0.
    for k in range(K):
        ref.append(y)
        y = a * y + (1 - a) * 2.
    worst = 0.
    for sim, res in _transient(text, K * Ts).values():
        worst = max(worst, close(_mid(res, "v(y)", Ts, K), ref, tol=1e-14))
    return worst


def logic_cards():
    """clock-set / comparator-reset latch on a ramp, a gate and a logic source: closed-form instants"""
    T = 1e-3
    text = (f"Vr r 0 PWL(0 0 {T!r} 2) R=0\nRr r 0 1\nAck CLOCK {T!r} 0 .01\nAc COMP r 0 VT=1.5\n"
            "Aq LATCH ack ac\nAn NOT aq\nAs LSRC o 0 an 0 5 ROUT=1\nRo o 0 9")
    worst = 0.
    for sim, res in _transient(text, 3 * T, nsamp=40).values():
        q = [(ev["t"], new) for ev in res.events for nm, old, new in ev["changes"] if nm == "gate:aq"]
        ref = [(0.75 * T, 0), (T, 1), (1.75 * T, 0), (2 * T, 1), (2.75 * T, 0)]
        assert [v for _, v in q] == [v for _, v in ref], q
        worst = max(worst, close([t for t, _ in q], [t for t, _ in ref], scale=T, tol=2e-10))
        ts, ys = res.samples("ro.v")
        k = int(np.argmin(np.abs(ts - 0.9 * T)))
        worst = max(worst, close([ys[k]], [4.5], tol=1e-12))
    return worst


def hierarchy_and_round_trip():
    """A cards inside a subcircuit (local bits prefixed, a pin as a bit), the canonical text parses back to the same
    deck behaviour; the tool writers give their forms (XSPICE / classic SIMPLIS logic / PLECS blocks) and refuse a
    card they cannot represent with its reason"""
    T = 1e-3
    text = (".subckt divider clk q\nAd DFF clk aqn\nAqn NOT ad\nAo BUF ad DELAY=0\n.ends divider\n"
            f"Ack CLOCK {T!r}\nX1 ack q divider\nAl LSRC o 0 x1:ao 0 1\nRo o 0 1")
    deck = elaborate(parse(text + f"\n.tran {4 * T!r}"))
    again = elaborate(parse(write(deck)))
    worst = 0.
    for d in (deck, again):
        for be in BACKENDS:
            previous_backend = get_backend()
            set_backend(be)
            try:
                res = simulator(d, steps=64).transient(4 * T, nsamp=8)
            finally:
                set_backend(previous_backend)
            worst = max(worst, close([res.avg("ro.v")], [0.5], tol=1e-12))
    plecs = lambda dk: build_model(dk, "m", ("v(o)",), duration=4 * T)[0]
    forms = {write_ngspice: ("d_dff", "adc_bridge", "dac_bridge"), write_simplis: ("CLK_DFF", "INV", "PUL"),
             plecs: ("CScript", "LogicalOperator", "PulseGenerator")}
    for writer, words in forms.items():
        out = writer(deck)
        assert all(w in out for w in words), (writer, words)
    # a sampled block clocked by a comparator bit: no tool has the acquisition instants of a CLOCK law
    refused = elaborate(parse("Vu u 0 PWL(0 0 1 1)\nRu u 0 1\nAc COMP u 0 VT=.5\nAz ZOH u 0 y ac\nRy y 0 1"
                              "\n.tran 1"))
    for writer in (write_ngspice, write_simplis, lambda dk: build_model(dk, "m", ("v(y)",), duration=1.)):
        try:
            writer(refused)
        except ExportError as exc:
            assert "ZOH card not representable" in exc.message and "CLOCK" in exc.message, exc.message
        else:
            raise AssertionError("a writer accepted a ZOH clocked by a comparator")
    return worst


def reset_card():
    """RESET sets the state of an INTEG / LAPLACE block at the clock edges: closed forms on both backends (a reset at
    t = 0 included, the start-inclusive edge), the canonical text parses back, the writers give their forms (aswitch
    tracker / VCSW onto the state capacitor / Integrator with external reset) and refuse what they cannot carry"""
    T = 1e-4
    base = "Vu u 0 1\nRu u 0 1\nEint y 0 INTEG u 0 1e4 IC=.5\nRy y 0 1k\n"
    worst = 0.
    for clock, stop, ref in ((f"Ack CLOCK {T!r} 2.5e-5\nAr RESET ack eint VALUE=.2", 1.05e-3, .45),
                             (f"Ack CLOCK {T!r}\nAr RESET ack eint VALUE=.2", 1.05e-3, .7),
                             (f"Ack CLOCK {T!r}\nAr RESET ack eint VALUE=.2 EDGE=2", 1.095e-3, .65)):
        for sim, res in _transient(base + clock, stop).values():
            worst = max(worst, close([res.value("v(y)", "end")], [ref], tol=1e-13))
    # 1 / (s (1e-4 s + 1)) in the frequency-scaled canonical form (y = 1e-4 x0, x0' = 1e4 x1, x1' = 1e4 (u - x1)):
    # the integrating state x0 set to 0 at every clock rise; x1 = 1 to e^-20 after 2 ms: y = 1e-4 x 1e4 x 0.5 ms
    lap = "Vu u 0 1\nRu u 0 1\nEl y 0 LAPLACE u 0 (1) (1e-4 1 0)\nRy y 0 1k\nAck CLOCK 1e-3\nAr RESET ack el STATE=0"
    for sim, res in _transient(lap, 2.5e-3).values():
        worst = max(worst, close([res.value("v(y)", "end")], [5e-4], tol=1e-8))
    deck = elaborate(parse(base + f"Ack CLOCK {T!r} 2.5e-5\nAr RESET ack eint VALUE=.2\n.tran 1.05e-3"))
    again = elaborate(parse(write(deck)))
    res = simulator(again, steps=64).transient(1.05e-3, nsamp=8)
    worst = max(worst, close([res.value("v(y)", "end")], [.45], tol=1e-13))
    plecs = lambda dk: build_model(dk, "m", ("v(y)",), duration=1.05e-3)[0]
    for writer, words in {write_ngspice: ("aswitch", "rstv_ar"), write_simplis: ("M_reset_ar", "VCSW"),
                          plecs: ("Integrator", "Step")}.items():
        out = writer(deck)
        assert all(w in out for w in words), (writer, words)
    for text, word in (("Vu u 0 1\nRu u 0 1\nAck CLOCK 1e-4\nAr RESET ack ru", "LAPLACE, INTEG or SLEW"),
                       (base + "Ack CLOCK 1e-4\nAr RESET ack eint STATE=1", "STATE=1")):
        try:
            elaborate(parse(text + "\n.tran 1e-3"))
        except Exception as exc:
            assert word in str(exc), exc
        else:
            raise AssertionError("an invalid RESET was accepted")
    try:
        build_model(elaborate(parse(lap + "\n.tran 1e-3")), "m", ("v(y)",), duration=1e-3)
    except ExportError as exc:
        assert "State Space" in exc.message, exc.message
    else:
        raise AssertionError("PLECS accepted a RESET of a LAPLACE block")
    return worst


def simplis_pop_clock():
    """a clock with an edge at t = 0: the SIMPLIS transient deck holds the bit before 0 with a start ramp (a PWL
    source and a gate); a POP deck has no start and holds a PWL source at its value at POP entry (Reference Manual
    10.3), so it writes the clock's PUL source alone (with the ramp the bit would stay 0 through the POP cycle)"""
    text = "Vin in 0 12\nAck CLOCK 10u 0 0.5\nAc COMP in 0 VT=1\nAq LATCH ack ac\nAo LSRC o 0 aq 0 1 ROUT=1\nRo o 0 1k\n.period 10u"
    tran = write_simplis(elaborate(parse(text + "\n.tran 50u")))
    pop = write_simplis(elaborate(parse(text + "\n.steady")))
    assert "V_start_ack" in tran and "V_clk_ack" in tran, tran
    assert "V_start_ack" not in pop and "V_clk_ack" in pop and ".POP " in pop, pop
    return 0.


def simplis_bit_switch_floor():
    """a switch gated by a bit is written with the writer's r_min for ron = 0, as every other switch is"""
    deck = elaborate(parse("Vin in 0 12\nAck CLOCK 10u 0 0.5\nS1 in o ack sw\n.model sw SW (ron=0 roff=inf)\n"
                           "Ro o 0 1k\n.period 10u\n.tran 50u"))
    for r_min in (1e-6, 1e-8):
        line = next(q for q in write_simplis(deck, r_min=r_min).splitlines() if q.startswith(".MODEL M_bit_s1 "))
        values = dict(q.split("=") for q in line.split()[3:])
        assert float(values["RON"]) == r_min and float(values["ROFF"]) == 1e12, (r_min, line)
    return 0.


TESTS = [lowpass_card, logic_cards, hierarchy_and_round_trip, reset_card, simplis_pop_clock, simplis_bit_switch_floor]

if __name__ == "__main__":
    raise SystemExit(run(TESTS))
