"""A cards (core discrete layer) on the engine route: closed forms, hierarchy, canonical round trip, writer forms."""
import math
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from .checks import Skip, close, run

from pwlx import toolpaths as TP

from pwlsim._cpp_backend import set_backend

from pwlx.netlist import elaborate, parse, simulator, write, write_ngspice, write_simplis
from pwlx.netlist.syntax import ExportError
from tests.xval.plecs_model import build_model

BACKENDS = ("python", "cpp")


def _transient(text, stop, nsamp=8, period=None):
    out = {}
    for be in BACKENDS:
        set_backend(be)
        try:
            sim = simulator(elaborate(parse(text + f"\n.tran {stop!r}")), steps=64)
            out[be] = (sim, sim.transient(stop, nsamp=nsamp))
            st = sim.backend_stats()
            assert st["fallback"] == {} and st["python" if be == "cpp" else "cpp"] == 0, st
        finally:
            set_backend("auto")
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
            set_backend(be)
            try:
                res = simulator(d, steps=64).transient(4 * T, nsamp=8)
            finally:
                set_backend("auto")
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


CROSSING = """Vu u 0 PWL(0 0 1m 1)
Ru u 0 1
Ac COMP u 0 VT=0.3
Ai ICOMP Ru IT=0.55
An NOT ac
Am NOT ai
Iq 0 q 1m
Ip 0 p 1m
.model msw SW(ron=1m roff=inf)
Sq q 0 an msw
Sp p 0 am msw
Cq q 0 1u
Cp p 0 1u
.tran 1m
"""


def ngspice_comparator_crossing():
    """COMP (on a voltage) and ICOMP (on a current) of a 1 V/ms ramp: each comparator, once its input passes the
    threshold, opens a switch that held a 1 uF capacitor at the 1 uV its 1 mOhm leaves and lets 1 mA charge it, so
    the end voltage is 1 uV + 1 mA x (1 ms - t_cross) / 1 uF: 0.700001 V and 0.450001 V.  ngspice runs with a coarse
    maximum step (T/16): the writer's comparator must still place both crossings (ngspice's switch step limit with the
    gain stage of ngspice_discrete._memory) within 1e-8 of the ramp time (measured 3.5e-9: the switch's 1e-9 of the
    input plus the logic's delays).  On a curved input the crossing follows ngspice's own integration of that input
    (an RC charge crossing half its level: 6.6e-5 of the time constant at T/16, 5e-6 at T/100), the comparator adds
    nothing to it."""
    if TP.ngspice() is None:
        raise Skip(TP.skip_reason("ngspice"))
    from tests.xval.solvers import _ngraw
    deck = elaborate(parse(CROSSING))
    exact = {"q": 0.700001, "p": 0.450001}
    engine = simulator(deck, steps=64).transient(1e-3, nsamp=8)
    for n, v in exact.items():
        close(engine.value(f"v({n})", "end"), v, scale=1., tol=1e-9)
    text = write_ngspice(deck)
    text = re.sub(r"(?im)^\.tran .*$", ".tran 6.25e-05 0.001 0 6.25e-05 UIC", text)
    text = re.sub(r"(?im)^\.end\s*$", ".save v(q) v(p)\n.end\n", text)
    work = Path(tempfile.mkdtemp(prefix="comparator-crossing-", dir=_tmp()))
    try:
        (work / "deck.cir").write_text(text, encoding="ascii")
        proc = subprocess.run([str(TP.ngspice()), "-n", "-b", "-r", "deck.raw", "deck.cir"], cwd=work,
                              capture_output=True, timeout=120)
        log = (proc.stdout + proc.stderr).decode(errors="replace")
        assert proc.returncode == 0 and "too small" not in log, log[-600:]
        names, values = _ngraw(work / "deck.raw")
    finally:
        shutil.rmtree(work, ignore_errors=True)
    worst = 0.
    for n, v in exact.items():
        got = float(values[-1, names.index(f"v({n})")].real)
        worst = max(worst, close(got, v, scale=1., tol=1e-8))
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


def _tmp():
    from tests.support.paths import TMP
    TMP.mkdir(parents=True, exist_ok=True)
    return TMP


TESTS = [lowpass_card, logic_cards, hierarchy_and_round_trip, reset_card, ngspice_comparator_crossing, simplis_pop_clock]

if __name__ == "__main__":
    raise SystemExit(run(TESTS))
