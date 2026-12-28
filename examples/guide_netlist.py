"""Netlist decks: parse, elaborate, simulate and measure; parameter steps; AC decks; controlled sources and transfer
functions; clock / comparator cards; includes; writing decks for ngspice and SIMPLIS and what the writers refuse.

usage: python -B guide_netlist.py"""
import math
import tempfile
from pathlib import Path

import numpy as np
import pwlsim as P
import pwlx.netlist as N


def check(name, value, expected, rtol=1e-9):
    assert abs(value - expected) <= rtol * max(abs(expected), 1e-30), (name, value, expected)
    print("PASS %-26s %.9g (expected %.9g)" % (name, value, expected))


def transient_deck():
    text = """.title "RC step"
.param r=1k c=1u
V1 in 0 PULSE(0 5 0 0 0 1 2)
R1 in out {r}
C1 out 0 {c} IC=0
.tran 3m
.measure vend AVG V(out)
.measure vpk PEAK V(out)
.measure t63 CROSS V(out) 3.1606027941427885 RISE
"""
    doc = N.parse(text)                    # syntax tree with source positions; no values evaluated
    deck = N.elaborate(doc)                # one parameter point: a flat, checked Deck
    res = N.simulate(deck, precision='required')   # a pwlsim.Result
    m = N.measurements(deck, res)          # {measure name: value}
    check("v(out) at 3 ms", res.value("v(out)", "end"), 5.0 * (1.0 - math.exp(-3.0)))
    check("measure PEAK", m["vpk"], 5.0 * (1.0 - math.exp(-3.0)))
    check("measure CROSS (1 tau)", m["t63"], 1e-3, rtol=1e-8)
    # a different parameter point of the same document: elaborate(document, {name: value})
    slow = N.simulate(N.elaborate(doc, {"c": 2e-6}), precision='required')
    check("elaborate(doc, {c: 2u})", slow.value("v(out)", "end"), 5.0 * (1.0 - math.exp(-1.5)))


def stepped_steady_deck():
    text = """* synchronous buck with a stepped duty
.param duty=.375 T=20u
.subckt cell bus sw ret hi lo
.model contact SW(ron=.125 roff=inf)
Supper bus sw hi contact
Slower sw ret lo contact
.ends cell
Vin in 0 12
Xleg in sw 0 high low cell
L1 sw out 100u
C1 out 0 10u
Rload out 0 4
.period T
.pwl_gates high (0 {duty*T})
.pwl_gates low ({duty*T} T)
.steady
.step param duty list .25 .375 .5
.measure vout AVG V(out)
.measure eta EFFICIENCY rload vin
"""
    points = N.run(N.parse(text), precision='required')          # one OperatingPoint(parameters, result, measures) per step value
    for p in points:
        if isinstance(p, P.SweepFailure):
            raise RuntimeError(p.message)
        d = p.parameters["duty"]
        check("vout at duty %.3f" % d, p.measures["vout"], 12.0 * d * 4.0 / 4.125)
        assert 0.96 < p.measures["eta"] < 0.97


def ac_deck():
    text = """V1 in 0 DC 0 AC 1
R1 in out 1k
C1 out 0 1u
.ac DEC 2 10 1k
"""
    res = N.simulate(N.elaborate(N.parse(text)))      # a pwlsim.ACResult over the frequency grid
    h = 1.0 / (1.0 + 2j * math.pi * res.f * 1e-3)
    assert np.allclose(res.value("v(out)"), h, rtol=1e-9)
    print("PASS %-26s %d frequencies, |v(out)| from %.6f to %.6f" % ("AC deck", len(res.f),
          abs(res.value("v(out)")[0]), abs(res.value("v(out)")[-1])))


def controlled_and_transfer_deck():
    # E with VALUE=, G / F / H, and a LAPLACE block (proper H(s), descending powers of s)
    text = """V1 in 0 DC 0 AC 1
Elp lp 0 LAPLACE in 0 (1) (1m 1)
Rlp lp 0 1k
Eg g 0 VALUE={2*V(in) + 1}
Rg g 0 1k
.ac LIST 100 1000
"""
    res = N.simulate(N.elaborate(N.parse(text)))
    f = np.array([100.0, 1000.0])
    assert np.allclose(res.value("v(lp)"), 1.0 / (1.0 + 2j * math.pi * f * 1e-3), rtol=1e-9)
    assert np.allclose(res.value("v(g)"), 2.0, rtol=1e-9)         # the constant 1 is an offset, not a small signal
    print("PASS %-26s LAPLACE low-pass and VALUE gain at %s Hz" % ("E / LAPLACE cards", f))


def clock_comparator_deck():
    # a PWM made of cards: a repeating ramp source as carrier, a COMP card for the duty comparison, S switches that
    # read the comparator bit as their gate; no .pwl_gates schedule is needed
    text = """* comparator PWM buck
Vin in 0 12
Vcmd cmd 0 .4
Vcar car 0 PWL(0 0 10u 1) R=0
Acmp COMP cmd car
Anot NOT acmp
.model contact SW(ron=0 roff=inf)
Sh in sw acmp contact
Sl sw 0 anot contact
L1 sw out 100u
C1 out 0 10u
Rl out 0 4
.period 10u
.steady
.measure vout AVG V(out)
"""
    deck = N.elaborate(N.parse(text))
    res = N.simulate(deck, precision='required')
    check("comparator PWM v(out)", N.measurements(deck, res)["vout"], 4.8, rtol=1e-8)


def writers_and_includes():
    c = P.Circuit("RC load")
    c.V("Vstep", "in", "0", 5.0)
    c.R("R1", "in", "out", 1000.0)
    c.C("C1", "out", "0", 1e-6, v0=1.0)
    text = N.write(c, tran_stop=0.002)                # canonical text of a Circuit (it has no analysis of its own)
    deck = N.elaborate(N.parse(text))
    check("canonical round trip", N.simulate(deck, precision='required').value("v(out)", "end"),
          5.0 - 4.0 * math.exp(-2.0))
    spice = N.write_ngspice(deck)                     # a flat ngspice deck: text only, no solver is started
    assert ".tran" in spice and "IC=1.0" in spice
    assert ".TRAN" in N.write_simplis(deck)
    print("PASS %-26s ngspice deck of %d lines, SIMPLIS deck of %d lines" % (
        "writers", spice.count("\n"), N.write_simplis(deck).count("\n")))
    # what a writer refuses is an ExportError with the card position
    sffm = N.elaborate(N.parse("V1 a 0 SFFM(0 1 1k 2 100)\nR1 a 0 1\n.tran 1m"))
    try:
        N.write_simplis(sffm)
    except N.ExportError as err:
        print("PASS %-26s %s" % ("SIMPLIS refuses SFFM", err))
    # a steady-state deck needs a transient length for a POP-style target
    steady = N.elaborate(N.parse("V1 a 0 PULSE(0 1 0 1n 1n 5u 10u)\nR1 a 0 1\n.period 10u\n.steady"))
    try:
        N.write_ngspice(steady)
    except N.ExportError as err:
        print("PASS %-26s %s" % ("ngspice POP needs tran_stop", err))
    assert ".tran" in N.write_ngspice(steady, tran_stop=1e-4)
    # includes: load() expands .include and .lib sections relative to the including file
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "parts.lib").write_text(".model contact SW(ron=.1 roff=inf)\n", encoding="utf-8")
        main = Path(tmp) / "main.cir"
        main.write_text('.include "parts.lib"\nV1 a 0 1\nS1 a b gate contact\nR1 b 0 1\n.pwl_gates gate 1\n.period 1m\n.steady\n',
                        encoding="utf-8")
        r = N.simulate(N.elaborate(N.load(main)), precision='required')
        check("include: v(b)", r.avg("v(b)"), 1.0 / 1.1)
    # errors carry file:line:column
    for text in ("R1 a b\n", "R1 a 0 {nope}\n.tran 1m", "R1 a 0 10kOhm"):
        try:
            N.elaborate(N.parse(text))
        except N.NetlistError as err:
            print("PASS %-26s %s: %s" % (type(err).__name__, err.pos, err.message))


def main():
    transient_deck()
    stepped_steady_deck()
    ac_deck()
    controlled_and_transfer_deck()
    clock_comparator_deck()
    writers_and_includes()


if __name__ == "__main__":
    main()
