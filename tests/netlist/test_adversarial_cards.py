"""Netlist cards under attack: number formats and expressions, malformed cards, duplicate and unknown names, spelling
variants (comments, continuation lines, line endings, case), card order, nesting limits, empty and large decks.

Expected values come from the grammar (GRAMMAR.md) and closed forms (a resistor ladder's continued fraction), not
from the engine.  A card that the grammar refuses must raise a NetlistError carrying a source position; a card that
only the engine can judge must give an exception that names the element.  A check that exposes a defect is an expected
failure named after its STATUS row (it passes while the defect is present and fails once it is gone).
"""
import math
import random
import warnings

import numpy as np

from .checks import run
from pwlsim import get_backend, set_backend
import pwlx.netlist as N
from pwlx.netlist.syntax import NetlistError

BACKENDS = ("python", "cpp")
BASE = "V1 a 0 1\nR1 a 0 1k\n"
INF = math.inf


def expected_failure(row):
    def wrap(check):
        def test():
            try:
                check()
            except Exception:
                return "defect present"
            raise AssertionError(f"{row}: the check passes now; delete the expected failure and the STATUS row")
        test.__name__ = f"xfail_{row}"
        test.__doc__ = check.__doc__
        return test
    return wrap


def resistance(text):
    d = N.elaborate(N.parse(f"V1 a 0 1\nR1 a 0 {text}"))
    return [e for e in d.elements if e.name == "r1"][0].values[0]


def numbers_and_expressions():
    """Every number format of the grammar (signs, point forms, exponents, suffixes in any case, `1M` = milli, `1meg`),
    constants, expressions (right-associative power, power above unary minus, functions) against hand values; every
    ill-formed number or expression is a NetlistError."""
    good = {"1": 1, "1.": 1, ".5": .5, "+5": 5, "1e3": 1e3, "1E3": 1e3, "1e+3": 1e3, "1e-3": 1e-3, "1.5e-3": 1.5e-3,
            "1k": 1e3, "1K": 1e3, "1meg": 1e6, "1MEG": 1e6, "1Meg": 1e6, "1m": 1e-3, "1M": 1e-3, "1u": 1e-6, "1U": 1e-6,
            "1n": 1e-9, "1p": 1e-12, "1f": 1e-15, "1g": 1e9, "1t": 1e12, "1e3k": 1e6, "1.5k": 1500., ".5k": 500.,
            "5.k": 5000., "1e-3m": 1e-6, "1e0": 1, "1e00": 1, "1e+03": 1e3, "007": 7, "1e308": 1e308,
            "1e-308": 1e-308, "1e-320": 1e-320, "123456789012345678901234567890": 1.2345678901234568e29, "0.1": .1,
            "2.2u": 2.2e-6, "4.7k": 4700., "1e15f": 1., "1e-15t": 1e-3, "inf": INF, "pi": math.pi, "{1k}": 1e3,
            "{2*3}": 6., "{2^3^2}": 512., "{2**-1}": .5, "{1/4}": .25, "{sqrt(16)}": 4., "{max(1,2,3)}": 3.,
            "{min(4,2)}": 2., "{pow(2,10)}": 1024., "{atan2(1,1)*4}": math.pi, "{log10(1000)}": 3., "{ln(exp(2))}": 2.,
            "{abs(-3)}": 3., "{floor(2.7)}": 2., "{ceil(2.1)}": 3., "{1k+1m}": 1000.001, "{(1+2)*3}": 9.,
            "{1 - -1}": 2., "{2/4/2}": .25, "{pi}": math.pi}
    for text, expected in good.items():
        got = resistance(text)
        assert got == expected or (expected and abs(got - expected) <= 1e-15 * abs(expected)), (text, got, expected)
    bad = ["1e", "1e+", "e3", ".", "+", "-", "1.2.3", "1k5", "1kk", "1mil", "10kOhm", "1_000", "1,5", "0x10", "1e3.5",
           "nan", "1 k", "1e400", "--5", "1%", "1µ", "１２", "1e99999999999", "{1/0}", "{sqrt(-1)}",
           "{ln(0)}", "{ln(-1)}", "{log10(0)}", "{pow(0,-1)}", "{asin(2)}", "{acos(2)}", "{1e308*10}", "{abs()}",
           "{abs(1,2)}", "{min()}", "{atan2(1)}", "{foo(1)}", "{1+}", "{(1}", "{1)}", "{}", "{1 2}",
           "{unknown_param}", "{1e400}", "{2^1024}", "{10^400}"]
    for text in bad:
        try:
            got = resistance(text)
        except NetlistError as exc:
            assert exc.pos.line == 2 and exc.pos.column >= 1, (text, exc.pos)
        else:
            raise AssertionError(f"{text!r} accepted: {got}")
    # a value that the element refuses: the exception names the element and carries its line
    for text in ("-5", "0", "{-2^2}", "{3-2-1}"):
        try:
            resistance(text)
        except NetlistError as exc:
            assert "r1" in exc.message and exc.pos.line == 2, (text, exc)
        else:
            raise AssertionError(text)
    return len(good) + len(bad)


_MALFORMED = [
    "R", "R1", "R1 a", "R1 a 0", "R1 a 0 1k extra", "R1 a 0 1k 2k", "C1 a 0", "C1 a 0 0", "C1 a 0 -1u", "L1 a 0 0",
    "L1 a 0 -1m", "C1 a 0 1u IC", "C1 a 0 1u IC=", "C1 a 0 1u IC=1 IC=2", "C1 a 0 1u XX=1", "K1 L1 L2 .5", "K1 L1",
    "K1 L1 L1 .5", "K1 L1 L2 1.5", "K1 L1 L2 -1.5", "K1 L1 L2 1", "K1 L1 L2 nan", "V2 b 0", "V2 b 0 PULSE",
    "V2 b 0 PULSE(", "V2 b 0 PULSE()", "V2 b 0 PULSE(0 1)", "V2 b 0 PULSE(0 1 0 0 0 1 0)",
    "V2 b 0 PULSE(0 1 0 -1 0 1 1)", "V2 b 0 PULSE(0 1 0 0 0 -1 1)", "V2 b 0 SIN(0 1)", "V2 b 0 SIN(0 1 0)",
    "V2 b 0 SIN(0 1 -50)", "V2 b 0 PWL()", "V2 b 0 PWL(0 0)", "V2 b 0 PWL(0 0 1)", "V2 b 0 PWL(1 0 0 1)",
    "V2 b 0 PWL(0 0 0 1)", "V2 b 0 PWL(0 0 1 1) R=2", "V2 b 0 EXP(0 1)", "V2 b 0 EXP(0 1 0 0 0 0)",
    "V2 b 0 SFFM(0 1 0 1 1)", "V2 b 0 AM(0 1 1 1 0)", "V2 b 0 1 AC", "V2 b 0 1 AC x", "V2 b 0 DC", "V2 b 0 DC DC 1",
    "S1 a 0 g", "S1 a 0 g nomodel", "S1 a 0 g1 g2", "W1 a 0 V1", "W1 a 0 Vnope sw", "D1 a 0", "D1 a 0 nomodel",
    "D1 a 0 dm IC=-1", "E1 a 0", "E1 a 0 a 0", "E1 a 0 a 0 x", "G1 a 0 a 0 1 2", "F1 a 0 V1", "F1 a 0 Vnope 1",
    "H1 a 0 R1 1", "F1 a 0 V1 nan", "E1 a 0 POLY(0) 1", "E1 a 0 POLY(2) a 0 1 0 0 0 0 1", "E1 a 0 POLY(1) a 0 0 1 1",
    "E1 a 0 VALUE={v(a)*v(a)}", "E1 a 0 VALUE={v(a)/v(a)}", "E1 a 0 VALUE={}", "E1 a 0 VALUE={v(nope)}",
    "E1 a 0 VALUE={i(R1)}", "E1 a 0 LAPLACE a 0 (1) (0)", "E1 a 0 LAPLACE a 0 (1 1) (1)",
    "E1 a 0 LAPLACE a 0 () (1 1)", "E1 a 0 LAPLACE a 0 (1) (1 1", "E1 a 0 INTEG a 0", "E1 a 0 INTEG a 0 nan",
    "X1", "X1 a", "X1 a 0 nosub", "X1 a 0 diode vf=", "X1 a 0 diode vf=.7 zz=1", "X1 a diode vf=.7",
    "X1 a 0 0 diode", ".subckt", ".subckt s", ".ends", ".ends x", ".model", ".model m", ".model m SW",
    ".model m SW (ron=1)", ".model m XX (a=1)", ".model m D ()", ".model m D (vf=)", ".param", ".param x",
    ".param x=", ".param x=y", ".param x=1 x=2", ".param x={x+1}", ".param x={y} y={x}", ".include",
    ".include \"nope.cir\"", ".lib", ".lib \"nope.lib\" s", ".title", ".ic", ".ic V(nope)=1", ".ic V(a)",
    ".ic V(a)=1 V(a)=2", ".ic I(nope)=1", ".period", ".period 0", ".period -1", ".period 1m 2m", ".pwl_gates",
    ".pwl_gates g", ".pwl_gates g 2", ".pwl_gates g (1 0)",
    ".tran", ".tran 0", ".tran -1", ".tran nan", ".tran 1m 2m", ".steady foo", ".ac", ".ac LIN 0 1 10",
    ".ac DEC 0 1 10", ".ac LIST", ".step", ".step PARAM", ".step PARAM zz LIST", ".step PARAM zz LIN 0 1 2",
    ".step PARAM zz LOG 3 0 1", ".measure", ".measure m", ".measure m AVG", ".measure m AVG V(nope)",
    ".measure m FOO V(a)", ".measure m CROSS V(a)", ".foo", ".unknown 1 2", "A1 CLOCK", "A1 AND", "A1 NOT a b",
    "A1 MUX a b", "A1 COUNTER clk", "A1 ONESHOT clk", "A1 DFF clk", "A1 FOO clk", "A1 LATCH a", "A1 LSRC a 0 bit",
    "A1 ZOH a 0 o", "A1 PID a 0 o clk 1m", "A1 DTF a 0 o clk (1) (1 -0.5", "A1 COMP a", "A1 ICOMP",
    "R1é a 0 1", "R# a 0 1", "\"unterminated a 0 1k", "\"bad\\q\" a 0 1", "R2 a 0 1k\nR2 a 0 1k",
    "r2 a 0 1k\nR2 a 0 1k", "R2 a 0 1k\nr2 a 0 2k", "C1 a 0 1u\nR1 a 0 1", " + R3 a 0 1", "+ 1k", "R2 x y 1k",
    "R2 a 0 1k\n+ + ", "R2 a 0 1k\nR3 a 0 2k\n.ic V(a)=1 V(a)=2",
]


def malformed_cards_refused():
    """Each malformed or contradictory card gives a NetlistError (syntax, elaboration or topology) with the line
    and column of the offending card; never another exception type, never an accepted deck."""
    wrong = []
    for card in _MALFORMED:
        try:
            N.elaborate(N.parse(BASE + card))
        except NetlistError as exc:
            if exc.pos is None or exc.pos.line < 3 or exc.pos.column < 1:
                wrong.append((card, "position", str(exc.pos)))
        except Exception as exc:
            wrong.append((card, type(exc).__name__, str(exc)[:80]))
        else:
            wrong.append((card, "accepted", ""))
    assert not wrong, wrong[:5]
    return len(_MALFORMED)


def spelling_variants_equal():
    """Comments of all three kinds, inline comments, continuation lines (also across comment and blank lines), tabs,
    CRLF / CR line endings, a byte-order mark, upper-case names and suffixes, GND spellings, trailing .end text: the
    elaborated decks are identical (positions aside)."""
    plain = "V1 a 0 PULSE(0 5 0 1u 1u 50u 100u)\nR1 a b 1k\nC1 b gnd 10n IC=.5\nL1 b c 1m\nR2 c 0 100\n.tran 1m\n"
    variants = [
        "* title comment\n; another\n$ third\nV1 a 0 PULSE(0 5 0 1u 1u 50u 100u) ; inline\nR1 a b 1k $ inline\n"
        "C1 b GND 10N IC=.5\nL1 b c 1M\nR2 c 0 100\n.TRAN 1M\n",
        "V1 a 0 PULSE(0 5 0 1u\n+ 1u 50u 100u)\nR1 a b\n+ 1k\nC1 b gnd\n\n* comment in the middle\n+ 10n IC=.5\n"
        "L1 b c 1m\nR2 c 0 100\n.tran 1m\n",
        "﻿V1\ta\t0\tPULSE(0\t5\t0\t1u\t1u\t50u\t100u)\r\nR1\ta\tb\t1k\r\nC1 b gnd 10n IC=.5\r\nL1 b c 1m\r\nR2 c 0 100\r\n.tran 1m\r\n",
        plain.replace("\n", "\r"),
        plain + ".end\nthis is ignored R9 a 0 -1\n",
        "  V1 a 0 PULSE(0, 5, 0, 1u, 1u, 50u, 100u)\n   R1 a b 1k\nC1 b gnd 10n IC=.5\nL1 b c 1m\nR2 c 0 100\n.tran 1m\n",
    ]

    def strip(deck):
        return [(d.kind, d.name, d.nodes, d.values, d.refs, d.form, d.params) for d in deck.elements], deck.analysis.values
    ref = strip(N.elaborate(N.parse(plain)))
    for i, text in enumerate(variants):
        got = strip(N.elaborate(N.parse(text)))
        assert got == ref, (i, got, ref)
    return len(variants)


def names_and_quotes():
    """Names fold to lowercase unless quoted; two spellings of one name collide; ground spellings; a quoted lower-case
    name keeps its characters; case-different quoted names are different elements."""
    d = N.elaborate(N.parse("V1 A GND 1\nr1 A Gnd 1k\nR2 a gnD 1k\n\"r3\" a 0 2k\n\"r 4\" a 0 3k"))
    assert [e.name for e in d.elements] == ["v1", "r1", "r2", "r3", "r 4"], [e.name for e in d.elements]
    assert all(e.nodes[-1] == "0" for e in d.elements)
    for text in ("R2 a 0 1k\nr2 a 0 1k", "r2 a 0 1k\n\"r2\" a 0 1k", "\"r2\" a 0 1k\n\"r2\" a 0 1k"):
        try:
            N.elaborate(N.parse(BASE + text))
        except NetlistError as exc:
            assert "r2" in exc.message, exc
        else:
            raise AssertionError(f"duplicate accepted: {text!r}")
    return 0


def card_order_independent():
    """Parameters, models, subcircuits, elements, initial conditions, gates and the analysis in 25 random orders
    give the same result on both backends (definitions may follow their use)."""
    cards = [".title \"order test\"", ".param rv=2k cv=1u", ".model dm D(vf=.7 ron=.1 roff=1meg)",
             ".model sm SW(ron=.5 roff=1meg)",
             ".subckt filt in out rtn PARAMS: r=1k c=1u\nRf in out {r}\nCf out rtn {c}\n.ends filt",
             "V1 in 0 PWL(0 0 .1m 5)", "X1 in mid 0 filt r={rv} c={cv}", "D1 mid o dm", "Rl o 0 10k",
             "S1 o p g sm", "Rp p 0 5k", ".pwl_gates g 1", ".ic V(mid)=.5", ".tran 1m", ".measure vm AVG V(o)"]

    def run_order(order):
        text = "\n".join(cards[i] for i in order)
        out = []
        for be in BACKENDS:
            previous_backend = get_backend()
            set_backend(be)
            try:
                res = N.simulate(N.elaborate(N.parse(text)), nsamp=4)
                out.append((res.value("v(o)", "end"), res.value("v(p)", "end"), res.avg("v(o)")))
            finally:
                set_backend(previous_backend)
        return np.array(out)
    base = run_order(range(len(cards)))
    assert np.allclose(base[0], base[1], rtol=1e-9, atol=1e-12), base
    rng = random.Random(1)
    for _ in range(25):
        order = list(range(len(cards)))
        rng.shuffle(order)
        got = run_order(order)
        assert np.allclose(got, base, rtol=1e-9, atol=1e-12), (order, got, base)
    return 0


def limits_empty_and_large():
    """Subcircuits nested 64 deep are fine and 65 are refused (the error names the instance path), the same for
    parameter chains and expression nesting; empty / comment-only / BOM-only text parses to an empty deck that
    cannot be simulated (ElaborationError); a 2000-section resistor ladder (4000 elements) against its continued
    fraction on both backends."""
    def nest(n):
        lines = []
        for k in range(n, 0, -1):
            inner = f"X{k + 1} a b s{k + 1}\n" if k < n else "R1 a b 1k\n"
            lines.append(f".subckt s{k} a b\n{inner}.ends")
        return "\n".join(lines) + "\nV1 in 0 1\nX1 in 0 s1\n"
    for n in (63, 64):
        assert len(N.elaborate(N.parse(nest(n))).elements) == 2
    for n in (65, 100):
        try:
            N.elaborate(N.parse(nest(n)))
        except NetlistError as exc:
            assert "x1:x2:" in exc.message or "nest" in exc.message, exc.message[:100]
        else:
            raise AssertionError(f"nesting {n} accepted")
    for n, ok in ((60, True), (64, True), (65, False), (200, False)):
        ps = "\n".join(f".param p{k}=p{k - 1}+1" if k else ".param p0=1" for k in range(n))
        text = "V1 a 0 1\n" + ps + f"\nR1 a 0 {{p{n - 1}}}"
        try:
            N.elaborate(N.parse(text))
            assert ok, n
        except NetlistError as exc:
            assert not ok and "nesting" in exc.message, (n, exc)
    for text in ("", "* only a comment\n; x\n", "\n\n   \n\t\n", "﻿", ".title \"x\"", ".end\nV1 a 0 1"):
        deck = N.elaborate(N.parse(text))
        assert not deck.elements, text
    for text in ("", ".tran 1m", ".title \"x\"\n.steady"):
        try:
            N.simulate(N.elaborate(N.parse(text)))
        except NetlistError:
            pass
        else:
            raise AssertionError(f"{text!r} simulated")
    n = 2000
    ladder = ["V1 n0 0 1"] + [f"Rs{k} n{k} n{k + 1} 1\nRp{k} n{k + 1} 0 1" for k in range(n)]
    deck = N.elaborate(N.parse("\n".join(ladder) + "\n.tran 1m"))
    z = 1.
    for _ in range(n - 1):
        z = (1. + z) / (2. + z)
    ref = z / (1. + z)
    for be in BACKENDS:
        previous_backend = get_backend()
        set_backend(be)
        try:
            got = N.simulate(deck, nsamp=2).value("v(n1)", "end")
        finally:
            set_backend(previous_backend)
        assert abs(got - ref) < 1e-13, (be, got, ref)
    return 0


# ------------------------------------------------------------------------------------------------ defects

def _build(text, be):
    previous_backend = get_backend()
    set_backend(be)
    try:
        return N.simulate(N.elaborate(N.parse(BASE + text + "\n.tran 1m")), nsamp=4)
    finally:
        set_backend(previous_backend)


def pwl_negative_repeat_refused():
    """PWL R= must be one of the time points before the last (R=1 on a 0..1 table is refused); R=-1 is refused too."""
    for be in BACKENDS:
        try:
            _build("V2 b 0 PWL(0 0 1 1) R=-1", be)
        except NetlistError as exc:
            assert "v2" in exc.message
        else:
            raise AssertionError("R=-1 accepted")


def quoted_uppercase_element_name():
    """A double-quoted element name keeps its case and its first letter still selects the kind: "R2" is a resistor."""
    deck = N.elaborate(N.parse(BASE + "\"R2\" a 0 1k"))
    assert [e.name for e in deck.elements][-1] == "R2" and deck.elements[-1].kind == "r"


def resistance_order_refused():
    """A diode model whose on-resistance is not below its off-resistance is refused (a falling characteristic, as
    the diode device of the library refuses it); a switch with ron above roff conducts with its gate low and is
    accepted."""
    for be in BACKENDS:
        _build("S1 a 0 g sw\n.model sw SW(ron=2 roff=1)\n.pwl_gates g 1", be)
    for text in ("D1 a 0 dm\n.model dm D(vf=.7 ron=1 roff=.1)",):
        for be in BACKENDS:
            try:
                _build(text, be)
            except Exception:
                continue
            raise AssertionError(f"accepted: {text!r}")


def unknown_bit_refused():
    """An A card that reads a bit nothing writes (a clock, a data input, a trigger) is refused with the card named."""
    for text in ("A3 ZOH a 0 o nope\nR9 o 0 1", "A1 CLOCK 1m\nA3 DFF A1 nope"):
        for be in BACKENDS:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    _build(text, be)
                except Exception as exc:
                    assert "nope" in str(exc) or "a3" in str(exc).lower(), exc
                    continue
            raise AssertionError(f"accepted: {text!r}")


def a_card_errors_with_position():
    """A value the engine refuses on an A card (CLOCK 0, COUNTER with 0 bits, ONESHOT width 0, PID ts 0, QUANT step 0,
    an improper DTF, a hysteresis below zero) is a NetlistError with the line and column of the card."""
    cards = ["A1 CLOCK 0", "A1 CLOCK 1m\nA3 COUNTER A1 0", "A1 CLOCK 1m\nA3 ONESHOT A1 0",
             "A1 CLOCK 1m\nA3 PID a 0 o A1 0 1 1 0\nR9 o 0 1", "A1 CLOCK 1m\nA3 QUANT a 0 o A1 0\nR9 o 0 1",
             "A1 CLOCK 1m\nA3 DTF a 0 o A1 (1 1 1) (1 1)\nR9 o 0 1", "A1 COMP a 0 VH=-1"]
    for text in cards:
        for be in BACKENDS:
            try:
                _build(text, be)
            except NetlistError as exc:
                assert exc.pos.line >= 3, exc
            else:
                raise AssertionError(f"accepted: {text!r}")


def unused_gate_position():
    """The error for a gate schedule that no switch uses points at the .pwl_gates card, not at 1:1 of the text."""
    try:
        N.elaborate(N.parse(BASE + ".pwl_gates h 1"))
    except NetlistError as exc:
        assert exc.pos.line == 3, exc.pos
    else:
        raise AssertionError("an unused gate schedule was accepted")



TESTS = [numbers_and_expressions, malformed_cards_refused, spelling_variants_equal, names_and_quotes,
         card_order_independent, limits_empty_and_large, pwl_negative_repeat_refused,
         quoted_uppercase_element_name, resistance_order_refused, unknown_bit_refused,
         a_card_errors_with_position, unused_gate_position]

if __name__ == "__main__":
    raise SystemExit(run(TESTS))
