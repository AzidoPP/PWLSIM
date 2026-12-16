"""Verify scope and connectivity against hand-wired networks and Kirchhoff's laws."""
from pathlib import Path

import numpy as np

from .checks import agree, bits, close, run
import pwlsim as P
from pwlx.netlist import ElaborationError, NetlistError, load, parse
from pwlx.netlist.circuit import simulator, to_circuit
from pwlx.netlist.elaborate import elaborate

HERE = Path(__file__).resolve().parent


def scoped_divider():
    """A 2k upper leg and 4k lower leg give 12*4/(2+4) V."""
    deck = elaborate(load(HERE / "corpus/library_divider.cir"))
    c = to_circuit(deck)
    assert [e.name for e in c.elements] == ["vdrive", "xupper:rfilm", "xlower:rfilm"]
    assert c["xupper:rfilm"].val == 2000 and c["xlower:rfilm"].val == 4000
    direct = P.Circuit()
    direct.V("vdrive", "in", "0", 12)
    direct.R("xupper:rfilm", "in", "out", 2e3)
    direct.R("xlower:rfilm", "out", "0", 4e3)
    got = simulator(deck).transient(1e-3)
    ref = P.Simulator(direct, 1e-3, {}).transient(1e-3)
    # netlist path vs native API: bars.TOOL_RESOLUTION of the signal's scale (tests/support/bars.py)
    agree(got.samples("v(out)")[1], ref.samples("v(out)")[1], what="v(out)")
    return close(got.value("v(out)"), 8.)


def local_models_and_forward_defaults():
    s = """.param a=9 rglobal=2
.model parent SW(ron=rglobal roff=1k)
.subckt cell top bot params: a={b+1} b=1
.param rglobal=7
.model inside SW(ron=rglobal roff=1k)
Rz top junction {a}
S1 junction bot pin parent
S2 junction bot pin inside
.ends
Vx rail 0 1
Xleft rail 0 cell b={a}
Xright rail 0 cell
.tran 1m"""
    c = to_circuit(elaborate(parse(s)))
    assert c["xleft:rz"].val == 10 and c["xright:rz"].val == 2
    assert c["xleft:rz"].n2 == "xleft:junction"
    assert c["xleft:s1"].p["ron"] == 2 and c["xleft:s2"].p["ron"] == 7
    assert c["xright:s2"].p["gate"] == "xright:pin"
    return 0


def mutual_and_ic():
    """Mij=k sqrt(Li Lj); v(Cab)=v(a)-v(b); an unspecified IC terminal is zero."""
    s = """L1 a 0 1
L2 b 0 4
L3 c 0 9
K12 l1 l2 .5
K23 l2 l3 -.25
C1 a b 2
C2 b 0 2
.ic V(a)=5 V(b)=2 I(l1)=-3
.tran 1m"""
    c = to_circuit(elaborate(parse(s)))
    bits(c["k12"].val, np.array([[1., 1., 0.], [1., 4., -1.5], [0., -1.5, 9.]]))
    assert len(c.elements) == 6 and c["k12"].p["lnames"] == ["l1", "l2", "l3"]
    assert c["c1"].p["v0"] == 3 and c["c2"].p["v0"] == 2 and c["l1"].p["i0"] == -3
    return 0


def bad_semantics():
    cases = [
        ("R1 a b 1", "floating nodes"),
        ("I1 a b 1\nR1 b 0 1\nR2 a x 1", "current-source cut-set i1"),
        ("V1 x 0 1\nRshort x y 0\nV2 y 0 1", "voltage-source loop"),
        ("V1 x 0 1\nV2 x 0 2", "v1, v2"),
        ("R1 x 0 inf", "floating nodes"), ("C1 a 0 -1", "C = -1.0 must be > 0"),
        ("L1 a 0 0", "L = 0.0 must be > 0"), ("R1 a 0 -1", "R = -1.0 must be >= 0"),
        ("R1 a 0 x", "undefined parameter"), (".param x=y y=x", "parameter cycle"),
        ("R1 a 0 1\nr1 a 0 2", "duplicate element"), ("K1 l1 l2 .2", "expected inductor"),
        ("L1 a 0 1\nK1 l1 l1 .1", "repeated winding"),
        ("L1 a 0 1\nL2 b 0 1\nK1 l1 l2 1", "magnitude"),
        ("L1 a 0 1\nL2 b 0 1\nK1 l1 l2 .1\nK2 l2 l1 .2", "duplicate winding pair"),
        (".model m D ron=2 roff=3", "requires vf"), (".model m D ron=2 roff=3 vf=1 n=4", "unknown model"),
        ("D1 a b missing", "expected D model"), ("X1 a missing", "unknown subcircuit"),
        (".subckt x a\nX2 a x\n.ends\nX1 0 x", "recursive"),
        (".subckt x a\n.ends\nX1 a b x", "expects 1 pins"),
        (".subckt x a\n.ends\nX1 a x v=2", "unknown instance parameter"),
        ("C1 a 0 1 IC=2\n.ic V(a)=3", "conflicting"),
        ("R1 a 0 1\n.ic V(a)=3", "no capacitor"), (".ic I(x)=3", "invalid I"),
        ("W1 a 0 none m\n.model m CSW ron=1 roff=2", "expected sensing voltage source"),
        ("V1 a 0 PWL(0 0 0 1)", "strictly increasing"),
        ("V1 a 0 PULSE(0 1 0 .5 .5 1 1)", "invalid PULSE"),
        (".period 0", "period must"), (".steady", "requires .period"),
        (".tran 0", "stop must"), (".pwl_gates x 2", "zero or one"),
        (".pwl_gates x (4 2)", "start < end"), (".pwl_gates x 1", "unused gate"),
        (".step param no LIST 2", "undeclared"), (".period 1\n.period 2", "duplicate period"),
        ("R1 a 0 1\n.measure x AVG V(b)", "unknown node"),
        ("R1 a 0 1\n.measure x RMS I(missing)", "unknown branch"),
        ("R1 a 0 1\n.measure x AVG Q(r1)", "no charge state"),
        ("R1 a 0 1\n.measure x EFFICIENCY r1 missing", "unknown power target"),
        ("R1 a 0 1\n.measure x CROSS V(a) inf RISE", "level must be finite"),
        ("R1 a 0 1\n.measure x PERIOD V(a) 1 FALL 0", "positive integer"),
        ("R1 a 0 1\n.ac list 0", "frequencies must be positive"),
        ("R1 a 0 1\n.ac list 1\n.measure x AVG V(a)", "time-domain measures"),
    ]
    for s, msg in cases:
        try:
            elaborate(parse(s, "bad.cir"))
        except NetlistError as exc:
            assert msg in exc.message and exc.pos.file == "bad.cir", (s, exc)
        else:
            raise AssertionError(s)
    try:
        load(HERE / "libraries/cycle_a.inc")
    except ElaborationError as exc:
        assert "include cycle" in exc.message and exc.pos.file.endswith("cycle_b.inc")
    else:
        raise AssertionError("include cycle")
    return 0


TESTS = [scoped_divider, local_models_and_forward_defaults, mutual_and_ic, bad_semantics]

if __name__ == "__main__":
    raise SystemExit(run(TESTS))
