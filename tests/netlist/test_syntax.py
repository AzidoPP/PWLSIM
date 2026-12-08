"""Grammar references are literal values and card/position expectations."""
import math
import random
from dataclasses import FrozenInstanceError

from .checks import close, run
from pwlx.netlist import ElaborationError, NetlistSyntaxError, evaluate, parse, parse_expression
from pwlx.netlist.syntax import Element, Subcircuit


def decimal_and_expression():
    """SI scale factors and arithmetic identities. Only transcendental rounding is allowed."""
    cases = {"1f": 1e-15, "1P": 1e-12, "1n": 1e-9, "10u": 1e-5, "1M": 1e-3, "1K": 1e3,
             "1MEG": 1e6, "1g": 1e9, "1T": 1e12, "2.5e-2K": 25., "3.2E+2m": .32,
             "-2^2": -4., "(-2)^2": 4., "2^-3": .125, "2**3^2": 512., "1+3*2-6/2": 4.,
             "min(4,-1,max(2,7))": -1., "pow(3,2)+abs(-2)": 11., "sqrt(81)-floor(2.9)": 7.,
             "sin(pi/2)+cos(0)": 2., "exp(ln(3))+log10(100)": 5., "atan2(1,1)": math.pi/4,
             "ceil(2.1)+tan(pi/4)": 4., "{A + b}/2": 3., "asin(1)-acos(1)": math.pi/2}
    return max(close(evaluate(parse_expression(s), {"a": 2, "b": 4}), expected, tol=5e-16)
               for s, expected in cases.items())


def physical_locations():
    deck = parse('* a\n .subckt Cell A b params: v=1\n R1 A b ; ohms\n+ {v+2} $ x\n.ends cell\n.end', "bench.cir")
    sub, = deck.cards
    r, = sub.body
    assert isinstance(sub, Subcircuit) and sub.pins == ("a", "b")
    assert isinstance(r, Element) and r.name == "r1" and r.nodes == ("a", "b")
    assert str(r.values[0].pos) == "bench.cir:4:5"
    try:
        r.name = "x"
    except FrozenInstanceError:
        pass
    else:
        raise AssertionError("syntax tree must be immutable")
    return 0


def malformed_syntax():
    cases = [
        ("+ 3", "before continuation"), ("Z1 p n 4", "unsupported element"),
        (".control", "unsupported directive"), (".ends", "unexpected .ends"),
        (".endl", "unexpected .endl"), (".subckt x\nR1 0 1 1", "expected .ends"),
        (".subckt x\n.ends y", "expected closing name"), (".subckt x 0\n.ends", "nonground"),
        (".subckt x a a\n.ends", "distinct"), (".subckt x\n.subckt y", "nested subcircuit"),
        (".lib a\n.end", "expected .endl"), (".lib a\n.lib b", "file level"),
        (".param x=1 X=2", "duplicate assignment"), (".param", "expected parameter"),
        (".param x=2kHz", "known suffix"), (".param x=1e999", "finite range"),
        (".param x={sqrt(1,2)}", "expects 1 arguments"), (".param x={foo(1)}", "unknown function"),
        (".param x={1+}", "number or parameter"), (".param x={1", "expected '}'"),
        (".model m mos()", "unsupported model"), ("R1 p n", "number or parameter"),
        ('R1 "p n 1', "double-quoted"), ("R1 p n 1 @", "unexpected character"),
        ("R1 p n 2 extra", "end of card"), ("V1 p n PULSE(0 1)", "expects 7"),
        ("I1 p n PWL(0 1 2)", "time/value pairs"), ("V1 p n SIN(0 1)", "3 to 6"),
        ("V1 p n AC", "AC source expects"), ("S1 a b gate", "S expects"),
        ("X1 params: p=1", "subcircuit name"), (".step param p abc 3", "expected LIST"),
        (".ac lin 3 5", "expects 3"), (".pwl_gates q (1 2 3)", "expects 2"),
        (".measure m wat V(a)", "unknown measure"), (".measure m CROSS V(a) 0 UP", "RISE or FALL"),
        (".ic V(a,b)=1", "one node or element"), (".element CQ c a b (0 0 1)", "voltage/charge pairs"),
        (".element K k (l1 l2) (1 2)", "square K"), (".include", "include path"),
        (".param x=" + "(" * 100 + "1" + ")" * 100, "nesting exceeds"),
    ]
    for s, message in cases:
        try:
            parse(s, "bad.cir")
        except NetlistSyntaxError as exc:
            assert message in exc.message and exc.pos.file == "bad.cir", (s, exc)
        else:
            raise AssertionError(s)
    for s, message in [("1/0", "invalid '/'"), ("sqrt(-1)", "invalid 'sqrt'"),
                       ("missing", "undefined parameter"), ("exp(1meg)", "invalid 'exp'")]:
        try:
            evaluate(parse_expression(s))
        except ElaborationError as exc:
            assert message in exc.message, exc
        else:
            raise AssertionError(s)
    return 0


def fuzz_parser():
    """Fixed-seed random strings and mutations may only parse or raise NetlistSyntaxError."""
    rng = random.Random(67031)
    alphabet = '01aB:.men=;()*/+-{}^ ,"$Ω\0\n\t'
    seeds = [".param a={2^(-3)+min(2,4)}", "V1 a 0 PULSE(0 3 4n 1n 1n 2n 10n)",
             ".subckt f a b\nR1 a b 1M\n.ends f", ".model m D(ron=1 roff=1g vf=.7)",
             ".measure x PERIOD V(a,b) 1 FALL 2", ".lib x\n.include \"ab.cir\"\n.endl"]
    for i in range(12000):
        if i % 2:
            s = rng.choice(seeds)
            for _ in range(rng.randrange(1, 8)):
                j = rng.randrange(len(s) + 1)
                s = s[:j] + rng.choice(alphabet + " ") + s[j + rng.randrange(2):]
        else:
            s = "".join(rng.choices(alphabet, k=rng.randrange(110)))
        try:
            parse(s)
        except NetlistSyntaxError:
            pass
    return 0


TESTS = [decimal_and_expression, physical_locations, malformed_syntax, fuzz_parser]

if __name__ == "__main__":
    raise SystemExit(run(TESTS))
