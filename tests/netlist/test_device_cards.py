"""X cards naming registered devices (pwlx.devices.library): expansion, names, parameters, precedence of deck
subcircuits, nesting, writers and the canonical round trip."""
import math

from .checks import close, run
from pwlx.netlist import ElaborationError, elaborate, parse, simulate, write, write_ngspice, write_simplis

NPN = "VC vc 0 10\nRC vc c 1k\nVB vb 0 5\nRB vb b 43k\nXq1 c b 0 npn bf=50 vbe=.7 vbc=.5\n.tran 1m\n"


def expansion_and_names():
    """Elements are <instance>:<card>; parameters are evaluated in the caller's scope; the result is the
    closed form ic = bf ib."""
    deck = elaborate(parse(NPN.replace("bf=50", "bf={beta}") + ".param beta=50\n"))
    names = {d.name for d in deck.elements}
    assert {"xq1:vsbe", "xq1:dbe", "xq1:dbc", "xq1:fc"} <= names, names
    assert dict(next(d for d in deck.elements if d.name == "xq1:dbe").params)["vf"] == .7
    return close(simulate(deck).value("v(c)", "end"), 5.)


def parameters_refused():
    for text, words in (("bf=50 vbe=.7", "vbc"), ("bf=50 vbe=.7 vbc=.5 beta=3", "beta"),
                        ("bf=-1 vbe=.7 vbc=.5", "bf")):
        try:
            elaborate(parse(f"V1 c 0 1\nXq c c 0 npn {text}\n.tran 1m"))
        except ElaborationError as error:
            assert "xq" in str(error) and words in str(error), str(error)
        else:
            raise AssertionError(text)
    try:
        elaborate(parse("V1 a 0 1\nXq a 0 nosuchdevice\n.tran 1m"))
    except ElaborationError as error:
        assert "unknown subcircuit" in str(error)
    return 0.


def deck_subcircuit_first():
    """A deck subcircuit with a registered name is the one used."""
    text = ".subckt diode a k\nR1 a k 2\n.ends\nV1 a 0 1\nXd a 0 diode\n.tran 1m"
    deck = elaborate(parse(text))
    assert [d.name for d in deck.elements] == ["v1", "xd:r1"]
    return 0.


def nested_and_gate_pins():
    """darlington = two npn instances; the igbt gate pin binds the deck's gate schedule."""
    deck = elaborate(parse("V1 in 0 100\nR1 in c 10\nXq c 0 g1 igbt vce0=1\n.pwl_gates g1 1\n"
                           "VC vc 0 10\nRC vc k 1k\nVB vb 0 5\nRB vb b 1meg\nXd k b 0 darlington bf1=20 bf2=30 vbe=.7 "
                           "vbc=.5\n.tran 1m"))
    names = {d.name for d in deck.elements}
    assert {"xd:xq1:dbe", "xd:xq2:dbe"} <= names, names
    assert next(d for d in deck.elements if d.name == "xq:s").refs == ("g1",)
    r = simulate(deck)
    return max(close(r.value("v(c)", "end"), 1.), close(r.value("v(k)", "end"), 10 - 1e3 * 650 * 3.6e-6, scale=10.))


def writers_and_canonical():
    """The three text writers take the flattened network; the canonical text round-trips to the same deck."""
    text = ("VI in 0 .1\nXa in fb out 0 opamp gain=1000 gbw=1meg vol=-5 voh=5 rout=1\nRF out fb 9k\nRG fb 0 1k\n"
            "V1 x 0 100\nR1 x c 10\nXq c 0 g igbt vce0=1 roff=1e9 tail_fraction=.2 tail_tau=10u\n.pwl_gates g 1\n"
            ".tran 1m")
    deck = elaborate(parse(text))
    assert write_ngspice(deck) and write_simplis(deck)
    again = elaborate(parse(write(deck)))
    assert [(d.kind, d.name, d.nodes, d.values) for d in again.elements] == \
           [(d.kind, d.name, d.nodes, d.values) for d in deck.elements]
    a, b = simulate(deck), simulate(again)
    return close(b.value("v(out)", "end"), a.value("v(out)", "end"))


TESTS = [expansion_and_names, parameters_refused, deck_subcircuit_first, nested_and_gate_pins, writers_and_canonical]

if __name__ == "__main__":
    raise SystemExit(run(TESTS))
