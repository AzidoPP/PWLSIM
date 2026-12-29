from .checks import Skip
import pwlx.netlist as N
from pwlx import toolpaths as TP
from pwlx.netlist.simplis_import import simplis_number
from pwlx.netlist.sxsch_convert import convert_sxsch


def test_deck_and_schematic_share_the_number_reader():
    text = ("SIMetrixFile type=schematic format=1.0\n.Component\n.Schematic\n.SymbolLibrary\n.Symbol\n"
            "Attributes name=\"resz\"\nPin name=\"P\" order=1 x=0 y=0\nPin name=\"N\" order=2 x=0 y=1\n"
            "Property name=\"MODEL\" value=\"R\"\n.EndSymbol\n.EndSymbolLibrary\n.Instance\n"
            "Attributes type=symbol name=\"resz\" x=0 y=0 orient=N0\nProperty name=\"REF\" value=\"R1\"\n"
            "Property name=\"VALUE\" value=\"@\"\nNetnames pin1=\"1\" pin2=\"0\"\n.EndInstance\n"
            ".EndSchematic\n.EndComponent\n")
    # a net name that the deck language takes only in quotes
    hidden = convert_sxsch(N.parse_sxsch(text.replace("@", "10").replace('pin1=\"1\"', 'pin1=\"#VOUT\"')))
    assert hidden.simplis.splitlines()[1] == "R1 #VOUT 0 10"
    assert N.elaborate(N.parse(hidden.netlist)).elements[0].nodes == ("#VOUT", "0")
    for value, ok in (("2meg", True), ("inf", True), ("1kHz", False)):
        converted = convert_sxsch(N.parse_sxsch(text.replace("@", value)))
        assert (converted.supported, converted.unsupported) == ((("R1",), ()) if ok else ((), ("R1",)))
    assert abs(simplis_number("2.2MEG") - 2.2e6) < 1e-3
    # a diode model without ROFF is open when off
    deck = N.read_simplis("V1 a 0 DC 1\nD1 a b m\nR1 b 0 1k\n.MODEL m D VF=0.7 RON=1\n.TRAN 1m\n.END\n")
    assert dict(next(d for d in deck.elements if d.kind == "d").params)["roff"] == float("inf")
    for bad in (".TRAN 1ms", ".TRAN inf"):
        try:
            N.read_simplis("V1 a 0 DC 1\nR1 a 0 1k\n" + bad + "\n.END\n")
        except N.NetlistSyntaxError:
            continue
        raise AssertionError(bad)


def test_sources_and_the_views_of_the_document():
    """a DC, a sine and a pulse source symbol in both decks; SXDocument.cards / unsupported_instances are the
    converter's; a part it does not know is listed"""
    def symbol(name, model):
        return (f"\n.Symbol\nAttributes name=\"{name}\"\nPin name=\"P\" order=1 x=0 y=0\nPin name=\"N\" order=2 x=0 y=1\n"
                f"Property name=\"MODEL\" value=\"{model}\"\n.EndSymbol")

    def part(name, ref, value, **properties):
        rows = dict(REF=ref, VALUE=value, **properties)
        return (f"\n.Instance\nAttributes type=symbol name=\"{name}\" x=0 y=0 orient=N0\n"
                + "\n".join(f"Property name=\"{k}\" value=\"{v}\"" for k, v in rows.items())
                + f"\nNetnames pin1=\"{ref.lower()}\" pin2=\"0\"\n.EndInstance")
    doc = N.parse_sxsch(
        "SIMetrixFile type=schematic format=1.0\n.Component\n.Schematic\n.SymbolLibrary"
        + symbol("dc", "V") + symbol("src", "X") + symbol("coil", "T") + "\n.EndSymbolLibrary"
        + part("dc", "V1", "12") + part("dc", "V2", "SIN 1 2 50")
        + part("src", "V3", "", SOURCE_MODEL="SQU_SOURCE", SIMPLIS_VALUE="_V1=-1 _V2=5 _FREQ=100k _DRATIOx100=25")
        + part("src", "V4", "", SOURCE_MODEL="TRI_SOURCE") + part("coil", "T1", "x")
        + "\n.EndSchematic\n.EndComponent\n")
    converted = convert_sxsch(doc)
    assert doc.cards() == converted.cards and doc.unsupported_instances() == converted.unsupported == ("V4", "T1")
    loads = "".join(f"Rl{k} v{k} 0 1\n" for k in (1, 2, 3))
    native = N.elaborate(N.parse("\n".join(converted.cards) + "\n" + loads + ".tran 1m"))
    foreign = N.read_simplis(converted.simplis.replace(".END", loads + ".TRAN 1m\n.END"))
    assert [(d.kind, d.nodes, d.form) for d in native.elements[:3]] == [
        ("v", ("v1", "0"), "dc"), ("v", ("v2", "0"), "sin"), ("v", ("v3", "0"), "pulse")]
    low, high, delay, rise, fall, width, period = native.elements[2].values
    assert (low, high, delay, rise, fall) == (-1., 5., 0., 0., 0.) and abs(width - 2.5e-6) + abs(period - 1e-5) < 1e-18
    for a, b in zip(native.elements, foreign.elements):
        assert a.nodes == b.nodes and all(abs(x - y) <= 1e-14 * abs(x) for x, y in zip(a.values, b.values)), (a, b)


def test_convert_manual_example_without_gui():
    examples = TP.simplis_examples()
    example = examples / "Manual_Examples/Example1/example1.sxsch" if examples else None
    if example is None or not example.exists():
        raise Skip(TP.skip_reason("simplis_examples") or "Manual_Examples/Example1/example1.sxsch not found")
    converted = convert_sxsch(N.read_sxsch(example))
    assert converted.unsupported == ()
    assert "VPWLR" in converted.simplis
    assert "D_R1" in converted.netlist
    deck = N.elaborate(N.parse(converted.netlist))
    assert deck.analysis.kind == "tran"
    assert {element.kind for element in deck.elements} == {"v", "r", "c", "d"}


TESTS = [test_deck_and_schematic_share_the_number_reader, test_sources_and_the_views_of_the_document,
         test_convert_manual_example_without_gui]
