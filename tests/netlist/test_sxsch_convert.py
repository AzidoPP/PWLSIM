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


TESTS = [test_deck_and_schematic_share_the_number_reader, test_convert_manual_example_without_gui]
