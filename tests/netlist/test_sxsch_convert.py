from .checks import Skip
import pwlx.netlist as N
from pwlx import toolpaths as TP
from pwlx.netlist.sxsch_convert import convert_sxsch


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


TESTS = [test_convert_manual_example_without_gui]
