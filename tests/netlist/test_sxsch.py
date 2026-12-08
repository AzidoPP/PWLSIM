from pathlib import Path
import sys
from .checks import Skip, run
from pwlx import toolpaths as TP
from pwlx.netlist.sxsch import parse_sxsch, read_sxsch


def test_minimal():
    text = '''SIMetrixFile type=schematic format=1.0\n.Component\n.Schematic\n.SymbolLibrary\n.Symbol\nAttributes name="resz"\nPin name="P" order=1 x=0 y=0\nPin name="N" order=2 x=0 y=1\nProperty name="MODEL" value="R"\n.EndSymbol\n.EndSymbolLibrary\n.Instance\nAttributes type=symbol name="resz" x=0 y=0 orient=N0\nProperty name="REF" value="R1"\nProperty name="VALUE" value="10"\nNetnames pin1="1" pin2="0"\n.EndInstance\nWire x1=0 y1=0 x2=1 y2=0 net="1" branch=""\n.Wire\nAttributes x1=0 y1=0 x2=1 y2=0\n.EndWire\nText value=".TRAN 1u 10u"\n.EndSchematic\n.EndComponent\n'''
    doc = parse_sxsch(text)
    assert len(doc.symbols) == 1
    assert len(doc.instances) == 1
    assert len(doc.wires) == 1
    assert doc.connectivity().ok
    assert doc.cards() == ("R1 1 0 10",)
    assert doc.simulator_text == ".TRAN 1u 10u"


def test_vendor_example1():
    examples = TP.simplis_examples()
    path = examples / "Manual_Examples/Example1/example1.sxsch" if examples else None
    if path is None or not path.exists():
        raise Skip(TP.skip_reason("simplis_examples") or "Manual_Examples/Example1/example1.sxsch not found")
    doc = read_sxsch(path)
    assert len(doc.symbols) >= 7
    assert len(doc.instances) == 11
    assert len(doc.wires) == 15
    report = doc.connectivity()
    assert report.ok, report
    assert any(card.startswith("R2 ") for card in doc.cards())
    assert ".TRAN" in doc.simulator_text


if __name__ == "__main__":
    raise SystemExit(run([test_minimal, test_vendor_example1]))


TESTS = [test_minimal, test_vendor_example1]
