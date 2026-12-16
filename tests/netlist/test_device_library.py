"""Select the same device API at two operating corners, with independent equivalent circuits."""
from pathlib import Path

from .checks import agree, close, run
import pwlsim as P
from pwlx.netlist import ElaborationError, elaborate, load, simulate, to_circuit

HERE = Path(__file__).resolve().parent


def device_library_corners():
    """At DC, I=(Vbus-Vf)/(Ron_switch+rd/area). Five RC times would leave exp(-5) error;
    the 1 us span is over 2000 time constants at both corners."""
    worst = 0.
    for corner,rs,vf,rd,roff,C in [("typ",.25,.6,.1,5e5,4e-9), ("hot",.5,.4,.15,2.5e5,6e-9)]:
        deck = elaborate(load(HERE / "libraries" / "readers" / (corner+".cir")))
        c = to_circuit(deck)
        assert c["xj:ddie"].p["ron"] == rd and c["xj:cj"].val == C
        d = P.Circuit()
        d.V("v1","bus",0,3)
        d.SW("s1","bus","a",rs,1e6,"enable")
        d.D("xj:ddie","a",0,vf,rd,roff)
        d.C("xj:cj","a",0,C)
        ref = P.Simulator(d,1e-6,{"enable":1}).transient(1e-6,nsamp=24)
        res = simulate(deck,nsamp=24)
        # netlist path vs native API: bars.TOOL_RESOLUTION of the signal's scale (tests/support/bars.py)
        agree(res.samples("xj:ddie.i")[1],ref.samples("xj:ddie.i")[1],what="xj:ddie.i")
        worst = max(worst,close(res.value("xj:ddie.i","end"),(3-vf)/(rs+rd)))
    return worst


def include_section_identity():
    """The selected model has a 1-ohm on resistance in series with a 3-ohm load."""
    folder = HERE / "libraries" / "readers"
    result = simulate(elaborate(load(folder/"shared.cir")))
    try:
        load(folder/"recursive.cir")
    except ElaborationError as exc:
        assert "include cycle" in exc.message and "corners.lib[cyclic]" in exc.message
    else:
        raise AssertionError("recursive library section accepted")
    return close(result.value("v(o)"),3.)


TESTS = [device_library_corners, include_section_identity]

if __name__ == "__main__":
    raise SystemExit(run(TESTS))
