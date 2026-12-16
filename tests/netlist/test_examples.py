"""The README's literal circuit blocks and numerical results are executable examples."""
import math
import re
from pathlib import Path

from .checks import agree, close, run
import pwlsim as P
import pwlx.netlist as N


def readme_examples():
    readme = (Path(N.__file__).resolve().parent/"README.md").read_text(encoding="utf-8")
    buck, resonant, target = re.findall(r"\x60{3}spice\n(.*?)\n\x60{3}",readme,re.S)
    pts = N.run(N.parse(buck), nsamp=64)
    worst = max(close(p.measures["vout"],12*p.parameters["duty"]*4/4.125) for p in pts)
    tank = N.simulate(N.elaborate(N.parse(resonant)),nsamp=64)
    worst = max(worst, close(tank.avg("cseries.v"),6.),
                close(tank.power("rload"),4*tank.rms("rload.i")**2))
    c = P.Circuit("RC load")
    c.V("Vstep","in",0,5)
    c.R("R1","in","out",1e3)
    c.C("C1","out",0,1e-6,v0=1)
    d = N.elaborate(N.parse(N.write(c,tran_stop=.002)))
    assert N.write_ngspice(d).rstrip() == target
    r = N.simulate(d)
    # netlist path vs native API: bars.TOOL_RESOLUTION of the state's scale (tests/support/bars.py)
    agree(r.x1,P.Simulator(c,.002,{}).transient(.002).x1,what="x1")
    return max(worst,close(r.x1[0],5-4*math.exp(-2)))


TESTS = [readme_examples]

if __name__ == "__main__":
    raise SystemExit(run(TESTS))
