"""A complete small range study using a public netlist and the sweep service."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pwlx.netlist import elaborate, measurements, parse, simulate
from pwlx.sweep import Parameter, ParameterSpace, ResultStore, SweepRunner, text_report


DECK = """.param r=1
I1 0 out 1
R1 out 0 r
.tran 1m
.measure voltage AVG V(out)
"""


def solve(point):
    deck = elaborate(parse(DECK), point)
    result = simulate(deck, nsamp=1)
    return {"result": result, "quantities": measurements(deck, result)}


def main():
    space = ParameterSpace([Parameter("r", 1., unit="ohm", range=(1., 4.), points=4)])
    with ResultStore(":memory:", provenance="range-study-example") as store:
        runner = SweepRunner(solve, space=space, provenance="range-study-example", store=store)
        result = runner.run(space=space)
        print(text_report(result))
        print("voltages", [record.quantities["voltage"] for record in result.successful])


if __name__ == "__main__":
    main()
