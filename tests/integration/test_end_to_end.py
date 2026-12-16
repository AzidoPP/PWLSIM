"""The public namespace: netlist parse, .step and .measure of an RC charge against the closed form."""

import math

import pwlx
from tests.support.numeric import finite_max


def main():
    assert pwlx.elements is pwlx.devices
    circuit = pwlx.netlist.parse(
        ".param r=1k\n"
        "V1 in 0 1\n"
        "R1 in out {r}\n"
        "C1 out 0 1u\n"
        ".tran 1m\n"
        ".step param r LIST 1k 2k\n"
        ".measure v AVG V(out)"
    )
    points = pwlx.netlist.run(circuit, nsamp=8)
    assert len(points) == 2
    assert [point.parameters["r"] for point in points] == [1000.0, 2000.0]
    worst = 0.0
    for point in points:
        tau, span = point.parameters["r"] * 1e-6, 1e-3
        exact = 1.0 - tau / span * (1.0 - math.exp(-span / tau))   # mean of 1 - exp(-t/tau) over [0, span]
        worst = finite_max(worst, abs(point.measures["v"] - exact))
    assert worst < 1e-12, worst
    print(f"PASS tests/integration/netlist-step-measure points=2 worst={worst:.3g}")


if __name__ == "__main__":
    main()
