"""A synchronous buck converter from a netlist: periodic steady state and the mean output voltage.

Both switches have the same on resistance, and the inductor current always flows through one of them, so the exact
mean output of the steady state is D Vg R / (R + r_on).

usage: python -B buck_netlist.py"""
import pwlsim as P
import pwlx.netlist as N

DECK = """* synchronous buck, 50 kHz
.param duty=.4 T=20u
.model contact SW(ron=.01 roff=inf)
Vin in 0 12
Supper in sw hi contact
Slower sw 0 lo contact
L1 sw out 100u
C1 out 0 10u
Rload out 0 4
.period T
.pwl_gates hi (0 {duty*T})
.pwl_gates lo ({duty*T} T)
.steady
.measure vout AVG V(out)
.measure ipeak PEAK I(L1)
"""


def solve():
    """the measures of the steady state: dict(vout=..., ipeak=...)"""
    point, = N.run(N.parse(DECK), precision='required')
    if isinstance(point, P.SweepFailure):
        raise RuntimeError(point.message)
    return point.measures


def main():
    measures = solve()
    vout = measures["vout"]
    exact = 0.4 * 12.0 * 4.0 / (4.0 + 0.01)
    assert abs(vout - exact) <= 1e-9 * exact, (vout, exact)
    print("PASS buck from a netlist: mean output %.9f V (D Vg R / (R + r_on) = %.9f V), peak inductor current %.4f A"
          % (vout, exact, measures["ipeak"]))
    return vout


if __name__ == "__main__":
    main()
