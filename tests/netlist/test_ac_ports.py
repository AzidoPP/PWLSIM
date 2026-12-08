"""Dependent phasor port polarity, feedback constraints and high-impedance loading."""
from .checks import close, run
from pwlx.netlist import elaborate, parse, simulate, write_ngspice


def phasor_port_impedances():
    """E buffers a 1 V source. Its input draws no current and iE=-1/R for any positive load."""
    worst = 0.
    for exponent in (-12,-6,0,6,12,15):
        R = 10.**exponent
        text = f"V1 p 0 AC 1\nE1 o 0 p 0 1\nRl o 0 {R}\n.ac list 10"
        r = simulate(elaborate(parse(text)))
        worst = max(worst, close(r.v("o")[0],1.), close(r.i("e1")[0],-1/R),
                    close(r.power("e1")[0],-.5/R), close(r.i("v1")[0],0.,scale=1/R))
    return worst


def conjugate_ports():
    """A self-sensed gm=0.5 S gives 2 V/A even with no passive return.
    For vH=R*iV in parallel with an independent 2 V clamp, iV=2/R and iH=-iV."""
    g = simulate(elaborate(parse("I1 0 x AC 1\nG1 x 0 x 0 .5\n.ac list 1")))
    h = simulate(elaborate(parse("V1 x 0 AC 2\nH1 x 0 V1 4\n.ac list 1")))
    return max(close(g.v("x")[0],2.),close(g.i("g1")[0],1.),
               close(h.i("v1")[0],.5),close(h.i("h1")[0],-.5))


def constant_ac_schedule():
    """A full-period interval selects the on resistance, so the divider output is 3/4 of its drive."""
    d = elaborate(parse("V1 p 0 AC 1\nS1 p o g m\nR1 o 0 3\n.model m SW(ron=1 roff=9)\n"
                        ".period 2\n.pwl_gates g (-.5 1.5)\n.ac LIN 1 50 50"))
    assert "1.0" in write_ngspice(d)
    return close(simulate(d).v("o")[0],.75)


TESTS = [phasor_port_impedances, conjugate_ports, constant_ac_schedule]

if __name__ == "__main__":
    raise SystemExit(run(TESTS))
