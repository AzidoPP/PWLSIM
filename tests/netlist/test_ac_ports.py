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


def controlled_filters():
    """Decks with controlled sources in loops: a Sallen-Key low pass with a VCVS of gain 1.5,
    H = K / (s^2 R1 R2 C1 C2 + s ((R1 + R2) C2 + R1 C1 (1 - K)) + 1), and a gyrator (two G cards) loaded by C || R,
    Z = (s C + 1/R) / g^2 at the driven port."""
    import numpy as np
    f = np.array([100., 1e3, 5e3, 2e4, 1e5])
    s = 2j*np.pi*f
    grid = " ".join("%.17g" % x for x in f)
    r = simulate(elaborate(parse("Vi i 0 AC 1\nR1 i a 1k\nR2 a b 2.2k\nC1 a o 47n\nC2 b 0 10n\nE1 o 0 b 0 1.5\n"
                                 ".ac LIST " + grid)))
    sk = 1.5/(s*s*1e3*2.2e3*47e-9*10e-9 + s*(3.2e3*10e-9 + 1e3*47e-9*(1 - 1.5)) + 1)
    g = simulate(elaborate(parse("I1 0 p AC 1\nG1 p 0 q 0 2m\nG2 q 0 p 0 -2m\nC1 q 0 100n\nR1 q 0 50k\n"
                                 ".ac LIST " + grid)))
    return max(close(r.v("o"), sk), close(g.v("p"), (s*100e-9 + 1/50e3)/4e-6))


def blocked_diodes():
    """A deck's .ac has every diode blocked: 1 k and 1 k halve the drive.  A diode that 5 V bias to conduct, 10 mohm beside the lower
    1 k, is named by a warning; with the bias reversed, or without one, the analysis is quiet."""
    import warnings
    worst = 0.
    for bias, conducts in ((5., True), (-5., False), (0., False)):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            r = simulate(elaborate(parse(f"V1 a 0 DC {bias} AC 1\nR1 a b 1k\nD1 b 0 dd\nR2 b 0 1k\n"
                                         ".model dd D(vf=0.7 ron=10m roff=inf)\n.ac LIST 10")))
        words = [str(w.message) for w in caught]
        assert len(words) == conducts and all("d1 conducts" in w and "operating_point" in w for w in words), (bias, words)
        worst = max(worst, close(r.v("b")[0], .5))
    return worst


TESTS = [phasor_port_impedances, conjugate_ports, constant_ac_schedule, controlled_filters, blocked_diodes]

if __name__ == "__main__":
    raise SystemExit(run(TESTS))
