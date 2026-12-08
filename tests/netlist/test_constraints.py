"""Ideal constraints, scheduled singularities and source-location edge cases."""
import math
import warnings

import numpy as np

from .checks import close, run
from pwlx.netlist import ElaborationError, NetlistSyntaxError, TopologyError, elaborate, parse, simulate


def prescribed_source_constraints():
    """v(t)=1+t imposes iC=C, and i(t)=1+t imposes vL=L.
    A unit initial jump in 1 F or 1 H has projection energy 1/2 in SI units."""
    worst = 0.
    for source, storage, signal, name in [("V1 n 0", "C1 n 0 1", "c1.i", "c1.v"),
                                         ("I1 0 n", "L1 n 0 1", "l1.v", "l1.i")]:
        d = elaborate(parse(source+" PWL(0 1 1 2)\n"+storage+"\n.tran 1"))
        with warnings.catch_warnings(record=True) as found:
            warnings.simplefilter("always")
            result = simulate(d, nsamp=19)
        assert any("start state" in str(w.message) for w in found)
        jumps = result.info["start_jump_energy"]
        assert len(jumps) == 1
        worst = max(worst,close(jumps[0][-1],.5),
                    close(result.state("start")[name],1.),close(result.state("end")[name],2.),
                    close(result.rms(signal),1.))
    return worst


def capacitive_sine_constraint():
    """For v=1+sin(wt), the exact capacitor current is Cw cos(wt) after the initial impulse."""
    d = elaborate(parse("V1 n 0 SIN(1 1 1)\nC1 n 0 1 IC=1\n.tran 1"))
    r = simulate(d,nsamp=23)
    t,i = r.samples("c1.i")
    return max(close(i,math.tau*np.cos(math.tau*t)),close(r.rms("c1.i"),math.tau/math.sqrt(2)))


def scheduled_topology():
    schedule = "\n.period 1m\n.model sw SW(ron=0 roff=inf)\n.pwl_gates g (0 .5m)"
    bad = [
        ("S1 a 0 g sw\nR1 a b 2"+schedule, ("floating nodes a, b","t=0.0005","g=0")),
        ("I1 0 a 1\nS1 a 0 g sw"+schedule, ("current-source cut-set i1","t=0.0005","g=0")),
        ("V1 a 0 1\nS1 a 0 g sw"+schedule, ("voltage-source loop","s1","v1","t=0 s")),
        ("V1 in 0 1\nG1 a 0 in 0 .1", ("current-source cut-set g1","a")),
        ("V1 in 0 1\nR1 in 0 1\nF1 a 0 v1 2", ("current-source cut-set f1","a")),
        ("E1 out 0 open 0 1\nR1 out 0 1", ("floating control node","open")),
    ]
    for s, words in bad:
        try:
            elaborate(parse(s, "contact.cir"))
        except TopologyError as exc:
            assert all(w in exc.message for w in words) and exc.pos.file == "contact.cir", exc
        else:
            raise AssertionError(s)
    # The contact stays on for the whole requested transient. A VCCS sensing
    # its own terminal voltage is an admittance, and determines that voltage.
    d = elaborate(parse("I1 0 a 1\nS1 a 0 g sw"+schedule+"\n.tran .25m"))
    v = simulate(d).value("s1.i")
    active = elaborate(parse("I1 0 a 2\nG1 a 0 a 0 .5\n.tran 1"))
    return max(close(v,1.),close(simulate(active).value("v(a)"),4.))


def coincident_schedules():
    """Old/open or new/closed supplies 2 or 4 V with no floating interval between complementary edges."""
    s = """V1 p 0 2
V2 n 0 4
S1 p a hi m
S2 n a lo m
R1 a 0 8
.model m SW(ron=0 roff=inf)
.period 1
.pwl_gates hi (0 .5)
.pwl_gates lo ({.5+4e-13} 1)
.tran 1"""
    r = simulate(elaborate(parse(s)))
    return close(r.avg("v(a)"),3.)


def located_errors():
    bad = [
        ("* comment\nV1 n 0 PWL(0 1\n+ 2 @)", 3,5,"unexpected character"),
        ("R1 n 0 {k+\n+ 2zz}",2,3,"known suffix"),
        ("R1 n 0 {1+\n+ nowhere}",2,3,"undefined parameter"),
        ("X1 a model\n.subckt model a params: p=1\nR1 a 0 {missing*p}\n.ends",3,9,"undefined parameter"),
        (".param alpha=0\nR1 a 0 {1/alpha}",2,10,"invalid '/'"),
        (".subckt cell pin\nR1 pin x 1\nR2 x 0 1\n.ends\n.subckt link pin\nR1 pin 0 1\n.ends\n"
         "Xone 0 cell\nXtwo xone:x link",6,1,"ambiguous hierarchical node"),
    ]
    for s,line,column,fragment in bad:
        try:
            elaborate(parse(s, "probe.cir"))
        except (ElaborationError,NetlistSyntaxError) as e:
            assert (e.pos.line,e.pos.column) == (line,column) and fragment in e.message, (s,e)
        else:
            raise AssertionError(s)
    return 0


TESTS = [prescribed_source_constraints, capacitive_sine_constraint, scheduled_topology,
         coincident_schedules, located_errors]

if __name__ == "__main__":
    raise SystemExit(run(TESTS))
