"""Physical reference orbits, source-controlled impulses and state-triggered loads."""
import math

import numpy as np

from .checks import close, run
import pwlsim as P
from pwlx.netlist import elaborate, measurements, parse, simulate, simulator


def neutral_and_unbalanced_charge():
    """A free 1 F capacitor retains its initial bias under i=cos(2πt).
    A nonzero mean of 1 A deposits 1 C per period and rules out a periodic orbit at every bias."""
    worst = 0.
    for bias in (0.,2.):
        d=elaborate(parse(f"I1 0 o SIN(0 1 1 0 0 90)\nC1 o 0 1 IC={bias}\n.period 1\n.steady"))
        result=simulate(d,nsamp=29)
        t,v=result.samples("c1.v")
        worst=max(worst,close(v,bias+np.sin(math.tau*t)/math.tau,scale=2.),
                  close(result.rms("c1.v"),math.sqrt(bias*bias+.5/math.tau**2)))
    # The core refuses it and names the charge. (At IC=1e20 the core's relative closure test accepts the same
    # circuit: an open item in STATUS.md.)
    d=elaborate(parse("I1 0 o SIN(1 1 1)\nC1 o 0 1 IC=0\n.period 1\n.steady"))
    try:
        simulate(d)
    except P.ConvergenceError as exc:
        assert "c1.v" in str(exc), exc
    else:
        raise AssertionError("a biased source cannot return the capacitor to its starting charge")
    return worst


def slow_forced_pole():
    """The periodic mean of a linear RC output is the source mean for any finite RC.
    At RC=1e13 T the stroboscopic multiplier is practically one."""
    worst=0.
    for R in (1e6,1e12,1e13):
        d=elaborate(parse(f"V1 i 0 PULSE(0 8 0 0 0 .25 1)\nR1 i o {R}\nC1 o 0 1\n.period 1\n.steady"))
        r=simulate(d)
        # x0=8 e^(-.75/tau)(1-e^(-.25/tau))/(1-e^(-1/tau)).
        x0=8*math.exp(-.75/R)*math.expm1(-.25/R)/math.expm1(-1/R)
        worst=max(worst,close(r.avg("c1.v"),2.),close(r.x0[0],x0))
    return worst


def fullwave_sine():
    """Bridge symmetry gives vo=k|vin|, k=(gon-goff)/(gon+goff+2/R).
    The rectified sine has mean 2Am/π, RMS Am/√2, and positive peak Am."""
    d=elaborate(parse("""V1 a 0 SIN(0 8 1k)
.model d D(vf=0 ron=.25 roff=1024)
D1 a p d
D2 0 p d
D3 m a d
D4 m 0 d
R1 p m 3.5
.period 1m
.steady
.measure mean AVG VC(r1)
.measure rms RMS VC(r1)
.measure pk PEAK VC(r1)"""))
    got=measurements(d,simulate(d,nsamp=7))
    peak=8*(4-1/1024)/(4+1/1024+2/3.5)
    return max(close(got["mean"],peak*2/math.pi),close(got["rms"],peak/math.sqrt(2)),close(got["pk"],peak))


def current_switch_slope_edges():
    """A 1 mF capacitor sees +/-1000 V/s. Its voltage source absorbs +1 A
    only during the descending ramp, turning W on for exactly one third of the transient."""
    d=elaborate(parse("""Vctrl c 0 PWL(0 0 2m 2 4m 0)
Ctest c 0 1m
Vbus p 0 8
W1 p o Vctrl model
.model model CSW(ron=1 roff=9 it=.5 ih=.1)
Rload o 0 3
.tran 6m"""))
    r=simulate(d,nsamp=2)
    t,i=r.wave("vctrl.i")
    return max(close(r.avg("v(o)"),(6+2+2)/3),
               close(np.interp([1e-3,3e-3,5e-3],t,i),np.array([-1.,1.,0.])))


def cascaded_sensed_contacts():
    """A 2 V/ms ramp crosses 1.1 V at .55 ms and .9 V at 1.55 ms on the return.
    Two further contacts sense the 2-to-6 V algebraic jumps and must switch at those same times."""
    d=elaborate(parse("""Vctl c 0 PWL(0 0 1m 2 2m 0)
V1 p 0 8
S1 p a c 0 first
Ra a 0 3
S2 p b a 0 following
Rb b 0 3
S3 p o b 0 following
Ro o 0 3
.model first SW(ron=1 roff=9 vt=1 vh=.1)
.model following SW(ron=1 roff=9 vt=4 vh=.1)
.tran 2m
.measure rise CROSS V(o) 4 RISE
.measure fall CROSS V(o) 4 FALL"""))
    r=simulate(d,nsamp=3)
    m=measurements(d,r)
    return max(close(r.avg("v(o)"),4.),close(m["rise"],.00055),close(m["fall"],.00155))


def native_sensed_start():
    """A constant 2 V controller starts above its 1 V threshold. The 3 Ω load gets 6 V."""
    d=elaborate(parse("Vctrl c 0 2\nV1 p 0 8\nS1 p o c 0 s\nR1 o 0 3\n"
                      ".model s SW(ron=1 roff=9 vt=1 vh=.25)\n.tran 1m"))
    return close(simulator(d).transient(.001).avg("v(o)"),6.)


TESTS=[neutral_and_unbalanced_charge,slow_forced_pole,fullwave_sine,current_switch_slope_edges,
       cascaded_sensed_contacts,native_sensed_start]

if __name__ == "__main__":
    raise SystemExit(run(TESTS))
