"""Preserve short physical ramps and jointly scheduled ideal gate transitions."""
import math
import random

import numpy as np

from .checks import bits, close, run
import pwlsim as P
from pwlx.netlist import elaborate, parse, simulate, simulator
from pwlx.netlist.timing import gate_intervals


def one_ulp_ramp():
    """A unit-height linear ramp of duration dt has area dt/2 and mean square 1/3.
    The source law is a core generator: a run that starts at the ramp start integrates the ramp exactly down to
    ramps of 1e-9 of the span. Knots closer than the core's event tolerance (tol_t, design 3.3.3) are one
    scheduled instant: a 1-ulp ramp is the step to its right limit there (area dt, not dt/2)."""
    worst = 0.
    for a in (1., math.nextafter(1.,math.inf)):
        for b in (a + 1e-9, a + 1e-6):
            d=elaborate(parse(f"V1 p 0 PWL(0 0 {a!r} 0 {b!r} 1 2 1)\nR1 p 0 1\n.tran 2"))
            piece=simulator(d).transient(b,t0=a,nsamp=8)
            dt=b-a
            worst=max(worst,close(piece.integral("v(p)"),dt/2),close(piece.mean_square("v(p)"),1/3),
                      close(piece.value("v(p)","end"),1.))
        b=math.nextafter(a,math.inf)
        d=elaborate(parse(f"V1 p 0 PWL(0 0 {a!r} 0 {b!r} 1 2 1)\nR1 p 0 1\n.tran 2"))
        piece=simulator(d).transient(b,t0=a,nsamp=8)
        worst=max(worst,close(piece.integral("v(p)"),b-a),close(piece.value("v(p)","end"),1.))
    return worst


def randomized_gate_geometry():
    """The union of modulo intervals selects 1/2 V when on and 1/4 V when off.
    Analytic samples avoid the engine's 1e-12*T simultaneous-edge band."""
    rng=random.Random(9211)
    c=P.Circuit()
    c.V("v","p",0,1.)
    names=("a","b")
    for n in names:
        c.SW("s"+n,"p",n,1.,3.,n)
        c.R("r"+n,n,0,1.)
    T=.001
    sim=P.Simulator(c,T,dict(a=0,b=0))
    for _ in range(120):
        gates={}
        for n in names:
            spans=[]
            for j in range(1+rng.randrange(4)):
                start=rng.uniform(-3*T,3*T)
                spans.append((start,start+rng.uniform(.01*T,1.05*T)))
            gates[n]=spans
        sim.set_timing(T,gates)
        r=sim.transient(T,nsamp=17)
        merged=gate_intervals(gates,T)
        for n in names:
            t,y=r.samples("v("+n+")")
            want=[any((u-a)%T < b-a for a,b in gates[n]) for u in t]
            if isinstance(merged[n],int):
                selected=[bool(merged[n])]*len(t)
            else:
                selected=[any(a<=u<b for a,b in merged[n]) for u in t]
            assert want==selected
            bits(y,np.where(want,.5,.25))
    return 0


TESTS=[one_ulp_ramp,randomized_gate_geometry]

if __name__ == "__main__":
    raise SystemExit(run(TESTS))
