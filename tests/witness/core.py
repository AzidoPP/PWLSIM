"""Small public-API circuits for passive orbits, integrals, storage and initial modes."""
import math
from .model import Error, Witness, values

INF = math.inf


def pump(P):
    """KCL over a period supplies Q=1 mC to each diode. The independent capacitor-coordinate
    Radau reference in analytic/charge_domain.py gives a top crest of 11.7802217686 V.
    Three stages are the smallest known gross-voltage reproduction in the 1–3 stage survey."""
    c = P.Circuit()
    c.V("E","plus",0,2.)
    c.V("N",0,"minus",2.)
    for name,rail in (("H","plus"),("Z","0"),("B","minus")):
        c.SW(name,rail,"rail",0.,INF,gate=name)
    c.R("sourceR","rail","drive",0.0025)
    c.C("Cdrive","drive",0,0.1)
    for j in range(1,4):
        p,s = f"p{j}",f"s{j}"
        a,b = ("drive","0") if j==1 else (f"p{j-1}",f"s{j-1}")
        c.C(f"P{j}",p,a,0.1)
        c.C(f"S{j}",s,b,0.1)
        c.D(f"clamp{j}",b,p,0.,0.025/(100*0.1*200),INF)
        c.D(f"transfer{j}",p,s,0.,0.025/(100*0.1*200),INF)
    c.I("J","sink",0,0.001/0.15)
    c.SW("draw","s3","sink",0.,INF,gate="draw")
    c.SW("bypass",0,"sink",0.,INF,gate="bypass")
    gates = {"H":[(0.1,0.125)],"B":[(0.6,0.625)],"Z":[(0.,0.1),(0.125,0.6),(0.625,1.)],
             "draw":[(0.30,0.45)],"bypass":[(0.,0.30),(0.45,1.)]}
    seed = {f"{kind}{j}":0.9*(2. if kind=="P" and j==1 else 4.)
            for kind in ("P","S") for j in range(1,4)}
    r = P.Simulator(c,1.,gates,steps=24).steady_state(x0=seed)
    return r.peak("v(s3)")["max"],r.integral("transfer3.i")


def freewheel(P):
    """KCL requires the antiparallel diode to carry 0.5 A. vL=0 preserves Li²/2."""
    c=P.Circuit()
    c.L("L","x",0,1.,i0=0.5)
    c.D("D",0,"x",0.,0.,INF)
    r=P.Simulator(c,1.).transient(0.6)
    return r.value("L.i","end"),r.stored_energy()


def rc_result(P, rail, bits):
    """For R=1, C=0.5 and initial rail drop d, i=d exp(-2t) and W=d²(1-exp(-4))/4."""
    c=P.Circuit()
    source = 0
    if rail:
        c.V("E","p",0,rail)
        source = "p"
    c.R("R",source,"x",1.)
    c.C("C","x",0,0.5,v0=rail-2.**-bits)
    return P.Simulator(c,1.,steps=17).transient(1.,nsamp=35)


def boundary(P):
    """In strict mode iL=.5-t before t=.5, then iL=t-.5. Both finite-duration
    configurations have a DC return. At the shared edge the current is continuous."""
    c = P.Circuit()
    c.V("E","p",0,1.)
    c.SW("Q","p","x",0.,INF,"g")
    c.L("L","x",0,1.,i0=.5)
    c.D("D",0,"x",1.,0.,INF)
    sim = P.Simulator(c,1.,{"g":[(.5,.8)]},reduce=False)
    # Establish the conducting branch independently before advancing across the clock.
    before = sim.transient(.49).value("L.i","end")
    if abs(before-.01) > 1e-11:
        return before,math.nan
    return before,sim.transient(.6).value("L.i","end")


def hidden_peak(P):
    """v''+v=0 with v(0)=0 and v'(0)=1 gives sin(t), extrema ±1 in one turn."""
    c=P.Circuit()
    c.C("C","x",0,1.)
    c.L("L","x",0,1.,i0=-1.)
    period=2*math.pi
    r=P.Simulator(c,period).transient(period,nsamp=1)
    lo,hi=r.extrema("C.v")
    return lo,hi


def retained(P):
    """An isolated 0.5 F capacitor at 2 V stores exactly 1 J in its recorded trajectory."""
    c=P.Circuit()
    c.C("C","x",0,0.5,v0=2.)
    r=P.Simulator(c,1.).transient(1.)
    c.set("C",2.)
    return r.stored_energy()


def tangent(P):
    """iL=1+cos(t) never reverses. The series conducting diode needs no state change."""
    c=P.Circuit()
    c.I("J",0,"x",1.)
    c.C("C","x",0,1.)
    c.L("L","x","y",1.,i0=2.)
    c.D("D","y",0,0.,0.,100.)
    r=P.Simulator(c,6.13,steps=5).transient(6.13,nsamp=31)
    return len(r.switching("D")),r.value("L.i","end")


def step_recovery(P):
    """A gate reversal drives -IR until q=0 at tau log(1+IF/IR), giving Qrr=IR*trr."""
    c=P.Circuit()
    c.V("E","p",0,3.)
    c.V("N",0,"m",1.)
    c.SW("H","p","s",0.,INF,"g1")
    c.SW("B","m","s",0.,INF,"g2")
    c.R("R","s","d",2.)
    c.D("D","d",0,0.25,0.1,100.,tau=.06,q0=.06*2.75/2.1)
    r=P.Simulator(c,1.,P.pwm(1.,.25),steps=32).transient(.8,nsamp=63)
    releases=[e for e in r.switching("D") if e["new"]==0]
    if len(releases)!=1:
        raise ValueError(f"{len(releases)} releases, terminal current {r.value('D.i','end'):.12g} A")
    return releases[0].get("Qrr",math.nan),releases[0].get("t_rr",math.nan)


def knee(P):
    """At a ±1 V turning point zero current immediately returns to the inner C=0.2 F arc.
    Q(v)=0.2v throughout this orbit. The maximum graph residual is exactly zero."""
    import numpy as np
    c=P.Circuit()
    table=[(-2.,-.65),(-1.,-.20),(1.,.20),(2.,.65)]
    c.CQ("C","x",0,table,v0=1.)
    c.L("L","x",0,.37)
    period=2*math.pi*math.sqrt(.37*.2)
    r=P.Simulator(c,period,steps=47).transient(2.125*period,nsamp=91)
    q=r.wave("C.q")[1]
    graph=max(abs(r.wave("C.v")[1]-np.interp(q,[-.65,-.2,.2,.65],[-2.,-1.,1.,2.])))
    return graph,r.value("C.q","end")


def opposite_clamp(P):
    """iL=-1 A forces Dn on and Dp off. x=-1 V, di/dt=3 A/s until i=0."""
    c=P.Circuit()
    c.V("E","s",0,2.)
    c.L("L","s","x",1.,i0=-1.)
    c.D("Dp","x",0,0.,0.,INF)
    c.D("Dn",0,"x",1.,0.,INF)
    r=P.Simulator(c,.1).transient(.1)
    return r.value("L.i","end"),r.value("Dn.i","end")


def witnesses():
    t=.06*math.log1p(2.75/1.25)
    yield Witness("pump-orbit","D01","crest V, top charge C",pump,values((11.7802217686,.001),(2e-8,1e-12)),values((4.50359962737e13,-272.),(2e4,.05)))
    yield Witness("freewheel-start","D02","current A, energy J",freewheel,values((.5,.125),(1e-12,1e-12)),values((0.,0.),(1e-14,1e-14)))
    for key,rail,bits,bad in (("D03",1.,32,-5.69593961595e-19),("D09",0.,40,2.0300756033849324e-25)):
        exact=-2.**(-2*bits)*math.expm1(-4)/4
        yield Witness("biased-loss" if rail else "small-gramian",key,"resistor work J",
                      lambda p,r=rail,b=bits:rc_result(p,r,b).energy("R"),values(exact,exact*1e-9),values(bad,abs(bad)*1e-10))
    yield Witness("hidden-extrema","D04/I","min V, max V",hidden_peak,values((-1.,1.),(1e-10,1e-10)),values((0.,0.),(1e-12,1e-12)))
    yield Witness("retained-energy","D05","recorded energy J",retained,values(1.,1e-12),values(4.,1e-12))
    current=1+math.cos(6.13)
    yield Witness("diode-touch","D06","transition count, endpoint A",tangent,
                  values((0.,current),(0.,1e-9)),values((2.,current),(0.,1e-9)))
    yield Witness("gate-recovery","D07","Qrr C, trr s",step_recovery,values((1.25/2.1*t,t),(1e-10,1e-10)),values((0.,0.),(0.,0.)))
    q=.2/math.sqrt(2)
    yield Witness("charge-knee","D08","max graph error V, endpoint charge C",knee,
                  values((0.,q),(1e-9,2e-10)),values((1.121e-8,q),(6e-11,2e-10)))
    yield Witness("opposite-clamp","D10","winding A, return A",opposite_clamp,values((-.7,.7),(1e-11,1e-11)),Error(("ConsistencyError",),("consistent diode","Dp")))
    charge = -.5*2.**-32*math.expm1(-2.)
    yield Witness("small-branch-charge","D11","branch charge C",lambda p:rc_result(p,1.,32).integral("R.i"),
                  values(charge,charge*1e-9),values(1.0066014688447922e-10,charge*1e-9))
    yield Witness("joint-clock-release","D12","pre-edge A, end A",boundary,values((.01,.1),(1e-11,1e-11)),
                  Error(("SingularConfigError",),("cut-set","switches on: -","diodes on: -","'x'")))
