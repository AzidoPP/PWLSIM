"""Storage mutation, recovery accounting, positive heat and algebraic terminal laws."""
import math
import numpy as np
from .model import Error, Witness, values


def recovery_restart(P):
    """qF=tau IF(1-exp(-hold/tau)), trr=tau log(1+qF/(tau IR)), Qrr=IR trr."""
    hold,tau,ir=400e-9,40e-9,1.3
    c=P.Circuit()
    c.D("D",0,"x",0.,0.,math.inf,tau=tau)
    c.C("C","x",0,2e-9)
    c.I("I","x",0,2.)
    s=P.Simulator(c,hold,steps=100,tol_event=1e-20)
    first=s.transient(hold)
    c.set("I",-ir)
    r=s.transient(hold+70e-9,t0=hold,x0=first.x1,key0=first.final_key,gv0=first.final_gv,
                  pending0=first.final_pending,suppress0=first.final_suppress)
    releases=[e for e in r.switching("D") if not e["new"]]
    if len(releases)!=1:
        raise ValueError(f"{len(releases)} recovery snaps, terminal charge {r.value('D.q','end'):.12g} C")
    e=releases[0]
    return (e["t"]-hold)*1e9,e.get("t_rr",math.nan)*1e9,e.get("Qrr",math.nan)*1e9


def cq_edit(P):
    """Positive incremental storage requires strictly increasing q(v). The rejected edit must
    leave the original 1 F slope at 1.5 V in place. Measure it as I/(j omega V)."""
    c=P.Circuit()
    c.CQ("C","x",0,[(0,0),(1,1),(2,2)])
    c.V("E","x",0,0.)
    rejected=0
    try:
        c.set("C",[(0,0),(1,1),(2,.5)])
    except (P.PWLError,ValueError):
        rejected=1
    r=P.ac_analysis(c,[1.],drive={"E":1.},bias={"C":1.5})
    return rejected,(r.i("C")[0]/(2j*math.pi)).real


def work_curve():
    v=np.array([0.,3.,4.,16.,40.])
    q=(np.interp(v,[0,4,16,40],[0,8,18,30])+np.interp(v,[0,3,40],[0,1,5]))*1e-9
    return v,q


def settled(P):
    """W_R=source work minus the change in both stored energies. At 36 V this is
    0.4 integral(v dq)+0.9*36*q(36). The largest possible RC time is <8 ns, so
    unresolved heat at 0.3 us is below the comparison allowance."""
    v,q=work_curve()
    c=P.Circuit()
    c.V("bus","b",0,36.)
    c.CQ("hi","b","x",list(zip(v,1.3*q)),v0=36.)
    c.CQ("lo","x",0,list(zip(v,.9*q)))
    c.R("on","b","x",1.5)
    s=P.Simulator(c,2e-6,steps=128,tol_event=1e-20)
    short=s.transient(.3e-6).energy("on")
    long=s.transient(1e-6).energy("on")
    return long,(long-short)*1e15


def floating_ac(P):
    """The only branch injects 1 A into node a. KCL has no solution at any voltage."""
    c=P.Circuit()
    c.I("I",0,"a",1.)
    v=P.ac_analysis(c,[1.],drive={"I":1.}).v("a")[0]
    return v.real,v.imag


def sensed_jump(P):
    """8 V drives 3 ohms through 1 or 9 ohms. Both midpoints must follow 6 V then 2 V.
    A 4±0.2 V Schmitt gate therefore gives mean 4 V on a 50% clock."""
    c=P.Circuit()
    c.V("E","p",0,8.)
    for n in ("a","b"):
        c.SW(n,"p",n,1.,9.,gate="g"+n)
        c.R("R"+n,n,0,3.)
    s=P.Simulator(c,1.,{"ga":[(0.,.5)],"gb":1})
    s.add_trigger("down","v(a)","gb",0,direction=-1,const=-3.8)
    s.add_trigger("up","v(a)","gb",1,direction=1,const=-4.2)
    r=s.transient(1.)
    return r.avg("v(b)"),len(r.switching("b"))


def witnesses():
    t=40*math.log1p(2*(-math.expm1(-10))/1.3)
    yield Witness("source-step-recovery","D07/H","snap ns, recorded trr ns, Qrr nC",recovery_restart,
                  values((t,t,1.3*t),(2e-6,2e-6,3e-6)),values((t,0.,0.),(2e-6,0.,0.)))
    yield Witness("invalid-charge-edit","H01","rejected flag, incremental F",cq_edit,
                  values((1.,1.),(0.,1e-12)),values((0.,-.5),(0.,1e-12)))
    v,q=work_curve()
    knots=np.array([0.,3.,4.,16.,36.])
    charge=np.interp(knots,v,q)
    exact=.4*np.sum(.5*(knots[:-1]+knots[1:])*np.diff(charge))+.9*36*charge[-1]
    yield Witness("settled-heat","H02","long heat J, added heat fJ",settled,
                  values((exact,0.),(1e-9*exact,.08)),values((exact,-4.892),(1e-14,.05)))
    yield Witness("floating-ac","I01","floating-node phasor V (real, imag)",floating_ac,
                  Error(("PWLError","SingularConfigError","InputError","FloatingCurrentError","ConsistencyError"),(),
                        r"float|singular|inconsistent|no return|cut.?set|unsatisf|unbalanced"),
                  values((1.,0.),(1e-12,1e-12)))
    yield Witness("sensed-clock-jump","I02","mean V, sensed transitions",sensed_jump,
                  values((4.,1.),(1e-11,0.)),values((6.,0.),(1e-11,0.)))
