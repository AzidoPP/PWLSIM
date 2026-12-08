"""Peer freewheel, charged-capacitor, delayed-guard and hard-edge reproductions."""
import math
import numpy as np
from scipy.linalg import expm
from .model import Error, Witness, values

INF=math.inf


def rl_transfer(P, boost=False, agent="A"):
    """For each interval i(t)=U/R+(i(0)-U/R)exp(-Rt/L). Sample both sides at the gate."""
    if agent=="A":
        vin,vo,l,r,period,edge = 1.,0.,1.,1.,1.,.5
    elif boost:
        vin,vo,l,r,period,edge = 9.,12.,.005,2.,.001,.00045
    else:
        vin,vo,l,r,period,edge = 12.,7.,.003,2.,.002,.0008
    c=P.Circuit()
    c.V("E","p",0,vin)
    out=0
    if vo:
        c.V("load","o",0,vo)
        out="o"
    if boost:
        c.L("L","p","r",l)
        c.R("R","r","x",r)
        c.SW("Q","x",0,0.,INF,"g")
        c.D("D","x",out,0.,0.,INF)
    else:
        c.SW("Q","p","x",0.,INF,"g")
        c.D("D",0,"x",0.,0.,INF)
        c.L("L","x","r",l)
        c.R("R","r",out,r)
    s=P.Simulator(c,period,{"g":[(0.,edge)]})
    before=s.transient(edge).value("L.i","end")
    # In the J cells stop before the freewheel current extinguishes.
    end=period if agent=="A" else edge+1e-5
    result=s.transient(end)
    switched=result.switching("D")
    changes=[event for event in switched if event["new"]]
    right=changes[0] if changes else {}
    return before,right.get("i_after",math.nan),right.get("t",math.nan),result.value("L.i","end")


def shared_time(P):
    """Both delayed writes move one transition: F'=1-(m1+m2)/m1=-.42/.58."""
    c=P.Circuit()
    period,delay,duty,l=10e-6,.35e-6,.42,18e-6
    c.V("Vg","g",0,12.)
    c.V("Vo","o",0,12*duty)
    c.L("L","s","o",l)
    c.SW("H","g","s",0.,INF,"hi")
    c.SW("Lo","s",0,0.,INF,"lo")
    s=P.Simulator(c,period,P.pwm(period,.94,hi="hi",lo="lo"),steps=48,tol_event=1e-18)
    for name,gate,bit in (("hoff","hi",0),("lon","lo",1)):
        s.add_trigger(name,"L.i",gate,bit,const=-7.,delay=delay)
    initial=7-12*(1-duty)/l*(duty*period-delay)
    return s.period_map([initial])[1][0,0]


def independent_guards(P):
    """Two uncoupled legs have independently variable trip times and diagonal J=-.375/.625 I."""
    c=P.Circuit()
    period,duty=8e-6,.375
    c.V("Vin","in",0,12.)
    c.V("Vo","o",0,12*duty)
    gates,guess={},{}
    for leg,l in (("a",16e-6),("b",24e-6)):
        c.L("L"+leg,leg,"o",l)
        c.SW("H"+leg,"in",leg,0.,INF,"h"+leg)
        c.SW("F"+leg,leg,0,0.,INF,"f"+leg)
        gates.update(P.pwm(period,.94,hi="h"+leg,lo="f"+leg))
        guess["L"+leg+".i"]=5-12*(1-duty)/l*(duty*period)
    s=P.Simulator(c,period,gates,steps=32,tol_event=period*1e-14)
    for leg in ("a","b"):
        for gate,bit in (("h",0),("f",1)):
            s.add_trigger(gate+leg,"L"+leg+".i",gate+leg,bit,const=-5.)
    orbit=s.steady_state(x0=guess,n_init=0,tol=1e-10)
    return tuple(s.period_map(orbit.x0,orbit.key_start)[1].ravel())


def boost_reference():
    """Independent KVL/KCL on [i,v,1]. Solve the two-interval affine fixed point."""
    l,cap,r,rd,t,d=22e-6,8e-6,2.4,2200.,10e-6,.38
    on=[[0,0,12/l],[0,-(1/r+1/rd)/cap,0],[0,0,0]]
    off=[[0,-1/l,12/l],[1/cap,-1/(r*cap),0],[0,0,0]]
    orbit=expm(np.array(off)*(1-d)*t)@expm(np.array(on)*d*t)
    return np.linalg.solve(np.eye(2)-orbit[:2,:2],orbit[:2,2])


def boost_record(P):
    """The capacitor must have the same nonzero voltage on both sides of a full CCM orbit."""
    c=P.Circuit()
    c.V("Vg","g",0,12.)
    c.L("L","g","s",22e-6)
    c.C("C","o",0,8e-6)
    c.R("Load","o",0,2.4)
    c.SW("S","s",0,0.,INF,"hi")
    c.D("Rect","s","o",0.,0.,2200.)
    t=10e-6
    s=P.Simulator(c,t,P.pwm(t,.38,hi="hi",lo=None),steps=40,tol_event=t*1e-14)
    orbit=s.steady_state(x0=boost_reference(),n_init=0,tol=1e-10)
    return orbit.value("C.v"),orbit.value("C.v","end"),orbit.info["residual"]


def restart_voltage(P):
    """At a hard boost turn-on the diode blocks and the charged output capacitor stays continuous."""
    t=10e-6
    c=P.Circuit()
    c.V("in","in",0,4.)
    c.C("C","out",0,5e-6,v0=8.)
    c.R("R","out",0,8.)
    c.L("L","in","sw",35e-6,i0=1.5)
    c.SW("S","sw",0,0.,1e6,"g")
    c.D("D","sw","out",0.,0.,1e6)
    s=P.Simulator(c,t,{"g":[(0.,.47*t)]})
    first=s.transient(t)
    tail=s.transient(1.05*t,t0=t,x0=first.x1,key0=first.final_key,gv0=first.final_gv,
                     pending0=first.final_pending,suppress0=first.final_suppress)
    return first.value("C.v","end"),tail.value("C.v")


def restart_reference():
    l,c,t=35e-6,5e-6,10e-6
    on=np.array([[0,0,4/l],[0,-(1/8+1e-6)/c,0],[0,0,0]])
    off=np.array([[0,-1/l,4/l],[1/c,-(1/8+1e-6)/c,0],[0,0,0]])
    return (expm(off*(.53*t))@expm(on*(.47*t))@[1.5,8.,1.])[1]


def near_clock(P,cut):
    """I/C=10 V/s crosses at phase .80000000001, independently of a nearby gate or restart."""
    t,h=.1,.8+1e-11
    c=P.Circuit()
    c.C("C","r",0,t)
    c.I("charge",0,"r",1.)
    c.V("source","bus",0,1.)
    c.SW("marker","bus","out",0.,INF,"g")
    c.R("load","out",0,1.)
    gates={"g":0} if cut else {"g":[(.8*t,.94*t)]}
    s=P.Simulator(c,t,gates,steps=40,tol_event=t*1e-13)
    s.add_trigger("trip","C.v","g",int(cut),const=-h,delay=0 if cut else .05*t)
    if cut:
        before=s.transient(.8*t)
        r=s.transient(t,t0=before.t1,x0=before.x1,key0=before.final_key,gv0=before.final_gv,
                      pending0=before.final_pending,suppress0=before.final_suppress)
    else:
        r=s.transient(t)
    trips=[ev["t"]/t for ev in r.events if ("trigger","trip") in ev["triggered"]]
    if len(trips) != 1:
        raise ValueError(f"trip phases {trips}, final capacitor voltage {r.value('C.v','end'):.12g} V")
    return trips[0]


def leakage_contact(P):
    """Pre-edge diode current is 87 µA. On either fixed diode state v'= (I-Gv+b)/C.
    The switched conductance increases, so v falls strictly past Vf once and then follows
    the reverse-resistance arc. No second switch or state re-entry is physically possible."""
    c=P.Circuit()
    vf,rd,rb,cap,source,leak=1.667,.001,2.4e9,.001,100.,87e-6
    initial=vf+rd*leak
    roff=initial/(source-leak)
    ron=initial/(source-leak+50.)
    c.C("C","x",0,cap,v0=initial)
    c.I("I",0,"x",source)
    c.D("D","x",0,vf,rd,rb)
    c.SW("Q","x",0,ron,roff,"g")
    edge=.5e-6
    s=P.Simulator(c,.001,{"g":[(edge,3e-5)]},steps=100)
    r=s.transient(1.1*edge)
    changes=r.switching("D")
    return r.value("C.v","end"),sum(e["new"]==0 for e in changes),sum(e["new"]==1 for e in changes)


def leakage_end():
    v=1.667+.001*87e-6
    ron=v/(100.-87e-6+50.)
    g=1/ron+1/.001
    eq=(100.+1.667/.001)/g
    crossing=.001/g*math.log1p((v-1.667)/(1.667-eq))
    goff=1/ron+1/2.4e9
    return 1.667+(1.667-100./goff)*math.expm1(-goff*(.05e-6-crossing)/.001)


def witnesses():
    for key,boost,who,up,down,l,edge,r in (
            ("freewheel-A",False,"A",1.,0.,1.,.5,1.),
            ("buck-cutset-J",False,"J",5.,-7.,.003,.0008,2.),
            ("boost-cutset-J",True,"J",9.,-3.,.005,.00045,2.)):
        i=-up/r*math.expm1(-r*edge/l)
        dt=.5 if who=="A" else 1e-5
        end=i+(i-down/r)*math.expm1(-r*dt/l)
        yield Witness(key,"D02/"+who,"pre-edge A, diode right limit A, gate time s, endpoint A",
                      lambda p,b=boost,a=who:rl_transfer(p,b,a),values((i,i,edge,end),(1e-10,1e-10,1e-12,1e-10)),
                      Error(("SingularConfigError",),("cut-set","requires a state jump"),time=(edge,1e-12)))
    yield Witness("shared-delay","E01","d i(T)/d i(0)",shared_time,values(-.42/.58,1e-9),values(1-2/.58,1e-8))
    yield Witness("independent-guards","E02","Jaa,Jab,Jba,Jbb",independent_guards,
                  values((-.6,0,0,-.6),(1e-9,)*4),values((-.6,0,-1.06666666667,1.),(1e-8,)*4))
    v=boost_reference()[1]
    yield Witness("boost-record","E03/D02","start V, end V, Newton residual",boost_record,
                  values((v,v,0.),(2e-8,2e-8,1e-10)),values((0.,10.02437527,0.),(1e-9,2e-7,1e-10)))
    v=restart_reference()
    yield Witness("charged-restart","D02/G","pre-edge V, restarted V",restart_voltage,
                  values((v,v),(2e-9,2e-9)),values((v,0.),(2e-9,1e-12)))
    for name,cut in (("clock-arming",False),("restart-arming",True)):
        yield Witness(name,"G01","threshold phase",lambda p,b=cut: near_clock(p,b),
                      values(.80000000001,2e-12),values(.800000016010017,2e-10))
    yield Witness("leakage-hard-edge","LL01","end V, release count, turn-on count",leakage_contact,
                  values((leakage_end(),1.,0.),(2e-9,0.,0.)),
                  Error(("ChatteringError",),("62 events at one instant","61 of them","diode on","'D'"),
                        time=(.5e-6,1e-12)))
