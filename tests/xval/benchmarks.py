"""Physical benchmarks with published F-suite parameters and independent equations."""
import math
from dataclasses import replace

import numpy as np
import pwlsim as P
import pwlx.netlist as N

from .cases import Case,as_time_deck
from .metrics import phase_mesh


def limit_diodes(deck,ron=1e-6):
    ds=[]
    for d in deck.elements:
        if d.kind=="d" and dict(d.params)["ron"]==0:
            p=dict(d.params);p["ron"]=ron
            d=replace(d,params=tuple(p.items()))
        ds.append(d)
    return replace(deck,elements=tuple(ds))


def analytics():
    from pwlx.analytic import class_e,rectification
    from pwlx.analytic.converters import OperatingPoint,ccm_intervals,ccm_simulator
    from pwlx.analytic.reference import fixed_point,interval_moments
    from pwlx.analytic.llc_orbits import two_mode_orbit
    from tests.analytic.resonant import bipolar_drive,rectifier_rails
    for bits,rail,tag in [(8,1.,""),(32,1.,"D03"),(40,0.,"D09")]:
        dv=2.**-bits
        c=P.Circuit();c.V("E","p","0",rail);c.R("R","p","x",1.);c.C("C","x","0",.5,v0=rail-dv)
        sim=P.Simulator(c,1.,steps=17)
        th={("R.i","rms"):dv*math.sqrt(-math.expm1(-4)/4),("R.i","avg"):-dv*math.expm1(-2)/2,
            ("R.i","wave"):dv*np.exp(-2*phase_mesh(1.))}
        yield Case("analytic",("biased" if rail else "grounded")+f"-rc-drop-2pow-{bits}",
                   as_time_deck(sim,"tran"),"R.i",th,lambda s=sim:s.transient(1.,nsamp=35),tag=tag)
    for nsamp,label in [(12,"peak-stroboscopic"),(61,"peak-resolved")]:
        c=P.Circuit();c.L("L","x",0,1.,i0=math.sin(math.pi/3));c.C("C","x",0,1.,v0=math.cos(math.pi/3))
        T=24*math.pi; sim=P.Simulator(c,T)
        th={("C.v","max"):1.,("C.v","min"):-1.,("C.v","rms"):1/math.sqrt(2)}
        yield Case("analytic",label,as_time_deck(sim,"tran"),"C.v",th,
                   lambda s=sim,n=nsamp:s.transient(s.T,nsamp=n),tag="D04" if nsamp==12 else "",points=4096)
    for kind in ("buck","boost"):
        p=OperatingPoint(winding_r=.09,switch_r=.073,diode_r=.051,drop=.43,esr=.19)
        sim=ccm_simulator(kind,p); arcs,outputs=ccm_intervals(kind,p)
        x,_=fixed_point(arcs);mean=0.
        for (A,b,dt),obs in zip(arcs,outputs):
            first,_=interval_moments(A,b,dt,x);mean+=float(obs["load.v"]@first)/p.period
            from pwlx.analytic.reference import affine_map
            M,k=affine_map(A,b,dt);x=M@x+k
        yield Case("analytic",kind+"-ccm-lossy",as_time_deck(sim,"steady"),"load.v",
                   {("load.v","avg"):mean,("L.i","end"):x[0],("C.v","end"):x[1]},
                   lambda s=sim:s.steady_state(tol=1e-12,origin=0,nsamp=71,max_iter=20,max_transient=60),tag="D02")
    amplitude,load,cap=1.4,5.,.3
    _,_,fraction=rectification.sine_angles(True,load,cap)
    init=amplitude*fraction
    sim=rectification.rectifier_simulator(True,.005,load,cap,amplitude,init)
    d=as_time_deck(sim,"tran")
    _,out,_=rectification.rectifier_wave(phase_mesh(sim.T),True,.005,load,cap,amplitude,init)
    yield Case("analytic","bridge-filter-rc-1.5",d,"Co.v",{("Co.v","wave"):out},external=limit_diodes(d))
    values=class_e.finite_q_design(8.); x,edge=class_e.ideal_orbit(values)
    sim=class_e.circuit(values,0.,x); t=phase_mesh(sim.T)
    wave=np.zeros_like(t);mask=t<math.pi
    wave[mask]=class_e.ideal_interval(values,True,x,t[mask])[2]
    d=as_time_deck(sim,"tran")
    ext=replace(d,elements=tuple(replace(e,params=tuple((dict(e.params)|{"ron":.001}).items()))
                if e.kind=="s" else e for e in d.elements))
    yield Case("analytic","class-e-exact-q8",d,"shunt.v",
               {("shunt.v","wave"):wave,("rf.i","end"):x[0]},external=ext)
    c=P.Circuit();c.L("L","x",0,1.,i0=.5);c.D("D",0,"x",0.,0.,math.inf)
    sim=P.Simulator(c,1.,reduce=True);d=as_time_deck(sim,"tran",.6)
    yield Case("analytic","ideal-freewheel-two-element-reduced",d,"L.i",{("L.i","end"):.5,("D.i","end"):.5},
               lambda s=sim:s.transient(.6),external=limit_diodes(d),tag="D02")
    init,clamp,dt,advance=two_mode_orbit("NP",(.3,2.1),2.,.32,.08,1.4)
    T=2*sum(dt);c=P.Circuit();g=bipolar_drive(c,2.,T)
    c.L("Lr","in","a",.32,i0=init[1]);c.C("Cr","a","p1",.08,v0=init[0]);c.L("Lm","p1",0,1.4,i0=init[2])
    c.XF("X",[("p1",0,1.),("sec",0,1.25)]);rectifier_rails(c,"sec",1.25*clamp)
    sim=P.Simulator(c,T,g,steps=56,reduce=True);d=as_time_deck(sim,"tran")
    yield Case("analytic","llc-above-np",d,"Cr.v",{("Cr.v","end"):init[0],("Lr.i","end"):init[1]},
               lambda s=sim:s.transient(s.T,nsamp=137),external=limit_diodes(d),tag="D10")
    yield recovery("analytic")
    c=P.Circuit(); c.I("J",0,"x",1.);c.C("C","x",0,1.);c.L("L","x","y",1.,i0=2.)
    c.D("D","y",0,0.,0.,100.);s=P.Simulator(c,6.13,steps=5)
    d=as_time_deck(s,"tran")
    yield Case("analytic","grazing-diode-touch",d,"L.i",
               {("L.i","min"):0.,("L.i","wave"):1+np.cos(phase_mesh(6.13))},
               lambda sim=s:sim.transient(6.13,nsamp=31),external=limit_diodes(d),tag="D06")
    from pwlx.analytic.nonlinear_storage import discharge_arcs,storage_wave
    table=[(-2.,-.65),(-1.,-.2),(1.,.2),(2.,.65)]
    arcs=discharge_arcs(table,.37,1.);T=2*arcs[-1].stop
    c=P.Circuit();c.CQ("C","x",0,table,v0=1.);c.L("L","x",0,.37)
    s=P.Simulator(c,T,steps=47);stop=2.125*T
    voltage,current,charge=storage_wave(table,arcs,phase_mesh(stop))
    yield Case("analytic","nonlinear-lc-turn-at-knee",as_time_deck(s,"tran",stop),"C.v",
               {("C.v","wave"):voltage,("L.i","wave"):current},lambda sim=s:sim.transient(stop,nsamp=91),tag="D08")
    from pwlx.analytic.charge_domain import pump_levels
    expected,crest=pump_levels(3,200.)
    s=rectification.multiplier(3,2.,.1,.001,"early",source_ratio=200.)
    seed={f"{k}{j}":.9*(2. if k=="P" and j==1 else 4.) for k in ("P","S") for j in (1,2,3)}
    pump=as_time_deck(s,"steady")
    # Exact port reduction: the ideal clocked source selector sets the rail
    # independently of current. The switched sink draws a rectangular current.
    from pwlx.netlist.deck import Device
    els=[Device(pump.pos,"v","pos","rail mid".split(),(0.,2.,.1,0.,0.,.025,1.),form="pulse"),
         Device(pump.pos,"v","neg",("mid","0"),(0.,-2.,.6,0.,0.,.025,1.),form="pulse"),
         Device(pump.pos,"i","draw_pulse",("s3","0"),(0.,.001/.15,.3,0.,0.,.15,1.),form="pulse")]
    for e in pump.elements:
        if e.kind in ("c","r","d"):
            if e.name in seed:e=replace(e,params=(("ic",seed[e.name]),))
            els.append(e)
    ext=replace(pump,elements=tuple(els),gates={})
    common=("v(s3)","Cdrive.v",*[f"{k}{j}.v" for k in ("P","S") for j in (1,2,3)],"transfer3.i","transfer3.v")
    yield Case("analytic","multiplier-charge-domain-ratio-200",pump,"v(s3)",
               {("v(s3)","max"):sum(crest[3:6]),("transfer3.i","avg"):.001},
               lambda:s.steady_state(x0=seed,origin=0,tol=1e-10,nsamp=160,max_iter=40,max_transient=60),
               external=ext,tag="D01",names=common)


def recovery(group):
    tau=.06;pos=2.75/2.1;neg=1.25/2.1
    c=P.Circuit();c.V("E","p",0,3.);c.V("N",0,"m",1.)
    for name,n,gate in [("H","p","g1"),("B","m","g2")]:c.SW(name,n,"s",0.,math.inf,gate)
    c.R("R","s","d",2.);c.D("D","d",0,.25,.1,100.,tau=tau,q0=tau*pos)
    s=P.Simulator(c,1.,P.pwm(1.,.25),steps=32)
    tr=tau*math.log1p(pos/neg)
    return Case(group,"diode-rectangular-recovery",as_time_deck(s,"tran",.8),"D.q",
                {("D.i","Qrr"):neg*tr,("D.i","trr"):tr,("D.q","end"):0.},
                lambda:s.transient(.8,nsamp=63),tag="D07")


def periodic():
    from pwlx.analytic.converters import OperatingPoint,ccm_simulator
    for kind,load,L in [("buck",3.,47e-6),("boost",14.,56e-6),("buck",120.,12e-6)]:
        p=OperatingPoint(voltage=12.,period=10e-6,duty=.4,inductance=L,capacitance=10e-6,
                         load=load,winding_r=.08,switch_r=.04,diode_r=.08,drop=.32,esr=.03)
        s=ccm_simulator(kind,p,reverse_r=1e7)
        yield Case("periodic",kind+("-dcm-light" if load==120 else "-ccm"),as_time_deck(s,"steady"),"load.v")
    T=10e-6;c=P.Circuit("phase shifted bridge")
    c.V("Vin","bus",0,24.)
    for j in ("a","b"):
        c.SW(j+"h","bus",j,.04,1e7,j+"h");c.SW(j+"l",j,0,.04,1e7,j+"l")
    c.R("cu","a","pp",.22);c.L("Lp","pp","b",100e-6)
    for i in ("1","2"):
        c.L("Ls"+i,"sx"+i,0,25e-6)
        c.R("cu"+i,"sx"+i,"sec"+i,.09)
        c.D("D"+i,"sec"+i,"sw",.3,.035,1e7)
    c.K("mag",["Lp","Ls1","Ls2"],np.array([[100.,49.5,-49.5],[49.5,25.,-24.6],[-49.5,-24.6,25.]])*1e-6)
    c.L("Lo","sw","out",47e-6);c.C("Co","out",0,8e-6);c.R("load","out",0,6.)
    s=P.Simulator(c,T,P.fullbridge(T,shift=.18*T,names=("ah","al","bh","bl")))
    d=as_time_deck(s,"steady")
    from pwlx.netlist.deck import Device
    els=[e for e in d.elements if e.kind not in ("s","v")]
    # iLo = -(iLs1+iLs2). Refer the output choke's flux to the
    # secondary windings to eliminate an index-two inductor cut-set.
    # All terminal/load currents and diode voltage drops are preserved.
    for j,e in enumerate(els):
        if e.kind=="k":
            matrix=np.asarray(e.values).reshape(3,3).copy()
            matrix[1:,1:]+=47e-6
            els[j]=replace(e,values=tuple(matrix.flat))
        if e.name=="Lo":
            els[j]=replace(e,kind="v",form="dc",values=(0.,),params=())
    # A complementary resistive leg has constant Thevenin resistance. Its
    # open-circuit levels and phase follow directly from the two conductances.
    for leg in ("a","b"):
        (on,off),=d.gates[leg+"h"]
        low=24*.04/(1e7+.04);high=24-low
        on=on%T; off=off%T
        if on==0 or on>off:
            low,high=high,low
            start=off
        else:
            start=on
        els.extend([Device(d.pos,"v","pwm"+leg,(leg+"drive","0"),
                          (low,high,start,0.,0.,.5*T,T),form="pulse"),
                    Device(d.pos,"r","leg"+leg,(leg+"drive",leg),(.04*1e7/(1e7+.04),))])
    ext=replace(d,elements=tuple(els),gates={})
    from .metrics import read_names
    from .psfb_reference import half_orbit
    theory=half_orbit(3e-10)
    yield Case("periodic","psfb-rectifier",d,"load.v",theory,ng_deck=ext,
               theory_rtol=1e-7,  # half_orbit accepts this residual of the independent ODE solve
               names=tuple(n for n in read_names(d,"load.v") if n.split(".")[0] not in ("ah","al","bh","bl")))
    # Zero-leakage reference. The grounded centre tap and winding copper
    # resistance give a capacitor-input rectifier with explicit charging paths.
    c=P.Circuit("capacitor-input phase-shifted full bridge")
    c.V("bus","bus",0,24.)
    for j in ("a","b"):
        c.SW(j+"h","bus",j,.06,1e6,j+"h");c.SW(j+"l",j,0,.06,1e6,j+"l")
    c.XF("T", [("a","b",1.),("s1",0,.5),(0,"s2",.5)])
    for j in ("1","2"):
        c.R("w"+j,"s"+j,"d"+j,.45);c.D("d"+j,"d"+j,"out",.40,.12,2e6)
    c.C("Co","out",0,4.7e-6);c.R("load","out",0,6.)
    s=P.Simulator(c,T,P.fullbridge(T,shift=.18*T,names=("ah","al","bh","bl")))
    yield Case("periodic","psfb-capacitor-input",as_time_deck(s,"steady"),"load.v")
    c=P.Circuit("LLC half bridge")
    c.V("Vin","bus",0,24.);c.SW("hi","bus","sw",.05,1e7,"hi");c.SW("lo","sw",0,.05,1e7,"lo")
    c.L("Lr","sw","r",14e-6);c.R("cu","r","c",.2);c.C("Cr","c","p",180e-9)
    c.L("Lm","p",0,75e-6);c.XF("X",[("p",0,1.),("sec",0,1.),(0,"sec2",1.)])
    for n in ["sec","sec2"]: c.D("D"+n,n,"out",.35,.06,1e7)
    c.C("Co","out",0,4.7e-6);c.R("load","out",0,12.)
    s=P.Simulator(c,T,P.pwm(T,.5,hi="hi",lo="lo"))
    yield Case("periodic","llc-halfbridge",as_time_deck(s,"steady"),"load.v")
    from pwlx.analytic.class_e import finite_q_design
    R,L,C,Csh=finite_q_design(8.)
    # Frequency and impedance scaling preserve Q and the finite-Q turn-on conditions.
    Z=10.;w=2*math.pi/T
    c=P.Circuit("class E");c.I("feed",0,"drain",.4);c.C("Csh","drain",0,Csh/(w*Z))
    c.SW("Q","drain",0,.05,1e7,"g");c.L("L","drain","a",L*Z/w);c.R("load","a","b",R*Z)
    c.C("Cs","b",0,C/(w*Z));s=P.Simulator(c,T,{"g":[(.5*T,T)]})
    yield Case("periodic","class-e-single-switch",as_time_deck(s,"steady"),"load.v")


def devices():
    c=P.Circuit();c.I("drive",0,"x",.02)
    c.CQ("Cq","x",0,[(-1.,-3e-6),(0.,0.),(.5,1e-6),(2.,2e-6)],v0=-.5)
    s=P.Simulator(c,150e-6);d=as_time_deck(s,"tran")
    yield Case("device","charge-capacitor",d,"Cq.v",{("Cq.v","end"):1.25})
    yield recovery("device")
    from pwlx.devices.magnetics import FluxCurve,add_saturating_inductor
    import re
    curve=FluxCurve(np.array([0.,1.,3.]),np.array([0.,.001,.0014]))
    c=P.Circuit();c.V("drive","x",0,1.)
    winding=add_saturating_inductor(c,"coil","x","0",curve)
    s=P.Simulator(c,.0013,winding.controls.initial)
    winding.controls.attach(s)
    physical=P.Circuit("saturating winding");physical.V("drive","x",0,1.);physical.L("coil","x",0,.001)
    d=as_time_deck(P.Simulator(physical,.0013),"tran")
    def saturate(text,tool):
        rule=r"(?im)^l(?:_)?coil\s+(\S+)\s+(\S+)\s+[^\n]+"
        def stamp(m):
            a,b=m[1],m[2]
            if tool=="simplis":
                pts=" ".join(f"X{j}={i:.12g} Y{j}={q:.12g}" for j,(i,q) in enumerate(zip(curve.current,curve.linkage)))
                return f"!Lcoil {a} {b} Mflux IC=0\n.MODEL Mflux PWLL NSEG={len(curve.current)-1} {pts}"
            xy=",".join(f"{q:.12g},{i:.12g}" for q,i in zip(curve.linkage,curve.current))
            return f"Gflux 0 flux {a} {b} 1\nCflux flux 0 1 IC=0\nBcoil {a} {b} I=pwl(v(flux),{xy})"
        out,n=re.subn(rule,stamp,text)
        if n!=1:raise ValueError("saturable winding target stamp missing")
        return out
    # PLECS: native saturable inductor with the same odd flux(i) table (positive branch with the origin).
    saturate.plecs={"coil":("SatInductor",{"I":"["+" ".join(f"{i:.17g}" for i in curve.current)+"]",
                                           "Phi":"["+" ".join(f"{q:.17g}" for q in curve.linkage)+"]","i_init":"0"})}
    t=phase_mesh(s.T);i=np.where(t<=.001,t/.001,1+(t-.001)/.0002)
    theory={("coil.i","end"):2.5,("coil.i","wave"):i,("coil.i","max"):2.5,
            ("coil.i","avg"):(.001/2+.0003*1.75)/s.T,
            ("coil.i","rms"):math.sqrt((.001+.0003*(1+2.5+2.5**2))/(3*s.T))}
    yield Case("device","saturating-inductor",d,"coil.i",theory,
               lambda:s.transient(s.T),transform=saturate, theory_rtol=P.constants.TOL_EVENT_REL)
