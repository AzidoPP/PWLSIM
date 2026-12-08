"""Actual SIMPLIS-FX transfer functions for the PWM buck and naturally sampled type-III loop."""
import math
import re

import numpy as np
import pwlsim as P
from pwlx import simplis_bridge as B

from .compare import save


def orbit_view(r):
    """Bind integrated read-only accessors on private benchmark copies for a tagged engine."""
    if hasattr(r,"piece_configuration"):
        return r
    from copy import copy
    view=copy(r); view.sim=copy(r.sim)
    view.piece_configuration=lambda p:r._algs[p.aid]
    view.output_coefficients=r._coef
    for name,old in [("configuration","_alg"),("source_vector","_u"),("gate_edges","_edge_list"),
                     ("gate_edges_at","_edges_at"),("pending_actions","_pend_list"),
                     ("suppressed_guards","_supp_ids"),("replay","_run"),("consistent_key","_resolve")]:
        setattr(view.sim,name,getattr(r.sim,old))
    view.sim.event_label=lambda code,element:(P._EV_NAMES[code],r.sim._ev_elname(code,element))
    return view


def _buck():
    from pwlx.smallsignal import Edge,Source,linearize
    T=1e-5; duty=.38
    c=P.Circuit("PWM buck")
    c.V("Vg","in",0,12.);c.SW("High","in","sw",.025,1e9,"hi")
    c.SW("Low","sw",0,.025,1e9,"lo");c.L("L","sw","out",22e-6)
    c.R("ESR","out","cap",.06);c.C("C","cap",0,8e-6)
    c.R("Load","out",0,2.4);c.I("Sink","out",0,0.)
    sim=P.Simulator(c,T,P.pwm(T,duty,hi="hi",lo="lo"),steps=48)
    orbit=orbit_view(sim.steady_state())
    return orbit,linearize(orbit,{"duty":Edge(duty,T),"line":Source("Vg"),"load":Source("Sink")},{"out":"v(out)"})


def _closed_comparator(deck,sim):
    # A clock mask blocks the reset ramp's return crossing. The nominal comparator
    # transitions before the mask falls at .8T, as does its infinitesimal perturbation.
    node=max(deck.node_num.values())+1
    ramp=deck.node_num["r"]
    trig=sim.triggers[0]
    lines=[]; ctrl=node
    constant=-trig.const_user
    lines.append(f"Vthreshold {ctrl} 0 DC {constant:.17g}")
    for key,value in trig.expr.items():
        if key=="Ramp.v":continue
        new=ctrl+1
        name=key.rsplit(".",1)[0]
        if key.endswith(".i"):
            lines.append(f"Hsense{new} {new} {ctrl} {deck.dev[name]} {-value:.17g}")
        else:
            e=sim.ckt[name]
            lines.append(f"Esense{new} {new} {ctrl} {deck.node_num[e.n1]} {deck.node_num[e.n2]} {-value:.17g}")
        ctrl=new
    comp,mask,high,low=range(ctrl+1,ctrl+5)
    lines.extend([f"!DCOMP {comp} 0 {ctrl} {ramp} XCOMP IC=1",
                  ".MODEL XCOMP COMP HYSTWD=1e-9 DELAY=0 VOL=0 VOH=5 RIN=1e12 ROUT=1",
                  f"Vmask {mask} 0 PUL V1=0 V2=5 FREQ={1/sim.T:.15g} DRATIO=.8 DELAY=0 OFF_UNTIL_DELAY=NO",
                  f"!Dmask {high} 0 {comp} {mask} XAND IC=1",
                  ".MODEL XAND AND2 TH=2.5 HYSTWD=.1 LOGIC=POS DELAY=0 VOL=0 VOH=5 RIN=1e12 ROUT=1",
                  f"!Dlow {low} 0 {high} XINV IC=0",
                  ".MODEL XINV INV TH=2.5 HYSTWD=.1 DELAY=0 VOL=0 VOH=5 RIN=1e12 ROUT=1"])
    text=deck.text
    for name,control in [("High",high),("Low",low)]:
        text,n=re.subn(r"(?m)^("+re.escape(deck.dev[name])+r" \d+ \d+) \d+ 0 ",rf"\g<1> {control} 0 ",text)
        if n!=1:raise ValueError("closed-loop power switch missing")
    deck.text=text.replace(".END\n","\n".join(lines)+"\n.END\n")


def _fx(orbit,exe,folder,port,closed,level):
    sim=orbit.sim;T=sim.T
    mod=None if closed else B.PWM(T,.38,hi="hi",lo="lo",hyst=1e-9)
    inp={"duty":"duty","line":"Vg","series":"Vs"}.get(port,"Vs" if closed else "duty")
    d=B.export(sim.ckt,T,sim.gates if closed else {},analysis="ac",modulator=mod,
               x0=orbit.state("start"),project=False,ac_input=inp,
               pop=dict(convergence=(1e-10,1e-12)[level]),ac=dict(f1=50.,f2=.5/T,n=4),
               npt=(1001,4001)[level])
    if closed:_closed_comparator(d,sim)
    if port in ("load","shunt"):
        src=d.ctrl[inp]["source"]
        d.text,n=re.subn(r"(?m)^("+re.escape(src)+r" \d+ \d+) AC .*$",r"\1 DC 0",d.text)
        if n!=1:raise ValueError("voltage excitation missing")
        which="sense" if port=="shunt" else "out"
        d.text=d.text.replace(".END\n",f"Iinject 0 {d.node_num[which]} AC 1 0\n.END\n")
    run=B.run(d,folder,exe=str(exe),timeout=100)
    ac=run.ac
    result={"out":ac("v(out)")}
    if closed:
        result.update(sense=ac("v(sense)"),plant=ac("Vs.i"),
                      arm=-(ac("Int.i")+ac("Rf0.i")+ac("Rf1.i")))
    return ac.f,result,run.dbg["pop_iterations"]


def reference(f,closed,harmonics=16000):
    """Passive KCL and an independent Fourier sideband sum for natural PWM feedback."""
    s=2j*np.pi*np.asarray(f);T=1e-5;D=.38;V=12.
    if not closed:
        ron,roff=.025,1e9
        series=s*22e-6+ron*roff/(ron+roff)
        shunt=1/(1/2.4+1/(.06+1/(s*8e-6)))
        plant=shunt/(series+shunt)
        return {"duty":V*(roff-ron)/(roff+ron)*plant,
                "line":(D*roff+(1-D)*ron)/(ron+roff)*plant,"Zout":series*plant}
    def cell(z):
        comp=900/z
        yi=1/(200*z)
        for zero,pole in zip((3500.,6000.),(18000.,35000.)):
            comp*= (1+z/(2*np.pi*zero))/(1+z/(2*np.pi*pole))
            yi+=z/(z+2*np.pi*pole)/1e5
        plant=1/(1+z*22e-6*(1/2.4+z*8e-6/(1+z*.06*8e-6)))
        zo=z*22e-6*plant
        return plant/(1+zo*yi),comp,zo/(1+zo*yi)
    k=np.arange(-harmonics,harmonics+1); nz=k!=0
    sk=2j*np.pi*k/T; phase=np.exp(2j*np.pi*k*D)
    pulse=D*np.sinc(k*D)*np.exp(-1j*np.pi*k*D)
    lp,cp,_=cell(sk[nz]); ripple=V*lp*cp*(phase[nz]-1)
    result={key:[] for key in ("loop","Zout","line")}
    for z in s:
        plant,comp,zo=cell(z)
        p,c,_=cell(z+sk)
        loop=V*plant*comp/(1+sum(ripple+V*p[nz]*c[nz]))
        dg=-sum(p*c*pulse*phase)/(V*plant*comp*(1+1/loop))
        result["loop"].append(loop);result["Zout"].append(zo/(1+loop))
        result["line"].append(plant*(D+V*dg))
    return {n:np.asarray(v) for n,v in result.items()}


PLECS_CLOSED=""   # plecs_fx.closed_type3 models the type-III loop


def run_frequency(exe,folder,selected=(),plecs=None):
    from pwlx.smallsignal.examples.buck_loop import buck_loop,probes
    from pwlx.smallsignal import Source,linearize
    summaries=[]; rows=[];spectra=[]
    for closed in (False,True):
        family="closed-type-III" if closed else "open-PWM"
        if selected and family not in selected:continue
        folder.mkdir(parents=True,exist_ok=True)
        s=dict(group="smallsignal",case=family,engine="",ngspice="N/A requested SIMPLIS-FX",simplis="",
               plecs="" if plecs is None else plecs if isinstance(plecs,str) else "")
        summaries.append(s)
        try:
            if closed:
                sim,outputs=buck_loop("III")
                orbit=orbit_view(sim.steady_state())
                model=linearize(orbit,{n:Source(k) for n,k in [("series","Vs"),("shunt","Ip"),
                                ("line","Vg"),("load","Sink")]},outputs)
            else:
                orbit,model=_buck()
            s["engine"]="ok"
            if closed and plecs is not None and not isinstance(plecs,str):
                from .plecs_fx import closed_type3,FREQS
                try:
                    rows.extend(closed_type3(plecs,folder/"plecs_closed",orbit,model,reference,probes))
                    s["plecs"]="ok"; s["plecs_refinement"]=f"{len(FREQS)} coherent frequencies x 4 injections"
                except Exception as exc:
                    s["plecs"]=f"{type(exc).__name__}: {exc}"
            if not closed and plecs is not None and not isinstance(plecs,str):
                from .plecs_fx import open_pwm,FREQS
                try:
                    rows.extend(open_pwm(plecs,folder/"plecs_open",orbit,model,reference))
                    s["plecs"]="ok"; s["plecs_refinement"]=f"{len(FREQS)} coherent frequencies x 3 ports"
                except Exception as exc:
                    s["plecs"]=f"{type(exc).__name__}: {exc}"
            if not exe:
                s["simplis"]="SKIP executable absent";continue
            history=[]
            for level in (0,1):
                ports=("series","shunt","load","line") if closed else ("duty","line","load")
                runs={}
                for port in ports:
                    f,runs[port],nit=_fx(orbit,exe,folder/(family+port+str(level)),port,closed,level)
                    s[f"pop_{port}"]=nit
                results={"line":runs["line"]["out"],"Zout":runs["load"]["out"]}
                output="output" if closed else "out"
                pred={"line":model.transfer("line",output,f),"Zout":-model.transfer("load",output,f)}
                if closed:
                    vr=-runs["series"]["out"];vd=runs["series"]["sense"]
                    ir=runs["shunt"]["plant"];ii=runs["shunt"]["arm"]
                    results["loop"]=(vr*ir-vd*ii)/(vr*ii+ir*vd+2*vd*ii)
                    pred["loop"]=model.loop_gain(probes(),f)
                else:
                    results["duty"]=runs["duty"]["out"]
                    pred["duty"]=model.transfer("duty",output,f)
                history.append(results)
            s["simplis"]="ok"
            oracle=reference(f,closed)
            coarse=reference(f,closed,8000)
            for label,external in results.items():
                for j,hz in enumerate(f):
                    em=pred[label][j];ex=external[j];scale=max(abs(ex),1e-30)
                    err=abs(em-ex)/scale
                    selferr=abs(ex-history[0][label][j])/scale
                    db=20*np.log10(abs(em/ex));phase=np.angle(em/ex,deg=True)
                    ref=oracle[label][j];trunc=abs(ref-coarse[label][j])/scale
                    modelerr=abs(em-ref)/scale; fxerr=abs(ex-ref)/scale
                    spectra.append(dict(case=family,port=label,hz=hz,engine_db=20*np.log10(abs(em)),
                                        fx_db=20*np.log10(abs(ex)),engine_deg=np.angle(em,deg=True),
                                        fx_deg=np.angle(ex,deg=True),delta_db=db,delta_deg=phase,self_rel=selferr,
                                        oracle=ref,engine_oracle=modelerr,fx_oracle=fxerr,oracle_truncation=trunc))
                    rows.append(dict(group="smallsignal",case=family,signal=label,quantity="transfer",
                                tool="simplis",engine=str(em),external=str(ex),scale=scale,
                                abs_error=abs(em-ex),relative=err,self_delta=selferr,bar=selferr+1e-6,
                                theory=str(ref),theory_engine=modelerr,theory_ext=fxerr,
                                reference_status="measured",
                                verdict="within" if err<=selferr+1e-6 else
                                "within-FX-spec" if abs(db)<=.5 and abs(phase)<=1 else "above",hz=hz))
        except Exception as exc:
            s["simplis" if s["engine"] else "engine"]=f"{type(exc).__name__}: {exc}"
        print(family,s,flush=True)
    save(folder/"spectrum.csv",spectra)
    return summaries,rows
