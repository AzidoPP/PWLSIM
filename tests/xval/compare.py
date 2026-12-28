"""Convergence experiments, period settling and metric verdicts."""
import csv
import math
from dataclasses import replace

import numpy as np
import pwlx.netlist as N
from pwlx import simplis_bridge as B

from .metrics import delta,engine_metrics,event_comparison,from_table,phase_mesh,read_names
from .probes import readouts
from . import solvers

# element kinds whose law has breakpoints (switches, diodes, logic cards, PWL charge curves): a deck with one runs
# ngspice on the switching tolerance ladder (solvers.ngspice, active=True); a PWL charge curve's breakpoints are
# events like a diode's (the engine's event list names them), and ngspice's charge form steps through each as a
# derivative jump
PIECEWISE_KINDS=("s","w","d","a","cq")
# SIMPLIS writes r_on = 0 as r_min (it needs RON > 0), lowered by this factor per level from the bridge's 1e-6 ohm: the
# floor's drop r_min i against the smallest voltage it sits next to (a 1.6e-4 V slew clamp: 4.7e-3 of the follower's
# output at 1e-6 ohm, 4.7e-5 at 1e-8, 6e-7 at 1e-10) is measured by the ladder; SIMPLIS solves r_off / r_min ranges of
# 1e26 (r_min 1e-14 ohm against r_max 1e12 ohm) without a change of the printed digits
SIMPLIS_FLOOR_STEP=100.
# What a tool's value can be trusted to beyond its refinement change, relative to the signal's scale: SIMPLIS its
# seven printed digits, PLECS its finest RelTol, ngspice the print / round-off resolution of its raw plot or, where
# larger, the relative tolerance of its error control at the finest level (tool_bar reltol)
TOOL_ALLOWANCE={"simplis":1e-6,"plecs":1e-12,"ngspice":3e-11}


def tool_bar(tool,change,scale,tail=0.,reltol=0.):
    """error bar of a tool's value from its refinement ladder: twice the last refinement change plus what the tool
    can be trusted to (TOOL_ALLOWANCE or its finest relative tolerance, whichever is larger, and the measured settling
    residual tail), both relative to the signal's scale"""
    return 2*change+(max(TOOL_ALLOWANCE.get(tool,TOOL_ALLOWANCE["ngspice"]),reltol)+tail)*scale


def simplis_floor(level):
    return B.R_MIN_DEFAULT/SIMPLIS_FLOOR_STEP**level


def restart(deck,table):
    updated=[]
    for e in deck.elements:
        signal=e.name+(".v" if e.kind=="c" else ".i")
        if e.kind in ("c","l") and signal in table.y:
            val=table.y[signal][-1]
            e=replace(e,params=tuple((dict(e.params)|{"ic":float(val)}).items()))
        updated.append(e)
    return replace(deck,elements=tuple(updated))


def ac_bundle(deck,writer,solver,exe,folder,probes,**options):
    """Independent one-frequency jobs preserve arbitrary LIST order and multiplicity."""
    freqs=[]; columns={p.name:[] for p in probes}
    for j,(f,text) in enumerate(N.write_frequency_decks(deck,writer)):
        tab=solver(exe,folder/str(j),text,probes,**options)
        index=np.argmin(abs(tab.t-f))
        if abs(tab.t[index]/f-1)>1e-9:raise ValueError("external single-frequency point missing")
        freqs.append(f)
        for n,values in columns.items():values.append(tab.y[n][index])
    return solvers.Table(np.array(freqs),{n:np.array(v) for n,v in columns.items()},tab.detail)


def observe(case,exe,tool,folder,names):
    d=(case.ng_deck if tool=="ngspice" else None) or case.external or case.deck
    ac=d.analysis.kind=="ac"; steady=d.analysis.kind=="steady"
    T=(d.period if steady else d.analysis.values[0]) if not ac else 1.
    exported,probes=readouts(d,names)
    if case.tag=="D01":
        from pwlx.netlist.deck import Device
        from .probes import Probe
        sense=next(p.channel for p in probes if p.name=="transfer3.i")
        filtered="xvmean"
        exported=replace(exported,elements=(*exported.elements,
            Device(d.pos,"g","Gmean",("0",filtered,sense,"0"),(1.,)),
            Device(d.pos,"r","Rmean",(filtered,"0"),(1.,)),
            Device(d.pos,"c","Cmean",(filtered,"0"),(T,))))
        probes.append(Probe("Cmean.v",filtered))
    prior=None
    cycles=16 if steady else 1
    steps=case.points
    history=[]
    backup=None
    if ac:
        levels=2
    elif tool=="simplis":
        levels=4
    else:
        levels=(8 if case.name=="psfb-rectifier" else 7 if case.group=="periodic" else
                6 if case.name.startswith(("peak-","bridge-filter","llc-above","class-e-")) else 5)
    for level in range(levels):
        sub=folder/(tool+str(level))
        total=0; block=None; tail=0.
        if case.external or (case.ng_deck and tool=="ngspice"):
            original={e.name:e for e in case.deck.elements}
            ds=[]
            for e in exported.elements:
                if case.name=="class-e-exact-q8" and e.kind=="s":
                    e=replace(e,params=tuple((dict(e.params)|{"ron":.001/2**level}).items()))
                if e.kind=="d" and e.name in original and dict(original[e.name].params)["ron"]==0:
                    e=replace(e,params=tuple((dict(e.params)|{"ron":max(1e-6,2e-6/2**level)}).items()))
                if case.tag=="D01" and tool=="ngspice" and e.form=="pulse":
                    lo,hi,td,_,_,width,Tp=next(v.values for v in d.elements if v.name==e.name)
                    edge=2e-5*Tp/2**level
                    e=replace(e,values=(lo,hi,td-edge/2,edge,edge,width-edge,Tp))
                if case.ng_deck and tool=="ngspice" and e.form=="pulse":
                    lo,hi,td,_,_,width,Tp=next(v.values for v in d.elements if v.name==e.name)
                    edge=2e-5*Tp/2**level
                    e=replace(e,values=(lo,hi,max(0.,td-edge/2),edge,edge,width-edge,Tp))
                ds.append(e)
            exported=replace(exported,elements=tuple(ds))
        if tool=="ngspice":
            while True:
                total+=cycles
                start=(cycles-3)*T if steady else 0.
                end=cycles*T
                target=exported
                try:
                    text=N.write_ngspice(target,tran_stop=end if steady else None,clock_edge_fraction=2e-5/2**level)
                except N.ExportError:
                    if not ac or d.analysis.mode!="list":raise
                    table=ac_bundle(target,N.write_ngspice,solvers.ngspice,exe,sub,probes,level=level)
                    break
                if case.transform:text=case.transform(text,tool)
                options=dict(step=None if ac else min(d.period or T,T)/steps,end=end,start=start,level=level,
                             active=any(e.kind in PIECEWISE_KINDS for e in d.elements))
                dest=sub/str(total)
                try:
                    table=solvers.ngspice(exe,dest,text,probes,**options)
                except (ValueError,TimeoutError) as first_failure:
                    try:
                        table=solvers.ngspice(exe,dest/"trap",text,probes,method="trap",**options)
                    except ValueError as second_failure:
                        if backup is None:
                            if prior is None:raise
                            return prior,{k:math.nan for k in prior.values},history,math.inf,(
                                f"refinement stopped without a second curve: {second_failure}"),prior_tail
                        obs,change,hist,st,detail,settle=backup
                        return obs,change,hist,st,f"refinement stopped: {second_failure}",settle
                    table.detail="trapezoidal retry: "+str(first_failure)
                if not steady:
                    break
                phases=phase_mesh(T,case.deck)[::8]
                settles=[]; last={}
                for n in names:
                    if n!=case.probe and n not in [e.name+s for e in d.elements for s in
                        ((".i",) if e.kind=="l" else (".v",) if e.kind in ("c","cq") else ())]:
                        continue
                    waves=[np.interp(phases+(cycles-k)*T,table.t,table.y[n]) for k in (3,2,1)]
                    scale=max(np.max(np.abs(waves)),1e-12)
                    settles.extend(delta(i,j)/scale for i,j in zip(waves,waves[1:]))
                    last[n]=waves[-1]
                    if block is not None:settles.append(delta(block[n],waves[-1])/scale)
                exported=restart(exported,table)
                closure=max(settles,default=0.)
                if block is not None and closure <= 2e-5:
                    tail=closure
                    break
                block=last
                if total>=(256 if case.tag=="D01" else 2048):
                    tail=closure
                    break
            start=(cycles-1)*T if steady else 0.
        else:
            options=dict(npt=2001*2**level,conv=1e-10 if level==0 else 1e-12)
            try:
                text=N.write_simplis(exported,r_min=simplis_floor(level))
            except N.ExportError:
                if not ac or d.analysis.mode!="list":raise
                table=ac_bundle(exported,N.write_simplis,solvers.simplis,exe,sub,probes,**options)
            else:
                if case.transform:text=case.transform(text,tool)
                table=solvers.simplis(exe,sub,text,probes,**options)
                grid=table
                if not steady and not ac:
                    table,exact,fast=simplis_exact(case,exe,sub,exported,probes,table,options["npt"],T,level)
            start=0.
        current=from_table(d,table,names,T,start,case.deck)
        if tool=="simplis" and not steady and not ac:
            # an extremum between output points is located by SIMPLIS itself (solvers.locate_extrema)
            scales={n:max(current.scales.get(n,0.),1e-30) for n in grid.y}
            for k,v in solvers.locate_extrema(exe,sub/"extrema",text,probes,grid,options["npt"],start,start+T,
                                              scales).items():
                if k in current.values:
                    current.values[k]=max(current.values[k],v) if k[1]=="max" else min(current.values[k],v)
        if tool=="simplis" and not steady and not ac:
            # samples whose trapezoid misses the exact integral do not resolve the waveform either
            loose=fast|{n for (n,q),v in exact.items()
                        if abs(current.values[n,q]-v)>3e-6*max(current.scales[n],1e-30)}
            current.values.update(exact)
            for n in loose:
                for q in ("avg","rms","max","min"):
                    if (n,q) not in exact:
                        current.values.pop((n,q),None)
            if loose:
                table.detail=(f"{table.detail}; not resolved by the output samples (a transient faster than the "
                              f"output step), no rms / extrema: {', '.join(sorted(loose))}")
        if case.tag=="D01":
            # R=1, C=T: integrate input = T*delta(Vfilter) + integral(Vfilter).
            current.values["transfer3.i","avg"]=current.values["Cmean.v","avg"]+(
                table.y["Cmean.v"][-1]-np.interp(start,table.t,table.y["Cmean.v"]))
            current.values={k:v for k,v in current.values.items() if k[0]!="Cmean.v"}
        if case.tag=="D07":
            edge=.25
            ids=np.where((table.t>edge+.001)&(table.y["D.i"]>-.30))[0]
            if len(ids)==0:raise ValueError("diode release missing")
            j=ids[0]; release=(table.t[j]+table.t[j-1])/2
            t=table.t[(table.t>edge+1e-9)&(table.t<release)]
            v=np.interp(t,table.t,table.y["D.i"])
            current.values["D.i","trr"]=release-edge
            current.values["D.i","Qrr"]=-np.trapz(np.r_[v[0],v,v[-1]],np.r_[edge,t,release])
        history.append(f"{steps if tool=='ngspice' else 2001*2**level}/{total if steady and tool=='ngspice' else 1}")
        if prior is not None:
            changes={k:delta(v,prior.values[k]) for k,v in current.values.items() if k in prior.values}
            current.values={k:v for k,v in current.values.items() if k in changes}
            if ac:
                current.refinement = {k: abs(v-prior.values[k]) for k,v in current.values.items()}
            else:
                resolution=2*T/(2001*2**level if tool=="simplis" else steps)
                eq,timing,_,_=event_comparison(current.events,prior.events,T,resolution)
                current.event_bar=resolution/T+(timing if eq else math.inf)
            # Test refinement on measured states and principal output. Instantaneous
            # commutation probes are evaluated separately with event-time brackets.
            required={case.probe,*[e.name+(".i" if e.kind=="l" else ".q" if e.kind=="cq" else ".v")
                                    for e in d.elements if e.kind in ("l","c","cq")]}
            state_names={e.name+(".i" if e.kind=="l" else ".v" if e.kind=="c" else ".q")
                         for e in d.elements if e.kind in ("l","c","cq") or e.kind=="d" and "tau" in dict(e.params)}
            stable=max((v/max(current.scales[n],1e-18) for (n,q),v in changes.items() if n in required
                        and (q!="end" or n in state_names or (n,q) in case.theory)),default=0.)
            backup=current,changes,list(history),stable,table.detail,tail
            # SIMPLIS: no quantity and no event group (a crossing between two of its output points) moves
            si_stable=all(v<=3e-6*max(current.scales[n],1e-30) for (n,q),v in changes.items()
                          if q not in ("trr","Qrr","end")) and (ac or eq)
            if ac or (tool=="simplis" and si_stable) or (tool=="ngspice" and stable<=3e-5 and tail<=2e-5) or level==levels-1:
                return current,changes,history,stable,table.detail,tail
        prior=current; prior_tail=tail; steps*=2
        if steady and tool=="ngspice":cycles=8
    raise AssertionError("refinement requires two runs")


def simplis_exact(case,exe,sub,exported,probes,table,npt,T,level=0):
    """SIMPLIS transient values that do not rest on its uniform output grid.  SIMPLIS evaluates its
    piecewise-linear solution at any requested instant from the states at its switching instants (Reference Manual
    8.5-8.6) and solves a linear measurement network exactly: (1) a run whose uniform points are the comparison
    phases (PSP_START / PSP_END), so the waveform is compared at SIMPLIS's own values, not interpolated; (2) a run
    with the integrators of probes.integrators: the exact average of each linear readout over the run.  Returns
    (grid table with the phase samples merged in, {(readout, 'avg'): exact value}, readouts with a transient faster
    than the output step after a switching instant: their rms, extrema and other integrals are not resolved by the
    samples)."""
    from .probes import integrators

    def deck_text(deck):
        text=N.write_simplis(deck,r_min=simplis_floor(level))
        return case.transform(text,"simplis") if case.transform else text
    phases=phase_mesh(T,case.deck)
    phase=solvers.simplis(exe,sub/"phases",deck_text(exported),probes,npt=len(phases),window=(phases[0],phases[-1]))
    measured,extended,reads=integrators(exported,probes,T)
    ends=solvers.simplis(exe,sub/"averages",deck_text(measured),extended,npt=2)
    exact={(n,"avg"):float(ends.y[col][-1]) for n,col in reads.items()}
    return solvers.merge([table,phase]),exact,solvers.unresolved(table,npt)


def _save_waves(path,values):
    """Full-precision copy of every metric (waves and phasors included) for the cross-tool judge."""
    np.savez_compressed(path,**{f"{n}|{q}":np.asarray(v) for (n,q),v in values.items()})


def tool_settings(tool,case,iters,notes):
    """Solver, tolerances, threshold and the r_on used for an ideal (r_on=0) diode, as run."""
    if tool=="plecs":
        return notes
    level=len(iters)-1
    d=(case.ng_deck if tool=="ngspice" else None) or case.external or case.deck
    ideal=[e.name for e in case.deck.elements if e.kind=="d" and dict(e.params).get("ron")==0]
    ron=f"ideal diode ron={max(1e-6,2e-6/2**level):g}" if ideal and (case.external or case.ng_deck) else "no ideal diode"
    if tool=="ngspice":
        active=any(e.kind in PIECEWISE_KINDS for e in d.elements)
        rel=solvers.ngspice_reltol(level,active)
        method="trap retry" if notes.startswith("trapezoidal retry") else "gear2"
        return f"ngspice {method} reltol={rel:g} abstol={rel*1e-6:g} vntol={rel*.01:g} grid={iters[-1]}; {ron}"
    pts=2001*2**level
    # SIMPLIS reads the fixture's diode resistance only for an external deck (observe); otherwise r_min stands for ron=0
    ron=f"ideal diode ron={max(1e-6,2e-6/2**level):g}" if ideal and case.external else (
        "ideal diode ron=r_min" if ideal else "no ideal diode")
    return f"SIMPLIS POP conv={1e-10 if level==0 else 1e-12:g} npt={pts} r_min={simplis_floor(level):g}; {ron}"


def compact(value):
    a=np.atleast_1d(value)
    if np.iscomplexobj(a):
        return "|".join(f"{v.real:.12g}{v.imag:+.12g}j" for v in a)
    return "|".join(f"{v:.12g}" for v in a) if len(a)<=12 else f"maxabs={max(abs(a)):.12g}"


def recorded_checks(case, eng):
    """Independent scalar reference values and measured bars for routes without a closed form."""
    from pathlib import Path
    from .crosscheck import TOOLS, EPS, read
    from .metrics import three_way_verdict

    rows = []
    for r in read(Path(__file__).parents[1] / "elements" / "baseline" / "crosscheck.csv"):
        if (r["group"], r["case"]) != (case.group, case.name):
            continue
        key = r["signal"], r["quantity"]
        if key[1] not in ("avg", "min", "max", "rms", "end"):
            continue
        scale = float(r["scale"])
        refs = {t: (float(r[t]), float(r[t+"_bar"]) * scale)
                for t in TOOLS if r[t] and r[t+"_bar"]}
        if len(refs) < 2:
            continue
        value = eng.values[key]
        result = three_way_verdict(value, refs, floor=max(EPS[t] for t in refs)*scale)
        rows.append(dict(group=case.group, case=case.name, signal=key[0], quantity=key[1],
                         engine=compact(value), reference=result["refs_used"], abs_error=result["d_E"],
                         d_ref=result["d_ref"], verdict=result["band"]))
    return rows


def theory_checks(case, eng):
    """Compare every independent reference, including probes absent from external tool outputs."""
    rows = []
    if not eng.values:
        raise ValueError("empty engine measurements")
    for key, value in eng.values.items():
        if not np.size(value) or not np.all(np.isfinite(value)):
            raise ValueError(f"empty or nonfinite measurement {key}")
    for (name, metric), expected in case.theory.items():
        actual = np.asarray(eng.values[name, metric])
        ref = np.asarray(expected)
        if actual.shape != ref.shape or not np.all(np.isfinite(ref)):
            raise ValueError(f"invalid reference or shape for {name}/{metric}: {ref.shape} vs {actual.shape}")
        # DC cancellation and zero extrema use the scale of the signal over the window.
        scale = np.abs(ref) if metric == "phasor" else np.max(np.abs(ref))
        if metric not in ("phasor", "Qrr", "trr"):
            scale = max(scale, eng.scales[name])
        error = np.abs(actual - ref)
        passed = np.all(error <= case.theory_rtol * scale)
        rows.append(dict(group=case.group, case=case.name, signal=name, quantity=metric,
                         engine=compact(actual), theory=compact(ref), abs_error=float(np.max(error)),
                         rtol=case.theory_rtol, verdict="within" if passed else "above"))
    return rows


def compare(case,tools,folder,engine_tag="engine"):
    """engine_tag != "engine": a second engine route (precision='full'); its values go to <tag>_values.npz and
    its status to summary[<tag>], so the primary engine record is untouched when run directories are merged."""
    folder.mkdir(parents=True,exist_ok=True)
    d=case.deck; ac=d.analysis.kind=="ac"
    span=(1. if ac else d.period if d.analysis.kind=="steady" else d.analysis.values[0])
    names=list(case.names or dict.fromkeys([*read_names(d,case.probe),*case.extra]))
    summary=dict(group=case.group,case=case.name,triage=case.tag,span=span,engine="",ngspice="",simplis="")
    rows=[]; refs={}; checks=[]
    try:
        res=case.native() if case.native else N.simulate(d,nsamp=384)
        eng=engine_metrics(d,res,names,span,case.readouts); summary["engine"]="ok"
        if not getattr(res,"info",{}).get("complementarity",{}).get("ok",True):
            summary["engine"]="invalid-orbit"
        if case.tag=="D07":
            release=next(e for e in res.switching("D") if not e["new"])
            eng.values["D.i","Qrr"]=release["Qrr"];eng.values["D.i","trr"]=release["t_rr"]
        checks=theory_checks(case, eng)
        if not case.theory and engine_tag != "engine":
            checks=recorded_checks(case, eng)
            if not checks:
                raise ValueError("no independent references for engine route")
        failed=[f"{r['signal']}/{r['quantity']}" for r in checks if r["verdict"] not in ("within", "IN", "NEAR")]
        if failed:
            summary["engine"]="reference mismatch: "+", ".join(failed)
    except Exception as exc:
        eng=None; summary["engine"]=f"{type(exc).__name__}: {exc}"
    if eng:
        _save_waves(folder/f"{engine_tag}_values.npz",eng.values)
    if case.theory and engine_tag=="engine":
        _save_waves(folder/"theory_values.npz",case.theory)
    if eng and not ac:
        summary[engine_tag+"_raw_events"]=str(eng.events)
    if engine_tag!="engine":
        summary[engine_tag]=summary.pop("engine")
        return summary,checks
    for tool,exe in tools.items():
        if exe is None:
            summary[tool]="SKIP executable absent"; continue
        if isinstance(exe,str):
            summary[tool]=exe; continue
        try:
            if tool=="plecs":
                from . import plecs
                obs,diffs,iters,selferr,notes,tail=plecs.observe(case,exe,folder,names)
            else:
                obs,diffs,iters,selferr,notes,tail=observe(case,exe,tool,folder,names)
            summary[tool]="ok"; summary[tool+"_refinement"]=",".join(iters)
            summary[tool+"_self"]=selferr; summary[tool+"_notes"]=notes
            summary[tool+"_settling"]=tail
            if tool in ("ngspice","plecs") and (selferr>3e-5 or tail>2e-5 or notes.startswith("refinement stopped")):
                summary[tool]="uncertified"
            settings=tool_settings(tool,case,iters,notes)
            summary[tool+"_settings"]=settings
            refs[tool]=obs
            _save_waves(folder/f"{tool}_values.npz",obs.values)
            dn=(case.ng_deck if tool=="ngspice" else None) or case.external or case.deck
            reltol=solvers.ngspice_reltol(len(iters)-1,any(e.kind in PIECEWISE_KINDS for e in dn.elements)) \
                if tool=="ngspice" else 0.
            if ac:
                bars = {k: tool_bar(tool,obs.refinement[k],abs(v),tail,reltol) for k,v in obs.values.items()}
                _save_waves(folder/f"{tool}_bars_values.npz",bars)
            for k,v in obs.values.items():
                name,metric=k
                scale=max(obs.scales[name],1e-30)
                if metric in ("trr","Qrr"):scale=max(float(abs(v)),1e-30)
                if metric=="end" and not ((name,metric) in case.theory or name in
                    {e.name+(".i" if e.kind=="l" else ".v" if e.kind=="c" else ".q")
                     for e in d.elements if e.kind in ("l","c","cq") or e.kind=="d" and "tau" in dict(e.params)}):
                    continue
                bar=float(np.max(bars[k])) if ac else tool_bar(tool,diffs[k],scale,tail,reltol)
                err=delta(v,eng.values[k]) if eng else math.nan
                ref=case.theory.get(k)
                uncertified=tool in ("ngspice","plecs") and (diffs[k]/scale>3e-5 or tail>2e-5 or
                                                notes.startswith("refinement stopped"))
                rows.append(dict(group=case.group,case=case.name,signal=name,quantity=metric,tool=tool,
                              engine=compact(eng.values[k]) if eng else "",external=compact(v),
                              theory=compact(ref) if ref is not None else "",scale=scale,abs_error=err,
                              relative=err/scale,self_delta=diffs[k]/scale,bar=bar/scale,
                              reference_status="uncertified" if uncertified else "measured",
                              theory_ext=delta(ref,v)/scale if ref is not None else "",
                              theory_engine=delta(ref,eng.values[k])/scale if ref is not None and eng else "",
                              verdict="engine-error" if not eng else "unresolved" if uncertified else
                                      "within" if err<=bar else "above",settings=settings))
                if metric in ("wave","phasor"):
                    anchor=eng.values[k] if eng else ref
                    if anchor is not None:
                        j=int(np.argmax(abs(np.asarray(v)-anchor)))
                        from pwlx.netlist.grids import grid
                        axis=phase_mesh(span,d) if metric=="wave" else grid(d.analysis.mode,d.analysis.values,d.analysis.pos)
                        rows[-1].update(worst_coordinate=float(axis[j]),external_at_worst=compact(v[j]),
                                        anchor_at_worst=compact(np.broadcast_to(anchor,np.shape(v))[j]))
            if not ac and (obs.events or (eng and eng.events) or any(e.kind in ("d","s","w","cq") for e in d.elements)):
                resolution=2*span/int(iters[-1].split("/")[0])
                ok,err,left,right=event_comparison(eng.events if eng else [],obs.events,span,resolution)
                summary[tool+"_events"]=("same" if ok else "different") if eng else "engine-error"
                summary[tool+"_event_time"]=err; summary[tool+"_event_trace"]=right
                summary[tool+"_event_bar"]=obs.event_bar
                summary[tool+"_engine_trace"]=left
        except Exception as exc:
            summary[tool]=f"{type(exc).__name__}: {exc}"
    if "simplis" in refs and "ngspice" in refs:
        for row in rows:
            k=row["signal"],row["quantity"]
            if k in refs["simplis"].values and k in refs["ngspice"].values:
                row["external_difference"]=delta(refs["simplis"].values[k],refs["ngspice"].values[k])/row["scale"]
    return summary,rows


def save(path,rows):
    if rows:
        with path.open("w",newline="",encoding="utf-8") as f:
            wr=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
            wr.writeheader();wr.writerows(rows)
