"""Publish per-run measurements and distributions from two completed runner directories."""
import argparse
import csv
import json
from collections import defaultdict, Counter
import math
from pathlib import Path
import statistics


def read(p):
    with p.open(encoding="utf-8",newline="") as f:return list(csv.DictReader(f))


def write(p,rows):
    with p.open("w",newline="",encoding="utf-8") as f:
        wr=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator="\n")
        wr.writeheader();wr.writerows(rows)


def num(x):
    try:return float(x)
    except (TypeError,ValueError):return math.nan


def fmt(x):
    x=num(x)
    return f"{x:.4g}" if math.isfinite(x) else "—"


def median_worst(a):
    v=[num(x) for x in a if math.isfinite(num(x))]
    return f"{fmt(statistics.median(v))} / {fmt(max(v))}" if v else "—"


def cell(x):
    return str(x).replace("|"," / ").replace("\n"," ")


def table(lines,head,rows):
    lines.extend(["","| "+" | ".join(head)+" |","|"+"|".join("---" for _ in head)+"|"])
    for row in rows:lines.append("| "+" | ".join(cell(v) for v in row)+" |")
    lines.append("")


def classification(r,c,peer):
    """Distinguish a known physical defect from the ability of a particular reference to decide it."""
    tag=c["triage"];q=r["quantity"];sig=r["signal"]
    if tag=="D01":return "D01","Engine violates capacitor charge balance and the charge-domain crest ceiling."
    if c["engine"] not in ("ok","invalid-orbit"):
        return tag or "OPEN","Engine returned an exception. Compare the external values and analytic target."
    if tag=="D02" and c["case"].startswith("ideal-freewheel"):
        return "D02","An ideal return path sustains 0.5 A by flux continuity."
    if tag=="D03" and sig=="R.i" and q=="rms":
        return "D03","Positive exponential squared-current integral. SIMPLIS resolves the nonzero RMS."
    if tag=="D04" and q in ("min","max"):
        return "D04","The LC solution has unit sinusoidal amplitude. Native peak candidates alias."
    if tag=="D07" and q in ("Qrr","trr"):
        return "D07","Charge-control solution and measured reverse current resolve a nonzero recovery interval."
    if tag in ("D06","D08","D09"):
        return tag,"Compare against the independent ideal-limit law. Check reference resolution before attributing a small discrepancy."
    if c["case"]=="psfb-rectifier" and sig in ("D1.v","D2.v") and q=="rms":
        return "PSFB-RMS","Independent eliminated-coordinate KCL and refined winding-current reduction expose a quadratic-moment discrepancy."
    if r["group"]=="smallsignal":
        return "FX","Independent baseband or sideband calculation; compare repeated FX results and the vendor accuracy envelope."
    if r["reference_status"]=="uncertified":
        return "NREF","Reference refinement or settling did not meet the target for this quantity."
    if r["group"]=="analytic" and c["case"] in ("bridge-filter-rc-1.5","class-e-exact-q8","llc-above-np"):
        return "LIMIT","Finite-resistance approximation to an ideal piecewise branch; compare the analytic orbit and refinement."
    a=num(r.get("theory_engine"));b=num(r.get("theory_ext"));bar=num(r.get("bar"))
    if a<=bar and a<b:
        return ("SREF" if r["tool"]=="simplis" else "NREF"),"Analytic target supports the engine at the reported scale."
    if peer and peer["verdict"]=="within" and peer.get("reference_status")!="uncertified":
        return ("SREF" if r["tool"]=="simplis" else "NREF"),"The other external solver agrees with the engine inside its own bar."
    return "OPEN","The measured bars do not uniquely assign the difference. The signed values and reproduction are retained."


def publish(tagged,merged,out,tagged_rechecks=None,merged_rechecks=None):
    out.mkdir(parents=True,exist_ok=True);(out/"findings").mkdir(exist_ok=True)
    cases=[]; metrics=[];spectra=[];f_replays=[];env={}
    for engine,path in (("I",tagged),("M",merged)):
        env[engine]=read(path/"environment.csv")[0]
        for filename,dest in [("cases.csv",cases),("metrics.csv",metrics),("smallsignal/spectrum.csv",spectra)]:
            primary=read(path/filename)
            rechecks=tagged_rechecks if engine=="I" else merged_rechecks
            if rechecks and (rechecks/filename).is_file():
                revised=read(rechecks/filename)
                keys={(r["group"],r["case"]) for r in revised}
                primary=[r for r in primary if (r["group"],r["case"]) not in keys]+revised
                primary.sort(key=lambda r:(r["group"],r["case"]))
            if filename=="cases.csv":
                for case in primary:
                    parent=path/case["group"]/case["case"]
                    if rechecks and (rechecks/case["group"]/case["case"]).is_dir():
                        parent=rechecks/case["group"]/case["case"]
                    manifests=sorted(parent.glob("simplis*/run.json"))
                    if manifests:
                        report=json.loads(manifests[-1].read_text(encoding="utf-8"))
                        pop=report.get("pop") or {}
                        case.update(simplis_actual_pop=pop.get("pop_convergence"),
                                    simplis_required_pop=pop.get("pop_required"),
                                    simplis_iterations=pop.get("pop_iterations"),
                                    simplis_deck_sha256=report["sha256"])
            dest.extend(dict(library=engine,**r) for r in primary)
        if (path/"analytic_replay.csv").is_file():
            f_replays.extend(dict(library=engine,**r) for r in read(path/"analytic_replay.csv"))
    lookup={(c["library"],c["group"],c["case"]):c for c in cases}
    bykey={(r["library"],r["group"],r["case"],r["signal"],r["quantity"],r.get("hz",""),r["tool"]):r for r in metrics}
    def opposite(r):
        return bykey.get((r["library"],r["group"],r["case"],r["signal"],r["quantity"],r.get("hz",""),
                           "simplis" if r["tool"]=="ngspice" else "ngspice"))
    evidence=[]
    def evidence_row(c,fid,typ,tool,signal,quantity,why,dev="",bar=""):
        return dict(library=c["library"],group=c["group"],case=c["case"],finding=fid,kind=typ,tool=tool,
                    signal=signal,quantity=quantity,relative=dev,bar=bar,reason=why,
                    replay=f"{fid} --group {c['group']} --case {c['case']}")
    kinds={"D01":"engine defect","D02":"engine defect","D03":"engine defect","D04":"engine defect",
           "D06":"ideal/model limit","D07":"engine defect","D08":"external resolution","D09":"external resolution",
           "D10":"engine defect","NREF":"external resolution","SREF":"external resolution","FX":"external resolution",
           "LIMIT":"model difference","EDGE":"event observability","OPEN":"unresolved",
           "PSFB-RMS":"engine defect"}
    for r in metrics:
        c=lookup[r["library"],r["group"],r["case"]]
        if r["quantity"]=="trr":r["unit"]="s"
        elif r["quantity"]=="Qrr" or r["signal"].endswith(".q"):r["unit"]="C"
        elif r["quantity"]=="transfer":r["unit"]={"Zout":"ohm","duty":"V/duty","line":"V/V","loop":"1"}[r["signal"]]
        else:r["unit"]="A" if r["signal"].endswith(".i") else "V"
        if r["verdict"]!="within" or c["engine"]=="invalid-orbit":
            fid,why=classification(r,c,opposite(r))
            r["finding"]=fid
            evidence.append(evidence_row(c,fid,kinds[fid],r["tool"],r["signal"],r["quantity"],why,r["relative"],r["bar"]))
            evidence[-1]["hz"]=r.get("hz","")
        else:r["finding"]=""
    for c in cases:
        for t in ("ngspice","simplis"):
            status=c[t]
            if status not in ("ok","uncertified") and not status.startswith(("N/A","SKIP")):
                evidence.append(evidence_row(c,"NREF" if t=="ngspice" else "SREF","solver failure",t,"","solve",status))
            if c.get(t+"_events")=="different" or num(c.get(t+"_event_time"))>num(c.get(t+"_event_bar")):
                fid=c["triage"] or "EDGE"
                evidence.append(evidence_row(c,fid,"engine defect" if fid=="D06" else kinds.get(fid,"event observability"),t,"contacts","itinerary",
                                             c.get(t+"_event_trace",""),c.get(t+"_event_time",""),c.get(t+"_event_bar","")))
    write(out/"measurements.csv",metrics); write(out/"case_results.csv",cases)
    write(out/"spectrum.csv",spectra);write(out/"findings/evidence.csv",evidence)
    if f_replays:write(out/"findings/analytic_replay.csv",f_replays)
    line=["# External cross-validation results","",f"The tagged engine was tested from I ({env['I'].get('commit','')[:12]}). "
          f"The integrated engine was tested at M commit **{env['M'].get('commit','unknown')}**. "
          "Both used the proposed writers. The integrated library was exported from Git into I's scratch directory before execution.",
          "",f"External executables reported **{env['I']['ngspice_version']}** and **SIMPLIS 8.40 Rel-20.40.0**. "
          "All measurements are from real batch executions. [Method and reproducible commands](README.md) · "
          "[Individual quantities](measurements.csv) · [Case status and event sequences](case_results.csv) · "
          "[Frequency spectra](spectrum.csv) · [Finding index and reproducers](findings/README.md).","",
          "**The strongest disagreement is physical.** The engine's charge-pump crest is 4.5036e13 V. "
          "The independent charge-domain solution gives 11.78022177 V and SIMPLIS gives 11.78022 V. The tagged and integrated runs "
          "show the same failure. A separate four-element reduction gives 0.4868799 V RMS against an analytical 0.49999995 V; "
          "both external solvers support the analytical value.","",
          "## Coverage"]
    groups=("corpus","analytic","periodic","smallsignal","device","writer")
    tools=("ngspice","simplis")
    cov=[]
    for en in ("I","M"):
        for g in groups:
            cc=[c for c in cases if c["library"]==en and c["group"]==g]
            def count(tool):
                a=Counter(c[tool] for c in cc)
                return f"{a['ok']} / {a['uncertified']} / {sum(v for k,v in a.items() if k not in ('ok','uncertified') and not k.startswith(('N/A','SKIP')))}"
            cov.append([en,g,len(cc),sum(c["engine"]=="ok" for c in cc),count("ngspice"),count("simplis")])
    table(line,["Library","Class","Cases","Engine returned without exception/failed audit","ngspice ready / limited / failed","SIMPLIS ready / limited / failed"],cov)
    line.append("The small-signal class requests SIMPLIS-FX only. An ngspice limited row retains the best measured values and its self-disagreement. "
                "A ready case may still have a poorly resolved individual device peak; the CSV marks each quantity separately.")
    line+=["","## Agreement counts","","Counts below are quantity comparisons per library. A time waveform contributes one matched-time maximum, "
           "and each complex transfer frequency contributes one comparison. An independently confirmed defect can produce many failing quantities "
           "in one circuit. The finding count is therefore separate from the observation count."]
    counts=[]
    for en in ("I","M"):
        for g in groups:
            for t in tools:
                vals=Counter(r["verdict"] for r in metrics if (r["library"],r["group"],r["tool"])==(en,g,t))
                if vals:
                    counts.append([en,g,t,*[vals[k] for k in ("within","within-FX-spec","above","unresolved","engine-error")]])
    table(line,["Library","Class","Tool","Inside empirical bar","Inside FX envelope only","Above bar","Uncertified","Engine exception"],counts)
    line+=["","## Deviation distributions","","Each cell gives **median / worst** across comparable circuit/signal rows. "
           "Time-domain differences use that external waveform's peak scale. Complex transfer differences use the local phasor magnitude. "
           "These are raw deviations, including limited references and invalid returned orbits. An engine exception contributes no invented value. "
           "The evidence CSV identifies every above-bar or unresolved row, together with its replay."]
    dist=[]
    for g in groups:
        keys=sorted({r["quantity"] for r in metrics if r["group"]==g})
        for q in keys:
            dist.append([g,q,*[median_worst([r["relative"] for r in metrics if
                 (r["group"],r["quantity"],r["library"],r["tool"])==(g,q,en,t)]) for en in ("I","M") for t in tools]])
    table(line,["Class","Quantity","I/ng","I/SIMPLIS","M/ng","M/SIMPLIS"],dist)
    line+=["## Corpus operating points","","The principal probe is the corpus oracle's selected measurement. "
           "The table shows nominal target values for the merged run. AC rows print complex values in frequency order. "
           "Signed extrema, all state endpoints, raw errors, self-agreement and the tagged-engine measurements are in the quantity table."]
    cc=[]
    for c in cases:
        if c["library"]!="M" or c["group"]!="corpus":continue
        rr=[r for r in metrics if r["library"]=="M" and r["group"]=="corpus" and r["case"]==c["case"] and r.get("theory")]
        if not rr:continue
        r=next((v for v in rr if v["signal"]==rr[0]["signal"] and v["quantity"]=="avg"),rr[0])
        def short(v):
            if "|" in v:return v.split("|")[0]+" …"
            if "j" in v:return v
            return fmt(v)
        cc.append([c["case"],r["signal"],r["quantity"],short(r["theory"]),short(r["engine"]),
                   *[next((short(x["external"]) for x in rr if (x["tool"],x["signal"],x["quantity"])==
                           (t,r["signal"],r["quantity"])),"—") for t in tools]])
    table(line,["Circuit","Probe","Measure","Theory","M","ngspice","SIMPLIS"],cc)
    line+=["## F's analytic tie-breakers","","Each row preserves the F fixture's physical observable. For a waveform, the displayed values are "
           "maximum pointwise errors against the independent trajectory divided by the signal scale. Other rows give actual physical values. "
           "A dash indicates an exception or missing trace. Values that underflow four-significant-digit display remain in the CSV."]
    fa=[]
    for r in metrics:
        if r["library"]!="M" or r["group"]!="analytic" or not r.get("theory") or r["tool"]!="simplis":continue
        def match(en,t):return bykey.get((en,r["group"],r["case"],r["signal"],r["quantity"],"",t),{})
        ng=match("M","ngspice"); ii=match("I","simplis"); wave=r["quantity"]=="wave"
        ekey="theory_engine" if wave else "engine"; xkey="theory_ext" if wave else "external"
        fa.append([r["case"],r["signal"],r["quantity"],"relative error" if wave else fmt(r["theory"]),
                   fmt(ii.get(ekey)),fmt(r.get(ekey)),fmt(ng.get(xkey)),fmt(r.get(xkey)),lookup["M","analytic",r["case"]]["triage"]])
    table(line,["F case","Signal","Measure","Reference","I","M","ngspice","SIMPLIS","Triage"],fa)
    if f_replays:
        line.append("F's original assertions were also replayed separately. These evaluate a wider set of quantities than the external terminals.")
        table(line,["Original F ID","I verdict","M verdict","M worst / tolerance","Original worst observable"],
              [[r["F_id"],next(x["F_verdict"] for x in f_replays if x["library"]=="I" and x["case"]==r["case"]),
                r["F_verdict"],fmt(r["F_max"])+" / "+fmt(r["tolerance"]),r["F_worst"] or "exception"]
               for r in f_replays if r["library"]=="M"])
    line+=["## Periodic and device measurements","","The compared periodic point is the independently converged SIMPLIS POP or a measured ngspice "
           "transient window. Step/block histories are written as steps-per-period / total simulated cycles at that refinement. "
           "For devices the table uses the endpoint or reverse charge; full trajectories and physical event times are included in the CSVs."]
    pp=[]
    for c in cases:
        if c["library"]!="M" or c["group"] not in ("periodic","device"):continue
        sig,q=(("load.v","rms") if c["group"]=="periodic" else
               ("D.i","Qrr") if c["triage"]=="D07" else ("coil.i","end") if "inductor" in c["case"] else ("Cq.v","end"))
        def get(t):return bykey.get(("M",c["group"],c["case"],sig,q,"",t),{})
        ng,si=get("ngspice"),get("simplis")
        pp.append([c["case"],sig+" "+q,fmt(si.get("engine")),fmt(ng.get("external")),fmt(si.get("external")),
                  c["ngspice"],c.get("ngspice_refinement",""),fmt(c.get("ngspice_settling")),fmt(c.get("ngspice_self")),
                  fmt(c.get("simplis_actual_pop"))])
    table(line,["Point","Readout","M","ngspice","SIMPLIS","ng confidence","ng steps/cycles","ng settling","ng self Δ","POP exit residual"],pp)
    line+=["## Event order and timing","","Only resolvable contacts enter the order comparison. The saved itineraries include the signed label groups "
           "and the time of each group. Equal order does not by itself establish timing accuracy."]
    er=[]
    for en in ("I","M"):
      for g in groups:
        for t in tools:
            cc=[c for c in cases if c["library"]==en and c["group"]==g and c.get(t+"_events")]
            if cc:er.append([en,g,t,len(cc),sum(c[t+"_events"]=="same" for c in cc),
                      ", ".join(c["case"] for c in cc if c[t+"_events"]=="different") or "—",
                      median_worst([c.get(t+"_event_time") for c in cc]),median_worst([c.get(t+"_event_bar") for c in cc])])
    table(line,["Library","Class","Tool","Event cases","Same order","Order differed","Time deviation / span, median / worst","Time bar, median / worst"],er)
    line+=["## POP small-signal AC","","Measured frequencies range from 50 Hz to 50 kHz at 100 kHz switching. "
           "Open = externally clocked CCM buck. Closed = naturally sampled type-III control with physical series/shunt injection. "
           "Each transfer below has 13 complex points. Full magnitude and phase by frequency and both engines are in [the spectrum table](spectrum.csv)."]
    ss=[]
    for case,port in dict.fromkeys((r["case"],r["port"]) for r in spectra):
        sr=[r for r in spectra if r["library"]=="M" and (r["case"],r["port"])==(case,port)]
        ss.append([case,port,median_worst([abs(num(r["delta_db"])) for r in sr]),
                   median_worst([abs(num(r["delta_deg"])) for r in sr]),fmt(max(num(r["engine_oracle"]) for r in sr)),
                   fmt(max(num(r["fx_oracle"]) for r in sr)),fmt(max(num(r["oracle_truncation"]) for r in sr))])
    table(line,["Loop","Port","Absolute ΔdB median / worst","Absolute Δ° median / worst","M/theory worst","FX/theory worst","Harmonic tail check"],ss)
    line+=["## Findings and limits","","The [finding index](findings/README.md) gives the minimal circuits and classifications. "
           "The [disagreement ledger](findings/evidence.csv) maps each affected quantity to a runnable case and retains open attributions. "
           "The complete 552-case F suite, physical hardware, vendor transistor models, magnetic hysteresis and Linux solver execution were outside this run."]
    line.append("Operational note: a separate Python-only reduction briefly overlapped a runner during investigation. "
                "External-simulator processes were serialized throughout. The two reported library runs and their "
                "stored outputs have separate directories.")
    table(line,["Finding","Measured interpretation"],[
        ["D01 / D02 / D10","Invalid multiplier orbit, erased freewheel current, and physically feasible CCM/LLC orbits rejected. See the F values above."],
        ["D03 / D04","The biased RC loses its positive RMS. The stroboscopically sampled LC loses both extrema."],
        ["D06 / D07","The tangent current produces a spurious event pair. The recovery current and charge exist despite a zero native recovery ledger."],
        ["D08 / D09","F's original checks resolve the errors. The external references cannot assign their last digits at this resolution."],
        ["PSFB-RMS","Blocked-winding voltage RMS differs from a separately integrated four-state solution. Two inductors and a shunt resistor reproduce the correlated-moment error without switching."],
        ["W01–W06","Physical/auxiliary SIMPLIS node collision, AC sweep counts/lists, nonzero CQ charge, complementary clock overlap, recovery release, and ideal-pulse output sampling."],
        ["NREF / SREF / LIMIT / FX / EDGE","Uncertified refinements, finite device slopes, output-grid observations and the FX accuracy envelope remain explicit in the evidence."]])
    (out/"RESULTS.md").write_text("\n".join(line).rstrip()+"\n",encoding="utf-8",newline="\n")
    print(f"{len(cases)} library/case rows, {len(metrics)} comparisons, {len(evidence)} ledger entries")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tagged",required=True,type=Path);p.add_argument("--merged",required=True,type=Path)
    p.add_argument("--out",type=Path,default=Path(__file__).resolve().parent)
    p.add_argument("--tagged-rechecks",type=Path);p.add_argument("--merged-rechecks",type=Path)
    p.add_argument("--tagged-moments",type=Path);p.add_argument("--merged-moments",type=Path)
    p.add_argument("--writer-replay",type=Path)
    a=p.parse_args();publish(a.tagged,a.merged,a.out,a.tagged_rechecks,a.merged_rechecks)
    if a.tagged_moments and a.merged_moments:
        rows=[]
        for name,path in (("I",a.tagged_moments),("M",a.merged_moments)):
            rows.extend(dict(library=name,**r) for r in read(path/"metrics.csv") if r.get("theory"))
        write(a.out/"findings/reduced_moments.csv",rows)
    if a.writer_replay:
        write(a.out/"findings/writer_replays.csv",read(a.writer_replay/"writer-repros.csv"))
