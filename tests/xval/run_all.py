"""Run selected external-simulator comparisons serially.

usage: python -B -m tests.xval.run_all [--engine <source tree>] [--group G] [--case C] [--tool T] [--engine-route B]"""
import argparse
import importlib.util
import hashlib
import os
import re
from pathlib import Path
import shutil
import sys
import tempfile
import subprocess

from tests.support.engine import origin, select
from tests.support.paths import REPO as ROOT


# the case groups, in run order (the runner's own table below maps each to its generator)
GROUPS=("corpus","analytic","periodic","device","writer","smallsignal","general")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--list-groups",action="store_true",help="print the case groups (one per line, 'route' after "
                   "the groups the second engine route covers) and exit; the baseline script reads its lists here")
    p.add_argument("--engine",type=Path,help="source tree of the engine (default: the importable pwlsim)")
    p.add_argument("--ngspice",type=Path,help="default: NGSPICE_EXE / tools.local.json / PATH (pwlx.toolpaths)")
    p.add_argument("--simplis",type=Path,help="default: SIMPLIS_EXE / tools.local.json / PATH (pwlx.toolpaths)")
    p.add_argument("--plecs",default=None,help="PLECS XML-RPC URL (default: PLECS_RPC / tools.local.json; '' disables)")
    p.add_argument("--tool",action="append",choices=("ngspice","simplis","plecs"),help="restrict the external tools")
    p.add_argument("--group",action="append");p.add_argument("--case",action="append")
    p.add_argument("--label",default="run")
    p.add_argument("--engine-route",choices=("python","cpp"),help="engine only, on this backend; values saved as "
                   "engine_route_values.npz (the second engine route of the acceptance rule); no external tool runs")
    args=p.parse_args()
    if args.list_groups:
        # every group in run order; the second engine route runs through compare() for all but smallsignal
        # (it has no FRA second method); 'suite' runs only when asked by name
        for g in GROUPS:
            print(g, "route" if g not in ("smallsignal",) else "")
        return
    code=select("tests.xval.run_all",args.engine)
    if code is not None:
        return code
    root=ROOT/"tmp"/"xval";root.mkdir(parents=True,exist_ok=True)
    for k in ("TMP","TEMP","TMPDIR"):os.environ[k]=str(root)
    tempfile.tempdir=str(root)
    for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):os.environ[k]="1"
    if args.engine_route:
        os.environ["PWLSIM_BACKEND"]=args.engine_route
    import pwlsim
    tree=origin().parent
    from tests.xval.cases import corpus,general,writer_checks
    from tests.xval.compare import compare,save
    from tests.xval.benchmarks import analytics,periodic,devices
    from tests.xval.suite import suite
    from tests.xval.plecs import Session
    from pwlx import toolpaths as TP
    def locate(explicit,found):
        v=explicit or found
        return Path(v).resolve() if v and Path(v).is_file() else None
    tools={"ngspice":locate(args.ngspice,TP.ngspice()),"simplis":locate(args.simplis,TP.simplis())}
    plecs_url=args.plecs if args.plecs is not None else TP.plecs_rpc()
    plecs_version=""
    if args.engine_route:
        tools={}
    elif plecs_url and (not args.tool or "plecs" in args.tool):
        session=Session(plecs_url); ok,plecs_note=session.reachable()
        tools["plecs"]=session if ok else plecs_note
        plecs_version=plecs_note if ok else ""
    else:
        tools["plecs"]=None
    if args.tool and not args.engine_route:
        tools={k:v for k,v in tools.items() if k in args.tool}
    for tool,found in tools.items():                    # a tool that is not there is a named SKIP (counted by the gate)
        if isinstance(found,str):
            print(f"SKIP {tool}: {found}",flush=True)
        elif found is None:
            reason="PLECS disabled (--plecs '')" if tool=="plecs" and args.plecs=="" and TP.plecs_rpc() else \
                TP.skip_reason({"plecs":"plecs_rpc"}.get(tool,tool)) or f"{tool} not found at the requested path"
            print(f"SKIP {tool}: {reason}",flush=True)
    print(f"engine {pwlsim.__spec__.origin}; tools {tools}",flush=True)
    output=Path(tempfile.mkdtemp(prefix="".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in args.label)+"-",dir=root))
    print("output",output,flush=True)
    # tool NAMES and VERSIONS only, no absolute path of this machine
    meta=dict(engine_tree=f"{tree.name}/{origin().name}",engine_init_sha256=hashlib.sha256(
        Path(pwlsim.__spec__.origin).read_bytes()).hexdigest(),
        ngspice_version=TP.version("ngspice",tools["ngspice"]) or "" if tools.get("ngspice") else "",
        simplis=TP.version("simplis",tools["simplis"]) or "" if tools.get("simplis") else "",
        plecs_version=plecs_version,commit="")
    archive=re.fullmatch(r"M-([a-f0-9]{40})",tree.name)
    if archive:
        meta["commit"]=archive[1]
    elif (tree/".git").exists() and shutil.which("git"):
        meta["commit"]=subprocess.check_output(["git","-C",str(tree),"rev-parse","HEAD"],
                                               text=True,env=os.environ|{"GIT_OPTIONAL_LOCKS":"0"}).strip()
    from pwlsim._cpp_backend import resolve_backend
    meta["backend"]=resolve_backend()
    save(output/"environment.csv",[meta])
    if not args.engine_route and not any(v is not None and not isinstance(v,str) for v in tools.values()):
        print("SKIP both external executables absent")
        return
    summaries=[]; rows=[]
    groups={"corpus":corpus,"analytic":analytics,"periodic":periodic,"smallsignal":None,
            "device":devices,"writer":writer_checks,"general":general,"suite":suite}
    if args.group and set(args.group)-{*groups,"smallsignal"}:p.error("unknown case group")
    for group,fn in groups.items():
        if args.group and group not in args.group:continue
        if group=="suite" and not args.group:continue
        if group=="smallsignal":
            if args.engine_route:
                print("SKIP smallsignal: no second engine route in the runner");continue
            if importlib.util.find_spec("pwlx.smallsignal") is None:
                print("SKIP smallsignal: supplementary analysis module absent");continue
            from tests.xval.small_signal import run_frequency
            s,r=run_frequency(tools.get("simplis"),output/"smallsignal",args.case or (),tools.get("plecs"))
            summaries.extend(s);rows.extend(r)
            save(output/"cases.csv",summaries);save(output/"metrics.csv",rows)
            continue
        need={"analytic":"analytic","periodic":"analytic","device":"devices"}.get(group)
        if need and importlib.util.find_spec("pwlx."+need) is None:
            print(f"SKIP {group}: missing {need} reference library");continue
        for case in fn():
            if args.case and case.name not in args.case:continue
            s,r=compare(case,tools,output/group/case.name,"engine_route" if args.engine_route else "engine")
            summaries.append(s);rows.extend(r)
            save(output/"cases.csv",summaries);save(output/"metrics.csv",rows)
            print(case.name,s.get("engine",s.get("engine_route")),*(s.get(t,"") for t in tools),flush=True)
    print("completed",len(summaries),"cases",len(rows),"metric rows",flush=True)


if __name__=="__main__":
    main()
