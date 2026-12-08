"""Replay the off-branch RMS finding with analytic and both external references."""
import argparse
import os
from pathlib import Path
import tempfile

from tests.support.engine import select
from tests.support.paths import TMP


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine",type=Path,help="source tree of the engine (default: the importable pwlsim)")
    p.add_argument("--ngspice",type=Path);p.add_argument("--simplis",type=Path)
    a=p.parse_args()
    code=select("tests.xval.findings.reduce_moment",a.engine)
    if code is not None:
        return code
    scratch=TMP/"xval";scratch.mkdir(exist_ok=True,parents=True)
    out=Path(tempfile.mkdtemp(prefix="reduced-moment-",dir=scratch))
    for k in ("TMP","TEMP","TMPDIR"):os.environ[k]=str(scratch)
    for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):os.environ[k]="1"
    import pwlsim as P
    from tests.xval.cases import Case,as_time_deck
    from tests.xval.compare import compare,save
    from pwlx import toolpaths as TP
    import math
    metrics=[]; cases=[]
    for R in (1e4,1e6,1e7):
        for bias in (0.,.5):
            c=P.Circuit();c.V("supply","p",0,1.);c.L("La","p","n",25e-6,i0=bias)
            c.L("Lb","n",0,25e-6,i0=bias);c.R("leak","n",0,R)
            T=1e-5;s=P.Simulator(c,T,steps=64);tau=25e-6/(2*R)
            rms=math.sqrt(.25*(1+2*tau/T*math.expm1(-T/tau)-tau/(2*T)*math.expm1(-2*T/tau)))
            case=Case("reduction",f"R{R:g}-bias{bias:g}",as_time_deck(s,"tran"),"leak.v",
                      {("leak.v","rms"):rms},lambda:s.transient(T,nsamp=31))
            exes={"ngspice":a.ngspice or TP.ngspice(),"simplis":a.simplis or TP.simplis()}
            cs,ms=compare(case,{n:Path(v) if v and Path(v).is_file() else None for n,v in exes.items()},out/case.name)
            cases.append(cs);metrics.extend(ms)
            print(case.name,[(m["tool"],m["engine"],m["external"],m["theory"]) for m in ms if m["theory"]],flush=True)
    save(out/"metrics.csv",metrics);save(out/"cases.csv",cases)
    print("output",out)


if __name__=="__main__":main()
