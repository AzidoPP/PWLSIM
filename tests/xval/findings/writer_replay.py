"""Replay the raw name collision and behavioral capacitor IC, followed by the amended writers."""
from pathlib import Path
import argparse
import os
import subprocess
import tempfile

from tests.support.engine import select
from tests.support.paths import TMP


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine",type=Path,help="source tree of the engine (default: the importable pwlsim)")
    p.add_argument("--ngspice",type=Path);p.add_argument("--simplis",type=Path)
    args=p.parse_args();here=Path(__file__).resolve().parent
    code=select("tests.xval.findings.writer_replay",args.engine)
    if code is not None:
        return code
    root=TMP/"xval";root.mkdir(exist_ok=True,parents=True)
    out=Path(tempfile.mkdtemp(prefix="writer-repro-",dir=root))
    for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):os.environ[k]="1"
    for k in ("TMP","TEMP","TMPDIR"):os.environ[k]=str(root)
    import pwlsim as P
    from pwlx import simplis_bridge as B
    import pwlx.netlist as N
    from pwlx import toolpaths as TP
    from tests.xval.solvers import _ngraw
    from tests.xval.compare import save
    rows=[]
    si=args.simplis or TP.simplis();ng=args.ngspice or TP.ngspice()
    si=Path(si) if si else None;ng=Path(ng) if ng else None
    if si is not None and si.is_file():
        before=B.run((here/"alias-bridge.ckt").read_text(),out/"si-aliased",exe=si,timeout=20,raise_on_error=False)
        rows.append(dict(case="aliased independent sources",tool="SIMPLIS",ok=before.ok,
                         value=str(before.errors)))
        c=P.Circuit();c.V("Vrail","~gate_g",0,8);c.SW("Sload","~gate_g","o",1,9,"g");c.R("load","o",0,3)
        d=B.export(c,1e-3,{"g":1},"tran",tran={"t_stop":1e-3},project=False)
        after=B.run(d,out/"si-separated",exe=si,timeout=20)
        value=float(after.waves("v(o)")[-1])
        assert not before.ok and abs(value-6)<1e-10
        rows.append(dict(case="separate native user/gate nodes",tool="SIMPLIS",ok=after.ok,value=value))
    if ng is not None and ng.is_file():
        original=(here/"native-charge-ic.cir").read_text()
        c=P.Circuit();c.L("L1","x",0,.37);c.CQ("C1","x",0,[(-2.,-.65),(-1.,-.2),(1.,.2),(2.,.65)],v0=1.)
        for label,text in [("behavioral-Q",original),("charge-integrator",N.write_ngspice(c,tran_stop=1.))]:
            sub=out/label;sub.mkdir()
            (sub/"deck.cir").write_text(text,encoding="ascii")
            with (sub/"solver.log").open("wb") as log:
                cp=subprocess.run([str(ng),"-n","-b","-r","deck.raw","deck.cir"],cwd=sub,stdout=log,
                                  stderr=subprocess.STDOUT,timeout=20,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
            if cp.returncode:raise RuntimeError((sub/"solver.log").read_text()[-1000:])
            names,data=_ngraw(sub/"deck.raw");v=data[0,names.index("v(x)")]
            rows.append(dict(case=label,tool="ngspice",ok=abs(v-1)<1e-5,value=float(v)))
        assert rows[-1]["ok"] and not rows[-2]["ok"]
    save(out/"writer-repros.csv",rows)
    print(rows);print("output",out)


if __name__=="__main__":main()
