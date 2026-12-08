"""Run F's unmodified checks for the exact analytic IDs selected in an xval results directory."""
import argparse
import csv
import importlib
import os
from pathlib import Path

from tests.support.engine import select


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine",type=Path,help="source tree of the engine (default: the importable pwlsim)")
    parser.add_argument("--results",type=Path,required=True)
    a=parser.parse_args()
    code=select("tests.xval.findings.triage_replay",a.engine)
    if code is not None:
        return code
    for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
        os.environ[k]="1"
    root=a.results.resolve()
    for k in ("TMP","TEMP","TMPDIR"):os.environ[k]=str(root)
    import pwlsim  # noqa: F401
    from tests.analytic.run_all import run
    with (root/"cases.csv").open(encoding="utf-8") as f:
        chosen={r["case"] for r in csv.DictReader(f) if r["group"]=="analytic"}
    found=set()
    rows=[]
    for group in ("linear","switched","resonant","events","results"):
        module=importlib.import_module("tests.analytic."+group)
        for case in module.cases():
            if case.name not in chosen:continue
            result=run(group,case,1,False)
            found.add(case.name)
            rows.append(dict(case=case.name,F_id=group+"/"+case.name,tolerance=case.tolerance,
                         F_verdict="FAIL" if result.failures else "PASS",
                         F_max=result.worst.error if result.worst else "",
                         F_worst=result.worst.quantity if result.worst else "",
                         detail=result.worst.detail if result.worst else "",
                         exception=" / ".join(result.exceptions)))
    if chosen!=found:raise ValueError(f"missing F IDs: {chosen-found}")
    with (root/"analytic_replay.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print(f"{len(rows)} original F cases: {sum(r['F_verdict']=='FAIL' for r in rows)} failed their own criterion")


if __name__=="__main__":main()
