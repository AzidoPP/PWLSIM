"""Differential circuit campaign, deterministic replay, and automatic minimization."""
import argparse
import csv
import json
import time
from pathlib import Path

from .._runtime import REPO as CLONE, TMP, environment, restrict_writes, select

HERE = Path(__file__).resolve().parent


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine",type=Path,help="source tree of the engine (default: the importable pwlsim)")
    parser.add_argument("--start", type=int,default=0)
    parser.add_argument("--suite",choices=("regular","mesh","commutation"),default="regular")
    parser.add_argument("--count", type=int,default=32)
    parser.add_argument("--out",type=Path,default=CLONE/"out/diff")
    parser.add_argument("--findings",type=Path,default=HERE/"findings")
    parser.add_argument("--replay",type=Path,help="a saved case or finding")
    parser.add_argument("--original",action="store_true",help="replay the original input from a finding")
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    code=select("tools.diff.run",args.engine)
    if code is not None:
        return code
    environment(TMP)
    restrict_writes(CLONE)
    import numpy as np
    from .circuits import generate, mesh, commutation
    from .compare import compare
    from .reduce import reduce_case
    from .reference import ReferenceError

    def judge(p,s,confirm=False):
        try:
            return compare(p,s,confirm_attraction=confirm)
        except (ReferenceError,np.linalg.LinAlgError,ValueError,KeyError,IndexError,FloatingPointError) as e:
            return dict(seed=s["seed"],mix=s["mix"],status="reference_error",field=type(e).__name__,detail=str(e))

    import pwlsim as p
    if args.replay:
        data=json.loads(args.replay.read_text(encoding="utf-8"))
        row=judge(p,data.get("original" if args.original else "minimal",data))
        print(json.dumps(row,indent=2))
        return int(row["status"]!="pass")
    args.out.mkdir(parents=True,exist_ok=True)
    path = args.out/f"seeds-{args.start}-{args.start+args.count-1}.csv"
    if path.exists():
        parser.error(f"output exists: {path}")
    nfail = 0
    start = time.perf_counter()
    with path.open("x",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=["seed","mix","status","field","worst","ratio","ref_delta","condition",
                                       "events","state_events","settle_periods","newton_iterations","refinements",
                                       "steady_refinements","reference_rounding","finding"],
                         extrasaction="ignore",lineterminator="\n")
        w.writeheader()
        for seed in range(args.start,args.start+args.count):
            s={"regular":generate,"mesh":mesh,"commutation":commutation}[args.suite](seed)
            row=judge(p,s)
            if row["status"]!="pass":
                nfail+=1
                print(seed,row["status"],row["field"],"reducing",flush=True)
                def preserves(candidate):
                    other=judge(p,candidate,confirm=True)
                    if (other["status"],other["field"])!=(row["status"],row["field"]):
                        return False
                    if row["status"]=="reference_error":
                        return row["detail"].split(":")[0]==other["detail"].split(":")[0]
                    if row["status"]=="engine_error":
                        if row.get("api")!=other.get("api"):
                            return False
                        for symptom in ("state jump","inductor cut-set","chattering","floating node","not converged","singular configuration"):
                            if (symptom in row["detail"])!=(symptom in other["detail"]):
                                return False
                    return True
                minimal,tries=reduce_case(s,preserves)
                args.findings.mkdir(parents=True,exist_ok=True)
                prefix="" if args.suite=="regular" else args.suite+"-"
                target=args.findings/f"{prefix}seed-{seed}.json"
                record=dict(seed=seed,original=s,observed=row,minimal=minimal,reduced=judge(p,minimal,confirm=True),
                            reduction_trials=tries)
                target.write_text(json.dumps(record,indent=2,allow_nan=False)+"\n",encoding="utf-8")
                row["finding"]=target.name
                print(seed,row["status"],row["field"],f"{len(minimal['elements'])} primitives",flush=True)
            w.writerow(row)
            f.flush()
    print(f"{args.count} circuits, {args.count-nfail} pass, {nfail} findings, {time.perf_counter()-start:.2f} s",
          flush=True)
    return int(bool(nfail))


if __name__=="__main__":
    raise SystemExit(run())
