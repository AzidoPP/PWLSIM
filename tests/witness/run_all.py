"""Run isolated public circuit witnesses on the engine in one process.

usage: python -B -m tests.witness.run_all [--engine <source tree>] [--case NAME] [--json FILE]"""
import os as _os
# precision profile of this suite (pwlsim.options): 'full', whatever the caller's environment
_os.environ["PWLSIM_EXTRAS"] = "full"
for _k in ("PWLSIM_EXACT_PEAKS", "PWLSIM_REFINE_MOMENTS", "PWLSIM_REFINE_SAMPLES"):
    _os.environ.pop(_k, None)
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import warnings

from tests.support.engine import select


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine",type=Path,help="source tree of the engine to test (default: the importable pwlsim)")
    parser.add_argument("--case",action="append",help="exact witness name, repeatable")
    parser.add_argument("--json",type=Path,help="also write machine-readable physical results")
    args=parser.parse_args()
    for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
        os.environ[key]="1"
    code=select("tests.witness.run_all",args.engine)
    if code is not None:
        return code
    engine=importlib.import_module("pwlsim")
    origin=Path(engine.__file__).resolve()
    lib=origin.parent.parent
    files=sorted(origin.parent.rglob("*.py"))
    digest=hashlib.sha256()
    for path in files:
        digest.update(path.relative_to(lib).as_posix().encode()+b"\0"+path.read_bytes()+b"\0")
    from .core import witnesses as native
    from .commutation import witnesses as switching
    from .ports import witnesses as terminals
    cases=[*native(),*switching(),*terminals()]
    by_name={w.name:w for w in cases}
    if len(by_name)!=len(cases):
        raise ValueError("duplicate witness")
    requested=set(args.case or by_name)
    if requested-by_name.keys():
        parser.error(f"unknown witnesses: {sorted(requested-by_name.keys())}")
    results=[]
    print(f"Engine {origin}  sha256 {digest.hexdigest()}")
    for w in cases:
        if w.name not in requested:
            continue
        with warnings.catch_warnings(record=True) as notes:
            warnings.simplefilter("always")
            status,actual=w.evaluate(engine)
        row=dict(witness=w.name,mechanism=w.mechanism,status=status,quantity=w.quantity,
                 expected=w.expected.describe(),actual=actual,warnings=[str(n.message) for n in notes])
        results.append(row)
        print(f"{status:6} {w.name} [{w.mechanism}] {w.quantity}: {actual} | expected {row['expected']}",flush=True)
    if args.json:
        args.json.write_text(json.dumps(dict(engine=str(origin),sha256=digest.hexdigest(),results=results),
                                        indent=2,ensure_ascii=False)+"\n",encoding="utf-8",newline="\n")
    print("  ".join(f"{sum(r['status']==s for r in results)} {s}" for s in ("DEFECT","FIXED","OTHER")))
    return int(any(r["status"]!="FIXED" for r in results))


if __name__=="__main__":
    raise SystemExit(main())
