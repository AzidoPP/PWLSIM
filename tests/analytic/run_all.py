"""Run analytic circuit cases in one process. Run with --help for selections."""
import os as _os
# precision profile of this suite (pwlsim.options): 'full', whatever the caller's environment
_os.environ["PWLSIM_EXTRAS"] = "full"
for _k in ("PWLSIM_EXACT_PEAKS", "PWLSIM_REFINE_MOMENTS", "PWLSIM_REFINE_SAMPLES"):
    _os.environ.pop(_k, None)
import argparse
import importlib
import os
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

from tests.support.engine import select

GROUPS = ("linear", "switched", "resonant", "events", "autonomous", "periodic", "results", "robustness")


@dataclass
class Row:
    group: str
    case: object
    worst: object
    failures: list
    seconds: float
    measurements: list
    exceptions: list


def run(group, case, repeat, trace):
    from pwlx.analytic.checks import Checks

    exceptions = {}
    measurements = {}
    durations = []
    for _ in range(repeat):
        checks = Checks()
        start = time.perf_counter()
        try:
            case.measure(checks)
            if not checks.measurements:
                raise ValueError("case produced no measurements")
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            exceptions[message] = None
            if trace:
                traceback.print_exc()
        durations.append(time.perf_counter() - start)
        for item in checks.measurements:
            previous = measurements.get(item.quantity)
            if previous is None or item.error > previous.error:
                measurements[item.quantity] = item
    values = list(measurements.values())
    worst = max(values,key=lambda item: item.error/max(case.tolerance,item.tolerance_floor),default=None)
    failures = list(exceptions)
    failures.extend(f"{item.quantity} = {item.error:.3e} ({item.detail})"
                    for item in values if item.error > max(case.tolerance,item.tolerance_floor))
    return Row(group, case, worst, failures, min(durations), values, list(exceptions))


def write_table(path, rows, repeat):
    lines = ["# Analytic verification suite", "",
             "Errors are dimensionless. Each observable is scaled by the reference trace maximum "
             "or the physical scale specified in the case. The row gives the observable using the largest "
             "fraction of its tolerance and its actual relative error across "
             f"all checks and {repeat} run(s). Time is the minimum wall time per case in seconds. "
             "A case interrupted by an exception retains its completed measurements.",
             "", "| Group / case | Independent reference | Tolerance | Worst error | Quantity | s | Result |",
             "|---|---|---:|---:|---|---:|---|"]
    for row in rows:
        worst = row.worst
        error = f"{worst.error:.3e}" if worst else "n/a"
        label = worst.quantity if worst else ""
        if row.exceptions:
            kinds = ", ".join(dict.fromkeys(e.split(":",1)[0] for e in row.exceptions))
            label = f"{label}, then {kinds}" if label else kinds
        status = "FAIL" if row.failures else "PASS"
        limit = max(row.case.tolerance, worst.tolerance_floor if worst else 0.)
        lines.append(f"| {row.group}/{row.case.name} | {row.case.formula} | {limit:.2e} "
                     f"| {error} | {label} | {row.seconds:.5f} | {status} |")
    failed = [row for row in rows if row.failures]
    lines += ["", f"{len(rows) - len(failed)} PASS, {len(failed)} FAIL, {len(rows)} cases."]
    if failed:
        lines += ["", "## Failing observables", ""]
        for row in failed:
            for failure in row.failures:
                detail = " ".join(failure.splitlines()).strip()
                lines.append(f"- `{row.group}/{row.case.name}` — {detail}")
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8",newline="\n")


def main(default_group=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=GROUPS, action="append")
    parser.add_argument("--engine", type=Path, help="source tree of the engine to test (default: the importable pwlsim)")
    parser.add_argument("--case", action="append", help="exact group/name, repeatable")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--table", type=Path, help="write the selected measurements as Markdown")
    parser.add_argument("--list", action="store_true", help="list selected circuits without running them")
    parser.add_argument("--details", action="store_true", help="print obtained values, references and physical scales")
    parser.add_argument("--trace", action="store_true", help="show a traceback on exceptions")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    if args.list and args.table:
        parser.error("a measurement table requires a run")
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    code = select("tests.analytic." + (default_group or "run_all"), args.engine)
    if code is not None:
        return code
    selected = set(args.case or ())
    groups = args.group or ([default_group] if default_group else GROUPS)
    rows = []
    found = set()
    for group in groups:
        if selected and not any(key.startswith(group + "/") for key in selected):
            continue
        module = importlib.import_module(f"tests.analytic.{group}")
        for case in module.cases():
            key = f"{group}/{case.name}"
            if selected and key not in selected:
                continue
            if key in found:
                raise ValueError(f"duplicate case {key}")
            found.add(key)
            if args.list:
                print(key)
                continue
            row = run(group, case, args.repeat, args.trace)
            rows.append(row)
            worst = f"{row.worst.error:.3e} ({row.worst.quantity})" if row.worst else "n/a"
            status = "FAIL" if row.failures else "PASS"
            stop = "  "+row.exceptions[0].split(":",1)[0] if row.exceptions else ""
            limit = max(case.tolerance,row.worst.tolerance_floor if row.worst else 0.)
            print(f"{status} {key}  worst {worst}  tol {limit:.2e}  {row.seconds:.5f} s{stop}",
                  flush=True)
            for failure in row.failures:
                print(f"    {failure}", flush=True)
            if args.details:
                for item in row.measurements:
                    if item.error <= max(case.tolerance,item.tolerance_floor):
                        print(f"    {item.quantity} = {item.error:.3e} ({item.detail})", flush=True)
    if selected - found:
        parser.error(f"unknown or excluded case(s): {', '.join(sorted(selected - found))}")
    if args.list:
        return 0
    if args.table:
        write_table(args.table, rows, args.repeat)
    failures = sum(bool(row.failures) for row in rows)
    print(f"{len(rows) - failures} PASS, {failures} FAIL, {len(rows)} cases")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
