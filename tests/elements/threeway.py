"""Element three-way table: closed form, engine (two backends), ngspice, SIMPLIS and PLECS on small DC / end-value
networks, judged by the acceptance rule (tests.xval.metrics.three_way_verdict).

The cases are DATA: one row each in tests/elements/threeway_cases.csv (case, engine route, probe, quantity, closed form,
deck with ' | ' as the line separator, note), so a re-run (rerun_baseline.ps1, -Update) keeps every element case.
An empty closed form (closed loops with no closed solution) leaves the centre to the external tools; the probe is then
a state (capacitor voltage, inductor current), the quantity the xval runner compares without a theory value.
Engine route `netlist`: pwlx.netlist.simulator(deck) on the core API (Circuit.E / G / F / H, TF / Integrator blocks,
source laws; X cards naming a registered device expand to its canonical network, pwlx.devices.library); the stop
time is the row's `stop` (default 1 ms). Engine column: the C++ backend; second route: the Python backend (no
fallback allowed). External tools: the xval
runner's own drivers (compare.compare) on the deck - each value with its measured error bar (2 x last refinement
difference + print allowance, tests/xval/README.md); PLECS through the XML-RPC bridge when its port
answers, otherwise the column says why it did not run.

usage: python -B -m tests.elements.threeway [--out tests/elements/THREEWAY.csv] [--plecs URL | --plecs ''] [--cases a,b]
Tool locations: pwlx.toolpaths (environment, tools.local.json, PATH); a missing tool prints SKIP and leaves its columns "not run".
Exit code 0 if every case passed (IN / NEAR), 1 otherwise (OUT, SINGLE, NO-ROUTE, ...).
"""

import argparse
import csv
import os
from pathlib import Path
import sys
import tempfile

from tests.support.paths import TMP as SCRATCH

HERE = Path(__file__).resolve().parent
TABLE = HERE / "threeway_cases.csv"
TMP = SCRATCH / "elements-threeway"
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(k, "1")

import pwlsim  # noqa: E402
from pwlsim import get_backend, set_backend  # noqa: E402

from pwlx import toolpaths as TP  # noqa: E402

FIELDS = ["case", "quantity", "closed_form", "engine", "engine_route", "engine_netlist",
          "ngspice", "ngspice_bar", "simplis", "simplis_bar", "plecs", "plecs_bar", "centre", "d_ref", "d_E",
          "route_dev", "n_refs", "refs", "flagged", "band", "verdict",
          "ngspice_settings", "simplis_settings", "plecs_settings"]
STOP = 1e-3


def cases(path=TABLE):
    """{case: row} of the case table, in table order"""
    with open(path, encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["closed_form"] = float(r["closed_form"]) if r["closed_form"].strip() else None
        r["text"] = r["deck"].replace(" | ", "\n")
        r["stop"] = float(r.get("stop") or STOP)
    return {r["case"]: r for r in rows}


def deck_of(row):
    import pwlx.netlist as N
    return N.elaborate(N.parse(row["text"] + f"\n.tran {row['stop']!r}"))


def engine_value(row, backend):
    previous_backend = get_backend()
    set_backend(backend)
    try:
        import pwlx.netlist as N
        if row["engine"] != "netlist":
            raise ValueError(f"{row['case']}: unknown engine route {row['engine']!r}")
        sim = N.simulator(deck_of(row), steps=32)
        result = sim.transient(row["stop"], nsamp=8)
        st = sim.backend_stats()
        assert st["fallback"] == {} and st["python" if backend == "cpp" else "cpp"] == 0, st
        return float(result.value(row["probe"], row["quantity"]))
    finally:
        set_backend(previous_backend)


def tools_available(plecs_url):
    tools = {"ngspice": TP.ngspice(), "simplis": TP.simplis()}
    for tool, exe in tools.items():
        if exe is None:                     # a missing tool is a named, counted SKIP (its columns say "not run")
            print(f"SKIP threeway {tool} column: {TP.skip_reason(tool)}", flush=True)
    if plecs_url:
        from tests.xval.plecs import Session
        session = Session(plecs_url)
        ok, note = session.reachable()
        tools["plecs"] = session if ok else note
        if not ok:
            print(f"SKIP threeway plecs column: {note}", flush=True)
    else:
        tools["plecs"] = "PLECS disabled (--plecs '')" if plecs_url == "" and TP.plecs_rpc() else TP.skip_reason("plecs_rpc")
        print(f"SKIP threeway plecs column: {tools['plecs']}", flush=True)
    return tools


def run_cases(rows, plecs_url):
    from tests.xval.cases import Case
    from tests.xval.compare import compare
    from tests.xval.metrics import three_way_verdict
    tools = tools_available(plecs_url)
    work = Path(tempfile.mkdtemp(prefix="run-", dir=TMP))
    out = []
    for row in rows:
        name, probe, quantity, closed = row["case"], row["probe"], row["quantity"], row["closed_form"]
        theory = {(probe, quantity): closed} if closed is not None else {}
        case = Case("elements", name, deck_of(row), probe, theory, names=(probe,))
        summary, metric_rows = compare(case, tools, work / name)
        eng, route = engine_value(row, "cpp"), engine_value(row, "python")
        refs, rec = {}, dict(case=name, quantity=f"{probe} {quantity}", closed_form=closed, engine=eng,
                             engine_route=route, engine_netlist="")
        for t in ("ngspice", "simplis", "plecs"):
            got = [r for r in metric_rows if r["tool"] == t and r["signal"] == probe and r["quantity"] == quantity]
            if got:
                r = got[0]
                value, bar = float(r["external"]), float(r["bar"]) * float(r["scale"])
                refs[t] = (value, bar)
                rec[t], rec[t + "_bar"] = value, bar
                rec[t + "_settings"] = r.get("settings", "")
            else:
                rec[t], rec[t + "_bar"] = "not run", ""
                rec[t + "_settings"] = str(summary.get(t, ""))[:200]
            if not rec["engine_netlist"] and got:
                rec["engine_netlist"] = float(got[0]["engine"])
        scale = abs(closed if closed is not None else eng)
        floor = max([{"simplis": 1e-6, "ngspice": 3e-11, "plecs": 1e-12}[t] * scale for t in refs] or [0.])
        v = three_way_verdict(eng, refs, closed, route, floor=floor)
        rec.update(centre=float(v["centre"]), d_ref=v["d_ref"], d_E=v["d_E"], route_dev=v["route_dev"],
                   n_refs=v["n_refs"], refs=v["refs_used"], flagged=v["flagged"], band=v["band"], verdict=v["verdict"])
        out.append(rec)
        print(name, v["verdict"], f"dE={v['d_E']:.3g} dref={v['d_ref']:.3g}", v["refs_used"], flush=True)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=HERE / "THREEWAY.csv")
    p.add_argument("--plecs", default=None, help="PLECS XML-RPC URL (default: PLECS_RPC / tools.local.json; '' disables)")
    p.add_argument("--cases", default="", help="comma-separated subset (default: every row of the table)")
    a = p.parse_args(argv)
    TMP.mkdir(parents=True, exist_ok=True)
    for k in ("TMP", "TEMP", "TMPDIR"):
        os.environ[k] = str(TMP)
    tempfile.tempdir = str(TMP)
    table = cases()
    names = [n for n in a.cases.split(",") if n] or list(table)
    unknown = [n for n in names if n not in table]
    if unknown:
        p.error(f"unknown case(s) {unknown}; the table is {TABLE}")
    rows = run_cases([table[n] for n in names], a.plecs if a.plecs is not None else TP.plecs_rpc())
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    from tests.xval.metrics import PASS
    print(a.out)
    return 0 if all(r["verdict"] in PASS for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
