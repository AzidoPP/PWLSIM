"""Tables of the general-engine baseline and the diff of a re-run against the stored baseline.

Reads one re-run directory written by tests/elements/rerun_baseline.ps1:
  <run>/xval/{crosscheck,events,coverage}.csv   judged xval corpus (tests.xval.crosscheck)
  <run>/THREEWAY.csv                             element three-way table (tests/elements/threeway.py)
  <run>/steps.csv                                every step of the re-run with its exit code
and writes <run>/RESULTS.md, <run>/RESULTS.csv and <run>/DIFF.md. With --update the run becomes the stored
baseline: tests/elements/baseline/*, tests/elements/RESULTS.md, tests/elements/RESULTS.csv, tests/elements/THREEWAY.csv.

Exit code: 0 no regression against the stored baseline; 1 regression (a quantity or case moved to a worse verdict,
a case or quantity disappeared, or with --strict a failed verdict, engine change or lost reference); 2 the run is
incomplete (a step failed).

An engine change is an engine value (or second-route value) that moved by more than the reference spread of its
quantity: the stored d_ref (complex quantities: the magnitude and phase d_ref of the row's detail).  A row without
d_ref takes the lower bound three_way_verdict gives every d_ref, 1e-12 of the signal's scale.  Smaller moves are
listed in DIFF.md with the largest relative change and do not fail a strict run.
"""
import argparse
import cmath
import csv
import fnmatch
import math
from pathlib import Path
import re
import shutil
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE / "baseline"
ORDER = ("ENGINE-ERROR", "OUT", "ROUTE-OUT", "UNRESOLVED", "NO-ROUTE", "SINGLE", "NOREF", "NEAR", "IN")
PASSED = ("IN", "NEAR")
FAILED = ("ENGINE-ERROR", "OUT", "ROUTE-OUT")
GROUPS = ("corpus", "analytic", "periodic", "device", "writer", "smallsignal", "general", "suite")


def read(path):
    path = Path(path)
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows, fields=None):
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields or list(dict.fromkeys(k for r in rows for k in r)),
                           lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def g(x, f=".3g"):
    v = num(x)
    return format(v, f) if math.isfinite(v) else "-"


def causes():
    """Known causes, kept by hand in baseline/KNOWN_CAUSES.csv: group, case, signal (glob), cause."""
    return read(BASE / "KNOWN_CAUSES.csv")


def cause_of(r, known):
    for k in known:
        if k["group"] == r["group"] and fnmatch.fnmatch(r["case"], k["case"]) and \
                fnmatch.fnmatch(r.get("signal", "events") or "events", k["signal"]):
            return k["cause"]
    return "not analysed"


def key(r):
    return r["group"], r["case"], r.get("signal", "events") or "events", r.get("quantity", "events") or "events"


_DETAIL_BARS = re.compile(r"mag .*?dref (\S+) dB; phase .*?dref (\S+) deg")


def engine_numbers(text):
    """(numbers, summary) of an engine cell written by compare.compact / crosscheck.fmt: the values, or for a
    'max|.|=' / 'maxabs=' cell its largest magnitude only (summary True); None when the cell holds no number."""
    text = (text or "").strip()
    for prefix in ("max|.|=", "maxabs="):
        if text.startswith(prefix):
            value = num(text[len(prefix):])
            return ([value], True) if math.isfinite(value) else None
    try:
        values = [complex(p.replace(" ", "").replace("+-", "-")) for p in
                  text.replace("(", "").replace(")", "").split("|")]
    except ValueError:
        return None
    if not values or not all(cmath.isfinite(v) for v in values):
        return None
    return values, False


def change_bars(old, new):
    """(absolute bar, magnitude bar in dB, phase bar in degrees) of a quantity: the stored reference spread d_ref
    (the re-run's when the stored row has none), for a complex quantity the d_ref of magnitude and phase; without
    d_ref the lower bound of every d_ref in three_way_verdict, 1e-12 of the signal's scale."""
    bar = next((v for v in (num(old.get("d_ref")), num(new.get("d_ref"))) if math.isfinite(v)), math.nan)
    detail = next((m for m in (_DETAIL_BARS.search(r.get("detail") or "") for r in (old, new)) if m), None)
    if detail:
        return bar, num(detail.group(1)), num(detail.group(2))
    if not math.isfinite(bar):
        scale = num(old.get("scale"))
        bar = 1e-12 * scale if math.isfinite(scale) else math.nan
    return bar, math.nan, math.nan


def engine_move(old_text, new_text, bars, complex_units):
    """(beyond, relative) of one engine cell: whether it moved beyond its bars (change_bars), and its largest
    change relative to the larger magnitude of the two values.  A cell that holds no number in one of the runs,
    or a different number of values, has moved beyond."""
    if old_text == new_text:
        return False, 0.
    a, b = engine_numbers(old_text), engine_numbers(new_text)
    if a is None or b is None or a[1] != b[1] or len(a[0]) != len(b[0]):
        return True, math.inf
    bar, bar_db, bar_deg = bars
    beyond, relative = False, 0.
    for x, y in zip(a[0], b[0]):
        size = max(abs(x), abs(y))
        relative = max(relative, abs(y - x) / size if size else 0.)
        if complex_units:
            db = abs(20. * math.log10(max(abs(y), 1e-300) / max(abs(x), 1e-300)))
            deg = 0. if a[1] or not (x and y) else abs(math.degrees(cmath.phase(y / x)))
            beyond = beyond or not (db <= bar_db and deg <= bar_deg)
        else:
            if not math.isfinite(bar):
                bar = 1e-12 * size
            beyond = beyond or not abs(y - x) <= bar
    return beyond, relative


def tables(run):
    run = Path(run)
    xr = read(run / "xval" / "crosscheck.csv") + [dict(e, signal="events", quantity="events")
                                                  for e in read(run / "xval" / "events.csv")]
    cover = read(run / "xval" / "coverage.csv")
    three = read(run / "THREEWAY.csv")
    steps = read(run / "steps.csv")
    return xr, cover, three, steps


def results(run, xr, cover, three, steps):
    known = causes()
    lines = ["# General-engine baseline: three-way results", "",
             "Generated by `tests/elements/baseline.py` from the re-run directory written by `tests/elements/rerun_baseline.ps1`;",
             "do not edit by hand. Acceptance rule: `tests.xval.metrics.three_way_verdict`. IN and NEAR pass and are counted",
             "separately; OUT / ROUTE-OUT / ENGINE-ERROR fail; SINGLE (one usable reference tool), NO-ROUTE (two tools,",
             "no second engine route), NOREF (no tool value) and UNRESOLVED (the tools disagree on a discrete outcome)",
             "are neither passed nor failed. Error bars: tests/xval/README.md, section Acceptance rule.", ""]
    env = read(run / "environment.csv")
    if env:
        e = env[0]
        lines += [f"Engine `pwlsim {e.get('engine_version', '?')}` (backend {e.get('backend', '?')}; Python "
                  f"{e.get('python', '?')}, numpy {e.get('numpy', '?')}, scipy {e.get('scipy', '?')}); ngspice "
                  f"`{e.get('ngspice_version', '?')}`; SIMPLIS `{e.get('simplis', '?')}`; PLECS `{e.get('plecs_version', '?')}`.", ""]
    lines += ["## Steps", "", "| step | exit code | minutes | note |", "|---|---|---|---|"]
    for s in steps:
        lines.append(f"| {s['step']} | {s['rc']} | {g(s.get('minutes'), '.1f')} | {s.get('note', '')} |")
    cols = ORDER[::-1]
    lines += ["", "## xval corpus, per case (a case takes its worst quantity)", "",
              "| group | cases | with ngspice | with SIMPLIS | with PLECS | " + " | ".join(cols) + " |",
              "|---|" + "---|" * (4 + len(cols))]
    tot = {}
    for grp in GROUPS:
        cs = [c for c in cover if c["group"] == grp]
        if not cs:
            continue
        vals = dict(cases=len(cs), **{t: sum(int(c[t + "_quantities"] or 0) > 0 for c in cs)
                                      for t in ("ngspice", "simplis", "plecs")},
                    **{v: sum(c["verdict"] == v for c in cs) for v in cols})
        for k, v in vals.items():
            tot[k] = tot.get(k, 0) + v
        lines.append(f"| {grp} | {vals['cases']} | {vals['ngspice']} | {vals['simplis']} | {vals['plecs']} | "
                     + " | ".join(str(vals[v]) for v in cols) + " |")
    if tot:
        lines.append(f"| total | {tot['cases']} | {tot['ngspice']} | {tot['simplis']} | {tot['plecs']} | "
                     + " | ".join(str(tot[v]) for v in cols) + " |")
    lines += ["", "## xval corpus, per quantity", "", "| group | quantities | " + " | ".join(cols) + " |",
              "|---|---|" + "---|" * len(cols)]
    tot = {}
    for grp in GROUPS:
        rs = [r for r in xr if r["group"] == grp]
        if not rs:
            continue
        vals = {v: sum(r.get("verdict") == v for r in rs) for v in cols}
        tot["n"] = tot.get("n", 0) + len(rs)
        for k, v in vals.items():
            tot[k] = tot.get(k, 0) + v
        lines.append(f"| {grp} | {len(rs)} | " + " | ".join(str(vals[v]) for v in cols) + " |")
    if tot:
        lines.append(f"| total | {tot['n']} | " + " | ".join(str(tot[v]) for v in cols) + " |")
    lines += ["", "## Element three-way table (tests/elements/THREEWAY.csv)", "",
              "| case | closed form | engine | 2nd route | ngspice +- bar | SIMPLIS +- bar | PLECS +- bar | d_E | d_ref | verdict |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for r in three:
        cell = lambda t: (f"{r[t]} +- {g(r[t + '_bar'])}" if r.get(t + "_bar") else r.get(t, ""))
        lines.append(f"| {r['case']} | {r['closed_form']} | {r['engine']} | {r['engine_route']} | {cell('ngspice')} | "
                     f"{cell('simplis')} | {cell('plecs')} | {g(r['d_E'])} | {g(r['d_ref'])} | {r['verdict']} |")
    lines += ["", "## Failed quantities (OUT / ROUTE-OUT / ENGINE-ERROR) and unresolved discrete outcomes", "",
              "Deviations relative to the largest |trace| of the signal (complex quantities: dB / degrees).", "",
              "| case | signal | quantity | verdict | refs (flagged) | d_E | d_ref | route | cause as far as known |",
              "|---|---|---|---|---|---|---|---|---|"]
    for r in xr:
        if r.get("verdict") in FAILED + ("UNRESOLVED",):
            fl = f" ({r['flagged']})" if r.get("flagged") else ""
            lines.append(f"| {r['group']}/{r['case']} | {r.get('signal', '')} | {r.get('quantity', '')} | {r['verdict']} | "
                         f"{r.get('refs', '')}{fl} | {g(r.get('d_E'))} | {g(r.get('d_ref'))} | {g(r.get('route_dev'))} | "
                         f"{cause_of(r, known)} |")
    for r in three:
        if r["verdict"] in FAILED:
            lines.append(f"| elements/{r['case']} | v(out) | end | {r['verdict']} | {r['refs']} | {g(r['d_E'])} | "
                         f"{g(r['d_ref'])} | {g(r['route_dev'])} | {cause_of(dict(group='elements', case=r['case'], signal='v(out)'), known)} |")
    lines += ["", "## NEAR quantities (passed, listed separately)", "",
              "| case | signal | quantity | refs | d_E | d_ref | cause as far as known |", "|---|---|---|---|---|---|---|"]
    for r in xr:
        if r.get("verdict") == "NEAR":
            lines.append(f"| {r['group']}/{r['case']} | {r.get('signal', '')} | {r.get('quantity', '')} | {r.get('refs', '')} | "
                         f"{g(r.get('d_E'))} | {g(r.get('d_ref'))} | {cause_of(r, known)} |")
    two = {}
    for r in xr:
        if r.get("verdict") in PASSED and str(r.get("n_refs")) == "2":
            two.setdefault((r["group"], r["case"], r.get("refs", "")), 0)
            two[r["group"], r["case"], r.get("refs", "")] += 1
    lines += ["", "## Passed with two references (second engine route checked within 10 d_ref)", "",
              "| case | references | quantities |", "|---|---|---|"]
    for (grp, case, refs), n in sorted(two.items()):
        lines.append(f"| {grp}/{case} | {refs} | {n} |")
    lines += ["", "## Not passed, not failed (SINGLE / NO-ROUTE / NOREF): per case", "",
              "| case | SINGLE | NO-ROUTE | NOREF | tools without a value | reason as far as known |", "|---|---|---|---|---|---|"]
    for c in cover:
        if any(int(c.get(v) or 0) for v in ("SINGLE", "NO-ROUTE", "NOREF")):
            missing = ", ".join(f"{t}: {c[t][:70]}" for t in ("ngspice", "simplis", "plecs") if int(c[t + "_quantities"] or 0) == 0)
            lines.append(f"| {c['group']}/{c['case']} | {c['SINGLE']} | {c['NO-ROUTE']} | {c['NOREF']} | {missing or '-'} | "
                         f"{cause_of(dict(group=c['group'], case=c['case'], signal='*not-passed*'), known)} |")
    flagged = {}
    for r in xr:
        for t in filter(None, (r.get("flagged") or "").split(",")):
            flagged.setdefault((r["group"], r["case"], t), 0)
            flagged[r["group"], r["case"], t] += 1
    lines += ["", "## References outside their own bar from the closed form (left out of d_ref)", "",
              "| case | tool | quantities | cause as far as known |", "|---|---|---|---|"]
    for (grp, case, t), n in sorted(flagged.items()):
        lines.append(f"| {grp}/{case} | {t} | {n} | {cause_of(dict(group=grp, case=case, signal='*flag-' + t), known)} |")
    return "\n".join(lines) + "\n"


def results_csv(cover, three, steps):
    rows = []
    for c in cover:
        rows.append(dict(suite="xval", group=c["group"], case=c["case"], engine=c["engine"],
                         engine_route=c.get("engine_route", ""), ngspice=c["ngspice"], simplis=c["simplis"],
                         plecs=c["plecs"], verdict=c["verdict"],
                         **{v: c.get(v, "") for v in ORDER[::-1]}))
    for r in three:
        rows.append(dict(suite="threeway", group="elements", case=r["case"], engine=r["engine"],
                         engine_route=r["engine_route"], ngspice=r["ngspice"], simplis=r["simplis"], plecs=r["plecs"],
                         verdict=r["verdict"]))
    for s in steps:
        if s["step"] == "element-tests":
            rows.append(dict(suite="engine-only", group="elements", case="tests/test_elements.py (closed forms)",
                             engine="pass" if s["rc"] == "0" else f"rc {s['rc']}", verdict="ENGINE-ONLY"))
    return rows


def references(cover, three):
    """the reference tools of every case: xval cases, the tools with at least one judged quantity
    (coverage.csv); element cases, the tools the verdict used (THREEWAY.csv 'refs')"""
    out = {}
    for c in cover:
        out[c["group"], c["case"]] = {t for t in ("ngspice", "simplis", "plecs")
                                      if int(c.get(t + "_quantities") or 0) > 0}
    for r in three:
        out["elements", r["case"]] = set(filter(None, (r.get("refs") or "").split(",")))
    return out


def diff(xr, cover, three, strict):
    old_x = {key(r): r for r in read(BASE / "crosscheck.csv") + [dict(e, signal="events", quantity="events")
                                                                  for e in read(BASE / "events.csv")]}
    old_c = {(c["group"], c["case"]): c for c in read(BASE / "coverage.csv")}
    old_t = {r["case"]: r for r in read(BASE / "THREEWAY.csv")}
    if not old_x or not old_t or not old_c:
        return ["Incomplete stored baseline."], 2
    worse, better, changed, moved, missing, lost = [], [], [], [], [], []
    largest = [0.]
    rank = lambda v: ORDER.index(v) if v in ORDER else -1

    def compare_engine(name, o, n):
        bars = change_bars(o, n)
        beyond, relative = False, 0.
        for column in ("engine", "engine_route"):
            b, r = engine_move(o.get(column), n.get(column), bars, math.isfinite(bars[1]))
            beyond, relative = beyond or b, max(relative, r)
        if relative == 0. and not beyond:
            return
        largest[0] = max(largest[0], relative)
        line = (f"- {name}: engine {o.get('engine')} -> {n.get('engine')} (relative change {g(relative)}, "
                f"d_ref {g(bars[0]) if not math.isfinite(bars[1]) else g(bars[1]) + ' dB / ' + g(bars[2]) + ' deg'})")
        (changed if beyond else moved).append(line)
    new_x = {key(r): r for r in xr}
    cases = {(c["group"], c["case"]): c for c in cover}
    elements = {r["case"]: r for r in three}
    if len(new_x) != len(xr) or len(cases) != len(cover) or len(elements) != len(three):
        return ["Duplicate quantity or case in the re-run."], 2
    missing.extend(f"- elements/{name}: missing" for name in sorted(old_t.keys() - elements.keys()))
    missing.extend(f"- {'/'.join(k)}: missing case" for k in sorted(old_c.keys() - cases.keys()))
    failed = [f"- {'/'.join(k)}: {r.get('verdict')}" for data in
              (new_x, cases, {("elements", name): r for name, r in elements.items()})
              for k, r in data.items() if r.get("verdict") in FAILED or r.get("verdict") not in ORDER]
    for k, o in old_x.items():
        n = new_x.get(k)
        if n is None:
            missing.append(f"- {'/'.join(k)}: missing in the re-run (was {o.get('verdict')})")
            continue
        if rank(n.get("verdict")) < rank(o.get("verdict")):
            worse.append(f"- {'/'.join(k)}: {o.get('verdict')} -> {n.get('verdict')} (d_E {g(o.get('d_E'))} -> {g(n.get('d_E'))}, "
                         f"d_ref {g(o.get('d_ref'))} -> {g(n.get('d_ref'))})")
        elif rank(n.get("verdict")) > rank(o.get("verdict")):
            better.append(f"- {'/'.join(k)}: {o.get('verdict')} -> {n.get('verdict')}")
        if k[2] != "events":
            compare_engine("/".join(k), o, n)
    new_keys = [k for k in new_x if k not in old_x]
    for c in cover:
        o = old_c.get((c["group"], c["case"]))
        if o and rank(c["verdict"]) < rank(o["verdict"]):
            worse.append(f"- case {c['group']}/{c['case']}: {o['verdict']} -> {c['verdict']}")
    for r in three:
        o = old_t.get(r["case"])
        if o is None:
            continue
        if rank(r["verdict"]) < rank(o["verdict"]):
            worse.append(f"- elements/{r['case']}: {o['verdict']} -> {r['verdict']}")
        compare_engine(f"elements/{r['case']}", o, r)
    now = references(cover, three)
    for k, tools in sorted(references(list(old_c.values()), list(old_t.values())).items()):
        gone = tools - now.get(k, set())
        if k in now and gone:
            lost.append(f"- {'/'.join(k)}: {len(tools)} -> {len(now[k])} reference tools (lost {', '.join(sorted(gone))})")
    lines = ["# Diff against the stored baseline (tests/elements/baseline)", "",
             f"worse {len(worse)}, missing {len(missing)}, references lost {len(lost)}, better {len(better)}, "
             f"new quantities {len(new_keys)}, engine values changed beyond d_ref {len(changed)}, moved within d_ref "
             f"{len(moved)} (largest relative change {g(largest[0])})", ""]
    for title, items in (("Worse", worse), ("Missing", missing), ("References lost", lost), ("Better", better),
                         ("Engine values changed beyond d_ref", changed), ("Engine values moved within d_ref", moved)):
        lines += [f"## {title}", ""] + (items or ["- none"]) + [""]
    if new_keys:
        lines += ["## New quantities", ""] + [f"- {'/'.join(k)}: {new_x[k].get('verdict')}" for k in new_keys] + [""]
    added = [f"- elements/{name}: {elements[name]['verdict']}" for name in sorted(elements.keys() - old_t.keys())]
    added.extend(f"- {'/'.join(k)}: {cases[k]['verdict']}" for k in sorted(cases.keys() - old_c.keys()))
    if added:
        lines += ["## New cases", ""] + added + [""]
    if failed:
        lines += ["## Failed verdicts", ""] + failed + [""]
    bad = bool(worse or missing or (strict and (changed or lost or failed)))
    return lines, 1 if bad else 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--update", action="store_true", help="make this run the stored baseline")
    p.add_argument("--strict", action="store_true",
                   help="a failed verdict, an engine value that moved beyond the reference spread d_ref of its "
                        "quantity, or a case that lost a reference tool is a regression too")
    p.add_argument("--csv-only", action="store_true", help="write CSV tables and print the diff to stdout")
    a = p.parse_args(argv)
    if a.csv_only and a.update:
        p.error("--update needs the complete report")
    xr, cover, three, steps = tables(a.run)
    incomplete = [s for s in steps if s["rc"] != "0"]
    required = {"judge", "element-tests", "acceptance-test", "threeway"}
    incomplete.extend(dict(step=name, rc="missing") for name in sorted(required - {s["step"] for s in steps}))
    text = results(a.run, xr, cover, three, steps)
    if not a.csv_only:
        (a.run / "RESULTS.md").write_text(text, encoding="utf-8")
    rows = results_csv(cover, three, steps)
    write(a.run / "RESULTS.csv", rows)
    lines, rc = diff(xr, cover, three, a.strict)
    if incomplete:
        lines = ["# INCOMPLETE RUN: " + ", ".join(f"{s['step']} rc {s['rc']}" for s in incomplete), ""] + lines
        rc = 2
    if not a.csv_only:
        (a.run / "DIFF.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines if a.csv_only else lines[:40]))
    if a.update:
        if rc == 2 or any(r["verdict"] in FAILED for r in xr + cover + three):
            print("refusing --update: incomplete run or failed verdict")
            return 2
        BASE.mkdir(exist_ok=True)
        for name in ("crosscheck.csv", "events.csv", "coverage.csv", "SUMMARY.md"):
            if (a.run / "xval" / name).is_file():
                shutil.copy2(a.run / "xval" / name, BASE / name)
        for name in ("THREEWAY.csv", "environment.csv"):
            if (a.run / name).is_file():
                shutil.copy2(a.run / name, BASE / name)
        if (a.run / "steps.csv").is_file():
            # the stored record keeps what each step was and its exit code; the minutes of a run stay in its report
            write(BASE / "steps.csv", [{k: s.get(k, "") for k in ("step", "rc", "note")}
                                       for s in read(a.run / "steps.csv")])
        shutil.copy2(a.run / "THREEWAY.csv", HERE / "THREEWAY.csv")
        (HERE / "RESULTS.md").write_text(text, encoding="utf-8")
        write(HERE / "RESULTS.csv", rows)
        print("baseline updated:", BASE)
        rc = 0
    if a.csv_only:
        print(f"RESULTS {a.run / 'RESULTS.csv'}  exit {rc}")
    else:
        print(f"RESULTS {a.run / 'RESULTS.md'}  DIFF {a.run / 'DIFF.md'}  exit {rc}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
