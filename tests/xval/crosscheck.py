"""Engine vs independent reference vs SIMPLIS / ngspice / PLECS: one row per case and quantity.

Reads completed runner directories (cases.csv, metrics.csv and the per-case *_values.npz written by
compare.py) and writes, without launching any simulator:
  <out>/crosscheck.csv  one row per (group, case, signal, quantity): all columns, deviations, verdict
  <out>/events.csv      one row per (case, tool): event sequences and the event-time verdict
  <out>/coverage.csv    one row per inventory entry: status of each column
and prints the summary table and the findings list.

JUDGING RULE: the acceptance rule, metrics.three_way_verdict. Per (case, signal, quantity):
  references   every tool that returned a finite value with a finite measured error bar e_i (the row's `bar` x
               `scale`: 2 x last refinement difference + print allowance + settling residual; SIMPLIS-FX at least
               0.5 dB / 1 degree); a closed form c (bar 1e-12 |c|) if the case has one. A tool farther than 10 e_i
               from c is flagged "reference outside its bar" and left out.
  centre       c if it exists, else the median of the tools (mean of two).
  spread       d_ref = max_i (|r_i - centre| + e_i), floored at 1e-12 |centre| and the print resolution.
  verdict      IN if |E - centre| <= d_ref, NEAR if <= 10 d_ref, OUT otherwise. IN and NEAR pass.
               3 usable tools: the band is the verdict. 2 tools: the engine's second route (precision='full',
               engine_route_values.npz) must also agree with E within 10 d_ref (else ROUTE-OUT; NO-ROUTE when the
               second route was not run). 1 tool: SINGLE (not passed). 0 tools: NOREF (not runnable).
               Engine exception / invalid orbit while a tool ran: ENGINE-ERROR.
  waveforms    judged pointwise on the 257 matched phases (max over phases). Complex values: magnitude (dB) and
               phase (deg) judged separately, the worse decides.
  events       the engine's ordered event sequence must equal the majority of the tools' sequences (UNRESOLVED
               when the tools have no majority); event times then go through the same rule with e_i = the tool's
               event bar x span.
"""
import argparse
import ast
import csv
from collections import defaultdict
import math
from pathlib import Path
import statistics

import numpy as np

TOOLS = ("ngspice", "simplis", "plecs")
KIND = {"avg": "dc", "end": "dc", "Qrr": "dc", "rms": "rms", "min": "peak", "max": "peak", "swing": "peak",
        "wave": "waveform", "phasor": "complex", "fourier": "complex", "fourier-eform": "complex",
        "transfer": "complex", "trr": "event"}
FLOOR = {"dc": 1e-6, "rms": 1e-6, "peak": 1e-5, "waveform": 1e-5, "complex": 1e-6, "event": 1e-6}
ORDER = 10.
GROUPS = ("corpus", "analytic", "periodic", "device", "writer", "smallsignal", "general", "suite")
RULE = ("acceptance rule (metrics.three_way_verdict): centre = closed form, else median of the tools; "
        "d_ref = max_i(|r_i - centre| + e_i); IN |E - centre| <= d_ref, NEAR <= 10 d_ref, OUT otherwise; 2 tools need "
        "the second engine route within 10 d_ref; 1 tool = SINGLE (not passed); deviations below are relative to the "
        "largest |trace| of the signal (complex: dB / degrees)")


def read(path):
    # the raw event traces of long orbits (a 20 ms PFC orbit with 2000 switching periods) exceed the default csv
    # field limit of 128 kB
    csv.field_size_limit(2 ** 31 - 1)
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def parse_value(text):
    """Inverse of compare.compact for scalars and short vectors (None for 'maxabs=' summaries)."""
    if text in ("", None) or text.startswith("maxabs="):
        return None
    try:
        parts = [complex(p.replace(" ", "").replace("+-", "-")) for p in text.replace("(", "").replace(")", "").split("|")]
    except ValueError:
        return None
    a = np.array(parts)
    if not np.any(a.imag):
        a = a.real
    return a if len(a) > 1 else a[0]


def fmt(x, digits=4):
    if x is None:
        return ""
    if isinstance(x, str):
        return x
    a = np.atleast_1d(x)
    if a.size > 4:
        return f"max|.|={np.max(np.abs(a)):.{digits}g}"
    if np.iscomplexobj(a):
        return "|".join(f"{v.real:.12g}{v.imag:+.12g}j" for v in a)
    return "|".join(f"{v:.12g}" for v in a)


def short(status):
    s = (status or "").strip()
    if not s:
        return "not run"
    return s.split(":")[0] if s.startswith(("UnsupportedModel", "ValueError", "TypeError", "ConvergenceError")) else s


class Runs:
    def __init__(self, dirs):
        self.cases, self.rows, self.npz, self.where = {}, defaultdict(dict), {}, {}
        for d in map(Path, dirs):
            if not (d / "cases.csv").is_file():
                continue
            for r in read(d / "cases.csv"):
                key = r["group"], r["case"]
                merged = self.cases.setdefault(key, {})
                for k, v in r.items():
                    if v != "" or k not in merged:
                        merged[k] = v
                self.where.setdefault(key, []).append(d)
            if (d / "metrics.csv").is_file():
                for r in read(d / "metrics.csv"):
                    q = r["quantity"] + (f"@{num(r['hz']):.6g}Hz" if r.get("hz") else "")
                    self.rows[r["group"], r["case"], r["signal"], q][r["tool"]] = r

    def values(self, key, who):
        group, case = key
        for d in self.where.get(key, []):
            f = d / ("smallsignal" if group == "smallsignal" else group) / case / f"{who}_values.npz"
            if f.is_file():
                if f not in self.npz:
                    with np.load(f) as z:
                        self.npz[f] = {k: z[k] for k in z.files}
                return self.npz[f]
        return {}


def deviation(a, b):
    if a is None or b is None:
        return math.nan
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b))))


ORDER_BAD = ("ENGINE-ERROR", "OUT", "ROUTE-OUT", "UNRESOLVED", "NO-ROUTE", "SINGLE", "NOREF", "NEAR", "IN")
EPS = {"simplis": 1e-6, "plecs": 1e-12, "ngspice": 3e-11}     # print / round-off allowance relative to scale


def worst(verdicts):
    vs = [v for v in verdicts if v in ORDER_BAD]
    return min(vs, key=ORDER_BAD.index) if vs else ""


def judge_row(key, tools, runs):
    from .metrics import three_way_verdict, three_way_complex
    group, case, signal, quantity = key
    base = quantity.split("@")[0]
    kind = KIND.get(base, "dc")
    first = next(iter(tools.values()))
    k = f"{signal}|{base}"
    at_hz = "@" in quantity
    def stored(who, row_text):
        z = {} if at_hz else runs.values((group, case), who)
        return z[k] if k in z else parse_value(row_text) if row_text is not None else None
    eng = stored("engine", first.get("engine", ""))
    if first.get("engine", "") == "" and not runs.values((group, case), "engine"):
        eng = None
    route_npz = runs.values((group, case), "engine_route")
    route = route_npz.get(k) if not at_hz else None
    theory = stored("theory", first.get("theory", "")) if first.get("theory", "") != "" or \
        k in runs.values((group, case), "theory") else None
    scale = max(max(num(r["scale"]) for r in tools.values()), 1e-300)
    refs, vals, status = {}, {}, {}
    for t, r in tools.items():
        v = stored(t, r.get("external", ""))
        vals[t] = v
        bar = num(r.get("bar")) * num(r["scale"])
        status[t] = r.get("reference_status", "measured")
        refs[t] = (v, bar)
    floor = max((EPS.get(t, 0.) * scale for t in tools), default=0.)
    is_complex = any(np.iscomplexobj(np.asarray(x)) for x in [eng, theory, *vals.values()] if x is not None)
    if is_complex:
        measured = refs
        if base == "phasor":
            measured = {t: (v, runs.values((group, case), t+"_bars").get(k, e)) for t,(v,e) in refs.items()}
        mag, pha, res = three_way_complex(eng, measured, theory, route,
                                         fx_tools=("simplis",) if group == "smallsignal" else ())
        detail = (f"mag {mag['verdict']} dE {mag['d_E']:.3g} dB / dref {mag['d_ref']:.3g} dB; "
                  f"phase {pha['verdict']} dE {pha['d_E']:.3g} deg / dref {pha['d_ref']:.3g} deg")
        if "index" in res:
            detail += f"; worst sweep index {res['index']}"
        unit = "dB/deg"
    else:
        res = three_way_verdict(eng, refs, theory, route, floor=floor)
        detail = ""
        unit = "abs"
    out = dict(group=group, case=case, signal=signal, quantity=quantity, kind=kind, scale=scale,
               engine=fmt(eng), engine_route=fmt(route), theory=fmt(theory) if theory is not None else "")
    for t in TOOLS:
        out[t] = fmt(vals.get(t)) if t in tools else ""
        out[t + "_bar"] = refs[t][1] / scale if t in refs and math.isfinite(refs[t][1]) else ""
        out[t + "_status"] = status.get(t, "")
    out.update(verdict=res["verdict"], band=res["band"], refs=res["refs_used"], n_refs=res["n_refs"],
               flagged=res["flagged"], uncertified=",".join(t for t in res["refs_used"].split(",")
                                                             if t and status.get(t) == "uncertified"),
               units=unit, d_ref=res["d_ref"] / (1 if is_complex else scale),
               d_E=res["d_E"] / (1 if is_complex else scale),
               route_dev=res["route_dev"] / (1 if is_complex else scale), detail=detail)
    for t in TOOLS:
        out[f"{t}_settings"] = tools[t].get("settings", "") if t in tools else ""
    return out


def parse_trace(text):
    try:
        return ast.literal_eval(text) if text else []
    except (ValueError, SyntaxError):
        return None


def _compact(trace):
    """count, 12-hex digest of the full text and the first three events of an event sequence"""
    if not trace:
        return "" if trace is None else "n=0"
    import hashlib
    digest = hashlib.sha256(repr(trace).encode()).hexdigest()[:12]
    head = ", ".join(f"{e[0]:.9g} {e[1]}" for e in trace[:3])
    return f"n={len(trace)} sha={digest} first=[{head}{', ...' if len(trace) > 3 else ''}]"


def _first_difference(a, b):
    """index and the two entries where the label sequences of a (engine) and b (tool) first differ"""
    a, b = a or [], b or []
    for k, (x, y) in enumerate(zip(a, b)):
        if x[1] != y[1]:
            return f"#{k}: engine {x[0]:.9g} {x[1]} / tool {y[0]:.9g} {y[1]}"
    if len(a) != len(b):
        k = min(len(a), len(b))
        extra = (a if len(a) > len(b) else b)[k]
        return f"#{k}: {'engine' if len(a) > len(b) else 'tool'} has more ({len(a)} vs {len(b)}), next {extra[0]:.9g} {extra[1]}"
    return "labels equal"


def write_event_files(folder, events):
    """events/<group>__<case>.csv: every event of the engine and of each tool, one row each"""
    folder.mkdir(parents=True, exist_ok=True)
    for r in events:
        full = r.pop("_full", None)
        if full is None:
            continue
        rows = [dict(source=who, index=k, time=repr(float(e[0])), label=str(e[1]))
                for who, trace in full.items() for k, e in enumerate(trace)]
        name = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in f"{r['group']}__{r['case']}")
        write(folder / (name + ".csv"), rows or [dict(source="", index="", time="", label="")])


def judge_events(key, c):
    """One row per case. Each tool's event trace is compared with the engine's trace grouped at that tool's own time
    resolution (compare.event_comparison): the engine's sequence must equal the majority of the tools (UNRESOLVED
    when 'same' and 'different' tie). Event times then go through three_way_verdict over the largest group of
    agreeing tools whose resolution groups the engine's events identically (e_i = the tool's event bar x span)."""
    from .metrics import three_way_verdict
    status = {t: c.get(t + "_events") for t in TOOLS if c.get(t + "_events") in ("same", "different")}
    traces = {t: parse_trace(c.get(t + "_event_trace", "")) for t in status}
    status = {t: v for t, v in status.items() if traces[t] is not None}
    if not status:
        return []
    # The full sequences go to their own file per case (events/<group>__<case>.csv, written by main); the row
    # keeps a compact form - count, digest, first events - and WHERE each tool's sequence first differs from the
    # engine's, so a long orbit (2000 switching periods) does not become one huge CSV field.
    row = dict(group=key[0], case=key[1], kind="events",
               **{t + "_trace": _compact(traces.get(t)) for t in TOOLS},
               **{t + "_engine_trace": _compact(parse_trace(c.get(t + "_engine_trace", ""))) for t in TOOLS},
               first_difference="; ".join(f"{t}: {_first_difference(parse_trace(c.get(t + '_engine_trace', '')), traces[t])}"
                                          for t in sorted(status) if status[t] == "different"))
    row["_full"] = {"engine": parse_trace(c.get("engine_raw_events", "")) or [],
                    **{t: traces[t] for t in status},
                    **{t + "_engine": parse_trace(c.get(t + "_engine_trace", "")) or [] for t in status}}
    same = [t for t, v in status.items() if v == "same"]
    differ = [t for t, v in status.items() if v == "different"]
    if 2 * len(same) <= len(status):
        verdict = "UNRESOLVED" if 2 * len(same) == len(status) else ("SINGLE" if len(status) == 1 else "OUT")
        row.update(verdict=verdict, band="OUT", n_refs=len(status), refs=",".join(sorted(status)),
                   reason=f"engine sequence differs from {','.join(differ)}; equal to {','.join(same) or 'none'}")
        return [row]
    span = num(c.get("span")) or 1.
    groups = defaultdict(list)
    for t in same:
        groups[c.get(t + "_engine_trace", "")].append(t)
    best = max(groups, key=lambda g: (len(groups[g]), len(parse_trace(g) or [])))
    agree = groups[best]
    engine = parse_trace(best) or []
    raw, other = parse_trace(c.get("engine_raw_events", "")), parse_trace(c.get("engine_route_raw_events", ""))
    def route_check(res):
        if res["n_refs"] != 2 or res["band"] == "OUT":
            return res["verdict"] if res["n_refs"] != 2 else res["band"]
        if other is None or c.get("engine_route_raw_events") is None:
            return "NO-ROUTE"
        if [n for _, n in raw or []] != [n for _, n in other]:
            return "ROUTE-OUT"
        dev = max((abs(x[0] - y[0]) for x, y in zip(raw, other)), default=0.)
        res["route_dev"] = dev
        return "ROUTE-OUT" if dev > 10 * res["d_ref"] else res["band"]
    if not engine:
        res = dict(n_refs=len(agree), band="IN", d_ref=0., route_dev=math.nan,
                   verdict="IN" if len(agree) >= 3 else "SINGLE")
        res["verdict"] = route_check(res)
        row.update(verdict=res["verdict"], band="IN", n_refs=len(agree), refs=",".join(sorted(agree)),
                   reason="no events, as the tools")
        return [row]
    refs = {t: (np.array([e[0] for e in traces[t]]), num(c.get(t + "_event_bar")) * span) for t in agree}
    res = three_way_verdict(np.array([e[0] for e in engine]), refs, None, None)
    res["verdict"] = route_check(res)
    row.update(route_dev=res["route_dev"] / span if math.isfinite(res["route_dev"]) else "",
               verdict=res["verdict"], band=res["band"], n_refs=res["n_refs"], refs=res["refs_used"],
               d_ref=res["d_ref"] / span, d_E=res["d_E"] / span,
               reason=f"same sequence as {','.join(sorted(same))}; times judged over {','.join(sorted(agree))}"
                      + (f"; {','.join(differ)} differ" if differ else ""))
    return [row]


def coverage(runs, inventory, rows, events):
    out = []
    for key in inventory:
        c = runs.cases.get(key, {})
        mine = [r for r in rows if (r["group"], r["case"]) == key] + [e for e in events if (e["group"], e["case"]) == key]
        row = dict(group=key[0], case=key[1], engine=short(c.get("engine")), engine_route=short(c.get("engine_route")))
        for t in TOOLS:
            row[t] = short(c.get(t, "")) or "not run"
            row[t + "_quantities"] = sum(1 for k, v in runs.rows.items() if k[:2] == key and t in v)
        for v in ORDER_BAD:
            row[v] = sum(r.get("verdict") == v for r in mine)
        row["verdict"] = worst(r.get("verdict") for r in mine) or "NOREF"
        out.append(row)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--summary", type=Path)
    a = p.parse_args()
    runs = Runs(a.runs)
    inventory = sorted((k for k in runs.cases if any(runs.cases[k].get(f) for f in ("engine", *TOOLS))),
                       key=lambda k: (GROUPS.index(k[0]) if k[0] in GROUPS else 99, k[1]))
    rows = [judge_row(key, tools, runs) for key, tools in sorted(runs.rows.items())]
    events = [r for key in inventory for r in judge_events(key, runs.cases[key])]
    for key in inventory:
        c = runs.cases[key]
        if c.get("engine") != "ok" or c.get("engine_route", "ok") not in ("ok", ""):
            rows.append(dict(group=key[0], case=key[1], signal="-", quantity="engine status", kind="engine",
                             engine=c.get("engine"), verdict="ENGINE-ERROR", detail="engine exception or invalid orbit"))
    cover = coverage(runs, inventory, rows, events)
    write(a.out / "crosscheck.csv", rows)
    write_event_files(a.out / "events", events)
    write(a.out / "events.csv", events)
    write(a.out / "coverage.csv", cover)
    text = "\n".join(summary(rows, events, cover)) + "\n"
    if a.summary:
        a.summary.write_text(text, encoding="utf-8")
    print(text)
    return int(not inventory or not rows or any(r["verdict"] in ("OUT", "ROUTE-OUT", "ENGINE-ERROR")
                                               for r in rows + events))


def _g(x, f=".3g"):
    v = num(x)
    return format(v, f) if math.isfinite(v) else "-"


def summary(rows, events, cover):
    cols = ("IN", "NEAR", "OUT", "ROUTE-OUT", "ENGINE-ERROR", "UNRESOLVED", "NO-ROUTE", "SINGLE", "NOREF")
    lines = ["### Cases (verdict of a case = its worst quantity)", "",
             "| group | cases | with ngspice | with SIMPLIS | with PLECS | " + " | ".join(cols) + " |",
             "|---|" + "---|" * (4 + len(cols))]
    tot = defaultdict(int)
    for g in GROUPS:
        cs = [c for c in cover if c["group"] == g]
        if not cs:
            continue
        vals = dict(cases=len(cs), **{t: sum(c[t + "_quantities"] > 0 for c in cs) for t in TOOLS},
                    **{v: sum(c["verdict"] == v for c in cs) for v in cols})
        for k, v in vals.items():
            tot[k] += v
        lines.append(f"| {g} | {vals['cases']} | {vals['ngspice']} | {vals['simplis']} | {vals['plecs']} | "
                     + " | ".join(str(vals[v]) for v in cols) + " |")
    lines.append(f"| total | {tot['cases']} | {tot['ngspice']} | {tot['simplis']} | {tot['plecs']} | "
                 + " | ".join(str(tot[v]) for v in cols) + " |")
    lines += ["", "### Quantities (one row per case, signal and quantity; plus one event row per case)", "",
              "| group | rows | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
    tot = defaultdict(int)
    for g in GROUPS:
        rs = [r for r in rows + events if r["group"] == g]
        if not rs:
            continue
        vals = {v: sum(r.get("verdict") == v for r in rs) for v in cols}
        tot["rows"] += len(rs)
        for k, v in vals.items():
            tot[k] += v
        lines.append(f"| {g} | {len(rs)} | " + " | ".join(str(vals[v]) for v in cols) + " |")
    lines.append(f"| total | {tot['rows']} | " + " | ".join(str(tot[v]) for v in cols) + " |")
    lines += ["", RULE, "", "### Failed quantities (OUT, ROUTE-OUT, ENGINE-ERROR, UNRESOLVED)", ""]
    for r in rows + events:
        if r.get("verdict") in ("OUT", "ROUTE-OUT", "ENGINE-ERROR", "UNRESOLVED"):
            if r.get("kind") == "events":
                lines.append(f"- {r['group']}/{r['case']} events: {r['verdict']}; {r.get('reason', '')}; "
                             f"dE {_g(r.get('d_E'))} dref {_g(r.get('d_ref'))}")
            else:
                lines.append(f"- {r['group']}/{r['case']} {r['signal']} {r['quantity']}: {r['verdict']} "
                             f"(refs {r.get('refs') or '-'}{'; flagged ' + r['flagged'] if r.get('flagged') else ''}) "
                             f"dE {_g(r.get('d_E'))} dref {_g(r.get('d_ref'))} route {_g(r.get('route_dev'))} "
                             f"{r.get('units', '')}; engine {str(r.get('engine'))[:60]} theory {r.get('theory') or '-'} "
                             f"ngspice {r.get('ngspice') or '-'} simplis {r.get('simplis') or '-'} plecs {r.get('plecs') or '-'}"
                             + (f"; {r['detail']}" if r.get("detail") else ""))
    lines += ["", "### Cases with SINGLE / NOREF / NO-ROUTE quantities (not passed, not failed)", ""]
    for c in cover:
        n = {v: c[v] for v in ("SINGLE", "NOREF", "NO-ROUTE") if c[v]}
        if n:
            lines.append(f"- {c['group']}/{c['case']}: " + ", ".join(f"{k} {v}" for k, v in n.items())
                         + f" (case verdict {c['verdict']})")
    lines += ["", "### Tools that did not return a value", ""]
    for c in cover:
        for t in TOOLS:
            if c[t + "_quantities"] == 0:
                lines.append(f"- {c['group']}/{c['case']} {t}: {str(c[t])[:160]}")
    return lines


if __name__ == "__main__":
    raise SystemExit(main())
