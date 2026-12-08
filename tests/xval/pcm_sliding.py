"""Peak-current buck with Filippov sliding: the engine against ngspice, SIMPLIS and PLECS.

Circuit (one deck, every tool): V_in 12 V, ideal switch S1 gated by the latch bit, ideal freewheeling diode, L 22 uH,
C 100 uF, load R1; a 100 kHz clock with a 50 % pulse sets a reset-dominant latch, a comparator resets it.  While
the set pulse lasts, a current reaching the threshold slides on it when the comparator has no hysteresis (the
comparator resets, the latch sets again at once).
* plain: ICOMP on the inductor current, IT = 2.8 A.
* comp (slope compensation): COMP on i_L (1 V/A through a 0 V sensor and an H source) plus a sawtooth
  m_a (t mod T) (PWL source with R=0), m_a = V_in / (2 L), threshold 2.8 A + m_a D T.
* The operating duty D is set by the load: R1 = D V_in / I_avg with I_avg of the period-1 orbit at duty D whose
  peak current is 2.8 A (plain, D <= 0.5: on until 2.8 A, sliding to T/2, off for T/2; otherwise on for D T).
* Comparator hysteresis h: 0 or 20 mV of the comparator input (0.02 A); the reviewer's point is R1 = 4 Ohm, plain.

Quantities: a transient from rest to T_END; end state (i_L, v_C) and, over the last WINDOW periods, the means of
v(o) and i_L (i_L by KCL from v(o): mean v / R + C (v(end) - v(start)) / span), the largest i_L.  Steady-state
rows: the engine's periodic attractor (info['attractor']) against the same window means of the tools, whose bar adds
the settling residual (change of the v(o) mean between the two halves of the window).

Each tool runs a refinement ladder (tests/xval/README.md); its bar is 2 x the last refinement difference plus its
print / round-off allowance, and the acceptance rule is metrics.three_way_verdict (engine: C++ backend, second
route: Python backend).
* h > 0: the tool's own ladder (ngspice: max step T/512 / 2^k with the xval tolerance and clock-edge ladder, the
  ideal switch and diode at R_ON_NGSPICE, one trapezoidal retry; SIMPLIS: output points 2001 x 2^k over the window;
  PLECS: radau 1e-11 / 1e-12, max step T/256 / T/512).  A finer level that fails ends the ladder: the last two
  levels give the bar and the row is uncertified.
* h = 0: no tool integrates the sliding segment.  As written, SIMPLIS chatters inside its HYSTWD of 2.8 nA
  (simplis_discrete: 1e-9 x |IT|; the manual requires HYSTWD > 0): ~0.2 us of sliding per 30 s and ~1 GB of output;
  PLECS's Comparator chatters at its zero-crossing resolution (no 'consecutive zero-crossings' stop within 120 s,
  3 periods unfinished); ngspice stops with 'Timestep too small' at the first sliding instant.  Each tool runs the
  deck with a hysteresis ladder h_k = H_LADDER[k] (with its level-k settings): the chattering limit h -> 0 is the
  Filippov solution, the error is first order in h, and the last difference is the bar.

usage: python -B -m tests.xval.pcm_sliding [--points a,b] [--tools ngspice,simplis,plecs] [--out CSV]
"""
from __future__ import annotations

import argparse
import csv
import math
import re
import sys
import time
from pathlib import Path

import numpy as np

VIN, L, C, T, IPK = 12.0, 22e-6, 100e-6, 1e-5, 2.8
MA = VIN / (2 * L)              # compensation slope (A/s): m_a > m2 / 2 for every duty below 1
T_END = 5e-3
WINDOW = 60                     # periods (a multiple of the attractor periods 1, 2, 3, 4, 6)
NAMES = ("l1.i", "v(o)")
QUANTITIES = ("iL_end", "vC_end", "vo_avg", "iL_avg", "iL_max")
STEADY = ("vo_avg", "iL_avg", "iL_max")
H_LADDER = (4e-3, 2e-3, 1e-3, 5e-4)     # comparator hysteresis ladder (A) of the tools for h = 0
ALLOWANCE = {"ngspice": 3e-11, "simplis": 1e-6, "plecs": 1e-12}
SETTLED = 3e-5                  # last refinement change (of scale) that ends a ladder
R_ON_NGSPICE = 2e-6             # ohm: ngspice's ideal switch / diode (2 uOhm x 2.8 A: 5.6 uV, 5e-7 of v(o))


# ------------------------------------------------------------------------------------------------ circuit family
def load_for(D, comp):
    """R1 of the period-1 orbit at duty D with a 2.8 A peak current"""
    vo = D * VIN
    if comp or D > 0.5:
        iavg = IPK - vo * (1 - D) * T / L / 2
    else:
        di = vo * T / (2 * L)
        tr = di * L / (VIN - vo)
        iavg = IPK - di * (tr + T / 2) / (2 * T)
    return vo / iavg


def point(name, D=None, comp=False, hyst=0.0, R=None):
    return dict(name=name, D=D, comp=comp, hyst=hyst, R=load_for(D, comp) if R is None else R)


def grid():
    pts = [point("reviewer-h0", R=4.0), point("reviewer-h20", R=4.0, hyst=0.02)]
    for comp in (False, True):
        for D in (0.3, 0.45, 0.6, 0.75, 0.9):
            for h in (0.0, 0.02):
                pts.append(point(f"{'comp' if comp else 'plain'}-D{D:g}-h{h * 1e3:g}", D, comp, h))
    return {p["name"]: p for p in pts}


def deck_text(p, hyst=None):
    """the netlist of a grid point (hyst overrides the comparator hysteresis: the tools' ladder for h = 0)"""
    h = p["hyst"] if hyst is None else hyst
    lines = ["Vin in 0 12", ".model msw SW(ron=0 roff=inf)", ".model md D(vf=0 ron=0 roff=inf)",
             "S1 in sw aq msw", "D1 0 sw md", f"C1 o 0 {C!r}", f"R1 o 0 {p['R']!r}", f"Ack CLOCK {T!r} 0 0.5"]
    if p["comp"]:
        lines += ["Vs sw x 0", f"L1 x o {L!r}", "Hs a 0 Vs 1", f"Vr s a PWL(0 0 {T!r} {MA * T!r}) R=0",
                  f"Apk COMP s 0 VT={IPK + MA * p['D'] * T!r} VH={h / 2!r}"]
    else:
        lines += [f"L1 sw o {L!r}", f"Apk ICOMP L1 IT={IPK!r} IH={h / 2!r}"]
    lines += ["Aq LATCH ack apk", f".period {T!r}"]
    return "\n".join(lines)


def deck(p, hyst=None, t_end=T_END):
    import pwlx.netlist as N
    return N.elaborate(N.parse(deck_text(p, hyst) + f"\n.tran {t_end!r}"))


# ------------------------------------------------------------------------------------------------ engine
def engine(p, backend, t_end=T_END, steady=True):
    """window quantities of the transient and (steady=True) the steady state, run seconds"""
    import pwlx.netlist as N
    from pwlsim._cpp_backend import set_backend
    set_backend(backend)
    try:
        sim = N.simulator(deck(p, t_end=t_end), steps=32)
        t0 = time.perf_counter()
        ta = t_end - WINDOW * T
        r1 = sim.transient(ta, nsamp=2)
        r2 = sim.transient(t_end, t0=ta, x0=r1.x1, key0=r1.final_key, gv0=r1.final_gv,
                           pending0=r1.final_pending, suppress0=r1.final_suppress, nsamp=8)
        out = dict(iL_end=r2.value("l1.i", "end"), vC_end=r2.value("c1.v", "end"), vo_avg=r2.avg("v(o)"),
                   iL_avg=r2.avg("l1.i"), iL_max=r2.peak("l1.i")["max"],
                   sliding=sum(1 for r in (r1, r2) for e in r.events if e.get("kind") == "sliding"),
                   seconds=time.perf_counter() - t0)
        st = sim.backend_stats()
        assert st["fallback"] == {}, st
        if steady:
            t0 = time.perf_counter()
            try:
                r = sim.steady_state()
                att = r.info.get("attractor")
                out["steady"] = dict(kind=att["kind"] if att else "period-1",
                                     stability=r.info["floquet"]["stability"], vo_avg=r.avg("v(o)"),
                                     iL_avg=r.avg("l1.i"), iL_max=r.peak("l1.i")["max"],
                                     sliding=sum(1 for e in r.events if e.get("kind") == "sliding"))
            except Exception as exc:          # an aperiodic attractor is named by UnstableOrbitError
                out["steady"] = dict(kind=getattr(exc, "attractor", None) or type(exc).__name__,
                                     error=f"{type(exc).__name__}: {str(exc)[:160]}")
            out["steady_seconds"] = time.perf_counter() - t0
        return out
    finally:
        set_backend("auto")


# ------------------------------------------------------------------------------------------------ tools
def window_quantities(t, iL, vo, R, ta, tb):
    t, iL, vo = (np.asarray(x, float) for x in (t, iL, vo))
    inside = (t > ta) & (t < tb)
    tt = np.r_[ta, t[inside], tb]
    v = np.r_[np.interp(ta, t, vo), vo[inside], np.interp(tb, t, vo)]
    i = np.r_[np.interp(ta, t, iL), iL[inside], np.interp(tb, t, iL)]
    vo_avg = float(np.trapz(v, tt) / (tb - ta))
    mid = 0.5 * (ta + tb)
    first = tt <= mid
    halves = [float(np.trapz(v[m], tt[m]) / (tt[m][-1] - tt[m][0])) for m in (first, tt >= mid)]
    return dict(iL_end=float(i[-1]), vC_end=float(v[-1]), vo_avg=vo_avg,
                iL_avg=vo_avg / R + C * float(v[-1] - v[0]) / (tb - ta), iL_max=float(np.max(i)),
                settling=abs(halves[1] - halves[0]), samples=int(len(tt)))


def _ngspice(exe, p, hyst, level, folder, t_end, timeout):
    import pwlx.netlist as N
    from .probes import readouts
    from . import solvers
    from dataclasses import replace
    d = deck(p, hyst, t_end)
    # an ideal diode or switch (ron = 0) gets R_ON_NGSPICE (the B-source forms with ron = 0 stop with 'Timestep too
    # small' at the first commutation; halving it with the level stalls ngspice from level 2 on)
    d = replace(d, elements=tuple(replace(e, params=tuple((dict(e.params) | {"ron": R_ON_NGSPICE}).items()))
                                  if e.kind in ("d", "s") and dict(e.params).get("ron") == 0 else e
                                  for e in d.elements))
    exported, probes = readouts(d, NAMES)
    text = N.write_ngspice(exported, clock_edge_fraction=2e-5 / 2 ** level)
    ta = t_end - WINDOW * T
    kw = dict(step=T / 512 / 2 ** level, end=t_end, start=ta, level=level, active=True, timeout=timeout)
    how = f"max step T/{512 * 2 ** level} reltol {1.6e-5 / 2 ** level:g}"
    try:
        tab = solvers.ngspice(exe, folder, text, probes, **kw)
    except ValueError as first:             # the xval rule: one trapezoidal retry with the same tolerances
        if "timeout" in str(first):
            raise
        try:
            tab = solvers.ngspice(exe, folder / "trap", text, probes, method="trap", **kw)
        except ValueError as second:
            raise ValueError(f"gear: {first}; trap: {second}") from None
        how += " (trapezoidal retry)"
    return tab.t, tab.y["l1.i"], tab.y["v(o)"], how


def _simplis(exe, p, hyst, level, folder, t_end, timeout):
    import pwlx.netlist as N
    from .probes import readouts
    from . import solvers
    exported, probes = readouts(deck(p, hyst, t_end), NAMES)
    text = N.write_simplis(exported)
    ta = t_end - WINDOW * T
    text = re.sub(r"(?m)^\.TRAN (\S+) (\S+)$", lambda m: f".TRAN {m[1]} {ta!r}", text)
    npt = 2001 * 2 ** level
    tab = solvers.simplis(exe, folder, text, probes, npt=npt, timeout=timeout)
    return tab.t, tab.y["l1.i"], tab.y["v(o)"], f"{npt} points over the window"


PLECS_LEVELS = ({"reltol": 1e-11, "abstol": 1e-12, "steps": 256}, {"reltol": 1e-12, "abstol": 1e-13, "steps": 512})

def _plecs(session, p, hyst, level, folder, t_end, timeout):
    from .plecs_model import SETTINGS, build_model
    cfg = PLECS_LEVELS[min(level, len(PLECS_LEVELS) - 1)]
    settings = dict(SETTINGS, reltol=cfg["reltol"], abstol=cfg["abstol"])
    stem = "pcm_" + re.sub(r"[^a-z0-9_]", "_", f"{p['name']}_{level}".lower())
    text, labels = build_model(deck(p, hyst, t_end), stem, NAMES, duration=t_end, settings=settings)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (stem + ".plecs")
    path.write_text(text, encoding="utf-8")
    ta = t_end - WINDOW * T
    times = np.linspace(ta, t_end, 64 * WINDOW + 1)
    opts = {"TimeSpan": float(t_end), "RelTol": cfg["reltol"], "AbsTol": cfg["abstol"],
            "MaxStep": float(T / cfg["steps"]), "Timeout": float(timeout), "OutputTimes": times.tolist(),
            "OutputTimesOption": "range"}
    ((t, y),) = session.run(path, list(labels), [opts])
    return t, y["l1.i"], y["v(o)"], f"radau RelTol {cfg['reltol']:g} MaxStep T/{cfg['steps']}"


RUNNERS = {"ngspice": _ngspice, "simplis": _simplis, "plecs": _plecs}
MAX_LEVELS = {"ngspice": 4, "simplis": 3, "plecs": 2}


def tool_ladder(tool, handle, p, folder, t_end=T_END, timeout=300., h_ladder=H_LADDER):
    """the tool's refinement ladder on point p: dict(values, bar, changes, levels, settings, seconds, note);
    h = 0: the hysteresis ladder h_ladder (one hysteresis per level, with the tool's level settings)"""
    ta = t_end - WINDOW * T
    sliding = p["hyst"] == 0.0
    levels = len(h_ladder) if sliding else MAX_LEVELS[tool]
    history, seconds, result, stopped = [], 0., None, ""
    for level in range(levels):
        hyst = h_ladder[level] if sliding else p["hyst"]
        t0 = time.perf_counter()
        try:
            t, iL, vo, how = RUNNERS[tool](handle, p, hyst, min(level, MAX_LEVELS[tool] - 1),
                                           folder / f"{tool}{level}", t_end, timeout)
        except ValueError as exc:           # a finer level failed: the last two levels that ran give the bar
            if len(history) < 2:
                raise
            stopped = f"; refinement stopped at h={hyst:g}: {str(exc)[:160]}"
            break
        finally:
            seconds += time.perf_counter() - t0
        history.append((hyst, how, window_quantities(t, iL, vo, p["R"], ta, t_end)))
        if len(history) >= 2:
            result = _bars(tool, p, history)
            if not result["uncertified"]:
                break
    if result is None:
        raise AssertionError("a ladder needs two levels")
    result.update(seconds=seconds, settings="; ".join(f"h={h:g}: {w}" for h, w, _ in history) + stopped,
                  history=history, uncertified=result["uncertified"] or bool(stopped))
    return result


def _bars(tool, p, history):
    """values of the last level and bars from its difference to the level before"""
    q, prior = history[-1][2], history[-2][2]
    changes = {k: abs(q[k] - prior[k]) for k in QUANTITIES}
    scale = {k: _scale(k, q) for k in QUANTITIES}
    bar = {k: 2 * changes[k] + ALLOWANCE[tool] * scale[k] for k in QUANTITIES}
    for k in STEADY:
        bar[k + "_steady"] = bar[k] + (q["settling"] if k == "vo_avg" else q["settling"] / p["R"])
    return dict(values=q, bar=bar, changes=changes,
                uncertified=any(changes[k] > SETTLED * scale[k] for k in QUANTITIES))


def _scale(k, q):
    """scale of a quantity: |v_C| for the voltages, the threshold current for the currents (a sampled peak can carry
    a tool's output glitch)"""
    return abs(q["vC_end"]) if k in ("vC_end", "vo_avg") else IPK


def available_tools(names=("ngspice", "simplis", "plecs")):
    """{tool: executable / session} and {tool: skip reason}"""
    from pwlx import toolpaths as TP
    have, skipped = {}, {}
    for tool in names:
        if tool == "plecs":
            url = TP.plecs_rpc()
            if not url:
                skipped[tool] = TP.skip_reason("plecs_rpc")
                continue
            from .plecs import Session
            s = Session(url)
            ok, note = s.reachable()
            (have.__setitem__(tool, s) if ok else skipped.__setitem__(tool, note))
        else:
            exe = getattr(TP, tool)()
            (have.__setitem__(tool, exe) if exe is not None else skipped.__setitem__(tool, TP.skip_reason(tool)))
    return have, skipped


# ------------------------------------------------------------------------------------------------ comparison
def compare(p, tools, folder, t_end=T_END, timeout=300., steady=True):
    """rows of the comparison of one point: one per quantity (transient) and per steady quantity"""
    from .metrics import three_way_verdict
    eng, engine_error = {}, ""
    for be in ("cpp", "python"):
        try:
            eng[be] = engine(p, be, t_end, steady=steady)
        except Exception as exc:  # noqa: BLE001 -- an engine failure is the row's ENGINE-ERROR
            eng[be] = {}
            engine_error += f"{be}: {type(exc).__name__}: {str(exc)[:240]} "
    refs, notes = {}, {}
    for tool, handle in tools.items():
        try:
            refs[tool] = tool_ladder(tool, handle, p, folder / p["name"], t_end, timeout)
        except Exception as exc:  # noqa: BLE001 -- a failed tool is a row note, not a usable reference
            notes[tool] = f"{type(exc).__name__}: {str(exc)[:300]}"
    rows = []
    st = eng["cpp"].get("steady", {}) if steady else {}
    keys = [(k, k) for k in QUANTITIES]
    if steady and st and "error" not in st:
        keys += [(k + "_steady", k) for k in STEADY]
    for key, base in keys:
        is_steady = key.endswith("_steady")
        e = eng["cpp"]["steady"][base] if is_steady else eng["cpp"].get(base)
        route = eng["python"].get("steady", {}).get(base) if is_steady else eng["python"].get(base)
        used = {t: (r["values"][base], r["bar"][key]) for t, r in refs.items()}
        floor = max([ALLOWANCE[t] * _scale(base, r["values"]) for t, r in refs.items()] or [0.])
        v = three_way_verdict(e, used, route=route, floor=floor)
        row = dict(point=p["name"], D=p["D"], comp=p["comp"], hyst=p["hyst"], R=p["R"], quantity=key, engine=e,
                   engine_route=route, centre=None if v["centre"] is None else float(v["centre"]), d_ref=v["d_ref"],
                   d_E=v["d_E"], route_dev=v["route_dev"], refs=v["refs_used"], verdict=v["verdict"],
                   attractor=st.get("kind", ""), engine_error=engine_error.strip(),
                   engine_sliding=eng["cpp"].get("sliding"), engine_seconds=eng["cpp"].get("seconds"),
                   python_seconds=eng["python"].get("seconds"), steady_error=st.get("error", ""))
        for t in ("ngspice", "simplis", "plecs"):
            r = refs.get(t)
            row[t] = r["values"][base] if r else notes.get(t, "not run")
            row[t + "_bar"] = r["bar"][key] if r else ""
            row[t + "_uncertified"] = r["uncertified"] if r else ""
            row[t + "_seconds"] = r["seconds"] if r else ""
            row[t + "_settings"] = r["settings"] if r else ""
        rows.append(row)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--points", default="")
    ap.add_argument("--tools", default="ngspice,simplis,plecs")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--work", type=Path, default=None)
    ap.add_argument("--t-end", type=float, default=T_END)
    ap.add_argument("--timeout", type=float, default=300., help="seconds per tool run")
    a = ap.parse_args(argv)
    pts = grid()
    names = [n for n in a.points.split(",") if n] or list(pts)
    tools, skipped = available_tools(tuple(x for x in a.tools.split(",") if x))
    for t, why in skipped.items():
        print(f"SKIP {t}: {why}", flush=True)
    from tests.support.paths import TMP
    work = a.work or TMP / "pcm-sliding"
    rows = []
    for n in names:
        got = compare(pts[n], tools, work, a.t_end, a.timeout)
        for r in got:
            print(f"{n:18s} {r['quantity']:16s} {r['verdict']:12s} E={r['engine']} centre={r['centre']} "
                  f"dE={r['d_E']:.3g} dref={r['d_ref']:.3g} refs={r['refs']} {r['engine_error'][:120]}", flush=True)
        rows += got
        if a.out:
            with a.out.open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
                w.writeheader()
                w.writerows(rows)
    from .metrics import PASS
    return 0 if all(r["verdict"] in PASS for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
