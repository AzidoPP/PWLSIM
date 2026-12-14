"""Peak-current converters with Filippov sliding: the engine against ngspice, SIMPLIS and PLECS.

Buck (one deck, every tool): V_in 12 V, ideal switch S1 gated by the latch bit, ideal freewheeling diode, L 22 uH,
C 100 uF, load R1; a 100 kHz clock with a 50 % pulse sets a reset-dominant latch, a comparator resets it.  While
the set pulse lasts, a current reaching the threshold slides on it when the comparator has no hysteresis (the
comparator resets, the latch sets again at once).  The switch changes a source term only: the engine's segment is the
exact affine flow.
* plain: ICOMP on the inductor current, IT = 2.8 A.
* comp (slope compensation): COMP on i_L (1 V/A through a 0 V sensor and an H source) plus a sawtooth
  m_a (t mod T) (PWL source with R=0), m_a = V_in / (2 L), threshold 2.8 A + m_a D T.
* The operating duty D is set by the load: R1 = D V_in / I_avg with I_avg of the period-1 orbit at duty D whose
  peak current is 2.8 A (plain, D <= 0.5: on until 2.8 A, sliding to T/2, off for T/2; otherwise on for D T).
* Comparator hysteresis h: 0 or 20 mV of the comparator input (0.02 A); the points plain-R4 have R1 = 4 Ohm (plain).
Boost (family 'boost'): V_in 5 V, L 22 uH to the switch node, the switch to ground, ideal diode to C 100 uF (5 V at
t = 0) || 20 Ohm, the same clock, latch and ICOMP at 2.8 A, hysteresis 0.  The switch changes the state matrix: the
engine integrates its segments numerically.  boost-h0: from rest to 2e-4 s (a segment in every period), window 10
periods, no steady-state rows; boost-long-h0: 5 ms, window 60 (into the period-2 orbit).

Quantities: a transient from rest to the point's t_end (T_END unless set); end state (i_L, v_C) and, over the last
window periods (WINDOW unless set), the means of v(o) and i_L, the largest i_L.  The tools' mean of i_L comes from the
smooth v(o): buck by KCL (mean v / R + C (v(end) - v(start)) / span), boost by the energy balance of the lossless stage
(V_in mean i_L = mean v^2 / R + the change of the stored energy / span).  Steady-state rows: the engine's periodic
attractor (info['attractor']) against the same window means of the tools, whose bar adds the settling residual
(change of the v(o) mean between the two halves of the window); SIMPLIS gives these rows from its periodic operating
point instead (_simplis_pop: POP every k T, k in POP_PERIODS, and one window from the POP state that must stay on
it), its own refinement ladder, and keeps the transient window where no POP orbit holds (row column simplis_pop);
a steady state that fails gives ENGINE-ERROR rows, one that names an aperiodic attractor APERIODIC rows (no periodic
orbit to compare: neither passed nor failed).

Coverage and agreement of the tools on the 22 points (measured): ngspice 46 gives no value at the slope-compensated
points D 0.6, 0.75 and 0.9 (both hysteresis values) and at plain D 0.75, h = 0, so 7 of 22 points have no ngspice
value; it has values at the slope-compensated D 0.3 and 0.45.  The plain points with 20 mV hysteresis at D 0.6, 0.75,
0.9 and R1 = 4 Ohm are aperiodic (relay chattering without a periodic orbit): there the end state and the window
means depend on every rounding of the run, and SIMPLIS and PLECS differ by 1e-2 .. 5e-2 of the scale among
themselves (on the periodic points by 1e-3 or less).

Each tool runs a refinement ladder (tests/xval/README.md); its bar is 2 x the last refinement difference plus its
print / round-off allowance, and the acceptance rule is metrics.three_way_verdict (engine: C++ backend, second
route: Python backend).
* h > 0: the tool's own ladder (ngspice: max step T/512 / 2^k, k < 5, with the xval tolerance and clock-edge ladder,
  the ideal switch and diode at R_ON_NGSPICE (2 uOhm, 20 uOhm where that stops; the conduction drop added to the
  bar), one trapezoidal retry, every repeating PWL written as its explicit
  table to t_end -- ngspice 46 stops the repeated sawtooth table of the slope-compensated deck with 'Timestep too
  small' at its 108th repeat, 1.095 ms; SIMPLIS: output points 2001 x 2^k over the window (k < 3); PLECS: radau
  RelTol 1e-11 / 1e-12 / 1e-12 (PLECS refuses 1e-13), AbsTol 1e-12 / 1e-13 / 1e-14, max step T/256 / T/512 /
  T/1024).  A finer level that fails, or would not fit the time budget (tool_ladder), ends the ladder: the last two
  levels give the bar and the row is uncertified.
* h = 0: no tool integrates the sliding segment.  As written, SIMPLIS chatters inside its HYSTWD of 2.8 nA
  (simplis_discrete: 1e-9 x |IT|; the manual requires HYSTWD > 0): ~0.2 us of sliding per 30 s and ~1 GB of output;
  PLECS's Comparator chatters at its zero-crossing resolution (no 'consecutive zero-crossings' stop within 120 s,
  3 periods unfinished); ngspice stops with 'Timestep too small' at the first sliding instant.  Each tool runs the
  deck with a hysteresis ladder h_k = H_START / 2^k, k < H_LEVELS (with its level-k settings, the last one from
  MAX_LEVELS on), at least four levels.  The relay of width h converges to the Filippov solution with an error
  O(h).  Per quantity the tool's value is the estimator of h -> 0 whose own refinement error is smallest: the last
  level, or the polynomial limit of first or second order through the last two or three levels (_bars), the error
  being the larger of its last two changes, the bar 2 x that error plus the allowance times the combination's sum of
  |weights|; each row names the estimator (<tool>_estimator).  A ladder that stops after two levels (a finer level
  fails or exceeds the timeout) gives the first-order limit of those two with 2 x its correction |limit - last
  level| plus 3 x the allowance, uncertified.  The engine's own relay solutions (the same decks with hysteresis h,
  against h = 0) show what a limit can remove: the peak is I + h/2 exactly; the window means of the 5 ms runs
  converge at first order; the end state, and the means of the short boost run, carry an O(h) error of the
  chattering phase at the segment exits that is not smooth in h (1e-5 .. 1e-3).  A tool's levels show that term as
  changes of alternating sign (SIMPLIS on plain D 0.3: the end current 2.4e-3, -1.4e-4, 2.8e-4, 6.7e-5, 1.7e-4 A ..
  off the engine for h = 4 mA / 2^k), which a limit amplifies (the first-order limit of the mean output voltage
  changed by 2e-8 V between two levels while lying 1.6e-4 V off): the larger of two changes keeps such an
  estimator from being chosen.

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
VIN_BOOST, R_BOOST, V0_BOOST = 5.0, 20.0, 5.0
MA = VIN / (2 * L)              # compensation slope (A/s): m_a > m2 / 2 for every duty below 1
T_END = 5e-3
WINDOW = 60                     # periods (a multiple of the attractor periods 1, 2, 3, 4, 6)
NAMES = ("l1.i", "v(o)")
QUANTITIES = ("iL_end", "vC_end", "vo_avg", "iL_avg", "iL_max")
STEADY = ("vo_avg", "iL_avg", "iL_max")
H_START, H_LEVELS = 4e-3, 12    # comparator hysteresis ladder (A) of the tools for h = 0: 4 mA / 2^k, k < 12
ALLOWANCE = {"ngspice": 3e-11, "simplis": 1e-6, "plecs": 1e-12}
SETTLED = 3e-5                  # last refinement change (of scale) that ends a ladder
GROWTH = 2.2                    # run-time factor of one refinement level (max step, tolerances, hysteresis halved)
MARGIN = 4.                     # a run's timeout: MARGIN x its cost predicted from the level before (GROWTH x that)
R_ON_NGSPICE = (2e-6, 2e-5)     # ohm: ngspice's ideal switch / diode, the second where the first stops (see below);
                                # not refined by the ladder: the conduction drop R_on x I (v; / R in i) enters its bar
# The B-source forms of an ideal switch / diode with ron = 0 stop with 'Timestep too small' at the first commutation.
# With 2 uOhm a chattering deck (hysteresis 1 mA, max step T/2048) stops at a clock edge that meets a commutation
# ('trouble with node sw', step 6e-21 s) in 5 of 6 runs differing only in max step, abstol, reltol, trtol, itl4 or
# gmin, all six run with 20 uOhm; the slope-compensated deck stops with 20 uOhm at the first clock edge ('trouble with
# node vin#branch') and runs with 2 uOhm.  Each level tries 2 uOhm (gear, trapezoidal), then 20 uOhm.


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


def point(name, D=None, comp=False, hyst=0.0, R=None, family="buck", t_end=T_END, window=WINDOW, steady=True):
    if R is None:
        R = R_BOOST if family == "boost" else load_for(D, comp)
    return dict(name=name, D=D, comp=comp, hyst=hyst, R=R, family=family, t_end=t_end, window=window, steady=steady)


def grid():
    pts = [point("plain-R4-h0", R=4.0), point("plain-R4-h20", R=4.0, hyst=0.02)]
    for comp in (False, True):
        for D in (0.3, 0.45, 0.6, 0.75, 0.9):
            for h in (0.0, 0.02):
                pts.append(point(f"{'comp' if comp else 'plain'}-D{D:g}-h{h * 1e3:g}", D, comp, h))
    # the boost: the switch changes the state matrix (numerically integrated segments); from rest, 2e-4 s: a sliding
    # segment in every period (contracting); 5 ms: into the period-2 orbit with a segment in every other period
    pts += [point("boost-h0", family="boost", t_end=2e-4, window=10, steady=False),
            point("boost-long-h0", family="boost")]
    return {p["name"]: p for p in pts}


def deck_text(p, hyst=None):
    """the netlist of a grid point (hyst overrides the comparator hysteresis: the tools' ladder for h = 0)"""
    h = p["hyst"] if hyst is None else hyst
    if p["family"] == "boost":
        return "\n".join([f"Vin in 0 {VIN_BOOST!r}", ".model msw SW(ron=0 roff=inf)", ".model md D(vf=0 ron=0 roff=inf)",
                          f"L1 in sw {L!r}", "S1 sw 0 aq msw", "D1 sw o md", f"C1 o 0 {C!r} IC={V0_BOOST!r}",
                          f"R1 o 0 {p['R']!r}", f"Ack CLOCK {T!r} 0 0.5", f"Apk ICOMP L1 IT={IPK!r} IH={h / 2!r}",
                          "Aq LATCH ack apk", f".period {T!r}"])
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
def engine(p, backend, t_end=None, steady=None):
    """window quantities of the transient and (steady=True) the steady state, run seconds"""
    import pwlx.netlist as N
    from pwlsim import get_backend, set_backend
    t_end = p["t_end"] if t_end is None else t_end
    steady = p["steady"] if steady is None else steady
    previous_backend = get_backend()
    set_backend(backend)
    try:
        sim = N.simulator(deck(p, t_end=t_end), steps=32)
        t0 = time.perf_counter()
        ta = t_end - p["window"] * T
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
                                     aperiodic=getattr(exc, "attractor", None) is not None,
                                     error=f"{type(exc).__name__}: {str(exc)[:160]}")
            out["steady_seconds"] = time.perf_counter() - t0
        return out
    finally:
        set_backend(previous_backend)


# ------------------------------------------------------------------------------------------------ tools
def window_quantities(t, iL, vo, R, ta, tb, family="buck"):
    """window quantities of a tool's samples; the mean of i_L from the smooth v(o): buck by KCL at the output
    (mean v / R + C dv / span), boost by the energy balance of the lossless stage (V_in mean i_L = mean v^2 / R +
    (C v^2 / 2 + L i_L^2 / 2) |_ta^tb / span)"""
    t, iL, vo = (np.asarray(x, float) for x in (t, iL, vo))
    inside = (t > ta) & (t < tb)
    tt = np.r_[ta, t[inside], tb]
    v = np.r_[np.interp(ta, t, vo), vo[inside], np.interp(tb, t, vo)]
    i = np.r_[np.interp(ta, t, iL), iL[inside], np.interp(tb, t, iL)]
    vo_avg = float(np.trapz(v, tt) / (tb - ta))
    mid = 0.5 * (ta + tb)
    first = tt <= mid
    halves = [float(np.trapz(v[m], tt[m]) / (tt[m][-1] - tt[m][0])) for m in (first, tt >= mid)]
    if family == "boost":
        energy = 0.5 * C * (v[-1] ** 2 - v[0] ** 2) + 0.5 * L * (i[-1] ** 2 - i[0] ** 2)
        iL_avg = float((np.trapz(v * v, tt) / R + energy) / (tb - ta) / VIN_BOOST)
    else:
        iL_avg = vo_avg / R + C * float(v[-1] - v[0]) / (tb - ta)
    return dict(iL_end=float(i[-1]), vC_end=float(v[-1]), vo_avg=vo_avg, iL_avg=iL_avg, iL_max=float(np.max(i)),
                settling=abs(halves[1] - halves[0]), samples=int(len(tt)))


def _ngspice(exe, p, hyst, level, folder, t_end, timeout):
    """one ngspice level: gear, then the trapezoidal retry of the xval rule, for each R_ON_NGSPICE in turn"""
    errors = []
    for ron in R_ON_NGSPICE:
        for method in ("gear", "trap"):
            try:
                t, iL, vo = _ngspice_run(exe, p, hyst, level, folder / f"{method}_{ron:g}", t_end, timeout, ron, method)
            except ValueError as exc:
                if "timeout" in str(exc):
                    raise
                errors.append(f"{method} ron {ron:g}: {exc}")
                continue
            how = f"max step T/{512 * 2 ** level} reltol {1.6e-5 / 2 ** level:g}" + (
                "" if (ron, method) == (R_ON_NGSPICE[0], "gear") else f" ({method}, ron {ron:g} ohm)")
            return t, iL, vo, how
    raise ValueError("; ".join(errors))


def _ngspice_run(exe, p, hyst, level, folder, t_end, timeout, ron, method):
    import pwlx.netlist as N
    from .probes import readouts
    from . import solvers
    from dataclasses import replace
    d = deck(p, hyst, t_end)
    d = replace(d, elements=tuple(replace(e, params=tuple((dict(e.params) | {"ron": ron}).items()))
                                  if e.kind in ("d", "s") and dict(e.params).get("ron") == 0 else e
                                  for e in d.elements))
    exported, probes = readouts(d, NAMES)
    text = N.write_ngspice(exported, clock_edge_fraction=2e-5 / 2 ** level, explicit_until=t_end)
    ta = t_end - p["window"] * T
    tab = solvers.ngspice(exe, folder, text, probes, step=T / 512 / 2 ** level, end=t_end, start=ta, level=level,
                          active=True, timeout=timeout, method=method)
    return tab.t, tab.y["l1.i"], tab.y["v(o)"]


def _simplis(exe, p, hyst, level, folder, t_end, timeout):
    import pwlx.netlist as N
    from .probes import readouts
    from . import solvers
    exported, probes = readouts(deck(p, hyst, t_end), NAMES)
    text = N.write_simplis(exported)
    ta = t_end - p["window"] * T
    text = re.sub(r"(?m)^\.TRAN (\S+) (\S+)$", lambda m: f".TRAN {m[1]} {ta!r}", text)
    npt = 2001 * 2 ** level
    tab = solvers.simplis(exe, folder, text, probes, npt=npt, timeout=timeout)
    return tab.t, tab.y["l1.i"], tab.y["v(o)"], f"{npt} points over the window"


POP_PERIODS = (1, 2, 3, 4, 6)   # trigger periods (in clock periods) a POP tries: the attractor periods of WINDOW


_POP_K = {}                     # (point, ladder folder) -> the trigger period k the ladder's first POP level took


def _perturbed(p, hyst, x0):
    """the point's transient deck started from the state x0 = (i_L, v_C) with v_C raised by SETTLED of its scale"""
    text = deck_text(p, hyst)
    ic = {"L1": x0[0], "C1": x0[1] * (1. + SETTLED)}
    lines = []
    for line in text.splitlines():
        name = line.split()[0] if line.split() else ""
        if name in ic:
            line = re.sub(r"\s+IC=\S+", "", line) + f" IC={ic[name]!r}"
        lines.append(line)
    return "\n".join(lines)


def _simplis_pop(exe, p, hyst, level, folder, t_end, timeout):
    """SIMPLIS's periodic operating point (Reference Manual ch. 10): POP triggered every k clock periods (the deck's
    .period k T: the bridge's POP clock), then a transient of the window from the POP state.  POP solves for a periodic
    orbit of its trigger map; whether that orbit is the attractor is not part of its result (an unstable period-1
    orbit under a period-2 attractor closes as well).  An orbit is taken when (1) the window from the POP state stays
    on it (v(o) means of the two window halves within SETTLED of scale) and (2) a transient started from the POP state
    with v_C raised by SETTLED of its scale returns towards it: its distance to the orbit at the window's last k
    periods is below the distance at its first k periods.  Otherwise the next k is tried; the k the ladder's first
    level took is the only one later levels try (one orbit along the ladder).  Returns the window samples shifted to
    end at t_end (the readout window of tool_ladder)."""
    import pwlx.netlist as N
    from .probes import readouts
    from . import solvers
    span = p["window"] * T
    errors = []
    deadline = time.perf_counter() + timeout          # the attempts share the level's timeout
    key = (p["name"], str(folder.parent))
    for k in (_POP_K[key],) if key in _POP_K else POP_PERIODS:
        if p["window"] % k:
            continue
        left = deadline - time.perf_counter()
        if left <= 0.:
            raise ValueError(f"SIMPLIS POP: the {timeout:g} s timeout ended the attempts ({'; '.join(errors)})")
        text = deck_text(p, hyst).replace(f".period {T!r}", f".period {k * T!r}") + "\n.steady"
        exported, probes = readouts(N.elaborate(N.parse(text)), NAMES)
        deck_s = N.write_simplis(exported)
        deck_s = re.sub(r"(?m)^\.END$", f".TRAN {span!r} 0\n.END", deck_s)
        npt = 2001 * 2 ** level
        try:
            tab = solvers.simplis(exe, folder / f"k{k}", deck_s, probes, npt=npt, conv=1e-12, timeout=left)
            q = window_quantities(tab.t, tab.y["l1.i"], tab.y["v(o)"], p["R"], 0., span, p["family"])
            if q["settling"] > SETTLED * abs(q["vC_end"]):
                errors.append(f"k {k}: the window leaves the POP orbit ({q['settling']:.2g} V)")
                continue
            x0 = (float(tab.y["l1.i"][0]), float(tab.y["v(o)"][0]))
            pert, pprobes = readouts(N.elaborate(N.parse(_perturbed(p, hyst, x0) + f"\n.tran {span!r}")), NAMES)
            run = solvers.simplis(exe, folder / f"k{k}_perturbed", N.write_simplis(pert), pprobes, npt=npt,
                                  timeout=max(deadline - time.perf_counter(), 1.))
        except ValueError as exc:
            if "timeout" in str(exc):
                raise
            errors.append(f"k {k}: {str(exc)[:80]}")
            continue
        starts = np.arange(0., span + 0.5 * T, k * T)
        orbit_v = np.interp(starts % (k * T), tab.t, tab.y["v(o)"])
        dist = np.abs(np.interp(starts, run.t, run.y["v(o)"]) - orbit_v)
        if not dist[-1] < dist[1]:
            errors.append(f"k {k}: a perturbation of the POP state does not decay ({dist[1]:.2g} V -> {dist[-1]:.2g} V)")
            continue
        _POP_K[key] = k
        return tab.t + (t_end - span), tab.y["l1.i"], tab.y["v(o)"], f"POP every {k} T, {npt} points over the window"
    raise ValueError("SIMPLIS POP: " + "; ".join(errors))


PLECS_LEVELS = ({"reltol": 1e-11, "abstol": 1e-12, "steps": 256}, {"reltol": 1e-12, "abstol": 1e-13, "steps": 512},
                {"reltol": 1e-12, "abstol": 1e-14, "steps": 1024})   # PLECS refuses RelTol < 1e-12

def _plecs(session, p, hyst, level, folder, t_end, timeout):
    from .plecs_model import SETTINGS, build_model
    cfg = PLECS_LEVELS[min(level, len(PLECS_LEVELS) - 1)]
    settings = dict(SETTINGS, reltol=cfg["reltol"], abstol=cfg["abstol"])
    stem = "pcm_" + re.sub(r"[^a-z0-9_]", "_", f"{p['name']}_{level}".lower())
    text, labels = build_model(deck(p, hyst, t_end), stem, NAMES, duration=t_end, settings=settings)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (stem + ".plecs")
    path.write_text(text, encoding="utf-8")
    ta = t_end - p["window"] * T
    times = np.linspace(ta, t_end, 64 * p["window"] + 1)
    opts = {"TimeSpan": float(t_end), "RelTol": cfg["reltol"], "AbsTol": cfg["abstol"],
            "MaxStep": float(T / cfg["steps"]), "Timeout": float(timeout), "OutputTimes": times.tolist(),
            "OutputTimesOption": "range"}
    ((t, y),) = session.run(path, list(labels), [opts])
    return t, y["l1.i"], y["v(o)"], f"radau RelTol {cfg['reltol']:g} MaxStep T/{cfg['steps']}"


RUNNERS = {"ngspice": _ngspice, "simplis": _simplis, "plecs": _plecs, "simplis_pop": _simplis_pop}
MAX_LEVELS = {"ngspice": 5, "simplis": 3, "plecs": len(PLECS_LEVELS), "simplis_pop": 3}
ALLOWANCE["simplis_pop"] = ALLOWANCE["simplis"]


def tool_ladder(tool, handle, p, folder, t_end=None, budget=300., h_ladder=None):
    """the tool's refinement ladder on point p: dict(values, bar, changes, levels, settings, seconds, note);
    h = 0: the hysteresis ladder h_ladder (default H_START / 2^k, k < H_LEVELS; one hysteresis per level, with the
    tool's level settings), values the estimator of h -> 0 (_bars).  The ladder runs until it settles (the
    last change <= SETTLED of scale) or its next level, predicted from the measured cost of the last (GROWTH x it),
    would not fit the rest of `budget` seconds; a run's timeout is MARGIN x that prediction (the rest of the budget
    for the first two levels)."""
    t_end = p["t_end"] if t_end is None else t_end
    ta = t_end - p["window"] * T
    sliding = p["hyst"] == 0.0
    if h_ladder is None:
        h_ladder = tuple(H_START / 2 ** k for k in range(H_LEVELS))
    levels = len(h_ladder) if sliding else MAX_LEVELS[tool]
    history, seconds, result, stopped = [], 0., None, ""
    last = 0.
    for level in range(levels):
        hyst = h_ladder[level] if sliding else p["hyst"]
        left = budget - seconds
        if len(history) >= 2 and GROWTH * last > left:
            # each level about doubles the run time: a level predicted beyond the budget ends the ladder
            stopped = (f"; refinement stopped at h={hyst:g}: predicted {GROWTH * last:.0f} s > {left:.0f} s left of "
                       f"the {budget:g} s budget")
            break
        timeout = min(left, MARGIN * GROWTH * last) if len(history) >= 2 else left
        t0 = time.perf_counter()
        try:
            t, iL, vo, how = RUNNERS[tool](handle, p, hyst, min(level, MAX_LEVELS[tool] - 1),
                                           folder / f"{tool}{level}", t_end, timeout)
        except ValueError as exc:           # a finer level failed: the last levels that ran give the bar
            if len(history) < 2:
                raise
            stopped = f"; refinement stopped at h={hyst:g}: {str(exc)[:160]}"
            break
        finally:
            last = time.perf_counter() - t0
            seconds += last
        history.append((hyst, how, window_quantities(t, iL, vo, p["R"], ta, t_end, p["family"])))
        if len(history) >= (4 if sliding else 2):     # h = 0: two changes of an estimator before it may settle
            result = _bars(tool, p, history)
            if not result["uncertified"]:
                break
    if result is None:                      # a hysteresis ladder stopped after two or three levels
        result = _bars(tool, p, history, levels=2 if len(history) < 3 else None)
        result["uncertified"] = True
    result.update(seconds=seconds, settings="; ".join(f"h={h:g}: {w}" for h, w, _ in history) + stopped,
                  history=history, uncertified=result["uncertified"] or bool(stopped))
    return result


def richardson(history):
    """first-order Richardson limits R_k = (h_{k-1} q_k - h_k q_{k-1}) / (h_{k-1} - h_k) of a hysteresis ladder
    [(h_k, how, quantities)] (R_k = 2 q_k - q_{k-1} for halved h): one dict per level from the second on"""
    out = []
    for (h0, _, a), (h1, _, b) in zip(history, history[1:]):
        out.append({k: (h0 * b[k] - h1 * a[k]) / (h0 - h1) for k in a if isinstance(a[k], float)} | {
            "settling": max(a["settling"], b["settling"])})
    return out


def _weights(hs):
    """weights w of the polynomial through (h_i, q_i) evaluated at h = 0: q(0) = sum w_i q_i (Lagrange)"""
    return [math.prod(-hj / (hi - hj) for j, hj in enumerate(hs) if j != i) for i, hi in enumerate(hs)]


ESTIMATORS = ("last level", "first-order limit", "second-order limit")


def _estimate(history, k, order):
    """the order-th estimator of quantity k at every ladder level from the order-th on: the polynomial of degree
    `order` through the last order + 1 levels, evaluated at h = 0 (order 0: the level itself), and the sum of |w|"""
    hs = [h for h, _, _ in history]
    out = []
    for end in range(order, len(history)):
        w = _weights(hs[end - order:end + 1])
        out.append(sum(wi * history[end - order + i][2][k] for i, wi in enumerate(w)))
    return out, sum(abs(wi) for wi in _weights(hs[-order - 1:]))


def _bars(tool, p, history, levels=None):
    """values and bars: the last level and its difference to the level before (2 x change + allowance).  A
    hysteresis ladder (p hysteresis 0) of three levels or more: per quantity the estimator of h -> 0 (ESTIMATORS:
    the last level, the first- or the second-order polynomial limit through the last levels) whose own refinement
    error is smallest, that error being the larger of its last two changes (one small change can be a chance
    agreement of a term that is not smooth in h), its allowance the tool's times the sum of |weights| of the
    combination; a hysteresis ladder that stopped after two levels (levels=2) gives the limit of the two, its change
    being its correction |limit - last level|, uncertified"""
    sliding = p["hyst"] == 0.0
    estimator = {}
    if sliding and levels == 2:
        lim = richardson(history)
        q, prior, allow = dict(lim[-1]), history[-1][2], 3 * ALLOWANCE[tool]
        allow = {k: allow for k in QUANTITIES}
        estimator = {k: "first-order limit (two levels)" for k in QUANTITIES}
    elif sliding:
        q, prior, allow = dict(history[-1][2]), {}, {}
        for k in QUANTITIES:
            best = None
            for order, name in enumerate(ESTIMATORS):
                est, weight = _estimate(history, k, order)
                if len(est) < 3:
                    continue
                err = max(abs(est[-1] - est[-2]), abs(est[-2] - est[-3]))
                if best is None or err < best[0]:
                    best = (err, est[-1], weight, name)
            err, q[k], weight, estimator[k] = best
            prior[k], allow[k] = q[k] - err, weight * ALLOWANCE[tool]
        q["settling"] = max(h[2]["settling"] for h in history[-3:])
    else:
        q, prior = history[-1][2], history[-2][2]
        allow = {k: ALLOWANCE[tool] for k in QUANTITIES}
    changes = {k: abs(q[k] - prior[k]) for k in QUANTITIES}
    scale = {k: _scale(k, q) for k in QUANTITIES}
    bar = {k: 2 * changes[k] + allow[k] * scale[k] for k in QUANTITIES}
    if tool == "ngspice":   # the conduction drop of R_ON_NGSPICE (switch or diode, one at a time) is not refined
        bar = {k: b + 2 * max(R_ON_NGSPICE) * IPK * (1. if k in ("vC_end", "vo_avg") else 1. / p["R"])
               for k, b in bar.items()}
    for k in STEADY:
        bar[k + "_steady"] = bar[k] + (q["settling"] if k == "vo_avg" else q["settling"] / p["R"])
    return dict(values=q, bar=bar, changes=changes, estimator=estimator,
                uncertified=levels == 2 or any(changes[k] > SETTLED * scale[k] for k in QUANTITIES))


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
def compare(p, tools, folder, t_end=None, budget=300., steady=None):
    """rows of the comparison of one point: one per quantity (transient) and per steady quantity"""
    t_end = p["t_end"] if t_end is None else t_end
    steady = p["steady"] if steady is None else steady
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
            refs[tool] = tool_ladder(tool, handle, p, folder / p["name"], t_end, budget)
        except Exception as exc:  # noqa: BLE001 -- a failed tool is a row note, not a usable reference
            notes[tool] = f"{type(exc).__name__}: {str(exc)[:300]}"
    pop = None                              # SIMPLIS's steady rows from its periodic operating point, where it has one
    if steady and "simplis" in tools:
        try:
            pop = tool_ladder("simplis_pop", tools["simplis"], p, folder / p["name"], t_end, budget)
        except Exception as exc:  # noqa: BLE001 -- no POP orbit: the steady rows keep the transient window
            notes["simplis_pop"] = f"{type(exc).__name__}: {str(exc)[:300]}"
    rows = []
    st = eng["cpp"].get("steady", {}) if steady else {}
    keys = [(k, k) for k in QUANTITIES]
    if steady:                              # a steady state that failed is a row too (ENGINE-ERROR / APERIODIC)
        keys += [(k + "_steady", k) for k in STEADY]
    for key, base in keys:
        is_steady = key.endswith("_steady")
        e = st.get(base) if is_steady else eng["cpp"].get(base)
        route = eng["python"].get("steady", {}).get(base) if is_steady else eng["python"].get(base)
        here = dict(refs, simplis=pop) if is_steady and pop else refs
        used = {t: (r["values"][base], r["bar"][key]) for t, r in here.items()}
        floor = max([ALLOWANCE[t] * _scale(base, r["values"]) for t, r in here.items()] or [0.])
        v = three_way_verdict(e, used, route=route, floor=floor)
        if is_steady and st.get("aperiodic"):
            v["verdict"] = "APERIODIC"      # the engine names an aperiodic attractor: no periodic orbit to compare
        row = dict(point=p["name"], D=p["D"], comp=p["comp"], hyst=p["hyst"], R=p["R"], quantity=key, engine=e,
                   engine_route=route, centre=None if v["centre"] is None else float(v["centre"]), d_ref=v["d_ref"],
                   d_E=v["d_E"], route_dev=v["route_dev"], refs=v["refs_used"], verdict=v["verdict"],
                   attractor=st.get("kind", ""), engine_error=engine_error.strip(),
                   engine_sliding=eng["cpp"].get("sliding"), engine_seconds=eng["cpp"].get("seconds"),
                   python_seconds=eng["python"].get("seconds"), steady_error=st.get("error", ""),
                   simplis_pop=notes.get("simplis_pop", "") if is_steady else "")
        for t in ("ngspice", "simplis", "plecs"):
            r = here.get(t)
            row[t] = r["values"][base] if r else notes.get(t, "not run")
            row[t + "_bar"] = r["bar"][key] if r else ""
            row[t + "_uncertified"] = r["uncertified"] if r else ""
            row[t + "_seconds"] = r["seconds"] if r else ""
            row[t + "_settings"] = r["settings"] if r else ""
            row[t + "_estimator"] = r["estimator"].get(base, "") if r else ""
        rows.append(row)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--points", default="")
    ap.add_argument("--tools", default="ngspice,simplis,plecs")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--work", type=Path, default=None)
    ap.add_argument("--t-end", type=float, default=None, help="end of the transient (default: the point's own)")
    ap.add_argument("--budget", type=float, default=300.,
                    help="seconds per tool and point (tool_ladder: the ladder stops when its next level would not fit)")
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
        got = compare(pts[n], tools, work, a.t_end, a.budget)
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
    return 0 if all(r["verdict"] in PASS + ("APERIODIC",) for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
