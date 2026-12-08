"""PLECS frequency response of the open-loop PWM buck (small-signal group) by perturbed transients.

The physical switched buck of small_signal._buck (same deck, native PLECS components) is driven with
  duty: naturally sampled trailing edge, t_off - t_on = T (D + a cos(w t_off)) (edge times solved here),
  line: Vg = 12 + a cos(w t),     Zout: sink current a cos(w t) (Zout = -v_out / i_sink),
for +a and -a. After a warm-up of WARM switching periods from zero state, the output fundamental over
one modulation period is projected with Gauss-Legendre nodes placed between all switching edges of
both runs: H = (Y(+a) - Y(-a)) / (2 a), Y = (2/Tm) int v_out exp(-j w t) dt. Two levels (a, RelTol
1e-11, 4 nodes; a/2, RelTol 1e-12, 7 nodes) give the self-refinement column. Coherent frequencies only
(an integer number of switching periods per modulation period). The closed type-III loop is
closed_type3 below.
"""
import math
from dataclasses import replace

import numpy as np

from .plecs import SETTINGS

T, DUTY, WARM = 1e-5, .38, 160
FREQS = (50., 500., 5000.)
AMPLITUDE = {"duty": 1e-3, "line": .03, "Zout": .025}
LEVELS = ({"reltol": 1e-11, "abstol": 1e-12, "nodes": 4, "scale": 1.}, {"reltol": 1e-12, "abstol": 1e-13, "nodes": 7, "scale": .5})


def falling_edges(freq, a, ncycles):
    on = np.arange(ncycles) * T
    off = on + DUTY * T
    w = math.tau * freq
    for _ in range(8):
        err = off - on - T * (DUTY + a * np.cos(w * off))
        off -= err / (1. + T * a * w * np.sin(w * off))
    return on, off


def _deck(orbit, port, freq, a, ncycles):
    from .cases import as_time_deck
    sim = orbit.sim
    deck = as_time_deck(sim, "tran", ncycles * T)
    els = []
    for e in deck.elements:
        if port == "line" and e.name == "Vg":
            e = replace(e, form="sin", values=(e.values[0], a, freq, 0., 0., 90.))
        if port == "Zout" and e.name == "Sink":
            e = replace(e, form="sin", values=(0., a, freq, 0., 0., 90.))
        els.append(e)
    on, off = falling_edges(freq, a if port == "duty" else 0., ncycles)
    toggles = np.empty(2 * ncycles - 1)
    toggles[0::2], toggles[1::2] = off, on[1:]
    gates = {"hi": (tuple(toggles), 1), "lo": (tuple(toggles), 0)}
    return replace(deck, elements=tuple(els)), gates, np.r_[on, off]


def _response(session, case, folder, port, freq, level):
    cfg = LEVELS[level]
    a = AMPLITUDE[port] * cfg["scale"]
    k = round(1 / (freq * T))
    ncycles = WARM + k
    start, stop = WARM * T, ncycles * T
    runs = {}
    edges = []
    for sign in (1, -1):
        deck, gates, e = _deck(case.orbit, port, freq, sign * a, ncycles)
        runs[sign] = (deck, gates)
        edges.append(e)
    bounds = np.unique(np.r_[start, stop, *edges])
    bounds = bounds[(bounds >= start) & (bounds <= stop)]
    x, w = np.polynomial.legendre.leggauss(cfg["nodes"])
    mid, half = (bounds[1:] + bounds[:-1]) / 2, np.diff(bounds) / 2
    times = (mid[:, None] + half[:, None] * x).ravel()
    weights = (half[:, None] * w).ravel()
    settings = dict(SETTINGS, reltol=cfg["reltol"], abstol=cfg["abstol"])
    out = {}
    for sign, (deck, gates) in runs.items():
        from .plecs_model import build_model
        tag = f"fx_{port}_{int(freq)}_{level}_{'p' if sign > 0 else 'n'}"
        stem = "xv_smallsignal_open_pwm_" + tag
        text, labels = build_model(deck, stem, ("v(out)",), duration=stop, settings=settings, gate_signals=gates)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / (stem + ".plecs")
        path.write_text(text, encoding="utf-8")
        opts = {"TimeSpan": float(stop), "RelTol": cfg["reltol"], "AbsTol": cfg["abstol"], "MaxStep": T / 64,
                "Timeout": 600., "OutputTimes": times.tolist(), "OutputTimesOption": "specified"}
        ((t, y),) = session.run(path, labels, [opts])
        if len(t) != len(times) or np.max(np.abs(t - times)) > 1e-15:
            raise ValueError("PLECS output times differ from the requested Gauss nodes")
        out[sign] = np.sum(weights * y["v(out)"] * np.exp(-2j * np.pi * freq * t)) * 2 / (stop - start)
    h = (out[1] - out[-1]) / (2 * a)
    return -h if port == "Zout" else h


SETTINGS_NOTE = ("PLECS {v} radau; physical switched buck (native components, modulated gate edges by C-Script events); "
                 "centred +/-a perturbation, warm-up {warm} periods, Gauss-Legendre projection over one modulation "
                 "period; level 0: a={a0}, RelTol 1e-11, AbsTol 1e-12, 4 nodes; level 1: a/2, RelTol 1e-12, AbsTol 1e-13, 7 nodes")


def open_pwm(session, folder, orbit, model, reference):
    """Rows in the small_signal format for tool 'plecs' at the coherent frequencies FREQS."""
    from types import SimpleNamespace
    case = SimpleNamespace(orbit=orbit)
    oracle = reference(np.asarray(FREQS), False)
    rows = []
    for port in ("duty", "line", "Zout"):
        pred = (model.transfer(port, "out", list(FREQS)) if port != "Zout"
                else -np.asarray(model.transfer("load", "out", list(FREQS))))
        for j, freq in enumerate(FREQS):
            coarse = _response(session, case, folder, port, freq, 0)
            fine = _response(session, case, folder, port, freq, 1)
            em, ex, ref = complex(pred[j]), complex(fine), complex(oracle[port][j])
            scale = max(abs(ex), 1e-30)
            selferr = abs(fine - coarse) / scale
            uncertified = selferr > 3e-5
            rows.append(dict(group="smallsignal", case="open-PWM", signal=port, quantity="transfer", tool="plecs",
                             engine=str(em), external=str(ex), scale=scale, abs_error=abs(em - ex),
                             relative=abs(em - ex) / scale, self_delta=selferr, bar=2 * selferr + 1e-12,
                             theory=str(ref), theory_engine=abs(em - ref) / scale, theory_ext=abs(ex - ref) / scale,
                             reference_status="uncertified" if uncertified else "measured",
                             verdict="unresolved" if uncertified else
                             "within" if abs(em - ex) <= 2 * abs(fine - coarse) + 1e-12 * scale else "above",
                             hz=freq, settings=SETTINGS_NOTE.format(v=session.version or "5.0", warm=WARM,
                                                                    a0=AMPLITUDE[port])))
    return rows


# ---------------------------------------------------------------------------------------------------------------
# Closed type-III loop (pwlx.smallsignal.examples.buck_loop("III")): the physical buck, compensator network, reset
# ramp and the trailing-edge latch (clock at k T, off when the trigger guard crosses zero upward, at the latest at
# 0.94 T) as a PLECS model; the loop gain by the Middlebrook dual injection of small_signal.run_frequency (series
# voltage Vs, shunt current Ip), line transfer and output impedance by +/-a injections at coherent frequencies.
# small enough that the response is linear: 20x larger amplitudes give the same values to 3 digits. The coarse / fine difference (3.5e-3 of scale at 50 Hz) is the O(h^2) error of the trapezoid projection
# over 64 / 128 points per switching period (kinks at the edges), not the amplitude: rows stay 'uncertified' until
# the projection is done inside the model (product with sin / cos into an Integrator block)
CLOSED_AMPLITUDE = {"series": 1e-4, "shunt": 1e-4, "line": 1.5e-3, "load": 1.25e-3}
CLOSED_SOURCE = {"series": "Vs", "shunt": "Ip", "line": "Vg", "load": "Sink"}
CLOSED_LABELS = ("v(out)", "v(sense)", "Vs.i", "Int.i", "Rf0.i", "Rf1.i")
CLOSED_LEVELS = ({"reltol": 1e-11, "abstol": 1e-12, "points": 64, "scale": 1.},
                 {"reltol": 1e-12, "abstol": 1e-13, "points": 128, "scale": .5})
CLOSED_NOTE = ("PLECS {v} radau; closed type-III buck (native components; latch = C-Script with a zero-crossing "
               "signal on the trigger guard, clock k T, maximum duty 0.94), state seeded from the engine orbit at t = 0 "
               "and run on; centred +/-a injection, warm-up max(160 T, one modulation period), trapezoid projection over "
               "one modulation period on a uniform grid; level 0: 64 points / T, RelTol 1e-11; level 1: a/2, 128 points / "
               "T, RelTol 1e-12")


def _closed_model(orbit, port, freq, a, ncycles, name, settings):
    from .cases import as_time_deck
    from .plecs_model import build_model
    sim = orbit.sim
    deck = as_time_deck(sim, "tran", ncycles * T)
    start = orbit.state("start")
    els = []
    for e in deck.elements:
        p = dict(e.params)
        if e.kind == "c":
            p["ic"] = float(start[e.name + ".v"])
        elif e.kind == "l":
            p["ic"] = float(start[e.name + ".i"])
        e = replace(e, params=tuple(p.items()))
        if e.name == CLOSED_SOURCE[port]:
            e = replace(e, form="sin", values=(e.values[0], a, freq, 0., 0., 90.))
        els.append(e)
    deck = replace(deck, elements=tuple(els))
    by_name = {e.name: e for e in deck.elements}
    trig = sim.triggers[0]

    def control(graph):
        terms = []
        for key, coeff in trig.expr.items():
            el, kind = key.rsplit(".", 1)
            sig = graph.current_signals[el] if kind == "i" else graph.voltage(*by_name[el].nodes[:2])
            terms.append((sig, coeff))
        guard = graph.weighted_sum(terms, trig.const_user)
        hi = graph.pwm_latch(guard, T, .94)
        return {"hi": hi, "lo": graph.weighted_sum([(hi, -1.)], 1.)}
    currents = [k.rsplit(".", 1)[0] for k in trig.expr if k.endswith(".i")]
    return build_model(deck, name, CLOSED_LABELS, duration=ncycles * T, settings=settings,
                       gate_control=({"hi": 1, "lo": 0}, control), extra_currents=currents)


def _closed_response(session, orbit, folder, port, freq, level):
    cfg = CLOSED_LEVELS[level]
    a = CLOSED_AMPLITUDE[port] * cfg["scale"]
    k = round(1 / (freq * T))
    warm = max(WARM, k)
    ncycles = warm + k
    start, stop = warm * T, ncycles * T
    times = start + np.arange(k * cfg["points"] + 1) * T / cfg["points"]
    settings = dict(SETTINGS, reltol=cfg["reltol"], abstol=cfg["abstol"])
    out = {}
    for sign in (1, -1):
        stem = f"xv_smallsignal_closed_type3_{port}_{int(freq)}_{level}_{'p' if sign > 0 else 'n'}"
        text, labels = _closed_model(orbit, port, freq, sign * a, ncycles, stem, settings)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / (stem + ".plecs")
        path.write_text(text, encoding="utf-8")
        opts = {"TimeSpan": float(stop), "RelTol": cfg["reltol"], "AbsTol": cfg["abstol"], "MaxStep": T / 64,
                "Timeout": 1800., "OutputTimes": times.tolist(), "OutputTimesOption": "specified"}
        ((t, y),) = session.run(path, labels, [opts])
        if len(t) != len(times) or np.max(np.abs(t - times)) > 1e-15:
            raise ValueError("PLECS output times differ from the requested grid")
        w = np.full(len(t), T / cfg["points"])
        w[0] = w[-1] = T / cfg["points"] / 2
        e = np.exp(-2j * np.pi * freq * t) * 2 / (stop - start)
        sig = dict(y)
        sig["arm"] = -(sig["Int.i"] + sig["Rf0.i"] + sig["Rf1.i"])
        out[sign] = {n: np.sum(w * v * e) for n, v in sig.items()}
    return {n: (out[1][n] - out[-1][n]) / (2 * a) for n in out[1]}


def closed_type3(session, folder, orbit, model, reference, probes):
    """Rows in the small_signal format for tool 'plecs', case closed-type-III, at the coherent FREQS."""
    oracle = reference(np.asarray(FREQS), True)
    pred = {"loop": np.asarray(model.loop_gain(probes(), list(FREQS))),
            "line": np.asarray(model.transfer("line", "output", list(FREQS))),
            "Zout": -np.asarray(model.transfer("load", "output", list(FREQS)))}
    levels = []
    for level in (0, 1):
        res = {}
        for port in ("series", "shunt", "line", "load"):
            res[port] = [_closed_response(session, orbit, folder, port, f, level) for f in FREQS]
        got = {}
        vr = np.array([-r["v(out)"] for r in res["series"]])
        vd = np.array([r["v(sense)"] for r in res["series"]])
        ir = np.array([r["Vs.i"] for r in res["shunt"]])
        ii = np.array([r["arm"] for r in res["shunt"]])
        got["loop"] = (vr * ir - vd * ii) / (vr * ii + ir * vd + 2 * vd * ii)
        got["line"] = np.array([r["v(out)"] for r in res["line"]])
        got["Zout"] = -np.array([r["v(out)"] for r in res["load"]])
        levels.append(got)
    rows = []
    for label in ("loop", "line", "Zout"):
        for j, freq in enumerate(FREQS):
            em, ex, coarse = complex(pred[label][j]), complex(levels[1][label][j]), complex(levels[0][label][j])
            ref = complex(oracle[label][j])
            scale = max(abs(ex), 1e-30)
            selferr = abs(ex - coarse) / scale
            uncertified = selferr > 3e-5
            rows.append(dict(group="smallsignal", case="closed-type-III", signal=label, quantity="transfer",
                             tool="plecs", engine=str(em), external=str(ex), scale=scale, abs_error=abs(em - ex),
                             relative=abs(em - ex) / scale, self_delta=selferr, bar=2 * selferr + 1e-12,
                             theory=str(ref), theory_engine=abs(em - ref) / scale, theory_ext=abs(ex - ref) / scale,
                             reference_status="uncertified" if uncertified else "measured",
                             verdict="unresolved" if uncertified else
                             "within" if abs(em - ex) <= 2 * abs(ex - coarse) + 1e-12 * scale else "above",
                             hz=freq, settings=CLOSED_NOTE.format(v=session.version or "5.0")))
    return rows
