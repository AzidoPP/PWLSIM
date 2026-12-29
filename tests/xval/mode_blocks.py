"""Small signal of the mode blocks (rate limiter, clamped integrator) against PLECS, SIMPLIS and ngspice.

Two decks, the same text for every tool: a rate limiter in a first-order loop with a square reference (slewing after
each edge, catching up, tracking) and a clamped PI in a first-order loop (hold at a limit, release when the error
reverses).  The engine value is pwlx.smallsignal.linearize on the deck's own orbit, reference Vr -> v(o).

  plecs    native Rate Limiter / Integrator with limits; transient multitone: Vr = 1 + a sum sin(2 pi f_i t) at the
           tones f_i = n_i / (N T) (whole record of N clock periods, no tone on another's second-order product or
           image), +a and -a (even orders cancel), warm-up of whole records, the tones by Gauss-Legendre quadrature
           between the clock edges; bar = compare.tool_bar of the change between (a, RelTol 1e-10, 16 panels per half
           period) and (a / 2, 1e-12, 32 panels)
  simplis  POP + AC (SIMPLIS-FX); the rate limiter as x' = i(u - x) through a VPWLR i = K e between -fall / K and
           rise / K, outer slopes eps K (positive, as VPWLR needs), its current sensed by a 0 V source, x(0) = u(0);
           the clamped integrator as the writer's form; bar = the relaxation ladder (K and 10 K; writer tau and
           tau / 10) and SIMPLIS's stated 0.5 dB / 1 degree
  ngspice  positive and negative perturbations of each tone simulated together on the same time mesh.
           Integrate the differential output over a common clock and signal period; bar = compare.tool_bar of the change
           between (1 mV, T/2000) and (0.5 mV, T/4000), its floor the finest relative tolerance of ngspice's error
           control on each branch's v(o), carried through the difference of the branches (max |v(o)| / 2 a).
           Measure the relaxation change separately at fixed amplitude and step.

usage: python -B -m tests.xval.mode_blocks rate|pi engine|plecs|simplis|ngspice OUTDIR
"""
import math
import re
import sys
import time
from pathlib import Path

import numpy as np

from pwlx import netlist as N
from pwlx.smallsignal import Source, linearize

T = 1e-3
RECORD = 42                       # clock periods per multitone record
TONES = (3, 5, 14)                # f_i = n_i / (RECORD T): 71.4, 119, 333 Hz
FREQS = tuple(n/(RECORD*T) for n in TONES)

DECKS = {
    "rate": """* rate limiter in a first-order loop
{SRC}
Shi a r hi swm
Slo r 0 lo swm
.model swm SW(ron=1m roff=1e9)
Eu u 0 VALUE={{V(r) - 0.5*V(o)}}
Erl y 0 SLEW u 0 4000 5000
R1 y o 1
C1 o 0 600u
.period 1m
.pwl_gates hi (0 0.5m)
.pwl_gates lo (0.5m 1m)
{ANALYSIS}
.end
""",
    "pi": """* clamped PI in a first-order loop
{SRC}
Shi a r hi swm
Slo r 0 lo swm
.model swm SW(ron=1m roff=1e9)
Vinj m o 0
Epi x 0 INTEG r m 20000 LO=-0.05 HI=1.05
Ey y 0 VALUE={{0.5*V(r) - 0.5*V(m) + V(x)}}
R1 y o 1
C1 o 0 150u
.period 1m
.pwl_gates hi (0 0.5m)
.pwl_gates lo (0.5m 1m)
{ANALYSIS}
.end
""",
}


def source(amplitude, tone=None):
    """v(a) = Vr = 1 V plus the tones (grounded sources summed by an E), or one tone on Vr itself, or plain DC"""
    if not amplitude:
        return "Vr a 0 DC 1"
    if tone is not None:
        return f"Vr a 0 SIN(1 {amplitude:.17g} {FREQS[tone]:.17g})"
    lines = ["Vr d 0 DC 1"]
    for i, f in enumerate(FREQS):
        lines.append(f"Vt{i} t{i} 0 SIN(0 {amplitude:.17g} {f:.17g})")
    lines.append("Ea a 0 VALUE={V(d)" + "".join(f" + V(t{i})" for i in range(len(FREQS))) + "}")
    return "\n".join(lines)


def deck(case, amplitude=0., analysis=".steady", tone=None):
    return N.elaborate(N.parse(DECKS[case].format(SRC=source(amplitude, tone), ANALYSIS=analysis)))


def engine(case, freqs=FREQS):
    sim = N.simulator(deck(case))
    orbit = sim.steady_state(tol=1e-12, nsamp=20)
    name = next(e.name for e in sim.ckt.elements if e.name.lower() == "vr")
    model = linearize(orbit, {"vr": Source(name)}, {"out": "v(o)"})
    return np.asarray(model.transfer("vr", "out", np.asarray(freqs)))


def tones(t, y, weights, span):
    """peak phasors of y at the tones over a whole record (weights: quadrature weights of the samples)"""
    return np.array([2*np.sum(weights*y*np.exp(-2j*np.pi*f*t))/span for f in FREQS])


def per_unit(plus, minus, amplitude):
    return (plus - minus)/(2*amplitude*-1j)         # a sin(w t) has the peak phasor -j a


def plecs(case, out):
    from .plecs import Session
    from .plecs_model import SETTINGS, build_model
    session = Session()
    ok, why = session.reachable()
    if not ok:
        raise SystemExit(why)
    span = RECORD*T
    warm = math.ceil(40*T/span)*span
    stop = warm + span
    levels = []
    peak = 0.
    for a, reltol, abstol, panels in ((2e-3, 1e-10, 1e-12, 16), (1e-3, 1e-12, 1e-13, 32)):
        bounds = np.arange(warm, stop + T/4, T/(2*panels))
        bounds = bounds[bounds <= stop + 1e-15]
        x, w = np.polynomial.legendre.leggauss(6)
        mid, half = (bounds[1:]+bounds[:-1])/2, np.diff(bounds)/2
        times, weights = (mid[:, None] + half[:, None]*x).ravel(), (half[:, None]*w).ravel()
        ph = {}
        for sign in (1, -1):
            stem = f"modeblocks_{case}_{panels}_{'p' if sign > 0 else 'n'}"
            settings = dict(SETTINGS, reltol=reltol, abstol=abstol)
            text, labels = build_model(deck(case, sign*a, f".tran {stop:.17g}"), stem, ("v(o)",), duration=stop,
                                       settings=settings)
            out.mkdir(parents=True, exist_ok=True)
            path = out / (stem + ".plecs")
            path.write_text(text, encoding="utf-8")
            opts = {"TimeSpan": float(stop), "RelTol": reltol, "AbsTol": abstol, "MaxStep": T/64, "Timeout": 900.,
                    "OutputTimes": times.tolist(), "OutputTimesOption": "specified"}
            ((t, y),) = session.run(path, labels, [opts])
            ph[sign] = tones(t, y["v(o)"], weights, span)
            peak = max(peak, float(np.max(np.abs(y["v(o)"]))))
        levels.append(per_unit(ph[1], ph[-1], a))
    # the tool's resolution of a branch's v(o), carried through the difference of the two branches
    return FREQS, levels, f"PLECS {session.version}", peak / (2*a), 0.


def own_slew(text, K, rise=4000., fall=5000., eps=1e-12):
    lines, own = [], False
    for line in text.splitlines():
        if not line.startswith("+"):
            own = re.match(r"(Cerl_x0|Erl_u|Erl_x|Gerl_k|\.MODEL Merl_g|!Rerl_g|Ferl_g|Erl) ", line)
        if not own:
            lines.append(line)
    xs = [-fall/K - 1., -fall/K, rise/K, rise/K + 1.]
    ys = [-fall - eps*K, -fall, rise, rise + eps*K]
    model = ".MODEL M_slew VPWLR NSEG=3 " + " ".join(f"X{i}={x:.17g} Y{i}={y:.17g}" for i, (x, y) in enumerate(zip(xs, ys)))
    u = re.search(r'(?m)^\* node "?u"? = (\S+)', text)[1]
    y = re.search(r'(?m)^\* node "?y"? = (\S+)', text)[1]
    end = lines.index(".END")
    lines[end:end] = ["C_x 8801 0 1 IC=0.5", f"E_e 8802 0 {u} 8801 1", "!R_slew 8802 8803 M_slew IC=2",
                      "V_sense 8803 0 DC 0", "F_x 0 8801 V_sense 1", model, f"E_y {y} 0 8801 0 1"]
    return "\n".join(lines) + "\n"


def simplis(case, out):
    from pwlx import simplis_bridge as B
    from pwlx import toolpaths
    from pwlx.netlist import simplis as W
    levels, freqs = [], None
    saved = W.MODE_BLOCK_RELAXATION
    try:
        for scale in (1., .1):
            W.MODE_BLOCK_RELAXATION = saved*scale
            text = W.write_simplis(deck(case))
            if case == "rate":
                text = own_slew(text, 1e9/scale)
            text, n = re.subn(r"(?m)^(Vr) (\S+) (\S+) .*$", r"\1 9999 \3 DC 1\nVAC_vr \2 9999 AC 1 0", text)
            assert n == 1
            lines = text.splitlines()
            j = [i for i, line in enumerate(lines) if line.startswith(".POP")][0] + 1
            while j < len(lines) and lines[j].startswith("+"):
                j += 1
            lines.insert(j, "+ CONVERGENCE=1.0e-12")
            lines.insert(j+1, f".AC DEC 10 {FREQS[0]:.15g} {FREQS[-1]:.15g}")
            text = "\n".join(lines) + "\n"
            node = re.search(r'(?m)^\* node "?o"? = (\S+)', text)[1]
            text = text.replace(".PRINT ALL", f".PRINT V({node})")
            run = B.run(text, str(out / f"simplis_{case}_{scale:g}_{time.time_ns()}"), timeout=300.,
                        exe=str(toolpaths.simplis()), raise_on_error=False)
            if not run.ok:
                raise SystemExit("SIMPLIS: " + " / ".join(" ".join(m["text"].split())[:300] for m in run.errors))
            tab = run.tables["f2"]
            idx = {n.lower(): i for i, n in enumerate(tab["names"])}
            key = f"v({node})".lower()
            freqs = tab["data"][:, 0]
            levels.append(tab["data"][:, idx[key+".real"]] + 1j*tab["data"][:, idx[key+".imag"]])
    finally:
        W.MODE_BLOCK_RELAXATION = saved
    return freqs, levels, "SIMPLIS 8.40", np.abs(levels[-1]), 0.


def record_tones(t, y, start):
    """Integrate adaptive samples over one common period of the clock and all tones."""
    span = RECORD*T
    stop = start + span
    if t[0] > start or t[-1] < stop:
        raise ValueError("incomplete mode-block measurement record")
    u = np.r_[start, t[(t > start) & (t < stop)], stop]
    w = np.zeros_like(u)
    w[1:] += np.diff(u)/2
    w[:-1] += np.diff(u)/2
    return tones(u, np.interp(u, t, y), w, span)


def _differential_deck(case, tone, stop, amplitude, relaxation):
    """Both polarities see the same adaptive steps and the same clock breakpoints."""
    from pwlx.netlist import ngspice as writer
    from unittest.mock import patch

    lines = ["* mode blocks: symmetric perturbations on one time grid"]
    with patch.object(writer, "MODE_BLOCK_RELAXATION", relaxation*writer.MODE_BLOCK_RELAXATION):
        for port, sign in (("p", 1), ("n", -1)):
            circuit = deck(case, sign*amplitude, f".tran {stop:.17g}", tone=tone)
            body, sep, analysis = writer.write_ngspice(circuit, explicit_until=stop).partition(".tran ")
            if not sep or not analysis.strip().lower().endswith(".end"):
                raise ValueError("missing transient analysis in mode-block deck")
            lines.extend((f".subckt branch{port} o", body.rstrip(), f".ends branch{port}",
                          f"X{port} o{port} branch{port}"))
    return "\n".join(lines + [".tran " + analysis])


def ngspice(case, out):
    from pwlx import toolpaths
    from . import solvers
    from .probes import Probe
    span = RECORD*T
    warm = math.ceil(40*T/span)*span
    stop = warm + span
    levels, scale = [], []
    for div, amplitude, relaxation, rel in ((2000, 1e-3, 1, 0), (4000, .5e-3, 1, 1), (2000, 1e-3, 2, 0)):
        level, peak = [], 0.
        for i in range(len(FREQS)):
            text = _differential_deck(case, i, stop, amplitude, relaxation)
            tab = solvers.ngspice(toolpaths.ngspice(), out / f"ng_{case}_{div}_{relaxation}_{i}",
                                  text, [Probe("p", "op"), Probe("n", "on")], step=T/div, end=stop, level=rel)
            # Subtract before integration to cancel the common switching waveform.
            delta = record_tones(tab.t, tab.y["p"] - tab.y["n"], warm)[i]
            level.append(delta / (-2j*amplitude))
            peak = max(peak, float(np.max(np.abs(tab.y["p"]))), float(np.max(np.abs(tab.y["n"]))))
        levels.append(np.array(level))
        scale.append(peak / (2*amplitude))
    # the fine level's resolution of a branch's v(o), carried through the difference of the two branches
    return FREQS, levels, "ngspice 46", scale[1], solvers.ngspice_reltol(1, False)


def within_refinement(tool, response, levels, scale, reltol=0.):
    """Check each tone against the tool's bar (compare.tool_bar: twice the change on refinement plus what the tool can
    be trusted to on the scale scale of the measurement, reltol its finest relative tolerance), with the SIMPLIS-FX
    resolution."""
    from .compare import tool_bar
    if not len(response) or len(levels) < 2 or any(np.shape(a) != np.shape(response) for a in levels):
        raise ValueError("incomplete mode-block ladder")
    if not np.all(np.isfinite(response)) or not np.all(np.isfinite(levels)):
        raise ValueError("nonfinite mode-block response")
    coarse, fine = levels[:2]
    bar = tool_bar(tool, abs(fine - coarse), scale, reltol=reltol)
    if tool == "simplis":
        from .metrics import complex_bars
        db, deg = complex_bars(fine, bar, fx=True)
        ratio = response / fine
        return (abs(20*np.log10(abs(ratio))) <= db) & (abs(np.angle(ratio, deg=True)) <= deg)
    return abs(fine - response) <= bar


def main():
    case, tool, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    if tool == "engine":
        for f, h in zip(FREQS, engine(case)):
            print(f"{case} engine f={f:.6g} H={h:.10g}")
        return
    freqs, levels, version, scale, reltol = {"plecs": plecs, "simplis": simplis, "ngspice": ngspice}[tool](case, out)
    h = engine(case, freqs)
    ok = within_refinement(tool, h, levels, scale, reltol)
    from .compare import tool_bar
    bars = tool_bar(tool, abs(levels[1] - levels[0]), scale, reltol=reltol)
    for i, f in enumerate(freqs):
        e, coarse, fine = h[i], levels[0][i], levels[1][i]
        relax = f" relaxation {abs(levels[2][i]-coarse)/abs(e):.3g}" if len(levels) > 2 else ""
        print(f"{case} {version} f={f:.6g}: engine {e:.8g} tool {fine:.8g} rel {abs(fine/e-1):.3g} "
              f"change {abs(fine-coarse)/abs(e):.3g} bar {np.broadcast_to(bars, h.shape)[i]/abs(e):.3g}{relax} "
              f"{'WITHIN' if ok[i] else 'OUTSIDE'}")
    return int(not np.all(ok))


if __name__ == "__main__":
    raise SystemExit(main())
