"""Digital voltage-mode buck: the engine's sampled-data small signal against SIMPLIS, PLECS, ngspice and time_fra.

One deck (A cards): 12 V buck, ideal switches, L 20 uH, C 20 uF, R 2 Ohm; a 100 kHz CLOCK samples
v(ref, sense) with a backward-Euler PI (kp 0.01, ki 300) and one sample of computation delay, one DTF card
C(z)/z (node dn); a COMP of x = v(dn) + v(en) against a 0 .. 1 V sawtooth gates the switches (trailing-edge DPWM).
The engine's PID + ZOH form of the same loop is tests/smallsignal/test_digital_buck.py.
Two probes:
* analog: Vi in series between the output and the sensed node, T = -V(out)/V(sense) at the tone frequency (the
  sampler folds every image into it: P0 / (1 + L - P0), theory note);
* digital: Ve sampled by a ZOH on the same clock (en) and added to the duty command, T = -V(dn)/V(x): both are held
  on the same write instants, so the ratio of their phasors is the ratio of the sample sequences, the z-domain loop
  gain L(z).
The loop is not exactly linear: an edge moved by Delta = T dd adds the on-pulse int_{DT}^{DT+Delta} exp(A(T-t)) B V_g
dt = exp(A(1-D)T) (Delta - A Delta^2 / 2 + ...) B V_g, a second-order term of relative size about Delta / (2 (1-D) T)
at the sampled output.  A finite-amplitude transient injection therefore measures the small-signal ratio only where
no second-order product of two tones lands on a measured tone or its image: the transient runs inject the tone sets
TONE_SETS one set at a time, with no sum, difference or double of two tones of a set equal to a tone of the set or to
its image (modulo 200 F0); the change between amplitude A and A/10 is part of the bar.

Methods and bars:
* engine: linearize (analog: Source('vi'); digital: Source('ve') through the deck's ZOH, and Register('ad.y0') of the
  native circuit, which must agree to rounding).
* SIMPLIS: POP, then its AC analysis around it (the deck's sampled blocks are its acquisition switches, T_ACQ =
  1e-7 x clock period); two POP / output levels; bar max(2 x change + 1e-6, 0.5 dB, 1 degree) (Reference Manual 11.2).
* PLECS, ngspice: transient from the engine's orbit (storage states; registers from their initial values) with one
  tone set at a time, Fourier coefficients over whole F0 periods after SETTLE periods; bar 2 x the change between two
  refinement levels + the settling change (last two F0 windows) + the change from amplitude A to A/10.
* time_fra: the engine's held-sine injection, one tone at a time; 61 and 127 held steps per tone cycle.
Measured (engine route equal to the closed form of tests/smallsignal/test_digital_buck.py to 3e-15): digital probe:
SIMPLIS within its print (1e-6), PLECS within 2.2e-6 (amplitude change A to A/10 at most 3.6e-6), time_fra within
1e-5; analog probe: PLECS within 1.2e-6, SIMPLIS-AC within 0.47 degree and 4e-4 in magnitude (its accuracy
envelope), time_fra within 1e-2 (the held injection steps fold onto f through the sampler: its bar).  With all six
tones in one run (second-order products on tones) PLECS's digital ratio moved by 2.8e-3 at 2 mV and 2.8e-4 at 0.2 mV.
ngspice stops with 'timestep too small' in the comparator switch at a carrier reset (edges 2e-5 T and 1e-3 T, with
and without hysteresis, gear and trapezoidal): no ngspice value.

usage: python -B -m tests.xval.sampled_loop [--tools simplis,plecs,ngspice,time_fra] [--probe analog|digital|both]
"""
from __future__ import annotations

import argparse
import math
import re
import time
from pathlib import Path

import numpy as np

T, VG, VREF = 1e-5, 12.0, 5.0
L, C, R = 20e-6, 20e-6, 2.0
KP, KI = 0.01, 300.0
F0 = 500.0                                # tone grid: TONES x F0 (F0 = 1 / (200 T))
# each tone period a whole number of clock periods (time_fra judges single tone cycles); within a set no sum,
# difference or double of two tones equals a tone of the set or its image modulo 200 (second-order products)
TONE_SETS = ((1, 4, 10, 25, 40), (50,))
TONES = tuple(m for tones in TONE_SETS for m in tones)
AMPLITUDE = 2e-3                          # V per tone
SETTLE, MEASURE = 4, 2                    # F0 periods
NGSPICE_VH = 1e-6


def deck_text(probe=None, amplitude=0., tones=(), hysteresis=0.):
    """the deck; probe 'analog' / 'digital': Vi / Ve carry the tones (multiples of F0) with this amplitude each"""
    def source(name, a, b, active):
        if not active or not len(tones):
            return f"{name} {a} {b} 0"
        # a sum of sines: one SIN source per tone in series
        nodes = [a] + [f"{name}_{k}" for k in range(1, len(tones))] + [b]
        return "\n".join(f"{name}{k} {nodes[k]} {nodes[k + 1]} SIN(0 {amplitude!r} {m * F0!r})"
                         for k, m in enumerate(tones))
    analog, digital = probe == "analog", probe == "digital"
    return "\n".join([
        '.title "digital voltage-mode buck"',
        ".model msw SW(ron=0 roff=inf)",
        f"Vin in 0 {VG!r}", "S1 in sw aq msw", "S2 sw 0 aqn msw",
        f"L1 sw out {L!r}", f"C1 out 0 {C!r}", f"R1 out 0 {R!r}",
        source("Vi", "sense", "out", analog),
        f"Vref ref 0 {VREF!r}", "Rref ref 0 1",
        f"Ack CLOCK {T!r} 0 0.5",
        # the PI with one sample of computation delay: C(z) / z = ((kp + ki T) z - kp) / (z (z - 1))
        f"Apid DTF ref sense dn ack ({KP + KI * T!r} {-KP!r}) (1 -1 0)",
        source("Ve", "e", "0", digital), "Re e 0 1",
        "Ae ZOH e 0 en ack",
        "Ex x 0 VALUE={V(dn)+V(en)}",
        f"Vcar car 0 PWL(0 0 {T!r} 1) R=0",
        f"Aq COMP x car VH={hysteresis!r}", "Aqn NOT aq",
        f".period {T!r}"])


def frequencies():
    return np.array([m * F0 for m in TONES])


def engine(backend="cpp"):
    """{probe: T at the tone frequencies} from the engine's orbit and small-signal model, and the orbit"""
    import pwlx.netlist as N
    from pwlsim import get_backend, set_backend
    from pwlx.smallsignal import Injection, Source, linearize
    previous_backend = get_backend()
    set_backend(backend)
    try:
        sim = N.simulator(N.elaborate(N.parse(deck_text())), steps=32)
        sim.bisect_rtol = 1e-14
        orbit = sim.steady_state(tol=1e-12)
        model = linearize(orbit, {"analog": Source("vi"), "digital": Source("ve")},
                          {"out": "v(out)", "sense": "v(sense)", "dn": "v(dn)", "x": "v(x)"})
        f = frequencies()
        return orbit, {"analog": model.loop_gain(Injection("analog", returned="out", driven="sense"), f),
                       "digital": model.loop_gain(Injection("digital", returned="dn", driven="x"), f)}
    finally:
        set_backend(previous_backend)


def phasors(t, y, f, ta, tb):
    """Fourier coefficients 2/(tb - ta) int y exp(-j 2 pi f t) dt of the piecewise-linear interpolant of samples
    (t, y) over [ta, tb] (exact for that interpolant)"""
    t, y = np.asarray(t, float), np.asarray(y, float)
    inside = (t > ta) & (t < tb)
    tt = np.r_[ta, t[inside], tb]
    yy = np.r_[np.interp(ta, t, y), y[inside], np.interp(tb, t, y)]
    keep = np.r_[True, np.diff(tt) > 0]
    tt, yy = tt[keep], yy[keep]
    out = []
    for fk in np.atleast_1d(f):
        w = 2 * np.pi * fk
        h = np.diff(tt)
        a, b = yy[:-1], yy[1:]
        e0, e1 = np.exp(-1j * w * tt[:-1]), np.exp(-1j * w * tt[1:])
        # int_0^h (a + (b - a) s / h) exp(-j w (t0 + s)) ds, exactly
        jw = 1j * w
        seg = (a * e0 - b * e1) / jw + (b - a) / h * (e0 - e1) / (jw * jw)
        out.append(2 * np.sum(seg) / (tb - ta))
    return np.array(out)


def sequence(t, y, f, ta, tb):
    """component at f of the samples of a held waveform: its values in the middle of each clock period of [ta, tb]
    (away from the writes, so the side a tool prints at a write instant does not matter)"""
    tk = ta + (np.arange(int(round((tb - ta)/T))) + .5)*T
    yk = np.interp(tk, np.asarray(t, float), np.asarray(y, float))
    return np.array([2*np.mean(yk*np.exp(-2j*np.pi*fk*(tk - .5*T))) for fk in np.atleast_1d(f)])


def ratio(tab, probe, ta, tb, tones=TONES):
    f = np.array([m * F0 for m in tones])
    if probe == "analog":
        return -phasors(tab["t"], tab["v(out)"], f, ta, tb) / phasors(tab["t"], tab["v(sense)"], f, ta, tb)
    return -sequence(tab["t"], tab["v(dn)"], f, ta, tb) / sequence(tab["t"], tab["v(x)"], f, ta, tb)


def windows():
    span = 1 / F0
    ta = SETTLE * span
    return ta, ta + MEASURE * span, ta - span      # measured window and the window before it (settling check)


# ------------------------------------------------------------------------------------------------ tools
def _deck(probe, amplitude, tones, hysteresis=0.):
    import pwlx.netlist as N
    text = deck_text(probe, amplitude, tones, hysteresis)
    tb = windows()[1]
    return N.elaborate(N.parse(text + f"\n.tran {tb!r}"))


def _initial(orbit, text):
    """the engine's orbit start as the element initial conditions of L1 and C1 (the tools settle the registers
    themselves)"""
    names = orbit.sim.net.x_names
    x = orbit.x0
    for card, value in (("l1", x[names.index("l1.i")]), ("c1", x[names.index("c1.v")])):
        text, n = re.subn(r"(?m)^(%s .*) IC=\S+$" % card, lambda m: f"{m[1]} IC={value!r}", text)
        if n != 1:
            raise ValueError(f"no initial condition of {card} in the ngspice deck")
    return text


def ngspice_run(exe, folder, probe, level, orbit, amplitude, tones, timeout=600.):
    import pwlx.netlist as N
    from .probes import readouts
    from . import solvers
    # ngspice's comparator switch without hysteresis stops at the first carrier reset ('timestep too small'): a
    # hysteresis of NGSPICE_VH (of the 1 V carrier) moves the turn-off by NGSPICE_VH T, a duty offset of that size
    d = _deck(probe, amplitude, tones, NGSPICE_VH)
    names = ("v(out)", "v(sense)", "v(dn)", "v(x)")
    exported, probes = readouts(d, names)
    # finite clock and carrier edges: 2e-5 T stops ngspice's comparator switch on the carrier reset; the turn-on
    # inside a reset of width w moves with the command (w dx): the edge width is halved per level
    text = N.write_ngspice(exported, clock_edge_fraction=1e-3 / 2 ** level)
    text = _initial(orbit, text)
    ta, tb, tp = windows()
    errors = []
    for method in ("gear", "trap"):            # the xval rule: gear, then a trapezoidal retry
        try:
            tab = solvers.ngspice(exe, folder / method, text, probes, step=T / 512 / 2 ** level, end=tb, start=tp,
                                  level=level, active=True, timeout=timeout, method=method)
            return {"t": tab.t, **tab.y}
        except ValueError as exc:
            errors.append(f"{method}: {str(exc)[:200]}")
    raise ValueError("; ".join(errors))


def plecs_run(session, folder, probe, level, orbit, amplitude, tones, timeout=600.):
    from .plecs_model import SETTINGS, build_model
    levels = ({"reltol": 1e-10, "abstol": 1e-12, "steps": 256}, {"reltol": 1e-11, "abstol": 1e-13, "steps": 512},
              {"reltol": 1e-12, "abstol": 1e-14, "steps": 1024})
    cfg = levels[level]
    ta, tb, tp = windows()
    names = ("v(out)", "v(sense)", "v(dn)", "v(x)")
    settings = dict(SETTINGS, reltol=cfg["reltol"], abstol=cfg["abstol"])
    stem = f"dbuck_{probe}_{level}"
    text, labels = build_model(_deck(probe, amplitude, tones), stem, names, duration=tb, settings=settings)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (stem + ".plecs")
    path.write_text(text, encoding="utf-8")
    times = np.linspace(tp, tb, int(round((tb - tp) / T)) * 64 + 1)
    opts = {"TimeSpan": float(tb), "RelTol": cfg["reltol"], "AbsTol": cfg["abstol"], "MaxStep": float(T / cfg["steps"]),
            "Timeout": float(timeout), "OutputTimes": times.tolist(), "OutputTimesOption": "range"}
    ((t, y),) = session.run(path, list(labels), [opts])
    return {"t": t, **y}


def simplis_ac(exe, folder, probe, level, timeout=600.):
    """SIMPLIS POP and AC around it: the injection source carries AC 1; returns T at the tone frequencies"""
    import pwlx.netlist as N
    from pwlx import simplis_bridge as B
    d = N.elaborate(N.parse(deck_text() + "\n.steady"))
    text = N.write_simplis(d)
    src = "vi" if probe == "analog" else "ve"
    text, n = re.subn(r"(?mi)^(%s \d+ \d+) DC 0$" % src, r"\1 AC 1 0", text)
    if n != 1:
        raise ValueError("AC source line not found")
    conv = (1e-10, 1e-12)[level]
    text = re.sub(r"(?m)^(\.POP .*)$", lambda m: m[1] + f"\n+ CONVERGENCE={conv:.1e}", text)
    f = frequencies()
    text = text.replace("\n.END", f"\n.AC LIN {int(round(f[-1] / F0)) - 1} {F0!r} {f[-1]!r}\n.END", 1)
    run = B.run(text, str(folder), exe=str(exe), timeout=timeout)
    tab = run.tables["f2"]
    names = list(tab["names"])

    def node(label):
        k = names.index(f"V(#{label}).REAL")
        return np.interp(frequencies(), tab["data"][:, 0], tab["data"][:, k]) + \
            1j*np.interp(frequencies(), tab["data"][:, 0], tab["data"][:, k + 1])
    if not np.allclose(tab["data"][:, 0][np.searchsorted(tab["data"][:, 0], frequencies())], frequencies()):
        raise ValueError("the AC grid misses a tone frequency")
    if probe == "analog":
        return -node("out")/node("sense"), run.dbg
    return -node("n_dn")/node("n_x"), run.dbg


def time_fra_run(probe, orbit, steps, rtol=1e-8):
    """the engine's held-sine injection (pwlx.analysis.time_fra), one tone at a time, from the orbit start.  The
    held steps (steps per tone cycle) have images at f (1 + steps j); the sampler folds those at f + k / T onto f
    (relative size about 1 / (steps j)): the step count is the refinement of this method"""
    import pwlx.netlist as N
    from pwlx.analysis.core import time_fra
    from pwlx.smallsignal._engine_access import start_state
    src, (ret, drv) = ("vi", ("v(out)", "v(sense)")) if probe == "analog" else ("ve", ("v(dn)", "v(x)"))
    gains = {}
    x0 = start_state(orbit)
    for out in (ret, drv):
        # a fresh simulator per call: time_fra restores every source to its offset on exit, which removes the law of
        # the carrier source
        sim = N.simulator(N.elaborate(N.parse(deck_text())), steps=32)
        r = time_fra(sim, frequencies(), source=src, output=out, amplitude=AMPLITUDE, cycles=2,
                     samples_per_cycle=steps, initial=x0, rtol=rtol)
        gains[out] = r.gain
    return -gains[ret]/gains[drv]


def _transient_ratio(runner, handle, folder, probe, orbit, level, amplitude):
    """the ratio at every tone of TONES (one run per tone set) and the same from the window one F0 period earlier"""
    ta, tb, tp = windows()
    span = 1/F0
    values, earlier = [], []
    for k, tones in enumerate(TONE_SETS):
        tab = runner(handle, folder / f"{probe}{level}_set{k}", probe, level, orbit, amplitude, tones)
        values.append(ratio(tab, probe, ta, tb, tones))
        earlier.append(ratio(tab, probe, tp, tb - span, tones))
    return np.concatenate(values), np.concatenate(earlier)


def tool_values(tool, handle, folder, probe, orbit, amplitude=AMPLITUDE):
    """(value, bar, note) of one tool on one probe: two refinement levels"""
    if tool == "simplis":
        coarse, _ = simplis_ac(handle, folder / f"simplis_{probe}0", probe, 0)
        fine, dbg = simplis_ac(handle, folder / f"simplis_{probe}1", probe, 1)
        return fine, 2*abs(fine - coarse) + 1e-6*abs(fine), f"POP {dbg.get('pop_iterations')} iterations"
    if tool == "time_fra":
        coarse = time_fra_run(probe, orbit, 61)
        fine = time_fra_run(probe, orbit, 127)
        return fine, 2*abs(fine - coarse), "61 / 127 held steps per tone cycle"
    runner = {"ngspice": ngspice_run, "plecs": plecs_run}[tool]
    first = 1 if tool == "plecs" else 0             # PLECS: max step T/512 and T/1024
    coarse, _ = _transient_ratio(runner, handle, folder / tool, probe, orbit, first, amplitude)
    fine, settle = _transient_ratio(runner, handle, folder / tool, probe, orbit, first + 1, amplitude)
    small, _ = _transient_ratio(runner, handle, folder / (tool + "_small"), probe, orbit, first + 1, amplitude/10)
    note = ("two levels (change " + " ".join(f"{x:.1e}" for x in abs(fine/coarse - 1)) + "); settling over one F0 "
            "period (" + " ".join(f"{x:.1e}" for x in abs(fine/settle - 1)) + "); amplitude A and A/10 (change " +
            " ".join(f"{x:.1e}" for x in abs(fine/small - 1)) + ")")
    return fine, 2*abs(fine - coarse) + abs(fine - settle) + abs(fine - small), note


def main():
    import tempfile
    from pwlx import toolpaths
    from .metrics import three_way_complex
    ap = argparse.ArgumentParser()
    ap.add_argument("--tools", default="simplis,plecs,ngspice,time_fra")
    ap.add_argument("--probe", default="both")
    ap.add_argument("--work", default=None)
    ap.add_argument("--backends", default="cpp,python", help="engine backend, then its second route")
    ap.add_argument("--amplitude", type=float, default=AMPLITUDE, help="V per tone of the transient injections")
    a = ap.parse_args()
    backends = a.backends.split(",")
    orbit, pred = engine(backends[0])
    _, route = engine(backends[-1])
    from tests.smallsignal.test_digital_buck import model as closed
    ref = closed(frequencies())
    closed_form = {"analog": ref["measured"], "digital": ref["L"]}
    print("engine against the closed form", {k: float(np.max(abs(pred[k]/closed_form[k] - 1))) for k in pred})
    print("backends", {k: float(np.max(abs(pred[k] - route[k])/abs(pred[k]))) for k in pred})
    work = Path(a.work or tempfile.mkdtemp(prefix="sampled-loop-"))
    handles = {}
    for tool in a.tools.split(","):
        if tool == "simplis":
            handles[tool] = toolpaths.simplis()
        elif tool == "ngspice":
            handles[tool] = toolpaths.ngspice()
        elif tool == "plecs":
            from .plecs import Session
            handles[tool] = Session(toolpaths.plecs_rpc())
        elif tool == "time_fra":
            handles[tool] = True
    probes = ("analog", "digital") if a.probe == "both" else (a.probe,)
    for probe in probes:
        refs = {}
        for tool, handle in handles.items():
            t0 = time.perf_counter()
            try:
                value, bar, note = tool_values(tool, handle, work, probe, orbit, a.amplitude)
                refs[tool] = (value, bar)
                print(f"{probe} {tool}: {time.perf_counter() - t0:.0f} s, {note}")
            except Exception as exc:
                print(f"{probe} {tool}: FAILED {type(exc).__name__}: {str(exc)[:300]}")
        for j, f in enumerate(frequencies()):
            r = {t: (v[j], b[j]) for t, (v, b) in refs.items()}
            mag, phase, worse = three_way_complex(pred[probe][j], r, closed_form=closed_form[probe][j],
                                                  route=route[probe][j], fx_tools=("simplis",))
            cells = "  ".join(f"{t} {abs(v):.6g}<{np.angle(v, deg=True):.4f} (bar {b/abs(v):.1e})"
                              for t, (v, b) in r.items())
            print(f"{probe} {f:8.0f} Hz  engine {abs(pred[probe][j]):.9g}<{np.angle(pred[probe][j], deg=True):.6f}  "
                  f"{cells}  -> {mag['verdict']} / {phase['verdict']}")


if __name__ == "__main__":
    main()
