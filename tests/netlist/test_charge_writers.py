"""Writer forms of the charge elements: the PWL charge capacitor (CQ) in ngspice and PLECS and the charge-state diode
(D with tau, reverse recovery) in PLECS.

The ngspice check runs a half bridge with PWL charge curves on both switches and on both rectifier diodes, the
diodes with stored charge, at the strict end of the cross-validation tolerance ladder, and compares the output
with the engine.  The PLECS checks read the model text and, when the XML-RPC server answers, run the rectangular
reverse recovery against its closed form (q follows q' = -I_R - q / tau from the forward steady state tau I_F and
the diode turns off at t_rr = tau ln(1 + I_F / I_R)).  A tool that is not installed or not reachable is a SKIP.
"""
import math
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import numpy as np

from .checks import Skip, close, run
import pwlx.netlist as N
from pwlx import toolpaths as TP
from tests.support.paths import REPO as ROOT
from tests.xval.plecs_model import SETTINGS, build_model

BRIDGE = """Vp p 0 50
.model sw SW(ron=10m roff=1meg)
Sh p a gh sw
Sl a 0 gl sw
.element CQ "Ch" p a (0 0 1 2n 10 8n 100 20n) IC=50
.element CQ "Cl" a 0 (0 0 1 2n 10 8n 100 20n)
Cb a m 1u
L1 m b 20u
.model rect D(vf=1 ron=1 roff=10meg tau=1u)
D1 b o rect
D2 0 b rect
.element CQ "Cj1" o b (0 0 10 1n 100 4n 1000 12n)
.element CQ "Cj2" b 0 (0 0 10 1n 100 4n 1000 12n)
Co o 0 2u
Ro o 0 20
.period 10u
.pwl_gates gh (0.2u 4.8u)
.pwl_gates gl (5.2u 9.8u)
.tran 200u
"""

RECOVERY = """VE p 0 3
VN 0 m 1
.model ideal SW(ron=0 roff=inf)
SH p s g1 ideal
SB m s g2 ideal
R s d 2
.model rr D(vf=.25 ron=.1 roff=100 tau=60m)
D d 0 rr
.ic Q(D)={q0!r}
.period 1
.pwl_gates g1 (0 .25)
.pwl_gates g2 (.25 1)
.tran .8
"""
TAU, FORWARD, REVERSE = .06, 2.75 / 2.1, 1.25 / 2.1       # tau, I_F = (3 - vf) / (R + ron), I_R = (1 + vf) / (R + ron)


def _scratch(prefix):
    (ROOT / "tmp").mkdir(exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=prefix, dir=ROOT / "tmp"))


def ngspice_charge_form_cards():
    """A CQ is a native capacitor of the smallest incremental capacitance C_min (IC = the initial voltage) and, for
    the rest r(v) = q(v) - C_min v, three cards: a B current source pwl(v(p,n), v, r / R_max) into a rate node, an
    inductor of CHARGE_RATE_OHM x R_max henry to ground whose IC is r at the initial voltage / R_max, and a G source
    of gain 1 / CHARGE_RATE_OHM between the pins (the port current dr/dt); no voltage-defined branch."""
    from pwlx.netlist.ngspice import CHARGE_RATE_OHM
    deck = N.elaborate(N.parse('I1 0 out 1m\n.element CQ "cq" out 0 (-1 -1u 0 0 1 1u 2 3u) IC=1.5\n.tran 1m'))
    text = N.write_ngspice(deck)
    c = re.search(r"(?m)^c\S* out 0 (\S+) IC=(\S+)$", text)
    b = re.search(r"(?m)^(b\S*) 0 (\S+) I = pwl\(v\(out,0\),(\S+)\)$", text)
    assert c and b, text
    close([float(c[1]), float(c[2])], [1e-6, 1.5], tol=1e-15)
    rate = b[2]
    xy = [float(x) for x in b[3].split(",")]
    close(xy, [-1., 0., 0., 0., 1., 0., 2., 1.], tol=1e-15)    # r = (0, 0, 0, 1 uC) over R_max = 1 uF
    l = re.search(rf"(?m)^l\S* {re.escape(rate)} 0 (\S+) IC=(\S+)$", text)
    g = re.search(rf"(?m)^g\S* out 0 {re.escape(rate)} 0 (\S+)$", text)
    assert l and g, text
    assert not re.search(r"(?m)^b\S* .* V = ", text), text
    close(float(l[1]), CHARGE_RATE_OHM * 1e-6, tol=1e-15)
    close(float(g[1]), 1. / CHARGE_RATE_OHM, tol=1e-15)
    return close(float(l[2]), .5, tol=1e-15)                   # r(1.5) = 0.5 uC over R_max = 1 uF


def ngspice_charge_curves_at_strict_tolerances():
    """The half bridge (PWL C_oss curves on both switches, junction curves and stored charge on both rectifier
    diodes) runs to its end in ngspice at the strict end of the cross-validation ladder (Gear 2, reltol 1.6e-5 / 4
    per level down to 2.5e-7, abstol reltol x 1e-6, vntol reltol x 1e-2) and its output voltage converges to the
    engine's: the gaps shrink at every level (ngspice's own integration error, of order reltol^0.6), and the limit
    reltol -> 0 extrapolated from the last three levels (Aitken: e(r) = E + c r^p sampled at a constant ratio) lies
    within its bar from the engine, the bar 2 x the change of that limit from the one of the three levels before
    plus ngspice's print allowance 3e-11 (the xval rule applied to the limit)."""
    if TP.ngspice() is None:
        raise Skip(TP.skip_reason("ngspice"))
    from tests.xval.solvers import _ngraw
    deck = N.elaborate(N.parse(BRIDGE))
    stop = deck.analysis.values[0]
    engine = float(N.simulate(deck, nsamp=64).value("v(o)", "end"))
    text = N.write_ngspice(deck)
    work = _scratch("charge-writers-")
    ends = []
    try:
        for rel in (1.6e-5, 4e-6, 1e-6, 2.5e-7):
            options = (f".options method=gear maxord=2 trtol=50 itl4=400 reltol={rel:g} abstol={rel*1e-6:g} "
                       f"vntol={rel*1e-2:g} chgtol={rel*1e-9:g}")
            deck_text = re.sub(r"(?im)^\.end\s*$", lambda _: options + "\n.save v(o)\n.end\n", text)
            (work / "deck.cir").write_text(deck_text, encoding="ascii")
            proc = subprocess.run([str(TP.ngspice()), "-n", "-b", "-r", "deck.raw", "deck.cir"], cwd=work,
                                  capture_output=True, timeout=300)
            log = (proc.stdout + proc.stderr).decode(errors="replace")
            assert proc.returncode == 0 and "too small" not in log, (rel, log[-600:])
            names, values = _ngraw(work / "deck.raw")
            t, v = values[:, 0].real, values[:, names.index("v(o)")].real
            assert abs(t[-1] - stop) <= 1e-12 * stop, (rel, t[-1])
            ends.append(float(v[-1]))
    finally:
        shutil.rmtree(work, ignore_errors=True)
    gaps = [abs(e - engine) / abs(engine) for e in ends]
    assert all(a > b for a, b in zip(gaps, gaps[1:])), (ends, engine, gaps)

    def aitken(a, b, c):
        return c - (c - b) ** 2 / ((c - b) - (b - a))
    limits = [aitken(*ends[k:k + 3]) for k in range(len(ends) - 2)]
    bar = 2. * abs(limits[-1] - limits[-2]) + 3e-11 * abs(engine)
    assert abs(limits[-1] - engine) <= bar, (ends, limits, engine, bar)
    return dict(gaps=[float('%.2g' % g) for g in gaps], limit_gap=abs(limits[-1] - engine) / abs(engine),
                bar=bar / abs(engine))


HELD = """Vo o 0 1000
.element CQ "Ca" o x (0 0 10 1n 100 4n 1000 12n 10000 30n) IC=500
.element CQ "Cb" x 0 (0 0 10 1n 100 4n 1000 12n 10000 30n) IC=500
Rx x 0 1g
Vp p 0 PWL(0 0 1u 0 1.000001u 1 2u 1 2.000001u 0)
R1 p y 1k
C1 y 0 1n
.tran 5u
"""


def ngspice_held_curves_through_picosecond_steps():
    """Two PWL charge curves held at 500 V each by a 1 kV source, idle while a 1 ps source edge elsewhere forces
    ngspice through picosecond steps: the charge form's current is the derivative of a B-source value, whose
    round-off between Newton iterations returns as current noise / step in the source branch; with the curve's
    smallest slope as a native capacitor the run completes at reltol 1.6e-5 ... 2.5e-7 and the held node stays at
    the engine's value."""
    if TP.ngspice() is None:
        raise Skip(TP.skip_reason("ngspice"))
    from tests.xval.solvers import _ngraw
    deck = N.elaborate(N.parse(HELD))
    engine = float(N.simulate(deck, nsamp=64).value("v(x)", "end"))
    text = N.write_ngspice(deck)
    work = _scratch("charge-held-")
    worst = 0.
    try:
        for rel in (1.6e-5, 4e-6, 1e-6, 5e-7, 2.5e-7):
            options = (f".options method=gear maxord=2 trtol=50 itl4=400 reltol={rel:g} abstol={rel*1e-6:g} "
                       f"vntol={rel*1e-2:g} chgtol={rel*1e-9:g}")
            deck_text = re.sub(r"(?im)^\.end\s*$", lambda _: options + "\n.save v(x)\n.end\n", text)
            (work / "deck.cir").write_text(deck_text, encoding="ascii")
            proc = subprocess.run([str(TP.ngspice()), "-n", "-b", "-r", "deck.raw", "deck.cir"], cwd=work,
                                  capture_output=True, timeout=120)
            log = (proc.stdout + proc.stderr).decode(errors="replace")
            assert proc.returncode == 0 and "too small" not in log, (rel, log[-600:])
            names, values = _ngraw(work / "deck.raw")
            worst = max(worst, close(values[-1, names.index("v(x)")].real, engine, tol=1e-6))
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return worst


def plecs_charge_diode_text():
    """The charge-state diode is a MOSFET switch (Ron' = Ron / (1 - Ron/Roff)) in series with a DC source Vf' =
    Vf / (1 - Ron/Roff), Roff across both, an Integrator of the stored charge started at the deck's initial charge,
    and a gate from two Comparators (q > 0, v > Vf') and an OR; the switch starts closed when q0 > 0."""
    q0 = TAU * FORWARD
    deck = N.elaborate(N.parse(RECOVERY.format(q0=q0)))
    text, labels = build_model(deck, "xv_recovery", ("D.q", "D.i"), duration=.8)
    ratio = 1. - .1 / 100.
    for pattern in (r"Type          Mosfet", r"Type          Integrator", r"Type          LogicalOperator",
                    r'"Ron"\s+Value\s+"%s"' % re.escape(repr(.1 / ratio)),
                    r'"V"\s+Value\s+"%s"' % re.escape(repr(.25 / ratio)),
                    r'"x0"\s+Value\s+"%s"' % re.escape(repr(q0)), r'"s_init"\s+Value\s+"1"'):
        assert re.search(pattern, text), pattern
    assert text.count("Type          Comparator") == 2 and labels == ("D.q", "D.i")
    return 0


def plecs_rectangular_recovery():
    """PLECS runs the rectangular reverse recovery: q equals the closed form before the reversal, during the
    recovery and after the turn-off (zero), and the turn-off instant (the current jumps from -I_R to the OFF branch,
    -1 V / (2 + 100) ohm) is t_rr after the reversal."""
    from tests.xval.plecs import Session
    session = Session()
    ok, note = session.reachable()
    if not ok:
        raise Skip(note)
    q0 = TAU * FORWARD
    deck = N.elaborate(N.parse(RECOVERY.format(q0=q0)))
    stem = "xv_charge_diode_recovery"
    model, labels = build_model(deck, stem, ("D.q", "D.i"), duration=.8,
                                settings=dict(SETTINGS, reltol=1e-11, abstol=1e-12))
    work = _scratch("charge-diode-")
    try:
        path = work / f"{stem}.plecs"
        path.write_text(model, encoding="utf-8")
        grid = np.linspace(0., .8, 8001)
        (t, y), = session.run(path, list(labels), [{"TimeSpan": .8, "RelTol": 1e-11, "AbsTol": 1e-12,
                                                    "MaxStep": 1e-4, "OutputTimes": grid.tolist(),
                                                    "OutputTimesOption": "range"}])
    finally:
        shutil.rmtree(work, ignore_errors=True)
    trr = TAU * math.log1p(FORWARD / REVERSE)
    u = np.clip(t - .25, 0., None)
    exact = np.where(t < .25, q0, np.where(u < trr, (q0 + TAU * REVERSE) * np.exp(-u / TAU) - TAU * REVERSE, 0.))
    away = np.abs(t - .25 - trr) > 1e-4
    err = close(y["D.q"][away], exact[away], scale=q0, tol=1e-8)
    off = t[(t > .25) & (y["D.i"] > -.5 * REVERSE)]
    close(off[0] - .25, trr, scale=trr, tol=1e-6)
    late = y["D.i"][t > .25 + trr + 1e-3]
    close(late, np.full_like(late, -1. / 102.), tol=1e-9)
    return err


def plecs_charge_capacitor_crosses_its_breakpoints():
    """A constant 2 mA charges a PWL capacitor (table (-1 V, -1 uC) (0, 0) (1 V, 1 uC) (2 V, 3 uC), not odd) from
    -1.5 V for 3 ms through all its breakpoints and past the table's end: PLECS's Variable Capacitor fed the
    differential capacitance of the segment (breakpoints located as zero crossings) follows the closed form
    v = q^-1(q0 + I t) with the end slopes continued."""
    from tests.xval.plecs import Session
    session = Session()
    ok, note = session.reachable()
    if not ok:
        raise Skip(note)
    deck = N.elaborate(N.parse('I1 0 out 2m\n.element CQ "Cq" out 0 (-1 -1u 0 0 1 1u 2 3u) IC=-1.5\n.tran 3m'))
    stem = "xv_charge_capacitor_breakpoints"
    model, labels = build_model(deck, stem, ("v(out)",), duration=3e-3,
                                settings=dict(SETTINGS, reltol=1e-11, abstol=1e-12))
    work = _scratch("charge-capacitor-")
    try:
        path = work / f"{stem}.plecs"
        path.write_text(model, encoding="utf-8")
        grid = np.linspace(0., 3e-3, 3001)
        (t, y), = session.run(path, list(labels), [{"TimeSpan": 3e-3, "RelTol": 1e-11, "AbsTol": 1e-12,
                                                    "MaxStep": 1e-6, "OutputTimes": grid.tolist(),
                                                    "OutputTimesOption": "range"}])
    finally:
        shutil.rmtree(work, ignore_errors=True)
    q = -1.5e-6 + 2e-3 * t                                     # q(-1.5 V) = -1.5 uC on the first slope continued
    exact = np.interp(q, [-1e-6, 0., 1e-6, 3e-6], [-1., 0., 1., 2.])
    exact = np.where(q < -1e-6, q / 1e-6, np.where(q > 3e-6, 2. + (q - 3e-6) / 2e-6, exact))
    return close(y["v(out)"], exact, scale=2.75, tol=1e-9)


TESTS = [ngspice_charge_form_cards, ngspice_charge_curves_at_strict_tolerances, ngspice_held_curves_through_picosecond_steps,
         plecs_charge_diode_text, plecs_charge_capacitor_crosses_its_breakpoints,
         plecs_rectangular_recovery]

if __name__ == "__main__":
    raise SystemExit(run(TESTS))
