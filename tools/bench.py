"""Benchmark set of the engine: transients and steady states of the main circuit classes, with deterministic work
counts next to the process CPU time, and a paired comparison of two engines.

  python -B -m tools.bench run   [--engine TREE] [--backend cpp|python|both] [--cases a,b] [--out FILE]
  python -B -m tools.bench pair  --a TREE --b TREE [--pairs 6] [--backend ...] [--cases ...] [--core N] --out DIR
  python -B -m tools.bench gate  [--backend ...] [--cases ...] [--baseline FILE] [--write]
  python -B -m tools.bench list

run: every case once in this process (the engine of TREE through a child process); one JSON line per case and backend
  with cpu_s (process CPU time of the case), wall_s, counts (work counts, deterministic) and values (results that
  identify the outcome: averages, multipliers, the stability class, event counts).
pair: the two engines interleaved, one child process per arm and pair, the order of the arms alternating; with --core
  the children run on that core alone (taskset); prints per case the median CPU ratio b / a with its distribution-free
  interval and confidence (tools.paired_stats, at least six pairs), every count and every discrete value that differs
  and the largest relative difference of the continuous values.
gate: the current engine against the stored rows of this platform (tools/bench_baseline.json, key
  platform/case/backend, platform = operating system and machine, e.g. linux-aarch64).  It fails on another outcome (the
  stability class, the error class of a refused case, a continuous value beyond VALUE_RTOL), on more work (a count above
  its row by more than the spread of that count over the platforms stored: rounding-level decisions such as two
  near-coincident events split or merged move counts between platforms), on another event structure (events per
  period, event and step counts of the values) than the row of this platform, and on a case missing from the run.  Less
  work passes and is reported.  A platform without rows fails: its outcomes are judged against the rows of the stored
  platforms, its work and event structure are listed but not judged until --write records its rows.  CPU time is
  reported as the ratio to the row's with the spread of the repeats, never judged.

Counts (per case, summed over its calls): runs (propagated runs of any kind), events (state events), configs
(configurations built), propagators (sets of interval propagators built), and of the periodic solves: newton (Newton
steps of the global iteration and of the local attempts), periods (plain periods of transient blocks and of the time
evolution), local (local Newton attempts), fd (finite-difference Jacobians), classify (runs of the stability
classification: border-log run, probes, one-sided difference Jacobians), candidates / screened (border candidates from
the orbits' records and those no probe can reach), and of the peak queries peak_roots / peak_states (Result.peak_work:
root solves, states composed inside a piece).  The AC cases count their own work (pwlsim.ac_analysis result.work,
summed over the calls): ac_frequencies, ac_compiled (networks compiled), ac_structures (configuration structures
built), ac_factorizations, ac_residuals (exact residuals of the refinement, per frequency)."""
import os

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from pathlib import Path  # noqa: E402
import statistics  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tests.support.bars import TOOL_RESOLUTION  # noqa: E402
from tests.support.engine import environment as engine_environment, select  # noqa: E402
from tests.support.paths import REPO  # noqa: E402

BASELINE = Path(__file__).resolve().parent / "bench_baseline.json"
# gate: continuous values (averages, powers, multipliers) agree within the finest bar of the reference simulators,
# relative to the value (tests/support/bars.py); rounding and the solve tolerance move them far less
VALUE_RTOL = TOOL_RESOLUTION
DISCRETE_VALUES = ("stability", "events_per_period", "events", "steps")
# discrete values that follow the resolution of near-coincident events (one instant or two): judged on one platform
STRUCTURE_VALUES = ("events_per_period", "events", "steps")
# counts that are not work: screened (border candidates no probe can reach) grows when the probes shrink; its changes
# are reported, not judged
NOT_WORK = ("screened",)
CASES = {}


def case(cls, quick=False):
    """register a case of class cls; quick: part of the gate's Python-backend set (a few seconds there)"""
    def register(fn):
        CASES[fn.__name__] = dict(fn=fn, cls=cls, quick=quick)
        return fn
    return register


# ---------------------------------------------------------------------------------------------------------- circuits

def _buck(P, load_r, c_out=100e-6, vin=48.0, L=20e-6):
    c = P.Circuit("buck")
    c.V("Vin", "in", "0", vin)
    c.SW("S1", "in", "sw", 0.02, 1e9, "g")
    c.D("D1", "0", "sw", 0.6, 0.03, 1e9)
    c.L("L1", "sw", "x", L)
    c.R("RL", "x", "o", 0.05)
    c.C("Co", "o", "0", c_out)
    c.R("Rload", "o", "0", load_r)
    return c


def _boost(P, load_r, L=20e-6, c_out=47e-6):
    c = P.Circuit("boost")
    c.V("Vin", "in", "0", 12.0)
    c.L("L1", "in", "x", L)
    c.R("RL", "x", "sw", 0.03)
    c.SW("S1", "sw", "0", 0.02, 1e9, "g")
    c.D("D1", "sw", "o", 0.5, 0.02, 1e9)
    c.C("Co", "o", "0", c_out, v0=12.0)
    c.R("Rload", "o", "0", load_r)
    return c


def _pcm_latch(P, T, vin=12.0, L=22e-6, C=100e-6, R=4.0, i_ref=2.8, slope=None, hysteresis=0.0):
    """peak-current buck: clock-set, comparator-reset latch (reset dominant, 50 % clock pulse); slope: compensation
    ramp height per period added to the sensed current"""
    c = P.Circuit("pcm")
    c.V("Vin", "in", "0", vin)
    c.SW("S1", "in", "sw", 0.0, float("inf"), "q")
    c.D("D1", "0", "sw", 0.0, 0.0, float("inf"))
    c.L("L1", "sw", "o", L)
    c.C("C1", "o", "0", C)
    c.R("R1", "o", "0", R)
    c.Clock("ck", T, duty=0.5)
    if slope is None:
        c.Comparator("pk", "L1.i", i_ref, hysteresis=hysteresis)
    else:
        c.V("Vr", "r", "0", P.PWL([0.0, T], [0.0, slope], period=T))
        c.Comparator("pk", {"L1.i": 1.0, "Vr.v": 1.0}, i_ref, hysteresis=hysteresis)
    c.Latch("q", "ck", "pk", dominant="reset")
    return c


def _lcc(P):
    from tests.support import circuits as CC
    return CC.lcc_fb()


def _llc(P, f=95e3):
    """half-bridge LLC: series L_r C_r, magnetizing L_m, ideal transformer 1:n, centre-tapped two-diode rectifier
    (junction capacitances), output C_o || R"""
    T = 1.0 / f
    c = P.Circuit("llc")
    c.V("Vin", "p", "0", 400.0)
    body = dict(vf=0.8, ron=0.02, roff=1e8)
    c.mosfet("Q1", "p", "a", "g1", 0.05, 200e-12, body, roff=1e8)
    c.mosfet("Q2", "a", "0", "g2", 0.05, 200e-12, body, roff=1e8)
    c.L("Lr", "a", "a1", 60e-6)
    c.R("Rr", "a1", "a2", 0.1)
    c.C("Cr", "a2", "a3", 24e-9)
    c.L("Lm", "a3", "0", 300e-6)
    c.XF("T1", [("a3", "0", 16.0), ("s1", "ct", 1.0), ("ct", "s2", 1.0)])
    c.D("D1", "s1", "o", 0.7, 0.01, 1e8)
    c.D("D2", "s2", "o", 0.7, 0.01, 1e8)
    c.C("Cj1", "s1", "o", 100e-12)
    c.C("Cj2", "s2", "o", 100e-12)
    c.C("Co", "o", "ct", 200e-6, v0=12.0)
    c.R("Rload", "o", "ct", 1.2)
    c.R("Rgnd", "ct", "0", 1e6)
    return c, T


def _resonant_hv(P, f=25e3):
    """half-bridge series-resonant converter for a high-voltage sink: split input capacitors with a clamp pair held
    off, an input loop inductance to the bridge, switches with C_oss and body diodes, DC-blocking C_r, resonant L_r,
    coupled transformer 1:500 with its winding capacitances, full-bridge high-voltage rectifier with junction
    capacitances, 10 kV sink; C_oss and the junction capacitances are piecewise-linear charge curves"""
    T = 1.0 / f
    c = P.Circuit("resonant-hv")
    c.V("Vin", "src", "0", 50.0)
    c.L("Lloop", "src", "p", 5e-9)
    c.R("Rloop", "src", "p", 5.0)
    body = dict(vf=0.7, ron=1e-3, roff=1e6)
    coss = [(0.0, 0.0), (1.0, 2e-9), (5.0, 6e-9), (20.0, 12e-9), (80.0, 20e-9)]     # (v, q)
    c.mosfet("Q1", "p", "a", "g1", 2e-3, coss, body, roff=1e6)
    c.mosfet("Q2", "a", "0", "g2", 2e-3, coss, body, roff=1e6)
    c.mosfet("Qc1", "src", "mid", "gc1", 2e-3, coss, body, roff=1e6)     # clamp pair, held off
    c.mosfet("Qc2", "mid", "0", "gc2", 2e-3, coss, body, roff=1e6)
    c.C("Cs1", "src", "c1", 20e-6)
    c.R("Rs1", "c1", "mid", 1e-3)
    c.C("Cs2", "mid", "c2", 20e-6)
    c.R("Rs2", "c2", "0", 1e-3)
    c.C("Cr", "a", "r1", 100e-6)
    c.R("Rr", "r1", "r2", 1e-3)
    c.L("Lr", "r2", "r3", 0.5e-6)
    c.R("Rp", "r3", "p1", 1e-3)
    lp, ls = 2e-6, 0.5
    m = 0.999 * (lp * ls) ** 0.5
    c.L("Lp", "p1", "mid", lp)
    c.R("Rsec", "s1", "s1i", 20.0)
    c.L("Ls", "s1i", "s2", ls)
    c.K("T", ["Lp", "Ls"], [[lp, m], [m, ls]])
    c.C("Cw0", "s1", "s2", 10e-12)
    c.C("Cw1", "s1", "0", 10e-12)
    c.C("Cw2", "s2", "0", 10e-12)
    for nm, an, ca in (("D1", "s1", "ro"), ("D2", "s2", "ro"), ("D3", "0", "s1"), ("D4", "0", "s2")):
        c.D(nm, an, ca, 20.0, 10.0, 1e9)
        c.CQ("Cj" + nm[1], ca, an, [(0.0, 0.0), (50.0, 1e-9), (500.0, 4e-9), (5e3, 2e-8), (15e3, 5e-8)])
    c.V("Vo", "ro", "0", 10e3)
    return c, T


def _resonant_hv_gates(P, T):
    gates = dict(P.halfbridge(T, dead=200e-9))
    gates.update(gc1=[], gc2=[])
    return gates


# the peak queries of resonant_hv_peaks: states, node voltages, differences, diode voltages and currents
RESONANT_HV_PEAKS = ("Cs1.v", "Cs2.v", "Cr.v", "Q1.v", "Q2.v", "Lr.i", "Lp.i", "Ls.i", "v(s1) - v(s2)", "v(s1)",
                     "v(s2)", "v(a) - v(mid)", "v(p) - v(a)", "D1.v", "D1.i", "D2.v", "D2.i", "D3.v", "D3.i", "D4.v",
                     "D4.i", "Cj1.v", "Cw0.v")


def _pi_buck(P, t=0.1, tau=0.4, ref=0.42, kp=0.7, ki=1.6):
    c = P.Circuit("pi")
    c.V("E", "bus", "0", 1)
    c.SW("high", "bus", "sw", 0, math.inf, "q")
    c.SW("low", "sw", "0", 0, math.inf, "qn")
    c.R("R", "sw", "out", 1)
    c.C("C", "out", "0", tau, v0=0.3)
    c.Clock("clk", t)
    c.DiscretePID("pi", "%r - v(out)" % ref, "clk", ts=t, kp=kp, ki=ki, lower=0.0, upper=1.0,
                  antiwindup="track", i0=0.34)
    c.Carrier("car", P.Sawtooth(0.0, 1.0, t))
    c.Comparator("q", "pi.y0", "car")
    c.Logic("qn", "not", ["q"])
    return c


# ------------------------------------------------------------------------------------------------------------- cases

@case("hard-switched transient")
def buck_ccm_transient(P, be):
    """buck, CCM, RC load: 400 periods of transient from rest"""
    T = 1e-5
    sim = P.Simulator(_buck(P, 2.0), T, {"g": [(0.0, 0.3 * T)]}, backend=be)
    r = sim.transient(400 * T)
    return sim, [], dict(v_out=r.avg("v(o)"), events=len(r.events))


def _duty_ladder(P, sim, T, duties, out):
    """cold steady states (from the circuit's initial state) at each duty of one simulator"""
    res = []
    for d in duties:
        sim.set_timing(T, {"g": [(0.0, d * T)]})
        res.append(sim.steady_state())
    return sim, res, dict(v_out=[r.avg(out) for r in res])


@case("hard-switched steady state", quick=True)
def buck_ccm_steady(P, be):
    """buck, CCM, RC load: cold steady states at 8 duties"""
    T = 1e-5
    sim = P.Simulator(_buck(P, 2.0), T, {"g": [(0.0, 0.3 * T)]}, backend=be)
    return _duty_ladder(P, sim, T, [0.2 + 0.06 * k for k in range(8)], "v(o)")


@case("hard-switched steady state", quick=True)
def buck_dcm_steady(P, be):
    """buck, DCM, RC load: cold steady states at 8 duties"""
    T = 1e-5
    sim = P.Simulator(_buck(P, 60.0), T, {"g": [(0.0, 0.2 * T)]}, backend=be)
    return _duty_ladder(P, sim, T, [0.1 + 0.04 * k for k in range(8)], "v(o)")


@case("hard-switched steady state", quick=True)
def boost_ccm_steady(P, be):
    """boost, CCM, RC load: cold steady states at 8 duties"""
    T = 1e-5
    sim = P.Simulator(_boost(P, 10.0), T, {"g": [(0.0, 0.5 * T)]}, backend=be)
    return _duty_ladder(P, sim, T, [0.3 + 0.05 * k for k in range(8)], "v(o)")


@case("hard-switched steady state", quick=True)
def boost_dcm_steady(P, be):
    """boost, DCM, RC load: cold steady states at 8 duties"""
    T = 1e-5
    sim = P.Simulator(_boost(P, 400.0, L=5e-6), T, {"g": [(0.0, 0.3 * T)]}, backend=be)
    return _duty_ladder(P, sim, T, [0.1 + 0.05 * k for k in range(8)], "v(o)")


@case("peak-current control", quick=True)
def pcm_trigger_steady(P, be):
    """peak-current buck with a gate and a delayed comparator trigger: cold steady states at 8 loads (duty about 0.4,
    stable orbits)"""
    T = 5e-6
    c = P.Circuit("pcm-trigger")
    c.V("Vin", "in", "0", 48.0)
    c.SW("S", "in", "sw", 0.01, 1e9, "g")
    c.D("D", "0", "sw", 0.5, 0.01, 1e9)
    c.L("L", "sw", "o", 10e-6)
    c.R("RL", "o", "o2", 0.02)
    c.C("Co", "o2", "0", 20e-6)
    c.R("Rload", "o2", "0", 4.0)
    sim = P.Simulator(c, T, {"g": [(0.0, 0.95 * T)]}, backend=be)
    sim.add_trigger("peak", "L.i", "g", 0, direction=+1, const=-6.0, delay=50e-9)
    res = []
    for k in range(8):
        c.set("Rload", 3.0 + 0.5 * k)
        res.append(sim.steady_state())
    return sim, res, dict(v_out=[r.avg("v(o2)") for r in res])


@case("hard-switched steady state", quick=True)
def buck_boundary_ladder(P, be):
    """buck across the CCM / DCM boundary (R_crit = 2 L f / (1 - D) = 5.7 ohm at D 0.3): warm-started steady states at
    8 loads 4.5 .. 7.5 ohm (orbits on and next to the border of the period map: the classification's work)"""
    T = 1e-5
    c = _buck(P, 4.5)
    sim = P.Simulator(c, T, {"g": [(0.0, 0.3 * T)]}, backend=be)
    res = []
    x = k = None
    for j in range(8):
        c.set("Rload", 4.5 + 3.0 * j / 7)
        r = sim.steady_state(x0=x, key0=k)
        x, k = r.x0, r.key_start
        res.append(r)
    return sim, res, dict(v_out=[r.avg("v(o)") for r in res])


@case("peak-current control")
def pcm_newton_unstable(P, be):
    """latch peak-current buck without slope compensation at duty 0.6 / 0.7 (period-1 orbit unstable): route 'newton'
    with orbit='any' (the period-1 orbit) and nper=2 (the period-2 orbit), cold"""
    T, L, vin, i_ref = 1e-5, 22e-6, 12.0, 2.8
    res, sims = [], []
    for D in (0.6, 0.7):
        vo = D * vin
        load = vo / (i_ref - vo * (1 - D) * T / L / 2)
        sims.append(P.Simulator(_pcm_latch(P, T, R=load, i_ref=i_ref, hysteresis=1e-3), T, {}, backend=be))
        res.append(sims[-1].steady_state(orbit="any"))
        res.append(sims[-1].steady_state(nper=2, orbit="any"))
    return sims, res, dict(i_avg=[r.avg("L1.i") for r in res])


@case("peak-current control with sliding")
def pcm_sliding_transient(P, be):
    """peak-current buck without hysteresis: 100 periods of transient with sliding segments"""
    T = 1e-5
    sim = P.Simulator(_pcm_latch(P, T), T, {}, backend=be)
    r = sim.transient(100 * T)
    return sim, [], dict(i_avg=r.avg("L1.i"), events=len(r.events))


@case("peak-current control with sliding")
def pcm_sliding_steady(P, be):
    """peak-current buck without hysteresis, sliding in the clock pulse: cold steady states at 4 loads"""
    T = 1e-5
    c = _pcm_latch(P, T)
    sim = P.Simulator(c, T, {}, backend=be)
    res = []
    for R in (4.0, 3.5, 3.0, 2.5):
        c.set("R1", R)
        res.append(sim.steady_state())
    return sim, res, dict(i_avg=[r.avg("L1.i") for r in res])


@case("peak-current control with sliding", quick=True)
def pcm_slope_steady(P, be):
    """slope-compensated peak-current buck (the threshold is touched once per period, no sliding): cold steady
    states at duties 0.3 .. 0.75 (loads of the period-1 orbit)"""
    T, L, vin, i_ref = 1e-5, 22e-6, 12.0, 2.8
    ma = vin / (2 * L)
    res, sims = [], []
    for D in (0.3, 0.45, 0.6, 0.75):
        vo = D * vin
        load = vo / (i_ref - vo * (1 - D) * T / L / 2)
        sims.append(P.Simulator(_pcm_latch(P, T, R=load, i_ref=i_ref + ma * D * T, slope=ma * T), T, {}, backend=be))
        res.append(sims[-1].steady_state())
    return sims, res, dict(i_avg=[r.avg("L1.i") for r in res])


@case("resonant converter", quick=True)
def lcc_steady(P, be):
    """full-bridge LCC with transformer, C_oss, full-bridge rectifier with C_j, voltage sink: cold steady states at
    3 input voltages"""
    ckt, gates, T, q = _lcc(P)
    sim = P.Simulator(ckt, T, gates, steps=200, backend=be)
    res = []
    for v in (40.0, 48.0, 56.0):
        ckt.set("Vin", v)
        res.append(sim.steady_state())
    return sim, res, dict(p_out=[r.power("Vo") for r in res])


@case("resonant converter")
def llc_steady(P, be):
    """half-bridge LLC, centre-tapped rectifier, C_o || R: cold steady states at 3 frequencies"""
    ckt, T = _llc(P)
    sim = P.Simulator(ckt, T, P.halfbridge(T, dead=150e-9), backend=be)
    res = []
    for f in (85e3, 95e3, 110e3):
        T = 1.0 / f
        sim.set_timing(T, P.halfbridge(T, dead=150e-9))
        res.append(sim.steady_state())
    return sim, res, dict(v_out=[r.avg("v(o)") - r.avg("v(ct)") for r in res])


@case("resonant converter")
def resonant_hv_peaks(P, be):
    """half-bridge series-resonant converter with transformer winding capacitances and a high-voltage rectifier: one
    cold steady state, then the exact peaks of 23 outputs with the 'search' output profile and exact peaks; the
    work of the peak queries is counted (peak_roots: root solves, peak_states: states composed inside a piece)"""
    ckt, T = _resonant_hv(P)
    sim = P.Simulator(ckt, T, _resonant_hv_gates(P, T), steps=200, backend=be)
    sim.set_extras("search", exact_peaks=True)
    res = sim.steady_state(nsamp=2000, tol=1e-9, orbit="any")
    peaks = [res.peak(e) for e in RESONANT_HV_PEAKS]
    work = res.peak_work() if hasattr(res, "peak_work") else {}
    return sim, [res], dict(peak_max=[p["max"] for p in peaks], peak_min=[p["min"] for p in peaks],
                            p_out=res.power("Vo")), {"peak_" + k: v for k, v in work.items()}


def _stiff_doubler(P, be, esr, precision='required'):
    """the frozen full-bridge Greinacher doubler of tests/regression (1 mOhm with 13 pF, 0.7 mOhm switches with
    6.7 nF): one cold steady state; esr > 0 puts that resistance in series with C1, the loop C1 - esr - C_j"""
    import copy
    from tests.support import frozen as FX
    d = FX.load("doubler_jump_0p4171")
    if esr:
        d = copy.deepcopy(d)
        els = d["circuit"]["elements"]
        c1 = [x for x in els if x["name"] == "C1"][0]
        node = c1["n2"]
        c1["n2"] = node + "_esr"
        els.append(dict(kind="R", name="RC1_esr", n1=node + "_esr", n2=node, val=esr, p={}))
    kw = dict(d["kw"])
    if precision != 'required':
        kw['precision'] = precision          # (the default also runs on an engine without the setting)
    sim = P.Simulator(FX.load_circuit(d["circuit"], P), d["T"], FX.load_gates(d["gates"]), h=d["h"], backend=be,
                      **kw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = sim.steady_state(tol=1e-9)
    return sim, [res], dict(i_out=[res.avg("Vo.i")])


@case("stiff configurations")
def stiff_doubler_steady(P, be):
    """stiff configurations whose binary64 tables meet the event tolerance by their structural error"""
    return _stiff_doubler(P, be, 0.0)


@case("stiff configurations")
def stiff_doubler_steady_fast(P, be):
    """stiff_doubler_steady with precision='fast' (binary64 only)"""
    return _stiff_doubler(P, be, 0.0, 'fast')


@case("stiff configurations")
def stiff_doubler_esr(P, be):
    """a 1 uOhm ESR with C_j: the binary64 tables miss the event tolerance; binary64 stepping on tables from the
    exact resistor stamps"""
    return _stiff_doubler(P, be, 1e-6)


@case("stiff configurations")
def stiff_doubler_esr_fast(P, be):
    """stiff_doubler_esr with precision='fast': binary64 only, its error above the event tolerance (warned)"""
    return _stiff_doubler(P, be, 1e-6, 'fast')


@case("charge pump / multiplier")
def multiplier_steady(P, be):
    """3-stage Cockcroft-Walton multiplier driven by a half bridge: cold steady states at 3 loads"""
    from tests.support import circuits as CC
    ckt, gates, T, q = CC.greinacher(stages=3)
    sim = P.Simulator(ckt, T, gates, steps=200, backend=be)
    res = []
    for R in (100e3, 200e3, 400e3):
        ckt.set("Rload", R)
        res.append(sim.steady_state())
    return sim, res, dict(v_out=[r.avg("v(d3)") for r in res])


@case("sampled-data loop", quick=True)
def sampled_pi_steady(P, be):
    """clocked PI loop of a buck (sampled PID, sawtooth PWM): steady states at 6 references"""
    t = 0.1
    res, sims = [], []
    for ref in (0.3, 0.36, 0.42, 0.48, 0.54, 0.6):
        sims.append(P.Simulator(_pi_buck(P, t, ref=ref), t, {}, backend=be))
        res.append(sims[-1].steady_state(tol=1e-11))
    return sims, res, dict(v_out=[r.avg("C.v") for r in res])


@case("sampled-data loop")
def sampled_pi_transient(P, be):
    """clocked PI loop of a buck: 300 sample periods of transient"""
    t = 0.1
    sim = P.Simulator(_pi_buck(P, t), t, {}, backend=be)
    r = sim.transient(300 * t)
    return sim, [], dict(v_out=r.avg("C.v"), events=len(r.events))


@case("segment elements", quick=True)
def limiter_steady(P, be):
    """limiter on a square wave into an RC: steady states at 4 capacitances"""
    c = P.Circuit("limiter")
    c.V("Vs", "a", "0", P.Square(-2.0, 2.0, 1.0))
    c.R("Rs", "a", "0", 1.0)
    c.Limiter("lim", "v(a)", -1.0, 1.5)
    c.E("Eo", "s", "0", "lim.y0")
    c.R("R", "s", "o", 1.0)
    c.C("C", "o", "0", 0.25)
    sim = P.Simulator(c, 1.0, {}, backend=be)
    res = []
    for cv in (0.1, 0.25, 0.5, 1.0):
        c.set("C", cv)
        res.append(sim.steady_state(tol=1e-12))
    return sim, res, dict(v_out=[r.value("C.v", "start") for r in res])


@case("segment elements", quick=True)
def limiter_sine_transient(P, be):
    """limiter on a sine into an RC: 100 periods of transient"""
    c = P.Circuit("limiter-sine")
    c.V("Vs", "a", "0", P.Sine(0.0, 3.0, 50.0))
    c.R("Rs", "a", "0", 1.0)
    c.Limiter("lim", "v(a)", -1.0, 1.5)
    c.E("Eo", "s", "0", "lim.y0")
    c.R("R", "s", "o", 10.0)
    c.C("C", "o", "0", 1e-3)
    sim = P.Simulator(c, 0.02, {}, backend=be)
    r = sim.transient(2.0)
    return sim, [], dict(v_out=r.avg("C.v"), events=len(r.events))


@case("segment elements")
def pwlmap_breakpoints(P, be):
    """PWL map y = x^2 with 8, 16 and 32 breakpoints on one sine period (2 (n - 2) breakpoint crossings each):
    the cost per crossing against the number of segments"""
    import numpy as np
    res = []
    for n in (8, 16, 32):
        xs = np.linspace(-1.0, 1.0, n)
        c = P.Circuit("pwlmap%d" % n)
        c.V("v", "a", "0", P.Sine(1.2, 1e3))
        c.PWLMap("M", "v(a)", xs, xs ** 2)
        sim = P.Simulator(c, 1e-3, {}, backend=be)
        res.append((sim, sim.transient(1e-3, nsamp=50)))
    return [s for s, _ in res], [], dict(events=[len(r.events) for _, r in res],
                                         y_end=[float(r.value("M.y0", "end")) for _, r in res])


@case("scaling family")
def rc_ladder(P, be):
    """RC ladders of 25, 50 and 100 sections (R 1 ohm, C 1 nF) from a 1 V step, one configuration: the cost against
    the number of states"""
    sims, out = [], []
    for m in (25, 50, 100):
        c = P.Circuit("rc%d" % m)
        c.V("V1", "n0", "0", 1.0)
        for i in range(m):
            c.R("R%d" % i, "n%d" % i, "n%d" % (i + 1), 1.0)
            c.C("C%d" % i, "n%d" % (i + 1), "0", 1e-9)
        sim = P.Simulator(c, 1e-6, {}, backend=be)
        r = sim.transient(1e-6, nsamp=10)
        sims.append(sim)
        out.append(float(r.value("v(n%d)" % m, "end")))
    return sims, [], dict(v_end=out)


def _ac_case(P, c, out):
    """pwlsim.ac_analysis of c: 20 single-point calls and one 1000-point sweep (AC is one Python analysis over the
    compiled network on either backend); its work counts and the output phasors"""
    import numpy as np
    work, vals = {}, []
    for f in [[1e6]] * 20 + [list(np.geomspace(1e3, 1e8, 1000))]:
        r = P.ac_analysis(c, f, drive={"E": 1.0})
        for k, v in r.work.items():
            work["ac_" + k] = work.get("ac_" + k, 0) + v
        vals.append(r.v(out))
    return [], [], dict(v_1MHz=abs(complex(vals[0][0])), v_sweep_end=abs(complex(vals[-1][-1])),
                        v_sweep_mid=abs(complex(vals[-1][500]))), work


def _ac_ladder(P, m):
    c = P.Circuit("ladder%d" % m)
    c.V("E", "n0", "0", 0.0)
    c.R("Rs", "n0", "a0", 10.0)
    for k in range(m):
        c.L("L%d" % k, "a%d" % k, "b%d" % k, 1e-6 * (1 + 0.1 * k))
        c.R("R%d" % k, "b%d" % k, "a%d" % (k + 1), 0.05)
        c.C("C%d" % k, "a%d" % (k + 1), "0", 1e-9 * (1 + 0.05 * k))
    c.R("Rl", "a%d" % m, "0", 50.0)
    return c


@case("AC analysis", quick=True)
def ac_rc(P, be):
    """AC of an RC low pass (1 state): 20 single points and a 1000-point sweep"""
    c = P.Circuit("rc")
    c.V("E", "a", "0", 0.0)
    c.R("R", "a", "o", 1e3)
    c.C("C", "o", "0", 1e-6)
    return _ac_case(P, c, "o")


@case("AC analysis", quick=True)
def ac_ladder_50(P, be):
    """AC of a 25-section RLC ladder (50 states): 20 single points and a 1000-point sweep"""
    return _ac_case(P, _ac_ladder(P, 25), "a25")


@case("AC analysis")
def ac_ladder_200(P, be):
    """AC of a 100-section RLC ladder (200 states): 20 single points and a 1000-point sweep"""
    return _ac_case(P, _ac_ladder(P, 100), "a100")


@case("result evaluation", quick=True)
def rc_samples(P, be):
    """one-piece RC transient with 1e5 output samples: the per-sample cost of the recorded result"""
    c = P.Circuit("rc")
    c.V("V1", "in", "0", 5.0)
    c.R("R1", "in", "out", 1e3)
    c.C("C1", "out", "0", 1e-6)
    sim = P.Simulator(c, 2e-3, {}, backend=be)
    r = sim.transient(2e-3, nsamp=100000)
    t, y = r.samples("v(out)")
    return sim, [], dict(n=len(t), v_end=float(y[-1]))


@case("hard-switched transient")
def buck_dcm_transient(P, be):
    """buck in DCM: 1000 periods of transient (2 diode events per period) and its result: the per-event cost of the run
    and of the recorded result (averages, rms, peak)"""
    T = 1e-5
    sim = P.Simulator(_buck(P, 60.0), T, {"g": [(0.0, 0.2 * T)]}, backend=be)
    r = sim.transient(1000 * T)
    return sim, [], dict(v_out=r.avg("v(o)"), i_rms=r.rms("L1.i"), events=len(r.events))


@case("autonomous orbit", quick=True)
def hysteretic_autonomous(P, be):
    """hysteretic current control (autonomous orbit on the turn-off section) at 4 loads"""
    c = P.Circuit("hysteretic")
    c.V("Vin", "in", "0", 48.0)
    c.SW("S", "in", "sw", 0.0, 1e12, "g")
    c.D("D", "0", "sw", 0.5, 0.0, 1e12)
    c.L("L", "sw", "o", 20e-6, i0=2.5)
    c.R("RL", "o", "o2", 0.05)
    c.C("Co", "o2", "0", 10e-6, v0=20.0)
    c.R("Rload", "o2", "0", 8.0)
    sim = P.Simulator(c, 10e-6, {"g": 1}, backend=be)
    sim.add_trigger("hi", "L.i", "g", 0, direction=+1, const=-3.0)
    sim.add_trigger("lo", "L.i", "g", 1, direction=-1, const=-2.0)
    res = []
    for R in (6.0, 8.0, 10.0, 12.0):
        c.set("Rload", R)
        res.append(sim.steady_state_autonomous("lo", gv0={"g": 1}, t_max=100e-6))
    return sim, res, dict(period=[r.info["period"] for r in res], v_out=[r.avg("v(o2)") for r in res])


@case("sweep / continuation ladder")
def lcc_frequency_ladder(P, be):
    """warm-started steady states over 10 frequencies (each from the previous orbit)"""
    ckt, gates, T, q = _lcc(P)
    sim = P.Simulator(ckt, T, gates, steps=200, backend=be)
    res = []
    x = k = None
    for f in [95e3 + 2e3 * j for j in range(10)]:
        T = 1.0 / f
        sim.set_timing(T, P.fullbridge(T, dead=q["dead"]))
        r = sim.steady_state(x0=x, key0=k)
        x, k = r.x0, r.key_start
        res.append(r)
    return sim, res, dict(p_out=[r.power("Vo") for r in res])


@case("sweep / continuation ladder")
def llc_load_ladder(P, be):
    """warm-started steady states of the LLC over 8 loads, light to heavy"""
    ckt, T = _llc(P)
    sim = P.Simulator(ckt, T, P.halfbridge(T, dead=150e-9), backend=be)
    res = []
    x = k = None
    for R in (12.0, 8.0, 5.0, 3.5, 2.5, 1.8, 1.4, 1.2):
        ckt.set("Rload", R)
        r = sim.steady_state(x0=x, key0=k)
        x, k = r.x0, r.key_start
        res.append(r)
    return sim, res, dict(v_out=[r.avg("v(o)") - r.avg("v(ct)") for r in res])


@case("sweep / continuation ladder", quick=True)
def multiplier_continuation(P, be):
    """continuation of the 3-stage multiplier to a light load"""
    from tests.support import circuits as CC
    ckt, gates, T, q = CC.greinacher(stages=3)
    sim = P.Simulator(ckt, T, gates, steps=200, backend=be)
    r = P.continuation(sim, "Rload", 20e6)
    return sim, [r], dict(v_out=r.avg("v(d3)"), steps=len(r.info["continuation"]))


# ------------------------------------------------------------------------------------------------------ measurement

STEADY_COUNTS = (("newton", "newton_steps"), ("fd", "fd_jacobians"), ("transient", "transient_periods"))


def steady_counts(info, out):
    for key, name in STEADY_COUNTS:
        out[key] = out.get(key, 0) + int(info.get(name, 0) or 0)
    search = info.get("orbit_search") or {}
    out["periods"] = out.get("periods", 0) + int(search.get("evolve_periods", 0) or 0) + int(
        info.get("transient_periods", 0) or 0)
    out["local"] = out.get("local", 0) + int(search.get("local_attempts", 0) or 0)
    out["newton"] += int(search.get("local_steps", 0) or 0)
    for key, name in (("classify", "classify_runs"), ("candidates", "border_candidates"),
                      ("screened", "border_screened")):
        if name in search:
            out[key] = out.get(key, 0) + int(search[name])
    out.pop("transient", None)
    return out


def compare_values(ref, cur):
    """(discrete differences, largest relative difference of the continuous values) of two value dicts"""
    disc, worst = [], 0.0
    for k in sorted(set(ref) | set(cur)):
        a, b = ref.get(k), cur.get(k)
        if k not in ref or k not in cur:
            disc.append((k, a, b))
            continue
        la = a if isinstance(a, list) else [a]
        lb = b if isinstance(b, list) else [b]
        if len(la) != len(lb):
            disc.append((k, a, b))
            continue
        for p, q in zip(la, lb):
            num = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (p, q))
            if num and not (math.isfinite(p) and math.isfinite(q)):
                worst = math.inf
            elif k in DISCRETE_VALUES or not num:
                if p != q:
                    disc.append((k, p, q))
            elif p != q:
                worst = max(worst, abs(p - q) / max(abs(p), abs(q)))
    return disc, worst


def run_case(name, be):
    import pwlsim as P
    spec = CASES[name]
    out = dict(case=name, cls=spec["cls"], backend=be)
    sections = be == "cpp" and os.environ.get("PWLSIM_CPP_TIMERS") == "1"
    if sections:
        import pwlsim._cpp_backend as CB
        CB.cpp_timers(enable=True, reset=True)
    cpu0, wall0 = time.process_time(), time.perf_counter()
    try:
        sim, results, values, *extra = spec["fn"](P, be)
    except Exception as err:  # noqa: BLE001  (a refusal is an outcome of the case)
        out.update(cpu_s=time.process_time() - cpu0, wall_s=time.perf_counter() - wall0,
                   error="%s: %s" % (type(err).__name__, str(err)[:200]), counts={}, values=dict(error=type(err).__name__))
        return out
    out["cpu_s"] = time.process_time() - cpu0
    out["wall_s"] = time.perf_counter() - wall0
    sims = sim if isinstance(sim, list) else [sim]
    counts = dict(runs=0, events=0, configs=0, propagators=0)
    for s_ in sims:
        st = s_.stats
        for key, name in (("runs", "n_runs"), ("events", "n_events"), ("configs", "n_alg"), ("propagators", "n_dyn")):
            counts[key] += int(st.get(name, 0))
    for more in extra:                       # counts a case measures itself (an analysis without a Simulator)
        counts.update(more)
    sim = sims[-1] if sims else None
    for r in results:
        steady_counts(r.info, counts)
        fl = r.info.get("floquet") or {}
        values.setdefault("stability", []).append(fl.get("stability"))
        values.setdefault("mu_max", []).append(fl.get("mu_max"))
        values.setdefault("events_per_period", []).append(r.info.get("events_per_period"))
    try:
        bs = sim.backend_stats()
        out["fallback"] = sum(bs.get("fallback", {}).values()) if isinstance(bs.get("fallback"), dict) else 0
    except Exception:  # noqa: BLE001
        pass
    if sections:
        out["sections"] = {k: int(v[0]) for k, v in CB.cpp_timers().items() if v[0]}
    out["counts"] = counts
    out["values"] = values
    return out


def selected(spec):
    names = list(CASES) if not spec else spec.split(",")
    for n in names:
        if n not in CASES:
            raise SystemExit("unknown case %s (tools.bench list)" % n)
    return names


def backends(spec):
    return ("cpp", "python") if spec == "both" else (spec,)


def cmd_run(a):
    status = select("tools.bench", a.engine)
    if status is not None:
        return status
    if a.sections:
        os.environ["PWLSIM_CPP_TIMERS"] = "1"
    import numpy  # noqa: F401
    import scipy.linalg  # noqa: F401
    import pwlsim  # noqa: F401
    # warm-up: the first steady state of a process pays library loads and first-call setup, not the first case
    for be in backends(a.backend):
        CASES["buck_ccm_steady"]["fn"](pwlsim, be)
    rows = []
    for be in backends(a.backend):
        for name in selected(a.cases):
            row = run_case(name, be)
            rows.append(row)
            line = json.dumps(row, default=float)
            if a.out:
                with open(a.out, "a") as f:
                    f.write(line + "\n")
            if not a.quiet:
                print("%-24s %-6s cpu %7.3f s  %s%s" % (name, be, row["cpu_s"], row["counts"],
                                                      ("  " + row["error"]) if row.get("error") else ""), flush=True)
    return 0


def child(tree, a, out, core, backend=None, cases=None):
    cmd = [sys.executable, "-B", "-m", "tools.bench", "run", "--backend", backend or a.backend, "--out", str(out),
           "--quiet"]
    cases = a.cases if cases is None else cases
    if cases:
        cmd += ["--cases", cases]
    if core is not None:
        cmd = ["taskset", "-c", str(core)] + cmd
    env = engine_environment(tree)
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[k] = "1"
    for k in list(env):
        if k.startswith("PWLSIM_") and k not in ("PWLSIM_ENGINE_SOURCE",):
            del env[k]
    return subprocess.call(cmd, cwd=REPO, env=env)


def load(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def cmd_pair(a):
    from tools.paired_stats import inference
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if a.pairs <= 0:
        raise ValueError("at least one pair is required")
    expected = {(name, be) for name in selected(a.cases) for be in backends(a.backend)}
    arms = (("a", a.a), ("b", a.b))
    for k in range(a.pairs):
        order = arms if k % 2 == 0 else arms[::-1]
        for arm, tree in order:
            path = out / ("%s_%d.jsonl" % (arm, k))
            if path.exists():
                raise FileExistsError(f"pair output already exists: {path}")
            rc = child(tree, a, path, a.core)
            rows = load(path) if path.exists() else []
            got = {(r["case"], r["backend"]) for r in rows}
            if rc or got != expected or len(rows) != len(expected):
                print(f"FAIL arm {arm} pair {k}: exit {rc}, missing {sorted(expected-got)}, "
                      f"unexpected {sorted(got-expected)}, duplicates {len(rows)-len(got)}")
                return 1
    return report(out, a.pairs, inference)


def report(out, pairs, inference):
    """per case and backend: median CPU of each arm, the ratio b / a of the pairs (an arm whose run refused the case
    or a missing pair is left out), counts and discrete values that differ, the largest continuous difference"""
    data = {}
    for arm in ("a", "b"):
        for k in range(pairs):
            p = out / ("%s_%d.jsonl" % (arm, k))
            if p.exists():
                for row in load(p):
                    data.setdefault((row["case"], row["backend"]), {}).setdefault(arm, {})[k] = row
    print("%-24s %-6s %8s %8s  %-34s %s" % ("case", "backend", "cpu a s", "cpu b s",
                                            "b / a median [interval] confidence", "differences a -> b"))
    failed = not data
    for (name, be), d in sorted(data.items()):
        A, B = d.get("a", {}), d.get("b", {})
        ks = [k for k in sorted(set(A) & set(B)) if not A[k].get("error") and not B[k].get("error")
              and A[k]["cpu_s"] > 0 and B[k]["cpu_s"] > 0]
        if len(ks) != pairs:
            print(f"FAIL {name} {be}: {len(ks)} usable pairs of {pairs}")
            failed = True
        if not ks:
            continue
        ci = "-"
        if len(ks) >= 6:
            inf = inference([(B[k]["cpu_s"], A[k]["cpu_s"]) for k in ks])
            if inf.get("status") == "ok":
                ci = "%.3f [%.3f %.3f] %.3f" % (inf["median_ratio"], 1 / (1 - inf["lo_pct"] / 100),
                                                1 / (1 - inf["hi_pct"] / 100), inf["confidence"])
        elif ks:
            r = sorted(B[k]["cpu_s"] / A[k]["cpu_s"] for k in ks)
            ci = "%.3f [%.3f %.3f] (%d pairs)" % (statistics.median(r), r[0], r[-1], len(r))
        diff, disc, worst = {}, [], 0.
        for index in ks:
            ca, cb = A[index]["counts"], B[index]["counts"]
            for key in sorted(set(ca) | set(cb)):
                if ca.get(key) != cb.get(key):
                    diff[key] = (ca.get(key), cb.get(key))
            changes, error = compare_values(A[index]["values"], B[index]["values"])
            disc.extend(change for change in changes if change not in disc)
            worst = max(worst, error)
        failed |= bool(diff or disc or worst > VALUE_RTOL)
        note = ("counts %s" % diff if diff else "counts equal") + ("; values %s" % disc if disc else "") + \
            ("; continuous %.1e" % worst if worst else "")
        print("%-24s %-6s %8.3f %8.3f  %-34s %s" % (
            name, be, statistics.median(A[k]["cpu_s"] for k in ks),
            statistics.median(B[k]["cpu_s"] for k in ks), ci, note))
    return int(failed)


def gate_runs(a):
    """the gate's runs: every selected case on the C++ backend, the quick ones (all with --full) on the Python
    backend; a.repeat times; (rows, failures of the child processes)"""
    import tempfile
    names = selected(a.cases)
    plan = []
    if a.backend in ("cpp", "both"):
        plan.append(("cpp", names))
    if a.backend in ("python", "both"):
        py = [n for n in names if a.full or CASES[n]["quick"]]
        if py:
            plan.append(("python", py))
    rows, fails = [], []
    with tempfile.TemporaryDirectory() as d:
        for k in range(a.repeat):
            for be, cases in plan:
                p = Path(d) / ("gate_%s_%d.jsonl" % (be, k))
                rc = child(None, a, p, a.core, backend=be, cases=",".join(cases))
                run = load(p) if p.exists() else []
                if rc:
                    fails.append("%s run %d: exit code %d" % (be, k, rc))
                got = set(r["case"] for r in run)
                fails += ["%s/%s run %d: no result" % (c, be, k) for c in cases if c not in got]
                rows.append(run)
    return rows, fails


def platform_key():
    """the platform of the baseline rows: operating system and machine (rounding differs between them)"""
    import platform
    return "%s-%s" % (platform.system().lower(), platform.machine().lower())


def judge(ref, cur, others):
    """(failures, notes) of a current row against the row of this platform; others: the rows of the same case and
    backend on every stored platform (the spread of each count over them is its platform-level allowance)"""
    fails, notes = [], []
    disc, worst = compare_values(ref.get("values", {}), cur["values"])
    outcome = [d for d in disc if d[0] not in STRUCTURE_VALUES]
    structure = [d for d in disc if d[0] in STRUCTURE_VALUES]
    if outcome:
        fails.append("values %s" % outcome)
    if worst > VALUE_RTOL:
        fails.append("continuous values differ by %.1e" % worst)
    if structure:
        fails.append("event structure %s" % structure)
    more, less, moved = {}, {}, {}
    for k in sorted(set(ref["counts"]) | set(cur["counts"])):
        b, c = ref["counts"].get(k, 0), cur["counts"].get(k, 0)
        stored = [r["counts"].get(k, 0) for r in others] or [b]
        if k in NOT_WORK:
            if c != b:
                moved[k] = (b, c)
        elif c > b + (max(stored) - min(stored)):
            more[k] = (b, c)
        elif c < b:
            less[k] = (b, c)
    if more:
        fails.append("more work %s" % more)
    if less:
        notes.append("less work %s (--write records it)" % less)
    if moved:
        notes.append("changed %s (--write records it)" % moved)
    return fails, notes


def cmd_gate(a):
    """outcomes, work and event structure against the rows of this platform (key platform/case/backend, judge());
    CPU time as ratios"""
    rows, fails = gate_runs(a)
    if not rows:
        fails.append("no benchmark runs")
    base_path = Path(a.baseline)
    base = json.loads(base_path.read_text()) if base_path.exists() else {}
    plat = platform_key()
    stored = sorted({k.split("/")[0] for k in base})
    current = {}
    for k, run in enumerate(rows):
        for row in run:
            key = "%s/%s/%s" % (plat, row["case"], row["backend"])
            cur = current.setdefault(key, dict(counts=row["counts"], values=row["values"], cpu_s=[]))
            cur["cpu_s"].append(row["cpu_s"])
            disc, worst = compare_values(cur["values"], row["values"])
            if disc or worst > VALUE_RTOL:
                fails.append(f"{key}: values differ in run {k}: {disc}, continuous {worst:.3g}")
            if row["counts"] != cur["counts"]:
                fails.append("%s: counts differ between repeats %s / %s" % (key, cur["counts"], row["counts"]))
    if a.write and fails:
        for failure in fails:
            print("FAIL", failure)
        return 1
    print("%-36s %8s %8s  %-22s %s" % ("platform/case/backend", "cpu s", "base s", "cpu / base [min max]",
                                       "outcome, work and event structure"))
    own_rows = any(k.startswith(plat + "/") for k in base)
    if not own_rows and not a.write:
        fails.append("no rows for platform %s (stored: %s): outcomes judged against the stored platforms, work and "
                     "event structure not judged; record the rows with --write" % (plat, ", ".join(stored) or "none"))
    for key, cur in sorted(current.items()):
        _, name, be = key.split("/")
        others = [base[p + "/" + name + "/" + be] for p in stored if p + "/" + name + "/" + be in base]
        ref = base.get(key)
        cpu = statistics.median(cur["cpu_s"])
        if ref is None:
            if own_rows and not a.write:
                fails.append("%s: no baseline" % key)
            bad = []
            for other in others:
                f_, _ = judge(other, cur, others)
                bad += [f for f in f_ if f.startswith(("values", "continuous"))]
            if bad and not a.write:
                fails.append("%s: %s" % (key, "; ".join(bad)))
            print("%-36s %8.3f %8s  %-22s %s" % (key, cpu, "-", "-", "; ".join(bad) or "no row: outcome as stored"))
            continue
        r = [c / ref["cpu_s"] for c in cur["cpu_s"]] if ref["cpu_s"] > 0 else [math.nan]
        bad, notes = judge(ref, cur, others)
        if bad:
            fails.append("%s: %s" % (key, "; ".join(bad)))
        print("%-36s %8.3f %8.3f  %.3f [%.3f %.3f]     %s" % (key, cpu, ref["cpu_s"], statistics.median(r), min(r),
                                                              max(r), "; ".join(bad + notes) or "as stored"))
    if not a.write:
        ran = set(current)
        fails += ["%s: in the baseline, not run" % k for k in sorted(base)
                  if k.startswith(plat + "/") and k not in ran and k.split("/")[1] in selected(a.cases)
                  and (k.endswith("/cpp") and a.backend in ("cpp", "both") or
                       k.endswith("/python") and a.backend in ("python", "both")
                       and (a.full or CASES[k.split("/")[1]]["quick"]))]
    if a.write:
        new = dict(base)
        for key, cur in current.items():
            new[key] = dict(counts=cur["counts"], values=cur["values"], cpu_s=statistics.median(cur["cpu_s"]))
        base_path.write_text(json.dumps(new, indent=1, sort_keys=True) + "\n")
        print("baseline written: %d entries" % len(new))
        return 1 if fails else 0
    for f in fails:
        print("FAIL", f)
    return 1 if fails else 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="tools.bench", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "pair", "gate", "list"):
        s = sub.add_parser(name)
        s.add_argument("--backend", default="both", choices=("cpp", "python", "both"))
        s.add_argument("--cases", default="")
        if name == "run":
            s.add_argument("--engine", default=None)
            s.add_argument("--out", default=None)
            s.add_argument("--quiet", action="store_true")
            s.add_argument("--sections", action="store_true",
                           help="C++ section call counts per case (timers on: a count run, not a timing run)")
        if name == "pair":
            s.add_argument("--a", required=True)
            s.add_argument("--b", required=True)
            s.add_argument("--pairs", type=int, default=6)
            s.add_argument("--core", type=int, default=None)
            s.add_argument("--out", required=True)
        if name == "gate":
            s.add_argument("--baseline", default=str(BASELINE))
            s.add_argument("--repeat", type=int, default=1)
            s.add_argument("--core", type=int, default=None)
            s.add_argument("--write", action="store_true")
            s.add_argument("--full", action="store_true", help="every case on the Python backend too")
    a = ap.parse_args(argv)
    if a.cmd == "list":
        for n, s in CASES.items():
            print("%-24s %-34s %s" % (n, s["cls"], (s["fn"].__doc__ or "").strip().split("\n")[0]))
        return 0
    return dict(run=cmd_run, pair=cmd_pair, gate=cmd_gate)[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
