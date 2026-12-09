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
  95 % interval (tools.paired_stats) and every count that differs.
gate: counts of the current engine against the stored baseline (tools/bench_baseline.json): a count that differs fails;
  CPU time is reported as the ratio to the baseline's with the spread of the repeats, never judged.

Counts (per case, summed over its calls): runs (propagated runs of any kind), events (state events and instants),
configs (configurations built), propagators (sets of interval propagators built), and of the periodic solves:
newton (Newton steps), periods (plain periods of transient blocks and of the time evolution), local (local Newton
attempts), probes (border-test probe runs), fd (finite-difference Jacobians)."""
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

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tests.support.engine import environment as engine_environment, select  # noqa: E402
from tests.support.paths import REPO  # noqa: E402

BASELINE = Path(__file__).resolve().parent / "bench_baseline.json"
CASES = {}


def case(cls, backends=("cpp", "python")):
    def register(fn):
        CASES[fn.__name__] = dict(fn=fn, cls=cls, backends=backends)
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


@case("hard-switched steady state")
def buck_ccm_steady(P, be):
    """buck, CCM, RC load: cold steady states at 8 duties"""
    T = 1e-5
    sim = P.Simulator(_buck(P, 2.0), T, {"g": [(0.0, 0.3 * T)]}, backend=be)
    return _duty_ladder(P, sim, T, [0.2 + 0.06 * k for k in range(8)], "v(o)")


@case("hard-switched steady state")
def buck_dcm_steady(P, be):
    """buck, DCM, RC load: cold steady states at 8 duties"""
    T = 1e-5
    sim = P.Simulator(_buck(P, 60.0), T, {"g": [(0.0, 0.2 * T)]}, backend=be)
    return _duty_ladder(P, sim, T, [0.1 + 0.04 * k for k in range(8)], "v(o)")


@case("hard-switched steady state")
def boost_ccm_steady(P, be):
    """boost, CCM, RC load: cold steady states at 8 duties"""
    T = 1e-5
    sim = P.Simulator(_boost(P, 10.0), T, {"g": [(0.0, 0.5 * T)]}, backend=be)
    return _duty_ladder(P, sim, T, [0.3 + 0.05 * k for k in range(8)], "v(o)")


@case("hard-switched steady state")
def boost_dcm_steady(P, be):
    """boost, DCM, RC load: cold steady states at 8 duties"""
    T = 1e-5
    sim = P.Simulator(_boost(P, 400.0, L=5e-6), T, {"g": [(0.0, 0.3 * T)]}, backend=be)
    return _duty_ladder(P, sim, T, [0.1 + 0.05 * k for k in range(8)], "v(o)")


@case("peak-current control")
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


@case("peak-current control with sliding")
def pcm_sliding_transient(P, be):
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


@case("peak-current control with sliding")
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


@case("resonant converter")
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


@case("sampled-data loop")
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
    t = 0.1
    sim = P.Simulator(_pi_buck(P, t), t, {}, backend=be)
    r = sim.transient(300 * t)
    return sim, [], dict(v_out=r.avg("C.v"), events=len(r.events))


@case("segment elements")
def limiter_steady(P, be):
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


@case("segment elements")
def limiter_sine_transient(P, be):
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


@case("autonomous orbit")
def hysteretic_autonomous(P, be):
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


@case("sweep / continuation ladder")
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
    if "classify_runs" in search:
        out["classify"] = out.get("classify", 0) + int(search["classify_runs"])
    out.pop("transient", None)
    return out


def run_case(name, be):
    import pwlsim as P
    spec = CASES[name]
    out = dict(case=name, cls=spec["cls"], backend=be)
    cpu0, wall0 = time.process_time(), time.perf_counter()
    try:
        sim, results, values = spec["fn"](P, be)
    except Exception as err:  # noqa: BLE001  (a refusal is an outcome of the case)
        out.update(cpu_s=time.process_time() - cpu0, wall_s=time.perf_counter() - wall0,
                   error="%s: %s" % (type(err).__name__, str(err)[:200]), counts={}, values={})
        return out
    out["cpu_s"] = time.process_time() - cpu0
    out["wall_s"] = time.perf_counter() - wall0
    sims = sim if isinstance(sim, list) else [sim]
    counts = dict(runs=0, events=0, configs=0, propagators=0)
    for s_ in sims:
        st = s_.stats
        for key, name in (("runs", "n_runs"), ("events", "n_events"), ("configs", "n_alg"), ("propagators", "n_dyn")):
            counts[key] += int(st.get(name, 0))
    sim = sims[-1]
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
    import numpy  # noqa: F401
    import scipy.linalg  # noqa: F401
    import pwlsim  # noqa: F401
    rows = []
    for be in backends(a.backend):
        for name in selected(a.cases):
            if be not in CASES[name]["backends"]:
                continue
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


def child(tree, a, out, core):
    cmd = [sys.executable, "-B", "-m", "tools.bench", "run", "--backend", a.backend, "--out", str(out), "--quiet"]
    if a.cases:
        cmd += ["--cases", a.cases]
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
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    arms = (("a", a.a), ("b", a.b))
    for k in range(a.pairs):
        order = arms if k % 2 == 0 else arms[::-1]
        for arm, tree in order:
            rc = child(tree, a, out / ("%s_%d.jsonl" % (arm, k)), a.core)
            if rc:
                print("arm %s pair %d: exit code %d" % (arm, k, rc))
    report(out, a.pairs, inference)


def report(out, pairs, inference):
    data = {}
    for arm in ("a", "b"):
        for k in range(pairs):
            p = out / ("%s_%d.jsonl" % (arm, k))
            if p.exists():
                for row in load(p):
                    data.setdefault((row["case"], row["backend"]), {}).setdefault(arm, []).append(row)
    print("%-24s %-6s %8s %8s  %-26s %s" % ("case", "backend", "cpu a s", "cpu b s", "b / a median [95 %]",
                                            "counts a -> b (those that differ)"))
    for (name, be), d in sorted(data.items()):
        A, B = d.get("a", []), d.get("b", []),
        n = min(len(A), len(B))
        if not n:
            continue
        ratios = sorted(B[i]["cpu_s"] / A[i]["cpu_s"] for i in range(n) if A[i]["cpu_s"] > 0)
        if n >= 6:
            inf = inference([(B[i]["cpu_s"], A[i]["cpu_s"]) for i in range(n)])
            ci = "%.3f [%.3f %.3f]" % (inf["median_ratio"], 1 / (1 - inf["lo_pct"] / 100), 1 / (1 - inf["hi_pct"] / 100))
        else:
            ci = "%.3f [%.3f %.3f]" % (statistics.median(ratios), ratios[0], ratios[-1])
        ca, cb = A[0].get("counts", {}), B[0].get("counts", {})
        diff = {k: (ca.get(k), cb.get(k)) for k in sorted(set(ca) | set(cb)) if ca.get(k) != cb.get(k)}
        err = [x.get("error") for x in (A[0], B[0]) if x.get("error")]
        print("%-24s %-6s %8.3f %8.3f  %-26s %s%s" % (name, be, statistics.median(x["cpu_s"] for x in A),
                                                     statistics.median(x["cpu_s"] for x in B), ci,
                                                     diff or "equal", ("  " + " | ".join(err)) if err else ""))


def cmd_gate(a):
    import tempfile
    names = selected(a.cases)
    rows = []
    with tempfile.TemporaryDirectory() as d:
        for k in range(a.repeat):
            p = Path(d) / ("gate_%d.jsonl" % k)
            child(None, a, p, a.core)
            rows.append(load(p))
    base_path = Path(a.baseline)
    base = json.loads(base_path.read_text()) if base_path.exists() else {}
    fails = []
    current = {}
    for k, run in enumerate(rows):
        for row in run:
            key = "%s/%s" % (row["case"], row["backend"])
            cur = current.setdefault(key, dict(counts=row["counts"], error=row.get("error"), cpu_s=[]))
            cur["cpu_s"].append(row["cpu_s"])
            if row["counts"] != cur["counts"]:
                fails.append("%s: counts differ between repeats %s / %s" % (key, cur["counts"], row["counts"]))
    print("%-32s %9s %9s  %-22s %s" % ("case/backend", "cpu s", "base s", "cpu / base [min max]", "counts"))
    for key, cur in sorted(current.items()):
        ref = base.get(key)
        cpu = statistics.median(cur["cpu_s"])
        if ref is None:
            print("%-32s %9.3f %9s  %-22s %s (no baseline)" % (key, cpu, "-", "-", cur["counts"]))
            if not a.write:
                fails.append("%s: no baseline" % key)
            continue
        r = [c / ref["cpu_s"] for c in cur["cpu_s"]]
        verdict = "equal" if ref["counts"] == cur["counts"] else "DIFFER %s -> %s" % (ref["counts"], cur["counts"])
        if ref["counts"] != cur["counts"] or (ref.get("error") or None) != (cur["error"] or None):
            fails.append("%s: %s %s" % (key, verdict, cur["error"] or ""))
        print("%-32s %9.3f %9.3f  %.3f [%.3f %.3f]     %s" % (key, cpu, ref["cpu_s"], statistics.median(r), min(r),
                                                              max(r), verdict))
    if a.write:
        new = dict(base)
        for key, cur in current.items():
            new[key] = dict(counts=cur["counts"], error=cur["error"], cpu_s=statistics.median(cur["cpu_s"]))
        base_path.write_text(json.dumps(new, indent=1, sort_keys=True) + "\n")
        print("baseline written: %d entries" % len(new))
        return 0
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
    a = ap.parse_args(argv)
    if a.cmd == "list":
        for n, s in CASES.items():
            print("%-24s %-34s %s" % (n, s["cls"], (s["fn"].__doc__ or "").strip().split("\n")[0]))
        return 0
    return dict(run=cmd_run, pair=cmd_pair, gate=cmd_gate)[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
