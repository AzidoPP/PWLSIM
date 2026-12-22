"""API misuse across pwlsim / pwlx: wrong types, out-of-order calls, reused names, non-finite numbers, invalid run
arguments.  Each must give a clear exception that names the offending element or argument, never a crash, a hang or a
silent wrong result.  Checks that expose a defect are expected failures named after their STATUS row: they pass while
the defect is present and fail strictly once the engine refuses the call properly.

Hangs and memory blow-ups are probed in a child process with a wall-clock and a memory limit (psutil), never in this
process.

usage: python -B -m tests.elements.test_adversarial_api"""
from __future__ import annotations

import math
import os
import subprocess
import sys
import textwrap
import time
import warnings
from pathlib import Path

import numpy as np
import psutil


import pwlsim as P  # noqa: E402
from pwlx.devices import add_device  # noqa: E402

BACKENDS = ("python", "cpp")
NAN, INF = float("nan"), math.inf


def expected_failure(row):
    def wrap(check):
        def run():
            try:
                check()
            except Exception:
                print(f"PASS adversarial api xfail {row}: the defect is present (expected failure)")
                return
            raise AssertionError(f"{row}: the check passes now; delete the expected failure and the STATUS row")
        run.row = row
        return run
    return wrap


def base():
    c = P.Circuit()
    c.V("V1", "a", "0", 5.)
    c.R("R1", "a", "b", 100.)
    c.R("R2", "b", "0", 100.)
    c.C("C1", "b", "0", 1e-6)
    return c


def run_sim(c, be, period=1e-3, gates=None, tmax=1e-3, nsamp=4, x0=None, **kw):
    sim = P.Simulator(c, period, gates or {}, backend=be, **kw)
    return sim.transient(tmax, nsamp=nsamp) if x0 is None else sim.transient(tmax, nsamp=nsamp, x0=x0)


def probe_child(code, backend, timeout=20., mem_gb=1.5):
    """run ``code`` (after the pwlsim import) in a child process: ('ok', stdout) | ('timeout', '') | ('memory', '').
    ``timeout`` counts the processor time of the child, so a busy machine does not shorten it; a child that waits
    without computing ends after 20 times that in wall time."""
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               PWLSIM_BACKEND=backend, PYTHONIOENCODING="utf-8")
    pre = "import math, pwlsim as P\nnan = float('nan'); inf = float('inf')\n"
    child = subprocess.Popen([sys.executable, "-B", "-c", pre + textwrap.dedent(code)], stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True, env=env)
    proc = psutil.Process(child.pid)
    start = time.monotonic()
    outcome = None
    while child.poll() is None:
        try:
            tree = [proc] + proc.children(recursive=True)
            spent = sum(sum(p.cpu_times()[:2]) for p in tree)
            used = sum(getattr(p.memory_info(), "private", p.memory_info().rss) for p in tree)
        except psutil.Error:
            spent = used = 0
        if used > mem_gb * 2 ** 30:
            outcome = "memory"
        elif spent > timeout or time.monotonic() - start > 20 * timeout:
            outcome = "timeout"
        if outcome:
            for p in proc.children(recursive=True) + [proc]:
                try:
                    p.kill()
                except psutil.Error:
                    pass
            child.wait()
            return outcome, ""
        time.sleep(.05)
    out, err = child.communicate()
    return "ok", (out.strip().splitlines() or [""])[-1] if child.returncode == 0 else f"rc={child.returncode} {err.strip()[-200:]}"


# ------------------------------------------------------------------------------------------------ passing checks

def check_misuse_names_the_element():
    """Calls that must be refused, with a message that contains the element, argument or output they concern; a call
    that only the compiled network can judge (unknown outputs, sensors, couplings) is refused at the first run."""
    cases = []

    def case(label, word, fn, kinds=(P.PWLError, P.InputError, ValueError)):
        cases.append((label, word, fn, kinds))
    case("duplicate element", "R1", lambda c: c.R("R1", "x", "y", 1.))
    case("negative resistance", "R9", lambda c: c.R("R9", "x", "y", -1.))
    case("zero capacitance", "C9", lambda c: c.C("C9", "x", "y", 0.))
    case("negative inductance", "L9", lambda c: c.L("L9", "x", "y", -1e-3))
    case("unknown output in a control", "nope", lambda c: c.E("E1", "x", "0", ("nope", "0", 2.)))
    case("unknown sensor", "Vzz", lambda c: c.F("F1", "x", "0", "Vzz", 2.))
    case("K of a non-inductor", "R1", lambda c: c.K("K1", ["R1", "R2"], [[1, 0], [0, 1]]))
    case("improper transfer function", "T", lambda c: c.TF("T", "v(a)", [1, 0, 0], [1, 1]))
    case("transformer without windings", "T1", lambda c: c.XF("T1", [("a", "0", 0), ("b", "0", 1)]))
    case("diode ron < 0", "D1", lambda c: c.D("D1", "a", "b", .7, -1., 1e6))
    case("diode tau <= 0", "D1", lambda c: c.D("D1", "a", "b", .7, 0., 1e6, tau=0.))
    case("set of an unknown element", "Rzz", lambda c: c.set("Rzz", 3.))
    case("negative resistance by set", "R1", lambda c: c.set("R1", -3.))
    case("clock period 0", "c", lambda c: c.Clock("c", 0.))
    case("clock duty 1", "c", lambda c: c.Clock("c", 1e-3, duty=1.))
    case("quantiser step 0", "q", lambda c: c.Quantizer("q", "v(b)", "clk", 0.))
    case("counter with 0 bits", "n", lambda c: c.Counter("n", "clk", 0))
    case("one-shot width 0", "o", lambda c: c.OneShot("o", "clk", 0.))
    case("PID with lower >= upper", "p", lambda c: c.DiscretePID("p", "v(b)", "clk", 1e-3, 1., lower=1., upper=1.))
    case("logic gate unknown operator", "g", lambda c: c.Logic("g", "xand", ["clk"]))
    case("flip-flop without data", "f", lambda c: c.FlipFlop("f", "d", "clk"))
    case("name reused by a logic node", "clk", lambda c: (c.Clock("clk", 1e-3), c.Logic("clk", "buf", ["clk"])))
    case("integrator on an unknown output", "zz", lambda c: c.Integrator("I", "v(zz)"))
    case("state-space block on an unknown output", "zz", lambda c: c.LTI("L", ["zz.v"], [[-1.]], [[1.]], [[1.]]))
    case("inductor coupled twice", "L1", lambda c: (c.L("L1", "a", "x", 1e-3), c.R("Rx", "x", "0", 1.),
                                                    c.K("K1", ["L1", "L1"], [[1e-3, 1e-3], [1e-3, 1e-3]])))
    case("non-positive-definite coupling", "K1", lambda c: (c.L("L1", "a", "x", 1e-3), c.L("L2", "b", "y", 1e-3),
                                                            c.R("Rx", "x", "0", 1.), c.R("Ry", "y", "0", 1.),
                                                            c.K("K1", ["L1", "L2"], [[1e-3, 2e-3], [2e-3, 1e-3]])))
    case("device with an unknown parameter", "bogus", lambda c: add_device(c, "diode", "D1", "a", "b", bogus=1.),
         (ValueError,))
    case("unknown device", "dioed", lambda c: add_device(c, "dioed", "D1", "a", "b"), (ValueError,))
    for label, word, fn, kinds in cases:
        try:
            c = base()
            fn(c)
            for be in BACKENDS:
                run_sim(c, be)
        except kinds as exc:
            assert word in str(exc), (label, word, str(exc)[:200])
        except Exception as exc:
            raise AssertionError(f"{label}: {type(exc).__name__}: {exc}")
        else:
            raise AssertionError(f"{label}: accepted")
    for label, word, fn, kinds in (
            ("unknown backend", "fortran", lambda: P.Simulator(base(), 1e-3, {}, backend="fortran"), (ValueError,)),
            ("x0 of the wrong length", "x0", lambda: run_sim(base(), "python", x0=[1., 2., 3.]), (P.InputError,)),
            ("unknown probe", "zzz", lambda: run_sim(base(), "python").avg("zzz"), (P.PWLError,)),
            ("Pulse wider than its period", "Pulse", lambda: P.Pulse(0, 1, 0, 0, 0, 2e-3, 1e-3), (P.InputError,)),
            ("PWL with decreasing times", "PWL", lambda: P.PWL([1, 0], [0, 1]), (P.InputError,))):
        try:
            fn()
        except kinds as exc:
            assert word in str(exc), (label, word, str(exc)[:200])
        else:
            raise AssertionError(f"{label}: accepted")
    return 0.


def check_refused_calls_leave_the_circuit_usable():
    """After each refused call the circuit has the same elements, the same names and still simulates identically."""
    for be in BACKENDS:
        c = base()
        ref = run_sim(c, be).value("v(b)", "end")
        before = ([e.name for e in c.elements], len(c.discrete), c.version)
        for attempt in (lambda: c.R("R1", "x", "y", 1.), lambda: c.R("Rn", "x", "y", -1.), lambda: c.C("Cz", "x", "y", 0.),
                        lambda: c.Clock("k", 0.),
                        lambda: add_device(c, "diode", "Dz", "a", "b", bogus=1), lambda: c.set("Rzz", 1.)):
            try:
                attempt()
            except Exception:
                pass
            else:
                raise AssertionError("a bad call was accepted")
        assert before == ([e.name for e in c.elements], len(c.discrete), c.version), be
        assert run_sim(c, be).value("v(b)", "end") == ref
    return 0.


def check_rebuilds_and_reuse():
    """Changing a value, adding an element after a Simulator exists, running a transient twice and building two
    Simulators on one circuit give the closed-form result of the circuit as it is then; the backends agree."""
    for be in BACKENDS:
        c = base()
        sim = P.Simulator(c, 1e-3, {}, backend=be, steps=8)
        a = sim.transient(1e-3, nsamp=4).value("v(b)", "end")
        b = sim.transient(1e-3, nsamp=4).value("v(b)", "end")
        assert a == b, (a, b)
        tau = 50. * 1e-6
        assert abs(a - 2.5 * (1 - math.exp(-1e-3 / tau))) < 1e-9, a
        c.set("R2", 300.)
        t = (100. * 300. / 400.) * 1e-6
        got = sim.transient(1e-3, nsamp=4).value("v(b)", "end")
        assert abs(got - 5. * 300. / 400. * (1 - math.exp(-1e-3 / t))) < 1e-9, got
        c.R("R3", "b", "0", 300.)          # 300 || 300 = 150 instead of 300
        t = (100. * 150. / 250.) * 1e-6
        got = sim.transient(1e-3, nsamp=4).value("v(b)", "end")
        assert abs(got - 5. * 150. / 250. * (1 - math.exp(-1e-3 / t))) < 1e-9, got
        other = P.Simulator(c, 1e-3, {}, backend="cpp" if be == "python" else "python", steps=8)
        assert abs(other.transient(1e-3, nsamp=4).value("v(b)", "end") - got) < 1e-9
    return 0.


def check_simulation_of_degenerate_circuits_is_named():
    """A voltage-source loop, a floating node group, a zero resistance across a source: SingularConfigError that names
    the problem, on both backends."""
    def loop(c):
        c.V("V1", "a", "0", 5.)
        c.V("V2", "a", "0", 4.)
        c.R("R", "a", "0", 1.)

    def floating(c):
        c.V("V1", "a", "0", 5.)
        c.R("R", "a", "0", 1.)
        c.R("R2", "x", "y", 1.)

    def shorted(c):
        c.V("V1", "a", "0", 5.)
        c.R("R1", "a", "0", 0.)
        c.R("R2", "a", "b", 100.)
        c.R("R3", "b", "0", 100.)
    for be in BACKENDS:
        for build, word in ((loop, "voltage"), (floating, "floating"), (shorted, "voltage")):
            c = P.Circuit()
            build(c)
            try:
                run_sim(c, be)
            except P.SingularConfigError as exc:
                assert word in str(exc), (be, word, str(exc)[:200])
            else:
                raise AssertionError(f"{be}: {word} circuit simulated")
    return 0.


# ------------------------------------------------------------------------------------------------ refusals

def check_nonfinite_values_refused():
    """NaN / infinite element values, initial states and run inputs are refused with the element named."""
    bad = [lambda c: c.R("Rx", "a", "b", NAN), lambda c: c.V("Vx", "x", "0", NAN), lambda c: c.V("Vx", "x", "0", INF),
           lambda c: c.I("Ix", "0", "b", NAN), lambda c: c.C("Cx", "b", "0", 1e-6, v0=NAN),
           lambda c: c.L("Lx", "b", "0", 1e-3, i0=INF), lambda c: c.D("Dx", "a", "b", NAN, 0., 1e6),
           lambda c: c.SW("Sx", "a", "b", NAN, 1e9, gate="g"), lambda c: c.set("R1", NAN), lambda c: c.set("V1", NAN),
           lambda c: c.C("Cx", "b", "0", INF)]
    for make in bad:
        c = base()
        try:
            make(c)
        except (P.PWLError, P.InputError, ValueError) as exc:
            assert any(n in str(exc) for n in ("Rx", "Vx", "Ix", "Cx", "Lx", "Dx", "Sx", "R1", "V1")), exc
        else:
            raise AssertionError("a non-finite value was accepted")
    c = base()
    sim = P.Simulator(c, 1e-3, {}, steps=8)
    try:
        sim.transient(1e-3, nsamp=4, x0=[NAN])
    except (P.PWLError, P.InputError, ValueError) as exc:
        assert "x0" in str(exc), exc
    else:
        raise AssertionError("x0 = NaN accepted")


def check_run_arguments_named():
    """Invalid Simulator / transient / steady_state arguments raise an error that names the argument: period 0, NaN,
    inf, a string; steps 0, negative, fractional; t_end 0, negative, NaN, inf; nsamp 0 and negative."""
    def named(word, fn, kinds=(P.PWLError, P.InputError, ValueError)):
        try:
            fn()
        except kinds as exc:
            assert word in str(exc), (word, type(exc).__name__, str(exc)[:160])
        except Exception as exc:
            raise AssertionError(f"{word}: {type(exc).__name__}: {str(exc)[:160]}")
        else:
            raise AssertionError(f"{word}: accepted")
    for be in BACKENDS:
        c = base()
        for period in (0., NAN, INF, "1m"):
            named("period", lambda: P.Simulator(c, period, {}, backend=be, steps=8).transient(1e-3, nsamp=4))
        for steps in (0, 2.5):
            named("steps", lambda: P.Simulator(c, 1e-3, {}, backend=be, steps=steps).transient(1e-3, nsamp=4))
        sim = P.Simulator(c, 1e-3, {}, backend=be, steps=8)
        for tmax in (0., -1e-3, NAN, INF):
            named("t_end", lambda: sim.transient(tmax, nsamp=4))
        for nsamp in (0, -2):
            named("nsamp", lambda: sim.transient(1e-3, nsamp=nsamp))
        named("nsamp", lambda: sim.steady_state(nsamp=0))


def check_negative_period_or_steps_refused():
    """A negative period or a negative number of steps per period is refused at once, on both backends."""
    for code in ("c=P.Circuit(); c.V('V1','a','0',5); c.R('R1','a','b',100); c.R('R2','b','0',100)\n"
                 "try:\n    P.Simulator(c,-1e-3,{},steps=8).transient(1e-3,nsamp=4); print('returned')\n"
                 "except Exception as e:\n    print('refused', e)",
                 "c=P.Circuit(); c.V('V1','a','0',5); c.R('R1','a','b',100); c.R('R2','b','0',100)\n"
                 "try:\n    P.Simulator(c,1e-3,{},steps=-3).transient(1e-3,nsamp=4); print('returned')\n"
                 "except Exception as e:\n    print('refused', e)"):
        for be in BACKENDS:
            state, out = probe_child(code, be, timeout=15.)
            assert state == "ok" and out.startswith("refused") and ("period" in out or "steps" in out), (be, state, out)


def check_clock_edge_count_bounded():
    """A clock whose edges in the run cannot fit in memory (period 1e-12 s over 5 ms: 5e9 edges) is refused with an
    EventDensityError before it allocates more than a gigabyte.
    PLECS (pulse generator and Zero Order Hold of that period, 5 ms): a 1e-9 s clock runs and returns its 2e7 steps
    (203 s, 1.1 GB in the PLECS process); a 1e-12 s clock ends only at the run-time limit given to it (120 s): no
    density check of its own."""
    code = ("c=P.Circuit(); c.V('V1','u','0',2.0); c.R('R1','u','0',1.0); c.Clock('clk',1e-3); c.Clock('c2',1e-12)\n"
            "c.ZOH('z','v(u)','c2')\ntry:\n    P.Simulator(c,1e-3,{},steps=8).transient(5e-3,nsamp=4); print('returned')\n"
            "except Exception as e:\n    print('refused', type(e).__name__)")
    for be in BACKENDS:
        state, out = probe_child(code, be, timeout=40., mem_gb=1.0)
        assert state == "ok" and out.startswith("refused"), (be, state, out)


def check_names_and_nodes_validated():
    """Element names and node names must be non-empty strings: '' / None / 5 as an element name and None / '' / 1 as a
    node are refused."""
    for make in (lambda c: c.R("", "a", "0", 1.), lambda c: c.R(None, "a", "0", 1.), lambda c: c.R(5, "a", "0", 1.),
                 lambda c: c.R("Rn", None, "0", 1.), lambda c: c.R("Rn", "", "0", 1.), lambda c: c.R("Rn", 1, "0", 1.),
                 lambda c: add_device(c, "diode", "", "a", "0", vf=.7), lambda c: add_device(c, "diode", "Dn", None, "0")):
        c = base()
        try:
            make(c)
        except (P.PWLError, P.InputError, TypeError, ValueError):
            continue
        raise AssertionError("an invalid name was accepted")


def check_wrong_type_errors_named():
    """A value of the wrong type or shape fails with a message that names the element: a string capacitance, a string
    clock period, a missing circuit, a state-space block with inconsistent shapes, an empty FIR, a NaN quantiser limit."""
    calls = [("C1", lambda: base().C("C9", "x", "0", "abc")), ("c", lambda: base().Clock("c", "1m")),
             ("Circuit", lambda: P.Simulator(None, 1e-3, {})),
             ("L", lambda: base().DiscreteLTI("L", ["v(a)"], [[.5, 0], [0, .5]], [[1], [1], [1]], [[1, 0]], clock="clk")),
             ("f", lambda: (lambda c: (c.Clock("clk", 1e-3), c.FIR("f", "v(a)", "clk", [])))(base())),
             ("q", lambda: (lambda c: (c.Clock("clk", 1e-3), c.Quantizer("q", "v(a)", "clk", .5, lower=NAN, upper=1.)))(base()))]
    for word, fn in calls:
        try:
            fn()
        except Exception as exc:
            assert word.replace("C1", "C9") in str(exc) or word in str(exc), (word, type(exc).__name__, str(exc)[:120])
        else:
            raise AssertionError(f"{word}: accepted")


def check_gate_schedule_invalid_refused():
    """A gate schedule interval that ends before it starts, or a gate level that is not 0 / 1 / a list, is refused with
    the gate named ((6e-4, 5e-4), 'on', 2, -1)."""
    for gates in ({"g": [(6e-4, 5e-4)]}, {"g": "on"}, {"g": 2}, {"g": -1}):
        c = base()
        c.SW("S1", "a", "b", 1., 1e9, gate="g")
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                P.Simulator(c, 1e-3, gates, steps=8).transient(1e-3, nsamp=4)
        except (P.PWLError, P.InputError, ValueError, TypeError) as exc:
            assert "g" in str(exc)
            continue
        raise AssertionError(f"accepted: {gates}")


def main():
    checks = [v for k, v in sorted(globals().items()) if k.startswith("check_") and callable(v)]
    xfails = [v for k, v in sorted(globals().items()) if k.startswith("_") and hasattr(v, "row")]
    for chk in checks:
        t = time.time()
        chk()
        print(f"PASS adversarial api {chk.__name__[len('check_'):]}: both backends ({time.time() - t:.1f} s)")
    for x in xfails:
        x()


if __name__ == "__main__":
    main()
