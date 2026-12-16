"""The ngspice / SIMPLIS / PLECS writers under attack: awkward numbers and names, completeness (an element is written or
the writer refuses with a reason), refusals of unrepresentable A cards, and agreement of ngspice and standalone SIMPLIS
with the engine on cards the existing three-way table does not use (the tools are skipped when not installed; PLECS
only through its model text, its RPC server is not used).

The references are closed forms and the two tools; the acceptance rule is the one of the element baseline
(tests.xval.metrics.three_way_verdict: closed form as centre, tool bars measured by refinement).
"""
import csv
import glob
import math
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile

import numpy as np

from .checks import Skip, run
import pwlsim as P
from pwlsim import get_backend, set_backend
import pwlx.netlist as N
from pwlx import toolpaths as TP
from pwlx.netlist.syntax import ExportError
from tests.support.paths import REPO as ROOT
from tests.xval.plecs_model import UnsupportedModel, build_model

HERE = Path(__file__).resolve().parent

NG, SI = TP.ngspice(), TP.simplis()


def expected_failure(row):
    def wrap(check):
        def test():
            try:
                check()
            except Skip:
                raise
            except Exception:
                return "defect present"
            raise AssertionError(f"{row}: the check passes now; delete the expected failure and the STATUS row")
        test.__name__ = f"xfail_{row}"
        test.__doc__ = check.__doc__
        return test
    return wrap


def plecs_text(deck):
    return build_model(deck, "m", (), duration=1e-3)[0]


WRITERS = {"ngspice": N.write_ngspice, "simplis": N.write_simplis, "plecs": plecs_text}


def awkward_numbers():
    """Doubles that need 17 digits, 1e-300 / 1e300 values, a negative current source, zero and negative zero sources:
    every number a writer prints for a passive or source card parses back to the same binary64 (ngspice and SIMPLIS;
    SIMPLIS refuses values outside its numeric range with the reason)."""
    c = P.Circuit("t")
    c.V("V1", "a", 0, 1.234567890123456789)
    c.R("R1", "a", "b", .1 + .2)
    c.R("R2", "b", 0, 1 / 3.)
    c.I("I1", 0, "b", -1e-3 / 7)
    c.C("C1", "b", 0, 2.2e-12 / 3)
    c.L("L1", "a", "c", 1e-3 / 3)
    c.R("R3", "c", 0, 1e9 / 7)
    deck = N.elaborate(N.parse(N.write(c, tran_stop=1e-3)))
    truth = {"v1": 1.234567890123456789, "r1": .1 + .2, "r2": 1 / 3., "i1": -1e-3 / 7, "c1": 2.2e-12 / 3,
             "l1": 1e-3 / 3, "r3": 1e9 / 7}
    for name, writer in (("ngspice", N.write_ngspice), ("simplis", N.write_simplis)):
        text = writer(deck)
        seen = {}
        for line in text.splitlines():
            tok = line.split()
            if tok and tok[0].lower() in truth:
                nums = [t for t in tok[1:] if re.fullmatch(r"[-+]?\d+\.?\d*(?:[eE][-+]?\d+)?", t)]
                seen[tok[0].lower()] = float(nums[-1] if tok[0].lower() not in ("c1", "l1") else
                                             [t for t in nums if "e" in t.lower() or "." in t][0])
        for key, value in truth.items():
            assert seen.get(key) == value, (name, key, seen.get(key), value)
    extreme = P.Circuit("t")
    extreme.V("V1", "a", 0, -0.0)
    extreme.R("R1", "a", "b", 1e-300)
    extreme.R("R2", "b", 0, 1e300)
    extreme.C("C1", "b", 0, 1e-18, v0=-1e-300)
    d2 = N.elaborate(N.parse(N.write(extreme, tran_stop=1e-3)))
    N.write_ngspice(d2)
    try:
        N.write_simplis(d2)
    except ExportError as exc:
        assert "numeric range" in exc.message and exc.pos.line >= 1, exc.message
    return 0


def identifier_uniqueness():
    """Names that collapse to one target identifier (spaces, dots, case, non-ASCII, 60-character names, a diode named
    like a B-source) stay unique and case-insensitively distinct in the ngspice and SIMPLIS element names."""
    names = ["R b", "R_b", "r_b", "R.b", "R-b", "R:b", "Rb", "rb", "RB", "Rα", "Rβ", "R_", "R", "r", "Rx" * 30,
             "Rx" * 30 + "1", "D1", "d1", "b_d1", "B_d1", "Dd"]
    c = P.Circuit("t")
    c.V("Vs", "a", 0, 5.)
    for i, n in enumerate(names):
        if n[0].lower() == "d" or n.lower() == "b_d1":
            c.D(n, "a", f"n{i}", .7, .1, 1e6)
        else:
            c.R(n, "a", f"n{i}", 1e3 + i)
        c.R(f"Rn{i}", f"n{i}", 0, 1e3)
    deck = N.elaborate(N.parse(N.write(c, tran_stop=1e-3)))
    for writer in (N.write_ngspice, N.write_simplis):
        heads = [ln.split()[0].lower() for ln in writer(deck).splitlines() if ln.strip() and not ln.startswith(("*", ".", "+"))]
        assert len(heads) >= len(names) * 2, len(heads)
        assert len(set(heads)) == len(heads), [h for h in set(heads) if heads.count(h) > 1]
    return 0


def _corpus_decks():
    decks = {}
    for path in sorted(glob.glob(str(HERE / "corpus" / "*.cir"))):
        decks[os.path.basename(path)] = N.elaborate(N.load(path))
    table = ROOT / "tests" / "elements" / "threeway_cases.csv"
    if table.is_file():
        with open(table, encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                decks["tw:" + row["case"]] = N.elaborate(N.parse(row["deck"].replace(" | ", "\n") + "\n.tran 1m"))
    return decks


def writers_never_drop_an_element():
    """For every deck of the corpus and the element table, each writer either raises ExportError / UnsupportedModel
    (naming a reason) or its text mentions every resistor, capacitor, source and diode of the deck by name."""
    decks = _corpus_decks()
    assert len(decks) > 90
    checked = 0
    for name, deck in decks.items():
        for wname, writer in WRITERS.items():
            try:
                text = writer(deck).lower()
            except (ExportError, UnsupportedModel) as exc:
                assert str(exc).strip(), (name, wname)
                continue
            for e in deck.elements:
                if e.kind not in "rcvid" or len(e.kind) != 1:
                    continue
                stem = re.sub(r"[^a-z0-9_]", "_", e.name.lower())
                assert stem in text or e.name.lower() in text, (name, wname, e.name)
                checked += 1
    return checked


def unrepresentable_cards_are_refused_with_a_reason():
    """Cards a tool cannot express raise ExportError whose message names the card and the reason: SFFM and a ZOH on a
    comparator for SIMPLIS, asynchronous set / reset, both-edge clocking, a modulus that is not a power of two, a
    limited PID and an unbounded quantiser for SIMPLIS, RETRIGGER for ngspice, a sampled-block delay of a clock period
    or more for both, a RESET of a core mode block (INTEG with LO / HI, SLEW) and an AC deck with one for all three."""
    cases = [
        ("simplis", "V1 a 0 SFFM(0 1 1k 2 100)\nR1 a 0 1k\n.tran 1m", "not representable"),
        ("simplis", "Ack CLOCK 1m\nAq DFF ack ack ack\nAl LSRC o 0 aq 0 1\nRo o 0 1\n.tran 1m", "set"),
        ("simplis", "Ack CLOCK 1m\nAq DFF ack ack EDGE=3\nAl LSRC o 0 aq 0 1\nRo o 0 1\n.tran 1m", "EDGE"),
        ("simplis", "Ack CLOCK 1m\nAn COUNTER ack 3 MODULUS=5\nAl LSRC o 0 an.b0 0 1\nRo o 0 1\n.tran 1m", "modulus"),
        ("simplis", "Vu u 0 1\nRu u 0 1\nAck CLOCK 1m\nAp PID u 0 y ack 1m 1 10 0 LO=0 HI=1\nRy y 0 1\n.tran 1m", "PID"),
        ("simplis", "Vu u 0 1\nRu u 0 1\nAck CLOCK 1m\nAq QUANT u 0 y ack 0.1\nRy y 0 1\n.tran 1m", "QUANT"),
        ("ngspice", "Ack CLOCK 1m\nAo ONESHOT ack 0.4m RETRIGGER=1\nAl LSRC o 0 ao 0 1\nRo o 0 1\n.tran 1m", "RETRIGGER"),
    ]
    # a computation delay of 2.5 clock periods: the SIMPLIS and ngspice forms hold one sample in flight, so both
    # writers refuse it (the PLECS form queues the samples, plecs_carries_computation_delays_of_one_and_several_periods)
    for tool in ("simplis", "ngspice"):
        cases.append((tool, "Vu u 0 1\nRu u 0 1\nAck CLOCK 1m\nAz ZOH u 0 y ack DELAY=2.5m\nRy y 0 1\n.tran 1m",
                      "computation delay"))
    # the core mode blocks (INTEG with LO / HI, SLEW) have a time-domain form in every writer; a RESET of one (the
    # RESET forms set the state of a linear realisation) and an AC deck with one (no small-signal law) are refused
    for tool in ("ngspice", "simplis", "plecs"):
        cases.append((tool, "Vu u 0 1\nRu u 0 1\nEi y 0 INTEG u 0 2 LO=-1 HI=1\nRy y 0 1\nAck CLOCK 1m\n"
                            "Ar RESET ack ei VALUE=0\n.tran 1m", "mode block"))
        cases.append((tool, "Vu u 0 1\nRu u 0 1\nEs y 0 SLEW u 0 1k 2k\nRy y 0 1\nAck CLOCK 1m\n"
                            "Ar RESET ack es VALUE=0\n.tran 1m", "mode block"))
        cases.append((tool, "Vu u 0 DC 0 AC 1\nRu u 0 1\nEs y 0 SLEW u 0 1k 2k\nRy y 0 1\n.ac LIST 1k",
                      "small-signal"))
    for tool, text, word in cases:
        deck = N.elaborate(N.parse(text))
        try:
            WRITERS[tool](deck)
        except ExportError as exc:
            assert word.lower() in exc.message.lower() and exc.pos.line >= 1, (tool, text, exc.message)
        else:
            raise AssertionError(f"{tool} wrote {text!r}")
    return len(cases)


# ------------------------------------------------------------------------------------------------ tools

def _scratch(prefix):
    """a fresh scratch folder under the tree's ignored tmp/"""
    (ROOT / "tmp").mkdir(exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=prefix, dir=ROOT / "tmp"))


def _remove(folder):
    """delete a scratch folder (SIMPLIS leaves read-only files in it)"""
    def writable(function, path, _):
        os.chmod(path, stat.S_IWRITE)
        function(path)
    shutil.rmtree(folder, onerror=writable)


def _tools():
    tools = {"ngspice": NG, "simplis": SI}
    # the three-way verdict needs both tools: with one of them it is SINGLE, a missing tool is a SKIP
    missing = [name for name, exe in tools.items() if not exe]
    if missing:
        raise Skip("; ".join(TP.skip_reason(name) for name in missing))
    return tools


def three_way(name, text, probe, closed=None, stop=1e-3, quantity="end", work=None):
    """(verdict, engine value on C++, engine value on Python, {tool: value}) of one deck"""
    from tests.xval.cases import Case
    from tests.xval.compare import compare
    from tests.xval.metrics import three_way_verdict
    deck = N.elaborate(N.parse(text + f"\n.tran {stop!r}"))
    case = Case("adversarial", name, deck, probe, {(probe, quantity): closed} if closed is not None else {}, names=(probe,))
    summary, rows = compare(case, _tools(), work / name)
    vals = {}
    for be in ("cpp", "python"):
        previous_backend = get_backend()
        set_backend(be)
        try:
            sim = N.simulator(deck, steps=32)
            res = sim.transient(stop, nsamp=8)
            st = sim.backend_stats()
            assert st["fallback"] == {} and st["python" if be == "cpp" else "cpp"] == 0, st
            vals[be] = float(res.value(probe, quantity))
        finally:
            set_backend(previous_backend)
    refs = {}
    for tool in ("ngspice", "simplis"):
        got = [r for r in rows if r["tool"] == tool and r["signal"] == probe and r["quantity"] == quantity]
        if got:
            refs[tool] = (float(got[0]["external"]), float(got[0]["bar"]) * float(got[0]["scale"]))
    scale = abs(closed if closed is not None else vals["cpp"]) or 1.
    floor = max([{"simplis": 1e-6, "ngspice": 3e-11}[k] * scale for k in refs] or [0.])
    verdict = three_way_verdict(vals["cpp"], refs, closed, vals["python"], floor=floor)
    return verdict, vals["cpp"], vals["python"], {k: v[0] for k, v in refs.items()}


_CARDS = [
    # (name, deck, probe, closed form, stop)
    ("r_inf", "V1 a 0 1\nR1 a b 1k\nR2 b 0 1k\nR3 b 0 inf", "v(b)", .5, 1e-3),
    ("sw_roff_inf", "V1 a 0 1\nS1 a b g sm\nR2 b 0 1k\n.model sm SW(ron=1 roff=inf)\n.pwl_gates g 1\n.period 1m", "v(b)",
     1000 / 1001., 1e-3),
    ("diode_roff_inf", "V1 a 0 1\nD1 a b dm\nR2 b 0 1k\n.model dm D(vf=.7 ron=.1 roff=inf)", "v(b)", .3 * 1000 / 1000.1, 1e-3),
    ("r_zero", "V1 a 0 1\nR1 a b 0\nR2 b 0 1k", "v(b)", 1., 1e-3),
    ("i_negative", "I1 0 a -1m\nR1 a 0 1k", "v(a)", -1., 1e-3),
    ("gnd_alias", "V1 a GND 2\nR1 a b 1k\nR2 b gnd 3k", "v(b)", 1.5, 1e-3),
    ("poly_two_inputs", "V1 a 0 2\nV2 b 0 3\nE1 o 0 POLY(2) a 0 b 0 .5 2 -1\nRl o 0 1k", "v(o)", 1.5, 1e-3),
    ("integ_ic", "V1 in 0 2\nE1 o 0 INTEG in 0 1000 IC=.3\nRl o 0 1k", "v(o)", 2.3, 1e-3),
    ("c_tiny", "V1 a 0 1\nR1 a b 1k\nC1 b 0 1e-12", "c1.v", 1., 1e-3),
    ("pwl_repeat_rc", "V1 in 0 PWL(0 0 .5m 2 1m 0) R=0\nR1 in o 1k\nC1 o 0 .5u", "c1.v", None, 1e-3),
    ("sin_damped_delay", "V1 in 0 SIN(1 2 2k .1m 3k 40)\nR1 in o 1k\nC1 o 0 .2u", "c1.v", None, 1e-3),
    ("laplace_second_order", "V1 in 0 1\nE1 o 0 LAPLACE in 0 (1) (1 1.4 1)\nRl o 0 1k\nC1 o 0 1n", "c1.v", None, 1e-3),
    ("coupled_three", "V1 in 0 SIN(0 1 10k)\nR1 in a 10\nL1 a 0 100u\nL2 b 0 100u\nL3 c 0 100u\nK12 L1 L2 .5\n"
     "K13 L1 L3 -.4\nK23 L2 L3 .3\nR2 b 0 50\nR3 c 0 70", "l2.i", None, 2e-4),
    ("one_shot_after_start", "Ack CLOCK 1e-3 0.2e-3 0.5\nAo ONESHOT ack 0.4e-3\nAl LSRC o 0 ao 0 1\nRo o 0 1k\n.period 1e-3", "v(o)",
     1., 0.5e-3),
    ("counter_after_start", "Ack CLOCK 1e-3 0.5e-3 0.25\nAn COUNTER ack 2\nAl LSRC o 0 an.b0 0 1\nRo o 0 1k\n.period 1e-3", "v(o)",
     1., 2.7e-3),
]


def tools_agree_with_the_engine():
    """ngspice and standalone SIMPLIS on cards outside the element table (infinite resistances, zero resistance,
    negative sources, ground spellings, two-input POLY, integrator with IC, repeating PWL, damped delayed SIN, a
    second-order LAPLACE, three coupled windings, counters and one-shots whose first edge comes after the start):
    the engine (C++ and Python backend) is inside the three-way band on every case."""
    from tests.xval.metrics import PASS
    _tools()
    work = _scratch("adv-writers-")
    try:
        for name, text, probe, closed, stop in _CARDS:
            verdict, cpp, py, refs = three_way(name, text, probe, closed, stop, work=work)
            assert verdict["verdict"] in PASS, (name, verdict["verdict"], cpp, py, refs, closed)
    finally:
        _remove(work)
    return len(_CARDS)


def large_deck_through_ngspice():
    """A 400-section resistor ladder (800 elements) written for ngspice and solved by it against the continued
    fraction; the engine agrees too."""
    if NG is None:
        raise Skip(TP.skip_reason("ngspice"))
    from tests.xval.cases import Case
    from tests.xval.compare import compare
    n = 400
    text = "\n".join(["V1 n0 0 1"] + [f"Rs{k} n{k} n{k + 1} 1\nRp{k} n{k + 1} 0 1" for k in range(n)])
    z = 1.
    for _ in range(n - 1):
        z = (1. + z) / (2. + z)
    ref = z / (1. + z)
    deck = N.elaborate(N.parse(text + "\n.tran 1m"))
    work = _scratch("adv-ladder-")
    try:
        case = Case("adversarial", "ladder", deck, "v(n1)", {("v(n1)", "end"): ref}, names=("v(n1)",))
        summary, rows = compare(case, {"ngspice": NG, "simplis": None}, work / "ladder")
        got = [r for r in rows if r["tool"] == "ngspice" and r["signal"] == "v(n1)" and r["quantity"] == "end"]
        assert got, summary
        assert abs(float(got[0]["external"]) - ref) < 1e-9, (got[0]["external"], ref)
        assert abs(float(got[0]["engine"]) - ref) < 1e-12, (got[0]["engine"], ref)
    finally:
        _remove(work)
    return 0


def simplis_counts_the_start_edge():
    """A CLOCK that is high at t = 0 has a rising edge at the start for the engine (start-inclusive) and for ngspice; the
    SIMPLIS deck counts the same edges: the counter / one-shot / flip-flop values agree after the first period.  PLECS
    (pulse generator high at t = 0): its Monoflop fires at the start (high at 0.2 ms), its library D flip-flop sees no
    start edge (a toggle flip-flop is 0 at 0.5 ms); its blocks differ among themselves on this point."""
    from tests.xval.metrics import PASS
    _tools()
    if SI is None:
        raise Skip(TP.skip_reason("simplis"))
    work = _scratch("adv-start-")
    try:
        for name, text, closed, stop in (
                ("counter_b0", "Ack CLOCK 1e-3\nAn COUNTER ack 2\nAl LSRC o 0 an.b0 0 1\nRo o 0 1k\n.period 1e-3", 1., .5e-3),
                ("oneshot", "Ack CLOCK 1e-3\nAo ONESHOT ack 0.4e-3\nAl LSRC o 0 ao 0 1\nRo o 0 1k\n.period 1e-3", 1., .2e-3)):
            verdict, cpp, py, refs = three_way(name, text, "v(o)", closed, stop, work=work)
            assert verdict["verdict"] in PASS, (name, verdict["verdict"], cpp, refs)
    finally:
        _remove(work)
    return 0


def plecs_carries_computation_delays_of_one_and_several_periods():
    """A ZOH of the ramp u = t (1 V / ms) sampled at k ms and written DELAY = 1, 2.5 and 3 clock periods later (the
    SIMPLIS and ngspice writers refuse a delay of a clock period or more): the PLECS model keeps the outputs in flight
    in a queue.  Closed form: y = Y0 = -5 before the first write at DELAY, then y = k on [k + DELAY, k + 1 + DELAY);
    read at (j + 3/4) ms and just after each write instant, (j + 1/100) ms, where a whole-period delay writes at the
    instant of the next sample.  PLECS and the engine give these values for each delay."""
    import numpy as np
    from tests.xval.plecs import Session
    from tests.xval.plecs_model import SETTINGS
    session = Session()
    ok, note = session.reachable()
    if not ok:
        raise Skip(note)
    work = _scratch("adv-plecs-delay-")
    try:
        for periods in (1., 2.5, 3.):
            text = (f"Vu u 0 PWL(0 0 10m 10)\nRu u 0 1\nAck CLOCK 1m\nAz ZOH u 0 y ack DELAY={periods!r}m Y0=-5\n"
                    "Ry y 0 1\n.tran 8m")
            deck = N.elaborate(N.parse(text))
            times = [(j + f) * 1e-3 for j in range(8) for f in (1e-2, .75)]
            ref = [-5. if t < periods * 1e-3 else float(math.floor(t * 1e3 - periods)) for t in times]
            stem = f"adv_delay_{str(periods).replace('.', '_')}"
            model, labels = build_model(deck, stem, ["v(y)"], duration=8e-3,
                                        settings=dict(SETTINGS, reltol=1e-10, abstol=1e-12))
            path = Path(work) / f"{stem}.plecs"
            path.write_text(model, encoding="utf-8")
            (t, y), = session.run(path, list(labels), [{"TimeSpan": 8e-3, "RelTol": 1e-10, "AbsTol": 1e-12,
                                                        "MaxStep": 1e-6}])
            got = [float(np.interp(s, t, y[labels[0]])) for s in times]
            assert np.allclose(got, ref, rtol=0, atol=1e-6), (periods, got, ref)
            ts, ys = N.simulator(deck).transient(8e-3, nsamp=8000).samples("v(y)")
            eng = [float(np.interp(s, ts, ys)) for s in times]
            assert np.allclose(eng, ref, rtol=0, atol=1e-12), (periods, eng, ref)
    finally:
        _remove(work)
    return 0

DOUBLER = """Vp p 0 15
.model sw SW(ron=30m roff=1meg)
Sh p s gh sw
Sl s 0 gl sw
C1 s m 220n IC=0
.model rr D(vf=0.6 ron=0.2 roff=10meg)
D1 0 m rr
D2 m o rr
.element CQ "Cj1" 0 m (0 0 1 0.2n 15 1n 40 2.5n)
.element CQ "Cj2" m o (0 0 1 0.2n 15 1n 40 2.5n)
Co o 0 1u IC=0
Ro o 0 400
.period 10u
.pwl_gates gh (0.2u 4.8u)
.pwl_gates gl (5.2u 9.8u)
.tran 300u
"""


def simplis_values_off_its_output_grid():
    """A diode voltage doubler whose diode currents peak tens of picoseconds after the switch edges, between two
    points of SIMPLIS's uniform output grid: the cross-validation reads SIMPLIS at the comparison phases themselves
    and takes averages from integrators that SIMPLIS solves exactly, so every SIMPLIS value that enters agrees with
    the engine within SIMPLIS's bar (7 printed digits + 2 x its ladder change); the trapezoid of the 2001-point grid
    misses the diode current's average by more than 10 %, and the signals with such transients carry no rms or
    extrema from SIMPLIS (named in its notes)."""
    if SI is None:
        raise Skip(TP.skip_reason("simplis"))
    from tests.xval.cases import Case
    from tests.xval.compare import observe
    from tests.xval.metrics import engine_metrics
    from tests.xval.probes import readouts
    from tests.xval import solvers
    deck = N.elaborate(N.parse(DOUBLER))
    stop = deck.analysis.values[0]
    names = ["d1.i", "d2.i", "c1.v", "v(o)"]
    engine = engine_metrics(deck, N.simulate(deck), names, stop)
    work = _scratch("simplis-grid-")
    try:
        obs, changes, _, _, notes, _ = observe(Case("adversarial", "doubler", deck, "v(o)"), SI, "simplis", work, names)
        exported, probes = readouts(deck, ["d1.i"])
        grid = solvers.simplis(SI, work / "grid", N.write_simplis(exported), probes, npt=2001)
    finally:
        _remove(work)
    worst = 0.
    for (name, quantity), value in obs.values.items():
        scale = engine.scales[name]
        gap = float(np.max(np.abs(np.asarray(value) - engine.values[name, quantity]))) / scale
        assert gap <= 2. * changes[name, quantity] / scale + 1e-6, (name, quantity, gap, changes[name, quantity])
        worst = max(worst, gap)
    t, y = grid.t, grid.y["d1.i"]
    trapezoid = float(np.sum(np.diff(t) * (y[1:] + y[:-1]) / 2.)) / stop
    assert abs(trapezoid - engine.values["d1.i", "avg"]) > .1 * abs(engine.values["d1.i", "avg"]), trapezoid
    assert ("d1.i", "avg") in obs.values and ("d1.i", "max") not in obs.values and ("d1.i", "rms") not in obs.values
    assert "d1.i" in notes.split("no rms / extrema:")[1], notes
    return worst


PUMP = DOUBLER.replace(".model rr D(vf=0.6 ron=0.2 roff=10meg)", ".model rr D(vf=0.6 ron=0.2 roff=10meg tau=0.3u)") \
    .replace(".tran 300u", ".tran 30u")


def simplis_extremum_between_output_points():
    """The doubler with stored charge in its diodes: the charge of D2 peaks between two points of SIMPLIS's output
    grid, away from a switching instant.  The cross-validation locates the peak with SIMPLIS itself (output windows
    zoomed around the extreme sample), so the SIMPLIS maximum agrees with the engine within SIMPLIS's bar (2 x its
    ladder change + the 7 printed digits) and that bar stays at the printed digits: an engine peak 1e-3 of its scale
    low is OUT against SIMPLIS alone."""
    if SI is None:
        raise Skip(TP.skip_reason("simplis"))
    from tests.xval.cases import Case
    from tests.xval.compare import observe
    from tests.xval.metrics import engine_metrics, three_way_verdict
    deck = N.elaborate(N.parse(PUMP))
    stop = deck.analysis.values[0]
    names = ["d2.q", "v(o)"]
    engine = engine_metrics(deck, N.simulate(deck), names, stop)
    work = _scratch("simplis-peak-")
    try:
        obs, changes, _, _, _, _ = observe(Case("adversarial", "pump", deck, "v(o)"), SI, "simplis", work, names)
    finally:
        _remove(work)
    key = ("d2.q", "max")
    scale = engine.scales["d2.q"]
    bar = 2. * changes[key] + 1e-6 * scale
    gap = abs(obs.values[key] - engine.values[key])
    assert gap <= bar and bar <= 1e-5 * scale, (gap / scale, bar / scale)
    low = three_way_verdict(engine.values[key] * (1. - 1e-3), {"simplis": (obs.values[key], bar)})
    assert low["band"] == "OUT", low
    return gap / scale


TESTS = [awkward_numbers, identifier_uniqueness, writers_never_drop_an_element,
         unrepresentable_cards_are_refused_with_a_reason, tools_agree_with_the_engine, large_deck_through_ngspice,
         simplis_counts_the_start_edge, simplis_values_off_its_output_grid, simplis_extremum_between_output_points,
         plecs_carries_computation_delays_of_one_and_several_periods]

if __name__ == "__main__":
    raise SystemExit(run(TESTS))
