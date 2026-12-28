"""PLECS Standalone: one XML-RPC session helper and the refinement driver.

The session serialises every model load/simulate/close behind the machine-wide lock of the server URL (toollock)
and gives each call a socket timeout. An unreachable configured server raises PlecsUnreachable. Models are native PLECS circuits built by
plecs_model from the same Deck the other tools receive; nothing from the engine (states,
orbits, events) is passed to PLECS. Periodic cases run a cold transient from the deck's
initial conditions until two consecutive periods agree.
"""
from dataclasses import replace
import http.client
import math
from pathlib import Path
import re
import sys
import time
import xmlrpc.client

import numpy as np

from .metrics import delta, event_comparison, from_table, phase_mesh
from .plecs_model import SETTINGS, UnsupportedModel, build_model, parse_probe
from .probes import Probe
from . import solvers

# Output grid per span (plus every solver step and the 257 common observation phases).
# PLECS rejects RelTol < 1e-12; at 1e-10 stiff OFF-resistance circuits (1e7 ohm) show a 1e-5 period-to-period noise.
LEVELS = ({"reltol": 1e-11, "abstol": 1e-12, "points": 8192}, {"reltol": 1e-12, "abstol": 1e-13, "points": 16384})
CLOSURE = 1e-8          # relative change between the last two periods that ends the cold warm-up
CYCLES = (64, 256, 1024, 4096)
RETRY_TURN_ON = 1e-12   # one global retry rule: PLECS's own diode turn-on threshold after a commutation failure
AC_LEVELS = ({"reltol": 1e-11, "abstol": 1e-12, "periods": 32, "points": 64},
             {"reltol": 1e-12, "abstol": 1e-13, "periods": 64, "points": 128})


class PlecsUnreachable(RuntimeError):
    pass


class _Transport(xmlrpc.client.Transport):
    def __init__(self, timeout):
        super().__init__()
        self.timeout = timeout

    def make_connection(self, host):
        """an open connection; one that the machine does not answer is tried three times, before anything was sent"""
        conn = super().make_connection(host)
        conn.timeout = self.timeout
        for left in (2, 1, 0) if conn.sock is None else ():
            try:
                conn.connect()
                break
            except OSError:
                if not left:
                    raise
                time.sleep(2.)
        return conn


BUSY = re.compile(r"(?i)server is busy")


class Session:
    """Serialised XML-RPC access to one PLECS instance (never started or closed here).

    Every load / simulate / close sequence holds the machine-wide lock of the server URL (toollock), shared by every
    source tree and process of the machine.  A client that does not take the lock (another program on the same
    server) makes the server answer 'The server is busy executing the blocking command ...': the call is repeated
    once the server is free, up to `wait` seconds, with one message naming the command it waits for."""

    def __init__(self, url=None, timeout=900., wait=3600.):
        from pwlx import toolpaths
        self.url, self.timeout = url if url is not None else toolpaths.plecs_rpc(), timeout
        self.wait = wait
        self.version = ""

    def proxy(self, timeout=None):
        if not self.url:
            raise PlecsUnreachable("PLECS not configured (PLECS_RPC, tools.local.json)")
        return xmlrpc.client.ServerProxy(self.url, transport=_Transport(timeout or self.timeout), allow_none=True)

    def reachable(self):
        """Return a skip reason only when unconfigured. A configured endpoint must answer."""
        try:
            stats = self.proxy(10.).plecs.statistics()
        except PlecsUnreachable as exc:
            return False, str(exc)
        except (OSError, http.client.HTTPException, xmlrpc.client.Error) as exc:
            raise PlecsUnreachable(f"PLECS not reachable at {self.url}: {type(exc).__name__}: {exc}") from exc
        self.version = ".".join(str(v) for v in stats.get("version", [])[:3])
        return True, "PLECS " + self.version

    def lock(self):
        from tests.support.paths import REPO
        from .toollock import tool_lock
        if not self.url:
            raise PlecsUnreachable("PLECS not configured (PLECS_RPC, tools.local.json)")
        return tool_lock("plecs", self.url, wait=self.wait, tree=REPO)

    def _call(self, method, *args):
        """one server call; a 'server is busy' fault (a client outside the lock) is repeated until the server is
        free, at most self.wait seconds"""
        deadline = time.monotonic() + self.wait
        told = False
        while True:
            try:
                return method(*args)
            except xmlrpc.client.Fault as exc:
                if not BUSY.search(exc.faultString) or time.monotonic() > deadline:
                    raise
                if not told:
                    print(f"PLECS at {self.url} busy with a client outside the lock: "
                          f"{' '.join(exc.faultString.split())[:200]}; waiting", file=sys.stderr, flush=True)
                    told = True
                time.sleep(2.)

    def run(self, path, labels, configs, analysis=None):
        """Load one model, run each SolverOpts dict (simulate, or analyze when an analysis name is
        given), close it; return [(t, {label: y})]."""
        out = []
        with self.lock():
            server = self.proxy()
            try:
                self._call(server.plecs.load, str(Path(path).resolve().as_posix()))
            except (OSError, http.client.HTTPException) as exc:
                raise PlecsUnreachable(f"PLECS not reachable at {self.url}: {exc}") from exc
            except xmlrpc.client.Fault as exc:
                raise ValueError("PLECS load: " + " ".join(exc.faultString.split())[:400]) from exc
            try:
                for opts in configs:
                    try:
                        if analysis:
                            result = self._call(server.plecs.analyze, Path(path).stem, analysis, {"SolverOpts": opts})
                        else:
                            result = self._call(server.plecs.simulate, Path(path).stem, {"SolverOpts": opts})
                    except xmlrpc.client.Fault as exc:
                        raise ValueError("PLECS: " + " ".join(exc.faultString.split())[:500]) from exc
                    except (OSError, http.client.HTTPException) as exc:
                        raise PlecsUnreachable(f"PLECS not reachable during simulate: {exc}") from exc
                    t = np.asarray(result["Time"], dtype=float)
                    y = np.atleast_2d(np.asarray(result["Values"], dtype=float))
                    if t.ndim != 1 or not len(t) or y.shape != (len(labels), len(t)):
                        raise ValueError(f"PLECS output layout {t.shape} / {y.shape}")
                    if not np.all(np.isfinite(y)):
                        raise ValueError("PLECS returned non-finite data")
                    out.append((t, dict(zip(labels, y))))
            finally:
                try:
                    server.plecs.close(Path(path).stem)
                except (OSError, http.client.HTTPException, xmlrpc.client.Error):
                    pass
        return out


def plecs_deck(case):
    """The circuit given to PLECS: the original deck with ideal elements kept ideal.

    Exceptions, stated per case: psfb-rectifier uses the module's exact port reduction (the
    original has an inductor cut-set when both secondary diodes block); the D01 charge pump uses
    the module's external deck (exact rail/load port reduction, capacitors started at 0.9 of the
    no-load estimate - the same start the other tools get; nothing from the engine)."""
    if case.name == "psfb-rectifier" and case.ng_deck is not None:
        return case.ng_deck, "exact port reduction (ngspice deck of the module)"
    if case.tag == "D01" and case.external is not None:
        return case.external, "port reduction with 0.9 no-load seed (external deck of the module)"
    if case.name == "g2-pop-held-pwl" and case.ng_deck is not None:
        # the aperiodic PWL source held at its orbit-start value (SIMPLIS POP semantics): the PLECS steady state
        # has no hold for an aperiodic source, it gets the held value as a DC source (the ngspice deck)
        return case.ng_deck, "held source as DC 5 V (ngspice deck of the module)"
    return case.deck, "original deck"


def _probes(deck, names):
    elements = {e.name.lower(): e for e in deck.elements}
    probes = []
    for n in names:
        parse_probe(n, elements)
        element = elements.get(n.rpartition(".")[0].lower())
        curve = element.values if n.endswith(".q") and element is not None and element.kind == "cq" else ()
        probes.append(Probe(n, n, curve=curve))
    return probes


ANALYSIS = '''  Analysis {
    Type          SteadyStateAnalysis
    Name          "Cycle"
    OperatingPoint "1"
    TimeSpan      "%(period).17g"
    StartTime     "0"
    Tolerance     "%(tol).17g"
    MaxIter       "100"
    JacobianPerturbation "1e-5"
    JacobianCalculation "2"
    InitCycles    "%(init)d"
    ShowCycles    "1"
    MaxNumberOfThreads "1"
  }
}
'''


def _model(case, deck, names, folder, tag, duration, settings, analysis=None):
    parts = getattr(case.transform, "plecs", None) if case.transform else None
    if case.transform and parts is None:
        raise UnsupportedModel("tool-specific constitutive law without a PLECS component")
    stem = "xv_" + re.sub(r"[^a-z0-9_]", "_", f"{case.group}_{case.name}_{tag}".lower())
    text, labels = build_model(deck, stem, names, duration=duration, settings=settings, replace_parts=parts)
    if analysis:
        text = text.rstrip()[:-1] + ANALYSIS % analysis
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (stem + ".plecs")
    path.write_text(text, encoding="utf-8")
    return path, labels


def _simulate(session, case, deck, names, folder, tag, duration, opts, settings, analysis=None):
    """Run with the stated settings; one global retry with RETRY_TURN_ON after a commutation failure."""
    path, labels = _model(case, deck, names, folder, tag, duration, settings, analysis)
    run = "Cycle" if analysis else None
    try:
        return session.run(path, labels, [opts], run), settings
    except ValueError as exc:
        if settings.get("turn_on", 0.) or not re.search(r"(?i)cyclic|commutation|switching loop|consistent|consecutive zero-crossings", str(exc)):
            raise
        retry = dict(settings, turn_on=RETRY_TURN_ON)
        path, labels = _model(case, deck, names, folder, tag+"_th", duration, retry, analysis)
        return session.run(path, labels, [opts], run), retry


def describe(settings, max_step, extra=""):
    return (f"PLECS {settings.get('version','5.0')} {settings['solver']} RelTol={settings['reltol']:g} AbsTol={settings['abstol']:g} "
            f"MaxStep=T/{max_step} ZCStepSize={settings['zc_step']:g} TurnOnThreshold={settings['turn_on']:g} "
            f"ideal diode/switch Ron=0 (native ideal){extra}")


def _ac(case, session, folder, deck, probes):
    from pwlx.netlist.export_common import freeze_ac
    from pwlx.netlist.grids import grid
    from pwlx.netlist.deck import Analysis
    a = deck.analysis
    freqs = np.unique(np.asarray(grid(a.mode, a.values, a.pos), dtype=float))
    source = freeze_ac(deck)
    channels = [p.name for p in probes]
    history, tables, notes = [], [], ""
    for level, cfg in enumerate(AC_LEVELS):
        values = {n: [] for n in channels}
        for k, f in enumerate(freqs):
            T = 1. / f

            def forcing(e):
                if not e.ac or e.kind not in ("v", "i"):
                    return e
                amplitude, phase = (*e.ac, 0.)[:2]
                return replace(e, form="sin", values=(0., amplitude, f, 0., 0., 90. + phase))
            model = replace(source, elements=tuple(forcing(e) for e in source.elements), period=T,
                            analysis=Analysis(a.pos, "tran", (cfg["periods"] * T,)))
            settings = dict(SETTINGS, reltol=cfg["reltol"], abstol=cfg["abstol"])
            n = cfg["points"]
            stop = cfg["periods"] * T
            times = (np.arange(3 * n + 1) / n + cfg["periods"] - 3) * T
            opts = {"TimeSpan": float(stop), "RelTol": cfg["reltol"], "AbsTol": cfg["abstol"], "MaxStep": float(T / n), "Timeout": 300.,
                    "OutputTimes": times.tolist(), "OutputTimesOption": "specified"}
            (((t, y),), used) = _simulate(session, case, model, channels, folder / f"plecs{level}",
                                          f"ac{level}_{k}", stop, opts, settings)
            basis = np.column_stack((np.cos(2*np.pi*f*t), -np.sin(2*np.pi*f*t), np.ones(len(t))))
            for p in probes:
                fit = np.linalg.lstsq(basis, p.value(y[p.name]), rcond=None)[0]
                values[p.name].append(fit[0] + 1j*fit[1])
        tables.append(solvers.Table(freqs, {n: np.asarray(v) for n, v in values.items()}))
        history.append(f"{cfg['points']}/{cfg['periods']}")
        notes = (describe(used, cfg["points"]) +
                 f"; transient sine drive, quadrature fit over the last 3 of {cfg['periods']} periods")
    return tables, history, notes


def _closure(t, y, names, T, stop, deck):
    """Largest relative change of the given signals between the last two periods ending at stop."""
    phases = phase_mesh(T, deck)
    worst = 0.
    for nm in names:
        last = np.interp(stop - T + phases, t, y[nm])
        before = np.interp(stop - 2*T + phases, t, y[nm])
        worst = max(worst, delta(last, before) / max(np.max(np.abs(last)), 1e-30))
    return worst


def observe(case, session, folder, names):
    """Same contract as compare.observe: (metrics, changes, history, self_error, notes, settling).

    Periodic cases: a cold transient from the deck's initial conditions, extended through CYCLES
    until two consecutive periods agree to CLOSURE. If that fails, PLECS's own steady-state
    analysis (shooting Newton, started after the same cold warm-up) gives the orbit; its
    remaining state closure is the settling column. Both routes are recorded in the notes."""
    deck, label = plecs_deck(case)
    ac = deck.analysis.kind == "ac"
    steady = deck.analysis.kind == "steady"
    probes = _probes(deck, names)
    if ac:
        tables, history, notes = _ac(case, session, folder, deck, probes)
        T = 1.
        current = from_table(deck, tables[-1], names, T)
        prior = from_table(deck, tables[0], names, T)
        current.refinement = {k: abs(v - prior.values[k]) for k, v in current.values.items()}
        changes = {k: delta(v, prior.values[k]) for k, v in current.values.items()}
        stable = max((v / max(current.scales[nm], 1e-30) for (nm, q), v in changes.items()), default=0.)
        return current, changes, history, stable, notes + f"; {label}", 0.
    T = deck.period if steady else deck.analysis.values[0]
    labels = [p.name for p in probes]
    cycles, tail, method = 1, 0., "transient"
    prior = None
    history = []
    storage = {e.name + (".i" if e.kind == "l" else ".v" if e.kind == "c" else ".q")
               for e in deck.elements if e.kind in ("l", "c", "cq")}
    watched = [nm for nm in labels if nm == case.probe or nm in storage]
    # The fine level runs first and owns the warm-up search; the coarse level repeats it at the same
    # cycle count, so the self-refinement column measures tolerance/grid only.
    results = {}
    for first, level in ((True, 1), (False, 0)):
        cfg = LEVELS[level]
        settings = dict(SETTINGS, reltol=cfg["reltol"], abstol=cfg["abstol"], version=session.version or "5.0")
        n, steps = cfg["points"], 256 * 2**level
        sub = folder / f"plecs{level}"
        if method == "transient":
            for cycles in ((CYCLES if steady else (1,)) if first else (cycles,)):
                stop = cycles * T
                begin = (cycles - 2) * T if steady else 0.
                # The observation phases of the last two periods are output samples themselves,
                # so the closure test and the matched-time waves need no interpolation.
                grid = np.unique(np.r_[np.linspace(begin, stop, (2 if steady else 1) * n + 1),
                                       stop - T + phase_mesh(T, case.deck), stop - 2*T + phase_mesh(T, case.deck) if steady else []])
                opts = {"TimeSpan": float(stop), "RelTol": cfg["reltol"], "AbsTol": cfg["abstol"], "MaxStep": float(T / steps),
                        "Timeout": 600., "OutputTimes": grid.tolist(), "OutputTimesOption": "range"}
                ((t, y),), used = _simulate(session, case, deck, labels, sub, f"l{level}_c{cycles}", stop, opts,
                                            settings)
                y = {p.name: p.value(y[p.name]) for p in probes}
                if not steady:
                    break
                tail = _closure(t, y, watched, T, stop, case.deck)
                if tail <= CLOSURE:
                    break
            if steady and tail > CLOSURE and first:
                method = "steady-state analysis"
        if method != "transient":
            grid = np.unique(np.r_[np.linspace(0., T, n + 1), phase_mesh(T, case.deck)])
            opts = {"TimeSpan": float(T), "RelTol": cfg["reltol"], "AbsTol": cfg["abstol"], "MaxStep": float(T / steps), "Timeout": 900.,
                    "OutputTimes": grid.tolist(), "OutputTimesOption": "range"}
            analysis = dict(period=T, tol=1e-9, init=CYCLES[0])
            ((t, y),), used = _simulate(session, case, deck, labels, sub, f"l{level}_ss", T, opts, settings,
                                        analysis)
            y = {p.name: p.value(y[p.name]) for p in probes}
            t = t - (t[-1] - T)
            stop = T
            tail = max((abs(y[nm][-1] - y[nm][0]) / max(np.max(np.abs(y[nm])), 1e-30) for nm in watched), default=0.)
        table = solvers.Table(t, y)
        start = stop - T if steady else 0.
        metrics = from_table(deck, table, names, T, start, case.deck)
        how = (f"; cold start from deck ICs, {cycles} cycles" if method == "transient" else
               f"; cold transient not closed after {CYCLES[-1]} cycles -> PLECS steady-state analysis "
               f"(Tolerance 1e-9, {CYCLES[0]} init cycles)")
        results[level] = (metrics, f"{n}/{cycles if method == 'transient' else 'ss'}", tail,
                          describe(used, steps, f"; {label}" + (how if steady else "")), n)
        if first:
            settle = tail
    current, fine_hist, _, notes, n = results[1]
    prior, coarse_hist, _, _, _ = results[0]
    changes = {k: delta(v, prior.values[k]) for k, v in current.values.items()}
    resolution = 2 * T / n
    eq, timing, _, _ = event_comparison(current.events, prior.events, T, resolution)
    current.event_bar = resolution / T + (timing if eq else math.inf)
    required = {case.probe, *storage}
    stable = max((v / max(current.scales[nm], 1e-18) for (nm, q), v in changes.items()
                  if nm in required and q != "end"), default=0.)
    return current, changes, [coarse_hist, fine_hist], stable, notes, settle
