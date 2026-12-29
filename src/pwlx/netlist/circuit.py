"""Map flattened devices onto public Circuit calls and gate triggers (everything on the core API).

Sources are exact core laws (generator states, sources.law), controlled sources are the core's Circuit.E / G /
F / H, LAPLACE, INTEG and SLEW cards are Circuit.TF / Circuit.Integrator / Circuit.RateLimiter blocks read by a core
E / G. Sensed switches
are two directed triggers on one gate. One Simulator runs the whole analysis: no per-interval rebuild.
"""
import numpy as np
import pwlsim as P

from .discrete import add_to, bits_written
from .sources import control_input, laplace_parts, law, linear_terms
from .syntax import ElaborationError


class Names:
    def __init__(self, deck):
        self.used = {d.name for d in deck.elements}
        self.used.update(n for d in deck.elements for n in d.nodes)
        self.used.update(r for d in deck.elements for r in d.refs)
        self.used.update(deck.gates)
        self.blocks = {}

    def block(self, element):
        """the core block name of a LAPLACE / INTEG / SLEW card (one per card, also when a RESET card names it first)"""
        if element not in self.blocks:
            self.blocks[element] = self.new("__blk_" + element)
        return self.blocks[element]

    def new(self, stem):
        name = stem
        i = 0
        while name in self.used:
            i += 1
            name = f"{stem}_{i}"
        self.used.add(name)
        return name


def passive(ckt, d):
    p = dict(d.params)
    args = (d.name, *d.nodes)
    ic = p.pop("ic", 0.)
    if d.kind == "r":
        ckt.R(*args, d.values[0])
    elif d.kind == "c":
        ckt.C(*args, d.values[0], v0=ic)
    elif d.kind == "l":
        ckt.L(*args, d.values[0], i0=ic)
    elif d.kind == "cq":
        ckt.CQ(*args, list(zip(d.values[::2], d.values[1::2])), v0=ic)
    elif d.kind == "d":
        ckt.D(*args, **p, q0=ic)
    elif d.kind == "k":
        ckt.K(d.name, d.refs, np.reshape(d.values, (len(d.refs), len(d.refs))))
    elif d.kind == "xf":
        ckt.XF(d.name, list(zip(d.nodes[::2], d.nodes[1::2], d.values)))
    else:
        raise AssertionError(d.kind)


def linear_expression(const, vterms, iterms):
    """{output: coefficient} of constant + sum of g v(a, b) + sum of g i(element)"""
    out = {}
    for (a, b), g in vterms:
        for n, s in ((a, g), (b, -g)):
            if n != "0":
                out[f"v({n})"] = out.get(f"v({n})", 0.) + s
    for ref, g in iterms:
        out[ref + ".i"] = out.get(ref + ".i", 0.) + g
    if const:
        out["1"] = const
    return out


def controlled(ckt, d, block_name):
    """One E / F / G / H card on the core API; block_name(card name): the core block of a LAPLACE / INTEG / SLEW card"""
    add = ckt.E if d.kind in ("e", "h") else ckt.G
    nodes = d.nodes[:2]
    if d.form == "":
        if d.kind in ("e", "g"):
            add(d.name, *nodes, (d.nodes[2], d.nodes[3], d.values[0]))
        else:
            (ckt.H if d.kind == "h" else ckt.F)(d.name, *nodes, d.refs[0], d.values[0])
        return
    if d.form == "linear":
        add(d.name, *nodes, linear_expression(*linear_terms(d)) or {"1": 0.})
        return
    block, p = block_name(d.name), dict(d.params)
    if d.form == "laplace":
        ckt.TF(block, control_input(d), *laplace_parts(d))
    elif d.form == "integ":
        ckt.Integrator(block, control_input(d), d.values[0], x0=p.get("ic", 0.), lower=p.get("lo", -np.inf),
                       upper=p.get("hi", np.inf))
    elif d.form == "slew":
        ckt.RateLimiter(block, control_input(d), d.values[0], d.values[1], y0=p.get("ic", 0.))
    else:
        raise AssertionError(d.form)
    add(d.name, *nodes, {block + ".y0": 1.})


class CardStamper:
    """The core elements of a deck's cards: ``circuit``; ``gates``, the schedule with the start values of the sensed
    switches; ``triggers`` of the sensed switches (gate, probe, high, low); ``laws``: {source name: core law} of the
    time-varying sources (for the tabulation report)."""

    def __init__(self, deck, steady, stop):
        self.circuit = P.Circuit(deck.title)
        self.gates, self.triggers, self.laws = dict(deck.gates), [], {}
        self._steady, self._stop, self._names = steady, stop, Names(deck)
        self._sensed = {d.name: self._names.new("__gate_" + d.name) for d in deck.elements
                        if d.form in ("voltage", "current")}
        self._written = {b for d in deck.elements if d.kind == "a" for b in bits_written(d)}

    def add(self, d):
        """one card; what the core declaration refuses (pwlsim.validate) is an ElaborationError at its position"""
        ckt = self.circuit
        try:
            if d.kind in ("v", "i"):
                self._source(d)
            elif d.kind in ("e", "f", "g", "h"):
                controlled(ckt, d, self._names.block)
            elif d.kind == "a":
                add_to(ckt, d, self._names.new, self._names.block)
            elif d.kind in ("s", "w"):
                self._switch(d)
            else:
                passive(ckt, d)
        except P.InputError as err:
            raise ElaborationError(d.pos, str(err)) from None

    def _source(self, d):
        value = law(d, self._steady, self._stop)
        if not isinstance(value, (int, float)):
            if not self._steady:
                value.source_card = (d.form, d.values, d.params)
            self.laws[d.name] = value
        getattr(self.circuit, d.kind.upper())(d.name, *d.nodes, value)

    def _switch(self, d):
        p = dict(d.params)
        gate = d.refs[0] if d.form == "gate" else self._sensed[d.name]
        self.circuit.SW(d.name, *d.nodes[:2], p["ron"], p["roff"], gate=gate)
        if gate not in self._written:
            self.gates.setdefault(gate, 0 if d.form == "gate" else int(p.get("init", 0)))
        if d.form != "gate":
            if d.kind == "w":
                probe = [(d.refs[0] + ".i", 1.)]
                th, half = p.get("it", 0.), p.get("ih", 0.)
            else:
                probe = [(f"v({d.nodes[2]})", 1.), (f"v({d.nodes[3]})", -1.)]
                th, half = p.get("vt", 0.), p.get("vh", 0.)
            self.triggers.append((gate, probe, th + half, th - half))


def build(deck, steady=False, stop=None, skip=()):
    """CardStamper with the cards of a flattened deck, those of the kinds in ``skip`` left out"""
    out = CardStamper(deck, steady, stop)
    for d in deck.elements:
        if d.kind not in skip:
            out.add(d)
    return out


def to_circuit(deck):
    """Return a directly runnable native Circuit (sources, controlled sources, LAPLACE / INTEG blocks
    included). Gate timing is in deck.period / deck.gates; sensed switches need simulator(deck)."""
    for d in deck.elements:
        if d.form in ("voltage", "current"):
            raise ElaborationError(d.pos, f"{d.name}: the switch control requires simulator(deck)")
    steady = bool(deck.analysis and deck.analysis.kind == "steady")
    return build(deck, steady, _stop(deck)).circuit


def period_of(deck):
    if deck.period is not None:
        return deck.period
    if deck.analysis and deck.analysis.kind == "tran":
        return deck.analysis.values[0]
    raise ElaborationError(deck.pos, "expected .period or .tran for the time scale")


def _stop(deck):
    a = deck.analysis
    return a.values[0] if a and a.kind == "tran" else None


def initial_gates(sim, triggers):
    """{gate: value} of the sensed switches at t = 0 that agree with their hysteresis, read from a short public
    transient that starts there"""
    start, seen = {}, set()
    while True:
        trial = sim.transient(sim.T * 1e-5, t0=0., nsamp=1, **start)
        gates = dict(zip(sorted(sim.gates), map(int, trial.gv0)))
        updated = dict(gates)
        for gate, probe, high, low in triggers:
            value = trial.value(probe)
            if value > high:
                updated[gate] = 1
            elif value < low:
                updated[gate] = 0
        if updated == gates:
            return {gate: gates[gate] for gate, *_ in triggers}
        key = tuple(updated.values())
        if key in seen:
            raise P.ConsistencyError("sensed switches have no consistent initial gate state")
        seen.add(key)
        start = dict(gv0=updated)


def simulator(deck, **options):
    """One core Simulator for the deck (any source law, controlled source, block, scheduled or sensed switch).
    Sensed switches start from the gate state consistent with their hysteresis at t = 0.  ``options`` are the
    Simulator's arguments, ``precision=`` among them (else PWLSIM_PRECISION, else InputError)."""
    steady = bool(deck.analysis and deck.analysis.kind == "steady")
    period = period_of(deck)
    built = build(deck, steady, _stop(deck))
    sim = P.Simulator(built.circuit, period, built.gates, **options)
    for gate, probe, high, low in built.triggers:
        sim.add_trigger(gate + ":rise", probe, gate, 1, direction=1, const=-high)
        sim.add_trigger(gate + ":fall", probe, gate, 0, direction=-1, const=-low)
    sim.netlist_laws = built.laws
    if built.triggers:
        sensed = initial_gates(sim, built.triggers)
        if any(sim.gates[gate] != value for gate, value in sensed.items()):
            sim.set_timing(period, sim.gates | sensed)
    return sim
