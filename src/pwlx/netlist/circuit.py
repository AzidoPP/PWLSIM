"""Map flattened devices onto public Circuit calls and gate triggers (everything on the core API).

Sources are exact core laws (generator states, sources.law), controlled sources are the core's Circuit.E / G /
F / H, LAPLACE, INTEG and SLEW cards are Circuit.TF / Circuit.Integrator / Circuit.RateLimiter blocks read by a core
E / G. Sensed switches
are two directed triggers on one gate. One Simulator runs the whole analysis: no per-interval rebuild.
"""
import numpy as np
import pwlsim as P

from .discrete import add_to, bits_written
from .initial import start_interval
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


def _voltage(a, b, gain, out):
    for n, s in ((a, gain), (b, -gain)):
        if n != "0":
            key = f"v({n})"
            out[key] = out.get(key, 0.) + s


def controlled(ckt, d, names):
    """One E / F / G / H card on the core API. Returns the block names it created."""
    add = ckt.E if d.kind in ("e", "h") else ckt.G
    nodes = d.nodes[:2]
    if d.form == "":
        if d.kind in ("e", "g"):
            add(d.name, *nodes, (d.nodes[2], d.nodes[3], d.values[0]))
        else:
            (ckt.H if d.kind == "h" else ckt.F)(d.name, *nodes, d.refs[0], d.values[0])
        return ()
    if d.form == "linear":
        const, vterms, iterms = linear_terms(d)
        control = {}
        for (a, b), g in vterms:
            _voltage(a, b, g, control)
        for ref, g in iterms:
            control[ref + ".i"] = control.get(ref + ".i", 0.) + g
        if const:
            control["1"] = const
        add(d.name, *nodes, control or {"1": 0.})
        return ()
    block = names.block(d.name)
    if d.form == "laplace":
        num, den = laplace_parts(d)
        ckt.TF(block, control_input(d), num, den)
    elif d.form == "integ":
        p = dict(d.params)
        ckt.Integrator(block, control_input(d), d.values[0], x0=p.get("ic", 0.), lower=p.get("lo", -np.inf),
                       upper=p.get("hi", np.inf))
    elif d.form == "slew":
        ckt.RateLimiter(block, control_input(d), d.values[0], d.values[1], y0=dict(d.params).get("ic", 0.))
    else:
        raise AssertionError(d.form)
    add(d.name, *nodes, {block + ".y0": 1.})
    return (block,)


def check_cards(deck):
    """the cards whose values the core declarations judge (passives, switches, diodes, A cards) through those
    declarations (pwlsim.validate), each refusal an ElaborationError at the card's position; sources and controlled
    sources are judged by their laws when the deck is built"""
    ckt, names = P.Circuit(deck.title), Names(deck)
    gates, triggers, laws = dict(deck.gates), [], {}
    gate_names = {d.name: names.new("__gate_" + d.name) for d in deck.elements if d.form in ("voltage", "current")}
    written = {b for d in deck.elements if d.kind == "a" for b in bits_written(d)}
    for d in deck.elements:
        if d.kind in ("v", "i", "e", "f", "g", "h"):
            continue
        try:
            _add_card(ckt, d, names, gates, gate_names, written, triggers, laws, False, None)
        except P.InputError as err:
            raise ElaborationError(d.pos, str(err)) from None


def build(deck, steady=False, stop=None):
    """(Circuit, gates, triggers, laws) of a flattened deck; laws: {source name: core law} of the
    time-varying sources (for the tabulation report)."""
    ckt = P.Circuit(deck.title)
    names = Names(deck)
    gates = dict(deck.gates)
    triggers, laws = [], {}
    gate_names = {d.name: names.new("__gate_" + d.name) for d in deck.elements
                  if d.form in ("voltage", "current")}
    written = {b for d in deck.elements if d.kind == "a" for b in bits_written(d)}
    for d in deck.elements:
        try:
            _add_card(ckt, d, names, gates, gate_names, written, triggers, laws, steady, stop)
        except P.InputError as err:
            # the core declaration refuses a value of the card: the refusal carries the card's position
            raise ElaborationError(d.pos, str(err)) from None
    return ckt, gates, triggers, laws


def _add_card(ckt, d, names, gates, gate_names, written, triggers, laws, steady, stop):
    """the core elements of one flattened card (build)"""
    if d.kind in ("v", "i"):
        value = law(d, steady, stop)
        if not isinstance(value, (int, float)):
            if not steady:
                value.source_card = (d.form, d.values, d.params)
            laws[d.name] = value
        getattr(ckt, d.kind.upper())(d.name, *d.nodes, value)
    elif d.kind in ("e", "f", "g", "h"):
        controlled(ckt, d, names)
    elif d.kind == "a":
        add_to(ckt, d, names.new, names.block)
    elif d.kind in ("s", "w"):
        p = dict(d.params)
        gate = d.refs[0] if d.form == "gate" else gate_names[d.name]
        ckt.SW(d.name, *d.nodes[:2], p["ron"], p["roff"], gate=gate)
        if gate not in written:
            gates.setdefault(gate, 0 if d.form == "gate" else int(p.get("init", 0)))
        if d.form != "gate":
            if d.kind == "w":
                probe = [(d.refs[0] + ".i", 1.)]
                th, half = p.get("it", 0.), p.get("ih", 0.)
            else:
                probe = [(f"v({d.nodes[2]})", 1.), (f"v({d.nodes[3]})", -1.)]
                th, half = p.get("vt", 0.), p.get("vh", 0.)
            triggers.append((gate, probe, th + half, th - half))
    else:
        passive(ckt, d)


def to_circuit(deck):
    """Return a directly runnable native Circuit (sources, controlled sources, LAPLACE / INTEG blocks
    included). Gate timing is in deck.period / deck.gates; sensed switches need simulator(deck)."""
    for d in deck.elements:
        if d.form in ("voltage", "current"):
            raise ElaborationError(d.pos, f"{d.name}: the switch control requires simulator(deck)")
    steady = bool(deck.analysis and deck.analysis.kind == "steady")
    return build(deck, steady, _stop(deck))[0]


def period_of(deck):
    if deck.period is not None:
        return deck.period
    if deck.analysis and deck.analysis.kind == "tran":
        return deck.analysis.values[0]
    raise ElaborationError(deck.pos, "expected .period or .tran for the time scale")


def _stop(deck):
    a = deck.analysis
    return a.values[0] if a and a.kind == "tran" else None


def simulator(deck, **options):
    """One core Simulator for the deck (any source law, controlled source, block, scheduled or sensed switch).
    Sensed switches start from the gate state consistent with their hysteresis at t = 0.  ``options`` are the
    Simulator's arguments, ``precision=`` among them (else PWLSIM_PRECISION, else InputError)."""
    steady = bool(deck.analysis and deck.analysis.kind == "steady")
    period = period_of(deck)
    ckt, gates, triggers, laws = build(deck, steady, _stop(deck))
    sim = P.Simulator(ckt, period, gates, **options)
    for gate, probe, high, low in triggers:
        sim.add_trigger(gate + ":rise", probe, gate, 1, direction=1, const=-high)
        sim.add_trigger(gate + ":fall", probe, gate, 0, direction=-1, const=-low)
    sim.netlist_laws = laws
    if triggers:
        _, start, _ = start_interval(sim, None, triggers, 0., period, None, {})
        if "gv0" in start:
            sensed = {gate: start["gv0"][gate] for gate, *_ in triggers}
            sim.set_timing(period, sim.gates | sensed)
    return sim
