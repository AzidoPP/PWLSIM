"""A cards: clocks, comparators, the logic network, logic sources and sampled blocks of the core discrete layer.

Card form (fields in this order: nodes, bits, element, values, groups, then KEY=value parameters):

    Aname CLOCK period [offset [duty]]                      bit 'aname'
    Aname COMP inp inn [VT= VH= INIT= DELAY=]               bit: 1 after v(inp, inn) rises through VT + VH
    Aname ICOMP element [IT= IH= INIT= DELAY=]              bit on the element's current (any element)
    Aname AND|OR|NAND|NOR|XOR|XNOR bit... [DELAY= INERTIAL=]
    Aname NOT|BUF bit [DELAY= INERTIAL=]   Aname MUX select in0 in1 [DELAY= INERTIAL=]
    Aname LATCH set reset [DOMINANT= INIT= DELAY=]          DOMINANT=1: set dominates (default reset)
    Aname DFF clk d [set reset]   JKFF clk j k [set reset]   TFF clk t [set reset]   SRFF clk s r [set reset]
                                  [EDGE= INIT= DELAY=]      EDGE 1 rise / 2 fall / 3 both
    Aname COUNTER clk nbits [MODULUS= DOWN= EDGE= INIT=]    bits 'aname.b0' (LSB) ..
    Aname ONESHOT trigger width [EDGE= RETRIGGER=]
    Aname LSRC p n bit vol voh [ROUT=]                      v(p, n) = voh / vol behind ROUT
    Aname ZOH inp inn out clk [EDGE= DELAY= Y0=]            v(out) = the held sample of v(inp, inn)
    Aname DTF inp inn out clk (num) (den) [EDGE= DELAY= Y0=]    H(z) in descending powers of z
    Aname QUANT inp inn out clk step [LO= HI= OFFSET= FLOOR= EDGE= DELAY= Y0=]
    Aname ADC inp inn out clk nbits lo hi [CODE= EDGE= DELAY=]
    Aname PID inp inn out clk ts kp ki kd [LO= HI= AW= KT= FORM= EDGE= DELAY= Y0= I0=]
                                  AW 0 none / 1 clamp / 2 track, FORM 0 backward / 1 forward / 2 tustin
    Aname RESET clk element [VALUE= STATE= EDGE=]          state STATE of the LAPLACE / INTEG / SLEW block of an E /
                                                            F / G / H card set to VALUE at each active edge of clk

The bit a card writes is the card's name; a sampled block's output node is driven by a voltage source equal to its
output register.  Bits read by a card are gates of the schedule, of sensed switches or bits of other cards.
"""
import math

import numpy as np

from .syntax import ElaborationError, NetlistSyntaxError

_GATE_OPS = ("and", "or", "nand", "nor", "xor", "xnor")
SAMPLED = ("zoh", "dtf", "quant", "adc", "pid")
_SAMPLED_PARAMS = ("edge", "delay", "y0")

# function: (nodes, (fewest, most bits), elements, (fewest, most values), groups, parameters)
FUNCTIONS = {
    "clock": (0, (0, 0), 0, (1, 3), 0, ()),
    "comp": (2, (0, 0), 0, (0, 0), 0, ("vt", "vh", "init", "delay")),
    "icomp": (0, (0, 0), 1, (0, 0), 0, ("it", "ih", "init", "delay")),
    **{op: (0, (1, None), 0, (0, 0), 0, ("delay", "inertial")) for op in _GATE_OPS},
    "not": (0, (1, 1), 0, (0, 0), 0, ("delay", "inertial")),
    "buf": (0, (1, 1), 0, (0, 0), 0, ("delay", "inertial")),
    "mux": (0, (3, 3), 0, (0, 0), 0, ("delay", "inertial")),
    "latch": (0, (2, 2), 0, (0, 0), 0, ("dominant", "init", "delay")),
    "dff": (0, (2, 4), 0, (0, 0), 0, ("edge", "init", "delay")),
    "jkff": (0, (3, 5), 0, (0, 0), 0, ("edge", "init", "delay")),
    "tff": (0, (2, 4), 0, (0, 0), 0, ("edge", "init", "delay")),
    "srff": (0, (3, 5), 0, (0, 0), 0, ("edge", "init", "delay")),
    "counter": (0, (1, 1), 0, (1, 1), 0, ("modulus", "down", "edge", "init")),
    "oneshot": (0, (1, 1), 0, (1, 1), 0, ("edge", "retrigger")),
    "lsrc": (2, (1, 1), 0, (2, 2), 0, ("rout",)),
    "zoh": (3, (1, 1), 0, (0, 0), 0, _SAMPLED_PARAMS),
    "dtf": (3, (1, 1), 0, (0, 0), 2, _SAMPLED_PARAMS),
    "quant": (3, (1, 1), 0, (1, 1), 0, ("lo", "hi", "offset", "floor") + _SAMPLED_PARAMS),
    "adc": (3, (1, 1), 0, (3, 3), 0, ("code", "edge", "delay")),
    "pid": (3, (1, 1), 0, (4, 4), 0, ("lo", "hi", "aw", "kt", "form", "i0") + _SAMPLED_PARAMS),
    "reset": (0, (1, 1), 1, (0, 0), 0, ("value", "state", "edge")),
}
FLOP_DATA = {"dff": 1, "jkff": 2, "tff": 1, "srff": 2}          # data inputs after the clock
_EDGE = {1: "rise", 2: "fall", 3: "both"}


def parse_card(c, pos, name, element_type, field, group, bindings):
    """the syntax Element of one A card (cursor c after the card name)"""
    func = c.name("A-card function")
    if func not in FUNCTIONS:
        raise NetlistSyntaxError(pos, f"unsupported A-card function {func!r} (functions: {', '.join(FUNCTIONS)})")
    n_nodes, (b_lo, b_hi), n_elem, (v_lo, v_hi), n_groups, _ = FUNCTIONS[func]
    nodes = tuple(c.name("node") for _ in range(n_nodes))
    bits = []
    limit = b_hi if b_hi is not None else math.inf
    while len(bits) < limit and not c.done and not c.assignment() and not c.is_("("):
        if len(bits) >= b_lo and (v_lo or n_elem):          # values or an element follow the fixed bits
            break
        bits.append(c.name("bit"))
    if len(bits) < b_lo:
        raise NetlistSyntaxError(pos, f"{func.upper()} expects at least {b_lo} bit(s)")
    refs = tuple(bits) + tuple(c.name("element") for _ in range(n_elem))
    values = []
    while len(values) < v_hi and not c.done and not c.assignment() and not c.is_("("):
        values.append(field(c))
    if len(values) < v_lo:
        raise NetlistSyntaxError(pos, f"{func.upper()} expects {v_lo} value(s)")
    groups = [group(c) for _ in range(n_groups)]
    if n_groups:
        values = [*values, *groups[0], *groups[1]]
    params = bindings(c)
    form = f"{func}:{len(groups[0])}" if n_groups else func
    return element_type(pos, "a", name, nodes, tuple(values), refs, form, params)


def function_of(d):
    return d.form.split(":")[0]


def edge_of(d):
    """active clock edge of an A card: 1 rise, 2 fall, 3 both"""
    return int(dict(d.params).get("edge", 1))


def on_both_edges(d):
    """whether a flip-flop, counter or one-shot is triggered by both edges of its clock"""
    return function_of(d) in (*FLOP_DATA, "counter", "oneshot") and edge_of(d) == 3


def check_parameters(c, name):
    allowed = FUNCTIONS[function_of(c)][5]
    for b in c.params:
        if b.name not in allowed:
            raise ElaborationError(b.pos, f"{name}: unknown {function_of(c).upper()} parameter {b.name!r}")


def bits_written(d):
    """the bits an A device writes (its name; a counter its bits name.b0 ..; logic sources and sampled blocks none)"""
    f = function_of(d)
    if f == "counter":
        return tuple(f"{d.name}.b{k}" for k in range(int(d.values[0])))
    return () if f in ("lsrc", "reset") or f in SAMPLED else (d.name,)


def bits_read(d):
    """the bits an A device reads (its refs without the element of ICOMP / RESET)"""
    return d.refs[:len(d.refs) - FUNCTIONS[function_of(d)][2]]


def reset_law(d):
    """(element, state index, value, edge code) of a RESET card"""
    p = dict(d.params)
    return d.refs[1], int(p.get("state", 0)), float(p.get("value", 0.)), edge_of(d)


def topology(d):
    """(current pairs [(a, b, voltage-defined)], sensing pairs) of an A device for the topology check"""
    f = function_of(d)
    if f == "comp":
        return [], [d.nodes[:2]]
    if f == "lsrc":
        return [(d.nodes[0], d.nodes[1], dict(d.params).get("rout", 0.) == 0.)], []
    if f in SAMPLED:
        return [(d.nodes[2], "0", True)], [d.nodes[:2]]
    return [], []


def add_to(ckt, d, new_name, block_name=lambda element: "__blk_" + element):
    """the core elements of one flattened A device on a pwlsim.Circuit (block_name: the core block of a LAPLACE /
    INTEG card)"""
    f = function_of(d)
    p = dict(d.params)
    v = list(d.values)

    def flag(key, default=0):
        return int(p.get(key, default))

    def delay():
        return float(p.get("delay", 0.))
    if f == "clock":
        ckt.Clock(d.name, v[0], v[1] if len(v) > 1 else 0.0, v[2] if len(v) > 2 else 0.5)
    elif f == "comp":
        vt, vh = p.get("vt", 0.), p.get("vh", 0.)
        expr = {k: s for k, s in ((f"v({d.nodes[0]})", 1.), (f"v({d.nodes[1]})", -1.)) if k != "v(0)"}
        expr["1"] = -vt
        ckt.Comparator(d.name, expr, hysteresis=2. * vh, init=flag("init"), delay=delay())
    elif f == "icomp":
        it, ih = p.get("it", 0.), p.get("ih", 0.)
        ckt.Comparator(d.name, {d.refs[0] + ".i": 1., "1": -it}, hysteresis=2. * ih, init=flag("init"),
                       delay=delay())
    elif f in _GATE_OPS or f in ("not", "buf", "mux"):
        ckt.Logic(d.name, f, list(d.refs), delay=delay(), inertial=bool(flag("inertial")))
    elif f == "latch":
        ckt.Latch(d.name, d.refs[0], d.refs[1], dominant="set" if flag("dominant") else "reset", init=flag("init"),
                  delay=delay())
    elif f in FLOP_DATA:
        k = FLOP_DATA[f]
        data = d.refs[1:1 + k]
        extra = d.refs[1 + k:]
        kw = dict(zip({"dff": ("d",), "jkff": ("j", "k"), "tff": ("t",), "srff": ("s", "r")}[f], data))
        ckt.FlipFlop(d.name, f[:-2] if f != "dff" else "d", d.refs[0], set=extra[0] if len(extra) > 0 else None,
                     reset=extra[1] if len(extra) > 1 else None, edge=_EDGE[edge_of(d)], init=flag("init"),
                     delay=delay(), **kw)
    elif f == "counter":
        ckt.Counter(d.name, d.refs[0], int(v[0]), modulus=int(p["modulus"]) if "modulus" in p else None,
                    down=bool(flag("down")), edge=_EDGE[edge_of(d)], init=flag("init"))
    elif f == "oneshot":
        ckt.OneShot(d.name, d.refs[0], v[0], edge=_EDGE[edge_of(d)], retrigger=bool(flag("retrigger")))
    elif f == "lsrc":
        ckt.LogicSource(d.name, d.nodes[0], d.nodes[1], d.refs[0], v[0], v[1], rout=p.get("rout", 0.))
    elif f == "reset":
        element, state, value, edge = reset_law(d)
        ckt.Reset(d.name, block_name(element), d.refs[0], value=value, state=state, edge=_EDGE[edge])
    elif f in SAMPLED:
        inp = {k: s for k, s in ((f"v({d.nodes[0]})", 1.), (f"v({d.nodes[1]})", -1.)) if k != "v(0)"} or {"1": 0.}
        kw = dict(edge=_EDGE[edge_of(d)], delay=delay())
        if f == "zoh":
            ckt.ZOH(d.name, inp, d.refs[0], y0=p.get("y0", 0.), **kw)
        elif f == "dtf":
            m = int(d.form.split(":")[1])
            ckt.DiscreteTF(d.name, inp, v[:m], v[m:], d.refs[0], y0=p.get("y0", 0.), **kw)
        elif f == "quant":
            ckt.Quantizer(d.name, inp, d.refs[0], v[0], lower=p.get("lo", -math.inf), upper=p.get("hi", math.inf),
                          offset=p.get("offset", 0.), rounding="floor" if flag("floor") else "round",
                          y0=p.get("y0", 0.), **kw)
        elif f == "adc":
            ckt.ADC(d.name, inp, d.refs[0], int(v[0]), v[1], v[2], output="code" if flag("code", 1) else "value",
                    **kw)
        else:
            ckt.DiscretePID(d.name, inp, d.refs[0], v[0], v[1], v[2], v[3], lower=p.get("lo", -math.inf),
                            upper=p.get("hi", math.inf), antiwindup=("none", "clamp", "track")[flag("aw", 1)],
                            kt=p.get("kt"), integrator=("backward", "forward", "tustin")[flag("form")],
                            i0=p.get("i0", 0.), y0=p.get("y0", 0.), **kw)
        ckt.E(new_name("__dac_" + d.name), d.nodes[2], "0", {d.name + ".y0": 1.})
    else:
        raise AssertionError(f)


def canonical_fields(d, quoted, number, values):
    """the fields of an A device after '.element A name' (canonical text)"""
    f = function_of(d)
    out = [f.upper(), *(quoted(n) for n in d.nodes), *(quoted(r) for r in d.refs)]
    v = list(d.values)
    if f == "dtf":
        m = int(d.form.split(":")[1])
        out += ["(" + values(v[:m]) + ")", "(" + values(v[m:]) + ")"]
    elif v:
        out.append(values(v))
    out += [f"{k.upper()}={number(x)}" for k, x in d.params]
    return out


# ------------------------------------------------------------------------------------------------------------------
# the discrete layer as the tool writers see it
# ------------------------------------------------------------------------------------------------------------------
def clock_law(d):
    """(period, offset, high time) of a CLOCK card"""
    v = list(d.values)
    period = v[0]
    return period, v[1] if len(v) > 1 else 0., (v[2] if len(v) > 2 else .5) * period


def block_law(d):
    """the core register law of a sampled card (the engine's own declaration, output delay left out):
    dict(btype, F, f0, r0, regs, outputs, params) of pwlsim.discrete (BLK_LINEAR: r+ = F [r; u] + f0;
    BLK_QUANT: params (step, offset, kmin, kmax, floor, code); BLK_PID: params of pid_step)"""
    from dataclasses import replace
    import pwlsim as P
    plain = replace(d, params=tuple((k, v) for k, v in d.params if k != "delay"))
    ckt = P.Circuit("block law")
    add_to(ckt, plain, lambda stem: stem)
    p = next(e for e in ckt.discrete if e.kind == "SMP").p
    return dict(btype=p["btype"], F=np.array(p["F"], float), f0=np.array(p["f0"], float),
                r0=np.array(p["r0"], float), regs=list(p["regs"]), outputs=list(p["outputs"]),
                params=tuple(p["params"]))


def pid_linear(params):
    """(Fr, Fu) of a discrete PID without output limits (its law is then linear in [I, e_prev, y] and e)"""
    from pwlsim.discrete import pid_step
    _, Fr, Fu = pid_step(params, np.zeros(3), 0.)
    return Fr, Fu


class Layer:
    """the A cards of a flat deck for a tool writer: the device writing each bit, clock laws, the sampling
    instants of each sampled block and the bits that drive analog elements (gate switches, logic sources)"""

    def __init__(self, deck):
        self.deck = deck
        self.devices = [d for d in deck.elements if d.kind == "a"]
        self.writer = {}
        for d in self.devices:
            for b in bits_written(d):
                self.writer[b] = d
        self.clocks = {d.name: clock_law(d) for d in self.devices if function_of(d) == "clock"}
        self.gated = {d.name: d.refs[0] for d in deck.elements
                      if d.kind == "s" and d.form == "gate" and d.refs[0] in self.writer}

    def __bool__(self):
        return bool(self.devices)

    def function(self, bit):
        d = self.writer.get(bit)
        return function_of(d) if d is not None else None

    def instants(self, d):
        """(period, sorted phases in [0, period)) of the active edges of a sampled block's clock, or None when the
        clock is not a CLOCK card"""
        clock = d.refs[0]
        if clock not in self.clocks:
            return None
        period, offset, high = self.clocks[clock]
        edge = edge_of(d)
        times = ([offset] if edge & 1 else []) + ([offset + high] if edge & 2 else [])
        return period, sorted(math.fmod(t, period) % period for t in times)

    def without_instants(self, d):
        """whether d is a sampled block or a RESET whose clock is not a CLOCK card (no instants known in advance)"""
        return function_of(d) in (*SAMPLED, "reset") and self.instants(d) is None

    def outlasts_clock(self, d):
        """whether the computation delay of a sampled block is a clock period or more (samples in flight)"""
        return function_of(d) in SAMPLED and float(dict(d.params).get("delay", 0.)) >= self.instants(d)[0]

    def sampled(self):
        return [d for d in self.devices if function_of(d) in SAMPLED]

    def resets(self):
        """{element name: RESET card} of the deck"""
        return {reset_law(d)[0]: d for d in self.devices if function_of(d) == "reset"}

    def starts_with_reset(self, d):
        """whether a RESET card's clock has an active edge at t = 0 (the engine's start-inclusive instant: the block
        state starts at VALUE)"""
        inst = self.instants(d)
        return inst is not None and 0. in inst[1]

    def initial_states(self):
        """{(element, state): value} of the block states a RESET at t = 0 sets"""
        out = {}
        for element, d in self.resets().items():
            if self.starts_with_reset(d):
                _, state, value, _ = reset_law(d)
                out[(element, state)] = value
        return out


def check_export(deck, tool, refusal):
    """ExportError naming the first A card (or bit-gated switch) the tool has no form for; refusal(d, layer) gives
    the reason or None.  The core mode blocks (INTEG with LO / HI, SLEW) have a form in every writer for a transient
    or periodic run; an AC deck with one (no small-signal law, as the engine's .ac) and a RESET of one (the writers'
    RESET forms set the state of a linear realisation) are refused.  Returns the deck's Layer."""
    from .sources import mode_block
    from .syntax import ExportError
    blocks = {d.name: d for d in deck.elements if d.kind in ("e", "f", "g", "h") and mode_block(d)}
    if blocks and deck.analysis is not None and deck.analysis.kind == "ac":
        d = next(iter(blocks.values()))
        raise ExportError(d.pos, f"{d.name}: the {mode_block(d)} card ({d.form.upper()}) has no small-signal law "
                                 f"(no {tool} AC form)")
    layer = Layer(deck)
    for d in layer.devices:
        if function_of(d) == "reset" and reset_law(d)[0] in blocks:
            raise ExportError(d.pos, f"{d.name}: RESET card not representable in {tool}: its target is the "
                                     f"{mode_block(blocks[reset_law(d)[0]])} {reset_law(d)[0]} (a core mode block)")
        why = refusal(d, layer)
        if why:
            raise ExportError(d.pos, f"{d.name}: {function_of(d).upper()} card not representable in {tool}: {why}")
    return layer
