"""SIMPLIS form of the A cards (the core discrete layer), used by write_simplis.

Bits are 0 / 1 V nodes driven by the classic SIMPLIS logic primitives (!D, SIMPLIS Reference Manual 3.2 'Simple
Logic Gates', 4.2 'Simple Logic Device Models': VOL 0, VOH 1, threshold 0.5 V, ROUT 1e-9 ohm, RIN 1e15 ohm).  Their
DELAY model parameter is a transport delay and may be zero (Reference 12.2: classic digital parts model transport
delay); HYSTWD must be positive, so a comparator without hysteresis gets HYSTWD = 1e-9 x max(1, |VT|) (a threshold
shift of 5e-10 of that scale).  The advanced digital parts and the discrete filters are library subcircuits that
only the SIMetrix netlist preprocessor resolves (Reference 7.9), so a standalone deck builds their behaviour from
primitives.

| card | SIMPLIS form |
|---|---|
| CLOCK | PUL source 0 / 1 V (OFF_UNTIL_DELAY=NO: periodic in its phase, as the clock law); in a transient a clock with an edge at t = 0 (the engine's start-inclusive edge) drives its bit through AND2 (rise) / OR2 (fall) with a start ramp, so the bit holds its level before 0 until 1e-9 x period and the devices on it see the start edge then (a POP has no start: the PUL source alone) |
| COMP | COMP primitive on v(inp, inn) - VT (E source), HYSTWD = 2 VH, DELAY |
| ICOMP | COMP primitive on an H source of the element current |
| AND OR NAND NOR (2..9 inputs), XOR (2), NOT | AND<k> OR<k> NAND<k> NOR<k> XOR INV; BUF: AND2 of the input with itself; XNOR: XOR and INV; XOR of more inputs: a chain |
| INERTIAL=1 | built: a ramp timer (a 1 S G source charges a capacitor of the delay in farad while input and output differ, a 1e-6 ohm switch resets it) and a COMP at 1 V toggle a CLK_TFF output: exact, the ramp is linear |
| MUX | INV, two AND2, OR2 |
| LATCH | SRFF (S = R = 1 holds) behind INV / AND2 that let the dominant input win |
| DFF JKFF TFF SRFF | CLK_DFF CLK_JKFF CLK_TFF CLK_SRFF (TRIG_COND from EDGE) |
| COUNTER | CLK_TFF per bit, T_k = AND of the lower bits (up) or of their complements (down) |
| ONESHOT | built: CLK_TFF toggled by accepted trigger edges (T = not q), CLK_TFF toggled by a ramp timer of the width, q = their XOR |
| LSRC | E source vol + (voh - vol) v(bit) behind ROUT |
| RESET | a 1e-6 ohm VCSW from a DC source of VALUE onto the state capacitor of the LAPLACE / INTEG realisation, closed during [t_k - T_ACQ, t_k] before each active clock edge t_k; that capacitor is T_ACQ / 40 / 1e-6 farad (its G / F feeds scaled alike, the same ODE), so the switch's time constant is T_ACQ / 40 and the state is VALUE at t_k; an edge at t = 0 is the state's initial condition |
| ZOH DTF QUANT ADC PID | built after the SIMPLIS discrete filters (Reference 12.2): at a sampling instant t_k a master capacitor acquires the next value F [r; u] + f0 (an E-source chain) for T_ACQ through a 1e-6 ohm switch (time constant T_ACQ / 40), then the register capacitor copies it (through an E buffer) during [t_k + T_ACQ + DELAY, t_k + 2 T_ACQ + DELAY]; T_ACQ = 1e-7 x clock period.  As in the SIMPLIS filters, the clock edge starts the acquisition and the output follows after it: the sample is the input at the end of the window (an error of T_ACQ u') and SIMPLIS forces a computation delay of at least T_ACQ (its filters have no zero-delay output), here 1e-7 of the period.  QUANT / ADC: one COMP per level (HYSTWD 1e-9 x step) summed by E sources; PID: its linear law |

Not representable (the writer refuses with the reason): asynchronous set / reset of flip-flops (the classic clocked
flip-flops have none); EDGE=3; RETRIGGER=1; a counter modulus other than 2^n or more than 9 bits; gates of more than
9 inputs; a PID with output limits (no exact clamp); a quantizer without both limits or with more than 64 levels; a
sampled block clocked by a bit that is not a CLOCK card; a sampled block whose computation delay is a clock
period or more; a RESET clocked by a bit that is not a CLOCK card.
"""
import math

import numpy as np

from pwlx.simplis.cards import hysteresis_width

from .discrete import block_law, clock_law, function_of, pid_linear, reset_law
from .syntax import ExportError
from .timing import gate_intervals

_BIT = dict(VOL=0, VOH=1, RIN=1e15, ROUT=1e-9)
_EDGE = {1: "0_TO_1", 2: "1_TO_0"}
_FLOPS = {"dff": "CLK_DFF", "jkff": "CLK_JKFF", "tff": "CLK_TFF", "srff": "CLK_SRFF"}
_TACQ = 1e-7
_START = 1e-9           # the start edge of a clock that has one at t = 0, in clock periods


def refusal(d, layer):
    """the reason SIMPLIS cannot represent the A card d, or None"""
    from pwlsim.discrete import BLK_PID, BLK_QUANT
    f, p = function_of(d), dict(d.params)
    if f in _FLOPS and len(d.refs) > 1 + {"dff": 1, "jkff": 2, "tff": 1, "srff": 2}[f]:
        return "asynchronous set / reset: the classic clocked flip-flops have none"
    if f in tuple(_FLOPS) + ("counter", "oneshot") and int(p.get("edge", 1)) == 3:
        return "EDGE=3: TRIG_COND is one edge"
    if f == "oneshot" and int(p.get("retrigger", 0)):
        return "RETRIGGER=1: the timer of the one-shot is not restarted"
    if f == "counter":
        n = int(d.values[0])
        if n > 9 or int(p.get("modulus", 2 ** n)) != 2 ** n:
            return "a counter modulus other than 2^n or more than 9 bits (CLK_TFF chain with AND<k> enables)"
    if f in ("and", "or", "nand", "nor") and len(d.refs) > 9:
        return "more than 9 inputs (AND<k> .. NOR<k> have k <= 9)"
    if f == "reset" and layer.instants(d) is None:
        return "the reset instants come from a CLOCK card law (the switch windows are PUL sources)"
    if f in ("zoh", "dtf", "quant", "adc", "pid"):
        if layer.instants(d) is None:
            return "the sampling instants come from a CLOCK card law (the acquisition windows are PUL sources)"
        if float(p.get("delay", 0.)) >= layer.instants(d)[0]:
            return ("a computation delay of a clock period or more: the output stage would copy a master register the "
                    "next sample has overwritten (the engine carries the samples in flight on pipeline stages)")
        law = block_law(d)
        if law["btype"] == BLK_PID and (math.isfinite(law["params"][4]) or math.isfinite(law["params"][5])):
            return "a PID with output limits: SIMPLIS has no exact clamp law"
        if law["btype"] == BLK_QUANT:
            _, _, kmin, kmax, _, _ = law["params"]
            if kmax - kmin > 64:
                return "a quantizer without both limits or with more than 64 levels (one COMP per level)"
    return None


def reset_capacitance(layer):
    """{element: farad of its state capacitors} for the blocks a RESET card sets (time constant T_ACQ / 40 behind the
    1e-6 ohm reset switch)"""
    out = {}
    for d in layer.devices:
        if function_of(d) == "reset" and layer.instants(d) is not None:
            out[reset_law(d)[0]] = _TACQ * layer.instants(d)[0] / 40. / 1e-6
    return out


class Context:
    """the bit nodes of one deck and the SIMPLIS cards of its A cards, added to the DeckBuilder b"""

    def __init__(self, layer, b, deck, T, pop=False):
        """deck, T: the source of the schedule gates and their period; pop: the deck is a periodic operating point
        (no start at t = 0)"""
        self.layer, self.b, self.pop = layer, b, pop
        self.gates = gate_intervals(deck.gates, T) if deck.period else deck.gates
        self.deck, self.T = deck, T
        self._bit = {}
        self.block_states = {}     # element -> state nodes of its LAPLACE / INTEG realisation (filled by the writer)
        self._resets = []

    # ------------------------------------------------------------------ nodes and primitives
    def bit(self, name):
        """0 / 1 V node of a bit"""
        if name not in self._bit:
            self._bit[name] = self.b.internal("bit_" + name)
            if self.layer.function(name) is None:
                self._schedule(name)
        return self._bit[name]

    def model(self, kind, delay, **params):
        """a logic device model with 0 / 1 V output; no DELAY card field without a delay"""
        return self.b.model(kind, kind, **params, **_BIT, **({"DELAY": delay} if delay else {}))

    def gate(self, stem, kind, ins, out=None, delay=0., ic=0, trigger=None, outputs=1):
        b = self.b
        outs = [b.internal(stem) if out is None else out] + [b.internal(stem) for _ in range(outputs - 1)]
        extra = {} if kind == "INV" else dict(LOGIC="POS")
        if trigger is not None:
            extra["TRIG_COND"] = _EDGE[trigger]
        b.add(b.dev("!D", stem), *outs, 0, *ins, self.model(kind, delay, TH=0.5, HYSTWD=1e-3, **extra), IC=int(ic))
        return outs[0]

    def comparator(self, stem, plus, minus, hyst, delay=0., out=None, init=0):
        b = self.b
        out = b.internal(stem) if out is None else out
        b.add(b.dev("!D", stem), out, 0, plus, minus, self.model("COMP", delay, HYSTWD=hyst), IC=init)
        return out

    def shifted(self, stem, plus, minus, offset):
        """node at v(plus, minus) - offset (E source and a DC source in series)"""
        b, mid = self.b, self.b.internal(stem)
        b.add(b.dev("E", stem), mid, 0, plus, minus, 1)
        if not offset:
            return mid
        out = b.internal(stem)
        b.add(b.dev("V", stem), out, mid, "DC", -offset)
        return out

    def chain(self, stem, terms, const=0.):
        """node at sum c v(node) + const (E sources in series to ground)"""
        b, terms = self.b, [(c, n) for c, n in terms if c]
        top = x = b.internal(stem)
        for k, (c, n) in enumerate(terms):
            y = b.internal(stem) if (k < len(terms) - 1 or const) else 0
            b.add(b.dev("E", stem), x, y, n, 0, float(c))
            x = y
        if const or not terms:
            b.add(b.dev("V", stem), x, 0, "DC", float(const))
        return top

    def contact(self, stem, plus, minus, control, logic="POS", ic="OPEN"):
        """a 1e-6 ohm switch (open 1e15 ohm) closed while the bit node `control` is high (logic NEG: low)"""
        b = self.b
        b.add(b.dev("S", stem), plus, minus, control, 0, b.switch_model("contact", 1e-6, 1e15, 0.5, 1e-3, logic), IC=ic)

    def timer(self, stem, enable, duration):
        """node rising when the bit node 'enable' has been high for 'duration': a ramp capacitor of 'duration' farad
        fed by G = 1 S from the enable node (1 V / duration), shorted through 1e-6 ohm (time constant 1e-6 duration)
        while enable is low, and a COMP at 1 V"""
        b, ramp = self.b, self.b.internal(stem)
        b.add(b.dev("C", stem), ramp, 0, duration, IC=0)
        b.add(b.dev("G", stem), 0, ramp, enable, 0, 1)
        self.contact(stem, ramp, 0, enable, logic="NEG", ic="CLOSE")
        return self.comparator(stem + "_end", ramp, b.reference(1.), 1e-9)

    def inertial(self, stem, x, delay, out, init=0):
        """out follows x once x has differed from it for 'delay' (an inertial delay, exact)"""
        m = self.gate(stem + "_m", "XOR", [x, out])
        end = self.timer(stem, m, delay)
        self.gate(stem, "CLK_TFF", [self.b.reference(1.), end], out=out, ic=init, trigger=1, outputs=2)

    def _schedule(self, name):
        if name not in self.gates:
            raise ExportError(self.deck.pos, f"bit {name!r} is read by an A card but neither written by one nor a "
                                             "scheduled gate")
        spans, node = self.gates[name], self._bit[name]
        if isinstance(spans, int):
            self.b.add(self.b.dev("V", "gate_" + name), node, 0, "DC", spans)
        else:
            self.b.windows("gate_" + name, node, [(t0, t1 - t0) for t0, t1 in spans], self.T, 1.)

    # ------------------------------------------------------------------ cards
    def card(self, d, dev, nm):
        """the cards of one A device (dev: deck name -> SIMPLIS device name, nm: the device's own name)"""
        f = function_of(d)
        if f == "icomp":
            return self._icomp(d, dev)
        if f == "lsrc":
            return self._lsrc(d, nm)
        if f == "reset":
            return self._resets.append(d)      # written by resets(), once the block has named its states
        getattr(self, "_" + ("gate" if f in ("and", "or", "nand", "nor", "xor", "xnor", "not", "buf") else
                             "flop" if f in _FLOPS else "sampled" if f in ("zoh", "dtf", "quant", "adc", "pid")
                             else f))(d)

    def output(self, d, stem, kind, ins, ic=0):
        """the card's bit from a primitive with the card's DELAY (transport) or INERTIAL delay"""
        p = dict(d.params)
        delay = p.get("delay", 0.)
        if int(p.get("inertial", 0)):
            self.inertial(stem, self.gate(stem + "_raw", kind, ins), delay, self.bit(d.name), ic)
        else:
            self.gate(stem, kind, ins, out=self.bit(d.name), delay=delay, ic=ic)

    def _clock(self, d):
        period, offset, high = clock_law(d)
        phase = math.fmod(offset, period) % period
        node = self.bit(d.name)
        # an edge at t = 0 (the engine's start-inclusive edge: the level just before 0 differs from the level at
        # 0): SIMPLIS settles its logic at t = 0 without an edge, so the bit holds the level before 0 until a start
        # ramp crosses the logic threshold at _START x period (AND2 with the ramp for a rise, OR2 with its
        # complement for a fall) and the devices on the bit see that edge
        eps = 1e-12 * period                            # the clock-edge simultaneity
        x = (period - phase) % period                   # the clock's phase at t = 0
        if x > period - eps:
            x = 0.
        after = int(x < high - eps)
        before = int((x if x > eps else period) <= high + eps)
        # a POP holds an aperiodic source (the start ramp) at its value at POP entry (Reference Manual 10.3) and
        # its cycle has no start: the clock alone is the periodic law there
        if before != after and not self.pop:
            node, ramp = self.b.internal("clk_" + d.name), self.b.internal("start_" + d.name)
            w = _START * period
            self.b.pwl_source(self.b.dev("V", "start_" + d.name), ramp, 0, [(0., 1 - after), (w, 0.5), (2 * w, after)])
            self.gate(d.name + "_start", "AND2" if after else "OR2", [node, ramp], out=self.bit(d.name), ic=before)
        self.b.windows("clk_" + d.name, node, [(phase, high)], period, 1.)

    def _comp(self, d):
        p = dict(d.params)
        self._compare(d, self.b.node(d.nodes[0]), self.b.node(d.nodes[1]), p.get("vt", 0.), p.get("vh", 0.))

    def _icomp(self, d, dev):
        p = dict(d.params)
        sensed = self.b.internal("sense_" + d.name)
        self.b.add(self.b.dev("H", "sense_" + d.name), sensed, 0, dev[d.refs[0]], 1)
        self._compare(d, sensed, 0, p.get("it", 0.), p.get("ih", 0.))

    def _compare(self, d, plus, minus, threshold, half):
        p = dict(d.params)
        x = self.shifted(d.name, plus, minus, threshold)
        self.comparator(d.name, x, 0, hysteresis_width(2 * half, threshold), p.get("delay", 0.), out=self.bit(d.name),
                        init=int(p.get("init", 0)))

    def _gate(self, d):
        f = function_of(d)
        ins = [self.bit(b) for b in d.refs]
        if f == "buf":
            return self.output(d, d.name, "AND2", ins * 2)
        if f == "not":
            return self.output(d, d.name, "INV", ins)
        if f in ("xor", "xnor"):
            x = ins[0]
            for k, y in enumerate(ins[1:-1]):
                x = self.gate(f"{d.name}_x{k}", "XOR", [x, y])
            if f == "xnor":
                x = self.gate(d.name + "_x", "XOR", [x, ins[-1]])
                return self.output(d, d.name, "INV", [x])
            return self.output(d, d.name, "XOR", [x, ins[-1]])
        if len(ins) == 1:
            return self.output(d, d.name, "AND2" if f in ("and", "or") else "NAND2", ins * 2)
        return self.output(d, d.name, f.upper() + str(len(ins)), ins)

    def _mux(self, d):
        s, a, b = (self.bit(x) for x in d.refs)
        ns = self.gate(d.name + "_ns", "INV", [s])
        return self.output(d, d.name, "OR2", [self.gate(d.name + "_a", "AND2", [ns, a]),
                                              self.gate(d.name + "_b", "AND2", [s, b])])

    def _latch(self, d):
        p = dict(d.params)
        s, r = (self.bit(x) for x in d.refs)
        if int(p.get("dominant", 0)):
            r = self.gate(d.name + "_r", "AND2", [r, self.gate(d.name + "_ns", "INV", [s])])
        else:
            s = self.gate(d.name + "_s", "AND2", [s, self.gate(d.name + "_nr", "INV", [r])])
        self.gate(d.name, "SRFF", [s, r], out=self.bit(d.name), delay=p.get("delay", 0.), ic=int(p.get("init", 0)),
                  outputs=2)

    def _flop(self, d):
        f, p = function_of(d), dict(d.params)
        data = [self.bit(x) for x in d.refs[1:]]
        self.gate(d.name, _FLOPS[f], data + [self.bit(d.refs[0])], out=self.bit(d.name), delay=p.get("delay", 0.),
                  ic=int(p.get("init", 0)), trigger=int(p.get("edge", 1)), outputs=2)

    def _counter(self, d):
        p = dict(d.params)
        n, down, init = int(d.values[0]), int(p.get("down", 0)), int(p.get("init", 0))
        clk = self.bit(d.refs[0])
        q = [self.bit(f"{d.name}.b{k}") for k in range(n)]
        lows = [self.gate(f"{d.name}_n{k}", "INV", [q[k]]) for k in range(n - 1)] if down else q
        for k in range(n):
            if k == 0:
                t = self.b.reference(1.)
            elif k == 1:
                t = lows[0]
            else:
                t = self.gate(f"{d.name}_t{k}", f"AND{k}", lows[:k])
            self.gate(f"{d.name}_b{k}", "CLK_TFF", [t, clk], out=q[k], ic=(init >> k) & 1, trigger=int(p.get("edge", 1)),
                      outputs=2)

    def _oneshot(self, d):
        q = self.bit(d.name)
        nq = self.gate(d.name + "_nq", "INV", [q])
        a = self.gate(d.name + "_a", "CLK_TFF", [nq, self.bit(d.refs[0])], trigger=int(dict(d.params).get("edge", 1)),
                      outputs=2)
        end = self.timer(d.name, q, d.values[0])
        b = self.gate(d.name + "_b", "CLK_TFF", [self.b.reference(1.), end], trigger=1, outputs=2)
        self.gate(d.name, "XOR", [a, b], out=q)

    def _lsrc(self, d, nm):
        b, rout = self.b, dict(d.params).get("rout", 0.)
        vol, voh = d.values[:2]
        pos, neg = (b.node(n) for n in d.nodes[:2])
        mid = b.internal("lsrc_" + d.name) if rout else neg
        level = self.chain(d.name, [(voh - vol, self.bit(d.refs[0]))], vol)
        b.add(nm, pos, mid, level, 0, 1)
        if rout:
            b.add(b.dev("R", "lsrc_" + d.name), mid, neg, rout)

    def switch(self, d, nm):
        """a switch gated by a bit: VCSW on the bit node"""
        b, p = self.b, dict(d.params)
        model = b.switch_model("bit_" + d.name, *b.bounded(p["ron"], p["roff"]), 0.5, 1e-3)
        b.add(nm, *(b.node(n) for n in d.nodes[:2]), self.bit(d.refs[0]), 0, model, IC="OPEN")

    def _sampled(self, d):
        from pwlsim.discrete import BLK_LINEAR, BLK_QUANT
        b, law = self.b, block_law(d)
        period, phases = self.layer.instants(d)
        delay = float(dict(d.params).get("delay", 0.))
        w = _TACQ * period
        u_node = self.shifted(d.name + "_u", b.node(d.nodes[0]), b.node(d.nodes[1]), 0.)
        regs = [b.internal(f"{d.name}_{r}") for r in law["regs"]]
        if law["btype"] == BLK_QUANT:
            step, off, kmin, kmax, flo, code = law["params"]
            levels = []
            for j in range(int(kmin) + 1, int(kmax) + 1):
                theta = off + (j if flo else j - .5) * step
                x = self.shifted(f"{d.name}_q{j}", u_node, 0, theta)
                levels.append(self.comparator(f"{d.name}_q{j}", x, 0, 1e-9 * step))
            gain = 1. if code else step
            targets = [self.chain(d.name + "_t", [(gain, n) for n in levels], kmin if code else off + step * kmin)]
        else:
            if law["btype"] == BLK_LINEAR:
                F, f0 = law["F"], law["f0"]
            else:
                F, f0 = np.hstack(pid_linear(law["params"])), np.zeros(3)
            targets = [self.chain(f"{d.name}_t{i}", list(zip(F[i], regs + [u_node])), f0[i]) for i in range(len(regs))]
        acq = self._windows(d.name + "_acq", phases, w, period)
        upd = self._windows(d.name + "_upd", [t + w + delay for t in phases], w, period)
        for k, (x, target, r0) in enumerate(zip(regs, targets, law["r0"])):
            m = b.internal(f"{d.name}_m{k}")
            b.add(b.dev("C", f"{d.name}_m{k}"), m, 0, w / 40e-6, IC=float(r0))
            self.contact(f"{d.name}_m{k}", target, m, acq)
            mb = self.chain(f"{d.name}_mb{k}", [(1., m)])
            b.add(b.dev("C", f"{d.name}_r{k}"), x, 0, w / 40e-6, IC=float(r0))
            self.contact(f"{d.name}_r{k}", mb, x, upd)
        b.add(b.dev("E", "dac_" + d.name), b.node(d.nodes[2]), 0, regs[law["outputs"][0]], 0, 1)

    def resets(self):
        """the switches of the RESET cards onto their block states"""
        for d in self._resets:
            element, state, value, _ = reset_law(d)
            period, phases = self.layer.instants(d)
            w = _TACQ * period
            self.contact("rst_" + d.name, self.b.reference(value), self.block_states[element][state],
                         self._windows(d.name + "_rst", [t - w for t in phases], w, period))

    def _windows(self, stem, starts, width, period):
        """0 / 1 V node high for `width` from each start (mod period)"""
        node = self.b.internal(stem)
        self.b.windows(stem, node, [(t, width) for t in starts], period, 1.)
        return node
