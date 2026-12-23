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

from .discrete import block_law, clock_law, function_of, pid_linear

_RIN, _ROUT = 1e15, 1e-9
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
    from .discrete import reset_law
    out = {}
    for d in layer.devices:
        if function_of(d) == "reset" and layer.instants(d) is not None:
            out[reset_law(d)[0]] = _TACQ * layer.instants(d)[0] / 40. / 1e-6
    return out


class Context:
    """the bit nodes of one deck and the SIMPLIS cards of its A cards (cards: simplis._Cards)"""

    def __init__(self, layer, cards, num, gate_spans, r_min, r_max, pop=False):
        """num(value) formats a number; gate_spans(bit): on-intervals and period of a schedule gate; r_min / r_max:
        floor of a switch's on-resistance and ceiling of its off-resistance; pop: the deck is a periodic operating
        point (no start at t = 0)"""
        self.layer, self.cards, self.num, self.gate_spans, self.pop = layer, cards, num, gate_spans, pop
        self.r_min, self.r_max = r_min, r_max
        self._bit = {}
        self._models = {}
        self._const = {}
        self.block_states = {}     # element -> state nodes of its LAPLACE / INTEG realisation (filled by the writer)
        self._resets = []

    # ------------------------------------------------------------------ nodes and primitives
    def bit(self, b):
        """0 / 1 V node of a bit"""
        if b not in self._bit:
            self._bit[b] = self.cards.fresh()
            if self.layer.function(b) is None:
                self._schedule(b)
        return self._bit[b]

    def const(self, value):
        if value not in self._const:
            n = self.cards.fresh()
            self.cards.add(self.cards.dev("V", f"const{len(self._const)}"), n, 0, "DC", self.num(value))
            self._const[value] = n
        return self._const[value]

    def model(self, kind, delay=0., hyst=1e-3, extra=()):
        key = (kind, delay, hyst, extra)
        if key not in self._models:
            name = self.cards.models.allocate(f"M_{kind}_{len(self._models)}")
            fields = [] if kind == "COMP" else ["TH=0.5"]
            fields += ["HYSTWD=" + self.num(hyst), "VOL=0", "VOH=1", "RIN=" + self.num(_RIN), "ROUT=" + self.num(_ROUT)]
            if kind not in ("COMP", "INV"):
                fields.append("LOGIC=POS")
            fields += list(extra)
            if delay:
                fields.append("DELAY=" + self.num(delay))
            self.cards.add(".MODEL", name, kind, *fields)
            self._models[key] = name
        return self._models[key]

    def gate(self, stem, kind, ins, out=None, delay=0., ic=0, extra=(), outputs=1):
        out = out if out is not None else self.cards.fresh()
        outs = [out] + [self.cards.fresh() for _ in range(outputs - 1)]
        self.cards.add(self.cards.dev("!D", stem), *outs, 0, *ins, self.model(kind, delay, extra=extra),
                       f"IC={int(ic)}")
        return out

    def comparator(self, stem, plus, minus, hyst, delay=0., out=None, init=0):
        out = out if out is not None else self.cards.fresh()
        self.cards.add(self.cards.dev("!D", stem), out, 0, plus, minus, self.model("COMP", delay, hyst), f"IC={init}")
        return out

    def shifted(self, stem, plus, minus, offset):
        """node at v(plus, minus) - offset (E source and a DC source in series)"""
        mid = self.cards.fresh()
        self.cards.add(self.cards.dev("E", stem), mid, 0, plus, minus, "1")
        if not offset:
            return mid
        out = self.cards.fresh()
        self.cards.add(self.cards.dev("V", stem), out, mid, "DC", self.num(-offset))
        return out

    def chain(self, stem, terms, const=0.):
        """node at sum c v(node) + const (E sources in series to ground)"""
        terms = [(c, n) for c, n in terms if c]
        top = self.cards.fresh()
        x = top
        for k, (c, n) in enumerate(terms):
            y = self.cards.fresh() if (k < len(terms) - 1 or const) else 0
            self.cards.add(self.cards.dev("E", stem), x, y, n, 0, self.num(c))
            x = y
        if const or not terms:
            self.cards.add(self.cards.dev("V", stem), x, 0, "DC", self.num(const))
        return top

    def timer(self, stem, enable, duration):
        """node rising when the bit node 'enable' has been high for 'duration': a ramp capacitor of 'duration' farad
        fed by G = 1 S from the enable node (1 V / duration), shorted through 1e-6 ohm (time constant 1e-6 duration)
        while enable is low, and a COMP at 1 V"""
        ramp = self.cards.fresh()
        self.cards.add(self.cards.dev("C", stem), ramp, 0, self.num(duration), "IC=0")
        self.cards.add(self.cards.dev("G", stem), 0, ramp, enable, 0, "1")
        model = self.cards.models.allocate(f"M_reset_{stem}")
        self.cards.add(".MODEL", model, "VCSW", "RON=1e-6", "ROFF=1e15", "TH=0.5",
                       "HYSTWD=1e-3", "LOGIC=NEG")
        self.cards.add(self.cards.dev("S", stem), ramp, 0, enable, 0, model, "IC=CLOSE")
        return self.comparator(stem + "_end", ramp, self.const(1.), 1e-9)

    def inertial(self, stem, x, delay, out, init=0):
        """out follows x once x has differed from it for 'delay' (an inertial delay, exact)"""
        m = self.gate(stem + "_m", "XOR", [x, out])
        end = self.timer(stem, m, delay)
        self.gate(stem, "CLK_TFF", [self.const(1.), end], out=out, ic=init, extra=("TRIG_COND=0_TO_1",), outputs=2)

    def _schedule(self, b):
        spans, period = self.gate_spans(b)
        n = self._bit[b]
        if isinstance(spans, int):
            self.cards.add(self.cards.dev("V", "gate_" + b), n, 0, "DC", str(spans))
            return
        x = n
        for k, (a, e) in enumerate(spans):
            y = self.cards.fresh() if k < len(spans) - 1 else 0
            self.cards.add(self.cards.dev("V", "gate_" + b), x, y, "PUL", "V1=0", "V2=1", "FREQ=" + self.num(1 / period),
                           "DRATIO=" + self.num((e - a) / period), "DELAY=" + self.num(a), "OFF_UNTIL_DELAY=NO")
            x = y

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

    def output(self, d, stem, kind, ins, ic=0, extra=(), outputs=1):
        """the card's bit from a primitive with the card's DELAY (transport) or INERTIAL delay"""
        p = dict(d.params)
        delay = p.get("delay", 0.)
        if int(p.get("inertial", 0)):
            raw = self.gate(stem + "_raw", kind, ins, extra=extra, outputs=outputs)
            self.inertial(stem, raw, delay, self.bit(d.name), ic)
        else:
            self.gate(stem, kind, ins, out=self.bit(d.name), delay=delay, ic=ic, extra=extra, outputs=outputs)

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
            node, ramp = self.cards.fresh(), self.cards.fresh()
            w = 2 * _START * period
            levels = (0, 1) if after else (1, 0)
            self.cards.add(self.cards.dev("V", "start_" + d.name), ramp, 0, "PWL", "NSEG=2",
                           "X0=0", f"Y0={levels[0]}", "X1=" + self.num(w / 2), "Y1=0.5", "X2=" + self.num(w),
                           f"Y2={levels[1]}")
            self.gate(d.name + "_start", "AND2" if after else "OR2", [node, ramp], out=self.bit(d.name), ic=before)
        self.cards.add(self.cards.dev("V", "clk_" + d.name), node, 0, "PUL", "V1=0", "V2=1",
                       "FREQ=" + self.num(1 / period), "DRATIO=" + self.num(high / period),
                       "DELAY=" + self.num(phase), "OFF_UNTIL_DELAY=NO")

    def _comp(self, d):
        p = dict(d.params)
        vt, vh = p.get("vt", 0.), p.get("vh", 0.)
        x = self.shifted(d.name, self.cards.node(d.nodes[0]), self.cards.node(d.nodes[1]), vt)
        self.comparator(d.name, x, 0, 2 * vh if vh else 1e-9 * max(1., abs(vt)), p.get("delay", 0.),
                        out=self.bit(d.name), init=int(p.get("init", 0)))

    def _icomp(self, d, dev):
        p = dict(d.params)
        it, ih = p.get("it", 0.), p.get("ih", 0.)
        sensed = self.cards.fresh()
        self.cards.add(self.cards.dev("H", "sense_" + d.name), sensed, 0, dev[d.refs[0]], "1")
        x = self.shifted(d.name, sensed, 0, it)
        self.comparator(d.name, x, 0, 2 * ih if ih else 1e-9 * max(1., abs(it)), p.get("delay", 0.),
                        out=self.bit(d.name), init=int(p.get("init", 0)))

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
        cond = "TRIG_COND=" + ("1_TO_0" if int(p.get("edge", 1)) == 2 else "0_TO_1")
        self.gate(d.name, _FLOPS[f], data + [self.bit(d.refs[0])], out=self.bit(d.name), delay=p.get("delay", 0.),
                  ic=int(p.get("init", 0)), extra=(cond,), outputs=2)

    def _counter(self, d):
        p = dict(d.params)
        n, down, init = int(d.values[0]), int(p.get("down", 0)), int(p.get("init", 0))
        cond = "TRIG_COND=" + ("1_TO_0" if int(p.get("edge", 1)) == 2 else "0_TO_1")
        clk = self.bit(d.refs[0])
        q = [self.bit(f"{d.name}.b{k}") for k in range(n)]
        lows = [self.gate(f"{d.name}_n{k}", "INV", [q[k]]) for k in range(n - 1)] if down else q
        for k in range(n):
            if k == 0:
                t = self.const(1.)
            elif k == 1:
                t = lows[0]
            else:
                t = self.gate(f"{d.name}_t{k}", f"AND{k}", lows[:k])
            self.gate(f"{d.name}_b{k}", "CLK_TFF", [t, clk], out=q[k], ic=(init >> k) & 1, extra=(cond,), outputs=2)

    def _oneshot(self, d):
        p = dict(d.params)
        cond = "TRIG_COND=" + ("1_TO_0" if int(p.get("edge", 1)) == 2 else "0_TO_1")
        q = self.bit(d.name)
        nq = self.gate(d.name + "_nq", "INV", [q])
        a = self.gate(d.name + "_a", "CLK_TFF", [nq, self.bit(d.refs[0])], extra=(cond,), outputs=2)
        end = self.timer(d.name, q, d.values[0])
        b = self.gate(d.name + "_b", "CLK_TFF", [self.const(1.), end], extra=("TRIG_COND=0_TO_1",), outputs=2)
        self.gate(d.name, "XOR", [a, b], out=q)

    def _lsrc(self, d, nm):
        p = dict(d.params)
        vol, voh = d.values[:2]
        pos, neg = (self.cards.node(n) for n in d.nodes[:2])
        rout = p.get("rout", 0.)
        mid = self.cards.fresh() if rout else neg
        level = self.chain(d.name, [(voh - vol, self.bit(d.refs[0]))], vol)
        self.cards.add(nm, pos, mid, level, 0, "1")
        if rout:
            self.cards.add(self.cards.dev("R", "lsrc_" + d.name), mid, neg, self.num(rout))

    def switch(self, d, nm):
        """a switch gated by a bit: VCSW on the bit node"""
        p = dict(d.params)
        ron = max(p["ron"], self.r_min)
        roff = min(p["roff"], self.r_max)
        model = self.cards.models.allocate("M_bit_" + d.name)
        self.cards.add(".MODEL", model, "VCSW", "RON=" + self.num(ron), "ROFF=" + self.num(roff), "TH=0.5",
                       "HYSTWD=1e-3", "LOGIC=POS")
        self.cards.add(nm, *(self.cards.node(n) for n in d.nodes[:2]), self.bit(d.refs[0]), 0, model, "IC=OPEN")

    def _sampled(self, d):
        from pwlsim.discrete import BLK_LINEAR, BLK_QUANT
        law = block_law(d)
        period, phases = self.layer.instants(d)
        delay = float(dict(d.params).get("delay", 0.))
        w = _TACQ * period
        u_node = self.shifted(d.name + "_u", self.cards.node(d.nodes[0]), self.cards.node(d.nodes[1]), 0.)
        regs = [self.cards.fresh() for _ in law["regs"]]
        if law["btype"] == BLK_LINEAR:
            F, f0 = law["F"], law["f0"]
        elif law["btype"] == BLK_QUANT:
            F, f0 = None, None
        else:
            Fr, Fu = pid_linear(law["params"])
            import numpy as np
            F, f0 = np.hstack([Fr, Fu]), np.zeros(3)
        if F is None:
            step, off, kmin, kmax, flo, code = law["params"]
            levels = []
            for j in range(int(kmin) + 1, int(kmax) + 1):
                theta = off + (j if flo else j - .5) * step
                x = self.shifted(f"{d.name}_q{j}", u_node, 0, theta)
                levels.append(self.comparator(f"{d.name}_q{j}", x, 0, 1e-9 * step))
            gain = 1. if code else step
            targets = [self.chain(d.name + "_t", [(gain, n) for n in levels], kmin if code else off + step * kmin)]
        else:
            targets = [self.chain(f"{d.name}_t{i}", list(zip(F[i], regs + [u_node])), f0[i]) for i in range(len(regs))]
        acq = self._windows(d.name + "_acq", [(t, t + w) for t in phases], period)
        upd = self._windows(d.name + "_upd", [(t + w + delay, t + 2 * w + delay) for t in phases], period)
        model = self.cards.models.allocate("M_track_" + d.name)
        self.cards.add(".MODEL", model, "VCSW", "RON=1e-6", "ROFF=1e15", "TH=0.5", "HYSTWD=1e-3",
                       "LOGIC=POS")
        for k, (x, target, r0) in enumerate(zip(regs, targets, law["r0"])):
            m = self.cards.fresh()
            self.cards.add(self.cards.dev("C", f"{d.name}_m{k}"), m, 0, self.num(w / 40e-6), "IC=" + self.num(r0))
            self.cards.add(self.cards.dev("S", f"{d.name}_m{k}"), target, m, acq, 0, model, "IC=OPEN")
            mb = self.chain(f"{d.name}_mb{k}", [(1., m)])
            self.cards.add(self.cards.dev("C", f"{d.name}_r{k}"), x, 0, self.num(w / 40e-6), "IC=" + self.num(r0))
            self.cards.add(self.cards.dev("S", f"{d.name}_r{k}"), mb, x, upd, 0, model, "IC=OPEN")
        self.cards.add(self.cards.dev("E", "dac_" + d.name), self.cards.node(d.nodes[2]), 0, regs[law["outputs"][0]], 0,
                       "1")

    def resets(self):
        """the switches of the RESET cards onto their block states"""
        from .discrete import reset_law
        for d in self._resets:
            element, state, value, _ = reset_law(d)
            period, phases = self.layer.instants(d)
            w = _TACQ * period
            win = self._windows(d.name + "_rst", [((t - w) % period, (t - w) % period + w) for t in phases], period)
            model = self.cards.models.allocate("M_reset_" + d.name)
            self.cards.add(".MODEL", model, "VCSW", "RON=1e-6", "ROFF=1e15", "TH=0.5", "HYSTWD=1e-3", "LOGIC=POS")
            self.cards.add(self.cards.dev("S", "rst_" + d.name), self.const(value), self.block_states[element][state],
                           win, 0, model, "IC=OPEN")

    def _windows(self, stem, spans, period):
        """0 / 1 V node high on the spans (mod period): PUL sources in series"""
        top = self.cards.fresh()
        x = top
        for k, (a, b) in enumerate(spans):
            y = self.cards.fresh() if k < len(spans) - 1 else 0
            self.cards.add(self.cards.dev("V", stem), x, y, "PUL", "V1=0", "V2=1", "FREQ=" + self.num(1 / period),
                           "DRATIO=" + self.num((b - a) / period), "DELAY=" + self.num(math.fmod(a, period) % period),
                           "OFF_UNTIL_DELAY=NO")
            x = y
        return top
