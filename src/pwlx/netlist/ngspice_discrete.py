"""ngspice form of the A cards (the core discrete layer), used by write_ngspice.

Bits are XSPICE digital nodes (ngspice 46 manual 8.4) wherever a logic code model reads or writes them, and 0 / 1 V
analog nodes wherever an analog element reads them; adc_bridge (threshold 0.5 V) and dac_bridge (0 / 1 V) convert
between the two.  A zero delay of the core is written as the delay `tiny` = clock_edge_fraction x period / 8
(XSPICE delays are at least 1e-12 s): the xval ladder halves clock_edge_fraction per level, so this error is
measured with every other refinement.

| card | ngspice form |
|---|---|
| CLOCK | 0 / 1 V PWL with r= (each edge a ramp of clock_edge_fraction x period centred on it) |
| COMP, ICOMP | an E (COMP) / H (ICOMP) source of gain G on the input and a SW with G VT, G VH (G IT, G IH) charging a 1 V memory node: the switch's own step limit places the crossing within 1e-9 x max(1, threshold, hysteresis) (Context._memory); DELAY: transport d_buffer |
| AND OR NAND NOR XOR XNOR NOT BUF, MUX without delay | a 0 / 1 V B-source of the inputs' 0 / 1 V nodes (switches at its inputs' instant: an XSPICE gate adds at least 1e-12 s, a gap that, between complementary switches, interrupts an inductor current) |
| AND OR NAND NOR XOR XNOR NOT BUF with DELAY | d_and d_or d_nand d_nor d_xor d_xnor d_inverter d_buffer (inertial_delay as INERTIAL) |
| MUX with DELAY | d_genlut and a d_buffer carrying DELAY / INERTIAL (d_lut has no inertial_delay) |
| LATCH | d_srlatch fed by a d_genlut that lets the dominant input win (d_srlatch gives UNKNOWN for S = R = 1) |
| DFF JKFF TFF | d_dff d_jkff d_tff; asynchronous set / reset through a d_genlut (reset dominates); EDGE=2: d_inverter on the clock |
| SRFF | d_jkff with J = S and not R, K = R and not S (d_srff gives UNKNOWN for S = R = 1, the core holds) |
| COUNTER | one d_dff per bit, the next count from one d_genlut |
| ONESHOT | d_dff (D = 1) reset by its own output after a transport d_buffer of the width |
| LSRC | B-source vol + (voh - vol) v(bit) behind ROUT |
| RESET | an aswitch tracker (log law, open 1e15 ohm) from a DC source of VALUE onto the state node of the LAPLACE / INTEG realisation (1 nF state capacitors, their currents scaled alike: the same ODE), closed during [t_k - w, t_k] before each active clock edge t_k (w = 4 clock_edge_fraction x clock period, time constant w / 40): the state is VALUE at t_k; an edge at t = 0 is the state's initial condition |
| ZOH DTF QUANT ADC PID | built: the XSPICE z^-1 (real_delay) and real_gain models work on real nodes and ngspice has no analog-to-real bridge, so each register is a pair of 1 nF analog trackers behind XSPICE analog switches (aswitch, log law, open 1e15 ohm: hold time constant 1e6 s): a master acquires the next value F [r; u] + f0 of a B-source (QUANT / ADC: floor(), PID: its limits and anti-windup as expressions) during [t_k, t_k + w], a slave copies it (through an E buffer) during [t_k + 2 w + DELAY, t_k + 3 w + DELAY] (the gap keeps the ramped windows apart), w = 4 clock_edge_fraction x clock period, time constant w / 40; the ngspice SW model stalls the step control on these fast windows, the smooth aswitch does not |

Not representable (the writer refuses with the reason): EDGE=3 (both edges) of flip-flops, counters and one-shots;
RETRIGGER=1; a counter of more than 8 bits; a sampled block or a RESET clocked by a bit that is not a CLOCK card; a
sampled block whose computation delay is a clock period or more.
"""
import math

from .canonical import number
from .discrete import block_law, clock_law, function_of
from .ngspice import _gate_wave

_GATES = {"and": "d_and", "or": "d_or", "nand": "d_nand", "nor": "d_nor", "xor": "d_xor", "xnor": "d_xnor",
          "not": "d_inverter", "buf": "d_buffer"}
_FLOPS = ("dff", "jkff", "tff", "srff")
RESET_CAP = 1e-9        # state capacitance of a block a RESET sets (the tracker's r_on is its time constant / RESET_CAP)
SWITCH_MARGIN = 0.05    # V: the constant of ngspice's switch step limit (SWtrunc: 0.75 x distance + 0.05 V)
COMP_RESOLUTION = 1e-9  # comparator crossing placed within this fraction of max(1, |threshold|, hysteresis) (_memory)


def refusal(d, layer):
    """the reason ngspice cannot represent the A card d, or None"""
    f, p = function_of(d), dict(d.params)
    if f in _FLOPS + ("counter", "oneshot") and int(p.get("edge", 1)) == 3:
        return "EDGE=3: XSPICE flip-flops trigger on one clock edge"
    if f == "oneshot" and int(p.get("retrigger", 0)):
        return "RETRIGGER=1: the one-shot is a d_dff reset by its delayed output, which cannot restart"
    if f == "counter" and int(d.values[0]) > 8:
        return "more than 8 bits: the next count is one d_genlut table of 2^n entries per bit"
    if f == "reset" and layer.instants(d) is None:
        return "the reset instants come from a CLOCK card law (the tracker windows are PWL sources)"
    if f in ("zoh", "dtf", "quant", "adc", "pid") and layer.instants(d) is None:
        return "the sampling instants come from a CLOCK card law (the acquisition windows are PWL sources)"
    if f in ("zoh", "dtf", "quant", "adc", "pid") and float(p.get("delay", 0.)) >= layer.instants(d)[0]:
        return ("a computation delay of a clock period or more: the slave window would copy a master register the "
                "next sample has overwritten (the engine carries the samples in flight on pipeline stages)")
    return None


def _table(n_in, outputs):
    """d_genlut / d_lut table string: one group of 2^n_in characters per output, input 0 the LSB"""
    return "".join("".join("1" if out(idx) else "0" for idx in range(2 ** n_in)) for out in outputs)


class Context:
    """the digital / analog nodes of the bits of one deck and the lines of its A cards"""

    def __init__(self, layer, dev_ids, node_ids, node, current, gate_law, period, edge_fraction):
        """current(element): the voltage source whose current is the element's; gate_law(bit): the 0 / 1 V PWL
        law of a schedule gate"""
        self.layer, self.dev_ids, self.node_ids, self.node = layer, dev_ids, node_ids, node
        self.current, self.gate_law = current, gate_law
        self.ef = edge_fraction
        clock_periods = [c[0] for c in layer.clocks.values()]
        self.period = min(clock_periods + [period])
        self.tiny = max(1e-12, edge_fraction * self.period / 8)
        self.lines, self.models = [], []
        self._a, self._d = {}, {}
        self._native = {}
        self._one = None
        self.block_states = {}     # element -> state nodes of its LAPLACE / INTEG realisation (filled by the writer)
        self._resets = []

    # ------------------------------------------------------------------ names
    def dev(self, prefix, stem):
        return self.dev_ids.allocate(stem, prefix)

    def fresh(self, stem):
        return self.node_ids.allocate(stem)

    def model(self, stem, text):
        name = self.dev_ids.allocate("m_" + stem)
        self.models.append(f".model {name} {text}")
        return name

    def aname(self, bit):
        if bit not in self._a:
            self._a[bit] = self.fresh("a_" + bit)
        return self._a[bit]

    def dname(self, bit):
        if bit not in self._d:
            self._d[bit] = self.fresh("d_" + bit)
        return self._d[bit]

    def analog(self, bit):
        """0 / 1 V node of a bit"""
        self._native.setdefault(bit, self._native_kind(bit))
        return self.aname(bit)

    def digital(self, bit):
        """XSPICE digital node of a bit"""
        self._native.setdefault(bit, self._native_kind(bit))
        return self.dname(bit)

    def _native_kind(self, bit):
        f = self.layer.function(bit)
        if f is None or f == "clock":
            return "analog"
        delay = dict(self.layer.writer[bit].params).get("delay", 0.)
        if f in ("comp", "icomp") or f in _GATES or f == "mux":
            return "digital" if delay else "analog"
        return "digital"

    def one(self):
        """digital constant 1"""
        if self._one is None:
            self._one = self.fresh("d_one")
            supply = self.supply()
            self.lines.append(f"{self.dev('a', 'one')} [{supply}] [{self._one}] {self._adc_model()}")
        return self._one

    def supply(self):
        if not hasattr(self, "_supply"):
            self._supply = self.fresh("one_volt")
            self.lines.append(f"{self.dev('v', 'one_volt')} {self._supply} 0 DC 1")
        return self._supply

    def _adc_model(self):
        if not hasattr(self, "_adc_bridge"):
            t = number(self.tiny)
            self._adc_bridge = self.model("adc", f"adc_bridge(in_low=0.5 in_high=0.5 rise_delay={t} fall_delay={t})")
        return self._adc_bridge

    def _dac_model(self):
        if not hasattr(self, "_dac_bridge"):
            r = number(self.ef * self.period)
            self._dac_bridge = self.model("dac", f"dac_bridge(out_low=0 out_high=1 t_rise={r} t_fall={r})")
        return self._dac_bridge

    def delay(self, d):
        return number(max(float(d), self.tiny))

    def clock_in(self, bit, edge, stem):
        """digital clock node active on the card's edge (EDGE=2: inverted)"""
        n = self.digital(bit)
        if int(edge) == 2:
            inv = self.fresh("dn_" + stem)
            self.lines.append(f"{self.dev('a', 'inv_' + stem)} {n} {inv} "
                              + self.model("inv_" + stem, f"d_inverter(rise_delay={number(self.tiny)} "
                                                          f"fall_delay={number(self.tiny)})"))
            return inv
        return n

    def lut(self, stem, ins, funcs):
        outs = [self.fresh(f"dl_{stem}_{k}") for k in range(len(funcs))]
        t = number(self.tiny)
        self.lines.append(f"{self.dev('a', 'lut_' + stem)} [{' '.join(ins)}] [{' '.join(outs)}] "
                          + self.model("lut_" + stem, f'd_genlut(table_values="{_table(len(ins), funcs)}" '
                                                      f"rise_delay=[{' '.join([t] * len(outs))}] "
                                                      f"fall_delay=[{' '.join([t] * len(outs))}])"))
        return outs

    def set_reset(self, d, first):
        """(set, reset) digital nodes of a flip-flop card (refs from index first), reset dominant"""
        extra = d.refs[first:]
        s = self.digital(extra[0]) if len(extra) > 0 else None
        r = self.digital(extra[1]) if len(extra) > 1 else None
        if s and r:
            s = self.lut(d.name + "_sr", [s, r], [lambda i: (i & 1) and not (i & 2)])[0]
        return s or "NULL", r or "NULL"

    # ------------------------------------------------------------------ cards
    def card(self, d):
        getattr(self, "_" + function_of(d) if function_of(d) not in _GATES else "_gate")(d)

    def _clock(self, d):
        period, offset, high = clock_law(d)
        law, _ = _gate_wave([(offset, offset + high)], period, self.ef)
        self.lines.append(f"{self.dev('v', 'clk_' + d.name)} {self.aname(d.name)} 0 {law}")

    def _memory(self, d, control, threshold, hysteresis):
        """the comparator bit: a hysteresis switch charging a 1 V memory node.  control: the E / H source text that
        makes a node of the comparator input (voltage or current) times the gain G.

        ngspice places a switch's commutation by its time-step limit alone (SWtrunc): while the control approaches
        the threshold the next step may move it by 0.75 x the distance plus SWITCH_MARGIN (0.05 V) at the last
        step's rate, so the commutation lands up to SWITCH_MARGIN past the threshold (CSW: 5e-5 A).  The switch reads
        G x the input with G = SWITCH_MARGIN / (COMP_RESOLUTION x scale), scale = max(1, |threshold|, hysteresis):
        the commutation lies within COMP_RESOLUTION x scale of the input's crossing, the step limit shrinking the
        distance by 4 per step (about log4(G x distance / SWITCH_MARGIN) steps per crossing)."""
        p = dict(d.params)
        delay = p.get("delay", 0.)
        gain = SWITCH_MARGIN / (COMP_RESOLUTION * max(1., abs(threshold), abs(hysteresis)))
        x = self.fresh("cx_" + d.name)
        self.lines.append(f"{self.dev(control[0], 'cmp_' + d.name)} {x} 0 {control[1]} {number(gain)}")
        st = self.aname(d.name) if not delay else self.fresh("st_" + d.name)
        model = self.model("cmp_" + d.name, f"SW(RON=1e-6 ROFF=1e9 VT={number(gain * threshold)} "
                                            f"VH={number(gain * hysteresis)})")
        self.lines.append(f"{self.dev('s', 'cmp_' + d.name)} {self.supply()} {st} {x} 0 {model} "
                          + ("ON" if int(p.get("init", 0)) else "OFF"))
        self.lines.append(f"{self.dev('r', 'cmp_' + d.name)} {st} 0 1")
        if delay:
            raw = self.fresh("dr_" + d.name)
            self.lines.append(f"{self.dev('a', 'adc_' + d.name)} [{st}] [{raw}] {self._adc_model()}")
            self.lines.append(f"{self.dev('a', 'dly_' + d.name)} {raw} {self.dname(d.name)} "
                              + self.model("dly_" + d.name, f"d_buffer(rise_delay={number(delay)} "
                                                            f"fall_delay={number(delay)} inertial_delay=false)"))

    def _comp(self, d):
        p = dict(d.params)
        inp, inn = (self.node[n] for n in d.nodes[:2])
        self._memory(d, ("e", f"{inp} {inn}"), p.get("vt", 0.), p.get("vh", 0.))

    def _icomp(self, d):
        p = dict(d.params)
        self._memory(d, ("h", self.current(d.refs[0])), p.get("it", 0.), p.get("ih", 0.))

    def _instant(self, d, expr):
        """a zero-delay gate as a 0 / 1 V B-source of its inputs' analog nodes: it switches at the same instant as
        its inputs (an XSPICE gate would add its minimum delay, e.g. a gap between complementary switches)"""
        self.lines.append(f"{self.dev('b', d.name)} {self.aname(d.name)} 0 V = ({expr}) ? 1 : 0")

    def _gate(self, d):
        f, p = function_of(d), dict(d.params)
        if not p.get("delay", 0.):
            x = [f"(v({self.analog(b)})>0.5)" for b in d.refs]
            if f in ("xor", "xnor"):
                e = x[0]
                for y in x[1:]:
                    e = f"({e}!={y})"
            else:
                e = {"and": "&&", "nand": "&&", "or": "||", "nor": "||", "not": "&&", "buf": "&&"}[f].join(x)
            return self._instant(d, f"!({e})" if f in ("nand", "nor", "not", "xnor") else e)
        ins = [self.digital(b) for b in d.refs]
        dl = self.delay(p.get("delay", 0.))
        port = ins[0] if f in ("not", "buf") else "[" + " ".join(ins) + "]"
        model = self.model(f + "_" + d.name, f"{_GATES[f]}(rise_delay={dl} fall_delay={dl} inertial_delay="
                                             + ("true" if int(p.get("inertial", 0)) else "false") + ")")
        self.lines.append(f"{self.dev('a', d.name)} {port} {self.dname(d.name)} {model}")

    def _mux(self, d):
        """d_lut (no inertial_delay parameter) followed by a d_buffer with the card's delay"""
        p = dict(d.params)
        if not p.get("delay", 0.):
            s, a, b = (f"(v({self.analog(x)})>0.5)" for x in d.refs)
            return self._instant(d, f"{s} ? {b} : {a}")
        dl = self.delay(p.get("delay", 0.))
        sel = self.lut(d.name, [self.digital(b) for b in d.refs],
                       [lambda i: (i >> 2) & 1 if i & 1 else (i >> 1) & 1])[0]
        model = self.model("mux_" + d.name, f"d_buffer(rise_delay={dl} fall_delay={dl} inertial_delay="
                                            + ("true" if int(p.get("inertial", 0)) else "false") + ")")
        self.lines.append(f"{self.dev('a', d.name)} {sel} {self.dname(d.name)} {model}")

    def _latch(self, d):
        p = dict(d.params)
        s, r = (self.digital(b) for b in d.refs)
        if int(p.get("dominant", 0)):
            s2, r2 = self.lut(d.name, [s, r], [lambda i: i & 1, lambda i: (i & 2) and not (i & 1)])
        else:
            s2, r2 = self.lut(d.name, [s, r], [lambda i: (i & 1) and not (i & 2), lambda i: (i >> 1) & 1])
        t = number(self.tiny)
        model = self.model("latch_" + d.name, f"d_srlatch(sr_delay={self.delay(p.get('delay', 0.))} "
                                              f"enable_delay={t} set_delay={t} reset_delay={t} rise_delay=1e-12 "
                                              f"fall_delay=1e-12 ic={int(p.get('init', 0))})")
        self.lines.append(f"{self.dev('a', d.name)} {s2} {r2} {self.one()} NULL NULL {self.dname(d.name)} NULL {model}")

    def _flop(self, d, kind, data):
        p = dict(d.params)
        clk = self.clock_in(d.refs[0], p.get("edge", 1), d.name)
        s, r = self.set_reset(d, 1 + {"dff": 1, "jkff": 2, "tff": 1, "srff": 2}[function_of(d)])
        t, dl = number(self.tiny), self.delay(p.get("delay", 0.))
        model = self.model(kind + "_" + d.name, f"{kind}(clk_delay={t} set_delay={t} reset_delay={t} "
                                                f"rise_delay={dl} fall_delay={dl} ic={int(p.get('init', 0))})")
        self.lines.append(f"{self.dev('a', d.name)} {' '.join(data)} {clk} {s} {r} {self.dname(d.name)} NULL {model}")

    def _dff(self, d):
        self._flop(d, "d_dff", [self.digital(d.refs[1])])

    def _jkff(self, d):
        self._flop(d, "d_jkff", [self.digital(b) for b in d.refs[1:3]])

    def _tff(self, d):
        self._flop(d, "d_tff", [self.digital(d.refs[1])])

    def _srff(self, d):
        s, r = (self.digital(b) for b in d.refs[1:3])
        j, k = self.lut(d.name + "_jk", [s, r], [lambda i: (i & 1) and not (i & 2), lambda i: (i & 2) and not (i & 1)])
        self._flop(d, "d_jkff", [j, k])

    def _counter(self, d):
        p = dict(d.params)
        n = int(d.values[0])
        m = int(p.get("modulus", 2 ** n))
        down, init = int(p.get("down", 0)), int(p.get("init", 0))
        clk = self.clock_in(d.refs[0], p.get("edge", 1), d.name)
        bits = [self.dname(f"{d.name}.b{k}") for k in range(n)]

        def step(c):
            return 0 if c >= m else ((c - 1) % m if down else (c + 1) % m)
        nxt = self.lut(d.name, bits, [lambda i, k=k: (step(i) >> k) & 1 for k in range(n)])
        t = number(self.tiny)
        for k in range(n):
            model = self.model(f"cnt_{d.name}_{k}", f"d_dff(clk_delay={t} rise_delay={t} fall_delay={t} "
                                                    f"ic={(init >> k) & 1})")
            self.lines.append(f"{self.dev('a', f'{d.name}_b{k}')} {nxt[k]} {clk} NULL NULL {bits[k]} NULL {model}")

    def _oneshot(self, d):
        p = dict(d.params)
        clk = self.clock_in(d.refs[0], p.get("edge", 1), d.name)
        q, rst = self.dname(d.name), self.fresh("dr_" + d.name)
        t = number(self.tiny)
        model = self.model("os_" + d.name, f"d_dff(clk_delay={t} reset_delay={t} rise_delay=1e-12 fall_delay=1e-12 "
                                           "ic=0)")
        self.lines.append(f"{self.dev('a', d.name)} {self.one()} {clk} NULL {rst} {q} NULL {model}")
        width = self.model("osw_" + d.name, f"d_buffer(rise_delay={number(d.values[0])} fall_delay={t} "
                                            "inertial_delay=false)")
        self.lines.append(f"{self.dev('a', 'osw_' + d.name)} {q} {rst} {width}")

    def _lsrc(self, d):
        p = dict(d.params)
        vol, voh = d.values[:2]
        pos, neg = (self.node[n] for n in d.nodes[:2])
        rout = p.get("rout", 0.)
        mid = self.fresh("lsrc_" + d.name) if rout else neg
        self.lines.append(f"{self.dev('b', d.name)} {pos} {mid} V = {number(vol)}+({number(voh - vol)})*"
                          f"v({self.analog(d.refs[0])})")
        if rout:
            self.lines.append(f"{self.dev('r', 'lsrc_' + d.name)} {mid} {neg} {number(rout)}")

    def _sampled(self, d):
        from pwlsim.discrete import BLK_LINEAR, BLK_QUANT
        law = block_law(d)
        period, phases = self.layer.instants(d)
        delay = float(dict(d.params).get("delay", 0.))
        w = 4. * self.ef * period
        tau = w / 40.
        inp, inn = (self.node[n] for n in d.nodes[:2])
        u = f"v({inp})" if inn == "0" else f"v({inp},{inn})"
        master = _gate_wave([(t, t + w) for t in phases], period, self.ef)[0]
        slave = _gate_wave([(t + 2 * w + delay, t + 3 * w + delay) for t in phases], period, self.ef)[0]
        gm, gs = self.fresh("acq_" + d.name), self.fresh("upd_" + d.name)
        self.lines.append(f"{self.dev('v', 'acq_' + d.name)} {gm} 0 {master}")
        self.lines.append(f"{self.dev('v', 'upd_' + d.name)} {gs} 0 {slave}")
        # a tracker: 1 nF behind a switch of tau / 1 nF (open: 1e15 ohm, hold time constant 1e6 s)
        track = self.model("track_" + d.name, f"aswitch(cntl_off=0 cntl_on=1 r_off=1e15 r_on={number(tau / 1e-9)} "
                                              "log=TRUE limit=TRUE)")
        regs = [self.fresh(f"r_{d.name}_{r}") for r in law["regs"]]
        nxt = [self.fresh(f"m_{d.name}_{r}") for r in law["regs"]]
        r = [f"v({x})" for x in regs]
        if law["btype"] == BLK_LINEAR:
            targets = []
            for i in range(len(regs)):
                terms = [f"({number(c)})*{x}" for c, x in zip(law["F"][i], r + [u]) if c]
                if law["f0"][i]:
                    terms.append(number(law["f0"][i]))
                targets.append("+".join(terms) or "0")
        elif law["btype"] == BLK_QUANT:
            step, off, kmin, kmax, flo, code = law["params"]
            k = f"floor(({u}-({number(off)}))/{number(step)}" + (")" if flo else "+0.5)")
            k = f"min(max({k},{number(kmin)}),{number(kmax)})"
            targets = [k if code else f"{number(off)}+{number(step)}*{k}"]
        else:
            targets = _pid_targets(law["params"], r, u)
        for x, m, r0, target, stem in zip(regs, nxt, law["r0"], targets, law["regs"]):
            t_node, mb = self.fresh(f"t_{d.name}_{stem}"), self.fresh(f"mb_{d.name}_{stem}")
            self.lines += [f"{self.dev('b', f't_{d.name}_{stem}')} {t_node} 0 V = {target}",
                           f"{self.dev('a', f'm_{d.name}_{stem}')} {gm} %gd({t_node} {m}) {track}",
                           f"{self.dev('c', f'm_{d.name}_{stem}')} {m} 0 1e-9 IC={number(r0)}",
                           f"{self.dev('e', f'mb_{d.name}_{stem}')} {mb} 0 {m} 0 1",
                           f"{self.dev('a', f'r_{d.name}_{stem}')} {gs} %gd({mb} {x}) {track}",
                           f"{self.dev('c', f'r_{d.name}_{stem}')} {x} 0 1e-9 IC={number(r0)}"]
        out = regs[law["outputs"][0]]
        self.lines.append(f"{self.dev('e', 'dac_' + d.name)} {self.node[d.nodes[2]]} 0 {out} 0 1")

    _zoh = _dtf = _quant = _adc = _pid = _sampled

    def _reset(self, d):
        """written in finish(), once the block realisation has named its state nodes"""
        self._resets.append(d)

    def _reset_lines(self, d):
        from .discrete import reset_law
        element, state, value, _ = reset_law(d)
        period, phases = self.layer.instants(d)
        w = 4. * self.ef * period
        x = self.block_states[element][state]
        win = _gate_wave([((t - w) % period, (t - w) % period + w) for t in phases], period, self.ef)[0]
        gw, vn = self.fresh("rst_" + d.name), self.fresh("rstv_" + d.name)
        track = self.model("rst_" + d.name, f"aswitch(cntl_off=0 cntl_on=1 r_off=1e15 r_on={number(w / 40. / RESET_CAP)} "
                                            "log=TRUE limit=TRUE)")
        return [f"{self.dev('v', 'rst_' + d.name)} {gw} 0 {win}",
                f"{self.dev('v', 'rstv_' + d.name)} {vn} 0 DC {number(value)}",
                f"{self.dev('a', 'rst_' + d.name)} {gw} %gd({vn} {x}) {track}"]

    # ------------------------------------------------------------------ bridges
    def finish(self):
        """bridges between the native and the requested form of every bit; returns the lines and models"""
        out = list(self.lines)
        for d in self._resets:
            out += self._reset_lines(d)
        for bit, native in self._native.items():
            if native == "analog" and self.layer.function(bit) is None:
                out.append(f"{self.dev('v', 'gate_' + bit)} {self.aname(bit)} 0 {self.gate_law(bit)}")
            if native == "analog" and bit in self._d:
                out.append(f"{self.dev('a', 'adc_' + bit)} [{self.aname(bit)}] [{self.dname(bit)}] {self._adc_model()}")
            if native == "digital" and bit in self._a:
                out.append(f"{self.dev('a', 'dac_' + bit)} [{self.dname(bit)}] [{self.aname(bit)}] {self._dac_model()}")
        return out, self.models


def _pid_targets(params, r, u):
    """[I+, e_prev+, y+] of pwlsim.discrete.pid_step as B-source expressions"""
    kp, ki, kd, ts, lo, hi, aw, kt, form = params
    I, ep, e = r[0], r[1], f"({u})"
    inc = {0: f"({number(ki * ts)})*{e}", 1: f"({number(ki * ts)})*{ep}",
           2: f"({number(0.5 * ki * ts)})*({e}+{ep})"}[form]
    v = f"(({number(kp)})*{e}+{I}+{inc}+({number(kd / ts)})*({e}-{ep}))"
    y = v
    if math.isfinite(hi):
        y = f"min({y},{number(hi)})"
    if math.isfinite(lo):
        y = f"max({y},{number(lo)})"
    high = f"({v}>{number(hi)})" if math.isfinite(hi) else "0"
    low = f"({v}<{number(lo)})" if math.isfinite(lo) else "0"
    if aw == 1:
        i_next = f"((({high})&&({inc}>0))||(({low})&&({inc}<0))) ? {I} : {I}+{inc}"
    elif aw == 2:
        i_next = f"(({high})||({low})) ? {I}+{inc}+({number(kt * ts)})*({y}-{v}) : {I}+{inc}"
    else:
        i_next = f"{I}+{inc}"
    return [i_next, e, y]
