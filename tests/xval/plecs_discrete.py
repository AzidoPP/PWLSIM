"""PLECS form of the A cards (the core discrete layer), used by plecs_model.build_model.

Bits are 0 / 1 control signals.  Native PLECS blocks carry a card where their law is the card's law; a C-Script
block (PLECS C-Script, discrete-variable sample hits at the delayed writes) carries the sequential nodes and every
delay with the core's semantics: data read at the left limit of a clock edge (the input values of the previous major
step), asynchronous set / reset levels with reset first, transport delays reproducing every change, inertial delays
cancelling a change that reverts before it is due.

| card | PLECS form |
|---|---|
| CLOCK | PulseGenerator (periodic in its phase delay, as the clock law) |
| COMP, ICOMP | Voltmeter / Ammeter and Relay (upper threshold VT + VH, lower VT - VH; the Relay needs VH > 0), Comparator against VT for VH = 0; DELAY: C-Script transport delay |
| AND OR NAND NOR XOR NOT (no delay) | LogicalOperator; XNOR: XOR and NOT; BUF: one-input OR |
| gates with DELAY / INERTIAL, MUX | C-Script |
| LATCH DFF JKFF TFF SRFF COUNTER | C-Script (the PLECS flip-flops are masked subsystems of the PLECS library, a generated model holds no library references) |
| ONESHOT | RETRIGGER=1: Monoflop (it restarts its pulse on a new trigger, as the core); RETRIGGER=0: C-Script |
| LSRC | VoltageSource driven by vol + (voh - vol) bit, resistor ROUT |
| RESET | the INTEG block's Integrator with an external reset on the bit's active edge (PLECS comp/integrator) and an external initial condition: the card's VALUE from the first reset on, the block's IC before it (a Step between them); an edge at t = 0, which PLECS sees as no edge, is the initial condition |
| ZOH DTF QUANT ADC PID | C-Script with discrete-variable hits at the sampling instants (and the delayed writes): the register law of the core block (pwlsim.discrete.block_step) on the input sampled at the hit; the outputs in flight of a computation delay (also of several clock periods) wait in a queue of 256 writes |

Not representable (the writer refuses with the reason): a RESET of a LAPLACE block (the State Space block has no
reset); a RESET whose VALUE differs from the block's IC on a bit that is not a CLOCK card; a sampled block clocked by
a bit that is not a CLOCK card; a
sampled block whose input node is the output node of a block sampled at the same instant (PLECS evaluates the
upstream output of that instant first, the core reads its left limit).
"""
import math

import numpy as np

from pwlx.netlist.discrete import block_law, clock_law, function_of

_LOGIC_OPS = {"and": 1, "or": 2, "nand": 3, "nor": 4, "xor": 5, "not": 6}
_COMB = {"buf": 0, "not": 1, "and": 2, "or": 3, "nand": 4, "nor": 5, "xor": 6, "xnor": 7, "mux": 8}
_SAMPLED = ("zoh", "dtf", "quant", "adc", "pid")


def _num(x):
    if math.isinf(x):
        return "INFINITY" if x > 0 else "-INFINITY"
    return repr(float(x))


def refusal(d, layer):
    """the reason PLECS cannot represent the A card d, or None"""
    f = function_of(d)
    if f == "reset":
        from pwlx.netlist.discrete import reset_law
        element, _, value, _ = reset_law(d)
        block = next(e for e in layer.deck.elements if e.name == element)
        if block.form != "integ":
            return "a LAPLACE block is a State Space block, which has no reset"
        if layer.instants(d) is None and value != float(dict(block.params).get("ic", 0.)):
            return ("VALUE differs from IC and the clock is not a CLOCK card (the Integrator takes both from one "
                    "initial-condition input, switched at a time known in advance)")
    if f in _SAMPLED:
        mine = layer.instants(d)
        if mine is None:
            return "the sampling instants come from a CLOCK card law (C-Script hits)"
        for other in layer.sampled():
            if other is not d and other.nodes[2] in d.nodes[:2]:
                theirs = layer.instants(other)
                delay = float(dict(other.params).get("delay", 0.))
                if theirs and theirs[0] == mine[0] and any(
                        abs(math.fmod(a + delay - b, mine[0])) < 1e-12 * mine[0] for a in theirs[1] for b in mine[1]):
                    return (f"its input is the output of {other.name} written at the same instant (PLECS reads the "
                            "new value, the core the left limit)")
    return None


def _clock_starts(layer, bits):
    """input start values that see an edge at t = 0: a CLOCK bit whose rising edge is at 0 starts low"""
    out = []
    for b in bits:
        law = layer.clocks.get(b)
        out.append(0 if law is not None and math.fmod(law[1], law[0]) == 0. else -1)
    return out


class Context:
    """the control signals of the bits of one deck (graph: plecs_model._Schematic)"""

    def __init__(self, layer, graph, gate_signal, current_signal):
        self.layer, self.graph = layer, graph
        self.gate_signal, self.current_signal = gate_signal, current_signal
        self.out = {}
        self.wiring = []

    def bit(self, b):
        """the signal of a bit; the card writing it is built on the first request (a card whose bits nothing reads
        has no part: PLECS refuses unconnected terminals)"""
        if b not in self.out:
            if self.layer.function(b) is None:
                self.out[b] = self.gate_signal(b)
            else:
                self.card(self.layer.writer[b])
        return self.out[b]

    # ------------------------------------------------------------------ parts
    def script(self, stem, n_in, n_out, code, declarations, start, sampled=True):
        params = {"NumInputs": max(n_in, 1), "NumOutputs": n_out, "NumContStates": 0, "NumDiscStates": 0,
                  "NumZCSignals": 0, "DirectFeedthrough": 1, "Ts": "[0,0;-2,0]" if sampled else "[-2,0]",
                  "LangStandard": 2, "GnuExtensions": 1, "RuntimeCheck": 2, "Declarations": declarations,
                  "StartFcn": start, "OutputFcn": code}
        name = self.graph.part("CScript", name=stem, direction="right", params=params, frame="[-25, -15; 25, 15]")
        return name

    def feed(self, part, signals):
        """connect signals to the single input terminal of part (a SignalMux for more than one)"""
        if len(signals) == 1:
            self.wiring.append((signals[0], part, 1))
            return
        mux = self.graph.part("SignalMux", direction="right", params={"Width": len(signals)})
        for k, s in enumerate(signals):
            self.wiring.append((s, mux, k + 2))
        self.graph.signals[(mux, 1)].append((part, 1))

    def wire(self):
        """connect every requested bit (building the cards that write them)"""
        k = 0
        while k < len(self.wiring):
            source, part, terminal = self.wiring[k]
            k += 1
            src = self.bit(source) if isinstance(source, str) else source
            self.graph.signals[src].append((part, terminal))

    # ------------------------------------------------------------------ cards
    def card(self, d):
        f = function_of(d)
        if f == "clock":
            period, offset, high = clock_law(d)
            self.out[d.name] = self.graph.pulse(period, math.fmod(offset, period) % period,
                                                math.fmod(offset, period) % period + high)
        elif f in ("comp", "icomp"):
            self._comparator(d, f)
        elif f in _COMB and not dict(d.params).get("delay", 0.) and f not in ("mux", "xnor"):
            op = _LOGIC_OPS.get(f, 2)
            part = self.graph.part("LogicalOperator", direction="right",
                                   params={"Operator": op, "Inputs": 1 if f in ("not", "buf") else len(d.refs)})
            for k, b in enumerate(d.refs):
                self.wiring.append((b, part, k + 2))
            self.out[d.name] = (part, 1)
        elif f == "xnor" and not dict(d.params).get("delay", 0.):
            xor = self.graph.part("LogicalOperator", direction="right", params={"Operator": 5, "Inputs": len(d.refs)})
            for k, b in enumerate(d.refs):
                self.wiring.append((b, xor, k + 2))
            inv = self.graph.part("LogicalOperator", direction="right", params={"Operator": 6, "Inputs": 1})
            self.graph.signals[(xor, 1)].append((inv, 2))
            self.out[d.name] = (inv, 1)
        elif f == "oneshot" and int(dict(d.params).get("retrigger", 0)) and int(dict(d.params).get("edge", 1)) != 3:
            mono = self.graph.part("Monoflop", direction="right", params={
                "Trigger": 1 if int(dict(d.params).get("edge", 1)) == 1 else 2, "DurationSource": 1,
                "Duration": _num(d.values[0]), "Rounding": 1})
            self.wiring.append((d.refs[0], mono, 1))
            self.out[d.name] = (mono, 2)
        elif f in _SAMPLED:
            self._sampled(d)
        elif f == "lsrc":
            pass
        else:
            self._logic(d, f)

    def lsrc(self, d, part):
        """the control of a logic source's VoltageSource part"""
        vol, voh = d.values[:2]
        self.wiring.append((self._level(d.refs[0], vol, voh), part, 3))

    def _level(self, b, vol, voh):
        gain = self.graph.part("Gain", direction="right", params={"K": _num(voh - vol)})
        self.wiring.append((b, gain, 1))
        if not vol:
            return (gain, 2)
        return self.graph._sum([(gain, 2), self.graph.constant(vol)])

    def _comparator(self, d, f):
        p = dict(d.params)
        mid = p.get("vt" if f == "comp" else "it", 0.)
        half = p.get("vh" if f == "comp" else "ih", 0.)
        measured = self.graph.voltage(*d.nodes[:2]) if f == "comp" else self.current_signal(d.refs[0])
        if half:
            relay = self.graph.part("Relay", direction="right", params={
                "OnSwitchValue": _num(mid + half), "OffSwitchValue": _num(mid - half), "OnOutputValue": 1,
                "OffOutputValue": 0, "InitialState": 1 + int(p.get("init", 0))})
            self.graph.signals[measured].append((relay, 1))
            bit = (relay, 2)
        else:
            # the Relay needs upper > lower threshold; the Comparator switches at equality of its inputs
            comp = self.graph.part("Comparator", direction="right")
            self.graph.signals[measured].append((comp, 1))
            self.graph.signals[self.graph.constant(mid)].append((comp, 2))
            bit = (comp, 3)
        delay = p.get("delay", 0.)
        if not delay:
            self.out[d.name] = bit
            return
        part = self.script("dly_" + d.name, 1, 1, *_node_script("delay", 0, delay, False, [-1],
                                                                 int(p.get("init", 0))))
        self.graph.signals[bit].append((part, 1))
        self.out[d.name] = (part, 2)

    def _logic(self, d, f):
        p = dict(d.params)
        if f == "counter":
            n = int(d.values[0])
            for k in range(n):
                part = self.script(f"{d.name}_b{k}", 1, 1, *_node_script(
                    "counter", dict(bit=k, modulus=int(p.get("modulus", 2 ** n)), down=int(p.get("down", 0)),
                                    edge=int(p.get("edge", 1))), 0., False,
                    _clock_starts(self.layer, d.refs[:1]), int(p.get("init", 0))))
                self.feed(part, list(d.refs[:1]))
                self.out[f"{d.name}.b{k}"] = (part, 2)
            return
        refs = list(d.refs)
        if f in ("dff", "jkff", "tff", "srff"):
            nd = {"dff": 1, "jkff": 2, "tff": 1, "srff": 2}[f]
            extra = refs[1 + nd:]
            spec = dict(kind=f, edge=int(p.get("edge", 1)), nset=len(extra), nd=nd)
        elif f == "latch":
            spec = dict(kind="latch", dominant=int(p.get("dominant", 0)))
        elif f == "oneshot":
            spec = dict(kind="oneshot", edge=int(p.get("edge", 1)), width=d.values[0],
                        retrigger=int(p.get("retrigger", 0)))
        else:
            spec = dict(kind="comb", op=_COMB[f])
        part = self.script(d.name, len(refs), 1, *_node_script(
            spec["kind"], spec, p.get("delay", 0.), bool(int(p.get("inertial", 0))), _clock_starts(self.layer, refs),
            int(p.get("init", 0))))
        self.feed(part, refs)
        self.out[d.name] = (part, 2)

    def _sampled(self, d):
        from pwlsim.discrete import BLK_LINEAR, BLK_QUANT
        law = block_law(d)
        period, phases = self.layer.instants(d)
        delay = float(dict(d.params).get("delay", 0.))
        F = law["F"] if law["btype"] == BLK_LINEAR else np.zeros((0, 0))
        nreg = len(law["regs"])
        arr = lambda v: "{" + ",".join(_num(x) for x in np.ravel(v)) + "}" if np.size(v) else "{0}"
        decl = "\n".join([
            "#include <math.h>", "#include <float.h>",
            f"static const int NR = {nreg}, BT = {law['btype']}, OUT = {law['outputs'][0]}, NPH = {len(phases)};",
            f"static const double P = {_num(period)}, DL = {_num(delay)};",
            f"static const double PH[] = {arr(phases)};",
            f"static const double F[] = {arr(F)}, F0[] = {arr(law['f0'])}, R0[] = {arr(law['r0'])};",
            f"static const double PAR[] = {arr(law['params'])};",
            "static double r[8], y, ts, qw[256], qt[256]; static int nq;",
            "static double next_sample(double t) {",
            "  double best = DBL_MAX; int j;",
            "  for (j = 0; j < NPH; ++j) { double k = ceil((t - PH[j]) / P - 1e-9); double c = PH[j] + k * P;",
            "    if (c < t - 1e-12 * P) c += P; if (c < best) best = c; }",
            "  return best; }",
            "static void step(double u) {",
            "  double rn[8]; int i, j;",
            "  if (BT == 0) { for (i = 0; i < NR; ++i) { double s = F0[i];",
            "      for (j = 0; j < NR; ++j) s += F[i * (NR + 1) + j] * r[j];",
            "      rn[i] = s + F[i * (NR + 1) + NR] * u; } }",
            "  else if (BT == 1) { double x = (u - PAR[1]) / PAR[0];",
            "    double k = PAR[4] ? floor(x) : floor(x + 0.5);",
            "    if (k < PAR[2]) k = PAR[2]; if (k > PAR[3]) k = PAR[3];",
            "    rn[0] = PAR[5] ? k : PAR[1] + PAR[0] * k; }",
            "  else { double kp = PAR[0], ki = PAR[1], kd = PAR[2], T = PAR[3], lo = PAR[4], hi = PAR[5];",
            "    int aw = (int)PAR[6], form = (int)PAR[8]; double kt = PAR[7], I = r[0], ep = r[1], inc, v, yy;",
            "    inc = form == 0 ? ki * T * u : form == 1 ? ki * T * ep : 0.5 * ki * T * (u + ep);",
            "    v = kp * u + I + inc + kd * (u - ep) / T;",
            "    yy = v > hi ? hi : (v < lo ? lo : v);",
            "    if (aw == 1 && yy != v && ((v > hi && inc > 0) || (v < lo && inc < 0))) rn[0] = I;",
            "    else if (aw == 2 && yy != v) rn[0] = I + inc + kt * T * (yy - v);",
            "    else rn[0] = I + inc;",
            "    rn[1] = u; rn[2] = yy; }",
            "  for (i = 0; i < NR; ++i) r[i] = rn[i]; }", ""])
        start = ("{ int i; for (i = 0; i < NR; ++i) r[i] = R0[i]; } y = R0[OUT]; nq = 0; ts = next_sample(0.);"
                 " NextSampleHit = ts;")
        code = "\n".join([
            "double t = CurrentTime;",
            "if (IsMajorStep) {",
            "  while (nq > 0 && t >= qt[0] - 1e-12 * P) { int j; y = qw[0];",
            "    for (j = 1; j < nq; ++j) { qw[j - 1] = qw[j]; qt[j - 1] = qt[j]; } --nq; }",
            "  if (t >= ts - 1e-12 * P) { step(InputSignal(0, 0));",
            "    if (DL > 0) { if (nq < 256) { qw[nq] = r[OUT]; qt[nq] = ts + DL; ++nq; } } else y = r[OUT];",
            "    ts = next_sample(ts + 1e-6 * P); }",
            "  NextSampleHit = nq > 0 && qt[0] < ts ? qt[0] : ts;",
            "}",
            "OutputSignal(0, 0) = y;", ""])
        part = self.script(d.name, 1, 1, code, decl, start)
        self.graph.signals[self.graph.voltage(*d.nodes[:2])].append((part, 1))
        self.out[d.name] = (part, 2)


def _node_script(kind, spec, delay, inertial, starts, init):
    """(OutputFcn, Declarations, StartFcn) of a logic node C-Script with the core's semantics"""
    spec = spec if isinstance(spec, dict) else {}
    nin = max(len(starts), 1)
    decl = "\n".join([
        "#include <math.h>", "#include <float.h>",
        f"static const int NIN = {nin}; static const double DL = {_num(delay)};",
        f"static const int ST[] = {{{','.join(str(s) for s in starts) or '-1'}}};",
        "static int prev[16], cur[16], q, fut, first, np; static double pt[64]; static int pv[64];",
        "static double due;",
        "static void push(double t, int v) { if (np < 64) { pt[np] = t; pv[np] = v; ++np; } }",
        "static int edge(int code, int a, int b) { return a != b && ((code & 1 && b) || (code & 2 && !b)); }",
        "static int comb(int op, const int *v, int n) { int i, s = 0, a = 1, o = 0;",
        "  for (i = 0; i < n; ++i) { s ^= v[i]; a = a && v[i]; o = o || v[i]; }",
        "  switch (op) { case 0: return v[0]; case 1: return !v[0]; case 2: return a; case 3: return o;",
        "  case 4: return !a; case 5: return !o; case 6: return s; case 7: return !s;",
        "  default: return v[0] ? v[2] : v[1]; } }", ""])
    start = f"q = fut = {int(init)}; first = 1; np = 0; due = DBL_MAX;"
    body = []
    if kind == "delay":
        body = ["  { int vn = cur[0], vo = prev[0];",
                "    if (vn != vo) { push(t + DL, vn); fut = vn; } }"]
    elif kind == "comb":
        op = spec["op"]
        body = [f"  {{ int vn = comb({op}, cur, NIN), vo = comb({op}, prev, NIN);",
                "    if (DL == 0.) q = fut = vn;",
                "    else if (vn != vo) {"
                + ("      np = 0; if (vn != q) push(t + DL, vn); fut = vn; }" if inertial else
                   "      push(t + DL, vn); fut = vn; }") + " }"]
    elif kind == "latch":
        body = [f"  {{ int s = cur[0], r = cur[1], qn = s && r ? {spec['dominant']} : (s ? 1 : (r ? 0 : fut));",
                "    if (DL == 0.) q = fut = qn; else if (qn != fut) { push(t + DL, qn); fut = qn; } }"]
    elif kind in ("dff", "jkff", "tff", "srff"):
        nd, nset = spec["nd"], spec["nset"]
        s_idx = 1 + nd if nset > 0 else -1
        r_idx = 2 + nd if nset > 1 else -1
        if kind == "dff":
            nxt = "prev[1]"
        elif kind == "jkff":
            nxt = "(prev[1] && !fut) || (!prev[2] && fut)"
        elif kind == "tff":
            nxt = "fut ^ prev[1]"
        else:
            nxt = "prev[1] && !prev[2] ? 1 : (prev[2] && !prev[1] ? 0 : fut)"
        body = ["  { int qn = fut, hit = 1;",
                f"    if ({r_idx} >= 0 && cur[{max(r_idx, 0)}]) qn = 0;",
                f"    else if ({s_idx} >= 0 && cur[{max(s_idx, 0)}]) qn = 1;",
                f"    else if (edge({spec['edge']}, prev[0], cur[0])) qn = {nxt};",
                "    else hit = 0;",
                "    if (hit) { if (DL == 0.) q = fut = qn; else if (qn != fut) { push(t + DL, qn); fut = qn; } } }"]
    elif kind == "counter":
        m, down, k = spec["modulus"], spec["down"], spec["bit"]
        start = f"q = fut = {int(init)}; first = 1; np = 0; due = DBL_MAX;"
        body = [f"  if (edge({spec['edge']}, prev[0], cur[0])) q = fut = "
                + (f"(fut + {m} - 1) % {m};" if down else f"(fut + 1) % {m};")]
        out_expr = f"((q >> {k}) & 1)"
    elif kind == "oneshot":
        body = [f"  if (edge({spec['edge']}, prev[0], cur[0]) && (!q || {spec['retrigger']})) {{",
                f"    q = fut = 1; due = t + {_num(spec['width'])}; }}"]
    code = ["double t = CurrentTime; int i;",
            "if (IsMajorStep) {",
            "  for (i = 0; i < NIN; ++i) cur[i] = InputSignal(0, i) > 0.5;",
            "  if (first) { for (i = 0; i < NIN; ++i) prev[i] = ST[i] >= 0 ? ST[i] : cur[i]; first = 0;"
            + ("" if kind not in ("comb", "delay") else
               (f" q = fut = comb({spec.get('op', 0)}, cur, NIN);" if kind == "comb" else " q = fut = cur[0];"))
            + " }",
            "  while (np > 0 && pt[0] <= t * (1. + 1e-12) + 1e-300) { int j; q = pv[0];",
            "    for (j = 1; j < np; ++j) { pt[j - 1] = pt[j]; pv[j - 1] = pv[j]; } --np; }",
            "  if (due <= t * (1. + 1e-12) + 1e-300) { q = fut = 0; due = DBL_MAX; }",
            *body,
            "  for (i = 0; i < NIN; ++i) prev[i] = cur[i];",
            "  NextSampleHit = np > 0 ? pt[0] : due;",
            "}",
            "OutputSignal(0, 0) = " + (out_expr if kind == "counter" else "q") + ";", ""]
    return "\n".join(code), decl, start
