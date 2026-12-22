"""SIMPLIS text export using the public bridge for native devices and POP setup."""
import math
from dataclasses import replace

import pwlsim as P
from pwlx import simplis_bridge as B

from .canonical import as_deck, quoted
from .circuit import passive
from .discrete import check_export
from .export_common import Identifiers, export_period, freeze_ac
from .frequency_export import target_grid
from .syntax import ExportError
from .sources import check_repeats, mode_block, pwl_parts


def _num(x):
    if 0. < abs(x) < 1e-99:
        raise B.ExportError(f"nonzero value {x!r} is below the bridge's SIMPLIS numeric range")
    return B.fnum(x)


class _Cards:
    def __init__(self, base, native_nodes):
        self.lines = []
        self.ids = Identifiers(line.split()[0] for line in base.text.splitlines() if line.strip())
        self.models = Identifiers(line.split()[1] for line in base.text.splitlines() if line.startswith(".MODEL "))
        self.aliases = Identifiers(base.alias.values())
        self.nodes = {n: base.node_num[n] for n in native_nodes if n in base.node_num}
        self.nodes["0"] = 0
        self.next_node = max(base.node_num.values(), default=0) + 1

    def fresh(self):
        n = self.next_node
        self.next_node += 1
        return n

    def node(self, name):
        if name not in self.nodes:
            n = self.fresh()
            self.nodes[name] = n
            alias = self.aliases.allocate("n_" + name)
            self.add(".NODE_MAP", alias, n)
        return self.nodes[name]

    def dev(self, prefix, stem):
        name = self.ids.allocate(stem, prefix)
        return prefix + name[len(prefix):]

    def add(self, *fields):
        line = ""
        for field in map(str, fields):
            if len(field) > 80:
                raise ValueError(f"SIMPLIS field longer than 80 characters: {field!r}")
            if line and len(line) + 1 + len(field) > 150:
                self.lines.append(line)
                line = "+ " + field
            else:
                line += (" " if line else "") + field
        self.lines.append(line)


def _pwl(cards, head, pairs, pos):
    pairs = list(pairs)
    if len(pairs) == 2:
        (a, x), (b, y) = pairs
        pairs.insert(1, (a + (b-a)/2, x + (y-x)/2))
    if not 2 <= len(pairs) - 1 <= 253:
        raise ExportError(pos, "SIMPLIS PWL sources allow 2 to 253 segments")
    fields = [f"NSEG={len(pairs)-1}"]
    for j, (t, y) in enumerate(pairs):
        fields.extend([f"X{j}={_num(t)}", f"Y{j}={_num(y)}"])
    cards.add(*head, "PWL", *fields)


def _sine_terms(amp, f, phase, delay, damping, hold):
    """Native basis parts of amp e^{-damping u} sin(2 pi f u + phase), u = t - delay: SIMPLIS SIN / COS have no
    phase (SIMPLIS Reference Manual 3.2, 'Sinusoidal sources' / 'Cosinusoidal source': PDELAY is a time shift
    of the whole wave), so sin(x + phi) = cos(phi) sin(x) + sin(phi) cos(x) with a common time origin.
    hold: the part that keeps amp sin(phase) before the delay (the netlist SIN convention)."""
    if f < 0:
        f, phase = -f, 180. - phase
    angle = math.radians(phase)
    sine, cosine = math.sin(angle), math.cos(angle)
    if phase % 90. == 0.:
        sine, cosine = ((0., 1.), (1., 0.), (0., -1.), (-1., 0.))[int(phase % 360. / 90.)]
    parts = [(mode, peak, f, delay, damping) for mode, peak in [("SIN", amp*cosine), ("COS", amp*sine)] if peak]
    if hold and delay > 0 and amp*sine:
        parts.append(("hold", amp*sine, f, delay, damping))
    return parts


def _chain(cards, d, nm, p, n, parts, pop):
    """The card's value as a series chain of native sources between an internal node and ground, copied to the
    card's terminals by an E (voltage card) or G (current card) of gain 1."""
    if not parts:
        parts = [("dc", 0.)]
    x = cards.fresh()
    cards.add(nm, p, n, x, 0, "1")
    for i, part in enumerate(parts):
        mode, val = part[:2]
        y = cards.fresh() if i < len(parts)-1 else 0
        v = cards.dev("V", d.name + "_" + mode)
        if mode == "dc":
            cards.add(v, x, y, "DC", _num(val))
        elif mode == "hold":
            delay = part[3]
            _pwl(cards, (v, x, y), ((0., val), (delay, val), (delay, 0.)), d.pos)
        elif mode == "pwl":
            _pwl(cards, (v, x, y), val, d.pos)
        else:
            _, val, f, delay, damping = part
            a, b = (x, y) if val > 0 else (y, x)
            cards.add(v, a, b, mode, "VOFFSET=0", "APEAK="+_num(abs(val)), "FREQ="+_num(f),
                      "TDELAY="+_num(delay), "OFF_UNTIL_DELAY="+("NO" if pop else "YES"),
                      "DAMP_COEF="+_num(damping))
        x = y


def _sin(cards, d, nm, p, n, pop):
    off, amp, f, delay, damping, phase = (*d.values, 0., 0., 0.)[:6]
    parts = _sine_terms(amp, f, phase, delay, damping, not pop)
    if off:
        parts.append(("dc", off))
    _chain(cards, d, nm, p, n, parts, pop)


def _am(cards, d, nm, p, n, pop):
    """AM = carrier + two side bands, three exact sines (VMA sin a sin b = VMA/2 [cos(b-a) - cos(b+a)]), each
    0 before TD like the card (the offset VO holds there)."""
    vo, vmo, vma, fm, fc, td, phm, phc = (*d.values, 0., 0., 0.)[:8]
    parts = _sine_terms(vmo, fc, phc, td, 0., False)
    parts += _sine_terms(vma/2, fc - fm, phc - phm + 90., td, 0., False)
    parts += _sine_terms(vma/2, fc + fm, phc + phm - 90., td, 0., False)
    if vo:
        parts.append(("dc", vo))
    _chain(cards, d, nm, p, n, parts, pop)


def _exp(cards, d, nm, p, n, pop):
    """SPICE EXP = V1 + (V2 - V1) [1 - e^{-(t-TD1)/TAU1}] (t > TD1) - (V2 - V1) [1 - e^{-(t-TD2)/TAU2}] (t > TD2).
    The SIMPLIS EXP (Reference Manual 3.2, 'Aperiodic exponential pulse sources') is a different law after its
    fall delay: it decays from s(DELAY_F) to V1, while the SPICE rise keeps running underneath. So the card is two
    SIMPLIS EXP sources that never fall within any analysis (DELAY_F = 1e12 s), each one of the two SPICE terms,
    in series with DC V1."""
    v1, v2, td1, tau1, td2, tau2 = d.values
    parts = [("exp", v2 - v1, td1, tau1), ("exp", v1 - v2, td2, tau2)]
    x = cards.fresh()
    cards.add(nm, p, n, x, 0, "1")
    for k, (_, amp, td, tau) in enumerate(parts):
        y = cards.fresh()
        cards.add(cards.dev("V", d.name + f"_exp{k}"), x, y, "EXP", "V1=0", "V2=" + _num(amp), "DELAY_R=" + _num(td),
                  "DELAY_F=1e12", "TAU_R=" + _num(tau), "TAU_F=" + _num(tau))
        x = y
    cards.add(cards.dev("V", d.name + "_dc"), x, 0, "DC", _num(v1))


def _repeat_pwl(cards, d, nm, p, n, pop):
    """A repeating PWL (R=): one SAW of the cycle period drives a VPWLR whose characteristic is the cycle
    (Reference Manual 3.2 'Sawtooth sources', 4.2 VPWLR); the saw restarts at the cycle's one instantaneous jump
    (if any), so the jump is exact. A one-shot PWL in series supplies the start before the cycle. More than one
    jump per cycle has no exact single-saw form: not representable."""
    from .ngspice import _jump_table
    prefix, cycle, start, period = _jump_table(d, pop)
    pts = []
    for t, v in cycle + [(period, cycle[0][1])]:
        if not pts or pts[-1] != (t, v):
            pts.append((t, v))
    jumps = [k for k in range(1, len(pts)) if pts[k][0] == pts[k-1][0]]
    if len(jumps) > 1:
        raise ExportError(d.pos, f"{d.name}: not representable in SIMPLIS: a repeating PWL with more than one "
                                 "instantaneous jump per period")
    if jumps:
        k = jumps[0]
        base = pts[k][0]
        seq = pts[k:] + [(t + period, v) for t, v in pts[1:k]]
    else:
        base, seq = 0., pts
    # the cycle seen from the saw: phase 0 = the jump's right value, phase 1 = its left value
    points = [((t - base) / period, v) for t, v in seq]
    shift = math.fmod(base, period)
    delta = max(1., *(abs(v) for _, v in points))
    points = [(-1., points[0][1]-delta), *points, (2., points[-1][1]+delta)]
    clock = cards.fresh()
    cards.add(cards.dev("V", d.name+"_phase"), clock, 0, "SAW", "V1=0", "V2=1", "FREQ="+_num(1/period),
              "DELAY="+_num(start + shift), "OFF_UNTIL_DELAY="+("NO" if pop else "YES"))
    model = cards.models.allocate("M_shape_"+d.name)
    params = [f"NSEG={len(points)-1}"]
    for j, (t, y) in enumerate(points):
        params += [f"X{j}={_num(t)}", f"Y{j}={_num(y)}"]
    cards.add(".MODEL", model, "VPWLR", *params)
    resistor = cards.dev("!R", d.name+"_shape")
    cards.add(resistor, clock, 0, model, "IC=1")
    x = cards.fresh()
    cards.add(cards.dev("H", d.name+"_shape"), x, 0, resistor, "1")
    if not pop and start + shift > 0:
        # before the saw starts the shape holds its phase-0 value; a series PWL makes up the difference
        hold = points[1][1]
        head = prefix + [(start + tau, v) for tau, v in cycle if tau <= shift]
        fix = []
        for t, v in [(t, v - hold) for t, v in head] + [(start + shift, 0.)]:
            if not fix or fix[-1] != (t, v):
                fix.append((t, v))
        if fix[0][0] > 0:
            fix.insert(0, (0., fix[0][1]))
        if any(v for _, v in fix):
            y = cards.fresh()
            _pwl(cards, (cards.dev("V", d.name+"_start"), y, x), fix, d.pos)
            x = y
    cards.add(nm, p, n, x, 0, "1")


def _linear_simplis(cards, d, nm, p, n, dev, nodes_of):
    """A linear (VALUE / POLY) card: E / H / DC parts in series (voltage card) or G / F / DC parts in parallel
    (current card), the native linear controlled sources of Reference Manual 3.2."""
    from .sources import linear_terms
    const, vterms, iterms = linear_terms(d)
    parts = [("v", nodes_of(a), nodes_of(b), g) for (a, b), g in vterms if g]
    parts += [("i", dev[r], g) for r, g in iterms if g]
    if const or not parts:
        parts.append(("dc", const))
    # the card's own name goes to the first part, whose kind must match the card letter: E / G read voltages, H / F
    # currents (an E card whose terms are all currents gets a zero-gain voltage part as its first part)
    want = "v" if d.kind in ("e", "g") else "i"
    first = next((k for k, q in enumerate(parts) if q[0] == want), None)
    if first is not None:
        parts.insert(0, parts.pop(first))
    elif want == "v":
        parts.insert(0, ("v", 0, 0, 0.))
    voltage = d.kind in ("e", "h")
    x = p
    for k, part in enumerate(parts):
        y = (cards.fresh() if k < len(parts) - 1 else n) if voltage else n
        a = x if voltage else p
        name = nm if k == 0 else None
        if part[0] == "v":
            cards.add(name or cards.dev("E" if voltage else "G", d.name+"_v"), a, y, part[1], part[2], _num(part[3]))
        elif part[0] == "i":
            cards.add(name or cards.dev("H" if voltage else "F", d.name+"_i"), a, y, part[1], _num(part[2]))
        else:
            cards.add(name or cards.dev("V" if voltage else "I", d.name+"_dc"), a, y, "DC", _num(part[1]))
        x = y


def _block_simplis(cards, d, nm, p, n, dev, nodes_of, cap=1., initial=None, states_out=None):
    """LAPLACE / INTEG: SIMPLIS has no transfer-function element (Reference Manual 3.2); the engine's own
    realisation (pwlsim.netlist.tf_realisation: frequency-scaled controllable canonical form) is an exact linear
    ODE of 1 F capacitors (states) fed by G / F sources, and the output y = C x + D u a chain of E / H sources.
    cap: the state capacitance (the G / F gains scaled by it: the same ODE); initial: {(element, state): value} set
    at t = 0 by a RESET; states_out: receives the state nodes."""
    import numpy as np
    from pwlsim.netlist import tf_realisation
    from .sources import laplace_parts
    if d.form == "integ":
        A, B, C, D = np.zeros((1, 1)), np.array([[d.values[0]]]), np.ones((1, 1)), np.zeros((1, 1))
        x0 = [dict(d.params).get("ic", 0.)]
    else:
        num, den = laplace_parts(d)
        num = np.trim_zeros(np.asarray(num, float), "f")
        num = num if num.size else np.zeros(1)
        A, B, C, D, _ = tf_realisation(num, np.trim_zeros(np.asarray(den, float), "f"))
        x0 = [0.] * A.shape[0]
    for (element, k), value in (initial or {}).items():
        if element == d.name:
            x0[k] = value
    if d.kind in ("e", "g"):
        u = ("v", nodes_of(d.nodes[2]), nodes_of(d.nodes[3]))
    else:
        u = ("i", dev[d.refs[0]])
    states = [cards.fresh() for _ in range(A.shape[0])]
    for k, xk in enumerate(states):
        cards.add(cards.dev("C", d.name+f"_x{k}"), xk, 0, _num(cap), "IC="+_num(x0[k]))
        for j, xj in enumerate(states):
            if A[k, j]:
                cards.add(cards.dev("G", d.name+f"_a{k}{j}"), 0, xk, xj, 0, _num(cap * A[k, j]))
        if B[k, 0]:
            if u[0] == "v":
                cards.add(cards.dev("G", d.name+f"_b{k}"), 0, xk, u[1], u[2], _num(cap * B[k, 0]))
            else:
                cards.add(cards.dev("F", d.name+f"_b{k}"), 0, xk, u[1], _num(cap * B[k, 0]))
    if states_out is not None:
        states_out[d.name] = states
    terms = [("v", xk, 0, C[0, k]) for k, xk in enumerate(states) if C[0, k]]
    if D[0, 0]:
        terms.append(("v", u[1], u[2], D[0, 0]) if u[0] == "v" else ("i", u[1], D[0, 0]))
    if not terms:
        terms = [("dc", 0.)]
    out = cards.fresh()
    x = out
    for k, t in enumerate(terms):
        y = cards.fresh() if k < len(terms) - 1 else 0
        if t[0] == "v":
            cards.add(cards.dev("E", d.name+"_y"), x, y, t[1], t[2], _num(t[3]))
        elif t[0] == "i":
            cards.add(cards.dev("H", d.name+"_y"), x, y, t[1], _num(t[2]))
        else:
            cards.add(cards.dev("V", d.name+"_y"), x, y, "DC", "0")
        x = y
    cards.add(nm, p, n, out, 0, "1")


MODE_BLOCK_RELAXATION = 1e-9   # (tol) relaxation time of the mode-block forms as a fraction of the export period
                               # (the SIMPLIS ladder does not refine it): tracking lag u' tau, hold overshoot
                               # gain u tau, leakage of an open side tau / T relative - each below 1e-7 of the scale
                               # for signals that change over the period, under SIMPLIS's 1e-6 print resolution


def _vpwlr(cards, d, stem, a, b, points, v0):
    """a !R VPWLR from a to b whose current (a -> b) is the PWL function of v(a, b) through points, starting on the
    segment (IC, counted from 1) that holds v0; returns its name"""
    model = cards.models.allocate("M_" + stem + "_" + d.name)
    params = [f"NSEG={len(points)-1}"]
    for j, (x, y) in enumerate(points):
        params += [f"X{j}={_num(x)}", f"Y{j}={_num(y)}"]
    cards.add(".MODEL", model, "VPWLR", *params)
    resistor = cards.dev("!R", d.name + "_" + stem)
    segment = min(max(sum(1 for x, _ in points[1:-1] if x <= v0) + 1, 1), len(points) - 1)
    cards.add(resistor, a, b, model, f"IC={segment}")
    return resistor


def _mode_block_simplis(cards, d, nm, p, n, dev, nodes_of, T):
    """The core mode blocks (pwlsim.segments) as a 1 F state x and PWL resistors (VPWLR, Reference Manual 4.2: PWL
    with positive outer slopes), out = x copied by an E / G.  SIMPLIS has no rate limiter or limited integrator
    primitive; both laws are relaxed with tau = MODE_BLOCK_RELAXATION T (K = 1 / tau):
    clamped integrator  x' = gain u - i(x): i(x) = K (x - hi) above hi, K (x - lo) below lo, 0 between (an open side:
                        slope tau / T^2 instead of K); at a limit the state rests beyond it by gain u tau while the
                        control pushes and leaves when it reverses (no windup);
    rate limiter        x' = K e - g(e), e = u - x, g(e) = K e - clip(K e, -fall, rise) (0 between -fall tau and
                        rise tau, slope K outside): x' = clip((u - x) / tau, -fall, rise)."""
    q = dict(d.params)
    tau = MODE_BLOCK_RELAXATION * T
    K = 1. / tau
    state = cards.fresh()
    cards.add(cards.dev("C", d.name + "_x0"), state, 0, "1", "IC=" + _num(q.get("ic", 0.)))
    if mode_block(d) == "rate limiter":
        rise, fall = d.values[:2]
        e, m = cards.fresh(), cards.fresh()
        if d.kind in ("e", "g"):
            cards.add(cards.dev("E", d.name + "_u"), e, m, nodes_of(d.nodes[2]), nodes_of(d.nodes[3]), "1")
        else:
            cards.add(cards.dev("H", d.name + "_u"), e, m, dev[d.refs[0]], "1")
        cards.add(cards.dev("E", d.name + "_x"), m, 0, state, 0, "-1")
        cards.add(cards.dev("G", d.name + "_k"), 0, state, e, 0, _num(K))
        D = max(rise, fall) * tau
        lo_e, hi_e = -fall * tau, rise * tau
        g = _vpwlr(cards, d, "g", e, 0, [(lo_e - D, -K * D), (lo_e, 0.), (hi_e, 0.), (hi_e + D, K * D)], 0.)
        cards.add(cards.dev("F", d.name + "_g"), state, 0, g, "1")
    else:
        gain, lo, hi = d.values[0], q.get("lo", -math.inf), q.get("hi", math.inf)
        if d.kind in ("e", "g"):
            cards.add(cards.dev("G", d.name + "_b"), 0, state, nodes_of(d.nodes[2]), nodes_of(d.nodes[3]), _num(gain))
        else:
            cards.add(cards.dev("F", d.name + "_b"), 0, state, dev[d.refs[0]], _num(gain))
        open_slope = tau / T ** 2
        span = (hi - lo) if math.isfinite(hi - lo) else max(abs(lo) if math.isfinite(lo) else 0.,
                                                              abs(hi) if math.isfinite(hi) else 0., 1.)
        points = []
        if math.isfinite(lo):
            points += [(lo - span, -K * span), (lo, 0.)]
        else:
            points += [(hi - span, -open_slope * span)]
        if math.isfinite(hi):
            points += [(hi, 0.), (hi + span, K * span)]
        else:
            points += [(lo + span, open_slope * span)]
        _vpwlr(cards, d, "clamp", state, 0, points, q.get("ic", 0.))
    cards.add(nm, p, n, state, 0, "1")


def _pulse_shape(cards, d, nm, p, n, pop):
    low, high, delay, rise, fall, width, T = d.values
    if not rise and not fall and 0 < width < T:
        cards.add(nm, p, n, "PUL", "V1="+_num(low), "V2="+_num(high), "FREQ="+_num(1/T),
                  "DRATIO="+_num(width/T), "DELAY="+_num(delay), "OFF_UNTIL_DELAY="+("NO" if pop else "YES"))
        return
    if low == high or (not rise and not fall):
        final = high if width else low
        if pop or delay == 0 or final == low:
            cards.add(nm, p, n, "DC", _num(final))
        else:
            _pwl(cards, (nm, p, n), ((0., low), (delay, low), (delay, final)), d.pos)
        return

    # A normalized sawtooth is the argument of a voltage-defined PWL resistor.
    # The resistor's current has the required shape; end extensions give the
    # strictly positive outer slopes required by the VPWLR model.
    if not fall:
        shift = rise + width
        knots = [(0., low), ((T-shift)/T, low), ((T-width)/T, high), (1., high)]
        clock_delay = delay - (T-shift)
    else:
        knots = [(0., low if rise else high), (rise/T, high), ((rise+width)/T, high),
                 ((rise+width+fall)/T, low), (1., low)]
        clock_delay = delay
    points = []
    for t, y in knots:
        if not points or t > points[-1][0]:
            points.append((t, y))
    # Align the falling-jump clock with the actual first pulse for a delayed start.
    # If the saw is already moving before the pulse, its initial flat part still gives low.
    clock = cards.fresh()
    cards.add(cards.dev("V", d.name+"_phase"), clock, 0, "SAW", "V1=0", "V2=1", "FREQ="+_num(1/T),
              "DELAY="+_num(clock_delay), "OFF_UNTIL_DELAY="+("NO" if pop else "YES"))
    delta = max(1., abs(high), abs(low))
    points = [(-1., points[0][1]-delta), *points, (2., points[-1][1]+delta)]
    model = cards.models.allocate("M_shape_"+d.name)
    params = [f"NSEG={len(points)-1}"]
    for j, (t, y) in enumerate(points):
        params += [f"X{j}={_num(t)}", f"Y{j}={_num(y)}"]
    cards.add(".MODEL", model, "VPWLR", *params)
    resistor = cards.dev("!R", d.name+"_shape")
    cards.add(resistor, clock, 0, model, "IC=1")
    # An instantaneous rising edge has a different value before its first delay.
    if rise == 0 and delay > 0 and not pop:
        x = cards.fresh()
        cards.add(cards.dev("H", d.name+"_shape"), x, 0, resistor, "1")
        y = cards.fresh()
        _pwl(cards, (cards.dev("V", d.name+"_hold"), y, x),
             ((0., low-high), (delay, low-high), (delay, 0.)), d.pos)
        cards.add(nm, p, n, y, 0, "1")
    else:
        cards.add(nm, p, n, resistor, "1")


def _prefix(d, pop):
    if d.kind == "a":
        return "E"
    if d.form in ("sin", "am", "exp") or (d.form == "pwl" and pwl_parts(d)[2] is not None):
        return "E" if d.kind == "v" else "G"
    if d.form == "linear":
        return d.kind.upper()
    if d.form in ("laplace", "integ", "slew"):
        return "E" if d.kind in ("e", "h") else "G"
    if d.form == "pulse":
        lo, hi, td, tr, tf, _, _ = d.values
        if (tr or tf) and lo != hi:
            voltage_control = tr == 0 and td > 0 and not pop
            return (("E" if d.kind == "v" else "G") if voltage_control else ("H" if d.kind == "v" else "F"))
    return "S" if d.kind in ("s", "w") else d.kind.upper()


def write_simplis(value, *, period=None, gates=None, tran_stop=None, r_min=B.R_MIN_DEFAULT):
    """Write only text. Native charge recovery, device models and POP clock come from the bridge.  r_min: the
    resistance written for r_on = 0 (SIMPLIS needs RON > 0; the cross-validation ladder lowers it per level)."""
    deck = as_deck(value, period, gates, tran_stop)
    from . import simplis_discrete
    layer = check_export(deck, "SIMPLIS", simplis_discrete.refusal)
    a = deck.analysis
    is_ac = bool(a and a.kind == "ac")
    pop = bool(a and a.kind in ("steady", "ac"))
    if a and a.kind == "steady":
        # POP holds an aperiodic source at its value at POP entry by itself (SIMPLIS Reference Manual 10.3): with
        # '.steady HOLD' the card is written as it is; without HOLD the engine refuses it, and so does the writer
        check_repeats(deck, ExportError, hold=a.mode == "hold")
    if is_ac:
        deck = freeze_ac(deck)
        mode, count, lo, hi = target_grid(a, "SIMPLIS")
    timed = a or deck.period is not None or any(not isinstance(v, int) for v in deck.gates.values())
    T = .125/hi if is_ac else export_period(deck) if timed else 1.
    ckt = P.Circuit(" ".join((deck.title or "PWL circuit").splitlines()))
    # The bridge allocates nodes named ~gate_... and ~... for its own circuitry.
    # Preserve the separation when a quoted user node has that spelling.
    originals = dict.fromkeys(n for d in deck.elements for n in d.nodes)
    node_ids = Identifiers(originals)
    escaped = {n: node_ids.allocate("user_"+n) for n in originals if n.startswith("~")}
    native_nodes, extra = set(), []
    for d in deck.elements:
        if escaped:
            d = replace(d, nodes=tuple(escaped.get(n, n) for n in d.nodes))
        if d.kind in ("v", "i") and (d.form != "dc" or (is_ac and d.ac)):
            extra.append(d)
        elif d.kind in ("e", "f", "g", "h", "w", "a") or d.form == "voltage" or d.name in layer.gated:
            extra.append(d)
        else:
            if d.kind == "d" and "tau" in dict(d.params) and dict(d.params)["vf"] < 0.:
                raise ExportError(d.pos, f"{d.name}: SIMPLIS charge-recovery export requires nonnegative vf")
            try:
                for val in d.values:
                    if math.isfinite(val):
                        _num(val)
                if d.kind in ("c", "cq", "l"):
                    _num(dict(d.params).get("ic", 0.))
            except B.ExportError as exc:
                raise ExportError(d.pos, str(exc)) from None
            if d.kind in ("v", "i"):
                getattr(ckt, d.kind.upper())(d.name, *d.nodes, d.values[0] if d.values else 0.)
            elif d.kind == "s":
                p = dict(d.params)
                ckt.SW(d.name, *d.nodes, p["ron"], p["roff"], gate=d.refs[0])
            else:
                passive(ckt, d)
            native_nodes.update(d.nodes)
    r_max = B.R_MAX_DEFAULT
    try:
        base = B.export(ckt, T, deck.gates, analysis="pop" if pop else "tran",
                        tran=dict(t_stop=a.values[0] if a and a.kind == "tran" else T), project=False,
                        r_min=r_min, r_max=r_max)
    except B.ExportError as exc:
        raise ExportError(deck.pos, str(exc)) from None
    cards = _Cards(base, native_nodes)
    dev = dict(base.dev)
    for d in extra:
        dev[d.name] = cards.dev(_prefix(d, pop), d.name)
    discrete = None
    if layer:
        from .timing import gate_intervals

        def gate_spans(bit):
            if bit not in deck.gates:
                raise ExportError(deck.pos, f"bit {bit!r} is read by an A card but neither written by one nor a "
                                            "scheduled gate")
            timing = gate_intervals(deck.gates, T)[bit] if deck.period else deck.gates[bit]
            return timing, T
        discrete = simplis_discrete.Context(layer, cards, _num, gate_spans, r_min, r_max, pop=pop)
    reset_cap = simplis_discrete.reset_capacitance(layer) if layer else {}
    for d in extra:
        try:
            nd = tuple(cards.node(n) for n in d.nodes)
            nm = dev[d.name]
            if d.kind == "a":
                discrete.card(d, dev, nm)
            elif d.name in layer.gated:
                discrete.switch(d, nm)
            elif is_ac and d.ac:
                cards.add(nm, *nd, "AC", _num(d.ac[0]), _num(d.ac[1] if len(d.ac) == 2 else 0.))
            elif d.form == "pwl" and pwl_parts(d)[2] is not None:
                _repeat_pwl(cards, d, nm, *nd, pop)
            elif d.form == "pwl":
                delay = pwl_parts(d)[3]
                _pwl(cards, (nm, *nd), zip([t + delay for t in d.values[::2]], d.values[1::2]), d.pos)
            elif d.form == "pulse":
                _pulse_shape(cards, d, nm, *nd, pop)
            elif d.form == "sin":
                _sin(cards, d, nm, *nd, pop)
            elif d.form == "am":
                _am(cards, d, nm, *nd, pop)
            elif d.form == "exp":
                _exp(cards, d, nm, *nd, pop)
            elif d.form == "sffm":
                raise ExportError(d.pos, f"{d.name}: not representable in SIMPLIS: no frequency-modulated source "
                                         "(Reference Manual 3.2 lists DC, SAW, TRI, SQU, PUL, SIN, COS, EXP, PWL)")
            elif d.form == "linear":
                _linear_simplis(cards, d, nm, *nd[:2], dev, cards.node)
            elif mode_block(d):
                _mode_block_simplis(cards, d, nm, *nd[:2], dev, cards.node, T)
            elif d.form in ("laplace", "integ"):
                _block_simplis(cards, d, nm, *nd[:2], dev, cards.node, reset_cap.get(d.name, 1.),
                               layer.initial_states() if layer else None,
                               discrete.block_states if discrete is not None else None)
            elif d.kind in ("e", "g"):
                cards.add(nm, *nd, _num(d.values[0]))
            elif d.kind in ("f", "h"):
                cards.add(nm, *nd, dev[d.refs[0]], _num(d.values[0]))
            else:
                # SIMPLIS needs HYSTWD > 0 and 0 < RON, ROFF < inf (Reference Manual 4.2, simple switch models): no
                # hysteresis is written as the comparators' 1e-9 x max(1, |TH|) (simplis_discrete), r_on = 0 / r_off
                # = inf as r_min / the bridge's r_max
                p = dict(d.params)
                family, key = ("ICSW", "i") if d.kind == "w" else ("VCSW", "v")
                th = p.get(key+"t", 0.)
                hyst = 2*p.get(key+"h", 0.) or 1e-9*max(1., abs(th))
                model = cards.models.allocate("M_sense_"+d.name)
                cards.add(".MODEL", model, family, "RON="+_num(max(p["ron"], r_min)),
                          "ROFF="+_num(min(p["roff"], r_max)), "TH="+_num(th), "HYSTWD="+_num(hyst), "LOGIC=POS")
                ctrl = (dev[d.refs[0]],) if d.kind == "w" else nd[2:]
                cards.add(nm, *nd[:2], *ctrl, model, "IC="+("CLOSE" if p.get("init") else "OPEN"))
        except (B.ExportError, ValueError) as exc:
            if isinstance(exc, ExportError):
                raise
            raise ExportError(d.pos, str(exc)) from None
    if discrete is not None:
        discrete.resets()
    lines = base.text.splitlines()[:-1]
    if a is None:
        lines = [line for line in lines if not line.startswith((".TRAN ", ".OPTIONS ", ".PRINT "))]
    if is_ac:
        where = next(i for i, line in enumerate(lines) if line.startswith(".POP "))
        while where+1 < len(lines) and lines[where+1].startswith("+"):
            where += 1
        # Standalone 8.40 prints both endpoints and counts LIN intervals.
        intervals = max(1, count-1) if mode=="LIN" else count
        lines.insert(where+1, f".AC {mode} {int(intervals)} {_num(lo)} {_num(hi)}")
    notes = ["* " + " ".join(s.splitlines()) for s in base.notes]
    maps = [f"* element {quoted(d.name)} = {dev[d.name]}" for d in extra]
    maps.extend(f"* recovery {quoted(name)} = {aux['nq']} {aux['tau']!r}"
                for name, aux in base.tau_aux.items())
    maps.extend(f"* node {quoted(n)} = {cards.node(escaped.get(n, n))}" for n in originals)
    return "\n".join([*lines, *notes, *maps, *cards.lines, ".END", ""])
