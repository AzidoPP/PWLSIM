"""SIMPLIS text of a deck.  Native devices, gate schedules and the analyses are written by pwlx.simplis_bridge, every
other card here, all into one pwlx.simplis.cards.DeckBuilder (b)."""
import math

import pwlsim as P
from pwlx import simplis_bridge as B
from pwlx.simplis.cards import R_MIN_DEFAULT, DeckBuilder, ExportError as CardError, fnum

from . import simplis_discrete
from .canonical import as_deck, quoted
from .circuit import passive
from .discrete import check_export
from .export_common import export_period, freeze_ac
from .frequency_export import target_grid
from .syntax import ExportError
from .sources import check_repeats, mode_block, pwl_parts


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


def _chain(b, d, nm, p, n, parts, pop):
    """The card's value as a series chain of native sources between an internal node and ground, copied to the
    card's terminals by an E (voltage card) or G (current card) of gain 1."""
    parts = parts or [("dc", 0.)]
    x = b.internal(d.name)
    b.add(nm, p, n, x, 0, 1)
    for i, (mode, val, *rest) in enumerate(parts):
        y = b.internal(d.name) if i < len(parts)-1 else 0
        v = b.dev("V", d.name + "_" + mode)
        if mode == "dc":
            b.add(v, x, y, "DC", val)
        elif mode == "hold":
            delay = rest[1]
            b.pwl_source(v, x, y, [(0., val), (delay, val), (delay, 0.)])
        else:
            f, delay, damping = rest
            b.add(v, *((x, y) if val > 0 else (y, x)), mode, VOFFSET=0, APEAK=abs(val), FREQ=f, TDELAY=delay,
                  OFF_UNTIL_DELAY="NO" if pop else "YES", DAMP_COEF=damping)
        x = y


def _sin(b, d, nm, p, n, pop):
    off, amp, f, delay, damping, phase = (*d.values, 0., 0., 0.)[:6]
    parts = _sine_terms(amp, f, phase, delay, damping, not pop)
    if off:
        parts.append(("dc", off))
    _chain(b, d, nm, p, n, parts, pop)


def _am(b, d, nm, p, n, pop):
    """AM = carrier + two side bands, three exact sines (VMA sin a sin b = VMA/2 [cos(b-a) - cos(b+a)]), each
    0 before TD like the card (the offset VO holds there)."""
    vo, vmo, vma, fm, fc, td, phm, phc = (*d.values, 0., 0., 0.)[:8]
    parts = _sine_terms(vmo, fc, phc, td, 0., False)
    parts += _sine_terms(vma/2, fc - fm, phc - phm + 90., td, 0., False)
    parts += _sine_terms(vma/2, fc + fm, phc + phm - 90., td, 0., False)
    if vo:
        parts.append(("dc", vo))
    _chain(b, d, nm, p, n, parts, pop)


def _exp(b, d, nm, p, n, pop):
    """SPICE EXP = V1 + (V2 - V1) [1 - e^{-(t-TD1)/TAU1}] (t > TD1) - (V2 - V1) [1 - e^{-(t-TD2)/TAU2}] (t > TD2).
    The SIMPLIS EXP (Reference Manual 3.2, 'Aperiodic exponential pulse sources') is a different law after its
    fall delay: it decays from s(DELAY_F) to V1, while the SPICE rise keeps running underneath. So the card is two
    SIMPLIS EXP sources that never fall within any analysis (DELAY_F = 1e12 s), each one of the two SPICE terms,
    in series with DC V1."""
    v1, v2, td1, tau1, td2, tau2 = d.values
    x, y, z = b.internal(d.name), b.internal(d.name), b.internal(d.name)
    b.add(nm, p, n, x, 0, 1)
    for plus, minus, amp, td, tau in ((x, y, v2 - v1, td1, tau1), (y, z, v1 - v2, td2, tau2)):
        b.add(b.dev("V", d.name + "_exp"), plus, minus, "EXP", V1=0, V2=amp, DELAY_R=td, DELAY_F=1e12, TAU_R=tau,
              TAU_F=tau)
    b.add(b.dev("V", d.name + "_dc"), z, 0, "DC", v1)


def _shaped(b, d, points, period, delay, pop):
    """a !R VPWLR whose current is the waveform `points` ((phase 0 .. 1, value), at most the wrap jumps): a sawtooth
    of the period is its voltage, end extensions give the positive outer slopes the model needs (Reference Manual 3.2
    'Sawtooth sources', 4.2 VPWLR).  Returns the device name."""
    delta = max(1., *(abs(v) for _, v in points))
    points = [(-1., points[0][1]-delta), *points, (2., points[-1][1]+delta)]
    clock = b.internal(d.name)
    b.sawtooth(b.dev("V", d.name+"_phase"), clock, period, delay, running=pop)
    return b.pwl_resistor(d.name+"_shape", clock, 0, points)


def _repeat_pwl(b, d, nm, p, n, pop):
    """A repeating PWL (R=): one SAW of the cycle period drives a VPWLR whose characteristic is the cycle; the saw
    restarts at the cycle's one instantaneous jump (if any), so the jump is exact. A one-shot PWL in series supplies
    the start before the cycle. More than one jump per cycle has no exact single-saw form: not representable."""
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
    base = 0.
    if jumps:
        k = jumps[0]
        base = pts[k][0]
        pts = pts[k:] + [(t + period, v) for t, v in pts[1:k]]
    # the cycle seen from the saw: phase 0 = the jump's right value, phase 1 = its left value
    shift = math.fmod(base, period)
    resistor = _shaped(b, d, [((t - base) / period, v) for t, v in pts], period, start + shift, pop)
    x = b.internal(d.name)
    b.add(b.dev("H", d.name+"_shape"), x, 0, resistor, 1)
    if not pop and start + shift > 0:
        # before the saw starts the shape holds its phase-0 value; a series PWL makes up the difference
        hold = pts[0][1]
        head = prefix + [(start + tau, v) for tau, v in cycle if tau <= shift]
        fix = []
        for t, v in [(t, v - hold) for t, v in head] + [(start + shift, 0.)]:
            if not fix or fix[-1] != (t, v):
                fix.append((t, v))
        if fix[0][0] > 0:
            fix.insert(0, (0., fix[0][1]))
        if any(v for _, v in fix):
            y = b.internal(d.name)
            b.pwl_source(b.dev("V", d.name+"_start"), y, x, fix)
            x = y
    b.add(nm, p, n, x, 0, 1)


def _linear_simplis(b, d, nm, p, n, dev):
    """A linear (VALUE / POLY) card: E / H / DC parts in series (voltage card) or G / F / DC parts in parallel
    (current card), the native linear controlled sources of Reference Manual 3.2."""
    from .sources import linear_terms
    const, vterms, iterms = linear_terms(d)
    parts = [("v", (b.node(x), b.node(y), g)) for (x, y), g in vterms if g]
    parts += [("i", (dev[r], g)) for r, g in iterms if g]
    if const or not parts:
        parts.append(("dc", ("DC", const)))
    # the card's own name goes to the first part, whose kind must match the card letter: E / G read voltages, H / F
    # currents (an E card whose terms are all currents gets a zero-gain voltage part as its first part)
    want = "v" if d.kind in ("e", "g") else "i"
    first = next((k for k, q in enumerate(parts) if q[0] == want), None)
    if first is not None:
        parts.insert(0, parts.pop(first))
    elif want == "v":
        parts.insert(0, ("v", (0, 0, 0.)))
    voltage = d.kind in ("e", "h")
    letters = dict(v="E", i="H", dc="V") if voltage else dict(v="G", i="F", dc="I")
    x = p
    for k, (kind, fields) in enumerate(parts):
        y = b.internal(d.name) if voltage and k < len(parts) - 1 else n
        b.add(nm if k == 0 else b.dev(letters[kind], f"{d.name}_{kind}"), x, y, *fields)
        x = y if voltage else p


def _block_simplis(b, d, nm, p, n, dev, cap=1., initial=None, states_out=None):
    """LAPLACE / INTEG: SIMPLIS has no transfer-function element (Reference Manual 3.2); the engine's own
    realisation (pwlsim.netlist.tf_realisation: frequency-scaled controllable canonical form) is an exact linear
    ODE of 1 F capacitors (states) fed by G / F sources, and the output y = C x + D u a chain of E / H sources.
    cap: the state capacitance (the G / F gains scaled by it: the same ODE); initial: {(element, state): value} set
    at t = 0 by a RESET; states_out: receives the state nodes."""
    import numpy as np
    from pwlsim.netlist import tf_realisation
    from .sources import laplace_parts
    if d.form == "integ":
        A, B_, C, D = np.zeros((1, 1)), np.array([[d.values[0]]]), np.ones((1, 1)), np.zeros((1, 1))
        x0 = [dict(d.params).get("ic", 0.)]
    else:
        num, den = laplace_parts(d)
        num = np.trim_zeros(np.asarray(num, float), "f")
        num = num if num.size else np.zeros(1)
        A, B_, C, D, _ = tf_realisation(num, np.trim_zeros(np.asarray(den, float), "f"))
        x0 = [0.] * A.shape[0]
    for (element, k), value in (initial or {}).items():
        if element == d.name:
            x0[k] = value
    current, voltage, u = _input(b, d, dev)
    states = [b.internal(f"{d.name}_x{k}") for k in range(A.shape[0])]
    for k, xk in enumerate(states):
        b.add(b.dev("C", d.name+f"_x{k}"), xk, 0, cap, IC=x0[k])
        for j, xj in enumerate(states):
            if A[k, j]:
                b.add(b.dev("G", d.name+f"_a{k}{j}"), 0, xk, xj, 0, cap * A[k, j])
        if B_[k, 0]:
            b.add(b.dev(current, d.name+f"_b{k}"), 0, xk, *u, cap * B_[k, 0])
    if states_out is not None:
        states_out[d.name] = states
    terms = [("E", xk, 0, C[0, k]) for k, xk in enumerate(states) if C[0, k]]
    if D[0, 0]:
        terms.append((voltage, *u, D[0, 0]))
    x = out = b.internal(d.name)
    for k, (letter, *fields) in enumerate(terms or [("V", "DC", 0)]):
        y = b.internal(d.name) if k < len(terms) - 1 else 0
        b.add(b.dev(letter, d.name+"_y"), x, y, *fields)
        x = y
    b.add(nm, p, n, out, 0, 1)


def _input(b, d, dev):
    """(keyword of the current source, keyword of the voltage source, control fields) that read a controlled card's
    input: G / E and two nodes for E and G cards, F / H and a device for F and H cards"""
    if d.kind in ("e", "g"):
        return "G", "E", (b.node(d.nodes[2]), b.node(d.nodes[3]))
    return "F", "H", (dev[d.refs[0]],)


MODE_BLOCK_RELAXATION = 1e-9   # (tol) relaxation time of the mode-block forms as a fraction of the export period
                               # (the SIMPLIS ladder does not refine it): tracking lag u' tau, hold overshoot
                               # gain u tau, leakage of an open side tau / T relative - each below 1e-7 of the scale
                               # for signals that change over the period, under SIMPLIS's 1e-6 print resolution


def _mode_block_simplis(b, d, nm, p, n, dev, T):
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
    current, voltage, u = _input(b, d, dev)
    state, x0 = b.internal(d.name + "_x0"), q.get("ic", 0.)
    b.add(b.dev("C", d.name + "_x0"), state, 0, 1, IC=x0)
    if mode_block(d) == "rate limiter":
        rise, fall = d.values[:2]
        e, m = b.internal(d.name), b.internal(d.name)
        b.add(b.dev(voltage, d.name + "_u"), e, m, *u, 1)
        b.add(b.dev("E", d.name + "_x"), m, 0, state, 0, -1)
        b.add(b.dev("G", d.name + "_k"), 0, state, e, 0, K)
        D = max(rise, fall) * tau
        lo_e, hi_e = -fall * tau, rise * tau
        g = b.pwl_resistor(d.name + "_g", e, 0, [(lo_e - D, -K * D), (lo_e, 0.), (hi_e, 0.), (hi_e + D, K * D)], 0.)
        b.add(b.dev("F", d.name + "_g"), state, 0, g, 1)
    else:
        gain, lo, hi = d.values[0], q.get("lo", -math.inf), q.get("hi", math.inf)
        b.add(b.dev(current, d.name + "_b"), 0, state, *u, gain)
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
        b.pwl_resistor(d.name + "_clamp", state, 0, points, x0)
    b.add(nm, p, n, state, 0, 1)


def _pulse_shape(b, d, nm, p, n, pop):
    low, high, delay, rise, fall, width, T = d.values
    if not rise and not fall and 0 < width < T:
        b.add(nm, p, n, "PUL", V1=low, V2=high, FREQ=1/T, DRATIO=width/T, DELAY=delay,
              OFF_UNTIL_DELAY="NO" if pop else "YES")
        return
    if low == high or (not rise and not fall):
        final = high if width else low
        if pop or delay == 0 or final == low:
            b.add(nm, p, n, "DC", final)
        else:
            b.pwl_source(nm, p, n, [(0., low), (delay, low), (delay, final)])
        return
    # the falling-jump clock is aligned with the actual first pulse for a delayed start: if the saw is already moving
    # before the pulse, its initial flat part still gives low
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
    resistor = _shaped(b, d, points, T, clock_delay, pop)
    # An instantaneous rising edge has a different value before its first delay.
    if rise == 0 and delay > 0 and not pop:
        x, y = b.internal(d.name), b.internal(d.name)
        b.add(b.dev("H", d.name+"_shape"), x, 0, resistor, 1)
        b.pwl_source(b.dev("V", d.name+"_hold"), y, x, [(0., low-high), (delay, low-high), (delay, 0.)])
        b.add(nm, p, n, y, 0, 1)
    else:
        b.add(nm, p, n, resistor, 1)


def _keyword(d, pop):
    """keyword letter of the device that carries the card's name"""
    if d.kind == "a":
        return "E"
    if d.form in ("sin", "am", "exp") or (d.form == "pwl" and pwl_parts(d)[2] is not None):
        return "E" if d.kind == "v" else "G"
    if d.form in ("laplace", "integ", "slew"):
        return "E" if d.kind in ("e", "h") else "G"
    if d.form == "pulse":
        lo, hi, td, tr, tf, _, _ = d.values
        if (tr or tf) and lo != hi:
            voltage_control = tr == 0 and td > 0 and not pop
            return (("E" if d.kind == "v" else "G") if voltage_control else ("H" if d.kind == "v" else "F"))
    return "S" if d.kind in ("s", "w") else d.kind.upper()


def _sensed_switch(b, d, nm, nd, dev):
    p = dict(d.params)
    key = "i" if d.kind == "w" else "v"
    model = b.switch_model("sense_"+d.name, *b.bounded(p["ron"], p["roff"]), p.get(key+"t", 0.), 2*p.get(key+"h", 0.),
                           current=d.kind == "w")
    control = (dev[d.refs[0]],) if d.kind == "w" else nd[2:]
    b.add(nm, *nd[:2], *control, model, IC="CLOSE" if p.get("init") else "OPEN")


def write_simplis(value, *, period=None, gates=None, tran_stop=None, r_min=R_MIN_DEFAULT):
    """Write only text.  r_min: the resistance written for r_on = 0 (SIMPLIS needs RON > 0; the cross-validation
    ladder lowers it per level)."""
    deck = as_deck(value, period, gates, tran_stop)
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
    title = " ".join((deck.title or "PWL circuit").splitlines())
    nodes = dict.fromkeys(n for d in deck.elements for n in d.nodes)
    b = DeckBuilder("pwlsim circuit " + title, nodes, r_min)
    ckt, extra = P.Circuit(title), []
    for d in deck.elements:
        if (d.kind in ("v", "i") and (d.form != "dc" or (is_ac and d.ac))
                or d.kind in ("e", "f", "g", "h", "w", "a") or d.form == "voltage" or d.name in layer.gated):
            extra.append(d)
            continue
        if d.kind == "d" and "tau" in dict(d.params) and dict(d.params)["vf"] < 0.:
            raise ExportError(d.pos, f"{d.name}: SIMPLIS charge-recovery export requires nonnegative vf")
        try:
            for val in (*d.values, dict(d.params).get("ic", 0.)):
                if math.isfinite(val):
                    fnum(val)
        except CardError as exc:
            raise ExportError(d.pos, str(exc)) from None
        if d.kind in ("v", "i"):
            getattr(ckt, d.kind.upper())(d.name, *d.nodes, d.values[0] if d.values else 0.)
        elif d.kind == "s":
            p = dict(d.params)
            ckt.SW(d.name, *d.nodes, p["ron"], p["roff"], gate=d.refs[0])
        else:
            passive(ckt, d)
    try:
        scheduled = [e.p["gate"] for e in ckt.elements if e.kind == "SW"]
        spans = B.schedule_intervals({g: deck.gates.get(g, 0) for g in scheduled}, T, sorted(set(scheduled)))
        native = B.emit_circuit(b, ckt, B.emit_gates(b, T, spans))
    except CardError as exc:
        raise ExportError(deck.pos, str(exc)) from None
    dev = {**native.dev, **{d.name: b.dev(_keyword(d, pop), d.name) for d in extra}}
    discrete = simplis_discrete.Context(layer, b, deck, T, pop=pop)
    reset_cap = simplis_discrete.reset_capacitance(layer)
    for d in extra:
        try:
            nd = tuple(b.node(n) for n in d.nodes)
            nm = dev[d.name]
            if d.kind == "a":
                discrete.card(d, dev, nm)
            elif d.name in layer.gated:
                discrete.switch(d, nm)
            elif is_ac and d.ac:
                b.add(nm, *nd, "AC", d.ac[0], d.ac[1] if len(d.ac) == 2 else 0)
            elif d.form == "pwl" and pwl_parts(d)[2] is not None:
                _repeat_pwl(b, d, nm, *nd, pop)
            elif d.form == "pwl":
                times, values, _, delay = pwl_parts(d)
                b.pwl_source(nm, *nd, [(t + delay, y) for t, y in zip(times, values)])
            elif d.form in ("pulse", "sin", "am", "exp"):
                dict(pulse=_pulse_shape, sin=_sin, am=_am, exp=_exp)[d.form](b, d, nm, *nd, pop)
            elif d.form == "sffm":
                raise ExportError(d.pos, f"{d.name}: not representable in SIMPLIS: no frequency-modulated source "
                                         "(Reference Manual 3.2 lists DC, SAW, TRI, SQU, PUL, SIN, COS, EXP, PWL)")
            elif d.form == "linear":
                _linear_simplis(b, d, nm, *nd[:2], dev)
            elif mode_block(d):
                _mode_block_simplis(b, d, nm, *nd[:2], dev, T)
            elif d.form in ("laplace", "integ"):
                _block_simplis(b, d, nm, *nd[:2], dev, reset_cap.get(d.name, 1.), layer.initial_states(),
                               discrete.block_states)
            elif d.kind in ("e", "f", "g", "h"):
                b.add(nm, *nd[:2], *_input(b, d, dev)[2], d.values[0])
            else:
                _sensed_switch(b, d, nm, nd, dev)
        except (CardError, ValueError) as exc:
            if isinstance(exc, ExportError):
                raise
            raise ExportError(d.pos, str(exc)) from None
    discrete.resets()
    if a is not None:
        # Standalone 8.40 prints both endpoints and counts LIN intervals.
        ac = dict(sweep=mode, n=max(1, count-1) if mode == "LIN" else count, f1=lo, f2=hi) if is_ac else None
        B.emit_analyses(b, T, pop={} if pop else None, ac=ac, tran=None if pop else dict(t_stop=a.values[0]),
                        edges=[t for iv in spans.values() if not isinstance(iv, str) for s, w in iv for t in (s, s + w)])
    b.comments += ["* " + " ".join(note.splitlines()) for note in native.notes]
    b.comments += [f"* element {quoted(d.name)} = {dev[d.name]}" for d in extra]
    b.comments += [f"* recovery {quoted(name)} = {aux['nq']} {aux['tau']!r}" for name, aux in native.tau_aux.items()]
    b.comments += [f"* node {quoted(n)} = {b.node(n)}" for n in nodes]
    return b.text()
