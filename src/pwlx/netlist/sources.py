"""Source cards as exact core source laws (pwlsim.Sine, Pulse, PWL, Exp, AM, FM).

One definition of every source form for the engine and for the writers:
  law(d, steady=False, stop=None)    the core law (or a number) of a V / I card
  steady_view(deck)                  the deck a periodic steady state sees: aperiodic sources held at their
                                     orbit-start value when the analysis says HOLD, periodic ones unchanged
  periodic(d), value_at(d, t)        classification and the value of the card's waveform at a time
  linear_terms(d)                    (constant, [((a, b), g)], [(sense, g)]) of any linear controlled source
  arguments(d), jump_table(d, steady), realisation(d)   what the tool writers read from a card: its arguments with the
                                     defaults, a repeating waveform as a table, a block as a state-space system

Netlist conventions (GRAMMAR.md): before its delay SIN holds its initial phase value (offset + A sin(phase));
PULSE holds V1, PWL its first value (the whole table moved by TD), EXP V1, SFFM and AM their offset VO. In a
periodic steady state a periodic source is its established repeating waveform (the delay only fixes the phase:
SIMPLIS POP with OFF_UNTIL_DELAY=NO, SIMPLIS Reference Manual 3.2 'Sawtooth sources' and 10.3).
"""
import math

from .syntax import ElaborationError

# SFFM is not an exponential polynomial: it is tabulated with this stated relative error (cubic Hermite pieces,
# pwlsim.FM / Tabulated); the achieved sampled error is reported in the result info ('tabulation').
SFFM_RTOL = 1e-10


def _fold(delay, period):
    """A delay as an equivalent non-positive delay of the same periodic waveform (no 'before delay' part)."""
    if delay <= 0:
        return delay
    return math.fmod(delay, period) - period


def arguments(d):
    """all arguments of a SIN (VO VA FREQ TD THETA PHASE), SFFM (VO VA FC MDI FS TD PHASEM PHASEC) or AM (VO VMO VMA FM
    FC TD PHASEM PHASEC) card, the ones left out as 0.  (The general-form line of the ngspice 46 manual 4.1.5 names
    the third value of SFFM FM; the installed ngspice-46 uses it as the carrier, the classic SPICE order.)"""
    return (*d.values, 0., 0., 0.)[:6 if d.form == "sin" else 8]


def pwl_parts(d):
    """(times, values, repeat, delay) of a PWL card; repeat None when the table runs once."""
    p = dict(d.params)
    r = p.get("r", -1.)
    return list(d.values[::2]), list(d.values[1::2]), (None if r == -1 else r), p.get("td", 0.)


def jump_table(d, steady):
    """(prefix, cycle, start, period) of a PULSE or repeating PWL card: prefix = absolute (t, v) points before the
    first cycle, cycle = (tau, v) over one period from tau = 0 to the period, equal times = an instantaneous jump."""
    if d.form == "pulse":
        low, high, delay, rise, fall, width, period = d.values
        cycle = [(0., low), (rise, high), (rise+width, high), (min(period, rise+width+fall), low), (period, low)]
        start = math.fmod(delay, period) - period if steady and delay > 0 else delay
        return ([(0., low)] if start > 0 else []), cycle, start, period
    times, values, repeat, delay = pwl_parts(d)
    j = times.index(repeat)
    period = times[-1] - repeat
    cycle = [(t - repeat, v) for t, v in zip(times[j:], values[j:])]
    if steady:
        return [], cycle, math.fmod(delay + repeat, period) - period if delay + repeat > 0 else 0., period
    return [(t + delay, v) for t, v in zip(times[:j], values[:j])], cycle, delay + repeat, period


def periodic(d):
    """True for a card whose waveform repeats forever (possibly after a one-shot start)."""
    if d.form in ("pulse", "am"):
        return True
    if d.form == "sin":
        return arguments(d)[4] == 0
    if d.form == "pwl":
        return pwl_parts(d)[2] is not None
    if d.form == "sffm":
        return True
    return d.form == "dc"


def _pwl_law(P, d, steady):
    times, values, repeat, delay = pwl_parts(d)
    if repeat is None:
        return P.PWL(times, values, delay=delay)
    j = times.index(repeat)
    period = times[-1] - repeat
    tail = P.PWL([t - repeat for t in times[j:]], values[j:], period=period,
                 delay=_fold(delay + repeat, period) if steady else delay + repeat)
    if j == 0 or steady:
        return tail
    # the one-shot start [0, r) as a law that is 0 from r on, plus the repeating part delayed by r
    head = P.PWL(times[:j + 1], [v - values[j] for v in values[:j + 1]], delay=delay)
    return head + tail


def law(d, steady=False, stop=None):
    """The exact core law of a V / I card (a float for DC). steady: periodic sources as their established
    repeating waveform. stop: the transient end (needed only by an SFFM whose FC / FM is not rational)."""
    import pwlsim as P
    v = d.values
    if d.form == "dc":
        return v[0] if v else 0.
    if d.form == "pulse":
        low, high, delay, rise, fall, width, period = v
        return P.Pulse(low, high, _fold(delay, period) if steady else delay, rise, fall, width, period)
    if d.form == "sin":
        offset, amplitude, frequency, delay, damping, phase = arguments(d)
        if steady and not damping:
            return P.Sine(amplitude, frequency, offset, phase - 360. * frequency * delay)
        return P.Sine(amplitude, frequency, offset, phase, delay, damping, before="phase")
    if d.form == "pwl":
        return _pwl_law(P, d, steady)
    if d.form == "exp":
        v1, v2, td1, tau1, td2, tau2 = v
        return P.Exp(v1, v2, td1, tau1, td2, tau2)
    if d.form == "am":
        vo, vmo, vma, fm, fc, td, phm, phc = arguments(d)
        if steady:
            return P.AM(vo, vmo, vma, fm, fc, 0., phm - 360. * fm * td, phc - 360. * fc * td)
        return P.AM(vo, vmo, vma, fm, fc, td, phm, phc)
    if d.form == "sffm":
        vo, va, fc, mdi, fm, td, phm, phc = arguments(d)
        from pwlsim.waveforms import rational_approx
        pq = rational_approx(fc / fm, 1e-12, 10000)
        if pq is not None:
            w = P.FM(vo, va, fc, fm, mdi, _fold(td, pq[1] / fm) if steady else td, phm, phc, rtol=SFFM_RTOL)
            if steady:
                return w
        else:
            if steady:
                raise ElaborationError(d.pos, f"{d.name}: SFFM with an irrational FC/FM ratio never repeats; "
                                              "use a transient")
            if stop is None or stop <= td:
                return vo
            w = P.FM(vo, va, fc, fm, mdi, td, phm, phc, rtol=SFFM_RTOL, span=(td, stop))
        # the tabulated law holds its first value before TD; the card holds VO there (as AM and ngspice SFFM
        # with VO = 0): one scheduled step at TD removes the difference
        first = va * math.sin(mdi * math.sin(math.radians(phm)) + math.radians(phc))
        if td > 0 and first and not steady:
            info = dict(w.info)
            w = w + P.Steps([td], [0.], initial=-first)
            w.info.update(info)
        return w
    raise ElaborationError(d.pos, f"{d.name}: unsupported source form {d.form!r}")


def value_at(d, t, steady=False):
    """Value of the card's waveform at time t (right limit)."""
    w = law(d, steady)
    return float(w) if isinstance(w, (int, float)) else float(w.value(t))


def steady_view(deck):
    """The deck a periodic steady state sees. With '.steady HOLD' every aperiodic source becomes a DC source at
    its value at the orbit start t = 0 (SIMPLIS POP: 'aperiodic sources are held at their value at POP entry',
    SIMPLIS Reference Manual 10.3); the engine does the same (steady_state(aperiodic='hold')), the writers give
    the tools without hold semantics (ngspice, PLECS) the held value. Without HOLD the deck is returned as it is
    (the engine refuses an aperiodic source; the SIMPLIS writer refuses it as well)."""
    from dataclasses import replace
    a = deck.analysis
    if not a or a.kind != "steady" or a.mode != "hold":
        return deck
    out = []
    for d in deck.elements:
        if d.kind in ("v", "i") and d.form != "dc" and not periodic(d):
            d = replace(d, form="dc", values=(value_at(d, 0.),), params=())
        out.append(d)
    return replace(deck, elements=tuple(out))


def linear_terms(d):
    """(constant, [((a, b), gain)], [(sense, gain)]) of an E / F / G / H card in the classic or linear form."""
    if d.form == "linear":
        nv = len(d.nodes) // 2 - 1
        pairs = list(zip(d.nodes[2::2], d.nodes[3::2]))
        return d.values[0], list(zip(pairs, d.values[1:1 + nv])), list(zip(d.refs, d.values[1 + nv:]))
    if d.form == "":
        if d.kind in ("e", "g"):
            return 0., [((d.nodes[2], d.nodes[3]), d.values[0])], []
        return 0., [], [(d.refs[0], d.values[0])]
    raise ValueError(d.form)


def laplace_parts(d):
    """(numerator, denominator) in descending powers of s of a LAPLACE card"""
    m = int(dict(d.params)["nnum"])
    return list(d.values[:m]), list(d.values[m:])


def realisation(d, initial=None):
    """(A, B, C, D, x0) of a LAPLACE or INTEG card, x' = A x + B u, y = C x + D u: the engine's own state form
    (pwlsim.netlist.tf_realisation: frequency-scaled controllable canonical form).  initial: {(element, state): value}
    of the states a RESET at t = 0 sets (start-inclusive)."""
    import numpy as np
    from pwlsim.netlist import tf_realisation
    if d.form == "integ":
        A, B, C, D = np.zeros((1, 1)), np.array([[d.values[0]]]), np.ones((1, 1)), np.zeros((1, 1))
        x0 = [dict(d.params).get("ic", 0.)]
    else:
        num, den = (np.trim_zeros(np.asarray(p, float), "f") for p in laplace_parts(d))
        A, B, C, D, _ = tf_realisation(num if num.size else np.zeros(1), den)
        x0 = [0.] * A.shape[0]
    for (element, k), value in (initial or {}).items():
        if element == d.name:
            x0[k] = value
    return A, B, C, D, x0


def mode_block(d):
    """the core mode block of a controlled card ('clamped integrator': INTEG with LO / HI, 'rate limiter': SLEW), or
    None"""
    if d.form == "slew":
        return "rate limiter"
    if d.form == "integ" and {"lo", "hi"} & set(dict(d.params)):
        return "clamped integrator"
    return None


def control_input(d):
    """The input expression {output: coefficient} of a LAPLACE / INTEG / SLEW card"""
    if d.kind in ("e", "g"):
        a, b = d.nodes[2:4]
        out = {}
        if a != "0":
            out[f"v({a})"] = 1.
        if b != "0":
            out[f"v({b})"] = out.get(f"v({b})", 0.) - 1.
        return out
    return {d.refs[0] + ".i": 1.}


def periods(d):
    """Repeat periods of the generator components of a periodic card (the orbit must contain each)."""
    if d.form == "pulse":
        return [d.values[6]]
    if d.form == "sin":
        return [1. / d.values[2]]
    if d.form == "pwl":
        times, _, repeat, _ = pwl_parts(d)
        return [times[-1] - repeat]
    if d.form == "am":
        _, _, _, fm, fc, *_ = arguments(d)
        return [1. / f for f in (fc, abs(fc - fm), fc + fm) if f]
    if d.form == "sffm":
        from pwlsim.waveforms import rational_approx
        _, _, fc, _, fm, *_ = arguments(d)
        pq = rational_approx(fc / fm, 1e-12, 10000)
        return [pq[1] / fm] if pq else [math.inf]
    return []


def check_repeats(deck, error, hold=False):
    """For a tool whose periodic analysis runs over the deck period only (SIMPLIS POP from the bridge's clock):
    every periodic source must repeat within that period; aperiodic sources must have been held (steady_view)."""
    for d in deck.elements:
        if d.kind not in ("v", "i") or d.form == "dc":
            continue
        if not periodic(d):
            if hold:
                continue
            raise error(d.pos, f"{d.name}: an aperiodic source in a periodic steady state; '.steady HOLD' holds it "
                               "at its orbit-start value")
        for P in periods(d):
            cycles = deck.period / P
            if (not math.isfinite(cycles) or round(cycles) < 1
                    or abs(cycles - round(cycles)) > 1e-12 * max(1., abs(cycles))):
                raise error(d.pos, f"{d.name}: source must repeat over the declared period")
