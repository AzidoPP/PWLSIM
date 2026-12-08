"""Regular-sampled PWM with pulse-width limits, as core cards (see guarded.py for the form)."""
from .bits import gate_outputs, sawtooth, triangle
from .signals import linear, positive


def sampled_pwm(ckt, name, period, duty, gate, *, edge="trailing", min_on=0.0, max_duty=1.0, short_pulse="skip",
                phase=0.0, clock=None, complement=None, dead_time=0.0):
    """One pulse per clock from a duty held over the clock period.

    clock None: the clock `name.clock` (phase + k period) and a ZOH `name.duty` sampling the duty expression at its
    edges; clock = an existing clock bit: `duty` is read as it is (a register written at that clock's edges, e.g.
    a DiscretePID output, takes effect at the same edge).  The pulse of width w = min(max(duty, 0), max_duty) *
    period is placed at the start (trailing), end (leading) or centre (double) of the clock period: comparators
    of the held duty against a 0..1 sawtooth (trailing, leading) or a 0..1..0 triangle (double) `name.carrier`,
    while the duty is positive (comparator `name.positive`: a zero duty gives no pulse, also where the carrier
    touches its level), limited to the max_duty window (clock `name.max`).  0 < w < min_on: the pulse is skipped
    (short_pulse='skip', comparator `name.long`) or extended to min_on (short_pulse='extend', window clock
    `name.min` while the duty is positive).  complement / dead_time as guarded_voltage_pwm.
    """
    t = positive(period, "period")
    if edge not in ("trailing", "leading", "double"):
        raise ValueError("edge must be trailing, leading or double")
    if not 0 < max_duty <= 1 or not 0 <= min_on <= max_duty*t:
        raise ValueError("inconsistent pulse-width bounds")
    if short_pulse not in ("skip", "extend"):
        raise ValueError("short_pulse must be skip or extend")
    carrier, pulse = name + ".carrier", name + ".pulse"
    out = dict(carrier=carrier, pulse=pulse, gate=gate)
    if clock is None:
        clock = name + ".clock"
        ckt.Clock(clock, t, offset=phase)
        ckt.ZOH(name + ".duty", duty, clock)
        held = name + ".duty.y0"
    else:
        held = duty
    out["clock"] = clock
    if edge == "double":
        triangle(ckt, carrier, t, phase)
    else:
        sawtooth(ckt, carrier, t, phase)

    def window(label, fraction):
        """a clock high for fraction * period where a pulse of that width lies"""
        start = {"trailing": 0.0, "leading": 1 - fraction, "double": (1 - fraction)/2}[edge]
        ckt.Clock(label, t, offset=phase + start*t, duty=fraction)
        return label

    # the pulse while the held duty covers the carrier position
    if edge == "trailing":
        ckt.Comparator(name + ".cover", linear((1, held), (-1, carrier)))
    else:
        ckt.Comparator(name + ".cover", linear((1, held), (1, carrier), offset=-1.0))
    ckt.Comparator(name + ".positive", linear((1, held)), 0.0)
    terms = [name + ".cover", name + ".positive"]
    if max_duty < 1:
        terms.append(window(name + ".max", max_duty))
    if min_on > 0 and short_pulse == "skip":
        ckt.Comparator(name + ".long", linear((1, held)), min_on/t, init=1)
        terms.append(name + ".long")
    base = name + ".base"
    ckt.Logic(base, "and", terms)
    if min_on > 0 and short_pulse == "extend":
        ckt.Logic(name + ".minimum", "and", [window(name + ".min", min_on/t), name + ".positive"])
        ckt.Logic(pulse, "or", [base, name + ".minimum"])
    else:
        ckt.Logic(pulse, "buf", [base])
    gate_outputs(ckt, name, pulse, gate, complement, dead_time)
    return out
