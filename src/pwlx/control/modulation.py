"""Native comparator-driven modulators. Each returned GateControl can run transient or shooting."""
import math
import pwlsim as P

from .signals import linear, normalized, positive
from .carrier import check_gate_names, ramp_source
from .compensator import compensate
from .gates import Crossing, GateControl


def _pair(name, signal, direction, gate, on, complement, dead):
    """Turn a device off at the crossing and its partner on after dead seconds."""
    first = Crossing(name, signal, gate, on, direction, dead if on else 0)
    if complement is None:
        if dead:
            raise ValueError("dead_time requires a complementary gate")
        return (first,)
    if complement == gate:
        raise ValueError("a complementary gate must be distinct")
    return (first, Crossing(name + ".other", signal, complement, 1-on, direction, 0 if on else dead))


def voltage_pwm(ckt, name, period, command, gate, *, edge="trailing", low=0.0, high=1.0,
                phase=0.0, complement=None, dead_time=0.0):
    """PWM for an analog command in the carrier range (strict interior for native crossings).

    A command d=(command-low)/(high-low) gives high intervals [0,d), [1-d,1) or
    [(1-d)/2,(1+d)/2) in local clock phase. A complementary leg needs both
    intervals longer than dead_time. All turn-offs are immediate.
    """
    if edge not in ("trailing", "leading", "double"):
        raise ValueError("edge must be trailing, leading or double")
    if not math.isfinite(dead_time) or dead_time < 0 or (dead_time and complement is None) or complement == gate:
        raise ValueError("dead_time needs a distinct complementary gate and a nonnegative finite delay")
    check_gate_names(name+".carrier", (gate, complement))
    d = normalized(command, low, high)
    ramp = ramp_source(ckt, name + ".carrier", period, phase=phase)
    u = ramp.signal
    if edge == "trailing":
        rise, fall = ramp.clock, linear((1, u), (-1, d))
    elif edge == "leading":
        rise, fall = linear((1, u), (1, d), offset=-1), ramp.clock
    else:
        rise = linear((2, u), (1, d), offset=-1)
        fall = linear((2, u), (-1, d), offset=-1)
    # For a start at phase zero, seed a clocked output on its right-hand side.
    on0 = int(edge == "trailing" and phase % period == 0 and dead_time == 0)
    gates = {**ramp.gates, gate: on0}
    if complement is not None:
        gates[complement] = int(not on0 and dead_time == 0)
    rise_actions = _pair(name + ".rise", rise, 1, gate, 1, complement, dead_time)
    fall_actions = _pair(name + ".fall", fall, 1, gate, 0, complement, dead_time)
    return GateControl(gates, rise_actions + fall_actions)


def current_mode(ckt, name, period, sense, command, gate, *, mode="peak", slope=0.0,
                 max_interval=1.0, phase=0.0, delay=0.0):
    """Clock-set peak or clock-reset valley control. Sense and command use the same units.

    slope is the nonnegative artificial slope in sense-units/s. max_interval is the
    largest clock-to-trip fraction (on in peak mode, off in valley mode). The fixed
    comparator delay is transport delay. Native trips observe the entire cycle.
    """
    t = positive(period, "period")
    if mode not in ("peak", "valley") or not 0 < max_interval <= 1:
        raise ValueError("choose peak or valley and a max_interval in (0,1]")
    if not all(math.isfinite(v) and v >= 0 for v in (slope, delay)) or not math.isfinite(phase):
        raise ValueError("finite phase and nonnegative finite slope and delay required")
    peak = mode == "peak"
    margin = linear((1, sense), (-1, command))
    gates, trips = {}, []
    if slope or max_interval == 1:
        check_gate_names(name+".slope", (gate,))
        ramp = ramp_source(ckt, name + ".slope", t, phase=phase)
        gates.update(ramp.gates)
        margin = linear((1, margin), (slope*t if peak else -slope*t, ramp.signal))
    if max_interval == 1:
        gates[gate] = int(peak if phase % t == 0 else not peak)
        trips.append(Crossing(name+".clock", ramp.clock, gate, int(peak)))
    else:
        gates[gate] = [(phase, phase+max_interval*t)] if peak else [(phase+max_interval*t, phase+t)]
    trips.append(Crossing(name+".trip", margin, gate, int(not peak), 1 if peak else -1, delay))
    return GateControl(gates, tuple(trips))


def average_current_pwm(ckt, name, period, reference_node, sense_node, gate, spec, *,
                        resistance, integrator_inductance=None, error_integral=None,
                        bias=0.0, complement=None):
    """Integrate current error and compare the compensated command with a unit ramp.

    The physical sense voltage is transimpedance times current. The reference uses
    the same scale. On a periodic orbit the mean sensed voltage equals the reference.
    """
    cmd = compensate(ckt, name + ".amp", reference_node, sense_node, spec,
                     resistance=resistance, integrator_inductance=integrator_inductance,
                     error_integral=error_integral)
    return voltage_pwm(ckt, name + ".pwm", period, linear((1, cmd), (1, bias)), gate,
                       complement=complement)


def hysteresis(name, sense, lower, upper, gate, *, initially_on=False, delay=0.0):
    """Set on a falling crossing of lower and reset on a rising crossing of upper."""
    if not (math.isfinite(lower) and math.isfinite(upper) and lower < upper):
        raise ValueError("hysteresis thresholds must be finite and ordered")
    return GateControl({gate: int(initially_on)}, (
        Crossing(name + ".lower", linear((1, sense), offset=-lower), gate, 1, -1, delay),
        Crossing(name + ".upper", linear((1, sense), offset=-upper), gate, 0, 1, delay)))


def constant_time(name, sense, threshold, gate, *, on_time=None, off_time=None):
    """A falling demand starts an on pulse or a rising demand starts an off pulse.

    The delayed opposite assignment sets its duration. Demand crossings must be
    separated by at least the pulse width for nonoverlapping native pulses.
    """
    if (on_time is None) == (off_time is None):
        raise ValueError("give one of on_time or off_time")
    on = on_time is not None
    width = positive(on_time if on else off_time, "pulse width")
    sig = linear((1, sense), (-1, threshold))
    direction = -1 if on else 1
    return GateControl({gate: int(not on)}, (
        Crossing(name + ".start", sig, gate, int(on), direction),
        Crossing(name + ".end", sig, gate, int(not on), direction, width)))


def synchronous_rectifier(name, current, gate, *, turnoff_delay, threshold=0.0):
    """Turn on at a rising current threshold and off after delay on a falling crossing.

    The current measurement includes the freewheel path while the channel is off.
    """
    sig = linear((1, current), (-1, threshold))
    return GateControl({gate: 0}, (Crossing(name + ".forward", sig, gate, 1),
                                   Crossing(name + ".reverse", sig, gate, 0, -1, turnoff_delay)))


def phase_shift_bridge(ckt, name, period, shift, *, gates, dead_time=0.0, phase=0.0):
    """Full bridge with leg B lagging A by shift*T. The command is in cycles, in (0, 1/2)."""
    if len(gates) != 4 or len(set(gates)) != 4:
        raise ValueError("a bridge needs four distinct gate names")
    ah, al, bh, bl = gates
    if not math.isfinite(dead_time) or not 0 <= dead_time < period/2:
        raise ValueError("dead_time must be in [0,T/2)")
    check_gate_names(name+".carrier", gates)
    ramp = ramp_source(ckt, name + ".carrier", period, phase=phase)
    lead = P.pwm(period, 0.5, dead_time, phase, ah, al)
    rising = linear((1, ramp.signal), (-1, shift))
    falling = linear((1, rising), offset=-0.5)
    trips = _pair(name + ".rise", rising, 1, bh, 1, bl, dead_time)
    trips += _pair(name + ".fall", falling, 1, bh, 0, bl, dead_time)
    return GateControl({**ramp.gates, **lead, bh: 0, bl: 1}, trips)


def voltage_oscillator(ckt, name, p, n, *, hz_per_volt, gate):
    """Autonomous square-wave VCO. For positive control V(p,n), f=hz_per_volt*V(p,n).

    A polarity-reversing bridge drives a timing inductor between 0 and 1 A.
    The control port supplies its instantaneous winding current. The section is
    name+'.lower'. Phase follows the integral of the applied voltage.
    """
    kv = positive(hz_per_volt, "hz_per_volt")
    down = name + ".down"
    if gate == down:
        raise ValueError("output gate collides with the oscillator return gate")
    x, y = name + ".x", name + ".y"
    ckt.L(name + ".phase", x, y, 1/(2*kv))
    for tag, a, b, g in (("px", p, x, gate), ("ny", n, y, gate),
                         ("py", p, y, down), ("nx", n, x, down)):
        ckt.SW(name + "." + tag, a, b, 0, math.inf, g)
    cur = name + ".phase.i"
    lower, upper = linear((1, cur)), linear((1, cur), offset=-1)
    trips = _pair(name + ".lower", lower, -1, gate, 1, down, 0)
    trips += _pair(name + ".upper", upper, 1, gate, 0, down, 0)
    return GateControl({gate: 1, down: 0}, trips)
