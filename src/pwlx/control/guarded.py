"""Clocked voltage and current modulators with pulse latching and saturated duties, as core cards.

Each function adds cards to a `pwlsim.Circuit` and returns a dict of the names it added (bits, carriers, blocks).
The gate bits drive the circuit's switches of the same names; build the simulator with `pwlsim.Simulator(ckt, T,
schedule, precision='required')` (the schedule holds only gates that no law drives).
"""
import math

from .bits import edge_set, gate_outputs, sawtooth
from .signals import linear, normalized, positive


def _trailing(ckt, name, clock, carrier, duty):
    """bit `name`: set at each clock edge, cleared once `carrier` rises above `duty` (the stop comparator
    `name.stop` counts an exact tie as a stop, so a duty <= 0 gives no pulse)"""
    ckt.Comparator(name + ".stop", linear((1, carrier), (-1, duty)), init=1)
    return edge_set(ckt, name, clock, name + ".stop")


def guarded_voltage_pwm(ckt, name, period, command, gate, *, edge="trailing", low=0.0, high=1.0, phase=0.0,
                        complement=None, dead_time=0.0):
    """Natural-sampling PWM of an analog command with clocked latches and saturated endpoint duties.

    duty = (command - low) / (high - low) against a 0..1 sawtooth `name.carrier` whose periods start at the clock
    `name.clock` (phase + k period).  trailing: on at the clock, off at the first rise of the carrier above the duty
    (latched off until the next clock); leading: off at the clock, on at the first rise of the carrier above
    1 - duty; double: the leading law on the first half period (2 carrier against 1 - duty, latched on until the
    half period) and the trailing law on the second (on at the half period if the duty is positive there, off at
    the first rise of 2 carrier - 1 above the duty, latched off until the clock).  A duty <= 0 gives no pulse, >= 1 a gate held on.  complement /
    dead_time: complementary gate, turn-on delayed by dead_time (a request shorter than it never turns on).
    The command is read continuously; a command written at the clock instant itself (a register clocked by the
    same clock) is read before that write: use sampled_pwm for held commands.
    """
    t = positive(period, "period")
    duty = normalized(command, low, high)
    if edge not in ("trailing", "leading", "double"):
        raise ValueError("edge must be trailing, leading or double")
    clock, carrier, pulse = name + ".clock", name + ".carrier", name + ".pulse"
    ckt.Clock(clock, t, offset=phase)
    sawtooth(ckt, carrier, t, phase)
    if edge == "trailing":
        _trailing(ckt, pulse, clock, carrier, duty)
    elif edge == "leading":
        _trailing(ckt, name + ".lead", clock, carrier, linear((-1, duty), offset=1.0))
        ckt.Logic(pulse, "not", [name + ".lead"])
    else:
        first, second = name + ".first", name + ".second"
        _trailing(ckt, first, clock, linear((2, carrier)), linear((-1, duty), offset=1.0))
        ckt.Logic(name + ".rise", "nor", [first, name + ".late"])
        ckt.Logic(name + ".late", "not", [clock])
        ckt.Comparator(name + ".positive", duty, 0.0)
        ckt.Comparator(second + ".stop", linear((2, carrier), (-1, duty), offset=-1.0), init=1)
        ckt.FlipFlop(second, "d", clock, d=name + ".positive", reset=second + ".stop", edge="fall")
        ckt.Logic(pulse, "or", [name + ".rise", second])
    gate_outputs(ckt, name, pulse, gate, complement, dead_time)
    return dict(clock=clock, carrier=carrier, pulse=pulse, gate=gate)


def guarded_current_mode(ckt, name, period, sense, command, gate, *, mode="peak", slope=0.0, blanking=0.0,
                         max_interval=1.0, phase=0.0, complement=None):
    """Clock-set peak or clock-reset valley current mode with blanking and a maximum interval.

    margin = (sense - command) (peak) or (command - sense) (valley), plus slope * period * `name.ramp` (a 0..1
    sawtooth of the clock; slope in sense units per second).  The interval bit `name.pulse` is set at each edge of
    the clock `name.clock` and cleared by the trip comparator `name.trip` (margin > 0, an exact tie trips) once
    the blanking one-shot `name.blank` has ended (a comparator still high at the end of the blanking trips there),
    or max_interval * period after the clock (the clock `name.limit`, high until the next clock).  peak: gate =
    pulse (on from the clock to the trip); valley: gate = not pulse (off from the clock to the trip).  complement:
    the complementary bit, switched at the same instant (no dead time).
    """
    t = positive(period, "period")
    if mode not in ("peak", "valley") or not 0 < max_interval <= 1:
        raise ValueError("invalid current mode or maximum interval")
    if not 0 <= blanking <= max_interval*t or not math.isfinite(slope) or slope < 0:
        raise ValueError("invalid blanking time or compensation slope")
    direction = 1 if mode == "peak" else -1
    margin = linear((direction, sense), (-direction, command))
    clock, trip, pulse = name + ".clock", name + ".trip", name + ".pulse"
    out = dict(clock=clock, trip=trip, pulse=pulse, gate=gate)
    ckt.Clock(clock, t, offset=phase)
    if slope:
        ramp = sawtooth(ckt, name + ".ramp", t, phase)
        margin = linear((1, margin), (slope*t, ramp))
        out["ramp"] = ramp
    ckt.Comparator(trip, margin, init=1)
    stops = [trip]
    if blanking:
        blank = name + ".blank"
        ckt.OneShot(blank, clock, blanking)
        ckt.Logic(name + ".armed", "not", [blank])
        ckt.Logic(name + ".release", "and", [trip, name + ".armed"])
        stops = [name + ".release"]
        out["blank"] = blank
    if max_interval < 1:
        limit = name + ".limit"
        ckt.Clock(limit, t, offset=phase + max_interval*t, duty=1 - max_interval)
        stops.append(limit)
        out["limit"] = limit
    stop = stops[0]
    if len(stops) > 1:
        stop = name + ".stop"
        ckt.Logic(stop, "or", stops)
    edge_set(ckt, pulse, clock, stop)
    ckt.Logic(gate, "buf" if mode == "peak" else "not", [pulse])
    if complement is not None:
        if complement == gate:
            raise ValueError("the complementary gate must be distinct")
        ckt.Logic(complement, "not", [gate])
    return out


def line_feedforward_pwm(ckt, name, period, command, line, gate, *, gain=1.0, phase=0.0, max_duty=1.0,
                         complement=None, dead_time=0.0):
    """Trailing-edge PWM against a ramp proportional to the integral of the sensed line voltage.

    The integrator `name.ramp` (r' = gain / period * line) is restarted at 0 by the clock `name.clock`
    (`Circuit.Reset` `name.restart`); the gate is high while r is below the command (comparator `name.trip`: r
    above the command, an exact tie counts as above), so a pulse ends when the applied volt-seconds reach
    command * period / gain and a line change inside a pulse moves its own falling edge.  At a steady positive line
    duty = command / (gain * line).  max_duty < 1: the gate is also limited to the first max_duty * period of each
    clock (clock `name.window`).  complement / dead_time as guarded_voltage_pwm.
    """
    t = positive(period, "period")
    k = positive(gain, "line gain")
    if not 0 < max_duty <= 1:
        raise ValueError("invalid maximum duty")
    clock, ramp, trip, pulse = name + ".clock", name + ".ramp", name + ".trip", name + ".pulse"
    ckt.Clock(clock, t, offset=phase)
    ckt.Integrator(ramp, line, gain=k/t)
    ckt.Reset(name + ".restart", ramp, clock)
    ckt.Comparator(trip, linear((1, ramp + ".y0"), (-1, command)), init=1)
    out = dict(clock=clock, ramp=ramp, trip=trip, pulse=pulse, gate=gate)
    if max_duty < 1:
        window = name + ".window"
        ckt.Clock(window, t, offset=phase, duty=max_duty)
        ckt.Logic(name + ".open", "not", [trip])
        ckt.Logic(pulse, "and", [name + ".open", window])
        out["window"] = window
    else:
        ckt.Logic(pulse, "not", [trip])
    gate_outputs(ckt, name, pulse, gate, complement, dead_time)
    return out
