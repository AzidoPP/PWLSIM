"""Core-card building blocks shared by the control laws: phased carriers, edge-set flip-flops, gate outputs.

Every control law of this package is a function that adds cards of the core discrete layer (`Circuit.Clock`,
`Comparator`, `Logic`, `FlipFlop`, `OneShot`, `DeadTime`, sampled blocks, `Carrier`, `Integrator`, `Reset`) to a
`pwlsim.Circuit` and returns the names of the cards it added.  The engine then solves the laws exactly with the
plant: transients, `steady_state`, `steady_state_autonomous` and continuation see one network.
"""
import math

import pwlsim as P

from .signals import positive


def phase_delay(period, phase):
    """delay of a periodic law whose period starts at phase + k period: a non-positive delay, so that the law is
    periodic from t = 0 on (a positive delay would hold the law before it)"""
    t = positive(period, "period")
    if not math.isfinite(phase):
        raise ValueError("phase must be finite")
    offset = phase % t
    return offset - t if offset else 0.0


def sawtooth(ckt, name, period, phase=0.0):
    """carrier `name` rising from 0 to 1 over each period that starts at phase + k period"""
    return ckt.Carrier(name, P.Sawtooth(0.0, 1.0, period, delay=phase_delay(period, phase)))


def triangle(ckt, name, period, phase=0.0):
    """carrier `name`: 0 at phase + k period, 1 half a period later"""
    return ckt.Carrier(name, P.Triangle(0.0, 1.0, period, delay=phase_delay(period, phase)))


def edge_set(ckt, name, clock, reset, edge="rise"):
    """bit `name` set at each active edge of `clock` and cleared while the bit `reset` is high (the reset level
    dominates, also at the edge): a T flip-flop whose toggle input is its own complement `name.n`, read at the
    left limit of the edge, so that an edge only sets"""
    ckt.Logic(name + ".n", "not", [name])
    return ckt.FlipFlop(name, "t", clock, t=name + ".n", reset=reset, edge=edge)


def gate_outputs(ckt, name, pulse, gate, complement=None, dead_time=0.0):
    """drive `gate` (and `complement`) from the bit `pulse`.  dead_time > 0: complementary outputs with delayed
    turn-on (`Circuit.DeadTime`, a request that reverts within the dead time never turns its side on)"""
    if not math.isfinite(dead_time) or dead_time < 0:
        raise ValueError("dead_time must be finite and nonnegative")
    if complement is not None and complement == gate:
        raise ValueError("the complementary gate must be distinct")
    if dead_time and complement is None:
        raise ValueError("dead_time requires a complementary gate")
    if dead_time:
        leg = name + ".leg"
        ckt.DeadTime(leg, pulse, dead_time)
        ckt.Logic(gate, "buf", [leg + ".hi"])
        ckt.Logic(complement, "buf", [leg + ".lo"])
    else:
        ckt.Logic(gate, "buf", [pulse])
        if complement is not None:
            ckt.Logic(complement, "not", [pulse])
    return gate
