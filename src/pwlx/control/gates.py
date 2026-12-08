"""Gate schedules and affine directed crossings for a native pwlsim simulator."""
from dataclasses import dataclass, field
from copy import deepcopy
import math

import pwlsim as P


@dataclass(frozen=True)
class Crossing:
    """Write a gate bit at a directed zero of an engine expression, after delay seconds."""
    name: str
    signal: dict
    gate: str
    value: int
    direction: int = 1
    delay: float = 0.0

    def __post_init__(self):
        if self.value not in (0, 1) or self.direction not in (-1, 0, 1):
            raise ValueError("a crossing needs a bit and direction -1, 0 or +1")
        if not math.isfinite(self.delay) or self.delay < 0:
            raise ValueError("delay must be finite and nonnegative")
        object.__setattr__(self, "signal", deepcopy(self.signal))


@dataclass(frozen=True)
class GateControl:
    """Periodic initial values/edges and named comparator actions."""
    gates: dict = field(default_factory=dict)
    crossings: tuple = ()

    def __post_init__(self):
        actions = tuple(self.crossings)
        if len({c.name for c in actions}) != len(actions):
            raise ValueError("comparator names must be unique within a controller")
        object.__setattr__(self, "gates", deepcopy(self.gates))
        object.__setattr__(self, "crossings", actions)

    def attach(self, sim):
        """Register the crossings. Include self.gates when constructing the simulator."""
        for c in self.crossings:
            sim.add_trigger(c.name, c.signal, c.gate, c.value, direction=c.direction, delay=c.delay)

    def simulator(self, ckt, period, **options):
        sim = P.Simulator(ckt, period, self.gates, **options)
        self.attach(sim)
        return sim


def combine(*controls):
    """Combine controllers sharing a period. Each gate has one scheduled waveform."""
    gates, crossings, names = {}, [], set()
    for control in controls:
        for gate, schedule in control.gates.items():
            if gate in gates and schedule != gates[gate]:
                raise ValueError(f"conflicting schedules for gate {gate!r}")
            gates[gate] = schedule
        for crossing in control.crossings:
            if crossing.name in names:
                raise ValueError(f"duplicate crossing name {crossing.name!r}")
            names.add(crossing.name)
            crossings.append(crossing)
    return GateControl(gates, tuple(crossings))
