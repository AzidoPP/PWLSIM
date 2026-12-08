"""Thresholds for macros whose analogue terminals control public switch gates."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Crossing:
    name: str
    signal: str
    threshold: float
    direction: int
    gate: str
    value: int


@dataclass
class GateControls:
    """Merge initial into the gate schedule, then attach these crossings to the simulator."""

    initial: dict = field(default_factory=dict)
    crossings: tuple = ()

    def attach(self, simulator):
        for tr in self.crossings:
            simulator.add_trigger(tr.name, tr.signal, tr.gate, tr.value,
                                  direction=tr.direction, const=-tr.threshold)
