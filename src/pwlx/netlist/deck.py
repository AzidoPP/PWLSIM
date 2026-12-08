"""Evaluated, flattened circuit and analysis data. Quantities use SI units."""
from dataclasses import dataclass

from .syntax import Position, Probe


@dataclass(frozen=True, slots=True)
class Device:
    pos: Position
    kind: str
    name: str
    nodes: tuple[str, ...]
    values: tuple[float, ...] = ()
    refs: tuple[str, ...] = ()
    form: str = ""
    params: tuple[tuple[str, float], ...] = ()
    ac: tuple[float, ...] = ()


@dataclass(frozen=True, slots=True)
class Measurement:
    pos: Position
    name: str
    op: str
    probe: Probe | None
    refs: tuple[str, ...]
    edge: str
    values: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class Analysis:
    pos: Position
    kind: str
    values: tuple[float, ...] = ()
    mode: str = ""


@dataclass
class Deck:
    title: str
    elements: tuple[Device, ...]
    period: float | None
    gates: dict
    analysis: Analysis | None
    measures: tuple[Measurement, ...]
    parameters: dict[str, float]
    pos: Position
