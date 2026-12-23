"""Source locations and immutable syntax for circuit cards."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Position:
    file: str
    line: int
    column: int

    def __str__(self):
        return f"{self.file}:{self.line}:{self.column}"


class NetlistError(ValueError):
    """An error of a netlist at a source position: ``pos`` and ``message``."""

    def __init__(self, pos: Position, message: str):
        self.pos = pos
        self.message = message
        super().__init__(f"{pos}: {message}")


class NetlistSyntaxError(NetlistError):
    """The input does not match the documented grammar."""


class ElaborationError(NetlistError):
    """A parameter, device or analysis cannot be resolved."""


class TopologyError(ElaborationError):
    """The flattened network has a structural electrical error."""


class ExportError(NetlistError):
    """The target cannot represent the requested circuit or analysis."""


@dataclass(frozen=True, slots=True)
class Token:
    kind: str
    text: str
    pos: Position


@dataclass(frozen=True, slots=True)
class Expr:
    op: str
    pos: Position
    value: str | float = ""
    args: tuple[Expr, ...] = ()


@dataclass(frozen=True, slots=True)
class Binding:
    name: str
    expr: Expr
    pos: Position


@dataclass(frozen=True, slots=True)
class Element:
    pos: Position
    kind: str
    name: str
    nodes: tuple[str, ...]
    values: tuple[Expr, ...] = ()
    refs: tuple[str, ...] = ()
    form: str = ""
    params: tuple[Binding, ...] = ()
    ac: tuple[Expr, ...] = ()


@dataclass(frozen=True, slots=True)
class Model:
    pos: Position
    name: str
    kind: str
    params: tuple[Binding, ...]


@dataclass(frozen=True, slots=True)
class Parameters:
    pos: Position
    params: tuple[Binding, ...]


@dataclass(frozen=True, slots=True)
class Subcircuit:
    pos: Position
    name: str
    pins: tuple[str, ...]
    defaults: tuple[Binding, ...]
    body: tuple[Card, ...]


@dataclass(frozen=True, slots=True)
class Include:
    pos: Position
    path: str
    section: str | None


@dataclass(frozen=True, slots=True)
class Section:
    pos: Position
    name: str
    body: tuple[Card, ...]


@dataclass(frozen=True, slots=True)
class Probe:
    kind: str
    names: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Initial:
    pos: Position
    probe: Probe
    value: Expr


@dataclass(frozen=True, slots=True)
class Directive:
    pos: Position
    kind: str
    name: str = ""
    mode: str = ""
    values: tuple[Expr, ...] = ()


@dataclass(frozen=True, slots=True)
class Measure:
    pos: Position
    name: str
    op: str
    probe: Probe | None = None
    refs: tuple[str, ...] = ()
    edge: str = ""
    values: tuple[Expr, ...] = ()


Card = Element | Model | Parameters | Subcircuit | Include | Section | Initial | Directive | Measure


@dataclass(frozen=True, slots=True)
class Document:
    cards: tuple[Card, ...]
    file: str
