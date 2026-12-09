"""Physical small-signal inputs for a periodic circuit."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Source:
    """Add one volt or ampere of modulation to a named independent source."""

    name: str


@dataclass(frozen=True)
class Edge:
    """Move the scheduled edges at a clock phase (cycles) by seconds_per_unit times u."""

    phase: float
    seconds_per_unit: float


@dataclass(frozen=True)
class Threshold:
    """Raise a named trigger threshold by u in units of its comparator expression."""

    name: str


@dataclass(frozen=True)
class Register:
    """Add u to the value a held register (e.g. "pi.y0") receives at each of its writes: a digital injection point."""

    name: str


@dataclass(frozen=True)
class Frequency:
    """Modulate instantaneous switching frequency in Hz with continuous clock phase."""
