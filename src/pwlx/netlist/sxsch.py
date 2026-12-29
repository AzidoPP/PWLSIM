"""Reader for SIMetrix schematic text files (``.sxsch``).

The reader is intentionally independent of SIMetrix.  It extracts the symbol
library, placed instances, wires and the simulator command text from a
schematic file.  Geometry is retained for diagnostics while electrical
connectivity comes from each instance's ``Netnames`` record and each wire's
``net`` attribute.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Mapping


_ATTR_RE = re.compile(r'(?P<key>[A-Za-z_][\w$]*)=(?P<val>"(?:\\.|[^"\\])*"|[^\s]+)')


def _attrs(line: str) -> dict[str, str]:
    """Read key/value fields while preserving escaped quotes in quoted values."""
    result: dict[str, str] = {}
    for match in _ATTR_RE.finditer(line):
        value = match.group("val")
        if value.startswith('"') and value.endswith('"'):
            value = value[1:-1]
            value = value.replace(r"\"", '"').replace(r"\\", "\\")
        result[match.group("key")] = value
    return result


def _first(line: str) -> str:
    return line.split(None, 1)[0] if line.split(None, 1) else ""


@dataclass(frozen=True, slots=True)
class SXPin:
    name: str
    order: int | None
    x: float | None
    y: float | None
    attributes: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class SXProperty:
    name: str
    value: str
    attributes: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class SXSymbol:
    name: str
    attributes: Mapping[str, str]
    pins: tuple[SXPin, ...]
    properties: tuple[SXProperty, ...]

    @property
    def pin_names(self) -> tuple[str, ...]:
        return tuple(pin.name for pin in sorted(self.pins, key=lambda p: (p.order is None, p.order or 0)))

    def property(self, name: str, default: str | None = None) -> str | None:
        for prop in self.properties:
            if prop.name.casefold() == name.casefold():
                return prop.value
        return default


@dataclass(frozen=True, slots=True)
class SXInstance:
    type: str
    name: str
    attributes: Mapping[str, str]
    properties: tuple[SXProperty, ...]
    netnames: Mapping[str, str]

    @property
    def x(self) -> float | None:
        return _number(self.attributes.get("x"))

    @property
    def y(self) -> float | None:
        return _number(self.attributes.get("y"))

    @property
    def orient(self) -> str:
        return self.attributes.get("orient", "N0")

    def property(self, name: str, default: str | None = None) -> str | None:
        for prop in self.properties:
            if prop.name.casefold() == name.casefold():
                return prop.value
        return default


@dataclass(frozen=True, slots=True)
class SXWire:
    x1: float | None
    y1: float | None
    x2: float | None
    y2: float | None
    net: str
    branch: str
    attributes: Mapping[str, str]
    properties: tuple[SXProperty, ...]


@dataclass(frozen=True, slots=True)
class SXConnectivity:
    floating_pins: tuple[str, ...]
    unknown_symbols: tuple[str, ...]
    pin_count_mismatches: tuple[str, ...]
    unnamed_wires: tuple[int, ...]

    @property
    def ok(self) -> bool:
        return not (self.floating_pins or self.unknown_symbols or self.pin_count_mismatches or self.unnamed_wires)


@dataclass(frozen=True, slots=True)
class SXDocument:
    path: str
    symbols: Mapping[str, SXSymbol]
    instances: tuple[SXInstance, ...]
    wires: tuple[SXWire, ...]
    simulator_text: str
    metadata: Mapping[str, str]

    def symbol_for(self, instance: SXInstance) -> SXSymbol | None:
        return self.symbols.get(instance.name if instance.type == "symbol" else instance.type)

    def resolved_netnames(self, instance: SXInstance) -> Mapping[str, str]:
        """Return instance pin nets, using ``BranchFormula`` when Netnames is empty.

        Older schematic revisions omit the ``Netnames`` values and encode the
        same information on the wires as ``+:REF#PIN`` terms.  The fallback is
        deliberately conservative.  It resolves a pin only when a branch term
        names that instance, and treats ground symbols as node zero.
        """
        if instance.netnames:
            return dict(instance.netnames)
        ref = (instance.property("REF") or instance.name or "").casefold()
        if instance.type.casefold() in {"gnd", "gnd2"}:
            return {"pin1": "0"}
        by_pin: dict[str, str] = {}
        if not ref:
            return by_pin
        pattern = re.compile(r"[+-]:([^+#]+)#([^+-]+)")
        for wire in self.wires:
            for match in pattern.finditer(wire.branch):
                if match.group(1).casefold() == ref and wire.net:
                    by_pin.setdefault(match.group(2), wire.net)
        symbol = self.symbol_for(instance)
        if symbol is None:
            return by_pin
        # Recover omitted pin nets from placed primitive geometry when a wire
        # has no BranchFormula term for one endpoint.
        ox, oy = instance.x, instance.y
        orient = instance.orient.upper()

        def placed(pin: SXPin):
            if ox is None or oy is None or pin.x is None or pin.y is None:
                return None
            x, y = pin.x, pin.y
            if orient.endswith("90") and not orient.endswith("270"):
                x, y = y, -x
            elif orient.endswith("180"):
                x, y = -x, -y
            elif orient.endswith("270"):
                x, y = -y, x
            return ox + x, oy + y

        def endpoint_net(xy):
            if xy is None:
                return None
            x, y = xy
            for wire in self.wires:
                at_start = wire.x1 is not None and wire.y1 is not None and abs(wire.x1 - x) <= 1e-9 and abs(wire.y1 - y) <= 1e-9
                at_end = wire.x2 is not None and wire.y2 is not None and abs(wire.x2 - x) <= 1e-9 and abs(wire.y2 - y) <= 1e-9
                if (at_start or at_end) and wire.net:
                    return wire.net
            return None

        for pin in symbol.pins:
            if pin.name not in by_pin:
                net = endpoint_net(placed(pin))
                if net:
                    by_pin[pin.name] = net
        # Pin labels in BranchFormula are P/N, while Netnames uses pin1/pin2.
        ordered = sorted(symbol.pins, key=lambda pin: (pin.order is None, pin.order or 0))
        out = {f"pin{pin.order}": by_pin[pin.name] for pin in ordered
               if pin.order is not None and pin.name in by_pin}
        out.update({f"pin{pin.order}": by_pin[str(pin.order)] for pin in ordered
                    if pin.order is not None and str(pin.order) in by_pin and f"pin{pin.order}" not in out})
        return out

    def connectivity(self) -> SXConnectivity:
        floating: list[str] = []
        unknown: list[str] = []
        mismatches: list[str] = []
        for instance in self.instances:
            symbol = self.symbol_for(instance)
            if symbol is None:
                if instance.type != "symbol" or not instance.name.casefold().startswith(("probe", "free_text")):
                    unknown.append(instance.name or instance.type)
                continue
            nets = self.resolved_netnames(instance)
            expected = len(symbol.pins)
            actual = len(nets)
            if expected and expected != actual:
                mismatches.append(f"{instance.name}: expected {expected} pins, found {actual}")
            for pin in symbol.pin_names:
                net = nets.get(f"pin{pin}")
                if net is None:
                    # Most symbols use pin1/pin2 while the symbol pin labels are
                    # P/N.  Match by order when labels are non-numeric.
                    order = next((p.order for p in symbol.pins if p.name == pin), None)
                    if order is not None:
                        net = nets.get(f"pin{order}")
                if net is None or not str(net).strip():
                    floating.append(f"{instance.name}.{pin}")
        unnamed = tuple(i for i, wire in enumerate(self.wires) if not wire.net.strip())
        return SXConnectivity(tuple(floating), tuple(sorted(set(unknown))), tuple(mismatches), unnamed)

    def cards(self) -> tuple[str, ...]:
        """deck cards of the symbols that sxsch_convert.convert_sxsch supports"""
        from .sxsch_convert import convert_sxsch
        return convert_sxsch(self).cards

    def unsupported_instances(self) -> tuple[str, ...]:
        """references of the placed parts that convert_sxsch leaves out"""
        from .sxsch_convert import convert_sxsch
        return convert_sxsch(self).unsupported


def _number(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def parse_sxsch(text: str, *, path: str = "<string>") -> SXDocument:
    """Parse a SIMetrix schematic text into a GUI-free document."""
    lines = text.splitlines()
    symbols: dict[str, SXSymbol] = {}
    instances: list[SXInstance] = []
    wires: list[SXWire] = []
    metadata: dict[str, str] = {}
    simulator_text = ""
    block: str | None = None
    symbol_attrs: dict[str, str] = {}
    symbol_pins: list[SXPin] = []
    symbol_props: list[SXProperty] = []
    instance_attrs: dict[str, str] = {}
    instance_props: list[SXProperty] = []
    instance_nets: dict[str, str] = {}
    wire_attrs: dict[str, str] = {}
    wire_props: list[SXProperty] = []

    def finish_symbol() -> None:
        nonlocal symbol_attrs, symbol_pins, symbol_props
        name = symbol_attrs.get("name", "")
        if name:
            symbols[name] = SXSymbol(name, dict(symbol_attrs), tuple(symbol_pins), tuple(symbol_props))
        symbol_attrs, symbol_pins, symbol_props = {}, [], []

    def finish_instance() -> None:
        nonlocal instance_attrs, instance_props, instance_nets
        instances.append(SXInstance(instance_attrs.get("type", ""), instance_attrs.get("name", ""), dict(instance_attrs), tuple(instance_props), dict(instance_nets)))
        instance_attrs, instance_props, instance_nets = {}, [], {}

    def finish_wire() -> None:
        nonlocal wire_attrs, wire_props
        wires.append(SXWire(*(_number(wire_attrs.get(key)) for key in ("x1", "y1", "x2", "y2")), wire_attrs.get("net", ""), wire_attrs.get("branch", ""), dict(wire_attrs), tuple(wire_props)))
        wire_attrs, wire_props = {}, []

    for index, raw in enumerate(lines):
        line = raw.strip()
        if not line:
            continue
        marker = _first(line)
        if marker == ".Symbol":
            block = "symbol"
            symbol_attrs, symbol_pins, symbol_props = {}, [], []
            continue
        if marker == ".EndSymbol":
            finish_symbol(); block = "library"; continue
        if marker == ".Instance":
            block = "instance"
            instance_attrs, instance_props, instance_nets = {}, [], {}
            continue
        if marker == ".EndInstance":
            finish_instance(); block = "schematic"; continue
        if marker == ".Wire":
            block = "wire"
            wire_props = []
            continue
        if marker == ".EndWire":
            finish_wire(); block = "schematic"; continue
        if marker == ".EndSymbolLibrary":
            block = "schematic"; continue
        if marker == ".EndSchematic":
            block = None; continue
        if line.startswith("Text "):
            attrs = _attrs(line)
            simulator_text = attrs.get("value", simulator_text)
            continue
        if marker == "Wire":
            attrs = _attrs(line)
            # Revision 7 writes a complete wire on one line. Revision 8
            # writes the same header followed by a .Wire block and properties.
            nxt = next((candidate.strip() for candidate in lines[index + 1:] if candidate.strip()), "")
            if nxt == ".Wire":
                wire_attrs.update(attrs)
            else:
                wires.append(SXWire(*(_number(attrs.get(key)) for key in ("x1", "y1", "x2", "y2")),
                                    attrs.get("net", ""), attrs.get("branch", ""), attrs, ()))
            continue
        if marker in {"SIMetrixFile", "Attributes"}:
            attrs = _attrs(line)
            if block == "symbol" and marker == "Attributes":
                symbol_attrs.update(attrs)
            elif block == "instance" and marker == "Attributes":
                instance_attrs.update(attrs)
            elif block == "wire":
                wire_attrs.update(attrs)
            elif marker == "SIMetrixFile":
                metadata.update(attrs)
            continue
        if marker == "Pin" and block == "symbol":
            attrs = _attrs(line)
            symbol_pins.append(SXPin(attrs.get("name", ""), _int(attrs.get("order")), _number(attrs.get("x")), _number(attrs.get("y")), attrs))
            continue
        if marker == "Property":
            attrs = _attrs(line)
            prop = SXProperty(attrs.pop("name", ""), attrs.pop("value", ""), attrs)
            if block == "symbol": symbol_props.append(prop)
            elif block == "instance": instance_props.append(prop)
            elif block == "wire": wire_props.append(prop)
            continue
        if marker == "Netnames" and block == "instance":
            instance_nets.update(_attrs(line))
            continue
    if block == "symbol": finish_symbol()
    if block == "instance": finish_instance()
    if block == "wire": finish_wire()
    return SXDocument(path, symbols, tuple(instances), tuple(wires), simulator_text, metadata)


def _int(value: str | None) -> int | None:
    try:
        return int(value) if value is not None else None
    except ValueError:
        return None


def read_sxsch(path: str | Path) -> SXDocument:
    path = Path(path)
    return parse_sxsch(path.read_text(encoding="utf-8", errors="replace"), path=str(path))


__all__ = ["SXPin", "SXProperty", "SXSymbol", "SXInstance", "SXWire", "SXConnectivity", "SXDocument", "parse_sxsch", "read_sxsch"]
