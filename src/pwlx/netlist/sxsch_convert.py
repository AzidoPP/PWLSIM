"""Convert directly supported SIMetrix schematic records to text decks.

The converter consumes :class:`SXDocument` data only.  It never starts the
SIMetrix GUI and leaves vendor files untouched.  Primitive passives, DC, sine and
pulse sources and two-segment voltage PWL resistors are emitted.  Other symbols are listed
in the returned diagnostics so a caller can classify the schematic before
running a solver.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import re

from .simplis_import import simplis_number
from .sxsch import SXDocument, SXInstance, read_sxsch


def _fmt(value: float) -> str:
    return f"{float(value):.15g}"


def _decode(text: str) -> str:
    return text.replace(r"\n", "\n").replace(r"\r", "\r")


def _props(instance: SXInstance, document: SXDocument):
    symbol = document.symbol_for(instance)
    model = (instance.property("MODEL") or (symbol.property("MODEL") if symbol else None) or "").strip().upper()
    ref = instance.property("REF") or instance.name
    nets = document.resolved_netnames(instance)
    pin_count = len(symbol.pins) if symbol else max(2, len(nets))
    nodes = tuple(nets.get(f"pin{i}", "0") for i in range(1, pin_count + 1))
    return symbol, model, ref, nodes


def _deck_nodes(nodes):
    """the two nodes of a card as the deck language reads them: a net name with other characters ('#VOUT') quoted"""
    return " ".join(n if re.fullmatch(r"\w+", n) else json.dumps(n) for n in nodes[:2])


def _pwl_value(value: str):
    fields = dict(re.findall(r"([XY]\d+)\s*=\s*([^\s]+)", value, flags=re.I))
    points = []
    for key, val in fields.items():
        if key.upper().startswith("X"):
            index = key[1:]
            if "Y" + index in {k.upper() for k in fields}:
                y = next(v for k, v in fields.items() if k.upper() == "Y" + index)
                points.append((simplis_number(val), simplis_number(y)))
    return sorted(points)


def _pwlr_model(ref: str, points):
    if len(points) < 3:
        raise ValueError(f"{ref}: VPWLR requires at least two segments")
    if len(points) != 3:
        raise ValueError(f"{ref}: only two-segment VPWLR is representable")
    (x0, y0), (x1, y1), (x2, y2) = points
    g0 = (y1 - y0) / (x1 - x0)
    g1 = (y2 - y1) / (x2 - x1)
    if g0 <= 0 or g1 <= 0 or abs(y0) > 1e-12 * max(1.0, abs(y1), abs(y2)):
        raise ValueError(f"{ref}: VPWLR is not diode-shaped")
    roff, ron = 1.0 / g0, 1.0 / g1
    vf = x1 - ron * y1
    return vf, ron, roff


def _source(instance: SXInstance, model: str, ref: str, nodes):
    """(SIMPLIS card, deck card) of a DC, sine or pulse source symbol.  An AC source is left out: alone between two
    parts that have no card it makes the deck of an otherwise convertible schematic float."""
    value = (instance.property("VALUE") or "").strip()
    source_model = (instance.property("SOURCE_MODEL") or "").upper()
    simplis, deck = f"{ref} {nodes[0]} {nodes[1]}", f"v{ref.lstrip('V')} {_deck_nodes(nodes)}"

    def sine(off, amp, freq):
        off, amp, freq = map(_fmt, (off, amp, freq))
        return (f"{simplis} SIN VOFFSET={off} APEAK={amp} FREQ={freq} TDELAY=0 OFF_UNTIL_DELAY=NO DAMP_COEF=0",
                f"{deck} SIN({off} {amp} {freq} 0 0 0)")
    if model == "V" and value.upper().startswith("SIN"):
        return sine(*map(simplis_number, (value.split()[1:] + ["0", "0", "0"])[:3]))
    if model == "V":
        dc = _fmt(simplis_number(value))
        return f"{simplis} DC {dc}", f"{deck} {dc}"
    params = dict(re.findall(r"([A-Za-z_][A-Za-z0-9_]*)=([^\s]+)", instance.property("SIMPLIS_VALUE") or ""))
    pulse = source_model.startswith(("SQU", "PUL"))
    if not source_model.endswith("SOURCE") or not (pulse or source_model.startswith("SIN")):
        raise ValueError(f"{ref}: unsupported source symbol")
    low, high = simplis_number(params.get("_V1", "0")), simplis_number(params.get("_V2", "1" if pulse else "0"))
    freq = simplis_number(params.get("_FREQ", "1" if pulse else "0"))
    if not pulse:
        return sine((low + high) / 2, (high - low) / 2, freq)
    if not freq > 0:
        raise ValueError(f"{ref}: a pulse source needs a positive frequency")
    duty = simplis_number(params.get("_DRATIOx100", "50")) / 100.0
    return (f"{simplis} PUL V1={_fmt(low)} V2={_fmt(high)} FREQ={_fmt(freq)} DRATIO={_fmt(duty)} DELAY=0 "
            "OFF_UNTIL_DELAY=NO", f"{deck} PULSE({_fmt(low)} {_fmt(high)} 0 0 0 {_fmt(duty / freq)} {_fmt(1.0 / freq)})")


@dataclass(frozen=True)
class ConvertedSchematic:
    path: str
    simplis: str
    netlist: str
    cards: tuple[str, ...]          # the element and model cards of netlist
    supported: tuple[str, ...]
    unsupported: tuple[str, ...]
    analyses: tuple[str, ...]


def _directives(document: SXDocument):
    text = _decode(document.simulator_text)
    lines = text.splitlines()
    selected = []
    analyses = []
    for line in lines:
        stripped = line.strip()
        upper = stripped.upper()
        if upper.startswith((".TRAN", ".AC", ".POP", ".OPTIONS", ".PRINT", "+")):
            selected.append(stripped)
        if upper.startswith((".TRAN", ".AC", ".POP")):
            analyses.append(stripped)
    return selected, analyses


def convert_sxsch(document: SXDocument | str) -> ConvertedSchematic:
    """Convert one parsed schematic or path to SIMPLIS and canonical decks."""
    if isinstance(document, (str, bytes)):
        document = read_sxsch(document)
    simplis_cards, netlist_cards = [], []
    supported, unsupported = [], []
    for instance in document.instances:
        symbol, model, ref, nodes = _props(instance, document)
        if not symbol or len(nodes) < 2:
            continue
        try:
            if model in {"R", "C", "L"}:
                value = (instance.property("VALUE") or "").split()[0]
                simplis_number(value, infinite=model == "R")
                ic = instance.property("VALUE") or ""
                ic_match = re.search(r"\bIC(?:ANAL)?\s*=\s*([^\s]+)", ic, re.I)
                tail = f" IC={ic_match.group(1)}" if ic_match else ""
                simplis_cards.append(f"{ref} {nodes[0]} {nodes[1]} {value}{tail}")
                netlist_cards.append(f"{model}{ref.lstrip(model)} {_deck_nodes(nodes)} {value}{tail}")
                supported.append(ref)
                continue
            if model in {"V", "X"}:
                for cards, card in zip((simplis_cards, netlist_cards), _source(instance, model, ref, nodes)):
                    cards.append(card)
                supported.append(ref)
                continue
            if model == "!R" or instance.type.casefold() == "simplis_pwlr_box":
                points = _pwl_value(instance.property("VALUE") or "")
                vf, ron, roff = _pwlr_model(ref, points)
                mname = f"{ref}_TP_SSPWLR"
                params = " ".join(f"X{i}={_fmt(v)} Y{i}={_fmt(iq)}" for i, (v, iq) in enumerate(points))
                simplis_cards.extend([f"!{ref} {nodes[0]} {nodes[1]} {mname} IC=1", f".MODEL {mname} VPWLR NSEG={len(points)-1} {params}"])
                netlist_cards.append(f"d{ref} {_deck_nodes(nodes)} D_{ref}")
                netlist_cards.append(f".model D_{ref} D(vf={_fmt(vf)} ron={_fmt(ron)} roff={_fmt(roff)})")
                supported.append(ref)
                continue
            unsupported.append(ref or instance.type)
        except (ValueError, KeyError):
            unsupported.append(ref or instance.type)
    directives, analyses = _directives(document)
    simplis = "\n".join([f"* reconstructed from {document.path}", *directives, *simplis_cards, ".END", ""]) 
    title = str(document.path).replace("\\", "/").replace('"', "'")
    tran = []
    for line in directives:
        if line.upper().startswith(".TRAN"):
            fields = line.split()
            if len(fields) >= 2:
                tran.append(f".tran {fields[1]}")
    netlist = "\n".join([f'.title "{title}"', *netlist_cards, *tran, ".end", ""])
    return ConvertedSchematic(document.path, simplis, netlist, tuple(netlist_cards), tuple(supported), tuple(unsupported), tuple(analyses))


def schematic_to_simplis(document: SXDocument | str) -> str:
    return convert_sxsch(document).simplis


def schematic_to_netlist(document: SXDocument | str) -> str:
    return convert_sxsch(document).netlist


__all__ = ["ConvertedSchematic", "convert_sxsch", "schematic_to_simplis", "schematic_to_netlist"]
