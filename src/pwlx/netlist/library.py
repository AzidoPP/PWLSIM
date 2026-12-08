"""Resolve file-relative includes and select named model-library sections."""
from dataclasses import replace
from pathlib import Path

from .parser import parse
from .syntax import Document, ElaborationError, Include, NetlistError, Position, Section, Subcircuit


def load(path):
    """Read a deck and expand its includes, retaining the positions in each source file."""
    cache = {}

    def read(file, section, at, chain):
        try:
            file = file.resolve()
            entry = (file, section)
            if entry in chain:
                names = " -> ".join(f"{p}[{s}]" if s else str(p) for p, s in (*chain, entry))
                raise ElaborationError(at, f"include cycle: {names}")
            if len(chain) >= 64:
                raise ElaborationError(at, "include nesting exceeds 64")
            if file not in cache:
                cache[file] = parse(file.read_text(encoding="utf-8-sig"), file)
        except NetlistError:
            raise
        except (OSError, UnicodeError, RuntimeError, ValueError) as exc:
            raise ElaborationError(at, f"cannot read {str(file)!r} ({exc})") from None
        cards = cache[file].cards
        if section is not None:
            matches = [c for c in cards if isinstance(c, Section) and c.name == section]
            if len(matches) != 1:
                raise ElaborationError(at, f"expected one library section {section!r} in {file}, found {len(matches)}")
            cards = matches[0].body

        def expand(items):
            for card in items:
                if isinstance(card, Include):
                    yield from read(file.parent / card.path, card.section, card.pos, (*chain, entry))
                elif isinstance(card, Subcircuit):
                    yield replace(card, body=tuple(expand(card.body)))
                elif not isinstance(card, Section):
                    yield card

        return tuple(expand(cards))

    path = Path(path)
    return Document(read(path, None, Position(str(path), 1, 1), ()), str(path))
