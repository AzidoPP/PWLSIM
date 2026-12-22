"""Target identifiers, periodic gate geometry and frozen AC configurations."""
import hashlib
import math
import re
from dataclasses import replace

import pwlsim as P

from .syntax import ExportError
from .timing import fixed_states


class Identifiers:
    def __init__(self, used=()):
        self.used = {str(x).lower() for x in used}

    def allocate(self, stem, prefix=""):
        safe = re.sub(r"[^A-Za-z0-9_]", "_", stem) or "x"
        if prefix and (safe[0].lower() != prefix.lower() or len(safe) == 1):
            safe = prefix + "_" + safe
        if len(safe) > 55:
            safe = safe[:44] + "_" + hashlib.sha256(stem.encode("utf-8", "surrogatepass")).hexdigest()[:8]
        candidate = safe
        i = 1
        while candidate.lower() in self.used:
            i += 1
            candidate = f"{safe}_{i}"
        self.used.add(candidate.lower())
        return candidate


def unwritable(circuit, *, laws):
    """why a writer that takes a Circuit cannot write it, naming the element, or None.  The writers emit its network
    elements only: no block, carrier or discrete element, and a time-varying source only when ``laws``."""
    discrete = circuit.discrete + [e for e in circuit.elements if "logic" in e.p]       # a LogicSource is a switch
    for elements, what in ((circuit.blocks, "a block"), (circuit.carriers, "a carrier"),
                           (discrete, "the discrete layer of a Circuit (write it as A cards)")):
        if elements:
            return f"{elements[0].name}: {what} has no card form"
    driven = [] if laws else [e.name for e in circuit.elements if "law" in e.p]
    if driven:
        return f"{driven[0]}: a time-varying source cannot be written from a Circuit"
    return None


def freeze_ac(deck):
    """Use the same linearized elements as the engine's fixed-configuration phasor API."""
    out = []
    states = fixed_states(deck, ExportError)
    for d in deck.elements:
        p = dict(d.params)
        if d.kind in ("s", "w", "d"):
            state = states[d.name]
            d = replace(d, kind="r", nodes=d.nodes[:2], values=(p["ron" if state else "roff"],),
                        form="", refs=(), params=())
        elif d.kind == "cq":
            cap = P.cq_capacitance(list(zip(d.values[::2], d.values[1::2])), p.get("ic", 0.), "small")
            d = replace(d, kind="c", values=(float(cap),), params=())
        elif d.kind in ("v", "i"):
            d = replace(d, values=(0.,), form="dc")
        out.append(d)
    return replace(deck, elements=tuple(out), gates={})


def export_period(deck):
    if deck.period is not None and math.isfinite(deck.period) and deck.period > 0:
        return deck.period
    if deck.analysis and deck.analysis.kind == "tran" and 0 < deck.analysis.values[0] < math.inf:
        return deck.analysis.values[0]
    raise ExportError(deck.pos, "timed export requires a positive .period or .tran stop")
