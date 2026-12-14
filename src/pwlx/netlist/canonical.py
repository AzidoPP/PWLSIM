"""Lossless canonical writer for a flattened deck or a public Circuit."""
import json
import math
from dataclasses import replace

import numpy as np
import pwlsim as P

from .deck import Analysis, Deck, Device
from .syntax import ExportError, Position


def number(value):
    return repr(float(value))


def quoted(name):
    return json.dumps(str(name), ensure_ascii=True)


def as_deck(value, period=None, gates=None, tran_stop=None):
    pos = value.pos if isinstance(value, Deck) else Position("<Circuit>", 1, 1)
    for name, time in (("period", period), ("transient stop", tran_stop)):
        try:
            valid = time is None or 0 < float(time) < math.inf
        except (ValueError, TypeError, OverflowError):
            valid = False
        if not valid:
            raise ExportError(pos, f"{name} must be finite and positive")
    if isinstance(value, Deck):
        if period is not None or gates is not None:
            raise ExportError(value.pos, "period and gates are already specified by the Deck")
        if tran_stop is None:
            return value
        return replace(value, analysis=Analysis(value.pos, "tran", (float(tran_stop),)))
    if not isinstance(value, P.Circuit):
        raise TypeError("expected Deck or pwlsim.Circuit")
    if value.discrete:
        raise ExportError(pos, f"{value.discrete[0].name}: the discrete layer of a Circuit (clocks, sampled blocks, "
                               "logic, comparators on output expressions) has no card form; write it as A cards")
    elements = []
    for e in value.elements:
        kind = e.kind.lower()
        nodes = () if e.n1 is None else (e.n1, e.n2)
        refs, fields, pars, form = (), (), {}, ""
        if kind in ("r", "l", "c", "v", "i"):
            fields = (float(e.val),)
            if kind in ("c", "l"):
                pars["ic"] = e.p["v0" if kind == "c" else "i0"]
            elif kind in ("v", "i"):
                form = "dc"
                law = e.p.get("law")
                if law is not None:
                    card = getattr(law, "source_card", None)
                    if card is None or law.idle_in_steady_state:
                        raise ExportError(pos, f"{e.name}: waveform has no lossless source card")
                    form, fields, params = card
                    pars = dict(params)
        elif kind in ("e", "g"):
            terms = e.p["control"]
            if e.p["form"][0] in ("H", "F") and not e.val:
                kind = e.p["form"][0].lower()
                refs, fields = (e.p["form"][1],), (e.p["form"][2],)
            else:
                form = "linear"
                voltages, currents = [], []
                for signal, gain in terms:
                    if signal.startswith("v(") and signal.endswith(")"):
                        nodes += (signal[2:-1], "0")
                        voltages.append(gain)
                    elif signal.endswith(".i"):
                        refs += (signal[:-2],)
                        currents.append(gain)
                    else:
                        raise ExportError(pos, f"{e.name}: control {signal!r} has no linear card form")
                fields = (e.val, *voltages, *currents)
        elif kind == "sw":
            kind, refs, form = "s", (e.p["gate"],), "gate"
            pars = {k: e.p[k] for k in ("ron", "roff")}
        elif kind == "d":
            pars = {k: e.p[k] for k in ("vf", "ron", "roff", "tau") if e.p[k] is not None}
            pars["ic"] = e.p["q0"]
        elif kind == "cq":
            fields = tuple(map(float, e.val.flat))
            pars["ic"] = e.p["v0"]
        elif kind == "k":
            refs, fields, form = tuple(e.p["lnames"]), tuple(map(float, e.val.flat)), "matrix"
        elif kind == "xf":
            nodes = tuple(n for a, b, _ in e.val for n in (a, b))
            fields = tuple(w[2] for w in e.val)
        else:
            raise ExportError(pos, f"{e.name}: unsupported Circuit element {e.kind!r}")
        elements.append(Device(pos, kind, e.name, nodes, fields, refs, form, tuple(pars.items())))
    schedule = {}
    known = {e.refs[0] for e in elements if e.form == "gate"}
    for name, timing in (gates or {}).items():
        if name not in known:
            raise ExportError(pos, f"unused gate schedule {name!r}")
        if np.isscalar(timing):
            if timing not in (0, 1):
                raise ExportError(pos, f"gate {name!r} must be zero or one")
            schedule[name] = int(timing)
        else:
            spans = tuple((float(a), float(b)) for a, b in timing)
            if any(not math.isfinite(t) for pair in spans for t in pair):
                raise ExportError(pos, f"gate {name!r} needs finite interval endpoints")
            schedule[name] = tuple((a, b) for a, b in spans if b > a) or 0
    a = Analysis(pos, "tran", (float(tran_stop),)) if tran_stop is not None else None
    return Deck(value.title, tuple(elements), float(period) if period is not None else None, schedule, a, (), {}, pos)


def _values(seq):
    return " ".join(number(v) for v in seq)


def _controlled(d):
    """Card tail of a linear (VALUE), LAPLACE, INTEG or SLEW controlled source."""
    if d.form == "linear":
        from .sources import linear_terms
        const, vterms, iterms = linear_terms(d)
        terms = [number(const)]
        terms += [f"({number(g)})*v({quoted(a)},{quoted(b)})" for (a, b), g in vterms]
        terms += [f"({number(g)})*i({quoted(r)})" for r, g in iterms]
        return ["VALUE={" + " + ".join(terms) + "}"]
    sense = [quoted(n) for n in d.nodes[2:4]] if d.kind in ("e", "g") else [quoted(d.refs[0])]
    if d.form == "laplace":
        from .sources import laplace_parts
        num, den = laplace_parts(d)
        return ["LAPLACE", *sense, "(" + _values(num) + ")", "(" + _values(den) + ")"]
    if d.form == "slew":
        return ["SLEW", *sense, number(d.values[0]), number(d.values[1])]
    p = dict(d.params)
    return ["INTEG", *sense, number(d.values[0]), *(f"{k.upper()}={number(p[k])}" for k in ("lo", "hi") if k in p)]


def probe_text(probe):
    return probe.kind.upper() + "(" + ",".join(quoted(n) for n in probe.names) + ")"


def write(value, *, period=None, gates=None, tran_stop=None):
    """Return canonical text. A Deck writes its evaluated operating point, including analyses."""
    deck = as_deck(value, period, gates, tran_stop)
    lines = [".title " + quoted(deck.title)] if deck.title else []
    models = {}
    for d in deck.elements:
        p = dict(d.params)
        if d.kind == "a":
            from .discrete import canonical_fields
            lines.append(" ".join([".element", "A", quoted(d.name), *canonical_fields(d, quoted, number, _values)]))
            continue
        fields = [".element", d.kind.upper(), quoted(d.name)]
        if d.kind not in ("k", "xf"):
            fields.extend(quoted(n) for n in d.nodes)
        if d.kind in ("e", "f", "g", "h") and d.form:
            fields = fields[:5]
            fields.extend(_controlled(d))
        elif d.kind in ("r", "c", "l", "e", "f", "g", "h"):
            fields.extend(quoted(r) for r in d.refs)
            fields.append(_values(d.values))
        elif d.kind == "cq":
            fields.append("(" + _values(d.values) + ")")
        elif d.kind == "k":
            fields.extend(("(" + " ".join(quoted(r) for r in d.refs) + ")", "(" + _values(d.values) + ")"))
        elif d.kind == "xf":
            for a, b, turns in zip(d.nodes[::2], d.nodes[1::2], d.values):
                fields.append(f"({quoted(a)} {quoted(b)} {number(turns)})")
        elif d.kind in ("v", "i"):
            if d.form == "dc":
                fields.extend(["DC", number(d.values[0] if d.values else 0.)])
            else:
                fields.append(d.form.upper() + "(" + _values(d.values) + ")")
                fields.extend(f"{k.upper()}={number(p[k])}" for k in ("r", "td") if k in p)
            if d.ac:
                fields.extend(["AC", _values(d.ac)])
        else:
            kind = {"s": "SW", "w": "CSW", "d": "D"}[d.kind]
            params = tuple(sorted((k, v) for k, v in p.items() if k != "ic"))
            key = (kind, params)
            if key not in models:
                models[key] = f"model_{len(models) + 1}"
            fields.extend(quoted(r) for r in d.refs)
            fields.append(models[key])
        if "ic" in p:
            fields.append("IC=" + number(p["ic"]))
        lines.append(" ".join(fields))
    for (kind, params), name in models.items():
        attrs = " ".join(k + "=" + number(v) for k, v in params)
        lines.append(f".model {name} {kind} ({attrs})")
    if deck.period is not None:
        lines.append(".period " + number(deck.period))
    for name, timing in deck.gates.items():
        schedule = (str(timing) if isinstance(timing, int)
                    else " ".join(f"({number(a)} {number(b)})" for a, b in timing))
        lines.append(f".pwl_gates {quoted(name)} {schedule}")
    a = deck.analysis
    if a:
        tail = " ".join(s for s in (a.mode.upper(), _values(a.values)) if s)
        lines.append(("." + a.kind + " " + tail).rstrip())
    for m in deck.measures:
        fields = [".measure", quoted(m.name), m.op.upper()]
        if m.probe:
            fields.append(probe_text(m.probe))
        fields.extend(quoted(n) for n in m.refs)
        if m.edge:
            fields.extend([number(m.values[0]), m.edge.upper(), _values(m.values[1:])])
        lines.append(" ".join(fields).rstrip())
    return "\n".join([*lines, ".end", ""])
