"""Card grammar. Parsing is independent of the filesystem and the numerical engine."""
from .expression import bindings, field
from .lexer import Cursor, tokenize
from .syntax import (Directive, Document, Element, Include, Initial, Measure, Model,
                     NetlistSyntaxError, Parameters, Probe, Section, Subcircuit)


# Time-domain source forms: (fewest, most values, name). PWL is checked separately (pairs, R= / TD=).
# Argument order and meaning follow the ngspice 46 manual, section 4.1 (PULSE 4.1.1, SIN 4.1.2, EXP 4.1.3,
# PWL 4.1.4, AM 4.1.6); SFFM is the classic SPICE SFFM(VO VA FC MDI FS ...) that the installed ngspice-46
# runs (sources._sffm_values). GRAMMAR.md states where the values before a delay differ.
_SOURCE_FORMS = {"pulse": (7, 7, "PULSE"), "sin": (3, 6, "SIN"), "pwl": (4, None, "PWL"),
                 "exp": (6, 6, "EXP"), "sffm": (5, 8, "SFFM"), "am": (5, 8, "AM")}


def _fields(c, closing=None):
    items = []
    while not c.done and not (closing and c.is_(closing)):
        items.append(field(c))
        if c.eat(",") and (c.done or (closing and c.is_(closing))):
            c.error("expected a value after comma")
    return tuple(items)


def _group(c):
    c.require("(")
    items = _fields(c, ")")
    c.require(")")
    return items


def _arity(values, lo, hi, pos, what):
    if len(values) < lo or (hi is not None and len(values) > hi):
        want = str(lo) if hi == lo else (f"at least {lo}" if hi is None else f"{lo} to {hi}")
        raise NetlistSyntaxError(pos, f"{what} expects {want} values")


def _names(c, count):
    return tuple(c.name() for _ in range(count))


def _signature(c):
    names = []
    while not c.done and not c.assignment() and not c.is_("params:"):
        names.append(c.name())
    if c.eat("params:") and not c.assignment():
        c.error("expected a parameter assignment")
    return names, bindings(c)


def _element(c, pos, kind, name):
    if kind == "x":
        names, params = _signature(c)
        if not names:
            c.error("expected subcircuit name")
        return Element(pos, kind, name, tuple(names[:-1]), refs=(names[-1],), params=params)
    if kind == "k":
        if c.eat("("):
            refs = []
            while not c.done and not c.is_(")"):
                refs.append(c.name("inductor"))
            c.require(")")
            values = _group(c)
            if len(refs) < 2 or len(values) != len(refs) ** 2:
                raise NetlistSyntaxError(pos, "expected square K matrix for at least two windings")
            return Element(pos, kind, name, (), values, tuple(refs), "matrix")
        refs = _names(c, 2)
        return Element(pos, kind, name, (), (field(c),), refs)
    if kind == "xf":
        nodes, turns = [], []
        while c.eat("("):
            nodes.extend(_names(c, 2))
            turns.append(field(c))
            c.require(")")
        _arity(turns, 2, None, pos, "XF windings")
        return Element(pos, kind, name, tuple(nodes), tuple(turns))
    if kind == "a":
        from .discrete import parse_card
        return parse_card(c, pos, name, Element, field, _group, bindings)
    if kind not in ("r", "l", "c", "cq", "v", "i", "s", "w", "d", "e", "f", "g", "h"):
        raise NetlistSyntaxError(pos, f"unsupported element kind {kind!r}")
    nodes = _names(c, 2)
    if kind in ("r", "c", "l", "cq"):
        values = _group(c) if kind == "cq" else (field(c),)
        if kind == "cq" and (len(values) < 4 or len(values) % 2):
            raise NetlistSyntaxError(pos, "CQ expects at least two voltage/charge pairs")
        params = bindings(c) if kind != "r" else ()
        return Element(pos, kind, name, nodes, values, params=params)
    if kind in ("v", "i"):
        form = "dc"
        params = ()
        if any(c.is_(f) for f in _SOURCE_FORMS) and c.tokens[c.i + 1].kind == "symbol" \
                and c.tokens[c.i + 1].text == "(":
            form = c.name()
            values = _group(c)
            lo, hi, what = _SOURCE_FORMS[form]
            if form == "pwl":
                if len(values) < 4 or len(values) % 2:
                    raise NetlistSyntaxError(pos, "PWL expects at least two time/value pairs")
                # ngspice 46 manual 4.1.4: optional repeat point r= and delay td= after the table
                params = bindings(c)
                for b in params:
                    if b.name not in ("r", "td"):
                        raise NetlistSyntaxError(b.pos, f"PWL accepts R= and TD=, found {b.name!r}")
            else:
                _arity(values, lo, hi, pos, what)
        elif c.is_("ac"):
            values = ()
        else:
            c.eat("dc")
            values = (field(c),)
        ac = ()
        if c.eat("ac"):
            ac = _fields(c)
            _arity(ac, 1, 2, pos, "AC source")
        return Element(pos, kind, name, nodes, values, form=form, params=params, ac=ac)
    if kind == "d":
        return Element(pos, kind, name, nodes, refs=(c.name("diode model"),), params=bindings(c))
    if kind == "s":
        names = []
        while not c.done:
            names.append(c.name("control or switch model"))
        if len(names) == 2:
            return Element(pos, kind, name, nodes, refs=tuple(names), form="gate")
        if len(names) == 3:
            return Element(pos, kind, name, nodes + tuple(names[:2]), refs=(names[2],), form="voltage")
        raise NetlistSyntaxError(pos, "S expects a gate and model or two control nodes and model")
    if kind == "w":
        return Element(pos, kind, name, nodes, refs=_names(c, 2), form="current")
    return _controlled(c, pos, kind, name, nodes)


def _next_is(c, text, offset=1):
    t = c.tokens[min(c.i + offset, len(c.tokens) - 1)]
    return t.kind == "symbol" and t.text == text


def _controlled(c, pos, kind, name, nodes):
    """E/G read node pairs, F/H read sensing sources. Linear forms only: the classic gain, POLY(n) with
    constant and first-order coefficients, VALUE={linear expression}, LAPLACE, INTEG and SLEW."""
    voltage = kind in ("e", "g")
    if c.is_("poly") and _next_is(c, "("):
        c.name()
        c.require("(")
        count_token = c.token
        count = field(c)
        c.require(")")
        if count.op != "number" or count.value != int(count.value) or not 1 <= count.value <= 64:
            raise NetlistSyntaxError(count_token.pos, "POLY expects an integer dimension from 1 to 64")
        n = int(count.value)
        if voltage:
            nodes += _names(c, 2 * n)
            refs = ()
        else:
            refs = _names(c, n)
        coeffs = _fields(c)
        if len(coeffs) < n + 1:
            raise NetlistSyntaxError(pos, f"POLY({n}) expects at least {n + 1} coefficients")
        return Element(pos, kind, name, nodes, coeffs, refs, "poly")
    if c.is_("value") and _next_is(c, "="):
        c.name()
        c.require("=")
        from .expression import linear_field
        return Element(pos, kind, name, nodes, (linear_field(c),), form="value")
    def laplace():
        refs, extra = (), ()
        if voltage:
            extra = _names(c, 2)
        else:
            refs = (c.name("sensing voltage source"),)
        num, den = _group(c), _group(c)
        return Element(pos, kind, name, nodes + extra, (*num, *den), refs, "laplace",
                       params=(_count_binding(len(num), pos),))

    def integ():
        refs, extra = (), ()
        if voltage:
            extra = _names(c, 2)
        else:
            refs = (c.name("sensing voltage source"),)
        gain = field(c)
        return Element(pos, kind, name, nodes + extra, (gain,), refs, "integ", params=bindings(c))

    def slew():
        refs, extra = (), ()
        if voltage:
            extra = _names(c, 2)
        else:
            refs = (c.name("sensing voltage source"),)
        rise, fall = field(c), field(c)
        return Element(pos, kind, name, nodes + extra, (rise, fall), refs, "slew", params=bindings(c))

    # A keyword form is taken only if the whole card parses that way; a node or source that happens to be
    # called laplace / integ / slew keeps the classic reading.
    for keyword, form in (("laplace", laplace), ("integ", integ), ("slew", slew)):
        if c.is_(keyword):
            start = c.i
            try:
                c.name()
                element = form()
                if c.done:
                    return element
            except NetlistSyntaxError:
                pass
            c.i = start
    if voltage:
        nodes += _names(c, 2)
        return Element(pos, kind, name, nodes, (field(c),))
    ref = c.name("sensing voltage source")
    return Element(pos, kind, name, nodes, (field(c),), (ref,))


def _count_binding(count, pos):
    from .syntax import Binding, Expr
    return Binding("nnum", Expr("number", pos, float(count)), pos)


def _probe(c):
    t = c.token
    kind = c.name("signal")
    if kind not in ("v", "i", "vc", "q"):
        raise NetlistSyntaxError(t.pos, f"unknown signal {kind!r}")
    c.require("(")
    names = (c.name(),)
    if kind == "v" and c.eat(","):
        names += (c.name(),)
    c.require(")")
    return Probe(kind, names)


def _measure(c, pos):
    name = c.name("measure name")
    op = c.name("measure operation")
    if op == "efficiency":
        return Measure(pos, name, op, refs=_names(c, 2))
    if op not in ("avg", "rms", "peak", "cross", "period"):
        raise NetlistSyntaxError(pos, f"unknown measure {op!r}")
    probe = _probe(c)
    if op in ("cross", "period"):
        values = (field(c),)
        if not (c.is_("rise") or c.is_("fall")):
            c.error("expected RISE or FALL")
        edge = c.name()
        if not c.done:
            values += (field(c),)
        return Measure(pos, name, op, probe, edge=edge, values=values)
    return Measure(pos, name, op, probe)


def _card(c, head, pos):
    # the kind letter is case-insensitive also when the name is quoted (a quoted name keeps its case)
    if head == ".element":
        return _element(c, pos, c.name("element kind").lower(), c.name("element name"))
    if not head.startswith("."):
        return _element(c, pos, head[0].lower(), head)
    if head == ".title":
        if c.token.kind != "quoted":
            c.error("expected a double-quoted title")
        return Directive(pos, "title", c.take().text)
    if head == ".param":
        if not c.assignment():
            c.error("expected parameter assignment")
        return Parameters(pos, bindings(c))
    if head == ".model":
        name = c.name("model name")
        kind = c.name("model type")
        if kind not in ("sw", "csw", "d"):
            raise NetlistSyntaxError(pos, f"unsupported model type {kind!r}")
        parens = c.eat("(")
        pars = bindings(c)
        if parens:
            c.require(")")
        return Model(pos, name, kind, pars)
    if head == ".include":
        path = c.token
        c.name("include path")
        return Include(pos, path.text, None)
    if head == ".ic":
        values = []
        if c.done:
            c.error("expected an initial condition")
        while not c.done:
            at = c.token.pos
            probe = _probe(c)
            if len(probe.names) != 1:
                raise NetlistSyntaxError(at, "initial conditions expect one node or element")
            c.require("=")
            values.append(Initial(at, probe, field(c)))
        return values
    if head in (".period", ".tran"):
        return Directive(pos, head[1:], values=(field(c),))
    if head == ".steady":
        # HOLD: aperiodic sources are held at their value at the orbit start (SIMPLIS POP semantics,
        # SIMPLIS Reference Manual 10.3); without it the engine refuses them.
        return Directive(pos, "steady", mode="hold" if c.eat("hold") else "")
    if head == ".pwl_gates":
        gate = c.name("gate")
        if not c.is_("("):
            return Directive(pos, "gates", gate, "constant", (field(c),))
        values = []
        while c.is_("("):
            pair = _group(c)
            _arity(pair, 2, 2, pos, "gate interval")
            values.extend(pair)
        return Directive(pos, "gates", gate, "intervals", tuple(values))
    if head in (".ac", ".step"):
        name = ""
        if head == ".step":
            c.require("param")
            name = c.name("step parameter")
        modes = ("list", "lin", "dec") if head == ".ac" else ("list", "lin", "log")
        if not any(c.is_(mode) for mode in modes):
            c.error("expected " + " or ".join(s.upper() for s in modes))
        mode = c.name()
        values = _fields(c)
        _arity(values, 1 if mode == "list" else 3, None if mode == "list" else 3, pos, mode)
        return Directive(pos, head[1:], name, mode, values)
    if head == ".measure":
        return _measure(c, pos)
    raise NetlistSyntaxError(pos, f"unsupported directive {head!r}")


def parse(text, filename="<string>"):
    """Parse one text into an immutable Document. Include paths are retained for load()."""
    filename = str(filename)
    cards, blocks = [], []
    for tokens in tokenize(text, filename):
        c = Cursor(tokens)
        pos = c.token.pos
        head = c.name("element or directive")
        if head == ".end":
            if blocks:
                raise NetlistSyntaxError(pos, f"expected {blocks[-1][0]} before .end")
            c.finish()
            break
        if head in (".ends", ".endl"):
            if not blocks or blocks[-1][0] != head:
                raise NetlistSyntaxError(pos, f"unexpected {head}")
            _, name, start, data, outer = blocks.pop()
            if not c.done and c.name() != name:
                raise NetlistSyntaxError(pos, f"expected closing name {name!r}")
            item = (Section(start, name, tuple(cards)) if head == ".endl"
                    else Subcircuit(start, name, data[0], data[1], tuple(cards)))
            outer.append(item)
            cards = outer
        elif head == ".subckt":
            if any(b[0] == ".ends" for b in blocks):
                raise NetlistSyntaxError(pos, "nested subcircuit definition")
            name = c.name("subcircuit name")
            pins, defaults = _signature(c)
            if len(set(pins)) != len(pins) or any(p.lower() in ("0", "gnd") for p in pins):
                raise NetlistSyntaxError(pos, "expected distinct nonground formal pins")
            blocks.append((".ends", name, pos, (tuple(pins), defaults), cards))
            cards = []
        elif head == ".lib":
            tok = c.token
            name = c.name("library section or path")
            if c.done:
                if blocks:
                    raise NetlistSyntaxError(pos, "library section must be at file level")
                blocks.append((".endl", name, pos, (), cards))
                cards = []
            else:
                cards.append(Include(pos, tok.text, c.name("library section")))
        else:
            item = _card(c, head, pos)
            if isinstance(item, list):
                cards.extend(item)
            else:
                cards.append(item)
        c.finish()
    if blocks:
        closer, name, start, *_ = blocks[-1]
        raise NetlistSyntaxError(start, f"expected {closer} for {name!r}")
    return Document(tuple(cards), filename)
