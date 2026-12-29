"""Lexical parameter and model scopes, hierarchy flattening and structural checks."""
import math

from .components import check_device, coupled, initial_conditions
from .deck import Analysis, Deck, Device, Measurement
from .expression import evaluate
from .grids import frequency_span, integer
from .syntax import (Directive, ElaborationError, Include, Initial, Measure, Model,
                     Parameters, Position, Section, Subcircuit)
from .topology import validate_topology


class _Scope:
    def __init__(self, bindings, overrides, parent=None):
        self.parent = parent
        self.defs = {}
        self.values = dict(overrides)
        self.active = []
        for b in bindings:
            if b.name in ("pi", "inf") or b.name in self.defs:
                raise ElaborationError(b.pos, f"duplicate or reserved parameter {b.name!r}")
            self.defs[b.name] = b

    def get(self, name):
        if name in self.values:
            return self.values[name]
        if name not in self.defs:
            if self.parent:
                return self.parent.get(name)
            raise KeyError(name)
        b = self.defs[name]
        if name in self.active:
            path = " -> ".join([*self.active, name])
            raise ElaborationError(b.pos, f"parameter cycle: {path}")
        if len(self.active) >= 64:
            raise ElaborationError(b.pos, "parameter nesting exceeds 64")
        self.active.append(name)
        try:
            value = evaluate(b.expr, self.get)
            self.values[name] = value
            return value
        finally:
            self.active.pop()

    def all(self):
        for name in self.defs:
            self.get(name)
        return dict(self.values)

    def fields(self, values):
        return tuple(evaluate(expr, self.get) for expr in values)


def _params(cards):
    return [binding for c in cards if isinstance(c, Parameters) for binding in c.params]


def _models(cards, scope):
    result = {}
    for card in cards:
        if not isinstance(card, Model):
            continue
        if card.name in result:
            raise ElaborationError(card.pos, f"duplicate model {card.name!r}")
        fields = {b.name: evaluate(b.expr, scope.get) for b in card.params}
        required = {"ron", "roff", "vf"} if card.kind == "d" else {"ron", "roff"}
        optional = {"sw": {"vt", "vh", "init"}, "csw": {"it", "ih", "init"}, "d": {"tau"}}[card.kind]
        missing = required - fields.keys()
        extra = fields.keys() - required - optional
        if missing:
            raise ElaborationError(card.pos, f"model {card.name!r} requires {', '.join(sorted(missing))}")
        if extra:
            raise ElaborationError(card.pos, f"unknown model parameter {', '.join(sorted(extra))}")
        # the resistances and drop through the element rules of the core (pwlsim.validate)
        import pwlsim.validate as V
        try:
            if card.kind == "d":
                V.diode_parameters(card.name, fields)
            else:
                V.switch_parameters(card.name, fields)
                V.sensing_parameters(card.name, fields)
        except V.InputError as err:
            raise ElaborationError(card.pos, str(err)) from None
        result[card.name] = (card.kind, fields)
    return result


def parameter_scope(document, overrides=None):
    """Build the top-level scope. Overrides are absolute values in SI units."""
    pos = Position(document.file, 1, 1)
    scope = _Scope(_params(document.cards), {})
    for name, value in (overrides or {}).items():
        key = name if name in scope.defs else str(name).lower()
        if key not in scope.defs:
            raise ElaborationError(pos, f"undefined override parameter {name!r}")
        try:
            value = float(value)
        except (ValueError, TypeError, OverflowError):
            raise ElaborationError(pos, f"expected numeric override for {name!r}") from None
        if not math.isfinite(value):
            raise ElaborationError(pos, f"expected finite override for {name!r}")
        scope.values[key] = value
    return scope


def _ground(node):
    return "0" if node.lower() in ("0", "gnd") else node


# Element parameters other than IC= (key: kind, form); "nnum" is the numerator length the parser records.
_ELEMENT_PARAMETERS = {("v", "pwl"): ("r", "td"), ("i", "pwl"): ("r", "td"),
                       **{(k, "laplace"): ("nnum",) for k in "efgh"},
                       **{(k, "integ"): ("ic", "lo", "hi") for k in "efgh"}}


def _linear_device(c, name, nd, refs, scope, node, prefix):
    """POLY(n) and VALUE= controlled sources as one linear form 'linear':
    nodes = (p, n, a1, b1, ...) voltage terms, refs = current terms (sensing sources),
    values = (constant, voltage coefficients..., current coefficients...)."""
    from .expression import linear
    if c.form == "poly":
        coeffs = scope.fields(c.values)
        n = len(c.nodes) // 2 - 1 if c.kind in ("e", "g") else len(c.refs)
        if any(coeffs[n + 1:]):
            raise ElaborationError(c.pos, f"{name}: POLY({n}) terms above first order are not piecewise linear "
                                          "(only the constant and first-order coefficients may be nonzero)")
        const, gains = coeffs[0], coeffs[1:n + 1]
        if c.kind in ("e", "g"):
            vt, it = tuple(zip(nd[2::2], nd[3::2])), ()
            vg, ig = gains, ()
        else:
            vt, it, vg, ig = (), refs, (), gains
    else:
        const, terms = linear(c.values[0], scope.get)
        vt, vg, it, ig = [], [], [], []
        for key, coef in terms.items():
            if key[0] == "v":
                a, b = node(key[1]), node(key[2])
                vt.append((a, b))
                vg.append(coef)
            else:
                it.append(prefix + key[1])
                ig.append(coef)
    nodes = (*nd[:2], *(n for pair in vt for n in pair))
    dev = Device(c.pos, c.kind, name, nodes, (const, *vg, *ig), tuple(it), "linear")
    check_device(dev)
    return dev


def _registered_device(c, name, ref, scope):
    """Subcircuit of an X card that names a registered device (pwlx.devices.library): the device's canonical
    network for the instance's parameter values. A deck subcircuit of the same name takes precedence."""
    from ..devices.library import DEVICES, netlist_subcircuit
    if ref not in DEVICES:
        raise ElaborationError(c.pos, f"{name}: unknown subcircuit {ref!r}")
    values = {b.name: evaluate(b.expr, scope.get) for b in c.params}
    try:
        return netlist_subcircuit(ref, values)
    except ValueError as error:
        raise ElaborationError(c.pos, f"{name}: {error}") from None


def _check_measures(deck):
    if not deck.measures:
        return
    elements = {d.name: d for d in deck.elements}
    nodes = {"0"} | {n for d in deck.elements for n in d.nodes}
    branches = {d.name for d in deck.elements if d.kind not in ("xf", "k")}
    for d in deck.elements:
        if d.kind == "xf":
            branches.update(f"{d.name}.w{j}" for j in range(len(d.values)))
    for m in deck.measures:
        if deck.analysis and deck.analysis.kind == "ac":
            raise ElaborationError(m.pos, "time-domain measures require .tran or .steady")
        if m.op == "efficiency":
            for n in m.refs:
                if n not in elements or elements[n].kind == "k":
                    raise ElaborationError(m.pos, f"{m.name}: unknown power target {n!r}")
        elif m.probe.kind == "v":
            for n in m.probe.names:
                if _ground(n) not in nodes:
                    raise ElaborationError(m.pos, f"{m.name}: unknown node {n!r}")
        else:
            n, = m.probe.names
            if n not in branches:
                raise ElaborationError(m.pos, f"{m.name}: unknown branch {n!r}")
            if m.probe.kind == "q":
                d = elements.get(n)
                if d is None or not (d.kind == "cq" or d.kind == "d" and "tau" in dict(d.params)):
                    raise ElaborationError(m.pos, f"{m.name}: {n!r} has no charge state")
        if m.op in ("cross", "period"):
            if not math.isfinite(m.values[0]):
                raise ElaborationError(m.pos, "crossing level must be finite")
            if len(m.values) > 1:
                integer(m.values[1], m.pos, "occurrence")


def elaborate(document, parameters=None):
    """Resolve one parameter point into a checked, flat Deck without compiling an engine."""
    pos = Position(document.file, 1, 1)
    root = parameter_scope(document, parameters)
    global_models = _models(document.cards, root)
    subcircuits = {}
    for card in document.cards:
        if isinstance(card, Subcircuit):
            if card.name in subcircuits:
                raise ElaborationError(card.pos, f"duplicate subcircuit {card.name!r}")
            subcircuits[card.name] = card
    devices, initials, measures = [], [], []
    gates, nodes, gate_origins, used, commands = {}, {}, {}, set(), {}
    gate_pos = {}
    step_names, measure_names = set(), set()

    def expand(cards, scope, models, path, pins, stack):
        prefix = ":".join(path) + ":" if path else ""

        def binding(name):
            name = _ground(name)
            if name == "0":
                return name, ((), name)
            return pins.get(name, (prefix + name, (path, name)))

        def node(name, at, registry):
            flat, origin = binding(name)
            if registry is not None and registry.setdefault(flat, origin) != origin:
                raise ElaborationError(at, f"ambiguous hierarchical node {flat!r}")
            return flat

        for c in cards:
            if isinstance(c, (Parameters, Model, Section)):
                continue
            if isinstance(c, Include):
                raise ElaborationError(c.pos, "unresolved include, use load(path) to read a file")
            if isinstance(c, Subcircuit):
                if path:
                    raise ElaborationError(c.pos, "subcircuit definitions must be at file level")
                continue
            if isinstance(c, Initial):
                kind, target = c.probe.kind, c.probe.names[0]
                name = node(target, c.pos, None) if kind == "v" else prefix + target
                initials.append((c.pos, kind, name, evaluate(c.value, scope.get)))
                continue
            if isinstance(c, Measure):
                if path:
                    raise ElaborationError(c.pos, ".measure must be at file level")
                if c.name in measure_names:
                    raise ElaborationError(c.pos, f"duplicate measure {c.name!r}")
                measure_names.add(c.name)
                measures.append(Measurement(c.pos, c.name, c.op, c.probe, c.refs, c.edge, scope.fields(c.values)))
                continue
            if isinstance(c, Directive):
                if c.kind == "gates":
                    name = node(c.name, c.pos, None)
                    if name in gates:
                        raise ElaborationError(c.pos, f"duplicate gate schedule {name!r}")
                    gate_pos[name] = c.pos
                    v = scope.fields(c.values)
                    if c.mode == "constant":
                        if v[0] not in (0, 1):
                            raise ElaborationError(c.pos, "constant gate must be zero or one")
                        gates[name] = int(v[0])
                    else:
                        pairs = tuple(zip(v[::2], v[1::2]))
                        if any(not math.isfinite(a) or not math.isfinite(b) or b <= a for a, b in pairs):
                            raise ElaborationError(c.pos, "gate intervals need finite start < end")
                        gates[name] = pairs
                else:
                    if path:
                        raise ElaborationError(c.pos, f".{c.kind} must be at file level")
                    if c.kind == "step":
                        if c.name not in root.defs or c.name in step_names:
                            raise ElaborationError(c.pos, f"undeclared or duplicate step parameter {c.name!r}")
                        step_names.add(c.name)
                        continue
                    key = "analysis" if c.kind in ("ac", "tran", "steady") else c.kind
                    if key in commands:
                        raise ElaborationError(c.pos, f"duplicate {key} directive")
                    commands[key] = c
                continue
            name = prefix + c.name
            if name in used:
                raise ElaborationError(c.pos, f"duplicate element or instance {name!r}")
            used.add(name)
            if c.kind == "x":
                ref = c.refs[0]
                if ref in stack or len(stack) >= 64:
                    raise ElaborationError(c.pos, f"{name}: recursive or over-deep instance of {ref!r}")
                override = {}
                if ref in subcircuits:
                    sub = subcircuits[ref]
                    defaults = {b.name for b in sub.defaults}
                    for b in c.params:
                        if b.name not in defaults:
                            raise ElaborationError(b.pos, f"{name}: unknown instance parameter {b.name!r}")
                        override[b.name] = evaluate(b.expr, scope.get)
                else:
                    sub = _registered_device(c, name, ref, scope)
                if len(c.nodes) != len(sub.pins):
                    raise ElaborationError(c.pos, f"{name}: {ref} expects {len(sub.pins)} pins, found {len(c.nodes)}")
                local = _Scope((*sub.defaults, *_params(sub.body)), override, root)
                local.all()
                expand(sub.body, local, global_models | _models(sub.body, local),
                       (*path, c.name), dict(zip(sub.pins, map(binding, c.nodes))), (*stack, ref))
                continue
            nd = tuple(node(n, c.pos, nodes) for n in c.nodes)
            if c.kind == "a":
                from .discrete import FUNCTIONS, check_parameters, function_of
                check_parameters(c, name)
                n_elem = FUNCTIONS[function_of(c)][2]
                bits = c.refs[:len(c.refs) - n_elem]
                refs = tuple(node(b, c.pos, gate_origins) for b in bits) + tuple(prefix + r for r in
                                                                               c.refs[len(bits):])
                pars = {b.name: evaluate(b.expr, scope.get) for b in c.params}
                devices.append(Device(c.pos, "a", name, nd, scope.fields(c.values), refs, c.form,
                                      tuple(pars.items())))
                continue
            pars = {}
            allowed = _ELEMENT_PARAMETERS.get((c.kind, c.form), ("ic",))
            for b in c.params:
                if b.name not in allowed:
                    raise ElaborationError(b.pos, f"{name}: unknown element parameter {b.name!r}")
                pars[b.name] = evaluate(b.expr, scope.get)
            refs = tuple(prefix + r for r in c.refs)
            if c.form in ("value", "poly"):
                devices.append(_linear_device(c, name, nd, refs, scope, lambda n: node(n, c.pos, nodes), prefix))
                continue
            if c.kind in ("s", "w", "d"):
                ref = c.refs[-1]
                expected = {"s": "sw", "w": "csw", "d": "d"}[c.kind]
                if ref not in models or models[ref][0] != expected:
                    raise ElaborationError(c.pos, f"{name}: expected {expected.upper()} model {ref!r}")
                pars.update(models[ref][1])
                refs = refs[:-1]
                if c.form == "gate":
                    refs = (node(c.refs[0], c.pos, gate_origins),)
            dev = Device(c.pos, c.kind, name, nd, scope.fields(c.values), refs, c.form,
                         tuple(pars.items()), scope.fields(c.ac))
            check_device(dev)
            devices.append(dev)

    expand(document.cards, root, global_models, (), {}, ())
    elements = tuple(initial_conditions(tuple(coupled(devices)), initials))
    by_name = {d.name: d for d in elements}
    for d in elements:
        if d.kind in ("f", "h", "w") or d.form == "linear":
            for ref in d.refs:
                if ref not in by_name or by_name[ref].kind not in ("v", "e", "h"):
                    raise ElaborationError(d.pos, f"{d.name}: expected sensing voltage source {ref!r}")
    from .discrete import bits_read, bits_written, function_of, reset_law
    for d in elements:
        if d.kind == "a" and function_of(d) == "reset":
            target, state, _, _ = reset_law(d)
            block = by_name.get(target)
            if block is None or block.kind not in "efgh" or block.form not in ("laplace", "integ", "slew"):
                raise ElaborationError(d.pos, f"{d.name}: RESET needs a LAPLACE, INTEG or SLEW card, found {target!r}")
            if block.form in ("integ", "slew"):
                order = 1
            else:
                from .sources import laplace_parts
                den = [x for x in laplace_parts(block)[1]]
                while den and den[0] == 0.:
                    den.pop(0)
                order = len(den) - 1
            if not 0 <= state < order:
                raise ElaborationError(d.pos, f"{d.name}: STATE={state} outside the {order} state(s) of {target}")
    unused = (gates.keys() - {d.refs[0] for d in elements if d.form == "gate"}
              - {b for d in elements if d.kind == "a" for b in bits_read(d)})
    if unused:
        first = min(unused, key=lambda g: (gate_pos[g].line, gate_pos[g].column))
        raise ElaborationError(gate_pos[first], f"unused gate schedule {first!r}")
    # a bit read by an A card is written by an A card, a .pwl_gates schedule or a switch's sensed gate
    written = ({b for d in elements if d.kind == "a" for b in bits_written(d)} | gates.keys()
               | {d.refs[0] for d in elements if d.form == "gate"})
    for d in elements:
        if d.kind == "a":
            for b in bits_read(d):
                if b not in written:
                    raise ElaborationError(d.pos, f"{d.name}: bit {b!r} is read but no card writes it (an A card, "
                                                  f"a .pwl_gates schedule or a switch gate)")
    clock = commands.get("period")
    period = root.fields(clock.values)[0] if clock else None
    if period is not None and not (math.isfinite(period) and period > 0):
        raise ElaborationError(clock.pos, "period must be finite and positive")
    a = commands.get("analysis")
    analysis = Analysis(a.pos, a.kind, root.fields(a.values), a.mode) if a else None
    if analysis and a.kind == "ac":
        frequency_span(a.mode, analysis.values, a.pos)
    if analysis and a.kind == "tran" and not (0 < analysis.values[0] < math.inf):
        raise ElaborationError(a.pos, "transient stop must be finite and positive")
    if a and a.kind == "steady" and period is None:
        raise ElaborationError(a.pos, ".steady requires .period")
    title = commands["title"].name if "title" in commands else ""
    deck = Deck(title, elements, period, gates, analysis, tuple(measures), root.all(), pos)
    _check_measures(deck)
    validate_topology(deck)
    # the cards whose values the core declarations judge (passives, switches, diodes, A cards) through those
    # declarations; sources and controlled sources are judged by their laws when the deck is built
    from .circuit import build
    build(deck, skip=("v", "i", "e", "f", "g", "h"))
    return deck
