"""Recursive-descent expression grammar and real-valued evaluation."""
import math
import re

from .lexer import Cursor, tokenize
from .syntax import Binding, ElaborationError, Expr, NetlistSyntaxError, Position

_NUMBER = re.compile(r"([0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:e([+-]?[0-9]+))?(meg|[fpnumkgt])?", re.I)
_EXPONENT = {"": 0, "f": -15, "p": -12, "n": -9, "u": -6, "m": -3,
             "k": 3, "meg": 6, "g": 9, "t": 12}
_FUNCTIONS = {
    "abs": (abs, 1), "sqrt": (math.sqrt, 1), "exp": (math.exp, 1),
    "ln": (math.log, 1), "log": (math.log, 1), "log10": (math.log10, 1),
    "sin": (math.sin, 1), "cos": (math.cos, 1), "tan": (math.tan, 1),
    "asin": (math.asin, 1), "acos": (math.acos, 1), "atan": (math.atan, 1),
    "atan2": (math.atan2, 2), "floor": (math.floor, 1), "ceil": (math.ceil, 1),
    "min": (lambda *a: min(a), None), "max": (lambda *a: max(a), None),
    "pow": (math.pow, 2),
}


def decimal(text):
    """Value of an unsigned decimal literal with one optional engineering suffix; ValueError for any other tail (a
    unit) and beyond the finite range.  One decimal conversion makes 10u bit-identical to the Python literal 10e-6."""
    match = _NUMBER.fullmatch(text)
    if not match:
        raise ValueError(f"expected decimal number with a known suffix, found {text!r}")
    mantissa, exponent, suffix = match.groups()
    exponent = exponent or "0"
    digits = exponent.lstrip("+-").lstrip("0")
    power = int(digits[:8] or "0")
    if exponent.startswith("-"):
        power = -power
    value = float(f"{mantissa}e{power + _EXPONENT[(suffix or '').lower()]}")
    if not math.isfinite(value):
        raise ValueError("numeric literal exceeds the finite range")
    return value


def _atom(cursor):
    t = cursor.token
    name = cursor.name("number or parameter")
    if t.kind == "word" and (name[0].isdigit() or name.startswith(".")):
        try:
            return Expr("number", t.pos, decimal(t.text))
        except ValueError as error:
            raise NetlistSyntaxError(t.pos, str(error)) from None
    return Expr("name", t.pos, name)


def _probe(cursor, t, kind):
    """v(node[, node]) or i(source) inside a VALUE expression: names, not expressions."""
    names = [cursor.name("node" if kind == "v" else "sensing voltage source")]
    if kind == "v" and cursor.eat(","):
        names.append(cursor.name("node"))
    cursor.require(")")
    return Expr("probe", t.pos, kind, tuple(Expr("name", t.pos, n) for n in names))


def _expression(cursor, minimum=0, depth=0, probes=False):
    if depth >= 64:
        cursor.error("expression nesting exceeds 64")
    t = cursor.token
    if cursor.eat("+") or cursor.eat("-"):
        left = Expr("unary", t.pos, t.text, (_expression(cursor, 25, depth + 1, probes),))
    elif cursor.eat("("):
        left = _expression(cursor, 0, depth + 1, probes)
        cursor.require(")")
    elif cursor.eat("{"):
        left = _expression(cursor, 0, depth + 1, probes)
        cursor.require("}")
    else:
        left = _atom(cursor)
        if probes and left.op == "name" and left.value in ("v", "i") and cursor.eat("("):
            left = _probe(cursor, t, left.value)
        elif left.op == "name" and cursor.eat("("):
            if left.value not in _FUNCTIONS:
                raise NetlistSyntaxError(t.pos, f"unknown function {left.value!r}")
            args = [_expression(cursor, 0, depth + 1, probes)]
            while cursor.eat(","):
                args.append(_expression(cursor, 0, depth + 1, probes))
            cursor.require(")")
            arity = _FUNCTIONS[left.value][1]
            if arity is not None and len(args) != arity:
                raise NetlistSyntaxError(t.pos, f"{left.value} expects {arity} arguments")
            left = Expr("call", t.pos, left.value, tuple(args))
    rank = {"+": 10, "-": 10, "*": 20, "/": 20, "^": 30, "**": 30}
    while cursor.token.kind == "symbol" and rank.get(cursor.token.text, -1) >= minimum:
        op = cursor.take()
        prec = rank[op.text]
        right = _expression(cursor, prec if prec == 30 else prec + 1, depth + 1, probes)
        left = Expr("binary", op.pos, op.text, (left, right))
    return left


def linear_field(cursor):
    """The braced VALUE expression of a controlled source; v(...) and i(...) are probes."""
    cursor.require("{")
    expr = _expression(cursor, probes=True)
    cursor.require("}")
    return expr


def linear(expr, lookup):
    """Evaluate a VALUE expression as constant + sum of coefficient * probe. Products need one constant
    factor, divisors and function arguments must be constant: anything else is not linear and raises
    ElaborationError (a nonlinear behavioural source is not piecewise linear). Returns (constant, terms)
    with terms {('v', a, b) | ('i', name): coefficient} in first-appearance order."""
    def walk(node):
        if node.op == "probe":
            names = tuple(a.value for a in node.args)
            key = ("v", names[0], names[1] if len(names) > 1 else "0") if node.value == "v" else ("i", names[0])
            return 0., {key: 1.}
        if node.op in ("number", "name"):
            return evaluate(node, lookup), {}
        if node.op == "call":
            parts = [walk(a) for a in node.args]
            if any(p[1] for p in parts):
                raise ElaborationError(node.pos, f"{node.value}() of a circuit signal is not linear")
            return evaluate(Expr("call", node.pos, node.value, tuple(Expr("number", node.pos, p[0])
                                                                    for p in parts))), {}
        if node.op == "unary":
            c, t = walk(node.args[0])
            return (-c, {k: -v for k, v in t.items()}) if node.value == "-" else (c, t)
        (ca, ta), (cb, tb) = walk(node.args[0]), walk(node.args[1])
        op = node.value
        if op in ("+", "-"):
            s = 1. if op == "+" else -1.
            terms = dict(ta)
            for k, v in tb.items():
                terms[k] = terms.get(k, 0.) + s * v
            return ca + s * cb, terms
        if op == "*":
            if ta and tb:
                raise ElaborationError(node.pos, "a product of two circuit signals is not linear")
            k, (c, t) = (cb, (ca, ta)) if ta else (ca, (cb, tb))
            return c * k, {n: v * k for n, v in t.items()}
        if tb:
            raise ElaborationError(node.pos, f"'{op}' of a circuit signal is not linear")
        if op == "/":
            if cb == 0:
                raise ElaborationError(node.pos, "invalid '/' expression (division by zero)")
            return ca / cb, {n: v / cb for n, v in ta.items()}
        if ta:
            raise ElaborationError(node.pos, "a power of a circuit signal is not linear")
        return evaluate(Expr("binary", node.pos, op, (Expr("number", node.pos, ca), Expr("number", node.pos, cb)))), {}
    return walk(expr)


def field(cursor):
    if cursor.eat("{"):
        expr = _expression(cursor)
        cursor.require("}")
        return expr
    tok = cursor.token
    if cursor.eat("+") or cursor.eat("-"):
        return Expr("unary", tok.pos, tok.text, (field_unsigned(cursor),))
    return _atom(cursor)


def field_unsigned(cursor):
    if cursor.is_("{"):
        return field(cursor)
    return _atom(cursor)


def bindings(cursor):
    result = []
    seen = set()
    while cursor.assignment():
        pos = cursor.token.pos
        name = cursor.name()
        if name in seen:
            raise NetlistSyntaxError(pos, f"duplicate assignment {name!r}")
        seen.add(name)
        cursor.require("=")
        result.append(Binding(name, _expression(cursor), pos))
        if cursor.eat(",") and not cursor.assignment():
            cursor.error("expected another assignment")
    return tuple(result)


def evaluate(expr, lookup=None):
    """Evaluate an Expr using a parameter mapping or name resolver. No Python code is executed."""
    if lookup is None:
        lookup = {}
    get = lookup if callable(lookup) else lookup.__getitem__
    stack = [(expr, False)]
    values = []
    while stack:
        node, ready = stack.pop()
        if node.args and not ready:
            stack.append((node, True))
            stack.extend((arg, False) for arg in reversed(node.args))
            continue
        if node.op == "number":
            values.append(node.value)
            continue
        if node.op == "name":
            if node.value in ("pi", "inf"):
                values.append(math.pi if node.value == "pi" else math.inf)
            else:
                try:
                    values.append(float(get(node.value)))
                except KeyError:
                    raise ElaborationError(node.pos, f"undefined parameter {node.value!r}") from None
            continue
        args = values[-len(node.args):]
        del values[-len(node.args):]
        try:
            if node.op == "call":
                result = _FUNCTIONS[node.value][0](*args)
            elif node.op == "unary":
                result = -args[0] if node.value == "-" else args[0]
            elif node.value == "+":
                result = args[0] + args[1]
            elif node.value == "-":
                result = args[0] - args[1]
            elif node.value == "*":
                result = args[0] * args[1]
            elif node.value == "/":
                result = args[0] / args[1]
            else:
                result = math.pow(*args)
            if not math.isfinite(result):
                raise ValueError("non-finite result")
        except (ValueError, ArithmeticError) as exc:
            raise ElaborationError(node.pos, f"invalid {node.value!r} expression ({exc})") from None
        values.append(float(result))
    return values[0]


def parse_expression(text, filename="<expression>"):
    """the syntax tree of one expression (syntax.Expr); NetlistSyntaxError if the text is not exactly one"""
    lines = list(tokenize(text, filename))
    if len(lines) != 1:
        pos = lines[1][0].pos if lines else Position(filename, 1, 1)
        raise NetlistSyntaxError(pos, "expected one expression")
    cursor = Cursor(lines[0])
    result = _expression(cursor)
    cursor.finish()
    return result
