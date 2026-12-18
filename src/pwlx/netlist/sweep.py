"""Nested parameter points and serial execution through the engine's SweepPool."""
from dataclasses import dataclass

import pwlsim as P

from .analysis import simulate
from .elaborate import elaborate, parameter_scope
from .grids import step_grid
from .measure import measurements
from .syntax import Directive, ElaborationError


@dataclass
class OperatingPoint:
    parameters: dict
    result: object
    measures: dict


def sweep_points(document, parameters=None):
    """Yield absolute overrides in deck order. Inner grids see each enclosing step value."""
    outer = parameter_scope(document, parameters)
    initial = dict(outer.values)
    steps = [c for c in document.cards if isinstance(c, Directive) and c.kind == "step"]
    seen = set()
    for s in steps:
        if s.name not in outer.defs or s.name in seen:
            raise ElaborationError(s.pos, f"undeclared or duplicate step parameter {s.name!r}")
        seen.add(s.name)

    def choices(index, base):
        s = steps[index]
        scope = parameter_scope(document, base)
        return step_grid(s.mode, scope.fields(s.values), s.pos)

    if not steps:
        yield initial
        return
    stack = [(initial, choices(0, initial))]
    while stack:
        base, values = stack[-1]
        try:
            value = next(values)
        except StopIteration:
            stack.pop()
            continue
        point = dict(base)
        point[steps[len(stack)-1].name] = value
        if len(stack) == len(steps):
            yield point
        else:
            stack.append((point, choices(len(stack), point)))


def run(document, *, parameters=None, nsamp=None, precision=None):
    """Return one OperatingPoint or SweepFailure per point. All solves run in the calling process, each with the
    Simulator setting ``precision`` (else PWLSIM_PRECISION, else InputError)."""
    def solve(doc, point, warm):
        deck = elaborate(doc, point)
        result = simulate(deck, nsamp=nsamp, precision=precision)
        return OperatingPoint(point.copy(), result, measurements(deck, result)), None

    with P.SweepPool(lambda: document, workers=1, solve=solve) as pool:
        return pool.map(sweep_points(document, parameters), warm=False)
