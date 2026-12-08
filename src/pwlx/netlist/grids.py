"""Endpoint-inclusive parameter and frequency grids."""
import math

from .syntax import ElaborationError


def integer(value, pos, what, error=ElaborationError):
    if not math.isfinite(value) or value < 1 or value != math.floor(value):
        raise error(pos, f"{what} must be a positive integer")
    return int(value)


def step_grid(mode, values, pos):
    """Generate one parameter value at a time, including both specified endpoints exactly."""
    if any(not math.isfinite(v) for v in values):
        raise ElaborationError(pos, "expected finite grid values")
    if mode == "list":
        yield from values
        return
    count = integer(values[0], pos, "grid count")
    a, b = values[1:]
    if count == 1 and a != b:
        raise ElaborationError(pos, "two distinct endpoints require at least two points")
    if mode == "log" and min(a, b) <= 0:
        raise ElaborationError(pos, "logarithmic endpoints must be positive")
    yield a
    start, stop = (math.log10(a), math.log10(b)) if mode == "log" else (a, b)
    delta = stop-start
    for i in range(1,count-1):
        fraction = i/(count-1)
        v = start+delta*fraction if math.isfinite(delta) else (1-fraction)*start+fraction*stop
        yield 10.**v if mode == "log" else v
    if count > 1:
        yield b


def frequency_span(mode, values, pos, error=ElaborationError):
    """Validate an AC card and return its endpoints without allocating a frequency vector."""
    if any(not math.isfinite(v) for v in values):
        raise error(pos, "expected finite frequency grid values")
    frequencies = values if mode == "list" else values[1:]
    if min(frequencies) <= 0:
        raise error(pos, "AC frequencies must be positive")
    a, b = frequencies[0], frequencies[-1]
    if mode != "list":
        count = integer(values[0], pos, "grid count", error)
        if mode == "dec" and b < a:
            raise error(pos, "AC DEC frequencies must be ascending")
        if mode == "lin" and count == 1 and a != b:
            raise error(pos, "two distinct endpoints require at least two points")
    return a, b


def grid(mode, values, pos):
    a, b = frequency_span(mode, values, pos)
    if mode == "list":
        return values
    count = int(values[0])
    if mode == "dec":
        if a == b:
            return (a,)
        # Keep the specified points-per-decade spacing, even for a partial final decade.
        n = math.ceil((math.log10(b) - math.log10(a)) * count)
        points = [a]
        for j in range(1, n):
            f = 10. ** (math.log10(a) + j / count)
            if f < b and not math.isclose(f, b, rel_tol=4e-15):
                points.append(f)
        return (*points, b)
    import numpy as np
    return tuple(map(float, np.linspace(a, b, count)))
