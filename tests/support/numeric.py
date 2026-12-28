"""Reductions of scalar measurements and error bounds."""
import math


def _finite(values):
    for value in values:
        if not math.isfinite(value):
            raise AssertionError(f"non-finite measurement: {value!r}")
        yield value


def finite_max(first, *rest):
    """Reject a non-finite operand even when it would lose the comparison."""
    return max(_finite((first, *rest) if rest else first))


def finite_min(first, *rest):
    return min(_finite((first, *rest) if rest else first))
