"""Validate a macro's public element calls together before modifying its destination."""

from contextlib import contextmanager
from functools import partialmethod, wraps


class _ElementBatch:
    def __init__(self, target):
        import pwlsim as P
        self.target = target
        self.trial = P.Circuit()
        self.calls = []

    def __contains__(self, name):
        return name in self.target or name in self.trial

    def _append(self, kind, name, *args, **kwargs):
        if name in self.target:
            raise ValueError(f"element name already in circuit: {name!r}")
        getattr(self.trial, kind)(name, *args, **kwargs)
        self.calls.append((kind, name, args, kwargs))
        return name

    R = partialmethod(_append, "R")
    C = partialmethod(_append, "C")
    CQ = partialmethod(_append, "CQ")
    L = partialmethod(_append, "L")
    K = partialmethod(_append, "K")
    XF = partialmethod(_append, "XF")
    V = partialmethod(_append, "V")
    SW = partialmethod(_append, "SW")
    D = partialmethod(_append, "D")
    I = partialmethod(_append, "I")
    E = partialmethod(_append, "E")
    G = partialmethod(_append, "G")
    H = partialmethod(_append, "H")
    F = partialmethod(_append, "F")
    TF = partialmethod(_append, "TF")
    Comparator = partialmethod(_append, "Comparator")
    Logic = partialmethod(_append, "Logic")
    Latch = partialmethod(_append, "Latch")
    LogicSource = partialmethod(_append, "LogicSource")

    def apply(self):
        for kind, name, args, kwargs in self.calls:
            getattr(self.target, kind)(name, *args, **kwargs)


@contextmanager
def element_batch(circuit):
    if isinstance(circuit, _ElementBatch):
        yield circuit
    else:
        pending = _ElementBatch(circuit)
        yield pending
        pending.apply()


def circuit_macro(build):
    """Share one preflight across nested device builders. All element names remain public."""
    @wraps(build)
    def add(circuit, *args, **kwargs):
        with element_batch(circuit) as batch:
            return build(batch, *args, **kwargs)
    return add
