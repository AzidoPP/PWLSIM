"""Validate a macro's public element calls together before modifying its destination."""

from contextlib import contextmanager
from functools import partialmethod, wraps

from pwlsim.netlist import ELEMENT_METHODS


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
        added = getattr(self.trial, kind)(name, *args, **kwargs)
        self.calls.append((kind, name, args, kwargs))
        return added

    def apply(self):
        # a call may add elements under names derived from its own
        for name in self.trial.compilation_inputs()[2]:
            if name in self.target:
                raise ValueError(f"element name already in circuit: {name!r}")
        for kind, name, args, kwargs in self.calls:
            getattr(self.target, kind)(name, *args, **kwargs)


for _kind in ELEMENT_METHODS:
    setattr(_ElementBatch, _kind, partialmethod(_ElementBatch._append, _kind))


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
