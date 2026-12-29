"""Public extension namespace for the piecewise-linear circuit engine."""

from importlib import import_module


_MODULES = {name: name for name in
            ("analysis", "analytic", "control", "devices", "netlist", "smallsignal", "stats", "sweep")}
_MODULES["elements"] = "devices"


def __getattr__(name):
    if name not in _MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = globals()[name] = import_module("." + _MODULES[name], __name__)
    return module


__all__ = list(_MODULES)


def __dir__():
    return sorted(set(globals()) | set(__all__))
