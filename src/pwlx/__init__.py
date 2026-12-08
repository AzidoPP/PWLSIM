"""Public extension namespace for the piecewise-linear circuit engine."""

from importlib import import_module


_MODULES = {
    "analytic": "analytic",
    "control": "control",
    "devices": "devices",
    "elements": "devices",
    "netlist": "netlist",
    "smallsignal": "smallsignal",
    "stats": "stats",
}


def _optional_module(name, fallback=None):
    try:
        return import_module("." + name, __name__)
    except ModuleNotFoundError as exc:
        if fallback is None or exc.name != f"{__name__}.{name}":
            raise
        return import_module("." + fallback, __name__)


def __getattr__(name):
    if name in _MODULES:
        module = import_module("." + _MODULES[name], __name__)
    elif name == "analysis":
        module = _optional_module("analysis", "netlist.analysis")
    elif name == "sweep":
        module = _optional_module("sweep", "netlist.sweep")
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = module
    return module


__all__ = ["analysis", "sweep", *_MODULES]


def __dir__():
    return sorted(set(globals()) | set(__all__))
