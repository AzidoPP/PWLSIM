"""Text circuit netlists for the piecewise-linear engine."""
from importlib import import_module

from .elaborate import elaborate
from .expression import evaluate, parse_expression
from .library import load
from .parser import parse
from .syntax import ElaborationError, ExportError, NetlistError, NetlistSyntaxError, TopologyError
from .sxsch import SXConnectivity, SXDocument, SXInstance, SXPin, SXProperty, SXSymbol, SXWire, parse_sxsch, read_sxsch

# Text-only users need the standard library. Import numerical solvers and each
# target writer at the point where that public capability is requested.
_MODULES = {
    "simulate": "analysis", "simulator": "circuit", "to_circuit": "circuit",
    "write": "canonical", "write_ngspice": "ngspice", "write_simplis": "simplis",
    "write_frequency_decks": "frequency_export", "read_simplis": "simplis_import", "parse_simplis": "simplis_import",
    "measurements": "measure", "OperatingPoint": "sweep", "sweep_points": "sweep", "run": "sweep",
}
__all__ = [
    "parse", "load", "elaborate", "parse_expression", "evaluate", "NetlistError",
    "NetlistSyntaxError", "ElaborationError", "TopologyError", "ExportError", *_MODULES,
    "SXPin", "SXProperty", "SXSymbol", "SXInstance", "SXWire", "SXConnectivity", "SXDocument",
    "parse_sxsch", "read_sxsch",
]


def __getattr__(name):
    if name not in _MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module("." + _MODULES[name], __name__), name)


def __dir__():
    return sorted(set(globals()) | set(__all__))
