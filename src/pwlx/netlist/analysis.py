"""Execute time-domain and fixed-configuration AC analyses of a flattened deck.

Time domain: one core Simulator (circuit.simulator) and one native run. Source laws are exact generator states,
so a transient is sim.transient and a periodic steady state is sim.steady_state with the core's
rules: the orbit spans the common period of the schedule and the sources (commensurate periods, else the core's
QuasiPeriodicError), aperiodic sources are refused unless the deck says '.steady HOLD'.
"""
import pwlsim as P

from .ac import ac
from .circuit import simulator
from .syntax import ElaborationError


def _tabulation(sim, result):
    tab = {name: w.info["tabulation_error"] for name, w in getattr(sim, "netlist_laws", {}).items()
           if "tabulation_error" in getattr(w, "info", {})}
    if tab and hasattr(result, "info"):
        result.info["tabulation"] = tab
    return result


def simulate(deck, *, nsamp=None, precision=None):
    """Return a native Result or ACResult. nsamp is the uniform samples per reference period; precision is the
    Simulator's (else PWLSIM_PRECISION, else InputError; an AC deck builds no Simulator)."""
    a = deck.analysis
    if a is None:
        raise ElaborationError(deck.pos, "expected .tran, .steady or .ac to simulate")
    if not deck.elements:
        raise ElaborationError(a.pos, "cannot simulate an empty circuit")
    if a.kind == "ac":
        return ac(deck)
    if nsamp is None:
        nsamp = 1000 if a.kind == "steady" else 200
    if not isinstance(nsamp, int) or nsamp < 1:
        raise ElaborationError(a.pos, "nsamp must be a positive integer")
    sim = simulator(deck, precision=precision)
    if a.kind == "steady":
        try:
            res = sim.steady_state(nsamp=nsamp, aperiodic="hold" if a.mode == "hold" else "refuse")
        except P.InputError as exc:
            if isinstance(exc, P.QuasiPeriodicError) or "aperiodic" not in str(exc):
                raise
            raise ElaborationError(a.pos, f"{exc} (the deck form is '.steady HOLD')") from exc
        return _tabulation(sim, res)
    return _tabulation(sim, sim.transient(a.values[0], nsamp=nsamp))
