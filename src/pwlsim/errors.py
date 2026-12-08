class PWLError(Exception):
    """generic engine error"""


class SingularConfigError(PWLError):
    """a configuration has no unique solution (capacitor/voltage-source loop, inductor/
    current-source cut-set, floating node group ...)"""


class ChatteringError(PWLError):
    """too many events at one instant / per period"""


class EventDensityError(ChatteringError):
    """more state events per period than Simulator.max_events_period: typically an undamped (high-Q) LC
    loop whose ringing crosses the breakpoints of PWL capacitance tables (C_oss / C_j) again and again.  The message
    names the elements with the most events.  Raised once per public call: the steady-state fallbacks do not retry
    (a retry meets the same ringing), steady_state(homotopy=...) does not start a continuation.  Attributes:
    events, periods, limit, top (list of ((kind, element), count))."""
    events = 0
    periods = 0.0
    limit = 0
    top = ()

    def record_counts(self, events, periods, limit, frequent):
        self.events, self.periods, self.limit, self.top = events, periods, limit, frequent


class InputError(PWLError, ValueError):
    """invalid arguments of a call or invalid element values (x0 of the wrong length, unknown state / gate /
    trigger names, nper < 1, symmetry=True without set_symmetry(), a NaN resistance, ron above roff ...; the rules of
    pwlsim.validate).  A PWLError and a ValueError; steady_state(homotopy=...), continuation() and the autonomous retry
    re-raise it at once instead of treating it as a failed solve."""


class QuasiPeriodicError(InputError):
    """a periodic steady state was asked for while the periods of the switching schedule and of the
    time-varying sources have no common multiple (no ratio p / q within 1e-12 with q <= 1e4): the solution is
    quasi-periodic.  Attributes: ratios = [(source, period, best p / q, relative frequency error)].  Offers: a
    transient (pwlx.analysis.quasiperiodic), or steady_state(snap=...) to move the source frequencies to the
    nearest commensurate ones (reported)."""
    ratios = ()


class ConvergenceError(PWLError):
    """periodic steady state not found.  Attributes (class defaults where a raise site has nothing
    to report): engine_errors = number of trial runs of the solve that raised an engine
    error (continuation: failed steps), last_engine_error = the last of them ('Type: message') or None,
    subharmonic = k when the physical transient approaches a period-k pattern (solve it with nper=k),
    else None."""
    engine_errors = 0
    last_engine_error = None
    subharmonic = None


class UnstableOrbitError(ConvergenceError):
    """no stable or neutral periodic orbit was found: the orbit Newton reached is unstable and the time evolution
    from it along its unstable direction (or, with route='evolve', from the start) reached no stable or neutral one
    within the transient budget; or the autonomous solver reached an unstable orbit.  steady_state(orbit='any')
    returns the orbit Newton reaches whatever its stability.  Attributes: unstable = [dict(mu_max, mu_top, x0 at the
    shooting origin, ...)] of the unstable orbits left or met, periods (time evolution spent), subharmonic (k when
    the transient approaches a period-k pattern), attractor (when the evolution spent its budget without a period-k
    pattern, k = 2..8: 'drift' when its period-end states advance by one increment per period, else 'aperiodic';
    None otherwise)."""
    unstable = ()
    periods = 0
    attractor = None


class StructureError(ConvergenceError):
    """periodic steady state not found because the discrete structure at the shooting origin /
    Poincare section (gate vector, delayed trigger actions pending, triggers still suppressed)
    does not settle from period to period -- e.g. the physical iteration is attracted by a
    subharmonic (period-k) pattern around an unstable period-1 orbit.  A ConvergenceError, so
    that steady_state(homotopy=...) and continuation() treat it as a failed solve (step halving).
    Attributes: structures (the structures seen, readable dicts), cycle (detected period of the
    structure sequence, None if it does not repeat)."""

    def __init__(self, msg='', structures=(), cycle=None):
        ConvergenceError.__init__(self, msg)
        self.structures = list(structures)
        self.cycle = cycle


class ConsistencyError(PWLError):
    """no consistent diode configuration exists at a state (every candidate violates the diode
    complementarity conditions).  At the start of a run the engine resolves such a state by an
    impulsive (charge / flux conserving) jump onto the constraints of a configuration (e.g. a
    warm start whose C_oss voltage lies beyond the clamp of an ideal body diode after a source
    change); during a run it is raised.  Attributes: diodes (names), key (configuration at which the
    resolution started)."""

    def __init__(self, msg='', diodes=(), key=None, idx=()):
        PWLError.__init__(self, msg)
        self.diodes = list(diodes)
        self.key = key
        self.idx = list(idx)


class NonUniqueConfigError(ConsistencyError):
    """the configuration at an instant is not decided by the network equations: a complementarity pair (diode) is
    consistent in both of its modes and the two modes give different trajectories (possible only with active elements:
    a port of negative resistance, or a pair resting on its threshold in an active network).  The engine reports it
    instead of choosing.  Attributes as ConsistencyError (diodes = the pairs involved, idx = their indices)."""


class SymmetryError(PWLError):
    """steady_state(symmetry=True): the declared half-period symmetry does not hold at this
    operating point (the symmetric solution is not the periodic orbit, e.g. a source changed after
    set_symmetry() broke it, or an asymmetric parasitic); symmetry='fallback' solves over the full
    period instead"""
