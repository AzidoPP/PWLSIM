"""The settings of a Simulator, each defined once: its name, default, admitted values, environment variables and place.

A simulator takes the value of a setting when it is built: the constructor argument, else the class attribute if one was
assigned (Simulator.max_events = ...), else the environment variable, else the default.  It is an attribute of the simulator
from then on and can be assigned; a value outside the admitted ones raises InputError, an assigned one at its next use."""
import os
from dataclasses import dataclass

from . import validate as _V
from .errors import InputError

INT32_MAX = 2 ** 31 - 1


def _number(rule, **limits):
    """the values that a rule of validate.py admits, a text for its number"""
    def read(name, value):
        if isinstance(value, str):
            try:
                value = float(value)
            except ValueError:
                pass                                    # refused by the rule
        return rule('Simulator', name, value, **limits)
    return read


def _optional(read):
    return lambda name, value: None if value is None else read(name, value)


def _switch(name, value):
    known = {'0': False, 'false': False, 'off': False, 'no': False, '1': True, 'true': True, 'on': True, 'yes': True}
    given = known.get(value.lower()) if isinstance(value, str) else value
    if given not in (False, True):
        _V.refuse('Simulator', name, value, 'must be True or False (in the environment 1 or 0)')
    return bool(given)


def _one_of(*choices):
    def read(name, value):
        if value not in choices:
            _V.refuse('Simulator', name, value, 'must be one of %s' % ', '.join(map(repr, choices)))
        return value
    return read


def _text(name, value):
    return str(value)


# the profiles of the output extras: the value of all of them
EXTRA_PROFILES = {'full': True, 'search': False}


def _profile(name, value):
    return EXTRA_PROFILES[_one_of(*sorted(EXTRA_PROFILES))(name, value.lower())]


PRECISION_SETTINGS = {
    'required': "binary64 per configuration, the precise arithmetic where a computed criterion of the configuration "
                "requires it",
    'fast': "binary64 only; where that misses the event tolerance the run reports it (info['stiffness']) and warns",
    'full': "the precise arithmetic for every configuration",
}


def _precision(name, value):
    if value is None:
        raise InputError('Simulator: precision is not stated; state it with the argument precision=... or the environment '
                         'variable PWLSIM_PRECISION (the argument wins over the variable), one of:\n%s'
                         % '\n'.join('  %r: %s' % item for item in PRECISION_SETTINGS.items()))
    return _one_of(*PRECISION_SETTINGS)(name, value)


@dataclass(frozen=True)
class Option:
    """One setting.

    name         the attribute of the Simulator
    default      its value where nothing states one
    read         read(name, value): the value admitted and converted, or InputError
    scope        what it belongs to: 'cache', 'run', 'periodic' (structs of the core, a field of the same name each), 'extras'
                 (the output extras), 'continuation' or 'simulator' (used in Python)
    environment  {variable: how its text is read}, the first one that is set counts
    stamped      stated in every execution stamp (provenance.py)
    codes        the numbers of the core for the values, where these are not numbers

    A setting with a variable is itself the class attribute of Simulator, which gives the value of a simulator built now
    without a statement."""
    name: str
    default: object
    read: object
    scope: str
    environment: dict
    stamped: bool = False
    codes: object = None

    def __get__(self, simulator, owner=None):
        for variable, read in self.environment.items():
            text = os.environ.get(variable)
            if text and text.strip():
                return read(variable, text.strip())
        return self.default

    def number(self, source):
        """the value of `source`, a simulator, as the core takes it"""
        value = self.read(self.name, getattr(source, self.name))
        return value if self.codes is None else self.codes[value]


def _option(name, default, read, scope, variable=None, stamped=False, codes=None, more=()):
    return Option(name, default, read, scope, dict({variable: read} if variable else {}, **dict(more)), stamped, codes)


_POSITIVE, _FRACTION = _number(_V.real, lo=0.0, lo_open=True), _number(_V.real, lo=0.0)
_COUNT, _LIMIT = _number(_V.integer, lo=1, hi=INT32_MAX), _number(_V.integer, lo=0, hi=INT32_MAX)
_SEARCH = dict(PWLSIM_EXTRAS=_profile)

OPTIONS = (
    # ---- what the configurations and their propagators depend on, and the budgets of their cache
    # the arithmetic of the stiff configurations (cpp/src/config.cpp ConfigurationCache::dynamics): no default, 0 is not stated
    _option('precision', None, _precision, 'cache', 'PWLSIM_PRECISION', True, {'required': 1, 'fast': 2, 'full': 3}),
    _option('reduce', True, _switch, 'cache'),              # constrained configurations in minimal coordinates
    _option('h_base', None, _optional(_POSITIVE), 'cache'),     # standard step [s]; argument h, none given: T / steps
    _option('n_osc', 12, _POSITIVE, 'cache'),
    _option('levels', 50, _COUNT, 'cache'),
    _option('chunk', 64, _COUNT, 'cache'),
    _option('cache_mb', 384.0, _FRACTION, 'cache', 'PWLSIM_CACHE_MB'),
    _option('alg_mb', 256.0, _FRACTION, 'cache', 'PWLSIM_ALG_MB'),
    # the propagators of the core hold at most min(cache_mb, cpp_cache_mb): the heap keeps what a full cache has freed, a
    # ladder of steady states of a hard-switched converter peaks at 1.40 GB with 192 MB and passes 1.5 GB with 384 MB
    _option('cpp_cache_mb', 192.0, _FRACTION, 'simulator', 'PWLSIM_CPP_CACHE_MB'),
    # ---- a run
    _option('hump', True, _switch, 'run'),                  # maxima of event functions between grid points
    _option('scan', True, _switch, 'run'),                  # dyadic scan of the first step
    _option('start_fire', True, _switch, 'run'),            # diode functions beyond threshold at an interval start fire
    _option('near_ideal', True, _switch, 'run'),            # tolerances of near-ideal diodes (constants._NI_*), else _RTOL_G
    _option('max_same', 60, _LIMIT, 'run'),                 # re-entries of a visited configuration at one instant
    # events at one instant: a monotone cascade through distinct configurations is legitimate (a C_oss that relaxes through
    # its breakpoints within femtoseconds)
    _option('max_cascade', 20000, _LIMIT, 'run'),
    _option('max_events', 200000, _LIMIT, 'run'),           # state events of a run
    _option('max_events_period', 20000, _LIMIT, 'run', 'PWLSIM_MAX_EVENTS_PERIOD', True),       # ... per period T, 0: no limit
    # a recorded interval, whose step states are held to its end, is split after this many standard steps; 0: never
    _option('rec_steps_max', 20000, _LIMIT, 'run', 'PWLSIM_REC_STEPS_MAX', True),
    _option('loop_jump_rtol', 1e-6, _FRACTION, 'run'),      # capacitor-loop violations up to this are projected, not raised
    # an event is located until every state changes by less than this fraction of its scale across the bracket
    _option('bisect_rtol', 1e-10, _FRACTION, 'run'),
    # ---- a periodic solve
    # route 'newton': at once, or from a settled switching pattern (plain periods until two consecutive ones visit the same
    # configurations in the same order, at most n_settle of them; quantities conserved along that pattern are held).
    # 'direct' is the default: ladders of converter solves take 9-17 % more steady-state CPU with 'settled'
    _option('steady_start', 'direct', _one_of('direct', 'settled'), 'periodic', codes={'direct': 0, 'settled': 1}),
    _option('n_settle', 25, _LIMIT, 'periodic'),
    # ---- output extras: cost and effect only where the quantity is queried, never on the trajectory
    # stationary points on the extrema mesh; off: the largest samples and piece ends refined by bisection on the derivative
    _option('exact_peaks', True, _switch, 'extras', 'PWLSIM_EXACT_PEAKS', more=_SEARCH),
    # integrals of outputs that cancel (|terms| > 32 x value) in rotated coordinates; off: product with the piece moments
    _option('refine_moments', True, _switch, 'extras', 'PWLSIM_REFINE_MOMENTS', more=_SEARCH),
    # samples and values of such outputs by the exponential in rotated coordinates; off: row . state
    _option('refine_samples', True, _switch, 'extras', 'PWLSIM_REFINE_SAMPLES', more=_SEARCH),
    # ---- used in Python
    _option('steps', 200, _COUNT, 'simulator'),             # standard steps per period of construction
    _option('tol_event', None, _optional(_POSITIVE), 'simulator'),      # [s]; None: min(TOL_EVENT_ABS, TOL_EVENT_REL T)
    _option('track_gate_edits', False, _switch, 'simulator', 'PWLSIM_TRACK_GATE_EDITS', True),
    # the creep stop of continuation(): 'observe' logs its decisions, 'stop' ends the march with a ConvergenceError that names
    # the criterion: the time to the target at the rate of the last two steps exceeds creep_k times what is left of
    # creep_cap_s [s] (0: not judged), or creep_ntarget attempts at the target failed (0: not judged)
    _option('creep', 'off', lambda name, value: _one_of('off', 'observe', 'stop')(name, str(value).lower()), 'continuation',
            'PWLSIM_CREEP', True),
    _option('creep_cap_s', 0.0, _FRACTION, 'continuation', 'PWLSIM_CREEP_CAP_S', True),
    _option('creep_k', 20.0, _FRACTION, 'continuation', 'PWLSIM_CREEP_K', True),
    _option('creep_ntarget', 5, _LIMIT, 'continuation', 'PWLSIM_CREEP_NTARGET', True),
    _option('creep_log', '', _text, 'continuation', 'PWLSIM_CREEP_LOG'),       # JSON-lines file, one line per march
    _option('creep_tag', '', _text, 'continuation', 'PWLSIM_CREEP_TAG'),       # copied into every line
)
EXTRA_SWITCHES = tuple(option.name for option in OPTIONS if option.scope == 'extras')


def settings(owner, **given):
    """{name: value} of a new simulator of the class `owner`; given: the constructor arguments, None for one not given"""
    values = {}
    for option in OPTIONS:
        name = option.name
        value = given.get(name)
        if value is None:
            value = getattr(owner, name)
        values[name] = value if value is option.default is not None else option.read(name, value)
    return values


def in_force(source, scope):
    """{name: value} of the settings of a scope that the simulator `source` has, as the core takes them"""
    return {option.name: option.number(source) for option in OPTIONS if option.scope == scope}


@dataclass(frozen=True)
class PeriodicOptions:
    """What one periodic solve is asked for, checked and built once by the public method; a retry, a step of a continuation
    and an orbit of more periods are the same options with other values (dataclasses.replace).

    start  the arguments of Engine._pack_start: x0 (a state vector, a dict or None), key0, gv0, pending0, suppress0, left
    From tol to route_evolve the fields of PwlPeriodicOptions (cpp/include/pwlsim/c_api.h); nper None: the common period of the
    schedule, the sources and the clocks.  The others are used in Python:
    section          the trigger of an autonomous orbit, None: a driven one
    symmetry         as steady_state takes it
    aperiodic, snap  what waveforms.orbit_plan does with sources that have no common period with the schedule
    hold             {generator: time}: the sources held for the solve, as it planned them"""
    start: dict
    tol: float
    max_iter: int
    n_init: int
    nsamp: int
    record: bool
    max_transient: int
    nper: int
    orbit_any: bool
    steady_start: int
    n_settle: int
    jacobian_exact: bool = True
    symmetry_mode: int = 0
    origin_mode: int = 1
    origin_s: float = 0.0
    diagnose_subharmonics: bool = True
    t_max: float = 0.0
    route_evolve: bool = False
    section: str = None
    symmetry: object = False
    aperiodic: str = 'refuse'
    snap: object = None
    hold: dict = None
    verbose: bool = False
