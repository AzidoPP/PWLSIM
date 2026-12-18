"""Numerical settings and the existing class/instance override rules."""


# Optional output extras (cost only when the quantity is queried; the trajectory never depends on them).
#   exact_peaks     Result.peak / extrema: stationary points on the extrema mesh (True) or, off, the sampled method:
#                   largest sampled values (uniform samples and both piece ends) refined by bisection on the
#                   derivative between their neighbouring sample times.
#   refine_moments  integrals / rms / mean / products / element energies of outputs that cancel (|terms| > 32 x
#                   value): refined in rotated coordinates (rotated moments, extended-precision mean) (True) or,
#                   off, the plain product with the piece moments.
#   refine_samples  waveform samples / values / peak values of cancelling outputs: refined by the exponential in
#                   rotated coordinates (True) or, off, the plain row . state product.
# Profiles: 'full' (default, all on) and 'search' (all off).  Environment: PWLSIM_EXTRAS=full|search, then
# PWLSIM_EXACT_PEAKS / PWLSIM_REFINE_MOMENTS / PWLSIM_REFINE_SAMPLES = 0|1 for single switches; per simulator:
# sim.set_extras('search', exact_peaks=True) or sim.exact_peaks = False; per call: Result.peak(expr, exact=...).
EXTRA_SWITCHES = ('exact_peaks', 'refine_moments', 'refine_samples')
EXTRA_PROFILES = {'full': dict.fromkeys(EXTRA_SWITCHES, True), 'search': dict.fromkeys(EXTRA_SWITCHES, False)}
EXTRA_ENV = {'exact_peaks': 'PWLSIM_EXACT_PEAKS', 'refine_moments': 'PWLSIM_REFINE_MOMENTS',
             'refine_samples': 'PWLSIM_REFINE_SAMPLES'}


# Simulator.precision: the arithmetic of stiff configurations (config.ConfigurationCache.arithmetic); there is no
# default, the caller states one (Simulator(precision=...), else the environment PWLSIM_PRECISION)
PRECISION_SETTINGS = ('required', 'fast', 'full')
PRECISION_MEANING = (
    ('required', "binary64 per configuration, the precise arithmetic where a computed criterion of the configuration "
                 "requires it"),
    ('fast', "binary64 only; where that misses the event tolerance the run reports it (info['stiffness']) and warns"),
    ('full', "the precise arithmetic for every configuration"),
)


def precision_code(setting):
    """The number the C++ core carries for a setting: 1 'required', 2 'fast', 3 'full' (0 is not stated)."""
    return PRECISION_SETTINGS.index(setting) + 1


def precision_unstated(owner='Simulator'):
    """The refusal of a simulator built without a precision statement."""
    from .errors import InputError
    return InputError('%s: precision is not stated; state it with the argument precision=... or the environment '
                      'variable PWLSIM_PRECISION (the argument wins over the variable), one of:\n%s'
                      % (owner, '\n'.join("  %r: %s" % item for item in PRECISION_MEANING)))


def stated_precision(argument=None, environ=None):
    """The precision a caller states: the argument, else the environment variable PWLSIM_PRECISION; InputError when
    neither is present or the value is not one of PRECISION_SETTINGS."""
    from . import validate as _V
    if argument is not None:
        name, value = 'precision', argument
    else:
        import os
        value = (os.environ if environ is None else environ).get('PWLSIM_PRECISION')
        if value is None:
            raise precision_unstated()
        name = 'PWLSIM_PRECISION'
    if value not in PRECISION_SETTINGS:
        _V.refuse('Simulator', name, value, 'must be one of %s' % ', '.join(map(repr, PRECISION_SETTINGS)))
    return value


def extras_from_environment(environ=None):
    """Switch values requested by the environment (only those it sets)."""
    import os
    env = os.environ if environ is None else environ
    out = {}
    prof = (env.get('PWLSIM_EXTRAS') or '').strip().lower()
    if prof:
        if prof not in EXTRA_PROFILES:
            raise ValueError('PWLSIM_EXTRAS must be one of %s, got %r' % (sorted(EXTRA_PROFILES), prof))
        out.update(EXTRA_PROFILES[prof])
    for name, var in EXTRA_ENV.items():
        v = env.get(var)
        if v is not None and v.strip() != '':
            out[name] = v.strip().lower() not in ('0', 'false', 'off', 'no')
    return out


def override(name):
    def read(settings):
        if name in settings.overrides:
            return settings.overrides[name]
        return getattr(settings.defaults, name)

    def write(settings, value):
        settings.overrides[name] = value

    return property(read, write)


class SolverOptions:
    """Constructor inputs and live overrides used by numerical services."""
    __slots__ = ('overrides', 'defaults', 'reduce', 'hump', 'steps', 'h_base', 'n_osc',
                 'chunk', 'levels', 'scan', 'tol_event')

    def __init__(self, overrides, defaults):
        # A few callers inspect, assign and pop optional overrides through vars(sim).
        self.overrides = overrides
        self.defaults = defaults

    def propagation_parameters(self):
        return self.h_base, self.n_osc, self.levels, self.chunk

    def reduction_policy(self):
        return self.reduce

    def build_chunk_powers(self, powers, step, start):
        self.fill_chunk_powers(powers, step, start)

    def lazy_power_rows(self):
        return self.lazy_powers

    def block_partitions(self):
        return self.block_dynamics

    def arithmetic_setting(self):
        if 'precision' not in self.overrides:
            raise precision_unstated()
        value = self.overrides['precision']
        if value not in PRECISION_SETTINGS:
            from .errors import InputError
            raise InputError('Simulator.precision must be one of %s, got %r'
                             % (', '.join(map(repr, PRECISION_SETTINGS)), value))
        return value

    fill_chunk_powers = override('_fill_chunk_powers')
    cache_mb = override('cache_mb')
    alg_mb = override('alg_mb')
    max_same = override('max_same')
    max_cascade = override('max_cascade')
    max_events = override('max_events')
    max_events_period = override('max_events_period')
    chunk_max = override('chunk_max')
    loop_jump_rtol = override('loop_jump_rtol')
    rec_steps_max = override('rec_steps_max')
    piece_steps_full = override('piece_steps_full')
    bisect_rtol = override('bisect_rtol')
    start_fire = override('start_fire')
    near_ideal = override('near_ideal')
    precision = override('precision')
    shooting_mode = override('_ss_mode0')
    diagnose_subharmonics = override('_ss_subharmonic')

    @property
    def steady_start(self):
        value = self.overrides.get('steady_start', self.defaults.steady_start)
        if value not in ('direct', 'settled'):
            from .errors import InputError
            raise InputError("Simulator.steady_start must be 'direct' or 'settled', got %r" % value)
        return value

    @steady_start.setter
    def steady_start(self, value):
        self.overrides['steady_start'] = value

    n_settle = override('n_settle')
    lazy_recording = override('lazy_recording')
    lazy_powers = override('lazy_powers')
    canonical_peaks = override('canonical_peaks')
    track_gate_edits = override('track_gate_edits')
    block_dynamics = override('block_dynamics')
    exact_peaks = override('exact_peaks')
    refine_moments = override('refine_moments')
    refine_samples = override('refine_samples')

    def extras(self):
        """{switch: bool} of the optional output extras now in force."""
        return {k: bool(getattr(self, k)) for k in EXTRA_SWITCHES}
