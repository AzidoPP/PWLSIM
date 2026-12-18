import numpy as np


INF = float('inf')
TOL_EVENT_ABS = 1e-12      # [s] event location tolerance (absolute)
TOL_EVENT_REL = 1e-9       # event location tolerance relative to the period
_THETA = 0.25              # 1-norm bound of M*tau for the Taylor base of E
_RTOL_G = 1e-10            # rounding scale of event functions (relative to sum |c_i z_i|):
                           # a function becomes armed below -_RTOL_G*scale
_RTOL_R = 1e-9             # consistency tolerance of the configuration resolution
_FLOOR = 1e-12             # absolute "zero" floor relative to the circuit voltage / current /
                           # charge scale (max |sources|, max |C voltages|, |L currents| seen)
_KTRIG = 100.0             # an unarmed function (within rounding of 0 when the interval started)
                           # triggers only above +_KTRIG*_RTOL_G*scale (> resolution tolerance)
_EPS = float(np.finfo(float).eps)
# near-ideal diodes : the rounding tolerance of an event function (_RTOL_G of the summed
# absolute terms sum |c_i z_i|; a function within it at the start of an interval is unarmed and fires only
# _KTRIG times beyond its threshold) is set by cancellation for the current of a conducting diode whose r_on
# is tiny against its terminal voltages (r_on = 1 mOhm between kV capacitor nodes: sum |c z| ~ 1e7 A for a
# 0.1 A current -> tolerance 1e-3 A, an unarmed turn-off at -0.1 A), although the computed current is
# resolved to ~eps sum |c z| (measured 1-3 eps sum |c z|).  For the turn-off / recovery-monitor functions
# (-i) of a conducting diode with I_j = its largest on-state current seen at the grid points of the run, the
# tolerance used is t0 = _RTOL_G sum |c z| where t0 <= th I_j (sum |c z| <= 1e5 I_j: every circuit whose
# diodes are not near-ideal at their operating current, bit-identical), else max(K eps sum |c z|,
# (th I_j)^2 / t0): continuous at t0 = th I_j, falling to the noise floor as the cancellation grows, never
# wider than t0.  The consistency bands of the configuration resolution keep their classic values (README
# sec. 3.4: narrowing them as well made degenerate contacts of near-ideal devices unresolvable)
_NI_KG = 1e2               # event tolerance floor: 1e2 x eps sum |c z|
_NI_THG = 1e-5             # event tolerance knee: 1e-5 of I_j (an unarmed turn-off fires at 1e-3 I_j)
_STIFF_WARN = 1e-6         # steady_state / transient warn when the propagation error per base step of the
                           # arithmetic used (info['stiffness'], pwlsim.config) exceeds this
# the unit of the precise arithmetic of stiff configurations (pwlsim.precise, both backends): a pair (hi, lo) of
# binary64 words built from the error-free transformations; 8 u^2 (u = 2^-53) bounds the relative error of each
# elementary pair operation (the sum 3 u^2 + O(u^3), the products 7 u^2 and 1.5 u^2 + 4 u^3, the quotients 3.5 u^2 and
# 4.5 u^2 + O(u^3): pwlsim.precise, Joldes, Muller, Popescu 2017)
PAIR_UNIT = 2.0 ** -103
_FOURIER_RTOL = 1e-10      # Result.fourier: a piece's resolvent harmonic is accepted when its error
                           # bound is <= this fraction of the span's coefficient scale int |r||z| dt
_SHOOT_FLOOR = 1e-3        # periodic steady state, convergence test: each state's scale is at least this fraction
                           # of the circuit scale of its class (periodic.shooting_scales; a state whose own excursion is
                           # ~0 is judged against the quantities it is computed from).  The iteration's decisions do
                           # not use it (periodic: globalisation measure)
_PIV_TIE = 1e-9            # _reduce_struct chooses the redundant MNA rows by greedy column
                           # pivoting on the null basis; candidates whose residual norm is within this
                           # relative distance of the largest are a tie and the lowest row index wins
                           # (exact ties of symmetric circuits are not broken by round-off, so every BLAS build
                           # drops the same rows)
PACKAGE_VERSION = '0.9.0'        # the one version of the package (pyproject.toml reads it)
PWLSIM_VERSION = 'pwlsim ' + PACKAGE_VERSION


# event kinds
EV_DON, EV_QOFF, EV_DOFF, EV_IRR, EV_CQUP, EV_CQDN, EV_TRIG = 0, 1, 2, 3, 4, 5, 6
# mode blocks (pwlsim.segments): a limit reached / left by a clamped integrator, a rate limiter that starts slewing /
# catches its input (the sign of the event id: +1 the upper limit / slewing up, -1 the lower limit / slewing down)
EV_HOLD, EV_RELEASE, EV_SLEW, EV_TRACK = 7, 8, 9, 10
_EV_NAMES = {EV_DON: 'diode on', EV_QOFF: 'diode off (q=0)', EV_DOFF: 'diode off (i=0)',
             EV_IRR: 'diode current zero (recovering)', EV_CQUP: 'CQ segment up',
             EV_CQDN: 'CQ segment down', EV_TRIG: 'trigger', EV_HOLD: 'integrator limit',
             EV_RELEASE: 'integrator release', EV_SLEW: 'rate limit', EV_TRACK: 'rate limiter tracking'}


# Module-level names that user code may assign on the package (pwlsim.<NAME> = value).
# TUNABLES take effect at the next solve on both backends: the event tolerance through the timing tolerance
# (netlist timing, refreshed at every public call; the C++ core receives it with the timing), the others through
# their module globals (Python layers, _compat bindings) and pwl_set_tunables (C++ core, pushed before every call).
# FIXED names raise at assignment (_compat): constants, version / BLAS information, and the two numerical parameters
# that configuration data cached across solves is built with.  The other module-level names (_EV_NAMES,
# _DYN_ARRAYS, _PH_DEPTH, _PH_NONE, _SWEEP_W, _NUMPY_PRELOADED, __all__) are tables / internal state, not settings.
TUNABLES = ('TOL_EVENT_ABS', 'TOL_EVENT_REL', '_RTOL_G', '_RTOL_R', '_FLOOR', '_KTRIG', '_NI_KG', '_NI_THG',
            '_STIFF_WARN', '_FOURIER_RTOL', '_SHOOT_FLOOR')
# the C++ core's runtime values (cpp/include/pwlsim/types.hpp, pwl_set_tunables), in this order
CORE_TUNABLES = ('_RTOL_G', '_RTOL_R', '_FLOOR', '_KTRIG', '_NI_KG', '_NI_THG', '_STIFF_WARN', '_FOURIER_RTOL',
                 '_SHOOT_FLOOR')
FIXED = {
    'INF': 'a mathematical constant',
    '_EPS': 'the machine epsilon',
    'BLAS_INFO': 'information on the BLAS of this process',
    'PWLSIM_VERSION': 'version information',
    'PACKAGE_VERSION': 'version information',
    '_THETA': 'the Taylor norm bound of the exponential tables, which configurations cached across solves are built '
              'with (a change would mix tables of two settings; round-off level only)',
    '_PIV_TIE': 'the tie tolerance of the MNA row choice, which configurations cached across solves are reduced with',
}


def current_tunables():
    """{name: value} of the TUNABLES in force now (assignments on the package reach this module, _compat)."""
    g = globals()
    return {name: g[name] for name in TUNABLES}


MACHINE_EPSILON = _EPS
EVENT_NAMES = _EV_NAMES
CIRCUIT_SCALE_FLOOR = _FLOOR
# the oscillatory modes that set the base step count as decayed once their parts in every guard sum to below this
# fraction of the guard's event tolerance (integrate.choose_stride; C++ config.hpp MODE_CONTENT_MARGIN)
MODE_CONTENT_MARGIN = 1e-3
# rounding unit of the Schur form, its reordering and the mode coefficients, in units of n eps (config.decay_clusters;
# C++ config.hpp MODE_ROUNDING_UNIT)
MODE_ROUNDING_UNIT = 64.0
# real flops per n^3 of building a configuration's decay tiers: the Schur form with Schur vectors (the real Schur form,
# its complex pairs triangularized), its reordering and the coarse step's arithmetic criterion (measured: 0.5 ms at
# n = 32, about 50 n^3 multiply-adds; integrate.tier_cost_steps; C++ config.hpp MODE_TIER_COST)
MODE_TIER_COST = 100.0
FOURIER_RELATIVE_TOLERANCE = _FOURIER_RTOL
SHOOTING_SCALE_FLOOR = _SHOOT_FLOOR
UNARMED_THRESHOLD_FACTOR = _KTRIG
NEAR_IDEAL_NOISE_FACTOR = _NI_KG
NEAR_IDEAL_CURRENT_FRACTION = _NI_THG
PIVOT_TIE_TOLERANCE = _PIV_TIE
EVENT_RELATIVE_TOLERANCE = _RTOL_G
RESOLUTION_RELATIVE_TOLERANCE = _RTOL_R
STIFFNESS_WARNING_THRESHOLD = _STIFF_WARN
TAYLOR_NORM_LIMIT = _THETA
