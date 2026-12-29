import numpy as np


INF = float('inf')
TOL_EVENT_ABS = 1e-12      # [s] event location tolerance (absolute)
TOL_EVENT_REL = 1e-9       # event location tolerance relative to the period
_RTOL_G = 1e-10            # rounding scale of event functions (relative to sum |c_i z_i|):
                           # a function becomes armed below -_RTOL_G*scale
_RTOL_R = 1e-9             # consistency tolerance of the configuration resolution
_FLOOR = 1e-12             # absolute "zero" floor relative to the circuit voltage / current /
                           # charge scale (max |sources|, max |C voltages|, |L currents| seen)
_KTRIG = 100.0             # an unarmed function (within rounding of 0 when the interval started)
                           # triggers only above +_KTRIG*_RTOL_G*scale (> resolution tolerance)
MACHINE_EPSILON = float(np.finfo(float).eps)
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
# wider than t0.  The consistency bands of the configuration resolution are not narrowed: narrower ones leave
# degenerate contacts of near-ideal devices unresolvable
_NI_KG = 1e2               # event tolerance floor: 1e2 x eps sum |c z|
_NI_THG = 1e-5             # event tolerance knee: 1e-5 of I_j (an unarmed turn-off fires at 1e-3 I_j)
_STIFF_WARN = 1e-6         # steady_state / transient warn when the propagation error per base step of the
                           # arithmetic used (info['stiffness'], cpp/src/propagator.cpp) exceeds this, or the error
                           # of a state that a late switching holds (info['late_event'], integrate.cpp open_step)
_FOURIER_RTOL = 1e-10      # Result.fourier: a piece's resolvent harmonic is accepted when its error
                           # bound is <= this fraction of the span's coefficient scale int |r||z| dt
_SHOOT_FLOOR = 1e-3        # periodic steady state, convergence test: each state's scale is at least this fraction
                           # of the circuit scale of its class (cpp/src/periodic.cpp shooting_scales; a state whose own excursion is
                           # ~0 is judged against the quantities it is computed from).  The iteration's decisions do
                           # not use it (periodic.cpp: globalisation measure)
PACKAGE_VERSION = '0.9.0'        # the one version of the package (pyproject.toml reads it)
PWLSIM_VERSION = 'pwlsim ' + PACKAGE_VERSION


# event kinds
EV_DON, EV_QOFF, EV_DOFF, EV_IRR, EV_CQUP, EV_CQDN, EV_TRIG = 0, 1, 2, 3, 4, 5, 6
# mode blocks (pwlsim.segments): a limit reached / left by a clamped integrator, a rate limiter that starts slewing /
# catches its input (the sign of the event id: +1 the upper limit / slewing up, -1 the lower limit / slewing down)
EV_HOLD, EV_RELEASE, EV_SLEW, EV_TRACK = 7, 8, 9, 10
EVENT_NAMES = {EV_DON: 'diode on', EV_QOFF: 'diode off (q=0)', EV_DOFF: 'diode off (i=0)',
               EV_IRR: 'diode current zero (recovering)', EV_CQUP: 'CQ segment up',
               EV_CQDN: 'CQ segment down', EV_TRIG: 'trigger', EV_HOLD: 'integrator limit',
               EV_RELEASE: 'integrator release', EV_SLEW: 'rate limit', EV_TRACK: 'rate limiter tracking'}


# Module-level names that user code may assign on the package (pwlsim.<NAME> = value).
# TUNABLES take effect at the next solve: the event tolerance through the timing tolerance (netlist timing, refreshed at
# every public call), the others through pwl_set_tunables, which hands the core the values of this module before every call.
# FIXED names raise at assignment (_compat): constants, version and BLAS information.
TUNABLES = ('TOL_EVENT_ABS', 'TOL_EVENT_REL', '_RTOL_G', '_RTOL_R', '_FLOOR', '_KTRIG', '_NI_KG', '_NI_THG',
            '_STIFF_WARN', '_FOURIER_RTOL', '_SHOOT_FLOOR')
# the C++ core's runtime values (cpp/include/pwlsim/types.hpp, pwl_set_tunables), in this order
CORE_TUNABLES = ('_RTOL_G', '_RTOL_R', '_FLOOR', '_KTRIG', '_NI_KG', '_NI_THG', '_STIFF_WARN', '_FOURIER_RTOL',
                 '_SHOOT_FLOOR')
FIXED = {
    'INF': 'a mathematical constant',
    'BLAS_INFO': 'information on the BLAS of this process',
    'PWLSIM_VERSION': 'version information',
    'PACKAGE_VERSION': 'version information',
}


def current_tunables():
    """{name: value} of the TUNABLES in force now (assignments on the package reach this module, _compat)."""
    return {name: globals()[name] for name in TUNABLES}
