# -*- coding: utf-8 -*-
"""
pwlsim -- exact piecewise-linear (PWL) circuit engine for switched converters.

Netlist API (node names are strings, ground = '0'):
    ckt = Circuit()
    ckt.R(name, n1, n2, R)                 ckt.C(name, n1, n2, C, v0=0)
    ckt.CQ(name, n1, n2, qv, v0=0)         nonlinear capacitor, PWL charge-voltage curve
    ckt.L(name, n1, n2, L, i0=0)           ckt.K(name, [L names], Lmatrix)
    ckt.XF(name, [(n1, n2, N1), (n3, n4, N2), ...])   ideal multi-winding transformer
    ckt.V(name, n+, n-, value)             ckt.I(name, n+, n-, value)
    ckt.SW(name, n1, n2, ron, roff, gate)  ckt.D(name, a, k, vf, ron, roff, tau=None)
    ckt.mosfet(name, d, s, gate, ron, coss, body)    (switch + body diode + Coss)
Gate schedules: fullbridge(), halfbridge(), pushpull(), pwm() -> {gate: [(t_on, t_off), ...]};
state-triggered gating: Simulator.add_trigger().

    sim = Simulator(ckt, T, gates, precision='required')
    res = sim.steady_state()                     # periodic steady state (shooting)
    res.avg('L1.i'), res.rms('L1.i'), res.power('R1'), res.wave('L1.i'), res.events ...

Method:
  * every configuration (switch states, diode states, CQ segments) is a linear circuit;
    modified nodal analysis with capacitors as voltage sources and inductors as current
    sources gives z' = M z, z = [x; u] (states and the constant inputs, u_last = 1);
  * singular configurations: constraints that hold in the configuration (capacitor /
    voltage-source loops and inductor / current-source cut-sets such as the T-model transformer,
    also through ideal transformers) are reduced exactly -- the null space is computed separately
    on the voltage-type and current-type MNA rows (dimensionally homogeneous, scale invariant),
    the redundant equations are replaced by the time derivatives of the constraints, and the
    state is projected onto the constraint set with the energy-normalized projector (charge /
    flux conserving, C'P = I); a configuration change that would need a state jump, and floating
    node groups, raise SingularConfigError naming the elements;
  * exact propagation with e^{M tau} computed in the form E = e^{M tau} - I (Taylor at
    tau = h 2^-L, then E <- 2E + E^2): keeps the relative precision of the slow dynamics in
    stiff circuits (scipy.linalg.expm loses ~1e-9 per step at mOhm-pF stiffness); the state is
    carried as start + sum of the exact increments, so x(T) - x(0) is precise for slow states;
  * E for all dyadic sub-steps h 2^-j are cached per configuration: events are located by
    bisection on the exact solution (one mat-vec per halving), partial steps are exact to
    h 2^-L; a dyadic scan of the first step catches crossings inside stiff transients, and
    maxima of event functions between grid points are located on the exact derivative
    (excursions shorter than one step);
  * the configuration at an instant from one complementarity solver (lcp.py): every diode is a
    complementarity pair judged lexicographically along the trajectory of the candidate configuration
    (value, then derivatives up to the state dimension, zero bands of the instant), jumps at a run
    start / source step only with impulses in the conducting direction, a least-index criss-cross in
    configuration space; non-unique configurations of active networks are reported; simultaneous
    crossings are switched together; a chattering guard;
  * exact integrals: per piece the Gramian W = int z z^T (doubling chain from a Taylor base)
    and a start-centred form int z z^T = tau z0 z0^T + z0 d1^T + d1 z0^T + V(z0 z0^T); each
    quadratic output integral uses the representation with the smaller rounding bound (no
    negative exponentials: valid for stiff circuits, unlike the Van Loan block form);
  * periodic steady state by Newton shooting with the exact monodromy matrix (saltation matrices
    at state events, projection at constraint changes); convergence on the period residual and
    the Newton correction (slow Floquet modes); globalized by natural-monotonicity line search,
    pseudo-transient continuation, Anderson-accelerated period iteration and, last, plain
    transient blocks with Newton retries; complementarity audit of the recorded period;
    autonomous orbits on a Poincare section.
"""

from .instrument import (
    BLAS_INFO, _NUMPY_PRELOADED, _PH_DEPTH, _PH_NONE, __all__, _k, _lapack, _phase_in,
    _phase_out, blas_check, collections, functools, itertools, math, np, os, sys, time,
    warnings,
)
from .constants import (
    EV_DON, EV_QOFF, EV_DOFF, EV_IRR, EV_CQUP, EV_CQDN, EV_TRIG, EV_HOLD, EV_RELEASE, EV_SLEW, EV_TRACK, _EV_NAMES,
    INF, PACKAGE_VERSION, PWLSIM_VERSION, TOL_EVENT_ABS, TOL_EVENT_REL, _EPS, _FLOOR, _FOURIER_RTOL, _KTRIG,
    _SHOOT_FLOOR,
    _NI_KG, _NI_THG, _PIV_TIE, _RTOL_G, _RTOL_R, _STIFF_WARN, _THETA,
)
__version__ = PACKAGE_VERSION
from .errors import (  # noqa: E402
    ChatteringError, ConsistencyError, ConvergenceError, EventDensityError, InputError,
    PWLError, SingularConfigError, StructureError, SymmetryError, UnstableOrbitError,
)
from .kernels import (
    _bits, _equilibrate, _equilibrate_safe, _lu_cached, _lu_solve, _null_left, _null_right,
    _pivots_tiesafe, _psi1_taylor, _pt_taylor, _taylor_E, _try_solve, _v_chain, _v_taylor,
    _w_chain, _w_taylor, expm_e,
)
from .netlist import (
    Circuit, _El, _Trigger, _compile_gates, _isnum, _parse_linear, _split_mul, fullbridge,
    halfbridge, pushpull, pwm, qv_from_cv,
)
from .instrument import guarded as _cache_guard, _creep_settings, process_clock, set_phase_hook
from .provenance import register_stamp_switch
from .mna import _reduce_struct, _reduce, _cons_normalize, _diagnose, _branch_open
from .mna import reduction_blocks
from .netlist import gate_snapshot as _gate_snapshot
from .mna import _Net, output_coefficients as _output_coefficients
from .config import ConfigurationCache as _ConfigurationCache
from .config import (
    _Alg, _DYN_ARRAYS, _Dyn, _build_alg,
    _nbytes_slots,
)
from .events import _Event, _first_cross, _tolg
from .kernels import _ni_knee
from .record import _Piece, _Rec, _gramian, _make_piece, _integrate_piece, _DeferredPiece, _RecordedBasis, _RecordedPeriod
from .result import Result
from .periodic import _cycle_period
from .homotopy import _continuation_core, _param_access
from ._cpp_backend import cpp_available, get_backend, set_backend
from .simulator import Simulator, continuation, fha_initial_state, _fha_states, restore_recorded_circuit
from .record import RecorderInputs
from .errors import QuasiPeriodicError
from .errors import NonUniqueConfigError    # the configuration at an instant is not decided: reported
from .discrete import (   # clocks, sampled blocks, logic network (Circuit methods); z-domain helpers
    LogicLoopError, differentiator_tf, integrator_tf, zinv_to_z, ztf_realisation,
)
from .waveforms import (   # time-varying source laws
    AM, DC, Cosine, Exp, ExpPoly, FM, Generator, PiecewisePoly, Pulse, PWL, Sawtooth, Sine, Square, Steps, Table,
    Tabulated, Triangle, Waveform,
)


_SWEEP_W = {}           # state of a sweep worker process (context, functions, warm start)

from ._compat import install as _install
from . import constants as _constants_module

# The flat construction and pickle APIs supply an opaque simulator to the recorder boundary.
sys.modules[__package__ + '.homotopy'].continuation = continuation
RecorderInputs.from_client = staticmethod(Simulator.recording_context)
Result.restore_circuit = staticmethod(restore_recorded_circuit)
Result.restore_audit = staticmethod(Simulator.recorded_audit_settings)


def _load_ac():
    from .ac import ACResult
    return sys.modules[ACResult.__module__]


def _load_sweep():
    from .sweep import SweepPool
    return sys.modules[SweepPool.__module__]


def _configure_ac(layer):
    layer.fha_initial_state = fha_initial_state
    layer._fha_states = _fha_states


def _configure_sweep(layer):
    layer.Simulator = Simulator
    layer._SWEEP_W = _SWEEP_W


_install(sys.modules[__package__], {
    'ac': (
        'ACResult', 'ac_analysis', 'cq_capacitance',
    ),
    'sweep': (
        'SweepFailure', 'SweepPool', '_sweep_apply', '_sweep_chain', '_sweep_copy',
        '_sweep_default_solve', '_sweep_init', '_sweep_resolve', '_sweep_same', '_sweep_setup',
        '_sweep_sim', '_sweep_task', 'sweep',
    ),
}, {'ac': _load_ac, 'sweep': _load_sweep}, {'ac': _configure_ac, 'sweep': _configure_sweep}, {
    '_EPS': 'MACHINE_EPSILON',
    '_EV_NAMES': 'EVENT_NAMES',
    '_FLOOR': 'CIRCUIT_SCALE_FLOOR',
    '_FOURIER_RTOL': 'FOURIER_RELATIVE_TOLERANCE',
    '_SHOOT_FLOOR': 'SHOOTING_SCALE_FLOOR',
    '_KTRIG': 'UNARMED_THRESHOLD_FACTOR',
    '_NI_KG': 'NEAR_IDEAL_NOISE_FACTOR',
    '_NI_THG': 'NEAR_IDEAL_CURRENT_FRACTION',
    '_Net': 'CompiledNetwork',
    '_PIV_TIE': 'PIVOT_TIE_TOLERANCE',
    '_RTOL_G': 'EVENT_RELATIVE_TOLERANCE',
    '_RTOL_R': 'RESOLUTION_RELATIVE_TOLERANCE',
    '_Rec': 'Recorder',
    '_STIFF_WARN': 'STIFFNESS_WARNING_THRESHOLD',
    '_THETA': 'TAYLOR_NORM_LIMIT',
    '_bits': 'dyadic_bits',
    '_equilibrate': 'equilibrate',
    '_equilibrate_safe': 'equilibrate_safe',
    '_first_cross': 'first_crossing',
    '_gate_snapshot': 'gate_snapshot',
    '_lu_cached': 'factorize_cached',
    '_lu_solve': 'solve_factored',
    '_ni_knee': 'near_ideal_knee',
    '_null_left': 'left_null_space',
    '_null_right': 'right_null_space',
    '_parse_linear': 'parse_linear_terms',
    '_pivots_tiesafe': 'tied_pivots',
    '_psi1_taylor': 'first_integral_taylor',
    '_pt_taylor': 'centered_integral_taylor',
    '_reduce_struct': 'reduction_structure',
    '_tolg': 'event_tolerance',
    '_try_solve': 'try_solve',
    '_v_chain': 'centered_gramian_chain',
    '_w_chain': 'gramian_chain',
}, {
    '_PH_DEPTH': (vars(process_clock), 'depth'),
    '_PH_NONE': (vars(process_clock), 'no_token'),
}, fixed=_constants_module.FIXED, tunables=_constants_module.TUNABLES)
