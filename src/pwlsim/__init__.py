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

The engine is the C++ core (sources in cpp/), built once with build.ps1 (Windows) or build.sh (Linux).  Circuits, netlists
and simulators are built without it; the first run without the library raises FileNotFoundError naming its path and
the build command (cpp_available() tells whether it loads).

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
  * the configuration at an instant from one complementarity solver (cpp/src/lcp.cpp): every diode is a
    complementarity pair judged lexicographically along the trajectory of the candidate configuration
    (value, then derivatives up to the state dimension, zero bands of the instant), jumps at a run
    start / source step only with impulses in the conducting direction, a least-index criss-cross in
    configuration space; non-unique configurations of active networks are reported; simultaneous
    crossings are switched together; a chattering guard;
  * exact integrals: per piece the first moments and a factor of the second moments of the state's
    displacement from the piece's start (Gauss quadrature on a dyadic sub-interval of bounded norm,
    then doublings, the factor compressed by QR: no negative exponentials, valid for stiff
    circuits, unlike the Van Loan block form); an output that cancels is integrated in coordinates
    aligned with it;
  * periodic steady state by Newton shooting with the exact monodromy matrix (saltation matrices
    at state events, projection at constraint changes); convergence on the period residual and
    the Newton correction (slow Floquet modes); globalized by natural-monotonicity line search,
    pseudo-transient continuation, Anderson-accelerated period iteration and, last, plain
    transient blocks with Newton retries; complementarity audit of the recorded period;
    autonomous orbits on a Poincare section.
"""

import sys

from .instrument import BLAS_INFO, blas_check, set_phase_hook       # first: it sets the BLAS thread variables before numpy loads
from . import constants
from .constants import (
    EV_CQDN, EV_CQUP, EV_DOFF, EV_DON, EV_HOLD, EV_IRR, EV_QOFF, EV_RELEASE, EV_SLEW, EV_TRACK, EV_TRIG, INF,
    PACKAGE_VERSION, PWLSIM_VERSION, TOL_EVENT_ABS, TOL_EVENT_REL, _FLOOR, _FOURIER_RTOL, _KTRIG, _NI_KG, _NI_THG, _RTOL_G,
    _RTOL_R, _SHOOT_FLOOR, _STIFF_WARN,
)
from ._core import cpp_available
from .discrete import (   # clocks, sampled blocks, logic network (Circuit methods); z-domain helpers
    LogicLoopError, differentiator_tf, integrator_tf, zinv_to_z, ztf_realisation,
)
from .errors import (
    ChatteringError, ConsistencyError, ConvergenceError, EventDensityError, InputError, NonUniqueConfigError, PWLError,
    QuasiPeriodicError, SingularConfigError, StructureError, SymmetryError, UnstableOrbitError,
)
from .netlist import Circuit, fullbridge, halfbridge, pushpull, pwm, qv_from_cv
from .provenance import register_stamp_switch
from .result import Result
from .run_state import RunState
from .simulator import Simulator, continuation, fha_initial_state
from .waveforms import (   # time-varying source laws
    AM, DC, Cosine, Exp, ExpPoly, FM, Generator, PiecewisePoly, Pulse, PWL, Sawtooth, Sine, Square, Steps, Table,
    Tabulated, Triangle, Waveform,
)
from ._compat import install as _install

__version__ = PACKAGE_VERSION
__all__ = ['Circuit', 'Simulator', 'Result', 'RunState', 'PWLError', 'SingularConfigError', 'ChatteringError',
           'EventDensityError', 'ConvergenceError', 'StructureError', 'SymmetryError', 'ConsistencyError', 'InputError',
           'fullbridge', 'halfbridge', 'pushpull', 'pwm', 'qv_from_cv', 'TOL_EVENT_ABS', 'TOL_EVENT_REL', 'INF',
           'ac_analysis', 'ACResult', 'cq_capacitance', 'continuation', 'fha_initial_state', 'SweepPool', 'sweep',
           'SweepFailure', 'blas_check', 'BLAS_INFO', 'set_phase_hook', 'register_stamp_switch', 'cpp_available']


def _ac():
    from .ac import ACResult, ac_analysis, cq_capacitance
    return locals()


def _sweep():
    from .sweep import SweepFailure, SweepPool, sweep
    return locals()


# ac (scipy.sparse) and sweep are loaded at the first use of one of their names
_install(sys.modules[__name__], {
    ('ACResult', 'ac_analysis', 'cq_capacitance'): _ac,
    ('SweepFailure', 'SweepPool', 'sweep'): _sweep,
}, fixed=constants.FIXED, tunables=constants.TUNABLES)
