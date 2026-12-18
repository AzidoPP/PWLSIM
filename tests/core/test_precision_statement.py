"""Simulator.precision has no default: a simulator is built only with a stated precision.

- a statement is the constructor argument precision=, else the environment variable PWLSIM_PRECISION; the argument wins;
  with neither the construction is refused (InputError) with a message that names the three settings and both ways
  of stating one; a value outside the settings is refused whether it comes from the argument or from the variable;
- the layers that build a simulator for the caller (netlist simulator / simulate / run, analysis functions, analytic
  builders, SIMPLIS bridge start) forward the caller's statement and have none of their own; a simulator they build from
  another one (further DC branches), a copy and a pickle keep the setting of the simulator they come from;
- `sim.precision = ...` after construction keeps working: a value outside the settings is refused when it is used;
- the C++ core refuses a configuration's propagator, and a zeroed run-option struct, until a precision is stated, and
  keeps the stated one when the cache options of an engine change.

Both backends (the C++ part when the core is built)."""
import contextlib
import copy
import ctypes
import os
import pickle
import warnings

for _v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[_v] = '1'

import numpy as np  # noqa: E402

import pwlsim as P  # noqa: E402
import pwlx.analysis as A  # noqa: E402
import pwlx.netlist as N  # noqa: E402
from pwlsim import _cpp_backend as cb  # noqa: E402
from pwlsim.errors import InputError  # noqa: E402
from tests.repro import circuits, mp_reference  # noqa: E402

BACKENDS = ('python', 'cpp') if P.cpp_available() else ('python',)
VARIABLE = 'PWLSIM_PRECISION'
SETTINGS = ('required', 'fast', 'full')
DECK = """V1 in 0 PULSE(0 5 0 0 0 1 2)
R1 in out 1k
C1 out 0 1u IC=0
.tran 1m
"""


@contextlib.contextmanager
def environment(value=None):
    """PWLSIM_PRECISION set to `value`, or removed when None; the previous state is restored"""
    old = os.environ.pop(VARIABLE, None)
    if value is not None:
        os.environ[VARIABLE] = value
    try:
        yield
    finally:
        os.environ.pop(VARIABLE, None)
        if old is not None:
            os.environ[VARIABLE] = old


def rc_circuit():
    c = P.Circuit('rc')
    c.V('V1', 'a', '0', 1.0)
    c.R('R1', 'a', 'b', 1e3)
    c.C('C1', 'b', '0', 1e-6)
    return c


def refused(call, *needles):
    try:
        call()
    except InputError as err:
        text = str(err)
        for needle in needles:
            assert needle in text, (needle, text)
        return text
    raise AssertionError('not refused')


def test_unstated_is_refused():
    for backend in BACKENDS:
        with environment(None):
            text = refused(lambda: P.Simulator(rc_circuit(), 1e-3, backend=backend),
                           'precision', VARIABLE, 'precision=', "'required'", "'fast'", "'full'")
            assert text.count('\n') >= 3                                  # one line for each of the three settings
            assert P.InputError is InputError and issubclass(InputError, ValueError)
    print('[PASS] no statement: InputError naming the settings, the argument and %s (both backends)' % VARIABLE)


def test_argument_and_environment():
    for backend in BACKENDS:
        for setting in SETTINGS:
            with environment(None):
                assert P.Simulator(rc_circuit(), 1e-3, backend=backend, precision=setting).precision == setting
            with environment(setting):
                assert P.Simulator(rc_circuit(), 1e-3, backend=backend).precision == setting
        other = {'required': 'full', 'fast': 'required', 'full': 'fast'}
        for setting in SETTINGS:
            with environment(other[setting]):
                sim = P.Simulator(rc_circuit(), 1e-3, backend=backend, precision=setting)
                assert sim.precision == setting                              # the argument wins
                assert sim.options.arithmetic_setting() == setting
    print('[PASS] the argument states the precision, so does %s; the argument wins over it' % VARIABLE)


def test_invalid_values():
    for backend in BACKENDS:
        for bad in ('exact', 'Fast', '', 1, True, ['fast']):
            with environment(None):
                refused(lambda: P.Simulator(rc_circuit(), 1e-3, backend=backend, precision=bad), 'precision',
                        "'required'", "'fast'", "'full'")
        for bad in ('exact', 'FAST', ''):
            with environment(bad):
                refused(lambda: P.Simulator(rc_circuit(), 1e-3, backend=backend), VARIABLE, "'required'")
            with environment(bad):                                           # a valid argument does not read it
                assert P.Simulator(rc_circuit(), 1e-3, backend=backend, precision='fast').precision == 'fast'
    print('[PASS] values outside the settings are refused, from the argument and from the variable')


def test_attribute_after_construction():
    case = circuits.share2d(1e-9)
    elements, gates, period = case
    for backend in BACKENDS:
        with environment(None):
            sim = P.Simulator(mp_reference.to_pwlsim(P, elements), period, gates, backend=backend,
                              precision='required')
            sim.precision = 'fast'
            assert sim.options.arithmetic_setting() == 'fast'
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                result = sim.transient(period, nsamp=8)
            assert any("precision='required'" in str(w.message) for w in caught), backend
            assert result.info['stiffness'] > P.constants.EVENT_RELATIVE_TOLERANCE
            sim.precision = 'bogus'
            refused(lambda: sim.transient(period, nsamp=2), 'precision')
            sim.precision = 'required'
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                sim.transient(period, nsamp=8)
            assert not any('stiff configurations' in str(w.message) for w in caught), backend
    print('[PASS] sim.precision = ... after construction: applied, a value outside the settings refused when used')


def test_layers_forward_the_statement():
    circuit = rc_circuit()
    with environment(None):
        for call in (lambda: N.simulator(N.elaborate(N.parse(DECK))),
                     lambda: N.simulate(N.elaborate(N.parse(DECK))),
                     lambda: A.dc_operating_point(rc_circuit()),
                     lambda: A.periodic(rc_circuit(), period=1e-3),
                     lambda: A.transient(rc_circuit(), 1e-3, period=1e-3),
                     lambda: A.as_simulator(rc_circuit(), period=1e-3),
                     lambda: A.dc_operating_point(N.elaborate(N.parse(DECK)))):
            refused(call, VARIABLE, "'fast'")
        failure, = N.run(N.parse(DECK))                                       # a sweep records the refusal per point
        assert isinstance(failure, P.SweepFailure) and failure.error == 'InputError', failure
        assert VARIABLE in failure.message and "'fast'" in failure.message
        for setting in SETTINGS:
            deck = N.elaborate(N.parse(DECK))
            assert N.simulator(deck, precision=setting).precision == setting
            result = N.simulate(deck, precision=setting)
            assert abs(result.value('v(out)', 'end') - 5.0 * (1.0 - np.exp(-1.0))) < 1e-9
            point, = N.run(N.parse(DECK), precision=setting)
            assert abs(point.result.value('v(out)', 'end') - 5.0 * (1.0 - np.exp(-1.0))) < 1e-9
            sim, _ = A.as_simulator(circuit, period=1e-3, precision=setting)
            assert sim.precision == setting
            assert A.as_simulator(circuit, period=1e-3, simulator_options={'precision': setting})[0].precision == setting
            A.dc_operating_point(rc_circuit(), precision=setting)
            A.periodic(rc_circuit(), period=1e-3, precision=setting)
            A.transient(rc_circuit(), 1e-3, period=1e-3, precision=setting)
            A.dc_sweep(rc_circuit(), 'V1', [0.5, 1.0], precision=setting)
            A.load_step(rc_circuit(), 'R1', 1e3, 2e3, 1e-3, period=1e-3, precision=setting)
            A.dc_operating_point(N.elaborate(N.parse(DECK)), precision=setting)
    with environment('fast'):                                                 # the variable states it for them all
        assert N.simulator(N.elaborate(N.parse(DECK))).precision == 'fast'
        assert A.as_simulator(rc_circuit(), period=1e-3)[0].precision == 'fast'
        assert N.simulator(N.elaborate(N.parse(DECK)), precision='full').precision == 'full'
    from pwlx.analytic import converters, oscillators, rectification, transfer_stage
    with environment(None):
        refused(lambda: rectification.rectifier_simulator(False, 0.1, 10.0, 1e-3, 1.0, 0.0), VARIABLE)
        refused(lambda: oscillators.resonant_relay(1.0), VARIABLE)
        assert rectification.rectifier_simulator(False, 0.1, 10.0, 1e-3, 1.0, 0.0, precision='full').precision == 'full'
        assert oscillators.resonant_relay(1.0, precision='fast')[0].precision == 'fast'
    assert converters.ccm_simulator and transfer_stage.simulator
    print('[PASS] netlist, analysis and analytic builders: refused without a statement, forward the one they are given')


def test_derived_simulators_keep_the_setting():
    warnings.filterwarnings('ignore', message=r'gate\(s\)')
    circuit = P.Circuit('two switches')
    circuit.V('V1', 'a', '0', 1.0)
    circuit.SW('S1', 'a', 'b', 0.01, np.inf, gate='g1')
    circuit.SW('S2', 'b', 'c', 0.01, np.inf, gate='g2')
    circuit.R('R1', 'c', '0', 1.0)
    circuit.R('R0', 'b', '0', 1e6)
    circuit.C('C1', 'c', '0', 1e-6)
    with environment(None):
        sim = P.Simulator(circuit, 1.0, {}, precision='full')
        built = []
        original = P.Simulator.__init__

        def recording(self, *args, **kwargs):
            original(self, *args, **kwargs)
            built.append(self.precision)

        P.Simulator.__init__ = recording
        try:
            branches = A.dc_operating_point(sim, branches=True)                # four assignments, each its own simulator
        finally:
            P.Simulator.__init__ = original
        assert len(branches.solutions) == 4 and built == ['full'] * 4, (len(branches.solutions), built)
        for dumped in (pickle.loads(pickle.dumps(sim)), copy.deepcopy(sim), copy.copy(sim)):
            assert dumped.precision == 'full' and dumped.options.arithmetic_setting() == 'full'
        result = sim.steady_state()
        assert result.sim.precision == 'full'
        assert pickle.loads(pickle.dumps(result)).sim.precision == 'full'
    print('[PASS] simulators built from another one, copies and pickles keep its setting with no variable set')


def test_core_refuses_unstated():
    if 'cpp' not in BACKENDS:
        print('[SKIP] C++ core not built')
        return
    from tests.core.test_layer1 import _cpp_lookup, state_precision
    lib = cb.get_lib()
    elements, gates, period = circuits.share2d(1e-9)
    with environment('fast'):
        sim = P.Simulator(mp_reference.to_pwlsim(P, elements), period, gates, backend='cpp')
    net = sim.net
    desc, keep = cb.pack_net_desc(net, (), reduce=sim.reduce, h_base=sim.h_base, n_osc=sim.n_osc, levels=sim.levels,
                                  chunk=sim.chunk, chunk_max=sim.chunk_max, cache_mb=sim.cache_mb, alg_mb=sim.alg_mb,
                                  use_blocks=True, lazy_powers=False)
    engine = lib.pwl_engine_create(ctypes.byref(desc), None)
    assert engine
    try:
        key = tuple(0 for _ in range(net.nsw + net.nd))
        rc, message, _ = _cpp_lookup(lib, engine, key, net.n, net.N, net.n_out)
        assert rc != 0 and 'precision is not stated' in message, (rc, message)
        options = cb.PwlRunOptions(*cb.CppEngine._run_opts_tuple(None, sim))
        for bad in (0, 4, -1):
            options.precision = bad
            assert lib.pwl_engine_set_run_options(engine, ctypes.byref(options)) != 0, bad
        assert 'precision' in lib.pwl_engine_last_error(engine).decode()
        zeroed = cb.PwlRunOptions()
        assert lib.pwl_engine_set_run_options(engine, ctypes.byref(zeroed)) != 0
        state_precision(lib, engine, sim)
        rc, message, _ = _cpp_lookup(lib, engine, key, net.n, net.N, net.n_out)
        assert rc == 0, message
    finally:
        lib.pwl_engine_destroy(engine)
    print('[PASS] C++ core: no propagator and no zeroed run options before a precision is stated')


def test_core_keeps_the_stated_setting():
    """a change of the cache options of a running engine (base step, n_osc, ...) does not drop the stated precision"""
    if 'cpp' not in BACKENDS:
        return
    elements, gates, period = circuits.share2d(1e-9)
    with environment(None):
        sim = P.Simulator(mp_reference.to_pwlsim(P, elements), period, gates, backend='cpp', precision='fast')
        for n_osc in (12, 11, 13):
            sim.n_osc = n_osc
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                sim.transient(period, nsamp=8)
                sim.steady_state()
            assert any("precision='required'" in str(w.message) for w in caught), n_osc
    print("[PASS] C++ core: precision='fast' stays in force after the cache options change")


def main():
    failed = False
    for test in (test_unstated_is_refused, test_argument_and_environment, test_invalid_values,
                 test_attribute_after_construction, test_layers_forward_the_statement,
                 test_derived_simulators_keep_the_setting, test_core_refuses_unstated,
                 test_core_keeps_the_stated_setting):
        try:
            test()
        except Exception as e:  # noqa: BLE001
            failed = True
            print('[FAIL] %s: %s: %s' % (test.__name__, type(e).__name__, e))
    if failed:
        raise SystemExit(1)
    print('ALL PRECISION-STATEMENT TESTS PASSED.')


if __name__ == '__main__':
    main()
