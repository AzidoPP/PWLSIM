"""Simulator.precision: the arithmetic of stiff configurations (config.ConfigurationCache.arithmetic, config.cpp).

- the setting is a constructor argument (also through the netlist entry point, which passes Simulator options), an
  instance attribute and the environment variable PWLSIM_PRECISION; other values are refused (the statement itself:
  tests/core/test_precision_statement.py);
- 'fast' propagates every configuration in binary64 (no generator from the exact stamps, no precise flow) and reports
  the binary64 error: on a near-ideal diode circuit it exceeds the event tolerance, and the warning says so and names
  precision='required' as the remedy;
- 'required' and 'full' (the precise arithmetic for every configuration) agree within the error they report,
  on both backends, on three circuits: a capacitor decaying through 1 mOhm to ground beside slow dynamics (the
  generator's rounding does not reach the surviving modes: binary64 by the structural criterion), a switch and a plain
  resistor of 1e-9 / 1e-10 ohm between capacitors (tables from the exact stamps) and the near-ideal two-diode circuit of
  tests/repro (the precise flow);
- 'required' reports the same error and the same values on both backends;
- steady states warn by one rule with one text on both backends;
- a Simulator whose precision, base step or n_osc changes between runs gives the events and values of a fresh one
  (no propagator or field decision outlives the settings it was taken for)."""
import os
import warnings

for _v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[_v] = '1'

import numpy as np  # noqa: E402

import pwlsim as P  # noqa: E402
from tests.repro import circuits, mp_reference  # noqa: E402
from tests.support import internals  # noqa: E402
from tests.support.outcomes import assert_same_outcome, events_signature  # noqa: E402

BACKENDS = ('python', 'cpp')
TOL = P.constants.EVENT_RELATIVE_TOLERANCE


def decay_to_ground():
    """C1 discharges through a load; node b, 10 pF to ground, is tied to ground through 1 mOhm and couples to C1
    through 1 kOhm: |lambda| h of the decay ~ 1e5 x the slow modes, no conserved quantity through the 1 mOhm."""
    el = [('C', 'C1', 'a', '0', 1e-6, 10.0), ('R', 'Rl', 'a', '0', 1e3), ('SW', 'S', 'a', 'b', 1e3, float('inf'), 'g'),
          ('C', 'Cb', 'b', '0', 1e-11, 0.0), ('R', 'Rg', 'b', '0', 1e-3)]
    return el, {'g': [(0.25e-3, 0.75e-3)]}, 1e-3


def small_resistor():
    el = [('C', 'C1', 'a', '0', 1e-6, 10.0), ('SW', 'S', 'a', 'b', 1e-9, float('inf'), 'g'),
          ('C', 'Cb', 'b', '0', 0.1e-6, 0.0), ('R', 'R2', 'b', 'c', 1e-10), ('C', 'Cc', 'c', '0', 1e-6, 0.0),
          ('R', 'Rl', 'c', '0', 1e4)]
    return el, {'g': [(0.5e-3, 1e-3)]}, 1e-3


def run(case, backend, precision):
    elements, gates, period = case
    sim = P.Simulator(mp_reference.to_pwlsim(P, elements), period, gates, backend=backend, precision=precision)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = sim.transient(period, nsamp=8)
    states = np.array([result.value(e[1] + '.v', 'end') for e in elements if e[0] == 'C'])
    return result, states, [str(w.message) for w in caught], sim


def test_setting_values():
    elements, gates, period = small_resistor()
    for bad in ('exact', 1, 'Fast'):
        try:
            P.Simulator(mp_reference.to_pwlsim(P, elements), period, gates, precision=bad)
        except P.InputError:
            continue
        raise AssertionError('precision=%r accepted' % (bad,))
    sim = P.Simulator(mp_reference.to_pwlsim(P, elements), period, gates, precision='required')
    assert sim.precision == 'required'
    sim.precision = 'fast'
    assert sim.options.arithmetic_setting() == 'fast'
    sim.precision = 'bogus'
    try:
        sim.transient(period, nsamp=2)
    except P.InputError:
        pass
    else:
        raise AssertionError('an assigned precision outside the settings was accepted')
    old = os.environ.get('PWLSIM_PRECISION')
    os.environ['PWLSIM_PRECISION'] = 'full'
    try:
        assert P.Simulator(mp_reference.to_pwlsim(P, elements), period, gates).precision == 'full'
        assert P.Simulator(mp_reference.to_pwlsim(P, elements), period, gates, precision='fast').precision == 'fast'
    finally:
        if old is None:
            del os.environ['PWLSIM_PRECISION']
        else:
            os.environ['PWLSIM_PRECISION'] = old
    print('[PASS] precision: constructor argument, attribute and PWLSIM_PRECISION; other values refused')


def test_fast_reports_binary64():
    case = circuits.share2d(1e-9)
    for backend in BACKENDS:
        result, _, messages, sim = run(case, backend, 'fast')
        stiffness = result.info['stiffness']
        assert stiffness > TOL, (backend, stiffness)
        assert any("precision='required'" in m for m in messages), (backend, messages)
        if backend == 'python':
            dyns = internals.built_dynamics(sim)
            assert dyns and all(d.physical is None and d.precise is None for d in dyns)
        _, _, messages, _ = run(case, backend, 'required')
        assert not any('stiff configurations' in m for m in messages), (backend, messages)
    print("[PASS] precision='fast': binary64 only, its error %.1e reported above the event tolerance with the remedy"
          % stiffness)


def test_required_against_full():
    for name, case in (('decay to ground', decay_to_ground()), ('small resistor', small_resistor()),
                       ('two diodes', circuits.share2d(1e-9))):
        period = case[2]
        out = {}
        for backend in BACKENDS:
            for precision in ('required', 'full'):
                result, states, _, sim = run(case, backend, precision)
                steps = period / sim.h_base
                out[backend, precision] = states, result.info['stiffness'], steps
        for backend in BACKENDS:
            (a, sa, steps), (b, sb, _) = out[backend, 'required'], out[backend, 'full']
            scale = np.max(np.abs(b))
            bound = steps * (sa + sb) * scale
            assert np.max(np.abs(a - b)) <= bound, (name, backend, a - b, bound)
        (a, sa, _), (b, sb, _) = out['python', 'required'], out['cpp', 'required']
        assert sa == sb or abs(sa - sb) <= 1e-3 * max(sa, sb), (name, sa, sb)
        assert np.max(np.abs(a - b)) <= 64 * np.finfo(float).eps * np.max(np.abs(a)), (name, a - b)
        print('[PASS] %s: required vs full within T / h x their reported errors (%.1e, %.1e), backends alike'
              % (name, sa, sb))


def doubler(esr, backend, **settings):
    """The P1 doubler of tests/regression/test_solver with a series resistance esr in C1."""
    from tests.support import frozen as FX
    d = FX.with_esr(FX.load('doubler_jump_0p4171'), 'C1', esr)
    kw = dict(d['kw'])
    kw.update(h=settings.pop('h', d['h']))
    kw.update(settings)
    return P.Simulator(FX.load_circuit(d['circuit'], P), d['T'], FX.load_gates(d['gates']), backend=backend, **kw), d


def stiff_warnings(call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = call()
    return result, [str(w.message) for w in caught if 'stiff configurations' in str(w.message)]


def test_steady_state_warnings():
    """One warning rule on both backends for steady states (integrate.warn_stiff, periodic.cpp build_stiff_warning):
    the same text for the same reported error; 'fast' warns above the event tolerance and names the remedy.  Each
    setting's orbit is found once from a cold start (C++), and the steady state of each backend is solved from that
    orbit's start, so both propagate the same configurations."""
    for esr in (1e-4, 1e-6):
        for precision in ('fast', 'required'):
            seen = {}
            sim, _ = doubler(esr, 'cpp', precision=precision)
            orbit, _ = stiff_warnings(lambda: sim.steady_state(tol=1e-9))
            start = dict(x0=np.array(orbit.x0), key0=tuple(orbit.key0))
            for backend in BACKENDS:
                sim, _ = doubler(esr, backend, precision=precision)
                result, messages = stiff_warnings(lambda: sim.steady_state(tol=1e-9, **start))
                seen[backend] = (result.info['stiffness'], messages)
            (sp, mp), (sc, mc) = seen['python'], seen['cpp']
            assert '%.1e' % sp == '%.1e' % sc, (esr, precision, sp, sc)
            assert mp == mc, (esr, precision, mp, mc)
            if precision == 'fast':
                assert sp > TOL and len(mp) == 1 and "precision='required'" in mp[0], (esr, sp, mp)
            else:
                assert not mp, (esr, mp)
    print("[PASS] steady-state warnings: the same rule and text on both backends ('fast' above the event tolerance, "
          "'required' quiet)")


def test_settings_change_on_one_simulator():
    """No decision outlives a change of setting: a Simulator that ran under other settings and then switches
    precision, base step and n_osc gives the events and values of a fresh Simulator with the new settings (the
    propagators and the field decisions are taken again for what they depend on), both backends."""
    def run(sim, d):
        return sim.transient(2 * d['T'], nsamp=8)

    for backend in BACKENDS:
        switched, d = doubler(1e-6, backend, precision='fast')
        h = d['h']
        stages = (('precision', 'required', {}), ('h_base', h / 2, dict(h=h / 2)),
                  ('n_osc', 6, dict(h=h / 2, n_osc=6)), ('precision', 'full', dict(h=h / 2, n_osc=6, precision='full')),
                  ('precision', 'required', dict(h=h / 2, n_osc=6)))
        warnings.simplefilter('ignore')
        run(switched, d)
        for name, value, fresh_settings in stages:
            setattr(switched, name, value)
            fresh, _ = doubler(1e-6, backend, **fresh_settings)
            got, want = run(switched, d), run(fresh, d)
            assert_same_outcome(got, want, '%s, %s = %r' % (backend, name, value), rel=0)
            assert got.avg('Vo.i') == want.avg('Vo.i'), (backend, name, value, got.avg('Vo.i'), want.avg('Vo.i'))
    print('[PASS] precision, h and n_osc changed on one Simulator: the events and values of a fresh Simulator, '
          'both backends')


def test_lapack_failure():
    """A failure of the ordered Schur form or the Sylvester solve of the structural estimate (an eigenvalue at the
    limit eps |lambda| h = tolerance to rounding) gives no estimate: the configuration takes the tables from the exact
    stamps and the run goes on (Python backend, the failure injected into scipy's Schur form)."""
    import scipy.linalg
    case = decay_to_ground()
    _, _, _, sim = run(case, 'python', 'required')
    assert not internals.exact_stamp_tables(sim)

    def failing(*args, **kwargs):
        raise np.linalg.LinAlgError('reordering failed')
    original = scipy.linalg.schur
    scipy.linalg.schur = failing
    try:
        sim = run(case, 'python', 'required')[3]
    finally:
        scipy.linalg.schur = original
    assert internals.exact_stamp_tables(sim)
    print('[PASS] LAPACK failure in the structural estimate: tables from the exact stamps, the run completes')


def test_switching_sequences():
    """'required' and 'full' give the same switching sequence (events and their changes, in order) over two periods of
    every frozen fixture on the C++ backend and of the fixtures with mirror-symmetric commutations on both backends:
    crossings closer than the event resolution are one event in both settings.  In the full bridges the two body
    diodes of a commutation cross at one instant by the mirror symmetry of the circuit, so they switch in one event
    (Q2.bd with Q3.bd, Q1.bd with Q4.bd) in every half-period."""
    from tests.support import frozen as FX
    names = sorted(f[:-5] for f in os.listdir(FX.FIXDIR) if f.endswith('.json'))
    mirrored = ('fb_tank_fourier', 'fb_doubler_fourier', 'idle_winding_roff1e+06', 'idle_winding_roff1e+09', 'cw3_ron0.001')
    old = os.environ.get('PWLSIM_BACKEND')
    warnings.simplefilter('ignore')
    try:
        for backend in BACKENDS:
            os.environ['PWLSIM_BACKEND'] = backend
            for name in (names if backend == 'cpp' else mirrored):
                d = FX.load(name)
                seqs = {}
                for precision in ('required', 'full'):
                    sim = FX.load_sim(d, P)
                    sim.precision = precision
                    seqs[precision] = events_signature(sim.transient(2 * d['T'], nsamp=4))
                # The two diodes of a mirrored commutation cross within rounding of each other and switch in one event,
                # for which 'required' records both crossings as triggers and 'full' one: the triggers of these
                # fixtures are not compared.
                part = slice(2) if name in mirrored else slice(None)
                a, b = ([e[part] for e in seqs[precision]] for precision in ('required', 'full'))
                assert a == b, (backend, name, len(a), len(b))
                if name in mirrored:
                    for _, changes, _ in seqs['full']:
                        switched = {c[0] for c in changes}
                        for a, b in (('Q2.bd', 'Q3.bd'), ('Q1.bd', 'Q4.bd')):
                            assert (a in switched) == (b in switched), (backend, name, changes)
    finally:
        if old is None:
            os.environ.pop('PWLSIM_BACKEND', None)
        else:
            os.environ['PWLSIM_BACKEND'] = old
    print("[PASS] 'required' and 'full': the same switching sequences on the frozen fixtures; mirrored body diodes "
          "switch in one event")


def main():
    failed = False
    for test in (test_setting_values, test_fast_reports_binary64, test_required_against_full,
                 test_steady_state_warnings, test_settings_change_on_one_simulator, test_switching_sequences,
                 test_lapack_failure):
        try:
            test()
        except Exception as e:  # noqa: BLE001
            failed = True
            print('[FAIL] %s: %s: %s' % (test.__name__, type(e).__name__, e))
    if failed:
        raise SystemExit(1)
    print('ALL PRECISION-SETTING TESTS PASSED.')


if __name__ == '__main__':
    main()
