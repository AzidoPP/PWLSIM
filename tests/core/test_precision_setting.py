"""Simulator.precision: the arithmetic of stiff configurations (cpp/src/propagator.cpp choose_arithmetic).

- the setting is a constructor argument (also through the netlist entry point, which passes Simulator options), an
  instance attribute and the environment variable PWLSIM_PRECISION; other values are refused (the statement itself:
  tests/core/test_precision_statement.py);
- 'fast' propagates every configuration in binary64 (no generator from the exact stamps, no precise flow) and reports
  the binary64 error: on a near-ideal diode circuit it exceeds the event tolerance, and the warning says so and names
  precision='required' as the remedy;
- 'required' and 'full' (the precise arithmetic for every configuration) agree within the error they report on three circuits: a capacitor decaying through 1 mOhm to ground beside slow dynamics (the
  generator's rounding does not reach the surviving modes: binary64 by the structural criterion), a switch and a plain
  resistor of 1e-9 / 1e-10 ohm between capacitors (tables from the exact stamps) and the near-ideal two-diode circuit of
  tests/repro (the precise flow);
- a resistor between two capacitors from 1e-12 down to 1e-40 ohm: the closed form of the discharge, or a warning ('required',
  'full': exact down to 1e-23 ohm); where 'fast' overflows, the refusal names the arithmetic;
- three capacitors without a load over thousands of periods: the error of their charge stays within the bound the run states
  (info['conserved_rounding']), and one that adds up beyond the event tolerance's arithmetic is warned of;
- steady states warn by the rule of the transients, with the reported error in the text;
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
from tests.support.bars import assert_agree  # noqa: E402
from tests.support.outcomes import assert_same_outcome, events_signature  # noqa: E402

TOL = P._RTOL_G


def decay_to_ground():
    """C1 discharges through a load; node b, 10 pF to ground, is tied to ground through 1 mOhm and couples to C1
    through 1 kOhm: |lambda| h of the decay ~ 1e5 x the slow modes, no conserved quantity through the 1 mOhm."""
    el = [('C', 'C1', 'a', '0', 1e-6, 10.0), ('R', 'Rl', 'a', '0', 1e3), ('SW', 'S', 'a', 'b', 1e3, float('inf'), 'g'),
          ('C', 'Cb', 'b', '0', 1e-11, 0.0), ('R', 'Rg', 'b', '0', 1e-3)]
    return el, {'g': [(0.25e-3, 0.75e-3)]}, 1e-3


def small_resistor(r=1e-10):
    el = [('C', 'C1', 'a', '0', 1e-6, 10.0), ('SW', 'S', 'a', 'b', 1e-9, float('inf'), 'g'),
          ('C', 'Cb', 'b', '0', 0.1e-6, 0.0), ('R', 'R2', 'b', 'c', r), ('C', 'Cc', 'c', '0', 1e-6, 0.0),
          ('R', 'Rl', 'c', '0', 1e4)]
    return el, {'g': [(0.5e-3, 1e-3)]}, 1e-3


def run(case, precision):
    elements, gates, period = case
    sim = P.Simulator(mp_reference.to_pwlsim(P, elements), period, gates, precision=precision)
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
    assert sim.precision == 'fast'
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
    result, _, messages, sim = run(case, 'fast')
    stiffness = result.info['stiffness']
    assert stiffness > TOL, stiffness
    assert any("precision='required'" in m for m in messages), messages
    assert internals.piece_kinds(result) == {'ordinary'}, (internals.piece_kinds(result))
    _, _, messages, _ = run(case, 'required')
    assert not any('stiff configurations' in m for m in messages), messages
    print("[PASS] precision='fast': binary64 only, its error %.1e reported above the event tolerance with the remedy"
          % stiffness)


def test_required_against_full():
    for name, case in (('decay to ground', decay_to_ground()), ('small resistor', small_resistor()),
                       ('two diodes', circuits.share2d(1e-9))):
        period = case[2]
        out = {}
        for precision in ('required', 'full'):
            result, states, _, sim = run(case, precision)
            steps = period / sim.h_base
            out[precision] = states, result.info['stiffness'], steps
        (a, sa, steps), (b, sb, _) = out['required'], out['full']
        scale = np.max(np.abs(b))
        bound = steps * (sa + sb) * scale
        assert np.max(np.abs(a - b)) <= bound, (name, a - b, bound)
        print('[PASS] %s: required vs full within T / h x their reported errors (%.1e, %.1e)'
              % (name, sa, sb))


def doubler(esr, **settings):
    """The P1 doubler of tests/regression/test_solver with a series resistance esr in C1."""
    from tests.support import frozen as FX
    d = FX.with_esr(FX.load('doubler_jump_0p4171'), 'C1', esr)
    kw = dict(d['kw'])
    kw.update(h=settings.pop('h', d['h']))
    kw.update(settings)
    return P.Simulator(FX.load_circuit(d['circuit'], P), d['T'], FX.load_gates(d['gates']), **kw), d


def stiff_warnings(call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = call()
    return result, [str(w.message) for w in caught if 'stiff configurations' in str(w.message)]


def test_steady_state_warnings():
    """'fast' warns once, above the event tolerance, with the error it reports and the remedy; 'required' is quiet; a steady state
    and a transient from its start give the same text"""
    for esr in (1e-4, 1e-6):
        for precision in ('fast', 'required'):
            sim, d = doubler(esr, precision=precision)
            result, messages = stiff_warnings(lambda: sim.steady_state(tol=1e-9))
            stiffness = result.info['stiffness']
            _, again = stiff_warnings(lambda: sim.transient(d['T'], x0=result.x0, key0=result.key0, nsamp=2))
            if precision == 'fast':
                assert stiffness > TOL and len(messages) == 1 and "precision='required'" in messages[0], (esr, stiffness, messages)
                assert '%.1e' % stiffness in messages[0], (esr, stiffness, messages)
                assert [m.split(':', 1)[1] for m in again] == [m.split(':', 1)[1] for m in messages], (again, messages)
            else:
                assert not messages and not again, (esr, messages, again)
    print("[PASS] steady-state warnings: 'fast' above the event tolerance with its error and the remedy, 'required' quiet")


def test_vanishing_resistor():
    """C1 at 10 V joins two empty capacitors, 1e-9 ohm and r away: the charge stays, 10 V C1 / (C1 + Cb + Cc) that the load
    discharges.  Below about 1e-18 ohm the binary64 table of a base step, and below 1e-21 ohm its eigenvalues, are rounding"""
    want = 10.0 / 2.1 * np.exp(-0.5e-3 / (1e4 * 2.1e-6))
    for precision in ('required', 'full', 'fast'):
        for r in [10.0 ** (-k / 2) for k in range(24, 49)] + [1e-27, 1e-30, 1e-35, 1e-40]:
            elements, gates, T = small_resistor(r)
            sim = P.Simulator(mp_reference.to_pwlsim(P, elements), T, gates, precision=precision)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                try:
                    error = np.max(np.abs(sim.transient(T, nsamp=2).x1 / want - 1.0))
                except P.PWLError as e:
                    assert 'overflow' in str(e) and "precision='required'" in str(e), (precision, r, e)
                    assert precision == 'fast' or r < 0.9e-23, (precision, r, e)
                    continue
            warned = any('stiff configurations' in str(w.message) for w in caught)
            assert warned or error < 1e-6, (precision, r, error)
            assert not warned or precision == 'fast' or r < 0.9e-23, (precision, r)
    print('[PASS] a resistor of 1e-12 .. 1e-40 ohm between capacitors: the closed form, a warning or a refusal')


def test_long_run_of_a_conserved_charge():
    """the charge of three capacitors joined by r is conserved: the error of a step adds up over 1e3 .. 6e5 steps.  At 1e-3 ohm
    in binary64 it is stated; tables from the exact stamps lose digits below 1e-18 ohm only, and warn"""
    for r, quiet in ((1e-3, True), (1e-5, True), (1e-12, True), (1e-22, False), (1e-23, False)):
        for periods in (10, 3000):
            elements, _, T = small_resistor(r)
            sim = P.Simulator(mp_reference.to_pwlsim(P, elements[:-1]), T, {'g': 1})
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                run = sim.transient(periods * T, record=False)
            error = np.max(np.abs(run['x'] * 2.1 / 10.0 - 1.0))
            assert error <= 10.0 * run['conserved_rounding'] + 1e-12, (r, periods, error, run['conserved_rounding'])
            words = [str(w.message) for w in caught]
            assert not words if quiet else len(words) == 1 and 'can add up' in words[0], (r, periods, words)
    print('[PASS] a conserved charge over 6e5 steps: its error is stated, and warned of where the arithmetic is at its end')


def test_settings_change_on_one_simulator():
    """No decision outlives a change of setting: a Simulator that ran under other settings and then switches
    precision, base step and n_osc gives the events and values of a fresh Simulator with the new settings (the
    propagators and the field decisions are taken again for what they depend on)."""
    def run(sim, d):
        return sim.transient(2 * d['T'], nsamp=8)

    switched, d = doubler(1e-6, precision='fast')
    h = d['h']
    stages = (('precision', 'required', {}), ('h_base', h / 2, dict(h=h / 2)),
              ('n_osc', 6, dict(h=h / 2, n_osc=6)), ('precision', 'full', dict(h=h / 2, n_osc=6, precision='full')),
              ('precision', 'required', dict(h=h / 2, n_osc=6)))
    warnings.simplefilter('ignore')
    run(switched, d)
    for name, value, fresh_settings in stages:
        setattr(switched, name, value)
        fresh, _ = doubler(1e-6, **fresh_settings)
        got, want = run(switched, d), run(fresh, d)
        assert_same_outcome(got, want, '%s = %r' % (name, value))
        assert_agree(got.avg('Vo.i'), want.avg('Vo.i'), '%s = %r: avg(Vo.i)' % (name, value))
    print('[PASS] precision, h and n_osc changed on one Simulator: the events and values of a fresh Simulator')


def test_switching_sequences():
    """'required' and 'full' give the same switching sequence (events and their changes, in order) over two periods of
    every frozen fixture:
    crossings closer than the event resolution are one event in both settings.  In the full bridges the two body
    diodes of a commutation cross at one instant by the mirror symmetry of the circuit, so they switch in one event
    (Q2.bd with Q3.bd, Q1.bd with Q4.bd) in every half-period."""
    from tests.support import frozen as FX
    names = sorted(f[:-5] for f in os.listdir(FX.FIXDIR) if f.endswith('.json'))
    mirrored = ('fb_tank_fourier', 'fb_doubler_fourier', 'idle_winding_roff1e+06', 'idle_winding_roff1e+09', 'cw3_ron0.001')
    warnings.simplefilter('ignore')
    for name in names:
        d = FX.load(name)
        seqs = {}
        for precision in ('required', 'full'):
            sim = FX.load_sim(d, P)
            sim.precision = precision
            seqs[precision] = events_signature(sim.transient(2 * d['T'], nsamp=4))
        # The two diodes of a mirrored commutation cross within rounding of each other and switch in one event, for which
        # 'required' records both crossings as triggers and 'full' one: the triggers of these fixtures are not compared.
        part = slice(2) if name in mirrored else slice(None)
        a, b = ([e[part] for e in seqs[precision]] for precision in ('required', 'full'))
        assert a == b, (name, len(a), len(b))
        if name in mirrored:
            for _, changes, _ in seqs['full']:
                switched = {c[0] for c in changes}
                for a, b in (('Q2.bd', 'Q3.bd'), ('Q1.bd', 'Q4.bd')):
                    assert (a in switched) == (b in switched), (name, changes)
    print("[PASS] 'required' and 'full': the same switching sequences on the frozen fixtures; mirrored body diodes "
          "switch in one event")


def main():
    failed = False
    for test in (test_setting_values, test_fast_reports_binary64, test_required_against_full,
                 test_steady_state_warnings, test_vanishing_resistor,
                 test_long_run_of_a_conserved_charge, test_settings_change_on_one_simulator, test_switching_sequences):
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
