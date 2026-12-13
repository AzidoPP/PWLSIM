"""Near-ideal elements: the engine next to an independent reference as a resistance goes to zero.

  python -B -m tests.repro.near_ideal [case ...]        default: every case

  sweep           two diodes charged from a capacitor through a switch, r from 1e-6 to 1e-12
  small_resistor  a 1e-10 .. 1e-11 ohm plain resistor between two capacitors, 10 kohm load
  short_clamp     a clamp diode 0.1 % below an overshoot that exists only during the fast transient
  pump            the two-diode circuit fed from a source, r = 1e-9: periodic steady state
  threshold       the sweep circuit at r = 1e-6, event tolerance 1e-11 .. 1e-10
  clamp           the clamp diode 3 % and 0.3 % below the overshoot peak
  floquet         the largest Floquet multiplier of the P1 doubler orbit as its ESR goes to zero

Every line prints the engine's value (both backends) and the reference: the exact piecewise solution of the full
network in 50 digits (mp_reference, no engine code) or the closed form named in the case."""
import sys
import warnings

import numpy as np

import pwlsim as P
from . import circuits
from . import mp_reference
from . import runner

INF = float('inf')
BACKENDS = ('python', 'cpp')


def _worst_state(o, ref):
    return max(abs(o['state'][k] - v) for k, v in ref['state'].items()) / 10.0


def sweep(rs=(1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-11, 1e-12)):
    # C1 (10 V) closes through S (r) at T/2 onto Cb; D1 (0.5 V, r) to Cc1, D2 (2.0 V, 3 r) to Cc2, loads
    for r in rs:
        el, g, T = circuits.share2d(r)
        ref = runner.ref_run(el, g, T)
        for be in BACKENDS:
            o = runner.run_engine(P, el, g, T, be)
            if 'error' in o:
                print('sweep r %.0e %-6s: %s' % (r, be, o['error'][:150]))
                continue
            print('sweep r %.0e %-6s: worst capacitor voltage error at T %.1e of 10 V, reported bound %.1e' % (
                r, be, _worst_state(o, ref), o['stiffness']))


def small_resistor():
    # C1 10 V closes at T/2 through S (1e-9) onto Cb; Cb -- R2 -- Cc; Rl from Cc.  Closed form of the limit:
    # v(T) = 10 / 2.1 exp(-T/2 / (Rl Ctot)); the fast transient lasts about 1e-15 s, its own effect is about 1e-13
    for r2, Rl in ((1e-10, 1e4), (2.0 ** -33, 2.0 ** 13), (1e-11, 1e4)):
        for be in BACKENDS:
            el = [('C', 'C1', 'a', '0', 1e-6, 10.0), ('SW', 'S', 'a', 'b', 1e-9, INF, 'g'),
                  ('C', 'Cb', 'b', '0', 0.1e-6, 0.0), ('R', 'R2', 'b', 'c', r2), ('C', 'Cc', 'c', '0', 1e-6, 0.0),
                  ('R', 'Rl', 'c', '0', Rl)]
            sim = P.Simulator(mp_reference.to_pwlsim(P, el), 1e-3, {'g': [(0.5e-3, 1e-3)]}, backend=be)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                r = sim.transient(1e-3, nsamp=4)
            V = 10 / 2.1 * np.exp(-0.5e-3 / (Rl * 2.1e-6))
            v = r.value('Cc.v', 'end')
            print('small_resistor %-6s R2 %.3e Rl %g: v_Cc(T) %.12f, closed form %.12f, relative error %.1e, '
                  'reported bound %.1e' % (be, r2, Rl, v, V, abs(v - V) / V, r.info['stiffness']))


def _clamp(k2, delta, be):
    r1 = 2.0 ** -30
    pk = float(circuits.dip2_peak(r1, r1 * k2)[0])
    el, g, T = circuits.dip2(r1, r1 * k2, pk * (1 - delta), r1)
    return runner.run_engine(P, el, g, T, be), runner.ref_run(el, g, T)


def short_clamp():
    for be in BACKENDS:
        o, ref = _clamp(4.0, 1e-3, be)
        if 'error' in o:
            print('short_clamp %-6s: %s' % (be, o['error'][:150]))
            continue
        print('short_clamp %-6s: clamp charge %.4e C (reference %.4e), worst state error %.1e, reported bound %.1e'
              % (be, o['charge']['Dcl'], ref['charge']['Dcl'], _worst_state(o, ref), o['stiffness']))


def clamp():
    for delta in (0.03, 0.003):
        for be in BACKENDS:
            o, ref = _clamp(1.0, delta, be)
            what = o['error'][:150] if 'error' in o else 'clamp charge %.4e C' % o['charge']['Dcl']
            print('clamp %-6s %g below the peak: %s (reference %.4e)' % (be, delta, what, ref['charge']['Dcl']))


def pump_reference(elements, gates, period):
    """Fixed point of the independent finite-resistance period map; Rc1 charge gives mean v(c1)."""
    import mpmath as mp
    # Every supply/load RC has the same time constant. The total capacitor charge at steady
    # state is 10 uC. The conducting switch and the two forward drops give a starting guess.
    vb = mp.mpf('11.5') / mp.mpf('3.5')
    state = {'C1': vb, 'Cb': vb, 'Cc1': vb - mp.mpf('0.5'), 'Cc2': vb - 2}
    while True:
        seeded = [(*e[:5], state[e[1]]) if e[0] == 'C' else e for e in elements]
        ref = mp_reference.simulate(seeded, period, gates)
        if all(abs(v - state[k]) <= np.spacing(float(v)) for k, v in ref['state'].items()):
            return ref['state'], ref['charge']['Rc1'] * 1000 / period
        state = ref['state']


def pump(r=1e-9):
    el, gates, T = circuits.pump(r)
    _, reference = pump_reference(el, gates, T)
    for be in BACKENDS:
        sim = P.Simulator(mp_reference.to_pwlsim(P, el, 'pump'), T, gates, backend=be)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            try:
                o = sim.steady_state()
                print('pump %-6s: steady state, avg v(c1) %.10f (reference %.10f)' %
                      (be, o.avg('v(c1)'), reference))
            except Exception as e:
                print('pump %-6s: %s: %s' % (be, type(e).__name__, str(e)[:200]))


def threshold():
    el, g, T = circuits.share2d(1e-6)
    ref = runner.ref_run(el, g, T)
    for tol in (1e-11, 1.5e-11, 2e-11, 5e-11, 1e-10):
        for be in BACKENDS:
            o = runner.run_engine(P, el, g, T, be, tol_event=tol)
            if 'error' in o:
                print('threshold %-6s tol_event %.1e: %s' % (be, tol, o['error'][:150]))
                continue
            print('threshold %-6s tol_event %.1e: v_Cc2(T) %.10f (reference %.10f), worst state error %.1e, '
                  'reported bound %.1e' % (be, tol, o['state']['Cc2'], ref['state']['Cc2'], _worst_state(o, ref),
                                           o['stiffness']))


def floquet(rs=(1e-4, 1e-5, 1e-6, 1e-7, 1e-8)):
    """Largest Floquet multiplier of the P1 doubler orbit over its ESR: mu(R) - mu(0) against the ESR law b R, b
    from R = 0.2 .. 0.025 where the R - C_j loop is not stiff (the multiplier of a vanishing series resistance tends
    to that of the R = 0 orbit)."""
    from tests.regression import test_solver as t
    d = t.FX.load('doubler_jump_0p4171')

    def mu(R, be):
        e = t.with_esr(d, 'C1', R) if R > 0 else d
        sim = P.Simulator(t.FX.load_circuit(e['circuit'], P), e['T'], t.FX.load_gates(e['gates']), h=e['h'],
                          backend=be, **dict(e['kw']))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return sim.steady_state(tol=1e-9).info['floquet']['mu_max']

    for be in BACKENDS:
        m0 = mu(0.0, be)
        b = np.mean([(mu(R, be) - m0) / R for R in (2e-1, 1e-1, 5e-2, 2.5e-2)])
        for R in rs:
            print('floquet %-6s R %.0e: mu_max - mu(0) - b R = %+.1e (mu(0) %.13f)' % (be, R, mu(R, be) - m0 - b * R, m0))


def _sequence(result):
    return [(e['kind'], tuple(sorted(tuple(c[:3]) for c in e.get('changes', ())))) for e in result.events]


def _perturbed(label, make, t_end, x0, be, count=4, factor=4.0):
    """The switching sequence of a run from x0 against runs from x0 moved by `factor` times the error the run reports
    (info['stiffness'], relative per base step) in every state, with random signs: the discrete outcome must not hang
    on noise at the level of the arithmetic's own error."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        base = make().transient(t_end, x0=x0, nsamp=4)
        sigma = base.info['stiffness']
        ref = _sequence(base)
        rng = np.random.default_rng(1213)
        floor = 1e-3 * max(abs(v) for v in x0.values()) if x0 else 0.0
        changed = 0
        for _ in range(count):
            moved = {k: v + factor * sigma * max(abs(v), floor) * rng.choice((-1.0, 1.0)) for k, v in x0.items()}
            changed += _sequence(make().transient(t_end, x0=moved, nsamp=4)) != ref
    print('noise %-6s %-26s %3d events, start moved by %g x %.1e: %d of %d sequences differ'
          % (be, label, len(ref), factor, sigma, changed, count))
    return changed


def noise(rs=(0.0, 1e-2, 1e-4, 1e-6, 1e-7, 1e-8)):
    """Discrete outcomes against starts moved by a few units of the reported error: the near-ideal circuits of this
    file and of tests/core/test_near_ideal_finite, and the P1 doubler orbit (start from its steady state) at the ESR
    values of the P1 table, both backends."""
    from tests.regression import test_solver as t
    d = t.FX.load('doubler_jump_0p4171')
    cases = [('share2d %g' % r, circuits.share2d(r)) for r in (1e-6, 1e-9, 1e-12)]
    cases += [('pump 1e-9', circuits.pump(1e-9)), ('three_diode_loop 1e-9', circuits.three_diode_loop(1e-9))]
    failed = 0
    for be in BACKENDS:
        for label, (elements, gates, period) in cases:
            def make(e=elements, g=gates, p=period):
                return P.Simulator(mp_reference.to_pwlsim(P, e), p, g, backend=be)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                x0 = make().transient(period, nsamp=2).state('start')
            failed += _perturbed(label, make, period, x0, be)
        for R in rs:
            e = t.with_esr(d, 'C1', R) if R > 0 else d

            def make(e=e):
                return P.Simulator(t.FX.load_circuit(e['circuit'], P), e['T'], t.FX.load_gates(e['gates']),
                                   h=e['h'], backend=be, **dict(e['kw']))
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                x0 = make().steady_state(tol=1e-9).state('start')
            failed += _perturbed('P1 R %.0e' % R, make, e['T'], x0, be)
    print('noise: %d perturbed runs changed their switching sequence' % failed)
    return failed


CASES = dict(sweep=sweep, small_resistor=small_resistor, short_clamp=short_clamp, pump=pump, threshold=threshold,
             clamp=clamp, floquet=floquet, noise=noise)

if __name__ == '__main__':
    for name in sys.argv[1:] or ('sweep', 'small_resistor', 'short_clamp', 'pump', 'threshold', 'clamp', 'floquet',
                                 'noise'):
        CASES[name]()
