"""The Jacobian of the period map at simultaneous switchings.

Simultaneous transitions at one instant are composed over all their orders (instant.compose_simultaneous): along
each order the product of the single saltation matrices, each step's time gradient taken in the configuration it
leaves.  Where the guards do not interact (switching one does not change the rate of the other's guard, and the flow
changes add up) every order gives the same product: the derivative of the map.  Where they interact, the period map
has a kink on the set where their times coincide; each order's product is the exact derivative on its side (at a tie
an element of the generalized Jacobian) and the realized order is the side the trajectory is on: Newton uses the
realized order's exact sensitivity.  Finite differences remain only where no exact sensitivity exists (an
inadmissible order, a tangent guard, an action without a time gradient).

Case: the pump-orbit witness (three-stage charge pump, tests/witness/core.py pump; KCL fixes 1 mC per diode
and period, the independent Radau reference gives a top crest of 11.7802217686 V).  Its orbit has simultaneous diode
transitions whose guards interact (kappa up to 1e6): no finite-difference Jacobian on either backend, the same orbit.
Further cases: a delayed action that starts where a state event moves its trigger's input by a jump, and one that is due where a
source steps, against their closed forms.

Another engine: PYTHONPATH=<source tree>/src.

usage: python -B -m tests.core.test_simultaneous_jacobian"""
from __future__ import annotations

import os
import sys

for _v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[_v] = '1'

import numpy as np  # noqa: E402

import pwlsim as P  # noqa: E402
import pwlsim.instant as I  # noqa: E402

INF = float('inf')
CREST, CREST_TOL = 11.7802217686, 2e-8          # the witness target and tolerance
CHARGE, CHARGE_TOL = 0.001, 1e-12


def pump():
    c = P.Circuit()
    c.V("E", "plus", 0, 2.)
    c.V("N", 0, "minus", 2.)
    for name, rail in (("H", "plus"), ("Z", "0"), ("B", "minus")):
        c.SW(name, rail, "rail", 0., INF, gate=name)
    c.R("sourceR", "rail", "drive", 0.0025)
    c.C("Cdrive", "drive", 0, 0.1)
    for j in range(1, 4):
        p_, s = f"p{j}", f"s{j}"
        a, b = ("drive", "0") if j == 1 else (f"p{j-1}", f"s{j-1}")
        c.C(f"P{j}", p_, a, 0.1)
        c.C(f"S{j}", s, b, 0.1)
        c.D(f"clamp{j}", b, p_, 0., 0.025 / (100 * 0.1 * 200), INF)
        c.D(f"transfer{j}", p_, s, 0., 0.025 / (100 * 0.1 * 200), INF)
    c.I("J", "sink", 0, 0.001 / 0.15)
    c.SW("draw", "s3", "sink", 0., INF, gate="draw")
    c.SW("bypass", 0, "sink", 0., INF, gate="bypass")
    gates = {"H": [(0.1, 0.125)], "B": [(0.6, 0.625)], "Z": [(0., 0.1), (0.125, 0.6), (0.625, 1.)],
             "draw": [(0.30, 0.45)], "bypass": [(0., 0.30), (0.45, 1.)]}
    seed = {f"{kind}{j}": 0.9 * (2. if kind == "P" and j == 1 else 4.) for kind in ("P", "S") for j in range(1, 4)}
    return c, gates, seed


def _solve(backend):
    c, gates, seed = pump()
    sim = P.Simulator(c, 1., gates, steps=24, backend=backend)
    # the direct Newton path (no settling phases): the Jacobian at the kinks
    # is what is tested here, on the iterates both backends visit
    if hasattr(sim, 'steady_start'):
        sim.steady_start = 'direct'
    r = sim.steady_state(x0=seed)
    other = 'cpp' if backend == 'python' else 'python'
    assert sim.backend_stats()[other] == 0, '%s: the other backend ran' % backend
    return r


def test_no_difference_jacobian():
    """both backends: the orbit with its simultaneous transitions is solved with exact sensitivities only (no
    finite-difference Jacobian), to the witness's crest and charge, the two backends on the same orbit; the Python
    backend shows that the realized-order path was taken (compositions whose orders disagree)"""
    seen = {'one-sided': 0}
    orig = I.record_composition

    def counting(run, Jz, status):
        if status == 'one-sided':
            seen['one-sided'] += 1
        return orig(run, Jz, status)

    I.record_composition = counting      # counts in the python run only: the C++ core has no such probe
    try:
        out = {}
        for be in ('python', 'cpp'):
            r = _solve(be)
            info = r.info
            crest = r.peak("v(s3)")["max"]
            charge = r.integral("transfer3.i")
            assert info.get('fd_jacobians') == 0, '%s: %r finite-difference Jacobian(s)' % (be, info.get('fd_jacobians'))
            assert abs(crest - CREST) <= CREST_TOL, '%s: crest %r' % (be, crest)
            assert abs(charge - CHARGE) <= CHARGE_TOL, '%s: charge %r' % (be, charge)
            out[be] = (crest, info.get('iterations'))
    finally:
        I.record_composition = orig
    assert seen['one-sided'] > 0, 'the case did not exercise a kink (no composition with disagreeing orders)'
    assert abs(out['python'][0] - out['cpp'][0]) <= 1e-9 * CREST, out
    print('[PASS] simultaneous transitions with a kink: no finite-difference Jacobian, crest %r / %r, iterations %r / %r'
          ' (python / cpp), %d kink compositions' % (out['python'][0], out['cpp'][0], out['python'][1], out['cpp'][1],
                                                    seen['one-sided']))


def test_delayed_sensed_action():
    """A trigger that fires because a state event moves its input by a jump starts its delayed action at the time of the
    event, whose gradient the action keeps.  C1 (0.5 F, from x1) charges from 2 V through 1 ohm and reaches 1 V at
    t_A = 0.5 ln(2 - x1): trigger A closes S1, node m steps from 0 to 2 V over the threshold of trigger B, which closes S2 at
    t_A + 0.1 s; C2 (1 F, from x2) then charges from 1 V through 1 ohm.  The period map and its Jacobian against the closed
    form, both backends."""
    span, delay, x1, x2 = 1.0, 0.1, 0.2, 0.3
    c = P.Circuit()
    c.V("V1", "a", 0, 2.)
    c.R("R1", "a", "x", 1.)
    c.C("C1", "x", 0, 0.5)
    c.SW("S1", "a", "m", 0., INF, gate="g1")
    c.R("Rm", "m", 0, 1.)
    c.V("V2", "b", 0, 1.)
    c.SW("S2", "b", "d", 0., INF, gate="g2")
    c.R("R2", "d", "y", 1.)
    c.C("C2", "y", 0, 1.)
    decay, start = np.exp(-span / 0.5), 0.5 * np.log(2. - x1)
    rest = np.exp(-(span - start - delay))
    x = np.array([2. + (x1 - 2.) * decay, 1. + (x2 - 1.) * rest])
    J = np.array([[decay, 0.], [(x2 - 1.) * rest * -0.5 / (2. - x1), rest]])
    for be in ('python', 'cpp'):
        sim = P.Simulator(c, span, {"g1": 0, "g2": 0}, backend=be)
        sim.add_trigger("A", "v(x)", "g1", 1, const=-1.)
        sim.add_trigger("B", "v(m)", "g2", 1, const=-1., delay=delay)
        end, got, out = sim.period_map([x1, x2])
        assert not out['jac_bad'], be + ': the sensitivity is given up'
        np.testing.assert_allclose(end, x, rtol=1e-12, err_msg=be)
        np.testing.assert_allclose(np.asarray(got)[:2, :2], J, rtol=1e-12, atol=1e-13, err_msg=be)
    print('[PASS] a delayed action started by a jump of its trigger\'s input at a state event: exact Jacobian, both backends')


def test_delayed_action_after_a_source_event():
    """A delayed action that a source event starts.  A step of the source from 0 to 2 V at 0.25 s lifts the trigger's input
    over 1 V, a fixed time: S closes at 0.35 s and C (1 F, from x) charges from 1 V through 1 ohm, d x(1) / d x = e^-0.65.
    At a corner of the source (2 V/s before, 1 V/s after 0.25 s) that crosses the voltage of a second capacitor there, the
    crossing time depends on that voltage, with another gradient on either side: the sensitivity is marked."""
    for be in ('python', 'cpp'):
        for name, law, held in (("step", P.Steps([0.25], [2.], initial=0.), 1.),
                                ("corner", P.PWL([0., 0.25, 1.], [0., 0.5, 1.25]), 0.5)):
            c = P.Circuit()
            c.V("V1", "p", 0, law)
            c.R("R1", "p", 0, 1.)
            c.C("C0", "h", 0, 1.)
            c.V("V2", "b", 0, 1.)
            c.SW("S", "b", "d", 0., INF, gate="g")
            c.R("R2", "d", "y", 1.)
            c.C("C", "y", 0, 1.)
            sim = P.Simulator(c, 1., {"g": 0}, backend=be)
            sim.add_trigger("up", {"v(p)": 1., "v(h)": -1.}, "g", 1, delay=0.1)
            x, J, out = sim.period_map({"C0.v": held, "C.v": 0.3})
            i, rest = sim.state_names.index("C.v"), np.exp(-0.65)
            np.testing.assert_allclose(x[i], 1. - 0.7 * rest, rtol=1e-9, err_msg=be)
            assert out['jac_bad'] == (name == "corner"), (be, name, out['jac_bad'])
            np.testing.assert_allclose(J[i, i], rest, rtol=1e-9, err_msg=be)
    print('[PASS] a delayed action started by a source event: exact Jacobian at a step, marked where the flow crosses at a '
          'corner, both backends')


def test_delayed_action_at_a_source_step():
    """A delayed action whose time moves with the start state, due exactly where a source steps.  C (1 F, from 0 V)
    charges from 1 V through 1 ohm; the trigger at 0.5 V closes S a quarter of a second later, at t_A = ln 2 + 0.25, and
    Cb (1 F, from 0 V) charges through 1 ohm. d t_A / d v(C) = -1, so d v(Cb) / d v(C) at 2 s is W e^-(2 - t_A) with the
    voltage W behind the switch after t_A for a later action, before it for an earlier one.  Where W steps from 1 V to 3 V
    the run gives the first and says that it is one-sided; where another source steps, or W a little later, the map is
    smooth"""
    at = np.log(2.) + .25
    rest = np.exp(-(2. - at))
    for be in ('python', 'cpp'):
        for name, steps, other, want in (('at the action', [at], [at], 3.), ('elsewhere', [3.], [at], 1.),
                                         ('apart', [3.], [at + .1], 1.)):
            c = P.Circuit()
            c.V("E", "e", 0, 1.)
            c.R("R", "e", "a", 1.)
            c.C("C", "a", 0, 1.)
            c.V("W", "w", 0, P.Steps(steps, [3.], initial=1.))
            c.V("O", "o", 0, P.Steps(other, [3.], initial=1.))
            c.R("Ro", "o", 0, 1.)
            c.SW("S", "w", "x", 0., INF, gate="g")
            c.R("Rx", "x", "b", 1.)
            c.C("Cb", "b", 0, 1.)
            sim = P.Simulator(c, 4., {"g": 0}, backend=be)
            sim.add_trigger("t", "v(a)", "g", 1, const=-.5, delay=.25)
            out = sim.replay(np.zeros(len(sim.state_names)), 0., 2., jac=True)
            i, j = sim.state_names.index("Cb.v"), sim.state_names.index("C.v")
            np.testing.assert_allclose(out['Jz'][i, j], want * rest, rtol=1e-9, err_msg=be + ' ' + name)
            assert not out['jac_bad'] and out['jac_nonsmooth'] == (name == 'at the action'), (be, name, out['jac_nonsmooth'])
    print('[PASS] a delayed action due at a source step: the derivative of a later action, marked as one-sided, both backends')


def main():
    failed = 0
    for test in (test_no_difference_jacobian, test_delayed_sensed_action, test_delayed_action_after_a_source_event,
                 test_delayed_action_at_a_source_step):
        try:
            test()
        except AssertionError as e:
            failed += 1
            print('[FAIL] %s: %s' % (test.__name__, e))
    if failed:
        raise SystemExit(1)
    print('ALL SIMULTANEOUS-JACOBIAN TESTS PASSED.')


if __name__ == '__main__':
    main()
