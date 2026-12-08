"""Time-varying sources: steps by repeated PWL times, a source step on a gate edge into an ideal clamp, discontinuous
periodic sources in a steady state, a sine commensurate with the schedule as p / q (orbit over q periods) and one that
is not (refused).  Expected values from closed forms and exact exponentials of the augmented (generator) system.

usage: python -B -m tests.adversarial.test_sources [test names]"""
from __future__ import annotations

import math

import numpy as np
from scipy.linalg import expm

from . import _harness as H
from ._harness import BE, INF, P, check, expect_error

KNOWN_DEFECTS = {}


def pwl_repeated_times():
    """PWL steps written as repeated time points (two and three equal times: the last value is the right limit)
    into an RC: v_C by closed form"""
    R, C = 1.0, 1e-3
    out = []
    for times, vals in (([0, 1e-3, 1e-3, 3e-3], [0.0, 0.0, 1.0, 1.0]),
                        ([0, 1e-3, 1e-3, 1e-3, 3e-3], [0.0, 0.0, 5.0, 1.0, 1.0]),
                        ([0, 1e-3, 1e-3, 2e-3, 2e-3, 3e-3], [0.0, 0.0, 1.0, 1.0, -1.0, -1.0])):
        c = P.Circuit()
        c.V('V', 's', '0', P.PWL(times, vals))
        c.R('R', 's', 'x', R)
        c.C('C', 'x', '0', C)
        r = P.Simulator(c, 3e-3, backend=BE).transient(3e-3, nsamp=4)
        # the source is constant between distinct times (the last value of a repeated time holds): exact exponentials
        v = 0.0
        t_prev = 0.0
        level = vals[0]
        for k in range(1, len(times)):
            if times[k] > t_prev:
                v = level + (v - level) * math.exp(-(times[k] - t_prev) / (R * C))
                t_prev = times[k]
            level = vals[k]
        out.append(check('PWL %s' % (times,), [r.value('C.v', 'end')], [v], scale=1.0))
    return 'two / three repeated times: %s' % ', '.join('%.1e' % e for e in out)


def source_step_on_gate_edge():
    """a PWL step of 0 -> 2 V at the same instant as the closing edge of an ideal switch feeding R into a C clamped at
    1 V by an ideal diode: the diode turns on at t1 + RC ln 2, then carries (2 - 1) / R"""
    R, C, t1 = 1.0, 1e-6, 0.5e-3
    c = P.Circuit()
    c.V('V', 's', '0', P.PWL([0, t1, t1, 1e-3], [0.0, 0.0, 2.0, 2.0]))
    c.SW('S', 's', 'x', 0.0, INF, 'g')
    c.R('R', 'x', 'y', R)
    c.D('D', 'y', '0', 1.0, 0.0, INF)
    c.C('C', 'y', '0', C)
    sim = P.Simulator(c, 1e-3, {'g': [(t1, 1e-3)]}, backend=BE)
    r = sim.transient(1e-3, nsamp=4)
    ev = H.events_of(r, 'D')
    e1 = check('clamp on', [t for t, _ in ev], [t1 + R * C * math.log(2.0)], scale=1e-3, rtol=1e-10)
    e2 = check('clamp current', [r.value('D.i', 'end'), r.value('C.v', 'end')], [1.0, 1.0], scale=1.0)
    return 'clamp on at t1 + RC ln 2 (%.1e), current (%.1e)' % (e1, e2)


def square_into_rl_steady_state():
    """a Square source (steps exact) into an RL, periodic steady state with the source period = T: i(0) of the
    orbit by closed form, -I (1 - e) / (1 + e) shifted by the mean"""
    R, L, T, lo, hi = 2.0, 1e-3, 1e-3, -1.0, 3.0
    c = P.Circuit()
    c.V('V', 's', '0', P.Square(lo, hi, T))
    c.R('R', 's', 'x', R)
    c.L('L', 'x', '0', L)
    sim = P.Simulator(c, T, backend=BE)
    r = sim.steady_state(tol=1e-12)
    a = math.exp(-T / 2 * R / L)
    # i0 -> after hi half: hi/R + (i0 - hi/R) a -> after lo half: lo/R + (. - lo/R) a = i0
    i0 = (lo / R * (1 - a) + (hi / R) * (1 - a) * a) / (1 - a * a)
    e1 = check('orbit start', [H.state(sim, r.x0, 'L.i')], [i0], scale=hi / R)
    e2 = check('mean current', [r.avg('L.i')], [(hi + lo) / 2 / R], scale=hi / R, rtol=1e-11)
    return 'i(0) (%.1e), mean (%.1e)' % (e1, e2)


def _sine_rc_orbit(A, f, ph, R1, C, ron, roff, T, on, q):
    """C.v(0) of the periodic orbit over q schedule periods (exact exponentials of [v, sin, cos])"""
    w = 2 * math.pi * f

    def M(rs):
        return np.array([[-(1 / R1 + 1 / rs) / C, A / (R1 * C), 0.0], [0.0, 0.0, w], [0.0, -w, 0.0]])
    Mon, Moff = M(ron), M(roff)
    Phi = np.eye(3)
    a, b = on
    for _ in range(q):
        Phi = expm(Moff * (T - b)) @ expm(Mon * (b - a)) @ expm(Moff * a) @ Phi
    s0, c0 = math.sin(ph), math.cos(ph)
    # v(qT) = Phi[0,0] v0 + Phi[0,1] s0 + Phi[0,2] c0 = v0
    return (Phi[0, 1] * s0 + Phi[0, 2] * c0) / (1 - Phi[0, 0])


def sine_commensurate_orbit():
    """sine source at 3 / 7 of the switching frequency through R1 into C with a switch (finite ron / roff) on a
    schedule of period T: the orbit spans 7 T; its start against the exact exponentials of the augmented system"""
    A, R1, C, ron, roff, T = 2.0, 10.0, 1e-6, 1.0, 1e4, 1e-4
    f = 3.0 / (7.0 * T)
    ph = 0.7
    on = (0.2 * T, 0.6 * T)
    c = P.Circuit()
    c.V('V', 's', '0', P.Sine(A, f, phase=math.degrees(ph)))
    c.R('R1', 's', 'a', R1)
    c.C('C', 'a', '0', C)
    c.SW('S', 'a', '0', ron, roff, 'g')
    sim = P.Simulator(c, T, {'g': [on]}, backend=BE)
    r = sim.steady_state(tol=1e-12)
    v0 = _sine_rc_orbit(A, f, ph, R1, C, ron, roff, T, on, 7)
    e1 = check('orbit start', [H.state(sim, r.x0, 'C.v')], [v0], scale=A, rtol=1e-10)
    nper = r.info.get('nper')
    assert nper == 7, r.info.get('nper')
    tr = sim.transient(7 * T, x0=r.x0, nsamp=4)
    e2 = check('closure', [tr.value('C.v', 'end')], [H.state(sim, r.x0, 'C.v')], scale=A, rtol=1e-11)
    return 'orbit over 7 T (%.1e), closure (%.1e)' % (e1, e2)


def sine_incommensurate_refused():
    """a sine at (1 + 5^0.5) / 2 / T and at (1 + 1e-11) / T (no p / q with q <= 1e4 within 1e-12): QuasiPeriodicError;
    at (1 + 1e-13) / T (inside the commensurability tolerance) the orbit is solved over one period"""
    out = []
    for ratio in ((1 + 5 ** 0.5) / 2, 1 + 1e-11):
        c = P.Circuit()
        c.V('V', 's', '0', P.Sine(1.0, ratio / 1e-3))
        c.SW('S', 's', 'x', 1.0, 1e6, 'g')
        c.R('R', 'x', 'y', 1.0)
        c.C('C', 'y', '0', 1e-4)
        sim = P.Simulator(c, 1e-3, {'g': [(0, 0.5e-3)]}, backend=BE)
        expect_error('ratio %r' % ratio, (P.QuasiPeriodicError,), sim.steady_state, tol=1e-9)
        out.append('%.12g refused' % ratio)
    c = P.Circuit()
    c.V('V', 's', '0', P.Sine(1.0, (1 + 1e-13) / 1e-3))
    c.SW('S', 's', 'x', 1.0, 1e6, 'g')
    c.R('R', 'x', 'y', 1.0)
    c.C('C', 'y', '0', 1e-4)
    sim = P.Simulator(c, 1e-3, {'g': [(0, 0.5e-3)]}, backend=BE)
    r = sim.steady_state(tol=1e-11)
    assert r.info.get('nper') == 1, r.info.get('nper')
    out.append('1 + 1e-13 solved over 1 period')
    return '; '.join(out)


TESTS = [pwl_repeated_times, source_step_on_gate_edge, square_into_rl_steady_state, sine_commensurate_orbit,
         sine_incommensurate_refused]

if __name__ == '__main__':
    H.main(TESTS, KNOWN_DEFECTS)
