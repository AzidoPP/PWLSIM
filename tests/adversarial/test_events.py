"""Events: simultaneous changes, events at the run start / end, grazing contacts, crossings that stay within
rounding, diode strings and bridges under inductive commutation, clamps closed by a switch, sliding and event
accumulation.  Expected values from closed forms (mpmath where a root or an exact exponential is needed); expected
refusals by their named error and within a time budget.

usage: python -B -m tests.adversarial.test_events [test names]"""
from __future__ import annotations

import math
import time

import mpmath as mp
import numpy as np

from tests.support import bars
from . import _harness as H
from ._harness import BE, INF, P, check, expect_error, quiet

mp.mp.dps = 40

KNOWN_DEFECTS = {}


def simultaneous_gate_commutation():
    """S1 opens and S2 closes at the same instant (ideal, roff = inf): the inductor current commutates without a gap;
    i(T) by closed form"""
    T, tau, D = 1e-3, 1e-3, 0.3
    c = P.Circuit()
    c.V('V', 'in', '0', 10.0)
    c.SW('S1', 'in', 'x', 0.0, INF, 'g1')
    c.SW('S2', 'x', '0', 0.0, INF, 'g2')
    c.L('L', 'x', 'o', 1e-3)
    c.R('R', 'o', '0', 1.0)
    sim = P.Simulator(c, T, {'g1': [(0, D * T)], 'g2': [(D * T, T)]}, backend=BE)
    r = sim.transient(T, nsamp=8)
    i1 = 10 * (1 - math.exp(-D * T / tau))
    e = check('i(T)', [r.value('L.i', 'end')], [i1 * math.exp(-(1 - D) * T / tau)], scale=10.0)
    both = [ev for ev in r.events if {'S1', 'S2'} <= {c_[0] for c_ in ev['changes']}]
    assert len(both) == 1 and both[0]['t'] == D * T, r.events
    return 'one event switches both, i(T) (%.1e)' % e


def _buck_dcm(be):
    c = P.Circuit()
    c.V('V', 'in', '0', 10.0)
    c.SW('S1', 'in', 'x', 0.0, INF, 'g1')
    c.D('D', '0', 'x', 0.0, 0.0, INF)
    c.L('L', 'x', 'o', 1e-3)
    c.R('R', 'o', '0', 1.0)
    return P.Simulator(c, 1e-3, {'g1': [(0.0, 0.5e-3)]}, backend=be)


def edges_at_run_start_and_end():
    """a run that starts on a rising edge and ends on a falling edge, continued from its final state: the split run
    agrees with the single run within bars.TOOL_RESOLUTION of the 10 A current scale (tests/support/bars.py), and both
    equal the closed form"""
    sim = _buck_dcm(BE)
    T = 1e-3
    r1 = sim.transient(0.5 * T, nsamp=8)
    r2 = sim.transient(T, t0=0.5 * T, x0=r1.x1, key0=r1.final_key, gv0=r1.final_gv, nsamp=8)
    r = sim.transient(T, nsamp=8)
    a, b = r.value('L.i', 'end'), r2.value('L.i', 'end')
    # split run vs single run, two computations: bars.TOOL_RESOLUTION of the current scale (tests/support/bars.py)
    d = check('split vs single run', [b], [a], scale=10.0, rtol=bars.TOOL_RESOLUTION)
    i1 = 10 * (1 - math.exp(-0.5))
    e = check('i(T)', [a], [i1 * math.exp(-0.5)], scale=10.0)
    return 'split at the falling edge vs one run %.1e, closed form (%.1e)' % (d, e)


def _tank_touches(V0, d, Rk, L, C, t_end):
    """LC tank v = V0 sin(w t) touching an ideal clamp vf = V0 (1 - d) behind Rk: (charge through the diode, number
    of conduction intervals) by the exact piecewise solution (mpmath)"""
    V0, d, Rk, L, C = (mp.mpf(x) for x in (V0, d, Rk, L, C))
    vf = V0 * (1 - d)
    w = 1 / mp.sqrt(L * C)
    Z = mp.sqrt(L / C)
    I0 = V0 / Z
    t, v, i = mp.mpf(0), mp.mpf(0), I0
    q, n = mp.mpf(0), 0
    A = mp.matrix([[-1 / (Rk * C), 1 / C], [-1 / L, 0]])
    b = mp.matrix([vf / (Rk * C), 0])
    zeq = -(A ** -1) * b
    while True:
        # off: v(s) = v cos + Z i sin, next s > 0 with v(s) = vf rising
        amp = mp.sqrt(v ** 2 + (Z * i) ** 2)
        if amp <= vf:
            break
        ph = mp.atan2(v, Z * i)          # v = amp sin(w s + ph)
        s = (mp.asin(vf / amp) - ph) / w
        while s <= mp.mpf('1e-30'):
            s += 2 * mp.pi / w
        if t + s >= t_end:
            break
        t += s
        v, i = vf, amp * mp.cos(mp.asin(vf / amp)) / Z
        # on: z' = A z + b from (vf, i) until v = vf again
        z0 = mp.matrix([v, i]) - zeq

        def zt(u):
            return zeq + mp.expm(A * u) * z0
        span = 8 * mp.sqrt(2 * d) / w             # the contact lasts about 2 sqrt(2 d) / w
        grid = [span * k / 400 for k in range(1, 401)]
        u1 = None
        prev = mp.mpf(0)
        for u in grid:
            if zt(u)[0] - vf < 0:
                u1 = mp.findroot(lambda uu: zt(uu)[0] - vf, (prev, u), solver='anderson')
                break
            prev = u
        assert u1 is not None
        # charge: integral of (v - vf) / Rk = (C (v - vf) at the end - start ... ) by quadrature on the exact solution
        q += mp.quad(lambda uu: (zt(uu)[0] - vf) / Rk, [0, u1])
        n += 1
        zz = zt(u1)
        t += u1
        v, i = zz[0], zz[1]
    return float(q), n


def grazing_mid_run():
    """LC tank (Z = 1 Ohm) started at v = 0, i = I0: its peak V0 touches a clamp vf = V0 (1 - d) behind 1 Ohm at
    T/4 (mid-run).  d = 0: a tangent contact, no event, the tank exact after two periods; d = 1e-6, 1e-8: short
    conduction intervals whose charge (~ d^1.5) matches the exact piecewise solution; d = 1e-12: a contact within
    rounding, its charge within 1e-12 of the circuit charge scale"""
    L, C, V0, Rk = 1e-6, 1e-6, 1.0, 1.0
    w = 1 / math.sqrt(L * C)
    Tt = 2 * math.pi / w
    I0 = V0 * math.sqrt(C / L)
    out = []
    for d in (0.0, 1e-6, 1e-8, 1e-12):
        c = P.Circuit()
        c.C('C1', 'a', '0', C)
        c.L('L1', '0', 'a', L, i0=I0)
        c.D('D1', 'a', 'k', V0 * (1 - d), 0.0, INF)
        c.R('Rk', 'k', '0', Rk)
        r = P.Simulator(c, Tt, backend=BE).transient(2 * Tt, nsamp=40)
        q = r.integral('D1.i')
        ev = H.events_of(r, 'D1')
        if d == 0.0:
            assert not ev, ev
            check('tank after two periods', [r.value('C1.v', 'end'), r.value('L1.i', 'end')], [0.0, I0], scale=V0,
                  rtol=1e-11)
            out.append('tangent: no event')
        elif d >= 1e-8:
            qx, n = _tank_touches(V0, d, Rk, L, C, 2 * Tt)
            assert len(ev) == 2 * n, (d, ev, n)
            e = check('charge d = %g' % d, [q], [qx], rtol=1e-4)
            out.append('d %g: %d contacts, charge %.3e (%.1e)' % (d, n, qx, e))
        else:
            e = check('charge d = %g' % d, [q], [0.0], scale=I0 * Tt, rtol=1e-12)
            out.append('d %g: charge %.1e of I0 T' % (d, e))
    return '; '.join(out)


def asymptotic_approach_no_chatter():
    """an RC charging exactly to a clamp voltage (V = vf through R, ideal diode across C): the diode voltage reaches
    zero only within rounding after ~37 tau and stays there for 200 tau: no chattering, no conduction beyond
    rounding, v_C = vf at the end; the same with V = vf (1 + 1e-15) and (1 - 1e-15)"""
    R, C, vf = 1.0, 1e-6, 0.7
    out = []
    for f in (1.0, 1.0 + 1e-15, 1.0 - 1e-15):
        c = P.Circuit()
        c.V('V', 's', '0', vf * f)
        c.R('R', 's', 'a', R)
        c.C('C', 'a', '0', C)
        c.D('D', 'a', '0', vf, 0.0, INF)
        r = P.Simulator(c, 200 * R * C, backend=BE).transient(200 * R * C, nsamp=50)
        assert len(r.events) <= 2, r.events
        check('v_C end', [r.value('C.v', 'end')], [vf], rtol=1e-14)
        check('diode charge', [r.integral('D.i')], [0.0], scale=vf / R * 200 * R * C, rtol=1e-13)
        out.append('%d events' % len(r.events))
    return 'V = vf (1 + {0, 1e-15, -1e-15}): ' + ', '.join(out)


def diode_string_turn_off():
    """an inductor freewheeling through R and a string of N ideal diodes (finite roff for the middle nodes): all N
    turn off in one event at (L / R) ln(1 + i0 R / (N vf))"""
    L, R, vf, i0 = 1e-3, 10.0, 0.7, 1.0
    out = []
    for N in (2, 8, 24):
        c = P.Circuit()
        c.L('L1', 'a', '0', L, i0=i0)
        prev = '0'
        for k in range(N):
            nxt = 'm%d' % k if k < N - 1 else 'm'
            c.D('D%d' % k, prev, nxt, vf, 0.0, 1e9)
            prev = nxt
        c.R('R1', 'm', 'a', R)
        r = P.Simulator(c, 1e-3, backend=BE).transient(1e-3, nsamp=4)
        t_off = L / R * math.log(1 + i0 * R / (N * vf))
        times = sorted({e['t'] for e in r.events})
        assert len(times) == 1, (N, times)
        assert sum(1 for c_ in r.events[0]['changes'] if c_[0].startswith('D')) == N, r.events[0]
        e = check('N = %d turn-off' % N, times, [t_off], scale=t_off, rtol=1e-9)
        out.append('N %d (%.1e)' % (N, e))
    return 'one event for the whole string: ' + ', '.join(out)


def three_phase_overlap():
    """three-phase ideal-diode bridge, source inductances Ls, constant DC current Id: every commutation overlaps for
    mu with 1 - cos(mu) = 2 w Ls Id / V_LL,peak (both groups, steady periods)"""
    Vll, f, Ls, Id = 100.0, 50.0, 2e-3, 10.0
    w = 2 * math.pi * f
    T = 1 / f
    c = P.Circuit()
    for k, ph in enumerate((0.0, -120.0, 120.0)):
        c.V('V%d' % k, 's%d' % k, '0', P.Sine(Vll / math.sqrt(3), f, phase=ph))
        c.L('L%d' % k, 's%d' % k, 'p%d' % k, Ls)
        c.D('Dt%d' % k, 'p%d' % k, 'P', 0.0, 0.0, INF)
        c.D('Db%d' % k, 'N', 'p%d' % k, 0.0, 0.0, INF)
    c.I('Id', 'P', 'N', Id)
    sim = P.Simulator(c, T, backend=BE)
    r0 = sim.transient(3 * T, nsamp=10)
    r = sim.transient(4 * T, t0=3 * T, x0=r0.x1, key0=r0.final_key, nsamp=10)
    mu = math.acos(1 - 2 * w * Ls * Id / Vll)
    evs = [(e['t'], e['changes']) for e in r.events]
    ons = [t for t, ch in evs if any(c_[2] == 1 for c_ in ch)]
    offs = [t for t, ch in evs if any(c_[2] == 0 for c_ in ch)]
    durs = [min(o for o in offs if o > t) - t for t in ons if any(o > t for o in offs)]
    assert len(ons) == 6 and len(durs) >= 5, evs
    e = check('overlap', durs, [mu / w] * len(durs), scale=mu / w, rtol=1e-9)
    return '6 commutations per period, overlap mu = %.4f rad (%.1e)' % (mu, e)


def clamp_closed_by_switch():
    """a capacitor at 2 V connected by an ideal switch (mid-run) to an ideal clamp of 1 V: the only physical
    continuation is a forward charge impulse through the clamp, a state jump the engine does not take inside a run;
    expected: the SingularConfigError of a required jump at the edge (as for a capacitor loop closed by a switch),
    naming the time.  At t = 0 the same circuit is entered with the forward impulse (C1 at 1 V)."""
    def build(t1, roff):
        c = P.Circuit()
        c.C('C1', 'a', '0', 1e-6, v0=2.0)
        c.R('Ra', 'a', '0', 1e6)
        c.SW('S', 'a', 'b', 0.0, roff, 'g')
        c.D('D', 'b', '0', 1.0, 0.0, roff)
        c.R('Rb', 'b', '0', 1e3)
        return P.Simulator(c, 1e-3, {'g': [(t1, 1e-3)]}, backend=BE)
    r = quiet(build(0.0, 1e6).transient, 1e-3, nsamp=4)
    j = r.info['start_jumps']
    assert j and j[0][0] == 'D', j
    check('jump at the start', [r.state('start')['C1.v']], [1.0], rtol=1e-12)
    for roff in (1e6, INF):
        err = expect_error('clamp closed at 0.5 ms (roff %g)' % roff, (P.SingularConfigError,),
                           build(0.5e-3, roff).transient, 1e-3, nsamp=4)
        assert '0.0005' in str(err), str(err)
    return 'SingularConfigError at the closing edge'


def sliding_comparator():
    """a zero-hysteresis comparator whose bit switches a discharge path that reverses the slope of its own input at
    the threshold (a sliding mode): a Filippov sliding segment from the crossing at 0.5 ms holds v(a) = 0.5 V to the
    end of the run, within 60 s of processor time"""
    c = P.Circuit()
    c.I('I1', '0', 'a', 1e-3)
    c.C('C', 'a', '0', 1e-6)
    c.SW('S', 'a', 'n', 1.0, INF, 'q')
    c.V('Vn', 'n', '0', -1.0)
    c.Comparator('q', 'v(a)', 0.5)
    sim = P.Simulator(c, 1e-3, {}, backend=BE)
    t0 = time.process_time()
    r = sim.transient(2e-3, nsamp=4)
    dt = time.process_time() - t0
    assert dt < 60.0, dt
    sl = [e for e in r.events if e.get('kind') == 'sliding']
    assert len(sl) == 1 and abs(sl[0]['t'] - 0.5e-3) <= 1e-12 and abs(sl[0]['t_end'] - 2e-3) <= 1e-15, sl
    va = r.value('v(a)', 'end')
    assert abs(va - 0.5) <= 1e-12, va
    return 'sliding segment from %.6g s, v(a) %.15g at the end, %.2f s' % (sl[0]['t'], va, dt)


def event_accumulation():
    """relaxation oscillators far faster than the run: RC 1e-9 s (about 4.6e5 cycles per 1 ms period) stops with
    EventDensityError (more than max_events_period), RC 1e-12 s (cycles shorter than the 4 x 1e-12 s instant
    cluster) with ChatteringError; both within 60 s of processor time"""
    out = []
    for RC_, kinds in ((1e-9, (P.EventDensityError,)), (1e-12, (P.ChatteringError, P.EventDensityError))):
        c = P.Circuit()
        c.LogicSource('Lo', 'o', '0', 'qn', 0.0, 1.0)
        c.R('R', 'o', 'x', 1.0)
        c.C('C', 'x', '0', RC_, v0=0.3)
        c.Comparator('q', 'v(x)', 0.5, hysteresis=0.5)
        c.Logic('qn', 'not', ['q'])
        sim = P.Simulator(c, 1e-3, {}, backend=BE)
        t0 = time.process_time()
        err = expect_error('RC %g' % RC_, kinds, sim.transient, 1e-3, nsamp=4)
        dt = time.process_time() - t0
        assert dt < 60.0, dt
        out.append('RC %g: %s after %.1f s' % (RC_, type(err).__name__, dt))
    return '; '.join(out)


def parallel_ideal_diodes():
    """two identical ideal diodes in parallel carry an inductor current: the split is not determined, the trajectory
    is: L i' = -(vf + R i) closed form, the diode currents add up to i_L, the result does not depend on the element
    order"""
    L, R, vf, i0 = 1e-3, 2.0, 0.5, 1.0
    vals = []
    for order in (0, 1):
        c = P.Circuit()
        c.L('L1', 'a', '0', L, i0=i0)
        names = ('D1', 'D2') if order == 0 else ('D2', 'D1')
        for nm in names:
            c.D(nm, '0', 'm', vf, 0.0, INF)
        c.R('R', 'm', 'a', R)
        r = P.Simulator(c, 1e-3, backend=BE).transient(0.2e-3, nsamp=4)
        tau = L / R
        ix = (i0 + vf / R) * math.exp(-0.2e-3 / tau) - vf / R
        check('i_L', [r.value('L1.i', 'end')], [ix], scale=i0)
        check('sum of diode currents', [r.value('D1.i', 'end') + r.value('D2.i', 'end')], [ix], scale=i0)
        vals.append(r.value('L1.i', 'end'))
    assert vals[0] == vals[1], vals
    return 'trajectory exact and order-independent, currents add up'


def reverse_recovery_instant():
    """charge-controlled diode (tau) commutated by an inductor against a reverse source: i_D = a - k t (a = I_F -
    vf / R_p, k = (V_r + vf) / L), q' = i_D - q / tau from the forward charge q0 = tau a; the diode stays on through
    the reverse current until q = 0: t_rr by mpmath, the reverse current at that instant a - k t_rr"""
    I_F, Vr, vf, L, tau, Rp = 2.0, 10.0, 0.7, 10e-6, 1e-6, 1e3
    a = I_F - vf / Rp
    k = (Vr + vf) / L
    c = P.Circuit()
    c.V('Vs', 's', '0', -Vr)
    c.L('L', 's', 'a', L, i0=I_F)
    c.D('D', 'a', '0', vf, 0.0, 1e6, tau=tau, q0=tau * a)
    c.R('Rp', 'a', '0', Rp)
    r = quiet(P.Simulator(c, 10e-6, backend=BE).transient, 5e-6, nsamp=20)
    a_, k_, t_ = mp.mpf(a), mp.mpf(k), mp.mpf(tau)

    def q(t):
        return -k_ * t_ ** 2 * mp.e ** (-t / t_) + t_ * a_ - k_ * t_ * t + k_ * t_ ** 2
    t_rr = float(mp.findroot(q, (a_ / k_, 5 * a_ / k_), solver='anderson'))
    ev = [t for t, s in H.events_of(r, 'D') if s == 0]
    e1 = check('t_rr', ev[:1], [t_rr], scale=t_rr, rtol=1e-9)
    assert a - k * t_rr < 0
    return 'off at q = 0 (t_rr = %.4g us, %.1e), reverse current %.3g A at that instant' % (t_rr * 1e6, e1,
                                                                                           a - k * t_rr)


def charge_capacitor_breakpoints():
    """PWL charge capacitor q(v) (1 uF to 1 V, 3 uF above) charged by 1 mA: the segment change at exactly 1 ms
    (v = 1 V), v(t) piecewise linear; started exactly at the breakpoint (v0 = 1 V) with the current in either
    direction it takes the segment of the current's direction"""
    qv = [(0.0, 0.0), (1.0, 1e-6), (2.0, 4e-6)]
    out = []
    for I0, v0, t_end, v_end in ((1e-3, 0.0, 2e-3, 1.0 + 1e-3 * 1e-3 / 3e-6),
                                 (1e-3, 1.0, 1e-3, 1.0 + 1e-3 * 1e-3 / 3e-6),
                                 (-1e-3, 1.0, 0.5e-3, 0.5)):
        c = P.Circuit()
        c.I('I', '0', 'a', I0)
        c.CQ('Cq', 'a', '0', qv, v0=v0)
        c.R('R', 'a', '0', 1e12)
        r = quiet(P.Simulator(c, 1e-3, backend=BE).transient, t_end, nsamp=8)
        e = check('v end (I %g, v0 %g)' % (I0, v0), [r.value('Cq.v', 'end')], [v_end], scale=2.0, rtol=1e-9)
        ev = [ev_['t'] for ev_ in r.events]
        if v0 == 0.0:
            check('breakpoint instant', ev, [1e-3], scale=1e-3, rtol=1e-9)
        else:
            assert not ev, ev
        out.append('%.1e' % e)
    return 'segment change at 1 ms, starts on the breakpoint both ways: %s' % ', '.join(out)


TESTS = [simultaneous_gate_commutation, edges_at_run_start_and_end, grazing_mid_run, asymptotic_approach_no_chatter,
         diode_string_turn_off, three_phase_overlap, clamp_closed_by_switch, sliding_comparator, event_accumulation,
         parallel_ideal_diodes, reverse_recovery_instant, charge_capacitor_breakpoints]

if __name__ == '__main__':
    H.main(TESTS, KNOWN_DEFECTS)
