"""Clocks, sampled blocks with held registers and the logic network inside the exact engine, on both backends.

References are closed forms: difference equations evaluated in the test, crossing instants of exact carriers,
the closed-form 2 x 2 Jacobian of the sampled PI buck (pwlx.control tests), truth tables and sequences.

  - 1-pole discrete low-pass step (H(z) = (1 - a) / (z - a)), the same filter as z^-1 coefficients, as DiscreteLTI;
    FIR and moving average of a ramp; discrete integrators (forward / backward / Tustin) of a constant;
  - ZOH of an exact sine, UnitDelay(2) of a ramp, quantizer (round) and 3-bit ADC staircase (codes);
  - discrete PID with clamping and tracking anti-windup against the recursion written out in the test;
  - computation delay (outputs written delay after the sampling instant), rate transition between two clocks and
    the orbit of a clock of period 5 T / 2 (nper = 5);
  - sampled PI buck: periodic steady state (sampled output 0.42 V, duty from the closed form) and the exact
    monodromy against the closed-form Jacobian;
  - regular-sampled vs natural-sampled trailing-edge PWM on a sawtooth carrier (turn-off instants);
  - logic gates (truth tables through LogicSource levels), D / JK / T / SR flip-flops, counter, latch, one-shot,
    dead time, transport vs inertial delay, a zero-delay loop refused (LogicLoopError);
  - comparator with hysteresis on a triangle carrier (crossing instants), comparator initialisation at a fresh start;
  - peak-current-mode buck: clock-set / comparator-reset latch in the logic network against the gate + trigger
    realisation (same events, same steady state);
  - digital voltage-mode buck (ADC quantisation, one-sample delay): limit-cycle amplitude against the describing-
    function estimate of the quantizer at the phase crossover of the sampled loop (an estimate: within a factor 2);
  - refusals: schedule or trigger on a bit of the discrete layer, autonomous orbit with clocks;
  - a phase accumulator (Integrator reset by the comparator on its own output, Circuit.Reset): instants and the
    autonomous orbit, with the section on the half-cycle comparator and on the resetting comparator;
  - a fresh start: the comparator levels at x0 are the left limits the clock edge at t0 reads;
  - one instant: a register written over the threshold it sat on, a reversal that an inertial delay ignores;
  - a circuit without network elements (clocks and logic only).

usage: python -B -m tests.core.test_discrete"""
from __future__ import annotations

from tests.support import bars, internals
from tests.support.circuits import pi_buck
from tests.support.numeric import finite_max
import math
import os
import sys

import numpy as np


import pwlsim as P  # noqa: E402

BACKENDS = ('python', 'cpp')


def _only(sim, be):
    st = sim.backend_stats()
    other = 'cpp' if be == 'python' else 'python'
    assert st[other] == 0 and not st['fallback'], (be, st)


def _check(be, what, got, ref, scale=None, rtol=1e-12):
    got, ref = np.asarray(got, float), np.asarray(ref, float)
    sc = np.max(np.abs(ref)) if scale is None else scale
    sc = sc if sc > 0 else 1.0
    err = float(np.max(np.abs(got - ref))) / sc
    assert err <= rtol, (be, what, err, got, ref)
    return err


def _mid(r, expr, Ts, k):
    """values in the middle of the clock intervals k Ts .. (k + 1) Ts (k = 0 .. K-1) from the sample grid"""
    ts, ys = r.samples(expr)
    out = []
    for j in range(k):
        t = (j + 0.5) * Ts
        i = int(np.argmin(np.abs(ts - t)))
        assert abs(ts[i] - t) <= 1e-9 * Ts, (expr, t, ts[i])
        out.append(ys[i])
    return np.array(out)


def _edges(r, bit):
    """[(t, new value)] of the recorded changes of a bit"""
    out = []
    for ev in r.events:
        for name, old, new in ev['changes']:
            if name == 'gate:' + bit:
                out.append((ev['t'], new))
    return out


def _dc(c, name='Vu', value=2.0, node='u'):
    c.V(name, node, '0', value)
    c.R('R' + name, node, '0', 1.0)


# --------------------------------------------------------------------------------------------- sampled blocks
def lowpass_step(be):
    a, Ts, K = 0.8, 1e-4, 12
    c = P.Circuit('lp')
    _dc(c)
    c.Clock('clk', Ts)
    c.DiscreteTF('F', 'v(u)', [1 - a], [1.0, -a], 'clk')
    c.DiscreteTF('G', 'v(u)', [0.0, 1 - a], [1.0, -a], 'clk', variable='z^-1')
    c.DiscreteLTI('L', ['v(u)'], [[a]], [[1.0]], [[1 - a]], [[0.0]], clock='clk')
    sim = P.Simulator(c, Ts, {}, backend=be)
    r = sim.transient(K * Ts, nsamp=8)
    _only(sim, be)
    assert sim.state_kinds == ('H',) * 6, sim.state_kinds
    # difference equation: y[k] = a y[k-1] + (1 - a) u[k-1], ticks at k Ts (k = 0 ..), y = 0 before the first
    y, ref = 0.0, []
    u = 2.0
    yk = []
    for k in range(K):
        yk.append(y)
        y = a * y + (1 - a) * u
    # the output after the tick at k Ts holds y[k] computed from the samples before it
    ref = []
    yy = 0.0
    for k in range(K):
        ref.append(yy)
        yy = a * yy + (1 - a) * u
    ref = np.array(ref)
    e = 0.0
    for blk in ('F', 'G', 'L'):
        e = finite_max(e, _check(be, 'lowpass ' + blk, _mid(r, blk + '.y0', Ts, K), ref, rtol=1e-14))
    print('[PASS] %s: 1-pole discrete low-pass step (z, z^-1 and state-space forms): max rel err %.1e' % (be, e))


def fir_integrators(be):
    Ts, K = 1e-3, 10
    c = P.Circuit('fir')
    c.V('Vr', 'r', '0', P.PWL([0.0, 1.0], [0.0, 1000.0]))       # v = 1000 t: sample k is k
    c.R('Rr', 'r', '0', 1.0)
    _dc(c, 'Vk', 3.0, 'k')
    c.Clock('clk', Ts)
    c.FIR('fir', 'v(r)', 'clk', [0.5, 0.25, 0.25])
    c.MovingAverage('ma', 'v(r)', 'clk', 4)
    for form in ('forward', 'backward', 'tustin'):
        num, den = P.integrator_tf(form, Ts)
        c.DiscreteTF('i' + form[0], 'v(k)', num, den, 'clk')
        num, den = P.differentiator_tf(form, Ts)
        c.DiscreteTF('d' + form[0], 'v(r)', num, den, 'clk')
    sim = P.Simulator(c, Ts, {}, backend=be)
    r = sim.transient(K * Ts, nsamp=4)
    _only(sim, be)
    u = np.arange(K, dtype=float)
    up = lambda j: u[j] if j >= 0 else 0.0
    fir = [0.5 * up(k) + 0.25 * up(k - 1) + 0.25 * up(k - 2) for k in range(K)]
    ma = [sum(up(k - j) for j in range(4)) / 4.0 for k in range(K)]
    e = _check(be, 'fir', _mid(r, 'fir.y0', Ts, K), fir, rtol=1e-14)
    e = finite_max(e, _check(be, 'moving average', _mid(r, 'ma.y0', Ts, K), ma, rtol=1e-14))
    k = np.arange(K, dtype=float)
    e = finite_max(e, _check(be, 'forward', _mid(r, 'if.y0', Ts, K), 3.0 * Ts * k, scale=3 * Ts * K,
                      rtol=1e-14))
    e = finite_max(e, _check(be, 'backward', _mid(r, 'ib.y0', Ts, K), 3.0 * Ts * (k + 1), scale=3 * Ts * K, rtol=1e-14))
    e = finite_max(e, _check(be, 'tustin', _mid(r, 'it.y0', Ts, K), 3.0 * Ts * (k + 0.5), scale=3 * Ts * K, rtol=1e-14))
    # differentiators of the ramp u_k = k (slope 1 / Ts): backward (u_k - u_k-1) / Ts, forward one sample later,
    # Tustin y_k = 2 (u_k - u_k-1) / Ts - y_k-1
    bd = np.array([(up(j) - up(j - 1)) / Ts for j in range(K)])
    fd = np.array([(up(j - 1) - up(j - 2)) / Ts for j in range(K)])
    td, y = [], 0.0
    for j in range(K):
        y = 2.0 * (up(j) - up(j - 1)) / Ts - y
        td.append(y)
    e = finite_max(e, _check(be, 'backward difference', _mid(r, 'db.y0', Ts, K), bd, rtol=1e-12))
    e = finite_max(e, _check(be, 'forward difference', _mid(r, 'df.y0', Ts, K), fd, rtol=1e-12))
    e = finite_max(e, _check(be, 'tustin difference', _mid(r, 'dt.y0', Ts, K), td, rtol=1e-12))
    print('[PASS] %s: FIR, moving average of a ramp, forward / backward / Tustin integrators and differentiators: '
          'max rel err %.1e' % (be, e))


def zoh_delay_quantizer(be):
    Ts, K, A, f = 1e-4, 16, 2.0, 1.3e3
    c = P.Circuit('zoh')
    c.V('Vs', 's', '0', P.Sine(A, f))
    c.R('Rs', 's', '0', 1.0)
    c.V('Vr', 'r', '0', P.PWL([0.0, 1.0], [0.5, 1e4 + 0.5]))        # k + 0.5 at tick k
    c.R('Rr', 'r', '0', 1.0)
    c.Clock('clk', Ts)
    c.ZOH('h', 'v(s)', 'clk')
    c.UnitDelay('d', 'v(r)', 'clk', k=2)
    c.Quantizer('q', 'v(s)', 'clk', 0.5)
    c.ADC('adc', 'v(r)', 'clk', 3, 0.0, 8.0)
    sim = P.Simulator(c, Ts, {}, backend=be)
    r = sim.transient(K * Ts, nsamp=4)
    _only(sim, be)
    k = np.arange(K, dtype=float)
    s = A * np.sin(2 * math.pi * f * k * Ts)
    e = _check(be, 'zoh', _mid(r, 'h.y0', Ts, K), s, scale=A, rtol=1e-13)
    e = finite_max(e, _check(be, 'unit delay', _mid(r, 'd.y0', Ts, K), np.where(k >= 2, k - 1.5, 0.0), rtol=1e-12))
    e = finite_max(e, _check(be, 'quantizer', _mid(r, 'q.y0', Ts, K), 0.5 * np.floor(s / 0.5 + 0.5), rtol=0.0))
    e = finite_max(e, _check(be, 'adc', _mid(r, 'adc.y0', Ts, K), np.minimum(k, 7), rtol=0.0))
    print('[PASS] %s: ZOH of a sine, UnitDelay(2), quantizer, 3-bit ADC staircase: max rel err %.1e' % (be, e))


def _pid_ref(e_seq, kp, ki, kd, ts, lo, hi, aw, kt):
    I, ep, out = 0.0, 0.0, []
    for e in e_seq:
        inc = ki * ts * e
        v = kp * e + I + inc + kd * (e - ep) / ts
        y = min(max(v, lo), hi)
        if aw == 'clamp' and y != v and (v - y) * inc > 0:
            In = I
        elif aw == 'track' and y != v:
            In = I + inc + kt * ts * (y - v)
        else:
            In = I + inc
        out.append(y)
        I, ep = In, e
    return np.array(out)


def pid_antiwindup(be):
    Ts, K = 1e-3, 30
    c = P.Circuit('pid')
    # error: a pulse of +2 for 12 ticks, then -1.5 (drives into both limits)
    c.V('Ve', 'e', '0', P.PWL([0.0, 11.5e-3, 11.5e-3 + 1e-12, 1.0], [2.0, 2.0, -1.5, -1.5]))
    c.R('Re', 'e', '0', 1.0)
    c.Clock('clk', Ts)
    kw = dict(ts=Ts, kp=0.3, ki=40.0, kd=1e-4, lower=-0.5, upper=1.0)
    c.DiscretePID('pc', 'v(e)', 'clk', antiwindup='clamp', **kw)
    c.DiscretePID('pt', 'v(e)', 'clk', antiwindup='track', kt=200.0, **kw)
    c.DiscretePID('pn', 'v(e)', 'clk', antiwindup='none', **kw)
    sim = P.Simulator(c, Ts, {}, backend=be)
    r = sim.transient(K * Ts, nsamp=4)
    _only(sim, be)
    e_seq = [2.0 if k * Ts < 11.5e-3 else -1.5 for k in range(K)]
    e = 0.0
    for nm, aw in (('pc', 'clamp'), ('pt', 'track'), ('pn', 'none')):
        ref = _pid_ref(e_seq, 0.3, 40.0, 1e-4, Ts, -0.5, 1.0, aw, 200.0)
        e = finite_max(e, _check(be, 'pid ' + aw, _mid(r, nm + '.y0', Ts, K), ref, rtol=1e-13))
    print('[PASS] %s: discrete PID with clamping / tracking / no anti-windup against its recursion: max rel err %.1e'
          % (be, e))


def delay_and_rates(be):
    Ts, K, d = 1e-4, 8, 0.3e-4
    c = P.Circuit('rate')
    c.V('Vr', 'r', '0', P.PWL([0.0, 1.0], [0.0, 1e4]))
    c.R('Rr', 'r', '0', 1.0)
    c.Clock('c1', Ts)
    c.Clock('c2', 2.5 * Ts, offset=0.5 * Ts)
    c.ZOH('z1', 'v(r)', 'c1', delay=d)
    c.ZOH('z2', 'z1.y0', 'c2')
    sim = P.Simulator(c, Ts, {}, backend=be)
    r = sim.transient(K * Ts, nsamp=7)
    _only(sim, be)
    # z1 sampled at k Ts, visible from k Ts + d (the sample grid Ts / 7 avoids the event instants)
    ts, ys = r.samples('z1.y0')
    ref = np.where(ts < d, 0.0, np.floor((ts - d) / Ts))
    e = _check(be, 'computation delay', ys, ref, rtol=1e-12, scale=K)
    # z2 samples z1 at 0.5 Ts + 2.5 j Ts (left limit): z1 = floor((t - d) / Ts) there
    ts2, ys2 = r.samples('z2.y0')
    ref2 = []
    for t in ts2:
        j = math.floor((t - 0.5 * Ts) / (2.5 * Ts))
        ref2.append(0.0 if j < 0 else max(0.0, math.floor((0.5 * Ts + 2.5 * j * Ts - d) / Ts)))
    e = finite_max(e, _check(be, 'rate transition', ys2, ref2, rtol=1e-12, scale=K))
    print('[PASS] %s: computation delay (ZOH written 0.3 Ts after the tick), rate transition between clocks: '
          'max rel err %.1e' % (be, e))


def both_edges_delay(be):
    """a hold on both edges of a clock of any duty shows each sample of a ramp its delay later, also with several
    samples in flight"""
    Ts, worst = 4e-6, 0.0
    for duty in (0.5, 0.3, 0.85):
        for d in (0.1, 0.25, 0.5, 0.75, 1.0, 1.35, 2.6):
            c = P.Circuit()
            c.V('V', 's', '0', P.PWL([0, 100 * Ts], [0.0, 100.0]))
            c.Clock('ck', Ts, duty=duty)
            c.ZOH('z', 'v(s)', 'ck', edge='both', y0=-1.0, delay=d * Ts)
            t, y = P.Simulator(c, Ts, {}, backend=be).transient(5 * Ts, nsamp=37).samples('z.y0')
            edges = np.array(sorted([k for k in range(5)] + [k + duty for k in range(5)]))
            for tk, yk in zip(t / Ts, y):
                if np.min(np.abs(tk - d - edges)) < 1e-6:
                    continue                                      # on an output edge
                k = int(np.searchsorted(edges, tk - d)) - 1
                worst = max(worst, abs(yk - (edges[k] if k >= 0 else -1.0)))
    e = _check(be, 'hold on both edges with a delay', worst, 0.0, scale=5.0)
    print('[PASS] %s: hold on both edges of a clock, 3 duties and 7 delays of 0.1 to 2.6 periods: max rel err %.1e' % (be, e))


def event_driven_sampling(be):
    """a ZOH clocked by a comparator bit: C1 charges from v1(0) through R1 to 1 V, the comparator rises at
    v(c1) = 0.5 (tau = tau1 ln((1 - v1(0)) / 0.5)) and samples C2 decaying from v2(0): h = v2(0) e^(-tau / tau2).
    Exact Jacobian of the register at the end of the run: dh / dv1(0) = h tau1 / (tau2 (1 - v1(0))),
    dh / dv2(0) = e^(-tau / tau2) (the reset-map saltation with the crossing's time gradient)"""
    t1_, t2_, v10, v20 = 1e-3, 0.5e-3, 0.1, 1.0
    c = P.Circuit('evs')
    c.V('V1', 'a', '0', 1.0)
    c.R('R1', 'a', 'c1', 1.0)
    c.C('C1', 'c1', '0', t1_)
    c.R('R2', 'c2', '0', 1.0)
    c.C('C2', 'c2', '0', t2_)
    c.Comparator('cmp', 'v(c1)', 0.5)
    c.ZOH('h', 'v(c2)', 'cmp')
    sim = P.Simulator(c, 2e-3, {}, backend=be)
    names = sim.net.x_names
    x0 = np.zeros(len(names))
    x0[names.index('C1.v')], x0[names.index('C2.v')] = v10, v20
    o = sim.replay(x0, 0.0, 2e-3, jac=True, gv0=internals.gate_vector(sim, {'cmp': 0}))
    _only(sim, be)
    assert not o['jac_bad']
    tau = t1_ * math.log((1 - v10) / 0.5)
    h = v20 * math.exp(-tau / t2_)
    ih = names.index('h.y0')
    e = _check(be, 'sampled value', [o['x'][ih]], [h], rtol=1e-9)        # event location: bisect_rtol
    ref = [h * t1_ / (t2_ * (1 - v10)), math.exp(-tau / t2_)]
    e = finite_max(e, _check(be, 'event-driven jacobian', [o['Jz'][ih, names.index('C1.v')], o['Jz'][ih, names.index('C2.v')]],
                      ref, rtol=1e-9))
    print('[PASS] %s: ZOH clocked by a comparator bit: sampled value and its exact Jacobian through the crossing '
          '(err %.1e)' % (be, e))


def sampled_before_the_switch(be):
    """a block reads the left limit of its clock edge.  The current of a switch rises with 1 A/s; at 0.5 A a comparator opens the
    switch through a latch and clocks a ZOH of its current, itself or by the output of the latch: 0.5 A, not the 0 A after the
    opening.  A trigger opens a switch and an action due 0.7 time tolerances later, the same instant, clocks a ZOH of the node
    behind it: the 1 V before; where a run ends between the two they are the first instant of the next one"""
    for clock, edge in (('pk', 'rise'), ('on', 'fall')):
        c = P.Circuit('hold')
        c.V('v', 'in', '0', 1.0)
        c.SW('s', 'in', 'x', 0.0, math.inf, 'on')
        c.L('l', 'x', '0', 1.0)
        c.D('d', '0', 'x', 0.0, 0.0, math.inf)
        c.Comparator('pk', 's.i', 0.5)
        c.Latch('on', 'never', 'pk', init=1)
        c.ZOH('h', 's.i', clock, edge=edge)
        sim = P.Simulator(c, 1.0, {'never': 0}, backend=be)
        r = sim.transient(0.9)
        _only(sim, be)
        _check(be, 'current held at the opening', [r.x1[sim.net.x_names.index('h.y0')]], [0.5], rtol=1e-9)
    c = P.Circuit('hold at an end')
    c.V('ramp', 'r', '0', P.PWL([0.0, 1.0], [0.0, 1.0]))
    c.R('rr', 'r', '0', 1.0)
    c.V('v', 'a', '0', 1.0)
    c.SW('s', 'a', 'b', 0.0, math.inf, 'g')
    c.R('rb', 'b', '0', 1.0)
    c.ZOH('h', 'v(b)', 'ck')
    sim = P.Simulator(c, 1.0, {'g': 1, 'ck': 0}, backend=be)
    sim.add_trigger('off', 'v(r)', 'g', 0, const=-0.5)
    tol = sim.timing.tolerance
    for end in (0.5 + 0.2 * tol, 0.6):
        r = sim.transient(end, pending0=[(0.5 + 0.7 * tol, 'ck', 1)])
        if end < 0.6:
            assert r.x1[sim.net.x_names.index('h.y0')] == 0.0 and r.final_gv[0] == 1, (be, r.end_state)
            r = sim.transient(0.6, start=r.end_state)
        _check(be, 'node held at the opening', [r.x1[sim.net.x_names.index('h.y0')]], [1.0], rtol=1e-12)
    print('[PASS] %s: a sampled block reads the network before the change that clocks it is answered' % be)


def clock_orbit(be):
    """a clock of period 5 T / 2 makes the orbit 5 T (nper = 5); ZOH of a sine into an RC: periodic orbit"""
    T = 1e-4
    c = P.Circuit('orbit')
    c.V('Vs', 's', '0', P.Sine(1.0, 1.0 / (5 * T)))
    c.R('Rs', 's', '0', 1.0)
    c.Clock('ck', 2.5 * T)
    c.ZOH('h', 'v(s)', 'ck')
    c.E('E1', 'x', '0', 'h.y0')
    c.R('R1', 'x', 'o', 1.0)
    c.C('C1', 'o', '0', 1e-4)
    sim = P.Simulator(c, T, {}, backend=be)
    op = sim.steady_state(tol=1e-12)
    _only(sim, be)
    assert op.info['nper'] == 5 and abs(op.info['orbit_period'] - 5 * T) <= 1e-18, op.info
    # two samples per orbit: sin(0) = 0 and sin(pi) = 0: the ZOH output stays 0, the RC settles at 0
    tau = 1e-4
    _check(be, 'orbit', [op.avg('C1.v')], [0.0], scale=1.0, rtol=1e-12)
    print('[PASS] %s: clock of period 5 T / 2 -> orbit nper = 5 (info %s)' % (be, op.info['source_ratios']))


def sampled_pi_buck(be):
    """the clocked PI of pwlx/control/LOGIC.md: sampled output 0.42 V at the fixed point, duty
    d = 1 + tau / T ln(a + (1 - a) r), Jacobian [[a - b (kp + ki T), b], [-ki T, 1]] (b = T / tau e^-(1-d)T/tau)"""
    t, tau, ref, kp, ki = 0.1, 0.4, 0.42, 0.7, 1.6
    sim = P.Simulator(pi_buck(t, tau, ref, kp, ki), t, {}, backend=be)
    op = sim.steady_state(tol=1e-11)
    _only(sim, be)
    a = math.exp(-t / tau)
    d = 1 + tau / t * math.log(a + (1 - a) * ref)
    b = t / tau * math.exp(-(1 - d) * t / tau)
    jac = np.array([[a - b * (kp + ki * t), b], [-ki * t, 1]])
    names = sim.net.x_names
    st = op.info['origin_state']
    x = np.array(st['x0'])
    _check(be, 'pi orbit', [x[names.index('C.v')], x[names.index('pi.x0')]], [ref, d], rtol=1e-10)
    _check(be, 'pi average', [op.avg('C.v')], [d], rtol=1e-10)
    o = sim.replay(x, 0.0, t, key0=st['key0'], jac=True, gv0=internals.gate_vector(sim, st['gv0']),
                   pending0=sim.pending_actions(st['pending0']), suppress0=sim.suppressed_guards(st['suppress0']))
    assert not o['jac_bad']
    iv, iI = names.index('C.v'), names.index('pi.x0')
    e = _check(be, 'pi jacobian', o['Jz'][np.ix_([iv, iI], [iv, iI])], jac, rtol=1e-9)
    print('[PASS] %s: sampled PI buck: orbit 0.42 V / d = %.10f, exact monodromy vs closed form (err %.1e)'
          % (be, d, e))
    return op, o['Jz'][np.ix_([iv, iI], [iv, iI])]


def sampled_pi_tight(be):
    """the sampled PI buck at tol 1e-13 (event times to 1e-14): the registers (the previous error sample near 0,
    computed by cancellation) are judged by the rounding bound of their own map, not by tol x the signal scale, so
    the solve converges; the orbit as at 1e-11"""
    t, tau, ref, kp, ki = 0.1, 0.4, 0.42, 0.7, 1.6
    sim = P.Simulator(pi_buck(t, tau, ref, kp, ki), t, {}, backend=be)
    sim.bisect_rtol = 1e-14
    op = sim.steady_state(tol=1e-13)
    names = sim.net.x_names
    x = np.array(op.info['origin_state']['x0'])
    d = 1 + tau / t * math.log(math.exp(-t / tau) + (1 - math.exp(-t / tau)) * ref)
    e = _check(be, 'pi orbit at tol 1e-13', [x[names.index('C.v')], x[names.index('pi.x0')]], [ref, d], rtol=1e-12)
    print('[PASS] %s: sampled PI buck at tol 1e-13: registers within their map rounding (err %.1e)' % (be, e))


def sampled_pi_event_tolerance(be):
    """steady_state locates its events at least as finely as its tol: the sampled PI buck at tol 1e-12 converges
    with the default bisect_rtol 1e-10 (the solve uses 1e-12; at 1e-10 the period residual of C.v stays at the
    event-location noise, |F| ~ 9e-13) and with bisect_rtol 1e-14 (used as set), both on the closed-form orbit; the
    attribute is the caller's again after the solve.  A tol below the rounding unit is a ConvergenceError of the
    convergence test, not a refusal."""
    t, tau, ref, kp, ki = 0.1, 0.4, 0.42, 0.7, 1.6
    d = 1 + tau / t * math.log(math.exp(-t / tau) + (1 - math.exp(-t / tau)) * ref)
    e = 0.0
    for br, used in ((None, 1e-12), (1e-14, 1e-14)):
        sim = P.Simulator(pi_buck(t, tau, ref, kp, ki), t, {}, backend=be)
        if br is not None:
            sim.bisect_rtol = br
        op = sim.steady_state(tol=1e-12)
        _only(sim, be)
        assert op.info['bisect_rtol'] == used, (be, br, op.info['bisect_rtol'])
        assert sim.bisect_rtol == (1e-10 if br is None else br), (be, sim.bisect_rtol)
        assert op.info['residual'] <= 1e-12, (be, br, op.info['residual'])
        names = sim.net.x_names
        x = np.array(op.info['origin_state']['x0'])
        e = finite_max(e, _check(be, 'pi orbit at tol 1e-12, bisect_rtol %s' % br,
                          [x[names.index('C.v')], x[names.index('pi.x0')]], [ref, d], rtol=1e-11))
    # a tol below the rounding unit: the events are located to eps, the convergence test reports the solve
    sim = P.Simulator(pi_buck(t, tau, ref, kp, ki), t, {}, backend=be)
    try:
        sim.steady_state(tol=1e-300, max_iter=2, max_transient=0)
    except P.ConvergenceError:
        pass
    else:
        raise AssertionError('%s: tol 1e-300 reported converged' % be)
    assert sim.bisect_rtol == 1e-10, (be, sim.bisect_rtol)
    print('[PASS] %s: sampled PI buck at tol 1e-12 with bisect_rtol 1e-10 (used 1e-12) and 1e-14; tol 1e-300 not '
          'converged (err %.1e)' % (be, e))


def pwm_sampling(be):
    """trailing-edge PWM on a sawtooth 0 -> 1 (period T): natural sampling turns off where the command
    m(t) = m0 + m1 sin(w t) meets the carrier; regular sampling where the carrier meets m(k T)"""
    T, K, m0, m1, f = 1e-4, 6, 0.5, 0.3, 1.7e3
    c = P.Circuit('pwm')
    c.V('Vm', 'm', '0', P.Sine(m1, f, offset=m0))
    c.R('Rm', 'm', '0', 1.0)
    c.Carrier('car', P.Sawtooth(0.0, 1.0, T))
    c.Clock('clk', T, duty=0.01)
    c.ZOH('mz', 'v(m)', 'clk')
    c.Comparator('nat', 'v(m)', 'car')
    c.Comparator('reg', 'mz.y0', 'car')
    sim = P.Simulator(c, T, {}, backend=be)
    r = sim.transient(K * T, nsamp=4)
    _only(sim, be)
    w = 2 * math.pi * f
    off_reg = [tt for tt, v in _edges(r, 'reg') if v == 0]
    ref_reg = [k * T + T * (m0 + m1 * math.sin(w * k * T)) for k in range(K)]
    e = _check(be, 'regular', off_reg, ref_reg, scale=T, rtol=2e-10)      # event location: bisect_rtol
    off_nat = [tt for tt, v in _edges(r, 'nat') if v == 0]
    res = [m0 + m1 * math.sin(w * tt) - (tt / T - math.floor(tt / T + 1e-9)) for tt in off_nat]
    assert len(off_nat) == K
    e = finite_max(e, _check(be, 'natural', res, np.zeros(K), scale=1.0, rtol=1e-9))
    # natural sampling: the baseband fundamental of the PWM bit is exactly the command's (Black); 17 command periods
    # = 100 carrier periods
    c.LogicSource('Ln', 'pn', '0', 'nat', 0.0, 1.0)
    c.R('Rn', 'pn', '0', 1.0)
    c.LogicSource('Lr', 'pr', '0', 'reg', 0.0, 1.0)
    c.R('Rr2', 'pr', '0', 1.0)
    sim = P.Simulator(c, T, {}, backend=be)
    r = sim.transient(100 * T, nsamp=4)
    amp_n = 2 * abs(r.fourier('Rn.v', 17)[17])           # the span is 17 command periods
    amp_r = 2 * abs(r.fourier('Rr2.v', 17)[17])
    e = finite_max(e, _check(be, 'natural baseband', [amp_n], [m1], rtol=1e-9))
    assert abs(amp_r - m1) > 1e-4, (be, amp_r)
    # double-update regular sampling on a symmetric triangle: samples at the valley and the peak (clock T / 2), the
    # bit is high while the triangle is below the held command: edges at -1 + 2 (t / (T/2)) = m_k
    c2 = P.Circuit('pwm2')
    c2.V('Vm', 'm', '0', P.Sine(m1, f, offset=m0))
    c2.R('Rm', 'm', '0', 1.0)
    c2.Carrier('tri', P.Triangle(0.0, 1.0, T))
    c2.Clock('ck2', T / 2, duty=0.01)
    c2.ZOH('mz', 'v(m)', 'ck2')
    c2.Comparator('q', 'mz.y0', 'tri')
    sim2 = P.Simulator(c2, T, {}, backend=be)
    r2 = sim2.transient(K * T, nsamp=4)
    _only(sim2, be)
    ref = []
    for k in range(K):
        mv = m0 + m1 * math.sin(w * k * T)
        mp = m0 + m1 * math.sin(w * (k + 0.5) * T)
        ref += [(k * T + mv * T / 2, 0), ((k + 1) * T - mp * T / 2, 1)]
    got = _edges(r2, 'q')
    assert [v for _, v in got] == [v for _, v in ref], (be, got)
    e = finite_max(e, _check(be, 'double update', [t_ for t_, _ in got], [t_ for t_, _ in ref], scale=T, rtol=2e-10))
    print('[PASS] %s: regular- (single / double update) vs natural-sampled PWM: edge instants, natural baseband '
          'fundamental = command (regular %.6f vs %.6f) (err %.1e)' % (be, amp_r, m1, e))


# --------------------------------------------------------------------------------------------- logic
def _levels(c, bits):
    for b in bits:
        c.LogicSource('L' + b, 'n' + b, '0', b, 0.0, 1.0)
        c.R('R' + b, 'n' + b, '0', 1.0)


def logic_gates(be):
    """a (period T) and b (period 2 T) cover the four input combinations in 2 T; the mean of each LogicSource
    level over 2 T is the fraction of the combinations where the gate is 1 (truth table / 4)"""
    T = 1e-4
    c = P.Circuit('gates')
    c.Clock('a', T)
    c.Clock('b', 2 * T)
    tables = {'and': [0, 0, 0, 1], 'or': [0, 1, 1, 1], 'nand': [1, 1, 1, 0], 'nor': [1, 0, 0, 0],
              'xor': [0, 1, 1, 0], 'xnor': [1, 0, 0, 1]}
    for op in tables:
        c.Logic('g' + op, op, ['a', 'b'])
    c.Logic('gnot', 'not', ['a'])
    c.Logic('gbuf', 'buf', ['b'])
    c.Logic('gmux', 'mux', ['a', 'b', 'gnot'])            # a = 0: b, a = 1: not a = 0
    c.Logic('glut', 'lut', ['a', 'b'], table=[0, 1, 1, 1])
    bits = ['g' + op for op in tables] + ['gnot', 'gbuf', 'gmux', 'glut']
    _levels(c, bits)
    sim = P.Simulator(c, T, {}, backend=be)
    r = sim.transient(2 * T, nsamp=40)
    _only(sim, be)
    for op, tab in tables.items():
        _check(be, op, [r.avg('Rg%s.v' % op)], [sum(tab) / 4.0], scale=1.0, rtol=1e-12)
    _check(be, 'not', [r.avg('Rgnot.v')], [0.5], scale=1.0, rtol=1e-12)
    _check(be, 'buf', [r.avg('Rgbuf.v')], [0.5], scale=1.0, rtol=1e-12)
    _check(be, 'mux', [r.avg('Rgmux.v')], [0.25], scale=1.0, rtol=1e-12)
    _check(be, 'lut', [r.avg('Rglut.v')], [0.75], scale=1.0, rtol=1e-12)
    print('[PASS] %s: logic gates and, or, nand, nor, xor, xnor, not, buf, mux, lut (truth tables)' % be)


def _sample(r, expr, t):
    ts, ys = r.samples(expr)
    i = int(np.argmin(np.abs(ts - t)))
    assert abs(ts[i] - t) <= 1e-9 * finite_max(abs(t), 1e-12), (expr, t, ts[i])
    return ys[i]


def sequential(be):
    """flip-flops clocked at k T (the edge at t0 acts at the start): after tick k (k = 0, 1, ..)"""
    T, K = 1e-4, 10
    c = P.Circuit('seq')
    c.Clock('ck', T)
    c.Logic('qbn', 'not', ['qd'])
    c.FlipFlop('qd', 'd', 'ck', d='qbn')                     # divide by 2
    c.Logic('one', 'or', ['ck', 'qbn', 'qd'])               # constant 1
    c.FlipFlop('qjk', 'jk', 'ck', j='one', k='one')         # toggle
    c.FlipFlop('qt', 't', 'ck', t='qd')                     # toggles when qd was 1: divide by 4
    c.FlipFlop('qsr', 'sr', 'ck', s='qbn', r='qd')
    c.Counter('cnt', 'ck', 3, modulus=5)
    c.Latch('lat', 'cnt.b2', 'cnt.b0')
    c.FlipFlop('qs', 'd', 'ck', d='qd', set='cnt.b2', reset='cnt.b1')   # asynchronous levels dominate the data
    bits = ['qd', 'qjk', 'qt', 'qsr', 'cnt.b0', 'cnt.b1', 'cnt.b2', 'lat', 'qs']
    _levels(c, bits)
    sim = P.Simulator(c, T, {}, backend=be)
    r = sim.transient(K * T, nsamp=4)
    _only(sim, be)
    got = {b: [int(round(_sample(r, 'R%s.v' % b, (k + 0.5) * T))) for k in range(K)] for b in bits}
    qd = [(k + 1) % 2 for k in range(K)]
    qt, q = [], 0
    prev_qd = 0
    for k in range(K):
        q ^= prev_qd
        qt.append(q)
        prev_qd = qd[k]
    cnt = [(k + 1) % 5 for k in range(K)]
    lat, l = [], 0
    for cv in cnt:
        s_, r_ = (cv >> 2) & 1, cv & 1
        l = 0 if r_ else (1 if s_ else l)
        lat.append(l)
    qs, q = [], 0
    for k in range(K):
        cv = cnt[k]
        if (cv >> 1) & 1:
            q = 0                     # reset level
        elif (cv >> 2) & 1:
            q = 1                     # set level
        else:
            q = qd[k - 1] if k > 0 else 0      # D sampled at the left limit of the edge
        qs.append(q)
    ref = dict(qd=qd, qjk=qd, qt=qt, qsr=qd, lat=lat, qs=qs)
    for j in range(3):
        ref['cnt.b%d' % j] = [(cv >> j) & 1 for cv in cnt]
    for b in bits:
        assert got[b] == ref[b], (be, b, got[b], ref[b])
    print('[PASS] %s: D (divide by 2), JK toggle, T (divide by 4), SR flip-flops, set / reset levels, counter mod 5, '
          'SR latch' % be)


def timing_nodes(be):
    T = 1e-4
    c = P.Circuit('tim')
    c.Clock('ck', T, duty=0.5)
    c.OneShot('os', 'ck', 0.2 * T)
    c.DeadTime('dt', 'ck', 0.1 * T)
    c.Clock('fast', T, offset=0.3 * T, duty=0.05)          # 0.05 T pulses
    c.Logic('tr', 'buf', ['fast'], delay=0.1 * T)          # transport: reproduced
    c.Logic('in', 'buf', ['fast'], delay=0.1 * T, inertial=True)   # inertial: absorbed (pulse < delay)
    _levels(c, ['os', 'dt.hi', 'dt.lo', 'tr', 'in'])
    sim = P.Simulator(c, T, {}, backend=be)
    r = sim.transient(3 * T, nsamp=4)
    _only(sim, be)
    e1 = [(round(tt / T, 9), v) for tt, v in _edges(r, 'os')]
    assert e1[:4] == [(0.2, 0), (1.0, 1), (1.2, 0), (2.0, 1)] or e1[:4] == [(1.0, 1), (1.2, 0), (2.0, 1), (2.2, 0)], \
        (be, e1)
    hi = [(round(tt / T, 9), v) for tt, v in _edges(r, 'dt.hi')]
    lo = [(round(tt / T, 9), v) for tt, v in _edges(r, 'dt.lo')]
    assert (0.5, 0) in hi and (1.1, 1) in hi and (0.6, 1) in lo and (1.0, 0) in lo, (be, hi, lo)
    tr = [(round(tt / T, 9), v) for tt, v in _edges(r, 'tr')]
    assert tr[:2] == [(0.4, 1), (0.45, 0)], (be, tr)
    assert _edges(r, 'in') == [], (be, _edges(r, 'in'))
    print('[PASS] %s: one-shot width, dead time (complementary outputs), transport vs inertial delay' % be)


def logic_loop(be):
    c = P.Circuit('loop')
    c.Clock('ck', 1e-4)
    c.Logic('x', 'and', ['ck', 'y'])
    c.Logic('y', 'not', ['x'])
    try:
        P.Simulator(c, 1e-4, {}, backend=be)
    except P.LogicLoopError as e:
        assert set(e.nodes) >= {'x', 'y'}, e.nodes
    else:
        raise AssertionError('zero-delay loop accepted')
    c2 = P.Circuit('loop2')
    c2.Clock('ck', 1e-4)
    c2.Logic('x', 'and', ['ck', 'y'])
    c2.Logic('y', 'not', ['x'], delay=1e-6)                 # a delay breaks the loop: a ring oscillator
    _levels(c2, ['y'])
    sim = P.Simulator(c2, 1e-4, {}, backend=be)
    r = sim.transient(1e-4, nsamp=4)
    _only(sim, be)
    ys = [round(tt * 1e6, 6) for tt, v in _edges(r, 'y')]
    assert ys[:4] == [1.0, 2.0, 3.0, 4.0], (be, ys[:6])
    print('[PASS] %s: zero-delay logic loop refused (LogicLoopError), a delayed loop oscillates (1 us steps)' % be)


def comparator_hysteresis(be):
    T, h, v0 = 1e-4, 0.2, 0.3
    c = P.Circuit('cmp')
    c.Carrier('tri', P.Triangle(-1.0, 1.0, T))
    c.V('Vr', 'r', '0', v0)
    c.R('Rr', 'r', '0', 1.0)
    c.Comparator('q', 'tri', 'v(r)', hysteresis=h)
    sim = P.Simulator(c, T, {}, backend=be)
    r = sim.transient(2 * T, nsamp=4)
    _only(sim, be)
    # triangle -1 -> 1 on [0, T/2), 1 -> -1 on [T/2, T): rises through v0 + h/2, falls through v0 - h/2
    up = (v0 + h / 2 + 1) / 2 * (T / 2)
    dn = T / 2 + (1 - (v0 - h / 2)) / 2 * (T / 2)
    ref = [(up, 1), (dn, 0), (T + up, 1), (T + dn, 0)]
    got = _edges(r, 'q')
    assert [v for _, v in got] == [1, 0, 1, 0], (be, got)
    e = _check(be, 'comparator', [tt for tt, _ in got], [tt for tt, _ in ref], scale=T, rtol=2e-10)
    # fresh start: the comparator reads its input (carrier above the reference at t = 0 with a phase shift)
    c2 = P.Circuit('cmp0')
    c2.Carrier('tri', P.Triangle(-1.0, 1.0, T))
    c2.V('Vr', 'r', '0', v0)
    c2.R('Rr', 'r', '0', 1.0)
    c2.Comparator('q', 'v(r)', 'tri', hysteresis=h)        # v0 - tri = 1.3 at t = 0: starts high
    sim2 = P.Simulator(c2, T, {}, backend=be)
    r2 = sim2.transient(0.5 * T, nsamp=4)
    first = _edges(r2, 'q')
    t_fall = (v0 + h / 2 + 1) / 2 * (T / 2)
    assert len(first) == 1 and first[0][1] == 0 and abs(first[0][0] - t_fall) <= 2e-10 * T, (be, first)
    print('[PASS] %s: comparator with hysteresis on a triangle (crossings err %.1e), fresh-start level' % (be, e))


def logic_source_rc(be):
    """a clock bit drives a LogicSource (0 / 5 V behind 1 Ohm) into R C: periodic orbit, mean = 5 V x duty x
    R_L / (R_L + rout)"""
    T, duty = 1e-4, 0.3
    c = P.Circuit('ls')
    c.Clock('ck', T, duty=duty)
    c.LogicSource('L1', 'a', '0', 'ck', 0.0, 5.0, rout=1.0)
    c.R('R1', 'a', 'b', 9.0)
    c.C('C1', 'b', '0', 1e-5)
    c.R('RL', 'b', '0', 10.0)
    sim = P.Simulator(c, T, {}, backend=be)
    op = sim.steady_state(tol=1e-12)
    _only(sim, be)
    _check(be, 'logic source', [op.avg('C1.v')], [5.0 * duty * 10.0 / 20.0], rtol=1e-10)
    print('[PASS] %s: LogicSource level drives an RC: mean output 5 V x duty x divider' % be)


def pcm_latch(be):
    T = 1e-5
    c = P.Circuit('pcm')
    c.V('Vin', 'in', '0', 12.0)
    c.SW('S1', 'in', 'sw', 1e-3, 1e7, 'q')
    c.D('D1', '0', 'sw', 0.0, 1e-3, 1e7)
    c.L('L1', 'sw', 'o', 20e-6, i0=1.0)
    c.C('C1', 'o', '0', 20e-6, v0=4.0)
    c.R('RL', 'o', '0', 2.0)
    c.Carrier('ramp', P.Sawtooth(0.0, 2.0, T))              # slope compensation above half the down-slope
    c.Clock('ck', T, duty=0.02)
    c.Comparator('pk', 'L1.i + ramp', '4.0')
    c.Latch('q', 'ck', 'pk')
    sim = P.Simulator(c, T, {}, backend=be)
    op = sim.steady_state(tol=1e-11)
    _only(sim, be)
    # reference: the same converter with the switch set by the schedule at each period start and reset by a
    # trigger (the gate + trigger realisation)
    c = P.Circuit('pcm_ref')
    c.V('Vin', 'in', '0', 12.0)
    c.SW('S1', 'in', 'sw', 1e-3, 1e7, 'q')
    c.D('D1', '0', 'sw', 0.0, 1e-3, 1e7)
    c.L('L1', 'sw', 'o', 20e-6, i0=1.0)
    c.C('C1', 'o', '0', 20e-6, v0=4.0)
    c.R('RL', 'o', '0', 2.0)
    c.Carrier('ramp', P.Sawtooth(0.0, 2.0, T))
    ref = P.Simulator(c, T, {'q': [(0.0, 0.9 * T)]}, backend=be)
    ref.add_trigger('off', 'L1.i + ramp', 'q', 0, direction=1, const=-4.0)
    oref = ref.steady_state(tol=1e-11)
    e = _check(be, 'pcm avg', [op.avg('C1.v'), op.avg('L1.i')], [oref.avg('C1.v'), oref.avg('L1.i')], rtol=1e-9)
    t_off = [tt for tt, v in _edges(op, 'q') if v == 0]
    t_ref = [ev['t'] for ev in oref.events if any(n == 'gate:q' and nw == 0 for n, _, nw in ev['changes'])]
    e = finite_max(e, _check(be, 'pcm turn-off', t_off, t_ref, scale=T, rtol=1e-9))
    print('[PASS] %s: peak-current mode with clock-set / comparator-reset latch = gate + trigger realisation '
          '(avg V_o %.6f, err %.1e)' % (be, op.avg('C1.v'), e))


def refusals(be):
    c = P.Circuit('ref')
    c.Clock('ck', 1e-4)
    c.LogicSource('L1', 'a', '0', 'ck', 0.0, 1.0)
    c.R('R1', 'a', '0', 1.0)
    try:
        P.Simulator(c, 1e-4, {'ck': 1}, backend=be)
    except P.InputError as e:
        assert 'discrete layer' in str(e)
    else:
        raise AssertionError('schedule of a clock bit accepted')
    sim = P.Simulator(c, 1e-4, {}, backend=be)
    try:
        sim.add_trigger('t', 'v(a)', 'ck', 1)
    except P.InputError:
        pass
    else:
        raise AssertionError('trigger on a clock bit accepted')
    try:
        sim.steady_state_autonomous('x')
    except P.InputError as e:
        assert 'clock' in str(e)
    else:
        raise AssertionError('autonomous orbit with a clock accepted')
    print('[PASS] %s: refusals (schedule / trigger on a discrete bit, autonomous orbit with a clock)' % be)


def _quantizer_df(A, q):
    """describing function of a midtread quantizer (step q) for a sine of amplitude A"""
    n = int(math.floor(A / q + 0.5))
    return 4 * q / (math.pi * A) * sum(math.sqrt(1 - ((2 * i - 1) * q / (2 * A)) ** 2) for i in range(1, n + 1))


def digital_buck_limit_cycle(be):
    """digital voltage-mode buck: ADC (midtread, step q) at the period start, integral controller, one-sample
    computation delay (ZOH), trailing-edge DPWM.  The linear sampled loop (ZOH-equivalent averaged plant) is set to a
    gain margin GM = 1.15; the describing function of the quantizer then predicts a limit cycle at the phase
    crossover with amplitude A (N(A) = GM, larger root) at the quantizer input.  An ESTIMATE: the measured amplitude
    of the sampled output must lie within a factor 2 of A."""
    from scipy.linalg import expm
    Vin, L, C, R, T, q, vref, GM = 12.0, 47e-6, 47e-6, 2.0, 1e-5, 0.05, 5.0, 1.15
    A = np.array([[-1 / (R * C), 1 / C], [-1 / L, 0.0]])
    B = np.array([0.0, Vin / L])
    Phi = expm(A * T)
    Gam = np.linalg.solve(A, (Phi - np.eye(2)) @ B)

    def loop(th, ki):
        z = np.exp(1j * th)
        G = np.array([1.0, 0.0]) @ np.linalg.solve(z * np.eye(2) - Phi, Gam)
        return ki * T / (1 - 1 / z) / z * G
    ths = np.linspace(1e-3, math.pi - 1e-3, 20000)
    ph = np.unwrap(np.angle([loop(t_, 1.0) for t_ in ths]))
    k = int(np.argmax(ph <= -math.pi))
    th180 = ths[k - 1] + (ths[k] - ths[k - 1]) * (-math.pi - ph[k - 1]) / (ph[k] - ph[k - 1])
    ki = 1.0 / (GM * abs(loop(th180, 1.0)))
    grid = np.linspace(0.51 * q, 20 * q, 40000)
    vals = np.array([_quantizer_df(a, q) for a in grid])
    A_df = float(grid[np.nonzero(vals >= GM)[0][-1]])            # larger root: the stable limit cycle
    c = P.Circuit('dbuck')
    c.V('Vin', 'in', '0', Vin)
    c.SW('S1', 'in', 'sw', 0.0, math.inf, 'q')
    c.SW('S2', 'sw', '0', 0.0, math.inf, 'qn')
    c.L('L1', 'sw', 'out', L)
    c.C('C1', 'out', '0', C)
    c.R('RL', 'out', '0', R)
    c.Clock('clk', T, duty=0.01)
    c.Quantizer('adc', 'v(out)', 'clk', q)
    c.DiscretePID('pi', '%r - adc.y0' % vref, 'clk', ts=T, kp=0.0, ki=ki, lower=0.0, upper=1.0)
    c.ZOH('d', 'pi.y0', 'clk')                                   # one-sample computation delay
    c.Carrier('car', P.Sawtooth(0.0, 1.0, T))
    c.Comparator('q', 'd.y0', 'car')
    c.Logic('qn', 'not', ['q'])
    sim = P.Simulator(c, T, {}, backend=be)
    K = 4000
    r = sim.transient(K * T, nsamp=4)
    _only(sim, be)
    ts, ys = r.samples('v(out)')
    tail = ys[(ts >= (K - 600) * T - 1e-15) & ((np.round(ts / T, 9) % 1) == 0)]
    amp = 0.5 * (tail.max() - tail.min())
    ratio = amp / A_df
    assert 0.5 <= ratio <= 2.0 and amp > 0.4 * q, (be, amp, A_df)
    print('[PASS] %s: digital buck limit cycle (ADC step %.3g V, one-sample delay, GM %.2f): measured amplitude %.4g V, '
          'describing-function estimate %.4g V (ratio %.2f, an estimate), phase crossover %.4g Hz'
          % (be, q, GM, amp, A_df, ratio, th180 / (2 * math.pi * T)))


def integrator_reset(be):
    """a phase accumulator: Integrator of a frequency f = 1 kHz + v(c) / (1 V s) reset by the comparator on its own
    output at one cycle (Circuit.Reset, an event-driven write onto a block state), the gate high for the first half
    cycle.  Closed forms: with v(c) = 0 the half / cycle instants are k / (2 f); an RC load on the gate (tau 0.2 ms)
    has the orbit average 1/2 of 1 V; the autonomous orbit (section: the half-cycle comparator) has period 1 / f."""
    f = 1000.0
    c = P.Circuit('reset')
    _dc(c, 'Vf', f, 'f')
    c.Integrator('ph', {'v(f)': 1.0})
    c.Comparator('half', {'ph.y0': 1.0}, 0.5)
    c.Comparator('cycle', {'ph.y0': 1.0}, 1.0)
    c.Reset('rst', 'ph', 'cycle')
    c.Logic('g', 'not', ['half'])
    c.LogicSource('Lo', 'o', '0', 'g', 0.0, 1.0)
    c.R('Ro', 'o', 'x', 200.0)
    c.C('Co', 'x', '0', 1e-6)
    sim = P.Simulator(c, 1 / f, {}, backend=be)
    r = sim.transient(3.25 / f, nsamp=4)
    _only(sim, be)
    ed = _edges(r, 'g')
    _check(be, 'reset instants', [t for t, _ in ed], [0.5 / f * k for k in range(1, 7)], scale=1 / f)
    assert [v for _, v in ed] == [0, 1] * 3, (be, ed)
    # the section on either comparator: 'cycle.on' clocks the reset, which belongs to the section instant
    for sec in ('half.on', 'cycle.on'):
        ss = sim.steady_state_autonomous(sec, tol=1e-12)
        _check(be, 'orbit period ' + sec, [ss.info['period'] if 'period' in ss.info else ss.T], [1 / f],
               scale=1 / f, rtol=1e-11)
        _check(be, 'orbit average ' + sec, [ss.avg('Ro.v') + ss.avg('Co.v')], [0.5], rtol=1e-11)
    print('[PASS] %s: integrator reset by its own comparator (Reset): instants and autonomous orbit (section on the '
          'half-cycle and on the resetting comparator)' % be)


def fresh_start_levels(be):
    """a fresh start reads the comparator levels at x0 before the clock edge at t0 acts: a D flip-flop clocked at
    t0 samples the left-limit level of a comparator whose input is above its threshold (init 0 is only the level
    inside the hysteresis band), so its output is 1 from t0 on"""
    T = 1e-4
    c = P.Circuit('fresh')
    _dc(c, 'Vu', 0.7, 'u')
    c.Clock('ck', T)
    c.Comparator('hi', 'v(u)', 0.5, init=0)
    c.FlipFlop('q', 'd', 'ck', d='hi')
    _levels(c, ['q'])
    sim = P.Simulator(c, T, {}, backend=be)
    r = sim.transient(T, nsamp=4)
    _only(sim, be)
    _check(be, 'fresh-start flip-flop', [r.avg('Rq.v')], [1.0], rtol=1e-12)
    print('[PASS] %s: a fresh start reads the comparator levels before the clock edge at t0' % be)


def instant_rules(be):
    """two rules of one instant: (a) a register written above a comparator threshold it sat on (held 0 against 0)
    switches the comparator at the write; (b) a bit that changes and changes back within one instant (a carrier
    reset ends a leading-edge pulse, the register write of the same clock restarts it) is no change for an inertial
    delay: the dead-time turn-on pending from 0.7 T stays due at 1.1 T"""
    T = 1e-4
    c = P.Circuit('instant')
    c.V('Vu', 'u', '0', P.Steps([T / 2], [1.2], initial=0.3))
    c.R('Ru', 'u', '0', 1.0)
    c.V('Vz', 'z', '0', P.Steps([T / 2], [0.5], initial=0.0))
    c.R('Rz', 'z', '0', 1.0)
    c.Clock('ck', T)
    c.ZOH('h', 'v(u)', 'ck')
    c.ZOH('hz', 'v(z)', 'ck')
    c.Comparator('pos', 'hz.y0', 0.0)
    c.Carrier('car', P.Sawtooth(0.0, 1.0, T))
    c.Comparator('cover', 'h.y0 + car', 1.0)
    c.DeadTime('dt', 'cover', 0.4 * T)
    sim = P.Simulator(c, T, {}, backend=be)
    r = sim.transient(2 * T, nsamp=4)
    _only(sim, be)
    pos = _edges(r, 'pos')
    assert [v for _, v in pos] == [1], (be, pos)
    e = _check(be, 'register write over the threshold', [pos[0][0]], [T], scale=T, rtol=1e-12)
    hi = [t for t, v in _edges(r, 'dt.hi') if v == 1]
    e = finite_max(e, _check(be, 'inertial turn-on through a reversal at one instant', hi, [1.1 * T], scale=T, rtol=1e-9))
    print('[PASS] %s: a register written over the threshold it sat on switches its comparator; a reversal within '
          'one instant keeps an inertial turn-on due (err %.1e)' % (be, e))


def logic_only(be):
    """a circuit without network elements (a clock and a counter): an empty system of network equations; the counter
    advances at each clock edge (the edge at t0 included) and its 4-clock orbit is a steady state"""
    T = 1e-4
    c = P.Circuit('logic')
    c.Clock('ck', T)
    c.Counter('n', 'ck', 2)
    sim = P.Simulator(c, T, {}, backend=be)
    r = sim.transient(4 * T, nsamp=2)
    _only(sim, be)
    b1 = [(round(t / T, 9), v) for t, v in _edges(r, 'n.b1')]
    assert b1 == [(1.0, 1), (3.0, 0)], (be, b1)
    ss = sim.steady_state(nper=4)
    assert ss.info['nper'] == 4, ss.info
    print('[PASS] %s: a circuit of clocks and logic only (no network elements): transient and 4-clock orbit' % be)


def test_clock_groups():
    """The earliest coincident edge sets the time. Scheduled writes precede clock writes."""
    from pwlsim.netlist import interior_edges
    edges = [(.25, 0, 1), (.75, 0, 0)]
    clocks = [(1, 2., .25 - 5e-13, .5), (2, 2., .25 + 5e-13, .5)]
    initial = np.array([0, 0, 0])
    got = interior_edges(1., initial, edges, 0., 3., clocks)
    assert got == [(i + t, [(0, v)] + ([(1, v), (2, v)] if i != 1 else []))
                   for i in range(3) for t, v in ((.25, 1), (.75, 0))], got
    # Three nearby clock times form two groups when only the middle one touches both.
    clocks = [(j, 1., .25 + j*8e-13, .5) for j in (0, 1, 2)]
    got = interior_edges(1., initial, [], 0., .5, clocks)
    assert got == [(.25, [(0, 1), (1, 1)]), (.25 + 16e-13, [(2, 1)])], got
    got = interior_edges(1., initial, [], 0., 4096., [(1, 1., 0., .25)])
    assert len(got) == 8191 and got[0] == (.25, [(1, 0)]) and got[-1] == (4095.25, [(1, 0)])
    print('[PASS] clock grouping, schedule priority and independent repeated periods')


def main():
    test_clock_groups()
    results = {}
    for be in BACKENDS:
        lowpass_step(be)
        fir_integrators(be)
        zoh_delay_quantizer(be)
        pid_antiwindup(be)
        delay_and_rates(be)
        both_edges_delay(be)
        event_driven_sampling(be)
        sampled_before_the_switch(be)
        clock_orbit(be)
        results[be] = sampled_pi_buck(be)
        sampled_pi_tight(be)
        sampled_pi_event_tolerance(be)
        pwm_sampling(be)
        logic_gates(be)
        sequential(be)
        timing_nodes(be)
        logic_loop(be)
        comparator_hysteresis(be)
        logic_source_rc(be)
        pcm_latch(be)
        refusals(be)
        digital_buck_limit_cycle(be)
        integrator_reset(be)
        fresh_start_levels(be)
        instant_rules(be)
        logic_only(be)
    Jp, Jc = results['python'][1], results['cpp'][1]
    # two backends: bars.TOOL_RESOLUTION of the monodromy's largest entry (tests/support/bars.py)
    e = _check('both', 'dual backend jacobian', Jc, Jp, rtol=bars.TOOL_RESOLUTION)
    print('[PASS] dual backend: sampled PI monodromy agrees (%.1e)' % e)
    print('ALL DISCRETE TESTS PASSED.')


if __name__ == '__main__':
    main()
