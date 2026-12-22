# -*- coding: utf-8 -*-
"""pwlsim at the ends of its time resolution and value range.

E1  hard-switched full bridge, dead time 0 ... 1 ns: gate edges closer than the event time tolerance are one instant,
    so the switch loss lies on the straight line of the small dead times to within that line's slope times the
    tolerance, and on the line itself above the tolerance.  From 10 ps to 1 ns the loss saved against no dead time
    is the closed form of the charge the load current moves during the dead time.
E2  1 uF at 1 kV discharged by a 1 uOhm switch (1 ps) in a 1 ms period: capacitor voltage and switch energy against
    the closed form.
E3  a series-resonant converter scaled to periods of 1 ns ... 1000 s (L, C and dead time with T): one solution.

usage: python -B -m tests.regression.test_extremes"""
import math
import time

import numpy as np

import pwlsim as P
from tests.support import util as U

BODY = dict(vf=0.8, ron=20e-3, roff=1e8)
LEGS = (('Q1', 'p', 'a', 'g1'), ('Q2', 'a', '0', 'g2'), ('Q3', 'p', 'b', 'g3'), ('Q4', 'b', '0', 'g4'))


def test_e1_dead_time():
    print('E1 switch loss of a full bridge against the dead time')
    T = 1e-5
    vin, ron, coss, inductance, load = 400.0, 50e-3, 200e-12, 50e-6, 20.0
    closed = (1e-11, 1e-10, 1e-9)
    loss = {}
    for dead in (0.0, 1e-18, 1e-17, 5e-17, 1e-16, 1e-15, 1e-14, 1e-13, 1e-12) + closed:
        ckt = P.Circuit('FB hard')
        ckt.V('Vin', 'p', '0', vin)
        for q, drain, source, gate in LEGS:
            ckt.mosfet(q, drain, source, gate, ron, coss=coss, body=BODY, roff=1e8)
        ckt.L('L', 'a', 'x', inductance)
        ckt.R('R', 'x', 'b', load)
        sim = P.Simulator(ckt, T, P.fullbridge(T, dead=dead))
        res = sim.steady_state(x0={q + '.coss.v': 200.0 for q, _, _, _ in LEGS})
        loss[dead] = sum(res.power(q) for q, _, _, _ in LEGS)
    slope = (loss[1e-12] - loss[0.0]) / 1e-12
    off = {d: abs(p - loss[0.0] - slope * d) for d, p in loss.items() if d <= 1e-13}
    worst = max(off.values())
    U.check_true('E1 loss within slope x time tolerance of the line (%.1e of %.1e W)'
                 % (worst, abs(slope) * sim.tol_t), worst <= abs(slope) * sim.tol_t)
    U.check_true('E1 on the line at a dead time above the tolerance', off[1e-13] <= 1e-8 * loss[0.0],
                 '%.1e W' % off[1e-13])
    # the current at a switching instant: a square wave +-vin across L in series with the load and two on-resistances
    series = load + 2 * ron
    current = vin / series * math.tanh(series * T / (4 * inductance))
    # before the dead time the incoming switch holds v = vin - current ron; the load current takes current dead /
    # (2 coss) off it (both capacitances of the leg), and each of the four turn-ons of a period dissipates
    # coss (v^2 - (v - current dead / (2 coss))^2) less.  Neglected: terms of relative order dead / T (1e-4 at 1 ns)
    v = vin - current * ron
    for dead in closed:
        charge = current * dead
        saved = 4 / T * (charge * v - charge ** 2 / (4 * coss))
        U.check('E1 loss saved by %g s of dead time' % dead, loss[0.0] - loss[dead], saved, rtol=2e-4)


def test_e2_fast_discharge():
    print('E2 1 uF discharged through 1 uOhm')
    T, ton, capacitance, ron = 1e-3, 1e-6, 1e-6, 1e-6
    ckt = P.Circuit('extreme RC')
    ckt.V('V', 'p', '0', 1000.0)
    ckt.R('Rc', 'p', 'c', 1e3)
    ckt.C('C', 'c', '0', capacitance)
    ckt.SW('S', 'c', '0', ron=ron, roff=1e15, gate='g')
    ckt.R('Rleak', 'c', '0', 1e6)
    res = P.Simulator(ckt, T, {'g': [(0.6 * T, 0.6 * T + ton)]}).steady_state()
    # off: the capacitor charges towards vth through rth; on: it discharges towards von
    rth = 1e3 * 1e6 / (1e3 + 1e6)
    vth = 1000.0 * 1e6 / (1e3 + 1e6)
    von = 1000.0 / (1e3 + 1.0 / (1e-6 + 1.0 / ron)) / (1e-6 + 1.0 / ron)
    a_off = math.exp(-(T - ton) / (rth * capacitance))
    a_on = math.exp(-ton / (ron * rth / (ron + rth) * capacitance))
    v0 = (von * (1 - a_on) + a_on * vth * (1 - a_off)) / (1 - a_on * a_off)
    v1 = vth + (v0 - vth) * a_off
    U.check('E2 capacitor voltage before the discharge', res.peak('C.v')['max'], v1, rtol=1e-7)
    # the source's share of the switch energy is below 1e-6 of it
    U.check('E2 switch energy vs the capacitor energy released', res.energy('S'),
            0.5 * capacitance * (v1 ** 2 - v0 ** 2), rtol=2e-6)


def test_e3_time_scaling():
    print('E3 one converter over twelve decades of its period')
    base = None
    for T in (1e-9, 1e-6, 1e-3, 1.0, 1e3):
        ckt = P.Circuit('SRC scaled')
        ckt.V('Vin', 'p', '0', 100.0)
        for q, drain, source, gate in LEGS:
            ckt.mosfet(q, drain, source, gate, 0.05, coss=T * 1e-4, body=dict(vf=0.7, ron=1e-2, roff=1e8), roff=1e8)
        ckt.L('Lr', 'a', 'x', T * 10.0 / (2 * math.pi) / 0.9)
        ckt.C('Cr', 'x', 'y', T / (2 * math.pi * 10.0) / 0.9)
        for name, anode, cathode in (('D1', 'y', 'o'), ('D2', 'b', 'o'), ('D3', '0', 'y'), ('D4', '0', 'b')):
            ckt.D(name, anode, cathode, vf=0.7, ron=1e-2, roff=1e9)
        ckt.V('Vo', 'o', '0', 60.0)
        res = P.Simulator(ckt, T, P.fullbridge(T, dead=0.01 * T)).steady_state()
        got = np.array([res.avg('Vo.i'), res.rms('Lr.i'), res.power('Q1'), res.power('D1')])
        base = got if base is None else base
        worst = float(np.max(np.abs(got - base) / np.abs(base)))
        U.check_true('E3 T = %g s: averages, rms and losses of T = 1 ns' % T, worst < 1e-7, '%.1e' % worst)


if __name__ == '__main__':
    t_all = time.perf_counter()
    test_e1_dead_time()
    test_e2_fast_discharge()
    test_e3_time_scaling()
    print('  total %.1f s' % (time.perf_counter() - t_all))
    assert U.summary()
