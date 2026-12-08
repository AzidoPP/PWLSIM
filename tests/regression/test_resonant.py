# -*- coding: utf-8 -*-
"""Validation 3 and 4 of ENGINE_SPEC: full-bridge SRC (ideal parts, voltage-sink output) vs
Erickson's exact SRC characteristics, PRC (current-sink output) vs PRC_analysis closed forms.

Normalization: L = C = Vg = 1  ->  R0 = 1, w0 = 1, F = fs/f0, gamma = pi/F, T = 2 pi / F,
M = V/Vg, J = I R0 / Vg.
Erickson & Maksimovic, Fundamentals of Power Electronics 3rd ed. (2020), Sec. 22.5.1,
eqs. (22.87)-(22.99), printed pp. 977-980 (PDF pp. 975-978):
  k: 1/(k+1) < F < 1/k;  xi = k + (1 + (-1)^k)/2
  type-k CCM: M^2 xi^2 sin^2(g/2) + (1/xi^2) (J g/2 + (-1)^k)^2 cos^2(g/2) = 1,  0 <= M <= 1/xi
  even-k DCM: J = 2k/g  for 1/(k-1) > M > 1/(k+1)
"""
import math
import sys
import numpy as np
from tests.support import prc as PRC
from tests.support import util as U
import pwlsim as P

RON_D = 1e-9      # diode on-resistance (x R0): keeps commutation overlaps non-singular
ROFF = 1e12       # off resistance (x R0)


def bridge(ckt, Vg=1.0):
    ckt.V('Vg', 'p', '0', Vg)
    for nm, a, b, g in (('S1', 'p', 'a', 'g1'), ('S2', 'a', '0', 'g2'), ('S3', 'p', 'b', 'g3'),
                        ('S4', 'b', '0', 'g4')):
        ckt.SW(nm, a, b, ron=0.0, roff=P.INF, gate=g)


def rectifier(ckt, n1, n2):
    ckt.D('D5', n1, 'op', 0.0, RON_D, ROFF)
    ckt.D('D6', n2, 'op', 0.0, RON_D, ROFF)
    ckt.D('D7', 'on', n1, 0.0, RON_D, ROFF)
    ckt.D('D8', 'on', n2, 0.0, RON_D, ROFF)


def src_circuit(M):
    ckt = P.Circuit('SRC')
    bridge(ckt)
    ckt.L('L', 'a', 'x', 1.0)
    ckt.C('C', 'x', 'r', 1.0)
    rectifier(ckt, 'r', 'b')
    ckt.V('Vo', 'op', 'on', M)
    ckt.R('Rgnd', 'on', '0', 1e9)      # dc reference of the floating output (no current flows)
    return ckt


def erickson_src_J(F, M):
    g = math.pi / F
    k = int(math.floor(1.0 / F)) if F < 1 else 0
    xi = k + (1 + (-1) ** k) / 2
    s2, c2 = math.sin(g / 2) ** 2, math.cos(g / 2) ** 2
    if M <= 1.0 / xi:                          # type-k CCM
        root = math.sqrt(xi ** 2 * (1 - M * M * xi * xi * s2) / c2)
        sgn = (-1) ** k
        J = (2 / g) * (root - sgn)
        return J, 'CCM k=%d' % k
    if k % 2 == 0 and 1.0 / (k + 1) < M < (1.0 / (k - 1) if k > 1 else 1e9):
        return 2 * k / g, 'DCM k=%d' % k
    return float('nan'), 'none'


def test_src():
    print('== SRC vs Erickson exact characteristics (eqs. 22.87-22.99)')
    for F, M in [(1.2, 0.5), (1.2, 0.85), (2.0, 0.3), (0.8, 0.5), (0.8, 0.9), (0.4, 0.2),
                 (0.4, 0.6), (0.4, 0.9), (0.28, 0.15)]:
        T = 2 * math.pi / F
        ckt = src_circuit(M)
        sim = P.Simulator(ckt, T, P.fullbridge(T), steps=200)
        with U.Timer() as tm:
            res = sim.steady_state(nsamp=400)
        J = res.avg('Vo.i')
        Jref, mode = erickson_src_J(F, M)
        print('  F=%.2f M=%.2f %s: %d Newton it., %d events/period, %.3f s'
              % (F, M, mode, res.info['iterations'], res.info['events_per_period'], tm.dt))
        U.check('SRC J(F=%.2f, M=%.2f) %s' % (F, M, mode), J, Jref, rtol=2e-7)
        b = res.balance()
        U.check_true('SRC energy balance F=%.2f M=%.2f' % (F, M), b['rel'] < 1e-6,
                     'rel %.2e' % b['rel'])


def prc_circuit(J):
    ckt = P.Circuit('PRC')
    bridge(ckt)
    ckt.L('L', 'a', 'x', 1.0)
    ckt.C('C', 'x', 'b', 1.0)
    rectifier(ckt, 'x', 'b')
    ckt.I('Io', 'op', 'on', J)
    ckt.R('Rgnd', 'on', '0', 1e9)
    return ckt


def test_prc():
    print('== PRC (current sink) vs the state-plane closed form (Erickson 22.103-22.107)')
    for F, J in [(1.3, 0.5), (1.3, 1.0), (1.1, 0.3), (1.1, 1.2), (0.8, 0.4), (0.8, 1.2),
                 (0.7, 1.5), (1.0, 1.2)]:
        g = math.pi / F
        T = 2 * g
        ckt = prc_circuit(J)
        sim = P.Simulator(ckt, T, P.fullbridge(T), steps=200)
        with U.Timer() as tm:
            res = sim.steady_state(nsamp=400)
        M = res.avg('Io.v')
        Mref, mode = PRC.conversion_ratio(J, g)
        print('  F=%.2f J=%.2f %s: %d Newton it., %d events/period, %.3f s'
              % (F, J, mode, res.info['iterations'], res.info['events_per_period'], tm.dt))
        U.check('PRC M(F=%.2f, J=%.2f) %s' % (F, J, mode), M, Mref, rtol=2e-7)
        b = res.balance()
        U.check_true('PRC energy balance F=%.2f J=%.2f' % (F, J), b['rel'] < 1e-6,
                     'rel %.2e' % b['rel'])


if __name__ == '__main__':
    test_src()
    test_prc()
    assert U.summary()
