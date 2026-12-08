# -*- coding: utf-8 -*-
"""pwlsim -- rounding drift of persisting loop / cut-set constraints vs the strict state-jump test
(Greinacher capacitor loop 1.6e-8 relative / 3e-18 J, phase-shifted bridge lagging-leg gate event 9.1e-19 J /
1.01e-8).  The constraints of the configuration being propagated are invariants of its dynamics (conserved by the
projected state matrix); their violation at the next configuration change is rounding drift of the stiff
propagation.  The engine projects the state onto the constraints of the configuration just propagated (non-strict)
before the strict jump test of the next configuration, and records the largest drift removed
(sim.stats['drift_max']).

D1  Greinacher (frozen netlist, 21 V, 10 kV, shift 0.4171 / 0.4213 T): converges; reference: the same netlist
    with a series resistance R = 0.1 / 0.01 / 0.001 ohm of the pump capacitor C1 (the C1 loop broken): I_o(R) is
    linear in R and tends to the R = 0 value as R -> 0; the stored 10 mOhm values 43.431 / 40.887 mA to their 5
    digits.
D2  phase-shifted bridge lagging-leg gate event (frozen netlist, 48 V, 10 kV, 40 kHz, delta 0.0255): converges; the orbit is a periodic
    solution (200-period transient from it), energy balance.
D3  a genuine jump is still an error: two capacitors at different voltages connected by an ideal switch (state
    jump needed) raise SingularConfigError; drift_max of D1 / D2 at rounding level (<= 1e-6).
"""
import copy
import time
import warnings

import numpy as np

from tests.support import util as U
import pwlsim as P
from tests.support import frozen as FX

def scale_err(xa, xb):
    sc = np.maximum(np.abs(xb), 1e-3 * np.abs(xb).max())
    return float(np.max(np.abs(xa - xb) / sc))


def with_esr(d, cname, r):
    """the fixture with a series resistance r inserted between capacitor cname and its second node"""
    d = copy.deepcopy(d)
    els = d['circuit']['elements']
    e = [x for x in els if x['name'] == cname][0]
    n2 = e['n2']
    e['n2'] = n2 + '_esr'
    els.append(dict(kind='R', name='R' + cname + '_esr', n1=n2 + '_esr', n2=n2, val=r, p={}))
    return d


def test_d1_t07():
    print('D1 Greinacher: pure capacitor loop winding network - C1 - C_j')
    rep = {'doubler_jump_0p4171': 43.431e-3, 'doubler_jump_0p4213': 40.887e-3}
    for name, io_rep in rep.items():
        d = FX.load(name)
        sim = FX.load_sim(d, P)
        sim.stats['drift_max'] = 0.0
        t0 = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            res = sim.steady_state(tol=1e-9)
        io = res.avg('Vo.i')
        dm = sim.stats['drift_max']
        print('    %s: %d it (%.2f s), I_o %.6f mA, largest constraint drift removed %.2e' % (
            name, res.info['iterations'], time.perf_counter() - t0, io * 1e3, dm))
        U.check_true('D1 %s: drift removed is rounding drift (%.2e <= 1e-6)' % (name, dm), dm <= 1e-6)
        U.check('D1 %s: I_o vs the stored 10 mOhm-ESR value (5 digits)' % name, io, io_rep, rtol=2e-5)
        # reference: a series resistance R of C1 (no pure capacitor loop); its effect is linear
        # in R (-6.5e-7 per 0.1 ohm), so I_o(R) -> I_o(0) as R -> 0 (below ~1e-3 ohm the stiffness of the R-C_j loop,
        # |lambda| ~ 1 / (R C_j), limits the precision: test_solver P1)
        dev = {}
        for R in (1e-1, 1e-2, 1e-3):
            se = FX.load_sim(with_esr(d, 'C1', R), P)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                re = se.steady_state(tol=1e-9)
            dev[R] = (re.avg('Vo.i') - io) / io
        print('    (I_o(R) - I_o(0)) / I_o for R = 0.1, 0.01, 0.001 ohm: %s' % ['%.3e' % dev[R] for R in (1e-1, 1e-2, 1e-3)])
        U.check('D1 %s: ESR effect linear in R: dev(0.01) / dev(0.1)' % name, dev[1e-2] / dev[1e-1], 0.1, atol=0.03)
        # (at 1 mOhm the numerical floor ~4 eps |lambda|max h = 3e-8 of the R - C_j loop is reached)
        U.check('D1 %s: I_o(R = 1 mOhm) -> I_o(0)' % name, dev[1e-3], 0.0, atol=1e-7)
        U.check_true('D1 %s: audit clean, energy balance %.1e' % (name, res.balance()['rel']),
                     res.info['complementarity']['ok'] and res.balance()['rel'] < 1e-7)


def test_d2_t03():
    print('D2 phase-shifted bridge lagging-leg gate event: C_oss loop of the bridge')
    d = FX.load('fb_tank_jump')
    sim = FX.load_sim(d, P)
    sim.stats['drift_max'] = 0.0
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        res = sim.steady_state()
    dm = sim.stats['drift_max']
    print('    %d it, I_o %.6f mA, largest constraint drift removed %.2e' % (res.info['iterations'],
                                                                              res.avg('Vo.i') * 1e3, dm))
    U.check_true('D2 drift removed is rounding drift (%.2e <= 1e-6)' % dm, dm <= 1e-6)
    o = sim.transient(200 * sim.T, x0=res.x0, key0=res.key_start, record=False)
    U.check('D2 200-period transient from the orbit stays on it (max |dx| / scale)', scale_err(o['x'], res.x0), 0.0,
            atol=1e-7)
    U.check_true('D2 audit clean, energy balance %.1e' % res.balance()['rel'],
                 res.info['complementarity']['ok'] and res.balance()['rel'] < 1e-7)


def test_d3_genuine():
    print('D3 a genuine state jump is still an error')
    for lab, PM in (('engine', P),):
        ckt = PM.Circuit('jump')
        ckt.C('C1', 'a', '0', 1e-6, v0=10.0)
        ckt.R('R1', 'a', '0', 1e3)
        ckt.SW('S', 'a', 'b', ron=0.0, roff=1e9, gate='g')
        ckt.C('C2', 'b', '0', 1e-6, v0=0.0)
        ckt.R('R2', 'b', '0', 1e3)
        sim = PM.Simulator(ckt, 1e-3, {'g': [(0.5e-3, 0.9e-3)]})
        try:
            sim.transient(1e-3, record=False)
            msg = None
        except PM.SingularConfigError as e:
            msg = str(e)
        U.check_true('D3 %s: ideal switch closing two capacitors at different voltages raises SingularConfigError'
                     % lab, msg is not None and 'state jump' in msg, (msg or '')[:100])


if __name__ == '__main__':
    t_all = time.perf_counter()
    test_d1_t07()
    test_d2_t03()
    test_d3_genuine()
    print('  total %.1f s' % (time.perf_counter() - t_all))
    assert U.summary()
