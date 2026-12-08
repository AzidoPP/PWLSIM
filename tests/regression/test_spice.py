# -*- coding: utf-8 -*-
"""Validation 5 and 6 of ENGINE_SPEC: pwlsim periodic steady state vs ngspice transient.

ngspice starts from the pwlsim steady state (element IC, 'uic') and runs NPER periods; the last
period is compared (a wrong steady state would drift).  Same linear elements; the PWL devices
are modelled in ngspice by voltage-controlled switches (see _circuits.py).  Netlists and
outputs: spice/engine_tests/."""
import os
import math
import numpy as np
from tests.support import util as U
from tests.support import circuits as CC
import pwlsim as P

NPER = 20


def crossing(t, y, level, rising=True, t_after=None):
    """first interpolated crossing of 'level' (after t_after)"""
    s = y - level
    if rising:
        idx = np.where((s[:-1] < 0) & (s[1:] >= 0))[0]
    else:
        idx = np.where((s[:-1] > 0) & (s[1:] <= 0))[0]
    if t_after is not None:
        idx = idx[t[idx] >= t_after]
    i = idx[0]
    return t[i] + (t[i + 1] - t[i]) * (-s[i]) / (s[i + 1] - s[i])


def compare_lcc(output):
    tag = 'lcc_' + output
    if U.skip_without('ngspice', 'compare ' + tag + ' vs ngspice'):
        return None, None, None
    print('== FB LCC (%s output) vs ngspice' % output)
    kw = {}
    if output == 'rc':
        kw = dict(output='rc', Co=100e-9, Rload=13e3)
    ckt, gates, T, q = CC.lcc_fb(**kw)
    sim = P.Simulator(ckt, T, gates, steps=200)
    with U.Timer() as tm:
        res = sim.steady_state(nsamp=4000)
    print('  pwlsim: %d Newton it., %d events/period, %d configs, %.3f s'
          % (res.info['iterations'], res.info['events_per_period'], res.info['configs'], tm.dt))
    b = res.balance()
    U.check_true('%s energy balance' % tag, b['rel'] < 1e-6, 'rel %.2e' % b['rel'])
    x0 = res.state('start')
    os.makedirs(U.SPICE_DIR, exist_ok=True)
    cir = os.path.join(U.SPICE_DIR, tag + '.cir')
    wv = ['v(a)', 'i(Lr)', 'i(Lk2)', 'v(r1,op)']
    txt = CC.lcc_spice(q, x0, T, NPER, tag, wave_vars=wv, **kw)
    with open(cir, 'w') as f:
        f.write(txt)
    with U.Timer() as ts:
        out, err = U.run_ngspice(cir)
    with open(os.path.join(U.SPICE_DIR, tag + '.log'), 'w') as f:
        f.write(out + '\n' + err)
    m = U.parse_meas(out)
    print('  ngspice: %d periods in %.1f s' % (NPER, ts.dt))
    # pwlsim quantities (exact integrals; peaks from 4000 samples/period + event points)
    lr_min, lr_max = res.extrema('Lr.i')
    k2_min, k2_max = res.extrema('Lk2.i')
    a_min, a_max = res.extrema('v(a)')
    pairs = [('iin_avg', -res.avg('Vin.i')), ('iin_rms', res.rms('Vin.i')),
             ('ilr_rms', res.rms('Lr.i')), ('ilr_max', lr_max), ('ilr_min', lr_min),
             ('ilk2_rms', res.rms('Lk2.i')), ('ilk2_max', k2_max),
             ('ilm_max', res.extrema('Lm.i')[1]),
             ('va_max', a_max), ('vcs_max', res.extrema('Cs.v')[1]),
             ('vcpar_max', res.extrema('Cpar.v')[1]),
             ('vr_max', res.extrema('v(r1) - v(s0)')[1])]
    if output == 'vsink':
        pairs += [('io_avg', res.avg('Vo.i')), ('io_rms', res.rms('Vo.i'))]
    else:
        vmin, vmax = res.extrema('Co.v')
        pairs += [('vco_avg', res.avg('Co.v')), ('vco_max', vmax), ('vco_min', vmin)]
    worst = 0.0
    for k, v in pairs:
        r = U.check('%s %s (pwlsim vs ngspice)' % (tag, k), v, m[k], rtol=5e-3, atol=1e-9)
        worst = max(worst, r)
    if output == 'rc':
        rip_p = vmax - vmin
        rip_s = m['vco_max'] - m['vco_min']
        U.check('%s output ripple p-p [V]' % tag, rip_p, rip_s, rtol=2e-2)
    # event times within the last period
    t, (va, ilr, ik2, vd5) = U.read_wrdata(os.path.join(U.SPICE_DIR, tag + '.dat'), 4)
    t0 = (NPER - 1) * T
    sel = t >= t0 - 1e-15
    ts_, va_, ilr_, ik2_, vd5_ = t[sel] - t0, va[sel], ilr[sel], ik2[sel], vd5[sel]
    tp, vap = res.wave('v(a)')
    tp2, ilrp = res.wave('Lr.i')
    ev = {}
    ev['v(a) rising through Vin/2'] = (crossing(tp, vap, q['Vin'] / 2, True),
                                       crossing(ts_, va_, q['Vin'] / 2, True))
    ev['v(a) falling through Vin/2'] = (crossing(tp, vap, q['Vin'] / 2, False, 0.4 * T),
                                        crossing(ts_, va_, q['Vin'] / 2, False, 0.4 * T))
    ev['i(Lr) rising zero crossing'] = (crossing(tp2, ilrp, 0.0, True),
                                        crossing(ts_, ilr_, 0.0, True))
    d5 = [s['t'] for s in res.switching('D5') if s['new'] == 1]
    ev['D5 turn-on (v_ak = vf)'] = (d5[0], crossing(ts_, vd5_, q['d_vf'], True))
    for k, (tp_, tsp) in ev.items():
        dt = tp_ - tsp
        print('  event %-28s pwlsim %.4f us  ngspice %.4f us  diff %+.2f ns (%.3f %% of T)'
              % (k, tp_ * 1e6, tsp * 1e6, dt * 1e9, 100 * abs(dt) / T))
        U.check_true('%s event %s within 0.5%% of T' % (tag, k), abs(dt) <= 5e-3 * T,
                     'diff %.3g ns' % (dt * 1e9))
    return res, m, worst


def compare_mult(stages):
    tag = 'cw%d' % stages
    if U.skip_without('ngspice', 'compare ' + tag + ' vs ngspice'):
        return None
    print('== %s vs ngspice' % ('Greinacher doubler' if stages == 1 else
                                '%d-stage Cockcroft-Walton multiplier' % stages))
    ckt, gates, T, q = CC.greinacher(stages=stages)
    sim = P.Simulator(ckt, T, gates, steps=200)
    with U.Timer() as tm:
        res = sim.steady_state(nsamp=4000)
    print('  pwlsim: %d Newton it., %d events/period, %d configs, %.3f s, %d states'
          % (res.info['iterations'], res.info['events_per_period'], res.info['configs'], tm.dt,
             sim.net.n))
    b = res.balance()
    U.check_true('%s energy balance' % tag, b['rel'] < 1e-6, 'rel %.2e' % b['rel'])
    x0 = res.state('start')
    cir = os.path.join(U.SPICE_DIR, tag + '.cir')
    with open(cir, 'w') as f:
        f.write(CC.greinacher_spice(q, stages, x0, T, NPER, tag))
    with U.Timer() as ts:
        out, err = U.run_ngspice(cir)
    with open(os.path.join(U.SPICE_DIR, tag + '.log'), 'w') as f:
        f.write(out + '\n' + err)
    m = U.parse_meas(out)
    print('  ngspice: %d periods in %.1f s' % (NPER, ts.dt))
    out_node = 'v(d%d)' % stages
    vmin, vmax = res.extrema(out_node)
    lmin, lmax = res.extrema('Lsrc.i')
    pairs = [('vo_avg', res.avg(out_node)), ('vo_max', vmax), ('vo_min', vmin),
             ('il_rms', res.rms('Lsrc.i')), ('il_max', lmax), ('iin_avg', -res.avg('Vin.i'))]
    for k, v in pairs:
        U.check('%s %s (pwlsim vs ngspice)' % (tag, k), v, m[k], rtol=5e-3)
    U.check('%s output ripple p-p [V]' % tag, vmax - vmin, m['vo_max'] - m['vo_min'], rtol=2e-2)
    print('  output %.2f V (%d x Vin = %.0f V), ripple %.3f V p-p, load %.4f W, input %.4f W'
          % (res.avg(out_node), 2 * stages, 2 * stages * q['Vin'], vmax - vmin,
             res.power('Rload'), -res.power('Vin')))
    return res


if __name__ == '__main__':
    compare_lcc('vsink')
    compare_lcc('rc')
    compare_mult(1)
    compare_mult(3)
    assert U.summary()
