"""The complementarity audit does not depend on the sign of a round-off-level stored charge.

Case (data/resonant_bridge_orbit.json): a full bridge with series C_r + L_r, a transformer and a rectifier with PWL
junction charges (CQ), 18 V input, 250 V output, at f = 74642.0034918608 Hz and a periodic state of it.  At t = 7.265 ns the body diodes Q2.bd and Q3.bd turn on
together; right after it Q3.bd carries -0.0215 A for a few femtoseconds (stiff mode; its stored charge q rises at
once: 4e-14 C after 0.1 ps) and its q at the piece start is zero up to round-off (-2.7e-29 C in the stored state,
+1.8e-33 C in another state of the same orbit, equal to 1e-9 of the state scales).  The audit (result.py / result.cpp)
counts q as zero within the floor of the engine's own q = 0 guard (CIRCUIT_SCALE_FLOOR x charge scale), and a
conducting charge-controlled diode with q in that band is charge-controlled: both states pass.

A limiter whose input never reaches its upper limit has an ideal diode that carries nothing: the rounding of its zero
current is no reverse conduction, and the solve does not warn of a missed event.

usage: python -B -m tests.core.test_audit_charge_zero"""
from __future__ import annotations

import os
import sys
import warnings


import numpy as np  # noqa: E402
import pwlsim as P  # noqa: E402

from tests.support import frozen as F  # noqa: E402

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'resonant_bridge_orbit.json')


def _case():
    return F.load_case(DATA, P)


def _record(x0):
    d = _case()
    sim = P.Simulator(d['ckt'], d['T'], d['gates'])
    r = sim.transient(d['T'], x0=x0, key0=d['key0'], record=True, nsamp=d['nsamp'], gv0=d['gv0'])
    return sim, r


def test_recorded_orbit():
    """one period recorded from the returned state: the audit passes"""
    d = _case()
    sim, r = _record(d['x0'])
    au = r.audit()
    assert au['ok'], 'audit %r' % au
    # the case is the one the test is about: Q3.bd turns on with zero stored charge inside the period
    assert any(ch[:3] == ('Q3.bd', 0, 1) for ev in r.events for ch in ev['changes']), \
        'Q3.bd does not turn on in the period'
    print('[PASS] recorded orbit audits ok (%d events)' % len(r.events))


def test_sign_symmetric():
    """every stored charge that is zero up to round-off (|q| < 1e-20 C) set to +1e-29 C or -1e-29 C: the same
    verdict (ok)"""
    d = _case()
    sim0 = P.Simulator(d['ckt'], d['T'], d['gates'])
    names = list(sim0.state_names)
    iq = [i for i, nm in enumerate(names) if nm.endswith('.bd.q') or (nm.startswith('D') and nm.endswith('.q'))]
    zero_q = [i for i in iq if abs(d['x0'][i]) < 1e-20]
    # the state must contain the round-off charges this test flips, Q3.bd.q among them (else it tests nothing)
    assert names.index('Q3.bd.q') in zero_q, [(names[i], d['x0'][i]) for i in iq]
    verdicts = {}
    for sgn in (+1.0, -1.0):
        x = np.array(d['x0'], float)
        for i in zero_q:
            x[i] = sgn * 1e-29
        _, r = _record(x)
        au = r.audit()
        verdicts[sgn] = (au['ok'], au['i_diode'])
    oks = {k: v[0] for k, v in verdicts.items()}
    assert all(oks.values()), verdicts
    print('[PASS] audit verdict independent of the sign of round-off charges: %r' % verdicts)


def test_diode_at_rest():
    from tests.core.test_sliding import clamp
    for vin in (3.0, 5.0):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            r = clamp(vin, lambda c: c.Limiter('lim', 'v(out)', 0, 1)).steady_state(nsamp=8)
        assert r.audit()['ok'] and r.audit()['reverse_charge'] == 0.0 and not caught, (r.audit(), [str(w.message) for w in caught])
    print('[PASS] an ideal diode at rest does not conduct in reverse')


def main():
    test_recorded_orbit()
    test_sign_symmetric()
    test_diode_at_rest()
    print('ALL AUDIT CHARGE-ZERO TESTS PASSED.')


if __name__ == '__main__':
    main()
