"""An LC tank over one million periods against cos(w t), C++ backend: the end state of an unrecorded run, and 100
samples of the capacitor voltage with its rms from a recorded one.

    python -B -m tests.core.test_long_run"""
import math

import numpy as np

import pwlsim as P

L = C = 1e-6
OMEGA = 1.0 / math.sqrt(L * C)
PERIOD = 2.0 * math.pi / OMEGA
PERIODS = 1_000_000


def tank(period, **settings):
    ckt = P.Circuit('LC')
    ckt.C('C1', 'n1', '0', C, v0=1.0)
    ckt.L('L1', 'n1', '0', L, i0=0.0)
    return P.Simulator(ckt, period, {}, backend='cpp', **settings)


def test_end_state():
    sim = tank(PERIOD, steps=16)
    t_end = PERIODS * PERIOD
    out = sim.transient(t_end, record=False)
    error = abs(out['x'][sim.state_names.index('C1.v')] - math.cos(OMEGA * t_end))
    assert sim.backend_stats()['python'] == 0 and error < 1e-6, error
    print('[PASS] %d periods, unrecorded: end voltage within %.1e of cos(w t)' % (PERIODS, error))


def test_sparse_record():
    """the period of the record is the whole span, so that nsamp samples spread over it; h keeps the tank's base step"""
    t_end = PERIODS * PERIOD
    sim = tank(t_end, h=PERIOD / 16)
    result = sim.transient(t_end, nsamp=100)
    t, v = result.samples('C1.v')
    error = float(np.max(np.abs(v - np.cos(OMEGA * t))))
    rms = abs(result.rms('C1.v') - 1.0 / math.sqrt(2.0))
    assert sim.backend_stats()['python'] == 0 and len(t) >= 100 and error < 1e-6 and rms < 1e-8, (len(t), error, rms)
    print('[PASS] %d periods, recorded on %d samples: voltage within %.1e, rms within %.1e'
          % (PERIODS, len(t), error, rms))


def main():
    test_end_state()
    test_sparse_record()
    print('ALL LONG-RUN TESTS PASSED.')


if __name__ == '__main__':
    main()
