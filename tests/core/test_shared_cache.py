"""Simulators that share one configuration cache (the threads of a SweepPool) each give the answers they give alone.

    python -B -m tests.core.test_shared_cache"""
import numpy as np

import pwlsim as P
from tests.support.bars import assert_agree


def filtered(law):
    """a source behind an RC low-pass of 1 ms"""
    c = P.Circuit()
    c.V('v', 'a', 0, law)
    c.R('r', 'a', 'b', 1e3)
    c.C('c', 'b', 0, 1e-6)
    return P.Simulator(c, 1e-3)


def end(sim):
    return sim.transient(1.3e-3).value('c.v', 'end')


def test_worker_with_another_source():
    """root and worker differ in the amplitude of their source, 1 V and 5 V: C.v is proportional to it"""
    for name, law in (('dc', P.DC), ('sine', lambda a: P.Sine(a, 1e3))):
        alone = end(filtered(law(1.0)))
        assert abs(alone) > 1e-2, name
        root, worker = filtered(law(1.0)), filtered(law(5.0))
        end(root)
        worker._attach_shared(root._synced_engine())
        assert_agree([end(worker), end(root)], np.array([5.0, 1.0]) * alone, '%s: worker and root' % name)
    print('[PASS] a worker keeps the source laws of its own circuit')


if __name__ == '__main__':
    test_worker_with_another_source()
