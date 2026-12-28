"""The propagator and power tables of the core's configuration cache, which grow while no configuration is built, stay within the
budget of the cache, that of the propagator in use aside.

    python -B -m tests.core.test_power_table"""
import pwlsim as P
from tests.support.circuits import greinacher


def test_budget(chunk=512, runs=6):
    circuit, gates, period, _ = greinacher()
    for cache_mb in (0.1, 0.3, 0.6):
        sim = P.Simulator(circuit, period, gates, chunk=chunk, cache_mb=cache_mb)
        use = []
        for _ in range(runs):
            sim.transient(period, nsamp=2)
            stats = sim.cache_stats()
            use.append(stats['payload_bytes']['active'] / (cache_mb * 2 ** 20))
            assert use[-1] <= 1.0 or stats['dyn'] == 1, (cache_mb, use)
        assert stats['dyn_evicted'] > 0 or cache_mb > 0.1, stats
        print('PASS budget %.1f MB: at most %.2f of it held after a run' % (cache_mb, max(use)))


if __name__ == '__main__':
    test_budget()
