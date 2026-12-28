"""Simulators that share one configuration cache (the threads of a SweepPool) each give the answers they give alone: one whose
network, triggers or settings differ from the other's has a cache of its own.

    python -B -m tests.core.test_shared_cache"""
import math
import threading
import warnings

import numpy as np

import pwlsim as P
from tests.support.bars import assert_agree
from tests.support.outcomes import assert_same_outcome

T = 10e-6


def buck(source=24.0, load=3.0, level=20.0, **settings):
    """a buck converter with a ring at its switch node, whose switch also opens when the ring passes `level`"""
    c = P.Circuit()
    c.V('vin', 'in', 0, source)
    c.L('lp', 'in', 'a', 1e-9)
    c.SW('s', 'a', 'x', 1e-3, 1e6, 'g')
    c.C('cp', 'x', 'm', 1e-9)
    c.R('rp', 'm', 0, 1.0)
    c.D('d', 0, 'x', 0.7, 10e-3, math.inf)
    c.L('l', 'x', 'o', 22e-6)
    c.C('co', 'o', 0, 1e-6)
    c.R('rl', 'o', 0, load)
    sim = P.Simulator(c, T, {'g': [(0.0, 4e-6)]}, **dict(dict(precision='required'), **settings))
    sim.add_trigger('limit', 'v(o)', 'g', 0, 1, const=-level)
    return sim


def run(sim):
    return sim.transient(5 * T, nsamp=20)


def share(root, worker):
    run(root)
    worker._synced_engine().share_cache(root._synced_engine())


def test_equal_simulators_share():
    root, worker = buck(), buck()
    share(root, worker)
    assert worker.configuration_count() == root.configuration_count() > 0
    reference = run(buck())
    assert_same_outcome(run(worker), reference, 'worker')
    assert worker.configuration_count() == root.configuration_count(), 'built twice'
    worker.precision = 'full'
    count = root.configuration_count()
    run(worker)
    worker.clear_cache()
    assert root.configuration_count() == count > worker.configuration_count(), 'a worker of other settings holds the cache'
    print('[PASS] equal simulators share their configurations, until one of them changes a setting')


def test_different_simulators():
    """root and worker differ in one thing and run at the same time, several times: events and values as alone"""
    warnings.simplefilter('ignore')
    others = dict(trigger=dict(level=5.0), network=dict(load=6.0), source=dict(source=30.0),
                  sine=dict(source=P.Sine(4.0, 1 / T, offset=24.0)), precision=dict(precision='full'), fast=dict(precision='fast'),
                  step=dict(h=T / 777), n_osc=dict(n_osc=5), reduction=dict(reduce=False), levels=dict(levels=30))
    for name, change in others.items():
        alone = [run(buck()), run(buck(**change))]
        sims = [buck(), buck(**change)]
        share(*sims)
        results, errors = [[], []], []

        def work(k):
            try:
                for _ in range(4):
                    results[k].append(run(sims[k]))
            except Exception as error:  # noqa: BLE001 - raised below, in the main thread
                errors.append(error)
        threads = [threading.Thread(target=work, args=(k,)) for k in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert not errors, (name, errors)
        for k, who in enumerate(('root', 'worker')):
            for result in results[k]:
                assert_same_outcome(result, alone[k], '%s: %s' % (name, who))
                assert_agree([result.avg('l.i'), result.rms('co.v')], [alone[k].avg('l.i'), alone[k].rms('co.v')],
                             '%s: %s' % (name, who))
    print('[PASS] two threads, root and worker differing in %s: each as alone' % ', '.join(others))


def test_change_while_the_other_runs():
    """the worker changes its settings and triggers between its runs while the root runs in another thread"""
    warnings.simplefilter('ignore')
    root, worker = buck(), buck()
    trigger = worker.triggers[0]
    reference = run(buck())
    share(root, worker)
    seen, stop = [], threading.Event()

    def work():
        while not stop.is_set():
            seen.append(run(root))
    thread = threading.Thread(target=work)
    thread.start()
    try:
        for precision, h, level in (('fast', T / 200, 20.0), ('required', T / 777, 5.0), ('full', T / 200, 5.0),
                                    ('required', T / 200, 20.0)) * 3:
            worker.precision, worker.h_base, trigger.const = precision, h, -level
            assert_same_outcome(run(worker), run(buck(precision=precision, h=h, level=level)), 'worker')
    finally:
        stop.set()
        thread.join()
    assert seen
    for result in seen:
        assert_same_outcome(result, reference, 'root')
    print('[PASS] %d runs of the root while the worker changed settings and triggers: all as alone' % len(seen))


def test_worker_with_another_source():
    """root and worker differ in the amplitude of their source, 1 V and 5 V: C.v is proportional to it"""
    def filtered(law):
        c = P.Circuit()
        c.V('v', 'a', 0, law)
        c.R('r', 'a', 'b', 1e3)
        c.C('c', 'b', 0, 1e-6)
        return P.Simulator(c, 1e-3)

    def end(sim):
        return sim.transient(1.3e-3).value('c.v', 'end')
    for name, law in (('dc', P.DC), ('sine', lambda a: P.Sine(a, 1e3))):
        alone = end(filtered(law(1.0)))
        assert abs(alone) > 1e-2, name
        root, worker = filtered(law(1.0)), filtered(law(5.0))
        end(root)
        worker._synced_engine().share_cache(root._synced_engine())
        assert_agree([end(worker), end(root)], np.array([5.0, 1.0]) * alone, '%s: worker and root' % name)
    print('[PASS] a worker keeps the source laws of its own circuit')


if __name__ == '__main__':
    test_equal_simulators_share()
    test_different_simulators()
    test_change_while_the_other_runs()
    test_worker_with_another_source()
