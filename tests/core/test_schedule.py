"""The scheduled changes of a run: a source step half a time tolerance before a gate edge acts at the edge, also where a sliding
segment ends there.

    python -B -m tests.core.test_schedule"""
import pwlsim as P
from tests.core.test_sliding import buck


def test_source_step_at_an_edge():
    T, width = 1e-5, 1e-9 * 1e-5
    load = P.PWL([0.0, 0.5 * T - 0.5 * width, 0.5 * T - 0.5 * width, T], [0.1, 0.1, 0.4, 0.4])
    r = buck('cpp', load).transient(3 * T, nsamp=4)
    before = [e for e in r.events if e['t'] < 1.4 * T]
    assert before[-1]['kind'] == 'sliding', 'no segment ends at the edge'
    at = [e for e in r.events if abs(e['t'] - 1.5 * T) <= 2 * width]
    assert any(e['kind'] == 'gate' and abs(e['t'] - 1.5 * T) < 0.1 * width for e in at), at
    assert abs(at[0]['t'] - 1.5 * T) < 0.1 * width, 'the step of the load is an instant of its own: %r' % at


if __name__ == '__main__':
    test_source_step_at_an_edge()
    print('ok')
