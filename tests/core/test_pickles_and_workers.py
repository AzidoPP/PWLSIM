"""Pickles and sweep workers: a simulator from its pickle solves the same orbit, a result from its pickle answers every query as
the original does, in another process too (one configuration in binary64, the precise flow, a sliding segment), a pickle of
another object layout is refused, and the workers of a SweepPool, processes and threads, give the results of one worker.

    python -B -m tests.core.test_pickles_and_workers"""
from __future__ import annotations

import os
import pickle
import subprocess
import sys

import numpy as np

import pwlsim as P
from tests.support import bars, internals
from tests.core.test_record_pieces import held
from tests.repro import circuits, mp_reference
from tests.support.circuits import lcc_fb
from tests.support.outcomes import assert_same_outcome
from tests.support.paths import REPO, TMP


def build_lcc():
    ckt, gates, T, _ = lcc_fb()
    return P.Simulator(ckt, T, gates, steps=100)


def measure_lcc(res, point):
    return dict(
        x0=np.asarray(res.x0, dtype=float).copy(),
        key0=tuple(res.key_start),
        iterations=int(res.info['iterations']),
        Lr_rms=float(res.rms('Lr.i')),
        Cs_peak=float(res.peak('Cs.v')['max']),
        bal_rel=float(res.balance()['rel']),
        losses=dict(res.losses()),
    )


def _state_deviation(a, b, sc):
    """largest |a - b| of a state vector, each component relative to its own scale (the simulator's)"""
    return float(np.max(np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float)) / sc))


def answers(result):
    """{query: numbers} of everything a result answers"""
    names = [n for n in result.observations.output_names if n.endswith(('.v', '.i'))]
    out = {'balance': sorted(result.balance().items()), 'events': [(e['t'], e['piece'], str(sorted(e['changes']))) for e in result.events]}
    for n in names:
        out[n] = [result.avg(n), result.rms(n), result.value(n), result.value(n, 'end'), *result.extrema(n),
                  *np.abs(result.fourier(n, 5)), *result.wave(n)[1], *result.integral_wave(n)[1]]
    out['audit'] = [v for v in result.audit().values()]
    out['split'] = [result.split(n) for n in result.sw_names]
    for p in result.pieces:
        out[p.index] = [p.keys, p.kind, *result.state_at(p, [0.0, 0.4 * p.duration, p.duration]).ravel()]
        for side in range(len(p.keys)):
            out[p.index, side] = [*result.piece_configuration(p, side).M.ravel(), *result.piece_configuration(p, side).Cev.ravel()]
    return out


def differing(a, b):
    """the queries whose answers differ: numbers by more than bars.TOOL_RESOLUTION of the largest of the query"""
    assert a.keys() == b.keys()
    bad = []
    for key in a:
        x, y = a[key], b[key]
        if x == y:
            continue
        numbers = [[v for v in z if isinstance(v, (float, np.floating))] for z in (x, y)]
        scale = max([abs(v) for v in numbers[0]] + [1e-300])
        if len(numbers[0]) != len(numbers[1]) or len(x) != len(y) or not np.allclose(
                numbers[0], numbers[1], rtol=0.0, atol=bars.TOOL_RESOLUTION * scale):
            bad.append((key, x, y))
    return bad


def recorded():
    """{name: result}: an orbit in binary64, tables from the exact stamps, the pair trajectory, sliding on one surface"""
    ckt, gates, T, _ = lcc_fb()
    binary = P.Simulator(ckt, T, gates, steps=100).steady_state(tol=1e-10, nsamp=60)
    stamps = P.Simulator(ckt, T, gates, steps=100, precision='full').transient(T, nsamp=30)
    elements, pump_gates, period = circuits.pump(1e-9)
    pump = P.Simulator(mp_reference.to_pwlsim(P, elements), period, pump_gates, precision='full').steady_state()
    return dict(binary=binary, stamps=stamps, pair=pump, sliding=held('required')[0])


CHILD = """
import pickle, sys
from tests.core.test_pickles_and_workers import answers
results = pickle.load(open(sys.argv[1], 'rb'))
pickle.dump({name: answers(r) for name, r in results.items()}, open(sys.argv[2], 'wb'))
"""


def test_result_in_another_process():
    """a result written here and read in a fresh process gives the same answers, and so does a pickle of the pickle"""
    results = recorded()
    for name, kind in dict(binary='ordinary', stamps='stepped', pair='precise', sliding='sliding').items():
        assert kind in internals.piece_kinds(results[name]), (name, internals.piece_kinds(results[name]))
    want = {name: answers(r) for name, r in results.items()}
    TMP.mkdir(parents=True, exist_ok=True)
    files = [str(TMP / ('pickles_%d_%s' % (os.getpid(), which))) for which in ('results', 'answers')]
    try:
        with open(files[0], 'wb') as f:
            pickle.dump(results, f)
        subprocess.run([sys.executable, '-B', '-c', CHILD, *files], check=True, cwd=REPO)
        with open(files[1], 'rb') as f:
            got = pickle.load(f)
    finally:
        for name in files:
            if os.path.exists(name):
                os.remove(name)
    for name, r in results.items():
        assert not differing(want[name], got[name]), (name, differing(want[name], got[name])[:2])
        twice = pickle.loads(pickle.dumps(pickle.loads(pickle.dumps(r))))
        assert not differing(want[name], answers(twice)), name
        assert twice.code_stamp() == r.code_stamp(), name
    print('[PASS] results of binary64, precise and sliding pieces read in another process: every query as the original')


def test_a_result_keeps_its_circuit():
    """a value of the circuit changed after a run reaches neither the result nor its pickle"""
    c = P.Circuit()
    c.V('V', 'a', '0', 10.0)
    c.R('R', 'a', 'b', 10.0)
    c.C('C', 'b', '0', 1e-6)
    sim = P.Simulator(c, 1e-5, {})
    result = sim.transient(1e-5, nsamp=5)
    rate = result.piece_configuration(result.pieces[0]).M[0, 0]
    want = answers(result)
    c.set('C', 3e-6)
    sim.transient(1e-5)
    for r in (result, pickle.loads(pickle.dumps(result))):
        assert abs(r.piece_configuration(r.pieces[0]).M[0, 0] + 1e5) <= 1e-9 and rate == -1e5, r
        assert not differing(want, answers(r))
    print('[PASS] a result and its pickle keep the circuit they were recorded on')


def test_pickle_roundtrip():
    ckt, gates, T, _ = lcc_fb()
    sim = P.Simulator(ckt, T, gates, steps=100)
    res = sim.steady_state(tol=1e-10, nsamp=120)

    sim2 = pickle.loads(pickle.dumps(sim))
    res2 = sim2.steady_state(x0=res.x0, key0=res.key_start, tol=1e-10, nsamp=120)
    # an unpickled simulator / result re-evaluates in a fresh engine (power tables built from empty, other chunking):
    # two computations of one result, bars.TOOL_RESOLUTION of the signal's scale (tests/support/bars.py)
    sc = internals.scales(sim)
    assert_same_outcome(res, res2, 'unpickled simulator')
    assert _state_deviation(res2.x0, res.x0, sc) <= bars.TOOL_RESOLUTION

    # a pickle that states another object layout, or none, is refused by name before its state is built
    build, (cls, layout), _ = sim.__reduce_ex__(pickle.HIGHEST_PROTOCOL)

    class Scaled(P.Simulator):
        def __init__(self, circuit, period, *, scale):
            super().__init__(circuit, scale * period)

    class Fixed(P.Simulator):
        def __init__(self):
            super().__init__(ckt, T, gates)

    for attempt, named in ((lambda: build(cls, layout + 1), 'layout'), (lambda: cls.__new__(cls), 'layout'),
                           (P.Simulator, 'missing ckt and T'),
                           (lambda: Scaled.__new__(Scaled), 'missing circuit and period and scale')):
        try:
            attempt()
        except P.InputError as err:
            assert 'layout' in str(err) and named in str(err), err
        else:
            raise AssertionError('a pickle of another layout was accepted')
    assert Fixed().T == T, 'a subclass that needs no arguments'
    print('[PASS] an unpickled simulator solves the same orbit, another object layout is refused')


def _compare_sweep_outputs(ref, got, tag='sweep'):
    # sequential vs process vs thread workers (other caches, other warm starts): two computations of one result,
    # bars.TOOL_RESOLUTION of the signal's scale (tests/support/bars.py)
    assert len(ref) == len(got)
    for i, (r, g) in enumerate(zip(ref, got)):
        assert bool(r) and bool(g), f'{tag}[{i}] failed: ref={r}, got={g}'
        bars.assert_agree(g['x0'], r['x0'], f'{tag}[{i}] x0')
        bars.assert_agree(g['Lr_rms'], r['Lr_rms'], f'{tag}[{i}] Lr_rms')
        bars.assert_agree(g['Cs_peak'], r['Cs_peak'], f'{tag}[{i}] Cs_peak')
        # an identity of one result (energy balance), not a comparison of two computations
        assert g['bal_rel'] < 1e-9


def test_sweep_pool_parity():
    spec_cpp = (os.path.abspath(__file__), 'build_lcc')
    spec_meas = (os.path.abspath(__file__), 'measure_lcc')

    # Sweep 1: Vin x T (ConfigurationCache sharing across Vin/T, gates recomputed via schedule)
    pts_vin_t = [
        {
            'Vin': float(vin),
            'T': float(1.0 / f),
            'gates': P.fullbridge(1.0 / f, dead=100e-9),
            'kw': {'tol': 1e-9, 'nsamp': 100},
        }
        for vin in (42.0, 46.0, 50.0, 54.0)
        for f in (95e3, 100e3, 105e3)
    ]

    with P.SweepPool(spec_cpp, workers=1, measure=spec_meas) as p_seq:
        assert p_seq.mode == 'local'
        out_seq = p_seq.map(pts_vin_t, warm=True)
    with P.SweepPool(spec_cpp, workers=2, measure=spec_meas, mode='process') as p_proc:
        assert p_proc.mode == 'process'
        out_proc = p_proc.map(pts_vin_t, warm=True)
    with P.SweepPool(spec_cpp, workers=2, measure=spec_meas, mode='thread') as p_thr:
        assert p_thr.mode == 'thread'
        out_thr, inf_thr = p_thr.map(pts_vin_t, warm=True, info=True)

    _compare_sweep_outputs(out_seq, out_proc, tag='Vin_x_T_proc')
    _compare_sweep_outputs(out_seq, out_thr, tag='Vin_x_T_thr')
    assert len({d.get('tid') for d in inf_thr}) >= 1
    assert max(d['cache'] for d in inf_thr if d['cache'] is not None) > 0

    # Sweep 2: Lr x Cs (element values change -> triggers net.version rebuild + g_fingerprint reuse)
    pts_lr_cs = [
        {
            'Lr': float(lr),
            'Cs': float(cs),
            'kw': {'tol': 1e-9, 'nsamp': 100},
        }
        for lr in (9.5e-6, 10.0e-6, 10.5e-6)
        for cs in (450e-9, 470e-9, 490e-9)
    ]

    with P.SweepPool(spec_cpp, workers=1, measure=spec_meas) as p_seq2:
        lr_seq = p_seq2.map(pts_lr_cs, warm=True)
    with P.SweepPool(spec_cpp, workers=2, measure=spec_meas, mode='process') as p_proc2:
        lr_proc = p_proc2.map(pts_lr_cs, warm=True)
    with P.SweepPool(spec_cpp, workers=2, measure=spec_meas, mode='thread') as p_thr2:
        lr_thr = p_thr2.map(pts_lr_cs, warm=True)

    _compare_sweep_outputs(lr_seq, lr_proc, tag='Lr_x_Cs_proc')
    _compare_sweep_outputs(lr_seq, lr_thr, tag='Lr_x_Cs_thr')
    print('[PASS] SweepPool thread vs process vs sequential parity (Vin x T & Lr x Cs)')


def main():
    test_pickle_roundtrip()
    test_result_in_another_process()
    test_a_result_keeps_its_circuit()
    test_sweep_pool_parity()


if __name__ == '__main__':
    main()
