"""Dual-engine selector, fallback, pickling, parity, and SweepPool thread vs process tests."""
from __future__ import annotations

import os
import pickle
import sys
import warnings


import numpy as np
import pwlsim as P
from tests.support import bars, internals
from tests.support.circuits import greinacher, lcc_fb
from tests.support.outcomes import assert_same_outcome


def build_lcc_cpp():
    ckt, gates, T, _ = lcc_fb()
    return P.Simulator(ckt, T, gates, steps=100, backend='cpp')


def build_lcc_py():
    ckt, gates, T, _ = lcc_fb()
    return P.Simulator(ckt, T, gates, steps=100, backend='python')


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


def _assert_phasors_agree(a, b, label):
    """Fourier coefficients: |a - b| against the largest coefficient magnitude, bars.TOOL_RESOLUTION"""
    a, b = np.asarray(a), np.asarray(b)
    assert a.shape == b.shape, (label, a.shape, b.shape)
    bars.assert_agree(np.abs(a - b), np.zeros(a.shape), label, scale=bars.scale_of(np.abs(a), np.abs(b)))


def test_backend_api_and_fallbacks():
    assert P.cpp_available() is True
    orig = P.get_backend()
    try:
        for mode, exp in (('python', False), ('cpp', True), ('auto', True)):
            assert P.set_backend(mode) == mode
            assert P.get_backend() == mode
            ckt, gates, T, _ = greinacher()
            sim = P.Simulator(ckt, T, gates, steps=80)
            assert internals.uses_cpp(sim) is exp, f'global backend={mode}: uses_cpp={internals.uses_cpp(sim)}'

        try:
            P.set_backend('invalid-engine')
            raise AssertionError('expected ValueError for invalid backend')
        except ValueError:
            pass

        # Per-instance override ignores global preference
        P.set_backend('python')
        ckt, gates, T, _ = greinacher()
        assert internals.uses_cpp(P.Simulator(ckt, T, gates, steps=80, backend='cpp')) is True

        P.set_backend('cpp')
        assert internals.uses_cpp(P.Simulator(ckt, T, gates, steps=80, backend='python')) is False

        # Fallback to Python for a Python-only option
        os.environ['PWLSIM_CANONICAL_PEAKS'] = '1'
        try:
            assert internals.uses_cpp(P.Simulator(ckt, T, gates, steps=80)) is False
        finally:
            os.environ.pop('PWLSIM_CANONICAL_PEAKS', None)
    finally:
        P.set_backend(orig)
    print('[PASS] Backend selector API, per-instance override, and auto fallbacks')


def test_inprocess_parity():
    configs = [
        ('greinacher', greinacher()[:3], 80, 'Cd1.v', 'Lsrc.i', 6),
        ('lcc_fb', lcc_fb()[:3], 120, 'Cs.v', 'Lr.i', 4),
    ]
    for name, (ckt, gates, T), steps, sig_v, sig_i, n_tr in configs:
        sim_py = P.Simulator(ckt, T, gates, steps=steps, backend='python')
        sim_cp = P.Simulator(ckt, T, gates, steps=steps, backend='cpp')
        assert internals.uses_cpp(sim_py) is False
        assert internals.uses_cpp(sim_cp) is True

        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            tr_py = sim_py.transient(n_tr * T, nsamp=120)
            tr_cp = sim_cp.transient(n_tr * T, nsamp=120)
            ss_py = sim_py.steady_state(tol=1e-10, nsamp=200)
            ss_cp = sim_cp.steady_state(tol=1e-10, nsamp=200)

        # Two backends, two computations of one exact (event-driven exponential) result: they differ by rounding,
        # amplified by the problem (stiff modes, event times, the orbit's slow dc mode).  Every value is compared within
        # bars.TOOL_RESOLUTION of its signal's scale (tests/support/bars.py); the discrete outcome is exact.
        sc = internals.scales(sim_py)
        assert_same_outcome(tr_py, tr_cp, name + ' transient')
        assert_same_outcome(ss_py, ss_cp, name + ' orbit')
        e_tr = _state_deviation(tr_cp.x1, tr_py.x1, sc)
        e_ss = _state_deviation(ss_cp.x0, ss_py.x0, sc)
        print(f'  {name}: transient |cpp-py| {e_tr:.2e}, orbit {e_ss:.2e} (state scale)')
        assert e_tr <= bars.TOOL_RESOLUTION, (name, e_tr)
        assert e_ss <= bars.TOOL_RESOLUTION, (name, e_ss)
        bars.assert_agree(tr_cp.t1, tr_py.t1, f'{name} t1', scale=n_tr * T)

        # avg(Cs.v) of lcc_fb is a near-zero mean of a 30 V swing: compared against the swing, not against itself
        pk_py, pk_cp = ss_py.peak(sig_v), ss_cp.peak(sig_v)
        v_scale = bars.scale_of(pk_py['min'], pk_py['max'])
        bars.assert_agree(ss_cp.avg(sig_v), ss_py.avg(sig_v), f'{name} avg', scale=v_scale)
        t_py, y_py = ss_py.wave(sig_i)
        t_cp, y_cp = ss_cp.wave(sig_i)
        i_scale = bars.scale_of(y_py, y_cp)
        bars.assert_agree(ss_cp.rms(sig_i), ss_py.rms(sig_i), f'{name} rms', scale=i_scale)
        for pk_k in ('min', 'max'):
            bars.assert_agree(pk_cp[pk_k], pk_py[pk_k], f'{name} peak {pk_k}', scale=v_scale)
        for pk_k in ('t_min', 't_max'):
            bars.assert_agree(pk_cp[pk_k], pk_py[pk_k], f'{name} peak {pk_k}', scale=T)
        _assert_phasors_agree(ss_cp.fourier(sig_v, 20), ss_py.fourier(sig_v, 20), f'{name} fourier')
        # an identity of one result (energy balance of the C++ orbit), not a comparison of two computations
        assert ss_cp.balance()['rel'] < 1e-10

        # wave() times include the event instants each backend finds itself: two computations, scale T
        assert t_py.shape == t_cp.shape
        bars.assert_agree(t_cp, t_py, f'{name} wave t', scale=T)
        bars.assert_agree(y_cp, y_py, f'{name} wave y', scale=i_scale)
    print('[PASS] In-process Python vs C++ parity on greinacher & lcc_fb')


def test_pickle_roundtrip():
    ckt, gates, T, _ = lcc_fb()
    sim = P.Simulator(ckt, T, gates, steps=100, backend='cpp')
    assert internals.uses_cpp(sim) is True
    res = sim.steady_state(tol=1e-10, nsamp=120)

    sim2 = pickle.loads(pickle.dumps(sim))
    assert internals.uses_cpp(sim2) is True
    res2 = sim2.steady_state(x0=res.x0, key0=res.key_start, tol=1e-10, nsamp=120)
    # an unpickled simulator / result re-evaluates in a fresh engine (power tables built from empty, other chunking):
    # two computations of one result, bars.TOOL_RESOLUTION of the signal's scale (tests/support/bars.py)
    sc = internals.scales(sim)
    assert_same_outcome(res, res2, 'unpickled simulator')
    assert _state_deviation(res2.x0, res.x0, sc) <= bars.TOOL_RESOLUTION

    res_p = pickle.loads(pickle.dumps(res))
    pk = res.peak('Cs.v')
    v_scale = bars.scale_of(pk['min'], pk['max'])
    t1, y1 = res.wave('Lr.i')
    t2, y2 = res_p.wave('Lr.i')
    i_scale = bars.scale_of(y1, y2)
    # avg(Cs.v) is a near-zero mean of the swing: compared against the swing
    bars.assert_agree(res_p.avg('Cs.v'), res.avg('Cs.v'), 'pickled avg', scale=v_scale)
    bars.assert_agree(res_p.rms('Lr.i'), res.rms('Lr.i'), 'pickled rms', scale=i_scale)
    bars.assert_agree(res_p.peak('Cs.v')['max'], pk['max'], 'pickled peak', scale=v_scale)
    _assert_phasors_agree(res_p.fourier('Cs.v', 20), res.fourier('Cs.v', 20), 'pickled fourier')
    # balance()['rel'] is already relative to the circuit's energy scale
    bars.assert_agree(res_p.balance()['rel'], res.balance()['rel'], 'pickled balance', scale=1.0)
    assert t1.shape == t2.shape
    bars.assert_agree(t2, t1, 'pickled wave t', scale=T)
    bars.assert_agree(y2, y1, 'pickled wave y', scale=i_scale)
    assert_same_outcome(res, res_p, 'pickled result')
    # a pickle that states another object layout, or none, is refused by name before its state is built
    build, (cls, layout), _ = sim.__reduce_ex__(pickle.HIGHEST_PROTOCOL)

    class Scaled(P.Simulator):
        def __init__(self, circuit, period, *, scale):
            super().__init__(circuit, scale * period)

    class Fixed(P.Simulator):
        def __init__(self):
            super().__init__(ckt, T, gates, backend='cpp')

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
    print('[PASS] Pickle roundtrip for C++ Simulator & CppResult')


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
    spec_cpp = (os.path.abspath(__file__), 'build_lcc_cpp')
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
    test_backend_api_and_fallbacks()
    test_inprocess_parity()
    test_pickle_roundtrip()
    test_sweep_pool_parity()
    print('ALL DUAL-BACKEND TESTS PASSED.')


if __name__ == '__main__':
    main()
