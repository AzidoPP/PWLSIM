"""Dual-engine selector, fallback, pickling, parity, and SweepPool thread vs process tests."""
from __future__ import annotations

import os
import pickle
import sys
import warnings


import numpy as np
import pwlsim as P
import pwlsim.result as R
from tests.support.circuits import greinacher, lcc_fb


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


def assert_allclose_rel(a, b, rtol, atol, label):
    va = float(a)
    vb = float(b)
    err = abs(va - vb)
    lim = atol + rtol * max(abs(va), abs(vb))
    assert err <= lim, f'{label}: {va!r} vs {vb!r} (err={err:.3e}, lim={lim:.3e})'


def test_backend_api_and_fallbacks():
    assert P.cpp_available() is True
    orig = P.get_backend()
    try:
        for mode, exp in (('python', False), ('cpp', True), ('auto', True)):
            assert P.set_backend(mode) == mode
            assert P.get_backend() == mode
            ckt, gates, T, _ = greinacher()
            sim = P.Simulator(ckt, T, gates, steps=80)
            assert sim._use_cpp() is exp, f'global backend={mode}: _use_cpp={sim._use_cpp()}'

        try:
            P.set_backend('invalid-engine')
            raise AssertionError('expected ValueError for invalid backend')
        except ValueError:
            pass

        # Per-instance override ignores global preference
        P.set_backend('python')
        ckt, gates, T, _ = greinacher()
        assert P.Simulator(ckt, T, gates, steps=80, backend='cpp')._use_cpp() is True

        P.set_backend('cpp')
        assert P.Simulator(ckt, T, gates, steps=80, backend='python')._use_cpp() is False

        # Automatic fallback to Python for opt-in diagnostic modes / monkeypatched hooks
        os.environ['PWLSIM_CANONICAL_PEAKS'] = '1'
        try:
            assert P.Simulator(ckt, T, gates, steps=80)._use_cpp() is False
        finally:
            os.environ.pop('PWLSIM_CANONICAL_PEAKS', None)

        os.environ['PWLSIM_EVENT_SEARCH'] = 'bisection'
        try:
            assert P.Simulator(ckt, T, gates, steps=80)._use_cpp() is False
        finally:
            os.environ.pop('PWLSIM_EVENT_SEARCH', None)

        sim_m = P.Simulator(ckt, T, gates, steps=80)
        assert sim_m._use_cpp() is True
        # restore the class attribute itself (the staticmethod descriptor); restoring the unwrapped
        # function would turn it into a bound method and break every later Python-backend fourier()
        orig_desc = R.Result.__dict__['_fourier_solve']
        orig_fs = R.Result._fourier_solve
        try:
            R.Result._fourier_solve = staticmethod(lambda *a, **kw: orig_fs(*a, **kw))
            assert sim_m._use_cpp() is False
        finally:
            R.Result._fourier_solve = orig_desc
        assert sim_m._use_cpp() is True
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
        assert sim_py._use_cpp() is False
        assert sim_cp._use_cpp() is True

        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            tr_py = sim_py.transient(n_tr * T, nsamp=120)
            tr_cp = sim_cp.transient(n_tr * T, nsamp=120)
            ss_py = sim_py.steady_state(tol=1e-10, nsamp=200)
            ss_cp = sim_cp.steady_state(tol=1e-10, nsamp=200)

        # Round-off bound of the comparison.  Both backends are exact (event-driven exponential propagation), so their
        # difference is rounding, amplified by the problem (stiff modes, event times, the orbit's slow dc mode).  That
        # amplification is measured on the reference itself: the Python engine with one step more per period takes a
        # different rounding path through the same exact solution, and its distance d_ref to the first Python run is
        # one sample of the round-off scatter.  The C++ result is another sample, so |cpp - py| is bounded by a small
        # multiple of d_ref (8: margin for the scatter of one sample); 1e-10 (scaled state) stays the requirement
        # wherever the scatter is smaller.  A real change (wrong event, lost accuracy) exceeds the scatter by orders.
        sim_py2 = P.Simulator(ckt, T, gates, steps=steps + 1, backend='python')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            tr_py2 = sim_py2.transient(n_tr * T, nsamp=120)
            ss_py2 = sim_py2.steady_state(tol=1e-10, nsamp=200)
        sc = sim_py._scales()
        d_tr = float(np.max(np.abs(tr_py2.x1 - tr_py.x1) / sc))
        d_ss = float(np.max(np.abs(ss_py2.x0 - ss_py.x0) / sc))
        assert len(tr_py2.events) == len(tr_py.events)
        e_tr = float(np.max(np.abs(tr_cp.x1 - tr_py.x1) / sc))
        e_ss = float(np.max(np.abs(ss_cp.x0 - ss_py.x0) / sc))
        print(f'  {name}: transient |cpp-py| {e_tr:.2e} (reference scatter {d_tr:.2e}), '
              f'orbit {e_ss:.2e} (scatter {d_ss:.2e})')
        assert e_tr < max(1e-10, 8.0 * d_tr), (name, e_tr, d_tr)
        assert len(tr_cp.events) == len(tr_py.events)
        assert abs(tr_cp.t1 - tr_py.t1) == 0.0

        assert e_ss < max(1e-10, 8.0 * d_ss), (name, e_ss, d_ss)
        # avg(Cs.v) of lcc_fb is ~1e-11 V on a 30 V signal: its value moves with the slow dc mode of the
        # orbit, which each solver fixes only to its own tol=1e-10 (scaled x0 differs by ~7e-11, worth
        # ~2e-12 V here). Compare the evaluation on ONE orbit: the Python engine re-integrates one period
        # from the C++ orbit start, so the check measures the C++ evaluation, not the orbit conditioning.
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            ref_py = P.Simulator(ckt, T, gates, steps=steps, backend='python').transient(
                T, x0=np.array(ss_cp.x0), key0=ss_cp.key_start, nsamp=200)
        # the same scatter measure for the one-period evaluation (step + 1 on the same orbit start): avg(Cs.v) of
        # lcc_fb is a near-zero difference of large charges, its absolute rounding scatter (~1e-11 V on Linux's
        # OpenBLAS kernels) exceeds a fixed 1e-12 V; the bound is 8 x that scatter, at least the old 1e-12
        # measured over three step counts, not one: with the minimal-coordinate propagation the scatter fell
        # ~7 x (spread of avg(Cs.v) over steps 118..126 from 4e-11 to 6e-12 V) and a single pair of rounding paths
        # can land far inside the spread (3.5e-13 V for steps 120 / 121, the C++ value lying 3.3e-12 V away, inside
        # the spread); the bound stays 8 x the scatter
        d_avg = 0.0
        for extra in (1, 2, 3):
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                ref_py2 = P.Simulator(ckt, T, gates, steps=steps + extra, backend='python').transient(
                    T, x0=np.array(ss_cp.x0), key0=ss_cp.key_start, nsamp=200)
            d_avg = max(d_avg, abs(float(ref_py2.avg(sig_v)) - float(ref_py.avg(sig_v))))
        print(f'  {name}: avg {sig_v} |cpp-py| {abs(float(ss_cp.avg(sig_v)) - float(ref_py.avg(sig_v))):.2e} '
              f'(scatter {d_avg:.2e})')
        assert_allclose_rel(ss_cp.avg(sig_v), ref_py.avg(sig_v), 1e-10, max(1e-12, 8.0 * d_avg), f'{name} avg')
        assert_allclose_rel(ss_cp.rms(sig_i), ss_py.rms(sig_i), 1e-10, 1e-12, f'{name} rms')
        pk_py, pk_cp = ss_py.peak(sig_v), ss_cp.peak(sig_v)
        for pk_k in ('min', 'max', 't_min', 't_max'):
            assert_allclose_rel(pk_cp[pk_k], pk_py[pk_k], 1e-10, 1e-12, f'{name} peak {pk_k}')
        f_py = ss_py.fourier(sig_v, 20)
        f_cp = ss_cp.fourier(sig_v, 20)
        assert np.max(np.abs(f_cp - f_py)) < 1e-10 * max(1.0, float(np.max(np.abs(f_py))))
        assert ss_cp.balance()['rel'] < 1e-10

        t_py, y_py = ss_py.wave(sig_i)
        t_cp, y_cp = ss_cp.wave(sig_i)
        assert t_py.shape == t_cp.shape
        assert np.max(np.abs(t_cp - t_py)) < 1e-15 * max(1.0, T)
        assert np.max(np.abs(y_cp - y_py)) < 1e-9 * max(1.0, float(np.max(np.abs(y_py))))
        assert len(ss_cp.events) == len(ss_py.events)
    print('[PASS] In-process Python vs C++ parity on greinacher & lcc_fb')


def test_pickle_roundtrip():
    ckt, gates, T, _ = lcc_fb()
    sim = P.Simulator(ckt, T, gates, steps=100, backend='cpp')
    assert sim._use_cpp() is True
    res = sim.steady_state(tol=1e-10, nsamp=120)

    sim2 = pickle.loads(pickle.dumps(sim))
    assert sim2._use_cpp() is True
    res2 = sim2.steady_state(x0=res.x0, key0=res.key_start, tol=1e-10, nsamp=120)
    sc = sim._scales()
    assert np.max(np.abs(res2.x0 - res.x0) / sc) < 1e-12

    res_p = pickle.loads(pickle.dumps(res))
    assert_allclose_rel(res_p.avg('Cs.v'), res.avg('Cs.v'), 1e-12, 1e-12, 'pickled avg')
    assert_allclose_rel(res_p.rms('Lr.i'), res.rms('Lr.i'), 1e-12, 1e-12, 'pickled rms')
    assert_allclose_rel(res_p.peak('Cs.v')['max'], res.peak('Cs.v')['max'], 1e-12, 1e-12, 'pickled peak')
    # the unpickled result re-evaluates its pieces in a fresh engine (power tables built from empty, other chunking:
    # another chunking), so the coefficients agree to rounding relative to their own scale (|F| ~ 22 V here; measured
    # 5.6-6.5e-13 absolute on Windows, above 1e-12 on Linux)
    f_p, f_0 = res_p.fourier('Cs.v', 20), res.fourier('Cs.v', 20)
    assert np.max(np.abs(f_p - f_0)) < 1e-12 * max(1.0, float(np.max(np.abs(f_0))))
    assert_allclose_rel(res_p.balance()['rel'], res.balance()['rel'], 1e-12, 1e-15, 'pickled balance')
    t1, y1 = res.wave('Lr.i')
    t2, y2 = res_p.wave('Lr.i')
    assert np.array_equal(t1, t2) and np.allclose(y1, y2, rtol=1e-13, atol=1e-13)
    assert len(res_p.events) == len(res.events)
    print('[PASS] Pickle roundtrip for C++ Simulator & CppResult')


def _compare_sweep_outputs(ref, got, tol=1e-9, tag='sweep'):
    assert len(ref) == len(got)
    for i, (r, g) in enumerate(zip(ref, got)):
        assert bool(r) and bool(g), f'{tag}[{i}] failed: ref={r}, got={g}'
        assert np.allclose(g['x0'], r['x0'], rtol=tol, atol=tol), f'{tag}[{i}] x0 mismatch'
        assert_allclose_rel(g['Lr_rms'], r['Lr_rms'], tol, 1e-12, f'{tag}[{i}] Lr_rms')
        assert_allclose_rel(g['Cs_peak'], r['Cs_peak'], tol, 1e-12, f'{tag}[{i}] Cs_peak')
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
