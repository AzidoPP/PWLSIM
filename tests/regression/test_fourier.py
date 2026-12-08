# -*- coding: utf-8 -*-
"""pwlsim -- Result.fourier / harmonic_rms and expm_e with complex input.

Result.fourier evaluates each piece by the resolvent (M - jkw) X = rhs and falls back to the E-form, expm_e of the
complex matrix [[M - jkw, z_a], [0, 0]], where the resolvent is not accurate (Result.fourier_v2_affected reports the
pieces where the simpler residual test accepts a fallback).

References are independent of the code path under test:
F1  expm_e: complex scalar / 2x2 rotation generator (closed forms), stacked input; real input bit-identical to the
    stored values (test_fourier.expected.json).
F2  undamped LC tank whose frequency is exactly 3 w (M - 3jw singular), one-period transient: c_k in closed
    form (c_3 = V0/2, others 0); damped series RLC: closed form through the two eigenvalues.
F3  frozen converter netlists (tests/regression/frozen/*.json): a 10-stage full bridge (FB, 36 V, 0.5 kV), Greinacher (16S, 48 V, 10 kV, shift 0.35 T) and the FB control, Greinacher variant of the LCC tank (48 V, 0.5 kV), tapped primary with the idle section through 1e9 / 1e6 ohm.  Reference: the
    exact identity of a linear capacitor c_k(i_C) = j k w C c_k(v_C) (periodic orbit), Parseval (sum_k 2|c_k|^2 <= AC
    mean square of the exact time integral), the FFT of 2^16 uniform samples of the event-refined waveform, the
    stored harmonic rms values, and the consistency of fourier_v2_affected (its fallback count is a rounding-level
    threshold decision, not stored).
F4  method='eform' / 'resolvent', info=True; no numpy ComplexWarning anywhere.
"""
import json
import math
import os
import time
import warnings

import numpy as np

from tests.support import util as U
import pwlsim as P
from tests.support import frozen as FX

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'test_fourier.expected.json'),
          encoding='utf-8') as _f:
    REF = json.load(_f)


def fourier_nowarn(res, expr, nmax, **kw):
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        out = res.fourier(expr, nmax, **kw)
    cw = [w_ for w_ in wl if 'Casting complex' in str(w_.message) or 'ComplexWarning' in w_.category.__name__]
    return out, len(cw)


# ------------------------------------------------------------------ F1
def test_f1_expm_e():
    print('F1 expm_e with complex input')
    e = P.expm_e(np.array([[-1.0 - 2.0j]]), 1.0)[0, 0]
    ref = np.exp(-1 - 2j) - 1
    U.check('F1 expm_e([[-1-2j]], 1) = e^(-1-2j) - 1', abs(e - ref), 0.0, atol=1e-15)
    # rotation generator with a decay: M = [[a, -b], [b, a]] -> e^{Mt} = e^{at} [[cos bt, -sin bt], [sin bt, cos bt]]
    a_, b_, t_ = -3.0e4, 2.0e5, 7.3e-5
    for shift in (0.0, 1.7e5):
        M = np.array([[a_, -b_], [b_, a_]]) - 1j * shift * np.eye(2)
        E = P.expm_e(M, t_)
        R = math.exp(a_ * t_) * np.array([[math.cos(b_ * t_), -math.sin(b_ * t_)], [math.sin(b_ * t_), math.cos(b_ * t_)]])
        Ref = R * np.exp(-1j * shift * t_) - np.eye(2)
        U.check('F1 damped rotation, imaginary shift %.1e: max |E - closed form|' % shift, np.abs(E - Ref).max(), 0.0,
                atol=2e-13)
    # stacked input = individual calls
    Ms = np.stack([np.array([[a_, -b_], [b_, a_]]) - 1j * s_ * np.eye(2) for s_ in (0.0, 1e5, 3e5)])
    Es = P.expm_e(Ms, t_)
    Ei = np.stack([P.expm_e(m_, t_) for m_ in Ms])
    U.check('F1 stacked expm_e vs individual calls', np.abs(Es - Ei).max(), 0.0, atol=1e-13)
    # real input: bit-identical to the stored values
    rng = np.random.default_rng(3)
    for trial in range(4):
        M = rng.normal(size=(9, 9)) * 10.0 ** rng.integers(0, 8, size=(9, 9)) - np.diag(rng.uniform(1, 1e9, 9))
        U.check_true('F1 real matrix %d: bit-identical to the stored expm_e' % trial,
                     np.array_equal(P.expm_e(M, 1e-6), np.array(REF['expm_e_real'][trial])))


# ------------------------------------------------------------------ F2
def lc_case(R=0.0):
    T = 1e-5
    w = 2 * math.pi / T
    C = 1e-6
    w0 = 3 * w
    L = 1.0 / (w0 * w0 * C)
    V0 = 7.0
    ckt = P.Circuit('LC at 3w')
    ckt.C('C1', 'a', '0', C, v0=V0)
    if R > 0:
        ckt.L('L1', 'a', 'b', L)
        ckt.R('R1', 'b', '0', R)
    else:
        ckt.L('L1', 'a', '0', L)
    sim = P.Simulator(ckt, T, None)
    res = sim.transient(T, nsamp=400)
    return res, T, w, L, C, V0


def f_int(mu, T):
    """int_0^T e^{mu t} dt"""
    if abs(mu * T) < 1e-8:
        return T * (1 + mu * T / 2)
    return (np.exp(mu * T) - 1) / mu


def test_f2_closed_form():
    print('F2 LC tank exactly at 3 w (singular M - 3jw) and a damped RLC, closed forms')
    res, T, w, L, C, V0 = lc_case()
    nmax = 6
    cf, ncw = fourier_nowarn(res, 'C1.v', nmax)
    ref = np.zeros(nmax + 1, complex)
    w0 = 1 / math.sqrt(L * C)
    for k in range(nmax + 1):
        ref[k] = V0 / 2 * (f_int(1j * w0 - 1j * k * w, T) + f_int(-1j * w0 - 1j * k * w, T)) / T
    U.check('F2 undamped c_3 (closed form V0/2 = 3.5 V)', abs(cf[3]), abs(ref[3]), rtol=1e-12)
    U.check('F2 undamped max |c_k - closed form| / V0, k = 0..6', np.abs(cf - ref).max() / V0, 0.0, atol=1e-12)
    U.check_true('F2 no ComplexWarning', ncw == 0)
    # damped series RLC: v_C = A e^{l1 t} + B e^{l2 t}, A + B = V0, l1 A + l2 B = 0 (i_L(0) = 0)
    R = 30.0
    res, T, w, L, C, V0 = lc_case(R)
    disc = np.sqrt(complex((R / L) ** 2 - 4 / (L * C)))
    l1, l2 = (-R / L + disc) / 2, (-R / L - disc) / 2
    A, B = -l2 * V0 / (l1 - l2), l1 * V0 / (l1 - l2)
    ref = np.array([(A * f_int(l1 - 1j * k * w, T) + B * f_int(l2 - 1j * k * w, T)) / T for k in range(nmax + 1)])
    for meth in ('auto', 'resolvent', 'eform'):
        cf, ncw = fourier_nowarn(res, 'C1.v', nmax, method=meth)
        U.check('F2 damped RLC, method %s: max |c_k - closed form| / V0' % meth, np.abs(cf - ref).max() / V0, 0.0,
                atol=1e-12)


# ------------------------------------------------------------------ F3
CASES = [
    # fixture, capacitors with a linear C (identity check), expression for Parseval / FFT, nmax,
    # stored harmonic rms values: (nmax of the reference call, k, rms of a resolvent-only evaluation, rms)
    ('fb_tank_fourier', ['Cr', 'Cx'], 'Cr.i', 40, [(40, 1, 0.1869217, 0.2297830), (40, 3, 0.1147339, 0.02179138)]),
    ('doubler_fourier', ['Cp'], 'Cp.i', 40, [(1, 1, 25.7528 / math.sqrt(2), 75.53 / math.sqrt(2))]),
    ('bridge_rectifier_fourier', ['Cp'], 'Cp.i', 40, []),
    ('fb_doubler_fourier', ['Cr'], 'Cr.i', 200, [(200, 1, 23.137, 25.188), (200, 3, 19.364, 2.356), (200, 17, 30.768, 0.075)]),
    ('idle_winding_roff1e+09', ['Cr'], 'Cr.i', 40, [(5, 1, 14.660 * math.sqrt(2), 17.289 * math.sqrt(2)),
                                                   (5, 3, 21.042 * math.sqrt(2), 1.8822 * math.sqrt(2))]),
    ('idle_winding_roff1e+06', ['Cr'], 'Cr.i', 40, []),
]


def fft_rms(res, expr, nmax, n=2 ** 16):
    tw, yw = res.wave(expr)
    t = res.t0 + np.arange(n) * res.span / n
    F = np.fft.rfft(np.interp(t, tw, yw)) / n
    return np.sqrt(2) * np.abs(F[1:nmax + 1])


def test_f3_study_circuits():
    print('F3 frozen converter netlists')
    for name, caps, expr, nmax, rep in CASES:
        d = FX.load(name)
        sim = FX.load_sim(d, P)
        t0 = time.perf_counter()
        res = sim.steady_state(x0=np.array(d['states']['x0']), key0=tuple(d['states']['key0']))
        tss = time.perf_counter() - t0
        print('  %s (%s): steady state %.2f s, %d iterations, %d pieces' % (name, d['source'][:60], tss,
                                                                            res.info['iterations'], len(res.pieces)))
        w = 2 * math.pi / res.span
        ks = np.arange(1, nmax + 1)
        t0 = time.perf_counter()
        (cf, inf), ncw = fourier_nowarn(res, expr, nmax, info=True)
        tf = time.perf_counter() - t0
        # which pieces take the E-form fallback is a threshold decision on the rounding of the resolvent residual (it
        # differs between platforms: the count is not a stored expectation); determined: the report is consistent and
        # the coefficients meet the independent references below whichever path each piece took
        aff = res.fourier_v2_affected(expr, nmax)
        U.check_true('F3 %s: fourier_v2_affected consistent (%d of %d pieces take the fallback)' % (
            name, aff['fallback_pieces'], aff['pieces']),
            0 <= aff['fallback_pieces'] <= aff['pieces'] and aff['affected'] == (aff['fallback_pieces'] > 0))
        print('    fourier(%s, %d): %.3f s, E-form %d of %d, error bound %.2e of S, S/T %.4g'
              % (expr, nmax, tf, inf['eform'], inf['evaluations'], inf['error_bound'], inf['scale']))
        U.check_true('F3 %s: no ComplexWarning' % name, ncw == 0)
        # exact identity of a linear capacitor on the periodic orbit
        for cn in caps:
            Cv = sim.ckt[cn].val
            ci = fourier_nowarn(res, cn + '.i', nmax)[0]
            cv = fourier_nowarn(res, cn + '.v', nmax)[0]
            dev = np.abs(ci[1:] - 1j * ks * w * Cv * cv[1:]).max() / np.abs(ci[1:]).max()
            # tapped-primary converter with the idle section through 1e9 ohm: eigenvalue -3.3e16 1/s; the propagation itself is accurate
            # only to ~2e-5 of the state scales there (60-digit reference), which bounds the identity
            tol_id = 5e-5 if name == 'idle_winding_roff1e+09' else 2e-7
            U.check('F3 %s: max_k |c_k(%s.i) - jkwC c_k(%s.v)| / max|c(i)|' % (name, cn, cn), dev, 0.0, atol=tol_id)
        ac = res.mean_square(expr) - res.avg(expr) ** 2
        par = 2 * np.sum(np.abs(cf[1:]) ** 2) / ac
        U.check_true('F3 %s: Parseval sum 2|c_k|^2 / AC mean square = %.10f <= 1' % (name, par),
                     par <= 1 + 1e-9 and par > 0.99)
        hr = np.sqrt(2) * np.abs(cf[1:])
        # FFT of 2^16 uniform samples of the waveform recorded at 16384 samples per period (+ events)
        res_d = sim.steady_state(x0=res.x0, key0=res.key_start, nsamp=16384)
        hf = fft_rms(res_d, expr, nmax)
        big = hf > 1e-2 * hf.max()
        U.check('F3 %s: harmonic rms vs FFT of 2^16 samples (harmonics > 1e-2 of the largest)' % name,
                np.max(np.abs(hr[big] - hf[big]) / hf[big]), 0.0, atol=1e-3)
        for nrep, k, wrong, good in rep:
            U.check("F3 %s: rms of harmonic %d vs the stored value" % (name, k), hr[k - 1],
                    good, rtol=2e-3)
        # E-form reference for every piece
        ce = fourier_nowarn(res, expr, nmax, method='eform')[0]
        U.check('F3 %s: auto vs E-form for every piece, max |dc| / max |c|' % name,
                np.abs(cf - ce)[1:].max() / np.abs(ce[1:]).max(), 0.0, atol=2e-6)
        hr2 = res.harmonic_rms(expr, nmax)
        U.check('F3 %s: harmonic_rms = sqrt(2) |fourier|' % name, np.abs(hr2[1:] - hr).max(), 0.0,
                atol=1e-12 * hr.max())


# ------------------------------------------------------------------ F4
def test_f4_api():
    print('F4 API: method, info')
    res, T, w, L, C, V0 = lc_case(30.0)
    try:
        res.fourier('C1.v', 3, method='bad')
        ok = False
    except P.PWLError:
        ok = True
    U.check_true('F4 unknown method raises PWLError', ok)
    c1 = res.fourier('C1.v', 5)
    c2, inf = res.fourier('C1.v', 5, info=True)
    U.check_true('F4 info=True returns the same coefficients', np.array_equal(c1, c2))
    U.check_true('F4 info keys', set(inf) >= {'eform', 'evaluations', 'error_bound', 'scale', 'parseval'})
    c0 = res.fourier('C1.v', 0)
    U.check_true('F4 nmax = 0 gives the dc value only', len(c0) == 1 and abs(c0[0] - res.avg('C1.v')) == 0)


if __name__ == '__main__':
    t_all = time.perf_counter()
    test_f1_expm_e()
    test_f2_closed_form()
    test_f3_study_circuits()
    test_f4_api()
    print('  total %.1f s' % (time.perf_counter() - t_all))
    assert U.summary()
