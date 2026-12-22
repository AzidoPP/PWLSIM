# -*- coding: utf-8 -*-
"""pwlsim -- Result.fourier / harmonic_rms and expm_e with complex input.

Result.fourier evaluates each piece by the resolvent (M - jkw) X = rhs and falls back to the E-form, expm_e of the
complex matrix [[M - jkw, z_a], [0, 0]], where the resolvent's error bound exceeds the tolerance.

Physical identities and numerical regression checks:
F1  expm_e: complex scalar / 2x2 rotation generator (closed forms), stacked input; real input against a 60-digit exponential.
F2  undamped LC tank whose frequency is exactly 3 w (M - 3jw singular), one-period transient: c_k in closed
    form (c_3 = V0/2, others 0); damped series RLC: closed form through the two eigenvalues.
F3  frozen converter netlists (tests/regression/frozen/*.json): a 10-stage full bridge (FB, 36 V, 0.5 kV), Greinacher (16S, 48 V, 10 kV, shift 0.35 T) and the FB control, Greinacher variant of the LCC tank (48 V, 0.5 kV), tapped primary with the idle section through 1e9 / 1e6 ohm.  Reference: the
    exact identity of a linear capacitor c_k(i_C) = j k w C c_k(v_C) (periodic orbit), Parseval (sum_k 2|c_k|^2 <= AC
    mean square of the exact time integral), the FFT of 2^16 uniform samples of the event-refined waveform, the
    stored harmonic rms values, and both sides of the resolvent / E-form decision (all pieces by the E-form within the
    two error bounds); the number of E-form decisions lies between those taken on every platform and those possible on
    some, from the LU backward-error bound of the resolvent's criterion (eform_count_range).
F4  method='eform' / 'resolvent', info=True; no numpy ComplexWarning anywhere.
"""
import math
import time
import warnings

import numpy as np

from tests.support import bars, internals
from tests.support import util as U
import pwlsim as P
from tests.support import frozen as FX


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
    # stacked vs individual kernel calls, two computations: bars.TOOL_RESOLUTION of max |E| (tests/support/bars.py)
    U.check('F1 stacked expm_e vs individual calls', np.abs(Es - Ei).max(), 0.0,
            atol=bars.TOOL_RESOLUTION * np.abs(Ei).max())
    import mpmath as mp
    from pwlsim.constants import TAYLOR_NORM_LIMIT
    rng = np.random.default_rng(3)
    for trial in range(4):
        M = rng.normal(size=(9, 9)) * 10.0 ** rng.integers(0, 8, size=(9, 9)) - np.diag(rng.uniform(1, 1e9, 9))
        actual = P.expm_e(M, 1e-6)
        with mp.workdps(60):
            ref = np.array((mp.expm(mp.matrix(M.tolist()) * 1e-6) - mp.eye(len(M))).tolist(), float)
        s = max(0, math.ceil(math.log2(np.abs(M).sum(axis=0).max() * 1e-6 / TAYLOR_NORM_LIMIT)))
        # Taylor base n eps, then s doublings E <- 2E + E E, each doubling the incoming error (|I + E| <= 1) plus n eps.
        bar = 2.0 ** (s + 1) * len(M) * np.finfo(float).eps
        U.check('F1 real matrix %d vs 60-digit exponential (relative to max(1, max |E|))' % trial,
                np.max(abs(actual - ref)) / max(1.0, np.max(abs(ref))), 0., atol=bar)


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


def eform_count_range(res, expr, nmax):
    """(certain, possible): the number of (piece, harmonic) evaluations that take the E-form on every platform, and
    on some platform.  Result.fourier takes the E-form where the resolvent's computed bound
        e_R = |w| (|R| + g A),  A = |M - jkw| |X| + |rhs| + |z_a| + |z_b|,  g = (N + 2) eps
    exceeds the threshold max(_FOURIER_RTOL S, e_E) (or X, w are not finite).  The threshold is platform independent
    (sums of absolute values); e_R is not: the residual R = rhs - (M - jkw) X of the computed solve is rounding, and X
    and the adjoint w = (M - jkw)^-T r carry the rounding of their solves.  The interval of e_R over all platforms
    follows from the backward error of an LU solve with partial pivoting, (Ms + dMs) X = rhs with
    |dMs| <= gamma P^T |L| |U| (Higham, Accuracy and Stability, Thm 9.4; complex arithmetic: gamma = sqrt(2) gamma_{3N+2},
    gamma_m = m eps / (1 - m eps)), plus the rounding of forming R (sqrt(2) gamma_{N+3} (|Ms| |X| + |rhs|)):
        |R| <= R_max = gamma P^T |L| |U| |X| + sqrt(2) gamma_{N+3} (|Ms| |X| + |rhs|)   on every platform,
    and two platforms' solutions differ by |dX| <= |Ms^-1| (R_max + R_max') ~ 2 |Ms^-1| R_max (the same for w with Ms^T
    and r).  Hence e_R lies in [e_0 - d, e_0 + d + (|w| + |dw|) (R_max + |Ms| |dX|)], e_0 = |w| g A, d = g (|dw| A +
    (|w| + |dw|) |Ms| |dX|): a decision is certain where the whole interval is above the threshold, possible where
    its upper end is.  A non-finite solution (an undamped mode exactly at k w) counts as certain."""
    import scipy.linalg as sl
    eps = np.finfo(float).eps
    c, c0 = res.output_coefficients(expr)
    N = res.observations.dimension
    ic = res.observations.constant_column
    kw = np.arange(1, nmax + 1) * (2 * math.pi / res.span)
    g = (N + 2) * eps

    def gam(m):
        return m * eps / (1 - m * eps)
    c_lu, c_r = math.sqrt(2) * gam(3 * N + 2), math.sqrt(2) * gam(N + 3)
    rows, Sp = [], []
    for p in res.pieces:
        r = c @ res.piece_configuration(p).Y
        r[ic] += c0
        tau = p.tb - p.ta
        rows.append(r)
        Sp.append(tau * 0.5 * (np.abs(r) @ (np.abs(p.za) + np.abs(p.zb))) if tau > 0 else 0.0)
    lim = P.constants.FOURIER_RELATIVE_TOLERANCE * float(sum(Sp))
    certain = possible = 0
    I = np.eye(N)
    for p, r, s_p in zip(res.pieces, rows, Sp):
        tau = p.tb - p.ta
        if tau <= 0 or getattr(p, 'sliding', False):
            continue
        M = res.piece_configuration(p).M
        thr = max(lim, 0.1 * eps * float(np.abs(M).sum(axis=0).max()) * tau * s_p)
        Ms = M[None, :, :] - 1j * kw[:, None, None] * I[None, :, :]
        rhs = np.exp(-1j * kw * tau)[:, None] * p.zb[None, :] - p.za[None, :]
        X, Wa = internals.fourier_solve(res, Ms, rhs, r)
        for k in range(len(kw)):
            if not (np.all(np.isfinite(X[k])) and np.all(np.isfinite(Wa[k]))):
                certain += 1
                possible += 1
                continue
            lu, piv = sl.lu_factor(Ms[k], check_finite=False)
            perm = np.arange(N)
            for i_, j_ in enumerate(piv):
                perm[i_], perm[j_] = perm[j_], perm[i_]
            aLU = np.empty((N, N))
            aLU[perm] = np.abs(np.tril(lu, -1) + I) @ np.abs(np.triu(lu))      # P^T |L| |U|
            aM = np.abs(Ms[k])
            aX, aW = np.abs(X[k]), np.abs(Wa[k])
            Rx = c_lu * aLU @ aX + c_r * (aM @ aX + np.abs(rhs[k]))
            Rw = c_lu * aLU.T @ aW + c_r * (aM.T @ aW + np.abs(r))
            Ai = np.abs(np.linalg.inv(Ms[k]))
            dX, dW = 2 * Ai @ Rx, 2 * Ai.T @ Rw
            A = aM @ aX + np.abs(rhs[k]) + np.abs(p.za) + np.abs(p.zb)
            e0 = g * float(aW @ A)
            d = g * float(dW @ A + (aW + dW) @ (aM @ dX))
            certain += e0 - d > thr
            possible += e0 + d + float((aW + dW) @ (Rx + aM @ dX)) > thr
    return int(certain), int(possible)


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
        # both sides of the per-(piece, harmonic) decision between the resolvent and the E-form: every piece by the
        # E-form gives the same coefficients within the two error bounds
        ce, ine = fourier_nowarn(res, expr, nmax, info=True, method='eform')[0]
        dev = float(np.max(np.abs(cf[1:] - ce[1:])))
        bnd = (inf['error_bound'] + ine['error_bound']) * inf['scale']
        U.check_true('F3 %s: auto (E-form %d of %d) = all E-form within the error bounds (%.1e <= %.1e)'
                     % (name, inf['eform'], inf['evaluations'], dev, bnd), dev <= bnd)
        # the decision count: within [the decisions that take the E-form on every platform, those that may on some]
        lo, hi = eform_count_range(res, expr, nmax)
        U.check_true('F3 %s: E-form count %d within [%d, %d] (platform-independent margin)' % (
            name, inf['eform'], lo, hi), lo <= inf['eform'] <= hi)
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
        if 'rms_Cr' in d['states']:
            U.check('F3 %s: Cr current rms regression capture' % name, res.rms(expr), d['states']['rms_Cr'],
                    rtol=2e-3)
        par = 2 * np.sum(np.abs(cf[1:]) ** 2) / ac
        # Bessel's inequality holds for the exact coefficients c_k^0 of the recorded waveform; each computed c_k is
        # within E = error_bound * scale of it, so 2 sum |c_k|^2 <= 2 sum (|c_k^0| + E)^2 and, with |c_k^0| <= |c_k|
        # + E, the computed sum exceeds the AC mean square by at most 4 E sum |c_k| + 6 nmax E^2
        E = inf['error_bound'] * inf['scale']
        slack = (4 * E * np.sum(np.abs(cf[1:])) + 6 * nmax * E * E) / ac
        U.check_true('F3 %s: Parseval sum 2|c_k|^2 / AC mean square = %.10f <= 1 + %.1e (coefficient error bound)'
                     % (name, par, slack), par <= 1 + slack and par > 0.99)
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
    # two calls / two computations: bars.TOOL_RESOLUTION of the largest coefficient (tests/support/bars.py)
    scale = float(np.max(np.abs(c1)))
    U.check_true('F4 info=True returns the same coefficients',
                 c1.shape == c2.shape and np.max(np.abs(c1 - c2)) <= bars.TOOL_RESOLUTION * scale)
    U.check_true('F4 info keys', set(inf) >= {'eform', 'evaluations', 'error_bound', 'scale', 'parseval'})
    c0 = res.fourier('C1.v', 0)
    U.check_true('F4 nmax = 0 gives the dc value only',
                 len(c0) == 1 and abs(c0[0] - res.avg('C1.v')) <= bars.TOOL_RESOLUTION * scale)


if __name__ == '__main__':
    t_all = time.perf_counter()
    test_f1_expm_e()
    test_f2_closed_form()
    test_f3_study_circuits()
    test_f4_api()
    print('  total %.1f s' % (time.perf_counter() - t_all))
    assert U.summary()
