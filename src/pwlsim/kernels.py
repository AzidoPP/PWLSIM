class _LazyLapack:
    """scipy.linalg.lapack, imported on first use (scipy.linalg costs ~0.18 s of import time; the C++ backend
    does not need it)"""
    def __getattr__(self, name):
        from scipy.linalg import lapack
        return getattr(lapack, name)


_lapack = _LazyLapack()


import math
import numpy as np
from .constants import MACHINE_EPSILON, PIVOT_TIE_TOLERANCE, TAYLOR_NORM_LIMIT


# =============================================================================================
# numerical kernels
# =============================================================================================
def _taylor_E(X, tol=1e-18):
    """E = e^X - I by Taylor series (||X|| small); X may be a stack (..., n, n)."""
    E = X.copy()
    term = X.copy()
    nx = max(np.abs(X).sum(axis=-2).max(), 1e-300)
    for k in range(2, 40):
        term = term @ X / k
        E += term
        if np.abs(term).max() <= tol * np.abs(E).max() or nx ** k / math.factorial(k) < tol * 1e-3:
            break
    return E


def expm_e(M, tau, levels=0, theta=TAYLOR_NORM_LIMIT):
    """E-form matrix exponential.  Returns E = e^{M tau} - I computed by Taylor expansion at
    tau 2^-s (||M tau 2^-s||_1 <= theta) and s doublings E <- 2E + E E.  With levels > 0 the
    array of E for tau 2^-j, j = 0..max(levels, s) is returned (index j).  A complex M gives a
    complex E (e.g. the -jkw shift of the Fourier E-form in Result.fourier); a stack of matrices (..., n, n) is accepted with a common
    number of doublings."""
    M = np.asarray(M)
    if not np.iscomplexobj(M):
        M = np.asarray(M, float)
    nrm = np.abs(M).sum(axis=-2).max() * tau
    s = 0 if nrm <= theta else int(math.ceil(math.log2(nrm / theta)))
    L = max(s, levels)
    E = _taylor_E(M * (tau * 2.0 ** (-L)))
    if levels == 0:
        for _ in range(L):
            E = 2.0 * E + E @ E
        return E
    out = np.empty((L + 1,) + M.shape, dtype=M.dtype)
    out[L] = E
    for j in range(L - 1, -1, -1):
        E = 2.0 * E + E @ E
        out[j] = E
    return out


_GAUSS_NODES, _GAUSS_WEIGHTS = np.polynomial.legendre.leggauss(8)
_GAUSS_NODES = (_GAUSS_NODES + 1.0) * 0.5
_GAUSS_WEIGHTS *= 0.5
_INCREMENT_MAX_DEGREE = 16
_GAUSS_POWERS = np.cumprod(np.repeat(_GAUSS_NODES[:, None], _INCREMENT_MAX_DEGREE, axis=1), axis=1)
_INCREMENT_RADII = np.array([
    (MACHINE_EPSILON ** 1.5 * math.factorial(k + 1) / math.exp(TAYLOR_NORM_LIMIT)) ** (1.0 / k)
    for k in range(1, _INCREMENT_MAX_DEGREE)
])


def _increment_samples(scaled, norm):
    """Sample the response to the constant coordinates (the forcing columns) on a norm-bounded interval."""
    # Relative to the first increment, the omitted terms are bounded by
    # exp(norm) * norm**degree / (degree + 1)! at every quadrature node.
    degree = int(np.searchsorted(_INCREMENT_RADII, norm)) + 1
    terms = np.empty((degree, len(scaled), 2))
    terms[0] = scaled[:, -2:]
    for k in range(1, degree):
        terms[k] = (scaled @ terms[k - 1]) / (k + 1)
    samples = np.einsum('ik,knc->in', _GAUSS_POWERS[:, :degree], terms)
    samples[:, -2:] = 1.0
    return samples


def increment_moments(flow, duration, square_root=True):
    """Time-normalized moments of [scaled state increment; 1; 1], starting at [0; 1; 1] (the layout of
    increment_flow: two constant coordinates carry the two words of the forcing).

    The flow acts in normalized time [0, 1]. Gauss quadrature is applied at a
    dyadic duration with a bounded dimensionless generator norm. Doubling
    concatenates factors of adjacent intervals and compresses them by QR.
    """
    n = len(flow)
    generator = flow * duration
    # In [A F; 0 0]^k the forcing occurs only as A^(k-1) F.
    # Scale F by one binary exponent into the Taylor interval, so only
    # the homogeneous block determines quadrature order and depth.
    columns = np.abs(generator).sum(axis=0)
    norm = float(columns[:-2].max(initial=0.))
    exponent = math.frexp(float(max(columns[-2:])))[1] - math.floor(math.log2(TAYLOR_NORM_LIMIT))
    np.ldexp(generator[:, -2:], -exponent, out=generator[:, -2:])
    depth = 0 if norm <= TAYLOR_NORM_LIMIT else math.ceil(
        math.log2(norm) - math.log2(TAYLOR_NORM_LIMIT))
    micro = math.ldexp(1.0, -depth)
    samples = _increment_samples(generator * micro, norm * micro)
    mean = _GAUSS_WEIGHTS @ samples
    factor = samples.T * np.sqrt(_GAUSS_WEIGHTS) if square_root else None
    if depth:
        levels = expm_e(generator, 1.0, levels=depth)
        width = 0
        if square_root:
            geqrf = _lapack.dgeqrf
        for level in range(depth, 0, -1):
            offset = levels[level]
            mean += 0.5 * (offset @ mean)
            if square_root:
                # Only R is used. Reuse the Fortran workspace layout and triangular
                # indices while the number of columns stays fixed.
                if width != factor.shape[1]:
                    width = factor.shape[1]
                    joined = np.empty((n, 2 * width))
                    work, info = _lapack.dgeqrf_lwork(2 * width, n)
                    if info:
                        raise np.linalg.LinAlgError(f"dgeqrf_lwork failed with info={info}")
                    lwork = int(work)
                    lower = np.tril_indices(min(2 * width, n), -1)
                joined[:, :width] = factor
                joined[:, width:] = factor + offset @ factor
                packed, _, _, info = geqrf(joined.T, lwork=lwork, overwrite_a=True)
                if info:
                    raise np.linalg.LinAlgError(f"dgeqrf failed with info={info}")
                packed[lower] = 0.
                factor = packed[:n].T / math.sqrt(2.0)
    np.ldexp(mean[:-2], exponent, out=mean[:-2])
    if square_root:
        np.ldexp(factor[:-2], exponent, out=factor[:-2])
    return mean, factor


def balanced_flow(matrix):
    """Changing states and the balanced linear part of the increment dynamics of one configuration."""
    active = np.flatnonzero(np.any(matrix, axis=1))
    if not len(active):
        return active, np.empty(0), np.zeros((0, 0))
    # Without permutations every GEBAL scale is a floating-point multiplier.
    linear, _, _, scale, info = _lapack.dgebal(matrix[np.ix_(active, active)], permute=0, scale=1)
    if info:
        raise np.linalg.LinAlgError(f"dgebal failed with info={info}")
    return active, scale, linear


def increment_flow(matrix, initial, balanced=None):
    """Balanced affine dynamics for the displacement from the initial state, on [scaled increment; 1; 1].

    The forcing matrix @ initial (the initial derivative) is carried as the unevaluated sum of its rounded
    value and its rounding error, one column each: where the modes of the matrix are widely separated the
    slow component of the forcing is a difference of fast-mode terms, which its rounded value alone loses
    (relative error eps |matrix| |initial| / |slow forcing|). balanced: balanced_flow(matrix), if known."""
    active, scale, linear = balanced_flow(matrix) if balanced is None else balanced
    count = len(active)
    flow = np.zeros((count + 2, count + 2))
    if count:
        flow[:count, :count] = linear
        high, low = _forcing_words(matrix[active], initial)
        flow[:count, count] = high / scale
        flow[:count, count + 1] = low / scale
    return active, scale, flow


def _forcing_words(matrix, initial):
    """matrix @ initial as two binary64 words per row: error-free products (Dekker), exactly rounded sums."""
    products = matrix * initial
    a0, a1 = _split_float(matrix)
    b0, b1 = _split_float(initial)
    errors = (((a0 * b0 - products) + a0 * b1) + a1 * b0) + a1 * b1
    terms = np.concatenate((products, errors), axis=1).tolist()
    high = [math.fsum(row) for row in terms]
    low = [math.fsum(row + [-value]) for row, value in zip(terms, high)]
    return np.array(high), np.array(low)


def _sum_with_error(a, b):
    total = a + b
    carried = total - a
    return total, (a - (total - carried)) + (b - carried)


def _split_float(value):
    upper = 134217729.0 * value
    high = upper - (upper - value)
    return high, value - high


def _wide_add(left, right):
    high, error = _sum_with_error(left[0], right[0])
    return _sum_with_error(high, error + left[1] + right[1])


def _wide_scale(pair, high, low=0.0):
    a, a_tail = pair
    a0, a1 = _split_float(a)
    b0, b1 = _split_float(high)
    product = a * high
    error = (((a0 * b0 - product) + a0 * b1) + a1 * b0) + a1 * b1
    return _sum_with_error(product, error + a * low + a_tail * high)


def _wide_matmul(left, right):
    a, a_tail = left
    b, b_tail = right
    a0, a1 = _split_float(a)
    b0, b1 = _split_float(b)
    shape = a.shape[0], b.shape[1]
    total = np.zeros(shape), np.zeros(shape)
    # Batch the independent products, keeping the two-word reduction in column order.
    # Bound the temporary arrays in elements even for large matrices.
    chunk = max(1, (1 << 20) // max(1, shape[0] * shape[1]))
    for j in range(0, a.shape[1], chunk):
        k = slice(j, j + chunk)
        u, v = a[:, k].T[:, :, None], b[k, None, :]
        p0, p1 = a0[:, k].T[:, :, None], a1[:, k].T[:, :, None]
        q0, q1 = b0[k, None, :], b1[k, None, :]
        product = u * v
        error = (((p0 * q0 - product) + p0 * q1) + p1 * q0) + p1 * q1
        error += u * b_tail[k, None, :] + a_tail[:, k].T[:, :, None] * v
        for terms in zip(product, error):
            total = _wide_add(total, terms)
    return total


def _forcing_columns(pair):
    """Sum of the two forcing columns (the response to the two constant coordinates), two words."""
    return _wide_add((pair[0][:, -2:-1], pair[1][:, -2:-1]), (pair[0][:, -1:], pair[1][:, -1:]))


def refined_increment_mean(generator, duration):
    """Mean of a refined affine flow (layout of increment_flow), using two binary64 words per coefficient."""
    from decimal import Decimal

    depth = max(0, math.ceil(math.log2(max(1.0, 4.0 * np.linalg.norm(
        np.asarray(generator, dtype=float), ord=1) * duration))))
    decimal = np.vectorize(Decimal.from_float, otypes=[object])
    base = generator * (Decimal.from_float(duration) / (2 ** depth))
    high = np.asarray(base, dtype=float)
    x = (high, np.asarray(base - decimal(high), dtype=float))
    step = term = x
    mean = _forcing_columns(x)
    mean = (mean[0] * 0.5, mean[1] * 0.5)
    mean[0][-2:] = 1.0
    for k in range(2, 25):
        coefficient = Decimal(1) / k
        high = float(coefficient)
        term = _wide_scale(_wide_matmul(term, x), high, float(coefficient - Decimal.from_float(high)))
        step = _wide_add(step, term)
        coefficient = Decimal(1) / (k + 1)
        high = float(coefficient)
        column = _forcing_columns(term)
        mean = _wide_add(mean, _wide_scale(column, high, float(coefficient - Decimal.from_float(high))))
    for _ in range(depth):
        # The two products have the same left operand and reduction order.
        product = _wide_matmul(step, tuple(np.concatenate((a, b), axis=1) for a, b in zip(step, mean)))
        mean = _wide_add(mean, _wide_scale((product[0][:, -1:], product[1][:, -1:]), 0.5))
        step = _wide_add(_wide_scale(step, 2.0), (product[0][:, :-1], product[1][:, :-1]))
    return decimal(mean[0][:, 0]) + decimal(mean[1][:, 0])


def _psi1_taylor(M, tau, tol=1e-19):
    """int_0^tau e^{Ms} ds by Taylor series."""
    n = M.shape[0]
    P = tau * np.eye(n)
    term = tau * np.eye(n)
    for k in range(1, 60):
        term = term @ M * (tau / (k + 1))
        P = P + term
        if np.abs(term).max() <= tol * tau:
            break
    return P


def _bits(frac, L):
    """binary digits of frac in [0,1): list of levels j (1..L) with frac = sum 2^-j (+ < 2^-L)."""
    out = []
    f = frac
    for j in range(1, L + 1):
        f *= 2.0
        if f >= 1.0:
            out.append(j)
            f -= 1.0
            if f == 0.0:
                break
    return out


def _equilibrate(G):
    r = np.abs(G).max(axis=1)
    if np.any(r == 0):
        return None, None, None
    dr = 2.0 ** (-np.round(np.log2(r)))
    G1 = G * dr[:, None]
    c = np.abs(G1).max(axis=0)
    if np.any(c == 0):
        return None, None, None
    dc = 2.0 ** (-np.round(np.log2(c)))
    return G1 * dc[None, :], dr, dc


def _equilibrate_safe(G):
    r = np.abs(G).max(axis=1)
    r[r == 0] = 1.0
    dr = 2.0 ** (-np.round(np.log2(r)))
    G1 = G * dr[:, None]
    c = np.abs(G1).max(axis=0)
    c[c == 0] = 1.0
    dc = 2.0 ** (-np.round(np.log2(c)))
    return G1 * dc[None, :], dr, dc


def _lu_rcond(lu, anorm):
    """1-norm reciprocal condition of an equilibrated matrix from its LU factors: LAPACK's estimate (dgecon, an
    iterative estimator of |A^-1|_1 that can miss the direction of a vanishing pivot, so its rcond is an upper bound)
    capped by the bound the factors give, rcond <= n min|u_ii| / |A|_1 (U^-1 has 1 / u_ii on its diagonal and
    |L|_1 <= n under partial pivoting): a matrix whose factorisation shows a vanishing pivot is never accepted as
    regular, whatever the estimator finds"""
    rcond, _ = _lapack.dgecon(lu, anorm, norm='1')
    bound = lu.shape[0] * float(np.min(np.abs(np.diagonal(lu)))) / anorm if anorm > 0 else 0.0
    return min(float(rcond), bound)


def _try_solve(G, rhs):
    """equilibrated LU solve with one step of iterative refinement; (None, rcond) if singular."""
    if G.shape[0] == 0:
        return np.zeros((0, rhs.shape[1])), 1.0        # a network without equations: nothing to solve
    G2, dr, dc = _equilibrate_safe(G)
    lu, piv, info = _lapack.dgetrf(G2)
    if info != 0:
        return None, 0.0
    anorm = np.abs(G2).sum(axis=0).max()
    rcond = _lu_rcond(lu, anorm)
    if not rcond >= 1e-15:
        return None, rcond
    b = rhs * dr[:, None]
    X, info2 = _lapack.dgetrs(lu, piv, b)
    R = b - G2 @ X
    dX, info3 = _lapack.dgetrs(lu, piv, R)
    X = X + dX
    return X * dc[:, None], rcond


def _lu_cached(G, sd):
    """equilibrated LU of G (and its condition estimate), cached in the dict sd: G depends on the
    switch / diode states only, so every CQ-segment variant of a configuration reuses it.
    Returns the cache entry (lu, piv, dr, dc, G2) or None if G is singular."""
    ent = sd.get('lu', False)
    if ent is not False:
        return ent
    if G.shape[0] == 0:
        # a network without equations (clocks and logic only): the empty factorisation, exact
        sd['lu'] = (G, np.zeros(0, dtype=np.int32), np.ones(0), np.ones(0), G, 1.0)
        return sd['lu']
    G2, dr, dc = _equilibrate_safe(G)
    lu, piv, info = _lapack.dgetrf(G2)
    ent = None
    if info == 0:
        anorm = np.abs(G2).sum(axis=0).max()
        rcond = _lu_rcond(lu, anorm)
        if rcond >= 1e-15:
            ent = (lu, piv, dr, dc, G2, rcond)
    sd['lu'] = ent
    return ent


def _lu_solve(ent, rhs):
    """solve with a cached equilibrated LU and one step of iterative refinement"""
    lu, piv, dr, dc, G2, rcond = ent
    if lu.shape[0] == 0:
        return np.zeros((0, rhs.shape[1])), rcond
    b = rhs * dr[:, None]
    X, info2 = _lapack.dgetrs(lu, piv, b)
    R = b - G2 @ X
    dX, info3 = _lapack.dgetrs(lu, piv, R)
    return (X + dX) * dc[:, None], rcond


def _null_left(A, rtol=1e-13):
    """basis Y (rows of A x k) of the left null space of A (Y^T A = 0), from the SVD of the
    row/column-equilibrated matrix (scale invariant)."""
    return _null_left_rounding(A, rtol)[0]


def _null_left_rounding(A, rtol=1e-13):
    """(_null_left(A), its rounding): the relative error of the computed null basis, max(A.shape) eps s_max / s_gap
    of the equilibrated matrix (s_gap its smallest singular value above the rank threshold; the backward error of
    the SVD, max(A.shape) eps s_max, over the gap that separates the null space from the rest).  A row combination
    that is exact in the circuit (a loop or cut-set) is computed to this relative error."""
    r = A.shape[0]
    if r == 0:
        return np.zeros((0, 0)), 0.0
    A2, dr, dc = _equilibrate_safe(A)
    U, s, Vt = np.linalg.svd(A2, full_matrices=True)
    sr = np.zeros(r)
    sr[:len(s)] = s
    smax = s[0] if len(s) and s[0] > 0 else 1.0
    thresh = smax * rtol * max(A.shape)
    nul = np.where(sr <= thresh)[0]
    above = s[s > thresh]
    gap = float(above.min()) if above.size else smax
    return U[:, nul] * dr[:, None], max(A.shape) * MACHINE_EPSILON * smax / gap


def _null_right(A, rtol=1e-13):
    """basis V (columns of A x k) of the right null space of A (A V = 0), normalized columns."""
    c = A.shape[1]
    if c == 0:
        return np.zeros((0, 0))
    A2, dr, dc = _equilibrate_safe(A)
    U, s, Vt = np.linalg.svd(A2, full_matrices=True)
    sc_ = np.zeros(c)
    sc_[:len(s)] = s
    smax = s[0] if len(s) and s[0] > 0 else 1.0
    nul = np.where(sc_ <= smax * rtol * max(A.shape))[0]
    V = (Vt[nul] * dc[None, :]).T
    if V.shape[1]:
        V = V / np.abs(V).max(axis=0)[None, :]
    return V


def _pivots_tiesafe(B, rtol=PIVOT_TIE_TOLERANCE):
    """column order of B (k x m) by greedy pivoting on the residual column norms (as the pivoted
    QR of Businger-Golub: largest residual norm first, then orthogonalisation of the rest against
    it), with ties (within rtol of the largest) broken by the lowest column index.  The norms are
    invariant under a change of basis of the rows of B by an orthogonal matrix (the null basis of
    an SVD is unique only up to such a rotation), so the order depends on the null space only."""
    R = np.array(B, dtype=float, copy=True)
    k, m = R.shape
    avail = np.ones(m, dtype=bool)
    piv = []
    for _ in range(min(k, m)):
        nrm = np.sqrt(np.einsum('ij,ij->j', R, R))
        nrm[~avail] = -1.0
        mx = float(nrm.max())
        if not mx > 0:
            break
        j = int(np.nonzero(nrm >= mx * (1.0 - rtol))[0][0])
        piv.append(j)
        avail[j] = False
        q = R[:, j] / nrm[j]
        for _r in range(2):                       # twice: Gram-Schmidt reorthogonalisation
            R -= np.outer(q, q @ R)
    return np.array(piv + [j for j in range(m) if avail[j]], dtype=int)


# =============================================================================================
# exact integrals
#
# Over a sub-step of length tau from z0:  z(s) = z0 + E(s) z0,  E(s) = e^{Ms} - I, hence
#   int z dt     = tau z0 + Pt z0,                         Pt(tau) = int_0^tau E(s) ds
#   int z z^T dt = tau z0 z0^T + z0 d1^T + d1 z0^T + V(z0 z0^T),  d1 = Pt z0,
#                  V(S) = int_0^tau E(s) S E(s)^T ds.
# Quadratic integrals of an output y = c.z are then assembled from pointwise output values
# (c.z0, c.d1) plus the small 'change' term c^T V c.  (Forming c^T W c from the full Gramian
# W = int z z^T loses digits quadratically when y is a small difference of large states, e.g.
# the current of a mOhm ESR on a kV capacitor.)
# Doubling (exact, only products of 'change' quantities, valid for stiff M):
#   E(a+s) = E_a + Phi_a E(s)  ->
#   Pt_{a+b} = Pt_a + tau_b E_a + Phi_a Pt_b
#   V_{a+b}(S) = V_a(S) + tau_b E_a S E_a^T + E_a S Pt_b^T Phi_a^T + Phi_a Pt_b S E_a^T
#                + Phi_a V_b(S) Phi_a^T
# Base: Taylor series at h 2^-j with ||M h 2^-j|| <= 1/2.
# =============================================================================================
def _pt_taylor(M, tau, tol=1e-19):
    """Pt(tau) = int_0^tau (e^{Ms} - I) ds = sum_{k>=1} M^k tau^{k+1} / (k+1)!"""
    n = M.shape[0]
    term = tau * np.eye(n)
    acc = np.zeros((n, n))
    for k in range(1, 60):
        term = term @ M * (tau / (k + 1))
        acc += term
        if np.abs(term).max() <= tol * max(np.abs(acc).max(), 1e-300):
            break
    return acc


def _v_taylor(M, S, tau, tol=1e-19):
    """V(S) = int_0^tau E(s) S E(s)^T ds = tau sum_{k,l>=1} B_k S B_l^T / (k+l+1),
    B_k = (M tau)^k / k!"""
    n = M.shape[0]
    X = M * tau
    B = []
    Bk = np.eye(n)
    for k in range(1, 60):
        Bk = Bk @ X / k
        B.append(Bk)
        if np.abs(Bk).max() <= tol * max(np.abs(B[0]).max(), 1e-300):
            break
    K = len(B)
    V = np.zeros((n, n))
    for k in range(K):
        Pk = B[k] @ S
        Qk = np.zeros((n, n))
        for l in range(K):
            Qk += B[l] / (k + l + 3.0)
        V += Pk @ Qk.T
    return tau * V


def _v_chain(M, E, PT, h, S, jb, need):
    """V_l(S) for the levels l in 'need' (all <= jb): Taylor at level jb, then doubling."""
    V = _v_taylor(M, S, h * 2.0 ** (-jb))
    out = {}
    if jb in need:
        out[jb] = V
    lo = min(need)
    for j in range(jb - 1, lo - 1, -1):
        Ej = E[j + 1]
        Pj = PT[j + 1]
        tj = h * 2.0 ** (-(j + 1))
        X = Ej @ V
        PVP = V + X + X.T + X @ Ej.T                    # Phi V Phi^T
        Y = Pj @ S
        Z = (Y + Ej @ Y) @ Ej.T                         # Phi Pt S E^T
        ES = Ej @ S
        V = V + PVP + Z + Z.T + tj * (ES @ Ej.T)
        if j in need:
            out[j] = V
    return out


def _w_taylor(M, S, tau, tol=1e-19):
    """W(S) = int_0^tau e^{Ms} S e^{M^T s} ds by Taylor series in L(S) = M S + S M^T."""
    W = tau * S
    T = S
    c = tau
    nrm = None
    for k in range(1, 60):
        X = M @ T
        T = X + X.T
        c = c * tau / (k + 1)
        dW = c * T
        W = W + dW
        dmax = np.abs(dW).max()
        if nrm is None:
            nrm = max(dmax, 1e-300)
        elif dmax <= tol * nrm:
            break
    return W


def _w_chain(M, E, h, S, jb, need):
    """W_l(S) = int_0^{h 2^-l} e^{Ms} S e^{M^T s} ds for the levels in 'need' (<= jb):
    Taylor at level jb and doubling W(2tau) = W + Phi W Phi^T = 2W + X + X^T + X E^T."""
    W = _w_taylor(M, S, h * 2.0 ** (-jb))
    out = {}
    if jb in need:
        out[jb] = W
    lo = min(need)
    for j in range(jb - 1, lo - 1, -1):
        Ej = E[j + 1]
        X = Ej @ W
        W = 2.0 * W + X + X.T + X @ Ej.T
        if j in need:
            out[j] = W
    return out


def _ni_knee(t0, S, k, c):
    """near-ideal reduction of a classic rounding tolerance t0 (summed absolute terms S): t0
    where t0 <= c (c = knee, inf where none), else max(k eps S, c^2 / t0) -- the classic value itself
    (bit-identical) wherever t0 <= c"""
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.minimum(t0, np.maximum((k * MACHINE_EPSILON) * S, c * c / t0))


# =============================================================================================
# independent / one-way-coupled blocks of the dynamics (PWLSIM_BLOCKS=1, opt-in)
# =============================================================================================
def block_partition(M):
    """Exact zero-pattern partition of z' = M z: disjoint groups of evolving rows, each with the constant
    input columns it reads, and a cut k when strongly connected components give a lower block-triangular order
    [[A, 0], [C, B]] of roughly balanced size. None when one dense group covers >= 93 % of M (no gain)."""
    from graphlib import TopologicalSorter
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    evolving = np.flatnonzero(np.any(M != 0., axis=1))
    if not len(evolving):
        return []
    fixed = np.flatnonzero(~np.any(M != 0., axis=1))
    count, labels = connected_components(csr_matrix(M[np.ix_(evolving, evolving)] != 0.), directed=False)
    groups = []
    for label in range(count):
        rows = evolving[labels == label]
        inputs = fixed[np.any(M[np.ix_(rows, fixed)] != 0., axis=0)]
        cols = np.r_[rows, inputs]
        sub = M[np.ix_(cols, cols)] != 0.
        nc, components = connected_components(csr_matrix(sub), directed=True, connection='strong')
        cut = 0
        if nc > 1 and len(cols) >= 8:
            i, j = np.nonzero(sub)
            deps = {c: set() for c in range(nc)}
            for dst, src in set(zip(components[i], components[j])):
                if dst != src:
                    deps[dst].add(src)
            order = [np.flatnonzero(components == c) for c in TopologicalSorter(deps).static_order()]
            sizes = np.cumsum([len(x) for x in order])[:-1]
            best = int(sizes[np.argmin(abs(sizes - .5 * len(cols)))])
            if .15 * len(cols) <= best <= .85 * len(cols):
                cols = cols[np.concatenate(order)]
                cut = best
        groups.append((rows, cols, cut))
    if len(groups) == 1 and not groups[0][2] and len(groups[0][1]) >= .93 * len(M):
        return None
    return groups


def block_triangular_levels(M, h, L, k):
    """Levels of [[A, 0], [C, B]] by scaling and doubling of the three blocks: the off-diagonal increment
    of the doubled propagator is 2 C + C A + B C (no division by eigenvalue differences)."""
    seed = _taylor_E(M * (h * 2. ** (-L)))
    out = np.empty((L + 1,) + M.shape, dtype=M.dtype)
    out[L] = seed
    A, B, C = seed[:k, :k].copy(), seed[k:, k:].copy(), seed[k:, :k].copy()
    for level in range(L - 1, -1, -1):
        C = 2. * C + C @ A + B @ C
        A = 2. * A + A @ A
        B = 2. * B + B @ B
        block = out[level]
        block[:k, :k], block[k:, k:], block[k:, :k] = A, B, C
        block[:k, k:] = 0.
    return out


def block_levels(M, h, L, dense):
    """expm_e(M, h, levels=L) assembled from the partition's groups (dense(M, h, levels=L) per independent
    group, triangular doubling per cut group); the dense exponential when there is no useful partition."""
    groups = block_partition(M)
    if groups is None:
        return dense(M, h, levels=L)
    out = np.zeros((L + 1,) + M.shape, dtype=M.dtype)
    memo = {}
    for rows, cols, cut in groups:
        local = M[np.ix_(cols, cols)]
        key = (local.shape, cut, local.tobytes())
        if key not in memo:
            memo[key] = block_triangular_levels(local, h, L, cut) if cut else dense(local, h, levels=L)
        local_rows = np.flatnonzero(np.isin(cols, rows))
        out[:, cols[local_rows, None], cols] = memo[key][:, local_rows, :]
    return out


def block_powers(P, step, start, M, fill):
    """Ordered powers P[k] = Phi^(k+1) - I for k >= start (P[:start] present), group by group of M's partition, by
    the segments of the dense fill (config.fill_chunk_powers: P[m + j] = P[j] + P[m - 1] + P[j] @ P[m - 1]; fill: the
    dense ordered fill for an independent group / no partition); a cut group [[A, 0], [C, B]] without the products of
    its zero block."""
    groups = block_partition(M)
    if groups is None:
        fill(P, step, start)
        return
    P[start:] = 0.
    for rows, cols, cut in groups:
        local = P[:, cols[:, None], cols]
        if cut:
            k, end = cut, len(local)
            i = start
            while i < end:
                m = 1 << (i.bit_length() - 1)
                stop = min(2 * m, end)
                Y = local[m - 1]
                for j in range(i - m, stop - m):
                    X, Z = local[j], local[m + j]
                    Z[:k, :k] = X[:k, :k] + Y[:k, :k] + X[:k, :k] @ Y[:k, :k]
                    Z[k:, k:] = X[k:, k:] + Y[k:, k:] + X[k:, k:] @ Y[k:, k:]
                    Z[k:, :k] = X[k:, :k] + Y[k:, :k] + X[k:, :k] @ Y[:k, :k] + X[k:, k:] @ Y[k:, :k]
                    Z[:k, k:] = 0.
                i = stop
        else:
            fill(local, local[0], start)
        loc = np.flatnonzero(np.isin(cols, rows))
        P[start:, cols[loc, None], cols] = local[start:, loc, :]


def manifold_projection(cons_x, cons_u, cons_P):
    """(Z, K) of a configuration with algebraic constraints K z = 0 (K = [C' c'], energy-normalized rows over
    z = [x; u]) and the W-orthogonal map onto them, Pi = I - Z K (Z = [P; 0], K Z = I): the coordinate map of
    the configuration's minimal coordinates expressed in z .  None without constraints."""
    if cons_x is None:
        return None
    n, k = cons_P.shape
    K = np.hstack([cons_x, cons_u])
    Z = np.zeros((K.shape[1], k))
    Z[:n] = cons_P
    return Z, K


def project_propagator(X, projection, gamma=0.0):
    """Pi X Pi - gamma Z K for a propagator table X (one matrix or a stack (..., N, N)) of a configuration with
    constraints (projection = manifold_projection(...)).

    The configuration's flow keeps K z constant (K M = 0), so a propagator of the redundant state z carries the
    constraint residual with multiplier exactly 1: the rounding of every product enters it and accumulates.
    The propagator of the minimal coordinates, written in z, is G = Pi Phi Pi (= T e^{M_r tau} T^+): it maps
    every state onto the constraint manifold, so the residual after a step is that step's rounding only.  The
    E-form tables follow with the same doubling / power / integral recurrences:
      levels       E~ = G - I = Pi E Pi - Z K          (gamma = 1)
      first integ. psi~ = int G = Pi psi Pi            (gamma = 0)
      offsets      pt~ = int (G - I) = Pi pt Pi - tau Z K   (gamma = tau)"""
    if projection is None:
        return X
    Z, K = projection
    Y = X - Z @ (K @ X)
    Y = Y - (Y @ Z) @ K
    if gamma:
        Y = Y - gamma * (Z @ K)
    return Y


dyadic_bits = _bits
equilibrate = _equilibrate
equilibrate_safe = _equilibrate_safe
factorize_cached = _lu_cached
solve_factored = _lu_solve
near_ideal_knee = _ni_knee
left_null_space = _null_left
left_null_space_rounding = _null_left_rounding
right_null_space = _null_right
tied_pivots = _pivots_tiesafe
first_integral_taylor = _psi1_taylor
centered_integral_taylor = _pt_taylor
try_solve = _try_solve
centered_gramian_chain = _v_chain
gramian_chain = _w_chain
