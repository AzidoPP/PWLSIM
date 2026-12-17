from .constants import (EV_DON, EV_QOFF, EV_DOFF, EV_IRR, EV_CQUP, EV_CQDN, EV_TRIG, EV_HOLD, EV_RELEASE, EV_SLEW,
                        EV_TRACK, EVENT_NAMES)
import collections
import math
import numpy as np
from .constants import TAYLOR_NORM_LIMIT, EVENT_RELATIVE_TOLERANCE, MACHINE_EPSILON, PAIR_UNIT, MODE_ROUNDING_UNIT
from .errors import SingularConfigError
from .mna import reduction_structure, solve_configuration, normalized_constraints, state_space_rows
from .kernels import (
    factorize_cached, first_integral_taylor, centered_integral_taylor, expm_e, block_levels, block_powers,
    manifold_projection, project_propagator,
)

_ENGINE_EXPM_E = expm_e      # the engine's own exponential (a replacement makes the C++ backend fall back)


# =============================================================================================
# per-configuration algebraic data
# =============================================================================================
class _Alg(object):
    __slots__ = ('key', 'M', 'A', 'Y', 'Cev', 'Cabs', 'ev_kind', 'ev_el', 'Ydi', 'Ydv', 'rcond',
                 'id', 'Ydi_abs', 'Ydv_abs', 'dyn', 'cons_x', 'cons_u', 'cons_P', 'cons_names',
                 'cons_kind', 'ev_id', 'ev_row', 'ev_sk', 'CevM', 'd_sens', 'd_self',
                 'ev_irows', 'ev_iel', 'ev_vrows', 'ev_vel', 'nbytes', 'n_dyn_built', 'manifold_zk', 'seg_u', 'moff',
                 'trigger_rows', 'exact_rows', 'decision_flow', 'field', 'cons_rounding', 'tiers', 'slow_bounds')

    def manifold(self):
        """(Z, K) of the W-orthogonal map onto this configuration's constraint manifold (None without
        constraints; kernels.manifold_projection)."""
        zk = getattr(self, 'manifold_zk', False)
        if zk is False:
            zk = self.manifold_zk = manifold_projection(self.cons_x, self.cons_u, self.cons_P)
        return zk

    def diode_rows(self):
        """Dynamics, current/voltage rows, absolute rows and threshold sensitivity in diode order."""
        return self.M, self.Ydi, self.Ydv, self.Ydi_abs, self.Ydv_abs, self.d_sens

    def monitored_current_rows(self):
        return self.ev_irows, self.ev_iel, len(self.ev_kind)

    def bracket_rows(self):
        return self.Cev, self.Cabs, self.M

    def derivative_rows(self):
        return self.Cev, self.CevM

    def interval_guards(self):
        return (self.Cev, self.Cabs, self.CevM, self.ev_kind, self.ev_el, self.ev_row,
                self.ev_sk, self.ev_irows)

    def projection_rows(self):
        if self.cons_x is None:
            return None
        return self.cons_x, self.cons_u, self.cons_P, self.cons_names, self.cons_kind

    def recording_rows(self):
        return self.id, self.M, self.Y, self.Ydi

    def pair_rows(self, net, cache=None):
        """The generator and output rows from the exact resistor stamps (precise.physical_rows, pairs), computed once
        and kept with the configuration (a function of the configuration and the stamps only), their bytes charged to
        the algebraic budget of the cache like the configuration's (config.cpp precise_rows_locked)."""
        if self.exact_rows is None:
            from .precise import physical_rows
            rows = physical_rows(net, self)
            if rows is None:
                raise SingularConfigError('singular configuration [%s] in the solve from the exact resistor stamps'
                                          % net.describe_key(self.key))
            self.exact_rows = rows
            if cache is not None:
                cache.charge_algebraic(self, 2 * (rows[0][0].nbytes + rows[1][0].nbytes))
        return self.exact_rows

    def precise_flow(self, net, cache=None):
        """The rows from the exact stamps as a precise.PreciseFlow for decisions on a pair state (the propagator's
        where it has one from them, else one kept with the configuration: a decision on a pair state may ask for the
        same configuration many times); what it builds later is charged to the algebraic budget of the cache."""
        if self.dyn is not None and getattr(self.dyn, 'physical', None) is not None:
            return self.dyn.physical
        if self.decision_flow is None:
            from .precise import PreciseFlow
            flow = PreciseFlow(net, self, self.pair_rows(net, cache))
            if cache is not None:
                flow.charge = lambda nbytes: cache.charge_algebraic(self, nbytes)
            self.decision_flow = flow
        return self.decision_flow


def _build_alg(net, key, uid, triggers=(), reduce=True, *, cache=None):
    """Build one state-space realization and its ordered event rows."""
    if cache is None:
        cache = ConfigurationCache(factors=net.sd_cache)
    W, Wvf, cons, rcond = solve_configuration(net, key, reduce, cache.lu, cache.structure)
    a = _Alg()
    a.key, a.id, a.rcond, a.dyn = key, uid, rcond, None
    a.exact_rows = a.decision_flow = None
    a.field = None                          # ConfigurationCache.field_generator: (setting, h, generator or None)
    a.moff = net.moff                       # key position of the first mode block
    a.cons_x, a.cons_u, a.cons_P, a.cons_kind, a.cons_names = normalized_constraints(net, key, cons)
    # relative rounding of the constraint rows: the null basis of the reduction they come from (mna._reduce)
    a.cons_rounding = float(np.max(cons[4])) if a.cons_x is not None and cons[4].size else 0.0
    (a.M, a.A, a.Y, a.Ydi, a.Ydv, a.Ydi_abs, a.Ydv_abs, a.d_sens, a.seg_u) = state_space_rows(
        net, key, W, Wvf, a.cons_x, a.cons_P)
    # signed self-sensitivity of every diode's current to its own branch-row source: -1 / (R + R_th) for a
    # passive port (< 0), > 0 for a port of negative resistance, 0 where the row has no source term (r = inf)
    a.d_self = (np.array([Wvf[net.nn + net.br[e.name], j] for j, e in enumerate(net.d_el)]) if net.nd
                else np.zeros(0))
    build_guard_rows(a, key, net.guard_layout(), triggers)
    a.n_dyn_built = 0
    a.nbytes = _nbytes_slots(a, _Alg.__slots__) + sum(coef.nbytes for coef, _ in a.trigger_rows)
    return a


def build_guard_rows(a, key, layout, triggers):
    """Compile the oriented zero-crossing rows in diode, charge-segment, mode-block and trigger order."""
    nsw, nd, ncq, n, N, ic, d_xq, cq_q, cq_x, d_ni, mode_guards = layout
    Y, Ydv, M = a.Y, a.Ydv, a.M
    # event functions g(z) = c.z ; an event occurs when g crosses 0 upwards
    rows, kinds, elx = [], [], []
    for j in range(nd):
        if key[nsw + j]:
            if d_xq[j] >= 0:
                r = np.zeros(N)
                r[d_xq[j]] = -1.0
                rows.append(r); kinds.append(EV_QOFF); elx.append(j)
                rows.append(-a.Ydi[j]); kinds.append(EV_IRR); elx.append(j)
            else:
                rows.append(-a.Ydi[j]); kinds.append(EV_DOFF); elx.append(j)
        else:
            rows.append(Ydv[j]); kinds.append(EV_DON); elx.append(j)
    for c in range(ncq):
        s = key[nsw + nd + c]
        K = len(cq_q[c])
        if s < K - 2:
            r = np.zeros(N)
            r[cq_x[c]] = 1.0
            r[n + ic] = -cq_q[c][s + 1]
            rows.append(r); kinds.append(EV_CQUP); elx.append(c)
        if s > 0:
            r = np.zeros(N)
            r[cq_x[c]] = -1.0
            r[n + ic] = cq_q[c][s]
            rows.append(r); kinds.append(EV_CQDN); elx.append(c)
    sgn = [0] * len(rows)
    if mode_guards is not None:
        for r, kind, j, sign in mode_guards(key, M, a.seg_u):
            rows.append(r); kinds.append(kind); elx.append(j); sgn.append(sign)
    a.trigger_rows = tuple((trg.coef.copy(), trg.const) for trg in triggers)
    for t, trg in enumerate(triggers):
        coef, const, direction = trg.coef, trg.const, trg.direction
        r = coef @ Y
        r[n + ic] += const
        if direction >= 0:
            rows.append(r); kinds.append(EV_TRIG); elx.append(t); sgn.append(1)
        if direction <= 0:
            rows.append(-r); kinds.append(EV_TRIG); elx.append(t); sgn.append(-1)
    a.ev_id = [(k_, e_, s_) for k_, e_, s_ in zip(kinds, elx, sgn)]
    _sk = {EV_DON: 0, EV_DOFF: 1, EV_IRR: 1, EV_QOFF: 2, EV_CQUP: 2, EV_CQDN: 2, EV_TRIG: 3, EV_HOLD: 3,
           EV_RELEASE: 3, EV_SLEW: 3, EV_TRACK: 3}
    a.ev_sk = np.array([_sk[k_] for k_ in kinds], dtype=int)
    a.ev_row = {fid: i for i, fid in enumerate(a.ev_id)}
    a.Cev = np.array(rows) if rows else np.zeros((0, N))
    a.Cabs = np.abs(a.Cev)
    a.CevM = a.Cev @ M                       # exact time derivatives of the event functions
    a.ev_kind = np.array(kinds, dtype=int)
    a.ev_el = np.array(elx, dtype=int)
    # rows of the on-diode current functions (-i: turn-off, recovery monitor) and of the
    # off-diode voltage functions (v_ak - vf: turn-on), with their diode indices (near-ideal tolerances)
    # (only diodes with a finite r_on > 0, d_ni: an ideal diode's current comes from the reduced
    # system, without the 1 / r_on cancellation)
    ri_ = np.nonzero((a.ev_kind == EV_DOFF) | (a.ev_kind == EV_IRR))[0]
    ri_ = ri_[d_ni[a.ev_el[ri_]]] if len(ri_) else ri_
    rv_ = np.nonzero(a.ev_kind == EV_DON)[0]
    rv_ = rv_[d_ni[a.ev_el[rv_]]] if len(rv_) else rv_
    a.ev_irows, a.ev_iel = ri_, a.ev_el[ri_]
    a.ev_vrows, a.ev_vel = rv_, a.ev_el[rv_]


def _nbytes_slots(o, names):
    """bytes of the numpy arrays held in the slots 'names' of o (memory accounting of the caches)"""
    nb = 0
    for k in names:
        if k == 'P' and isinstance(o, _LazyDyn):
            # charged at the logical width, as the eager table, so the eviction order is the eager table's
            nb += o.prefix_table.logical_bytes()
            continue
        x = getattr(o, k, None)
        if isinstance(x, np.ndarray):
            nb += x.nbytes
    return nb


def _base_step(A, n, h_base, n_osc):
    """(h, rho) of a configuration with state matrix A: the standard step h_base, shortened so that every
    oscillatory mode that survives a step is resolved with n_osc steps per half period; rho = spectral radius"""
    h = h_base
    rho = 0.0
    if n:
        try:
            lam = np.linalg.eigvals(A)
        except np.linalg.LinAlgError:
            lam = np.zeros(0)
        if len(lam):
            rho = float(np.max(np.abs(lam)))
        for lm in lam:
            w = abs(lm.imag)
            if w <= 0:
                continue
            hc = math.pi / (n_osc * w)
            if -lm.real * hc < 30.0 and hc < h:   # mode survives a step -> resolve it
                h = hc
    return h, rho


def complex_schur(A):
    """A = Q T Q^H (T upper triangular, Q unitary) of a real matrix A: its real Schur form (scipy.linalg.schur, dgees)
    with every 2 x 2 block [[a, b], [c, d]] of a complex pair made upper triangular by the rotation
    G = [[conj v1, v2], [-v2, v1]], v = (mu - d, c) / r the block's eigenvector of its eigenvalue mu with Im > 0
    (C++ BlasLapack::schur_complex_of_real)."""
    import scipy.linalg
    t, z = scipy.linalg.schur(A, output='real')
    T, Q = t.astype(complex), z.astype(complex)
    m = len(A) - 1
    while m >= 1:
        if t[m, m - 1] != 0.0:
            a, b, c, d = t[m - 1, m - 1], t[m - 1, m], t[m, m - 1], t[m, m]
            p = 0.5 * (a - d)
            mu = complex(0.5 * (a + d), math.sqrt(max(-(p * p + b * c), 0.0)))
            e = mu - d
            r = math.sqrt(e.real * e.real + e.imag * e.imag + c * c)
            v1, v2 = e / r, c / r
            x, y = T[m - 1, m - 1:].copy(), T[m, m - 1:].copy()
            T[m - 1, m - 1:] = v1.conjugate() * x + v2 * y
            T[m, m - 1:] = -v2 * x + v1 * y
            for X in (T[:m + 1], Q):
                x, y = X[:, m - 1].copy(), X[:, m].copy()
                X[:, m - 1] = x * v1 + y * v2
                X[:, m] = -x * v2 + y * v1.conjugate()
            T[m, m - 1] = 0.0
            m -= 1
        m -= 1
    return T, Q


def decay_clusters(A, h_base, n_osc):
    """The clusters of the oscillatory modes that set the base step of state matrix A (C++ config.cpp decay_clusters),
    on the complex Schur form A_b = Q T Q^H of the balanced matrix A_b = D^-1 A D (complex_schur: the real Schur form
    with the blocks of the complex pairs triangularized): every eigenvalue lambda
    with Im > 0, step pi / (n_osc Im lambda) below h_base and -Re lambda times that step below 30 (base_step) starts,
    fastest first, a cluster unless an earlier one holds it.  A cluster is the set of eigenvalues (Im > 0) whose
    invariant subspace is separated from the rest of the spectrum at the arithmetic's resolution: ztrsen's estimate
    sep of sep(T11, T22) above unit ||T||_F (unit = MODE_ROUNDING_UNIT n eps); while it is not, the eigenvalue
    (Im > 0, in no cluster) nearest to the cluster joins it (equal eigenvalues, a pair closer than the rounding); while
    the separated subspace's angle error eps ||T||_F / sep (LAPACK Users' Guide 4.8) exceeds unit, the nearest
    eigenvalue joins it if the joined subspace has a larger sep (close modes of weakly coupled copies).
    Returns (T, Q, D, tnorm, unit, clusters, A_b), clusters a list of (step, members, ts, qs, sep): ts, qs the Schur
    form with the members leading; sep 0 for a cluster that is not separated (no eigenvalue left to join)."""
    import scipy.linalg.lapack as lapack
    n = A.shape[0]
    # dgebal, scaling only (C++ BlasLapack::balance_scale): balanced = D^-1 A D, scale = diag(D)
    balanced, _, _, scale, info = lapack.dgebal(A, scale=1, permute=0)
    if info != 0:
        balanced, scale = A, np.ones(n)
    T, Q = complex_schur(balanced)
    w = np.diag(T)
    tnorm = float(np.linalg.norm(T))
    unit = MODE_ROUNDING_UNIT * n * MACHINE_EPSILON
    upper = [i for i in range(n) if w[i].imag > 0.0]
    resolved = []
    for i in upper:
        hc = math.pi / (n_osc * w[i].imag)
        if -w[i].real * hc < 30.0 and hc < h_base:
            resolved.append((hc, i))
    resolved.sort()
    assigned = set()
    clusters = []
    for hc, i in resolved:
        if i in assigned:
            continue
        members = [i]
        while True:
            select = np.zeros(n, dtype=np.int32)
            select[members] = 1
            m = len(members)
            ts, qs, _, _, _, sep, info = lapack.ztrsen(select, T, Q, job='V', lwork=max(1, 2 * m * (n - m)))
            if info == 0 and sep > unit * tnorm:
                break
            rest = [j for j in upper if j not in assigned and j not in members]
            if not rest:
                sep = 0.0
                break
            members.append(min(rest, key=lambda j: min(abs(w[j] - w[c]) for c in members)))
        # a separated cluster whose subspace's angle error eps ||T||_F / sep exceeds the rounding unit takes the nearest
        # eigenvalue while that separates the joined subspace better (a larger sep)
        while sep > 0.0 and MACHINE_EPSILON * tnorm / sep > unit:
            rest = [j for j in upper if j not in assigned and j not in members]
            if not rest:
                break
            j = min(rest, key=lambda j: min(abs(w[j] - w[c]) for c in members))
            select = np.zeros(n, dtype=np.int32)
            select[members + [j]] = 1
            m = len(members) + 1
            ts2, qs2, _, _, _, sep2, info = lapack.ztrsen(select, T, Q, job='V', lwork=max(1, 2 * m * (n - m)))
            if info != 0 or not sep2 > sep:
                break
            members, ts, qs, sep = members + [j], ts2, qs2, sep2
        assigned.update(members)
        clusters.append((hc, members, ts, qs, float(sep)))
    return T, Q, scale, tnorm, unit, clusters, balanced


def compensated_product(A1, A2, Bm):
    """(A1 + A2) @ Bm for complex A1, A2 (m x n) and a real Bm (n x p), every entry a compensated dot product over the
    2 n terms (precise.pair_matmul on the real and imaginary parts; C++ ConfigurationCache::step_tiers), rounded
    once."""
    from .precise import pair_matmul
    lhs = np.vstack((Bm, Bm))

    def product(a):
        hi, lo = pair_matmul((a, np.zeros_like(a)), (lhs, np.zeros_like(lhs)))
        return hi + lo
    return product(np.hstack((A1.real, A2.real))) + 1j * product(np.hstack((A1.imag, A2.imag)))


def subspace_residuals(balanced, W, Q1, T11):
    """(W A_b - T11 W, A_b Q1 - Q1 T11) of a cluster's computed left map W (m x n) and Schur basis Q1 (n x m), each
    entry a compensated dot product (precise.pair_matmul on the real and imaginary parts; C++ config.cpp
    subspace_residuals), rounded once to binary64."""
    from .precise import pair_matmul
    rw, iw, rt, it = W.real, W.imag, T11.real, T11.imag
    rq, iq = Q1.real, Q1.imag

    def product(a, b):
        hi, lo = pair_matmul((a, np.zeros_like(a)), (b, np.zeros_like(b)))
        return hi + lo
    left = (product(np.hstack((rw, -rt, it)), np.vstack((balanced, rw, iw))) +
            1j * product(np.hstack((iw, -rt, -it)), np.vstack((balanced, iw, rw))))
    right = (product(np.hstack((balanced, -rq, iq)), np.vstack((rq, rt, it))) +
             1j * product(np.hstack((balanced, -rq, -iq)), np.vstack((iq, it, rt))))
    return left, right


_DYN_ARRAYS = ('E', 'Erev', 'P', 'psi1', 'pst')


# =============================================================================================
# per-configuration dynamic data (exponentials)
# =============================================================================================
class _Dyn(object):
    # precise: the precise flow (the state carried as a pair), None for binary64 stepping; physical: the generator,
    # output rows and pair tables from the exact stamps (precise.PreciseFlow: the precise flow's, or those of binary64
    # stepping on tables from the exact stamps), None where the tables come from the binary64 generator; error:
    # relative error per base step of the propagated state in the arithmetic used; built_for: the settings it was built
    # under (ConfigurationCache.dyn_settings)
    __slots__ = ('h', 'L', 'E', 'P', 'jc', 'psi1', 'normM', 'pst', 'Erev', 'rho', 'precise', 'physical', 'error',
                 'built_for', 'strides')

    def standard_powers(self, n):
        """Ordered powers P[k] = Phi^(k+1) - I with at least n initialized rows (the eager table)."""
        return self.P

    def power_width(self):
        """Logical width of the power table: it sets the chunk grouping of state reconstruction."""
        return self.P.shape[0]

    def dyadic_steps(self):
        return self.h, self.E, self.L

    def interval_steps(self):
        return self.h, self.E, self.L, self.Erev

    def recording_steps(self):
        return self.h, self.E, self.L, self.jc


class ConfigurationView(object):
    """Read-only realization of one physical configuration (public view of the cache's entry).

    key: physical configuration key; M: augmented dynamics z' = M z with z = [x; u]; A: state block of M;
    Y: output rows over z; Cev: oriented guard rows over z, one per entry of ev_id (kind, element, sign);
    cons_x, cons_u, cons_P: constraint rows on x and u and the energy-normalized projector (None without
    constraints). The arrays are read-only views of the cached ones.
    """
    __slots__ = ('key', 'M', 'A', 'Y', 'Cev', 'ev_id', 'cons_x', 'cons_u', 'cons_P',
                 'constraint_kinds', 'constraint_states')

    def __init__(self, a):
        self.key = a.key
        for name in ('M', 'A', 'Y', 'Cev', 'cons_x', 'cons_u', 'cons_P'):
            value = getattr(a, name)
            if isinstance(value, np.ndarray):
                value = value.view()
                value.flags.writeable = False
            setattr(self, name, value)
        self.ev_id = tuple(a.ev_id)
        self.constraint_kinds = tuple(a.cons_kind or ())
        self.constraint_states = tuple(tuple(names) for names in (a.cons_names or ()))

    def constraint_residual(self, state, inputs):
        """Energy-normalized constraint residuals for the supplied storage and source vectors."""
        if self.cons_x is None:
            return np.empty(0)
        return self.cons_x @ state + self.cons_u @ inputs

    def state_projection(self):
        """Return P and Q in the consistent initialization map x_consistent = P x + Q u."""
        state_count = self.A.shape[0]
        identity = np.eye(state_count)
        if self.cons_x is None:
            return identity, np.zeros((state_count, self.M.shape[1] - state_count))
        return identity - self.cons_P @ self.cons_x, -self.cons_P @ self.cons_u


class PowerPrefix(object):
    """Ordered standard-step powers filled on demand (option PWLSIM_STORAGE=lazy-powers).

    width is the logical width of the eager table (chunk, widened like it): it decides the reconstruction
    grouping and the eviction charge. rows is the allocated buffer, rows[:used] the initialized prefix. A
    missing suffix is filled by the same recurrence and the same fill routine as the eager table, row by row
    from its predecessor, so every initialized row holds the eager table's bytes."""
    __slots__ = ('step', 'width', 'rows', 'used', 'view', 'fill', 'counters')

    def __init__(self, step, width, fill, counters):
        self.step = step
        self.width = width
        self.fill = fill
        self.counters = counters
        self.rows = step[None].copy()
        self.used = 1
        self.view = self.rows[:1]

    def prefix(self, n):
        """The initialized rows, at least min(n, width) of them (a view; stable until the prefix grows)."""
        n = min(n, self.width)
        if n > self.used:
            if n > len(self.rows):
                capacity = min(self.width, max(n, 2 * len(self.rows)))
                rows = np.empty((capacity,) + self.step.shape, dtype=self.step.dtype)
                rows[:self.used] = self.rows[:self.used]
                self.rows = rows
            self.fill(self.rows[:n], self.step, self.used)
            self.counters['powers_filled'] = self.counters.get('powers_filled', 0) + n - self.used
            self.used = n
            self.view = self.rows[:n]
        return self.view

    def widen(self, kc):
        """Widen the logical width exactly as the eager table grows (max(kc, 2 width))."""
        if kc > self.width:
            self.width = max(kc, 2 * self.width)
            return True
        return False

    def logical_bytes(self):
        return self.width * self.step.nbytes

    def allocated_bytes(self):
        return self.rows.nbytes

    def __getstate__(self):
        # A pickled table is complete; the fill routine (a bound solver option) is not pickled.
        self.prefix(self.width)
        return dict(step=self.step, width=self.width, rows=self.rows, used=self.used,
                    counters=self.counters)

    def __setstate__(self, state):
        for name, value in state.items():
            setattr(self, name, value)
        self.view = self.rows[:self.used]
        self.fill = None


class _LazyDyn(_Dyn):
    """Configuration dynamics whose power table is a PowerPrefix."""
    __slots__ = ('prefix_table',)

    @property
    def P(self):
        # Outside readers of dyn.P see the complete table of the logical width, as with the eager table.
        return self.prefix_table.prefix(self.prefix_table.width)

    def standard_powers(self, n):
        return self.prefix_table.prefix(n)

    def power_width(self):
        return self.prefix_table.width

    def __getstate__(self):
        names = [k for k in _Dyn.__slots__ + _LazyDyn.__slots__ if k != 'P']
        return {k: getattr(self, k) for k in names if hasattr(self, k)}

    def __setstate__(self, state):
        for name, value in state.items():
            setattr(self, name, value)


# =============================================================================================
# simulator
# =============================================================================================


def fill_chunk_powers(powers, step, start):
    """The powers powers[k] = Phi^(k+1) - I from k = start on (powers[:start] present, powers[0] = step), segment by
    segment of powers of two: powers[m + j] = powers[j] + powers[m - 1] + powers[j] @ powers[m - 1] (Phi^(j+1) Phi^m),
    one stacked product per segment (C++ config.cpp fill_power_segments); an entry's value does not depend on start."""
    end = len(powers)
    k = start
    while k < end:
        m = 1 << (k.bit_length() - 1)               # the segment m .. 2m - 1 holding k
        stop = min(2 * m, end)
        last = powers[m - 1]
        np.add(powers[k - m:stop - m], last, out=powers[k:stop])
        powers[k:stop] += np.matmul(powers[k - m:stop - m], last)
        k = stop


class CacheLimits:
    """Cache allowances with class defaults and the caller's original instance overrides."""
    def __init__(self, overrides, defaults):
        self.overrides = overrides
        self.defaults = defaults

    @property
    def propagation_mb(self):
        return self.overrides['cache_mb'] if 'cache_mb' in self.overrides else self.defaults.cache_mb

    @property
    def algebraic_mb(self):
        return self.overrides['alg_mb'] if 'alg_mb' in self.overrides else self.defaults.alg_mb


class ConfigurationCache:
    """Configuration identities, factorizations, active propagation payloads and their byte budgets."""
    def __init__(self, counters=None, factors=None):
        self.counters = (dict(dyn_evicted=0, dyn_rebuilt=0, trims=0, configs_built=0)
                         if counters is None else counters)
        # clears: explicit clear() (Simulator.clear_cache, add_trigger); trigger_clears: the C++ core's
        # update_triggers() path, which this backend does not have (a trigger change goes through clear_cache): 0
        for name in ('clears', 'trigger_clears'):
            self.counters.setdefault(name, 0)
        self.lu_bytes = self.structure_bytes = 0
        self.factors = {} if factors is None else factors
        self.by_key = {}
        self.singular = collections.OrderedDict()
        self.singular_bytes = 0
        self.configurations = []
        self.active = collections.OrderedDict()
        self.alg_bytes = self.active_bytes = 0

    def lu(self, key, G):
        entry = self.factors.setdefault(key, {})
        if 'lu' not in entry:
            lu = factorize_cached(G, entry)
            if lu is not None:
                self.lu_bytes += sum(x.nbytes for x in lu if isinstance(x, np.ndarray))
        return entry['lu']

    def structure(self, factor_key, net, G, key):
        entry = self.factors[factor_key]
        if 'struct' not in entry:
            blocks = reduction_structure(net, G, key)
            arrays = {id(x): x for block in blocks for x in block if isinstance(x, np.ndarray)}
            self.structure_bytes += sum(x.nbytes for x in arrays.values())
            entry['struct'] = blocks
        return entry['struct']

    def limit_algebraic(self, budget):
        allowance = budget - self.lu_bytes - self.structure_bytes
        while self.singular and self.alg_bytes + self.singular_bytes > allowance:
            _, (_, size) = self.singular.popitem(last=False)
            self.singular_bytes -= size

    @classmethod
    def from_flat_state(cls, state):
        """the cache of a pickled Simulator state that holds the cache fields in the state itself"""
        cache = cls(state.pop('_cstat'), state['net'].sd_cache)
        cache.by_key = state.pop('_alg_cache')
        cache.configurations = state.pop('_alg_list')
        cache.active = state.pop('_lru')
        cache.alg_bytes = state.pop('_alg_bytes')
        cache.active_bytes = state.pop('_lru_bytes')
        return cache

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.__dict__.setdefault('singular', collections.OrderedDict())
        self.__dict__.setdefault('singular_bytes', 0)

    def new_generation(self):
        return type(self)(self.counters)

    def factor_entries(self):
        return self.factors

    def bind_generation(self, network, triggers, options, instrumentation):
        self.network = network
        self.trigger_inputs = triggers.configuration_inputs
        self.reduction_policy = options.reduction_policy
        self.limits = CacheLimits(options.overrides, options.defaults)
        self.propagation_parameters = options.propagation_parameters
        self.now = instrumentation.now
        self.counter_values = instrumentation.counter_values
        self.build_powers = options.build_chunk_powers
        self.lazy_power_rows = options.lazy_power_rows
        self.block_partitions = options.block_partitions
        self.arithmetic_setting = options.arithmetic_setting

    @staticmethod
    def arithmetic_setting():
        """Simulator.precision of the bound simulator (an unbound cache: the default)."""
        return 'required'

    def dyn_settings(self):
        """Everything a configuration's propagator depends on besides the configuration: the precision setting and
        the propagation parameters (h_base, n_osc, levels, chunk); a propagator built under other settings is
        rebuilt (as the C++ cache keys its propagators)."""
        return (self.arithmetic_setting(),) + tuple(self.propagation_parameters())

    @staticmethod
    def block_partitions():
        """PWLSIM_BLOCKS=1 of the bound simulator (an unbound cache: dense exponentials and powers)."""
        return False

    def exponential_levels(self, M, h, levels, manifold=None):
        """expm_e(M, h, levels=levels) in the minimal coordinates of manifold (kernels.manifold_projection; None: of
        z): every level Pi Phi Pi - I (an outside replacement of pwlsim.expm_e rebinds this module's expm_e)."""
        if self.block_partitions():
            # (opt-in) independent / lower block-triangular groups of M, dense expm_e inside a group
            return project_propagator(block_levels(M, h, levels, expm_e), manifold, 1.0)
        return project_propagator(expm_e(M, h, levels=levels), manifold, 1.0)

    def propagate(self, algebraic):
        return self.dynamics(algebraic)

    def base_step(self, a):
        """the standard step h of configuration a, as dynamics(a) chooses it, without building the
        level and power tables (the materialised pieces of a C++ record only carry h; building the tables of
        every configuration of the record filled this cache with a second copy of the C++ propagators)."""
        d = a.dyn
        if d is not None and d.built_for == self.dyn_settings():
            return d.h
        h_base, n_osc, _, _ = self.propagation_parameters()
        return _base_step(a.A, self.network.n, h_base, n_osc)[0]

    def retain(self):
        """A record keeps this generation of integer configuration handles after clear."""
        return self.configurations

    def __len__(self):
        return len(self.configurations)

    def clear(self):
        """explicit clear (counted in counters['clears'])"""
        self._clear()
        self.counters['clears'] = self.counters.get('clears', 0) + 1

    def _clear(self):
        for a in self.configurations:
            a.dyn = None
        self.factors.clear()
        self.lu_bytes = self.structure_bytes = 0
        self.by_key = {}
        self.singular.clear()
        self.singular_bytes = 0
        self.configurations = []
        self.active = collections.OrderedDict()
        self.alg_bytes = self.active_bytes = 0

    def statistics(self):
        cache_mb, alg_mb = self.limits.propagation_mb, self.limits.algebraic_mb
        sizes = dict.fromkeys(_DYN_ARRAYS, 0)
        entries = dict.fromkeys(_DYN_ARRAYS, 0)
        for a, _ in self.active.values():
            for name in sizes:
                if name == 'P' and isinstance(a.dyn, _LazyDyn):
                    sizes[name] += a.dyn.prefix_table.allocated_bytes()      # resident, not logical
                    entries[name] += 1
                    continue
                arr = getattr(a.dyn, name, None)
                if arr is not None:
                    sizes[name] += arr.nbytes
                    entries[name] += 1
        return dict(configs=len(self.configurations), alg_mb=round(self.alg_bytes / 2**20, 1),
                    dyn=len(self.active), dyn_mb=round(self.active_bytes / 2**20, 1),
                    payload_bytes=dict(sizes, algebraic=self.alg_bytes, lu=self.lu_bytes,
                                       reduction=self.structure_bytes),
                    payload_entries=dict(entries, algebraic=len(self.configurations),
                                         lu=sum(e.get('lu') is not None for e in self.factors.values()),
                                         reduction=sum('struct' in e for e in self.factors.values())),
                    lu=len(self.factors),
                    cache_mb=cache_mb, alg_budget_mb=alg_mb, **self.counters)

    def trim(self):
        alg_mb = self.limits.algebraic_mb
        self.limit_algebraic(alg_mb * 2.0 ** 20)
        if self.alg_bytes > alg_mb * 2.0 ** 20:
            self._clear()
            self.counters['trims'] += 1

    def account(self, a, d):
        """(re)count the propagation data of configuration a (holding d) and evict the least recently used
        configurations beyond cache_mb (never a itself).  The counted bytes live in the LRU entry, so the
        accounting stays right when a caller drops a.dyn itself."""
        if a.dyn is not d:
            return                      # d was already evicted (still in use by a caller): not cached
        nb = _nbytes_slots(d, _DYN_ARRAYS)
        physical = getattr(d, 'physical', None)
        if physical is not None:
            nb += physical.nbytes
        for s in (getattr(d, 'strides', None) or {}).values():
            nb += _nbytes_slots(s, _DYN_ARRAYS)
        k = id(a)
        ent = self.active.get(k)
        if ent is not None:
            self.active_bytes += nb - ent[1]
            ent[1] = nb
            self.active.move_to_end(k)
        else:
            self.active[k] = [a, nb]
            self.active_bytes += nb
        budget = self.limits.propagation_mb * 2.0 ** 20
        while self.active_bytes > budget and len(self.active) > 1:
            k0, ent0 = next(iter(self.active.items()))
            if ent0[0] is a:
                self.active.move_to_end(k0)
                continue
            del self.active[k0]
            self.active_bytes -= ent0[1]
            ent0[0].dyn = None
            self.counters['dyn_evicted'] += 1

    def charge_algebraic(self, a, nbytes):
        """Bytes built later for configuration a (its rows from the exact stamps, its decision flow's tables): counted
        in the algebraic budget while a belongs to this cache."""
        if self.by_key.get(a.key) is a:
            self.alg_bytes += nbytes

    def charge_propagator(self, a, d, nbytes):
        """Bytes built later for propagator d of configuration a (the precise flow's projected tables, readers and
        powers): counted in its LRU entry while d is a's cached propagator."""
        entry = self.active.get(id(a))
        if a.dyn is d and entry is not None and entry[0] is a:
            entry[1] += nbytes
            self.active_bytes += nbytes

    def lookup(self, key):
        a = self.by_key.get(key)
        if a is None:
            budget = self.limits.algebraic_mb * 2**20
            reduce = self.reduction_policy()
            diagnostic_key = key, reduce
            failure = self.singular.get(diagnostic_key)
            if failure is not None:
                self.singular.move_to_end(diagnostic_key)
                raise SingularConfigError(failure[0])
            stats = self.counter_values()
            now = self.now
            t0 = now()
            try:
                a = _build_alg(self.network, key, len(self.configurations), self.trigger_inputs(),
                               reduce, cache=self)
            except SingularConfigError as error:
                # Structural singularity depends on the compiled topology and
                # reduction policy. Store data only, so a failed trial retains
                # neither a traceback nor the states and matrices it used.
                message = str(error)
                size = 256 + 8 * len(key) + len(message.encode('utf-8'))
                self.singular[diagnostic_key] = (message, size)
                self.singular_bytes += size
                self.limit_algebraic(budget)
                raise
            except Exception:
                self.limit_algebraic(budget)
                raise
            self.by_key[key] = a
            self.configurations.append(a)
            self.alg_bytes += a.nbytes
            self.limit_algebraic(budget)
            self.counters['configs_built'] += 1
            stats['n_alg'] += 1
            stats['t_alg'] += now() - t0
        return a

    def field_generator(self, a):
        """The generator from the exact stamps (precise.PairRows of its state rows) of a stiff configuration, eps |M|_1 h
        above the event tolerance with its own base step h, None for any other: the vector field of the instantaneous
        solver's verdicts at a crossing is read in pair arithmetic for a stiff configuration (the rounding of its
        binary64 generator and of a binary64 state, carried through it, reaches the surviving modes by eps |M| |z|).
        Decided a priori from the configuration, the same whether it is propagated or only evaluated; the decision is
        kept with what it depends on (the precision setting and the base step) and taken again when they change."""
        setting, h = self.arithmetic_setting(), self.base_step(a)
        if a.field is None or a.field[:2] != (setting, h):
            stiff = (setting != 'fast' and
                     MACHINE_EPSILON * np.abs(a.M).sum(axis=0).max() * h > EVENT_RELATIVE_TOLERANCE)
            a.field = (setting, h, a.precise_flow(self.network, self).generator if stiff else None)
        return a.field[2]

    def dynamics(self, a):
        d = a.dyn
        settings = self.dyn_settings()
        if d is not None and d.built_for != settings:
            d = a.dyn = None                        # built under another precision, base step, n_osc, levels or chunk
        if d is not None:
            k = id(a)
            if k in self.active:
                self.active.move_to_end(k)
            return d
        if d is None:
            now = self.now
            t0 = now()
            lazy = self.lazy_power_rows()
            d = _LazyDyn() if lazy else _Dyn()
            n = self.network.n
            h_base, n_osc, levels, chunk = self.propagation_parameters()
            stats = self.counter_values()
            M = a.M
            h, d.rho = _base_step(a.A, n, h_base, n_osc)
            d.h = h
            nrm = np.abs(M).sum(axis=0).max()
            d.normM = nrm
            s = 0 if nrm * h <= TAYLOR_NORM_LIMIT else int(math.ceil(math.log2(nrm * h / TAYLOR_NORM_LIMIT)))
            d.L = max(levels, s + 2)
            d.precise = d.physical = None
            d.built_for = settings
            d.E, table_error = self.arithmetic(a, d, s)
            # d.error: relative error per base step of the propagated state, the rounding of a binary64 state included
            d.error = MACHINE_EPSILON + table_error
            d.Erev = d.E[:0:-1].copy()              # levels L, L-1, ..., 1
            E0 = d.E[0]
            if lazy:
                d.prefix_table = PowerPrefix(E0, chunk, self.build_powers, self.counters)
            else:
                P = np.empty((chunk,) + M.shape)
                P[0] = E0
                self.fill_powers(P, E0, 1, a)
                d.P = P
            d.jc = 0 if nrm * h <= 0.5 else int(math.ceil(math.log2(nrm * h / 0.5)))
            d.psi1 = None
            d.pst = None
            a.dyn = d
            if a.n_dyn_built:
                self.counters['dyn_rebuilt'] += 1
            a.n_dyn_built += 1
            self.account(a, d)
            stats['n_dyn'] += 1
            stats['t_dyn'] += now() - t0
        return d

    def arithmetic(self, a, d, s):
        """The tables of configuration a (levels 0 .. d.L, projected onto its constraint manifold) and the relative
        error per base step of its propagation in the arithmetic chosen for it, the rounding of the state aside.

        binary64     eps |M|_1 h (the first-order effect of the generator's rounding) within the event tolerance, or
                     a user exponential: tables from the binary64 generator, error eps |M|_1 h;
                     above it, the structural error of those tables (precise.structural_error: the rounding seen by
                     the modes that survive a base step) within the tolerance: the same tables, that error;
        physical     above both: tables from the generator of the exact resistor stamps (precise.physical_rows) in
                     pair arithmetic, rounded once per level, binary64 stepping; error PAIR_UNIT |M|_1 h (the pair
                     rounding of generator and doubling chain, propagated like eps |M|_1 h in binary64);
        precise      in a configuration with eps |M|_1 h above the tolerance, a diode current read from capacitive
                     states with eps h sum |c_k| / C_k above it (precise.current_guard_rate: a conducting diode's, or
                     the current an off diode of finite r_on starts with at its turn-on, which can fall inside a fast
                     transient of this configuration): a binary64 state cannot carry it; the state is carried as a
                     pair (d.precise: the precise flow on the same pair tables, events located on the grid of level
                     s + 53), error PAIR_UNIT (|M|_1 h + 1).
        Every decision is an a-priori function of the configuration, not of a measured rounding: both backends, a
        mirror image and rescaled units take the same arithmetic.  Simulator.precision: 'required' as above;
        'fast' binary64 tables only, error the larger of eps |M|_1 h and eps h sum |c_k| / C_k of the currents above;
        'full' the precise flow wherever eps |M|_1 h exceeds the tolerance, tables from the exact stamps elsewhere."""
        net = self.network
        h, nrm, L, M = d.h, d.normM, d.L, a.M
        manifold = a.manifold()
        first = MACHINE_EPSILON * nrm * h
        setting = d.built_for[0]

        def binary():
            return self.exponential_levels(M, h, L, manifold)

        if expm_e is not _ENGINE_EXPM_E:
            return binary(), first
        stiff = first > EVENT_RELATIVE_TOLERANCE
        if not stiff and setting != 'full':
            return binary(), first
        from . import precise
        # the current criterion within a stiff configuration only: there a turn-on or turn-off can fall inside a fast
        # transient that binary64 does not resolve; without a stiff mode the crossing is located as in any circuit
        readout = MACHINE_EPSILON * precise.current_guard_rate(net, a) * h if stiff else 0.0
        extended = readout > EVENT_RELATIVE_TOLERANCE
        if setting == 'fast':
            return binary(), max(first, readout)
        if setting == 'full':
            extended = stiff
        elif not extended:
            tables = binary()
            structural = precise.structural_error(net, a, h, tables[0], L)
            if structural <= EVENT_RELATIVE_TOLERANCE:
                return tables, structural
        rows = a.pair_rows(net, self)
        n = net.n
        # the pair tables: levels 0 .. s + 2 (the Taylor level, |M|_1 h 2^-(s+2) <= TAYLOR_NORM_LIMIT / 4) in pair
        # arithmetic, rounded once per level for binary64 stepping; at a finer level l the generator's rounding
        # contributes eps |M| h 2^-l <= eps TAYLOR_NORM_LIMIT / 4 per use, so the binary64 levels serve there
        top = min(L, s + 2)
        levels = precise.physical_levels(rows[0], n, h, top)
        if extended:
            # the precise flow locates a crossing on the grid of level s + 53: the state at its points is a sum of
            # table steps and one Taylor series below the Taylor level (2^-53 of its tile)
            d.L = max(L, s + 53)
        tables = self.exponential_levels(M, h, d.L, manifold)
        for j, level in enumerate(levels):
            tables[j, :n] = level[0]
        tables[:len(levels)] = project_propagator(tables[:len(levels)], manifold, 1.0)
        flow = precise.PreciseFlow(net, a, rows, levels, h)
        flow.charge = lambda nbytes: self.charge_propagator(a, d, nbytes)
        d.physical = flow
        if extended:
            d.precise = flow
            # the tables' pair rounding as for binary64 stepping on them, and the pair rounding of the stepped state
            # (relative PAIR_UNIT per step)
            return tables, PAIR_UNIT * (nrm * h + 1.0)
        return tables, PAIR_UNIT * nrm * h

    def step_tiers(self, a, d0):
        """The decay tiers of configuration a's base step (propagator d0; C++ ConfigurationCache::step_tiers): the
        clusters of the oscillatory modes that set the base step (decay_clusters), fastest first, up to the first that
        does not decay or is not separated.  Tier k, cluster C of m eigenvalues with Schur form T11 (m x m, upper
        triangular, its members), T = [[T11, T12], [0, T22]], R from T11 R - R T22 = T12 (ztrsyl), left map
        Wb = [I R] Q^H refined once from its compensated residual (subspace_residuals): Wr = Wb - Y Q2^H with
        T11 Y - Y T22 = (res_l Q1) R - res_l Q2, Tr = T11 + res_l Q1.  The cluster's part of the state's deviation from
        its constant-input equilibrium is w = Wr D^-1 x + Tr^-1 Wr D^-1 B u = l z, and its part in guard i at time t
        is 2 Re(c_i^T D Q1 e^{T11 t} w) (the conjugate cluster), so with T11 = diag + N, alpha = max Re lambda over C,
        nu = ||N||_F (|e^{T11 t}| <= e^{alpha t} e^{|N| t} componentwise, |N|^m = 0):
          |part_i(t)| <= gain_i |w|_2 e^{-sigma t} sum_{k<m} (nu t)^k / k!.
        As a dict:
          rate      K: sigma = -alpha > 0
          size      K: m
          nu        K: ||N||_F (0 for m = 1)
          accuracy  K: the relative (normwise) accuracy of the cluster's computed subspace and left map,
                    unit + eps ||T||_F / sep (LAPACK Users' Guide 4.8: the angle error EPSMCH ABNRM / SEP)
          rounding  unit: the rounding of the products l z (componentwise)
          l         list of K arrays m x N complex: w = l z
          labs      K x N: the column 2-norms of l
          wx, wu    K: dW and ||Tr^-1||_F ||D^-1 B||_F dW, dW = accuracy |Y|_F + 2 |Y|_F^2 rho_r / sep +
                    |Y|_F |res_l Q1|_F / sep (rho_r = |A_b Q1 - Q1 T11|_F, the coupling block of the
                    invariant-subspace equation; the last term because Y is solved with T11, not Tr)
          uerr      K x (N - n): per input column, |Tr^-1| (unit^2 (|Wb| + |X|) |D^-1 B_c| + unit |(W B)_c| +
                    (unit |Tr| + dT) |l_c|) in 2-norm, dT = accuracy |res_l|_F + 2 |Y|_F rho_r: the input part
                    Tr^-1 (Wb - X) D^-1 B (X = Y Q2^H) is a compensated product on the pair (Wb, -X); its error and
                    the error of Tr; the error of l z is at most rounding labs |z| + wx |D^-1 x|_2 + wu |u|_2 +
                    uerr |u| (dinv: D^-1)
          gain      K x n_ev: 2 (|Q1^T D c_i|_2 + accuracy |D c_i|_2)
          stride    K: j of the grid of 2^j base steps once tiers 0..k decayed (0: none), the largest at or below
                    the next cluster's step and h_base where the configuration's arithmetic criterion (arithmetic)
                    still gives binary64 tables
          error     K: the table error per step of that grid
          eigenvalues  list of K arrays: the cluster's eigenvalues
        None: no tier (no binary64 stepping, no resolved mode, or the fastest cluster does not decay or is not
        separated).  Kept with a."""
        cached = getattr(a, 'tiers', None)
        if cached is not None and cached[0] == d0.h and cached[1] == d0.built_for:
            return cached[2]
        tiers = None
        net = self.network
        n, N = net.n, a.M.shape[0]
        nev = a.Cev.shape[0]
        if getattr(d0, 'precise', None) is None and getattr(d0, 'physical', None) is None and n and nev:
            h_base, n_osc, _, _ = self.propagation_parameters()
            try:
                T, Q, scale, tnorm, unit, clusters, balanced = decay_clusters(a.A, h_base, n_osc)
            except (np.linalg.LinAlgError, ValueError):
                clusters = []
            K = 0
            while K < len(clusters) and clusters[K][4] > 0.0 and \
                    min(-T[i, i].real for i in clusters[K][1]) > 0.0:
                K += 1
            if K:
                tried = {}
                nrm = d0.normM
                setting = d0.built_for[0]

                def binary64_at(j):
                    if j in tried:
                        return tried[j][0]
                    H = math.ldexp(d0.h, j)
                    first = MACHINE_EPSILON * nrm * H
                    stiff = first > EVENT_RELATIVE_TOLERANCE
                    ok, err = True, first
                    if stiff and expm_e is _ENGINE_EXPM_E:
                        from . import precise
                        readout = MACHINE_EPSILON * precise.current_guard_rate(net, a) * H
                        if setting == 'fast':
                            err = max(first, readout)
                        else:
                            ok = setting != 'full' and readout <= EVENT_RELATIVE_TOLERANCE
                            if ok:
                                table = d0.E[0]
                                for _ in range(j):
                                    table = project_propagator(2.0 * table + table @ table, a.manifold(), 1.0)
                                err = precise.structural_error(net, a, H, table, d0.L + j)
                                ok = err <= EVENT_RELATIVE_TOLERANCE
                    tried[j] = (ok, err)
                    return ok

                import scipy.linalg
                import scipy.linalg.lapack as lapack
                rate = np.empty(K)
                size = np.zeros(K, dtype=int)
                nu = np.zeros(K)
                accuracy = np.empty(K)
                stride = np.zeros(K, dtype=int)
                error = np.zeros(K)
                l_list = []
                lam_list = []
                labs = np.zeros((K, N))
                gain = np.zeros((K, nev))
                B = a.M[:n, n:]
                bnorm = float(np.linalg.norm(B / scale[:, None]))     # ||D^-1 B||_F
                Cd = a.Cev[:, :n] * scale[None, :]          # c_i^T D
                wx = np.zeros(K)
                wu = np.zeros(K)
                uerr = np.zeros((K, N - n))
                for k in range(K):
                    hc, members, ts, qs, sep = clusters[k]
                    step = h_base if k + 1 >= len(clusters) else min(h_base, clusters[k + 1][0])
                    j = 0
                    while j < 62 and math.ldexp(d0.h, j + 1) <= step:
                        j += 1
                    # the largest admissible j: searched from the step at which the base table error, scaled by the
                    # step ratio, reaches the event tolerance (upwards while admissible, else downwards)
                    err0 = d0.error - MACHINE_EPSILON
                    je = j
                    if err0 > 0.0:
                        while je > 1 and math.ldexp(err0, je) > EVENT_RELATIVE_TOLERANCE:
                            je -= 1
                    if je > 0 and binary64_at(je):
                        while je < j and binary64_at(je + 1):
                            je += 1
                        j = je
                    else:
                        j = je
                        while j > 0 and not binary64_at(j):
                            j -= 1
                    stride[k] = j
                    error[k] = tried[j][1] if j else 0.0
                    m = len(members)
                    T11 = ts[:m, :m]
                    R, rscale, _ = lapack.ztrsyl(T11, ts[m:, m:], ts[:m, m:], isgn=-1)
                    R = R / rscale
                    QH = qs.conj().T
                    Q1, Q2 = qs[:, :m], qs[:, m:]
                    Wb = QH[:m] + R @ QH[m:]                     # [I R] Q^H
                    accuracy[k] = unit + MACHINE_EPSILON * tnorm / sep
                    # one refinement of the left map from its residual: res_l = Wb A_b - T11 Wb and the right residual
                    # A_b Q1 - Q1 T11, compensated (precise.subspace_residuals); the left map's correction on the
                    # complement and of the cluster's matrix: with Tr = T11 + res_l Q1 (the first-order matrix of the
                    # exact left subspace in this normalization, Wr Q1 = I), T11 Y - Y T22 = (res_l Q1) R - res_l Q2
                    res_l, res_r = subspace_residuals(balanced, Wb, Q1, T11)
                    shift = res_l @ Q1
                    Y, yscale, _ = lapack.ztrsyl(T11, ts[m:, m:], shift @ R - res_l @ Q2, isgn=-1)
                    Y = Y / yscale
                    X = Y @ Q2.conj().T
                    Wr = Wb - X
                    Tr = T11 + shift
                    W = Wr / scale[None, :]                      # the refined left map over x (D^-1)
                    l = np.empty((m, N), dtype=complex)
                    l[:, :n] = W
                    # the input part Tr^-1 (Wb - X) D^-1 B with the product compensated on the pair (Wb, -X) (the
                    # rounding of the stored Wr would be amplified by the cancellation in W B)
                    Bd = B / scale[:, None]
                    WB = compensated_product(Wb, -X, Bd)
                    l[:, n:] = np.linalg.solve(Tr, WB)
                    l_list.append(l)
                    lam_list.append(np.diag(T11).copy())
                    labs[k] = np.linalg.norm(l, axis=0)
                    rate[k] = min(-ts[i, i].real for i in range(m))
                    size[k] = m
                    nu[k] = float(np.linalg.norm(np.triu(T11, 1)))
                    # the error of the refined map: the correction's own accuracy, the quadratic term of the
                    # invariant-subspace equation (its coupling the right residual) and the term the correction leaves
                    # because it is solved with T11, not Tr (Wr A_b - Tr Wr = S Y Q2^H - Y E21 Q1^H, S = res_l Q1), over
                    # D^-1 x; through Tr^-1 over D^-1 B u
                    y = float(np.linalg.norm(Y))
                    rho_l, rho_r = float(np.linalg.norm(res_l)), float(np.linalg.norm(res_r))
                    dW = accuracy[k] * y + 2.0 * y * y * rho_r / sep + y * float(np.linalg.norm(shift)) / sep
                    dT = accuracy[k] * rho_l + 2.0 * y * rho_r
                    Tinv = np.linalg.inv(Tr)
                    wx[k] = dW
                    wu[k] = float(np.linalg.norm(Tinv)) * bnorm * dW
                    # the input columns Tr^-1 (W B), componentwise: the compensated product's error (unit^2 times the
                    # absolute sums, its rounding unit |W B|) and the error of Tr (its rounding and dT) through |Tr^-1|
                    aTi = np.abs(Tinv)
                    terms = (np.abs(Wb) + np.abs(X)) @ np.abs(Bd)
                    uerr[k] = np.linalg.norm(aTi @ (unit * unit * terms + unit * np.abs(WB) +
                                                    (unit * np.abs(Tr) + dT) @ np.abs(l[:, n:])), axis=0)
                    # the guard rows on the cluster's subspace, its angle error included (the same accuracy)
                    gain[k] = 2.0 * (np.linalg.norm(Cd @ qs[:, :m], axis=1) + accuracy[k] * np.linalg.norm(Cd, axis=1))
                tiers = dict(rate=rate, size=size, nu=nu, accuracy=accuracy, rounding=unit, l=l_list, labs=labs,
                             wx=wx, wu=wu, uerr=uerr, dinv=1.0 / scale, gain=gain, stride=stride, error=error,
                             eigenvalues=lam_list)
        a.tiers = (d0.h, d0.built_for, tiers)
        return tiers

    def stride(self, a, d0, j, error):
        """The grid of 2^j base steps of binary64 propagator d0 (C++ Dyn::stride): levels 0..j-1 doubled from level 0
        (e^{2X} - I = 2 (e^X - I) + (e^X - I)^2, projected), levels j..L+j those of d0, its own powers; table error
        per step `error`.  Kept with d0 and counted with it."""
        strides = getattr(d0, 'strides', None)
        if strides is None:
            strides = d0.strides = {}
        s = strides.get(j)
        if s is not None:
            return s
        s = _LazyDyn()
        s.h = math.ldexp(d0.h, j)
        s.L = d0.L + j
        s.normM, s.rho = d0.normM, d0.rho
        s.precise = s.physical = None
        s.built_for = d0.built_for
        s.error = MACHINE_EPSILON + error
        s.strides = None
        E = np.empty((s.L + 1,) + d0.E.shape[1:])
        E[j:] = d0.E
        manifold = a.manifold()
        for level in range(j - 1, -1, -1):
            f = E[level + 1]
            E[level] = project_propagator(2.0 * f + f @ f, manifold, 1.0)
        s.E = E
        s.Erev = E[:0:-1].copy()
        # its powers on demand (most intervals on a coarse grid are short)
        s.prefix_table = PowerPrefix(E[0], self.propagation_parameters()[3], self.build_powers, self.counters)
        nrmh = s.normM * s.h
        s.jc = 0 if nrmh <= 0.5 else int(math.ceil(math.log2(nrmh / 0.5)))
        s.psi1 = s.pst = None
        strides[j] = s
        self.account(a, d0)
        return s

    def powers(self, d, kc, a=None):
        """powers P[k] = Phi^(k+1) - I of the standard step, extended on demand beyond the
        default chunk (configurations whose step is limited by a fast oscillatory mode)"""
        if isinstance(d, _LazyDyn):
            table = d.prefix_table
            if table.fill is None:                  # unpickled complete table
                table.fill = self.build_powers
            if table.widen(kc) and a is not None:
                self.account(a, d)
            return table.prefix(kc)
        P = d.P
        if kc <= P.shape[0]:
            return P
        m = P.shape[0]
        new = np.empty((max(kc, 2 * m),) + P.shape[1:])
        new[:m] = P
        self.fill_powers(new, d.E[0], m, a)
        d.P = new
        if a is not None:
            self.account(a, d)
        return new

    def fill_powers(self, powers, step, start, a):
        """Ordered powers from row start on: the engine's fill, or group by group of a.M's partition (PWLSIM_BLOCKS=1;
        an extension without its configuration and the lazy prefix use the engine's fill)."""
        if a is not None and self.block_partitions() and a.cons_x is None:
            # (a projected step does not keep M's partition: dense fill)
            block_powers(powers, step, start, a.M, self.build_powers)
        else:
            self.build_powers(powers, step, start)

    @staticmethod
    def chunk_limit(d, h_base, chunk, chunk_max):
        """largest chunk for configuration d: the default chunk, or up to 512 steps (<= 4 MB of
        cached powers) when the step is limited by a fast oscillatory mode (h < h_base / 4)"""
        if d.h >= 0.25 * h_base:
            return chunk
        N = d.E.shape[1]
        return max(chunk, min(chunk_max, int(4e6 / (8.0 * N * N))))

    def first_integrals(self, a, d):
        if d.psi1 is None:
            L = d.L
            ps = np.empty_like(d.E)
            ps[L] = project_propagator(first_integral_taylor(a.M, d.h * 2.0 ** (-L)), a.manifold())
            for j in range(L - 1, -1, -1):
                ps[j] = 2.0 * ps[j + 1] + d.E[j + 1] @ ps[j + 1]
            d.psi1 = ps
            self.account(a, d)
        return d.psi1

    def integral_offsets(self, a, d):
        """Pt_j = int_0^{h 2^-j} (e^{Ms} - I) ds for all levels (E-form chain)."""
        if d.pst is None:
            L = d.L
            pt = np.empty_like(d.E)
            tL = d.h * 2.0 ** (-L)
            pt[L] = project_propagator(centered_integral_taylor(a.M, tL), a.manifold(), tL)
            for j in range(L - 1, -1, -1):
                tj1 = d.h * 2.0 ** (-(j + 1))
                pt[j] = 2.0 * pt[j + 1] + d.E[j + 1] @ pt[j + 1] + tj1 * d.E[j + 1]
            d.pst = pt
            self.account(a, d)
        return d.pst

    @staticmethod
    def bisection_levels(d, tol_t):
        return min(d.L, max(1, int(math.ceil(math.log2(max(d.h / tol_t, 1.0))))))
