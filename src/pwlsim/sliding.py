"""Filippov sliding along the guards of zero-hysteresis comparator loops, on one surface or on the intersection of
several.

Each surface i is the guard c_i z = 0 of a comparator whose action reverses its own input at the threshold (its output
resets a latch while the set input is still asserted, a bang-bang loop without delay): one side of its switching, A_i,
drives c_i z up, the other, B_i, drives it down.  With k surfaces the network has 2^k configurations, indexed by the
bit mask b (bit i set: surface i on its side B_i), with state equations z' = M_b z on the augmented state z (states,
generator states and the constant coordinate).  The sliding motion stays on every surface:

    z' = sum_b w_b(lam) M_b z,     w_b = prod_i (lam_i if bit i of b else 1 - lam_i),     c_i z' = 0 for every i

lam_i is the share of time the chattering switch of surface i spends on B_i.  For one surface this is the Filippov
convex combination, lam = c M_A z / (c M_A z - c M_B z).  For several surfaces the convex combinations tangent to all of
them form in general a set (Filippov's inclusion, Dieci and Lopez's ambiguity on intersections); it is a single field,
Utkin's equivalent control, when the switchings act additively -- M_b = M_0 + sum_{i in b} (M_{e_i} - M_0), as for
switches in sub-circuits that share no element (two converters on one clock): then sum_b w_b M_b = M_0 + sum_i lam_i
D_i with D_i = M_{e_i} - M_0, the tangency conditions are linear in lam, (C D(z)) lam = -C M_0 z, and the motion is
unique when C D(z) is regular (the product of independent one-surface slidings when every surface sees only its own
switch: C D diagonal).  Switchings that interact (a configuration that is not the sum of the single switchings' changes)
are refused by name: the field on the intersection is not determined by the circuit.

Affine case: every D_i has entries only in the constant column (the switchings change source terms only, e.g. ideal
buck switches with their freewheeling diodes): D = [d_i] is constant, lam = L z with L = -(C D)^-1 C M_0 is linear,
and the motion is the linear system z' = M_S z, M_S = M_0 + D L, propagated exactly by the matrix exponential like
every configuration.  Otherwise (a state-dependent switching difference, e.g. a boost switch) the field is rational
in z: the segment is integrated numerically (explicit Runge-Kutta of order 8 with error control, relative tolerance
SLIDING_RTOL, absolute tolerance SLIDING_RTOL x the state scale) and marked as numerically integrated.

The motion is sliding where every lam_i lies in [0, 1] and every surface is attractive: c_i D_i z < 0 (A_i drives c_i z
up, B_i down, with the other surfaces' shares held).

Exits: lam_i = 0 or lam_i = 1 for some surface (it stops being attractive on one side), a guard of a configuration
other than the sliding ones, or the end of the interval (a scheduled instant)."""
import math
import numpy as np
from scipy.linalg import expm

from .errors import ChatteringError

SLIDING_RTOL = 1e-12        # relative tolerance of the numerically integrated (non-affine) sliding segments
SLIDING_SAMPLES = 64        # sub-intervals per segment for the root bracketing of the exit guards
SLIDING_ROOT_RTOL = 1e-15   # exit time located to this fraction of the segment (bisection on the exact flow)
SLIDING_ADDITIVE_RTOL = 1e-11   # switchings act additively: residual of M_b - M_0 - sum D_i within this of the terms
SLIDING_GAIN_RCOND = 1e-12      # C D regular: reciprocal condition number above this


class SlidingCoupled(ValueError):
    """the switchings of the surfaces interact: no unique field on their intersection"""


class SlidingMode(object):
    """the sliding flow on the surfaces C z = 0 of the configurations Ms (2^k matrices, bit i of the index set:
    surface i on its side B_i; see the module)"""

    def __init__(self, Ms, C, z, scale):
        """Ms: the state matrices of the 2^k configurations on the augmented state; C: the k guard rows (A_i drives
        row i up); z: the state at the entry (its constant coordinates -- rows of every matrix zero: the constant
        input and the DC sources -- fix the source terms of the affine case); scale: state scale vector (absolute
        tolerance of the numerical case).  Raises SlidingCoupled when the switchings do not act additively or
        C D is singular (no unique motion), ValueError when a surface's two sides move it alike."""
        self.C = np.atleast_2d(np.asarray(C, float))
        self.k = k = self.C.shape[0]
        self.Ms = [np.asarray(M, float) for M in Ms]
        if len(self.Ms) != 1 << k:
            raise ValueError('sliding: %d configurations for %d surfaces' % (len(self.Ms), k))
        z = np.asarray(z, float)
        self.scale = np.maximum(np.asarray(scale, float), 1e-300)
        M0 = self.M0 = self.Ms[0]
        self.dM = [self.Ms[1 << i] - M0 for i in range(k)]
        for b in range(1, 1 << k):
            if bin(b).count('1') < 2:
                continue
            terms = [M0] + [self.dM[i] for i in range(k) if b >> i & 1]
            res = self.Ms[b] - sum(terms)
            size = np.abs(self.Ms[b]) + sum(np.abs(t_) for t_ in terms)
            if np.any(np.abs(res) > SLIDING_ADDITIVE_RTOL * size):
                raise SlidingCoupled(
                    'the switchings of the %d surfaces interact (the configuration with surfaces %s on their second '
                    'side is not the sum of the single switchings\' changes): the convex combinations tangent to all '
                    'surfaces form a set, not one field (Filippov inclusion on an intersection of surfaces), and the '
                    'circuit does not determine the motion' % (k, [i for i in range(k) if b >> i & 1]))
        const = np.ones(len(z), bool)
        for M in self.Ms:
            const &= ~np.any(M != 0.0, axis=1)
        self.const = const
        self.affine = not any(np.any(d[:, ~const]) for d in self.dM)
        self.CM0 = self.C @ M0
        self.CdM = [self.C @ d for d in self.dM]
        if self.affine:
            D = np.column_stack([d[:, const] @ z[const] for d in self.dM])
            G = self.C @ D
            self._check_gain(G)
            self.D = D
            self.L = -np.linalg.solve(G, self.CM0)
            self.MS = M0 + D @ self.L

    def _check_gain(self, G):
        if np.any(np.diag(G) == 0.0):
            raise ValueError('sliding: the two sides of a surface move it alike (c_i D_i = 0)')
        if self.k > 1:
            try:
                rc = 1.0 / (np.linalg.norm(G, 1) * np.linalg.norm(np.linalg.inv(G), 1))
            except np.linalg.LinAlgError:
                rc = 0.0
            if rc <= SLIDING_GAIN_RCOND:
                raise SlidingCoupled('the switchings do not move the %d surfaces independently (C D singular, '
                                     'reciprocal condition %.1e): no unique equivalent control' % (self.k, rc))

    # ---------------------------------------------------------------- the field
    def _Dz(self, z):
        return np.column_stack([d @ z for d in self.dM])

    @staticmethod
    def _solve(G, rhs):
        try:
            return np.linalg.solve(G, rhs)
        except np.linalg.LinAlgError as exc:
            raise ChatteringError('sliding: C D singular, no unique equivalent control') from exc

    def lam(self, z):
        """the shares lam_i (array of k)"""
        z = np.asarray(z, float)
        if self.affine:
            return self.L @ z
        return -self._solve(self.C @ self._Dz(z), self.CM0 @ z)

    def weights(self, z):
        """the shares of the 2^k configurations, w_b = prod_i (lam_i if bit i of b else 1 - lam_i)"""
        return mix_weights(self.lam(z))

    def field(self, z):
        if self.affine:
            return self.MS @ z
        return self.M0 @ z + self._Dz(z) @ self.lam(z)

    def gains(self, z):
        """c_i D_i z: negative when the sides of surface i drive it in opposite senses (A_i up, B_i down)"""
        if self.affine:
            return np.diag(self.C @ self.D).copy()
        return np.array([float(self.CdM[i][i] @ z) for i in range(self.k)])

    def attractive(self, z):
        """every share inside (0, 1) and every surface attractive (see the module)"""
        lm = self.lam(z)
        return bool(np.all(lm > 0.0) and np.all(lm < 1.0) and np.all(self.gains(z) < 0.0))

    def project(self, z):
        """z moved onto every surface C z = 0 along the switching directions D(z)"""
        z = np.asarray(z, float)
        D = self.D if self.affine else self._Dz(z)
        G = self.C @ D
        return z - D @ self._solve(G, self.C @ z)

    def saltation(self, z, M_in, i=0):
        """entry from the flow z' = M_in z across surface i onto the sliding motion: S = I + (f_S - f_in) c_i / (c_i
        f_in)"""
        f_in = M_in @ z
        cf = float(self.C[i] @ f_in)
        S = np.eye(len(z))
        if cf != 0.0:
            S += np.outer(self.field(z) - f_in, self.C[i]) / cf
        return S

    def jacobian(self, z):
        """d field / d z (the variational matrix of the numerical case)"""
        if self.affine:
            return self.MS
        lm = self.lam(z)
        Dz = self._Dz(z)
        G = self.C @ Dz
        dl = -self._solve(G, self.CM0 + sum(lm[i] * self.CdM[i] for i in range(self.k)))
        return self.M0 + sum(lm[i] * self.dM[i] for i in range(self.k)) + Dz @ dl

    # ---------------------------------------------------------------- propagation
    def propagate(self, z0, tau_max, exits=None, Jz=None):
        """from z0 (on the surfaces) over at most tau_max: returns (tau, z, Jz, reason, flow) with reason None (tau =
        tau_max), ('lam0', i), ('lam1', i) or ('guard', g); exits: (E, offsets, owners), the exit functions
        E z + offset of the guards (each positive or zero at the start; the first to turn negative ends the segment
        with reason ('guard', its owner)); flow(tau) -> z of the segment (exact for the affine case, dense output
        otherwise)"""
        z0 = np.asarray(z0, float)
        if self.affine:
            return self._propagate_affine(z0, tau_max, exits, Jz)
        return self._propagate_numeric(z0, tau_max, exits, Jz)

    def _reason(self, j, exits):
        k = self.k
        if j < k:
            return ('lam0', j)
        if j < 2 * k:
            return ('lam1', j - k)
        return ('guard', int(exits[2][j - 2 * k]))

    def _exit_functions(self, exits):
        E, off = (None, None) if exits is None or not len(exits[1]) else (np.asarray(exits[0], float),
                                                                          np.asarray(exits[1], float))

        def values(z):
            lm = self.lam(z)
            out = [lm, 1.0 - lm]
            if E is not None:
                out.append(E @ z + off)
            return np.concatenate(out)
        return values

    def _locate(self, flow, values, tau_max):
        """first tau in (0, tau_max] where a value turns negative (bracketing on SLIDING_SAMPLES sub-intervals, then
        bisection to SLIDING_ROOT_RTOL of the segment), or None; a value that starts negative and is meant to exit when
        it turns positive is handled by the caller's sign"""
        v0 = values(flow(0.0))
        live = v0 >= 0.0
        ts = np.linspace(0.0, tau_max, SLIDING_SAMPLES + 1)
        prev = 0.0
        for t_ in ts[1:]:
            v = values(flow(t_))
            hit = live & (v < 0.0)
            if hit.any():
                lo, hi = prev, t_
                while hi - lo > SLIDING_ROOT_RTOL * max(tau_max, 1e-300):
                    mid = 0.5 * (lo + hi)
                    vm = values(flow(mid))
                    if np.any(live & (vm < 0.0)):
                        hi = mid
                    else:
                        lo = mid
                    if mid in (lo, hi) and hi - lo <= 0.0:
                        break
                vh = values(flow(hi))
                k = int(np.argmax(np.where(live & (vh < 0.0), -vh, -np.inf)))
                return hi, k
            prev = t_
        return None, None


    def _propagate_affine(self, z0, tau_max, exits, Jz):
        MS = self.MS
        flow = lambda tau: expm(MS * tau) @ z0
        values = self._exit_functions(exits)
        tau, k = self._locate(flow, values, tau_max)
        reason = None
        if tau is None:
            tau = tau_max
        else:
            reason = self._reason(k, exits)
        E = expm(MS * tau)
        z = E @ z0
        if Jz is not None:
            Jz = E @ Jz
        return tau, z, Jz, reason, flow

    def _propagate_numeric(self, z0, tau_max, exits, Jz):
        from scipy.integrate import solve_ivp
        N = len(z0)
        sc = self.scale
        withJ = Jz is not None
        J0 = np.eye(N)
        values = self._exit_functions(exits)

        def rhs(t, y):
            z = y[:N]
            f = self.field(z)
            if not withJ:
                return f
            Jm = y[N:].reshape(N, N)
            return np.concatenate([f, (self.jacobian(z) @ Jm).ravel()])
        y0 = np.concatenate([z0, J0.ravel()]) if withJ else z0
        atol = np.concatenate([SLIDING_RTOL * sc, np.full(N * N, SLIDING_RTOL)]) if withJ else SLIDING_RTOL * sc
        events = []
        nvals = len(values(z0))
        for k in range(nvals):
            def ev(t, y, k=k):
                return values(y[:N])[k]
            ev.terminal = True
            ev.direction = -1
            events.append(ev)
        sol = solve_ivp(rhs, (0.0, tau_max), y0, method='DOP853', rtol=SLIDING_RTOL, atol=atol, events=events,
                        dense_output=True)
        if sol.status < 0:
            raise ArithmeticError('sliding: the numerical integration failed: %s' % sol.message)
        tau = float(sol.t[-1])
        reason = None
        if sol.status == 1:
            for k, te in enumerate(sol.t_events):
                if len(te) and abs(float(te[0]) - tau) <= 1e-15 * max(tau, 1e-300):
                    reason = self._reason(k, exits)
                    break
        y = sol.y[:, -1]
        z = self.project(y[:N])
        if withJ:
            Jz = y[N:].reshape(N, N) @ Jz
        dense = sol.sol
        return tau, z, Jz, reason, (lambda tau_: dense(tau_)[:N])


def mix_weights(lam):
    """w_b = prod_i (lam_i if bit i of b else 1 - lam_i) for b = 0 .. 2^k - 1"""
    lam = np.atleast_1d(np.asarray(lam, float))
    w = np.ones(1)
    for i, l in enumerate(lam):
        w = np.concatenate([w * (1.0 - l), w * l])
    return w
