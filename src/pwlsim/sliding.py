"""Filippov sliding along the guard of a zero-hysteresis comparator loop.

Two configurations A and B of the network, with state equations z' = M_A z and z' = M_B z on the augmented state z
(states, generator states and the constant coordinate), alternate on a guard c z = 0 that is the same linear function
of z in both: A drives it up (c M_A z > 0), B down (c M_B z < 0), and the logic between them reverses at once (a
comparator without hysteresis whose output resets a latch while its set input is still asserted, a bang-bang loop
without delay).  The ideal circuit then moves along the surface c z = 0 with the Filippov field

    z' = (1 - lam) M_A z + lam M_B z,     lam = c M_A z / (c M_A z - c M_B z)  in [0, 1]

(the convex combination of the two fields that is tangent to the surface: the equivalent control).  lam is the
fraction of time the chattering switch spends in B.

Affine case: when M_B - M_A has entries only in the constant column (the two configurations differ by a constant
source term, e.g. an ideal buck switch with its freewheeling diode), c M_B z - c M_A z = c d0 is constant, lam is a
linear function of z, and the sliding flow is the linear system z' = M_S z with M_S = M_A + d0 l^T, l = -c M_A / c d0:
it is propagated exactly by the matrix exponential like every configuration.  Otherwise (state-dependent
difference, e.g. a boost switch) the field is rational in z: the segment is integrated numerically (explicit
Runge-Kutta of order 8 with error control, relative tolerance SLIDING_RTOL, absolute tolerance SLIDING_RTOL x the
state scale) and marked as numerically integrated.

Exits: lam = 0 or lam = 1 (the surface stops being attractive on one side; in the affine case linear guards in z),
a guard of A or B other than the sliding one, or the end of the interval (a scheduled instant)."""
import math
import numpy as np
from scipy.linalg import expm

SLIDING_RTOL = 1e-12        # relative tolerance of the numerically integrated (non-affine) sliding segments
SLIDING_SAMPLES = 64        # sub-intervals per segment for the root bracketing of the exit guards
SLIDING_ROOT_RTOL = 1e-15   # exit time located to this fraction of the segment (bisection on the exact flow)


class SlidingMode(object):
    """the Filippov sliding flow of the pair (A, B) on the guard row c (affine or numerical, see the module)"""

    def __init__(self, MA, MB, c, z, scale):
        """MA, MB: the state matrices of the two configurations on the augmented state; c: the guard row; z: the state
        at the entry (its constant coordinates -- rows of both matrices zero: the constant input and the DC sources --
        fix the source term of the affine case); scale: state scale vector (absolute tolerance of the numerical
        case)"""
        self.MA = np.asarray(MA, float)
        self.MB = np.asarray(MB, float)
        self.c = np.asarray(c, float)
        z = np.asarray(z, float)
        self.scale = np.maximum(np.asarray(scale, float), 1e-300)
        D = self.MB - self.MA
        const = ~np.any(self.MA != 0.0, axis=1) & ~np.any(self.MB != 0.0, axis=1)
        self.affine = not np.any(D[:, ~const])
        self.d0 = D[:, const] @ z[const]
        self.cMA = self.c @ self.MA
        self.cMB = self.c @ self.MB
        if self.affine:
            cd = float(self.c @ self.d0)
            if cd == 0.0:
                raise ValueError('sliding: the two configurations do not move the guard differently')
            self.ell = -self.cMA / cd
            self.MS = self.MA + np.outer(self.d0, self.ell)

    def lam(self, z):
        if self.affine:
            return float(self.ell @ z)
        a, b = float(self.cMA @ z), float(self.cMB @ z)
        return a / (a - b)

    def field(self, z):
        if self.affine:
            return self.MS @ z
        lm = self.lam(z)
        return (1.0 - lm) * (self.MA @ z) + lm * (self.MB @ z)

    def attractive(self, z):
        """c M_A z > 0 > c M_B z: both fields point to the surface"""
        return float(self.cMA @ z) > 0.0 > float(self.cMB @ z)

    def project(self, z):
        """z moved onto the surface c z = 0 along the switching direction M_B z - M_A z"""
        d = self.MB @ z - self.MA @ z
        cd = float(self.c @ d)
        if cd == 0.0:
            return z
        return z - d * (float(self.c @ z) / cd)

    def saltation(self, z, M_in):
        """entry from the configuration with matrix M_in onto the surface: S = I + (f_S - f_in) c / (c f_in)"""
        f_in = M_in @ z
        cf = float(self.c @ f_in)
        S = np.eye(len(z))
        if cf != 0.0:
            S += np.outer(self.field(z) - f_in, self.c) / cf
        return S

    def jacobian(self, z):
        """d field / d z (the variational matrix of the numerical case)"""
        if self.affine:
            return self.MS
        a, b = float(self.cMA @ z), float(self.cMB @ z)
        den = a - b
        lm = a / den
        dl = (self.cMA * den - a * (self.cMA - self.cMB)) / den ** 2
        return (1.0 - lm) * self.MA + lm * self.MB + np.outer(self.MB @ z - self.MA @ z, dl)

    # ---------------------------------------------------------------- propagation
    def propagate(self, z0, tau_max, guards, Jz=None):
        """from z0 (on the surface) over at most tau_max: returns (tau, z, Jz, reason, flow) with reason None (tau =
        tau_max), 'lam0', 'lam1' or ('guard', k) for guards (rows G: the first one to reach zero from its sign at
        the start); flow(tau) -> z of the segment (exact for the affine case, dense output otherwise)"""
        z0 = np.asarray(z0, float)
        if self.affine:
            return self._propagate_affine(z0, tau_max, guards, Jz)
        return self._propagate_numeric(z0, tau_max, guards, Jz)

    def _exit_functions(self, guards, z0):
        G = np.zeros((0, len(z0))) if guards is None else np.asarray(guards, float)
        s0 = np.sign(G @ z0)
        s0[s0 == 0.0] = 1.0

        def values(z):
            out = [self.lam(z), 1.0 - self.lam(z)]
            if G.shape[0]:
                out.extend(list(s0 * (G @ z)))
            return np.array(out)
        return values

    def _locate(self, flow, values, tau_max):
        """first tau in (0, tau_max] where a value turns negative (bracketing on SLIDING_SAMPLES sub-intervals, then
        bisection to SLIDING_ROOT_RTOL of the segment), or None"""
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

    def _propagate_affine(self, z0, tau_max, guards, Jz):
        MS = self.MS
        flow = lambda tau: expm(MS * tau) @ z0
        values = self._exit_functions(guards, z0)
        tau, k = self._locate(flow, values, tau_max)
        reason = None
        if tau is None:
            tau = tau_max
        else:
            reason = 'lam0' if k == 0 else ('lam1' if k == 1 else ('guard', k - 2))
        E = expm(MS * tau)
        z = E @ z0
        if Jz is not None:
            Jz = E @ Jz
        return tau, z, Jz, reason, flow

    def _propagate_numeric(self, z0, tau_max, guards, Jz):
        from scipy.integrate import solve_ivp
        N = len(z0)
        sc = self.scale
        withJ = Jz is not None
        J0 = np.eye(N)

        def rhs(t, y):
            z = y[:N]
            f = self.field(z)
            if not withJ:
                return f
            Jm = y[N:].reshape(N, N)
            return np.concatenate([f, (self.jacobian(z) @ Jm).ravel()])
        y0 = np.concatenate([z0, J0.ravel()]) if withJ else z0
        atol = np.concatenate([SLIDING_RTOL * sc, np.full(N * N, SLIDING_RTOL)]) if withJ else SLIDING_RTOL * sc
        values = self._exit_functions(guards, z0)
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
                    reason = 'lam0' if k == 0 else ('lam1' if k == 1 else ('guard', k - 2))
                    break
        y = sol.y[:, -1]
        z = self.project(y[:N])
        if withJ:
            Jz = y[N:].reshape(N, N) @ Jz
        dense = sol.sol
        return tau, z, Jz, reason, (lambda tau_: dense(tau_)[:N])
