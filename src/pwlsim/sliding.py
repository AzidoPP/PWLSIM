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
every configuration; its exits are zeros of functions linear in z, read SLIDING_PERIOD_SAMPLES times per period of the
fastest oscillation that has not decayed, at dyadic points of the first step, with the minimum between two points where
the slopes admit one.  Otherwise (a state-dependent switching difference, e.g. a boost switch) the field is rational
in z: the segment is integrated numerically (explicit Runge-Kutta of order 8 with error control, relative tolerance
SLIDING_RTOL, absolute tolerance SLIDING_RTOL x the state scale) and marked as numerically integrated.

The motion is sliding where every lam_i lies in [0, 1] and every surface is attractive: c_i D_i z < 0 (A_i drives c_i z
up, B_i down, with the other surfaces' shares held).

Exits: lam_i = 0 or lam_i = 1 for some surface (it stops being attractive on one side), a guard of a configuration
other than the sliding ones, or the end of the interval (a scheduled instant).

Where the switching difference depends on the state, lam_i = N_i / d with d = det C D(z) and N_i the same determinant
with column i replaced by -C M_0 z (Cramer): a quotient with a pole where d = 0 (e.g. where the voltage across the
chattering switch vanishes), which can lie shortly after the exit and beyond which the quotient has the other sign.
The exits are therefore read from N_i / d_0 and (d - N_i) / d_0, d_0 = d at the entry: polynomials of z, positive
exactly where 0 < lam_i < 1 and d keeps its sign.  They are read at SLIDING_STEP_SAMPLES points of every integration
step.  For the part of a step beyond the exit the field continues with lam_i held SLIDING_SHARE_MARGIN outside [0, 1]."""
import math
import numpy as np
from scipy.linalg import eig, expm

from .errors import ChatteringError

SLIDING_RTOL = 1e-12        # relative tolerance of the numerically integrated (non-affine) sliding segments
SLIDING_SAMPLES = 64        # least number of points of an affine segment at which its exit functions are read
SLIDING_PERIOD_SAMPLES = 16 # ... and per period of the fastest oscillation of its flow
SLIDING_DECAYED = 36.0      # time constants after which a mode of the flow has decayed to rounding
SLIDING_EXCITED = 1e-12     # a mode that moves no state by this fraction of its size is not in the motion
SLIDING_PANELS = 32         # least number of panels of a segment on each of which its outputs are one polynomial (record)
SLIDING_PANEL_LIMIT = 20000 # ... and the largest number
SLIDING_STEP_SAMPLES = 8    # ... and per integration step of a numerically integrated segment
SLIDING_SHARE_MARGIN = 1.0  # a share is continued to this distance outside [0, 1] in the trial steps past an exit
SLIDING_GRIP = 1e-8         # C D(z) counts as zero at the end of a segment below this fraction of its value at the entry
SLIDING_ROOT_RTOL = 1e-15   # exit time located to this fraction of the segment (bisection on the exact flow)
SLIDING_ADDITIVE_RTOL = 1e-11   # switchings act additively: residual of M_b - M_0 - sum D_i within this of the terms
SLIDING_NEGLIGIBLE = 1e-9       # a difference of two configurations that moves no state by more in a period is none
SLIDING_GAIN_RCOND = 1e-12      # C D regular: reciprocal condition number of |C_i D_i|^-1/2 C D |C_j D_j|^-1/2 above this


class SlidingCoupled(ValueError):
    """the switchings of the surfaces interact: no unique field on their intersection"""


class ExactFlow(object):
    """tau -> the state at tau of the linear motion z' = MS z from z0"""
    __slots__ = ('MS', 'z0')

    def __init__(self, MS, z0):
        self.MS = MS
        self.z0 = z0

    def __call__(self, tau):
        return expm(self.MS * tau) @ self.z0


class DenseFlow(object):
    """tau -> the state (the first `count` components) at tau of a numerically integrated motion: the interpolants
    `parts` of the steps between the `times`"""
    __slots__ = ('times', 'count', 'solution')

    def __init__(self, times, parts, count):
        from scipy.integrate import OdeSolution
        self.times = np.array(times)
        self.count = count
        self.solution = OdeSolution(times, parts)

    def __call__(self, tau):
        return self.solution(tau)[:self.count]


class SlidingMode(object):
    """the sliding flow on the surfaces C z = 0 of the configurations Ms (2^k matrices, bit i of the index set:
    surface i on its side B_i; see the module)"""

    def __init__(self, Ms, C, z, scale, period=0.0):
        """Ms: the state matrices of the 2^k configurations on the augmented state; C: the k guard rows (A_i drives
        row i up); z: the state at the entry (its constant coordinates -- rows of every matrix zero: the constant
        input and the DC sources -- fix the source terms of the affine case); scale: state scale vector (absolute
        tolerance of the numerical case); period: that of the timing (0: none).  Raises SlidingCoupled when the switchings do not act additively or
        C D is singular at z (no unique motion), ValueError when a surface's two sides move it alike there."""
        self.C = np.atleast_2d(np.asarray(C, float))
        self.k = k = self.C.shape[0]
        self.Ms = [np.asarray(M, float) for M in Ms]
        if len(self.Ms) != 1 << k:
            raise ValueError('sliding: %d configurations for %d surfaces' % (len(self.Ms), k))
        z = np.asarray(z, float)
        self.scale = np.maximum(np.asarray(scale, float), 1e-300)
        M0 = self.M0 = self.Ms[0]
        # entries equal in two configurations: within SLIDING_ADDITIVE_RTOL of the terms they are formed from, or different
        # by what moves their state by less than SLIDING_NEGLIGIBLE of its scale in a period (the rows of a state that a
        # constraint holds, a capacitor across a source, are rounding only)
        relative = np.maximum(self.scale, np.abs(z)) / self.scale[:, None]

        def equal(difference, terms):
            return (np.abs(difference) <= SLIDING_ADDITIVE_RTOL * terms) | (
                np.abs(difference) * relative * period <= (SLIDING_NEGLIGIBLE if period > 0.0 else -1.0))
        change = [self.Ms[1 << i] - M0 for i in range(k)]
        self.dM = [np.where(equal(d, np.abs(self.Ms[1 << i]) + np.abs(M0)), 0.0, d) for i, d in enumerate(change)]
        for b in range(1, 1 << k):
            if bin(b).count('1') < 2:
                continue
            terms = [M0] + [change[i] for i in range(k) if b >> i & 1]
            res = self.Ms[b] - sum(terms)
            size = np.abs(self.Ms[b]) + sum(np.abs(t_) for t_ in terms)
            if not np.all(equal(res, size)):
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
        D = self._Dz(z)
        G = self.C @ D
        self._check_gain(G)
        if self.affine:
            self.D = D
            self.L = -np.linalg.solve(G, self.CM0)
            self.MS = M0 + D @ self.L
            self.onto = D @ np.linalg.inv(G)
        else:
            # the shortest way onto the surfaces in the metric of the switching directions D_i z of all states of the
            # scale: it moves what the switchings move, and stays regular where C D(z) vanishes along the segment
            box = np.maximum(self.scale, np.abs(z))
            V = np.hstack([d * box for d in self.dM])
            self.onto = np.linalg.solve(self.C @ V @ V.T @ self.C.T, self.C @ V @ V.T).T

    def _check_gain(self, G):
        """C D regular, judged after scaling every surface and every switching direction to a unit diagonal: the ratio of
        the surfaces' speeds (two converters of different time scale) is no coupling"""
        own = np.sqrt(np.abs(np.diag(G)))
        if np.any(own == 0.0):
            raise ValueError('sliding: the two sides of a surface move it alike (c_i D_i = 0)')
        G = G / own[:, None] / own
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

    def shares(self, Z):
        """lam of every row of Z, (rows, k)"""
        if self.affine:
            return Z @ self.L.T
        return np.array([self.lam(z) for z in Z]).reshape(-1, self.k)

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
        """z moved onto every surface C z = 0 along the switching directions"""
        z = np.asarray(z, float)
        return z - self.onto @ (self.C @ z)

    def saltation(self, z):
        """At entry, C J_out = 0 and the sensitivity jump lies in the switching directions D(z).
        This also applies when the incoming trajectory already slides on some of the surfaces."""
        D = self.D if self.affine else self._Dz(z)
        return np.eye(len(z)) - D @ self._solve(self.C @ D, self.C)

    def _cramer(self, z):
        """(N, d) with lam_i = N_i / d (see the module)"""
        G, h = self.C @ self._Dz(z), -(self.CM0 @ z)
        if self.k == 1:
            return h, float(G[0, 0])
        N = np.empty(self.k)
        for i in range(self.k):
            column = G.copy()
            column[:, i] = h
            N[i] = np.linalg.det(column)
        return N, float(np.linalg.det(G))

    def continued(self, z, d0, variation=False):
        """the field at z with every share held SLIDING_SHARE_MARGIN outside [0, 1] where it lies farther out (d0: the
        determinant d at the entry), finite for every z, and with `variation` its derivative d field / d z, else None"""
        N, d = self._cramer(z)
        N, d, m = N / d0, d / d0, SLIDING_SHARE_MARGIN
        high = N >= (1.0 + m) * d
        low = ~high & (N <= -m * d)
        inside = ~(high | low)                          # d > 0 there
        lm = np.where(high, 1.0 + m, -m)
        lm[inside] = N[inside] / d
        Dz = self._Dz(z)
        f = self.M0 @ z + Dz @ lm
        if not variation:
            return f, None
        J = self.M0 + sum(lm[i] * self.dM[i] for i in range(self.k))
        if inside.any():
            dl = -self._solve(self.C @ Dz, self.CM0 + sum(lm[i] * self.CdM[i] for i in range(self.k)))
            J = J + Dz[:, inside] @ dl[inside]
        return f, J

    def motion(self, z, z0):
        """the field at z on a segment entered at z0, finite at its exit too"""
        return self.MS @ z if self.affine else self.continued(z, self._cramer(z0)[1])[0]

    def grip_lost(self, z, z0):
        """whether a segment entered at z0 ends at z because the switchings no longer move the surfaces (d = 0): the share
        is inside [0, 1] there and the motion after it does not continue the field"""
        return not self.affine and abs(self._cramer(z)[1]) <= SLIDING_GRIP * abs(self._cramer(z0)[1])

    # ---------------------------------------------------------------- propagation
    def flow(self, z0, tau):
        """tau -> z of the motion from z0 over [0, tau]"""
        return ExactFlow(self.MS, z0) if self.affine else self._propagate_numeric(z0, tau, None, None)[4]

    def propagate(self, z0, tau_max, exits=None, Jz=None):
        """from z0 (on the surfaces) over at most tau_max: returns (tau, z, Jz, reason, flow, armed) with reason None
        (tau = tau_max), ('lam0', i), ('lam1', i) or ('guard', g).  exits: (E, offsets, arms), the functions
        E z + offset of the guards, each positive or zero at the start.  The first with arms -1 to turn negative ends the
        segment, reason ('guard', its index); one with arms g >= 0 ends nothing: once it is negative, function g is
        watched from there on (and not before), and armed (a boolean per function) says so.  flow(tau) -> z of the
        segment (exact for the affine case, dense output otherwise)"""
        z0 = np.asarray(z0, float)
        if self.affine:
            return self._propagate_affine(z0, tau_max, exits, Jz)
        return self._propagate_numeric(z0, tau_max, exits, Jz)

    def _reason(self, j):
        k = self.k
        if j < k:
            return ('lam0', j)
        if j < 2 * k:
            return ('lam1', j - k)
        return ('guard', j - 2 * k)

    def _exit_functions(self, exits, z0):
        """(values, live, arms) with values(z): k functions positive while lam_i > 0, k positive while lam_i < 1, then the
        guards' E z + offset; live, arms: _watched_from"""
        E, off = (None, None) if exits is None or not len(exits[1]) else (np.asarray(exits[0], float),
                                                                          np.asarray(exits[1], float))
        d0 = self._cramer(z0)[1]

        def values(z):
            N, d = self._cramer(z)
            out = [N / d0, (d - N) / d0]
            if E is not None:
                out.append(E @ z + off)
            return np.concatenate(out)
        return (values,) + self._watched_from(exits, z0, values(z0))

    def _watched_from(self, exits, z0, start):
        """(live, arms) of the exit functions with the values start at z0.  live: watched from there; a guard that stands on
        its exit is read as zero whatever the sign of its rounding (a segment that follows one ended by this guard).
        arms: per function, the one it arms or -1"""
        E, off = (None, None) if exits is None or not len(exits[1]) else exits[:2]
        rounding = np.zeros(len(start))
        arms = np.full(len(start), -1)
        if E is not None:
            rounding[2 * self.k:] = 4 * len(z0) * np.finfo(float).eps * (np.abs(E) @ np.abs(z0) + np.abs(off))
            arms[2 * self.k:] = np.where(exits[2] >= 0, exits[2] + 2 * self.k, -1)
        live = start >= -rounding
        live[arms[arms >= 0]] = False
        return live, arms

    @staticmethod
    def _first_exit(flow, values, live, arms, points, width):
        """(tau, index) of the first of the `live` exit functions to turn negative, bracketed between consecutive
        points and bisected to `width`, or None.  A live function that arms another one hands over to it (in `live`) at
        the first point where it is negative"""
        ends = arms < 0

        def arm(v):
            done = live & ~ends & (v < 0.0)
            live[arms[done]] = True
            live[done] = False
        lo = points[0]
        for hi in points[1:]:
            v = values(flow(hi))
            if np.any(live & ends & (v < 0.0)):
                while hi - lo > width:
                    mid = 0.5 * (lo + hi)
                    if not lo < mid < hi:
                        break
                    if np.any(live & ends & (values(flow(mid)) < 0.0)):
                        hi = mid
                    else:
                        lo = mid
                v = values(flow(hi))
                index = int(np.argmax(np.where(live & ends & (v < 0.0), -v, -np.inf)))
                arm(v)
                return float(hi), index
            arm(v)
            lo = hi
        return None

    def _armed(self, live, arms):
        """per function of the guards, whether it has armed the one it stands before"""
        armed = np.zeros(len(arms), dtype=bool)
        waiting = arms >= 0
        armed[waiting] = live[arms[waiting]]
        return armed[2 * self.k:]

    def _modes(self, z0):
        """the eigenvalues of the exact flow whose modes the motion from z0 contains"""
        values, left, right = eig(self.MS, left=True, right=True)
        with np.errstate(divide='ignore', invalid='ignore'):
            share = np.abs(left.conj().T @ z0) / np.abs(np.sum(left.conj() * right, axis=0))
            amplitude = np.max(np.abs(right) / np.maximum(self.scale, np.abs(z0))[:, None], axis=0) * share
        return values[~(amplitude <= SLIDING_EXCITED)]

    @staticmethod
    def _longest(modes, t, most, parts):
        """`most`, or 1 / parts of the period of the fastest oscillation of the modes that has not decayed at t"""
        fast = np.max(np.abs(modes.imag) * (-modes.real * t < SLIDING_DECAYED), initial=0.0)
        return min(most, 2.0 * math.pi / (parts * fast)) if fast else most

    @staticmethod
    def _opening(modes, h):
        """the lengths of the intervals up to h that end at its dyadic points, from below the fastest time constant on"""
        depth = max(0, min(50, math.ceil(math.log2(max(8.0 * h * float(np.max(np.abs(modes), initial=0.0)), 1.0)))))
        return [h * 2.0 ** -depth] + [h * 2.0 ** -j for j in range(depth, 0, -1)]

    def panels(self, tau, z0, flow):
        """the edges of panels of [0, tau] on each of which the flow from z0 is one smooth piece: at the dyadic points of the first
        panel and half a period of the fastest oscillation alive wide (exact flow), or at the integration steps"""
        if tau <= 0.0:
            return np.zeros(1)
        if not self.affine:
            return np.union1d(np.linspace(0.0, tau, SLIDING_PANELS + 1), np.clip(flow.times, 0.0, tau))
        modes = self._modes(z0)
        least = tau / SLIDING_PANEL_LIMIT
        h = max(self._longest(modes, 0.0, tau / SLIDING_PANELS, 2), least)
        edges = [0.0] + list(np.cumsum(self._opening(modes, h)))
        while edges[-1] < tau * (1.0 - 1e-12):
            while 2.0 * h <= max(self._longest(modes, edges[-1], tau / SLIDING_PANELS, 2), least):
                h *= 2.0
            edges.append(min(edges[-1] + h, tau))
        edges[-1] = tau
        return np.array(edges)

    def states(self, edges, points, z0, flow):
        """the states at the points (fractions of a panel) of every panel, one row each in the order of time"""
        if not self.affine:
            return np.array([flow(a + (b - a) * x) for a, b in zip(edges[:-1], edges[1:]) for x in points])
        out, z, tables = [], np.asarray(z0, float), {}
        for width in np.diff(edges):
            if width not in tables:
                tables[width] = np.array([expm(self.MS * (width * x)) for x in points]), expm(self.MS * width)
            inside, whole = tables[width]
            out.append(inside @ z)
            z = whole @ z
        return np.concatenate(out)

    def _first_linear_exit(self, rows, offsets, z0, live, arms, tau_max):
        """_first_exit of the functions rows z + offsets along z' = MS z: read at points no farther apart than the module
        states, the minimum between two points where the slopes admit one, each zero bisected on the exact flow"""
        MS = self.MS
        slopes = rows @ MS
        ends = arms < 0
        width = SLIDING_ROOT_RTOL * tau_max
        modes = self._modes(z0)
        tables = {}

        def table(length):
            if length not in tables:
                tables[length] = expm(MS * length)
            return tables[length]

        def longest(t):
            """the distance of the points from t on"""
            return self._longest(modes, t, tau_max / SLIDING_SAMPLES, SLIDING_PERIOD_SAMPLES)

        def locate(z, length, inside):
            """(time, state) from which on inside holds in the interval of this length from z, None: only at its end"""
            low, found = 0.0, None
            while length > width:
                length *= 0.5
                middle = table(length) @ z
                if inside(middle):
                    found = low + length, middle
                else:
                    low, z = low + length, middle
            return found

        def candidates(F0, G0, F1, G1, length):
            """the live functions that are negative at the end of the interval, or may have been inside it"""
            with np.errstate(divide='ignore', invalid='ignore'):
                s = np.clip((F1 - F0 - G1 * length) / (G0 - G1), 0.0, length)
                dips = (G0 < 0.0) & (G1 > 0.0) & (2.0 * (F0 + G0 * s) < np.minimum(F0, F1))
            return live & ((F1 < 0.0) | dips)

        def first_zero(z, length, F1, found):
            """(time, state, index) of the first zero of the functions `found` in the interval, or None"""
            best = None
            for j in np.flatnonzero(found):
                value, slope = (lambda x: rows[j] @ x + offsets[j]), (lambda x: slopes[j] @ x)
                if F1[j] < 0.0:
                    at = locate(z, length, lambda x: value(x) < 0.0)
                else:
                    lowest = locate(z, length, lambda x: slope(x) >= 0.0)
                    if lowest is None or value(lowest[1]) >= 0.0:
                        continue
                    at = locate(z, length, lambda x: value(x) < 0.0 or slope(x) >= 0.0)
                at = at if at is not None else (length, table(length) @ z)
                if best is None or at[0] < best[0]:
                    best = at + (int(j),)
            return best

        def search(t, z, length):
            """the first end inside the interval from (t, z): (time, index), else None; functions armed on the way"""
            while length > 0.0:
                z1 = table(length) @ z
                F1 = rows @ z1 + offsets
                found = candidates(rows @ z + offsets, slopes @ z, F1, slopes @ z1, length)
                zero = first_zero(z, length, F1, found) if found.any() else None
                if zero is None:
                    return None
                if ends[zero[2]]:
                    return t + zero[0], zero[2]
                live[zero[2]] = False
                live[arms[zero[2]]] = True
                t, z, length = t + zero[0], zero[1], length - zero[0]
            return None

        if tau_max <= 0.0:
            return None
        h = longest(0.0)
        t, z = 0.0, z0
        for length in self._opening(modes, h):
            hit = search(t, z, length)
            if hit is not None:
                return hit
            t, z = t + length, table(length) @ z
        while t < tau_max - width:
            while 2.0 * h <= longest(t):
                h *= 2.0
            count = min(SLIDING_SAMPLES, max(1, math.ceil((tau_max - t) / h * (1.0 - 1e-12))))
            step = min(h, tau_max - t)
            Z = [z]
            for _ in range(count if step == h else 1):
                Z.append(table(step) @ Z[-1])
            Z = np.array(Z)
            F, G = Z @ rows.T + offsets, Z @ slopes.T
            for i in range(len(Z) - 1):
                length = min(step, tau_max - t)
                if length > 0.0 and candidates(F[i], G[i], F[i + 1], G[i + 1], step).any():
                    hit = search(t, Z[i], length)
                    if hit is not None:
                        return hit
                t += length
            z = Z[-1]
        return None

    def _propagate_affine(self, z0, tau_max, exits, Jz):
        MS = self.MS
        flow = ExactFlow(MS, z0)
        rows, offsets = np.vstack([self.L, -self.L]), np.repeat([0.0, 1.0], self.k)
        if exits is not None and len(exits[1]):
            rows, offsets = np.vstack([rows, exits[0]]), np.concatenate([offsets, exits[1]])
        live, arms = self._watched_from(exits, z0, rows @ z0 + offsets)
        hit = self._first_linear_exit(rows, offsets, z0, live, arms, tau_max)
        tau, reason = (tau_max, None) if hit is None else (hit[0], self._reason(hit[1]))
        E = expm(MS * tau)
        return tau, E @ z0, None if Jz is None else E @ Jz, reason, flow, self._armed(live, arms)

    def _propagate_numeric(self, z0, tau_max, exits, Jz):
        from scipy.integrate import DOP853
        N = len(z0)
        withJ = Jz is not None
        d0 = self._cramer(z0)[1]
        values, live, arms = self._exit_functions(exits, z0)

        def rhs(t, y):
            f, J = self.continued(y[:N], d0, withJ)
            return np.concatenate([f, (J @ y[N:].reshape(N, N)).ravel()]) if withJ else f
        y0 = np.concatenate([z0, np.eye(N).ravel()]) if withJ else z0
        atol = SLIDING_RTOL * np.concatenate([self.scale, np.ones(len(y0) - N)])
        def check(t, possible):
            """a step that is not made whatever its length, or a motion that is not finite, refuses the segment"""
            if not possible:
                raise ChatteringError('sliding: the numerical integration of the motion fails %.6g s after its start: no step '
                                      'gives a finite state within its tolerance' % t)
        check(0.0, np.all(np.isfinite(rhs(0.0, y0))))
        solver = DOP853(rhs, 0.0, y0, tau_max, rtol=SLIDING_RTOL, atol=atol)
        times, parts, hit = [0.0], [], None
        while solver.status == 'running' and hit is None:
            solver.step()
            check(solver.t, solver.status != 'failed')
            times.append(solver.t)
            parts.append(solver.dense_output())
            hit = self._first_exit(lambda tau: parts[-1](tau)[:N], values, live, arms,
                                   np.linspace(solver.t_old, solver.t, SLIDING_STEP_SAMPLES + 1),
                                   SLIDING_ROOT_RTOL * tau_max)
        tau, reason = (float(solver.t), None) if hit is None else (hit[0], self._reason(hit[1]))
        y = solver.y if hit is None else parts[-1](tau)
        flow = DenseFlow(times, parts, N)
        return tau, self.project(y[:N]), y[N:].reshape(N, N) @ Jz if withJ else None, reason, flow, self._armed(live, arms)


def mix_weights(lam):
    """w_b = prod_i (lam_i if bit i of b else 1 - lam_i) for b = 0 .. 2^k - 1 (last axis; lam: k shares in the last)"""
    lam = np.atleast_1d(np.asarray(lam, float))
    w = np.ones(lam.shape[:-1] + (1,))
    for i in range(lam.shape[-1]):
        share = lam[..., i:i + 1]
        w = np.concatenate([w * (1.0 - share), w * share], axis=-1)
    return w
