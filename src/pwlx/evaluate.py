"""Exact values of a pwlsim Result at given times: output expressions, states, and the alignment of its events with
the switching instants of a sampled SIMPLIS table."""
import numpy as np

from pwlsim.netlist import edge_band


def sample_clusters(t, T, rel=1e-15):
    """SIMPLIS writes every switching instant as a cluster of samples (before / after, ~1e-21 s apart; several for
    cascaded events).  Returns a list of (first index, last index) of the clusters (gaps < rel * T, or < 16 ulp of t:
    late in a long transient the ~1e-21 s spacing is below the resolution of t: SIMPLIS then writes 0 ... 4 ulp)."""
    t = np.asarray(t, float)
    if len(t) < 2:
        return []
    gap = np.diff(t) < np.maximum(rel * T, 16.0 * np.spacing(np.abs(t[1:])))
    out, j = [], 0
    while j < len(gap):
        if gap[j]:
            k = j
            while k < len(gap) and gap[k]:
                k += 1
            out.append((j, k))
            j = k
        else:
            j += 1
    return out


class PwlGrid(object):
    """exact pwlsim solution of a Result at the sample times t of a SIMPLIS table (pwlsim time, inside
    [res.t0, res.t1]).  The full state z (states and inputs) at every time is computed once (Result.state_at), and an
    output expression is then one product per piece (Result.values_at).
    Event alignment (T given): SIMPLIS sample clusters (switching instants) and pwlsim piece boundaries are matched
    one-to-one in time order within tol = max(tol_abs, tol_rel T) (defaults 1e-12 s, 5e-8 T: the two programs place
    an event at slightly different times when their orbits differ slightly -- a crossing with a small rate, e.g. the
    end of a reverse recovery at 20 mA, turns a 1e-8 relative orbit difference into a 1e-13 s time difference); a
    matched cluster's first sample takes the pwlsim state at the end of the piece ending there (before the event),
    its other samples the start of the last piece beginning there (after the event, cascades included).  Clusters
    without a pwlsim event nearby (control-logic events) are evaluated at their times.  `aligned` / `unmatched` =
    numbers of matched / other clusters, `max_offset` = largest |time difference| of a matched pair."""

    def __init__(self, res, t, T=None, tol_abs=1e-12, tol_rel=5e-8):
        self.res = res
        t = np.atleast_1d(np.asarray(t, float))
        self.t = t
        n = len(t)
        npcs = len(res.pieces)
        tas = np.array([p.ta for p in res.pieces])
        tbs = np.array([p.tb for p in res.pieces])
        # piece index and a fixed state (piece end / start) for event-aligned samples
        fixed = {}            # sample index -> (piece index, 'a' | 'b')
        self.aligned, self.unmatched, self.max_offset = 0, 0, 0.0
        if T is not None and npcs > 1:
            bnd = np.unique(tas[1:])
            tol = max(tol_abs, tol_rel * T)
            used = np.zeros(len(bnd), dtype=bool)
            jb = 0
            for (j0, j1) in sample_clusters(t, T):
                tc = 0.5 * (t[j0] + t[j1])
                while jb < len(bnd) and (bnd[jb] < tc - tol or used[jb]):
                    jb += 1
                cand = [c for c in range(jb, len(bnd)) if bnd[c] <= tc + tol and not used[c]]
                if not cand:
                    self.unmatched += 1
                    continue
                c = min(cand, key=lambda q: abs(bnd[q] - tc))
                used[c] = True
                self.max_offset = max(self.max_offset, abs(bnd[c] - tc))
                tb = bnd[c]
                # piece ending at tb (before the first event at tb) and the last piece starting at tb
                k_end = int(np.nonzero(tbs <= tb + 1e-300)[0][-1]) if np.any(tbs <= tb) else 0
                starts = np.nonzero(tas == tb)[0]
                k_start = int(starts[-1]) if len(starts) else min(k_end + 1, npcs - 1)
                fixed[j0] = (k_end, "b")
                for jj in range(j0 + 1, j1 + 1):
                    fixed[jj] = (k_start, "a")
                self.aligned += 1
        self.k = np.clip(np.searchsorted(tas, t, side="right") - 1, 0, npcs - 1)
        self.phases = np.minimum(np.maximum(t - tas[self.k], 0.0), (tbs - tas)[self.k])
        for j, (k, side) in fixed.items():
            self.k[j], self.phases[j] = k, tbs[k] - tas[k] if side == "b" else 0.0
        self.Z = np.empty((n, res.net.N))
        for k in np.unique(self.k):
            m = self.k == k
            self.Z[m] = res.state_at(res.pieces[k], self.phases[m])

    def __call__(self, expr):
        y = np.empty(len(self.t))
        for k in np.unique(self.k):
            m = self.k == k
            y[m] = self.res.values_at(self.res.pieces[k], expr, self.phases[m], self.Z[m])
        return y


def pwl_eval(res, expr, t):
    """exact value of a pwlsim output expression at the times t of a Result (see PwlGrid)"""
    return PwlGrid(res, t)(expr)


def pwl_state_at(res, t):
    """exact pwlsim state vector at time t of a Result (see pwl_eval)"""
    tas = np.array([p.ta for p in res.pieces])
    k = int(np.clip(np.searchsorted(tas, t, side="right") - 1, 0, len(res.pieces) - 1))
    p = res.pieces[k]
    z = res.state_at(p, min(max(t - p.ta, 0.0), p.tb - p.ta))
    return z[:res.net.n].copy()


def state_key_after(res, t, tol=None):
    """(state vector, configuration key) of a Result just after time t, i.e. after every event at t (the last piece
    starting within tol, by default edge_band, of t, else the piece containing t): the start of a pwlsim transient at t0 = t"""
    tol = edge_band(float(res.span)) if tol is None else tol
    tas = np.array([p.ta for p in res.pieces])
    near = np.nonzero(np.abs(tas - t) <= tol)[0]
    if len(near):
        k = int(near[-1])
        tau = 0.0
    else:
        k = int(np.clip(np.searchsorted(tas, t, side="right") - 1, 0, len(res.pieces) - 1))
        tau = min(max(t - res.pieces[k].ta, 0.0), res.pieces[k].tb - res.pieces[k].ta)
    p = res.pieces[k]
    z = res.state_at(p, tau)
    return z[:res.net.n].copy(), p.key
