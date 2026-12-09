"""Linear AC (phasor, small-signal) analysis of a circuit in one configuration, built from the compiled network.

The network is the one every transient run compiles (mna.CompiledNetwork) and the configuration rows are stamped by
the same functions (mna.configuration_matrices, mna.configuration_flow), so every element the engine simulates has its
AC: R, C, CQ, L, K, XF, V, I, SW, D, E / G (also in the F / H forms), LTI / TF / Integrator blocks, the segment
elements (PWLMap, Limiter, PWLR, LQ: their ideal pairs in the key's states) and the mode blocks (clamped integrator,
rate limiter) in the key's mode.

Equations.  With the unknowns z = [x; w] (states x, MNA unknowns w: node voltages, branch currents, block signals) a
configuration is the descriptor system

    x' = Dsel w + Ddir [x; u]          (state rows: capacitors, inductors, coupled groups, diode charges, blocks)
    G w = Sx x + Su u                  (MNA rows: KCL, branch equations, controlled sources, block outputs)

and the phasors at s = j w solve the pencil (s E + P0) z = B U, E = [I 0; 0 0], P0 = [-Ddir_x -Dsel; -Sx G] (a
coupled group's rows are L x' = Vm w, E holding L: no inverse inductance matrix).  The pencil is solved at every
frequency (row and column equilibration by powers of two, sparse LU with partial pivoting, iterative refinement with
exactly computed residuals until every component is converged), not reduced once to a Hessenberg / Schur form: the
MNA rows mix units over many decades and their relative size changes with the frequency, so one fixed reduction keeps
only a normwise backward error of the whole pencil, while the refined solve per frequency gives each phasor to the
rounding of the exact solution of the stored system (a small current that is the difference of two large ones, as at
the resonance of a parallel tank, keeps its digits).  E is singular (algebraic rows): loops of capacitors / voltage
sources, cut-sets of inductors / current sources, ideal transformers and improper responses (the current of a
capacitor across a driven source, j w C U) are rows of the regular pencil, no reduction is needed for w > 0.

Removed from the pencil: the generator states of time-varying sources and carriers (independent waveforms: no
small-signal part; a drive of such a source perturbs its offset).  A tracking rate limiter's state equals its input
(row x - u(z) = 0, also at w = 0), a held integrator or a slewing rate limiter has x' = 0.

Refused: sampled blocks (held registers: their small-signal response is a sampled-data one), a configuration whose
pencil is singular at a requested frequency (an undamped pole exactly at it, or a loop with no unique solution).

Floating node groups (no element fixes their common potential at any frequency: every row's coefficients over the
group's node voltages sum to zero, e.g. a winding driven only by a floating node-pair source behind ideal
transformers) are pinned at their first node; the group's KCL there is dropped and its residual, the current the pin
would carry, must vanish (result.floating lists the groups).

w = 0.  The pencil P0 may be singular there although the response is finite: a conserved charge (a node between
capacitors) or flux (a loop of inductors) is an eigenvalue at s = 0 that the drive does not excite.  The response is
the limit s -> 0: with the left / right null bases Y, V of P0, P0 z0 = B U with Y^T E z0 = 0 (the bordered system
[P0 Y; Y^T E 0]).  A drive that excites the mode (Y^T B U != 0: an integrator, an inductor across a source) is a pole
at w = 0: refused.
"""
import math
import warnings
from types import MappingProxyType

import numpy as np
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import splu

from .constants import INF, MACHINE_EPSILON, STIFFNESS_WARNING_THRESHOLD
from .errors import PWLError
from .mna import CompiledNetwork, configuration_flow, configuration_matrices
from .netlist import Circuit, _El, parse_linear_terms
from .segments import CLAMP, RATE, clamp_mode
from . import validate as V

RANK_TOLERANCE = 1e-13        # (tol) singular value <= RANK_TOLERANCE x N x largest: zero (the rank rule of
                              # mna._reduce_struct for the configuration matrix)
CHUNK_ENTRIES = 1 << 16       # matrix entries of one batch of frequencies (frequencies x nonzero entries;
                              # the exact residual holds about 20 real arrays of 4 x that size)


def cq_capacitance(qv, v, kind='small'):
    """equivalent linear capacitance of a PWL q(v) table ([(v_k, q_k)], end segments extended) at
    the voltage v: kind='small' -> incremental dq/dv (mean of the two segments at a breakpoint);
    'charge' -> Q(v)/v (charge-equivalent, e.g. for the ZVS charge balance); 'energy' ->
    2 E(v)/v^2 with E = int_0^v v dq (energy-equivalent)."""
    a = np.array(qv, float)
    vb, qb = a[:, 0], a[:, 1]
    C = np.diff(qb) / np.diff(vb)
    K = len(vb)

    def seg(x, side):
        s = int(np.searchsorted(vb, x, side=side)) - 1
        return min(max(s, 0), K - 2)

    def q_of(x):
        s = seg(x, 'right')
        return qb[s] + C[s] * (x - vb[s])
    if kind == 'small':
        s_lo, s_hi = seg(v, 'left'), seg(v, 'right')
        return 0.5 * (C[s_lo] + C[s_hi]) if s_lo != s_hi else float(C[s_hi])
    if v == 0:
        return float(C[seg(0.0, 'right')])
    if kind == 'charge':
        return float(q_of(v) / v)
    if kind == 'energy':
        pts = sorted(set([0.0, float(v)] + [float(x) for x in vb[1:-1] if min(0.0, v) < x < max(0.0, v)]))
        E = 0.0
        for x0, x1 in zip(pts[:-1], pts[1:]):
            E += 0.5 * (x0 + x1) * (q_of(x1) - q_of(x0))
        return float(2.0 * abs(E) / v ** 2)
    raise PWLError("kind must be 'small', 'charge' or 'energy'")


# =============================================================================================
# the network of an analysis: the circuit's elements with the replacements and node-pair drives
# =============================================================================================
class _AnalysisNetwork(object):
    """the element list ac_analysis compiles (the compiler's view of a Circuit: compilation_inputs and the block,
    discrete and carrier lists)"""

    def __init__(self, ckt, elements):
        self._els = elements
        self._blocks = list(ckt.blocks)
        self._discrete = list(getattr(ckt, '_discrete', ()))
        self._carriers = list(ckt.carriers)
        self._byname = {e.name: e for e in list(elements) + self._blocks + self._discrete + self._carriers}

    @property
    def elements(self):
        return list(self._els)

    def compilation_inputs(self):
        return 0, list(self._els), MappingProxyType(self._byname)


def _replacement(nm, e, rep, kgroup):
    """the element that replaces e (same name and terminals)"""
    if isinstance(rep, (int, float)) and not isinstance(rep, bool):
        rep = ('R', rep)
    if kgroup is not None:
        if rep != 'open':
            raise PWLError("ac_analysis: %s belongs to K group %s and can only be replaced by 'open'" % (nm, kgroup))
        return _El('R', nm, e.n1, e.n2, INF)
    if rep == 'open':
        return _El('R', nm, e.n1, e.n2, INF)
    if rep == 'short':
        return _El('R', nm, e.n1, e.n2, 0.0)
    if not (isinstance(rep, (tuple, list)) and len(rep) == 2 and rep[0] in ('R', 'C', 'L')):
        raise PWLError('ac_analysis: replacement of %s must be R, C, L, open or short' % nm)
    value = V.element_value(rep[0], nm, rep[1])
    if rep[0] == 'C':
        return _El('C', nm, e.n1, e.n2, value, v0=0.0)
    if rep[0] == 'L':
        return _El('L', nm, e.n1, e.n2, value, i0=0.0)
    return _El('R', nm, e.n1, e.n2, value)


def _network(ckt, els, replace, vac):
    """the circuit itself, or its element list with the replacements and the inserted node-pair sources"""
    if not replace and not vac:
        return ckt
    kg_of = {ln: e.name for e in els if e.kind == 'K' for ln in e.p['lnames']}
    opened = {nm for nm, rep in replace.items() if nm in kg_of}
    out = []
    for e in els:
        if e.name in replace:
            out.append(_replacement(e.name, e, replace[e.name], kg_of.get(e.name)))
        elif e.kind == 'K' and opened.intersection(e.p['lnames']):
            keep = [j for j, ln in enumerate(e.p['lnames']) if ln not in opened]
            if keep:
                out.append(_El('K', e.name, None, None, np.asarray(e.val, float)[np.ix_(keep, keep)],
                               lnames=[e.p['lnames'][j] for j in keep]))
        else:
            out.append(e)
    taken = {e.name for e in els} | {b.name for b in ckt.blocks}
    for (nm, n1, n2, _) in vac:
        if nm in taken:
            raise PWLError('ac_analysis: the node-pair drive source %s has the name of an element of the circuit' % nm)
        out.append(_El('V', nm, n1, n2, 0.0))
    return _AnalysisNetwork(ckt, out)


# =============================================================================================
# configuration of the analysis
# =============================================================================================
def _named_key(els, blocks, key):
    """{element / block name: key entry} of a configuration key of the circuit with elements els, blocks"""
    names = ([e.name for e in els if e.kind == 'SW'] + [e.name for e in els if e.kind == 'D'] +
             [e.name for e in els if e.kind == 'CQ'] + [b.name for b in blocks if b.p.get('segment') is not None])
    key = tuple(int(k) for k in key)
    if len(key) != len(names):
        raise PWLError('ac_analysis: the configuration key has %d entries, the circuit has %d switches, diodes, CQ '
                       'segments and mode blocks' % (len(key), len(names)))
    return dict(zip(names, key))


def _operating_key(operating_point, key):
    if operating_point is not None and key is not None:
        raise PWLError('ac_analysis: give the configuration by operating_point or by key, not both')
    if operating_point is None:
        return key
    for attr in ('final_key', 'key'):
        k = getattr(operating_point, attr, None)
        if k is not None:
            return k
    raise PWLError('ac_analysis: operating_point must be a Result (its final configuration) or a ConfigurationView')


def _configuration(net, named, states, bias, byname):
    """(key, CQ slopes) of the analysis: the named configuration (else switches and diodes off, CQ at their bias /
    v0, mode blocks in the mode of their initial state), the states= entries over it; a CQ slope from its bias
    (cq_capacitance, the mean of the two segments at a breakpoint), else from its key segment"""
    key = []
    for e in net.swl:
        st = states.get(e.name, named.get(e.name, 0) if named is not None else 0)
        if isinstance(st, str):
            st = {'on': 1, 'off': 0}[st.lower()]
        key.append(int(bool(st)))
    slopes = []
    for c, e in enumerate(net.cq_el):
        if e.name in bias or named is None or e.name not in named:
            v = float(bias.get(e.name, e.p['v0']))
            key.append(net.cq_segment(c, net.cq_q_of_v(c, v)))
            slopes.append(cq_capacitance(e.val, v, 'small'))
        else:
            s = named[e.name]
            if not 0 <= s < len(net.cq_C[c]):
                raise PWLError('ac_analysis: segment %d of %s does not exist' % (s, e.name))
            key.append(s)
            slopes.append(float(net.cq_C[c][s]))
    for sb in net.seg:
        if named is not None and sb.name in named:
            m = named[sb.name]
            if m not in (0, 1, 2):
                raise PWLError('ac_analysis: mode %d of %s does not exist' % (m, sb.name))
        elif sb.kind == CLAMP:
            m = clamp_mode(sb, float(byname[sb.name].p['x0'][0]))
        else:
            m = 0
        key.append(m)
    return tuple(key), np.array(slopes)


def _pencil(net, key, slopes):
    """(P0, E, B, kept states) of configuration key over z = [x_kept; w]"""
    n, dim, m = net.n, net.dim, net.m
    G, Sx, Su = configuration_matrices(net, key, slopes if net.ncq else None)
    Dsel, Ddir = configuration_flow(net, key)
    keep = np.array([i for i in range(n) if net.x_kind[i] != 'G'], dtype=int)
    nk = len(keep)
    row = {int(i): r for r, i in enumerate(keep)}
    tracking = {sb.x: sb for j, sb in enumerate(net.seg) if sb.kind == RATE and key[net.moff + j] == 0}
    N = nk + dim
    P0 = np.zeros((N, N))
    B = np.zeros((N, m))
    E = np.zeros((N, N))
    for r, i in enumerate(keep):
        sb = tracking.get(i)
        if sb is None:
            E[r, r] = 1.0
            P0[r, :nk] = -Ddir[i, keep]
            P0[r, nk:] = -Dsel[i]
            B[r] = Ddir[i, n:]
        else:
            # x = u(z): the input over the outputs y = Ysel w + Ydir z (its constant is not a phasor)
            cv, cd = sb.coef @ net.Ysel, sb.coef @ net.Ydir
            P0[r, :nk] = -cd[keep]
            P0[r, r] += 1.0
            P0[r, nk:] = -cv
            B[r] = cd[n:]
    # coupled groups without the inverse inductance matrix: L x' = Vm w (the inverse would put eps cond(L) into the
    # currents of a tightly coupled group)
    for states, Lm, Vm in net.kgroup_rows:
        rs = [row[i] for i in states]
        E[np.ix_(rs, rs)] = Lm
        P0[rs] = 0.0
        P0[rs, nk:] = -Vm
    P0[nk:, :nk] = -Sx[:, keep]
    P0[nk:, nk:] = G
    B[nk:] = Su
    return P0, E, B, keep


def _floating(P0, nk, nn, tol):
    """node groups whose common potential no row fixes (the indicator of the group is a null vector of the node
    columns of P0, which do not depend on the frequency).  Candidates: the nodes with equal rows in a null basis of the
    row-equilibrated node columns (a basis of indicators times an invertible matrix has equal rows within a group;
    rows agree to the subspace's perturbation bound N eps s_max / s_gap); a candidate is a group when every row's
    coefficients over it sum to zero within tol x their absolute sum."""
    if nn == 0:
        return []
    cols = P0[:, nk:nk + nn]
    rmax = np.abs(cols).max(axis=1)
    A = cols[rmax > 0] / rmax[rmax > 0, None]
    if A.shape[0]:
        _, s, Vt = np.linalg.svd(A, full_matrices=A.shape[0] < nn)
    else:
        s, Vt = np.zeros(0), np.eye(nn)
    s = np.r_[s, np.zeros(nn - len(s))][:nn]
    smax = s[0] if s[0] > 0 else 1.0
    k = int(np.sum(s <= smax * RANK_TOLERANCE * P0.shape[0]))
    if k == 0:
        return []
    Vn = Vt[nn - k:].T
    gap = s[nn - k - 1] if nn > k else smax
    band = min(1.0, P0.shape[0] * MACHINE_EPSILON * smax / gap)
    out, seen = [], set()
    for i in range(nn):
        if i in seen or np.linalg.norm(Vn[i]) <= band:
            continue
        S = [j for j in range(i, nn) if j not in seen and np.linalg.norm(Vn[j] - Vn[i]) <= 2 * band]
        seen.update(S)
        sub = P0[:, [nk + j for j in S]]
        if np.all(np.abs(sub.sum(axis=1)) <= tol * np.abs(sub).sum(axis=1)):
            out.append(S)
    return out


def ac_analysis(ckt, freqs, drive=None, states=None, replace=None, bias=None, key=None, operating_point=None):
    """phasor (sinusoidal steady-state / small-signal) analysis of a Circuit in one configuration at the frequencies
    freqs [Hz] (scalar or array, >= 0); peak phasors, x(t) = Re{X e^{j w t}}.  Every element of the engine has its AC
    (module docstring); the analysis is linear in the drive.

    drive    {source name: amplitude} for V and I sources of the netlist, and/or
             {(n1, n2): amplitude} for an ideal voltage source inserted from n2 to n1 (named
             'Vac0', 'Vac1', ... in the result); amplitudes may be complex scalars or arrays over
             the frequencies.  Sources that are not driven are zero (V: short, I: open): dc
             values, offsets of controlled sources, diode forward voltages and CQ offsets do not enter a
             phasor analysis.
    operating_point / key
             the configuration: a Result (its final configuration, e.g. a DC operating point from steady_state) or
             a ConfigurationView, or a configuration key of the circuit (Result.final_key, Simulator.configuration):
             switch, diode and segment-element pair states, CQ segments, mode-block modes.  Without either:
             switches and diodes off, CQ at their bias, clamped integrators in the mode of their initial state
             (held at a limit, else free), rate limiters tracking.  A switching orbit is not a configuration: its
             small-signal response is pwlx.smallsignal's.
    states   {switch or diode name: 0/1 or 'off'/'on'} over the configuration.
             Each option must apply to the element it names (states: SW, D; replace: two-terminal
             elements; bias: CQ; one element in only one of them), otherwise PWLError.
    replace  {two-terminal element: R | ('R', R) | ('C', C) | ('L', L) | 'open' | 'short'}: the
             element is replaced by the given linear element (keeps its name and terminals), e.g.
             a rectifier diode by its FHA resistance, the output sink by R_e, a C_oss by its
             charge- or energy-equivalent capacitance (cq_capacitance).  An inductor of a K group
             may only be replaced by 'open' (the group keeps the remaining inductors).
    bias     {CQ name: voltage}: small-signal capacitance of the PWL curve at that voltage (the mean of the two
             segments at a breakpoint); a CQ not in bias takes its key segment's slope, without a configuration
             the capacitance at its v0.
    Returns an ACResult."""
    f = np.atleast_1d(np.asarray(freqs, float))
    if f.ndim != 1 or not np.all(np.isfinite(f)) or np.any(f < 0):
        raise PWLError('ac_analysis: frequencies must be finite and >= 0')
    drive = dict(drive or {})
    states = dict(states or {})
    replace = dict(replace or {})
    bias = dict(bias or {})
    _, els, byname = ckt.compilation_inputs()
    for nm in list(states) + list(replace) + list(bias):
        if nm not in byname:
            raise PWLError('ac_analysis: unknown element %r' % nm)
    # every option must apply to the element it names (a silently ignored entry would leave the
    # analysis unchanged without notice)
    two = ('R', 'C', 'CQ', 'L', 'V', 'I', 'SW', 'D')
    for nm, st in states.items():
        kd = byname[nm].kind
        if kd not in ('SW', 'D'):
            raise PWLError('ac_analysis: states applies to switches and diodes (SW, D); %s is a %s '
                           '(use replace= for other elements)' % (nm, kd))
        if isinstance(st, str):
            if st.lower() not in ('on', 'off'):
                raise PWLError("ac_analysis: state of %s must be 0 / 1 / 'on' / 'off', not %r" % (nm, st))
        elif st not in (0, 1, True, False):
            raise PWLError("ac_analysis: state of %s must be 0 / 1 / 'on' / 'off', not %r" % (nm, st))
    for nm in replace:
        kd = byname[nm].kind
        if kd not in two:
            raise PWLError('ac_analysis: replace applies to two-terminal elements (%s); %s is a %s%s'
                           % (', '.join(two), nm, kd,
                              " (an inductor of a K group may be replaced by 'open')" if kd == 'K' else ''))
        if nm in states:
            raise PWLError('ac_analysis: %s is given in both states and replace (replace wins); '
                           'give it in one of them' % nm)
    for nm in bias:
        kd = byname[nm].kind
        if kd != 'CQ':
            raise PWLError('ac_analysis: bias applies to PWL capacitors (CQ); %s is a %s' % (nm, kd))
        if nm in replace:
            raise PWLError('ac_analysis: %s is given in both bias and replace (replace wins); '
                           'give it in one of them' % nm)
    nodes = {n_ for e in els if e.kind not in ('K', 'XF') for n_ in (e.n1, e.n2)}
    nodes |= {n_ for e in els if e.kind == 'XF' for (a, b, _) in e.val for n_ in (a, b)}
    vac, sources = [], {}
    for k, v in drive.items():
        if isinstance(k, tuple):
            if len(k) != 2:
                raise PWLError('ac_analysis: a node-pair drive is (n1, n2)')
            n1, n2 = Circuit._n(k[0]), Circuit._n(k[1])
            for nd in (n1, n2):
                if nd != '0' and nd not in nodes:
                    raise PWLError('ac_analysis: unknown node %r' % nd)
            vac.append(('Vac%d' % len(vac), n1, n2, v))
        else:
            if k not in byname or byname[k].kind not in ('V', 'I'):
                raise PWLError('ac_analysis: %r is not a V or I source of the circuit' % k)
            if k in replace:
                raise PWLError('ac_analysis: %s is driven and replaced; a replaced source is no source' % k)
            sources[k] = v
    sources.update({nm: v for (nm, _, _, v) in vac})
    named = _operating_key(operating_point, key)
    if named is not None:
        named = _named_key(els, ckt.blocks, named)
    net = CompiledNetwork(_network(ckt, els, replace, vac))
    held = sorted({net.x_el[i].name for i in range(net.n) if net.x_kind[i] == 'H'})
    if held:
        raise PWLError('ac_analysis: sampled blocks %s: their small-signal response is a sampled-data (z-domain) '
                       'one, not a phasor of one configuration' % held)
    cfg, slopes = _configuration(net, named, states, bias, byname)
    P0, E, Bm, keep = _pencil(net, cfg, slopes)
    nk, N = len(keep), P0.shape[0]
    # the drive vector over the input columns (one row per frequency)
    nf = len(f)
    U = np.zeros((nf, net.m), complex)
    for nm, amp in sources.items():
        U[:, net.ui[nm]] = np.broadcast_to(np.asarray(amp, complex), (nf,))
    b = U @ Bm.T
    tol = N * MACHINE_EPSILON
    groups = _floating(P0, nk, net.nn, tol)
    pins = [nk + S[0] for S in groups]
    free = np.setdiff1d(np.arange(N), pins)
    owners = [('state', net.x_names[i]) for i in keep] + list(net.row_owner)
    Z = np.zeros((nf, N), complex)
    om = 2.0 * math.pi * f
    Pf = P0[np.ix_(free, free)]
    Ef = E[np.ix_(free, free)]
    bf = b[:, free]
    zero = np.flatnonzero(om == 0.0) if len(free) else []
    if len(zero):
        Z[np.ix_(zero, free)] = _solve_dc(Pf, Ef, bf[zero], f[zero], tol)
    pos = np.flatnonzero(om > 0.0) if len(free) else []
    step = max(1, CHUNK_ENTRIES // max(1, int(np.count_nonzero((Pf != 0) | (Ef != 0)))))
    for c0 in range(0, len(pos), step):
        idx = pos[c0:c0 + step]
        Z[np.ix_(idx, free)] = _solve_batch(Pf, Ef, om[idx], bf[idx], f[idx],
                                            [owners[j] for j in free])
    # a pinned group exchanges no current with the rest: the residual of its KCL rows is the pin's current
    for S, p in zip(groups, pins):
        rows = [nk + i for i in S]
        res = Z @ P0[rows].T - b[:, rows]
        scale = np.abs(Z) @ np.abs(P0[rows]).T + np.abs(b[:, rows])
        bad = np.flatnonzero(np.abs(res.sum(axis=1)) > tol * scale.sum(axis=1))
        if len(bad):
            raise PWLError('ac_analysis: unbalanced current injection into floating node group %s at f = %g Hz'
                           % ([net.nodes[i] for i in S], f[bad[0]]))
    res = ACResult(f, net, cfg, keep, Z, U)
    res.floating = [[net.nodes[i] for i in S] for S in groups]
    return res


SPLIT = 134217729.0          # 2^27 + 1: Dekker's split of a double into two halves of 26 bits (exact products)


def _two_product(a, x):
    """p + e = a x exactly (Dekker): p = fl(a x)"""
    p = a * x
    c = SPLIT * a
    ah = c - (c - a)
    al = a - ah
    c = SPLIT * x
    xh = c - (c - x)
    xl = x - xh
    return p, ((ah * xh - p) + ah * xl + al * xh) + al * xl


class _Pattern(object):
    """the nonzero entries (rows, cols) of a stack of N x N matrices with one sparsity pattern, in compressed-column
    order (indptr: the factorisation), and the row-sorted terms of the residual b - A y: b_i and the exact parts of
    the four real products of every complex entry"""

    def __init__(self, mask):
        N = mask.shape[0]
        self.N = N
        self.cols, self.rows = np.nonzero(mask.T)
        self.indptr = np.searchsorted(self.cols, np.arange(N + 1))
        by_row = np.argsort(self.rows, kind='stable')
        self.row_entries = by_row
        self.row_starts = np.searchsorted(self.rows[by_row], np.arange(N))
        terms = np.concatenate([np.arange(N)] + [self.rows] * 4)
        self.order = np.argsort(terms, kind='stable')
        self.term_rows = terms[self.order]
        self.term_starts = np.searchsorted(self.term_rows, np.arange(N))
        count = np.diff(np.r_[self.term_starts, len(terms)])
        self.term_bits = np.ceil(np.log2(count + 2.0))

    def row_max(self, a):
        """largest entry of every row of the stack a (n x entries, >= 0); 0 for an empty row"""
        out = np.zeros((a.shape[0], self.N))
        filled = np.diff(np.r_[self.row_starts, len(self.rows)]) > 0
        if len(self.rows):
            out[:, filled] = np.maximum.reduceat(a[:, self.row_entries], self.row_starts[filled], axis=1)
        return out

    def col_max(self, a):
        """largest entry of every column of the stack a; 0 for an empty column"""
        out = np.zeros((a.shape[0], self.N))
        filled = np.diff(self.indptr) > 0
        if len(self.rows):
            out[:, filled] = np.maximum.reduceat(a, self.indptr[:-1][filled], axis=1)
        return out

    def _sum(self, T):
        """the row sums of the terms T (n x terms, row-sorted) to K^3 eps^2 max|T| per row (K terms): the high
        parts at the power of two sigma >= K max|T| of the row sum exactly (Rump's extraction), the low parts,
        below eps sigma each, in floating point"""
        mu = np.maximum.reduceat(np.abs(T), self.term_starts, axis=1)
        sigma = 2.0 ** (np.ceil(np.log2(np.where(mu > 0, mu, 1.0))) + self.term_bits)[:, self.term_rows]
        q = (sigma + T) - sigma
        return np.add.reduceat(q, self.term_starts, axis=1) + np.add.reduceat(T - q, self.term_starts, axis=1)

    def residual(self, vals, y, b):
        """b - A y of the stack (vals: n x entries), every product split exactly and every row summed accurately"""
        yc = y[:, self.cols]
        ar, ai, yr, yi = vals.real, vals.imag, yc.real, yc.imag
        p1, e1 = _two_product(ar, yr)
        p2, e2 = _two_product(ai, yi)
        p3, e3 = _two_product(ar, yi)
        p4, e4 = _two_product(ai, yr)
        re = np.concatenate([b.real, -p1, -e1, p2, e2], axis=1)[:, self.order]
        im = np.concatenate([b.imag, -p3, -e3, -p4, -e4], axis=1)[:, self.order]
        return self._sum(re) + 1j * self._sum(im)

    def matrix(self, vals):
        return csc_matrix((vals, self.rows, self.indptr), shape=(self.N, self.N))


SINGULAR = ('ac_analysis: singular system at f = %g Hz (an undamped pole at this frequency, or a loop of voltage '
            'sources / ideal transformer windings with no unique solution)')


def _refined_solve(pattern, vals, b, f):
    """y of A y = b for a stack of matrices given by their entries on one pattern (equilibrated): sparse LU with
    partial pivoting, then iterative refinement with the residual computed exactly until every component's correction
    is below its rounding or the corrections stop halving (the refinement converges while eps cond(A) < 1; a
    component converges to the rounding of the exact solution of the stored system).  Returns (y, relative size of
    the last correction).  An exactly singular matrix: PWLError naming the frequency."""
    n, N = b.shape
    y = np.empty((n, N), complex)
    factors = []
    for k in range(n):
        try:
            lu = splu(pattern.matrix(vals[k]))
        except RuntimeError:
            raise PWLError(SINGULAR % f[k]) from None
        factors.append(lu)
        y[k] = lu.solve(b[k])
    if not np.all(np.isfinite(y)):
        raise PWLError(SINGULAR % f[int(np.flatnonzero(~np.isfinite(y).all(axis=1))[0])])
    active = np.ones(n, dtype=bool)
    last = np.full(n, np.inf)
    lost = np.zeros(n)
    while active.any():
        idx = np.flatnonzero(active)
        r = pattern.residual(vals[idx], y[idx], b[idx])
        for j, k in enumerate(idx):
            d = factors[k].solve(r[j])
            size = float(np.abs(d).max())
            ymax = float(np.abs(y[k]).max())
            y[k] = y[k] + d
            lost[k] = size / ymax if ymax > 0 else 0.0
            if np.all(np.abs(d) <= MACHINE_EPSILON * np.abs(y[k])) or not size < 0.5 * last[k]:
                active[k] = False
            last[k] = size
    return y, lost


def _equilibrated(pattern, vals):
    """powers of two that equilibrate the rows, then the columns of a stack of matrices on a pattern; the scaled
    entries"""
    a = np.abs(vals)
    rmax = pattern.row_max(a)
    dr = 2.0 ** (-np.round(np.log2(np.where(rmax > 0, rmax, 1.0))))
    cmax = pattern.col_max(a * dr[:, pattern.rows])
    dc = 2.0 ** (-np.round(np.log2(np.where(cmax > 0, cmax, 1.0))))
    return rmax, dr, dc, vals * dr[:, pattern.rows] * dc[:, pattern.cols]


def _solve_batch(P, E, om, b, f, owners):
    """z of (j w E + P) z = b at the frequencies w (> 0), each matrix equilibrated by powers of two"""
    pattern = _Pattern((P != 0) | (E != 0))
    vals = P[pattern.rows, pattern.cols] + 1j * om[:, None] * E[pattern.rows, pattern.cols]
    rmax, dr, dc, vals = _equilibrated(pattern, vals)
    empty = np.nonzero(rmax == 0)
    if len(empty[0]):
        k = empty[0][0]
        raise PWLError('ac_analysis: empty equation(s) at f = %g Hz (%s)'
                       % (f[k], [owners[i] for i in empty[1][empty[0] == k]]))
    y, lost = _refined_solve(pattern, vals, b * dr, f)
    if np.any(lost > STIFFNESS_WARNING_THRESHOLD):
        k = int(np.argmax(lost))
        warnings.warn('ac_analysis: ill-conditioned system at f = %g Hz (the refinement stalled with a relative '
                      'correction of %.1e, more than %g)' % (f[k], lost[k], STIFFNESS_WARNING_THRESHOLD))
    return y * dc


def _solve_dc(P, E, b, f, tol):
    """z at w = 0: the solve of P z = b, or, when P is singular, the limit s -> 0 (module docstring)"""
    N, nz = P.shape[0], len(b)
    pattern = _Pattern(P != 0)
    _, dr, dc, vals = _equilibrated(pattern, P[pattern.rows, pattern.cols].astype(complex)[None, :])
    A = (P * dr[0][:, None] * dc[0][None, :])
    b2 = b * dr
    Us, s, Vt = np.linalg.svd(A)
    k = int(np.sum(s <= s[0] * RANK_TOLERANCE * N)) if s[0] > 0 else N
    if k == 0:
        y, _ = _refined_solve(pattern, np.repeat(vals, nz, axis=0), b2, f)
        return y * dc[0]
    Y = Us[:, N - k:]
    M = np.zeros((N + k, N + k))
    M[:N, :N] = A
    M[:N, N:] = Y
    M[N:, :N] = Y.T @ (E * dr[0][:, None] * dc[0][None, :])
    sm = np.linalg.svd(M, compute_uv=False)
    if sm[-1] <= sm[0] * RANK_TOLERANCE * (N + k):
        raise PWLError('ac_analysis: f = 0 is a multiple pole of the network in this configuration (the limit s -> 0 '
                       'does not exist); analyse at f > 0')
    bordered = _Pattern(M != 0)
    mv = np.repeat(M[bordered.rows, bordered.cols].astype(complex)[None, :], nz, axis=0)
    y, _ = _refined_solve(bordered, mv, np.hstack([b2, np.zeros((nz, k))]), f)
    z, mu = y[:, :N], y[:, N:]
    scale = np.abs(z) @ np.abs(A).T + np.abs(b2)
    if np.any(np.abs(mu @ Y.T) > tol * scale):
        raise PWLError('ac_analysis: f = 0 is a pole of the response (the drive excites a mode at s = 0: an '
                       'integrator, an inductor across a voltage source, a capacitor in series with a current '
                       'source ...); analyse at f > 0')
    return z * dc[0]


class ACResult(object):
    """phasors of an ac_analysis: arrays over the frequencies (peak values).
    value(expr) with the output expressions of Result ('L1.i', 'v(a)', 'v(a) - v(b)', 'T1.w1.i', '2*Cr.v',
    '<block>.y0', '<block>.x1', {name: coef}); v(node), i(element), vel(element), state(name) shortcuts;
    power(element) = Re(V I*)/2 (average absorbed power); zin(source) = impedance seen by a driven source;
    transfer(expr, source) = expr / drive amplitude.  configuration: the analysed configuration (key, description);
    floating: the pinned floating node groups."""

    def __init__(self, f, net, key, keep, Z, U):
        self.f = f
        self.w = 2 * math.pi * f
        self.nodes = list(net.nodes)
        self.key = key
        self.configuration = net.describe_key(key)
        self._net = net
        nk = len(keep)
        self._X = np.zeros((len(f), net.n), complex)
        self._X[:, keep] = Z[:, :nk]
        self._W = Z[:, nk:]
        self._U = U
        self.floating = []

    def _row(self, name):
        net = self._net
        r = net.out_index[name]
        return self._W @ net.Ysel[r] + self._X @ net.Ydir[r, :net.n] + self._U @ net.Ydir[r, net.n:]

    def v(self, node):
        node = Circuit._n(node)
        if node == '0':
            return np.zeros(len(self.f), complex)
        if node not in self._net.nid:
            raise PWLError('unknown node %r' % node)
        return self._W[:, self._net.nid[node]].copy()

    def vel(self, nm):
        if nm + '.v' not in self._net.out_index:
            raise PWLError('unknown element %r (or a transformer: use <xf>.w<k>.v)' % nm)
        return self._row(nm + '.v')

    def i(self, nm):
        if nm + '.i' not in self._net.out_index:
            raise PWLError('unknown element %r (or a transformer: use <xf>.w<k>.i)' % nm)
        return self._row(nm + '.i')

    def state(self, name):
        """phasor of a state ('C1.v', 'L1.i', 'CQ1.q', '<block>.x0', ...)"""
        if name not in self._net.x_names:
            raise PWLError('unknown state %r' % name)
        return self._X[:, self._net.x_names.index(name)].copy()

    def _out(self, name):
        if name.startswith('v(') and name.endswith(')'):
            return self.v(name[2:-1].strip())
        if name not in self._net.out_index:
            raise PWLError('unknown output %r' % name)
        return self._row(name)

    def value(self, expr):
        if isinstance(expr, dict):
            items = list(expr.items())
        elif isinstance(expr, (list, tuple)):
            items = list(expr)
        else:
            items = parse_linear_terms(str(expr))
        out = np.zeros(len(self.f), complex)
        for name, c in items:
            if name == '1':
                continue                  # constants carry no phasor
            out = out + c * self._out(name)
        return out

    __getitem__ = value

    def power(self, nm):
        """average power absorbed by an element, Re(V I*)/2 (peak phasors)"""
        return 0.5 * np.real(self.vel(nm) * np.conj(self.i(nm)))

    def zin(self, source):
        """impedance seen by a driven voltage source (inserted 'Vac<k>' or a V of the netlist):
        V / I with I the current the source delivers into its + terminal"""
        return self.vel(source) / (-self.i(source))

    def transfer(self, expr, source):
        """expr / amplitude of a driven voltage source"""
        return self.value(expr) / self.vel(source)


def phasor_states(layout, r, bias):
    """state vector at t = 0 from an ACResult (single frequency): x = Re{X} (+ CQ bias charge)"""
    initial, elements, kinds, capacitors, charge_at, names = layout
    x = initial.copy()
    for i, e in enumerate(elements):
        k = kinds[i]
        if k == 'C':
            x[i] = float(np.real(r.vel(e.name)[0]))
        elif k == 'L':
            x[i] = float(np.real(r.i(e.name)[0]))
        elif k == 'CQ':
            c = capacitors.index(e)
            vb = float(bias.get(e.name, e.p['v0']))
            x[i] = charge_at(c, vb) + cq_capacitance(e.val, vb) * float(np.real(r.vel(e.name)[0]))
        elif k == 'B':
            x[i] = float(np.real(r.state(names[i])[0]))
        elif k == 'Dq':
            x[i] = 0.0                       # diode stored charge
    return x


def initial_phasor_readout(layout, r, bias, dc):
    x = phasor_states(layout, r, bias)
    # generator states are anchored from their source laws at every run start (read-only): not part of x0
    out = {nm: v for nm, v, k in zip(layout[-1], x.tolist(), layout[2]) if k != 'G'}
    for k, v in (dc or {}).items():
        if k not in out:
            raise PWLError('fha_initial_state: unknown state %r' % k)
        out[k] = out[k] + v
    return out
