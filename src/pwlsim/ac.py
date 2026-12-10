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
frequency (row and column equilibration by powers of two, LU with partial pivoting - dense and batched over the
frequencies, or sparse with the configuration's column order kept, _Solver -, iterative refinement with exactly
computed residuals until every component is converged), not reduced once to a Hessenberg / Schur form: the
MNA rows mix units over many decades and their relative size changes with the frequency, so one fixed reduction keeps
only a normwise backward error of the whole pencil, while the refined solve per frequency gives each phasor to the
rounding of the exact solution of the stored system (a small current that is the difference of two large ones, as at
the resonance of a parallel tank, keeps its digits).  E is singular (algebraic rows): loops of capacitors / voltage
sources, cut-sets of inductors / current sources, ideal transformers and improper responses (the current of a
capacitor across a driven source, j w C U) are rows of the regular pencil, no reduction is needed for w > 0.  The
compiled network (per structural version of the circuit, _compiled) and every configuration's frequency-independent
data (_Structure: pencil, pins, conserved quantities, pattern, column order) are built once and reused.

Removed from the pencil: the generator states of time-varying sources and carriers (independent waveforms: no
small-signal part; a drive of such a source perturbs its offset).  A tracking rate limiter's state equals its input
(row x - u(z) = 0, also at w = 0), a held integrator or a slewing rate limiter has x' = 0.

Refused: sampled blocks (held registers: their small-signal response is a sampled-data one), a pencil singular at a
requested frequency: an exactly zero pivot, or singular to working precision (the refinement's corrections stop
halving: eps cond >= 1/2), as at an undamped pole of the network exactly at that frequency.

Floating node groups (no element fixes their common potential at any frequency: every row's coefficients over the
group's node voltages sum to zero, e.g. a winding driven only by a floating node-pair source behind ideal
transformers) are found from the stamps' structure (_floating) and pinned at their first node; the group's KCL there
is dropped and its residual, the current the pin would carry, must vanish (result.floating lists the groups).

Conserved quantities.  P0 (pins removed) is structurally singular when the network conserves a quantity at s = 0: the
charge of a node reached only through capacitors, the flux of a loop of inductors, an integrator's state (the
structural rank, a maximum matching of rows to columns, decides; no tolerance).  With the left null basis Y of P0
(Y^T P0 = 0), y^T E z of each such quantity obeys s Y^T E z = Y^T B U exactly; these rows border the pencil
([sE + P0, Y; Y^T E, 0] [z; mu] = [B U; Y^T B U / s], mu = 0), which keeps it regular for every s down to 0, so a
frequency near 0 keeps its digits and f = 0 is the limit s -> 0.  A drive that excites such a quantity (Y^T B U beyond
its rounding: an integrator, an inductor across a source) is a pole at s = 0: the response ~ 1 / s for f > 0, refused
at f = 0.
"""
import math
import weakref
from types import MappingProxyType

import numpy as np
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import splu

from .constants import INF, MACHINE_EPSILON
from .errors import PWLError
from .kernels import factorize_cached
from .mna import (CompiledNetwork, configuration_flow, configuration_matrices, normalized_constraints,
                  reduction_structure, solve_configuration, state_space_rows)
from .netlist import Circuit, _El, parse_linear_terms
from .segments import CLAMP, RATE, clamp_mode
from . import validate as V

DENSE_UNKNOWNS = 64           # (budget) the dense form up to this many unknowns of the pencil: the measured
                              # per-frequency cost of the two forms crosses between 63 and 73 (docs/reference.md)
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
        self.version = ckt.version
        self._els = elements
        self._blocks = list(ckt.blocks)
        self._discrete = list(getattr(ckt, '_discrete', ()))
        self._carriers = list(ckt.carriers)
        self._byname = {e.name: e for e in list(elements) + self._blocks + self._discrete + self._carriers}

    @property
    def elements(self):
        return list(self._els)

    def compilation_inputs(self):
        return self.version, list(self._els), MappingProxyType(self._byname)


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
    """(key, CQ voltage of the operating point by name or None): a Result whose pieces all have one configuration (a
    DC operating point), a ConfigurationView, or key=; a Result that changes its configuration (a switching orbit) is
    no operating point of this analysis"""
    if operating_point is not None and key is not None:
        raise PWLError('ac_analysis: give the configuration by operating_point or by key, not both')
    if operating_point is None:
        return key, None
    pieces = getattr(operating_point, 'pieces', None)
    if pieces is not None:
        keys = list(dict.fromkeys(tuple(operating_point.piece_configuration(p).key) for p in pieces))
        if len(keys) > 1:
            raise PWLError('ac_analysis: the operating point changes its configuration %d times over %d '
                           'configurations (a switching orbit): its small-signal response is pwlx.smallsignal\'s'
                           % (len(pieces) - 1, len(keys)))
        if keys:
            return keys[0], (lambda name: float(operating_point.value(name + '.v', 'end')))
    k = getattr(operating_point, 'key', None)
    if k is not None:
        return k, None
    raise PWLError('ac_analysis: operating_point must be a Result of one configuration or a ConfigurationView')


def _configuration(net, named, states, bias, byname, voltage=None):
    """(key, CQ slopes) of the analysis: the named configuration (else switches and diodes off, CQ at their bias /
    v0, mode blocks in the mode of their initial state), the states= entries over it.  A CQ's slope is the
    incremental capacitance at its voltage (cq_capacitance: the mean of the two segments at a breakpoint): the bias=
    voltage, else the operating point's voltage, else (key= alone, no voltage) its key segment's slope, else at v0"""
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
            slopes.append(cq_capacitance(e.val, voltage(e.name), 'small') if voltage is not None
                          else float(net.cq_C[c][s]))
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


def _tracking_check(net, key):
    """a configuration with tracking rate limiters is first built as the transient builds it (mna.solve_configuration,
    state_space_rows -> segments.tracking_rows): a tracking loop of gain 1, or a tracking state inside a loop / cut-set
    constraint, is refused there with its reason (SingularConfigError naming the blocks)"""
    if not any(sb.kind == RATE and key[net.moff + j] == 0 for j, sb in enumerate(net.seg)):
        return
    W, Wvf, cons, _ = solve_configuration(net, key, True, lambda k, G: factorize_cached(G, {}),
                                          lambda fk, n_, G, k_: reduction_structure(n_, G, k_))
    cons_x, _, cons_P, _, _ = normalized_constraints(net, key, cons)
    state_space_rows(net, key, W, Wvf, cons_x, cons_P)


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


def _zero_sum(values, tol):
    """the coefficients sum to zero: within tol x their absolute sum (the rounding bound of the sum)"""
    return abs(values.sum()) <= tol * np.abs(values).sum()


def _floating(P0, nk, nn, tol):
    """node groups whose common potential no row fixes (the indicator of the group is a null vector of the node
    columns of P0, which do not depend on the frequency), found from the stamps' structure: a stamp writes a node
    voltage difference as the pair +c / -c of one row, or one node against ground.  Per row, exactly opposite entries
    are paired (the two nodes stay together); the remaining entries stay together when they sum to zero (a node and
    its conductances to other nodes), else they are tied to ground.  A component without ground is a group when every
    row's coefficients over it sum to zero (_zero_sum).  Every test is a ratio of coefficients of one row: no
    decision depends on the units of the circuit."""
    if nn == 0:
        return []
    cols = P0[:, nk:nk + nn]
    parent = list(range(nn + 1))                       # nn = ground

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        a, b = find(i), find(j)
        if a != b:
            parent[max(a, b)] = min(a, b)
    for row in cols:
        idx = np.flatnonzero(row)
        if not len(idx):
            continue
        vals = row[idx]
        free = np.ones(len(idx), dtype=bool)
        for i in range(len(idx)):
            if not free[i]:
                continue
            match = np.flatnonzero(free & (vals == -vals[i]))
            match = match[match > i]
            if len(match):
                union(idx[i], idx[match[0]])
                free[i] = free[match[0]] = False
        rest = idx[free]
        if len(rest):
            tie = rest[0] if _zero_sum(vals[free], tol) else nn
            for j in rest:
                union(tie, j)
    groups = {}
    for i in range(nn):
        groups.setdefault(find(i), []).append(i)
    out = []
    for root, S in sorted(groups.items()):
        if root == find(nn):
            continue
        sub = cols[:, S]
        if all(_zero_sum(r, tol) for r in sub if r.any()):
            out.append(S)
    return out


def _structural_rank(mask):
    """the largest number of nonzero entries no two in one row or column (a maximum bipartite matching)"""
    from scipy.sparse.csgraph import maximum_bipartite_matching
    return int(np.sum(maximum_bipartite_matching(csc_matrix(mask).tocsr(), perm_type='column') >= 0))


def _conserved(P, E):
    """left null basis Y (N x k) of P = P0 (pins removed) for the k quantities P0 conserves at s = 0 (the charge of a
    node reached only through capacitors, the flux of a loop of inductors, an integrator's state): k = N - structural
    rank of P (a maximum matching of rows to columns over the nonzero entries; no tolerance, no units), Y the k left
    singular vectors of the equilibrated P of smallest singular value.  None when P is structurally regular."""
    N = P.shape[0]
    k = N - _structural_rank(P != 0)
    if k == 0:
        return None
    _, dr, dc, _ = _Solver(P, E).equilibrated(_Pattern(P, E).values(np.zeros(1)))
    U, _, _ = np.linalg.svd(P * dr[0][:, None] * dc[0][None, :])
    return U[:, N - k:] * dr[0][:, None]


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
             the configuration: a Result whose pieces all have one configuration (a DC operating point from
             steady_state; a Result that changes configuration, a switching orbit, is refused: its small-signal
             response is pwlx.smallsignal's) or a ConfigurationView, or a configuration key of the circuit
             (Simulator.configuration): switch, diode and segment-element pair states, CQ segments, mode-block
             modes.  Without either: switches and diodes off, CQ at their bias, clamped integrators in the mode of
             their initial state (held at a limit, else free), rate limiters tracking.
    states   {switch or diode name: 0/1 or 'off'/'on'} over the configuration.
             Each option must apply to the element it names (states: SW, D; replace: two-terminal
             elements; bias: CQ; one element in only one of them), otherwise PWLError.
    replace  {two-terminal element: R | ('R', R) | ('C', C) | ('L', L) | 'open' | 'short'}: the
             element is replaced by the given linear element (keeps its name and terminals), e.g.
             a rectifier diode by its FHA resistance, the output sink by R_e, a C_oss by its
             charge- or energy-equivalent capacitance (cq_capacitance).  An inductor of a K group
             may only be replaced by 'open' (the group keeps the remaining inductors).
    bias     {CQ name: voltage}: small-signal capacitance of the PWL curve at that voltage (the mean of the two
             segments at a breakpoint); a CQ not in bias: the same at the operating point's voltage, with key= alone
             its key segment's slope, without a configuration at its v0.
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
    named, voltage = _operating_key(operating_point, key)
    if named is not None:
        named = _named_key(els, ckt.blocks, named)
    work = dict(frequencies=len(f), compiled=0, structures=0, factorizations=0, residuals=0)
    net = _compiled(ckt, els, replace, vac, work)
    held = sorted({net.x_el[i].name for i in range(net.n) if net.x_kind[i] == 'H'})
    if held:
        raise PWLError('ac_analysis: sampled blocks %s: their small-signal response is a sampled-data (z-domain) '
                       'one, not a phasor of one configuration' % held)
    cfg, slopes = _configuration(net, named, states, bias, byname, voltage)
    st = _structure(net, cfg, slopes, work)
    # the drive vector over the input columns (one row per frequency)
    nf = len(f)
    U = np.zeros((nf, net.m), complex)
    for nm, amp in sources.items():
        U[:, net.ui[nm]] = np.broadcast_to(np.asarray(amp, complex), (nf,))
    om = 2.0 * math.pi * f
    Z = np.zeros((nf, st.N), complex)
    if len(st.free):
        driven = [j for j in range(net.m) if np.any(U[:, j] != 0.0)]
        bf = U[:, driven] @ st.B[:, driven].T
        if st.Y is not None:
            # the conserved quantities' rows Y^T E z = Y^T B U / s (module docstring), the inputs that excite them
            yb = U[:, driven] @ np.array([st.excitation(j, f, om, work) for j in driven]).reshape(len(driven), -1)
            if np.any((np.abs(yb) > 0).any(axis=1) & (om == 0.0)):
                raise PWLError('ac_analysis: f = 0 is a pole of the response (the drive excites a quantity the network '
                               'conserves at s = 0: an integrator, an inductor across a voltage source, a capacitor '
                               'in series with a current source ...); analyse at f > 0')
            bf = np.hstack([bf, yb / np.where(om == 0.0, 1.0, 1j * om)[:, None]])
        step = st.batch
        for c0 in range(0, nf, step):
            idx = np.arange(c0, min(nf, c0 + step))
            Z[np.ix_(idx, st.free)] = st.solver.solve(om[idx], bf[idx], f[idx], work)[:, :len(st.free)]
    b = U @ st.Bfull.T
    tol = st.N * MACHINE_EPSILON
    # a pinned group exchanges no current with the rest: the residual of its KCL rows is the pin's current
    for S in st.groups:
        rows = [st.nk + i for i in S]
        res = Z @ st.P0[rows].T - b[:, rows]
        scale = np.abs(Z) @ np.abs(st.P0[rows]).T + np.abs(b[:, rows])
        bad = np.flatnonzero(np.abs(res.sum(axis=1)) > tol * scale.sum(axis=1))
        if len(bad):
            raise PWLError('ac_analysis: unbalanced current injection into floating node group %s at f = %g Hz'
                           % ([net.nodes[i] for i in S], f[bad[0]]))
    res = ACResult(f, net, cfg, st.keep, Z, U)
    res.floating = [[net.nodes[i] for i in S] for S in st.groups]
    res.work = work
    return res


_NETWORKS = weakref.WeakKeyDictionary()        # circuit -> {variant: compiled network of its current version}


def _compiled(ckt, els, replace, vac, work):
    """the compiled network of the circuit (with the replacements and node-pair sources), compiled again only when
    the circuit's structural version changes (as Simulator recompiles); its per-configuration data live in its
    factor entries (net.sd_cache, keyed by the switch / diode states, as the transient's LU and reduction structure)"""
    variant = (tuple(sorted((nm, repr(rep)) for nm, rep in replace.items())),
               tuple((n1, n2) for (_, n1, n2, _) in vac))
    nets = _NETWORKS.setdefault(ckt, {})
    net = nets.get(variant)
    if net is None or net.version != ckt.version:
        net = nets[variant] = CompiledNetwork(_network(ckt, els, replace, vac))
        work['compiled'] += 1
    return net


def _structure(net, key, slopes, work):
    """the frequency-independent data of configuration key (cached in the network's factor entries)"""
    entry = net.sd_cache.setdefault(tuple(int(v) for v in key[:net.nsw + net.nd]), {}).setdefault('ac', {})
    ident = (tuple(key), slopes.tobytes())
    st = entry.get(ident)
    if st is None:
        st = entry[ident] = _Structure(net, key, slopes)
        work['structures'] += 1
    return st


class _Structure(object):
    """pencil, pins, conserved quantities and solver of one configuration (frequency independent)"""

    def __init__(self, net, key, slopes):
        _tracking_check(net, key)
        P0, E, B, keep = _pencil(net, key, slopes)
        nk, N = len(keep), P0.shape[0]
        self.keep, self.nk, self.N, self.P0, self.Bfull = keep, nk, N, P0, B
        self.groups = _floating(P0, nk, net.nn, N * MACHINE_EPSILON)
        free = np.setdiff1d(np.arange(N), [nk + S[0] for S in self.groups])
        self.free = free
        Pf, Ef = P0[np.ix_(free, free)], E[np.ix_(free, free)]
        self.Pf, self.B = Pf, B[free]
        self.Y = None
        if len(free):
            if _structural_rank((Pf != 0) | (Ef != 0)) < len(free):
                # singular at every s (no s E term can fill it): a loop of voltage sources / windings, a cut-set of
                # current sources with no unique solution
                raise PWLError(SINGULAR_ALWAYS)
            self.Y = _conserved(Pf, Ef)
        if self.Y is not None:
            k, Nf = self.Y.shape[1], len(free)
            Pa = np.zeros((Nf + k, Nf + k))
            Pa[:Nf, :Nf] = Pf
            Pa[:Nf, Nf:] = self.Y
            Pa[Nf:, :Nf] = self.Y.T @ Ef
            Ea = np.zeros_like(Pa)
            Ea[:Nf, :Nf] = Ef
            Pf, Ef = Pa, Ea
        self.solver = _Solver(Pf, Ef)
        cost = Pf.shape[0] ** 2 if self.solver.dense else len(self.solver.pattern.rows)
        self.batch = max(1, CHUNK_ENTRIES // max(1, cost))
        self._excited = {}

    def excitation(self, j, f, om, work):
        """Y^T b_j of input column j when it excites the conserved quantities, else 0: the bordered system at s = 0
        with Y^T E z = 0 solves P0 z + Y mu = b_j; the input excites them when Y mu exceeds the rounding of that
        equation, N eps (|P0| |z| + |b_j|) (else b_j is in the range of P0 and Y^T b_j is rounding)"""
        if j not in self._excited:
            Nf = len(self.free)
            bj = self.B[:, j].astype(complex)
            try:
                z = self.solver.solve(np.zeros(1), np.r_[bj, np.zeros(self.Y.shape[1])][None, :], np.zeros(1),
                                      work)[0]
                excited = np.any(np.abs(self.Y @ z[Nf:]) > self.N * MACHINE_EPSILON *
                                 (np.abs(self.Pf) @ np.abs(z[:Nf]) + np.abs(bj)))
            except PWLError:
                # the bordered pencil is singular at s = 0 (a multiple pole there): no limit, every input counts
                excited = None
            self._excited[j] = (excited, bj @ self.Y)
        excited, yb = self._excited[j]
        if excited is None:
            if np.any(om == 0.0):
                raise PWLError('ac_analysis: f = 0 is a multiple pole of the network in this configuration (the '
                               'limit s -> 0 does not exist); analyse at f > 0')
            return yb
        return yb if excited else np.zeros_like(yb)


SPLIT = 134217729.0          # 2^27 + 1: Dekker's split of a double into two halves of 26 bits (exact products)


def _split(a):
    """a = hi + lo exactly, hi and lo of 26 significant bits each (Dekker)"""
    c = SPLIT * a
    hi = c - (c - a)
    return hi, a - hi


def _product_error(a, x, p):
    """e = a x - p exactly for p = fl(a x) (Dekker's two-product)"""
    ah, al = _split(a)
    xh, xl = _split(x)
    return ((ah * xh - p) + ah * xl + al * xh) + al * xl


def _power_of_two(a):
    """a is 0 or +-2^k: its product with any double is exact (barring range)"""
    m, _ = np.frexp(a)
    return np.abs(m) == 0.5


class _Pattern(object):
    """the nonzero entries (rows, cols) of the pencil s E + P0 of one configuration, in compressed-column order (the
    sparse factorisation), with the frequency-independent data of the residual b - A y: the terms of each row (b_i,
    the products of the real parts, their rounding errors where the entry of P0 is not a power of two, the products
    of the imaginary parts s E at the entries of E), sorted by row once"""

    def __init__(self, P, E):
        N = P.shape[0]
        self.N = N
        self.cols, self.rows = np.nonzero(((P != 0) | (E != 0)).T)
        self.indptr = np.searchsorted(self.cols, np.arange(N + 1))
        self.p = P[self.rows, self.cols]
        self.e = E[self.rows, self.cols]
        by_row = np.argsort(self.rows, kind='stable')
        self.row_entries = by_row
        self.row_starts = np.searchsorted(self.rows[by_row], np.arange(N))
        self.inexact = np.flatnonzero(~_power_of_two(self.p))
        self.dynamic = np.flatnonzero(self.e != 0)
        r_in, r_dy = self.rows[self.inexact], self.rows[self.dynamic]
        # real part: b, -p(Pr yr), -e(Pr yr) inexact, +p(Ei yi), +e(Ei yi); imaginary part alike with yr / yi exchanged
        terms = np.concatenate([np.arange(N), self.rows, r_in, r_dy, r_dy])
        self.order = np.argsort(terms, kind='stable')
        self.term_rows = terms[self.order]
        self.term_starts = np.searchsorted(self.term_rows, np.arange(N))
        count = np.diff(np.r_[self.term_starts, len(terms)])
        self.term_bits = np.ceil(np.log2(count + 2.0))

    def values(self, om):
        """the entries of j w E + P0 at the frequencies w (n x entries)"""
        return self.p[None, :] + 1j * om[:, None] * self.e[None, :]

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
        """b - A y of the stack (vals: n x entries; the real parts are the equilibrated P0, products with a power of
        two exact), every product split exactly and every row summed accurately; real and imaginary parts as one
        stack (Re: b_r - P y_r + wE y_i, Im: b_i - P y_i - wE y_r)"""
        n = len(y)
        Y = np.stack([y.real, y.imag])[:, :, self.cols]
        ar = vals.real
        ins, dy = self.inexact, self.dynamic
        p = ar * Y
        e = _product_error(ar[:, ins], Y[:, :, ins], p[:, :, ins])
        ai, Ys = vals.imag[:, dy], Y[::-1][:, :, dy]
        q = ai * Ys
        g = _product_error(ai, Ys, q)
        sign = np.array([1.0, -1.0])[:, None, None]
        T = np.concatenate([np.stack([b.real, b.imag]), -p, -e, sign * q, sign * g], axis=2)[:, :, self.order]
        s = self._sum(T.reshape(2 * n, -1)).reshape(2, n, self.N)
        return s[0] + 1j * s[1]

    def matrix(self, vals):
        return csc_matrix((vals, self.rows, self.indptr), shape=(self.N, self.N))


SINGULAR = ('ac_analysis: singular system at f = %g Hz (an undamped pole at this frequency, or a loop of voltage '
            'sources / ideal transformer windings with no unique solution)')
SINGULAR_ALWAYS = ('ac_analysis: singular system at every frequency (a loop of voltage sources / ideal '
                   'transformer windings, or a cut-set of current sources, with no unique solution)')
STALLED = ('ac_analysis: singular system at f = %g Hz to working precision: the iterative refinement does not converge '
           '(its corrections stop halving, eps cond >= 1/2; last relative correction %.1e): an undamped pole at this '
           'frequency, or a loop with no unique solution')


class _Solver(object):
    """the solves of the pencil s E + P0 of one configuration at a batch of frequencies: row / column equilibration
    by powers of two, a factorisation per frequency, iterative refinement with the residual computed exactly
    (_Pattern.residual) until every component's correction is within one unit in its last place (each component then
    is the exact solution of the stored system to its rounding).  The refinement contracts by about eps cond(A) per
    step: corrections that stop halving while they are above the rounding of the largest component (eps max|y|) mean
    eps cond >= 1/2, a matrix singular to working precision (a pole at this frequency): PWLError, as for an exactly
    zero pivot.

    Two factorisations, chosen by the measured cost of one frequency (DENSE_UNKNOWNS, docs/reference.md): 'dense' -
    the inverse of every matrix of the batch in one batched LAPACK call (getrf / getri per matrix in compiled code; the
    refinement multiplies by it, the exact residual keeps the result); 'sparse' - SuperLU per frequency with the
    column order of the configuration's first factorisation kept (its symbolic part), only the numeric factorisation
    repeated."""

    def __init__(self, P, E):
        self.pattern = _Pattern(P, E)
        self.dense = P.shape[0] <= DENSE_UNKNOWNS
        self.perm = None

    def equilibrated(self, vals):
        pt = self.pattern
        a = np.abs(vals)
        rmax = pt.row_max(a)
        dr = 2.0 ** (-np.round(np.log2(np.where(rmax > 0, rmax, 1.0))))
        cmax = pt.col_max(a * dr[:, pt.rows])
        dc = 2.0 ** (-np.round(np.log2(np.where(cmax > 0, cmax, 1.0))))
        return rmax, dr, dc, vals * dr[:, pt.rows] * dc[:, pt.cols]

    def _factors(self, vals, b, f):
        """(apply(k, r) -> A_k^-1 r for the frequencies k, first solutions y)"""
        pt = self.pattern
        n, N = b.shape
        if self.dense:
            A = np.zeros((n, N, N), complex)
            A[:, pt.rows, pt.cols] = vals
            try:
                X = np.linalg.inv(A)
            except np.linalg.LinAlgError:
                for k in range(n):
                    try:
                        np.linalg.inv(A[k])
                    except np.linalg.LinAlgError:
                        raise PWLError(SINGULAR % f[k]) from None
                raise
            return (lambda idx, r: np.einsum('kij,kj->ki', X[idx], r)), np.einsum('kij,kj->ki', X, b)
        factors, y = [], np.empty((n, N), complex)
        for k in range(n):
            try:
                if self.perm is None:
                    self._order(splu(pt.matrix(vals[k])).perm_c)
                A = csc_matrix((vals[k][self.entries], self.prows, self.pptr), shape=(N, N))
                lu = splu(A, permc_spec='NATURAL', options=dict(Equil=False))
            except RuntimeError:
                raise PWLError(SINGULAR % f[k]) from None
            factors.append(lu)
            y[k] = lu.solve(b[k])[self.inverse]
        return (lambda idx, r: np.array([factors[k].solve(r[j])[self.inverse] for j, k in enumerate(idx)])), y

    def _order(self, perm):
        """keep the column order of a factorisation (the symbolic part): the entries of A[:, perm] in compressed-column
        order, once"""
        pt = self.pattern
        self.perm, self.inverse = perm, np.argsort(perm)
        self.entries = np.concatenate([np.arange(pt.indptr[c], pt.indptr[c + 1]) for c in perm]).astype(int)
        self.prows = pt.rows[self.entries]
        self.pptr = np.r_[0, np.cumsum(np.diff(pt.indptr)[perm])]

    def solve(self, om, b, f, work):
        """z of (j w E + P0) z = b at the frequencies w (>= 0)"""
        rmax, dr, dc, vals = self.equilibrated(self.pattern.values(om))
        b = b * dr
        apply, y = self._factors(vals, b, f)
        work['factorizations'] += len(om)
        if not np.all(np.isfinite(y)):
            raise PWLError(SINGULAR % f[int(np.flatnonzero(~np.isfinite(y).all(axis=1))[0])])
        active = np.arange(len(om))
        last = np.full(len(om), np.inf)
        while len(active):
            d = apply(active, self.pattern.residual(vals[active], y[active], b[active]))
            work['residuals'] += len(active)
            ya = y[active]
            size = np.abs(d).max(axis=1)
            scale = np.abs(ya).max(axis=1)
            done = (np.all(np.abs(d.real) <= np.spacing(ya.real), axis=1) &
                    np.all(np.abs(d.imag) <= np.spacing(ya.imag), axis=1))
            stall = ~done & ~(size < 0.5 * last[active])
            bad = stall & (size > MACHINE_EPSILON * scale)
            if np.any(bad):
                j = int(np.flatnonzero(bad)[0])
                raise PWLError(STALLED % (f[active[j]], size[j] / max(scale[j], np.finfo(float).tiny)))
            y[active] = ya + d
            last[active] = size
            active = active[~(done | stall)]
        return y * dc


class ACResult(object):
    """phasors of an ac_analysis: arrays over the frequencies (peak values).
    value(expr) with the output expressions of Result ('L1.i', 'v(a)', 'v(a) - v(b)', 'T1.w1.i', '2*Cr.v',
    '<block>.y0', '<block>.x1', {name: coef}); v(node), i(element), vel(element), state(name) shortcuts;
    power(element) = Re(V I*)/2 (average absorbed power); zin(source) = impedance seen by a driven source;
    transfer(expr, source) = expr / drive amplitude.  configuration: the analysed configuration (key, description);
    floating: the pinned floating node groups; work: counts of this call (frequencies, compiled networks and
    configuration structures built, factorisations, residuals of the refinement)."""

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
        self.work = {}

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
