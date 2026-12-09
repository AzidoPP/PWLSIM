import math
import numpy as np
import warnings
from .constants import INF, MACHINE_EPSILON
from .errors import PWLError
from .netlist import Circuit, parse_linear_terms


# =============================================================================================
# AC (phasor) analysis of the same netlist (FHA studies, small-signal)
# =============================================================================================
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


def ac_analysis(ckt, freqs, drive=None, states=None, replace=None, bias=None):
    """phasor (sinusoidal steady-state / small-signal) analysis of a Circuit at the frequencies
    freqs [Hz] (scalar or array); peak phasors, x(t) = Re{X e^{j w t}}.

    drive    {source name: amplitude} for V and I sources of the netlist, and/or
             {(n1, n2): amplitude} for an ideal voltage source inserted from n2 to n1 (named
             'Vac0', 'Vac1', ... in the result); amplitudes may be complex scalars or arrays over
             the frequencies.  Sources that are not driven are zero (V: short, I: open): dc
             values, diode forward voltages and CQ offsets do not enter a phasor analysis.
    states   {switch or diode name: 0/1 or 'off'/'on'}: resistance r_off / r_on (default off).
             Each option must apply to the element it names (states: SW, D; replace: two-terminal
             elements; bias: CQ; one element in only one of them), otherwise PWLError.
    replace  {two-terminal element: R | ('R', R) | ('C', C) | ('L', L) | 'open' | 'short'}: the
             element is replaced by the given linear element (keeps its name and terminals), e.g.
             a rectifier diode by its FHA resistance, the output sink by R_e, a C_oss by its
             charge- or energy-equivalent capacitance (cq_capacitance).  An inductor of a K group
             may only be replaced by 'open' (the group keeps the remaining inductors).
    bias     {CQ name: voltage}: small-signal capacitance of the PWL curve at that voltage
             (default: at the element's v0).
    Elements: R, C, CQ, L, K (full inductance matrix), XF (ideal multi-winding transformer, also
    the 1:1 sum-node transformers of Xfmr.add_to(neg='exact')), V, I, SW, D.  The MNA matrix is
    A0 + j w A1 (inductors as branch equations), so capacitor / voltage-source loops and inductor
    cut-sets are regular for w > 0.  Node groups without any path to ground (e.g. a primary
    driven only by a floating node-pair source, isolated by ideal transformers) are pinned by one
    reference conductance each, which carries no current (result.floating lists them).
    Returns an ACResult."""
    f = np.atleast_1d(np.asarray(freqs, float))
    drive = dict(drive or {})
    states = dict(states or {})
    replace = dict(replace or {})
    bias = dict(bias or {})
    _, els, byname = ckt.compilation_inputs()
    unsupported = [e.name for e in els if e.kind in ('E', 'G')] + [b.name for b in ckt.blocks]
    if unsupported:
        # this stamper covers the passive and switching elements; the controlled sources and blocks of the core
        # need AC from the compiled network (STATUS.md)
        raise PWLError('ac_analysis: controlled sources / blocks %s are not supported by pwlsim.ac yet '
                       '(it stamps the passive and switching elements)' % unsupported)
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
                raise PWLError("ac_analysis: state of %s must be 0 / 1 / 'on' / 'off', not %r"
                               % (nm, st))
        elif st not in (0, 1, True, False):
            raise PWLError("ac_analysis: state of %s must be 0 / 1 / 'on' / 'off', not %r" % (nm, st))
    for nm in replace:
        kd = byname[nm].kind
        if kd not in two:
            raise PWLError('ac_analysis: replace applies to two-terminal elements (%s); %s is a %s%s'
                           % (', '.join(two), nm, kd,
                              " (an inductor of a K group may be replaced by 'open')" if kd == 'K'
                              else ''))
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
    # ---- effective element list: (kind, name, n1, n2, value) for two-terminal linear elements
    nodes, nid = [], {}

    def addn(nm):
        if nm == '0':
            return -1
        if nm not in nid:
            nid[nm] = len(nodes)
            nodes.append(nm)
        return nid[nm]
    lin = []                  # ('Y', name, a, b, y0, y1) admittance y0 + j w y1 between nodes
    brs = []                  # branch unknowns: (tag, name, a, b, ...) with equation types
    kgroups = []
    open_l = set()
    for e in els:
        if e.kind == 'XF':
            for (a, b, _) in e.val:
                addn(a)
                addn(b)
        elif e.kind != 'K':
            addn(e.n1)
            addn(e.n2)
    vac = []
    for k, v in drive.items():
        if isinstance(k, tuple):
            if len(k) != 2:
                raise PWLError('ac_analysis: a node-pair drive is (n1, n2)')
            n1, n2 = Circuit._n(k[0]), Circuit._n(k[1])
            for nd in (n1, n2):
                if nd != '0' and nd not in nid:
                    raise PWLError('ac_analysis: unknown node %r' % nd)
            vac.append(('Vac%d' % len(vac), n1, n2, v))
        else:
            if k not in byname or byname[k].kind not in ('V', 'I'):
                raise PWLError('ac_analysis: %r is not a V or I source of the circuit' % k)
    kg_of = {}
    for e in els:
        if e.kind == 'K':
            for ln in e.p['lnames']:
                kg_of[ln] = e.name
    info_el = {}              # name -> how to form .v / .i: ('Y', y0, y1) | ('BR', index) | ('ZERO',)
    for e in els:
        k, nm = e.kind, e.name
        if k in ('K', 'XF'):
            continue
        a, b = nid.get(e.n1, -1), nid.get(e.n2, -1)
        rep = replace.get(nm)
        if rep is not None:
            if isinstance(rep, (int, float)):
                rep = ('R', float(rep))
            if nm in kg_of:
                if rep != 'open':
                    raise PWLError('ac_analysis: %s belongs to K group %s and can only be replaced by '
                                   "'open'" % (nm, kg_of[nm]))
                open_l.add(nm)
                info_el[nm] = ('ZERO',)
                continue
            if rep == 'open':
                info_el[nm] = ('ZERO',)
                continue
            if rep == 'short':
                brs.append(('S', nm, a, b))
                info_el[nm] = ('BR', len(brs) - 1)
                continue
            rk, rv = rep[0], float(rep[1])
            if rk == 'R':
                if rv == 0.0:
                    brs.append(('S', nm, a, b))
                    info_el[nm] = ('BR', len(brs) - 1)
                elif rv == INF:
                    info_el[nm] = ('ZERO',)
                else:
                    lin.append((nm, a, b, 1.0 / rv, 0.0))
                    info_el[nm] = ('Y', 1.0 / rv, 0.0)
            elif rk == 'C':
                lin.append((nm, a, b, 0.0, rv))
                info_el[nm] = ('Y', 0.0, rv)
            elif rk == 'L':
                brs.append(('L', nm, a, b, rv))
                info_el[nm] = ('BR', len(brs) - 1)
            else:
                raise PWLError('ac_analysis: replacement of %s must be R, C, L, open or short' % nm)
            continue
        if k == 'R':
            if e.val == 0.0:
                brs.append(('S', nm, a, b))
                info_el[nm] = ('BR', len(brs) - 1)
            elif e.val == INF:
                info_el[nm] = ('ZERO',)
            else:
                lin.append((nm, a, b, 1.0 / e.val, 0.0))
                info_el[nm] = ('Y', 1.0 / e.val, 0.0)
        elif k == 'C':
            lin.append((nm, a, b, 0.0, e.val))
            info_el[nm] = ('Y', 0.0, e.val)
        elif k == 'CQ':
            v_b = float(bias.get(nm, e.p['v0']))
            c = cq_capacitance(e.val, v_b, 'small')
            lin.append((nm, a, b, 0.0, c))
            info_el[nm] = ('Y', 0.0, c)
        elif k == 'L':
            brs.append(('L', nm, a, b, e.val))
            info_el[nm] = ('BR', len(brs) - 1)
        elif k == 'V':
            brs.append(('V', nm, a, b, drive.get(nm, 0.0)))
            info_el[nm] = ('BR', len(brs) - 1)
        elif k == 'I':
            info_el[nm] = ('I', drive.get(nm, 0.0))
        elif k in ('SW', 'D'):
            st = states.get(nm, 0)
            st = {'on': 1, 'off': 0}[st.lower()] if isinstance(st, str) else int(bool(st))
            R = e.p['ron'] if st else e.p['roff']
            if R == 0.0:
                brs.append(('S', nm, a, b))
                info_el[nm] = ('BR', len(brs) - 1)
            elif R == INF:
                info_el[nm] = ('ZERO',)
            else:
                lin.append((nm, a, b, 1.0 / R, 0.0))
                info_el[nm] = ('Y', 1.0 / R, 0.0)
    for (vn, n1, n2, v) in vac:
        brs.append(('V', vn, nid.get(n1, -1), nid.get(n2, -1), v))
        info_el[vn] = ('BR', len(brs) - 1)
    # K groups: branch rows v_k - j w sum_l M_kl i_l = 0 (open members removed)
    for e in els:
        if e.kind != 'K':
            continue
        keep = [j for j, ln in enumerate(e.p['lnames']) if ln not in open_l]
        if not keep:
            continue
        names = [e.p['lnames'][j] for j in keep]
        Mk = np.asarray(e.val, float)[np.ix_(keep, keep)]
        kgroups.append((names, Mk))
    xfs = [e for e in els if e.kind == 'XF']
    nn = len(nodes)
    # floating node groups (no path to ground through any element; ideal-transformer windings
    # connect only their own two terminals): pinned to ground by one reference conductance each.
    # By KCL no current flows through it (the group exchanges no net current with the rest), so
    # every voltage difference and current is unchanged; only the common potential is fixed.
    parent = list(range(nn + 1))                      # index nn = ground

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a_, b_):
        ra, rb = find(nn if a_ < 0 else a_), find(nn if b_ < 0 else b_)
        if ra != rb:
            parent[ra] = rb
    for (nm, a_, b_, y0, y1) in lin:
        union(a_, b_)
    for br in brs:
        union(br[2], br[3])
    for e in xfs:
        for (p_, q_, _) in e.val:
            union(nid.get(p_, -1), nid.get(q_, -1))
    floating = []
    for i_ in range(nn):
        if find(i_) != find(nn):
            grp = [nodes[j] for j in range(nn) if find(j) == find(i_)]
            if grp not in floating:
                floating.append(grp)
    for grp in floating:
        currents = []
        for source in els:
            if source.kind != 'I':
                continue
            polarity = int(source.n2 in grp) - int(source.n1 in grp)
            if polarity:
                amplitude = np.asarray(drive.get(source.name, 0.0), dtype=complex)
                currents.append(polarity * np.broadcast_to(amplitude, f.shape))
        if currents:
            injected = np.sum(currents, axis=0)
            scale = np.sum(np.abs(currents), axis=0)
            bad = np.flatnonzero(np.abs(injected) > 4 * MACHINE_EPSILON * scale)
            if len(bad):
                raise PWLError('ac_analysis: unbalanced current injection into floating node group %s at f = %g Hz'
                               % (grp, f[bad[0]]))
    gref = max([abs(y0) for (_, _, _, y0, _) in lin] + [1.0])
    for grp in floating:
        i_ = nid[grp[0]]
        lin.append(('_ref%d' % len(floating), i_, -1, gref, 0.0))
        union(i_, -1)
    # branch index of every inductor branch unknown (K members reuse their ('L', ...) rows)
    nb = len(brs)
    nxw = sum(len(e.val) for e in xfs)
    dim = nn + nb + nxw
    A0 = np.zeros((dim, dim), complex)
    A1 = np.zeros((dim, dim), complex)
    rhs = []                  # (row, amplitude) of the source terms

    def stamp(A, a, b, y):
        for p, q, s in ((a, a, 1.0), (b, b, 1.0), (a, b, -1.0), (b, a, -1.0)):
            if p >= 0 and q >= 0:
                A[p, q] += s * y

    def kcl(col, a, b):
        if a >= 0:
            A0[a, col] += 1.0
        if b >= 0:
            A0[b, col] -= 1.0

    def vrow(A, r, a, b, s=1.0):
        if a >= 0:
            A[r, a] += s
        if b >= 0:
            A[r, b] -= s
    for (nm, a, b, y0, y1) in lin:
        stamp(A0, a, b, y0)
        stamp(A1, a, b, y1)
    inj = np.zeros(dim, complex)
    inj_terms = []
    for nm, inf in info_el.items():
        if inf[0] == 'I':
            el = byname[nm]
            a, b = nid.get(el.n1, -1), nid.get(el.n2, -1)
            inj_terms.append((a, b, inf[1]))          # current from n+ through the source to n-
    lrow = {}
    for j, br in enumerate(brs):
        r = nn + j
        tag, nm, a, b = br[0], br[1], br[2], br[3]
        kcl(r, a, b)
        vrow(A0, r, a, b)
        if tag == 'L':
            lrow[nm] = r
            if nm not in kg_of:
                A1[r, r] -= br[4]
        elif tag == 'V':
            rhs.append((r, br[4]))
    for names, Mk in kgroups:
        for i, ln in enumerate(names):
            for jj, ln2 in enumerate(names):
                A1[lrow[ln], lrow[ln2]] -= Mk[i, jj]
    xcols = {}
    c0 = nn + nb
    for e in xfs:
        w = e.val
        cols = list(range(c0, c0 + len(w)))
        c0 += len(w)
        xcols[e.name] = cols
        ab = [(nid.get(p, -1), nid.get(q, -1)) for (p, q, _) in w]
        Ns = [N for (_, _, N) in w]
        Nmax = max(abs(N) for N in Ns)
        for j, c in enumerate(cols):
            kcl(c, ab[j][0], ab[j][1])
        for j, c in enumerate(cols):
            A0[cols[0], c] = Ns[j] / Nmax
        for j in range(1, len(w)):
            s = 1.0 / max(abs(Ns[0]), abs(Ns[j]))
            vrow(A0, cols[j], ab[j][0], ab[j][1], Ns[0] * s)
            vrow(A0, cols[j], ab[0][0], ab[0][1], -Ns[j] * s)
    om = 2.0 * math.pi * f
    nf = len(f)
    B = np.zeros((nf, dim), complex)
    for (r, amp) in rhs:
        B[:, r] += np.broadcast_to(np.asarray(amp, complex), (nf,))
    for (a, b, amp) in inj_terms:
        am = np.broadcast_to(np.asarray(amp, complex), (nf,))
        if a >= 0:
            B[:, a] -= am
        if b >= 0:
            B[:, b] += am
    W = np.empty((nf, dim), complex)
    for k in range(nf):
        A = A0 + 1j * om[k] * A1
        # equilibrated solve with one step of iterative refinement
        rmax = np.abs(A).max(axis=1)
        if np.any(rmax == 0):
            bad = [i for i in np.nonzero(rmax == 0)[0]]
            raise PWLError('ac_analysis: empty equation(s) at f = %g Hz (%s)'
                           % (f[k], [nodes[i] if i < nn else 'branch %d' % (i - nn) for i in bad]))
        dr = 2.0 ** (-np.round(np.log2(rmax)))
        A2 = A * dr[:, None]
        cmax = np.abs(A2).max(axis=0)
        cmax[cmax == 0] = 1.0
        dc = 2.0 ** (-np.round(np.log2(cmax)))
        A2 = A2 * dc[None, :]
        b2 = B[k] * dr
        try:
            y = np.linalg.solve(A2, b2)
            y = y + np.linalg.solve(A2, b2 - A2 @ y)
        except np.linalg.LinAlgError:
            raise PWLError('ac_analysis: singular system at f = %g Hz (floating node group, or a '
                           'loop of voltage sources / ideal transformer windings)' % f[k])
        if np.linalg.cond(A2) > 1e15:
            warnings.warn('ac_analysis: ill-conditioned system at f = %g Hz (cond %.1e)'
                          % (f[k], np.linalg.cond(A2)))
        W[k] = y * dc
    res = ACResult(f, nodes, nid, W, nn, brs, info_el, xfs, xcols, byname)
    res.floating = floating
    return res


class ACResult(object):
    """phasors of an ac_analysis: arrays over the frequencies (peak values).
    value(expr) with the expressions of Result ('L1.i', 'v(a)', 'v(a) - v(b)', 'T1.w1.i',
    '2*Cr.v', {name: coef}); v(node), i(element), vel(element) shortcuts; power(element) =
    Re(V I*)/2 (average absorbed power); zin(source) = impedance seen by a driven source;
    transfer(expr, source) = expr / drive amplitude."""

    def __init__(self, f, nodes, nid, W, nn, brs, info_el, xfs, xcols, byname):
        self.f = f
        self.nodes = nodes
        self._nid = nid
        self._W = W
        self._nn = nn
        self._brs = brs
        self._info = info_el
        self._xfs = {e.name: e for e in xfs}
        self._xcols = xcols
        self._by = byname
        self.w = 2 * math.pi * f

    def v(self, node):
        node = Circuit._n(node)
        if node == '0':
            return np.zeros(len(self.f), complex)
        if node not in self._nid:
            raise PWLError('unknown node %r' % node)
        return self._W[:, self._nid[node]].copy()

    def _terminals(self, nm):
        if nm in self._by and self._by[nm].kind not in ('XF', 'K'):
            e = self._by[nm]
            return e.n1, e.n2
        for br in self._brs:
            if br[1] == nm:
                a, b = br[2], br[3]
                return (self.nodes[a] if a >= 0 else '0'), (self.nodes[b] if b >= 0 else '0')
        raise PWLError('unknown element %r' % nm)

    def vel(self, nm):
        n1, n2 = self._terminals(nm)
        return self.v(n1) - self.v(n2)

    def i(self, nm):
        if nm not in self._info:
            raise PWLError('unknown element %r (or a transformer: use <xf>.w<k>.i)' % nm)
        inf = self._info[nm]
        if inf[0] == 'Y':
            return (inf[1] + 1j * self.w * inf[2]) * self.vel(nm)
        if inf[0] == 'BR':
            return self._W[:, self._nn + inf[1]].copy()
        if inf[0] == 'I':
            return np.broadcast_to(np.asarray(inf[1], complex), (len(self.f),)).copy()
        return np.zeros(len(self.f), complex)

    def _out(self, name):
        if name.startswith('v(') and name.endswith(')'):
            return self.v(name[2:-1].strip())
        for xn, e in self._xfs.items():
            for j, (p, q, _) in enumerate(e.val):
                if name == '%s.w%d.v' % (xn, j):
                    return self.v(p) - self.v(q)
                if name == '%s.w%d.i' % (xn, j):
                    return self._W[:, self._xcols[xn][j]].copy()
        if name.endswith('.v'):
            return self.vel(name[:-2])
        if name.endswith('.i'):
            return self.i(name[:-2])
        raise PWLError('unknown output %r' % name)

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
    initial, elements, kinds, capacitors, charge_at, _ = layout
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
        else:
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
