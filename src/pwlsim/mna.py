from .kernels import equilibrate, equilibrate_safe, tied_pivots, solve_factored, try_solve
import math
import os
import numpy as np
from .netlist import linear_coefficients, verify_inductance_matrix
from .discrete import allocate_registers, circuit_triggers, compile_discrete, discrete_bits
from .segments import compile_blocks, flow_rows, guard_rows, input_rows, mode_names, tracking_rows, tracking_states

# [enabled, reduced constraint blocks checked]: assert Cx Ddir = 0 (design D1 c is neutral) on every reduced
# configuration of a circuit without blocks; PWLSIM_CHECK_D1C=1 for a whole suite run, or set CHECK_D1C[0] in a test
CHECK_D1C = [os.environ.get('PWLSIM_CHECK_D1C') == '1', 0]
from .constants import INF, MACHINE_EPSILON, PIVOT_TIE_TOLERANCE, STIFFNESS_WARNING_THRESHOLD
from .errors import PWLError, SingularConfigError


# =============================================================================================
# compiled netlist (modified nodal analysis structure)
# =============================================================================================

def conditioning_warning(name, Lm):
    """the standard precision warning of a coupled-inductor group whose matrix is ill-conditioned: the state equations
    use its inverse, whose rows mix the slow (common-mode) action with the fast (differential) one, so the inductor
    currents carry a relative error up to about eps x cond(L) (measured 0.006 .. 0.17 of it against mpmath on the same
    float entries, couplings 1 - 1e-6 .. 1 - 1e-12, independent of the step); warned above the threshold of the
    stiffness warning"""
    est = MACHINE_EPSILON * float(np.linalg.cond(Lm))
    if est > STIFFNESS_WARNING_THRESHOLD:
        import warnings
        warnings.warn('%s: coupled inductance matrix of condition number %.1e: the inductor currents carry a relative '
                      'error up to about eps * cond(L) = %.1e (the state equations use the inverse of the matrix); '
                      'a coupling this close to 1 is modelled better as an ideal transformer (XF) with the leakage '
                      'inductance in series' % (name, est / MACHINE_EPSILON, est))

class CompiledCircuit:
    """Live circuit and its current compiled network generation."""
    __slots__ = ('circuit', 'network', 'observations', 'event_ports')


class _Net(object):
    """indexing and the configuration-independent part of the MNA system

    unknowns w = [node voltages (nn), branch currents (nb)];  equations: KCL per node, one
    branch equation per branch unknown.  RHS = Sx x + Su u.  Branch unknowns: V, C, CQ,
    R = 0, SW, D (always, so the structure is fixed), XF windings."""

    G0_tail = None

    def __init__(self, ckt, factor_entries=None):
        revision, els, element_by_name = ckt.compilation_inputs()
        self.ckt = ckt
        self.version = revision
        self.nodes = []
        nid = {}

        def addn(nm):
            if nm == '0':
                return -1
            if nm not in nid:
                nid[nm] = len(self.nodes)
                self.nodes.append(nm)
            return nid[nm]

        for e in els:
            if e.kind == 'XF':
                for (a, b, _) in e.val:
                    addn(a)
                    addn(b)
            elif e.kind != 'K':
                addn(e.n1)
                addn(e.n2)
        self.nid = nid
        nn = self.nn = len(self.nodes)
        # ---- coupled groups
        lgroup = {}
        self.kgroups = []
        for e in els:
            if e.kind != 'K':
                continue
            for ln in e.p['lnames']:
                if ln not in element_by_name or element_by_name[ln].kind != 'L':
                    raise PWLError('%s: %r is not an inductor' % (e.name, ln))
                if ln in lgroup:
                    raise PWLError('%s: inductor %s already coupled' % (e.name, ln))
                lgroup[ln] = len(self.kgroups)
            Lm = e.val
            verify_inductance_matrix(e.name, Lm, len(e.p['lnames']))
            conditioning_warning(e.name, Lm)
            self.kgroups.append((e.name, list(e.p['lnames']), Lm))
        self.lgroup = lgroup
        # ---- states, inputs
        self.x_names, self.x_kind, self.x_el = [], [], []
        xi = {}
        for e in els:
            kx = None
            if e.kind == 'C':
                kx, sfx = 'C', '.v'
            elif e.kind == 'CQ':
                kx, sfx = 'CQ', '.q'
            elif e.kind == 'L':
                kx, sfx = 'L', '.i'
            elif e.kind == 'D' and e.p['tau'] is not None:
                kx, sfx = 'Dq', '.q'
            if kx is not None:
                xi[e.name] = len(self.x_names)
                self.x_names.append(e.name + sfx)
                self.x_kind.append(kx)
                self.x_el.append(e)
        self.xi = xi
        # block states (kind 'B') appended after all physical states, in block order: every
        # circuit without blocks keeps its state order and matrices bit for bit
        blocks = list(ckt._blocks)
        self.blocks = blocks
        self.n_phys = len(self.x_names)
        self.blk_x = {}
        for b in blocks:
            self.blk_x[b.name] = len(self.x_names)
            for k in range(b.p['A'].shape[0]):
                self.x_names.append('%s.x%d' % (b.name, k))
                self.x_kind.append('B')
                self.x_el.append(b)
        # held registers (kind 'H') of the sampled blocks after the block states (discrete.allocate_registers)
        decls = list(ckt._discrete)
        self.decls = decls
        allocate_registers(self, decls)
        # generator states (kind 'G') after the register states: one group per generator of every
        # time-varying V / I source and carrier, in element order then carrier order.  Every circuit without
        # time-varying sources keeps its state order and matrices bit for bit.
        carriers = list(ckt._carriers)
        self.carriers = carriers
        self.gen_list = []            # [(owner element, generator index in its law, state offset, Generator)]
        self.g_class = {}             # state index -> scale class 0 = V, 1 = I, 2 = signal
        for e in [e_ for e_ in els if e_.kind in ('V', 'I')] + carriers:
            law = e.p.get('law')
            if law is None:
                continue
            cls = {'V': 0, 'I': 1}.get(e.kind, 2)
            k_ = 0
            for gi, g in enumerate(law.gens):
                off = len(self.x_names)
                self.gen_list.append((e, gi, off, g))
                for _ in range(g.dim):
                    self.g_class[len(self.x_names)] = cls
                    self.x_names.append('%s.w%d' % (e.name, k_))
                    self.x_kind.append('G')
                    self.x_el.append(e)
                    k_ += 1
        n = self.n = len(self.x_names)
        self.u_names, ui = [], {}
        for e in els:
            if e.kind in ('V', 'I', 'E', 'G'):
                ui[e.name] = len(self.u_names)
                self.u_names.append(e.name)
        for e in carriers:                     # carrier offsets: own input columns (set() without a rebuild)
            ui[e.name] = len(self.u_names)
            self.u_names.append(e.name)
        self.u_names.append('1')
        self.ui = ui
        m = self.m = len(self.u_names)
        self.ic = m - 1                      # index of the constant input in u
        self.N = n + m
        # ---- branches
        self.br = {}                          # element name -> branch index (XF: list)
        nb = 0
        for e in els:
            if e.kind in ('V', 'C', 'CQ', 'SW', 'D', 'E', 'G') or (e.kind == 'R' and e.val == 0.0):
                self.br[e.name] = nb
                nb += 1
            elif e.kind == 'XF':
                self.br[e.name] = list(range(nb, nb + len(e.val)))
                nb += len(e.val)
        self.nb = nb
        # signal columns after the branch currents: one per block output
        self.sig = {}
        ns_ = 0
        for b in blocks:
            for k in range(b.p['C'].shape[0]):
                self.sig['%s.y%d' % (b.name, k)] = nn + nb + ns_
                ns_ += 1
        dim = self.dim = nn + nb + ns_
        G = np.zeros((dim, dim))
        conductance_errors = {}
        Sx = np.zeros((dim, n))
        Su = np.zeros((dim, m))
        self.row_owner = [('KCL', self.nodes[i]) for i in range(nn)] + [None] * nb
        self.col_owner = [('node', self.nodes[i]) for i in range(nn)] + [None] * nb
        for s_name in self.sig:
            self.row_owner.append(('SIG', s_name))
            self.col_owner.append(('sig', s_name))

        def kcl_branch(a, b, col):
            if a >= 0:
                G[a, col] += 1.0
            if b >= 0:
                G[b, col] -= 1.0

        def vrow(r, a, b, s=1.0):
            if a >= 0:
                G[r, a] += s
            if b >= 0:
                G[r, b] -= s

        self.sw_el, self.d_el, self.cq_el = [], [], []
        for e in els:
            k = e.kind
            a = b = -1
            if k not in ('XF', 'K'):
                a, b = nid.get(e.n1, -1), nid.get(e.n2, -1)
            if k == 'R':
                if e.val == 0.0:
                    c = nn + self.br[e.name]
                    kcl_branch(a, b, c)
                    vrow(c, a, b)
                    self.row_owner[c] = ('BR', e.name)
                    self.col_owner[c] = ('br', e.name)
                elif e.val < INF:
                    g = 1.0 / e.val
                    # The exact binary resistance defines the physical conductance 1/R.
                    # Recover the reciprocal rounding error even on platforms without fma.
                    remainder = 0.0
                    if math.isfinite(g):
                        rn, rd = float(e.val).as_integer_ratio()
                        gn, gd = float(g).as_integer_ratio()
                        remainder = (rd * gd - rn * gn) / (rn * gd)
                    for p, q, sign in ((a, a, 1), (a, b, -1), (b, a, -1), (b, b, 1)):
                        if p >= 0 and q >= 0:
                            old = float(G[p, q])
                            term = sign * g
                            total = old + term
                            G[p, q] = total
                            if math.isfinite(total):
                                # TwoSum recovers the low word lost by this matrix addition.
                                delta = total - old
                                error = (old - (total - delta)) + (term - delta)
                                if error or remainder:
                                    conductance_errors.setdefault((p, q), []).extend((error, sign * remainder))
            elif k in ('V', 'C', 'CQ', 'E', 'G'):
                # E / G: stamped as a voltage source here (a branch current column and a branch row); the
                # control is written into the row once the output map exists (control_rows below)
                c = nn + self.br[e.name]
                kcl_branch(a, b, c)
                vrow(c, a, b)
                self.row_owner[c] = ('BR', e.name)
                self.col_owner[c] = ('br', e.name)
                if k in ('V', 'E', 'G'):
                    Su[c, ui[e.name]] = 1.0
                elif k == 'C':
                    Sx[c, xi[e.name]] = 1.0
                else:
                    self.cq_el.append(e)
            elif k in ('SW', 'D'):
                c = nn + self.br[e.name]
                kcl_branch(a, b, c)
                self.row_owner[c] = ('BR', e.name)
                self.col_owner[c] = ('br', e.name)
                (self.sw_el if k == 'SW' else self.d_el).append(e)
            elif k == 'L':
                x = xi[e.name]
                if a >= 0:
                    Sx[a, x] -= 1.0
                if b >= 0:
                    Sx[b, x] += 1.0
            elif k == 'I':
                u = ui[e.name]
                if a >= 0:
                    Su[a, u] -= 1.0
                if b >= 0:
                    Su[b, u] += 1.0
            elif k == 'XF':
                cols = [nn + j for j in self.br[e.name]]
                w = e.val
                ab = [(nid.get(p, -1), nid.get(q, -1)) for (p, q, _) in w]
                Ns = [N for (_, _, N) in w]
                Nmax = max(abs(N) for N in Ns)
                for j, c in enumerate(cols):
                    kcl_branch(ab[j][0], ab[j][1], c)
                    self.row_owner[c] = ('XF', '%s.w%d' % (e.name, j))
                    self.col_owner[c] = ('br', '%s.w%d' % (e.name, j))
                # row of winding 0: ampere-turn balance; rows of windings j>0: N0 v_j - Nj v_0 = 0
                for j, c in enumerate(cols):
                    G[cols[0], c] = Ns[j] / Nmax
                for j in range(1, len(w)):
                    s = 1.0 / max(abs(Ns[0]), abs(Ns[j]))
                    vrow(cols[j], ab[j][0], ab[j][1], Ns[0] * s)
                    vrow(cols[j], ab[0][0], ab[0][1], -Ns[j] * s)
        # time-varying sources: value = offset (u column) + c . w on the generator columns
        for (e, gi, off, g) in self.gen_list:
            cols = slice(off, off + g.dim)
            if e.kind == 'V':
                Sx[nn + self.br[e.name], cols] += g.c
            elif e.kind == 'I':
                a, b = nid.get(e.n1, -1), nid.get(e.n2, -1)
                if a >= 0:
                    Sx[a, cols] -= g.c
                if b >= 0:
                    Sx[b, cols] += g.c
        self.G0, self.Sx0, self.Su0 = G, Sx, Su
        for cell, errors in conductance_errors.items():
            tail = math.fsum(errors)
            if tail and math.isfinite(G[cell]):
                if self.G0_tail is None:
                    self.G0_tail = np.zeros_like(G)
                self.G0_tail[cell] = tail
        self.sd_cache = {} if factor_entries is None else factor_entries            # switch / diode states -> cached LU / reduction structure
        # ---- physical unit of every MNA row / column (dimensionally homogeneous reduction):
        # voltage rows = branch equations of V / C / CQ / R = 0 / SW or D with R <= 1 and the
        # voltage-ratio rows of XF windings j > 0; current rows = KCL, the XF ampere-turn row and
        # SW / D rows with R > 1 (g v - i = g ef) or R = inf (i = 0).  Columns: node voltages (V),
        # branch currents (A).  Loops of voltage-defined branches are left null vectors supported on
        # voltage rows (free direction: a loop current); cut-sets of current-defined branches are
        # supported on current rows (free direction: node potentials).
        rowV = np.zeros(dim, dtype=bool)
        for e in els:
            if e.kind in ('V', 'C', 'CQ', 'E') or (e.kind == 'R' and e.val == 0.0):
                rowV[nn + self.br[e.name]] = True
            elif e.kind == 'XF':
                for j in self.br[e.name][1:]:
                    rowV[nn + j] = True
        # signal rows: voltage-type side of the separation (a loop through a signal is found there or, when it
        # mixes row types, by the joint null space of _reduce_struct)
        rowV[nn + nb:] = True
        self.rowV0 = rowV
        self.colV = np.arange(dim) < nn
        # ---- switching elements (SW then D): row templates for the two states
        self.swl = self.sw_el + self.d_el
        nsw, nd, ncq = len(self.sw_el), len(self.d_el), len(self.cq_el)
        self.nsw, self.nd, self.ncq = nsw, nd, ncq
        self.gate_names = sorted(set(e.p['gate'] for e in self.sw_el))
        # bits of the discrete layer (clocks, comparators, logic outputs) after the switch gates
        self.gate_names += [b for b in dict.fromkeys(discrete_bits(decls)) if b not in self.gate_names]
        gidx = {g: i for i, g in enumerate(self.gate_names)}
        self.sw_gate = np.array([gidx[e.p['gate']] for e in self.sw_el], dtype=int)
        ns = len(self.swl)
        self.sw_rows = np.array([nn + self.br[e.name] for e in self.swl], dtype=int)
        self.sw_tpl = np.zeros((ns, 2, dim))
        self.sw_rhs = np.zeros((ns, 2))
        self.sw_rowV = np.zeros((ns, 2), dtype=bool)
        self.sw_def = np.zeros((ns, 2))         # d(rhs of the branch row) / d(forward voltage)
        for j, e in enumerate(self.swl):
            a, b = nid.get(e.n1, -1), nid.get(e.n2, -1)
            c = nn + self.br[e.name]
            for st in (0, 1):
                if e.kind == 'SW' and 'logic' in e.p:
                    R, ef = e.p['ron'], e.p['logic'][st]         # LogicSource: level vol / voh behind rout
                elif e.kind == 'SW':
                    R, ef = (e.p['ron'], 0.0) if st else (e.p['roff'], 0.0)
                else:
                    R, ef = (e.p['ron'], e.p['vf']) if st else (e.p['roff'], 0.0)
                row = self.sw_tpl[j, st]
                if R == INF:
                    row[c] = -1.0
                elif R <= 1.0:
                    if a >= 0:
                        row[a] += 1.0
                    if b >= 0:
                        row[b] -= 1.0
                    row[c] = -R
                    self.sw_rhs[j, st] = ef
                    self.sw_rowV[j, st] = True
                    self.sw_def[j, st] = 1.0
                else:
                    g = 1.0 / R
                    if a >= 0:
                        row[a] += g
                    if b >= 0:
                        row[b] -= g
                    row[c] = -1.0
                    self.sw_rhs[j, st] = g * ef
                    self.sw_def[j, st] = g
        # diode data
        self.d_tau = np.array([e.p['tau'] if e.p['tau'] is not None else 0.0 for e in self.d_el])
        self.d_vf = np.array([e.p['vf'] for e in self.d_el])
        self.d_ron = np.array([e.p['ron'] for e in self.d_el])
        self.d_xq = np.array([xi[e.name] if e.p['tau'] is not None else -1 for e in self.d_el],
                             dtype=int)
        # diodes with a finite r_on > 0: their on-state current is (v_ak - vf) / (r_on + R_th),
        # i.e. near-ideal when r_on is tiny against the terminal voltages (tolerances: _NI_* constants)
        self.d_ni = (self.d_ron > 0.0) & np.isfinite(self.d_ron) if len(self.d_el) else \
            np.zeros(0, dtype=bool)
        # CQ data
        self.cq_x = np.array([xi[e.name] for e in self.cq_el], dtype=int)
        self.cq_rows = np.array([nn + self.br[e.name] for e in self.cq_el], dtype=int)
        self.cq_v = [e.val[:, 0].copy() for e in self.cq_el]
        self.cq_q = [e.val[:, 1].copy() for e in self.cq_el]
        self.cq_C = [np.diff(q) / np.diff(v) for v, q in zip(self.cq_v, self.cq_q)]
        # ---- derivative selector: AB = Dsel @ W + Ddir (+ diode currents of on-diodes with tau)
        Dsel = np.zeros((n, dim))
        for i, e in enumerate(self.x_el):
            kx = self.x_kind[i]
            if kx == 'C':
                Dsel[i, nn + self.br[e.name]] = 1.0 / e.val
            elif kx == 'CQ':
                Dsel[i, nn + self.br[e.name]] = 1.0
            elif kx == 'L' and e.name not in lgroup:
                a, b = nid.get(e.n1, -1), nid.get(e.n2, -1)
                if a >= 0:
                    Dsel[i, a] += 1.0 / e.val
                if b >= 0:
                    Dsel[i, b] -= 1.0 / e.val
        # coupled groups: L x' = Vm w (Vm: the winding voltages over the MNA unknowns); the rows of Dsel are L^-1 Vm,
        # (states, L, Vm) is kept for the analyses that use the group without the inverse (pwlsim.ac)
        self.kgroup_rows = []
        for (kn, lns, Lm) in self.kgroups:
            Li = np.linalg.inv(Lm)
            Vm = np.zeros((len(lns), dim))
            for j, ln in enumerate(lns):
                e = element_by_name[ln]
                a, b = nid.get(e.n1, -1), nid.get(e.n2, -1)
                if a >= 0:
                    Vm[j, a] += 1.0
                if b >= 0:
                    Vm[j, b] -= 1.0
            for j, ln in enumerate(lns):
                Dsel[xi[ln]] = Li[j] @ Vm
            self.kgroup_rows.append(([xi[ln] for ln in lns], Lm, Vm))
        self.Dsel = Dsel
        self.Ddir = np.zeros((n, self.N))      # direct state terms (diode stored charge decay)
        for j, e in enumerate(self.d_el):
            if e.p['tau'] is not None:
                self.Ddir[xi[e.name], xi[e.name]] = -1.0 / e.p['tau']
        for (e, gi, off, g) in self.gen_list:      # w' = S w: an autonomous block of M
            self.Ddir[off:off + g.dim, off:off + g.dim] = g.S()
        # ---- outputs: y = Ysel @ W + Ydir @ z  (every element: .v and .i ; XF: name.wK.v/.i)
        self.out_names = []
        self.out_index = {}
        ysel, ydir = [], []

        def addout(name, sel=None, dirv=None):
            self.out_index[name] = len(self.out_names)
            self.out_names.append(name)
            ysel.append(np.zeros(dim) if sel is None else sel)
            ydir.append(np.zeros(self.N) if dirv is None else dirv)

        def vsel(a, b):
            s = np.zeros(dim)
            if a >= 0:
                s[a] += 1.0
            if b >= 0:
                s[b] -= 1.0
            return s

        def unit(k, size):
            v = np.zeros(size)
            v[k] = 1.0
            return v

        self.el_kind = {}
        for e in els:
            k = e.kind
            # controlled sources: 'V' (E, H) / 'I' (G, F) for the scale estimator and the power balance
            self.el_kind[e.name] = 'V' if (k == 'SW' and 'logic' in e.p) else {'E': 'V', 'G': 'I'}.get(k, k)
            if k == 'K':
                continue
            if k == 'XF':
                for j, (p, q, _) in enumerate(e.val):
                    a, b = nid.get(p, -1), nid.get(q, -1)
                    nm = '%s.w%d' % (e.name, j)
                    addout(nm + '.v', vsel(a, b))
                    addout(nm + '.i', unit(nn + self.br[e.name][j], dim))
                continue
            a, b = nid.get(e.n1, -1), nid.get(e.n2, -1)
            if k == 'V':
                # an ideal voltage source's voltage is its value (input and generator terms), not the node difference
                # computed from the states: in a loop of capacitors through the source the two agree only to the
                # rounding of the loop constraint, and v i would then differ from v times the source's charge
                row = unit(n + ui[e.name], self.N)
                for (e2, gi, off, g) in self.gen_list:
                    if e2 is e:
                        row[off:off + g.dim] += g.c
                addout(e.name + '.v', None, row)
            else:
                addout(e.name + '.v', vsel(a, b))
            if k == 'R':
                if e.val == 0.0:
                    addout(e.name + '.i', unit(nn + self.br[e.name], dim))
                elif e.val == INF:
                    addout(e.name + '.i')
                else:
                    addout(e.name + '.i', vsel(a, b) / e.val)
            elif k in ('V', 'C', 'CQ', 'SW', 'D', 'E', 'G'):
                addout(e.name + '.i', unit(nn + self.br[e.name], dim))
            elif k == 'L':
                addout(e.name + '.i', None, unit(xi[e.name], self.N))
            elif k == 'I':
                row = unit(n + ui[e.name], self.N)
                for (e2, gi, off, g) in self.gen_list:       # time-varying current source
                    if e2 is e:
                        row[off:off + g.dim] += g.c
                addout(e.name + '.i', None, row)
            if k == 'CQ' or (k == 'D' and e.p['tau'] is not None):
                addout(e.name + '.q', None, unit(xi[e.name], self.N))
        for j, nd_ in enumerate(self.nodes):
            addout('v(%s)' % nd_, unit(j, dim))
        # block outputs (signals) and states, after every existing output
        for b in blocks:
            for k in range(b.p['C'].shape[0]):
                nm = '%s.y%d' % (b.name, k)
                addout(nm, unit(self.sig[nm], dim))
            for k in range(b.p['A'].shape[0]):
                addout('%s.x%d' % (b.name, k), None, unit(self.blk_x[b.name] + k, self.N))
        # registers of the sampled blocks: '<block>.x<k>' / '<block>.y<k>' read the held states
        for i in range(self.n_phys, n):
            if self.x_kind[i] == 'H':
                addout(self.x_names[i], None, unit(i, self.N))
        # carriers: a signal output '<name>' = offset (own u column) + c . w (reads states directly, like an
        # inductor current); generator states '<src>.w<k>' readable too
        for e in carriers:
            row = unit(n + ui[e.name], self.N)
            for (e2, gi, off, g) in self.gen_list:
                if e2 is e:
                    row[off:off + g.dim] += g.c
            addout(e.name, None, row)
        for i in range(self.n_phys, n):
            if self.x_kind[i] == 'G':
                addout(self.x_names[i], None, unit(i, self.N))
        self.Ysel = np.array(ysel) if ysel else np.zeros((0, dim))
        self.Ydir = np.array(ydir) if ydir else np.zeros((0, self.N))
        self.n_out = len(self.out_names)
        self.control_rows(els, element_by_name)
        # mode blocks (pwlsim.segments): their modes are the last key positions, after the CQ segments
        self.seg = compile_blocks(self)
        self.nmode = len(self.seg)
        self.moff = nsw + nd + ncq
        self.nkey = self.moff + self.nmode
        # the discrete layer (clock streams, logic nodes, sampled blocks) and the comparators' triggers
        self.discrete = compile_discrete(self, decls) if decls else None
        self.circuit_triggers = circuit_triggers(decls)
        self.swl_vrow = np.array([self.out_index[e.name + '.v'] for e in self.swl], dtype=int)
        self.swl_irow = np.array([self.out_index[e.name + '.i'] for e in self.swl], dtype=int)
        self.d_vrow = self.swl_vrow[nsw:]
        self.d_irow = self.swl_irow[nsw:]
        # energy weights of the states (stored energy ~ 1/2 sum w_i x_i^2): C, L (diagonal of a K
        # matrix), 1/C of the median segment for CQ charges, 0 for diode stored charges
        self.w_diag = np.zeros(n)
        Ls, Cs = [], []
        for i, e in enumerate(self.x_el):
            kx = self.x_kind[i]
            if kx == 'C':
                self.w_diag[i] = e.val
                Cs.append(e.val)
            elif kx == 'CQ':
                c = self.cq_el.index(e)
                cm = float(np.median(self.cq_C[c]))
                self.w_diag[i] = 1.0 / cm
                Cs.append(float(np.max(self.cq_C[c])))
            elif kx == 'L' and e.name not in lgroup:
                self.w_diag[i] = e.val
                Ls.append(e.val)
        for (kn, lns, Lm) in self.kgroups:
            for j, ln in enumerate(lns):
                self.w_diag[xi[ln]] = Lm[j, j]
                Ls.append(Lm[j, j])
        self.L_min = min(Ls) if Ls else 0.0
        self.C_max = max(Cs) if Cs else 0.0
        # default initial state from the element initial conditions
        self.x0_default = np.zeros(n)
        for i, e in enumerate(self.x_el):
            kx = self.x_kind[i]
            if kx == 'C':
                self.x0_default[i] = e.p['v0']
            elif kx == 'CQ':
                c = self.cq_el.index(e)
                self.x0_default[i] = self.cq_q_of_v(c, e.p['v0'])
            elif kx == 'L':
                self.x0_default[i] = e.p['i0']
            elif kx == 'B':
                self.x0_default[i] = e.p['x0'][i - self.blk_x[e.name]]
            elif kx == 'G':
                self.x0_default[i] = 0.0          # anchored at every run start (read-only)
            elif kx == 'H':
                self.x0_default[i] = e.p['r0'][i - self.smp_x[e.name]]
            else:
                self.x0_default[i] = e.p['q0']

    # ---------------------------------------------------------------------- controlled rows
    def control_rows(self, els, element_by_name):
        """Write the controls of E / G sources and the rows of the blocks, once the output map (Ysel, Ydir) exists.
        An expression c^T y + c0 over the outputs y = Ysel w + Ydir z is a row cv = c^T Ysel over the MNA unknowns w
        and a row cd = c^T Ydir over z = [x; u] (+ c0 on the constant input).
          E:  v_p - v_n - cv w = cd z + offset u_E     (branch row of the source, voltage type)
          G:  i_br - cv w = cd z + offset u_G          (current type)
          block output k:  s_k - sum_j D_kj cv_j w = C_k x_b + sum_j D_kj cd_j z
          block state p:   x_p' = sum_j B_pj (cv_j w + cd_j z) + A_p x_b   (rows of Dsel / Ddir)
        Algebraic loops through the direct terms are then part of the configuration's linear system."""
        G, Sx, Su = self.G0, self.Sx0, self.Su0
        n, nn = self.n, self.nn

        def rows(owner, terms, const=0.0):
            coef = np.zeros(self.n_out)
            for nm_, c in terms:
                if nm_ not in self.out_index:
                    raise PWLError('%s: unknown output %r in its control (outputs are <element>.v / <element>.i, '
                                   '<element>.q, v(<node>), <block>.y<k>, <block>.x<k>; e.g. %s ...)'
                                   % (owner, nm_, ', '.join(self.out_names[:6])))
                coef[self.out_index[nm_]] += c
            cv = coef @ self.Ysel
            cd = coef @ self.Ydir
            if const != 0.0:
                cd[n + self.ic] += const
            return cv, cd

        for e in els:
            if e.kind not in ('E', 'G'):
                continue
            r = nn + self.br[e.name]
            cv, cd = rows(e.name, e.p['control'])
            if e.kind == 'G':
                G[r] = 0.0
                G[r, r] = 1.0
                self.rowV0[r] = False
            G[r] -= cv
            if np.any(cd):
                Sx[r] += cd[:n]
                Su[r] += cd[n:]
        for b in self.blocks:
            A, B, C, D = b.p['A'], b.p['B'], b.p['C'], b.p['D']
            ins = [rows('%s input %d' % (b.name, j), t, c0) for j, (t, c0) in enumerate(b.p['inputs'])]
            x0b = self.blk_x[b.name]
            nx = A.shape[0]
            for k in range(C.shape[0]):
                s = self.sig['%s.y%d' % (b.name, k)]
                G[s, s] = 1.0
                for j, (cv, cd) in enumerate(ins):
                    if D[k, j] != 0.0:
                        G[s] -= D[k, j] * cv
                        Sx[s] += D[k, j] * cd[:n]
                        Su[s] += D[k, j] * cd[n:]
                Sx[s, x0b:x0b + nx] += C[k]
            for p in range(nx):
                i = x0b + p
                for j, (cv, cd) in enumerate(ins):
                    if B[p, j] != 0.0:
                        self.Dsel[i] += B[p, j] * cv
                        self.Ddir[i] += B[p, j] * cd
                self.Ddir[i, x0b:x0b + nx] += A[p]

    # ---------------------------------------------------------------------- CQ helpers
    def cq_q_of_v(self, c, v):
        vb, qb, C = self.cq_v[c], self.cq_q[c], self.cq_C[c]
        s = int(np.searchsorted(vb, v, side='right')) - 1
        s = min(max(s, 0), len(vb) - 2)
        return qb[s] + C[s] * (v - vb[s])

    def cq_segment(self, c, q, prev=None, tol=0.0):
        """segment index of CQ number c for charge q (0..K-2, end segments extended).
        Within tol of the boundaries of segment 'prev' that segment is kept."""
        qb = self.cq_q[c]
        K = len(qb)
        if prev is not None:
            lo = qb[prev] if prev > 0 else -INF
            hi = qb[prev + 1] if prev < K - 2 else INF
            if lo - tol <= q <= hi + tol:
                return prev
        s = int(np.searchsorted(qb, q, side='right')) - 1
        return min(max(s, 0), K - 2)

    def cq_energy(self, c, q):
        """stored energy int_0^q v dq of CQ number c (exact for the PWL curve)."""
        vb, qb, C = self.cq_v[c], self.cq_q[c], self.cq_C[c]
        K = len(qb)
        # breakpoints between 0 and q
        pts = [0.0] + [qq for qq in qb[1:-1] if min(0.0, q) < qq < max(0.0, q)] + [q]
        pts = sorted(pts) if q >= 0 else sorted(pts, reverse=True)
        E = 0.0
        for a, b in zip(pts[:-1], pts[1:]):
            mid = 0.5 * (a + b)
            s = min(max(int(np.searchsorted(qb, mid, side='right')) - 1, 0), K - 2)
            va = vb[s] + (a - qb[s]) / C[s]
            vbb = vb[s] + (b - qb[s]) / C[s]
            E += 0.5 * (va + vbb) * (b - a)
        return E

    def row_types(self, key):
        """boolean mask of the voltage-type MNA rows of configuration 'key'"""
        rowV = self.rowV0.copy()
        ns = self.nsw + self.nd
        if ns:
            rowV[self.sw_rows] = self.sw_rowV[np.arange(ns), np.asarray(key[:ns], dtype=int)]
        return rowV

    def metric(self, key):
        """energy metric of the states (stored energy = 1/2 x^T W x locally): C for capacitor
        voltages, 1/C_segment for CQ charges, L (or the K inductance matrix) for inductor
        currents, 1 for diode stored charges.  Returns (W^-1, W^-1/2, W^1/2) as dense matrices."""
        n = self.n
        Wi = np.eye(n)
        for i, e in enumerate(self.x_el):
            k = self.x_kind[i]
            if k == 'C':
                Wi[i, i] = 1.0 / e.val
            elif k == 'CQ':
                c = self.cq_el.index(e)
                Wi[i, i] = self.cq_C[c][key[self.nsw + self.nd + c]]
            elif k == 'L' and e.name not in self.lgroup:
                Wi[i, i] = 1.0 / e.val
            elif k in ('B', 'H', 'G'):
                Wi[i, i] = 0.0          # block, register and generator states are never moved by a projection
        Wih = np.diag(np.sqrt(np.diag(Wi)))
        dW = np.sqrt(np.diag(Wi))
        Wh = np.diag(np.where(dW > 0, 1.0 / np.where(dW > 0, dW, 1.0), 1.0))
        for (kn, lns, Lm) in self.kgroups:
            ix = np.ix_([self.xi[ln] for ln in lns], [self.xi[ln] for ln in lns])
            lam, Q = np.linalg.eigh(Lm)
            Wi[ix] = (Q / lam) @ Q.T
            Wih[ix] = (Q / np.sqrt(lam)) @ Q.T
            Wh[ix] = (Q * np.sqrt(lam)) @ Q.T
        return Wi, Wih, Wh

    def describe_key(self, key):
        nsw, nd = self.nsw, self.nd
        on_sw = [e.name for e, s in zip(self.sw_el, key[:nsw]) if s]
        on_d = [e.name for e, s in zip(self.d_el, key[nsw:nsw + nd]) if s]
        seg = ['%s:%d' % (e.name, s) for e, s in zip(self.cq_el, key[nsw + nd:])]
        txt = 'switches on: %s; diodes on: %s' % (on_sw or '-', on_d or '-')
        if seg:
            txt += '; CQ segments: %s' % ', '.join(seg)
        if self.seg:
            txt += '; modes: %s' % ', '.join(mode_names(self, key))
        return txt


    def run_names(self, triggers):
        """the names a RunState carries (RunState.NAMES): states but those of the time-varying sources, gates, (kind, name) of
        the element of every entry of a configuration key, triggers"""
        states = [name for name, kind in zip(self.x_names, self.x_kind) if kind != 'G']
        elements = tuple((kind, e.name) for kind, members in (('switch', self.sw_el), ('diode', self.d_el),
                                                              ('charge curve', self.cq_el), ('mode', self.seg)) for e in members)
        return states, self.gate_names, elements, [trigger.name for trigger in triggers]

    def source_vector(self, circuit):
        u = np.zeros(self.m)
        for name, k in self.ui.items():
            u[k] = circuit[name].val
        u[self.ic] = 1.0
        return u

    def coefficients(self, expr):
        return linear_coefficients(self.n_out, self.out_index, self.out_names, expr)

    def guard_layout(self):
        """Switch/diode counts, augmented dimensions and the stored-charge breakpoints."""
        return (self.nsw, self.nd, self.ncq, self.n, self.N, self.ic, self.d_xq,
                self.cq_q, self.cq_x, self.d_ni, self.mode_guards if self.seg else None)

    def mode_guards(self, key, M, U):
        """the guard rows of the mode blocks in configuration key (segments.guard_rows)"""
        return guard_rows(self, key, M, U)

    def physical_system(self, key, constrained):
        """Unfactored equations, the blocks of the index reduction (constrained: _reduce_struct), and the flow selectors
        of the network and of the configuration for a physical solve."""
        matrix, sx, su = configuration_matrices(self, key)
        blocks = ()
        if constrained:
            blocks = self.sd_cache.get(tuple(key[:self.nsw + self.nd]), {}).get('struct')
            if blocks is None:
                blocks = _reduce_struct(self, matrix, key)
        return matrix, np.hstack((sx, su)), blocks, flow_rows(self, key), configuration_flow(self, key)

    def observation_inputs(self):
        """Port, stored-energy and device tables of this compiled network generation."""
        ports = self.out_index, self.out_names, self.n_out, self.N, self.n, self.n + self.ic, self.x_names
        energy = self.x_el, self.x_kind, self.w_diag, self.kgroups, self.lgroup, self.xi, self.cq_el, self.cq_energy
        devices = self.swl, self.d_el, self.nsw, self.nd, self.d_xq, self.d_ni, self.el_kind
        return ports, energy, devices

    def event_log_inputs(self):
        return (self.swl, self.cq_el, self.d_el, self.gate_names, self.nsw, self.nd,
                self.swl_vrow, self.swl_irow)

    def phasor_state_inputs(self):
        return self.x0_default, self.x_el, self.x_kind, self.cq_el, self.cq_q_of_v, self.x_names


def output_coefficients(net, expr):
    return net.coefficients(expr)


def stamp_uncertainty(net, G):
    """bound of the error of every entry of G as the pair precise.exact_stamps against the network it stands for: conductance
    sums carry the rounding of their low words, the ratios of transformers and the coefficients of controls that of their
    binary64 value; the incidences (+-1) and the rows of switches and diodes, whose value is the element's, none"""
    bound = np.where(np.abs(G) == 1.0, 0.0, np.abs(G)) * MACHINE_EPSILON
    bound[:net.nn] = 0.0
    bound[:net.nn, :net.nn] = np.abs(G[:net.nn, :net.nn]) * MACHINE_EPSILON ** 2
    bound[net.sw_rows] = 0.0
    return bound


EXCHANGE_GAIN = 0.5     # a redundant row is exchanged where that at least halves what cancels in the solution


def left_to_cancel(solution):
    """per solution (last axis: the states, axis 0: the unknowns read) the largest sum of terms of an unknown but its largest
    one: what can cancel in it"""
    size = np.abs(solution)
    return (size.sum(axis=-1) - size.max(axis=-1, initial=0.0)).max(axis=0, initial=0.0)


def least_cancelling(basis, dropped, states, inverse):
    """(redundant rows, null basis with the identity on them) with which the solution is read from the states with the least
    cancellation: from the rows `dropped`, by exchanges of one row, as long as one brings it below EXCHANGE_GAIN of what it was,
    evaluated again with the row exchanged: what is left at last is rounding, and no exchange lowers that.

    basis: the left null space (pair, one vector per constraint) on the rows of the block; states: the columns of the states in
    these rows, each to a largest entry of 1; inverse: the solution, in the node voltages for a cut-set or the branch currents
    for a loop, per unit in each row (precise.null_spaces).  The current of a dropped equation is the sum of the others of its
    cut-set.  Where it flows through a large resistance, as that of a winding which only 1e10 ohm ties to ground, the voltage
    behind it would be 1e10 ohm times load currents that cancel; dropped at the port of a low impedance, it is read from the
    winding's own current (left_to_cancel)."""
    from .precise import echelon
    block, low = echelon(basis, dropped)
    states = states[:, np.abs(block.T @ states).max(axis=0) > 0.0]
    kept, reached = None, INF
    while True:
        left = block.T @ states
        driven = inverse @ states - inverse[:, dropped] @ left
        cancels = left_to_cancel(driven)
        if not cancels <= EXCHANGE_GAIN * reached:
            return kept
        kept, reached = (dropped, (block, low)), cancels
        found, least = None, EXCHANGE_GAIN * cancels
        for d in range(len(dropped)):
            rows = np.flatnonzero(np.abs(block[:, d]) > PIVOT_TIE_TOLERANCE * np.abs(block[:, d]).max())
            rows = rows[rows != dropped[d]]
            share = block[rows].copy()
            share[:, d] = 0.0
            # what is left of constraint d put in at each of these rows, what that leaves in the others put in at theirs
            moved = inverse[:, dropped[d], None] - (inverse[:, rows] - inverse[:, dropped] @ share.T) / block[rows, d]
            cancelling = left_to_cancel(driven[:, None] + moved[:, :, None] * left[d])
            if cancelling.min(initial=least) < least:
                least = float(cancelling.min())
                found = d, rows[np.flatnonzero(cancelling <= (1.0 + PIVOT_TIE_TOLERANCE) * least)[0]]
        if found is None:
            return kept
        dropped = dropped.copy()
        dropped[found[0]] = found[1]
        block, low = echelon(basis, dropped)


def _reduce_struct(net, G, key):
    """structural part of the index reduction (depends on the MNA matrix G, i.e. on the switch /
    diode states only, not on the CQ segments): per block (loop / cut / mixed) the row indices,
    the left null basis, the free directions, the redundant rows and the low words of the null basis.

    The left null vectors are the combinations of equations that a loop (supported on voltage rows; free direction: the loop
    current) or a cut-set (on current rows; free direction: node potentials) makes redundant, from an elimination on the exact
    stamps (precise.null_spaces).  One block 'mixed' holds all of them where a null vector mixes both row types.  The rows to
    drop are those with the largest shares in the constraints, exchanged for others with which less
    cancels in the solution (least_cancelling; mixed rows have no common unit)."""
    from .precise import echelon, exact_stamps, null_spaces
    dim = G.shape[0]
    voltage, loops = net.row_types(key), ~net.colV
    Y, V, inverse = null_spaces(exact_stamps(net, G), stamp_uncertainty(net, G))

    def within(basis, mask):
        """the vectors of a basis that are zero outside the rows of the mask"""
        return ~np.any(basis[~mask], axis=0)
    loop, cut = within(Y[0], voltage), within(Y[0], ~voltage)
    ring, group = within(V[0], loops), within(V[0], ~loops)
    if np.all(loop | cut) and np.all(ring | group) and loop.sum() == ring.sum():
        parts = [part for part in (('loop', voltage, loop, ring, loops), ('cut', ~voltage, cut, group, ~loops)) if part[2].any()]
    else:
        everything = np.ones(Y[0].shape[1], dtype=bool)
        parts = [('mixed', np.ones(dim, dtype=bool), everything, everything, None)]
    states = net.Sx0.copy()
    states[net.cq_rows, net.cq_x] = 1.0
    states /= np.maximum(np.abs(states).max(axis=0, initial=0.0), 1e-300)
    blocks = []
    for kind, mask, left, right, read in parts:
        rows = np.flatnonzero(mask)
        basis = Y[0][np.ix_(rows, left)], Y[1][np.ix_(rows, left)]
        scale = equilibrate_safe(G[rows])[1][:, None]
        orthonormal = np.linalg.qr(basis[0] / scale)[0]
        dropped = tied_pivots((orthonormal * scale).T)[:basis[0].shape[1]]       # ties by row index, not by round-off
        if read is None:
            block = echelon(basis, dropped)
        else:
            dropped, block = least_cancelling(basis, dropped, states[rows], inverse[np.ix_(read, rows)])
        full = np.zeros((dim, len(dropped)))
        full[rows] = block[0]
        free = V[0][:, right]
        blocks.append([kind, rows, block[0], full, free / np.abs(free).max(axis=0), dropped, block[1]])
    return blocks


def _reduce(net, G, rhs, key, struct=None):
    """index reduction of a singular MNA system.  Every left null vector y of G is a redundant
    combination of equations whose right-hand side y^T (Sx x + Su u) = 0 is an algebraic
    constraint on the states (capacitor / voltage-source loop, inductor / current-source
    cut-set, also through ideal transformers).  The null space is computed separately on the
    voltage-type rows (loops; the free directions are loop currents) and on the current-type
    rows (cut-sets; the free directions are node potentials), so that every constraint and every
    rank test is dimensionally homogeneous (invariant under impedance, time and voltage scaling).
    The redundant equations (_reduce_struct) are replaced by the time
    derivatives of the constraints, (y^T Sx) xdot = (y^T Sx Dsel) w = 0, which determine the free
    directions.  struct: the cached structural part (_reduce_struct of the same G).
    Returns (G', rhs', (Cx, Cu, kinds, replaced rows)) or raises SingularConfigError."""
    n = net.n
    dim = G.shape[0]
    blocks = struct if struct is not None else _reduce_struct(net, G, key)
    Dsel, Ddir = flow_rows(net, key)
    tracking = tracking_states(net, key)
    Gn = G.copy()
    rn = rhs.copy()
    Cxs, Cus, kinds, replaced = [], [], [], []
    for kind, ri, Yb, Y, Vn, dropped, _ in blocks:
        k = Y.shape[1]
        Cx = Y.T @ rhs[:, :n]                         # k x n
        Cu = Y.T @ rhs[:, n:]                         # k x m
        if tracking:
            # the derivative u' of a tracking rate limiter is not a row of the reduced network (segments module)
            big = 1e-9 * np.abs(Cx).max(axis=1)
            hit = [net.x_names[i] for i in tracking if np.any(np.abs(Cx[:, i]) > big)]
            if hit:
                raise SingularConfigError('singular configuration [%s]: a loop or cut-set constraint of the network '
                                          'contains the tracking rate limiter state(s) %s (an E source on a rate '
                                          'limiter output across a capacitor or a voltage source): put a resistance '
                                          'in series' % (net.describe_key(key), hit))
        D = Cx @ Dsel if n else np.zeros((k, dim))
        dmax = np.abs(D).max(axis=1)
        if np.any(dmax == 0):
            _diagnose(net, G, key)
        Dn = D / dmax[:, None]
        # the derivative constraints must determine the free directions: D Vn nonsingular
        # (homogeneous block: loop inverse capacitances / cut-set inverse inductances)
        sv = np.linalg.svd(Dn @ Vn, compute_uv=False)
        if sv.min() <= 1e-12 * max(sv.max(), 1e-300):
            _diagnose(net, G, key)
        # Cx xdot = Cx (Dsel w + Ddir z) = 0: the direct part Cx Ddir z goes to the right-hand
        # side.  It is exactly zero for physical circuits (Ddir has entries only in the columns of diode stored
        # charges, which no constraint contains: Sx has no such column), nonzero when a constraint contains block
        # states (a capacitor across a source controlled by a block)
        CD = Cx @ Ddir if n else np.zeros((k, rn.shape[1]))
        if CHECK_D1C[0] and net.n_phys == n:
            # neutrality assertion of D1 c on circuits without blocks (PWLSIM_CHECK_D1C=1, test runs only)
            CHECK_D1C[1] += 1
            if CD.any():
                raise AssertionError('D1 c neutrality: Cx Ddir != 0 in a circuit without blocks [%s]'
                                     % net.describe_key(key))
        for j, r in enumerate(ri[dropped]):
            Gn[r] = Dn[j]
            if CD[j].any():
                rn[r] = -CD[j] / dmax[j]
            else:
                rn[r] = 0.0
            replaced.append(r)
        Cxs.append(Cx)
        Cus.append(Cu)
        kinds += [kind] * k
    return Gn, rn, (np.vstack(Cxs), np.vstack(Cus), kinds, np.array(replaced, dtype=int))


def _cons_normalize(net, key, Cx, Cu):
    """energy-normalized constraint set.  With the metric W of net.metric() (stored energy
    1/2 x^T W x) and A = Cx W^-1/2 = R^T Q^T (QR of A^T), the constraints Cx x + Cu u = 0 are
    rewritten as C' x + c' u = 0 with C' = R^-T Cx, c' = R^-T Cu, and the W-orthogonal projector
    onto them is x <- x - P (C' x + c' u), P = W^-1/2 Q (C' P = I).  The minimum-W-norm correction
    is the impulsive charge / flux redistribution that conserves charge at the nodes and flux
    in the loops; |C' x + c' u|^2 / 2 is the energy such a jump would dissipate.  Returns
    (C', c', P, indices of the kept rows of Cx)."""
    from scipy.linalg import qr as _qr
    if net.n_phys < net.n:
        # a constraint with no physical state cannot be met by moving physical states: an
        # inconsistent source / block configuration (e.g. a source controlled by a block in parallel with a voltage
        # source).  Same relative rank bound as below.
        mx = np.abs(Cx).max(axis=1) if Cx.size else np.zeros(0)
        mp = np.abs(Cx[:, :net.n_phys]).max(axis=1) if net.n_phys else np.zeros(len(mx))
        bad = np.nonzero(mp <= 1e-13 * mx)[0]
        if bad.size:
            row = Cx[bad[0]]
            names = [net.x_names[i] for i in np.nonzero(np.abs(row) > 1e-9 * np.abs(row).max())[0]]
            raise SingularConfigError('singular configuration [%s]: an algebraic constraint between block states '
                                      '%s and sources only (no capacitor voltage / inductor current in it): a '
                                      'controlled source or block output fixes a quantity another source fixes'
                                      % (net.describe_key(key), names))
    Wi, Wih, Wh = net.metric(key)
    A = Cx @ Wih
    Q, R, piv = _qr(A.T, mode='economic', pivoting=True)
    d = np.abs(np.diag(R))
    r = int(np.sum(d > 1e-13 * max(d.max(), 1e-300))) if d.size else 0
    keep = piv[:r]                       # (dependent rows cannot occur for a basis of the
    Q, R = Q[:, :r], R[:r, :r]           # left null space; kept for robustness)
    Rt_inv = np.linalg.inv(R.T)
    return Rt_inv @ Cx[keep], Rt_inv @ Cu[keep], Wih @ Q, keep


def _diagnose(net, G, key, scaled=False):
    """explain why the MNA matrix of a configuration is singular and raise."""
    dim = G.shape[0]
    msgs = []
    zero_rows = np.where(np.abs(G).max(axis=1) == 0)[0]
    zero_cols = np.where(np.abs(G).max(axis=0) == 0)[0]
    Gs = G
    if len(zero_rows) == 0 and len(zero_cols) == 0 and not scaled:
        Gs, _, _ = equilibrate(G)
    U, s, Vt = np.linalg.svd(Gs)
    smax = s[0] if s[0] > 0 else 1.0
    nul = list(np.where(s <= smax * 1e-13 * dim)[0])
    if not nul:
        nul = [len(s) - 1]
    for k in nul:
        v = Vt[k]
        big = np.where(np.abs(v) > 1e-6 * np.abs(v).max())[0]
        nodes = [net.col_owner[i][1] for i in big if i < net.nn]
        brs = [net.col_owner[i][1] for i in big if i >= net.nn and net.col_owner[i] is not None]
        sigs = [net.col_owner[i][1] for i in big if net.col_owner[i] is not None and net.col_owner[i][0] == 'sig']
        if sigs and len(sigs) == len(brs) and not nodes:
            msgs.append('algebraic loop of block outputs %s with a singular direct feedthrough (I - D around the '
                        'loop is singular)' % sigs)
        elif nodes:
            msgs.append('floating node group %s (no DC path to ground: node potentials undetermined'
                        ', add a resistor to ground)' % nodes)
        elif brs:
            msgs.append('loop of voltage-defined branches without resistance (capacitors / voltage '
                        'sources / zero-resistance switches or diodes / ideal-transformer windings): '
                        '%s -- add series resistance' % brs)
        y = U[:, k]
        bigr = np.where(np.abs(y) > 1e-6 * np.abs(y).max())[0]
        kcl = [net.row_owner[i][1] for i in bigr if i < net.nn]
        bre = [net.row_owner[i][1] for i in bigr if i >= net.nn and net.row_owner[i] is not None]
        if kcl:
            S = set(kcl)
            cut = []
            for e in net.ckt.elements:
                if e.kind in ('L', 'I') or (e.kind in ('SW', 'D') and _branch_open(net, e, key)):
                    if (e.n1 in S) != (e.n2 in S):
                        cut.append(e.name)
            if cut or not nodes:
                msgs.append('cut-set of current-defined elements: KCL of node group %s contains only '
                            'inductor / current-source / open-switch currents %s' % (sorted(S), cut))
        elif bre and not brs:
            msgs.append('linearly dependent branch constraints of %s (voltage-defined loop, possibly '
                        'through an ideal transformer)' % bre)
    for r in zero_rows:
        msgs.append('equation of %s is empty' % (net.row_owner[r],))
    raise SingularConfigError('singular configuration [%s]: %s' % (net.describe_key(key),
                                                                    '; '.join(dict.fromkeys(msgs))))


def _branch_open(net, e, key):
    j = net.swl.index(e)
    R = e.p['ron'] if key[j] else e.p['roff']
    return R == INF


def configuration_matrices(net, key, cq_slopes=None):
    """The MNA rows G w = Sx x + Su u of configuration key: G0, Sx0, Su0 with the branch rows of the switches and
    diodes in their key states and the CQ rows of their key segments (v = q / C_s + offset).  cq_slopes: one
    incremental capacitance per CQ in place of its segment's (the small-signal capacitance at a breakpoint, pwlsim.ac);
    the offsets stay those of the key segments.  Every analysis of a configuration (state space, AC) stamps it here."""
    nsw, nd, ncq = net.nsw, net.nd, net.ncq
    G = net.G0.copy()
    Sx = net.Sx0.copy()
    Su = net.Su0.copy()
    st = np.asarray(key[:nsw + nd], dtype=int)
    if nsw + nd:
        ar = np.arange(nsw + nd)
        G[net.sw_rows] = net.sw_tpl[ar, st]
        Su[net.sw_rows, net.ic] = net.sw_rhs[ar, st]
    for c in range(ncq):
        s = key[nsw + nd + c]
        Cs = net.cq_C[c][s]
        r = net.cq_rows[c]
        Sx[r, net.cq_x[c]] = 1.0 / (Cs if cq_slopes is None else cq_slopes[c])
        Su[r, net.ic] = net.cq_v[c][s] - net.cq_q[c][s] / Cs
    return G, Sx, Su


def configuration_flow(net, key):
    """(Dsel, Ddir) of configuration key, x' = Dsel w + Ddir z: the network's rows with the mode blocks' rows of the
    key (segments.flow_rows; the tracking rate limiters' rows follow from the solved outputs, segments.tracking_rows)
    and the current of every conducting diode with stored charge added to its charge row (dq/dt = i - q / tau)."""
    Dsel, Ddir = flow_rows(net, key)
    on = [j for j in range(net.nd) if net.d_xq[j] >= 0 and key[net.nsw + j]]
    if on:
        Dsel = Dsel.copy()
        for j in on:
            Dsel[net.d_xq[j], net.nn + net.br[net.d_el[j].name]] += 1.0
    return Dsel, Ddir


def solve_configuration(net, key, reduce, lu, structure_for):
    """Stamp and solve the circuit for one discrete configuration and its diode sensitivities."""
    nsw, nd = net.nsw, net.nd
    G, Sx, Su = configuration_matrices(net, key)
    st = np.asarray(key[:nsw + nd], dtype=int)
    rhs = np.hstack([Sx, Su])
    # sensitivity of every diode current to its own forward voltage (extra right-hand sides):
    # maps a diode's voltage tolerance band onto its current band (consistent complementarity
    # decisions at a turn-on: an on-state current (v_ak - vf) / (r_on + R_th))
    Evf = np.zeros((G.shape[0], nd))
    for j in range(nd):
        Evf[net.sw_rows[nsw + j], j] = net.sw_def[nsw + j, st[nsw + j]]
    nrhs = rhs.shape[1]
    factor_key = tuple(int(v) for v in st)
    ent = lu(factor_key, G)
    if ent is not None:
        W, rcond = solve_factored(ent, np.hstack([rhs, Evf]))
    else:
        W, rcond = None, 0.0
    if W is None and (np.any(G[:net.nn, :net.nn]) or
                      any(net.sw_def[j, state] and G[r, r] for j, (state, r) in enumerate(zip(st, net.sw_rows)))):
        # An empty equation or column leaves the system singular in any precision.
        # Only a scalable system can have an inverse to certify.
        _, dr, dc = equilibrate(G)
        if dr is not None:
            from .precise import certified_solve
            W, rcond = certified_solve(net, G, np.hstack([rhs, Evf]), dr, dc)
    cons = None
    if W is None:
        if not reduce:
            _diagnose(net, G, key)
        structure = structure_for(factor_key, net, G, key)
        G, rhs, cons = _reduce(net, G, rhs, key, structure)
        Evf[cons[3]] = 0.0                     # replaced (redundant) equations
        W, rcond = try_solve(G, np.hstack([rhs, Evf]))
        if W is None:
            _diagnose(net, G, key)
    Wvf = W[:, nrhs:]
    W = W[:, :nrhs]
    return W, Wvf, cons, rcond


def normalized_constraints(net, key, cons):
    if cons is not None:
        Cx, Cu, kinds, _ = cons
        cons_x, cons_u, cons_P, keep = _cons_normalize(net, key, Cx, Cu)
        cons_kind = [kinds[i] for i in keep]
        names = []
        for row in cons_x:
            names.append([net.x_names[i] for i in
                          np.nonzero(np.abs(row) > 1e-9 * np.abs(row).max())[0]])
        cons_names = names
    else:
        cons_x = cons_u = cons_P = cons_names = cons_kind = None
    return cons_x, cons_u, cons_P, cons_kind, cons_names


def state_space_rows(net, key, W, Wvf, cons_x, cons_P):
    """Flow, output and threshold-sensitivity rows in compiled element order."""
    nd, n, N, nn = net.nd, net.n, net.N, net.nn
    Dsel, Ddir = configuration_flow(net, key)
    AB = Dsel @ W + Ddir
    if cons_x is not None:
        # Cx xdot = 0 exactly (the solve satisfies it only to ~eps/rcond)
        AB = AB - cons_P @ (cons_x @ AB)
    Y = net.Ysel @ W + net.Ydir
    U = input_rows(net, Y)
    tracking_rows(net, key, AB, U)
    M = np.zeros((N, N))
    M[:n] = AB
    A = AB[:, :n]
    Ydi = Y[net.d_irow] if nd else np.zeros((0, N))
    Ydv = Y[net.d_vrow].copy() if nd else np.zeros((0, N))
    if nd:
        Ydv[:, n + net.ic] -= net.d_vf
    Ydi_abs = np.abs(Ydi)
    Ydv_abs = np.abs(Ydv)
    d_sens = np.abs(np.array([Wvf[nn + net.br[e.name], j] for j, e in enumerate(net.d_el)])) \
        if nd else np.zeros(0)
    return M, A, Y, Ydi, Ydv, Ydi_abs, Ydv_abs, d_sens, U


def impulse_charges(net, elements, key, x_before, x_after):
    """impulsive branch charges of an impulsive jump x_before -> x_after in configuration key: charge
    conservation (KCL in charge form) on the branches that can carry an impulse -- capacitors (dQ = C dv, CQ: dq;
    known), voltage sources (V, E), R = 0, switches / diodes at zero resistance and transformer windings (with their
    ampere-turn balance) -- all other branches carry none (minimum-norm solution where the split between parallel
    impulse paths is not determined).  Returns {diode index: dQ (C), positive = forward} for the conducting diodes with
    r_on = 0."""
    nn = net.nn
    if not net.nd:
        return {}
    on_ideal = [j for j, e in enumerate(net.d_el) if key[net.nsw + j] and e.p['ron'] == 0.0]
    if not on_ideal:
        return {}
    dq = {}
    for i, e in enumerate(net.x_el):
        k = net.x_kind[i]
        dx = float(x_after[i] - x_before[i])
        if k == 'C':
            dq[e.name] = e.val * dx
        elif k == 'CQ':
            dq[e.name] = dx
    unk = []                       # (branch column, element name or None)
    for e in elements:
        if e.kind in ('V', 'E') or (e.kind == 'R' and e.val == 0.0):
            unk.append((net.br[e.name], e.name))
        elif e.kind in ('SW', 'D'):
            j = net.swl.index(e)
            R = e.p['ron'] if key[j] else e.p['roff']
            if R == 0.0:
                unk.append((net.br[e.name], e.name))
        elif e.kind == 'XF':
            for c in net.br[e.name]:
                unk.append((c, None))
    if not unk:
        return {}
    A = net.G0[:nn, nn:]
    rhs = np.zeros(nn)
    for name, q in dq.items():
        rhs -= A[:, net.br[name]] * q
    cols = [c for (c, _) in unk]
    Au = A[:, cols]
    rows = [Au]
    b = [rhs]
    for e in elements:
        if e.kind == 'XF':
            c0 = nn + net.br[e.name][0]
            r = np.zeros(len(cols))
            for k_, c in enumerate(cols):
                if c in net.br[e.name]:
                    r[k_] = net.G0[c0, nn + c]
            rows.append(r[None, :])
            b.append(np.zeros(1))
    Q = np.linalg.lstsq(np.vstack(rows), np.concatenate(b), rcond=None)[0]
    qd = {name: float(Q[k_]) for k_, (c, name) in enumerate(unk) if name is not None}
    return {j: qd.get(net.d_el[j].name, 0.0) for j in on_ideal}


def impulse_fluxes(net, elements, key, x_before, x_after):
    """impulsive voltages (node fluxes, V s) of a jump x_before -> x_after in configuration key: KVL in flux form
    -- every inductor branch carries its flux change (L di, the inductance matrix for a coupled group), every branch
    with a finite voltage (resistors, capacitors, voltage sources, E, switches / diodes at a finite resistance, the
    voltage ratios of transformer windings) none, current-defined branches (current sources, G, open switches /
    diodes) any (minimum-norm node fluxes where they are not determined).  Returns {diode index: forward flux} of the
    non-conducting diodes with r_off = inf (positive = an impulsive forward voltage: the diode would conduct)."""
    nn = net.nn
    if not net.nd:
        return {}
    off_open = [j for j, e in enumerate(net.d_el) if not key[net.nsw + j] and e.p['roff'] == INF]
    if not off_open:
        return {}
    dpsi = {}
    di = {}
    for i, e in enumerate(net.x_el):
        if net.x_kind[i] == 'L':
            di[e.name] = float(x_after[i] - x_before[i])
    if not any(di.values()):
        return {}
    for e in elements:
        if e.kind == 'L' and e.name not in net.lgroup:
            dpsi[e.name] = e.val * di.get(e.name, 0.0)
    for (kn, lns, Lm) in net.kgroups:
        d = np.array([di.get(ln, 0.0) for ln in lns])
        for j, ln in enumerate(lns):
            dpsi[ln] = float(Lm[j] @ d)
    rows, rhs = [], []

    def branch(a, b, value):
        r = np.zeros(nn)
        if a >= 0:
            r[a] += 1.0
        if b >= 0:
            r[b] -= 1.0
        if r.any():
            rows.append(r)
            rhs.append(value)
    for e in elements:
        k = e.kind
        if k in ('K', 'I', 'G'):
            continue
        if k == 'XF':
            for j in range(1, len(e.val)):
                c = nn + net.br[e.name][j]
                rows.append(net.G0[c, :nn].copy())
                rhs.append(0.0)
            continue
        a, b = net.nid.get(e.n1, -1), net.nid.get(e.n2, -1)
        if k == 'L':
            branch(a, b, dpsi.get(e.name, 0.0))
        elif k in ('SW', 'D'):
            j = net.swl.index(e)
            R = e.p['ron'] if key[j] else e.p['roff']
            if R < INF:
                branch(a, b, 0.0)
        elif k == 'R' and e.val == INF:
            continue
        else:
            branch(a, b, 0.0)
    if not rows:
        return {}
    phi = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)[0]
    out = {}
    for j in off_open:
        e = net.d_el[j]
        a, b = net.nid.get(e.n1, -1), net.nid.get(e.n2, -1)
        out[j] = (phi[a] if a >= 0 else 0.0) - (phi[b] if b >= 0 else 0.0)
    return out


def threshold_jump_loss(net, elements, key, x_before, x_after):
    """energy dissipated in the forward voltages of the ideal (r_on = 0) conducting diodes
    by an impulsive start jump x_before -> x_after in configuration key: sum V_F dQ_D, with the impulsive
    branch charges dQ of impulse_charges.  The resistive part |C'x + c'u|^2 / 2 of the jump is reported separately.
    Returns (loss J, {diode: dQ C})."""
    if not net.nd:
        return 0.0, {}
    on_ideal = [(j, e) for j, e in enumerate(net.d_el) if key[net.nsw + j] and e.p['ron'] == 0.0
                and e.p['vf'] != 0.0]
    if not on_ideal:
        return 0.0, {}
    q_all = impulse_charges(net, elements, key, x_before, x_after)
    if not q_all:
        return 0.0, {}
    loss = 0.0
    out = {}
    for j, e in on_ideal:
        q = q_all.get(j, 0.0)
        out[e.name] = q
        loss += e.p['vf'] * q
    return loss, out


reduction_structure = _reduce_struct
CompiledNetwork = _Net


def reduction_blocks(net, G, key):
    """Public: structural part of the index reduction of the MNA matrix G of configuration `key` (G0 with the
    key's switch / diode rows), = _reduce_struct(net, G, key), freshly computed. A new list with one block per
    loop / cut-set group ('loop', 'cut' or 'mixed'): [kind, row indices, left null basis on those rows, the
    same basis on all rows, free directions (columns of the MNA unknowns), positions of the redundant rows among them]."""
    return _reduce_struct(net, G, key)
