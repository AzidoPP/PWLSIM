"""Conserved quantities of a switched circuit from its structure .

A periodic steady state of a circuit with a conserved quantity is not unique: the period map keeps c^T x unchanged
(multiplier exactly 1) and every value of c^T x has its own orbit.  The two such quantities a lumped circuit of ideal
elements has are found from the circuit graph, for the set of configurations an orbit visits:

- the charge of a node group that no element can carry current into or out of in any visited configuration: the
  group's boundary consists of capacitors (C, CQ) and of switches / diodes whose resistance is infinite in every
  visited state.  c^T x = sum of the capacitor plate charges on the group's side (C v, or q for CQ).  In an island of
  such groups that is connected to ground by none of these capacitors the charges sum to zero, so one group per island
  (the one with the lowest node index) is left out; groups with no capacitor on their boundary carry no state.
- the flux of a loop made of inductors and of elements that are a short (zero resistance) in every visited
  configuration: KVL around it makes sum +-lambda constant (lambda_k = sum_j L_kj i_j, mutual coupling included).
  One quantity per independent loop of a spanning forest (edge order), loops without an inductor carry no state.

This is a structural fact of the circuit (which elements can conduct / short), not a rank decision.  The solvers hold
the quantities conserved in every configuration (configs None: every switching element in both states), which every
path from the user's initial state keeps, at that state's value (held_quantities; bordered Newton system, periodic.py /
periodic.cpp).  The C++ backend receives the same graph (_cpp_backend.py: pwl_engine_set_conservation_graph) and
applies the same rules (periodic.cpp conserved_quantities).  conserved_quantities(graph, configs, n) with the
configurations of one orbit gives the larger set conserved along that orbit only (not held, see held_quantities)."""
import numpy as np

__all__ = ['conservation_graph', 'conserved_quantities', 'held_quantities']


def conservation_graph(net):
    """The graph data the rules above need, from a compiled network.  Nodes are net.nodes in order, ground is node
    len(net.nodes).  Switching element j (key position, net.swl order) is conductive (charge rule) in state s when
    its resistance in s (s = 1: ron, s = 0: roff) is finite, a short (flux rule) when it is zero; mask bit s."""
    nid = dict(net.nid)
    ground = len(net.nodes)

    def node(name):
        return ground if name == '0' else nid[name]

    swl = list(net.swl)
    charge_edges = []          # (a, b, switch index or -1, mask)
    capacitors = []            # (a, b, state index, coefficient): plate charge on a = +coef x, on b = -coef x
    flux_edges = []            # (a, b, switch index or -1, mask, [(state, coef), ...], element name)
    lrow = {}
    for (kn, lnames, Lm) in net.kgroups:
        for k, ln in enumerate(lnames):
            lrow[ln] = [(net.xi[lj], float(Lm[k][j])) for j, lj in enumerate(lnames)]
    for e in net.ckt.elements:
        kind = e.kind
        if kind == 'K':
            continue
        if kind == 'XF':
            for (a, b, _) in e.val:
                charge_edges.append((node(a), node(b), -1, 3))
            continue
        a, b = node(e.n1), node(e.n2)
        if kind == 'C':
            capacitors.append((a, b, net.xi[e.name], float(e.val)))
        elif kind == 'CQ':
            capacitors.append((a, b, net.xi[e.name], 1.0))
        elif kind in ('SW', 'D') and 'logic' not in e.p:
            j = swl.index(e)
            ron, roff = float(e.p['ron']), float(e.p['roff'])
            cond = (1 if np.isfinite(roff) else 0) | (2 if np.isfinite(ron) else 0)
            short = (1 if roff == 0.0 else 0) | (2 if ron == 0.0 else 0)
            charge_edges.append((a, b, j, cond))
            if short:
                flux_edges.append((a, b, j, short, [], e.name))
        else:                                        # R, V, I, L: carry current in every configuration
            charge_edges.append((a, b, -1, 3))
            if kind == 'L':
                flux_edges.append((a, b, -1, 3, lrow.get(e.name, [(net.xi[e.name], float(e.val))]), e.name))
            elif kind == 'R' and float(e.val) == 0.0:
                flux_edges.append((a, b, -1, 3, [], e.name))
    registers = net.discrete.circulating() if getattr(net, 'discrete', None) is not None else []
    return dict(nodes=list(net.nodes), ground=ground, charge_edges=charge_edges, capacitors=capacitors,
                flux_edges=flux_edges, registers=registers)


class _Union:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, i):
        while self.p[i] != i:
            self.p[i] = self.p[self.p[i]]
            i = self.p[i]
        return i

    def join(self, i, j):
        ri, rj = self.find(i), self.find(j)
        if ri != rj:
            if rj < ri:
                ri, rj = rj, ri
            self.p[rj] = ri                         # the root is the lowest index of the set
            return True
        return False


def _states(configs, j):
    return {0, 1} if configs is None else {int(k[j]) for k in configs}


def conserved_quantities(graph, configs, n):
    """[(label, c)] for the visited configurations `configs` (keys); c is a vector over the n states.  configs None:
    every switching element in both of its states (the quantities conserved in every configuration, whatever path a
    transient takes)."""
    configs = None if configs is None else [tuple(k) for k in configs]
    out = []
    nodes, ground = graph['nodes'], graph['ground']
    # ---- charges of isolated node groups
    u = _Union(ground + 1)
    for (a, b, j, mask) in graph['charge_edges']:
        if j < 0 or any((mask >> s) & 1 for s in _states(configs, j)):
            u.join(a, b)
    groot = u.find(ground)
    roots = sorted({u.find(i) for i in range(ground)} - {groot})
    vec = {r: np.zeros(n) for r in roots}
    isl = _Union(ground + 1)
    for (a, b, x, coef) in graph['capacitors']:
        ra, rb = u.find(a), u.find(b)
        if ra == rb:
            continue
        if ra != groot:
            vec[ra][x] += coef
        if rb != groot:
            vec[rb][x] -= coef
        isl.join(ra, rb)
    first = {}
    for r in roots:                                  # roots are ascending: the first of an island is its lowest
        first.setdefault(isl.find(r), r)
    for r in roots:
        island = isl.find(r)
        if island == isl.find(groot) or first[island] != r:
            if np.any(vec[r]):
                members = [nodes[i] for i in range(ground) if u.find(i) == r]
                out.append(('charge of node group [%s]' % ', '.join(members), vec[r]))
    # ---- fluxes of loops of inductors and shorts
    t = _Union(ground + 1)
    adj = {}
    for k, (a, b, j, mask, row, name) in enumerate(graph['flux_edges']):
        if j >= 0 and not all((mask >> s) & 1 for s in _states(configs, j)):
            continue
        if t.join(a, b):
            adj.setdefault(a, []).append((b, k, 1))
            adj.setdefault(b, []).append((a, k, -1))
            continue
        # loop: edge k from a to b, then the tree path from b back to a
        path = _tree_path(adj, b, a)
        c = np.zeros(n)
        members = [name]
        for (x, coef) in row:
            c[x] += coef
        for (k2, sgn) in path:
            e2 = graph['flux_edges'][k2]
            members.append(e2[5])
            for (x, coef) in e2[4]:
                c[x] += sgn * coef
        if np.any(c):
            out.append(('flux of loop [%s]' % ', '.join(members), c))
    # ---- circulating registers (DiscreteNet.circulating): kept by every configuration
    for label, x in graph.get('registers', ()):
        c = np.zeros(n)
        c[x] = 1.0
        out.append(('register %s' % label, c))
    return out


def _tree_path(adj, src, dst):
    """[(edge, sign)] along the forest from src to dst (sign +1: traversed from its first to its second node)"""
    prev = {src: None}
    queue = [src]
    while queue:
        v = queue.pop(0)
        if v == dst:
            break
        for (w, k, sgn) in adj.get(v, ()):
            if w not in prev:
                prev[w] = (v, k, sgn)
                queue.append(w)
    path = []
    v = dst
    while prev[v] is not None:
        pv, k, sgn = prev[v]
        path.append((k, sgn))
        v = pv
    path.reverse()
    return path



def held_quantities(graph, x, x_user, n, report, at_value=True, keep=None, orbit=None):
    """(C, g) for a Newton step at the orbit start x: the quantities conserved in every configuration (configs None),
    held at the value of the user's initial state, C dx = g = C x_user - C x (at_value False: g = 0, a distance to the
    orbit at fixed values).  report[label] = value held.  keep: filter on c.  None when there is nothing to hold.

    orbit : the configurations of a settled switching pattern (periodic.SettledPattern), or None.  The
    quantities conserved along that pattern only (an ideal switch / diode open over the whole period) are then held
    too, at the iterate's own value (g = 0: the value the settling transient left; labels '... (along the orbit)').
    On a settled pattern the visited set is the solution's; on an unsettled iterate it is not (the diode may conduct
    on the way), which is why they are not held there."""
    if '_fixed' not in graph:
        graph['_fixed'] = conserved_quantities(graph, None, n)
    fixed = graph['_fixed']
    if orbit is None:
        q = [(lab, c, True) for lab, c in fixed]
    else:
        # the orbit's set spans the structural one (fewer conducting / shorting elements: its node groups refine the
        # structural groups, its loops include theirs): hold the orbit's set, a quantity that is also structural (same
        # group / loop) at the user's value, the others at the iterate's value; a structural quantity split into
        # several orbit quantities is held through its parts (equal to the user's value along the transient)
        key = ('_orbit', orbit)
        if key not in graph:
            graph[key] = conserved_quantities(graph, sorted(orbit), n)
        flab = set(lab for lab, _ in fixed)
        q = [(lab if lab in flab else lab + ' (along the orbit)', c, lab in flab) for lab, c in graph[key]]
        for lab, c in fixed:
            if lab not in set(l_ for l_, _, _ in q) and (keep is None or keep(c)):
                report[lab] = float(c @ x_user)              # reported, held through its parts
    if keep is not None:
        q = [qq for qq in q if keep(qq[1])]
    if not q:
        return None
    Cc = np.array([c for _, c, _ in q])
    g = np.zeros(len(q))
    for k, (lab, c, structural) in enumerate(q):
        if structural:
            report[lab] = float(c @ x_user)
            if at_value:
                g[k] = report[lab] - float(c @ x)
        else:
            report[lab] = float(c @ x)
    return Cc, g
