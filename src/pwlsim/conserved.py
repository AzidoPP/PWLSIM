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

This is a structural fact of the circuit (which elements can conduct / short), not a rank decision.  The periodic solvers
receive the graph (engine.py: pwl_engine_set_conservation_graph) and hold the quantities conserved in every configuration,
which every path from the user's initial state keeps, at that state's value, and those conserved along a settled switching
pattern at the value of the iterate (cpp/src/conserved.cpp, HeldQuantities)."""
import numpy as np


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
    registers = net.discrete.circulating() if net.discrete is not None else []
    return dict(nodes=list(net.nodes), ground=ground, charge_edges=charge_edges, capacitors=capacitors,
                flux_edges=flux_edges, registers=registers)
