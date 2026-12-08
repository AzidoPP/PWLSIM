"""Graph checks for singular networks whose cause is visible in the netlist."""
import math
from collections import defaultdict, deque

from .syntax import TopologyError
from .timing import gate_changes


class NodeGroups:
    """Disjoint sets of nodes used to test electrical connectivity."""

    def __init__(self):
        self.roots = {}

    def root(self, node):
        while self.roots.setdefault(node, node) != node:
            self.roots[node] = self.roots[self.roots[node]]
            node = self.roots[node]
        return node

    def join(self, a, b):
        a, b = self.root(a), self.root(b)
        if a == b:
            return False
        self.roots[a] = b
        return True


def _component(graph, start):
    found = {start}
    pending = [start]
    while pending:
        for neighbor, _ in graph[pending.pop()]:
            if neighbor not in found:
                found.add(neighbor)
                pending.append(neighbor)
    return found


def _path(graph, start, end):
    parents = {start: (None, None)}
    queue = deque([start])
    while end not in parents:
        u = queue.popleft()
        for v, edge in graph[u]:
            if v not in parents:
                parents[v] = (u, edge)
                queue.append(v)
    edges = []
    while end != start:
        end, edge = parents[end]
        edges.append(edge)
    return list(reversed(edges))


def _control_pairs(dev):
    """Node pairs whose voltage an E / G card reads with a nonzero weight."""
    if dev.form == "linear":
        nv = len(dev.nodes) // 2 - 1
        return [pair for pair, g in zip(zip(dev.nodes[2::2], dev.nodes[3::2]), dev.values[1:1 + nv]) if g]
    if dev.form == "laplace":
        m = int(dict(dev.params)["nnum"])
        return [tuple(dev.nodes[2:4])] if any(dev.values[:m]) and len(dev.nodes) > 2 else []
    if dev.form == "integ":
        return [tuple(dev.nodes[2:4])] if dev.values[0] and len(dev.nodes) > 2 else []
    if dev.form == "slew":
        return [tuple(dev.nodes[2:4])] if len(dev.nodes) > 2 else []
    if len(dev.nodes) > 2 and dev.values[0] != 0:
        return [tuple(dev.nodes[2:4])]
    return []


def _sensed(dev):
    """A current-controlled part with a nonzero weight (F / H, or current terms of a linear card)."""
    if dev.form == "linear":
        nv = len(dev.nodes) // 2 - 1
        return any(dev.values[1 + nv:])
    if dev.kind in ("f", "h"):
        if dev.form == "laplace":
            return any(dev.values[:int(dict(dev.params)["nnum"])])
        return dev.values[0] != 0
    return False


def _validate(deck, gates):
    # Windings share flux, not a common-mode reference. Capacitors and inductors
    # do provide dynamic paths even if their DC equivalents would be open or short.
    connected = defaultdict(list)
    returns = defaultdict(list)
    voltage = defaultdict(list)
    roots = NodeGroups()
    owners = {}
    current_edges = []
    terminals = set()
    controls = []

    def link(graph, a, b, name):
        graph[a].append((b, name))
        graph[b].append((a, name))

    for dev in deck.elements:
        for n in dev.nodes:
            owners.setdefault(n, dev.pos)
        if dev.kind == "k":
            continue
        if dev.kind == "a":
            from .discrete import topology
            pairs_, sensing = topology(dev)
            controls.extend(sensing)
            for a, b, defined in pairs_:
                terminals.update((a, b))
                link(connected, a, b, dev.name)
                link(returns, a, b, dev.name)
                if defined:
                    if not roots.join(a, b):
                        edges = [*_path(voltage, a, b), dev.name]
                        raise TopologyError(dev.pos, f"voltage-source loop through {', '.join(edges)} at {a}, {b}")
                    link(voltage, a, b, dev.name)
            continue
        if dev.kind == "xf":
            pairs = zip(dev.nodes[::2], dev.nodes[1::2])
        else:
            pairs = (dev.nodes[:2],)
        if dev.kind in ("e", "g"):
            controls.extend(_control_pairs(dev))
        resistance = None
        if dev.kind == "r":
            resistance = dev.values[0]
        elif dev.kind in ("s", "w", "d"):
            p = dict(dev.params)
            if p["ron"] == p["roff"]:
                resistance = p["ron"]
            elif dev.form == "gate":
                gate = gates.get(dev.refs[0], 0)
                if isinstance(gate, int):
                    resistance = p["ron" if gate else "roff"]
        for a, b in pairs:
            terminals.update((a, b))
            if resistance == math.inf:
                continue
            link(connected, a, b, dev.name)
            if dev.kind in ("i", "f", "g"):
                current_edges.append((a, b, dev))
            else:
                link(returns, a, b, dev.name)
            if (dev.kind == "v" or resistance == 0
                    or (dev.kind in ("e", "h") and not _control_pairs(dev) and not _sensed(dev))):
                if not roots.join(a, b):
                    edges = [*_path(voltage, a, b), dev.name]
                    raise TopologyError(dev.pos, f"voltage-source loop through {', '.join(edges)} at {a}, {b}")
                link(voltage, a, b, dev.name)
    for n in owners:
        if n != "0" and n not in terminals:
            raise TopologyError(owners[n], f"floating control node {n!r} has no current-carrying terminal")
    # An active voltage feedback equation can determine an island's common
    # mode. A current-only cut is provably singular when no such equation
    # observes a voltage across the cut. Purely passive islands have no exception.
    for a, b in controls:
        link(connected, a, b, "")
        link(returns, a, b, "")
    reached = _component(connected, "0")
    for n in owners:
        if n not in reached:
            island = _component(connected, n)
            raise TopologyError(owners[n], f"floating nodes {', '.join(sorted(island))} have no path to ground")
    reached = _component(returns, "0")
    for n in owners:
        if n not in reached:
            island = _component(returns, n)
            cuts = [dev for a, b, dev in current_edges if (a in island) != (b in island)]
            if cuts:
                raise TopologyError(cuts[0].pos, f"current-source cut-set {', '.join(d.name for d in cuts)} "
                                                f"isolates {', '.join(sorted(island))}")


def validate_topology(deck):
    _validate(deck, deck.gates)
    ideal_gates = set()
    for d in deck.elements:
        if d.form != "gate" or isinstance(deck.gates.get(d.refs[0], 0), int):
            continue
        p = dict(d.params)
        if p["ron"] != p["roff"] and (0. in (p["ron"], p["roff"]) or math.inf in (p["ron"], p["roff"])):
            ideal_gates.add(d.refs[0])
    stop = deck.analysis.values[0] if deck.analysis and deck.analysis.kind == "tran" else None
    period = deck.period or stop
    if not ideal_gates or period is None:
        return
    first, changes = gate_changes(deck.gates, period)
    state = first.copy()
    visited = set()
    for t, edges in [(0., first), *changes]:
        if stop is not None and t >= stop:
            break
        state.update(edges)
        key = tuple((g, state[g]) for g in sorted(ideal_gates))
        if key in visited:
            continue
        visited.add(key)
        try:
            _validate(deck, state)
        except TopologyError as exc:
            names = ", ".join(f"{g}={v}" for g, v in key)
            raise TopologyError(exc.pos, f"{exc.message} at t={t:g} s ({names})") from None
