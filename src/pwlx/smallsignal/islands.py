"""Electrical connectivity for independent simultaneous event groups."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Stamp:
    name: str
    terminals: tuple
    labels: tuple
    fixed_voltage: bool
    current_source: bool
    gate: str | None
    ideal_switch: bool


def _components(groups):
    parent = {}
    def root(item):
        parent.setdefault(item, item)
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item
    for group in groups:
        if group:
            first = root(group[0])
            for item in group[1:]:
                parent[root(item)] = first
    return {item: root(item) for item in parent}


def domains(nodes, fixed_voltage_links, network_links):
    """Dynamic node components after eliminating nodes prescribed by ideal voltage sources."""
    supply = _components([["0"], *fixed_voltage_links])
    fixed = {node for node in nodes if supply.get(node) == supply["0"]}
    links = [[n for n in link if n not in fixed] for link in network_links]
    floating = [n for n in nodes if n not in fixed]
    return fixed, _components([[n] for n in floating]+links)


def action_components(scopes):
    """None denotes a guard with unknown/global dependence, e.g. ideal supply current."""
    if any(scope is None for scope in scopes):
        return [list(range(len(scopes)))]
    owners = {}
    links = [[i] for i in range(len(scopes))]
    for i, scope in enumerate(scopes):
        for item in scope:
            if item in owners:
                links.append([i, owners[item]])
            else:
                owners[item] = i
    roots = _components(links)
    components = {}
    for i in range(len(scopes)):
        components.setdefault(roots[i], []).append(i)
    return list(components.values())


def electrical_actions(parts, coupled, reads, actions, n):
    """Partition actions using stamp terminals, magnetic groups, guards, gates and timers."""
    terminals = {p.name: p.terminals for p in parts}
    links = [p.terminals for p in parts if not p.current_source]
    links.extend([node for name in names for node in terminals[name]] for names in coupled.values())
    nodes = {node for p in parts for node in p.terminals}
    fixed, islands = domains(nodes, [p.terminals for p in parts if p.fixed_voltage], links)
    magnetic = {}
    for group, names in coupled.items():
        scope = {("island", islands[node]) for name in names for node in terminals[name] if node not in fixed}
        scope.add(("magnetic", group))
        for name in names:
            magnetic[name] = scope
    outputs = {f"v({node})": set() if node in fixed else {("island", islands[node])} for node in nodes}
    devices, gates = {}, {}
    for p in parts:
        scope = {("island", islands[node]) for node in p.terminals if node not in fixed}
        scope.update(magnetic.get(p.name, ()))
        scope.add(("device", p.name))
        devices[p.name] = scope
        rail = all(node in fixed for node in p.terminals)
        if p.gate is not None:
            if rail and p.ideal_switch:
                gates[p.gate] = None
            elif gates.get(p.gate, set()) is not None:
                gates.setdefault(p.gate, set()).update(scope)
        for label in p.labels:
            outputs[label+".v"] = outputs[label+".q"] = scope
            outputs[label+".i"] = None if rail and p.fixed_voltage else scope
    scopes = []
    for action in actions:
        observed = [gates.get(g) for g, _ in action.gates]
        for kind, name in action.guards:
            if kind == "trigger":
                observed.extend(outputs.get(label) for label in reads[name])
            else:
                observed.append(devices.get(name))
        if any(part is None for part in observed):
            scopes.append(None)
            continue
        scope = {item for part in observed for item in part}
        scope.update(("timer", n+i) for i, value in enumerate(action.time_x[n:]) if value)
        for timer in action.captures:
            scope.update(("timer", j) for j in range(timer.first, timer.last+1))
        scopes.append(scope)
    return action_components(scopes)
