"""Validate device laws, resolve coupling groups and apply state initial conditions."""
import math
from dataclasses import replace

import pwlsim.validate as V

from .syntax import ElaborationError


def check_device(d):
    """the value rules of one flattened card: the core's rules (pwlsim.validate) for element values, charge curves,
    turns, transfer functions, phasors and initial conditions; the card grammar's own rules for the SPICE source
    arguments.  A refusal is an ElaborationError at the card's position."""
    try:
        _core_rules(d)
    except V.InputError as err:
        raise ElaborationError(d.pos, str(err)) from None
    _source_grammar(d)


def _core_rules(d):
    p, v = dict(d.params), d.values
    if d.ac:
        V.phasor(d.name, *d.ac)
    if "ic" in p:
        V.real(d.name, "IC", p["ic"])
    if d.kind in ("r", "c", "l"):
        V.element_value(d.kind.upper(), d.name, v[0])
    elif d.kind == "xf":
        V.windings_turns(d.name, v)
    elif d.kind == "cq":
        V.charge_curve(d.name, list(zip(v[::2], v[1::2])))
    elif d.form == "laplace":
        m = int(p["nnum"])
        V.transfer_function(d.name, v[:m], v[m:])
    elif d.kind not in ("v", "i"):
        for k, x in enumerate(v):
            V.real(d.name, "value %d" % (k + 1), x)
    else:
        for k, x in enumerate(v):
            V.real(d.name, "argument %d" % (k + 1), x)


def _source_grammar(d):
    p, v = dict(d.params), d.values
    if d.form == "pulse":
        _, _, delay, rise, fall, width, period = v
        if min(delay, rise, fall, width) < 0 or period <= 0 or rise + width + fall > period * (1 + 2e-15):
            raise ElaborationError(d.pos, f"{d.name}: invalid PULSE timing")
    if d.form == "pwl" and any(t < 0 or t <= prev for prev, t in zip((-1., *v[::2]), v[::2])):
        raise ElaborationError(d.pos, f"{d.name}: PWL times must be nonnegative and strictly increasing")
    if d.form == "pwl":
        if not math.isfinite(p.get("td", 0.)) or p.get("td", 0.) < 0:
            raise ElaborationError(d.pos, f"{d.name}: PWL delay TD must be finite and nonnegative")
        # the repeat point is one of the time points before the last (GRAMMAR.md)
        if "r" in p and p["r"] not in v[:-2:2]:
            raise ElaborationError(d.pos, f"{d.name}: PWL repeat R must be one of the time points before the last")
    if d.form == "sin" and (v[2] <= 0 or any(x < 0 for x in v[3:5])):
        raise ElaborationError(d.pos, f"{d.name}: SIN needs positive frequency and nonnegative delay and damping")
    if d.form == "exp":
        _, _, td1, tau1, td2, tau2 = v
        if not (0 <= td1 <= td2 and tau1 > 0 and tau2 > 0):
            raise ElaborationError(d.pos, f"{d.name}: EXP needs 0 <= TD1 <= TD2 and positive time constants")
    if d.form in ("sffm", "am"):
        _, _, fc, x, fm, *rest = v if d.form == "sffm" else (v[0], v[1], v[4], v[2], v[3], *v[5:])
        delay = rest[0] if rest else 0.
        if fm <= 0 or fc <= 0 or delay < 0 or (d.form == "sffm" and x < 0):
            raise ElaborationError(d.pos, f"{d.name}: {d.form.upper()} needs positive frequencies, a nonnegative "
                                          "delay" + (" and modulation index" if d.form == "sffm" else ""))


def coupled(elements):
    if not any(d.kind == "k" for d in elements):
        yield from elements
        return
    import numpy as np
    by_name = {d.name: d for d in elements}
    links, matrices = {}, {}
    for d in elements:
        if d.kind != "k":
            continue
        if len(set(d.refs)) != len(d.refs):
            raise ElaborationError(d.pos, f"{d.name}: repeated winding")
        for name in d.refs:
            if name not in by_name or by_name[name].kind != "l":
                raise ElaborationError(d.pos, f"{d.name}: expected inductor {name!r}")
            if d.form == "matrix":
                if name in matrices:
                    raise ElaborationError(d.pos, f"{d.name}: winding {name!r} already coupled")
                matrices[name] = d.name
            else:
                links.setdefault(name, []).append(d)
    for name in matrices.keys() & links.keys():
        raise ElaborationError(links[name][0].pos, f"winding {name!r} appears in a pair and a K matrix")

    consumed = set()
    for d in elements:
        if d.kind != "k":
            yield d
            continue
        if d.name in consumed:
            continue
        if d.form == "matrix":
            M = np.array(d.values).reshape(len(d.refs), len(d.refs))
        else:
            pending = [d.refs[0]]
            group = set()
            while pending:
                name = pending.pop()
                if name not in group:
                    group.add(name)
                    pending.extend(n for pair in links[name] for n in pair.refs if n not in group)
            # Source order fixes the winding order as well as the position of the K group.
            pairs = [p for p in elements if p.kind == "k" and p.refs[0] in group]
            names = tuple(dict.fromkeys(n for pair in pairs for n in pair.refs))
            idx = {n: i for i, n in enumerate(names)}
            M = np.diag([by_name[n].values[0] for n in names])
            seen = set()
            for pair in pairs:
                a, b = map(idx.__getitem__, pair.refs)
                key = frozenset((a, b))
                if key in seen:
                    raise ElaborationError(pair.pos, f"{pair.name}: duplicate winding pair {pair.refs}")
                seen.add(key)
                k = pair.values[0]
                if abs(k) >= 1:
                    raise ElaborationError(pair.pos, f"{pair.name}: coupling magnitude must be below one")
                l1, l2 = float(M[a, a]), float(M[b, b])
                product = l1 * l2
                scale = (math.sqrt(product) if math.isfinite(product) and product > 0
                         else math.sqrt(l1) * math.sqrt(l2))
                M[a, b] = M[b, a] = k * scale
                consumed.add(pair.name)
            d = replace(d, refs=names, values=tuple(map(float, M.flat)), form="matrix")
        if not np.allclose(M, M.T, rtol=1e-12, atol=0):
            raise ElaborationError(d.pos, f"{d.name}: inductance matrix must be symmetric")
        try:
            np.linalg.cholesky(M)
        except np.linalg.LinAlgError:
            raise ElaborationError(d.pos, f"{d.name}: inductance matrix must be positive definite") from None
        yield d


def initial_conditions(elements, conditions):
    nodes, branches = {}, {}
    by_name = {d.name: d for d in elements}
    caps = {n for d in elements if d.kind in ("c", "cq") for n in d.nodes}
    for pos, kind, name, value in conditions:
        target = nodes if kind == "v" else branches
        if name in target:
            raise ElaborationError(pos, f"duplicate initial condition on {name!r}")
        if not math.isfinite(value):
            raise ElaborationError(pos, "expected finite initial condition")
        if kind == "v":
            if name == "0" and value != 0:
                raise ElaborationError(pos, "ground initial voltage must be zero")
            if name not in caps:
                raise ElaborationError(pos, f"node {name!r} has no capacitor initial voltage")
        else:
            kinds = {"vc": ("c", "cq"), "i": ("l",), "q": ("d",)}[kind]
            if name not in by_name or by_name[name].kind not in kinds:
                raise ElaborationError(pos, f"invalid {kind.upper()} initial-condition target {name!r}")
            if kind == "q" and "tau" not in dict(by_name[name].params):
                raise ElaborationError(pos, f"{name}: recovery charge requires tau")
        target[name] = (pos, value)
    for d in elements:
        vals = dict(d.params)
        assigned = branches.get(d.name)
        if d.kind in ("c", "cq") and any(n in nodes for n in d.nodes):
            a, b = d.nodes
            pos = nodes[a][0] if a in nodes else nodes[b][0]
            if assigned:
                raise ElaborationError(pos, f"conflicting initial conditions on {d.name!r}")
            assigned = (pos, nodes.get(a, (None, 0.))[1] - nodes.get(b, (None, 0.))[1])
        if assigned:
            if "ic" in vals:
                raise ElaborationError(assigned[0], f"conflicting initial conditions on {d.name!r}")
            vals["ic"] = assigned[1]
            d = replace(d, params=tuple(vals.items()))
        yield d
