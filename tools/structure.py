"""Static engine dependency and state-ownership audit. Never imports the library being judged."""
import argparse
import ast
import csv
import hashlib
import json
import os
import tokenize
from importlib.util import resolve_name
from collections import Counter, defaultdict
from pathlib import Path

from ._runtime import HERE, REPO as CLONE, environment
from tests.support.engine import source_of

DEF = (ast.FunctionDef, ast.AsyncFunctionDef)
SCOPE = (*DEF, ast.ClassDef, ast.Lambda)
MUTATORS = set("add append clear discard extend insert pop popitem remove reverse setdefault sort update".split())


def dotted(n):
    if isinstance(n, ast.Name):
        return n.id
    if isinstance(n, ast.Attribute):
        return dotted(n.value) + "." + n.attr
    return ""


def body_nodes(stmts):
    """Nodes belonging to a single lexical body."""
    for n in stmts:
        yield n
        if not isinstance(n, SCOPE):
            yield from body_nodes(ast.iter_child_nodes(n))


def scopes(node, prefix="", cls="", enclosing=()):
    yield node, prefix, cls, enclosing
    for n in body_nodes(node.body):
        if isinstance(n, (*DEF, ast.ClassDef)):
            qual = (prefix + "." if prefix else "") + n.name
            yield from scopes(n, qual, qual if isinstance(n, ast.ClassDef) else cls, enclosing + (node,))


def parameters(fn):
    a = fn.args
    return [v for v in [*a.posonlyargs, *a.args, *a.kwonlyargs, a.vararg, a.kwarg] if v]


def parse(path):
    with tokenize.open(path) as f:
        src = f.read()
    return ast.parse(src, str(path)), len(src.splitlines()), hashlib.sha256(src.encode()).hexdigest()


def resolve_import(n, mod, package, modules):
    """Yield local binding, fully qualified import, graph target."""
    if isinstance(n, ast.Import):
        for a in n.names:
            yield a.asname or a.name.split(".")[0], a.name if a.asname else a.name.split(".")[0], a.name
    elif isinstance(n, ast.ImportFrom):
        parts = mod.split(".") if package else mod.split(".")[:-1]
        if n.level > 1:
            parts = parts[:-(n.level - 1)]
        base = ".".join([*(parts if n.level else []), *([n.module] if n.module else [])])
        for a in n.names:
            full = ".".join(filter(None, (base, a.name)))
            yield a.asname or a.name, full, full if full in modules else base


def bindings(nodes, mod, package, modules):
    return {local: src for n in nodes for local, src, _ in resolve_import(n, mod, package, modules)}


def expanded(n, aliases):
    name = dotted(n)
    head, sep, tail = name.partition(".")
    return aliases.get(head, head) + sep + tail


def str_value(n):
    return n.value if isinstance(n, ast.Constant) and isinstance(n.value, str) else ""


def attr_sites(nodes):
    """Direct, reflected, and in-place operations on attributes."""
    mutations = set()
    for n in nodes:
        if isinstance(n, ast.AugAssign):
            mutations.add(n.target)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in MUTATORS:
            mutations.add(n.func.value)
        if isinstance(n, ast.Subscript) and isinstance(n.ctx, (ast.Store, ast.Del)):
            base = n.value
            while isinstance(base, ast.Subscript):
                base = base.value
            mutations.add(base)
    for n in nodes:
        if isinstance(n, ast.Attribute):
            mode = "RW" if n in mutations else ("R" if isinstance(n.ctx, ast.Load) else "W")
            yield n.value, n.attr, mode, n.lineno
        elif isinstance(n, ast.Call) and dotted(n.func) in {"setattr", "getattr", "delattr", "hasattr"} and len(n.args) >= 2:
            attr = str_value(n.args[1])
            if attr:
                yield n.args[0], attr, "W" if dotted(n.func) in {"setattr", "delattr"} else "R", n.lineno


class Owners:
    """One logical class for an inheritance family, with a declaring module per member."""
    def __init__(self, trees):
        self.types = defaultdict(set)
        self.declared = defaultdict(lambda: defaultdict(set))
        self.written = defaultdict(lambda: defaultdict(set))
        self.groups = {}
        classes = [(mod, n) for mod, t in trees.items() for n in t.body if isinstance(n, ast.ClassDef)]
        bases = {n.name: [dotted(b).split(".")[-1] for b in n.bases] for mod, n in classes}
        # Mixins combined in the facade describe the same receiver as Simulator.
        def ancestors(name):
            if name in self.groups:
                return
            self.groups[name] = "Simulator"
            for b in bases.get(name, []):
                if b in bases:
                    ancestors(b)
        ancestors("Simulator")
        for mod, c in classes:
            cls = self.groups.get(c.name, c.name)
            self.types[c.name].add(mod)
            for n in c.body:
                if isinstance(n, DEF):
                    self.declared[cls][n.name].add(mod)
                    args = parameters(n)
                    if not args:
                        continue
                    for obj, field, mode, line in attr_sites(list(body_nodes(n.body))):
                        if dotted(obj) == args[0].arg and "W" in mode:
                            self.written[cls][field].add(mod)
                            if n.name == "__init__":
                                self.declared[cls][field].add(mod)
                elif isinstance(n, (ast.Assign, ast.AnnAssign)):
                    for target in (n.targets if isinstance(n, ast.Assign) else [n.target]):
                        if isinstance(target, ast.Name):
                            self.declared[cls][target.id].add(mod)
                            if target.id == "__slots__":
                                for value in ast.walk(n.value):
                                    if str_value(value):
                                        self.declared[cls][value.value].add(mod)
        self.by_field = defaultdict(set)
        for cls in self.declared.keys() | self.written.keys():
            for attr in self.declared[cls].keys() | self.written[cls].keys():
                self.by_field[attr].add(cls)

    def owners(self, cls, attr):
        cls = self.groups.get(cls, cls)
        return self.declared[cls].get(attr) or self.written[cls].get(attr) or set()


def receiver(obj, types, aliases, owners):
    if isinstance(obj, ast.Call):
        name = expanded(obj.func, aliases)
        if name.startswith("pwlsim.") and name.split(".")[-1] in owners.types:
            return name.split(".")[-1], "constructor"
    path = dotted(obj)
    if path in types:
        return types[path], "binding"
    tail = path.split(".")[-1].lower()
    hints = {"sim": "Simulator", "_sim": "Simulator", "simulator": "Simulator", "ckt": "Circuit", "_ckt":"Circuit",
             "net": "_Net", "res": "Result", "result": "Result"}
    return hints.get(tail, ""), "receiver spelling"


def typed_names(nodes, ancestors, scope, cls, aliases, owners):
    types = {}
    for fn in (*ancestors, scope):
        if isinstance(fn, DEF):
            args = parameters(fn)
            for a in args:
                ann = (dotted(a.annotation) or str_value(a.annotation)).split(".")[-1]
                if ann in owners.types:
                    types[a.arg] = ann
            if cls and args and args[0].arg in {"self", "cls"}:
                types[args[0].arg] = cls
    for n in nodes:
        if isinstance(n, (ast.Assign, ast.AnnAssign)):
            ts = n.targets if isinstance(n, ast.Assign) else [n.target]
            typ, _ = receiver(n.value, types, aliases, owners)
            if typ:
                for t in ts:
                    if isinstance(t, ast.Name):
                        types[t.id] = typ
    return types


def import_time(body):
    """Expressions evaluated when executing a module, including class bodies and defaults."""
    for n in body:
        yield n
        if isinstance(n, ast.If) and (
                ast.unparse(n.test) in {"__name__ == '__main__'", "TYPE_CHECKING", "typing.TYPE_CHECKING"}
                or isinstance(n.test, ast.Constant) and not n.test.value):
            yield from import_time(n.orelse)
            continue
        if isinstance(n, DEF):
            exprs = [*n.decorator_list, *n.args.defaults, *n.args.kw_defaults, n.returns,
                     *(a.annotation for a in parameters(n))]
        elif isinstance(n, ast.Lambda):
            exprs = n.args.defaults
        else:
            exprs = ast.iter_child_nodes(n)
        yield from import_time(x for x in exprs if x is not None)


def components(graph):
    """Cyclic strongly connected components, independent of path enumeration."""
    def reachable(start):
        seen, todo = set(), [start]
        while todo:
            node = todo.pop()
            if node not in seen:
                seen.add(node)
                todo.extend(graph.get(node, ()))
        return seen
    reach = {m: reachable(m) for m in graph}
    groups = {tuple(sorted(n for n in reach[m] if m in reach.get(n, ()))) for m in graph}
    return sorted(g for g in groups if len(g) > 1 or (g and g[0] in graph[g[0]]))


CONSUMERS = []        # folders of user code audited as outside consumers of the engine (--consumers)


def external_files(lib):
    """Python files next to the engine package (other than pwlsim) and every Python file of the consumer folders"""
    for p in sorted(lib.glob("*.py")):
        if p.stem != "pwlsim":
            yield p, p.name
    for root in CONSUMERS:
        root = Path(root).resolve()
        if not root.is_dir():
            raise FileNotFoundError(root)
        for base, dirs, files in os.walk(root):
            dirs[:] = sorted(d for d in dirs if d.lower() not in {".git", "__pycache__"})
            for name in sorted(files):
                if name.endswith(".py"):
                    p = Path(base) / name
                    yield p, p.relative_to(root.parent).as_posix()


def consumer_uses(tree, file, owners, modules):
    evidence = []
    inherited = {}
    patched = {}
    local_classes = {c.name for c in ast.walk(tree) if isinstance(c, ast.ClassDef) and
                     not any(dotted(b).split(".")[-1] in owners.types for b in c.bases)}
    for scope, qual, cls, parents in scopes(tree):
        nodes = list(body_nodes(scope.body))
        aliases = dict(inherited.get(parents[-1], {})) if parents else {}
        aliases.update(bindings(nodes, "", False, modules))
        for n in nodes:
            if isinstance(n, ast.Assign):
                src = expanded(n.value, aliases)
                if src.endswith(".pwlsim"):
                    src = "pwlsim"
                if src == "pwlsim" or src.startswith("pwlsim."):
                    aliases.update((t.id, src) for t in n.targets if isinstance(t, ast.Name))
            for _, src, _ in resolve_import(n, "", False, modules):
                attr = src.split(".")[-1]
                if src.startswith("pwlsim.") and attr.startswith("_"):
                    evidence.append((file, qual, n.lineno, src.rpartition(".")[0], attr, "import", "explicit"))
        inherited[scope] = aliases
        types = typed_names(nodes, parents, scope, "", aliases, owners)
        local_objects = {t.id for n in nodes if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call)
                         and dotted(n.value.func) in local_classes for t in n.targets if isinstance(t, ast.Name)}
        local_defs = {n.name:n for n in nodes if isinstance(n, DEF)}
        for n in nodes:
            if isinstance(n, ast.Assign) and isinstance(n.value, ast.Name) and n.value.id in local_defs:
                for target in n.targets:
                    if isinstance(target, ast.Attribute):
                        parent = expanded(target.value, aliases)
                        if parent.startswith("pwlsim.") and parent.split(".")[-1] in owners.types:
                            patched[local_defs[n.value.id]] = parent.split(".")[-1]
        for parent in (*parents, scope):
            if parent in patched and parameters(parent):
                types[parameters(parent)[0].arg] = patched[parent]
            if isinstance(parent, ast.ClassDef):
                for base in parent.bases:
                    name = expanded(base, aliases)
                    if name.startswith("pwlsim.") and name.split(".")[-1] in owners.types:
                        types["self"] = name.split(".")[-1]
        for obj, attr, mode, line in attr_sites(nodes):
            if not attr.startswith("_") or dotted(obj) in local_objects:
                continue
            name = expanded(obj, aliases)
            typ, basis = receiver(obj, types, aliases, owners)
            if name == "pwlsim" or name.startswith("pwlsim."):
                evidence.append((file, qual, line, name, attr, mode, "explicit"))
            elif typ:
                field_basis = basis if owners.owners(typ, attr) else basis + " (undeclared member)"
                evidence.append((file, qual, line, typ, attr, mode, field_basis))
            elif (attr in owners.by_field and not attr.startswith("__") and
                  not (cls and dotted(obj) == "self") and not name.startswith(("np.", "sys.", "os."))):
                evidence.append((file, qual, line, dotted(obj), attr, mode, "unresolved candidate"))
    return evidence


HEADERS = {
    "modules": "module layer lines functions mutable_bindings effects sha256",
    "imports": "source target line name relation", "cycles": "component modules",
    "state": "module scope line name evidence", "state_candidates": "module scope line name factory",
    "effects": "module line expression",
    "functions": "module function line lines owned foreign unresolved",
    "attributes": "module function line receiver attribute access owner classification evidence",
    "private": "module function line target name access",
    "outside": "path function line receiver name access evidence", "parse_errors": "path error",
    "outside_names": "name sites evidence proposed_interface",
    "implementation_copies": "path evidence",
    "dynamic_imports": "source function line expression candidate evidence",
    "possible_cycles": "component modules",
}


def inspect(lib, layerfile, out):
    layers = json.loads(layerfile.read_text(encoding="utf-8"))
    pkg = lib / "pwlsim"
    files = sorted(pkg.rglob("*.py")) if (pkg / "__init__.py").exists() else [lib / "pwlsim.py"]
    trees, paths, sizes, hashes = {}, {}, {}, {}
    for path in files:
        parts = path.relative_to(lib).with_suffix("").parts
        mod = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
        trees[mod], sizes[mod], hashes[mod] = parse(path)
        paths[mod] = path
    owners = Owners(trees)
    rows = {name: [] for name in HEADERS}
    graph = {m: set() for m in trees}
    potential = defaultdict(set)
    registry = defaultdict(set)
    dynamic = []
    # Follow literal export tables passed into imported registration functions.
    # The target is a candidate until runtime dispatch selects its key.
    for mod, tree in trees.items():
        aliases = bindings(body_nodes(tree.body), mod, paths[mod].name == "__init__.py", trees)
        for call in import_time(tree.body):
            if not isinstance(call, ast.Call):
                continue
            callee, _, name = expanded(call.func, aliases).rpartition(".")
            if callee not in trees:
                continue
            for arg in call.args:
                if isinstance(arg, ast.Dict):
                    for k, v in zip(arg.keys, arg.values):
                        child = "pwlsim." + str_value(k)
                        if child in trees and isinstance(v, (ast.List, ast.Tuple)) and all(str_value(x) for x in v.elts):
                            registry[callee].add(child)
            fn = next((n for n in trees[callee].body if isinstance(n, DEF) and n.name == name), None)
            if fn is None:
                continue
            actual = dict(zip((a.arg for a in parameters(fn)), call.args))
            for assignment in body_nodes(fn.body):
                if not isinstance(assignment, ast.Assign):
                    continue
                for t in assignment.targets:
                    if not isinstance(t, ast.Attribute) or not isinstance(t.value, ast.Name):
                        continue
                    receiver_arg = actual.get(t.value.id)
                    if not (isinstance(receiver_arg, ast.Subscript) and dotted(receiver_arg.value) == "sys.modules"):
                        continue
                    key = dotted(receiver_arg.slice)
                    owner_mod = str_value(receiver_arg.slice)
                    if key == "__name__":
                        owner_mod = mod
                    elif key == "__package__":
                        owner_mod = mod if paths[mod].name == "__init__.py" else mod.rpartition(".")[0]
                    if owner_mod not in trees:
                        continue
                    via = f"set module.{t.attr} via {callee}.{name}:{assignment.lineno}"
                    rows["effects"].append((owner_mod, call.lineno, via))
                    v = assignment.value
                    if isinstance(v, ast.Name):
                        v = actual.get(v.id, v)
                    if isinstance(v, (ast.Dict, ast.DictComp, ast.List, ast.ListComp, ast.Set, ast.SetComp)):
                        rows["state"].append((owner_mod, "", call.lineno, t.attr, via))
    def layer(mod):
        if mod == "pwlsim":
            return "entry" if len(files) > 1 else "monolith"
        return layers.get(mod.removeprefix("pwlsim."), "unmapped")
    def edge(mod, target, line, name):
        if target not in trees:
            return
        a, b = layer(mod), layer(target)
        relation = "lower"
        if "unmapped" in (a, b):
            relation = "unranked"
        elif target == mod or (a == b and isinstance(a, int)):
            relation = "peer"
        elif b == "entry" or (isinstance(b, int) and (a == "instrument" or (isinstance(a, int) and b > a))):
            relation = "upward"
        graph[mod].add(target)
        rows["imports"].append((mod, target, line, name, relation))
    for mod, tree in trees.items():
        package = paths[mod].name == "__init__.py"
        by_scope = {}
        for scope, qual, cls, parents in scopes(tree):
            nodes = list(body_nodes(scope.body))
            aliases = dict(by_scope.get(parents[-1], {})) if parents else {}
            aliases.update(bindings(nodes, mod, package, trees))
            by_scope[scope] = aliases
            types = typed_names(nodes, parents, scope, cls, aliases, owners)
            args = {a.arg for f in (*parents, scope) if isinstance(f, DEF) for a in parameters(f)}
            roots = set(args)
            for n in nodes:
                if isinstance(n, (ast.Assign, ast.AnnAssign)) and dotted(n.value).split(".")[0] in roots:
                    ts = n.targets if isinstance(n, ast.Assign) else [n.target]
                    roots.update(t.id for t in ts if isinstance(t, ast.Name))
            touches = defaultdict(set)
            for n in nodes:
                for _, src, target in resolve_import(n, mod, package, trees):
                    edge(mod, target, n.lineno, src)
                    member = src.split(".")[-1]
                    if target in trees and target != mod and member.startswith("_"):
                        rows["private"].append((mod, qual, n.lineno, target, member, "import"))
                if isinstance(n, ast.Call) and expanded(n.func, aliases) in {"importlib.import_module", "__import__"} and n.args:
                    dst = str_value(n.args[0])
                    if dst.startswith(".") and len(n.args) > 1:
                        pkgname = str_value(n.args[1]) or (mod if package else mod.rpartition(".")[0])
                        if pkgname:
                            dst = resolve_name(dst, pkgname)
                    if dst:
                        edge(mod, dst, n.lineno, dst)
                    else:
                        dynamic.append((mod, qual, n.lineno, ast.unparse(n)))
                if isinstance(n, ast.Name) and n.id in aliases and isinstance(n.ctx, ast.Load):
                    target, _, name = aliases[n.id].rpartition(".")
                    if target in trees and target != mod and name.startswith("_"):
                        rows["private"].append((mod, qual, n.lineno, target, name, "R"))
            for obj, attr, mode, line in attr_sites(nodes):
                dest = expanded(obj, aliases)
                if dest in trees and dest != mod and attr.startswith("_"):
                    rows["private"].append((mod, qual, line, dest, attr, mode))
                if not isinstance(scope, DEF):
                    continue
                objpath = dotted(obj)
                if objpath.split(".")[0] not in roots and objpath not in types:
                    continue
                typ, basis = receiver(obj, types, aliases, owners)
                candidates = owners.owners(typ, attr) if typ else set()
                if not typ and len(owners.by_field[attr]) == 1:
                    candidates = owners.owners(next(iter(owners.by_field[attr])), attr)
                    basis = "unique member spelling"
                cat = "unresolved"
                if len(candidates) == 1:
                    cat = "owned" if mod in candidates else "foreign"
                owner = ",".join(sorted(candidates))
                touches[cat].add((objpath, attr))
                rows["attributes"].append((mod, qual, line, objpath, attr, mode, owner, cat, basis))
                if cat == "foreign" and attr.startswith("_"):
                    rows["private"].append((mod, qual, line, owner, attr, mode))
            if isinstance(scope, DEF):
                globals_ = {key for node in nodes if isinstance(node, ast.Global) for key in node.names}
                for node in nodes:
                    if isinstance(node, ast.Name) and node.id in globals_ and isinstance(node.ctx, (ast.Store, ast.Del)):
                        rows["state"].append((mod, qual, node.lineno, node.id, "explicit global write"))
                rows["functions"].append((mod, qual, scope.lineno, scope.end_lineno-scope.lineno+1,
                                           *(len(touches[k]) for k in ("owned", "foreign", "unresolved"))))
            if isinstance(scope, (ast.Module, ast.ClassDef)):
                for n in nodes:
                    if isinstance(n, (ast.Assign, ast.AnnAssign)) and n.value:
                        v = n.value
                        if isinstance(v, (ast.Dict, ast.List, ast.Set, ast.DictComp, ast.ListComp, ast.SetComp)) or (
                                isinstance(v, ast.Call) and dotted(v.func).split(".")[-1] in {
                                "dict", "list", "set", "defaultdict", "OrderedDict", "array", "zeros", "ones", "deque", "blas_check"}):
                            targets = n.targets if isinstance(n, ast.Assign) else [n.target]
                            for t in targets:
                                rows["state"].append((mod, qual, n.lineno, ast.unparse(t), ast.unparse(v)[:100]))
                        elif isinstance(v, ast.Call):
                            ts = n.targets if isinstance(n, ast.Assign) else [n.target]
                            for t in ts:
                                rows["state_candidates"].append((mod, qual, n.lineno, ast.unparse(t), ast.unparse(v.func)))
        for n in import_time(tree.body):
            if isinstance(n, ast.Call) or (isinstance(n, (ast.Attribute, ast.Subscript)) and isinstance(n.ctx, (ast.Del, ast.Store))):
                rows["effects"].append((mod, n.lineno, ast.unparse(n)[:180]))
            if isinstance(n, (*DEF, ast.ClassDef)):
                for d in n.decorator_list:
                    rows["effects"].append((mod, d.lineno, "apply decorator " + ast.unparse(d)))
        rows["modules"].append((mod, layer(mod), sizes[mod], *(sum(r[0] == mod for r in rows[k])
                                  for k in ("functions", "state", "effects")), hashes[mod]))
    rows["cycles"] = [(i, ", ".join(g)) for i, g in enumerate(components(graph), 1)]
    for mod, qual, line, expr in dynamic:
        targets = registry[mod]
        for dst in sorted(targets or {""}):
            rows["dynamic_imports"].append((mod, qual, line, expr, dst,
                                            "literal export table" if dst else "unresolved"))
        potential[mod].update(targets)
    possible_cycles = set(components({m: graph[m] | potential[m] for m in graph})) - set(components(graph))
    rows["possible_cycles"] = [(i, ", ".join(g)) for i, g in enumerate(sorted(possible_cycles), 1)]
    scanned = 0
    for path, label in external_files(lib):
        try:
            tree, _, _ = parse(path)
        except (SyntaxError, UnicodeError, OSError) as e:
            rows["parse_errors"].append((label, str(e)))
            continue
        scanned += 1
        classes = {n.name for n in tree.body if isinstance(n, ast.ClassDef)}
        if path.name == "pwlsim.py" and {"Circuit", "Simulator", "Result"} <= classes:
            rows["implementation_copies"].append((label, "engine implementation declares Circuit, Simulator and Result"))
            continue
        if any(p.name == "pwlsim" and (p / "__init__.py").is_file() for p in path.parents):
            rows["implementation_copies"].append((label, "engine package module"))
            continue
        rows["outside"].extend(consumer_uses(tree, label, owners, trees))
    outside_sites = defaultdict(set)
    for r in rows["outside"]:
        outside_sites[r[4]].add((r[0], r[2], r[-1]))
    for name, sites in outside_sites.items():
        evidence = ", ".join(sorted({s[2] for s in sites}))
        proposal = {"__file__": "importlib module spec origin or source manifest",
                    "_alg": "read-only configuration query", "_dyn": "read-only configuration query",
                    "_alg_list": "configuration iterator", "_parse_linear": "public expression parser",
                    "_pivots_tiesafe": "public numerical kernel if callers require pivot indices"}.get(name)
        groups = [
            ({"_El","_add","_els","_byname","_node_names"}, "Circuit.elements, indexed element lookup or public element builders"),
            ({"_algs","_alg_cache","_state_at"}, "read-only result configuration and state sampling API"),
            ({"_compile_gates","_val_t_on"}, "compiled schedule query or caller-owned schedule metadata"),
            ({"_FLOOR","_KTRIG","_NI_THG","_RTOL_G","_RTOL_R","_THETA","_tolg"}, "explicit numerical tolerance settings or diagnostic query"),
            ({"_m1_cache","_m1_limited","_m1_order"}, "driver-owned cache state keyed by simulator"),
            ({"_fourier_eform","_fourier_solve","_coef"}, "Result.fourier or a read-only Fourier diagnostic interface"),
            ({"_settle","_jac_bad","_steady_state_core","_ss_subharmonic","_violations"}, "solver option or diagnostic callback on the public analysis"),
            ({"_scales_vi","_state_scale_vec","__dict__"}, "typed read-only state and scaling diagnostics"),
            ({"__init__"}, "construction through a caller-provided simulator or result factory"),
        ]
        if not proposal:
            proposal = next((desc for keys, desc in groups if name in keys), None)
        if proposal is None:
            proposal = ("review receiver identity" if evidence == "unresolved candidate" else
                        "retain compatibility alias pending a typed public interface review")
        rows["outside_names"].append((name, len(sites), evidence, proposal))
    out.mkdir(parents=True, exist_ok=True)
    for name, header in HEADERS.items():
        with (out / (name + ".csv")).open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(header.split())
            w.writerows(sorted(set(rows[name])))
    counts = Counter({k: len({(r[0], r[1]) for r in rows["imports"] if r[4] == k}) for k in ("upward", "peer")})
    missing = [m for m in trees if layer(m) == "unmapped"]
    private = {(r[3],r[4]) for r in rows["private"]}
    outside = {r[4] for r in rows["outside"] if r[-1] != "unresolved candidate"}
    unresolved = {r[4] for r in rows["outside"] if r[-1] == "unresolved candidate"} - outside
    foreign = Counter()
    for row in rows["functions"]:
        foreign[str(layer(row[0]))] += row[5]
    lines = ["# Engine structure", "", "| Measure | Count |", "|---|---:|"]
    metrics = {"Engine modules": len(trees), "Internal import edges": sum(map(len, graph.values())),
               "Upward edges": counts["upward"], "Same-layer edges": counts["peer"],
               "Cyclic components": len(rows["cycles"]), "Unmapped modules": len(missing),
               "Nonliteral import sites": len(dynamic), "Additional registry candidate edges":
                   sum(len(potential[m]-graph[m]) for m in graph), "Additional possible cyclic components": len(possible_cycles),
               "Mutable bindings (including class scope)": len(rows["state"]),
               "Import-time call/write sites": len(rows["effects"]),
               "Foreign attribute touches": sum(foreign.values()),
               "Cross-module private names (qualified)": len(private), "Outside private names (distinct spellings)": len(outside),
               "Additional unconfirmed outside spellings": len(unresolved),
               "Consumer sources parsed": scanned-len(rows["implementation_copies"]),
               "Implementation copies inventoried separately": len(rows["implementation_copies"]),
               "Outside parse errors": len(rows["parse_errors"])}
    lines += [f"| {k} | {v} |" for k,v in metrics.items()]
    lines += ["", "Foreign attribute touches by charter layer", "", "| Layer | Touches |", "|---|---:|"]
    lines += [f"| {k} | {v} |" for k,v in sorted(foreign.items())]
    lines += ["", "Unmapped modules: " + (", ".join(missing) or "none") + ".",
              "", "Largest functions", "", "| Module | Function | Lines |", "|---|---|---:|"]
    lines += [f"| {r[0]} | {r[1]} | {r[3]} |" for r in sorted(rows["functions"], key=lambda r:-r[3])[:8]]
    lines += ["", "The graph includes local and deferred imports. A cycle is one cyclic strongly connected component. "
              "The package entry can wire all layers. Instrumentation is a common dependency. Same-numbered modules "
              "are peers under the charter's strict lower-layer rule. Unknown layers are reported separately.",
              "", "An attribute touch counts a distinct parameter path and member per function. Methods, class fields, "
              "slots and constructor assignments take precedence over other writers. Facade base classes share the "
              "Simulator receiver. Ambiguous ownership and untyped members stay unresolved. CSV evidence separates "
              "typed bindings from name-based inference. Import-time calls include pure initializers as review sites. "
              "External scanning covers top-level library peers and all Python sources below topo and engine, "
              "excluding spec and report directories. Implementation copies appear in their own table. "
              "Unresolved receiver matches are candidates for manual review."]
    (out/"summary.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print("\n".join(f"{k}: {v}" for k,v in metrics.items()), flush=True)
    return bool(counts["upward"] or counts["peer"] or rows["cycles"] or missing or dynamic or rows["parse_errors"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine", type=Path, default=CLONE, help="source tree of the engine (default: this tree)")
    p.add_argument("--consumers", type=Path, action="append", default=[],
                   help="folder of user code whose uses of engine internals are listed as outside uses (repeatable)")
    p.add_argument("--layers", type=Path, default=HERE/"layers.json")
    p.add_argument("--out", type=Path, default=CLONE/"out/structure")
    opts = p.parse_args()
    environment(CLONE/"tmp")
    CONSUMERS[:] = opts.consumers
    raise SystemExit(inspect(source_of(opts.engine), opts.layers, opts.out))
