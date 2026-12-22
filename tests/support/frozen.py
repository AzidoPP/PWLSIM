# -*- coding: utf-8 -*-
"""Plain-data form of circuits used as regression cases (tests/regression/frozen/*.json, tests/core/data/*.json).

Every element of a Circuit in netlist order (kind, name, nodes, value, parameters), the Simulator settings, the gate
schedule, the triggers and the start states, as JSON (floats round-trip exactly).  load_sim() / load_case() rebuild an
identical Circuit / Simulator with the public API (same element order -> same state vector)."""
import copy
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIXDIR = os.path.join(os.path.dirname(HERE), 'regression', 'frozen')

_SIM_KW = ('steps', 'n_osc', 'chunk', 'levels', 'scan', 'tol_event', 'reduce', 'hump')
_SIM_ATTR = ('max_same', 'max_cascade', 'max_events', 'chunk_max', 'bisect_rtol')


def _plain(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    return v


def dump_circuit(ckt):
    out = []
    for e in ckt.elements:
        out.append(dict(kind=e.kind, name=e.name, n1=e.n1, n2=e.n2, val=_plain(e.val), p=_plain(dict(e.p))))
    return dict(title=ckt.title, elements=out)


def load_circuit(d, P):
    ckt = P.Circuit(d.get('title', ''))
    for e in d['elements']:
        k, nm, a, b, v, p = e['kind'], e['name'], e['n1'], e['n2'], e['val'], e['p']
        if k == 'R':
            ckt.R(nm, a, b, v)
        elif k == 'C':
            ckt.C(nm, a, b, v, v0=p.get('v0', 0.0))
        elif k == 'CQ':
            ckt.CQ(nm, a, b, v, v0=p.get('v0', 0.0))
        elif k == 'L':
            ckt.L(nm, a, b, v, i0=p.get('i0', 0.0))
        elif k == 'K':
            ckt.K(nm, p['lnames'], np.array(v, float))
        elif k == 'XF':
            ckt.XF(nm, [tuple(w) for w in v])
        elif k == 'V':
            ckt.V(nm, a, b, v)
        elif k == 'I':
            ckt.I(nm, a, b, v)
        elif k == 'SW':
            ckt.SW(nm, a, b, ron=p['ron'], roff=p['roff'], gate=p['gate'])
        elif k == 'D':
            ckt.D(nm, a, b, vf=p['vf'], ron=p['ron'], roff=p['roff'], tau=p['tau'], q0=p.get('q0', 0.0))
        else:
            raise ValueError('unknown element kind %r' % k)
    return ckt


def dump_gates(gates):
    if gates is None:
        return None
    out = {}
    for g, s in gates.items():
        out[g] = s if np.isscalar(s) else [[float(a), float(b)] for (a, b) in s]
    return out


def load_gates(d):
    if d is None:
        return None
    return {g: (s if not isinstance(s, list) else [tuple(x) for x in s]) for g, s in d.items()}


def dump_sim(sim, **states):
    d = dict(circuit=dump_circuit(sim.ckt), T=float(sim.T), h=float(sim.h_base), gates=dump_gates(sim.gates),
             kw={k: _plain(getattr(sim, k)) for k in _SIM_KW},
             attr={k: _plain(sim.__dict__[k]) for k in _SIM_ATTR if k in sim.__dict__},
             triggers=[dict(name=t.name, expr=_plain(t.expr), gate=t.gate_name, value=int(t.value),
                            direction=int(t.direction), delay=float(t.delay), const=float(t.const_user))
                       for t in sim.triggers],
             states=_plain(states))
    return d


def with_esr(d, cname, r):
    """the fixture with a series resistance r inserted between capacitor cname and its second node"""
    d = copy.deepcopy(d)
    els = d['circuit']['elements']
    e = [x for x in els if x['name'] == cname][0]
    n2 = e['n2']
    e['n2'] = n2 + '_esr'
    els.append(dict(kind='R', name='R' + cname + '_esr', n1=n2 + '_esr', n2=n2, val=r, p={}))
    return d


def load_sim(d, P, ckt=None, **options):
    ckt = load_circuit(d['circuit'], P) if ckt is None else ckt
    kw = dict(d['kw'], **options)
    sim = P.Simulator(ckt, d['T'], load_gates(d['gates']), h=d['h'], **kw)
    for k, v in d.get('attr', {}).items():
        setattr(sim, k, v)
    for t in d.get('triggers', []):
        sim.add_trigger(t['name'], t['expr'], t['gate'], t['value'], direction=t['direction'], delay=t['delay'],
                        const=t['const'])
    return sim


def save(name, d, fixdir=FIXDIR):
    os.makedirs(fixdir, exist_ok=True)
    path = os.path.join(fixdir, name + '.json')
    with open(path, 'w', encoding='utf-8') as fh:
        json.dump(d, fh)
        fh.write("\n")
    return path


def load(name, fixdir=FIXDIR):
    with open(os.path.join(fixdir, name + '.json'), encoding='utf-8') as fh:
        return json.load(fh)


def state(d, name):
    """a stored state: numpy array for vectors, tuple of ints for keys, else as stored"""
    v = d['states'][name]
    if isinstance(v, list) and v and all(isinstance(x, int) for x in v) and name.startswith('key'):
        return tuple(v)
    if isinstance(v, list) and (not v or isinstance(v[0], (int, float))):
        return np.array(v, float)
    return v


def load_case(path, P):
    """a stored case (circuit, gates, start state x0 / key0 / gv0 and scalars) with the Circuit rebuilt:
    dict(ckt=Circuit, gates={gate: [(on, off), ...]}, x0=ndarray, key0=tuple, ...)"""
    with open(path, encoding='utf-8') as fh:
        d = json.load(fh)
    d['ckt'] = load_circuit(d.pop('circuit'), P)
    d['gates'] = load_gates(d['gates'])
    d['x0'] = np.array(d['x0'], float)
    d['key0'] = tuple(d['key0'])
    return d
