"""Seeded random switched circuits as plain specifications, their exact transformations and their builders.

A specification is a dict: `elements` (list of element dicts in stamp order), `gates` ({gate: [(t_on, t_off)]}), `T`.
Element dicts: kind R / C / L / K / V / I / SW / D with `name`, `nodes` (two node names, ground '0'; K has none) and
the values of that kind.  Every node has a resistive path to ground (a resistor tree is laid first), so no
configuration has a floating node group or an inductor cut-set; voltage sources sit behind a series resistor, current
sources across a resistor.  Initial states are zero (consistent with every capacitor loop).

Transformations with an exact expected effect:
  - `scale_impedance(spec, k)`: R, L, ron, roff x k, C / k, current sources / k -> node voltages unchanged, currents / k;
  - `scale_time(spec, s)`: L, C, T, gate edges x s, source frequencies / s -> every waveform w(t) becomes w(t / s);
  - `relabel(spec, seed)`: node names permuted and renamed, element order shuffled (coupled groups after their
    inductors) -> every element quantity unchanged;
  - `split_sources(spec)`: for a circuit without switches and diodes (linear), two copies with the independent sources
    split into two random parts -> responses add up (superposition, zero initial state).
"""
from __future__ import annotations

import copy
import math

import numpy as np

import pwlsim as P


def _loguni(rng, lo, hi):
    return float(math.exp(rng.uniform(math.log(lo), math.log(hi))))


def generate(seed, n_nodes=None, n_extra=None, switches=True, diodes=True, sources=True, ideal=False, sine=True):
    """a random circuit; ideal=True gives the switches ron = 0 and the diodes ron = 0 (roff stays finite)"""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(3, 7)) if n_nodes is None else n_nodes
    nodes = ['n%d' % k for k in range(1, n + 1)]
    T = _loguni(rng, 1e-6, 1e-4)
    els = []
    cnt = {}

    def name(kind):
        cnt[kind] = cnt.get(kind, 0) + 1
        return '%s%d' % (kind, cnt[kind])

    def pair():
        a, b = rng.choice(['0'] + nodes, size=2, replace=False)
        return [str(a), str(b)]

    # resistor tree to ground (every node has a DC path)
    for k, nd in enumerate(nodes):
        other = '0' if k == 0 else str(rng.choice(['0'] + nodes[:k]))
        els.append(dict(kind='R', name=name('R'), nodes=[nd, other], R=_loguni(rng, 1.0, 1e4)))
    # time constants around T: L / R and R C between 0.03 T and 30 T at R ~ 10 Ohm
    m = int(rng.integers(n, 2 * n + 3)) if n_extra is None else n_extra
    kinds = ['R', 'C', 'L']
    if switches:
        kinds.append('SW')
    if diodes:
        kinds.append('D')
    gates = {}
    for _ in range(m):
        kd = str(rng.choice(kinds))
        nd = pair()
        if kd == 'R':
            els.append(dict(kind='R', name=name('R'), nodes=nd, R=_loguni(rng, 0.1, 1e4)))
        elif kd == 'C':
            els.append(dict(kind='C', name=name('C'), nodes=nd, C=_loguni(rng, 0.003, 3.0) * T / 10.0))
        elif kd == 'L':
            els.append(dict(kind='L', name=name('L'), nodes=nd, L=_loguni(rng, 0.03, 30.0) * T * 10.0))
        elif kd == 'SW':
            g = 'g%d' % (len(gates) + 1)
            a, b = sorted(rng.uniform(0.0, 1.0, 2))
            if b - a < 0.05:
                b = min(a + 0.05, 0.999)
            gates[g] = [(float(a * T), float(b * T))]
            els.append(dict(kind='SW', name=name('S'), nodes=nd, ron=0.0 if ideal else _loguni(rng, 1e-3, 1.0),
                            roff=_loguni(rng, 1e5, 1e7), gate=g))
        else:
            els.append(dict(kind='D', name=name('D'), nodes=nd, vf=float(rng.uniform(0.0, 1.0)),
                            ron=0.0 if ideal else _loguni(rng, 1e-3, 1.0), roff=_loguni(rng, 1e5, 1e7)))
    # coupled pair
    ls = [e for e in els if e['kind'] == 'L']
    if len(ls) >= 2 and rng.uniform() < 0.5:
        a, b = ls[0], ls[1]
        k = float(rng.uniform(0.1, 0.95)) * (1 if rng.uniform() < 0.5 else -1)
        M = k * math.sqrt(a['L'] * b['L'])
        els.append(dict(kind='K', name='K1', nodes=None, lnames=[a['name'], b['name']],
                        Lm=[[a['L'], M], [M, b['L']]]))
    if sources:
        for j in range(int(rng.integers(1, 3))):
            nd = pair()
            mid = 's%d' % (j + 1)
            amp = float(rng.uniform(1.0, 10.0)) * (1 if rng.uniform() < 0.5 else -1)
            law = None
            if sine and rng.uniform() < 0.3:
                law = ('sine', float(rng.uniform(0.5, 3.0)), float(rng.integers(1, 4)) / T,
                       float(rng.uniform(0.0, 360.0)))
            els.append(dict(kind='V', name=name('V'), nodes=[nd[0], mid], dc=amp, law=law))
            els.append(dict(kind='R', name=name('R'), nodes=[mid, nd[1]], R=_loguni(rng, 0.1, 100.0)))
        if rng.uniform() < 0.5:
            nd = pair()
            els.append(dict(kind='I', name=name('I'), nodes=nd, dc=float(rng.uniform(-1.0, 1.0))))
    return dict(elements=els, gates=gates, T=T, seed=seed)


def build(spec):
    c = P.Circuit('rand%s' % spec.get('seed', ''))
    for e in spec['elements']:
        k, nm, nd = e['kind'], e['name'], e['nodes']
        if k == 'R':
            c.R(nm, nd[0], nd[1], e['R'])
        elif k == 'C':
            c.C(nm, nd[0], nd[1], e['C'])
        elif k == 'L':
            c.L(nm, nd[0], nd[1], e['L'])
        elif k == 'K':
            c.K(nm, e['lnames'], e['Lm'])
        elif k in ('V', 'I'):
            val = e['dc']
            if e.get('law'):
                _, a, f, ph = e['law']
                val = P.Sine(a, f, offset=e['dc'], phase=ph)
            getattr(c, k)(nm, nd[0], nd[1], val)
        elif k == 'SW':
            c.SW(nm, nd[0], nd[1], e['ron'], e['roff'], gate=e['gate'])
        elif k == 'D':
            c.D(nm, nd[0], nd[1], e['vf'], e['ron'], e['roff'])
        else:
            raise ValueError(k)
    return c


def simulator(spec, backend, **kw):
    return P.Simulator(build(spec), spec['T'], dict(spec['gates']), backend=backend, **kw)


def scale_impedance(spec, k):
    s = copy.deepcopy(spec)
    for e in s['elements']:
        kd = e['kind']
        if kd == 'R':
            e['R'] *= k
        elif kd == 'L':
            e['L'] *= k
        elif kd == 'C':
            e['C'] /= k
        elif kd == 'K':
            e['Lm'] = [[v * k for v in row] for row in e['Lm']]
        elif kd in ('SW', 'D'):
            e['ron'] *= k
            e['roff'] *= k
        elif kd == 'I':
            e['dc'] /= k
    return s


def scale_time(spec, sc):
    s = copy.deepcopy(spec)
    s['T'] *= sc
    s['gates'] = {g: [(a * sc, b * sc) for a, b in iv] for g, iv in s['gates'].items()}
    for e in s['elements']:
        kd = e['kind']
        if kd == 'L':
            e['L'] *= sc
        elif kd == 'C':
            e['C'] *= sc
        elif kd == 'K':
            e['Lm'] = [[v * sc for v in row] for row in e['Lm']]
        elif kd in ('V', 'I') and e.get('law'):
            t, a, f, ph = e['law']
            e['law'] = (t, a, f / sc, ph)
    return s


def relabel(spec, seed):
    rng = np.random.default_rng(seed)
    s = copy.deepcopy(spec)
    nodes = sorted({n for e in s['elements'] if e['nodes'] for n in e['nodes'] if n != '0'})
    perm = list(rng.permutation(len(nodes)))
    newname = {nd: 'q%02d_%s' % (perm[i], ''.join(rng.choice(list('abcxyz'), 3))) for i, nd in enumerate(nodes)}
    newname['0'] = '0'
    for e in s['elements']:
        if e['nodes']:
            e['nodes'] = [newname[n] for n in e['nodes']]
    plain = [e for e in s['elements'] if e['kind'] != 'K']
    groups = [e for e in s['elements'] if e['kind'] == 'K']
    order = rng.permutation(len(plain))
    s['elements'] = [plain[i] for i in order] + groups
    return s, newname


def split_sources(spec, seed):
    """two specs whose independent sources add up to the original ones"""
    rng = np.random.default_rng(seed)
    a, b = copy.deepcopy(spec), copy.deepcopy(spec)
    for ea, eb in zip(a['elements'], b['elements']):
        if ea['kind'] in ('V', 'I'):
            w = float(rng.uniform(-1.0, 2.0))
            ea['dc'], eb['dc'] = w * ea['dc'], (1.0 - w) * eb['dc']
            if ea.get('law'):
                t, amp, f, ph = ea['law']
                ea['law'] = (t, w * amp, f, ph)
                eb['law'] = (t, (1.0 - w) * amp, f, ph)
    return a, b


def element_names(spec, kinds):
    return [e['name'] for e in spec['elements'] if e['kind'] in kinds]


def is_linear(spec):
    return not any(e['kind'] in ('SW', 'D') for e in spec['elements'])


def ngspice_deck(spec, t_end, maxstep, tr, probes, fname):
    """a SPICE deck of a circuit without diodes: switches as voltage-controlled switches driven by PULSE sources of
    rise time tr; probes: list of (column name, expression) for wrdata"""
    lines = ['* random circuit %s' % spec.get('seed', '')]
    T = spec['T']
    gate_nodes = {}
    for g, iv in spec['gates'].items():
        (a, b), = iv
        nd = 'ctl_%s' % g
        gate_nodes[g] = nd
        lines.append('VG_%s %s 0 PULSE(0 1 %.17g %.17g %.17g %.17g %.17g)' % (g, nd, a, tr, tr, b - a - tr, T))
    for e in spec['elements']:
        k, nm, nd = e['kind'], e['name'], e['nodes']
        if k == 'R':
            lines.append('R_%s %s %s %.17g' % (nm, nd[0], nd[1], e['R']))
        elif k == 'C':
            lines.append('C_%s %s %s %.17g IC=0' % (nm, nd[0], nd[1], e['C']))
        elif k == 'L':
            lines.append('L_%s %s %s %.17g IC=0' % (nm, nd[0], nd[1], e['L']))
        elif k == 'K':
            (l1, m), (_, l2) = e['Lm']
            lines.append('K_%s L_%s L_%s %.17g' % (nm, e['lnames'][0], e['lnames'][1], m / math.sqrt(l1 * l2)))
        elif k in ('V', 'I'):
            if e.get('law'):
                _, a, f, ph = e['law']
                # pwlsim Sine(a, f, offset, phase): offset + a sin(2 pi f t + phase deg), ngspice SIN(VO VA FREQ TD
                # THETA PHASE) the same
                lines.append('%s_%s %s %s SIN(%.17g %.17g %.17g 0 0 %.17g)' % (k, nm, nd[0], nd[1], e['dc'], a, f, ph))
            else:
                lines.append('%s_%s %s %s DC %.17g' % (k, nm, nd[0], nd[1], e['dc']))
        elif k == 'SW':
            lines.append('S_%s %s %s %s 0 sm_%s' % (nm, nd[0], nd[1], gate_nodes[e['gate']], nm))
            lines.append('.model sm_%s sw(vt=0.5 vh=0 ron=%.17g roff=%.17g)' % (nm, e['ron'], e['roff']))
        else:
            raise ValueError('ngspice deck: %s not written' % k)
    lines.append('.options reltol=1e-9 abstol=1e-15 vntol=1e-12 chgtol=1e-18 trtol=1 method=gear maxord=2')
    lines.append('.tran %.17g %.17g 0 %.17g uic' % (maxstep, t_end, maxstep))
    lines.append('.control')
    lines.append('run')
    lines.append('set wr_singlescale')
    lines.append('set wr_vecnames')
    lines.append('option numdgt=17')
    lines.append('wrdata %s %s' % (fname, ' '.join(ex for _, ex in probes)))
    lines.append('quit')
    lines.append('.endc')
    lines.append('.end')
    return '\n'.join(lines) + '\n'
