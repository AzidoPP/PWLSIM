"""Scaling of a circuit description, and runners: the engine and the mpmath reference on the same elements."""
import json
import math
import sys
import time
import traceback
import warnings

import numpy as np

INF = float('inf')


def scale(elements, gates, T, kt=1.0, kv=1.0, ki=1.0):
    """time x kt, volts x kv, amps x ki"""
    kz = kv / ki
    out = []
    for e in elements:
        k = e[0]
        if k == 'R':
            out.append((k, e[1], e[2], e[3], e[4] * kz))
        elif k == 'C':
            out.append((k, e[1], e[2], e[3], e[4] * kt / kz, e[5] * kv))
        elif k == 'L':
            out.append((k, e[1], e[2], e[3], e[4] * kt * kz, e[5] * ki))
        elif k == 'V':
            out.append((k, e[1], e[2], e[3], e[4] * kv))
        elif k == 'SW':
            out.append((k, e[1], e[2], e[3], e[4] * kz, e[5] * kz, e[6]))
        elif k == 'D':
            out.append((k, e[1], e[2], e[3], e[4] * kv, e[5] * kz, e[6] * kz))
    g2 = dict((g, [(a * kt, b * kt) for a, b in iv]) for g, iv in gates.items())
    return out, g2, T * kt


def run_engine(P, elements, gates, T, backend, tol_event=None, t_end=None, nsamp=8, extra=None):
    from .mp_reference import to_pwlsim
    c = to_pwlsim(P, elements)
    kw = {} if tol_event is None else dict(tol_event=tol_event)
    out = dict(backend=backend)
    try:
        sim = P.Simulator(c, T, gates, backend=backend, **kw)
        if extra is not None:
            extra(sim)
        t0 = time.perf_counter()
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter('always')
            r = sim.transient(T if t_end is None else t_end, nsamp=nsamp)
        out['wall'] = time.perf_counter() - t0
        out['warnings'] = [str(w.message)[:200] for w in wl]
        out['events'] = [(float(e['t']), [list(x) for x in e['changes']]) for e in r.events]
        st = {}
        for e in elements:
            if e[0] == 'C':
                st[e[1]] = r.value(e[1] + '.v', 'end')
            elif e[0] == 'L':
                st[e[1]] = r.value(e[1] + '.i', 'end')
        out['state'] = st
        out['charge'] = dict((e[1], r.integral(e[1] + '.i')) for e in elements)
        out['energy'] = dict((e[1], r.energy(e[1])) for e in elements)
        out['stiffness'] = r.info.get('stiffness')
        out['start_jumps'] = r.info.get('start_jumps')
        try:
            out['outer'] = int(sim.cache_stats().get('outer_built', 0))
        except Exception:
            out['outer'] = None
        try:
            b = r.balance()
            out['balance_rel'] = b['rel']
            out['tellegen'] = b['tellegen']
        except Exception as ex:
            out['balance_rel'] = 'ERR %s' % ex
        out['r'] = r
        out['sim'] = sim
    except Exception as ex:
        out['error'] = '%s: %s' % (type(ex).__name__, str(ex)[:600])
        out['tb'] = traceback.format_exc()[-1500:]
    return out


def ref_run(elements, gates, T, t_end=None):
    from . import mp_reference as refnet
    import mpmath as mp
    res = refnet.simulate(elements, T, gates, t_end=t_end)
    return dict(state=dict((k, float(v)) for k, v in res['state'].items()),
                charge=dict((k, float(v)) for k, v in res['charge'].items()),
                energy=dict((k, float(v)) for k, v in res['energy'].items()),
                events=[(float(t), n, s, w) for t, n, s, w in res['events']])


def strip(o):
    return dict((k, v) for k, v in o.items() if k not in ('r', 'sim', 'tb'))


def rel(a, b, scale_=None):
    s = scale_ if scale_ is not None else max(abs(b), 1e-300)
    return abs(a - b) / s
