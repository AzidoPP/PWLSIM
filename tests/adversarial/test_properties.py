"""Invariants on seeded random switched circuits (randckt.py: R, L, C, a coupled pair, switches on a schedule, diodes,
DC and sine sources; finite ron / roff): the two backends agree, the energy balance closes by an independent
summation, impedance scaling and time scaling map the solution exactly, node renaming and element reordering change
nothing, the linear subset superposes, and a sample of switch-only circuits agrees with ngspice inside ngspice's own
resolution (two step settings).  The gate runs fixed seeds; soak.py runs the long campaign.

usage: python -B -m tests.adversarial.test_properties [test names]"""
from __future__ import annotations

import math
import os
import subprocess
import tempfile

import numpy as np

from . import _harness as H
from . import randckt as RC
from ._harness import BE, OTHER, P, Skip, check, quiet
from tests.support.bars import TOOL_RESOLUTION
from tests.support.outcomes import assert_same_outcome
from pwlx import toolpaths as TP

KNOWN_DEFECTS = {}

SEEDS = (0, 3, 6, 7, 13, 19, 22, 26, 27, 28)
LINEAR_SEEDS = (101, 102, 103, 104)
NGSPICE_SEEDS = (201, 202, 203)
STEADY_SEEDS = (5000, 5002, 5003, 5006, 5007, 5012, 5020, 5021)
NGSPICE = TP.ngspice()


def circuit_scales(spec):
    v = max([abs(e['dc']) + (abs(e['law'][1]) if e.get('law') else 0.0)
             for e in spec['elements'] if e['kind'] == 'V'] + [1.0])
    rs = [e['R'] for e in spec['elements'] if e['kind'] == 'R']
    return v, v / max(min(rs), 1e-3)


def run(spec, be, nper=3, nsamp=50):
    sim = RC.simulator(spec, be)
    r = quiet(sim.transient, nper * spec['T'], nsamp=nsamp)
    names = sim.state_names
    peak = {}
    for nm in names:
        _, y = r.samples(nm)
        peak[nm] = float(np.max(np.abs(y))) if len(y) else 0.0
    return sim, r, dict(zip(names, np.asarray(r.x1, float))), peak


def compare(what, a, b, peak, spec, rtol, factor=None):
    """states a against b (b scaled by factor[name] if given), each against max(its peak, 1e-3 x circuit scale): a
    state that stays near zero is judged at rtol x 1e-3 of the circuit's voltage / current scale (rounding of the
    larger states it is computed from)"""
    vs, is_ = circuit_scales(spec)
    worst = 0.0
    for nm in b:
        fl = 1e-3 * (vs if nm.endswith('.v') else is_)
        s = max(peak.get(nm, 0.0), fl)
        ref = b[nm] * (factor(nm) if factor else 1.0)
        e = abs(a[nm] - ref) / s
        if not e <= rtol:
            raise H.Mismatch('%s, seed %s, %s: %.17g vs %.17g (error %.2e of %.2e)' % (
                what, spec['seed'], nm, a[nm], ref, e, s))
        worst = max(worst, e)
    return worst


def same_outcome(ra, rb, spec, what):
    """two backends' runs of one circuit have the same discrete outcome, with event times within TOOL_RESOLUTION T;
    returns the largest deviation of an event time relative to T"""
    per_span = spec['T'] / (ra.t1 - ra.t0)
    return assert_same_outcome(ra, rb, what, rel=TOOL_RESOLUTION * per_span) / per_span


def backends_agree():
    """transient over 3 T on both backends: states (TOOL_RESOLUTION of their peaks), the discrete outcome and event
    times (TOOL_RESOLUTION T): two computations of one result (tests/support/bars.py)"""
    worst = 0.0
    nev = 0
    for seed in SEEDS:
        spec = RC.generate(seed)
        _, ra, xa, pa = run(spec, BE)
        _, rb, xb, _ = run(spec, OTHER)
        worst = max(worst, compare('backends', xa, xb, pa, spec, TOOL_RESOLUTION))
        worst = max(worst, same_outcome(ra, rb, spec, 'seed %d' % seed))
        nev += len(ra.events)
    return '%d circuits, %d events, worst %.1e' % (len(SEEDS), nev, worst)


def energy_balance():
    """energy delivered by the sources = resistor heat (R x integral of i^2, a separate integral) + switch and diode
    energy + change of the stored energy (1/2 C v^2, 1/2 i' L i from the states), over 3 T"""
    worst = 0.0
    for seed in SEEDS:
        spec = RC.generate(seed)
        sim, r, _, _ = run(spec, BE)
        e_src = sum(-r.energy(e['name']) for e in spec['elements'] if e['kind'] in ('V', 'I'))
        e_r = sum(e['R'] * r.integral_sq(e['name'] + '.i') for e in spec['elements'] if e['kind'] == 'R')
        e_sd = sum(r.energy(e['name']) for e in spec['elements'] if e['kind'] in ('SW', 'D'))

        def stored(x):
            x = dict(zip(sim.state_names, np.asarray(x, float)))
            E = 0.0
            coupled = set()
            for e in spec['elements']:
                if e['kind'] == 'K':
                    iv = np.array([x[n + '.i'] for n in e['lnames']])
                    E += 0.5 * iv @ np.array(e['Lm']) @ iv
                    coupled.update(e['lnames'])
            for e in spec['elements']:
                if e['kind'] == 'C':
                    E += 0.5 * e['C'] * x[e['name'] + '.v'] ** 2
                elif e['kind'] == 'L' and e['name'] not in coupled:
                    E += 0.5 * e['L'] * x[e['name'] + '.i'] ** 2
            return E
        d_e = stored(r.x1) - stored(r.x0)
        scale = max(abs(e_src), e_r, abs(d_e), 1e-30)
        err = abs(e_src - e_r - e_sd - d_e) / scale
        if not err <= 1e-9:
            raise H.Mismatch('seed %d: sources %.6e, R %.6e, SW+D %.6e, stored %.6e: imbalance %.2e'
                             % (seed, e_src, e_r, e_sd, d_e, err))
        worst = max(worst, err)
    return '%d circuits, worst imbalance %.1e' % (len(SEEDS), worst)


def scalings_and_relabelling():
    """impedance x 7.3 (voltages same, currents / 7.3), time x 1e3 and x 1e-3 (the same states at the scaled end),
    node renaming with element reordering (the same states): each against the original run, TOOL_RESOLUTION of the peaks"""
    worst = {'Z': 0.0, 't': 0.0, 'relabel': 0.0}
    for seed in SEEDS:
        spec = RC.generate(seed)
        _, _, x, pk = run(spec, BE)
        k = 7.3
        _, _, xz, _ = run(RC.scale_impedance(spec, k), BE)
        worst['Z'] = max(worst['Z'], compare('impedance x %g' % k, {n: v * (k if n.endswith('.i') else 1.0)
                                                                     for n, v in xz.items()}, x, pk, spec, TOOL_RESOLUTION))
        for s in (1e3, 1e-3):
            _, _, xs, _ = run(RC.scale_time(spec, s), BE)
            worst['t'] = max(worst['t'], compare('time x %g' % s, xs, x, pk, spec, TOOL_RESOLUTION))
        spec2, _ = RC.relabel(spec, seed + 1000)
        _, _, xr, _ = run(spec2, BE)
        worst['relabel'] = max(worst['relabel'], compare('relabel', xr, x, pk, spec, TOOL_RESOLUTION))
    return ', '.join('%s %.1e' % kv for kv in worst.items())


def superposition_linear():
    """circuits without switches and diodes, zero start: the response to the sources equals the sum of the responses
    to two random splits of them (states at the end and the charge of every element current over 3 T)"""
    worst = 0.0
    for seed in LINEAR_SEEDS:
        spec = RC.generate(seed, switches=False, diodes=False)
        assert RC.is_linear(spec)
        a, b = RC.split_sources(spec, seed)
        _, r, x, pk = run(spec, BE)
        _, ra, xa, _ = run(a, BE)
        _, rb, xb, _ = run(b, BE)
        worst = max(worst, compare('superposition', {n: xa[n] + xb[n] for n in x}, x, pk, spec, 1e-9))
        for e in spec['elements']:
            if e['kind'] in ('R', 'C', 'L'):
                q, qa, qb = (rr.integral(e['name'] + '.i') for rr in (r, ra, rb))
                sc = max(abs(q), abs(qa), abs(qb), 1e-12 * circuit_scales(spec)[1] * spec['T'])
                worst = max(worst, check('charge %s seed %d' % (e['name'], seed), [qa + qb], [q], scale=sc, rtol=1e-9))
    return '%d circuits, worst %.1e' % (len(LINEAR_SEEDS), worst)


def steady_states_and_monodromy():
    """periodic steady state of random circuits (no sine sources) on both backends: the starts agree (TOOL_RESOLUTION of the
    state peaks, floored at 1e-3 of the circuit scale), the closure of a transient from the reported start is below
    1e-9, the exact monodromy equals central differences of the period map (1e-5 of the scaled entries)"""
    worst = {'backends': 0.0, 'closure': 0.0, 'monodromy': 0.0}
    for seed in STEADY_SEEDS:
        for k, v in steady_case(seed).items():
            worst[k] = max(worst[k], v)
    return '%d circuits: ' % len(STEADY_SEEDS) + ', '.join('%s %.1e' % kv for kv in worst.items())


def steady_case(seed, backends=(BE, OTHER)):
    """one circuit of steady_states_and_monodromy: {'backends', 'closure', 'monodromy'} errors"""
    worst = {'backends': 0.0, 'closure': 0.0, 'monodromy': 0.0}
    spec = RC.generate(seed, sine=False)
    vs, is_ = circuit_scales(spec)
    xs = {}
    for be in backends:
        sim = RC.simulator(spec, be)
        r = quiet(sim.steady_state, tol=1e-11)
        x0 = np.asarray(r.x0, float)
        _, _, _, pk = run(spec, be, nper=1, nsamp=50)
        sc = np.array([max(pk[n], 1e-3 * (vs if n.endswith('.v') else is_)) for n in sim.state_names])
        tr = sim.transient(spec['T'], x0=r.x0, nsamp=2)
        cl = float(np.max(np.abs(np.asarray(tr.x1) - x0) / sc))
        assert cl <= 1e-9, (seed, be, cl)
        worst['closure'] = max(worst['closure'], cl)
        xs[be] = (x0, sc)
        if be != backends[0]:
            continue
        J = np.asarray(sim.period_map(r.x0)[1], float)
        Jfd = np.zeros_like(J)
        for k in range(len(x0)):
            h = 1e-6 * sc[k]
            xp, xm = x0.copy(), x0.copy()
            xp[k] += h
            xm[k] -= h
            Jfd[:, k] = (np.asarray(sim.transient(spec['T'], x0=xp, nsamp=2).x1)
                         - np.asarray(sim.transient(spec['T'], x0=xm, nsamp=2).x1)) / (2 * h)
        dj = float(np.max(np.abs((J - Jfd) * sc[None, :] / sc[:, None])))
        assert dj <= 1e-5, (seed, dj)
        worst['monodromy'] = max(worst['monodromy'], dj)
    a, b = backends
    d = float(np.max(np.abs(xs[a][0] - xs[b][0]) / xs[a][1]))
    assert d <= TOOL_RESOLUTION, (seed, d)        # two backends' orbits: tests/support/bars.py
    worst['backends'] = d
    return worst


def _ngspice(spec, t_end, maxstep, tr, names):
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, 'o.txt').replace('\\', '/')
        probes = []
        for n in names:
            el, q = n.rsplit('.', 1)
            e = next(e for e in spec['elements'] if e['name'] == el)
            if q == 'v':
                a, b = e['nodes']
                probes.append((n, 'v(%s)' % a if b == '0' else ('-v(%s)' % b if a == '0' else 'v(%s)-v(%s)' % (a, b))))
            else:
                probes.append((n, 'i(L_%s)' % el))
        deck = RC.ngspice_deck(spec, t_end, maxstep, tr, probes, out)
        cir = os.path.join(d, 'c.cir')
        with open(cir, 'w') as f:
            f.write(deck)
        p = subprocess.run([str(NGSPICE), '-b', cir], cwd=d, capture_output=True, text=True, timeout=600)
        if not os.path.exists(out):
            raise RuntimeError('ngspice produced no output: %s' % (p.stdout[-500:] + p.stderr[-500:]))
        data = np.loadtxt(out, skiprows=1)
    data = np.atleast_2d(data)
    return {n: float(data[-1, 1 + k]) for k, n in enumerate(names)}


def ngspice_sample():
    """switch-only random circuits (no diodes) against ngspice (gear-2, reltol 1e-9) at the end of 2 T: the engine
    within 3 x ngspice's own spread over three settings (max step T/1000, T/4000, T/16000 with gate rise T*1e-6,
    T*2.5e-7, T*1e-9) of its finest value, plus 1e-9 of the peak (the spread is not monotone in the step: the
    three-setting range is ngspice's resolution here)"""
    if NGSPICE is None:
        raise Skip(TP.skip_reason('ngspice'))
    worst = []
    for seed in NGSPICE_SEEDS:
        spec = RC.generate(seed, diodes=False, sine=False)
        T = spec['T']
        sim, r, x, pk = run(spec, BE, nper=2)
        names = [n for n in sim.state_names if n.endswith('.v') or n.endswith('.i')]
        runs = [_ngspice(spec, 2 * T, T / m, T * tr, names) for m, tr in ((1000, 1e-6), (4000, 2.5e-7), (16000, 1e-9))]
        fine = runs[-1]
        for n in names:
            spread = max(v[n] for v in runs) - min(v[n] for v in runs)
            band = 3 * spread + 1e-9 * max(pk[n], 1e-9 * circuit_scales(spec)[0])
            if not abs(x[n] - fine[n]) <= band:
                raise H.Mismatch('seed %d %s: engine %.12g, ngspice %s (band %.2e)'
                                 % (seed, n, x[n], ['%.12g' % v[n] for v in runs], band))
            worst.append(abs(x[n] - fine[n]) / max(pk[n], 1e-12))
    return '%d circuits, %d states, largest |engine - ngspice| %.1e of the peak' % (
        len(NGSPICE_SEEDS), len(worst), max(worst))


TESTS = [backends_agree, energy_balance, scalings_and_relabelling, superposition_linear, steady_states_and_monodromy,
         ngspice_sample]

if __name__ == '__main__':
    H.main(TESTS, KNOWN_DEFECTS)
