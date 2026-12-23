# -*- coding: utf-8 -*-
"""test_near_ideal: near-ideal diodes, start jumps, ConvergenceError attributes and input errors of pwlsim.

Reference values marked "stored" are in test_near_ideal.expected.json (orbits and currents of a reference engine on
the same circuits; numbers only).

N1  near-ideal 3-diode Cockcroft-Walton ladder on the LCC tank (fixture cw3_ron0.001: r_on 1 mOhm = the default
    of Circuit.D, V_F 0): no reverse charge on the orbit; I_o(r_on) for r_on = 0.1 ohm ... 0.1 mOhm is linear in
    r_on (r_on 1 mOhm predicted from 0.1 ohm / 10 mOhm to 1e-7, 0.1 mOhm to 1e-6); r_on 0.1 ohm: I_o = the periodic
    operating point of SIMPLIS on the same circuit within SIMPLIS's measured error bar plus the engine's output
    contract (1e-9 of the current's scale; simplis_mean, check_vs_simplis: against the stored SIMPLIS value
    everywhere, against a live SIMPLIS run where the tool is installed); the stored orbit at r_on 1 mOhm, on which
    D1 conducts 1.2 % of its forward charge in reverse, is off by
    > 2 % and the audit rejects it; ngspice (independent device formulation, PWL B-source diodes) started on the
    r_on 1 mOhm orbit stays on it (I_o of periods 26-30, max step T/16000, within 5e-6).
N2  near-ideal event tolerances: the tightest settings (floor 1e1 eps sum |c z|, knee 1e-7 I_j) agree with the
    defaults (1e2, 1e-5) at r_on 0.1 mOhm to 1e-7.
N4  near-ideal normalised SRC-DCM (V_in 1 V, V_F 1e-3 ... 5e-5 with R_on = V_F / 10): every case solves, g = that of
    the SIMPLIS periodic operating point within SIMPLIS's error bar plus the engine's output contract (as N1).

The SIMPLIS values of N1 / N4 (value, error bar, its measured change and print allowance) are stored in
test_near_ideal.expected.json under "simplis" with the SIMPLIS version and the command line and settings of the runs,
so these checks run on every platform; where SIMPLIS is installed the live run is checked as well (the engine
against it, and the live value against the stored one within the two bars).  `--store-simplis` writes the live
values as the stored ones.
N5  PRC tank (ideal series L, shunt C), FB rectifier of V_F = 0 / r_on 1 mOhm diodes with C_j 0.1 / 1 / 10 pF into a
    voltage sink; ngspice started on the engine orbit (12 periods, max step T/16000): no silent error (deviation
    > 1e-6 => the audit fails), deviation below 3e-5; the stored orbits (1 / 10 pF; none at 0.1 pF) are farther
    from ngspice (2.2e-5 / 1.2e-4) than this engine's. At 1 pF D1 turns off with a clean complementarity audit.
    With the ordinary arming band the audit detects the reverse charge carried by D1.
N3  circuits without near-ideal diodes, fixtures fb_tank_jump, lcc_tau_f188k, doubler_jump_0p4171, dcx_warm, cw3_ron10
    and the Greinacher half-bridge workload (cold start and a V_in step): the orbit closes under a one-period
    transient, and the stored orbit is the same orbit (one Newton step of the period map from it lands on this one).
A1  ConvergenceError attributes engine_errors / last_engine_error / subharmonic at every raise site: class
    defaults (also StructureError); homotopy 'failed too' (attributes of both attempts, chained to the continuation's
    error); a failed continuation; a failed autonomous solve.
A2  period-k diagnosis of steady_state_autonomous on a synchronous hysteretic buck whose switching node drives a
    ringing sense tank (section trigger 'sec' = the sense voltage falling through -2 V, twice per period with the
    same gates / pending actions / suppressed triggers): ConvergenceError.subharmonic = 2 with the hint nper=2;
    steady_state_autonomous('sec', nper=2) = the period-1 orbit at the 'on' section (period, load power); a section
    trigger that fires at both edges (alternating structure): StructureError.subharmonic = 2, its nper=2 orbit =
    the same orbit.
A3  InputError (a PWLError): wrong x0 length / nper = 0 / unknown trigger are raised at once by
    steady_state(homotopy=), continuation() and steady_state_autonomous.
J1  start jumps of the ordinary start projection: ideal clamp (C1 = 2 nF to ground and C2 = 1 nF to a 10 V source at
    node a, V_F 0.7 V, r_on 0, L = 10 uH carrying 1 A, start v_a = -5 V): reported in info['start_jumps'] with the
    resistive energy (C1 + C2) 4.3^2 / 2 and warned; start_jump_energy adds the diode threshold loss
    V_F dQ = 0.7 V x 12.9 nC; their sum = the dissipation of the regularised relaxation (r_on 1e-7 ohm, 10 ps window,
    minus V_F i_L t of the inductor current); an ideal switch closed at t = 0 between 2 nF at 10.01 V and 1 nF at
    10 V: C1 C2 / (C1 + C2) dV^2 / 2; a consistent start: nothing reported, clamp / release instants and end state
    = closed form.
J2  start jumps at warm starts (fixtures prc_vin_warm, lcc_warm, dcx_warm: V_in stepped, so the C_oss loop with the
    input source is broken, and body diodes with r_on = 0 jump): the reported resistive and V_F dQ energies = energy
    conservation over the jump (impulsive charges by KCL from the states before and after it); the total of
    info['start_jump_energy'] = the r_on -> 0 limit of the dissipation of the relaxation with the jumped body diodes
    regularised (r_on 1e-6 / 1e-7 ohm, 1 ps window, Richardson extrapolation in r_on; the regularised circuit's own
    start jump of the C_oss loop counted), and its V_F dQ part = V_F x the relaxation charge.
S1  sim.stats has drift_max / near_ideal before the first event.
Run: python -B -m tests.regression.run_each tests.regression.test_near_ideal   (~1-2 min without SIMPLIS, a few
minutes more with it: 4 POP runs per SIMPLIS reference; ngspice / SIMPLIS parts skipped without the tool)"""
import copy
import json
import math
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import warnings

for _k in ('MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(_k, '1')
import numpy as np  # noqa: E402

from tests.support import util as U  # noqa: E402
import pwlsim as P  # noqa: E402
from tests.support import frozen as FX  # noqa: E402
from tests.support import internals  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SPICE_DIR = os.path.join(os.path.dirname(U.SPICE_DIR), 'near_ideal')
NGSPICE = U.NGSPICE     # Path or None (pwlx.toolpaths)

with open(os.path.join(HERE, 'test_near_ideal.expected.json'), encoding='utf-8') as _f:
    REF = json.load(_f)


def as_tuple(x):
    return tuple(as_tuple(y) for y in x) if isinstance(x, list) else x


def quiet(f, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return f(*a, **k)


def cw3_ladder(PM, ron):
    d = copy.deepcopy(FX.load('cw3_ron0.001'))
    for e in d['circuit']['elements']:
        if e['kind'] == 'D' and not e['name'].endswith('.bd'):
            e['p']['ron'] = ron
    return d, FX.load_sim(d, PM)


# ------------------------------------------------------------------ ngspice cross-check (exporter:
# PWL diodes as B-sources i = pwl(v_ak), gate-driven switches as SW with 1 ps PULSE gates,
# K by coupling factors; the engine state as UIC initial conditions)
def sp(name):
    return name.replace('.', '_').replace(':', '_')


def to_ngspice(d, x0, names, nper, path, tmax_div=16000, r_ideal=1e-6, reltol=1e-6, sink='Vo', vmax=1e5, vfwd=1e3):
    T = d['T']
    xs = dict(zip(names, x0))
    lines = ['* test_near_ideal: %s' % d.get('source', '')[:100]]
    models, gates = [], set()
    for e in d['circuit']['elements']:
        k, nm, a, b, v, p = e['kind'], e['name'], e['n1'], e['n2'], e['val'], e['p']
        if k == 'R':
            lines.append('R%s %s %s %.17g' % (sp(nm), a, b, v) if v > 0 else 'V%s %s %s DC 0' % (sp(nm), a, b))
        elif k == 'C':
            lines.append('C%s %s %s %.17g IC=%.17g' % (sp(nm), a, b, v, xs.get(nm + '.v', 0.0)))
        elif k == 'L':
            lines.append('L%s %s %s %.17g IC=%.17g' % (sp(nm), a, b, v, xs.get(nm + '.i', 0.0)))
        elif k == 'K':
            Lm = np.array(v, float)
            ln = p['lnames']
            for i in range(len(ln)):
                for j in range(i + 1, len(ln)):
                    lines.append('K%s_%d_%d L%s L%s %.17g' % (sp(nm), i, j, sp(ln[i]), sp(ln[j]),
                                                            Lm[i, j] / math.sqrt(Lm[i, i] * Lm[j, j])))
        elif k == 'V':
            lines.append('V%s %s %s DC %.17g' % (sp(nm), a, b, v))
        elif k == 'XF':
            # ideal transformer: winding k > 0 an E source of winding 0's voltage x n_k / n_0 behind a 0-V current
            # sensor, winding 0 an F source carrying -sum n_k / n_0 i_k (ampere-turn balance)
            (a0, b0, n0), rest = v[0], v[1:]
            for j, (ak, bk, nk) in enumerate(rest, 1):
                x = '%s_x%d' % (sp(nm), j)
                lines.append('E%s_%d %s %s %s %s %.17g' % (sp(nm), j, ak, x, a0, b0, nk / n0))
                lines.append('V%s_sen%d %s %s DC 0' % (sp(nm), j, x, bk))
                lines.append('F%s_%d %s %s V%s_sen%d %.17g' % (sp(nm), j, a0, b0, sp(nm), j, -nk / n0))
        elif k == 'SW':
            mn = 'SWM_%s' % sp(nm)
            lines.append('S%s %s %s G_%s 0 %s' % (sp(nm), a, b, p['gate'], mn))
            models.append('.model %s SW(Ron=%.17g Roff=%.17g Vt=0.5 Vh=0)' % (mn, p['ron'], p['roff']))
            gates.add(p['gate'])
        elif k == 'D':
            ron = p['ron'] if p['ron'] > 0 else r_ideal
            roff, vf = p['roff'], p['vf']
            pts = (-vmax, -vmax / roff, vf, vf / roff, vf + vfwd, vfwd / ron + vf / roff)
            lines.append('B%s %s %s I = pwl(v(%s,%s), %s)' % (sp(nm), a, b, a, b, ', '.join('%.17g' % q for q in pts)))
        else:
            raise ValueError('element kind %s not supported by the exporter' % k)
    tr = 1e-12
    for g in sorted(gates):
        srcs = []
        for (a_, b_) in d['gates'].get(g, []):
            w = b_ - a_
            a_ = a_ - math.floor(a_ / T) * T
            td = a_ - tr / 2
            if td < 0:
                td += T
            srcs.append('PULSE(0 1 %.17g %.3g %.3g %.17g %.17g)' % (td, tr, tr, w - tr, T))
            t_off_prev = td + tr / 2 - T + w
            if t_off_prev > tr:
                srcs.append('PWL(0 1 %.17g 1 %.17g 0)' % (t_off_prev - tr / 2, t_off_prev + tr / 2))
        nodes = ['G_%s' % g] + ['G_%s_%d' % (g, i) for i in range(1, len(srcs))] + ['0']
        for i, s_ in enumerate(srcs):
            lines.append('VG_%s_%d %s %s %s' % (g, i, nodes[i], nodes[i + 1], s_))
    lines += sorted(set(models))
    lines.append('.options reltol=%g abstol=1e-12 vntol=1e-9 chgtol=1e-20 method=gear itl4=500' % reltol)
    lines += ['.control', 'set filetype=ascii', 'set wr_singlescale', 'set wr_vecnames', 'option numdgt=15',
              'save v%s#branch' % sp(sink).lower(),
              'tran %.6g %.17g 0 %.6g uic' % (T / tmax_div, nper * T, T / tmax_div)]
    dat = os.path.splitext(os.path.basename(path))[0] + '.dat'
    lines += ['wrdata %s i(v%s)' % (dat, sp(sink).lower()), 'quit', '.endc', '.end']
    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    return os.path.join(os.path.dirname(path), dat)


def ngspice_periods(d, x0, names, nper, tmax_div, stem):
    """per-period mean sink current of ngspice started on the state x0 (None without ngspice / without output)"""
    if NGSPICE is None:
        return None
    os.makedirs(SPICE_DIR, exist_ok=True)
    cir = os.path.join(SPICE_DIR, '%s_%d.cir' % (stem, tmax_div))
    dat = to_ngspice(d, x0, names, nper, cir, tmax_div=tmax_div)
    p = subprocess.run([str(NGSPICE), '-b', os.path.basename(cir)], cwd=os.path.dirname(cir), capture_output=True,
                       text=True, timeout=1800, errors='replace')
    if p.returncode != 0 or not os.path.exists(dat):
        return None
    a = np.loadtxt(dat, skiprows=1)
    os.remove(dat)
    t, y = a[:, 0], a[:, 1]
    T = d['T']
    out = []
    for k in range(nper):
        m = (t >= k * T - 1e-18) & (t <= (k + 1) * T + 1e-18)
        out.append(np.trapz(y[m], t[m]) / T)
    return np.array(out)


SIMPLIS_LEVELS = (2001, 4002)       # printed points per period of the two refined SIMPLIS POP runs
SIMPLIS_FILTER_K = 1000.0           # time constant of the refined runs' mean filter, in periods
SIMPLIS_SHIFT = 0.5                 # origin shift of the invariance run, in periods


def simplis_mean(sim, sink, stem, ics=None):
    """Mean current of the voltage source `sink` over the periodic operating point (POP, convergence 1e-12) of SIMPLIS
    on the same circuit: the netlist pwlx writes from sim's circuit and gate schedule; nothing of the engine's orbit is
    passed.  ics: {capacitor: initial voltage} replacing the circuit's own (SIMPLIS refuses a start that violates KVL in
    a loop of capacitors and voltage sources).

    The current is read through a filter outside the circuit: a VCCS of the sink's current sensor and a DC source c
    feed the node v with R = 1 ohm || C = K T, so i - c = v / R + C dv/dt and mean(i) = c + mean(v) + K (v(T) - v(0))
    exactly.  v is continuous (the jumps of i are integrated by SIMPLIS's PWL solution), so its trapezoid mean over the
    printed grid has a small grid error, unlike the trapezoid of the jumping current itself.  A first run (K = 1, c = 0,
    2001 points) gives c; the refined runs (K = SIMPLIS_FILTER_K, the levels SIMPLIS_LEVELS) then print v = mean(i) - c
    plus a ripple reduced K times, so the 7 printed significant digits resolve mean(i) far below 1e-7 of it.  The
    end term is not taken from the printed v (its rounding would be multiplied by K): the POP ends when the relative
    change of every state over the cycle is below POP_CONVERGENCE (SIMPLIS Reference Manual 10.2, here 1e-12), so
    |K (v(T) - v(0))| <= K 1e-12 max |v|, and the printed end values must agree to one unit of their 7th digit.
    Error bar (the rule of tests/xval: twice the measured difference plus a print allowance): `change` = the larger of
    the difference of the two refined levels (output grid) and the difference of the finer level from the same run
    with the gate schedule moved by SIMPLIS_SHIFT T (the same orbit; SIMPLIS has no tolerance of its own to refine
    beyond POP_CONVERGENCE, so this invariance measures its internal event-time and propagation error); each printed v
    is within half a unit of its 7th significant digit, and so is their weighted mean: allowance 0.5 x 10^(e - 6) +
    K 1e-12 max |v|, e the decimal exponent of max |v| over the refined runs.  Returns (value, bar, change, allowance),
    or None without SIMPLIS / without a periodic operating point."""
    from dataclasses import replace
    from pathlib import Path
    import pwlx.netlist as NL
    from pwlx.netlist.deck import Device
    from pwlx.simplis_bridge import SimplisError
    from tests.xval.probes import readouts, Probe
    from tests.xval import solvers
    if U.TP.simplis() is None:
        return None
    from pwlx.netlist.canonical import as_deck
    from pwlx.netlist.deck import Analysis
    T = sim.T

    def shifted(s):
        """the gate schedule moved by s (0 <= s < T): the same periodic orbit, another switching-cycle origin"""
        out = {}
        for g, sched in (sim.gates or {}).items():
            if np.isscalar(sched):
                out[g] = sched
                continue
            iv = []
            for a, b in sched:
                a, b = a + s, b + s
                k = math.floor(a / T)
                a, b = a - k * T, b - k * T
                iv += [(a, T), (0.0, b - T)] if b > T else [(a, b)]
            out[g] = iv
        return out

    def exported_deck(s):
        deck = as_deck(sim.ckt, T, shifted(s))
        deck = replace(deck, analysis=Analysis(deck.pos, 'steady', ()))
        if ics:
            deck = replace(deck, elements=tuple(replace(e, params=tuple((dict(e.params) | {'ic': float(ics[e.name])})
                                                                        .items())) if e.name in ics else e
                                                for e in deck.elements))
        return deck, readouts(deck, [sink + '.i'])
    deck, (exported, probes) = exported_deck(0.0)
    filt = 'xvmean'
    probes = probes + [Probe('Cmean.v', filt)]

    def run(npt, K, c, tag, s=0.0):
        ex = exported if s == 0.0 else exported_deck(s)[1][0]
        ex = replace(ex, elements=(*ex.elements,
                                         Device(deck.pos, 'g', 'Gmean', ('0', filt, probes[0].channel, '0'), (1.,)),
                                         Device(deck.pos, 'i', 'Imean', (filt, '0'), (c,), form='dc'),
                                         Device(deck.pos, 'r', 'Rmean', (filt, '0'), (1.,)),
                                         Device(deck.pos, 'c', 'Cmean', (filt, '0'), (K * T,))))
        os.makedirs(SPICE_DIR, exist_ok=True)
        folder = Path(tempfile.mkdtemp(prefix='simplis_%s_%s_' % (stem, tag), dir=SPICE_DIR))   # runs never reuse one
        try:
            # the stiffest points take SIMPLIS about 90 s per run on an idle machine: the bridge's own limit, not 100 s
            tab = solvers.simplis(U.TP.simplis(), folder, NL.write_simplis(ex), probes, npt=npt, conv=1e-12,
                                  timeout=600.)
        except (ValueError, SimplisError) as e:
            print('    SIMPLIS %s (%s): %s' % (stem, tag, str(e)[:200]))
            return None
        finally:
            # SIMPLIS leaves some of its files read-only
            shutil.rmtree(folder, onexc=lambda f, p, e: (os.chmod(p, stat.S_IWRITE), f(p)))
        banner.append(tab.detail)
        t, v = tab.t - tab.t[0], tab.y['Cmean.v']
        vmax = float(np.max(np.abs(v)))
        ulp = 10.0 ** (math.floor(math.log10(vmax)) - 6)
        if abs(t[-1] - T) > 1e-9 * T or abs(v[-1] - v[0]) > 1.5 * ulp:
            print('    SIMPLIS %s (%s): table span %.12g T, v(T) - v(0) = %.2e (unit of the 7th digit %.1e): not one '
                  'closed period' % (stem, tag, t[-1] / T, v[-1] - v[0], ulp))
            return None
        return c + np.trapz(v, t) / T, vmax
    banner = []
    first = run(SIMPLIS_LEVELS[0], 1.0, 0.0, 'c')
    if first is None:
        return None
    vals, vmax = [], 0.0
    for npt, s in ((SIMPLIS_LEVELS[0], 0.0), (SIMPLIS_LEVELS[1], 0.0), (SIMPLIS_LEVELS[1], SIMPLIS_SHIFT * T)):
        r = run(npt, SIMPLIS_FILTER_K, first[0], '%d_%d' % (npt, len(vals)), s)
        if r is None:
            return None
        vals.append(r[0])
        vmax = max(vmax, r[1])
    change = max(abs(vals[1] - vals[0]), abs(vals[2] - vals[1]))
    allowance = 0.5 * 10.0 ** (math.floor(math.log10(vmax)) - 6) + SIMPLIS_FILTER_K * 1e-12 * vmax
    return vals[1], 2.0 * change + allowance, change, allowance, banner[-1]


SIMPLIS_COMMAND = 'simplis.exe <deck>.ckt -f'       # how solvers.simplis (pwlx.simplis_bridge.run) starts SIMPLIS
STORE_SIMPLIS = '--store-simplis' in sys.argv


ENGINE_OUTPUT_CONTRACT = 1e-9       # docs/reference.md 'Precision profiles': outputs to 1e-9 of the signal's scale


def check_vs_simplis(tag, value, res, sim, stem, ics=None, factor=1.0):
    """value (= factor x the mean of the sink current Vo.i of the orbit res) against SIMPLIS on the same circuit:
    |value - factor I_simplis| <= factor (bar of SIMPLIS + ENGINE_OUTPUT_CONTRACT x max |Vo.i| over the orbit) -- the
    reference's own error bar plus the engine's stated output precision.  I_simplis is the stored SIMPLIS value
    (REF['simplis'], every platform); where SIMPLIS is installed also a live run, which must close its periodic
    operating point and agree with the stored value within the two bars"""
    pk = res.peak('Vo.i')
    e_eng = ENGINE_OUTPUT_CONTRACT * max(abs(pk['max']), abs(pk['min']))

    def judge(what, io_s, bar):
        bound = factor * (bar + e_eng)
        U.check_true('%s = %s SIMPLIS within its error bar + the engine output contract (|diff| %.2e <= %.2e)'
                     % (tag, what, abs(value - factor * io_s), bound), abs(value - factor * io_s) <= bound,
                     'rel %.1e' % (abs(value / (factor * io_s) - 1)))
    stored = REF.get('simplis', {}).get('points', {}).get(stem)
    if stored is not None:
        print('    %s: stored SIMPLIS POP %.13e (error bar %.1e = 2 x change %.1e + print / closure %.1e; %s)'
              % (tag, factor * stored['value'], factor * stored['bar'], factor * stored['change'],
                 factor * stored['allowance'], REF['simplis']['version']))
        judge('stored', stored['value'], stored['bar'])
    elif not STORE_SIMPLIS:
        U.check_true('%s: a stored SIMPLIS value exists (test_near_ideal.expected.json "simplis")' % tag, False, stem)
    if U.TP.simplis() is None:
        U.skip(tag + ' vs a live SIMPLIS run', U.TP.skip_reason('simplis'))
        return
    t0 = time.perf_counter()
    ref = simplis_mean(sim, 'Vo', stem, ics=ics)
    U.check_true('%s: SIMPLIS closes its periodic operating point' % tag, ref is not None, stem)
    if ref is None:
        return
    io_s, bar, change, allowance, version = ref
    print('    %s: live SIMPLIS POP %.13e (error bar %.1e = 2 x change %.1e + print / closure %.1e; %.0f s), engine '
          'contract %.1e' % (tag, factor * io_s, factor * bar, factor * change, factor * allowance,
                             time.perf_counter() - t0, factor * e_eng))
    judge('live', io_s, bar)
    if stored is not None:
        U.check_true('%s: live SIMPLIS = stored SIMPLIS within the two bars (|diff| %.2e <= %.2e; live %s)'
                     % (tag, factor * abs(io_s - stored['value']), factor * (bar + stored['bar']), version),
                     abs(io_s - stored['value']) <= bar + stored['bar'])
    if STORE_SIMPLIS:
        record = REF.setdefault('simplis', {})
        record.update(version=version, command=SIMPLIS_COMMAND,
                      settings=dict(pop_convergence=1e-12, levels=list(SIMPLIS_LEVELS), filter_periods=SIMPLIS_FILTER_K,
                                    shift_periods=SIMPLIS_SHIFT, writer='pwlx.netlist.write_simplis'))
        record.setdefault('points', {})[stem] = dict(value=io_s, bar=bar, change=change, allowance=allowance)


def ngspice_io(d, res, sim, ron, nper=30, tmax_div=16000):
    """per-period I_o of ngspice started on the orbit res (None without ngspice)"""
    return ngspice_periods(d, res.x0, sim.net.x_names, nper, tmax_div, 'cw3_ron%.0e' % ron)


# ------------------------------------------------------------------ N1
def test_n1_near_ideal():
    print('N1 near-ideal CW3 ladder (fixture cw3_ron0.001), r_on 0.1 ohm ... 0.1 mOhm')
    io = {}
    for ron in (1e-1, 1e-2, 1e-3, 1e-4):
        d, sim = cw3_ladder(P, ron)
        res = quiet(sim.steady_state, tol=1e-9, nsamp=64)
        io[ron] = res.avg('Vo.i')
        au = res.info['complementarity']
        print('    r_on %.0e: I_o %.10f A, %d it., audit ok %s (worst %.1e, reverse charge %.1e), near-ideal tolerances '
              'used in %d evaluations' % (ron, io[ron], res.info['iterations'], au['ok'], au['worst'],
                                          au['reverse_charge'], sim.stats['near_ideal']))
        # bound 1e-7: an unarmed turn-off still fires _KTRIG = 100 (reduced) tolerances beyond i = 0, at r_on
        # 0.1 mOhm 1e4 eps sum |c z| ~ 2e-5 A: (2e-5 A)^2 / (2 |di/dt|) ~ 1e-9 of I_o T (measured 2.7e-9)
        U.check_true('N1 r_on %.0e: audit clean, reverse charge of conducting diodes %.1e <= 1e-7 of the forward charge'
                     % (ron, au['reverse_charge']), au['ok'] and au['reverse_charge'] <= 1e-7)
        if ron == 1e-3:
            d3, res3, sim3 = d, res, sim
        if ron == 1e-1:
            # SIMPLIS on the same circuit (the high-side C_oss start at V_in: a start consistent with the loop V_in -
            # C_oss - C_oss, which SIMPLIS requires)
            vin = sim.ckt['Vin'].val
            check_vs_simplis('N1 r_on 0.1 ohm: I_o', io[ron], res, sim, 'cw3_ron1e-01',
                             ics={'Q1.coss': vin, 'Q3.coss': vin})
    a_ = (io[1e-2] - io[1e-1]) / (1e-2 - 1e-1)
    for ron, rt in ((1e-3, 1e-7), (1e-4, 1e-6)):
        pred = io[1e-2] + a_ * (ron - 1e-2)
        U.check('N1 r_on %.0e: I_o vs the linear r_on law through 0.1 ohm / 10 mOhm' % ron, io[ron], pred, rtol=rt)
    wrong = REF['N1_ron1e-3']
    print('    stored wrong orbit: I_o %.9f A (%+.2e vs this engine)' % (wrong['io'], wrong['io'] / io[1e-3] - 1))
    U.check_true('N1 the stored wrong orbit at r_on 1 mOhm is off by > 2 %% (%.4f mA)' % (wrong['io'] * 1e3),
                 abs(wrong['io'] / io[1e-3] - 1) > 0.02)
    # the stored wrong orbit recorded with this engine (one period from its x0 without the near-ideal tolerance
    # rule): the audit finds the reverse conduction
    sim3.near_ideal = False
    rr = quiet(sim3.transient, sim3.T, x0=np.array(wrong['x0']), key0=as_tuple(wrong['key_start']), nsamp=64)
    sim3.near_ideal = True
    au = rr.audit()
    print('    audit of the stored wrong orbit: ok %s, worst %.1f, reverse charge of %s %.2e of its forward charge'
          % (au['ok'], au['worst'], au['reverse_diode'], au['reverse_charge']))
    U.check_true('N1 the audit rejects the stored wrong orbit (D1 conducts > 1e-3 of its charge in reverse)',
                 (not au['ok']) and au['reverse_diode'] == 'D1' and au['reverse_charge'] > 1e-3)
    ng = ngspice_io(d3, res3, sim3, 1e-3)
    if ng is None:
        U.skip('N1 ngspice cross-check', U.TP.skip_reason('ngspice') or 'ngspice run produced no output')
    else:
        last = float(np.mean(ng[-5:]))
        print('    ngspice 30 periods from the orbit (max step T/16000): I_o periods 1-3 %s, 26-30 %.9f A; engine %.9f A '
              '(%.1e)' % (['%.7f' % v for v in ng[:3]], last, io[1e-3], last / io[1e-3] - 1))
        U.check('N1 r_on 1 mOhm: ngspice started on the orbit, I_o of periods 26-30', last, io[1e-3], rtol=5e-6)


# ------------------------------------------------------------------ N2
def test_n2_tight():
    print('N2 tightest near-ideal event tolerances at r_on 0.1 mOhm')
    d, sim = cw3_ladder(P, 1e-4)
    r0 = quiet(sim.steady_state, tol=1e-9, nsamp=64)
    old = (P._NI_KG, P._NI_THG)
    try:
        P._NI_KG, P._NI_THG = 1e1, 1e-7
        d, sim = cw3_ladder(P, 1e-4)
        r1 = quiet(sim.steady_state, tol=1e-9, nsamp=64)
    finally:
        P._NI_KG, P._NI_THG = old
    U.check('N2 r_on 0.1 mOhm: I_o with the tightest settings vs the defaults', r1.avg('Vo.i'), r0.avg('Vo.i'),
            rtol=1e-7)


# ------------------------------------------------------------------ N4
def src_circ(PM, k, M, vf, ron, coss):
    """normalised SRC-DCM netlist (series-resonant converter)"""
    ckt = PM.Circuit('n')
    ckt.V('Vin', 'pin', '0', 1.0)
    ckt.R('Rbus', 'pin', 'p', ron)
    body = dict(vf=vf, ron=ron, roff=1e9)
    for q, dn, sn, g in (('Q1', 'p', 'a', 'g1'), ('Q2', 'a', '0', 'g2'), ('Q3', 'p', 'b', 'g3'), ('Q4', 'b', '0', 'g4')):
        ckt.mosfet(q, dn, sn, g, ron=ron, coss=coss, body=body, roff=1e9)
    ckt.C('Cr', 'a', 'a1', 1.0)
    ckt.L('Lr', 'a1', 's1', 1.0)
    ckt.XF('TX', [('s1', 'b', 1.0), ('r1', 'r0', 1.0)])
    ckt.C('Cs', 'r1', 'r0', k)
    for nm, a_, k_ in (('D1', 'r1', 'op'), ('D2', 'r0', 'op'), ('D3', 'on', 'r1'), ('D4', 'on', 'r0')):
        ckt.D(nm, a_, k_, vf=vf, ron=ron, roff=1e9)
    ckt.V('Vo', 'op', 'on', M)
    ckt.R('Rgo', 'on', '0', 1e8)
    return ckt


def test_n4_src_vf_sweep():
    print('N4 near-ideal normalised SRC-DCM (SRC), V_F 1e-3 ... 5e-5, R_on = V_F / 10')
    st = FX.load('src_xf_vf1e-04')['states']
    k, M, F = st['k'], st['M'], st['F']
    T = 2 * math.pi / F
    t_on = 1.02 * st['th_fw']
    gates = {'g1': [(0, t_on)], 'g4': [(0, t_on)], 'g2': [(T / 2, T / 2 + t_on)], 'g3': [(T / 2, T / 2 + t_on)]}
    for vf in (1e-3, 5e-4, 2e-4, 1e-4, 5e-5):
        sim = P.Simulator(src_circ(P, k, M, vf, vf / 10, 1e-4), T, gates, steps=400)
        internals.no_subharmonic_diagnosis(sim)
        try:
            res = quiet(sim.steady_state, tol=1e-10, max_iter=150, nsamp=400)
            g = res.power('Vo') / M / (4 * F / math.pi)
        except P.PWLError as e:
            g = None
            print('    V_F %.0e: %s' % (vf, type(e).__name__))
        print('    V_F %.0e: g %s' % (vf, None if g is None else '%.13f' % g))
        U.check_true('N4 V_F %.0e: solves' % vf, g is not None)
        if g is not None:
            # g = P(Vo) / M / (4 F / pi) = mean(Vo.i) / (4 F / pi) for the DC sink
            check_vs_simplis('N4 V_F %.0e: g' % vf, g, res, sim, 'src_vf%.0e' % vf, factor=1.0 / (4 * F / math.pi))


# ------------------------------------------------------------------ N5
def prc(PM, cj, vf=0.0, ron=1e-3, roff=1e9, M=1.0):
    """PRC circuit (parallel-resonant converter): ideal PRC tank (series L, shunt C), FB rectifier of near-ideal diodes with
    junction capacitances into a voltage sink"""
    Vg, L, f0 = 100.0, 1e-3, 50e3
    Cc = 1 / ((2 * math.pi * f0) ** 2 * L)
    T = 1 / f0
    ckt = PM.Circuit("prc")
    ckt.V("Vg", "p", "0", Vg)
    for q, dn, sn, g in (("Q1", "p", "a", "g1"), ("Q2", "a", "0", "g2"), ("Q3", "p", "b", "g3"), ("Q4", "b", "0", "g4")):
        ckt.SW(q, dn, sn, ron=ron, roff=roff, gate=g)
    ckt.L("L", "a", "x", L)
    ckt.C("C", "x", "b", Cc)
    for nm, a_, k_ in (("D1", "x", "op"), ("D2", "b", "op"), ("D3", "on", "x"), ("D4", "on", "b")):
        ckt.D(nm, a_, k_, vf=vf, ron=ron, roff=roff)
        if cj:
            ckt.C("Cj" + nm, a_, k_, cj)
    ckt.V("Vo", "op", "on", M * Vg)
    ckt.R("Rref", "on", "0", 1e9)
    return PM.Simulator(ckt, T, PM.fullbridge(T, dead=0.0), steps=400), math.sqrt(L / Cc) / Vg


def ngspice_prc(sim, res, cj, nper=12, tmax_div=16000):
    """J per period of ngspice started on the orbit res (None without ngspice)"""
    return ngspice_periods(FX.dump_sim(sim), res.x0, sim.net.x_names, nper, tmax_div, 'prc_cj%.0e' % cj)


def test_n5_prc_cj():
    print('N5 PRC (V_F = 0 rectifier + C_j, r_on 1 mOhm) vs ngspice: no silent error above 1e-6')
    for cj in (1e-13, 1e-12, 1e-11):
        s, kJ = prc(P, cj)
        r = quiet(s.steady_state)
        au = r.info['complementarity']
        J = r.avg('Vo.i') * kJ
        # stored: the orbit of a reference engine (none at 0.1 pF, where that engine found no orbit); at 1 and 10 pF
        # it is off ngspice by 2.2e-5 / 1.2e-4 while this engine's orbit is within 7e-6, so the stored J is compared
        # with ngspice (below), not used as the expected value
        stored = REF['N5']['%.0e' % cj]
        U.check_true('N5 C_j %.0e: solves (J %.9f)' % (cj, J), np.isfinite(J))
        ok3 = None if stored is None else stored['audit_ok']
        if cj == 1e-12:
            U.check_true('N5 C_j 1e-12: D1 turns off', any(e['old'] and not e['new'] for e in r.switching('D1')))
            U.check_true('N5 C_j 1e-12: clean audit and reverse charge <= 1e-6 of forward charge',
                         au['ok'] and au['reverse_charge'] <= 1e-6, str(au['reverse_charge']))
            control, _ = prc(P, cj)
            control.near_ideal = False
            audit = quiet(control.steady_state).info['complementarity']
            U.check_true('N5 C_j 1e-12: ordinary arming detects reverse charge on D1',
                         not audit['ok'] and audit['reverse_charge'] > 1e-6 and audit['reverse_diode'] == 'D1',
                         str(audit['reverse_charge']))
        io = ngspice_prc(s, r, cj)
        if io is None:
            U.skip('N5 C_j %.0e ngspice cross-check' % cj, U.TP.skip_reason('ngspice') or 'ngspice run produced no output')
            continue
        Js = float(np.mean(io[-5:])) * kJ
        dev = J / Js - 1.0
        print('    C_j %.0e: engine J %.9f, ngspice (periods 8-12) %.9f, engine / ngspice - 1 = %+.2e; audit ok %s '
              '(worst %.3g, reverse charge %.2e of %s), stored orbit audit ok %s' % (cj, J, Js, dev, au['ok'], au['worst'],
                                                                     au['reverse_charge'], au['reverse_diode'], ok3))
        U.check_true('N5 C_j %.0e: no silent error (|dev| %.1e <= 1e-6 or the audit fails)' % (cj, abs(dev)),
                     abs(dev) <= 1e-6 or not au['ok'])
        U.check_true('N5 C_j %.0e: deviation from ngspice below 3e-5' % cj,
                     abs(dev) < 3e-5, '%.2e' % dev)
        if stored is not None:
            dev_s = stored['J'] / Js - 1.0
            print('    C_j %.0e: stored orbit J %.9f, stored / ngspice - 1 = %+.2e' % (cj, stored['J'], dev_s))
            U.check_true('N5 C_j %.0e: the stored orbit is farther from ngspice than this engine\'s (%.1e vs %.1e)'
                         % (cj, abs(dev_s), abs(dev)), abs(dev_s) > abs(dev))
        if cj == 1e-12 and ok3 is not None:
            U.check_true('N5 C_j 1e-12: the stored orbit passes the audit while %.1e off ngspice' % dev_s,
                         ok3 and abs(dev_s) > 1e-5)


# ------------------------------------------------------------------ N3
def same_orbit(tag, sim, res, x_stored, tol=1e-9):
    """the orbit res and a stored orbit x_stored of the same circuit, in the circuit scales of the states:
    (a) a one-period transient from res closes to tol (the steady-state contract);
    (b) the stored orbit is this orbit: with F the period map (one-period transients) and J its Jacobian (finite
        differences, steps 1e-6 of the scales), the Newton step x_s + (I - J)^-1 (F(x_s) - x_s) from the stored
        orbit lands on res to 1 % of their distance (+ 1e-12): their difference is the stored orbit's own
        non-closure, x_s - x* = (I - J)^-1 (x_s - F(x_s)) to first order.  A stored orbit of another engine is
        compared by this instead of bit for bit: both are approximations of the same fixed point."""
    sc = internals.scales(sim)
    key = res.key_start

    def F(x):
        return np.asarray(quiet(sim.transient, sim.T, x0=x, key0=key, record=False)['x'], float)
    xc, xs = np.asarray(res.x0, float), np.asarray(x_stored, float)
    cc = float(np.max(np.abs(F(xc) - xc) / sc))
    fs = F(xs)
    n = len(xs)
    J = np.zeros((n, n))
    for k in range(n):
        dx = np.zeros(n)
        dx[k] = 1e-6 * sc[k]
        J[:, k] = (F(xs + dx) - fs) / dx[k]
    xn = xs + np.linalg.solve(np.eye(n) - J, fs - xs)
    dist = float(np.max(np.abs(xs - xc) / sc))
    miss = float(np.max(np.abs(xn - xc) / sc))
    print('    %s: closure %.1e; stored orbit: closure %.1e, distance %.2e, after one Newton step %.1e'
          % (tag, cc, float(np.max(np.abs(fs - xs) / sc)), dist, miss))
    U.check_true('%s: a one-period transient from the orbit closes to %.0e (%.1e)' % (tag, tol, cc), cc <= tol)
    U.check_true('%s: the stored orbit is this orbit (Newton step from it lands here: %.1e of the distance %.1e)'
                 % (tag, miss / max(dist, 1e-300), dist), miss <= 0.01 * dist + 1e-12)


def test_n3_stored_orbits():
    print('N3 circuits without near-ideal diodes: the stored orbits')
    for name in ('fb_tank_jump', 'lcc_tau_f188k', 'doubler_jump_0p4171', 'dcx_warm', 'cw3_ron10'):
        d = FX.load(name)
        st = d['states']
        kw = dict(x0=np.array(st['x0']), key0=tuple(st['key0'])) if st.get('x0') is not None and 'key0' in st else {}
        sim = FX.load_sim(d, P)
        r = quiet(sim.steady_state, tol=1e-9, **kw)
        same_orbit('N3 %s' % name, sim, r, REF['N3'][name]['x0'])
    # Greinacher workload (half bridge, 20 uH + 10 nF, C_j), cold start and a V_in step
    for PM in (P,):
        T = 1 / 50e3
        ck = PM.Circuit('Greinacher')
        ck.V('Vin', 'p', '0', 1000.0)
        ck.SW('S1', 'p', 'h', 0.5, 1e9, 'g1')
        ck.SW('S2', 'h', '0', 0.5, 1e9, 'g2')
        ck.R('Rsrc', 'h', 'h1', 20.0)
        ck.L('Lsrc', 'h1', 'ac', 20e-6)
        ck.C('Ca1', 'ac', 'a1', 10e-9)
        ck.D('Da1', '0', 'a1', 1.0, 2.0, 1e10)
        ck.R('Rja1', '0', 'ja1', 10.0)
        ck.C('Cja1', 'ja1', 'a1', 5e-12)
        ck.D('Db1', 'a1', 'd1', 1.0, 2.0, 1e10)
        ck.R('Rjb1', 'a1', 'jb1', 10.0)
        ck.C('Cjb1', 'jb1', 'd1', 5e-12)
        ck.C('Cd1', '0', 'd1', 10e-9)
        ck.R('Rload', 'd1', '0', 200e3)
        s = PM.Simulator(ck, T, PM.halfbridge(T, dead=0.0, phase=T / 4))
        rc = quiet(s.steady_state)
        same_orbit('N3 Greinacher cold start', s, rc, REF['N3_greinacher']['cold'])
        ck.set('Vin', 900.0)
        rw = quiet(s.steady_state, x0=rc.x0, key0=rc.key_start)
        same_orbit('N3 Greinacher after the V_in step', s, rw, REF['N3_greinacher']['warm'])


# ------------------------------------------------------------------ A1
def test_a1_attributes():
    print('A1 ConvergenceError attributes at every raise site')
    for cls in (P.ConvergenceError, P.StructureError):
        e = cls('x')
        U.check_true('A1 %s class defaults engine_errors 0, last_engine_error None, subharmonic None' % cls.__name__,
                     e.engine_errors == 0 and e.last_engine_error is None and e.subharmonic is None)
    d = FX.load('cw3_ron10')

    def forced(*a, **k):
        err = P.ConvergenceError('forced failure of the direct solve')
        err.engine_errors, err.last_engine_error, err.subharmonic = 3, 'ConsistencyError: forced', 2
        raise err
    # an error with these attributes, injected into the Python solver (errors of real solves on both backends:
    # test_solver P2)
    s = FX.load_sim(d, P, backend='python')
    s._steady_state_core = forced
    try:
        quiet(s.steady_state, homotopy='Vin')
        e = None
    except P.ConvergenceError as e_:
        e = e_
    U.check_true('A1 homotopy failed too: ConvergenceError with engine_errors >= 3 (direct + march), the direct '
                 'solve\'s subharmonic 2, a last engine error, chained to the continuation error',
                 e is not None and e.engine_errors >= 3 and e.subharmonic == 2 and e.last_engine_error is not None
                 and isinstance(e.__cause__, P.ConvergenceError), repr(e)[:160] if e else 'no error')
    s = FX.load_sim(d, P)
    s.steady_state = forced
    try:
        quiet(P.continuation, s, 'Vin', 40.0, start=48.0, max_halvings=2)
        e = None
    except P.ConvergenceError as e_:
        e = e_
    U.check_true('A1 continuation failure: engine_errors = failed steps, last_engine_error = the last step\'s error, '
                 'subharmonic None', e is not None and e.engine_errors >= 1 and 'forced' in str(e.last_engine_error)
                 and e.subharmonic is None, repr(e)[:160] if e else 'no error')


# ------------------------------------------------------------------ A2
def hyst_buck(PM, vth=-2.0, both=False, L2=4e-6, C2=10e-9):
    """synchronous hysteretic buck (v(o) between 4 and 5.5 V) into C1 || R1; the switching node drives a sense tank
    L2-R2-C2 that rings twice through vth in every off time; section triggers: 'sec' = v(t) falling through vth (twice
    per period), 'mid' (both=True) = v(o) crossing 4.75 V in both directions. With 4 uH and 10 nF the trigger 'off' has
    turned back at one of the two crossings only (two discrete structures at the section), with 2 uH and 5 nF the
    structure is the same at both"""
    ck = PM.Circuit('sync hysteretic buck + ringing sense tank')
    ck.V('Vin', 'p', '0', 10.0)
    ck.SW('S1', 'p', 'x', ron=0.01, roff=1e9, gate='g')
    ck.SW('S2', 'x', '0', ron=0.01, roff=1e9, gate='gn')
    ck.L('L1', 'x', 'o', 10e-6)
    ck.C('C1', 'o', '0', 100e-9)
    ck.R('R1', 'o', '0', 300.0)
    ck.L('L2', 'x', 't1', L2)
    ck.R('R2', 't1', 't', 5.0)
    ck.C('C2', 't', '0', C2)
    ck.SW('Sa', 'o', 'oa', ron=1.0, roff=1e9, gate='aux')
    ck.R('Ra', 'oa', '0', 1e12)
    sim = PM.Simulator(ck, 5e-6, {}, steps=200)
    sim.add_trigger('on', 'v(o)', 'g', 1, direction=-1, const=-4.0)
    sim.add_trigger('on_lo', 'v(o)', 'gn', 0, direction=-1, const=-4.0)
    sim.add_trigger('off', 'v(o)', 'g', 0, direction=+1, const=-5.5)
    sim.add_trigger('off_lo', 'v(o)', 'gn', 1, direction=+1, const=-5.5)
    sim.add_trigger('sec', 'v(t)', 'aux', 1, direction=-1, const=-vth)
    if both:
        sim.add_trigger('mid', 'v(o)', 'aux', 1, direction=0, const=-4.75)
    return sim


def test_a2_autonomous_period_k():
    print('A2 period-k diagnosis of steady_state_autonomous (self-oscillating converter)')
    for lab, tank, structure in (('two structures', {}, True), ('one structure', dict(L2=2e-6, C2=5e-9), False)):
        sim = hyst_buck(P, **tank)
        r1 = quiet(sim.steady_state_autonomous, 'on', x0={'C1.v': 4.5}, gv0={'g': 1, 'gn': 0, 'aux': 1})
        T1, P1 = r1.info['period'], r1.power('R1')
        print('    %s: period-1 orbit at section on: period %.9g us, P(R1) %.9g W' % (lab, T1 * 1e6, P1))
        tr = quiet(sim.transient, 4 * T1, x0=r1.x0, key0=r1.key_start, gv0=r1.info['gv0'], nsamp=50)
        nsec = sum(1 for ev in tr.events if any(tg[1] == 'sec' for tg in ev['triggered']))
        U.check_true('A2 %s: the section trigger sec fires twice per period (%d firings in 4 periods)' % (lab, nsec),
                     nsec == 8)
        t0 = time.perf_counter()
        try:
            quiet(sim.steady_state_autonomous, 'sec', x0=r1.x0, gv0=r1.info['gv0'], max_transient=200)
            e = None
        except P.ConvergenceError as e_:
            e = e_
        print('    section sec, nper 1: %s (%.1f s): subharmonic %s' % (type(e).__name__ if e else 'converged',
                                                                       time.perf_counter() - t0,
                                                                       getattr(e, 'subharmonic', None)))
        U.check_true('A2 %s: sec, nper 1: ConvergenceError with subharmonic 2 and the hint nper=2, attributes present'
                     % lab, e is not None and e.subharmonic == 2 and 'nper=2' in str(e) and e.engine_errors >= 0
                     and hasattr(e, 'last_engine_error'))
        if structure:
            U.check_true('A2 %s: StructureError with cycle 2, the two sets of suppressed triggers named' % lab,
                         isinstance(e, P.StructureError) and e.cycle == 2
                         and "suppressed ['off', 'off_lo', 'sec']" in str(e), repr(e)[:160] if e else 'no error')
        else:
            tail = str(e).split('converged ') if e is not None else ['']
            U.check_true('A2 %s: the message ends with the residual history (parsed after \'converged \')' % lab,
                         len(tail) == 2 and isinstance(eval(tail[1]), list), repr(e)[:160] if e else 'no error')
        r2 = quiet(sim.steady_state_autonomous, 'sec', x0=r1.x0, gv0=r1.info['gv0'], nper=2)
        U.check('A2 %s: sec, nper 2: period = the period-1 orbit at section on' % lab, r2.info['period'], T1, rtol=1e-9)
        U.check('A2 %s: sec, nper 2: load power = that of the period-1 orbit' % lab, r2.power('R1'), P1, rtol=1e-9)
    sim = hyst_buck(P)
    r1 = quiet(sim.steady_state_autonomous, 'on', x0={'C1.v': 4.5}, gv0={'g': 1, 'gn': 0, 'aux': 1})
    T1, P1 = r1.info['period'], r1.power('R1')
    sim = hyst_buck(P, both=True)
    try:
        quiet(sim.steady_state_autonomous, 'mid', x0=r1.x0, gv0=r1.info['gv0'])
        e = None
    except P.ConvergenceError as e_:
        e = e_
    U.check_true('A2 mid (both edges): StructureError, cycle 2, subharmonic 2, hint nper=2',
                 isinstance(e, P.StructureError) and e.cycle == 2 and e.subharmonic == 2 and 'nper=2' in str(e),
                 repr(e)[:120] if e else 'no error')
    r3 = quiet(sim.steady_state_autonomous, 'mid', x0=r1.x0, gv0=r1.info['gv0'], nper=2)
    U.check('A2 mid, nper 2: period = the period-1 orbit at section on', r3.info['period'], T1, rtol=1e-9)
    U.check('A2 mid, nper 2: load power = that of the period-1 orbit', r3.power('R1'), P1, rtol=1e-9)
    # attributes of the autonomous 'not converged' raise without a diagnosis (one iteration, unreachable tol)
    sim = hyst_buck(P)
    try:
        quiet(sim.steady_state_autonomous, 'on', x0=r1.x0 * (1 + 1e-6), gv0=r1.info['gv0'], max_iter=1, n_init=0,
              max_transient=0, tol=1e-300)
        e = None
    except P.ConvergenceError as e_:
        e = e_
    U.check_true('A2 autonomous not converged (iteration limit): attributes present, message unchanged '
                 '(no diagnosis)', e is not None and e.subharmonic is None and e.engine_errors == 0 and
                 str(e).startswith('autonomous steady state not converged ['), str(e)[:80] if e else 'no error')


# ------------------------------------------------------------------ A3
def test_a3_input_errors():
    print('A3 InputError raised at once')
    d = FX.load('cw3_ron10')
    s = FX.load_sim(d, P)
    n = len(s.state_names)
    for lab, kw in (('x0 of the wrong length', dict(x0=np.zeros(n - 1))), ('nper = 0', dict(nper=0))):
        t0 = time.perf_counter()
        try:
            quiet(s.steady_state, homotopy='Vin', **kw)
            e = None
        except P.PWLError as e_:
            e = e_
        U.check_true('A3 steady_state(homotopy=) with %s: InputError at once (%.2f s)' % (lab, time.perf_counter() - t0),
                     isinstance(e, P.InputError) and 'homotopy' not in str(e), repr(e)[:120] if e else 'no error')
    try:
        quiet(P.continuation, s, 'Vin', 40.0, start=48.0, x0=np.zeros(n - 1))
        e = None
    except P.PWLError as e_:
        e = e_
    U.check_true('A3 continuation with x0 of the wrong length: InputError, no step halving',
                 isinstance(e, P.InputError), repr(e)[:120] if e else 'no error')
    sim = hyst_buck(P)
    try:
        quiet(sim.steady_state_autonomous, 'nonexistent', x0={'C1.v': 4.5})
        e = None
    except P.PWLError as e_:
        e = e_
    U.check_true('A3 steady_state_autonomous with an unknown section trigger: InputError', isinstance(e, P.InputError))
    try:
        quiet(sim.steady_state_autonomous, 'on', x0={'C1.v': 4.5}, nper=0)
        e = None
    except P.PWLError as e_:
        e = e_
    U.check_true('A3 steady_state_autonomous nper = 0: InputError (no n_init retry)', isinstance(e, P.InputError) and
                 not hasattr(e, 'n_init_retry_error'))


# ------------------------------------------------------------------ J1
def clamp(PM, va0, ron=0.0, il0=1.0):
    ckt = PM.Circuit('clamp')
    ckt.V('Vb', 'b', '0', 10.0)
    ckt.C('C1', 'a', '0', 2e-9, v0=va0)
    ckt.C('C2', 'a', 'b', 1e-9, v0=va0 - 10.0)
    ckt.D('D', '0', 'a', vf=0.7, ron=ron, roff=PM.INF)
    ckt.L('L', 'a', '0', 10e-6, i0=il0)
    return PM.Simulator(ckt, 40e-6, None, steps=400)


def clamp_closed_form(va0, il0, t_end, C=3e-9, L=10e-6, vf=0.7):
    """clamp() with a consistent start (v_a > -V_F): node a carries C1 + C2 = C (C2 to a fixed source), L from a to
    ground with i_L(0) = il0.  (1) LC swing v = va0 cos wt + (v'(0) / w) sin wt, v'(0) = -il0 / C, until v_a = -V_F
    at t1; (2) clamped: v_a = -V_F, i_L falls at V_F / L, the diode current i_L reaches 0 at t2 = t1 + i_L(t1) L / V_F;
    (3) LC swing v_a = -V_F cos w(t - t2) >= -V_F, i_L = -V_F / (w L) sin w(t - t2): the diode stays off, touching
    the clamp with zero current every 2 pi / w"""
    from scipy.optimize import brentq
    w = 1.0 / math.sqrt(L * C)
    dv0 = -il0 / C
    v1 = lambda t: va0 * math.cos(w * t) + dv0 / w * math.sin(w * t)
    i1 = lambda t: -C * (-va0 * w * math.sin(w * t) + dv0 * math.cos(w * t))
    t_hit = np.linspace(0.0, 2 * math.pi / w, 20001)
    k = int(np.argmax([v1(t) + vf < 0 for t in t_hit]))
    t1 = brentq(lambda t: v1(t) + vf, t_hit[k - 1], t_hit[k], xtol=1e-22, rtol=1e-15)
    t2 = t1 + i1(t1) * L / vf
    tau = t_end - t2
    return dict(t1=t1, t2=t2, period=2 * math.pi / w, v=-vf * math.cos(w * tau), i=-vf / (w * L) * math.sin(w * tau),
                i_amp=vf / (w * L))


def test_j1_start_jumps():
    print('J1 start jumps of the ordinary start projection')
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        r = clamp(P, -5.0).transient(20e-6, nsamp=400)
    j, je = r.info['start_jumps'], r.info['start_jump_energy']
    print('    start_jumps %s; start_jump_energy %s' % (j, je))
    U.check_true('J1 clamp start 4.3 V beyond the clamp: one jump reported, warned',
                 len(j) == 1 and len(je) == 1 and any('impulsive' in str(w.message) for w in wl))
    e_r = 0.5 * 3e-9 * 4.3 ** 2
    e_v = 0.7 * 3e-9 * 4.3
    U.check('J1 resistive energy (C1 + C2) 4.3^2 / 2', j[0][1], e_r, rtol=1e-12)
    U.check('J1 threshold loss V_F dQ = 0.7 V x 12.9 nC', je[0][2], e_v, rtol=1e-12)
    st = r.state('start')
    U.check('J1 v_C1 after the jump = -V_F', st['C1.v'], -0.7, atol=1e-12)
    tw = 1e-11
    rr = quiet(clamp(P, -5.0, ron=1e-7).transient, tw, nsamp=4)
    e_rel = rr.energy('D') - 0.7 * 1.0 * tw        # minus the inductor current's V_F i_L t over the window
    print('    regularised relaxation (r_on 1e-7 ohm, 10 ps): diode energy %.6e J (minus V_F i_L t: %.6e J), reported '
          'total %.6e J' % (rr.energy('D'), e_rel, je[0][3]))
    U.check('J1 total = dissipation of the r_on -> 0 relaxation', je[0][3], e_rel, rtol=1e-6)
    # an ideal switch closed at t = 0 between two capacitors at different voltages
    ck = P.Circuit('sw')
    ck.C('C1', 'a', '0', 2e-9, v0=10.01)
    ck.C('C2', 'b', '0', 1e-9, v0=10.0)
    ck.SW('S', 'a', 'b', ron=0.0, roff=P.INF, gate='g')
    ck.R('R', 'a', '0', 1e6)
    s = P.Simulator(ck, 1e-6, {'g': 1})
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        r = s.transient(1e-6, nsamp=10)
    j = r.info['start_jumps']
    U.check_true('J1 switch closed at t = 0 between 10.01 V / 10 V: one jump reported and warned', len(j) == 1 and
                 any('impulsive' in str(w.message) for w in wl), str(j))
    U.check('J1 its energy C1 C2 / (C1 + C2) dV^2 / 2', j[0][1], 0.5 * (2e-9 * 1e-9 / 3e-9) * 0.01 ** 2, rtol=1e-9)
    # consistent start: nothing reported, end state and event times = closed form
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        r = clamp(P, -0.5, il0=0.2).transient(20e-6, nsamp=200)
    U.check_true('J1 consistent start: no jump, no warning', not r.info['start_jumps'] and
                 not any('impulsive' in str(w.message) for w in wl))
    cf = clamp_closed_form(-0.5, 0.2, 20e-6)
    ev = [e['t'] for e in r.events]
    print('    consistent start: events %s; closed form: clamp %.15e s, release %.15e s, then grazing contacts '
          '(i = 0, v_a = -V_F) every %.6e s' % (ev, cf['t1'], cf['t2'], cf['period']))
    U.check('J1 consistent start: clamp instant (v_a = -V_F) vs closed form', ev[0], cf['t1'], atol=1e-15)
    U.check('J1 consistent start: release instant (i_L = 0) vs closed form', ev[1], cf['t2'], atol=1e-15)
    # every later event can only be a grazing contact of the LC swing with the clamp (zero diode current): no state
    # change, so the end state is the closed form either way
    graze = [(t - cf['t2']) / cf['period'] for t in ev[2:]]
    U.check_true('J1 consistent start: later events (if any) are the grazing contacts t2 + k 2 pi / w',
                 all(abs(g - round(g)) < 1e-6 and round(g) >= 1 for g in graze), str(graze))
    U.check('J1 consistent start: v_C1(20 us) vs closed form', r.x1[0], cf['v'], atol=1e-9 * 0.7)
    U.check('J1 consistent start: v_C2(20 us) vs closed form', r.x1[1], cf['v'] - 10.0, atol=1e-9 * 0.7)
    U.check('J1 consistent start: i_L(20 us) vs closed form', r.x1[2], cf['i'], atol=1e-9 * cf['i_amp'])


# ------------------------------------------------------------------ J2
def jump_by_conservation(d, names, xb, xa, ideal):
    """resistive and V_F dQ energy of an impulsive jump from the states before (xb) and after (xa) it.  Only
    capacitors, voltage sources and the ideal (r_on = 0) diodes `ideal` carry impulsive charge: the capacitor charges
    C dv fix those of the sources and diodes by KCL, and the energies absorbed by all branches sum to zero
    (Tellegen): resistive = -(dE_C + sum V q_V + sum V_F q_D), V_F dQ = sum V_F q_D.  Returns (resistive, V_F dQ,
    relative KCL residual)."""
    els = d['circuit']['elements']
    sb, sa = dict(zip(names, xb)), dict(zip(names, xa))
    nodes = sorted({n for e in els for n in (e['n1'], e['n2']) if n not in (None, '0')})
    idx = {n: i for i, n in enumerate(nodes)}
    b = np.zeros(len(nodes))
    de_c = 0.0
    unknown = [e for e in els if e['kind'] == 'V' or (e['kind'] == 'D' and e['name'] in ideal)]
    for e in els:
        if e['kind'] == 'C':
            vb, va = sb[e['name'] + '.v'], sa[e['name'] + '.v']
            q = e['val'] * (va - vb)                     # charge through the capacitor from n1 to n2
            de_c += 0.5 * e['val'] * (va ** 2 - vb ** 2)
            if e['n1'] in idx:
                b[idx[e['n1']]] -= q
            if e['n2'] in idx:
                b[idx[e['n2']]] += q
    A = np.zeros((len(nodes), len(unknown)))
    for j, e in enumerate(unknown):
        if e['n1'] in idx:
            A[idx[e['n1']], j] += 1.0
        if e['n2'] in idx:
            A[idx[e['n2']], j] -= 1.0
    q = np.linalg.lstsq(A, b, rcond=None)[0]
    kcl = float(np.max(np.abs(A @ q - b)) / max(np.max(np.abs(b)), 1e-300))
    e_src = sum(e['val'] * qj for e, qj in zip(unknown, q) if e['kind'] == 'V')
    e_vf = sum(e['p']['vf'] * qj for e, qj in zip(unknown, q) if e['kind'] == 'D')
    return -(de_c + e_src + e_vf), e_vf, kcl


def relaxation(d, jumped, xw, kw_, ron, tw=1e-12):
    """the warm start with the jumped diodes regularised to r_on: (total dissipation, V_F x diode charge) of the
    relaxation = the energy of the regularised circuit's own start jump (the capacitor loops through the voltage
    sources, which no diode regularisation removes; by conservation) + the diode dissipation over a window tw >>
    r_on C"""
    d2 = copy.deepcopy(d)
    for e in d2['circuit']['elements']:
        if e['name'] in jumped:
            e['p']['ron'] = ron
    sim = FX.load_sim(d2, P)
    r = quiet(sim.transient, tw, x0=xw, key0=kw_, nsamp=4)
    e_jump, _, kcl = jump_by_conservation(d2, sim.state_names, xw, r.x0, ())
    e_d = sum(r.energy(n) for n in jumped)
    vfq = sum(e['p']['vf'] * r.integral(e['name'] + '.i') for e in d2['circuit']['elements'] if e['name'] in jumped)
    return e_jump + e_d, vfq, kcl


def test_j2_warm_start_energy():
    print('J2 start-jump energies of the diode resolution (warm starts) vs conservation and the regularised relaxation')
    for name in ('prc_vin_warm', 'lcc_warm', 'dcx_warm'):
        d = FX.load(name)
        sim = FX.load_sim(d, P)
        st = d['states']
        xw, kw_ = np.array(st['x0_warm']), tuple(st['key0_warm'])
        r = quiet(sim.transient, sim.T, x0=xw, key0=kw_, nsamp=20)
        j, je = r.info['start_jumps'], r.info['start_jump_energy']
        jumped = sorted({s.strip() for x in j for s in x[0].split(',')})
        # the warm start breaks the capacitor loop of the C_oss with the input source (V_in stepped) and needs the
        # body diodes: one jump; its energies follow from the states before and after it (x0 of the Result)
        e_res, e_vfq, kcl = jump_by_conservation(d, sim.state_names, xw, r.x0, jumped)
        print('    %s: reported %s; conservation: resistive %.9e J, V_F dQ %.9e J (KCL residual %.1e)'
              % (name, je, e_res, e_vfq, kcl))
        U.check('J2 %s: reported resistive jump energy = conservation over the jump' % name,
                sum(x[1] for x in je), e_res, rtol=1e-9)
        U.check('J2 %s: reported V_F dQ = conservation over the jump' % name, sum(x[2] for x in je), e_vfq, rtol=1e-9)
        U.check_true('J2 %s: start_jump_energy has one entry per jump, total = resistive + V_F dQ' % name,
                     len(je) == len(j) and all(a[0] == b[0] and a[1] == b[1] and a[3] == a[1] + a[2]
                                               for a, b in zip(je, j)))
        e_tot = sum(x[3] for x in je)
        e_vf = sum(x[2] for x in je)
        (e6, q6, k6), (e7, q7, k7) = relaxation(d, jumped, xw, kw_, 1e-6), relaxation(d, jumped, xw, kw_, 1e-7)
        e0 = e7 + (e7 - e6) / 9.0                # linear in r_on: Richardson extrapolation to r_on = 0
        q0 = q7 + (q7 - q6) / 9.0
        print('    %s: reported resistive %.6e J + V_F dQ %.6e J = %.6e J; relaxation r_on 1e-6 / 1e-7: %.6e / '
              '%.6e J (dev %.1e / %.1e, KCL residual of its loop jump %.1e / %.1e), r_on -> 0: %.6e J'
              % (name, e_tot - e_vf, e_vf, e_tot, e6, e7, e_tot / e6 - 1, e_tot / e7 - 1, k6, k7, e0))
        U.check_true('J2 %s: the relaxation energy tends to the reported total as r_on -> 0 (dev %.1e -> %.1e)'
                     % (name, abs(e_tot / e6 - 1), abs(e_tot / e7 - 1)),
                     abs(e_tot / e7 - 1) < 0.2 * abs(e_tot / e6 - 1) + 1e-9)
        U.check('J2 %s: total = r_on -> 0 limit of the relaxation dissipation' % name, e_tot, e0, rtol=5e-5)
        U.check('J2 %s: V_F dQ = V_F x the r_on -> 0 limit of the relaxation charge' % name, e_vf, q0, rtol=5e-5)


# ------------------------------------------------------------------ S1
def test_s1_stats():
    print('S1 stats keys')
    s = FX.load_sim(FX.load('cw3_ron10'), P)
    U.check_true('S1 stats drift_max / near_ideal exist before the first event',
                 s.stats['drift_max'] == 0.0 and s.stats['near_ideal'] == 0)


if __name__ == '__main__':
    t_all = time.perf_counter()
    print('engine', P.__file__)
    for f in (test_s1_stats, test_j1_start_jumps, test_j2_warm_start_energy, test_a3_input_errors,
              test_a1_attributes, test_n3_stored_orbits, test_n2_tight, test_n4_src_vf_sweep, test_n5_prc_cj,
              test_a2_autonomous_period_k, test_n1_near_ideal):
        t0 = time.perf_counter()
        try:
            f()
        except AssertionError as err:
            print('    FAILED: %s' % err)
        print('  (%s: %.1f s)' % (f.__name__, time.perf_counter() - t0), flush=True)
    print('  total %.1f s' % (time.perf_counter() - t_all))
    if STORE_SIMPLIS:
        with open(os.path.join(HERE, 'test_near_ideal.expected.json'), 'w', encoding='utf-8', newline='\n') as _f:
            json.dump(REF, _f, indent=1)
            _f.write('\n')
        print('stored the SIMPLIS values in test_near_ideal.expected.json')
    assert U.summary()
