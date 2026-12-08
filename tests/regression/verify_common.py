# -*- coding: utf-8 -*-
"""Shared helpers for the independent (adversarial) verification of pwlsim.

Written from scratch; it does not use tests/support/circuits.py or util.py of the engine author.

Dual: one circuit description -> (a) a pwlsim Circuit and (b) an ngspice netlist with an
*independent* device formulation:
  * PWL diode  -> memoryless B-source  I = pwl(v(a,k), ...): off branch i = v/roff, on branch
                 i = (v - vf)/ron + vf/roff (continuous; differs from the pwlsim diode only by the
                 constant vf/roff in the on state).  The engine author's ngspice models use a
                 self-controlled SW switch with hysteresis instead.
  * transformer -> star model of the ideal multi-winding transformer + per-winding leakage +
                 magnetizing inductance on winding 0, given to ngspice as COUPLED INDUCTORS (K) with
                 the exact equivalent inductance matrix L_kj = d_kj Llk_k + N_k N_j Lm / N_0^2
                 (pwlsim gets XF + separate L elements, i.e. inductor cut-sets).
  * gate-driven switch -> ngspice SW (Vt = 0.5, Vh = 0) driven by PULSE sources (1 ps edges,
                 threshold crossing exactly at the pwlsim edge time), plus one-shot PWL sources for
                 the part of a wrap-around interval that is on at t = 0.
Checks are collected (never abort on the first failure) and every issue is printed with a tag.
"""
import os
import sys
import time
import math
import json
import subprocess

import numpy as np

from tests.support.paths import TMP

SPICE_DIR = str(TMP / 'spice' / 'verify_engine')
LOG_DIR = str(TMP / 'logs')
import pwlsim as P  # noqa: E402
from pwlx import toolpaths as TP  # noqa: E402

NGSPICE = TP.ngspice()     # Path or None (NGSPICE_EXE, tools.local.json, PATH)

os.makedirs(SPICE_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)


# =============================================================================================
# check / issue bookkeeping
# =============================================================================================
class Book(object):
    def __init__(self, title):
        self.title = title
        self.checks = []
        self.issues = []
        self.t0 = time.perf_counter()
        print('=' * 100)
        print(title)
        print('=' * 100)

    def check(self, name, value, ref, rtol=0.0, atol=0.0, note=''):
        err = abs(value - ref)
        rel = err / abs(ref) if ref != 0 else (float('inf') if err else 0.0)
        ok = bool(err <= atol + rtol * abs(ref))
        self.checks.append(dict(name=name, value=float(value), ref=float(ref), rel=rel, ok=ok))
        print('  [%s] %-58s %+.9e ref %+.9e rel %.2e %s' % ('ok' if ok else 'FAIL', name, value, ref,
                                                           rel, note))
        return ok

    def true(self, name, cond, info=''):
        ok = bool(cond)
        self.checks.append(dict(name=name, ok=ok, info=info))
        print('  [%s] %-58s %s' % ('ok' if ok else 'FAIL', name, info))
        return ok

    def issue(self, severity, title, evidence):
        self.issues.append(dict(severity=severity, title=title, evidence=evidence))
        print('  ISSUE[%s] %s :: %s' % (severity, title, evidence))

    def note(self, txt):
        print('  note: ' + txt)

    def summary(self):
        nf = sum(1 for c in self.checks if not c['ok'])
        print('-' * 100)
        print('%s: %d checks, %d failed, %d issues, %.1f s' % (self.title, len(self.checks), nf,
                                                                len(self.issues),
                                                                time.perf_counter() - self.t0))
        for c in self.checks:
            if not c['ok']:
                print('   FAILED: %s' % c['name'])
        for i in self.issues:
            print('   ISSUE[%s] %s' % (i['severity'], i['title']))
        return nf, self.issues


def try_run(fn, *a, **k):
    """-> (result, None) or (None, 'ExcType: message')"""
    try:
        return fn(*a, **k), None
    except Exception as e:  # noqa
        return None, '%s: %s' % (type(e).__name__, str(e))


# =============================================================================================
# dual netlist
# =============================================================================================
def _sp(name):
    return name.replace('.', '_').replace(':', '_')


class Dual(object):
    """circuit described once, realised for pwlsim and for ngspice"""

    def __init__(self, title='dual', vmax_diode=1e5, vfwd=1e3, sw_model='sw'):
        self.ckt = P.Circuit(title)
        self.title = title
        # 'sw': ngspice SW element (abrupt at Vt = 0.5); 'bsrc': B-source conductance
        # G = Goff^(1-u) Gon^u, u = clamp(v(gate), 0, 1) over the 1 ps gate ramp (half-on point,
        # u = 0.5, at the pwlsim edge time) -- needed where ngspice's SW stalls ("timestep too
        # small") at hard turn-on
        self.sw_model = sw_model
        self.lines = []           # ngspice element lines (ICs filled at netlist time)
        self.models = []
        self.ic_c = []            # (ngspice elem, pwlsim state)
        self.ic_l = []
        self.gates = []
        self.vmax_diode = vmax_diode
        self.vfwd = vfwd
        self.probes = {}          # pwlsim current expr -> ngspice vector
        self.xf_info = {}

    # ---------------------------------------------------------------- passive
    def R(self, name, a, b, R):
        self.ckt.R(name, a, b, R)
        if R == 0:
            self.lines.append('V%s %s %s DC 0' % (_sp(name), a, b))
        elif R < float('inf'):
            self.lines.append('R%s %s %s %.17g' % (_sp(name), a, b, R))

    def C(self, name, a, b, C, v0=0.0):
        self.ckt.C(name, a, b, C, v0=v0)
        self.lines.append(('C', 'C%s %s %s %.17g' % (_sp(name), a, b, C), name + '.v'))

    def L(self, name, a, b, L, i0=0.0):
        self.ckt.L(name, a, b, L, i0=i0)
        self.lines.append(('L', 'L%s %s %s %.17g' % (_sp(name), a, b, L), name + '.i'))
        self.probes[name + '.i'] = 'i(L%s)' % _sp(name)

    def V(self, name, p, m, val):
        self.ckt.V(name, p, m, val)
        self.lines.append('V%s %s %s DC %.17g' % (_sp(name), p, m, val))
        self.probes[name + '.i'] = 'i(V%s)' % _sp(name)

    def I(self, name, p, m, val):
        self.ckt.I(name, p, m, val)
        self.lines.append('I%s %s %s DC %.17g' % (_sp(name), p, m, val))

    # ---------------------------------------------------------------- devices
    def SW(self, name, a, b, ron, roff, gate, probe=False):
        self.ckt.SW(name, a, b, ron=ron, roff=roff, gate=gate)
        mn = 'SWM_%s' % _sp(name)
        bb = b
        if probe:
            mid = 'm_%s' % _sp(name)
            bb = mid
            self.lines.append('VA_%s %s %s DC 0' % (_sp(name), mid, b))
            self.probes[name + '.i'] = 'i(VA_%s)' % _sp(name)
        if self.sw_model == 'sw':
            self.lines.append('S%s %s %s G_%s 0 %s' % (_sp(name), a, bb, gate, mn))
            self.models.append('.model %s SW(Ron=%.17g Roff=%.17g Vt=0.5 Vh=0)' % (mn, ron, roff))
        else:
            lgoff, lgon = math.log(1.0 / roff), math.log(1.0 / ron)
            self.lines.append('B%s %s %s I = v(%s,%s) * exp(%.17g + %.17g * min(max(v(G_%s), 0), 1))'
                              % (_sp(name), a, bb, a, bb, lgoff, lgon - lgoff, gate))
        if gate not in self.gates:
            self.gates.append(gate)

    def D(self, name, a, k, vf, ron, roff, probe=True):
        self.ckt.D(name, a, k, vf=vf, ron=ron, roff=roff)
        vm = self.vmax_diode
        vw = self.vfwd
        pts = (-vm, -vm / roff, vf, vf / roff, vf + vw, vw / ron + vf / roff)
        pw = ', '.join('%.17g' % p for p in pts)
        if probe:
            mid = 'm_%s' % _sp(name)
            self.lines.append('B%s %s %s I = pwl(v(%s,%s), %s)' % (_sp(name), a, mid, a, k, pw))
            self.lines.append('VA_%s %s %s DC 0' % (_sp(name), mid, k))
            self.probes[name + '.i'] = 'i(VA_%s)' % _sp(name)
        else:
            self.lines.append('B%s %s %s I = pwl(v(%s,%s), %s)' % (_sp(name), a, k, a, k, pw))

    def mosfet(self, name, d, s, gate, ron, roff, coss, bvf, bron, broff, probe=False):
        """switch + body diode + linear Coss; pwlsim names as Circuit.mosfet (name, name.bd,
        name.coss)"""
        self.SW(name, d, s, ron, roff, gate, probe=probe)
        self.D(name + '.bd', s, d, bvf, bron, broff, probe=False)
        self.C(name + '.coss', d, s, coss)

    def xfmr(self, name, windings, Lm):
        """star transformer: windings = [(dot_node, end_node, N, Llk), ...]; Lm on winding 0
        (referred to N_0).  pwlsim: Llk_k from dot_node to the internal node name_k, ideal XF
        between name_k and end_node, Lm across winding 0 -> states name.Llk<k>.i (current INTO the
        dot of winding k) and name.Lm.i (dependent through the cut-set).  ngspice: coupled
        inductors with the exact equivalent matrix."""
        xw = []
        for k, (dn, en, N, llk) in enumerate(windings):
            inn = '%s_%d' % (name, k)
            self.ckt.L('%s.Llk%d' % (name, k), dn, inn, llk)
            xw.append((inn, en, N))
        self.ckt.XF(name, xw)
        self.ckt.L('%s.Lm' % name, '%s_0' % name, windings[0][1], Lm)
        n = len(windings)
        N0 = windings[0][2]
        Lmat = np.zeros((n, n))
        for j in range(n):
            for k in range(n):
                Lmat[j, k] = windings[j][2] * windings[k][2] * Lm / N0 ** 2
            Lmat[j, j] += windings[j][3]
        self.xf_info[name] = dict(Lmat=Lmat, windings=windings, Lm=Lm)
        for k, (dn, en, N, llk) in enumerate(windings):
            self.lines.append(('L', 'L%s_%d %s %s %.17g' % (_sp(name), k, dn, en, Lmat[k, k]),
                               '%s.Llk%d.i' % (name, k)))
            self.probes['%s.Llk%d.i' % (name, k)] = 'i(L%s_%d)' % (_sp(name), k)
        for j in range(n):
            for k in range(j + 1, n):
                kk = Lmat[j, k] / math.sqrt(Lmat[j, j] * Lmat[k, k])
                self.lines.append('K%s_%d_%d L%s_%d L%s_%d %.17g' % (_sp(name), j, k, _sp(name), j,
                                                                    _sp(name), k, kk))
        return Lmat

    # ---------------------------------------------------------------- ngspice netlist
    def gate_lines(self, gates, T, tr=1e-12):
        out = []
        for g in self.gates:
            sch = gates.get(g, 0)
            srcs = []
            if np.isscalar(sch):
                srcs.append('DC %d' % (1 if sch else 0))
            else:
                for (a, b) in sch:
                    w = b - a
                    if w <= 0:
                        continue
                    if w >= T * (1 - 1e-12):
                        srcs.append('DC 1')
                        continue
                    a = a - math.floor(a / T) * T
                    td = a - tr / 2
                    if td < 0:
                        td += T
                    srcs.append('PULSE(0 1 %.17g %.3g %.3g %.17g %.17g)' % (td, tr, tr, w - tr, T))
                    t_on_prev = td + tr / 2 - T
                    t_off_prev = t_on_prev + w
                    if t_off_prev > tr:
                        srcs.append('PWL(0 1 %.17g 1 %.17g 0)' % (t_off_prev - tr / 2,
                                                                  t_off_prev + tr / 2))
            if not srcs:
                srcs = ['DC 0']
            nodes = ['G_%s' % g] + ['G_%s_%d' % (g, i) for i in range(1, len(srcs))] + ['0']
            for i, s in enumerate(srcs):
                out.append('VG_%s_%d %s %s %s' % (g, i, nodes[i], nodes[i + 1], s))
        return out

    def netlist(self, path, T, gates, x0, nper, vecs, nsave=2, tmax_div=4000, reltol=1e-6,
                method='gear', extra_opts='', tstep_div=None):
        """write an ngspice netlist: transient from the state x0 ({pwlsim state: value}) over nper
        periods, wrdata of the last nsave periods for the ngspice vectors 'vecs'."""
        L = ['* %s -- verify_pwlsim_common.Dual (independent device models)' % self.title]
        for ln in self.lines:
            if isinstance(ln, tuple):
                kind, txt, st = ln
                L.append('%s IC=%.17g' % (txt, x0.get(st, 0.0)))
            else:
                L.append(ln)
        L += self.gate_lines(gates, T)
        L += sorted(set(self.models))
        t_end = nper * T
        tstep = T / (tstep_div or tmax_div)
        L.append('.options reltol=%g abstol=1e-12 vntol=1e-9 chgtol=1e-20 method=%s itl4=500 %s'
                 % (reltol, method, extra_opts))
        L.append('.control')
        L.append('set filetype=ascii')
        L.append('set wr_singlescale')
        L.append('set wr_vecnames')
        L.append('option numdgt=15')
        sv = []
        for v_ in vecs:
            if v_.startswith('v(') and ',' not in v_:
                sv.append(v_[2:-1])
            elif v_.startswith('i('):
                sv.append(v_[2:-1].lower() + '#branch')
        L.append('save ' + ' '.join(sv))       # keeps ngspice memory bounded on long runs
        L.append('tran %.6g %.17g %.17g %.6g uic' % (tstep, t_end, t_end - nsave * T,
                                                    T / tmax_div))
        dat = os.path.splitext(os.path.basename(path))[0] + '.dat'
        L.append('wrdata %s %s' % (dat, ' '.join(vecs)))
        L.append('quit')
        L.append('.endc')
        L.append('.end')
        with open(path, 'w') as f:
            f.write('\n'.join(L) + '\n')
        return path


def run_ngspice(cir, timeout=3600):
    d = os.path.dirname(cir)
    t0 = time.perf_counter()
    p = subprocess.run([str(TP.require('ngspice')), '-b', os.path.basename(cir)], cwd=d, capture_output=True,
                       text=True, timeout=timeout)
    dt = time.perf_counter() - t0
    log = os.path.splitext(cir)[0] + '.log'
    with open(log, 'w', encoding='utf-8', errors='replace') as f:
        f.write(p.stdout)
        f.write('\n---- stderr ----\n')
        f.write(p.stderr)
    return p.returncode, dt, p.stdout + p.stderr


def read_wrdata(path):
    """wrdata ascii with wr_singlescale + wr_vecnames -> dict name -> array (incl. 'time')"""
    with open(path) as f:
        head = f.readline().split()
    d = np.loadtxt(path, skiprows=1)
    out = {}
    for j, h in enumerate(head):
        out[h] = d[:, j]
    return out


# =============================================================================================
# waveform metrics from ngspice data (trapezoid on ngspice's own time points)
# =============================================================================================
def window(dat, t0, t1):
    t = dat['time']
    m = (t >= t0 - 1e-18) & (t <= t1 + 1e-18)
    return {k: v[m] for k, v in dat.items()}


def sp_avg(t, y):
    return np.trapz(y, t) / (t[-1] - t[0])


def sp_rms(t, y):
    return math.sqrt(max(np.trapz(y * y, t) / (t[-1] - t[0]), 0.0))


def crossings(t, y, level=0.0, direction=0):
    """linear-interpolated crossing times of y through level (direction +1 rising, -1 falling)"""
    s = y - level
    out = []
    for i in range(len(t) - 1):
        a, b = s[i], s[i + 1]
        if a == 0 and b == 0:
            continue
        if (a < 0 <= b and direction >= 0) or (a > 0 >= b and direction <= 0):
            if b != a:
                out.append(t[i] + (t[i + 1] - t[i]) * (-a) / (b - a))
    return np.array(out)


def rel(a, b, floor=0.0):
    return abs(a - b) / max(abs(b), floor, 1e-300)


def write_json(path, obj):
    def conv(o):
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)
    with open(path, 'w') as f:
        json.dump(obj, f, indent=1, default=conv)


# =============================================================================================
# candidate fixes (diagnostic only; used to confirm root causes -- the engine file is not modified)
# =============================================================================================
import contextlib  # noqa: E402


@contextlib.contextmanager
def candidate_fixes(project=True, band=True):
    """temporarily monkeypatch pwlsim.Simulator:
    project: repeat the constraint projection twice after the (unchanged) strict check
             (root cause LCC-A: single pass leaves ~eps*cond(C W^-1 C^T) of the violation);
    band:    on-state current band of each diode += voltage band / r_on (root cause of
             'no consistent diode configuration': V and I bands use unrelated global scales)."""
    S = P.Simulator
    orig_p, orig_v = S._project, S._violations

    def project2(self, a, z, Jz, strict, t=None):
        z, Jz = orig_p(self, a, z, Jz, strict, t)
        for _ in range(2):
            z, Jz = orig_p(self, a, z, Jz, False, t)
        return z, Jz

    def violations2(self, a, z, key):
        net = self.net
        nsw, nd = net.nsw, net.nd
        if nd == 0:
            return np.zeros(0, dtype=int)
        R_, F_ = P._RTOL_R, P._FLOOR
        az = np.abs(z)
        f = a.M @ z
        af = np.abs(f)
        di, dv = a.Ydi @ z, a.Ydv @ z
        did, dvd = a.Ydi @ f, a.Ydv @ f
        sc = self._scales_vi
        dt = self.tol_t
        ti = R_ * (a.Ydi_abs @ az) + (F_ * sc[1] if sc is not None else 0.0)
        tv = R_ * (a.Ydv_abs @ az) + (F_ * sc[0] if sc is not None else 0.0)
        capi = 1e-6 * sc[1] if sc is not None else 0.0
        capv = 1e-6 * sc[0] if sc is not None else 0.0
        bi = ti + np.minimum(np.abs(did) * dt, capi)
        bv = tv + np.minimum(np.abs(dvd) * dt, capv)
        bi = bi + bv / np.maximum(net.d_ron, 1e-300)          # <- the change
        tdi, tdv = R_ * (a.Ydi_abs @ af), R_ * (a.Ydv_abs @ af)
        on = np.asarray(key[nsw:nsw + nd], dtype=bool)
        rec = np.zeros(nd, dtype=bool)
        if np.any(net.d_xq >= 0):
            sel = net.d_xq >= 0
            q = np.zeros(nd)
            q[sel] = z[net.d_xq[sel]]
            rec = sel & (q > 0)
        von = on & ~rec & ((di < -bi) | ((di <= bi) & (did < -tdi)))
        voff = ~on & ((dv > bv) | ((dv >= -bv) & (dvd > tdv)))
        return np.nonzero(von | voff)[0]

    try:
        if project:
            S._project = project2
        if band:
            S._violations = violations2
        yield
    finally:
        S._project, S._violations = orig_p, orig_v
