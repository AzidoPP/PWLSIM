# -*- coding: utf-8 -*-
"""pwlx.simplis_bridge -- SIMPLIS (SIMetrix/SIMPLIS 8.40 standalone solver) bridge for pwlsim circuits.

Purpose:
  1. export(): translate a pwlsim Circuit and its gate schedule (or an analog modulator) into a self-contained
     SIMPLIS deck (.TRAN, .POP with a well-defined trigger gate, .AC after POP), with a name map so that results come
     back under the pwlsim names;
  2. run(): run the standalone solver in a fresh task-owned directory, parse .t2 / .f2 / .init / .err / .dbg, record
     the solver banner, wall time and deck hash;
  3. cross_check(): the same circuit and operating point by pwlsim steady_state and SIMPLIS POP (states, averages,
     rms, peaks, every element's dissipation, waveforms);
  4. small_signal(): POP + AC of control-to-output / line-to-output transfer functions with modulators built from
     SIMPLIS primitives (sawtooth + comparator PWM, phase shift, VCO), and helpers for the low-frequency check by
     finite differences of pwlsim steady states (pwl_fd_gain), steps (step_compare) and exact responses at the
     excitation frequency (pwl_sine_response: pwlsim; simplis_sine_response: SIMPLIS transient with a SIN control);
  5. export_design(): the hand-over deck of a final design (comment header with the maps, JSON sidecar).

Element mapping (pwlsim -> SIMPLIS; the writer functions state the exactness of each):
  R -> R (R = 0 allowed, R = inf omitted), C -> C (IC), CQ -> !C with a PWLC model (same breakpoints), L -> L (IC; the
  diagonal of a K matrix replaces the value), K -> M-La-Lb mutual inductances (henries), XF -> !T ideal transformer
  (+ 0 V sense source per winding for the winding currents), V / I -> DC sources, SW -> S with a VCSW model driven by
  a 0/5 V gate node, D -> !R VPWLR two-segment resistor through the exact intersection of pwlsim's off and on
  branches; D with tau -> charge-control emulation (sense source, CCCS-driven integrator dq/dt = i - q/tau, two
  comparators and an OR gate driving a simple transistor switch with VSAT = V_F, RSAT = r_on) or plain VPWLR
  (tau_model='none').  Node names become integers (SIMPLIS syntax) with .NODE_MAP aliases.

Only the standalone solver is used (simplis.exe deck -f); the SIMetrix GUI is never started.
State-triggered pwlsim gating (Simulator.add_trigger) is not translated: export(sim=), cross_check, step_compare,
pwl_fd_gain, pwl_sine_response and bode_points refuse a Simulator / Result with triggers (ExportError); small_signal
and export(ckt, ...) receive no Simulator and cannot detect them.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import warnings

import numpy as np

from pwlsim.constants import PACKAGE_VERSION as __version__  # noqa: E402  (the package version)
from pwlx.analysis._common import restored
from pwlx.netlist.export_common import unwritable

# run() defaults that a sweep can change for all runs it makes (e.g. RUN_DEFAULTS['keep_tables'] = False)
RUN_DEFAULTS = dict(keep_tables=True)
POP_CONVERGENCE_RANGE = (1e-14, 1e-6)   # '.POP ... CONVERGENCE=c' accepted by 8.40 (outside: error 1050; 0: 1049)
CLAIM_FILE = "simplis_bridge.claim"     # marker that claims a run directory for one run() call (O_EXCL)
LOGIC_V = 5.0                 # logic high level of every generated gate / control signal
R_MIN_DEFAULT = 1e-6          # floor for r_on = 0 (SIMPLIS needs RON / slopes > 0)
R_MAX_DEFAULT = 1e12          # ceiling for r_off = inf
R_OPEN = 1e15                 # open state of the switch of an emulated tau diode (R_off is a separate resistor)
_LINE_MAX = 150               # SIMPLIS: lines <= 160 characters, fields <= 80


# =============================================================================================================
# errors
# =============================================================================================================
class SimplisError(Exception):
    """base class of the bridge's errors"""


class ExportError(SimplisError):
    """a circuit / schedule that cannot be translated"""


class SolverError(SimplisError):
    """the solver failed (syntax error, POP failure, timeout ...); .run holds the SimplisRun with the messages"""

    def __init__(self, msg, run=None):
        super().__init__(msg)
        self.run = run


class SolverNotFound(SimplisError):
    pass


# =============================================================================================================
# solver discovery
# =============================================================================================================
def solver_path(exe=None):
    """path of simplis.exe: the argument `exe` if given, else the environment variable SIMPLIS_EXE if set, else the
    installation found by pwlx.toolpaths (tools.local.json, PATH).  None if the selected file does not exist: an
    explicitly named solver (argument or SIMPLIS_EXE) that is missing is never replaced by another one."""
    if exe:
        return os.path.abspath(exe) if os.path.isfile(exe) else None
    env = os.environ.get("SIMPLIS_EXE")
    if env:
        return os.path.abspath(env) if os.path.isfile(env) else None
    from pwlx import toolpaths
    found = toolpaths.simplis()
    return os.path.abspath(found) if found else None


def available(exe=None):
    """True if the standalone solver exists (tests skip cleanly otherwise)"""
    return solver_path(exe) is not None


# =============================================================================================================
# formatting
# =============================================================================================================
def fnum(x):
    """SIMPLIS floating-point entry: shortest round-trip repr, exponent of at most two digits, no leading '+'."""
    x = float(x)
    if not math.isfinite(x):
        raise ExportError("non-finite number %r cannot be written to a SIMPLIS deck" % x)
    if x == 0.0 or abs(x) < 1e-99:
        return "0"
    if abs(x) >= 1e100:
        raise ExportError("number %r too large for a SIMPLIS deck (exponent > 2 digits)" % x)
    s = repr(x)
    if "e" in s:
        m, e = s.split("e")
        if m.endswith(".0"):
            m = m[:-2]
        s = "%se%s%02d" % (m, "-" if int(e) < 0 else "+", abs(int(e)))
    elif s.endswith(".0"):
        s = s[:-2]
    return s


def _wrap(fields):
    """join fields into lines <= _LINE_MAX characters with '+' continuation lines"""
    lines, cur = [], ""
    for f in fields:
        f = str(f)
        if len(f) > 80:
            raise ExportError("SIMPLIS field longer than 80 characters: %r" % f)
        if not cur:
            cur = f
        elif len(cur) + 1 + len(f) <= _LINE_MAX:
            cur += " " + f
        else:
            lines.append(cur)
            cur = "+ " + f
    if cur:
        lines.append(cur)
    return "\n".join(lines)


def _sanitize(name):
    s = re.sub(r"[^A-Za-z0-9_]", "_", str(name))
    return s or "x"


# =============================================================================================================
# deck builder: names, nodes, lines
# =============================================================================================================
class _Builder(object):
    """collects device / model / control lines and keeps the name maps unique"""

    def __init__(self, title):
        self.title = title.replace("\n", " ")[:150]
        self.lines = []           # device lines (and comments)
        self.models = []          # .MODEL statements
        self.models_key = {}      # parameter tuple -> model name (dedupe)
        self.controls = []        # .OPTIONS / .PRINT / analyses (written first)
        self.used_dev = set()     # lower-case full device names
        self.used_mod = set()
        self.node_num = {"0": 0}  # node key -> integer
        self.physical_nodes = set()
        self.aux_keys = {}
        self.num_node = {0: "0"}
        self.alias = {}           # node key -> NODE_MAP alias
        self.used_alias = set()
        self.next_node = 1
        self.src_nodes = {}       # control / line input source device -> (n+, n-) integers

    # ---- nodes
    def node(self, key, alias=None):
        """integer of node `key` (pwlsim node name or internal key); creates it with an optional alias"""
        key = str(key)
        if key.lower() in ("0", "gnd"):
            return 0
        if key not in self.node_num:
            n = self.next_node
            self.next_node += 1
            self.node_num[key] = n
            self.num_node[n] = key
            if alias is not None:
                a = _sanitize(alias)
                if not re.search(r"[A-Za-z]", a):
                    a = "N" + a
                base, k = a, 2
                while a.lower() in self.used_alias:
                    a = "%s_%d" % (base, k)
                    k += 1
                self.used_alias.add(a.lower())
                self.alias[key] = a
        return self.node_num[key]

    def auxiliary(self, name, alias=None):
        """Allocate a control-network node in a namespace disjoint from circuit terminals."""
        if name not in self.aux_keys:
            key = name
            while key in self.physical_nodes or key in self.node_num:
                key = "~" + key
            self.aux_keys[name] = key
        return self.node(self.aux_keys[name], alias)

    def internal(self, hint):
        """a new internal node (no alias)"""
        key = "~%s~%d" % (hint, self.next_node)
        return self.auxiliary(key)

    # ---- devices / models
    def dev(self, kw, name):
        """unique SIMPLIS device name for keyword kw ('R', 'L', 'C', 'V', 'I', 'E', 'G', 'H', 'F', 'S', 'Q', '!R',
        '!C', '!T', '!D') and pwlsim name `name`: names that already start with a one-letter keyword keep it, with
        the keyword letter upper-cased -- SIMPLIS prints every device name with its keyword part upper-cased and
        the rest as written ('vin' -> I(Vin), '!rd1' -> I(!Rd1); spice/fix_simplis/exp/x02_name_case.py), so the
        deck names then equal the names in the .t2 / .init files"""
        base = _sanitize(name)
        if len(kw) == 1 and base[:1].upper() == kw.upper() and len(base) > 1:
            full = kw.upper() + base[1:]
        else:
            full = kw + base
        if len(full) > 60:
            full = full[:48] + "_" + hashlib.md5(full.encode()).hexdigest()[:8]
        cand, k = full, 2
        while cand.lower() in self.used_dev:
            cand = "%s_%d" % (full, k)
            k += 1
        self.used_dev.add(cand.lower())
        return cand

    def model(self, mtype, params, hint="M"):
        """.MODEL line (deduplicated by type + parameters); returns the model name"""
        items = tuple((k, params[k]) for k in params)
        key = (mtype, tuple((k, fnum(v) if isinstance(v, (int, float, np.floating)) and not isinstance(v, bool)
                             else str(v)) for k, v in items))
        if key in self.models_key:
            return self.models_key[key]
        base = "M" + _sanitize(hint)
        name, k = base, 2
        while name.lower() in self.used_mod:
            name = "%s_%d" % (base, k)
            k += 1
        self.used_mod.add(name.lower())
        fields = [".MODEL", name, mtype]
        for kk, vv in key[1]:
            fields.append("%s=%s" % (kk, vv))
        self.models.append(_wrap(fields))
        self.models_key[key] = name
        return name

    def add(self, *fields):
        self.lines.append(_wrap([str(f) for f in fields]))

    def comment(self, text):
        for ln in str(text).splitlines():
            self.lines.append("* " + ln)

    def text(self):
        out = [self.title if self.title.startswith("*") else "* " + self.title]
        out += self.controls
        for k in sorted(self.alias, key=lambda q: self.node_num[q]):
            out.append(".NODE_MAP %s %d" % (self.alias[k], self.node_num[k]))
        out += self.lines
        out += self.models
        out.append(".END")
        return "\n".join(out) + "\n"


# =============================================================================================================
# Deck
# =============================================================================================================
class Deck(object):
    """an exported SIMPLIS deck plus everything needed to read its results under the pwlsim names.

    Attributes: text, sha256, T (nominal period), t_trig (pwlsim time of the POP trigger, the time origin of the POP
    waveforms), analyses, node_num / num_node / alias (pwlsim node <-> integer <-> .NODE_MAP alias), dev (pwlsim
    element -> SIMPLIS device), el (pwlsim element -> dict(kind, n1, n2, ...)), xf_sense (winding output -> sense
    source), ctrl (control inputs: name -> dict(node, dc, source, gain, unit)), ac_input, trigger (gate name),
    notes (model differences of this deck), params (export arguments)."""

    def __init__(self, b, **kw):
        self.text = b.text()
        self.sha256 = hashlib.sha256(self.text.encode("ascii", "replace")).hexdigest()
        self.node_num = dict(b.node_num)
        self.num_node = dict(b.num_node)
        self.alias = dict(b.alias)
        for k, v in kw.items():
            setattr(self, k, v)

    def write(self, path):
        with open(path, "w", encoding="ascii", errors="replace", newline="\n") as fh:
            fh.write(self.text)
        return path

    # ---- column names of a node / device in the SIMPLIS output tables
    def node_column(self, node):
        node = str(node)
        if node.lower() in ("0", "gnd"):
            return None
        if node not in self.node_num:
            raise SimplisError("unknown node %r" % node)
        if node in self.alias:
            return "V(#%s)" % self.alias[node]
        return "V(%d)" % self.node_num[node]

    def column_aliases(self, node):
        """both spellings (mapped and numbered) of a node column"""
        if str(node) not in self.node_num:
            raise SimplisError("node %r is not part of the deck" % node)
        n = self.node_num[str(node)]
        out = ["V(%d)" % n]
        if str(node) in self.alias:
            out.insert(0, "V(#%s)" % self.alias[str(node)])
        return out

    def summary(self):
        return dict(sha256=self.sha256, T=self.T, t_trig=self.t_trig, analyses=self.analyses,
                    n_nodes=len(self.node_num) - 1, n_devices=len(self.dev), notes=list(self.notes),
                    trigger=self.trigger, ctrl={k: {kk: vv for kk, vv in v.items() if kk != "lines"}
                                                for k, v in self.ctrl.items()})


# =============================================================================================================
# element translation
# =============================================================================================================
def _state_value(x0, names, key, default):
    """value of state `key` in x0 (vector over names, or dict), else default"""
    if x0 is None:
        return default
    if isinstance(x0, dict):
        v = x0.get(key, default)
        return None if v is None else float(v)
    try:
        i = names.index(key)
    except ValueError:
        return default
    return float(x0[i])


def _cq_v_of_q(qv, q):
    v, qq = qv[:, 0], qv[:, 1]
    s = int(np.searchsorted(qq, q, side="right")) - 1
    s = min(max(s, 0), len(v) - 2)
    c = (qq[s + 1] - qq[s]) / (v[s + 1] - v[s])
    return float(v[s] + (q - qq[s]) / c)


def _cq_q_of_v(qv, v):
    vv, qq = qv[:, 0], qv[:, 1]
    s = int(np.searchsorted(vv, v, side="right")) - 1
    s = min(max(s, 0), len(vv) - 2)
    c = (qq[s + 1] - qq[s]) / (vv[s + 1] - vv[s])
    return float(qq[s] + c * (v - vv[s]))


def diode_vpwlr(vf, ron, roff, r_min=R_MIN_DEFAULT, r_max=R_MAX_DEFAULT):
    """VPWLR two-segment model of pwlsim's diode: off i = v / r_off (through the origin), on i = (v - v_F) / r_on.
    The breakpoint is the exact intersection v* = v_F r_off / (r_off - r_on) of the two branches, so each branch is
    reproduced exactly; pwlsim switches at v = v_F / i = 0 instead, i.e. inside a band of width v_F r_on / r_off
    where the currents differ by at most v_F / r_off.  Returns dict(params, v_break, ron, roff)."""
    ron = max(float(ron), r_min)
    roff = min(float(roff), r_max)
    if not roff > ron:
        raise ExportError("diode with r_off <= r_on")
    vb = float(vf) * roff / (roff - ron)
    ib = vb / roff
    d = max(1.0, abs(vb))
    p = dict(NSEG=2, X0=vb - d, Y0=(vb - d) / roff, X1=vb, Y1=ib, X2=vb + d, Y2=ib + d / ron)
    return dict(params=p, v_break=vb, ron=ron, roff=roff)


def _emit_circuit(b, ckt, x0, x_names, r_min, r_max, tau_model, xf_sense, hyst_v, notes, gate_node, skip=()):
    """translate every element of ckt; returns (dev map, element info, xf sense map, tau-diode aux info)"""
    import pwlsim as P  # noqa: F401  (only for the error classes / naming conventions)
    els = [e for e in ckt.elements if e.name not in skip]
    kmat = {}
    for e in els:
        if e.kind == "K":
            for j, ln in enumerate(e.p["lnames"]):
                kmat[ln] = float(np.asarray(e.val, float)[j, j])
    dev, info, sense, aux = {}, {}, {}, {}
    # nodes first in element order (stable numbering), every pwlsim node gets a .NODE_MAP alias
    for e in els:
        if e.kind == "XF":
            for (a, c, _) in e.val:
                b.node(a, alias=a)
                b.node(c, alias=c)
        elif e.kind != "K":
            b.node(e.n1, alias=e.n1)
            b.node(e.n2, alias=e.n2)
    nfloor = dict(ron=0, roff=0)
    for e in els:
        k = e.kind
        if k == "R":
            if e.val == math.inf:
                info[e.name] = dict(kind="R", n1=e.n1, n2=e.n2, open=True)
                notes.append("%s: R = inf omitted (open), its current is 0" % e.name)
                continue
            nm = b.dev("R", e.name)
            b.add(nm, b.node(e.n1), b.node(e.n2), fnum(e.val))
            dev[e.name] = nm
            info[e.name] = dict(kind="R", n1=e.n1, n2=e.n2, R=float(e.val))
        elif k == "C":
            v0 = _state_value(x0, x_names, e.name + ".v", e.p.get("v0", 0.0))
            nm = b.dev("C", e.name)
            b.add(nm, b.node(e.n1), b.node(e.n2), fnum(e.val), "IC=" + fnum(v0))
            dev[e.name] = nm
            info[e.name] = dict(kind="C", n1=e.n1, n2=e.n2, C=float(e.val))
        elif k == "CQ":
            qv = np.asarray(e.val, float)
            if len(qv) == 2:
                qv = np.array([qv[0], 0.5 * (qv[0] + qv[1]), qv[1]])
            if len(qv) - 1 > 255:
                raise ExportError("%s: %d PWL segments, SIMPLIS PWLC allows 2..255" % (e.name, len(qv) - 1))
            q0 = _state_value(x0, x_names, e.name + ".q", None)
            v0 = e.p.get("v0", 0.0) if q0 is None else _cq_v_of_q(qv, q0)
            par = {"NSEG": len(qv) - 1}
            for j, (vk, qk) in enumerate(qv):
                par["X%d" % j] = vk
                par["Y%d" % j] = qk
            mn = b.model("PWLC", par, hint=e.name)
            nm = b.dev("!C", e.name)
            b.add(nm, b.node(e.n1), b.node(e.n2), mn, "IC=" + fnum(v0))
            dev[e.name] = nm
            info[e.name] = dict(kind="CQ", n1=e.n1, n2=e.n2, qv=qv)
        elif k == "L":
            Lv = kmat.get(e.name, float(e.val))
            i0 = _state_value(x0, x_names, e.name + ".i", e.p.get("i0", 0.0))
            nm = b.dev("L", e.name)
            b.add(nm, b.node(e.n1), b.node(e.n2), fnum(Lv), "IC=" + fnum(i0))
            dev[e.name] = nm
            info[e.name] = dict(kind="L", n1=e.n1, n2=e.n2, L=Lv)
        elif k == "K":
            info[e.name] = dict(kind="K", lnames=list(e.p["lnames"]))
        elif k == "XF":
            nm = b.dev("!T", e.name)
            fields = [nm, "N_WIND=%d" % len(e.val)]
            ws = []
            for j, (a, c, N) in enumerate(e.val):
                na = b.node(a)
                if xf_sense:
                    sn = b.dev("V", "%s_w%d" % (e.name, j))
                    nx = b.internal("%s_w%d" % (e.name, j))
                    b.add(sn, na, nx, "DC", "0")
                    sense["%s.w%d" % (e.name, j)] = sn
                    na = nx
                nc = b.node(c)
                if N > 0:
                    fields += [na, nc, "N%d=%s" % (j + 1, fnum(N))]
                else:
                    fields += [nc, na, "N%d=%s" % (j + 1, fnum(-N))]
                ws.append((a, c, float(N)))
            b.add(*fields)
            dev[e.name] = nm
            info[e.name] = dict(kind="XF", windings=ws)
        elif k == "V":
            nm = b.dev("V", e.name)
            b.add(nm, b.node(e.n1), b.node(e.n2), "DC", fnum(e.val))
            dev[e.name] = nm
            info[e.name] = dict(kind="V", n1=e.n1, n2=e.n2, value=float(e.val))
        elif k == "I":
            nm = b.dev("I", e.name)
            b.add(nm, b.node(e.n1), b.node(e.n2), "DC", fnum(e.val))
            dev[e.name] = nm
            info[e.name] = dict(kind="I", n1=e.n1, n2=e.n2, value=float(e.val))
        elif k == "SW":
            ron, roff = float(e.p["ron"]), float(e.p["roff"])
            if ron < r_min:
                nfloor["ron"] += 1
            if roff > r_max:
                nfloor["roff"] += 1
            mn = b.model("VCSW", dict(RON=max(ron, r_min), ROFF=min(roff, r_max), TH=0.5 * LOGIC_V,
                                      HYSTWD=0.2 * LOGIC_V, LOGIC="POS"), hint="SW_" + e.name)
            nm = b.dev("S", e.name)
            g = gate_node(e.p["gate"])
            b.add(nm, b.node(e.n1), b.node(e.n2), g, 0, mn, "IC=OPEN")
            dev[e.name] = nm
            info[e.name] = dict(kind="SW", n1=e.n1, n2=e.n2, ron=max(ron, r_min), roff=min(roff, r_max),
                                gate=e.p["gate"])
        elif k == "D":
            ron, roff, vf, tau = float(e.p["ron"]), float(e.p["roff"]), float(e.p["vf"]), e.p.get("tau")
            if ron < r_min:
                nfloor["ron"] += 1
            if roff > r_max:
                nfloor["roff"] += 1
            if tau is not None and tau_model == "charge":
                dd = _emit_tau_diode(b, e, x0, x_names, r_min, r_max, hyst_v)
                dev[e.name] = dd["sense"]
                aux[e.name] = dd
                info[e.name] = dict(kind="D", n1=e.n1, n2=e.n2, vf=vf, ron=max(ron, r_min),
                                    roff=min(roff, r_max), tau=float(tau), model="charge")
                continue
            m = diode_vpwlr(vf, ron, roff, r_min, r_max)
            mn = b.model("VPWLR", m["params"], hint="D_" + e.name)
            nm = b.dev("!R", e.name)
            b.add(nm, b.node(e.n1), b.node(e.n2), mn, "IC=1")
            dev[e.name] = nm
            info[e.name] = dict(kind="D", n1=e.n1, n2=e.n2, vf=vf, ron=m["ron"], roff=m["roff"],
                                tau=(None if tau is None else float(tau)),
                                model="vpwlr" if tau is None else "vpwlr_no_recovery")
            if tau is not None:
                notes.append("%s: tau = %.4g s not represented (tau_model='none'): no reverse recovery" % (e.name, tau))
        else:
            raise ExportError("element %s of kind %s not translated" % (e.name, k))
    # mutual inductances after all inductors exist
    for e in els:
        if e.kind != "K":
            continue
        Lm = np.asarray(e.val, float)
        ln = e.p["lnames"]
        for a in range(len(ln)):
            for c in range(a + 1, len(ln)):
                if Lm[a, c] != 0.0:
                    b.lines.append("M-%s-%s %s" % (dev[ln[a]], dev[ln[c]], fnum(Lm[a, c])))
    if nfloor["ron"]:
        notes.append("%d switch / diode on-resistances below r_min = %g ohm raised to r_min" % (nfloor["ron"], r_min))
    if nfloor["roff"]:
        notes.append("%d off-resistances above r_max = %g ohm lowered to r_max" % (nfloor["roff"], r_max))
    return dev, info, sense, aux


def _print_vars(prints, b, info, dev, sense, aux, probe_info):
    """SIMPLIS .PRINT variables for a list of pwlsim expressions (node voltages V(n) by number, device currents)"""
    out = []

    def add(v):
        if v not in out:
            out.append(v)

    def node(n):
        if str(n).lower() not in ("0", "gnd"):
            add("V(%d)" % b.node(n))
    for ex in prints:
        if isinstance(ex, str) and ex.startswith("probe:"):
            add("V(%d)" % probe_info[ex[6:]]["node"])
            continue
        if isinstance(ex, str) and (ex.startswith("V(") or ex.startswith("I(")) and ex not in ("V(", "I("):
            add(ex)
            continue
        for name, _ in _parse_expr(ex):
            if name == "1":
                continue
            m = re.match(r"^v\((.+)\)$", name, re.I)
            if m:
                node(m.group(1).strip())
                continue
            m = re.match(r"^(.+)\.w(\d+)\.([vi])$", name)
            if m and m.group(1) in info and info[m.group(1)]["kind"] == "XF":
                a_, c_, _ = info[m.group(1)]["windings"][int(m.group(2))]
                if m.group(3) == "v":
                    node(a_)
                    node(c_)
                else:
                    add("I(%s)" % sense["%s.w%s" % (m.group(1), m.group(2))])
                continue
            m = re.match(r"^(.+)\.([viq])$", name)
            if not m or m.group(1) not in info:
                raise ExportError("print: unknown output %r" % name)
            el, what = m.group(1), m.group(2)
            e = info[el]
            if what in ("v", "q"):
                node(e["n1"])
                node(e["n2"])
                if what == "q" and e["kind"] == "D" and e.get("model") == "charge":
                    add("V(%d)" % aux[el]["nq"])
            elif e["kind"] == "D" and e.get("model") == "charge":
                add("I(%s)" % aux[el]["sense"])
                add("I(%s)" % aux[el]["off_switch"])
            elif not (e["kind"] == "R" and e.get("open")):
                add("I(%s)" % dev[el])
    return out


def _logic_models(b, hyst_logic=None, delay=0.0, hint=""):
    """the classic SIMPLIS logic models used by the generated control networks (0 / LOGIC_V levels)"""
    h = 0.2 * LOGIC_V if hyst_logic is None else hyst_logic
    common = dict(VOL=0.0, VOH=LOGIC_V, RIN=1e12, ROUT=1.0)
    return dict(
        INV=b.model("INV", dict(TH=0.5 * LOGIC_V, HYSTWD=h, DELAY=0.0, **common), hint="INV"),
        AND2=b.model("AND2", dict(TH=0.5 * LOGIC_V, HYSTWD=h, LOGIC="POS", DELAY=0.0, **common), hint="AND2"),
        OR2=b.model("OR2", dict(TH=0.5 * LOGIC_V, HYSTWD=h, LOGIC="POS", DELAY=0.0, **common), hint="OR2"),
    )


def _comp_model(b, hyst, delay=0.0, hint="CMP"):
    return b.model("COMP", dict(HYSTWD=hyst, DELAY=delay, VOL=0.0, VOH=LOGIC_V, RIN=1e12, ROUT=1.0), hint=hint)


def _emit_tau_diode(b, e, x0, x_names, r_min, r_max, hyst_v):
    """charge-control diode of pwlsim (on: v = v_F + r_on i, dq/dt = i - q/tau; off: i = v / r_off; turn-on at
    v_ak = v_F, turn-off when q reaches 0) from SIMPLIS primitives:
      on branch:  a -- V_s (0 V sense) -- x -- switch (closed: V_F + r_on, Q LEVEL=1 VSAT=V_F; S VCSW if V_F = 0;
                  open: R_open = 1e15 ohm) -- k
      off branch: a -- R_off -- y -- switch S_off (closed while the diode is off, R = max(1e-9 r_off, 1e-6) ohm;
                  open: R_open) -- k
      integrator: F (gain 1 from V_s) into C_q = tau (F) || R_q = 1 ohm  ->  v_q = q / tau  (dq/dt = i - q/tau)
      on = OR( v_ak - V_F >= +h_v/2 ,  v_q >= +h_q/2 )  (comparators, hysteresis h, no delay)
    The switch therefore closes at v_ak = V_F + h_v/2 and opens at q = -h_q tau/2 (pwlsim: V_F and 0); the on state
    has no R_off in parallel (residual leaks v / 1e15 ohm).  D.i = I(V_s) + I(S_off)."""
    tau = float(e.p["tau"])
    vf, ron, roff = float(e.p["vf"]), max(float(e.p["ron"]), r_min), min(float(e.p["roff"]), r_max)
    na, nk = b.node(e.n1), b.node(e.n2)
    vs = b.dev("V", e.name + "_s")
    nx = b.internal(e.name + "_x")
    b.add(vs, na, nx, "DC", "0")
    nctl = b.internal(e.name + "_on")
    if vf > 0:
        mq = b.model("VCQPOS", dict(VSAT=vf, RSAT=ron, ROFF=R_OPEN, GAIN=1.0, TH=0.5 * LOGIC_V,
                                    HYSTWD=0.2 * LOGIC_V, LOGIC="POS", LEVEL=1), hint="QD_" + e.name)
        qs = b.dev("Q", e.name + "_sw")
    else:
        mq = b.model("VCSW", dict(RON=ron, ROFF=R_OPEN, TH=0.5 * LOGIC_V, HYSTWD=0.2 * LOGIC_V, LOGIC="POS"),
                     hint="SD_" + e.name)
        qs = b.dev("S", e.name + "_sw")
    b.add(qs, nx, nk, nctl, 0, mq, "IC=OPEN")
    ro = b.dev("R", e.name + "_off")
    ny = b.internal(e.name + "_y")
    b.add(ro, na, ny, fnum(roff))
    so = b.dev("S", e.name + "_off")
    mso = b.model("VCSW", dict(RON=max(1e-9 * roff, 1e-6), ROFF=R_OPEN, TH=0.5 * LOGIC_V, HYSTWD=0.2 * LOGIC_V,
                               LOGIC="NEG"), hint="SOFF")
    b.add(so, ny, nk, nctl, 0, mso, "IC=CLOSE")
    # charge integrator
    nq = b.internal(e.name + "_q")
    q0 = _state_value(x0, x_names, e.name + ".q", e.p.get("q0", 0.0))
    fq = b.dev("F", e.name + "_q")
    b.add(fq, 0, nq, vs, "1")
    cq = b.dev("C", e.name + "_q")
    b.add(cq, nq, 0, fnum(tau), "IC=" + fnum(q0 / tau))
    rq = b.dev("R", e.name + "_q")
    b.add(rq, nq, 0, "1")
    # v_ak - V_F comparator (buffered by a VCVS: no load on the power circuit)
    nak = b.internal(e.name + "_ak")
    ea = b.dev("E", e.name + "_ak")
    b.add(ea, nak, 0, na, nk, "1")
    nvf = b.internal(e.name + "_vf")
    vv = b.dev("V", e.name + "_vf")
    b.add(vv, nvf, 0, "DC", fnum(vf))
    h_v = hyst_v if hyst_v else max(1e-9 * max(abs(vf), 1.0), 1e-12)
    h_q = 1e-12
    mcv = _comp_model(b, h_v, hint="CMPV")
    mcq = _comp_model(b, h_q, hint="CMPQ")
    lm = _logic_models(b)
    s1 = b.internal(e.name + "_s1")
    s2 = b.internal(e.name + "_s2")
    d1 = b.dev("!D", e.name + "_von")
    b.add(d1, s1, 0, nak, nvf, mcv, "IC=0")
    d2 = b.dev("!D", e.name + "_qon")
    b.add(d2, s2, 0, nq, 0, mcq, "IC=0")
    d3 = b.dev("!D", e.name + "_or")
    b.add(d3, nctl, 0, s1, s2, lm["OR2"], "IC=0")
    return dict(sense=vs, switch=qs, roff_dev=ro, off_switch=so, cq=cq, nq=nq, tau=tau, h_v=h_v, h_q=h_q,
                roff=roff)


# =============================================================================================================
# gate schedules: fixed timing (PUL sources)
# =============================================================================================================
def consistent_start(ckt, T, gates=None, x0=None, sim=None, want_result=False, precision=None):
    """pwlsim's projected start state (Result.x0 of a 1e-9 T transient: the start projection onto the loop / cut-set
    constraints of the start configuration, with impulsive jumps for start states no configuration accepts) of x0
    (vector over the state names or {state: value}; None = element initial values).  Returns (vector, names).
    The Simulator built here takes `precision`, else that of `sim`, else PWLSIM_PRECISION (else InputError)."""
    import pwlsim as P
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if sim is None or sim.ckt is not ckt:
            if precision is None and sim is not None:
                precision = sim.precision
            sim = P.Simulator(ckt, T, {g: v for g, v in (gates or {}).items()}, precision=precision)
        names = list(sim.state_names)
        if isinstance(x0, dict):
            base = np.array(sim.net.x0_default, float)
            for k, v in x0.items():
                if k in names:
                    base[names.index(k)] = float(v)
            x0 = base
        r = sim.transient(1e-9 * T, x0=x0, nsamp=2)
    if want_result:
        return np.array(r.x0, float), names, r
    return np.array(r.x0, float), names


def _gate_names(ckt):
    return sorted(set(e.p["gate"] for e in ckt.elements if e.kind == "SW"))


def schedule_intervals(gates, T, gate_names):
    """{gate: 'const0' | 'const1' | [(t_on, width), ...]} with pwlsim's own reading of the schedule
    (pwlsim._compile_gates: intervals modulo T, edges within 1e-12 T snapped together)"""
    import pwlsim as P
    g0, edges = P._compile_gates(gates or {}, T, gate_names)
    out = {}
    for gi, g in enumerate(gate_names):
        ev = [(t, v) for (t, j, v) in edges if j == gi]
        if not ev:
            out[g] = "const1" if g0[gi] else "const0"
            continue
        ev.sort(key=lambda q: q[0])
        ivs = []
        cur_on = 0.0 if g0[gi] else None
        first_off = None
        for t, v in ev:
            if v == 1:
                cur_on = t
            else:
                if cur_on is None:
                    continue
                if g0[gi] and first_off is None and cur_on == 0.0 and not ivs:
                    first_off = t          # wrap-around interval ending at t
                    cur_on = None
                    continue
                ivs.append((cur_on, t - cur_on))
                cur_on = None
        if cur_on is not None:
            # interval running to T, joined with the wrap-around part [0, first_off)
            w = T - cur_on + (first_off or 0.0)
            ivs.append((cur_on, w))
        elif first_off is not None:
            ivs.append((0.0, first_off))
        out[g] = sorted(ivs)
    return out


def _emit_fixed_gates(b, T, ivals, names_needed):
    """PUL sources for the gate nodes (identical schedules share one node); returns {gate: node int}"""
    nodes, shared = {}, {}
    complements = {}
    logic_high = None
    f = 1.0 / T
    for g in names_needed:
        iv = ivals.get(g, "const0")
        key = iv if isinstance(iv, str) else tuple((round(a / T, 15), round(w / T, 15)) for a, w in iv)
        if key in shared:
            nodes[g] = shared[key]
            continue
        n = b.auxiliary("~gate_" + g, alias="g_" + g)
        if isinstance(iv, str):
            b.add(b.dev("V", "G_" + g), n, 0, "DC", fnum(LOGIC_V if iv == "const1" else 0.0))
        else:
            # Evaluate both complementary commands from one physical clock.
            # Independent PUL delay/duty rounding can produce a shoot-through topology.
            ticks = 10**14
            edges = []
            for a, w in iv:
                edges.extend(((round(a/T*ticks)%ticks,1),(round((a+w)/T*ticks)%ticks,0)))
            signature = tuple(sorted(edges))
            if signature in complements:
                if logic_high is None:
                    logic_high = b.internal("complement_high")
                    b.add(b.dev("V", "Ghigh"), logic_high, 0, "DC", fnum(LOGIC_V))
                b.add(b.dev("E", "G_" + g), n, logic_high, complements[signature], 0, "-1")
                shared[key] = nodes[g] = n
                continue
            complements[tuple(sorted((a,1-v) for a,v in edges))] = n
            lo = n
            for j, (a, w) in enumerate(iv):
                hi_n = lo
                lo = 0 if j == len(iv) - 1 else b.internal("gate_%s_%d" % (g, j))
                dr = w / T
                if not 0.0 < dr < 1.0:
                    raise ExportError("gate %s: interval width %g of T outside (0, 1)" % (g, dr))
                b.add(b.dev("V", "G_%s_%d" % (g, j) if len(iv) > 1 else "G_" + g), hi_n, lo, "PUL",
                      "V1=0", "V2=" + fnum(LOGIC_V), "FREQ=" + fnum(f), "DRATIO=" + fnum(dr),
                      "DELAY=" + fnum(a % T), "OFF_UNTIL_DELAY=NO")
        shared[key] = n
        nodes[g] = n
    return nodes


def _emit_clock_trigger(b, T, t_trig, edges=()):
    """dedicated POP trigger: clock PUL (rising at t_trig) -> comparator !DPOPTRIG (0_TO_1).  The clock's falling
    edge is put in the middle of the largest gap between the schedule's edges, so that it creates no switching
    instant next to a gate edge."""
    t_trig = t_trig % T
    ts = sorted(set([t_trig] + [float(e) % T for e in edges]))
    best, mid = -1.0, t_trig + 0.5 * T
    for j, a in enumerate(ts):
        nxt = ts[j + 1] if j + 1 < len(ts) else ts[0] + T
        if nxt - a > best:
            best, mid = nxt - a, 0.5 * (a + nxt)
    dr = ((mid - t_trig) % T) / T
    dr = min(max(dr, 0.02), 0.98)
    nclk = b.auxiliary("~popclk", alias="pop_clk")
    b.add(b.dev("V", "POPCLK"), nclk, 0, "PUL", "V1=0", "V2=" + fnum(LOGIC_V), "FREQ=" + fnum(1.0 / T),
          "DRATIO=" + fnum(dr), "DELAY=" + fnum(t_trig), "OFF_UNTIL_DELAY=NO")
    return _emit_trigger_on(b, nclk)


# =============================================================================================================
# modulators (analog control inputs for small-signal analysis)
# =============================================================================================================
class _Ctrl(object):
    """control input: DC source (or PWL step) + optional AC source in series; node = the control voltage"""

    @staticmethod
    def emit(b, name, dc, ac=False, step=None):
        n0 = b.internal("ctrl_%s_dc" % name)
        if step is not None:
            t_s, dv = float(step[0]), float(step[1])
            b.add(b.dev("V", "CTRL_%s" % name), n0, 0, "PWL", "NSEG=3", "X0=0", "Y0=" + fnum(dc),
                  "X1=" + fnum(t_s), "Y1=" + fnum(dc), "X2=" + fnum(t_s), "Y2=" + fnum(dc + dv),
                  "X3=" + fnum(max(10 * t_s, 1.0)), "Y3=" + fnum(dc + dv))
        else:
            b.add(b.dev("V", "CTRL_%s" % name), n0, 0, "DC", fnum(dc))
        node = b.auxiliary("~ctrl_" + name, alias="ctrl_" + name)
        if ac:
            src = b.dev("V", "AC_%s" % name)
            b.add(src, node, n0, "AC", "1", "0")
        else:
            src = b.dev("V", "ACOFF_%s" % name)
            b.add(src, node, n0, "DC", "0")
        b.src_nodes[src] = (node, n0)
        return node, src


def _dead_time(b, q, dead, name, lm):
    """(hi, lo) gate nodes from a 0/5 V command q: hi = q AND delay(q), lo = NOT q AND delay(NOT q) -- the dead time
    at the start of each on-interval (pwlsim convention)"""
    qn = b.internal(name + "_qn")
    b.add(b.dev("!D", name + "_inv"), qn, 0, q, lm["INV"], "IC=0")
    if dead <= 0:
        return q, qn
    nref = b.auxiliary("~logic_ref")
    if not getattr(b, "_logic_ref_done", False):
        b.add(b.dev("V", "LOGICREF"), nref, 0, "DC", fnum(0.5 * LOGIC_V))
        b._logic_ref_done = True
    mdl = b.model("COMP", dict(HYSTWD=0.2 * LOGIC_V, DELAY=dead, VOL=0.0, VOH=LOGIC_V, RIN=1e12, ROUT=1.0),
                  hint="DEAD")
    qd = b.internal(name + "_qd")
    b.add(b.dev("!D", name + "_dly"), qd, 0, q, nref, mdl, "IC=0")
    qnd = b.internal(name + "_qnd")
    b.add(b.dev("!D", name + "_dlyn"), qnd, 0, qn, nref, mdl, "IC=0")
    hi = b.internal(name + "_hi")
    b.add(b.dev("!D", name + "_andh"), hi, 0, q, qd, lm["AND2"], "IC=0")
    lo = b.internal(name + "_lo")
    b.add(b.dev("!D", name + "_andl"), lo, 0, qn, qnd, lm["AND2"], "IC=0")
    return hi, lo


class Modulator(object):
    """base class: emit(b, ac, step) -> dict(gates={gate: node}, trigger=(device or None), t_trig, ctrl={...},
    period=T, notes=[...]).  The POP trigger comes from at most one of trigger, a comparator of the modulator, and
    trigger_node, a 0/5 V node that rises at t_trig"""
    T = None

    def gates(self):
        return set()


def _ramp_levels(hyst, comp):
    """SAW levels (V1, V2) of a modulator ramp: 0 .. 1 V, or with hysteresis compensation h/2 .. 1 + h/2.  A SIMPLIS
    COMP switches when V+ - V- passes +-HYSTWD/2 (Reference Manual ch. 10, 'Definition of the Start of A Switching
    Cycle for a Driven System'), so a ramp edge against a level L would sit at L + h/2; the ramp offset h/2 puts it
    at L exactly (the opposite transitions happen at the ramp reset, a jump)."""
    off = 0.5 * float(hyst) if comp else 0.0
    return off, 1.0 + off


class PWM(Modulator):
    """trailing-edge PWM of one leg (pwlsim.pwm convention): hi on [phase + dead, phase + duty T), lo on
    [phase + duty T + dead, phase + T).  Built from a sawtooth SAW (period T, delay = phase) and a comparator
    q = (V_ctrl > ramp) with hysteresis `hyst`, and the dead-time logic.  hyst_comp=True (default): the
    ramp runs from hyst/2 to 1 + hyst/2, which puts the trailing edge exactly at duty T (with hyst_comp=False the
    ramp is 0 .. 1 V and the edge sits at (duty + hyst/2) T: +5e-10 T for the default 1e-9 V).
    Control input 'duty' (V = duty, gain 1/V)."""

    def __init__(self, T, duty, hi="g1", lo="g2", dead=0.0, phase=0.0, ctrl="duty", hyst=1e-9, hyst_comp=True):
        self.T, self.duty, self.hi, self.lo, self.dead, self.phase = float(T), float(duty), hi, lo, float(dead), \
            float(phase)
        self.ctrl, self.hyst, self.hyst_comp = ctrl, float(hyst), bool(hyst_comp)
        if not 0.0 < self.duty < 1.0:
            raise ExportError("PWM duty must lie in (0, 1)")

    def gates(self):
        return {g for g in (self.hi, self.lo) if g is not None}

    def emit(self, b, ac=False, step=None):
        lm = _logic_models(b)
        nc, src = _Ctrl.emit(b, self.ctrl, self.duty, ac, step)
        nr = b.auxiliary("~ramp_" + self.ctrl, alias="ramp_" + self.ctrl)
        v1, v2 = _ramp_levels(self.hyst, self.hyst_comp)
        b.add(b.dev("V", "RAMP_" + self.ctrl), nr, 0, "SAW", "V1=" + fnum(v1), "V2=" + fnum(v2),
              "FREQ=" + fnum(1.0 / self.T), "DELAY=" + fnum(self.phase % self.T), "OFF_UNTIL_DELAY=NO")
        q = b.auxiliary("~pwm_" + self.ctrl, alias="pwm_" + self.ctrl)
        cmp_name = b.dev("!D", "PWM_" + self.ctrl)
        b.add(cmp_name, q, 0, nc, nr, _comp_model(b, self.hyst, hint="PWM"), "IC=0")
        hi, lo = _dead_time(b, q, self.dead, "pwm_" + self.ctrl, lm)
        g = {}
        if self.hi is not None:
            g[self.hi] = hi
        if self.lo is not None:
            g[self.lo] = lo
        if self.hyst_comp:
            note = ("PWM %s: comparator hysteresis %g V compensated by the ramp offset %g V (ramp %s .. %s V): "
                    "trailing edge at duty T" % (self.ctrl, self.hyst, v1, fnum(v1), fnum(v2)))
        else:
            note = ("PWM %s: comparator hysteresis %g V -> trailing edge at duty + %g (fraction of T)"
                    % (self.ctrl, self.hyst, 0.5 * self.hyst))
        return dict(gates=g, trigger=cmp_name, t_trig=self.phase % self.T,
                    ctrl={self.ctrl: dict(node=nc, dc=self.duty, source=src, gain=1.0, unit="1",
                                          variable="duty")},
                    notes=[note])


class PhaseShift(Modulator):
    """phase-shifted full bridge = pwlsim.fullbridge(T, duty=0.5, dead, shift = phi T/2): leg A (names[0] high,
    names[1] low) from a fixed square wave (high on [0, T/2)), leg B (names[2], names[3]) high on
    [T/2 - s, T - s), s = phi T/2, from two comparators on a sawtooth ramp (0..1 V, period T, delay d_r chosen so
    that both edges sit at ramp levels 1/4 and 3/4 at the operating point phi0: no edge crosses the ramp reset for
    |phi - phi0| < 1/2).  hyst_comp=True (default): the ramp is offset by hyst/2, which puts both edges
    exactly at their levels (hyst_comp=False: edges hyst/2 T late).  Control input 'phi' (V = phi,
    gain 1/V)."""

    def __init__(self, T, phi, names=("g1", "g2", "g3", "g4"), dead=0.0, ctrl="phi", hyst=1e-9, hyst_comp=True):
        self.T, self.phi, self.names, self.dead, self.ctrl, self.hyst = float(T), float(phi), tuple(names), \
            float(dead), ctrl, float(hyst)
        self.hyst_comp = bool(hyst_comp)
        if not 0.0 <= self.phi < 1.0:
            raise ExportError("phase shift phi must lie in [0, 1)")

    def gates(self):
        return set(self.names)

    def emit(self, b, ac=False, step=None):
        T = self.T
        lm = _logic_models(b)
        nc, src = _Ctrl.emit(b, self.ctrl, self.phi, ac, step)
        # leg A command: high on [0, T/2)
        qa = b.auxiliary("~psA", alias="ps_qa")
        b.add(b.dev("V", "PSA"), qa, 0, "PUL", "V1=0", "V2=" + fnum(LOGIC_V), "FREQ=" + fnum(1.0 / T),
              "DRATIO=0.5", "DELAY=0", "OFF_UNTIL_DELAY=NO")
        # ramp r(t) = ((t - d_r) mod T)/T with d_r = T/2 - s0 - T/4: edges of leg B at r = 1/4 - (phi - phi0)/2 and
        # 3/4 - (phi - phi0)/2
        s0 = self.phi * T / 2.0
        d_r = (T / 2.0 - s0 - T / 4.0) % T
        nr = b.auxiliary("~psramp", alias="ps_ramp")
        v1, v2 = _ramp_levels(self.hyst, self.hyst_comp)
        b.add(b.dev("V", "PSRAMP"), nr, 0, "SAW", "V1=" + fnum(v1), "V2=" + fnum(v2), "FREQ=" + fnum(1.0 / T),
              "DELAY=" + fnum(d_r), "OFF_UNTIL_DELAY=NO")
        # levels L1 = 1/4 - (phi - phi0)/2, L2 = L1 + 1/2 (VCVS from the control node + DC offsets)
        l1 = b.internal("ps_l1")
        e1 = b.internal("ps_e1")
        b.add(b.dev("E", "PS_L1"), e1, 0, nc, 0, fnum(-0.5))
        b.add(b.dev("V", "PS_L1"), l1, e1, "DC", fnum(0.25 + 0.5 * self.phi))
        l2 = b.internal("ps_l2")
        b.add(b.dev("V", "PS_L2"), l2, l1, "DC", "0.5")
        mc = _comp_model(b, self.hyst, hint="PS")
        c1 = b.internal("ps_c1")
        c2 = b.internal("ps_c2")
        b.add(b.dev("!D", "PS_C1"), c1, 0, nr, l1, mc, "IC=0")
        b.add(b.dev("!D", "PS_C2"), c2, 0, nr, l2, mc, "IC=0")
        c2n = b.internal("ps_c2n")
        b.add(b.dev("!D", "PS_C2N"), c2n, 0, c2, lm["INV"], "IC=1")
        qb = b.auxiliary("~psB", alias="ps_qb")
        b.add(b.dev("!D", "PS_QB"), qb, 0, c1, c2n, lm["AND2"], "IC=0")
        a_hi, a_lo = _dead_time(b, qa, self.dead, "psA", lm)
        b_hi, b_lo = _dead_time(b, qb, self.dead, "psB", lm)
        g = dict(zip(self.names, (a_hi, a_lo, b_hi, b_lo)))
        if self.hyst_comp:
            note = ("PhaseShift: leg-B edges by ramp comparators, hysteresis %g V compensated by the ramp offset %g V "
                    "(edges at their nominal levels)" % (self.hyst, v1))
        else:
            note = ("PhaseShift: leg-B edges by ramp comparators, hysteresis %g V -> edge offset %g T"
                    % (self.hyst, 0.5 * self.hyst))
        return dict(gates=g, trigger=None, trigger_node=qa, t_trig=0.0,
                    ctrl={self.ctrl: dict(node=nc, dc=self.phi, source=src, gain=1.0, unit="1",
                                          variable="phi (fraction of T/2)")},
                    notes=[note])


def _emit_trigger_on(b, node):
    """the deck's POP trigger: a comparator on the 0/5 V node (rising edge); returns its device name"""
    nref = b.auxiliary("~popref")
    b.add(b.dev("V", "POPREF"), nref, 0, "DC", fnum(0.5 * LOGIC_V))
    ntr = b.auxiliary("~poptrig", alias="pop_trig")
    name = b.dev("!D", "POPTRIG")
    b.add(name, ntr, 0, node, nref, _comp_model(b, 0.2 * LOGIC_V, hint="POPTRIG"), "IC=0")
    return name


class VCO(Modulator):
    """voltage-controlled oscillator from SIMPLIS primitives, after the vendor's SIMPLIS_VCO_BB
    (support/models/simplis_analog_functions.lb), driving a full or half bridge.

    Integrator: C_osc charged by a VCCS I = G V_ctrl; comparator q with hysteresis V_pp around V_mid (q goes high at
    V_top, low at V_bot); while q is high a second VCCS pulls 2 G e_s out of C_osc with e_s = V_ctrl (q high) or 0
    (q low) from a linear switched VCVS (divider 128 ohm against a 128 / 384 ohm switch -> V/2 or 3V/4, mapped by
    4 x - 2 V_ctrl onto 0 / V_ctrl; the switch is driven by NOT q).  Triangle V_bot..V_top with equal slopes
    +-G V_ctrl / C_osc, 50 % square wave q, f = G V_ctrl / (2 C_osc V_pp) = f_scale V_ctrl (G = 2 C_osc V_pp f_scale).
    The instantaneous frequency follows V_ctrl through the integrating ramp (no extra filter).
    Gates: bridge='full' -> pwlsim.fullbridge(T, dead=dead) with names g1..g4 (q high = leg A high side on
    [dead, T/2)); 'half' -> pwlsim.halfbridge(T, dead=dead) with names[0:2].  q rising = pwlsim t = 0; the POP
    trigger is the VCO comparator itself (0_TO_1).  Control input 'f': V_ctrl = f / f_scale, gain f_scale Hz/V."""

    def __init__(self, f, names=("g1", "g2", "g3", "g4"), dead=0.0, f_scale=None, bridge="full", ctrl="f",
                 v_pp=1.0, c_osc=1e-9):
        self.f, self.names, self.dead, self.bridge, self.ctrl = float(f), tuple(names), float(dead), bridge, ctrl
        self.f_scale = float(f_scale) if f_scale else 10 ** math.floor(math.log10(self.f))
        self.v_pp, self.c_osc = float(v_pp), float(c_osc)
        self.T = 1.0 / self.f
        if bridge not in ("full", "half"):
            raise ExportError("VCO bridge must be 'full' or 'half'")

    def gates(self):
        return set(self.names if self.bridge == "full" else self.names[:2])

    def emit(self, b, ac=False, step=None):
        lm = _logic_models(b)
        v0 = self.f / self.f_scale
        nc, src = _Ctrl.emit(b, self.ctrl, v0, ac, step)
        G = 2.0 * self.c_osc * self.v_pp * self.f_scale
        vbot, vtop = 1.0, 1.0 + self.v_pp
        vmid = 0.5 * (vbot + vtop)
        nosc = b.auxiliary("~vco_osc", alias="vco_osc")
        # charge current G V_ctrl into the capacitor (G n+ = 0, n- = osc: the current flows from 0 through the
        # source into osc)
        b.add(b.dev("G", "VCO_CH"), 0, nosc, nc, 0, fnum(G))
        # start just below V_top while rising (q low): the first trigger (q 0 -> 1) follows after ~1e-6 T / 2
        b.add(b.dev("C", "VCO_OSC"), nosc, 0, fnum(self.c_osc), "IC=" + fnum(vtop - 1e-6 * self.v_pp))
        nmid = b.internal("vco_mid")
        b.add(b.dev("V", "VCO_MID"), nmid, 0, "DC", fnum(vmid))
        q = b.auxiliary("~vco_q", alias="vco_q")
        cmp_name = b.dev("!D", "VCO")
        b.add(cmp_name, q, 0, nosc, nmid, _comp_model(b, self.v_pp, hint="VCO"), "IC=0")
        qn = b.internal("vco_qn")
        b.add(b.dev("!D", "VCO_INV"), qn, 0, q, lm["INV"], "IC=1")
        # switched VCVS e_s = V_ctrl while q high (switch driven by NOT q: closed when q low -> x = V/2 -> e_s = 0)
        e1 = b.internal("vco_e1")
        b.add(b.dev("E", "VCO_E1"), e1, 0, nc, 0, "1")
        dmid = b.internal("vco_dm")
        b.add(b.dev("R", "VCO_RD"), e1, dmid, "128")
        msw = b.model("VCSW", dict(RON=128.0, ROFF=384.0, TH=0.5 * LOGIC_V, HYSTWD=0.2 * LOGIC_V, LOGIC="POS"),
                      hint="VCOSW")
        b.add(b.dev("S", "VCO_SW"), dmid, 0, qn, 0, msw, "IC=CLOSE")
        e2 = b.internal("vco_e2")
        b.add(b.dev("E", "VCO_E2"), e2, 0, dmid, 0, "4")
        es = b.internal("vco_es")
        b.add(b.dev("E", "VCO_E3"), es, e2, nc, 0, "-2")
        # discharge 2 G e_s out of the capacitor node (G n+ = osc: from osc through the source to 0)
        b.add(b.dev("G", "VCO_DIS"), nosc, 0, es, 0, fnum(2.0 * G))
        a_hi, a_lo = _dead_time(b, q, self.dead, "vco", lm)
        if self.bridge == "full":
            g = {self.names[0]: a_hi, self.names[1]: a_lo, self.names[2]: a_lo, self.names[3]: a_hi}
        else:
            g = {self.names[0]: a_hi, self.names[1]: a_lo}
        return dict(gates=g, trigger=cmp_name, t_trig=0.0,
                    ctrl={self.ctrl: dict(node=nc, dc=v0, source=src, gain=self.f_scale, unit="Hz",
                                          variable="switching frequency")},
                    notes=["VCO: f = %g Hz/V x V_ctrl (C_osc %g F, V_pp %g V); the instantaneous frequency follows "
                           "V_ctrl through the integrating ramp" % (self.f_scale, self.c_osc, self.v_pp)])


VCOBridge = VCO        # alias


def _refuse_triggers(sim, where):
    """ExportError for a pwlsim Simulator with state triggers (add_trigger): the bridge translates fixed schedules
    and analog modulators only, so a trigger-driven model would silently become its trigger-free schedule (a peak-current
    buck: states 0.76 off, v(o) 14.19 V vs 8.05 V)"""
    trs = getattr(sim, "triggers", None) if sim is not None else None
    if trs:
        names = [getattr(t, "name", "?") for t in trs]
        raise ExportError("%s: the pwlsim Simulator has state triggers %s (add_trigger); state-triggered gating is "
                          "not translated to SIMPLIS (the deck would hold the fixed schedule only)" % (where, names))


# =============================================================================================================
# export
# =============================================================================================================
def export(ckt, T=None, gates=None, analysis="pop", *, sim=None, modulator=None, x0=None, title=None,
           pop=None, tran=None, ac=None, ac_input=None, step=None, npt=None, options=None, r_min=R_MIN_DEFAULT,
           r_max=R_MAX_DEFAULT, tau_model="charge", xf_sense=True, t_trig=0.0, hyst_v=None, line=None,
           probes=None, probe_ic=None, prints="all", cap_networks=None, project=True, precision=None):
    """pwlsim circuit + gate schedule (or modulator) -> Deck.

    ckt        pwlsim.Circuit (or pass sim=Simulator: its circuit, T and schedule are used; state triggers are not
               translated and raise ExportError).  Sources are written as their DC values: a time-varying source, a
               block, a carrier or a discrete element raises ExportError naming it
    T, gates   period and pwlsim gate schedule {gate: [(t_on, t_off)] | 0/1}; gates driven by `modulator` may be
               omitted from it
    analysis   'tran', 'pop', 'ac' (POP + AC), 'pop+tran' (POP, then a transient from the periodic state), or a
               list of these words
    modulator  PWM / PhaseShift / VCOBridge instance driving some gates through an analog control input (needed
               for 'ac' with respect to a control variable)
    x0         initial state (pwlsim state vector over sim.state_names, or {state: value}); default the element
               initial values (C v0, L i0, CQ v0, D q0)
    pop        dict(max_period=5 T, itrmax=100 (1 ... 200), cycles=1, td_after_fail=0, convergence=None).
               convergence: the POP criterion (largest relative change of a state over one period), written as
               CONVERGENCE= on the .POP line (SIMPLIS 8.40 accepts 1e-14 ... 1e-6 there; '.OPTIONS POP_CONVERGENCE'
               of the manual is rejected, error 1102); None = SIMPLIS default 1e-14 (nothing written).  From pass
               floor(itrmax/2) + 1 on, SIMPLIS also accepts a pass whose change is below ~1e-12 (README sec. 6.3):
               circuits whose double-precision floor lies between 1e-14 and 1e-12 (wide state ranges: kV and pA s)
               stop there, a floor above ~1e-12 ends in error 5019 -- set convergence at the floor (e.g. 1e-11).
    tran       dict(t_stop, t_save=0)
    ac         dict(f1, f2, n=20, sweep='DEC')
    ac_input   control name of the modulator ('duty', 'phi', 'f') or the name of a V source of the circuit (line
               perturbation: an AC source in series with it, + at its n+ side)
    line       name (or list of names) of V sources prepared as line inputs: each gets the series source 'AC_<name>'
               (0 V DC unless it is the ac_input) and a Deck.ctrl entry, as ac_input / step do for their source --
               e.g. a hand-over deck in which the user turns AC_Vin into an AC source.  None: only the ac_input /
               step source
    step       transient control / line step after POP: dict(input=name, t=time, delta=value)
    npt        PSP_NPT (data points of the printed window; default 20001 for POP, 4001 for TRAN)
    options    extra .OPTIONS entries (dict or list of strings)
    r_min, r_max   floor of on-resistances (SIMPLIS needs r > 0) / ceiling of off-resistances
    tau_model  'charge' (emulate pwlsim's charge-control recovery, _emit_tau_diode) or 'none' (plain VPWLR)
    xf_sense   0 V sense source per ideal-transformer winding (winding currents 'X.wK.i' printable)
    t_trig     pwlsim time of the POP trigger (fixed schedules; modulators define their own)
    probes     {name: expr} or {name: (expr, tau_f[, x_ref])}: filtered probes of linear current / voltage expressions
               (pwlsim names, e.g. 'Vo.i', 'v(op) - v(on)'): an auxiliary state C_p dV_p/dt = x - V_p / R_p
               (R_p = 1 ohm, C_p = tau_f, default tau_f = 10 T) fed by CCCS / VCCS copies of x; exact averages
               avg x = x_ref + tau_f dV_p/dt + avg V_p from the smooth V_p (Waves.probe_avg; a DC source -x_ref on
               the probe node makes V_p hold the deviation only, so that the 7 printed digits resolve it), AC:
               H_x = H_Vp (1 + j w tau_f)
               (ACData.probe_transfer).  They do not load the circuit.  probe_ic {name: V_p(0)} (e.g. the average of
               x at the operating point: the POP then starts at its periodic value).
    prints     'all' (.PRINT ALL: every node voltage and two-terminal current, one print variable) or a list of
               pwlsim expressions ('v(n)', 'X.i', 'X.v', 'probe:<name>' ...) whose columns are printed (smaller tables for
               long transients; at most 2000 print variables per run in 8.40, 200 per the manual).  With 'ac' the two
               node voltages of the excited AC source are added (ACData.transfer divides by them).
    cap_networks  list of Xfmr.add_to records: their inserted capacitor realisation (rec['elements'] of kind C and
               the 1:1 sum-node transformers of neg='exact') is replaced by the exact branch network rec['caps'],
               negative branches written as negative SIMPLIS capacitors (SIMPLIS accepts C < 0; pwlsim does not).
               Initial branch voltages from pwlsim's consistent start.  The replaced elements are listed in
               Deck.replaced and are absent from the results.
    project    True (default): the start state is pwlsim's projection of x0 (consistent_start; needs one pwlsim
               transient step, i.e. a dense matrix exponential of the circuit's size).  False: x0 (None or a dict
               {state: value}) is written as given (the caller guarantees KVL / KCL consistency, else SIMPLIS stops
               with error 5013); for very large circuits (thousands of states), not with cap_networks.
    precision  the Simulator setting of the projection's transient (project=True): the argument, else that of `sim`,
               else PWLSIM_PRECISION (else InputError)"""
    import pwlsim as P
    x0_given = x0 is not None
    if sim is not None:
        _refuse_triggers(sim, "export(sim=)")
        ckt = sim.ckt
        T = sim.T if T is None else T
        gates = sim.gates if gates is None else gates
    why = unwritable(ckt, laws=False)
    if why:
        raise ExportError(why)
    if modulator is not None and modulator.T is not None:
        T = modulator.T if T is None else T
    if T is None:
        raise ExportError("period T required")
    T = float(T)
    words = analysis if isinstance(analysis, (list, tuple)) else re.split(r"[+, ]+", analysis)
    words = [w.lower() for w in words if w]
    do_ac = "ac" in words
    do_pop = "pop" in words or do_ac
    do_tran = "tran" in words
    if not (do_pop or do_tran):
        raise ExportError("analysis must contain 'tran', 'pop' or 'ac'")
    if do_ac and ac_input is None:
        raise ExportError("AC analysis needs ac_input (a modulator control or a V source of the circuit)")
    b = _Builder(title or ("pwlsim circuit %s -> SIMPLIS (simplis_bridge %s)" % (getattr(ckt, "title", ""),
                                                                                    __version__)))
    for element in ckt.elements:
        if element.kind == "XF":
            b.physical_nodes.update(n for a, c, _ in element.val for n in (a, c))
        elif element.kind != "K":
            b.physical_nodes.update((element.n1, element.n2))
    notes = []
    # SIMPLIS does not project initial conditions onto capacitor / voltage-source loops or inductor / current-source
    # cut-sets (error 5013 'violation of KVL and/or KCL at t = 0'): start from pwlsim's own projected (charge / flux
    # conserving) start state of x0 (or of the element initial values)
    if project:
        x0, x_names, r_start = consistent_start(ckt, T, gates, x0, sim=sim, want_result=True, precision=precision)
    else:
        if cap_networks:
            raise ExportError("cap_networks needs project=True (branch voltages from the consistent start)")
        if x0 is not None and not isinstance(x0, dict):
            raise ExportError("project=False takes x0 as None or a dict {state: value}")
        x_names, r_start = None, None
        notes.append("start state written without projection (project=False): element initial values%s" % (
            " and %d given states" % len(x0) if x0 else ""))
    skip = set()
    networks = []
    for rec in (cap_networks or []):
        for el in rec.get("elements", []):
            if el[0] in ("C", "XF"):
                skip.add(el[1])
        networks.append(rec)
    gnames = _gate_names(ckt)
    mod_out = None
    mod_gates = modulator.gates() if modulator is not None else set()
    ctrl = {}
    # control networks first (their gate nodes are needed by the switches)
    gate_nodes = {}
    if modulator is not None:
        mstep = None
        if step is not None and step.get("input") in (getattr(modulator, "ctrl", None),):
            mstep = (step["t"], step["delta"])
        mod_out = modulator.emit(b, ac=(do_ac and ac_input == modulator.ctrl), step=mstep)
        gate_nodes.update(mod_out["gates"])
        ctrl.update(mod_out["ctrl"])
        notes += mod_out.get("notes", [])
    rest = [g for g in gnames if g not in gate_nodes]
    sched_edges = []
    if rest:
        if isinstance(modulator, VCO):
            for g in rest:
                if not np.isscalar((gates or {}).get(g, 0)):
                    raise ExportError("gate %s: a fixed-time schedule cannot be combined with a VCO" % g)
        ivals = schedule_intervals({g: v for g, v in (gates or {}).items() if g in rest}, T, rest)
        gate_nodes.update(_emit_fixed_gates(b, T, ivals, rest))
        for iv in ivals.values():
            if not isinstance(iv, str):
                for (a_, w_) in iv:
                    sched_edges += [a_, a_ + w_]
    unknown = set((gates or {}).keys()) - set(gnames)
    if unknown:
        notes.append("schedule entries for unused gates ignored: %s" % sorted(unknown))
    dev, info, sense, aux = _emit_circuit(b, ckt, x0, x_names, r_min, r_max, tau_model, xf_sense, hyst_v, notes,
                                          lambda g: gate_nodes[g], skip=skip)
    for j, rec in enumerate(networks):
        for k, ((na_, nb_), cval) in enumerate(sorted(rec["caps"].items())):
            if cval == 0.0:
                continue
            va = r_start.value("v(%s)" % na_, "start") if str(na_) != "0" else 0.0
            vb = r_start.value("v(%s)" % nb_, "start") if str(nb_) != "0" else 0.0
            nm_c = b.dev("C", "N%d_%d" % (j, k))
            b.add(nm_c, b.node(na_), b.node(nb_), fnum(cval), "IC=" + fnum(va - vb))
            info["~capnet%d_%d" % (j, k)] = dict(kind="C", n1=na_, n2=nb_, C=float(cval), restored=True)
            dev["~capnet%d_%d" % (j, k)] = nm_c
        neg = [v for v in rec["caps"].values() if v < 0]
        notes.append("transformer capacitance network (prefix %s) written as its exact branch network (%d branches, "
                     "%d negative, min %.4g F) instead of the realisation %s" % (
                         rec.get("prefix", "?"), len(rec["caps"]), len(neg), min(rec["caps"].values()),
                         sorted(e[1] for e in rec.get("elements", []) if e[0] in ("C", "XF"))))
    # line perturbation / line step: AC (or PWL) source in series with a V source of the circuit (the ac_input, the
    # step input and the sources named by `line`)
    line_names = []
    mod_ctrl = getattr(modulator, "ctrl", None)
    if ac_input is not None and ac_input != mod_ctrl and ac_input in info:
        line_names.append(ac_input)
    if step is not None and step.get("input") != mod_ctrl and step.get("input") in info:
        line_names.append(step["input"])
    for nm_ in ([line] if isinstance(line, str) else list(line or [])):
        if nm_ not in info:
            raise ExportError("line input %r is not an element of the circuit" % (nm_,))
        line_names.append(nm_)
    seen_l = set()
    for nm_in in line_names:
        if nm_in in seen_l:
            continue
        seen_l.add(nm_in)
        if info[nm_in]["kind"] != "V":
            raise ExportError("line input %s is a %s element, not a V source" % (nm_in, info[nm_in]["kind"]))
        e = ckt[nm_in]
        # rewrite: V<name> n1 mid (DC or PWL) + V_AC mid... (series, + side of the AC source at n1)
        old = None
        for i_l, ln in enumerate(b.lines):
            if ln.split()[0] == dev[nm_in]:
                old = i_l
                break
        mid = b.internal("line_" + nm_in)
        if step is not None and step.get("input") == nm_in:
            v0, dv, ts = float(e.val), float(step["delta"]), float(step["t"])
            b.lines[old] = _wrap([dev[nm_in], mid, b.node(e.n2), "PWL", "NSEG=3", "X0=0", "Y0=" + fnum(v0),
                                  "X1=" + fnum(ts), "Y1=" + fnum(v0), "X2=" + fnum(ts), "Y2=" + fnum(v0 + dv),
                                  "X3=" + fnum(max(10 * ts, 1.0)), "Y3=" + fnum(v0 + dv)])
        else:
            b.lines[old] = _wrap([dev[nm_in], mid, b.node(e.n2), "DC", fnum(e.val)])
        srcn = b.dev("V", "AC_" + nm_in)
        if do_ac and ac_input == nm_in:
            b.add(srcn, b.node(e.n1), mid, "AC", "1", "0")
        else:
            b.add(srcn, b.node(e.n1), mid, "DC", "0")
        b.src_nodes[srcn] = (b.node(e.n1), mid)
        ctrl[nm_in] = dict(node=b.node(e.n1), dc=float(e.val), source=srcn, gain=1.0, unit="V",
                           variable="line voltage %s" % nm_in, line=True)
    if do_ac and ac_input not in ctrl:
        raise ExportError("ac_input %r is neither the control of the modulator (%s) nor a V source of the circuit"
                          % (ac_input, mod_ctrl))
    # filtered probes (auxiliary first-order integrators of linear expressions)
    probe_info = {}
    for pname, spec in (probes or {}).items():
        spec = tuple(spec) if isinstance(spec, (tuple, list)) else (spec,)
        expr = spec[0]
        tau_f = float(spec[1]) if len(spec) > 1 and spec[1] else 10.0 * T
        x_ref = float(spec[2]) if len(spec) > 2 and spec[2] is not None else 0.0
        npn = b.auxiliary("~probe_" + pname, alias="probe_" + _sanitize(pname))
        for name, coef in _parse_expr(expr):
            if name == "1":
                raise ExportError("probe %s: constant terms not supported" % pname)
            m_ = re.match(r"^v\((.+)\)$", name, re.I)
            if m_:
                b.add(b.dev("G", "PR_%s_%d" % (pname, len(b.lines))), 0, npn, b.node(m_.group(1).strip()), 0,
                      fnum(coef))
                continue
            m_ = re.match(r"^(.+)\.([vi])$", name)
            if not m_ or (m_.group(1) not in info and not re.match(r"^(.+)\.w(\d+)$", m_.group(1))):
                raise ExportError("probe %s: unknown term %r" % (pname, name))
            el, what = m_.group(1), m_.group(2)
            mw = re.match(r"^(.+)\.w(\d+)$", el)
            if mw and mw.group(1) in info and info[mw.group(1)]["kind"] == "XF":
                a_, c_, _ = info[mw.group(1)]["windings"][int(mw.group(2))]
                if what == "v":
                    b.add(b.dev("G", "PR_%s_%d" % (pname, len(b.lines))), 0, npn, b.node(a_), b.node(c_), fnum(coef))
                else:
                    b.add(b.dev("F", "PR_%s_%d" % (pname, len(b.lines))), 0, npn, sense[el], fnum(coef))
                continue
            e_ = info[el]
            if what == "v":
                b.add(b.dev("G", "PR_%s_%d" % (pname, len(b.lines))), 0, npn, b.node(e_["n1"]), b.node(e_["n2"]),
                      fnum(coef))
            elif e_["kind"] == "R" and e_.get("open"):
                continue
            elif e_["kind"] == "D" and e_.get("model") == "charge":
                for dv in (aux[el]["sense"], aux[el]["off_switch"]):
                    b.add(b.dev("F", "PR_%s_%d" % (pname, len(b.lines))), 0, npn, dv, fnum(coef))
            else:
                b.add(b.dev("F", "PR_%s_%d" % (pname, len(b.lines))), 0, npn, dev[el], fnum(coef))
        b.add(b.dev("C", "PR_" + pname), npn, 0, fnum(tau_f), "IC=" + fnum((probe_ic or {}).get(pname, 0.0)))
        b.add(b.dev("R", "PR_" + pname), npn, 0, "1")
        if x_ref:
            # reference offset: the state holds x - x_ref only (its 7 printed digits resolve the deviation)
            b.add(b.dev("I", "PR_" + pname), npn, 0, "DC", fnum(x_ref))
        probe_info[pname] = dict(expr=expr, tau_f=tau_f, node=npn, R=1.0, C=tau_f, ref=x_ref)
    # POP trigger
    trigger, tt = None, None
    if do_pop:
        # the modulator's own edge unless fixed-time gates run beside it (a VCO has no other period to lock to)
        own = (mod_out or {}) if isinstance(modulator, VCO) or not rest else {}
        if own.get("trigger") or own.get("trigger_node") is not None:
            trigger = own.get("trigger") or _emit_trigger_on(b, own["trigger_node"])
            tt = own["t_trig"]
        else:
            trigger = _emit_clock_trigger(b, T, t_trig, sched_edges)
            tt = float(t_trig) % T
    # analyses / options
    pop = dict(pop or {})
    opts = {}
    conv = None
    if do_pop:
        opts["POP_ITRMAX"] = int(pop.get("itrmax", 100))
        if not 1 <= opts["POP_ITRMAX"] <= 200:
            raise ExportError("POP_ITRMAX must be 1 ... 200 (SIMPLIS)")
        opts["POP_OUTPUT_CYCLES"] = int(pop.get("cycles", 1))
        if pop.get("convergence") is not None:
            # the reference manual documents '.OPTIONS POP_CONVERGENCE=', which 8.40 rejects (error 1102); 8.40
            # accepts 'CONVERGENCE=' on the .POP line (the form the SIMetrix GUI writes) for 1e-14 ... 1e-6
            # (error 1050 outside, 1049 for 0: spice/fix_simplis/exp/x01_pop_rule.py)
            conv = float(pop["convergence"])
            lo_c, hi_c = POP_CONVERGENCE_RANGE
            if not (math.isfinite(conv) and lo_c <= conv <= hi_c):
                raise ExportError("pop['convergence'] = %r outside the range SIMPLIS 8.40 accepts (%g ... %g)"
                                  % (pop["convergence"], lo_c, hi_c))
    opts["PSP_NPT"] = int(npt if npt is not None else (20001 if (do_pop and not do_tran) else 4001))
    if isinstance(options, dict):
        opts.update(options)
    if prints == "all" or prints is None:
        ctrl_lines = [".PRINT ALL"]
    else:
        prints = list(prints)
        if do_ac and ac_input in ctrl:
            # ACData.transfer divides by the voltage of the excited AC source: print its two nodes
            for n_ in b.src_nodes.get(ctrl[ac_input]["source"], ()):
                if n_:
                    prints.append("V(%d)" % n_)
        pv = _print_vars(prints, b, info, dev, sense, aux, probe_info)
        if len(pv) > 2000:
            # the reference manual states 200; SIMPLIS 8.40 accepts 2000 (syntax error above: '2000 print variables',
            # spice/simplis_validation/dev/t19_print_limit.py)
            raise ExportError("%d print variables (SIMPLIS 8.40: at most 2000 per run)" % len(pv))
        ctrl_lines = [_wrap([".PRINT"] + pv)]
    ol = [".OPTIONS"] + ["%s=%s" % (k, fnum(v) if isinstance(v, float) else v) for k, v in opts.items()]
    if isinstance(options, (list, tuple)):
        ol += list(options)
    ctrl_lines.append(_wrap(ol))
    if do_pop:
        mp = pop.get("max_period", 5.0 * T)
        pl = [".POP", "TRIG_GATE=" + trigger, "TRIG_COND=0_TO_1", "MAX_PERIOD=" + fnum(mp),
              "TD_RUN_AFTER_POP_FAILS=" + fnum(pop.get("td_after_fail", 0))]
        if conv is not None:
            pl.append("CONVERGENCE=" + fnum(conv))
        ctrl_lines.append(_wrap(pl))
    if do_ac:
        a = dict(ac or {})
        ctrl_lines.append(".AC %s %d %s %s" % (a.get("sweep", "DEC"), int(a.get("n", 20)), fnum(a["f1"]),
                                               fnum(a["f2"])))
    tr = None
    if do_tran:
        tr = dict(tran or {})
        if "t_stop" not in tr:
            raise ExportError("tran needs dict(t_stop=..., t_save=...)")
        ctrl_lines.append(".TRAN %s %s" % (fnum(tr["t_stop"]), fnum(tr.get("t_save", 0.0))))
    b.controls = ctrl_lines
    analyses = (["pop"] if do_pop else []) + (["ac"] if do_ac else []) + (["tran"] if do_tran else [])
    for e in ckt.elements:
        if e.kind == "D" and e.p.get("tau") is not None and tau_model == "charge":
            notes.append("%s: charge-control recovery emulated (tau %.4g s): turn-on at v_ak = V_F + %.3g V, "
                         "turn-off at q = -%.3g x tau; R_off switched in the off state only"
                         % (e.name, e.p["tau"], 0.5 * aux[e.name]["h_v"], 0.5 * aux[e.name]["h_q"]))
    return Deck(b, T=T, t_trig=tt, analyses=analyses, dev=dev, el=info, xf_sense=sense, tau_aux=aux, ctrl=ctrl,
                probes=probe_info, replaced=sorted(skip),
                ac_input=ac_input, trigger=trigger, notes=notes, gate_nodes=gate_nodes,
                params=dict(r_min=r_min, r_max=r_max, tau_model=tau_model, npt=opts["PSP_NPT"], pop=pop,
                            tran=tr, ac=ac, modulator=type(modulator).__name__ if modulator else None,
                            step=step, x0_given=x0_given, project=bool(project), line=line,
                            pop_convergence=conv),
                ckt_title=getattr(ckt, "title", ""))


# =============================================================================================================
# output files
# =============================================================================================================
def read_table(path):
    """SIMPLIS text table (.t2 transient / POP, .f2 AC): -> dict(kind, names, data (npts x nvars+1), header)"""
    with open(path, "r", encoding="ascii", errors="replace") as fh:
        txt = fh.read()
    lines = txt.splitlines()
    if not lines or not lines[0].startswith("$$$"):
        raise SimplisError("%s: not a SIMPLIS text table" % path)
    h = lines[0].split()
    npts, nvar = int(h[2]), int(h[3])
    kind = lines[2].strip()
    names = []
    k = 5
    while len(names) < nvar + 1:
        f = lines[k].split(None, 1)
        if len(f) == 2 and f[0].isdigit() and int(f[0]) == len(names):
            names.append(f[1].strip())
        k += 1
    vals = np.array(" ".join(lines[k:]).split(), dtype=float)
    if vals.size != npts * (nvar + 1):
        raise SimplisError("%s: %d numbers, expected %d x %d (truncated table?)" % (path, vals.size, npts, nvar + 1))
    data = vals.reshape(npts, nvar + 1)
    return dict(kind=kind, names=names, data=data, npts=npts, nvar=nvar, header=lines[0].strip())


def read_init(path):
    """'State of Exit' file (.init): {'V(C1)': float, 'I(L1)': float, 'S1': 'OPEN', '!RD1': 1, ...} (17 digits)"""
    out = {}
    if not os.path.isfile(path):
        return out
    with open(path, "r", encoding="ascii", errors="replace") as fh:
        for ln in fh:
            ln = ln.strip()
            if not ln.upper().startswith(".INIT"):
                continue
            body = ln[5:]
            if "=" not in body:
                continue
            k, v = body.split("=", 1)
            k, v = k.strip(), v.strip()
            try:
                out[k] = float(v)
            except ValueError:
                out[k] = v
    return out


def read_err(path):
    """error file -> list of dict(id, text)"""
    if not os.path.isfile(path):
        return []
    with open(path, "r", encoding="ascii", errors="replace") as fh:
        txt = fh.read()
    msgs = []
    parts = re.split(r"<<<<<<<<\s*(?:Error|Warning)?\s*Message ID:\s*(\d+)\s*>>>>>>>>", txt)
    if len(parts) > 1:
        for j in range(1, len(parts), 2):
            msgs.append(dict(id=int(parts[j]), text=parts[j + 1].strip()))
    elif txt.strip():
        msgs.append(dict(id=None, text=txt.strip()))
    return msgs


def read_dbg(path):
    """.dbg: license checkouts and the POP summary"""
    out = dict(licenses=[], pop_ok=None, pop_iterations=None, pop_convergence=None, pop_required=None,
               topologies=None, pop_fail=None, raw="")
    if not os.path.isfile(path):
        return out
    with open(path, "r", encoding="ascii", errors="replace") as fh:
        txt = fh.read()
    out["raw"] = txt
    for m in re.finditer(r"requesting 1 copy of (\w+), maintenance version ([\d.]+),\s*(\w+)", txt):
        out["licenses"].append(dict(feature=m.group(1), version=m.group(2), status=m.group(3)))
    m = re.search(r"POP analysis succeeded after (\d+) iteration", txt)
    if m:
        out["pop_ok"], out["pop_iterations"] = True, int(m.group(1))
    m = re.search(r"POP analysis failed[^\r\n]*", txt)
    if m:
        out["pop_ok"] = False
        out["pop_fail"] = " ".join(m.group(0).split())
    m = re.search(r"POP convergence when exiting the POP analysis:\s*([-\d.eE+]+)", txt)
    if m:
        out["pop_convergence"] = float(m.group(1).rstrip("."))
    m = re.search(r"Required POP convergence:\s*([-\d.eE+]+)", txt)
    if m:
        out["pop_required"] = float(m.group(1))
    m = re.search(r"Total number of topologies:\s*(\d+)", txt)
    if m:
        out["topologies"] = int(m.group(1))
    return out


def read_log(path):
    """solver stdout: banner, POP passes, reported CPU times"""
    out = dict(banner=None, passes=[], cpu_s=0.0, elapsed_s=0.0)
    if not os.path.isfile(path):
        return out
    with open(path, "r", encoding="ascii", errors="replace") as fh:
        txt = fh.read()
    m = re.search(r"(?im)^\s*simplis VERSION[^\r\n]+", txt)
    out["banner"] = m.group(0).strip() if m else None
    for m in re.finditer(r"PASS\s+(\d+):\s*([-\d.eE+]+)\s*%", txt):
        out["passes"].append((int(m.group(1)), float(m.group(2))))
    for m in re.finditer(r"CPU time\s*:\s*(\d+)\s*hr\s*(\d+)\s*min\s*([\d.]+)\s*sec", txt):
        out["cpu_s"] += 3600 * int(m.group(1)) + 60 * int(m.group(2)) + float(m.group(3))
    for m in re.finditer(r"Elapsed time\s*:\s*(\d+)\s*hr\s*(\d+)\s*min\s*([\d.]+)\s*sec", txt):
        out["elapsed_s"] += 3600 * int(m.group(1)) + 60 * int(m.group(2)) + float(m.group(3))
    out["text"] = txt
    return out


# =============================================================================================================
# result containers
# =============================================================================================================
def _parse_expr(expr):
    """pwlsim-style linear expression -> [(name, coef)] ('1' = constant)"""
    if isinstance(expr, dict):
        return list(expr.items())
    if isinstance(expr, (list, tuple)):
        return list(expr)
    import pwlsim as P
    return P._parse_linear(str(expr))


class _Mapped(object):
    """column access under pwlsim names (shared by Waves and ACData)"""

    def __init__(self, deck, names, data):
        self.deck = deck
        self.names = list(names)
        self.data = data
        self.idx = {n: i for i, n in enumerate(self.names)}
        self.idx_ci = {}
        for i, n in enumerate(self.names):
            self.idx_ci.setdefault(n.upper(), i)

    def column(self, name):
        i = self.idx.get(name)
        if i is None:
            # SIMPLIS prints device names with the keyword part upper-cased: fall back to
            # a case-insensitive match (names are unique case-insensitively in the decks the bridge writes)
            i = self.idx_ci.get(name.upper())
        if i is None:
            raise SimplisError("column %r not in the SIMPLIS output (%s ...)" % (name, ", ".join(self.names[:8])))
        return self._col(i)

    def _node(self, node):
        d = self.deck
        if str(node).lower() in ("0", "gnd"):
            return 0.0
        cols = d.column_aliases(node)
        for c in cols:
            if c in self.idx:
                return self._col(self.idx[c])
        for c in cols:
            if c.upper() in self.idx_ci:
                return self._col(self.idx_ci[c.upper()])
        raise SimplisError("node %r not in the SIMPLIS output" % node)

    def _dev_current(self, dname):
        return self.column("I(%s)" % dname)

    def term(self, name):
        """one pwlsim output name: 'v(node)', 'X.v', 'X.i', 'X.wK.v', 'X.wK.i', 'X.q'"""
        d = self.deck
        m = re.match(r"^v\((.+)\)$", name, re.I)
        if m:
            return self._node(m.group(1).strip())
        m = re.match(r"^(.+)\.w(\d+)\.([vi])$", name)
        if m and m.group(1) in d.el and d.el[m.group(1)]["kind"] == "XF":
            a, c, _ = d.el[m.group(1)]["windings"][int(m.group(2))]
            if m.group(3) == "v":
                return self._node(a) - self._node(c)
            key = "%s.w%s" % (m.group(1), m.group(2))
            if key not in d.xf_sense:
                raise SimplisError("winding current %s needs export(xf_sense=True)" % name)
            return self._dev_current(d.xf_sense[key])
        m = re.match(r"^(.+)\.([viq])$", name)
        if not m or m.group(1) not in d.el:
            raise SimplisError("unknown pwlsim output %r" % name)
        el, what = m.group(1), m.group(2)
        e = d.el[el]
        if what == "v":
            return self._node(e["n1"]) - self._node(e["n2"])
        if what == "i":
            if e["kind"] == "R" and e.get("open"):
                return 0.0 * self._node(e["n1"])
            if e["kind"] == "D" and e.get("model") == "charge":
                aux = d.tau_aux[el]
                return self._dev_current(aux["sense"]) + self._dev_current(aux["off_switch"])
            return self._dev_current(d.dev[el])
        if what == "q":
            if e["kind"] == "CQ":
                v = self._node(e["n1"]) - self._node(e["n2"])
                qv = e["qv"]
                return self._q_of_v(qv, v)
            if e["kind"] == "D" and e.get("model") == "charge":
                aux = d.tau_aux[el]
                return aux["tau"] * self._raw_node_num(aux["nq"])
            if e["kind"] == "C":
                return e["C"] * (self._node(e["n1"]) - self._node(e["n2"]))
        raise SimplisError("output %r not available" % name)

    def _raw_node_num(self, num):
        c = "V(%d)" % num
        if c in self.idx:
            return self._col(self.idx[c])
        key = self.deck.num_node[num]
        return self._node(key)

    @staticmethod
    def _q_of_v(qv, v):
        vv, qq = qv[:, 0], qv[:, 1]
        s = np.clip(np.searchsorted(vv, v, side="right") - 1, 0, len(vv) - 2)
        c = (qq[s + 1] - qq[s]) / (vv[s + 1] - vv[s])
        return qq[s] + c * (v - vv[s])

    def __call__(self, expr):
        items = _parse_expr(expr)
        y = None
        for name, c in items:
            t = c * (np.ones(self.data.shape[0]) if name == "1" else self.term(name))
            y = t if y is None else y + t
        return y


class Waves(_Mapped):
    """time-domain table (.t2 of a TRAN or POP analysis) with pwlsim-name access.

    t_offset = pwlsim time of the table's t = 0, so `t + t_offset` is pwlsim time: the trigger instant deck.t_trig
    for the POP output and for a TRAN after POP (SIMPLIS resets time to 0 at the end of POP), 0 for a TRAN alone.  avg / rms / probe_avg / at take table times (t)."""

    def __init__(self, deck, tab, t_offset=0.0):
        super().__init__(deck, tab["names"], tab["data"][:, :])
        self.kind = tab["kind"]
        self.t = tab["data"][:, 0].copy()
        self.t_offset = float(t_offset or 0.0)

    def _col(self, i):
        return self.data[:, i]

    def window(self, t0=None, t1=None):
        t0 = self.t[0] if t0 is None else t0
        t1 = self.t[-1] if t1 is None else t1
        return t0, t1

    def _integrate(self, y, t0, t1):
        """trapezoidal integral of the sampled y over [t0, t1] (event pairs kept, boundaries interpolated)"""
        t = self.t
        m = (t > t0) & (t < t1)
        tt = np.concatenate([[t0], t[m], [t1]])
        yy = np.concatenate([[np.interp(t0, t, y)], y[m], [np.interp(t1, t, y)]])
        return float(np.sum(0.5 * (yy[1:] + yy[:-1]) * np.diff(tt)))

    def avg(self, expr, t0=None, t1=None):
        t0, t1 = self.window(t0, t1)
        return self._integrate(self(expr), t0, t1) / (t1 - t0)

    def rms(self, expr, t0=None, t1=None):
        t0, t1 = self.window(t0, t1)
        y = self(expr)
        return math.sqrt(max(self._integrate(y * y, t0, t1) / (t1 - t0), 0.0))

    def power(self, element, t0=None, t1=None):
        """average power absorbed by a pwlsim element (passive convention; XF: sum over windings)"""
        t0, t1 = self.window(t0, t1)
        e = self.deck.el[element]
        if e["kind"] == "XF":
            p = 0.0
            for j in range(len(e["windings"])):
                p += self._integrate(self("%s.w%d.v" % (element, j)) * self("%s.w%d.i" % (element, j)), t0, t1)
            return p / (t1 - t0)
        if e["kind"] == "K":
            return 0.0
        return self._integrate(self(element + ".v") * self(element + ".i"), t0, t1) / (t1 - t0)

    def peak(self, expr, t0=None, t1=None):
        t0, t1 = self.window(t0, t1)
        y = self(expr)
        m = (self.t >= t0) & (self.t <= t1)
        ym, tm = y[m], self.t[m]
        i, j = int(np.argmax(ym)), int(np.argmin(ym))
        return dict(max=float(ym[i]), t_max=float(tm[i]), min=float(ym[j]), t_min=float(tm[j]))

    def at(self, expr, times):
        """linear interpolation of the samples at the given table times"""
        return np.interp(np.asarray(times, float), self.t, self(expr))

    def probe(self, name):
        """filtered probe state V_p (see export(probes=))"""
        return self._raw_node_num(self.deck.probes[name]["node"])

    def probe_avg(self, name, t0=None, t1=None, snap=1e-12):
        """exact average of a probe's expression over [t0, t1] from its smooth state: tau_f dV_p/dt + avg V_p
        (trapezoid of V_p).  A window end within `snap` seconds of a SIMPLIS switching instant (sample cluster, e.g.
        the VCO edge that starts a period) is moved onto it, where V_p is sampled exactly; otherwise V_p is
        interpolated linearly (error ~ the slope jumps of V_p times the sample spacing)."""
        t0, t1 = self.window(t0, t1)
        pr = self.deck.probes[name]
        v = self.probe(name)
        if snap and not hasattr(self, "_cl_t"):
            cl = sample_clusters(self.t, max(self.t[-1] - self.t[0], 1e-300))
            self._cl_t = np.array([0.5 * (self.t[a] + self.t[b_]) for a, b_ in cl]) if cl else np.zeros(0)
            self._cl_i = np.array([b_ for a, b_ in cl], dtype=int) if cl else np.zeros(0, dtype=int)

        def val(tq):
            if snap and len(self._cl_t):
                j = int(np.argmin(np.abs(self._cl_t - tq)))
                if abs(self._cl_t[j] - tq) <= snap:
                    return float(v[self._cl_i[j]]), float(self._cl_t[j])
            return float(np.interp(tq, self.t, v)), tq
        v0, t0s = val(t0)
        v1, t1s = val(t1)
        return pr.get("ref", 0.0) + (pr["C"] * (v1 - v0) + self._integrate(v, t0s, t1s) / pr["R"]) / (t1s - t0s)


class ACData(_Mapped):
    """small-signal table (.f2) with pwlsim-name access: complex arrays over f"""

    def __init__(self, deck, tab):
        names = tab["names"]
        f = tab["data"][:, 0]
        cn, cols = [], []
        for k in range(1, len(names), 2):
            n = names[k]
            if not n.endswith(".REAL") or names[k + 1] != n[:-5] + ".IMAG":
                raise SimplisError("AC table: real / imaginary columns do not pair at %r" % n)
            cn.append(n[:-5])
            cols.append(tab["data"][:, k] + 1j * tab["data"][:, k + 1])
        super().__init__(deck, cn, np.array(cols).T if cols else np.zeros((len(f), 0), complex))
        self.f = f.copy()

    def _col(self, i):
        return self.data[:, i]

    def transfer(self, expr, inp=None):
        """expr per unit of the injected AC source: H = X / (V+ - V-) of the AC source; inp = control name"""
        d = self.deck
        name = inp or d.ac_input
        c = d.ctrl[name]
        src = c["source"]
        # the AC source voltage = V(node) - V(n0); computed from the node columns
        v_ac = self._ac_source_voltage(src)
        return self(expr) / v_ac

    def probe_transfer(self, name, inp=None):
        """transfer of a probe's expression x per unit of the AC source: H_x = H_Vp (1 + j w tau_f) / R_p"""
        pr = self.deck.probes[name]
        hv = self._raw_node_num(pr["node"]) / self._ac_source_voltage(self.deck.ctrl[inp or self.deck.ac_input][
            "source"])
        return hv * (1.0 + 2j * np.pi * self.f * pr["C"] * pr["R"]) / pr["R"]

    def _ac_source_voltage(self, src):
        d = self.deck
        for ln in d.text.splitlines():
            f = ln.split()
            if f and f[0] == src:
                n1, n2 = int(f[1]), int(f[2])
                return self._raw_node_num(n1) - (self._raw_node_num(n2) if n2 else 0.0)
        raise SimplisError("AC source %s not found in the deck" % src)


class SimplisRun(object):
    """outcome of one solver run: ok, dir, deck (Deck or None), deck_path, sha256, exe, cmd, pid, returncode,
    wall_s, banner, log, errors [dict(id, text[, source='warn'])], warnings [dict(id, text)] (the <deck>.warn file),
    dbg (license checkouts, POP summary), init (exit state), tables {'t2': ..., 'f2': ...}, waves (Waves of the .t2
    or None), ac (ACData or None), timed_out, tables_kept"""

    def __init__(self, **kw):
        self.__dict__.update(kw)

    def summary(self):
        keys = ("ok", "dir", "sha256", "exe", "returncode", "wall_s", "banner", "timed_out")
        out = {k: getattr(self, k, None) for k in keys}
        out["errors"] = self.errors
        out["warnings"] = getattr(self, "warnings", [])
        out["pop"] = {k: v for k, v in (self.dbg or {}).items() if k != "raw"}
        out["cpu_s"] = (self.log or {}).get("cpu_s")
        out["passes"] = (self.log or {}).get("passes")
        return out

    def _init(self, key):
        """.init value by key; SIMPLIS writes device names with the keyword part upper-cased (case-insensitive
        fallback for decks whose names differ in case)"""
        if key in self.init:
            return self.init[key]
        ku = key.upper()
        for k, v in self.init.items():
            if k.upper() == ku:
                return v
        raise KeyError(key)

    def state(self, name):
        """exit state (.init, 17 digits) of a pwlsim state 'C.v', 'L.i', 'CQ.q', 'D.q' (emulated tau)"""
        d = self.deck
        m = re.match(r"^(.+)\.([viq])$", name)
        if not m or m.group(1) not in d.el:
            raise SimplisError("unknown pwlsim state %r" % name)
        el, what = m.group(1), m.group(2)
        e = d.el[el]
        if e["kind"] == "C" and what == "v":
            return self._init("V(%s)" % d.dev[el])
        if e["kind"] == "L" and what == "i":
            return self._init("I(%s)" % d.dev[el])
        if e["kind"] == "CQ":
            v = self._init("V(%s)" % d.dev[el])
            return v if what == "v" else _cq_q_of_v(e["qv"], v)
        if e["kind"] == "D" and e.get("model") == "charge" and what == "q":
            aux = d.tau_aux[el]
            return aux["tau"] * self._init("V(%s)" % aux["cq"])
        raise SimplisError("no exit state for %s" % name)


# =============================================================================================================
# run
# =============================================================================================================
def _claim_dir(out_dir):
    """claim `out_dir` for one run: a new directory (os.mkdir, atomic) or an existing empty one, claimed by creating
    CLAIM_FILE with O_CREAT | O_EXCL (atomic): of two run() calls racing for the same directory exactly one proceeds,
    the other gets SimplisError (two runs on one deck file would both fail on SIMPLIS's lock, error 5023)."""
    out_dir = os.path.abspath(out_dir)
    parent = os.path.dirname(out_dir)
    if parent:
        os.makedirs(parent, exist_ok=True)
    try:
        os.mkdir(out_dir)
    except FileExistsError:
        if not os.path.isdir(out_dir):
            raise SimplisError("output path %s exists and is not a directory" % out_dir)
        if [f for f in os.listdir(out_dir) if f != CLAIM_FILE]:
            raise SimplisError("output directory %s exists and is not empty (runs never reuse a directory)" % out_dir)
    try:
        fd = os.open(os.path.join(out_dir, CLAIM_FILE), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise SimplisError("output directory %s is claimed by another run() call (%s exists; runs never share a "
                           "directory)" % (out_dir, CLAIM_FILE))
    with os.fdopen(fd, "w") as fh:
        fh.write("claimed by simplis_bridge %s run(), pid %d, %s\n" % (__version__, os.getpid(),
                                                                      time.strftime("%Y-%m-%d %H:%M:%S")))
    others = [f for f in os.listdir(out_dir) if f != CLAIM_FILE]
    if others:
        raise SimplisError("output directory %s is not empty (%s) (runs never reuse a directory)" % (
            out_dir, ", ".join(sorted(others)[:5])))
    return out_dir


def run(deck, out_dir=None, timeout=600.0, exe=None, name="deck", raise_on_error=True, keep_tables=None):
    """run the standalone solver on `deck` (Deck, deck text or path of a .ckt) in a fresh directory.

    out_dir   a directory that must not exist yet or be empty (task-owned); None -> a new unique directory under
              $SIMPLIS_RUN_ROOT (or the system temp directory).  Existing non-empty directories are refused; the
              directory is claimed atomically (marker file simplis_bridge.claim), so two calls never share it.
    timeout   seconds; on expiry only the solver process started here is killed (SolverError, timed_out=True)
    exe       solver path (None: $SIMPLIS_EXE, else the default installation); a named solver that does not exist
              raises SolverNotFound (never replaced by another one)
    keep_tables  False: delete the .t2 / .f2 files this run wrote once they are parsed (the data stay in memory in
              run.tables / waves / ac; 37 MB for one POP cross-check of a resonant LCC converter); None: RUN_DEFAULTS['keep_tables'] (True).
              Tables of a failed run are always kept.
    Messages: errors = the <deck>.err messages, plus -- when the POP failed and SIMPLIS continued with a transient
    (pop['td_after_fail']), which it reports in <deck>.warn with exit code 0 -- the .warn messages (source 'warn');
    warnings = every .warn message.
    Returns SimplisRun; raises SolverError on solver errors / POP failure when raise_on_error."""
    exe_path = solver_path(exe)
    if exe_path is None:
        if exe:
            raise SolverNotFound("simplis.exe not found at the requested path %s" % exe)
        if os.environ.get("SIMPLIS_EXE"):
            raise SolverNotFound("simplis.exe not found at $SIMPLIS_EXE = %s" % os.environ["SIMPLIS_EXE"])
        raise SolverNotFound("simplis.exe not found (searched SIMPLIS_EXE, tools.local.json, PATH; see pwlx.toolpaths)")
    exe = exe_path
    keep = RUN_DEFAULTS.get("keep_tables", True) if keep_tables is None else bool(keep_tables)
    if out_dir is None:
        root = os.environ.get("SIMPLIS_RUN_ROOT") or tempfile.gettempdir()
        os.makedirs(root, exist_ok=True)
        out_dir = tempfile.mkdtemp(prefix="simplis_", dir=root)
    else:
        out_dir = _claim_dir(out_dir)
    d = deck if isinstance(deck, Deck) else None
    if d is not None:
        text = d.text
    elif isinstance(deck, str) and os.path.isfile(deck):
        with open(deck, "r", encoding="ascii", errors="replace") as fh:
            text = fh.read()
    else:
        text = str(deck)
    fn = name + ".ckt"
    path = os.path.join(out_dir, fn)
    with open(path, "w", encoding="ascii", errors="replace", newline="\n") as fh:
        fh.write(text)
    sha = hashlib.sha256(text.encode("ascii", "replace")).hexdigest()
    cmd = [exe, fn, "-f"]
    flags = 0x08000000 if os.name == "nt" else 0      # CREATE_NO_WINDOW
    t0 = time.perf_counter()
    timed_out = False
    with open(os.path.join(out_dir, "solver.log"), "wb") as log:
        proc = subprocess.Popen(cmd, cwd=out_dir, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                creationflags=flags)
        pid = proc.pid
        try:
            rc = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            rc = proc.wait()
            timed_out = True
    wall = time.perf_counter() - t0
    lg = read_log(os.path.join(out_dir, "solver.log"))
    errs = read_err(os.path.join(out_dir, fn + ".err"))
    warns = read_err(os.path.join(out_dir, fn + ".warn"))
    dbg = read_dbg(os.path.join(out_dir, fn + ".dbg"))
    init = read_init(os.path.join(out_dir, fn + ".init"))
    if dbg.get("pop_ok") is False and warns:
        # POP failed and SIMPLIS continued with the transient of TD_RUN_AFTER_POP_FAILS: exit code 0, no .err, the
        # failure message (5019 ...) is in <deck>.warn
        known = set(m_["id"] for m_ in errs)
        for m_ in warns:
            if m_["id"] is None or m_["id"] not in known:
                errs.append(dict(m_, source="warn"))
    tables, waves, acd = {}, None, None
    for ext in ("t2", "f2"):
        p = os.path.join(out_dir, fn + "." + ext)
        if os.path.isfile(p):
            try:
                tables[ext] = read_table(p)
            except (SimplisError, ValueError) as exc:
                errs.append(dict(id=None, text="table %s unreadable: %s" % (ext, exc)))
    if d is not None:
        if "t2" in tables:
            # pwlsim time of the table's t = 0: SIMPLIS resets time to 0 at the end of POP (periodic sources keep
            # their phase: Reference Manual ch. 10 'The Time Variable During POP Analysis'), so the POP output and a
            # TRAN after POP both start at the trigger instant, pwlsim t = t_trig
            pop_first = bool(d.analyses) and d.analyses[0] == "pop"
            waves = Waves(d, tables["t2"], t_offset=(d.t_trig if pop_first else 0.0))
        if "f2" in tables:
            acd = ACData(d, tables["f2"])
    ok = (rc == 0 and not timed_out and not errs and (dbg.get("pop_ok") is not False))
    kept = True
    if ok and not keep:
        for ext in tables:
            try:
                os.remove(os.path.join(out_dir, fn + "." + ext))
                kept = False
            except OSError:
                pass
    r = SimplisRun(ok=ok, dir=out_dir, deck=d, deck_path=path, sha256=sha, exe=exe, cmd=cmd, pid=pid,
                   returncode=rc, wall_s=wall, banner=lg.get("banner"), log=lg, errors=errs, warnings=warns, dbg=dbg,
                   init=init, tables=tables, waves=waves, ac=acd, timed_out=timed_out, tables_kept=kept)
    with open(os.path.join(out_dir, "run.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(r.summary(), deck=(d.summary() if d is not None else None), bridge=__version__,
                       cmd=cmd, pid=pid, tables_kept=kept), fh, indent=1, default=str)
    if raise_on_error and not ok:
        msg = "; ".join("[%s] %s" % (m["id"], " ".join(m["text"].split())[:300]) for m in errs) or \
              ("timeout after %.0f s" % timeout if timed_out else "exit code %s" % rc)
        if dbg.get("pop_ok") is False:
            msg = "POP failed (%s): %s" % (dbg.get("pop_fail") or "see .dbg", msg)
        raise SolverError("SIMPLIS failed in %s: %s" % (out_dir, msg), run=r)
    return r


# =============================================================================================================
# pwlsim helpers (exact values of a pwlsim Result at arbitrary times)
# =============================================================================================================
def sample_clusters(t, T, rel=1e-15):
    """SIMPLIS writes every switching instant as a cluster of samples (before / after, ~1e-21 s apart; several for
    cascaded events).  Returns a list of (first index, last index) of the clusters (gaps < rel * T, or < 16 ulp of t:
    late in a long transient the ~1e-21 s spacing is below the resolution of t: SIMPLIS then writes 0 ... 4 ulp)."""
    t = np.asarray(t, float)
    if len(t) < 2:
        return []
    gap = np.diff(t) < np.maximum(rel * T, 16.0 * np.spacing(np.abs(t[1:])))
    out, j = [], 0
    while j < len(gap):
        if gap[j]:
            k = j
            while k < len(gap) and gap[k]:
                k += 1
            out.append((j, k))
            j = k
        else:
            j += 1
    return out


class PwlGrid(object):
    """exact pwlsim solution of a Result at the sample times t of a SIMPLIS table (pwlsim time, inside
    [res.t0, res.t1]).  The full state z (states and inputs) at every time is computed once -- per recorded piece the
    first time by Result._state_at (dyadic composition of the cached exponentials), the following ones by
    z <- z + E(dt) z with E = e^{M dt} - I (pwlsim.expm_e, cached per configuration and step) -- and an output
    expression is then one product per piece.
    Event alignment (T given): SIMPLIS sample clusters (switching instants) and pwlsim piece boundaries are matched
    one-to-one in time order within tol = max(tol_abs, tol_rel T) (defaults 1e-12 s, 5e-8 T: the two programs place
    an event at slightly different times when their orbits differ slightly -- a crossing with a small rate, e.g. the
    end of a reverse recovery at 20 mA, turns a 1e-8 relative orbit difference into a 1e-13 s time difference); a
    matched cluster's first sample takes the pwlsim state at the end of the piece ending there (before the event),
    its other samples the start of the last piece beginning there (after the event, cascades included).  Clusters
    without a pwlsim event nearby (control-logic events) are evaluated at their times.  `aligned` / `unmatched` =
    numbers of matched / other clusters, `max_offset` = largest |time difference| of a matched pair."""

    def __init__(self, res, t, T=None, tol_abs=1e-12, tol_rel=5e-8):
        import pwlsim as P
        self.res = res
        t = np.atleast_1d(np.asarray(t, float))
        self.t = t
        n = len(t)
        npcs = len(res.pieces)
        tas = np.array([p.ta for p in res.pieces])
        tbs = np.array([p.tb for p in res.pieces])
        # piece index and a fixed state (piece end / start) for event-aligned samples
        fixed = {}            # sample index -> (piece index, 'a' | 'b')
        self.aligned, self.unmatched, self.max_offset = 0, 0, 0.0
        if T is not None and npcs > 1:
            bnd = np.unique(tas[1:])
            tol = max(tol_abs, tol_rel * T)
            used = np.zeros(len(bnd), dtype=bool)
            jb = 0
            for (j0, j1) in sample_clusters(t, T):
                tc = 0.5 * (t[j0] + t[j1])
                while jb < len(bnd) and (bnd[jb] < tc - tol or used[jb]):
                    jb += 1
                cand = [c for c in range(jb, len(bnd)) if bnd[c] <= tc + tol and not used[c]]
                if not cand:
                    self.unmatched += 1
                    continue
                c = min(cand, key=lambda q: abs(bnd[q] - tc))
                used[c] = True
                self.max_offset = max(self.max_offset, abs(bnd[c] - tc))
                tb = bnd[c]
                # piece ending at tb (before the first event at tb) and the last piece starting at tb
                k_end = int(np.nonzero(tbs <= tb + 1e-300)[0][-1]) if np.any(tbs <= tb) else 0
                starts = np.nonzero(tas == tb)[0]
                k_start = int(starts[-1]) if len(starts) else min(k_end + 1, npcs - 1)
                fixed[j0] = (k_end, "b")
                for jj in range(j0 + 1, j1 + 1):
                    fixed[jj] = (k_start, "a")
                self.aligned += 1
        order = np.argsort(t, kind="stable")
        ts = t[order]
        ks = np.clip(np.searchsorted(tas, ts, side="right") - 1, 0, npcs - 1)
        Zs = np.empty((n, res.net.N))
        kout = ks.copy()
        phases = np.empty(len(ts))
        cache = {}
        prev = None             # (piece index, time, z) of the last regular sample
        for ii in range(n):
            j = order[ii]
            if j in fixed:
                kk, side = fixed[j]
                p = res.pieces[kk]
                Zs[ii] = p.zb if side == "b" else p.za
                kout[ii] = kk
                phases[ii] = p.tb - p.ta if side == "b" else 0.0
                prev = None
                continue
            kk = ks[ii]
            p = res.pieces[kk]
            phases[ii] = min(max(ts[ii] - p.ta, 0.0), p.tb - p.ta)
            if prev is not None and prev[0] == kk and ts[ii] >= prev[1]:
                dt = ts[ii] - prev[1]
                z = prev[2]
                if dt > 0.0:
                    key = (p.aid, float("%.12e" % dt))
                    E = cache.get(key)
                    if E is None:
                        E = P.expm_e(res._algs[p.aid].M, key[1])
                        cache[key] = E
                    z = z + E @ z
            else:
                z = res._state_at(p, phases[ii])
            Zs[ii] = z
            prev = (kk, ts[ii], z)
        self.Z = np.empty_like(Zs)
        self.Z[order] = Zs
        self.k = np.empty_like(kout)
        self.k[order] = kout
        self.phases = np.empty_like(phases)
        self.phases[order] = phases

    def __call__(self, expr):
        res = self.res
        c, c0 = res._coef(expr)
        y = np.empty(len(self.t))
        for kk in np.unique(self.k):
            m = self.k == kk
            piece = res.pieces[kk]
            r = c @ res._algs[piece.aid].Y
            evaluate = getattr(piece, "output_values", None)
            if evaluate is None:
                y[m] = self.Z[m] @ r + c0
            else:
                r[res.observations.constant_column] += c0
                y[m] = evaluate(r, self.phases[m], self.Z[m])
        return y


def pwl_eval(res, expr, t):
    """exact value of a pwlsim output expression at the times t of a Result (see PwlGrid)"""
    return PwlGrid(res, t)(expr)


def pwl_state_at(res, t):
    """exact pwlsim state vector at time t of a Result (see pwl_eval)"""
    tas = np.array([p.ta for p in res.pieces])
    k = int(np.clip(np.searchsorted(tas, t, side="right") - 1, 0, len(res.pieces) - 1))
    p = res.pieces[k]
    z = res._state_at(p, min(max(t - p.ta, 0.0), p.tb - p.ta))
    return z[:res.net.n].copy()


def _pwl_state_key_after(res, t, tol=None):
    """(state vector, configuration key) of a Result just after time t, i.e. after every event at t (the last piece
    starting within tol = 1e-12 T of t, else the piece containing t): the start of a pwlsim transient at t0 = t"""
    tol = 1e-12 * float(res.span) if tol is None else tol
    tas = np.array([p.ta for p in res.pieces])
    near = np.nonzero(np.abs(tas - t) <= tol)[0]
    if len(near):
        k = int(near[-1])
        tau = 0.0
    else:
        k = int(np.clip(np.searchsorted(tas, t, side="right") - 1, 0, len(res.pieces) - 1))
        tau = min(max(t - res.pieces[k].ta, 0.0), res.pieces[k].tb - res.pieces[k].ta)
    p = res.pieces[k]
    z = res._state_at(p, tau)
    return z[:res.net.n].copy(), tuple(res._algs[p.aid].key)


def _trapz(t, y):
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(t)))


# =============================================================================================================
# cross-check of a pwlsim steady state against SIMPLIS POP
# =============================================================================================================
EXPLAIN = {
    "quadrature": "SIMPLIS integrals are trapezoidal sums over its printed samples (PSP_NPT uniform points + both "
                  "sides of every switching instant, 7 significant digits); fast exponential transients between two "
                  "samples (C_oss discharge at a hard turn-on, R_on C_oss ~ 10 ps; channel take-over at a ZVS "
                  "turn-on) are not resolved and their integrals are overestimated.  'pwl@grid' applies the same "
                  "trapezoid to the exact pwlsim solution at SIMPLIS's sample times: simplis - pwl@grid is the "
                  "solver difference, pwl@grid - pwl is the quadrature error of the sampled data.",
    "tau": "SIMPLIS has no charge-control diode: tau diodes are either emulated (tau_model='charge': aux. integrator "
           "+ comparators + OR gate, thresholds offset by h/2) or exported without recovery (tau_model='none', a "
           "different model: compare with pwlsim at tau=None).",
    "rmin": "SIMPLIS switches / PWL resistors need r_on > 0: pwlsim r_on = 0 (ideal body diodes) is floored at "
            "r_min (extra drop r_min i, extra loss r_min i^2); r_off = inf is capped at r_max.",
    "cq": "PWL capacitors use the identical q(v) breakpoints in both programs (PWLC model); no resegmentation "
          "unless a table has more than 255 segments (refused).",
    "vpwlr": "pwlsim diodes switch at v_ak = V_F (off->on) and i = 0 (on->off); the SIMPLIS VPWLR changes segment at "
             "the intersection v* = V_F r_off/(r_off - r_on) of the same two branches: identical branches, the "
             "currents differ by <= V_F/r_off inside a band of width V_F r_on/r_off.",
    "digits": "SIMPLIS prints 7 significant digits in .t2/.f2 (relative rounding 5e-8 per sample); the exit state "
              ".init has 17 digits (used for the state comparison).",
}


def _event_mask(t, T, rel=1e-9):
    """samples within rel*T of a SIMPLIS switching instant (the forced sample pairs < 1e-15 T apart)"""
    dt = np.diff(t)
    ev = np.nonzero(dt < 1e-15 * T)[0]
    m = np.zeros(len(t), dtype=bool)
    if len(ev):
        te = 0.5 * (t[ev] + t[ev + 1])
        idx = np.searchsorted(te, t)
        lo = np.abs(t - te[np.clip(idx - 1, 0, len(te) - 1)])
        hi = np.abs(t - te[np.clip(idx, 0, len(te) - 1)])
        m = np.minimum(lo, hi) <= rel * T
    return m


def cross_check(ckt, T, gates, res=None, sim=None, out_dir=None, start="pwl", npt=20001, elements=None,
                waves=None, timeout=600.0, export_kw=None, steady_kw=None, run_kw=None, grid=True, modulator=None,
                output=None, precision=None):
    """the same circuit and operating point solved by pwlsim steady_state and SIMPLIS POP.

    res        pwlsim steady-state Result (computed here with sim.steady_state(**steady_kw) if None; its cpu and wall
               time are reported)
    start      'pwl': SIMPLIS POP starts from pwlsim's periodic state (fast); 'default': from the element initial
               values (independent start; POP must find the orbit itself)
    npt        PSP_NPT of the printed POP period
    elements   element names compared (default: every element except K)
    waves      expressions whose waveforms are compared (default: every state output and every node voltage)
    grid       also evaluate the exact pwlsim solution at SIMPLIS's sample times (pwl@grid)
    modulator  export the gates of this modulator (PWM / PhaseShift / VCO) instead of the fixed schedule: checks that
               the modulator reproduces the pwlsim schedule at the operating point (T, gates must be the pwlsim
               schedule of the same operating point, e.g. from modulator_schedule)
    output     the output current for 'I_o': an element name (its '.i') or a linear pwlsim expression (e.g.
               'Rl.i'); None: the element named 'Vo', else 'RL' (convention of the evalkit topologies), else the same
               names in any case ('vo', 'Rl'); it gets a filtered probe (exact average).  Without one, 'I_o' is {}
               and a note says so.
    A Simulator (sim, or res.sim) with state triggers (add_trigger) is refused (ExportError): the deck would hold
    the fixed schedule only.
    precision  the Simulator setting where this call builds the Simulator (sim and res None): the argument, else
               PWLSIM_PRECISION (else InputError)
    Returns a dict: states (+ states_skipped), quantities (+ quantities_skipped), I_o, waveforms, timing, deck / run
    summary, notes, explain (texts), plus the SimplisRun ('_run') and the pwlsim Result ('_res') (drop the '_' keys
    before json.dump)."""
    import pwlsim as P
    steady_kw = dict(steady_kw or {})
    export_kw = dict(export_kw or {})
    run_kw = dict(run_kw or {})
    if sim is None:
        sim = res.sim if res is not None else P.Simulator(ckt, T, gates, precision=precision)
    _refuse_triggers(sim, "cross_check")
    if res is not None and getattr(res, "sim", None) is not sim:
        _refuse_triggers(res.sim, "cross_check (res.sim)")
    # output current: an element ('.i') or a linear expression; default 'Vo', else 'RL'
    out_name = out_expr = None
    if output is not None:
        out_name = str(output)
        out_expr = out_name + ".i" if out_name in ckt else out_name
    else:
        for nm in ("Vo", "RL"):
            if nm in ckt:
                out_name, out_expr = nm, nm + ".i"
                break
        if out_name is None:
            # the same names in any case ('vo', 'Rl'): exact names keep priority
            low = {e.name.lower(): e.name for e in ckt.elements}
            for nm in ("vo", "rl"):
                if nm in low:
                    out_name, out_expr = low[nm], low[nm] + ".i"
                    break
    timing = {}
    if res is None:
        t0 = time.perf_counter()
        res = sim.steady_state(**steady_kw)
        timing["pwl_steady_wall_s"] = time.perf_counter() - t0
    timing["pwl_steady_cpu_s"] = res.info.get("cpu_total_s")
    timing["pwl_iterations"] = res.info.get("iterations")
    popkw = dict(export_kw.pop("pop", {}))
    popkw["cycles"] = 1
    # filtered probes of the output and source currents: exact averages (I_o, P_in = -V avg(I)) from smooth states
    cprb = {}
    for e in ckt.elements:
        if e.kind in ("V", "I") or e.name in ("Vo", "RL"):
            cprb["avg_" + _sanitize(e.name)] = (e.name + ".i", 10.0 * T, res.avg(e.name + ".i"))
    pk_out = None
    if out_expr is not None:
        pk_out = "avg_" + _sanitize(out_name) if out_name in ckt else "avg_output"
        if pk_out not in cprb:
            cprb[pk_out] = (out_expr, 10.0 * T, res.avg(out_expr))
    export_kw["probes"] = dict(cprb, **export_kw.get("probes", {}))
    export_kw.setdefault("precision", sim.precision)
    if modulator is not None:
        g_ex = {k: v for k, v in (gates or {}).items() if k not in modulator.gates()}
        deck = export(ckt, T, g_ex, "pop", modulator=modulator, x0=(res.x0 if start == "pwl" else None), npt=npt,
                      pop=popkw, **export_kw)
    else:
        deck = export(ckt, T, gates, "pop", x0=(res.x0 if start == "pwl" else None), npt=npt, pop=popkw,
                      **export_kw)
    r = run(deck, out_dir, timeout=timeout, **run_kw)
    timing.update(simplis_wall_s=r.wall_s, simplis_cpu_s=r.log.get("cpu_s"),
                  pop_iterations=r.dbg.get("pop_iterations"), pop_convergence=r.dbg.get("pop_convergence"))
    w = r.waves
    tt = w.t + deck.t_trig                    # pwlsim time of the SIMPLIS samples
    t_abs = np.mod(tt - res.t0, res.span) + res.t0
    if tt[-1] - tt[0] >= res.span * (1 - 1e-12):
        t_abs[-1] = res.t0 + res.span
    out = dict(deck=deck.summary(), run=r.summary(), timing=timing, notes=list(deck.notes), explain=EXPLAIN,
               t_trig=deck.t_trig, T=T, npt=npt, start=start)
    # ---- states at the trigger instant (exit state of POP, 17 digits)
    xs = pwl_state_at(res, res.t0 + (deck.t_trig % res.span)) if deck.t_trig else np.array(res.x0, float)
    st = []
    skipped = []
    for i, s in enumerate(sim.state_names):
        try:
            vs = r.state(s)
        except (SimplisError, KeyError) as exc:
            # states without a SIMPLIS counterpart (elements replaced by cap_networks, tau charges with
            # tau_model='none'); listed, not compared
            skipped.append(dict(state=s, reason="%s: %s" % (type(exc).__name__, str(exc)[:120])))
            continue
        _, yy = res.wave(s)
        scale = float(max(np.max(np.abs(yy)), 1e-300))
        st.append(dict(state=s, pwl=float(xs[i]), simplis=float(vs), diff=float(vs - xs[i]),
                       scale=scale, rel=float(abs(vs - xs[i]) / scale)))
    out["states"] = st
    out["states_skipped"] = skipped
    out["state_rel_max"] = max((q["rel"] for q in st), default=None)
    # ---- quantities per element
    els = [nm for nm in (elements or [e.name for e in ckt.elements if e.kind != "K"]) if nm in deck.el]
    cache = {}
    t_g0 = time.perf_counter()
    pgrid = PwlGrid(res, t_abs, T=res.span) if grid else None
    timing["pwl_grid_s"] = time.perf_counter() - t_g0

    def pg(expr):
        if pgrid is None:
            return None
        if expr not in cache:
            cache[expr] = pgrid(expr)
        return cache[expr]
    span = w.t[-1] - w.t[0]
    p_in_ref = sum(max(-res.power(e.name), 0.0) for e in ckt.elements if e.kind in ("V", "I")) or 1.0
    # circuit scales (floors of the relative measures: signals at rounding level are compared to 1e-9 of these)
    v_cols = [i for i, nme in enumerate(w.names) if nme.startswith("V(")]
    i_cols = [i for i, nme in enumerate(w.names) if nme.startswith("I(")]
    V_scale = float(np.max(np.abs(w.data[:, v_cols]))) if v_cols else 1.0
    I_scale = float(np.max([res.rms(e.name + ".i") for e in ckt.elements if e.kind not in ("K", "XF")] or [1.0]))
    out["scales"] = dict(V=V_scale, I=I_scale, P=p_in_ref, floor=1e-9)
    # states also relative to the circuit scale of their kind (voltage, current, charge): a state with a tiny swing of
    # its own (e.g. a transformer-network capacitor at 0.25 mV in a kV circuit) is then not judged by its own maximum
    q_scale = max([s_["scale"] for s_ in st if s_["state"].endswith(".q")] or [1.0])
    for s_ in st:
        ks = V_scale if s_["state"].endswith(".v") else (I_scale if s_["state"].endswith(".i") else q_scale)
        s_["scale_kind"] = float(ks)
        s_["rel_kind"] = float(abs(s_["diff"]) / max(ks, 1e-300))
    out["state_rel_kind_max"] = max((s_["rel_kind"] for s_ in st), default=None)
    q = []
    q_skipped = []
    for nm in els:
        e = ckt[nm]
        if e.kind == "XF" and not deck.xf_sense:
            # winding currents are printable only through the sense sources (export(xf_sense=True))
            q_skipped.append(dict(element=nm, reason="xf_sense=False: winding currents not in the SIMPLIS output"))
            continue
        try:
            cur = ["%s.w%d.i" % (nm, j) for j in range(len(e.val))] if e.kind == "XF" else [nm + ".i"]
            rows_e = []
            for ce in cur:
                ys = w(ce)
                ip = pg(ce)
                rms_p = res.rms(ce)
                pk_p = res.peak(ce)
                row = dict(element=nm, expr=ce, kind=e.kind,
                           avg_simplis=_trapz(w.t, ys) / span, avg_pwl=res.avg(ce),
                           rms_simplis=math.sqrt(max(_trapz(w.t, ys * ys) / span, 0.0)), rms_pwl=rms_p,
                           max_simplis=float(np.max(ys)), max_pwl=pk_p["max"], min_simplis=float(np.min(ys)),
                           min_pwl=pk_p["min"], scale=max(rms_p, 1e-9 * I_scale, 1e-300))
                if ip is not None:
                    row.update(avg_pwl_grid=_trapz(w.t, ip) / span,
                               rms_pwl_grid=math.sqrt(max(_trapz(w.t, ip * ip) / span, 0.0)),
                               max_pwl_grid=float(np.max(ip)), min_pwl_grid=float(np.min(ip)))
                rows_e.append(row)
            if e.kind == "XF":
                ps = sum(_trapz(w.t, w("%s.w%d.v" % (nm, j)) * w("%s.w%d.i" % (nm, j))) for j in
                         range(len(e.val))) / span
            else:
                ps = _trapz(w.t, w(nm + ".v") * w(nm + ".i")) / span
            row = dict(element=nm, expr="P(%s)" % nm, kind=e.kind, power_simplis=ps, power_pwl=res.power(nm),
                       scale=p_in_ref)
            if grid:
                if e.kind == "XF":
                    row["power_pwl_grid"] = sum(_trapz(w.t, pg("%s.w%d.v" % (nm, j)) * pg("%s.w%d.i" % (nm, j)))
                                                for j in range(len(e.val))) / span
                else:
                    row["power_pwl_grid"] = _trapz(w.t, pg(nm + ".v") * pg(nm + ".i")) / span
            rows_e.append(row)
        except SimplisError as exc:
            q_skipped.append(dict(element=nm, reason=str(exc)[:160]))
            continue
        q += rows_e
    for row in q:
        for k in ("avg", "rms", "max", "min", "power"):
            if k + "_simplis" in row:
                row[k + "_dev_total"] = (row[k + "_simplis"] - row[k + "_pwl"]) / row["scale"]
                if k + "_pwl_grid" in row:
                    row[k + "_dev_solver"] = (row[k + "_simplis"] - row[k + "_pwl_grid"]) / row["scale"]
                    row[k + "_quadrature"] = (row[k + "_pwl_grid"] - row[k + "_pwl"]) / row["scale"]
    out["quantities"] = q
    out["quantities_skipped"] = q_skipped
    # ---- output current
    io = {}
    if out_expr is not None:
        io = dict(name=out_name, expr=out_expr, I_o_simplis=_trapz(w.t, w(out_expr)) / span,
                  I_o_pwl=res.avg(out_expr))
        if grid:
            io["I_o_pwl_grid"] = _trapz(w.t, pg(out_expr)) / span
        io["rel_total"] = (io["I_o_simplis"] - io["I_o_pwl"]) / max(abs(io["I_o_pwl"]), 1e-300)
        if pk_out in deck.probes:
            io["I_o_simplis_probe"] = w.probe_avg(pk_out)
            io["rel_probe"] = (io["I_o_simplis_probe"] - io["I_o_pwl"]) / max(abs(io["I_o_pwl"]), 1e-300)
        if grid:
            io["rel_solver"] = (io["I_o_simplis"] - io["I_o_pwl_grid"]) / max(abs(io["I_o_pwl"]), 1e-300)
    else:
        out["notes"].append("I_o not computed: no element named 'Vo' or 'RL' (pass output=<element or expression>)")
    out["I_o"] = io
    # exact source averages (probes): P_in of every source
    srcs = []
    for e in ckt.elements:
        pk = "avg_" + _sanitize(e.name)
        if e.kind in ("V", "I") and pk in deck.probes:
            a_s = w.probe_avg(pk)
            a_p = res.avg(e.name + ".i")
            srcs.append(dict(source=e.name, avg_i_simplis_probe=a_s, avg_i_pwl=a_p,
                             rel=(a_s - a_p) / max(abs(a_p), 1e-9 * I_scale, 1e-300),
                             power_simplis_probe=(a_s * e.val if e.kind == "V" else None),
                             power_pwl=res.power(e.name)))
    out["sources"] = srcs
    # ---- waveforms
    nodes = sorted(set(nn for e in ckt.elements if e.kind not in ("K", "XF") for nn in (e.n1, e.n2)) - {"0"})
    wl = waves or (list(sim.state_names) + ["v(%s)" % n for n in nodes])
    evm = np.zeros(len(w.t), dtype=bool)
    for (j0, j1) in sample_clusters(w.t, T):
        evm[j0:j1 + 1] = True
    wv = []
    for ex in wl:
        try:
            ys = w(ex)
        except SimplisError:
            continue
        yp = pg(ex) if grid else np.interp(t_abs, *res.wave(ex))
        d = np.abs(ys - yp)
        ks = (V_scale if (ex.startswith("v(") or ex.endswith(".v")) else I_scale if ex.endswith(".i") else 0.0)
        own = float(np.max(np.abs(yp)))
        sc = float(max(own, 1e-6 * ks, 1e-300))
        dmax = float(np.max(d[~evm])) if (~evm).any() else float(np.max(d))
        wv.append(dict(expr=ex, max_dev=float(np.max(d) / sc), max_dev_off_events=dmax / sc,
                       max_dev_kind=(dmax / ks if ks else None), significant=(bool(own >= 1e-3 * ks) if ks else True),
                       rms_dev=float(math.sqrt(max(_trapz(w.t, d * d), 0.0) / span) / sc), scale=sc,
                       t_max_dev=float(t_abs[int(np.argmax(d))])))
    out["waveforms"] = wv
    out["events_aligned"] = getattr(pgrid, "aligned", None)
    out["events_unmatched"] = getattr(pgrid, "unmatched", None)
    out["events_max_offset_s"] = getattr(pgrid, "max_offset", None)
    # summary: own-scale deviation of the significant signals (own scale >= 1e-3 of the circuit scale of its kind)
    # and the deviation of every signal relative to the circuit scale of its kind (V or I)
    out["waveform_dev_max"] = max((x["max_dev_off_events"] for x in wv if x["significant"]), default=None)
    out["waveform_dev_kind_max"] = max((x["max_dev_kind"] for x in wv if x["max_dev_kind"] is not None),
                                       default=None)
    out["run_dir"] = r.dir
    out["_run"] = r
    out["_res"] = res
    return out


def cross_check_table(cc, kinds=("avg", "rms", "power"), top=None):
    """markdown rows of a cross_check result (largest |solver deviation| first)"""
    rows = []
    for row in cc["quantities"]:
        for k in kinds:
            if k + "_simplis" not in row:
                continue
            rows.append((abs(row.get(k + "_dev_solver", row[k + "_dev_total"])), row["expr"], k, row[k + "_pwl"],
                         row.get(k + "_pwl_grid", float("nan")), row[k + "_simplis"],
                         row.get(k + "_dev_solver", float("nan")), row[k + "_dev_total"]))
    rows.sort(key=lambda x: -x[0])
    if top:
        rows = rows[:top]
    lines = ["| quantity | kind | pwlsim exact | pwlsim @ SIMPLIS grid | SIMPLIS | solver dev | total dev |",
             "|---|---|---|---|---|---|---|"]
    for _, ex, k, a, g, s, dv, dt in rows:
        lines.append("| %s | %s | %.9g | %.9g | %.9g | %.2e | %.2e |" % (ex, k, a, g, s, dv, dt))
    return "\n".join(lines)


def jsonable(obj):
    """copy of a result dict without the private '_' entries and with numpy values converted"""
    if isinstance(obj, dict):
        return {(k if isinstance(k, (str, int, float, bool)) or k is None else "-".join(map(str, k))
                 if isinstance(k, tuple) else str(k)): jsonable(v) for k, v in obj.items()
                if not str(k).startswith("_")}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [jsonable(v) for v in obj.tolist()]
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, complex):
        return [obj.real, obj.imag]
    return obj


# =============================================================================================================
# small-signal analysis (POP + AC) and its validation
# =============================================================================================================
def modulator_schedule(mod, value=None):
    """(T, gates) of the pwlsim schedule that `mod` produces at the control value `value` (default: its operating
    point): PWM -> pwlsim.pwm, PhaseShift -> pwlsim.fullbridge(shift = phi T/2), VCO -> fullbridge / halfbridge at
    T = 1/f"""
    import pwlsim as P
    if isinstance(mod, PWM):
        d = mod.duty if value is None else float(value)
        return mod.T, P.pwm(mod.T, d, mod.dead, mod.phase, mod.hi, mod.lo)
    if isinstance(mod, PhaseShift):
        ph = mod.phi if value is None else float(value)
        return mod.T, P.fullbridge(mod.T, 0.5, mod.dead, ph * mod.T / 2.0, mod.names)
    if isinstance(mod, VCO):
        f = mod.f if value is None else float(value)
        T = 1.0 / f
        if mod.bridge == "full":
            return T, P.fullbridge(T, 0.5, mod.dead, 0.0, mod.names)
        return T, P.halfbridge(T, 0.5, mod.dead, 0.0, mod.names[:2])
    raise SimplisError("unknown modulator %r" % (mod,))


def _merge_gates(base, extra):
    g = dict(base or {})
    g.update(extra)
    return g


def _shift_schedule(gates, dt):
    """pwlsim gate schedule delayed by dt seconds (dt < 0: advanced; pwlsim reduces the intervals modulo T);
    constant gates unchanged"""
    out = {}
    for g, v in (gates or {}).items():
        out[g] = v if np.isscalar(v) else [(float(a) + dt, float(b) + dt) for (a, b) in v]
    return out


def small_signal(ckt, modulator, outputs, f1, f2, n=10, gates=None, inputs=None, out_dir=None, x0=None,
                 timeout=3600.0, export_kw=None, sweep="DEC", probe_currents=True, tau_probe=10.0, prints="all"):
    """POP + AC transfer functions of the pwlsim expressions `outputs` with respect to every input.

    modulator  PWM / PhaseShift / VCO driving its gates (the others from the fixed schedule `gates`)
    inputs     control names (modulator.ctrl) and / or names of V sources of the circuit (line-to-output); default
               the modulator's control.  One SIMPLIS run per input (the AC sources of a run are excited together).
    x0         start state for POP (pwlsim state vector / dict), e.g. the pwlsim steady state at the operating point
    probe_currents  every output that contains a current term ('.i') is also measured through a filtered probe
               (export(probes=), tau_f = tau_probe T) and H[...] is taken from the probe: SIMPLIS-FX extracts the
               response of a switched current with fast transients inaccurately when the switching instants move
               (frequency modulation of a resonant LCC tank: direct I(Vo) -4.7e-4, direct I(Vin) -3.9 % against
               pwlsim finite differences, probe 1e-6); H_direct keeps the direct values.
    prints     'all' (default, .PRINT ALL) or 'outputs': print only the outputs and their probes (export
               adds the AC source nodes) -- .f2 / .t2 files of a few columns instead of every node and current, for
               sweeps (the other columns of runs[...].ac are then absent); export_kw['prints'] overrides both.
    The Simulator of x0 is not passed here, so state triggers cannot be detected: do not use small_signal for a
    trigger-driven pwlsim model.
    Returns dict(f, H={input: {expr: complex array per unit of the input variable}}, H_direct, H_volt (per volt of
    the control voltage), gain {input: d(variable)/dV_ctrl}, unit, runs {input: SimplisRun}, decks, timing)."""
    if prints not in ("all", "outputs"):
        raise ExportError("small_signal: prints must be 'all' or 'outputs'")
    export_kw = dict(export_kw or {})
    inputs = list(inputs or [modulator.ctrl])
    T, g_mod = modulator_schedule(modulator)
    gates = _merge_gates({k: v for k, v in (gates or {}).items() if k not in modulator.gates()}, {})
    out = dict(f=None, H={}, H_direct={}, H_volt={}, gain={}, unit={}, runs={}, decks={}, timing={},
               probes={})
    prb = {}
    if probe_currents:
        for k, ex in enumerate(outputs):
            if any(nm.endswith(".i") for nm, _ in _parse_expr(ex)):
                prb["o%d" % k] = (ex, tau_probe * T)
    out["probes"] = {k: v[0] for k, v in prb.items()}
    for k, inp in enumerate(inputs):
        od = None
        if out_dir is not None:
            od = out_dir if len(inputs) == 1 else os.path.join(out_dir, "ac_%s" % _sanitize(inp))
        kw = dict(export_kw)
        if prb:
            kw["probes"] = dict(prb, **kw.get("probes", {}))
        if prints == "outputs" and "prints" not in kw:
            kw["prints"] = list(outputs) + ["probe:%s" % pk for pk in prb]
        deck = export(ckt, T, gates, "ac", modulator=modulator, ac_input=inp, x0=x0,
                      ac=dict(f1=f1, f2=f2, n=n, sweep=sweep), **kw)
        r = run(deck, od, timeout=timeout)
        c = deck.ctrl[inp]
        gain = float(c["gain"])
        Hv = {ex: r.ac.transfer(ex, inp) for ex in outputs}
        out["H_direct"][inp] = {ex: h / gain for ex, h in Hv.items()}
        for pk, (ex, _) in prb.items():
            Hv[ex] = r.ac.probe_transfer(pk, inp)
        out["f"] = r.ac.f
        out["H_volt"][inp] = Hv
        out["H"][inp] = {ex: h / gain for ex, h in Hv.items()}
        out["gain"][inp] = gain
        out["unit"][inp] = c["unit"]
        out["runs"][inp] = r
        out["decks"][inp] = deck
        out["timing"][inp] = dict(wall_s=r.wall_s, cpu_s=r.log.get("cpu_s"), pop_iterations=r.dbg.get(
            "pop_iterations"), n_freq=len(r.ac.f))
    return out


def fd_gain(fun, x, h, richardson=True, levels=2):
    """central finite difference d fun / dx at x with step h; with richardson also with h/2 and the extrapolated
    value (4 D(h/2) - D(h))/3.  fun(value) -> float.  Returns dict(d, d_h, d_h2, err_est, err_d, values).

    err_est = |D(h/2) - D(h)|/3 estimates the truncation error of the central difference D(h/2) (O(h^2)); it is not
    an error bound of the extrapolated d (its error is O(h^4) plus the noise of fun).  levels=3 adds D(h/4) and
    returns d = the Richardson value of (h/2, h/4) and err_d = |R(h/2, h/4) - R(h, h/2)| (both extrapolations
    differ by ~15/16 of the error of R(h, h/2), i.e. err_d bounds the error of the returned d by a factor ~15, as
    long as the noise of fun is smaller); levels=2 (default): d = R(h, h/2) and err_d = None."""
    fp, fm = fun(x + h), fun(x - h)
    d1 = (fp - fm) / (2.0 * h)
    out = dict(d_h=d1, values={x + h: fp, x - h: fm}, err_d=None, levels=1)
    if richardson:
        fp2, fm2 = fun(x + h / 2.0), fun(x - h / 2.0)
        d2 = (fp2 - fm2) / h
        r1 = (4.0 * d2 - d1) / 3.0
        out.update(d_h2=d2, d=r1, err_est=abs(d2 - d1) / 3.0, levels=2)
        out["values"].update({x + h / 2.0: fp2, x - h / 2.0: fm2})
        if int(levels) >= 3:
            fp4, fm4 = fun(x + h / 4.0), fun(x - h / 4.0)
            d4 = (fp4 - fm4) / (h / 2.0)
            r2 = (4.0 * d4 - d2) / 3.0
            out.update(d_h4=d4, d_r1=r1, d_r2=r2, d=r2, err_d=abs(r2 - r1), levels=3)
            out["values"].update({x + h / 4.0: fp4, x - h / 4.0: fm4})
    else:
        out.update(d=d1, err_est=None)
    return out


def pwl_fd_gain(sim, modulator, expr, h, value=None, res0=None, line=None, steady_kw=None, gates=None, levels=2):
    """d avg(expr) / d(control variable) of pwlsim steady states (central differences + Richardson, warm starts
    from res0) for the modulator's control (value = its operating point) or, with line='Vin', for a V source.
    gates: the fixed part of the schedule (gates not driven by the modulator), merged with the modulator's.
    levels: see fd_gain (3: third step size, error estimate err_d of the returned d).  A Simulator with state
    triggers is refused (ExportError): its gates would not follow the modulator schedule."""
    _refuse_triggers(sim, "pwl_fd_gain")
    steady_kw = dict(steady_kw or {})
    base = {k: v for k, v in (gates or {}).items() if k not in modulator.gates()}
    T0, g0 = modulator_schedule(modulator)
    g0 = _merge_gates(base, g0)
    if res0 is None:
        sim.set_timing(T0, g0)
        res0 = sim.steady_state(**steady_kw)
    x_ws, k_ws = res0.x0, res0.key_start

    if line is not None:
        def fun(v):
            sim.ckt.set(line, v)
            sim.set_timing(T0, g0)
            r = sim.steady_state(x0=x_ws, key0=k_ws, **steady_kw)
            return r.avg(expr)
        try:
            with restored(sim.ckt, [line]):
                return fd_gain(fun, float(sim.ckt[line].val), h, levels=levels)
        finally:
            sim.set_timing(T0, g0)
    x0v = (modulator.duty if isinstance(modulator, PWM) else modulator.phi if isinstance(modulator, PhaseShift)
           else modulator.f) if value is None else value

    def fun(v):
        T, g = modulator_schedule(modulator, v)
        sim.set_timing(T, _merge_gates(base, g))
        r = sim.steady_state(x0=x_ws, key0=k_ws, **steady_kw)
        return r.avg(expr)
    try:
        out = fd_gain(fun, x0v, h, levels=levels)
    finally:
        sim.set_timing(T0, g0)
    return out


def rational_fit(f, H, nz, npole, iters=12, w_ref=None):
    """least-squares rational fit H(s) ~ N(s)/D(s), deg N = nz, deg D = npole, D(0) = 1 (Sanathanan-Koerner
    iteration on s/w_ref).  Returns dict(num, den (highest power first, physical s), poles, zeros, rms_rel_err)"""
    f = np.asarray(f, float)
    H = np.asarray(H, complex)
    w = 2 * np.pi * f
    w_ref = float(w_ref or np.sqrt(w[0] * w[-1]))
    s = 1j * w / w_ref
    wt = np.ones(len(s))
    for _ in range(iters):
        A = []
        for i in range(nz + 1):
            A.append(s ** i * wt)
        for i in range(1, npole + 1):
            A.append(-H * s ** i * wt)
        A = np.array(A).T
        rhs = H * wt
        Ar = np.vstack([A.real, A.imag])
        br = np.concatenate([rhs.real, rhs.imag])
        sol, *_ = np.linalg.lstsq(Ar, br, rcond=None)
        b = sol[:nz + 1]
        a = np.concatenate([[1.0], sol[nz + 1:]])
        D = np.polyval(a[::-1], s)
        wt = 1.0 / np.maximum(np.abs(D), 1e-300)
    N = np.polyval(b[::-1], s)
    D = np.polyval(a[::-1], s)
    err = float(np.sqrt(np.mean(np.abs(N / D - H) ** 2)) / max(np.sqrt(np.mean(np.abs(H) ** 2)), 1e-300))
    # physical coefficients: s' = s / w_ref
    num = np.array([b[i] / w_ref ** i for i in range(nz + 1)])[::-1]
    den = np.array([a[i] / w_ref ** i for i in range(npole + 1)])[::-1]
    return dict(num=num, den=den, poles=np.roots(den), zeros=np.roots(num) if nz > 0 else np.zeros(0),
                rms_rel_err=err, w_ref=w_ref)


def fit_step(fit, t):
    """step response of a rational_fit at times t (scipy.signal)"""
    from scipy import signal
    sysl = signal.lti(fit["num"], fit["den"])
    _, y = signal.step(sysl, T=np.asarray(t, float))
    return y


def step_compare(ckt, modulator, delta, expr, n_before=2, n_after=40, gates=None, inp=None, x0=None, out_dir=None,
                 timeout=3600.0, export_kw=None, nsamp_pwl=400, npt_per_period=1000, steady_kw=None, res0=None,
                 prints=None, avg_method="auto", precision=None):
    """large-signal step of the control (or of a V source, inp='Vin') at t_s = n_before T: SIMPLIS POP + TRAN with a
    PWL control source against a pwlsim transient started from its periodic state with the new schedule (VCO:
    period 1/(f + delta)) -- per-period averages of `expr` in both.  SIMPLIS averages: avg_method 'probe' (filtered
    probe with reference offset, exact for switched currents with fast transients), 'trapz' (trapezoid of the
    printed samples, best for smooth voltages) or 'auto' (probe if expr has a current term).
    Time origin: SIMPLIS starts the TRAN after POP at the POP trigger, pwlsim t = deck.t_trig (PWM as the only gate
    driver: its phase; README sec. 5.1), and the step is at t_s after it; the pwlsim transient therefore starts at
    t0 = t_trig from the periodic state at that instant.  Times in the result ('t', 't_step') are SIMPLIS times (from the trigger).
    A res0 of a Simulator with state triggers is refused (ExportError).  precision: the Simulator setting of the
    pwlsim run (else PWLSIM_PRECISION, else InputError).
    Returns dict(t (period ends after the step), avg_simplis, avg_simplis_trapz, avg_simplis_probe, avg_pwl, dev
    (max |difference| / |final change|), final change, t_trig, the SimplisRun)."""
    import pwlsim as P
    export_kw = dict(export_kw or {})
    steady_kw = dict(steady_kw or {})
    inp = inp or modulator.ctrl
    T0, g0 = modulator_schedule(modulator)
    gg = {k: v for k, v in (gates or {}).items() if k not in modulator.gates()}
    if res0 is not None:
        _refuse_triggers(getattr(res0, "sim", None), "step_compare (res0)")
    sim = P.Simulator(ckt, T0, _merge_gates(gg, g0), precision=precision)
    if res0 is None:
        res0 = sim.steady_state(**steady_kw)
    # new schedule after the step
    if inp == modulator.ctrl:
        v0 = (modulator.duty if isinstance(modulator, PWM) else modulator.phi if isinstance(modulator, PhaseShift)
              else modulator.f)
        T1, g1 = modulator_schedule(modulator, v0 + delta)
        dv_ctrl = delta / (modulator.f_scale if isinstance(modulator, VCO) else 1.0)
        line = None
    else:
        T1, g1 = T0, g0
        dv_ctrl = delta
        line = inp
    t_s = n_before * T0
    # SIMPLIS
    kw = dict(export_kw)
    kw["probes"] = dict(kw.get("probes", {}), step=(expr, 10.0 * T0, res0.avg(expr)))
    kw.setdefault("precision", sim.precision)
    kw.setdefault("prints", list(prints) if prints else ["probe:step", expr])
    deck = export(ckt, T0, gg, "pop+tran", modulator=modulator, x0=res0.x0, step=dict(input=inp, t=t_s,
                                                                                        delta=dv_ctrl),
                  tran=dict(t_stop=t_s + n_after * T1, t_save=0.0),
                  npt=int((n_before + n_after) * npt_per_period) + 1, **kw)
    r = run(deck, out_dir, timeout=timeout)
    w = r.waves
    # pwlsim: n_before periods (old), then the new schedule
    tb = [k * T0 for k in range(n_before + 1)] + [t_s + k * T1 for k in range(1, n_after + 1)]
    # SIMPLIS per-period averages: exact from the filtered probe (a trapezoid of the sampled waveform is biased by
    # fast transients, e.g. -2e-3 for the sink current of a resonant LCC converter at 200 samples per period); 'avg_simplis_trapz' kept
    avg_pr = [w.probe_avg("step", a, b_) for a, b_ in zip(tb[:-1], tb[1:])]
    avg_tr = [w.avg(expr, a, b_) for a, b_ in zip(tb[:-1], tb[1:])]
    if avg_method == "auto":
        avg_method = "probe" if any(nm.endswith(".i") for nm, _ in _parse_expr(expr)) else "trapz"
    avg_s = avg_pr if avg_method == "probe" else avg_tr
    avg_p = [res0.avg(expr)] * n_before
    # pwlsim side in SIMPLIS's frame: SIMPLIS t = 0 is pwlsim t = t_trig; the n_before periods before the step are
    # periodic, so the reference starts from the periodic state just after pwlsim t = t_trig with the new schedule
    # delayed by -t_trig (its t = 0 is then SIMPLIS's t_s; the period windows k T1 stay on pwlsim's sample grid)
    tt = float(deck.t_trig or 0.0) % T0
    if tt and abs(T1 - T0) > 1e-12 * T0:
        raise ExportError("step_compare: a period change (T0 %g s -> T1 %g s) with a POP trigger at pwlsim t = %g "
                          "is not supported" % (T0, T1, tt))
    g_new = _merge_gates(gg, g1)
    if tt:
        x_s, k_s = _pwl_state_key_after(res0, res0.t0 + tt)
        g_new = _shift_schedule(g_new, -tt)
    else:
        x_s, k_s = res0.x0, res0.key_start
    try:
        with restored(ckt, [] if line is None else [line]):
            if line is not None:
                ckt.set(line, float(ckt[line].val) + delta)
            sim.set_timing(T1, g_new)
            rt = sim.transient(n_after * T1, x0=x_s, key0=k_s, nsamp=nsamp_pwl)
        tw, iw = rt.integral_wave(expr)
        for k in range(1, n_after + 1):
            ia = np.interp((k - 1) * T1, tw, iw) if k > 1 else 0.0
            ib = np.interp(k * T1, tw, iw) if k * T1 <= tw[-1] else rt.integral(expr)
            avg_p.append((ib - ia) / T1)
    finally:
        sim.set_timing(T0, _merge_gates(gg, g0))
    avg_s, avg_p = np.array(avg_s), np.array(avg_p)
    final = avg_p[-1] - avg_p[0]
    dev = float(np.max(np.abs(avg_s - avg_p)) / max(abs(final), 1e-300))
    return dict(t=np.array(tb[1:]), avg_simplis=avg_s, avg_simplis_trapz=np.array(avg_tr),
                avg_simplis_probe=np.array(avg_pr), avg_method=avg_method, avg_pwl=avg_p,
                dev=dev, final_change=float(final), t_step=t_s, T0=T0, T1=T1, t_trig=tt, run=r, deck=deck)


# =============================================================================================================
# recipes: Bode plots at several operating points, hand-over decks
# =============================================================================================================
def bode_points(points, make, outputs, f1, f2, n=10, inputs=None, out_dir=None, timeout=3600.0, export_kw=None,
                fd=None):
    """control-to-output (and line-to-output) transfer functions at several operating points, e.g. along a
    capacitor-charging trajectory.

    points  list of operating-point descriptions (anything; passed to make)
    make    make(point) -> dict(ckt=, modulator=, gates= (fixed part, may be {}), res= (pwlsim steady state at the
            point, its x0 starts POP)) -- e.g. an evalkit Topology solved with solve_op at V_o = point
    fd      optional {expr: step of the control variable}: also the LF limit by pwlsim finite differences
    Returns a list of dicts (point, f, H, H_direct, gain, unit, timing, lf) in the order of the points; one SIMPLIS
    run per point and input (fresh sub-directories of out_dir).  A point whose res comes from a Simulator with state
    triggers is refused (ExportError)."""
    out = []
    for k, pt in enumerate(points):
        m = make(pt)
        res = m.get("res")
        if res is not None:
            _refuse_triggers(getattr(res, "sim", None), "bode_points (point %d)" % k)
        od = os.path.join(out_dir, "point_%03d" % k) if out_dir else None
        sm = small_signal(m["ckt"], m["modulator"], outputs, f1, f2, n=n, gates=m.get("gates"), inputs=inputs,
                          x0=(res.x0 if res is not None else None), out_dir=od, timeout=timeout,
                          export_kw=export_kw)
        row = dict(point=pt, f=sm["f"], H=sm["H"], H_direct=sm["H_direct"], gain=sm["gain"], unit=sm["unit"],
                   timing=sm["timing"], run_dirs={i: r.dir for i, r in sm["runs"].items()})
        if fd and res is not None:
            row["lf"] = {}
            for ex, h in fd.items():
                g = pwl_fd_gain(res.sim, m["modulator"], ex, h, res0=res, gates=m.get("gates"))
                row["lf"][ex] = dict(fd=g["d"], fd_err=g["err_est"],
                                     ac=float(sm["H"][m["modulator"].ctrl][ex][0].real))
        out.append(row)
    return out


def export_design(ckt, T, gates, path, analysis="pop+tran", modulator=None, x0=None, info=None, tran_periods=20,
                  **kw):
    """hand-over deck of a design: a self-contained SIMPLIS netlist that the user can rerun (standalone:
    'simplis.exe <deck> -f' in an empty directory; SIMetrix GUI: File > Open the deck, Simulator > Run Netlist), with
    a comment header (operating point `info`, analyses, element and node maps, model notes) and a JSON sidecar
    <path>.json (maps, notes, deck sha256).  analysis as in export (default POP + a transient of tran_periods periods
    from the periodic state); x0 (e.g. the pwlsim steady state) is written as the initial conditions.
    Returns the Deck."""
    if "tran" in str(analysis) and "tran" not in kw:
        kw["tran"] = dict(t_stop=tran_periods * T, t_save=0.0)
    d = export(ckt, T, gates, analysis, modulator=modulator, x0=x0, **kw)
    head = ["* ---------------------------------------------------------------------------------------------",
            "* SIMPLIS deck generated by pwlx.simplis_bridge %s (%s)" % (__version__, time.strftime("%Y-%m-%d %H:%M")),
            "* source: pwlsim circuit '%s'" % getattr(ckt, "title", ""),
            "* analyses: %s; period T = %s s; POP trigger %s (pwlsim time of the POP start t = %s s)"
            % ("+".join(d.analyses), fnum(T), d.trigger, fnum(d.t_trig or 0.0)),
            "* run: simplis.exe <this file> -f   (in an empty directory: results .t2 / .f2 / .init next to the deck)",
            "*      or SIMetrix: Simulator > Run Netlist (the netlist is self-contained, no library models)"]
    if "pop" in d.analyses and "tran" in d.analyses:
        head.append("* TRAN after POP: SIMPLIS resets time to 0 at the POP trigger, so TRAN time t = pwlsim time - %s s"
                    % fnum(d.t_trig or 0.0))
    for k, v in (info or {}).items():
        head.append("* %s = %s" % (k, v))
    head.append("* element map (pwlsim -> SIMPLIS):")
    items = sorted(d.dev.items())
    for j in range(0, len(items), 4):
        head.append("*   " + "   ".join("%s -> %s" % kv for kv in items[j:j + 4]))
    head.append("* node map (pwlsim -> number / .NODE_MAP alias):")
    nodes = sorted((k, v) for k, v in d.node_num.items() if not k.startswith("~") and k != "0")
    for j in range(0, len(nodes), 5):
        head.append("*   " + "   ".join("%s -> %d" % kv for kv in nodes[j:j + 5]))
    for nt in d.notes:
        head.append("* note: %s" % nt)
    head.append("* ---------------------------------------------------------------------------------------------")
    lines = d.text.splitlines()
    text = "\n".join([lines[0]] + head + lines[1:]) + "\n"
    d.text = text
    d.sha256 = hashlib.sha256(text.encode("ascii", "replace")).hexdigest()
    d.write(path)
    side = dict(deck=os.path.basename(path), sha256=d.sha256, bridge=__version__, info=info or {},
                analyses=d.analyses, T=T, t_trig=d.t_trig, trigger=d.trigger, dev=d.dev,
                nodes={k: v for k, v in d.node_num.items() if not k.startswith("~")}, alias=d.alias,
                notes=d.notes, ctrl={k: {kk: vv for kk, vv in v.items()} for k, v in d.ctrl.items()},
                probes=d.probes)
    with open(path + ".json", "w", encoding="utf-8") as fh:
        json.dump(jsonable(side), fh, indent=1)
    return d


# =============================================================================================================
# independent time-domain reference of a small-signal response (pwlsim, sinusoidal control)
# =============================================================================================================
def _solve_mono(fun, lo, hi, tol):
    """root of an increasing function on [lo, hi] (bisection + secant)"""
    flo, fhi = fun(lo), fun(hi)
    if flo > 0 or fhi < 0:
        raise SimplisError("edge equation not bracketed")
    for _ in range(200):
        m = lo - flo * (hi - lo) / (fhi - flo) if fhi != flo else 0.5 * (lo + hi)
        if not lo < m < hi:
            m = 0.5 * (lo + hi)
        fm = fun(m)
        if fm > 0:
            hi, fhi = m, fm
        else:
            lo, flo = m, fm
        if hi - lo <= tol:
            break
    return 0.5 * (lo + hi)


def _modulated_edges(mod, u, n_per, line=False):
    """global gate on-intervals {gate: [(t_on, t_off)]} and the period starts t_k (k = 0..n_per) that the SIMPLIS
    modulator produces for the control waveform u(t) (exact equivalents of the deck's comparators / VCO)"""
    ints = {}
    if isinstance(mod, VCO):
        f0 = mod.f
        T0 = 1.0 / f0
        # phase F(t) = int_0^t f(s) ds by adaptive quadrature of u (frequency in Hz); edges at F = k/2
        tk = [0.0]
        hk = []
        t = 0.0
        F = 0.0
        tol = 1e-15 * T0
        for k in range(n_per):
            for target, store in ((k + 0.5, hk), (k + 1.0, tk)):
                def g(tq, t_=t, F_=F):
                    # F(tq) - target with 8-point Gauss-Legendre over [t_, tq]
                    xg, wg = np.polynomial.legendre.leggauss(8)
                    mid, half = 0.5 * (tq + t_), 0.5 * (tq - t_)
                    return F_ + half * float(np.sum(wg * u(mid + half * xg))) - target
                tq = _solve_mono(g, t, t + T0, tol)
                xg, wg = np.polynomial.legendre.leggauss(8)
                mid, half = 0.5 * (tq + t), 0.5 * (tq - t)
                F = F + half * float(np.sum(wg * u(mid + half * xg)))
                t = tq
                store.append(tq)
        d = mod.dead
        a_hi = [(tk[k] + d, hk[k]) for k in range(n_per)]
        a_lo = [(hk[k] + d, tk[k + 1]) for k in range(n_per)]
        nm = mod.names
        if mod.bridge == "full":
            ints = {nm[0]: a_hi, nm[1]: a_lo, nm[2]: a_lo, nm[3]: a_hi}
        else:
            ints = {nm[0]: a_hi, nm[1]: a_lo}
        return ints, np.array(tk)
    T = mod.T
    tk = np.arange(n_per + 1) * T
    if isinstance(mod, PWM):
        # the ramp restarts at s_k = t_k + phase (SAW DELAY = phase mod T); trailing edge where (t - s_k)/T = u(t)
        # (comparator q = V_ctrl > ramp); the cycle k = -1 that started before t = 0 covers [0, s_0)
        phase = mod.phase % T
        hi, lo = [], []
        for k in range(-1 if phase > 0.0 else 0, n_per):
            s = k * T + phase
            te = _solve_mono(lambda tq: (tq - s) / T - u(tq), s, s + T, 1e-15 * T)
            hi.append((s + mod.dead, te))
            lo.append((te + mod.dead, s + T))
        ints = {}
        if mod.hi is not None:
            ints[mod.hi] = hi
        if mod.lo is not None:
            ints[mod.lo] = lo
        return ints, tk
    if isinstance(mod, PhaseShift):
        s0 = mod.phi * T / 2.0
        d_r = (T / 2.0 - s0 - T / 4.0) % T
        nm, d = mod.names, mod.dead
        e1, e2 = [], []
        for k in range(n_per):
            # ramp r(t) = ((t - d_r) mod T)/T crosses L1 = 1/4 - (phi(t) - phi0)/2 and L2 = L1 + 1/2
            for lev, store in ((0.25, e1), (0.75, e2)):
                # bracket +-0.2 T around the nominal edge: ramp levels lev +- 0.2 stay inside one ramp segment
                a = tk[k] + ((d_r + lev * T - tk[k]) % T) - 0.2 * T
                fun = (lambda tq, lev_=lev: ((tq - d_r) % T) / T - (lev_ - 0.5 * (u(tq) - mod.phi)))
                store.append(_solve_mono(fun, a, a + 0.4 * T, 1e-15 * T))
        a_hi = [(tk[k] + d, tk[k] + T / 2.0) for k in range(n_per)]
        a_lo = [(tk[k] + T / 2.0 + d, tk[k + 1]) for k in range(n_per)]
        b_hi = [(e1[k] + d, e2[k]) for k in range(n_per)]
        b_lo = [(e2[k] + d, e1[k + 1] if k + 1 < n_per else e1[k] + T) for k in range(n_per)]
        # before the first rising edge of leg B: the low side was on since the previous fall (steady state)
        b_lo.insert(0, (e2[0] + d - T, e1[0]))
        ints = {nm[0]: a_hi, nm[1]: a_lo, nm[2]: b_hi, nm[3]: b_lo}
        return ints, tk
    raise SimplisError("unknown modulator")


def pwl_sine_response(sim, mod, expr, N, amp, gates=None, res0=None, n_skip=2, n_meas=2, nsamp=8, line=None,
                      steady_kw=None):
    """complex response of the pwlsim circuit at f_m = f_sw / N to the control u(t) = u0 + amp sin(2 pi f_m t)
    (or, with line='Vin', to V_in = V_0 + amp sin(...): the source is changed period by period, i.e. sampled at the
    period starts), by a pwlsim transient through the exact equivalent of the SIMPLIS modulator (edges from the
    comparator / VCO equations), started from the periodic state res0: H = 2 c / U, c = Fourier coefficient of expr
    at f_m over n_meas modulation cycles after n_skip cycles (exact pwlsim integrals; N switching periods per
    modulation cycle, so the window holds whole periods and whole cycles), U = -j amp.  An independent check of
    SIMPLIS-FX at the excitation frequency (to O(amp^2)).  A Simulator with state triggers is refused (ExportError).
    Returns dict(f_m, H, n_periods, cpu_s)."""
    import pwlsim as P
    _refuse_triggers(sim, "pwl_sine_response")
    steady_kw = dict(steady_kw or {})
    base = {k: v for k, v in (gates or {}).items() if k not in mod.gates()}
    T0, g0 = modulator_schedule(mod)
    f_sw = 1.0 / T0
    f_m = f_sw / float(N)
    w = 2 * math.pi * f_m
    n_per = int(N * (n_skip + n_meas))
    if res0 is None:
        sim.set_timing(T0, _merge_gates(base, g0))
        res0 = sim.steady_state(**steady_kw)
    u0 = (mod.duty if isinstance(mod, PWM) else mod.phi if isinstance(mod, PhaseShift) else mod.f)
    t_start = time.perf_counter()
    if line is None:
        def u(t):
            return u0 + amp * np.sin(w * np.asarray(t, float))
        ints, tk = _modulated_edges(mod, u, n_per)
    else:
        ints, tk = _modulated_edges(mod, lambda t: u0 + 0.0 * np.asarray(t, float), n_per)
        v_line = float(sim.ckt[line].val)
    x, key = res0.x0, res0.key_start
    acc = 0.0 + 0.0j
    try:
        with restored(sim.ckt, [] if line is None else [line]):
            for k in range(n_per):
                Tk = tk[k + 1] - tk[k]
                sched = {}
                for g, iv in ints.items():
                    loc = [(max(a, tk[k]) - tk[k], min(b, tk[k + 1]) - tk[k]) for a, b in iv
                           if b > tk[k] and a < tk[k + 1]]
                    loc = [(a, b) for a, b in loc if b - a > 1e-12 * Tk]
                    sched[g] = loc if loc else 0
                for g, v in base.items():
                    sched[g] = v
                if line is not None:
                    sim.ckt.set(line, v_line + amp * math.sin(w * tk[k]))
                sim.set_timing(Tk, sched)
                if k >= N * n_skip:
                    r = sim.transient(Tk, x0=x, key0=key, nsamp=nsamp)
                    c1 = r.fourier(expr, 1, T=1.0 / f_m)[1]
                    acc += c1 * (1.0 / f_m) * np.exp(-1j * w * tk[k])
                    x, key = r.x1, r.final_key
                else:
                    o = sim.transient(Tk, x0=x, key0=key, record=False)      # settling: no recording
                    x, key = o["x"], o["key"]
    finally:
        sim.set_timing(T0, _merge_gates(base, g0))
    Tw = tk[n_per] - tk[N * n_skip]
    c = acc / Tw
    U = -1j * amp
    return dict(f_m=f_m, H=2.0 * c / U, n_periods=n_per, window_s=Tw, cpu_s=time.perf_counter() - t_start)


def simplis_sine_response(ckt, mod, expr, N, amp, gates=None, res=None, x0=None, t_settle=None, n_meas=2,
                          out_dir=None, timeout=1200.0, npt_per_period=400, tau_probe=10.0, export_kw=None,
                          method="probe"):
    """SIMPLIS *transient* response at f_m = f_sw / N to the control u(t) = u0 + amp sin(2 pi f_m t): a SIN source
    in series with the modulator's control input, the transient started from the periodic state at t = 0 (res.x0 of
    the pwlsim steady state under modulator_schedule(mod) merged with the fixed gates, or x0), H = 2 c / (-j amp),
    c = Fourier coefficient of expr at f_m over n_meas whole modulation cycles after t_settle (rounded up to whole
    cycles; default 10 cycles).  SIMPLIS's exact time-domain engine, independent of SIMPLIS-FX: the check of
    README sec. 6.6 without a pwlsim transient (to O(amp^2); compare two amplitudes).
    method  'probe' (default): expr through a filtered probe (exact for switched currents; reference offset
            res.avg(expr) when res is given): x - x_ref = tau_f dV_p/dt + V_p/R_p, so over the window
            X = V_p(w)/R_p + tau_f [j w V_p(w) + (V_p(t1) e^{-j w t1} - V_p(t0) e^{-j w t0}) / (t1 - t0)];
            'trapezoid': the printed samples of expr (smooth voltages only).
    amp > 0 in control units (duty, phi, Hz: the SIN amplitude is amp / gain volts; SIMPLIS APEAK >= 0); H per unit
    of the control.  Returns dict(f_m, H, window=(t0, t1), n_skip, n_samples, wall_s, run, deck)."""
    if not amp > 0:
        raise ExportError("simplis_sine_response: amp must be > 0")
    if method not in ("probe", "trapezoid"):
        raise ExportError("method must be 'probe' or 'trapezoid'")
    T0, g_mod = modulator_schedule(mod)
    fixed = {k: v for k, v in (gates or {}).items() if k not in mod.gates()}
    f_m = 1.0 / T0 / float(N)
    Tm = 1.0 / f_m
    w = 2.0 * math.pi * f_m
    ts = (10.0 * Tm) if t_settle is None else float(t_settle)
    n_skip = max(1, int(math.ceil(ts / Tm - 1e-9)))
    t0, t1 = n_skip * Tm, (n_skip + int(n_meas)) * Tm
    if x0 is None and res is not None:
        x0 = res.x0
    kw = dict(export_kw or {})
    probes = dict(kw.pop("probes", None) or {})
    if method == "probe":
        x_ref = float(res.avg(expr)) if res is not None else 0.0
        probes["sine_y"] = (expr, tau_probe * T0, x_ref)
        prints = ["probe:sine_y"]
    else:
        prints = [expr]
    npt = int(npt_per_period * N * int(n_meas)) + 1
    d = export(ckt, T0, _merge_gates(fixed, g_mod), "tran", modulator=mod, x0=x0, tran=dict(t_stop=t1, t_save=t0),
               npt=npt, probes=probes, prints=prints, **kw)
    src = d.ctrl[mod.ctrl]["source"]
    a_volt = float(amp) / float(d.ctrl[mod.ctrl].get("gain", 1.0))    # control units -> control voltage
    lines, n_sub = [], 0
    for ln in d.text.splitlines():
        f = ln.split()
        if f and f[0] == src:
            ln = "%s %s %s SIN VOFFSET=0 APEAK=%s FREQ=%s TDELAY=0 OFF_UNTIL_DELAY=NO DAMP_COEF=0" % (
                f[0], f[1], f[2], fnum(a_volt), fnum(f_m))
            n_sub += 1
        lines.append(ln)
    if n_sub != 1:
        raise ExportError("control source %s of %s not found once in the deck" % (src, mod.ctrl))
    d.text = "\n".join(lines) + "\n"
    d.sha256 = hashlib.sha256(d.text.encode("ascii", "replace")).hexdigest()
    d.notes.append("control '%s': SIN source (amplitude %s %s = %s V, %s Hz) in series (simplis_sine_response)" % (
        mod.ctrl, fnum(float(amp)), d.ctrl[mod.ctrl].get("unit", ""), fnum(a_volt), fnum(f_m)))
    r = run(d, out_dir, timeout=timeout)
    wv = r.waves
    t = np.asarray(wv.t, float)
    v = np.asarray(wv.probe("sine_y") if method == "probe" else wv(expr), float)
    m = (t >= t0 - 1e-12 * Tm) & (t <= t1 + 1e-12 * Tm)
    tt, vv = t[m], v[m]
    ez = np.exp(-1j * w * tt)
    vw = np.sum(0.5 * (vv[1:] * ez[1:] + vv[:-1] * ez[:-1]) * np.diff(tt)) / (t1 - t0)
    if method == "probe":
        pr = d.probes["sine_y"]
        v0, v1 = float(np.interp(t0, t, v)), float(np.interp(t1, t, v))
        X = vw / pr["R"] + pr["C"] * (1j * w * vw + (v1 * np.exp(-1j * w * t1) - v0 * np.exp(-1j * w * t0)) /
                                      (t1 - t0))
    else:
        X = vw
    return dict(f_m=f_m, H=2.0 * X / (-1j * float(amp)), window=(t0, t1), n_skip=n_skip, n_samples=int(m.sum()),
                wall_s=r.wall_s, run=r, deck=d)
