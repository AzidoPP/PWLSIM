"""The engine handle of the C++ core that a Simulator owns: what it is given (the compiled network, sources, schedule,
triggers, options), its runs and periodic solves, and what they return."""
from __future__ import annotations

import ctypes
import json
import time
import warnings

import numpy as np

from . import constants
from ._core import (PwlNetDesc, PwlPeriodicOptions, PwlRunOptions, PwlRunOutput, PwlRunStart, Status, c_dptr, c_i32p,
                    c_u8p, c_voidp, get_lib, number, pointer, raise_status)
from .configuration import ConfigurationView
from .conserved import conservation_graph
from .constants import INF
from .errors import InputError
from .options import precision_code
from .result import Result
from .run_state import RunState

_KIND_TO_CODE = {
    'V': 0, 'I': 1, 'R': 2, 'C': 3, 'CQ': 4,
    'L': 5, 'SW': 6, 'D': 7, 'XF': 8, 'K': 9,
    'E': 0, 'G': 1,                       # controlled sources: voltage- / current-defined source branches
}
_XKIND_TO_CODE = {'C': 0, 'CQ': 1, 'L': 2, 'Dq': 3, 'B': 4, 'H': 5, 'G': 6}


def _upload_generators(lib, handle, grp):
    """pwl_engine_set_generators from a waveforms.SourceGroup (None: no generators)"""
    if grp is None or not grp.entries:
        check(lib, handle, lib.pwl_engine_set_generators(handle, 0, *([None] * 18)))
        return
    off, dim, mode, td, P, f, held, act = [], [], [], [], [], [], [], []
    boff, btype, blen, bp1, bp2 = [0], [], [], [], []
    koff, kt, kj, vecs, before = [0], [], [], [], []
    for k, (o, g) in enumerate(grp.entries):
        off.append(o)
        dim.append(g.dim)
        mode.append({'O': 0, 'P': 1, 'F': 2}[g.mode])
        td.append(g.td)
        P.append(g.P)
        f.append(g.f)
        held.append(1 if k in grp.held else 0)
        act.append(1 if g.act_jump else 0)
        for b in g.blocks:
            if b[0] == 'J':
                btype.append(0); blen.append(int(b[2])); bp1.append(float(b[1])); bp2.append(0.0)
            else:
                btype.append(1); blen.append(2); bp1.append(float(b[1])); bp2.append(float(b[2]))
        boff.append(len(btype))
        kt.extend(float(x) for x in g.knots)
        kj.extend(1 if x else 0 for x in g.jump)
        koff.append(len(kt))
        vecs.extend(np.asarray(g.vecs, float).ravel().tolist())
        before.extend(np.asarray(g.before, float).ravel().tolist())
    I = lambda a: np.ascontiguousarray(a, dtype=np.int32)
    D = lambda a: np.ascontiguousarray(a, dtype=np.float64)
    arrs = [I(off), I(dim), I(mode), D(td), D(P), D(f), I(held), I(act), I(boff), I(btype), I(blen), D(bp1), D(bp2),
            I(koff), D(kt if kt else [0.0]), I(kj if kj else [0]), D(vecs if vecs else [0.0]), D(before)]
    check(lib, handle, lib.pwl_engine_set_generators(handle, len(grp.entries), *map(pointer, arrs)))


def push_core_tunables(lib):
    """(compatibility) the core's runtime module settings (constants.CORE_TUNABLES) from the values in force in the package;
    raises when the core refuses them (not finite or negative)"""
    vals = np.array([float(getattr(constants, name)) for name in constants.CORE_TUNABLES])
    if lib.pwl_set_tunables(pointer(vals), int(vals.size)) != Status.OK:
        raise ValueError('pwlsim: module settings not accepted by the C++ core (finite, >= 0 required): %s'
                         % dict(zip(constants.CORE_TUNABLES, vals.tolist())))


def _pack_zstrings(items) -> bytes:
    if not items:
        return b'\x00'
    return b'\x00'.join(str(x).encode('utf-8') for x in items) + b'\x00\x00'


def _set_conservation_graph(lib, handle, net):
    """hand the circuit graph of the structural conserved quantities (conserved.conservation_graph) to the engine, whose
    periodic solvers hold them"""
    g = conservation_graph(net)
    keep = []

    def i32(v):
        a = np.ascontiguousarray(v, dtype=np.int32).ravel()
        keep.append(a)
        return a.ctypes.data_as(c_i32p) if a.size else c_i32p()

    def f64(v):
        a = np.ascontiguousarray(v, dtype=np.float64).ravel()
        keep.append(a)
        return a.ctypes.data_as(c_dptr) if a.size else c_dptr()

    ce, caps, fe = g['charge_edges'], g['capacitors'], g['flux_edges']
    ofs = [0]
    lx, lc = [], []
    for e in fe:
        for (x, c) in e[4]:
            lx.append(x)
            lc.append(c)
        ofs.append(len(lx))
    nodes_b = _pack_zstrings(g['nodes'])
    names_b = _pack_zstrings([e[5] for e in fe])
    col = lambda rows, k: [r[k] for r in rows]   # noqa: E731
    rc = lib.pwl_engine_set_conservation_graph(
        handle, len(g['nodes']), ctypes.c_char_p(nodes_b),
        len(ce), i32(col(ce, 0)), i32(col(ce, 1)), i32(col(ce, 2)), i32(col(ce, 3)),
        len(caps), i32(col(caps, 0)), i32(col(caps, 1)), i32(col(caps, 2)), f64(col(caps, 3)),
        len(fe), i32(col(fe, 0)), i32(col(fe, 1)), i32(col(fe, 2)), i32(col(fe, 3)), i32(ofs), i32(lx), f64(lc),
        ctypes.c_char_p(names_b))
    check(lib, handle, rc)
    regs = g['registers']
    check(lib, handle, lib.pwl_engine_set_held_registers(handle, len(regs), i32([x for _, x in regs]),
                                                         ctypes.c_char_p(_pack_zstrings([lab for lab, _ in regs]))))


def _set_mode_blocks(lib, handle, net):
    """the mode blocks of the compiled network (pwlsim.segments, pwl_engine_set_mode_blocks): per block the ints
    (kind, state) and the reals (3 parameters: gain, lower, upper / rise, fall, 0; the input's constant; its n_out
    coefficients over the outputs)"""
    if not net.seg:
        return
    ints = np.array([v for sb in net.seg for v in (sb.kind, sb.x)], dtype=np.int32)
    reals = np.array([v for sb in net.seg for v in (*sb.p, *(0.0,) * (3 - len(sb.p)), sb.const, *sb.coef)],
                     dtype=np.float64)
    names = _pack_zstrings([sb.name for sb in net.seg])
    check(lib, handle, lib.pwl_engine_set_mode_blocks(handle, len(net.seg), pointer(ints), pointer(reals),
                                                      ctypes.c_char_p(names)))


def pack_net_desc(net, triggers=(), *, reduce=True, h_base=1e-6, n_osc=16.0,
                  levels=4, chunk=64, chunk_max=512, cache_mb=256.0,
                  alg_mb=128.0):
    """Serialize a post-hook CompiledNetwork + triggers + cache options into PwlNetDesc."""
    keep = []

    def arr_f64(x):
        a = np.ascontiguousarray(x, dtype=np.float64).ravel()
        keep.append(a)
        return a.ctypes.data_as(c_dptr) if a.size else c_dptr()

    def arr_i32(x):
        a = np.ascontiguousarray(x, dtype=np.int32).ravel()
        keep.append(a)
        return a.ctypes.data_as(c_i32p) if a.size else c_i32p()

    def arr_u8(x):
        a = np.ascontiguousarray(x, dtype=np.uint8).ravel()
        keep.append(a)
        return a.ctypes.data_as(c_u8p) if a.size else c_u8p()

    def zbuf(items):
        b = _pack_zstrings(items)
        keep.append(b)
        return ctypes.c_char_p(b)

    desc = PwlNetDesc()
    desc.version = int(net.version)
    desc.nn = int(net.nn)
    desc.nb = int(net.nb)
    desc.dim = int(net.dim)
    desc.n = int(net.n)
    desc.m = int(net.m)
    desc.ic = int(net.ic)
    desc.N = int(net.N)
    desc.nsw = int(net.nsw)
    desc.nd = int(net.nd)
    desc.ncq = int(net.ncq)
    desc.n_out = int(net.n_out)
    desc.num_kgroups = len(net.kgroups)
    els = list(net.ckt.elements)
    desc.num_diag_elements = len(els)
    trgs = list(triggers)
    desc.num_triggers = len(trgs)

    desc.G0 = arr_f64(net.G0)
    if net.G0_tail is not None:
        if np.shape(net.G0_tail) != (net.dim, net.dim):
            raise ValueError('G0_tail must have the shape of G0')
        desc.G0_tail = arr_f64(net.G0_tail)
    desc.Sx0 = arr_f64(net.Sx0)
    desc.Su0 = arr_f64(net.Su0)
    desc.rowV0 = arr_u8(net.rowV0)
    desc.colV = arr_u8(net.colV)

    desc.sw_rows = arr_i32(net.sw_rows)
    desc.sw_tpl = arr_f64(net.sw_tpl)
    desc.sw_rhs = arr_f64(net.sw_rhs)
    desc.sw_rowV = arr_u8(net.sw_rowV)
    desc.sw_def = arr_f64(net.sw_def)
    desc.sw_gate = arr_i32(net.sw_gate)
    desc.swl_vrow = arr_i32(net.swl_vrow)
    desc.swl_irow = arr_i32(net.swl_irow)

    desc.d_tau = arr_f64(net.d_tau)
    desc.d_vf = arr_f64(net.d_vf)
    desc.d_ron = arr_f64(net.d_ron)
    desc.d_xq = arr_i32(net.d_xq)
    desc.d_ni = arr_u8(net.d_ni)
    d_br = [net.br[e.name] for e in net.d_el]
    desc.d_br = arr_i32(d_br)

    desc.Dsel = arr_f64(net.Dsel)
    desc.Ddir = arr_f64(net.Ddir)
    desc.Ysel = arr_f64(net.Ysel)
    desc.Ydir = arr_f64(net.Ydir)

    x_kind_code = [_XKIND_TO_CODE[k] for k in net.x_kind]
    x_param = []
    x_cq_idx = []
    x_lgroup = []
    cq_index_map = {id(e): i for i, e in enumerate(net.cq_el)}
    for i, e in enumerate(net.x_el):
        k = net.x_kind[i]
        if k == 'C':
            x_param.append(float(e.val))
            x_cq_idx.append(-1)
            x_lgroup.append(-1)
        elif k == 'CQ':
            x_param.append(0.0)
            x_cq_idx.append(cq_index_map[id(e)])
            x_lgroup.append(-1)
        elif k == 'L':
            lg = net.lgroup.get(e.name, -1)
            x_param.append(0.0 if lg >= 0 else float(e.val))
            x_cq_idx.append(-1)
            x_lgroup.append(lg)
        elif k in ('B', 'H'):  # block state, held register
            x_param.append(0.0)
            x_cq_idx.append(-1)
            x_lgroup.append(-1)
        elif k == 'G':  # generator state: x_param = scale class 0 V / 1 I / 2 signal
            x_param.append(float(net.g_class[i]))
            x_cq_idx.append(-1)
            x_lgroup.append(-1)
        else:  # 'Dq'
            x_param.append(float(e.p['tau']))
            x_cq_idx.append(-1)
            x_lgroup.append(-1)

    desc.x_kind_code = arr_i32(x_kind_code)
    desc.x_param = arr_f64(x_param)
    desc.x_cq_idx = arr_i32(x_cq_idx)
    desc.x_lgroup = arr_i32(x_lgroup)
    desc.w_diag = arr_f64(net.w_diag)
    desc.L_min = float(net.L_min)
    desc.C_max = float(net.C_max)
    desc.x0_default = arr_f64(net.x0_default)
    u0 = net.source_vector(net.ckt)
    desc.u0 = arr_f64(u0)
    desc.u_is_V = arr_u8([1 if net.el_kind.get(nm) == 'V' else 0 for nm in net.u_names])
    desc.u_is_I = arr_u8([1 if net.el_kind.get(nm) == 'I' else 0 for nm in net.u_names])

    # CQ CSR
    desc.cq_x = arr_i32(net.cq_x)
    desc.cq_rows = arr_i32(net.cq_rows)
    cq_offs = [0]
    cq_v_parts, cq_q_parts = [], []
    for vb, qb in zip(net.cq_v, net.cq_q):
        cq_offs.append(cq_offs[-1] + len(vb))
        cq_v_parts.append(np.asarray(vb, dtype=np.float64))
        cq_q_parts.append(np.asarray(qb, dtype=np.float64))
    desc.cq_pt_offsets = arr_i32(cq_offs)
    desc.cq_v_flat = arr_f64(np.concatenate(cq_v_parts) if cq_v_parts else np.zeros(0))
    desc.cq_q_flat = arr_f64(np.concatenate(cq_q_parts) if cq_q_parts else np.zeros(0))

    # KGroup CSR
    k_x_offs, k_x_flat = [0], []
    k_lm_offs, k_lm_parts = [0], []
    for (_kn, lns, Lm) in net.kgroups:
        ixs = [net.xi[ln] for ln in lns]
        k_x_flat.extend(ixs)
        k_x_offs.append(len(k_x_flat))
        Lm_arr = np.ascontiguousarray(Lm, dtype=np.float64).ravel()
        k_lm_parts.append(Lm_arr)
        k_lm_offs.append(k_lm_offs[-1] + Lm_arr.size)
    desc.k_x_offsets = arr_i32(k_x_offs)
    desc.k_x_flat = arr_i32(k_x_flat)
    desc.k_lm_offsets = arr_i32(k_lm_offs)
    desc.k_lm_flat = arr_f64(np.concatenate(k_lm_parts) if k_lm_parts else np.zeros(0))

    # Triggers
    if trgs:
        t_coefs = np.vstack([np.asarray(t.coef, dtype=np.float64) for t in trgs])
        t_consts = [float(t.const) for t in trgs]
        t_dirs = [int(t.direction) for t in trgs]
        t_gates = [int(t.gate) for t in trgs]
        t_vals = [int(t.value) for t in trgs]
        t_delays = [float(t.delay) for t in trgs]
        t_names = [t.name for t in trgs]
    else:
        t_coefs = np.zeros(0)
        t_consts, t_dirs, t_gates, t_vals, t_delays, t_names = [], [], [], [], [], []
    desc.trig_coefs = arr_f64(t_coefs)
    desc.trig_consts = arr_f64(t_consts)
    desc.trig_dirs = arr_i32(t_dirs)
    desc.trig_gates = arr_i32(t_gates)
    desc.trig_values = arr_i32(t_vals)
    desc.trig_delays = arr_f64(t_delays)
    desc.trig_names_z = zbuf(t_names)

    # Diagnostics
    swl_map = {id(e): i for i, e in enumerate(net.swl)}
    dk, dswl, dbr = [], [], []
    dval, dron, droff, dvf = [], [], [], []
    d_names, d_n1, d_n2 = [], [], []
    dxf_offs, dxf_flat = [0], []
    for e in els:
        dk.append(0 if (e.kind == 'SW' and 'logic' in e.p) else _KIND_TO_CODE.get(e.kind, -1))   # LogicSource: V
        dswl.append(swl_map.get(id(e), -1))
        b = net.br.get(e.name, -1)
        if e.kind == 'XF':
            dbr.append(-1)
            dxf_flat.extend(int(c) for c in b)
        else:
            dbr.append(int(b) if isinstance(b, (int, np.integer)) else -1)
        dxf_offs.append(len(dxf_flat))
        if isinstance(e.val, (int, float, np.floating, np.integer)):
            dval.append(float(e.val))
        else:
            dval.append(0.0)
        dron.append(float(e.p.get('ron', 0.0)))
        droff.append(float(e.p.get('roff', INF)))
        dvf.append(float(e.p.get('vf', 0.0)))
        d_names.append(e.name)
        d_n1.append(e.n1 if e.n1 is not None else '')
        d_n2.append(e.n2 if e.n2 is not None else '')

    desc.diag_kind = arr_i32(dk)
    desc.diag_swl_idx = arr_i32(dswl)
    desc.diag_br_idx = arr_i32(dbr)
    desc.diag_val = arr_f64(dval)
    desc.diag_ron = arr_f64(dron)
    desc.diag_roff = arr_f64(droff)
    desc.diag_vf = arr_f64(dvf)
    desc.diag_xf_offsets = arr_i32(dxf_offs)
    desc.diag_xf_flat = arr_i32(dxf_flat)

    # Strings
    desc.x_names_z = zbuf(net.x_names)
    desc.x_el_names_z = zbuf([e.name for e in net.x_el])
    desc.out_names_z = zbuf(net.out_names)
    desc.sw_names_z = zbuf([e.name for e in net.sw_el])
    desc.d_names_z = zbuf([e.name for e in net.d_el])
    desc.gate_names_z = zbuf(net.gate_names)
    desc.cq_names_z = zbuf([e.name for e in net.cq_el])
    desc.k_names_z = zbuf([kn for (kn, _lns, _Lm) in net.kgroups])
    desc.nodes_z = zbuf(net.nodes)
    desc.row_owner_kind_z = zbuf([o[0] if o else '' for o in net.row_owner])
    desc.row_owner_name_z = zbuf([o[1] if o else '' for o in net.row_owner])
    desc.col_owner_kind_z = zbuf([o[0] if o else '' for o in net.col_owner])
    desc.col_owner_name_z = zbuf([o[1] if o else '' for o in net.col_owner])
    desc.diag_names_z = zbuf(d_names)
    desc.diag_n1_z = zbuf(d_n1)
    desc.diag_n2_z = zbuf(d_n2)

    # Options
    desc.reduce = 1 if reduce else 0
    desc.h_base = float(h_base)
    desc.n_osc = float(n_osc)
    desc.levels = int(levels)
    desc.chunk = int(chunk)
    desc.chunk_max = int(chunk_max)
    desc.cache_mb = float(cache_mb)
    desc.alg_mb = float(alg_mb)

    return desc, keep


def check(lib, handle, status):
    """raise the engine error of a returned status that is not OK, with the details the engine holds"""
    if status == Status.OK:
        return
    details = lib.pwl_engine_error_details_json(handle)
    data = json.loads(details.decode('utf-8', errors='replace')) if details else {}
    message = data.get('message') or lib.pwl_engine_last_error(handle).decode('utf-8', errors='replace')
    raise_status(int(data.get('status', status)), message, data)


def create_engine(net, triggers=(), donor=None, active=False, **options):
    """a new engine handle of a compiled network with its mode blocks, conservation graph and discrete layer; donor: an engine
    whose factorizations it takes where the matrices are the same; active: Simulator._network_active; options: those of
    pack_net_desc"""
    lib = get_lib()
    description, _keep = pack_net_desc(net, triggers, **options)
    handle = lib.pwl_engine_create(ctypes.byref(description), donor)
    if not handle:
        raise RuntimeError('pwl_engine_create failed: %s' % lib.pwl_last_error_message().decode('utf-8', errors='replace'))
    try:
        _set_conservation_graph(lib, handle, net)
        _set_mode_blocks(lib, handle, net)
        if net.discrete is not None:
            ints, reals = net.discrete.pack()
            check(lib, handle, lib.pwl_engine_set_discrete(handle, pointer(ints), int(ints.size), pointer(reals), int(reals.size)))
        check(lib, handle, lib.pwl_engine_set_active_elements(handle, 1 if active else 0))
    except Exception:
        lib.pwl_engine_destroy(handle)
        raise
    return handle


def check_configuration(net, key):
    """refuse a configuration of a network that has no unique solution (SingularConfigError with its reason)"""
    lib, handle = get_lib(), create_engine(net)
    try:
        ConfigurationView(net, key, _configuration_reader(lib, handle, key))
    finally:
        lib.pwl_engine_destroy(handle)


def _configuration_reader(lib, handle, key):
    key = np.asarray(key, dtype=np.int32)
    return lambda out: check(lib, handle, lib.pwl_engine_configuration(handle, pointer(key), len(key), out))


def warn_stiff(what, s, precision):
    """Warn when the propagation error per base step of the arithmetic used (info['stiffness']) exceeds the warning
    threshold, or with precision='fast' the event tolerance: there the binary64 arithmetic can move event times and
    the decisions taken at them (the switching sequence) beyond the event tolerance."""
    if precision == 'fast' and s > constants._RTOL_G:
        warnings.warn('%s: stiff configurations, propagation error per base step = %.1e in binary64 '
                      "(precision='fast'), above the event tolerance %.0e: event times and the switching sequence "
                      "may be wrong; precision='required' propagates these configurations in the arithmetic they "
                      "need (docs/reference.md, info['stiffness'])" % (what, s, constants._RTOL_G),
                      stacklevel=5)
    elif s > constants._STIFF_WARN:
        warnings.warn('%s: stiff configurations, propagation error per base step = %.1e: the relative error of '
                      'the propagated state per base step in the arithmetic used (binary64 tables, '
                      "tables from the exact resistor stamps or the precise flow; docs/reference.md, "
                      "info['stiffness'])" % (what, s), stacklevel=5)


def _warn_start_jump(energies):
    if energies:
        warnings.warn(
            'transient: the start state is not consistent with the ideal devices (loop / '
            'cut-set constraints of its configuration, or no diode configuration accepts it); '
            'impulsive (charge / flux conserving) jump(s) applied at t0: %s [(element(s), '
            'dissipated energy J)] -- x0 of the Result is the state after the jump'
            % [(name, float('%.3g' % total)) for name, _, _, total in energies], stacklevel=5)


def _no_engine():
    return None


# the counters of the instantaneous solver, sim.stats['lcp']: solves, pivots (diagonal and exchange), exchanges, exact / window
# (passes with the cycling pairs at the 'exact' / 'window' resolution), max_level (deepest derivative level that decided a
# pair), jumps (start / source-step configurations entered with a jump), checks (alternative modes examined in active
# networks), searched (instants that needed the last-stage search over the cycling pairs)
INSTANT_COUNTERS = ('solves', 'pivots', 'exchanges', 'exact', 'window', 'max_level', 'jumps', 'checks', 'searched')


class Engine:
    """The engine handle of one Simulator, brought up to date with its circuit and settings before every call (sync)."""

    def __init__(self, sim):
        self.lib = get_lib()
        self.handle = None
        self._net_version = -1
        self._u_bytes = None
        self._timing_sig = None
        self._trig_sig = None
        self._run_opts_sig = None
        self._cache_opts_sig = None
        self._sym_sig = None
        self._extras_sig = None
        self._gen_sig = None        # (network version, id of the group), the group itself kept in _gen_keep
        self._gen_keep = None
        self._stats_last = None     # the counters already added to sim.stats
        self.sync(sim)

    def __del__(self):
        if getattr(self, 'handle', None):
            self.lib.pwl_engine_destroy(self.handle)
            self.handle = None

    def __reduce__(self):
        return _no_engine, ()

    def _check(self, status):
        check(self.lib, self.handle, status)

    def attach_shared(self, root, sim):
        """share the thread-safe configuration cache of another simulator's engine of the same network version"""
        if sim.net.version == root._net_version:
            handle = self.lib.pwl_engine_clone_shared(root.handle)
            self.lib.pwl_engine_destroy(self.handle)
            self.handle = handle
            self._stats_baseline()
            for name in ('_net_version', '_u_bytes', '_timing_sig', '_trig_sig', '_run_opts_sig', '_cache_opts_sig',
                         '_sym_sig', '_extras_sig', '_gen_sig', '_gen_keep'):
                setattr(self, name, getattr(root, name))
        self.sync(sim)

    @staticmethod
    def _cache_options(sim):
        return dict(reduce=bool(sim.reduce), h_base=float(sim.h_base), n_osc=float(sim.n_osc), levels=int(sim.levels),
                    chunk=int(sim.chunk), chunk_max=int(sim.chunk_max), cache_mb=float(min(sim.cache_mb, sim.cpp_cache_mb)),
                    alg_mb=float(sim.alg_mb))

    @staticmethod
    def run_options(sim):
        """the PwlRunOptions fields of a simulator"""
        return (1 if sim.reduce else 0, 1 if sim.hump else 0, 1 if sim.scan else 0, 1 if sim.start_fire else 0,
                1 if sim.near_ideal else 0, int(sim.max_same), int(sim.max_cascade), int(sim.max_events),
                int(sim.max_events_period), int(sim.rec_steps_max), float(sim.loop_jump_rtol), float(sim.bisect_rtol),
                precision_code(sim.options.arithmetic_setting()))

    def sync(self, sim, symmetry=None):
        """hand over what changed since the last call: network, sources, triggers, options, schedule, symmetry"""
        net, lib = sim.net, self.lib
        options = self._cache_options(sim)
        triggers = sim.triggers
        trigger_sig = tuple((t.name, float(t.const), int(t.direction), int(t.gate), int(t.value), float(t.delay),
                             np.asarray(t.coef, dtype=np.float64).tobytes()) for t in triggers)
        if self.handle is None or net.version != self._net_version:
            handle = create_engine(net, triggers, self.handle, sim._network_active(), **options)
            if self.handle:
                lib.pwl_engine_destroy(self.handle)
            self.handle = handle
            self._stats_baseline()
            self._net_version, self._cache_opts_sig, self._trig_sig = net.version, options, trigger_sig
            self._u_bytes = net.source_vector(sim.ckt).tobytes()
            self._timing_sig = self._run_opts_sig = self._sym_sig = self._extras_sig = None

        # values of sources change without a new network version
        u = np.ascontiguousarray(sim._u(), dtype=np.float64)
        if u.tobytes() != self._u_bytes:
            self._check(lib.pwl_engine_set_sources(self.handle, pointer(u), int(u.size)))
            self._u_bytes = u.tobytes()

        group = sim._source_group()
        if (self._net_version, id(group)) != self._gen_sig:
            _upload_generators(lib, self.handle, group)
            self._gen_sig, self._gen_keep = (self._net_version, id(group)), group

        # add_trigger appends to the list in place
        if trigger_sig != self._trig_sig:
            arrays = [np.array([t.coef for t in triggers], dtype=np.float64), np.array([t.const for t in triggers], dtype=np.float64),
                      *(np.array([getattr(t, name) for t in triggers], dtype=np.int32) for name in ('direction', 'gate', 'value')),
                      np.array([t.delay for t in triggers], dtype=np.float64)]
            self._check(lib.pwl_engine_set_triggers(self.handle, len(triggers), *map(pointer, arrays),
                                                    _pack_zstrings([t.name for t in triggers])))
            self._trig_sig = trigger_sig

        if options != self._cache_opts_sig:
            self._check(lib.pwl_engine_update_cache_options(self.handle, *options.values()))
            self._cache_opts_sig = options

        run_options = self.run_options(sim)
        if run_options != self._run_opts_sig:
            self._check(lib.pwl_engine_set_run_options(self.handle, ctypes.byref(PwlRunOptions(*run_options))))
            self._run_opts_sig = run_options

        timing = sim.timing
        edges = [(float(t), int(gate), int(value)) for t, gate, value in timing.edges or ()]
        initial = np.ascontiguousarray(timing.initial if timing.initial is not None else (), dtype=np.int32)
        timing_sig = float(timing.period), float(timing.tolerance), initial.tobytes(), edges
        if timing_sig != self._timing_sig:
            times = np.array([e[0] for e in edges], dtype=np.float64)
            gates, values = (np.array([e[k] for e in edges], dtype=np.int32) for k in (1, 2))
            self._check(lib.pwl_engine_set_timing(self.handle, *timing_sig[:2], pointer(initial), int(initial.size),
                                                  pointer(times), pointer(gates), pointer(values), len(edges)))
            self._timing_sig = timing_sig

        extras = sim.options.extras()
        flags = sum(bit for bit, name in ((1, 'exact_peaks'), (2, 'refine_moments'), (4, 'refine_samples')) if extras[name])
        if flags != self._extras_sig:
            self._check(lib.pwl_engine_set_extras(self.handle, flags))
            self._extras_sig = flags

        # (compatibility) module settings assigned on the package (pwlsim._RTOL_G = ...): the core's runtime values,
        # every call (process-wide in the core, like module globals)
        push_core_tunables(lib)

        if symmetry is None:
            symmetry = sim.symmetry_state.permutation
        symmetry_sig = id(symmetry), None if symmetry is None else symmetry.get('version')
        if symmetry_sig != self._sym_sig:
            if symmetry is None:
                self._check(lib.pwl_engine_clear_symmetry(self.handle))
            else:
                maps = [np.ascontiguousarray(symmetry['S'], dtype=np.float64),
                        *(np.ascontiguousarray(symmetry[name], dtype=np.int32) for name in ('sw', 'd', 'cq', 'gperm', 'ginv'))]
                self._check(lib.pwl_engine_set_symmetry(self.handle, *map(pointer, maps)))
                flip = np.ascontiguousarray(symmetry.get('d_flip', ()), dtype=np.int32)
                if flip.any():
                    self._check(lib.pwl_engine_set_symmetry_flips(self.handle, pointer(flip)))
            self._sym_sig = symmetry_sig

    # ------------------------------------------------------------------ counters, cache
    _STAT_COUNTS = ('n_alg', 'n_dyn', 'n_events', 'n_runs', 'start_jumps', 'near_ideal')
    _STAT_SUMS = ('t_alg', 't_dyn', 't_simulated')

    def _read_stats(self):
        counts, sums, instant = (ctypes.c_int64 * 9)(), (ctypes.c_double * 5)(), (ctypes.c_int64 * 9)()
        self._check(self.lib.pwl_engine_get_stats(self.handle, counts, sums))
        self._check(self.lib.pwl_engine_get_lcp_stats(self.handle, instant))
        return list(counts), list(sums), list(instant)

    def _stats_baseline(self):
        """Counters of a freshly created / attached handle: later calls add only what this handle did."""
        self._stats_last = self._read_stats()

    def sync_stats(self, sim):
        """Add the counters accumulated since the last call to sim.stats, which are cumulative over the simulator's life: a
        network change replaces the handle and restarts its counters."""
        current, last = self._read_stats(), self._stats_last
        stats = sim.stats
        for name, now, before in zip(self._STAT_COUNTS, current[0], last[0]):
            stats[name] += now - before
        for name, now, before in zip(self._STAT_SUMS, current[1], last[1]):
            stats[name] += now - before
        stats['drift_max'] = max(stats['drift_max'], current[1][3])
        instant = stats.setdefault('lcp', dict.fromkeys(INSTANT_COUNTERS, 0))
        for name, now, before in zip(INSTANT_COUNTERS, current[2], last[2]):
            instant[name] = max(instant[name], now) if name == 'max_level' else instant[name] + now - before
        self._stats_last = current

    def trim_cache(self):
        self._check(self.lib.pwl_engine_trim_cache(self.handle))

    def clear_cache(self):
        self._check(self.lib.pwl_engine_clear_cache(self.handle))

    def clear_symmetry(self):
        self._sym_sig = None
        self.lib.pwl_engine_clear_symmetry(self.handle)

    def configuration_count(self):
        return self._read_stats()[0][6]

    def cache_stats(self):
        text = ctypes.c_char_p()
        self._check(self.lib.pwl_engine_cache_stats_json(self.handle, ctypes.byref(text)))
        return json.loads(text.value.decode('utf-8'))

    # ------------------------------------------------------------------ configurations
    def configuration(self, sim, key):
        return ConfigurationView(sim.net, key, _configuration_reader(self.lib, self.handle, key))

    def consistent_key(self, z, key):
        z, key = np.ascontiguousarray(z, dtype=np.float64), np.asarray(key, dtype=np.int32)
        out = np.empty_like(key)
        self._check(self.lib.pwl_engine_consistent_key(self.handle, pointer(z), pointer(key), len(key), pointer(out)))
        return tuple(out.tolist())

    def start_gates(self, x0, t0, gv0, gates):
        x0, gv0 = np.ascontiguousarray(x0, dtype=np.float64), None if gv0 is None else np.asarray(gv0, dtype=np.int32)
        out = np.empty(gates, dtype=np.int32)
        self._check(self.lib.pwl_engine_start_gates(self.handle, pointer(x0), float(t0), pointer(gv0), pointer(out)))
        return out.astype(np.int8)

    # ------------------------------------------------------------------ runs
    def _pack_start(self, sim, x0, key0=None, gv0=None, pending0=None, suppress0=None, left=False, armed=None,
                    crossing=(), x_low=None):
        """(PwlRunStart, the arrays it points to) of a start.  x0: the state vector or None; key0: the configuration before the
        edges at the start, or None (resolved); gv0: the gates after them, or before them with left; pending0: delayed gate
        actions; suppress0: the triggers that fired and wait; armed, crossing, x_low: of a state that a run reached (RunState)"""
        def ints(values):
            return np.asarray(values, dtype=np.int32)
        pending = sim._pend_list(pending0) if pending0 else []
        guards = [sorted(sim._supp_ids(suppress0)), armed or (), crossing]
        arrays = [None if x0 is None else np.ascontiguousarray(x0, dtype=np.float64),
                  None if key0 is None else ints(key0 if len(key0) else [0]),        # an empty key is given, not absent
                  None if gv0 is None else np.ascontiguousarray(sim._gv_vec(gv0), dtype=np.int32),
                  np.array([float(p[0]) for p in pending]), ints([p[1] for p in pending]),
                  ints([p[2] for p in pending]), *(ints(ids).ravel() for ids in guards),
                  None if x_low is None else np.ascontiguousarray(x_low, dtype=np.float64)]
        x, key, gates, times, gate, value, fired, held, crossed, low = map(pointer, arrays)
        return PwlRunStart(x, key, 0 if key0 is None else len(key0), gates, len(pending), times, gate, value,
                           1 if left else 0, len(guards[0]), fired, -1 if armed is None else len(armed), held, len(crossing),
                           crossed, low), arrays

    @staticmethod
    def _run_state(sim, state):
        """the RunState of its metadata text"""
        gates, names = sim.net.gate_names, sim.net.run_names(sim.triggers)
        x = [number(v) for v in state['x']]
        return RunState(names, number(state['t']), x[:len(names[0])], x[len(names[0]):], state['key'],
                        state['gates'], [(number(t), gates[gate], value) for t, gate, value in state['pending']],
                        *(None if ids is None else map(tuple, ids)
                          for ids in (state['fired'], state['armed'], state['crossing'])),
                        None if state['x_low'] is None else [number(v) for v in state['x_low']])

    def _run(self, sim, call, start, t0, t1, *args, jac=False):
        """One run of the core from `start` (_pack_start): call(handle, start, t0, t1, *args, output) and its outcome as
        the raw run dict."""
        net = sim.net
        start, _keep = start
        states = np.empty((3, net.n))
        keys = np.empty((2, net.nkey), dtype=np.int32)
        gates = np.empty((2, len(net.gate_names)), dtype=np.int32)
        Jz = np.empty((net.N, net.n + start.num_pending0)) if jac else None
        out = PwlRunOutput(*map(pointer, (*states, *keys, *gates, Jz)))
        status = call(self.handle, ctypes.byref(start), float(t0), float(t1), *args, ctypes.byref(out))
        self.sync_stats(sim)
        self._check(status)
        meta = json.loads(out.meta_json)
        gv_end, gv_next = gates.astype(np.int8)
        return dict(
            z=np.concatenate([states[0], np.asarray(sim._u(), dtype=np.float64)]),
            x=states[0],
            key=tuple(keys[0].tolist()),
            key_start=tuple(keys[1].tolist()),
            gv=gv_end,
            gv_next=gv_next,
            gv_end=gv_end,
            Jz=Jz[:, :out.jcols] if jac else None,
            t=float(out.t_end),
            n_ev=int(out.n_ev),
            pending=[(number(t), gate, value, None if gradient is None else np.asarray(gradient, dtype=np.float64))
                     for t, gate, value, gradient in meta['pending']],
            end_state=self._run_state(sim, meta['end_state']),
            section_hit=None if meta['sec_hit'] is None else tuple(meta['sec_hit']),
            x_start=states[1],
            dx=states[2],
            jac_bad=bool(out.jac_bad),
            jac_nonsmooth=bool(out.jac_nonsmooth),
            suppress=frozenset(map(tuple, meta['suppress'])),
            delayed=[tuple(map(number, pair)) for pair in meta['delayed']],
            start_jumps=[(name, number(size)) for name, size in meta['start_jumps']],
            start_jump_energy=[(name, *map(number, energies)) for name, *energies in meta['start_jump_energy']],
            stiffness=float(out.stiffness),
            source_jumps=[tuple(map(number, pair)) for pair in meta['source_jumps']],
        )

    def run_raw(self, sim, x0, t0, t1, jac=False, section=None, nsec=1, **start):
        """a run that is not recorded: the raw run dict.  section: the index of the trigger whose nsec-th firing ends it"""
        return self._run(sim, self.lib.pwl_engine_run_raw, self._pack_start(sim, x0, **start), t0, t1, 1 if jac else 0,
                         -1 if section is None else int(section), int(nsec), jac=jac)

    def transient(self, sim, t_end, x0, t0, record, nsamp, start):
        """Simulator.transient; start: the arguments of _pack_start beside x0"""
        started = time.perf_counter()
        x0 = sim._x_from(x0)
        if not record:
            run = self.run_raw(sim, x0, t0, t_end, **start)
            run['gv'] = run['gv_next']
            _warn_start_jump(run['start_jump_energy'])
            return run
        ts = np.ascontiguousarray(sim._sample_times(t0, t_end, nsamp), dtype=np.float64)
        handle = c_voidp()
        run = self._run(sim, self.lib.pwl_engine_run_recorded, self._pack_start(sim, x0, **start), t0, t_end, pointer(ts),
                        int(ts.size), ctypes.byref(handle))
        _warn_start_jump(run['start_jump_energy'])
        warn_stiff('transient', run['stiffness'], sim.options.precision)
        info = dict(cpu_s=time.perf_counter() - started, events=run['n_ev'], start_jumps=run['start_jumps'],
                    start_jump_energy=run['start_jump_energy'], stiffness=run['stiffness'],
                    source_jumps=run['source_jumps'])
        res = Result(sim, handle.value, 'transient', info)
        res.final_key, res.final_gv = run['key'], run['gv_next']
        res.final_pending = [(t - run['t'], sim.net.gate_names[gate], value) for t, gate, value, _ in run['pending']]
        res.final_suppress = sorted({sim.triggers[guard[1]].name for guard in run['suppress']})
        res.end_state = run['end_state']
        return res

    def check_symmetry_trajectory(self, sim, symmetry, x=None, nper=2):
        """(largest deviation of the declared half-period symmetry in the state scales, the state that deviates)"""
        self.sync(sim, symmetry)
        x = None if x is None else np.ascontiguousarray(sim._x_from(x), dtype=np.float64)
        error, worst = ctypes.c_double(), ctypes.c_char_p()
        status = self.lib.pwl_engine_check_symmetry_trajectory(self.handle, pointer(x), int(nper), ctypes.byref(error),
                                                               ctypes.byref(worst))
        self.sync_stats(sim)
        self._check(status)
        return float(error.value), (worst.value or b'').decode('utf-8')

    # ------------------------------------------------------------------ periodic solves
    def _orbit(self, sim, call, options, start, record, verbose, kind, given):
        """One periodic solve: call(options, output handles) of the core with the options of PwlPeriodicOptions and the start
        of _pack_start.  given: the route and orbit asked for, of a driven orbit.  A Result, or (x0, key, info) of record=False"""
        net = sim.net
        start, _keep = self._pack_start(sim, **start)
        options = PwlPeriodicOptions(record=1 if record else 0, start=start,
                                     diagnose_subharmonics=1 if sim.options.diagnose_subharmonics else 0,
                                     start_settled=1 if sim.options.steady_start == 'settled' else 0,
                                     n_settle=int(sim.options.n_settle), **options)
        handle, text = c_voidp(), ctypes.c_char_p()
        x0, key = np.empty(net.n), np.empty(net.nkey, dtype=np.int32)
        status = call(ctypes.byref(options), ctypes.byref(handle), pointer(x0), pointer(key), ctypes.byref(text))
        self.sync_stats(sim)
        self._check(status)
        info = json.loads(text.value.decode('utf-8'))
        states = [self._run_state(sim, info.pop(name)) for name in ('start_state', 'end_state') if name in info]
        for warning in info.pop('warnings', ()):
            warnings.warn(warning['message'], RuntimeWarning if warning.get('category') == 'RuntimeWarning' else UserWarning,
                          stacklevel=5)
        _read_info(info, given)
        if verbose:
            modes = info.get('modes') or ['newton'] * len(info.get('history', ()))
            for i, (mode, r, e) in enumerate(zip(modes, info.get('history', ()), info.get('error_history', ()))):
                print('  %-6s %3d  residual %.3e  error %.3e' % (mode, i, r, e))
        key = tuple(key.tolist())
        if not record:
            return x0, key, info
        res = Result(sim, handle.value, kind, info)
        # the configuration at the start of the shooting interval, before the edges at its origin; key0 of the record is the
        # one after them
        res.key_start, res.final_key = key, res.key1
        res.start_state, res.end_state = states
        return res

    def steady_state(self, sim, start, record, verbose, symmetry, origin, tol, max_iter, n_init, nsamp, jacobian, max_transient,
                     nper, orbit, route):
        self.sync(sim, sim._sym_get(symmetry) if symmetry else None)
        if origin == 'auto':
            origin_mode, origin = 0, 0.0
        elif isinstance(origin, (tuple, list)):
            origin_mode, origin = 2, origin[1]
        else:
            origin_mode = 1
        options = dict(tol=float(tol), max_iter=int(max_iter), n_init=int(n_init), nsamp=int(nsamp),
                       jacobian_exact=0 if jacobian == 'fd' else 1, max_transient=int(max_transient), nper=int(nper),
                       symmetry_mode=2 if symmetry == 'fallback' else 1 if symmetry else 0, origin_mode=origin_mode,
                       origin_s=float(origin), orbit_any=1 if orbit == 'any' else 0, route_evolve=1 if route == 'evolve' else 0)
        return self._orbit(sim, lambda *args: self.lib.pwl_engine_steady_state(self.handle, *args), options, start, record,
                           verbose, 'steady_state', dict(route=route, orbit=orbit))

    def steady_state_autonomous(self, sim, section, start, record, verbose, t_max, tol, max_iter, n_init, nsamp, max_transient,
                                nper, orbit):
        """as steady_state; (x0, period, info) of record=False"""
        names = [trigger.name for trigger in sim.triggers]
        if section not in names:
            raise InputError('unknown trigger %r' % (section,))
        period = ctypes.c_double()

        def call(options, handle, x0, key, text):
            return self.lib.pwl_engine_steady_state_autonomous(self.handle, names.index(section), section.encode('utf-8'),
                                                               options, handle, x0, key, ctypes.byref(period), text)
        options = dict(tol=float(tol), max_iter=int(max_iter), n_init=int(n_init), nsamp=int(nsamp), jacobian_exact=1,
                       max_transient=int(max_transient), nper=int(nper), origin_mode=1,
                       t_max=0.0 if t_max is None else float(t_max), orbit_any=1 if orbit == 'any' else 0)
        out = self._orbit(sim, call, options, start, record, verbose, 'autonomous', {})
        return out if record else (out[0], float(period.value), out[2])


def _read_info(info, given):
    """the info of a periodic solve from the core's text, in place: nan for null, tuples and arrays"""
    def pending(actions):
        return [(float(t), str(gate), int(value)) for t, gate, value in actions]
    if info.get('error_estimate') is None:
        info['error_estimate'] = float('nan')
    if info.get('error_history') is not None:
        info['error_history'] = [number(v) for v in info['error_history']]
    if 'pending' in info:
        info['pending'] = pending(info['pending'])
    if info.get('key') is not None:
        info['key'] = tuple(int(v) for v in info['key'])
    if 'conserved' in info:
        info['conserved'] = [(str(name), float(value)) for name, value in info['conserved']]
    origin = info.get('origin_state')
    if origin is not None:
        origin.update(x0=np.asarray(origin['x0'], dtype=np.float64), key0=tuple(int(v) for v in origin['key0']),
                      pending0=pending(origin['pending0']))
    floquet = info.get('floquet')
    if floquet and 'sides' in floquet:                  # the multiplier of an undetermined side of a grazing orbit
        for part in (floquet, *floquet['sides']):
            part['mu_max'] = number(part.get('mu_max'))
    if info.get('orbit_search') is not None:
        info['orbit_search'] = search = dict(given, **info['orbit_search'])
        for left in search['left']:
            left['x0'] = np.asarray(left['x0'], dtype=np.float64)
