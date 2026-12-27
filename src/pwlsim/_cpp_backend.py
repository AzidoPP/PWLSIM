"""Thin ctypes interface to the C++20 pwlsim_core shared library."""
from __future__ import annotations

import ctypes
import json
import numpy as np

from ._core import (
    PwlNetDesc, PwlRunOptions, PwlRunStart, PwlRunOutput, PwlPeriodicOptions, Status,
    c_dptr, c_i32p, c_i64p, c_u8p, c_voidp,
    _dll_path, _find_openblas_dll, get_lib, core_identity, cpp_available, cpp_timers, get_backend, set_backend, resolve_backend, raise_status,
    number, pointer,
)
from ._cpp_result import CppResult
from .constants import INF
from .integrate import state_classes
from .options import precision_code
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
        rc = lib.pwl_engine_set_generators(handle, 0, *([None] * 18))
        if rc != Status.OK:
            _raise_cpp_error(lib, handle, rc)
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
    ptrs = [a.ctypes.data_as(c_dptr if a.dtype == np.float64 else c_i32p) for a in arrs]
    rc = lib.pwl_engine_set_generators(handle, len(grp.entries), *ptrs)
    if rc != Status.OK:
        _raise_cpp_error(lib, handle, rc)


def push_core_tunables(lib):
    """(compatibility) the C++ core's runtime module settings (constants.CORE_TUNABLES) from the values in force in the
    package now; raises when the core refuses them (not finite or negative)"""
    from . import constants as _k
    vals = np.array([float(getattr(_k, name)) for name in _k.CORE_TUNABLES], dtype=np.float64)
    rc = lib.pwl_set_tunables(vals.ctypes.data_as(c_dptr), int(vals.size))
    if rc != Status.OK:
        raise ValueError('pwlsim: module settings not accepted by the C++ core (finite, >= 0 required): %s'
                         % dict(zip(_k.CORE_TUNABLES, vals.tolist())))


def core_tunables():
    """{name: value} the C++ core holds now (test hook)"""
    from . import constants as _k
    lib = get_lib()
    out = np.zeros(len(_k.CORE_TUNABLES))
    rc = lib.pwl_get_tunables(out.ctypes.data_as(c_dptr), int(out.size))
    if rc != Status.OK:
        raise RuntimeError('pwl_get_tunables failed')
    return dict(zip(_k.CORE_TUNABLES, out.tolist()))


def _pack_zstrings(items) -> bytes:
    if not items:
        return b'\x00'
    return b'\x00'.join(str(x).encode('utf-8') for x in items) + b'\x00\x00'


def _set_conservation_graph(lib, handle, net):
    """hand the circuit graph of the structural conserved quantities (conserved.conservation_graph) to the
    engine: the C++ periodic solvers hold the same quantities by the same rules as periodic.py"""
    from .conserved import conservation_graph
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
    if rc != Status.OK:
        raise RuntimeError('pwl_engine_set_conservation_graph failed (%d)' % rc)
    regs = g['registers']
    rc = lib.pwl_engine_set_held_registers(handle, len(regs), i32([x for _, x in regs]),
                                           ctypes.c_char_p(_pack_zstrings([lab for lab, _ in regs])))
    if rc != Status.OK:
        raise RuntimeError('pwl_engine_set_held_registers failed (%d)' % rc)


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
    rc = lib.pwl_engine_set_mode_blocks(handle, len(net.seg), ints.ctypes.data_as(c_i32p) if ints.size else c_i32p(),
                                        reals.ctypes.data_as(c_dptr) if reals.size else c_dptr(),
                                        ctypes.c_char_p(names))
    if rc != Status.OK:
        _raise_cpp_error(lib, handle, rc)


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


# ============================================================================
# Error Translator
# ============================================================================
def _unpickle_none():
    return None


def _floquet_sides(info):
    """info['floquet'] of a grazing orbit as the Python solver writes it: an undetermined side's multiplier is nan
    (JSON null)"""
    fl = info.get('floquet')
    if fl and 'sides' in fl:
        for s_ in fl['sides']:
            if s_.get('mu_max') is None:
                s_['mu_max'] = float('nan')
        if fl.get('mu_max') is None:
            fl['mu_max'] = float('nan')


def _raise_cpp_error(lib, eng, rc: int) -> None:
    raw_json = lib.pwl_engine_error_details_json(eng)
    data = {}
    if raw_json:
        try:
            data = json.loads(raw_json.decode('utf-8', errors='replace'))
        except Exception:
            data = {}
    msg = data.get('message') or lib.pwl_engine_last_error(eng).decode('utf-8', errors='replace')
    raise_status(int(data.get('status', rc)), msg, data)


# ============================================================================
# CppEngine Adapter Managed by Simulator
# ============================================================================
class CppEngine:
    """Persistent C++20 engine handle synchronized incrementally with a Python Simulator."""

    def __init__(self, sim, factor_donor=None):
        self.lib = get_lib()
        self.handle = None
        self.factor_donor = factor_donor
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
        self._desc_keep = None
        self._stats_last = None     # the counters already added to sim.stats
        self._lcp_last = None
        self.sync(sim)

    def __del__(self):
        h = getattr(self, 'handle', None)
        if h:
            try:
                self.lib.pwl_engine_destroy(h)
            except Exception:
                pass
            self.handle = None

    def __reduce__(self):
        return (_unpickle_none, ())

    def attach_shared(self, root_engine, sim):
        """Attach this worker engine to root_engine's thread-safe shared ConfigurationCache."""
        self.factor_donor = root_engine
        if root_engine.handle and sim.net.version == root_engine._net_version:
            new_h = self.lib.pwl_engine_clone_shared(root_engine.handle)
            if new_h:
                if self.handle:
                    self.lib.pwl_engine_destroy(self.handle)
                self.handle = new_h
                self._stats_baseline()
                self._net_version = root_engine._net_version
                self._u_bytes = root_engine._u_bytes
                self._timing_sig = root_engine._timing_sig
                self._trig_sig = root_engine._trig_sig
                self._run_opts_sig = root_engine._run_opts_sig
                self._cache_opts_sig = root_engine._cache_opts_sig
                self._sym_sig = root_engine._sym_sig
        self.sync(sim)

    def _cache_opts_tuple(self, sim):
        return (
            1 if sim.reduce else 0,
            float(sim.h_base),
            float(sim.n_osc),
            int(sim.levels),
            int(sim.chunk),
            int(sim.chunk_max),
            float(min(sim.cache_mb, sim.cpp_cache_mb)),
            float(sim.alg_mb),
        )

    def _run_opts_tuple(self, sim):
        return (
            1 if sim.reduce else 0,
            1 if sim.hump else 0,
            1 if sim.scan else 0,
            1 if sim.start_fire else 0,
            1 if sim.near_ideal else 0,
            int(sim.max_same),
            int(sim.max_cascade),
            int(sim.max_events),
            int(sim.max_events_period),
            int(sim.rec_steps_max),
            float(sim.loop_jump_rtol),
            float(sim.bisect_rtol),
            precision_code(sim.options.arithmetic_setting()),
        )

    def sync(self, sim, sym_override=None):
        """Incrementally synchronize CompiledNetwork, sources, timing, triggers, options & symmetry."""
        net = sim.net
        lib = self.lib

        # 1. CompiledNetwork rebuild if version changed (preserving g_fingerprint LU factors!)
        if self.handle is None or net.version != self._net_version:
            co = self._cache_opts_tuple(sim)
            desc, keep = pack_net_desc(
                net, sim.triggers,
                reduce=bool(co[0]), h_base=co[1], n_osc=co[2], levels=co[3],
                chunk=co[4], chunk_max=co[5], cache_mb=co[6], alg_mb=co[7],
            )
            donor = None
            if self.handle is not None:
                donor = self.handle
            elif self.factor_donor is not None and self.factor_donor.handle is not None:
                donor = self.factor_donor.handle
            new_h = lib.pwl_engine_create(ctypes.byref(desc), donor)
            if not new_h:
                msg = lib.pwl_last_error_message().decode('utf-8', errors='replace')
                raise RuntimeError(f'pwl_engine_create failed: {msg}')
            if self.handle:
                lib.pwl_engine_destroy(self.handle)
            self.handle = new_h
            _set_conservation_graph(lib, new_h, net)
            _set_mode_blocks(lib, new_h, net)
            if net.discrete is not None:
                ints, reals = net.discrete.pack()
                rc = lib.pwl_engine_set_discrete(new_h, ints.ctypes.data_as(c_i32p), int(ints.size),
                                                 reals.ctypes.data_as(c_dptr) if reals.size else c_dptr(),
                                                 int(reals.size))
                if rc != Status.OK:
                    _raise_cpp_error(lib, new_h, rc)
            if hasattr(lib, 'pwl_engine_set_active_elements'):
                # active elements: the instantaneous solver checks non-uniqueness (same flag as the Python path)
                lib.pwl_engine_set_active_elements(new_h, 1 if sim._network_active() else 0)
            self._stats_baseline()
            self._extras_sig = None
            self._desc_keep = keep
            self._net_version = net.version
            self._cache_opts_sig = co
            self._trig_sig = tuple(
                (t.name, float(t.const), int(t.direction), int(t.gate), int(t.value), float(t.delay),
                 np.ascontiguousarray(t.coef, dtype=np.float64).tobytes())
                for t in sim.triggers
            )
            self._u_bytes = net.source_vector(sim.ckt).tobytes()
            self._timing_sig = None
            self._run_opts_sig = None
            self._sym_sig = None

        # 2. Sources (ckt.set(V/I) does NOT change net.version!)
        u_vec = np.ascontiguousarray(sim._u(), dtype=np.float64)
        u_b = u_vec.tobytes()
        if u_b != self._u_bytes:
            rc = lib.pwl_engine_set_sources(
                self.handle, u_vec.ctypes.data_as(c_dptr) if u_vec.size else c_dptr(), int(u_vec.size),
            )
            if rc != Status.OK:
                _raise_cpp_error(lib, self.handle, rc)
            self._u_bytes = u_b

        # 2b. generators of the time-varying sources (laws, holds): re-uploaded when their group changes
        grp = sim._source_group()
        g_sig = (self._net_version, id(grp))
        if g_sig != self._gen_sig:
            _upload_generators(lib, self.handle, grp)
            self._gen_sig = g_sig
            self._gen_keep = grp

        # 3. Triggers (note: add_trigger mutates list in place without version change)
        trgs = sim.triggers
        trig_sig = tuple(
            (t.name, float(t.const), int(t.direction), int(t.gate), int(t.value), float(t.delay),
             np.ascontiguousarray(t.coef, dtype=np.float64).tobytes())
            for t in trgs
        )
        if trig_sig != self._trig_sig:
            nt = len(trgs)
            if nt:
                tc = np.vstack([np.ascontiguousarray(t.coef, dtype=np.float64) for t in trgs])
                tk = np.asarray([float(t.const) for t in trgs], dtype=np.float64)
                td_i = np.asarray([int(t.direction) for t in trgs], dtype=np.int32)
                tg = np.asarray([int(t.gate) for t in trgs], dtype=np.int32)
                tv = np.asarray([int(t.value) for t in trgs], dtype=np.int32)
                tdl = np.asarray([float(t.delay) for t in trgs], dtype=np.float64)
                tz = _pack_zstrings([t.name for t in trgs])
                rc = lib.pwl_engine_set_triggers(
                    self.handle, nt,
                    tc.ctypes.data_as(c_dptr), tk.ctypes.data_as(c_dptr),
                    td_i.ctypes.data_as(c_i32p), tg.ctypes.data_as(c_i32p),
                    tv.ctypes.data_as(c_i32p), tdl.ctypes.data_as(c_dptr), tz,
                )
            else:
                rc = lib.pwl_engine_set_triggers(
                    self.handle, 0, c_dptr(), c_dptr(), c_i32p(), c_i32p(), c_i32p(), c_dptr(), b'\x00',
                )
            if rc != Status.OK:
                _raise_cpp_error(lib, self.handle, rc)
            self._trig_sig = trig_sig

        # 4. Cache options
        co = self._cache_opts_tuple(sim)
        if co != self._cache_opts_sig:
            rc = lib.pwl_engine_update_cache_options(
                self.handle, *co,
            )
            if rc != Status.OK:
                _raise_cpp_error(lib, self.handle, rc)
            self._cache_opts_sig = co

        # 5. Run options
        ro_t = self._run_opts_tuple(sim)
        if ro_t != self._run_opts_sig:
            ro = PwlRunOptions(*ro_t)
            rc = lib.pwl_engine_set_run_options(self.handle, ctypes.byref(ro))
            if rc != Status.OK:
                _raise_cpp_error(lib, self.handle, rc)
            self._run_opts_sig = ro_t

        # 6. Timing
        t_obj = sim.timing
        edges = t_obj.edges or ()
        init_arr = np.ascontiguousarray(t_obj.initial if t_obj.initial is not None else (), dtype=np.int32)
        t_sig = (float(t_obj.period), float(t_obj.tolerance), init_arr.tobytes(),
                 tuple((float(e[0]), int(e[1]), int(e[2])) for e in edges))
        if t_sig != self._timing_sig:
            ne = len(edges)
            if ne:
                et = np.asarray([float(e[0]) for e in edges], dtype=np.float64)
                eg = np.asarray([int(e[1]) for e in edges], dtype=np.int32)
                ev = np.asarray([int(e[2]) for e in edges], dtype=np.int32)
            else:
                et = np.empty(0, dtype=np.float64)
                eg = ev = np.empty(0, dtype=np.int32)
            rc = lib.pwl_engine_set_timing(
                self.handle, float(t_obj.period), float(t_obj.tolerance),
                init_arr.ctypes.data_as(c_i32p) if init_arr.size else c_i32p(), int(init_arr.size),
                et.ctypes.data_as(c_dptr) if ne else c_dptr(),
                eg.ctypes.data_as(c_i32p) if ne else c_i32p(),
                ev.ctypes.data_as(c_i32p) if ne else c_i32p(),
                ne,
            )
            if rc != Status.OK:
                _raise_cpp_error(lib, self.handle, rc)
            self._timing_sig = t_sig

        # 7. Output extras (options.py switches -> bit flags)
        ex = sim.options.extras()
        fl = (1 if ex['exact_peaks'] else 0) | (2 if ex['refine_moments'] else 0) | (4 if ex['refine_samples'] else 0)
        if fl != self._extras_sig:
            lib.pwl_engine_set_extras(self.handle, fl)
            self._extras_sig = fl

        # 8. (compatibility) module settings assigned on the package (pwlsim._RTOL_G = ...): the core's runtime values,
        # every call (process-wide in the core, like module globals)
        push_core_tunables(lib)

        # 7b. Symmetry
        sym = sym_override if isinstance(sym_override, dict) else sim.symmetry_state.permutation
        s_sig = (id(sym), sym.get('version') if sym is not None else None)
        if s_sig != self._sym_sig:
            if sym is None:
                rc = lib.pwl_engine_clear_symmetry(self.handle)
            else:
                S_mat = np.ascontiguousarray(sym['S'], dtype=np.float64)
                sw_p = np.ascontiguousarray(sym['sw'], dtype=np.int32)
                d_p = np.ascontiguousarray(sym['d'], dtype=np.int32)
                cq_p = np.ascontiguousarray(sym['cq'], dtype=np.int32)
                gp = np.ascontiguousarray(sym['gperm'], dtype=np.int32)
                gi = np.ascontiguousarray(sym['ginv'], dtype=np.int32)
                rc = lib.pwl_engine_set_symmetry(
                    self.handle,
                    S_mat.ctypes.data_as(c_dptr) if S_mat.size else c_dptr(),
                    sw_p.ctypes.data_as(c_i32p) if sw_p.size else c_i32p(),
                    d_p.ctypes.data_as(c_i32p) if d_p.size else c_i32p(),
                    cq_p.ctypes.data_as(c_i32p) if cq_p.size else c_i32p(),
                    gp.ctypes.data_as(c_i32p) if gp.size else c_i32p(),
                    gi.ctypes.data_as(c_i32p) if gi.size else c_i32p(),
                )
                flip = np.ascontiguousarray(sym.get('d_flip', np.zeros(0)), dtype=np.int32)
                if rc == Status.OK and flip.any():
                    rc = lib.pwl_engine_set_symmetry_flips(self.handle, flip.ctypes.data_as(c_i32p))
            if rc != Status.OK:
                _raise_cpp_error(lib, self.handle, rc)
            self._sym_sig = s_sig

    _STAT_COUNTS = ('n_alg', 'n_dyn', 'n_events', 'n_runs', 'start_jumps', 'near_ideal')
    _STAT_SUMS = ('t_alg', 't_dyn', 't_simulated')

    def _read_stats(self):
        i9 = np.zeros(9, dtype=np.int64)
        f5 = np.zeros(5, dtype=np.float64)
        if not self.handle or self.lib.pwl_engine_get_stats(
                self.handle, i9.ctypes.data_as(c_i64p), f5.ctypes.data_as(c_dptr)) != Status.OK:
            return None
        return i9, f5

    def _read_lcp(self):
        l9 = np.zeros(9, dtype=np.int64)
        if self.handle and hasattr(self.lib, 'pwl_engine_get_lcp_stats'):
            self.lib.pwl_engine_get_lcp_stats(self.handle, l9.ctypes.data_as(c_i64p))
        return l9

    def _stats_baseline(self):
        """Counters of a freshly created / attached handle: later syncs add only what this handle did."""
        self._stats_last = self._read_stats()
        self._lcp_last = self._read_lcp()

    def sync_stats(self, sim):
        """Add the C++ counters accumulated since the last sync to sim.stats.  The Python statistics are
        cumulative over the simulator's life (recompilations included); a net change replaces the C++ handle
        and restarts its counters, so absolute values would lose the earlier counts."""
        cur = self._read_stats()
        if cur is None:
            return
        i9, f5 = cur
        li, lf = self._stats_last
        st = sim.instrument.stats
        for j, k in enumerate(self._STAT_COUNTS):
            st[k] = int(st.get(k, 0)) + int(i9[j] - li[j])
        for j, k in enumerate(self._STAT_SUMS):
            st[k] = float(st.get(k, 0.0)) + float(f5[j] - lf[j])
        st['drift_max'] = max(float(st.get('drift_max', 0.0)), float(f5[3]))
        self._stats_last = cur
        # counters of the instantaneous solver (sim.stats['lcp'], as on the Python path)
        from .lcp import InstantStats
        l8 = self._read_lcp()
        lcp = st.get('lcp')
        if not isinstance(lcp, InstantStats):
            lcp = st['lcp'] = InstantStats()
        for j, k in enumerate(InstantStats.FIELDS):
            if k == 'max_level':
                lcp[k] = max(int(lcp[k]), int(l8[j]))
            else:
                lcp[k] = int(lcp[k]) + int(l8[j] - self._lcp_last[j])
        self._lcp_last = l8
        # the run scales of this C++ run become the simulator's (the Python engine tracks them across runs)
        self.sync_scales(sim)

    def sync_scales(self, sim):
        if not self.handle:
            return
        n = sim.net.n
        mx = np.empty(n, dtype=np.float64) if n > 0 else np.empty(0, dtype=np.float64)
        viq = np.empty(4, dtype=np.float64)
        en = ctypes.c_double()
        hmx = ctypes.c_int32()
        hviq = ctypes.c_int32()
        rc = self.lib.pwl_engine_get_scales(
            self.handle,
            mx.ctypes.data_as(c_dptr) if n > 0 else c_dptr(),
            viq.ctypes.data_as(c_dptr),
            ctypes.byref(en),
            ctypes.byref(hmx),
            ctypes.byref(hviq),
        )
        if rc == Status.OK:
            if hmx.value:
                sim.scales.maximum = mx
                sim.scales.signal = float(mx[state_classes(sim.net.x_kind, sim.scales.generator_class)[3]].max(initial=0.0))
            if hviq.value:
                sim.scales.viq = tuple(float(v) for v in viq)
            sim.scales.energy = float(en.value)

    def trim_cache(self):
        if self.handle:
            rc = self.lib.pwl_engine_trim_cache(self.handle)
            if rc != Status.OK:
                _raise_cpp_error(self.lib, self.handle, rc)

    def clear_cache(self):
        if self.handle:
            rc = self.lib.pwl_engine_clear_cache(self.handle)
            if rc != Status.OK:
                _raise_cpp_error(self.lib, self.handle, rc)

    def clear_symmetry(self):
        if self.handle:
            self._sym_sig = None
            self.lib.pwl_engine_clear_symmetry(self.handle)

    def configuration_count(self) -> int:
        if not self.handle:
            return 0
        return int(self._read_stats()[0][6])

    def cache_stats(self):
        if not self.handle:
            return {}
        jp = ctypes.c_char_p()
        if self.lib.pwl_engine_cache_stats_json(self.handle, ctypes.byref(jp)) == Status.OK and jp.value:
            return json.loads(jp.value.decode('utf-8'))
        return {}

    def _pack_start(self, sim, x0, key0=None, gv0=None, pending0=None, suppress0=None, left=False, armed=None,
                    crossing=(), x_low=None):
        """(PwlRunStart, the arrays it points to) from a state vector or None and the arguments of integrate.run_core for the
        start"""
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
        start, arrays = start
        states = np.empty((3, net.n))
        keys = np.empty((2, net.nkey), dtype=np.int32)
        gates = np.empty((2, len(net.gate_names)), dtype=np.int32)
        Jz = np.empty((net.N, net.n + start.num_pending0)) if jac else None
        out = PwlRunOutput(*map(pointer, (*states, *keys, *gates, Jz)))
        rc = call(self.handle, ctypes.byref(start), float(t0), float(t1), *args, ctypes.byref(out))
        self.sync_stats(sim)
        if rc != Status.OK:
            _raise_cpp_error(self.lib, self.handle, rc)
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

    def _emit_warnings(self, wlist):
        import warnings
        for w in wlist:
            cat = RuntimeWarning if w.get('category') == 'RuntimeWarning' else UserWarning
            warnings.warn(w.get('message', ''), cat, stacklevel=4)

    def _emit_start_jump_warning(self, sj_energy):
        import warnings
        if sj_energy:
            fmt_e = [(str(d_), float('%.3g' % et_)) for (d_, _er, _ev, et_) in sj_energy]
            warnings.warn(
                'transient: the start state is not consistent with the ideal devices (loop / '
                'cut-set constraints of its configuration, or no diode configuration accepts it); '
                'impulsive (charge / flux conserving) jump(s) applied at t0: %s [(element(s), '
                'dissipated energy J)] -- x0 of the Result is the state after the jump' % fmt_e,
                stacklevel=4,
            )

    def check_symmetry_trajectory(self, sim, x=None, nper=2, sym_override=None) -> tuple[float, str]:
        self.sync(sim, sym_override=sym_override)
        n = sim.net.n
        if x is None:
            xa = np.empty(0, dtype=np.float64)
            xp = c_dptr()
        else:
            xa = np.ascontiguousarray(sim._x_from(x), dtype=np.float64)
            xp = xa.ctypes.data_as(c_dptr) if n else c_dptr()
        err = ctypes.c_double()
        worst = ctypes.c_char_p()
        rc = self.lib.pwl_engine_check_symmetry_trajectory(
            self.handle, xp, int(nper), ctypes.byref(err), ctypes.byref(worst),
        )
        self.sync_stats(sim)
        if rc != Status.OK:
            _raise_cpp_error(self.lib, self.handle, rc)
        return float(err.value), (worst.value.decode('utf-8') if worst.value else '')

    def run_raw(self, sim, x0, t0, t1, key0=None, jac=False, gv0=None, pending0=None, suppress0=None, section=None,
                nsec=1, left=False, armed=None, crossing=(), x_low=None):
        """a run that is not recorded: the raw run dict"""
        self.sync(sim)
        if section is None:
            section = -1
        elif not isinstance(section, (int, np.integer)):
            section = self._trigger_index(sim, section)
        return self._run(sim, self.lib.pwl_engine_run_raw,
                         self._pack_start(sim, x0, key0, gv0, pending0, suppress0, left, armed, crossing, x_low),
                         t0, t1, 1 if jac else 0, int(section), int(nsec), jac=jac)

    @staticmethod
    def _trigger_index(sim, name):
        names = [tr.name for tr in sim.triggers]
        if name not in names:
            from .errors import InputError
            raise InputError('unknown trigger %r' % (name,))
        return names.index(name)

    def transient(self, sim, t_end, x0, t0, record, nsamp, start):
        """Simulator.transient; start: the arguments of integrate.run_core for the start beside x0 and t0"""
        import time
        from .integrate import warn_stiff

        self.sync(sim)
        t_start = time.perf_counter()
        start = self._pack_start(sim, sim._x_from(x0), **start)
        if not record:
            run = self._run(sim, self.lib.pwl_engine_run_raw, start, t0, t_end, 0, -1, 1)
            run['gv'] = run['gv_next']
            self._emit_start_jump_warning(run['start_jump_energy'])
            return run

        ts = np.ascontiguousarray(sim._sample_times(t0, t_end, nsamp), dtype=np.float64)
        handle = c_voidp()
        run = self._run(sim, self.lib.pwl_engine_run_recorded, start, t0, t_end, pointer(ts), int(ts.size),
                        ctypes.byref(handle))
        self._emit_start_jump_warning(run['start_jump_energy'])
        warn_stiff('transient', run['stiffness'], sim.options.precision)
        info = dict(cpu_s=time.perf_counter() - t_start, events=run['n_ev'], start_jumps=run['start_jumps'],
                    start_jump_energy=run['start_jump_energy'], stiffness=run['stiffness'],
                    source_jumps=run['source_jumps'])
        res = CppResult(sim, self.lib, handle.value, kind='transient', info=info)
        res.final_key, res.final_gv = run['key'], run['gv_next']
        res.final_pending = [(t - run['t'], sim.net.gate_names[gate], value) for t, gate, value, _ in run['pending']]
        res.final_suppress = sorted({sim.triggers[guard[1]].name for guard in run['suppress']})
        res.end_state = run['end_state']
        return res

    def _build_popts(self, sim, *, tol=1e-9, max_iter=300, n_init=3, nsamp=1000, record=True,
                     jacobian='exact', max_transient=3000, nper=1, symmetry=False,
                     origin='auto', x0=None, key0=None, gv0=None, pending0=None, suppress0=None, left=False,
                     t_max=None, orbit='stable', route='newton'):
        sym_mode = 0
        if symmetry:
            sym_mode = 2 if (isinstance(symmetry, str) and symmetry == 'fallback') else 1

        if origin == 'auto':
            org_mode, org_s = 0, 0.0
        elif isinstance(origin, (tuple, list)) and len(origin) == 2 and origin[0] == 'auto':
            org_mode, org_s = 2, float(origin[1])
        else:
            org_mode, org_s = 1, float(origin)

        start, keep = self._pack_start(sim, None if x0 is None else sim._x_from(x0), key0, gv0, pending0, suppress0, left)
        popts = PwlPeriodicOptions(
            tol=float(tol),
            max_iter=int(max_iter),
            n_init=int(n_init),
            nsamp=int(nsamp),
            record=1 if record else 0,
            jacobian_exact=0 if jacobian == 'fd' else 1,
            max_transient=int(max_transient),
            nper=int(nper),
            symmetry_mode=sym_mode,
            origin_mode=org_mode,
            origin_s=org_s,
            diagnose_subharmonics=1 if sim.options.diagnose_subharmonics else 0,
            t_max=0.0 if t_max is None else float(t_max),
            start=start,
            start_settled=1 if sim.options.steady_start == 'settled' else 0,
            n_settle=int(sim.options.n_settle),
            orbit_any=1 if orbit == 'any' else 0,
            route_evolve=1 if route == 'evolve' else 0,
        )
        return popts, keep

    @staticmethod
    def _postprocess_info(info: dict) -> list:
        warns = info.pop('warnings', [])
        if info.get('error_estimate') is None:
            info['error_estimate'] = float('nan')
        eh = info.get('error_history')
        if eh is not None:
            info['error_history'] = [float('nan') if v is None else float(v) for v in eh]
        if 'pending' in info:
            info['pending'] = [(float(p[0]), str(p[1]), int(p[2])) for p in info['pending']]
        if 'key' in info and info['key'] is not None:
            info['key'] = tuple(int(v) for v in info['key'])
        org_st = info.get('origin_state')
        if org_st is not None:
            org_st['x0'] = np.asarray(org_st['x0'], dtype=np.float64)
            org_st['key0'] = tuple(int(v) for v in org_st['key0'])
            org_st['pending0'] = [(float(p[0]), str(p[1]), int(p[2])) for p in org_st['pending0']]
        return warns

    def steady_state(self, sim, x0=None, key0=None, tol=1e-9, max_iter=300, n_init=3,
                     nsamp=1000, record=True, verbose=False, jacobian='exact',
                     max_transient=3000, gv0=None, pending0=None, symmetry=False,
                     origin='auto', suppress0=None, nper=1, orbit='stable', route='newton', left=False):
        # Match Python validation of symmetry state/version before entering C++
        sym_ov = None
        if symmetry:
            sym_ov = sim._sym_get(symmetry)
        self.sync(sim, sym_override=sym_ov)
        net = sim.net
        n = net.n
        klen = net.nkey

        popts, _keep = self._build_popts(
            sim, tol=tol, max_iter=max_iter, n_init=n_init, nsamp=nsamp, record=record,
            jacobian=jacobian, max_transient=max_transient, nper=nper, symmetry=symmetry,
            origin=origin, x0=x0, key0=key0, gv0=gv0, pending0=pending0, suppress0=suppress0,
            orbit=orbit, route=route, left=left,
        )
        res_h = c_voidp()
        x0_out = np.empty(n, dtype=np.float64)
        key_out = np.empty(klen, dtype=np.int32)
        info_json = ctypes.c_char_p()

        rc = self.lib.pwl_engine_steady_state(
            self.handle, ctypes.byref(popts),
            ctypes.byref(res_h),
            x0_out.ctypes.data_as(c_dptr) if n else c_dptr(),
            key_out.ctypes.data_as(c_i32p) if klen else c_i32p(),
            ctypes.byref(info_json),
        )
        self.sync_stats(sim)
        if rc != Status.OK:
            _raise_cpp_error(self.lib, self.handle, rc)

        info = json.loads(info_json.value.decode('utf-8')) if info_json.value else {}
        if 'conserved' in info:
            info['conserved'] = [(str(k), float(v)) for k, v in info['conserved']]
        _floquet_sides(info)
        search = info.get('orbit_search')
        if search is not None:
            # periodic.solve_driven_orbit info['orbit_search'] (route / orbit as asked)
            search = dict(route=route, orbit=orbit, **search)
            for L in search['left']:
                L['x0'] = np.asarray(L['x0'], dtype=np.float64)
            info['orbit_search'] = search
        states = [self._run_state(sim, info.pop(name)) for name in ('start_state', 'end_state') if name in info]
        warns = self._postprocess_info(info)
        self._emit_warnings(warns)

        if verbose:
            for it_i, (r_, e_, m_) in enumerate(zip(info.get('history', ()),
                                                     info.get('error_history', ()),
                                                     info.get('modes', ()))):
                print('  %-6s %3d  residual %.3e  error %.3e  configs %d'
                      % (m_, it_i, r_, e_, info.get('configs', 0)))

        if not record:
            return x0_out, tuple(int(v) for v in key_out), info

        res = CppResult(sim, self.lib, res_h.value, kind='steady_state', info=info)
        # periodic.py: res.key_start = the configuration at the start of the shooting interval before the
        # edges at the origin (key returned by the solver); key0 of the record is the key after them
        res.key_start = tuple(int(v) for v in key_out)
        res.start_state, res.end_state = states
        return res

    def steady_state_autonomous(self, sim, section, x0=None, gv0=None, t_max=None, tol=1e-9,
                                max_iter=40, n_init=5, nsamp=1000, record=True, verbose=False,
                                pending0=None, key0=None, suppress0=None, max_transient=3000, nper=1,
                                orbit='stable'):
        self.sync(sim)
        net = sim.net
        n = net.n
        klen = net.nkey

        sec_idx = self._trigger_index(sim, section)
        popts, _keep = self._build_popts(
            sim, tol=tol, max_iter=max_iter, n_init=n_init, nsamp=nsamp, record=record,
            jacobian='exact', max_transient=max_transient, nper=nper, symmetry=False,
            origin=0.0, x0=x0, key0=key0, gv0=gv0, pending0=pending0, suppress0=suppress0,
            t_max=t_max, orbit=orbit,
        )
        res_h = c_voidp()
        x0_out = np.empty(n, dtype=np.float64)
        key_out = np.empty(klen, dtype=np.int32)
        Tp_out = ctypes.c_double()
        info_json = ctypes.c_char_p()

        rc = self.lib.pwl_engine_steady_state_autonomous(
            self.handle, sec_idx, section.encode('utf-8'), ctypes.byref(popts),
            ctypes.byref(res_h),
            x0_out.ctypes.data_as(c_dptr) if n else c_dptr(),
            key_out.ctypes.data_as(c_i32p) if klen else c_i32p(),
            ctypes.byref(Tp_out), ctypes.byref(info_json),
        )
        self.sync_stats(sim)
        if rc != Status.OK:
            _raise_cpp_error(self.lib, self.handle, rc)

        info = json.loads(info_json.value.decode('utf-8')) if info_json.value else {}
        if 'conserved' in info:
            info['conserved'] = [(str(k), float(v)) for k, v in info['conserved']]
        _floquet_sides(info)
        states = [self._run_state(sim, info.pop(name)) for name in ('start_state', 'end_state') if name in info]
        warns = self._postprocess_info(info)
        self._emit_warnings(warns)

        if verbose:
            for it_i, (r_, e_) in enumerate(zip(info.get('history', ()), info.get('error_history', ()))):
                print('  newton %2d residual %.3e  error %.3e  T = %.9g' % (it_i, r_, e_, float(Tp_out.value)))

        if not record:
            return x0_out, float(Tp_out.value), info

        res = CppResult(sim, self.lib, res_h.value, kind='autonomous', info=info)
        # periodic.py: res.key_start = the configuration at the start of the shooting interval before the
        # edges at the origin (key returned by the solver); key0 of the record is the key after them
        res.key_start = tuple(int(v) for v in key_out)
        res.start_state, res.end_state = states
        return res

