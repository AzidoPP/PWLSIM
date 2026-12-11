"""Thin ctypes interface to the C++20 pwlsim_core shared library."""
from __future__ import annotations

import ctypes
import glob
import os
import threading
import numpy as np

from .constants import INF

_KIND_TO_CODE = {
    'V': 0, 'I': 1, 'R': 2, 'C': 3, 'CQ': 4,
    'L': 5, 'SW': 6, 'D': 7, 'XF': 8, 'K': 9,
    'E': 0, 'G': 1,                       # controlled sources: voltage- / current-defined source branches
}
_XKIND_TO_CODE = {'C': 0, 'CQ': 1, 'L': 2, 'Dq': 3, 'B': 4, 'H': 5, 'G': 6}
_ABI = 7                                 # the core interface this binding is written for (pwl_abi_version)

c_dptr = ctypes.POINTER(ctypes.c_double)
c_i32p = ctypes.POINTER(ctypes.c_int32)
c_i64p = ctypes.POINTER(ctypes.c_int64)
c_u8p = ctypes.POINTER(ctypes.c_uint8)
c_voidp = ctypes.c_void_p


def _upload_generators(lib, handle, grp):
    """pwl_engine_set_generators from a waveforms.SourceGroup (None: no generators)"""
    if grp is None or not grp.entries:
        rc = lib.pwl_engine_set_generators(handle, 0, *([None] * 18))
        if rc != 0:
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
    if rc != 0:
        _raise_cpp_error(lib, handle, rc)


class PwlNetDesc(ctypes.Structure):
    _fields_ = [
        ('version', ctypes.c_int32),
        ('nn', ctypes.c_int32),
        ('nb', ctypes.c_int32),
        ('dim', ctypes.c_int32),
        ('n', ctypes.c_int32),
        ('m', ctypes.c_int32),
        ('ic', ctypes.c_int32),
        ('N', ctypes.c_int32),
        ('nsw', ctypes.c_int32),
        ('nd', ctypes.c_int32),
        ('ncq', ctypes.c_int32),
        ('n_out', ctypes.c_int32),
        ('num_kgroups', ctypes.c_int32),
        ('num_diag_elements', ctypes.c_int32),
        ('num_triggers', ctypes.c_int32),

        ('G0', c_dptr),
        ('Sx0', c_dptr),
        ('Su0', c_dptr),
        ('rowV0', c_u8p),
        ('colV', c_u8p),

        ('sw_rows', c_i32p),
        ('sw_tpl', c_dptr),
        ('sw_rhs', c_dptr),
        ('sw_rowV', c_u8p),
        ('sw_def', c_dptr),
        ('sw_gate', c_i32p),
        ('swl_vrow', c_i32p),
        ('swl_irow', c_i32p),

        ('d_tau', c_dptr),
        ('d_vf', c_dptr),
        ('d_ron', c_dptr),
        ('d_xq', c_i32p),
        ('d_ni', c_u8p),
        ('d_br', c_i32p),

        ('Dsel', c_dptr),
        ('Ddir', c_dptr),
        ('Ysel', c_dptr),
        ('Ydir', c_dptr),

        ('x_kind_code', c_i32p),
        ('x_param', c_dptr),
        ('x_cq_idx', c_i32p),
        ('x_lgroup', c_i32p),
        ('w_diag', c_dptr),
        ('L_min', ctypes.c_double),
        ('C_max', ctypes.c_double),
        ('x0_default', c_dptr),
        ('u0', c_dptr),
        ('u_is_V', c_u8p),
        ('u_is_I', c_u8p),

        ('cq_x', c_i32p),
        ('cq_rows', c_i32p),
        ('cq_pt_offsets', c_i32p),
        ('cq_v_flat', c_dptr),
        ('cq_q_flat', c_dptr),

        ('k_x_offsets', c_i32p),
        ('k_x_flat', c_i32p),
        ('k_lm_offsets', c_i32p),
        ('k_lm_flat', c_dptr),

        ('trig_coefs', c_dptr),
        ('trig_consts', c_dptr),
        ('trig_dirs', c_i32p),
        ('trig_gates', c_i32p),
        ('trig_values', c_i32p),
        ('trig_delays', c_dptr),

        ('diag_kind', c_i32p),
        ('diag_swl_idx', c_i32p),
        ('diag_br_idx', c_i32p),
        ('diag_val', c_dptr),
        ('diag_ron', c_dptr),
        ('diag_roff', c_dptr),
        ('diag_vf', c_dptr),
        ('diag_xf_offsets', c_i32p),
        ('diag_xf_flat', c_i32p),

        ('x_names_z', ctypes.c_char_p),
        ('x_el_names_z', ctypes.c_char_p),
        ('u_names_z', ctypes.c_char_p),
        ('out_names_z', ctypes.c_char_p),
        ('sw_names_z', ctypes.c_char_p),
        ('d_names_z', ctypes.c_char_p),
        ('gate_names_z', ctypes.c_char_p),
        ('cq_names_z', ctypes.c_char_p),
        ('k_names_z', ctypes.c_char_p),
        ('nodes_z', ctypes.c_char_p),
        ('row_owner_kind_z', ctypes.c_char_p),
        ('row_owner_name_z', ctypes.c_char_p),
        ('col_owner_kind_z', ctypes.c_char_p),
        ('col_owner_name_z', ctypes.c_char_p),
        ('diag_names_z', ctypes.c_char_p),
        ('diag_n1_z', ctypes.c_char_p),
        ('diag_n2_z', ctypes.c_char_p),
        ('trig_names_z', ctypes.c_char_p),

        ('reduce', ctypes.c_int32),
        ('h_base', ctypes.c_double),
        ('n_osc', ctypes.c_double),
        ('levels', ctypes.c_int32),
        ('chunk', ctypes.c_int32),
        ('chunk_max', ctypes.c_int32),
        ('cache_mb', ctypes.c_double),
        ('alg_mb', ctypes.c_double),
        ('use_blocks', ctypes.c_int32),
        ('lazy_powers', ctypes.c_int32),
    ]


class PwlRunOptions(ctypes.Structure):
    _fields_ = [
        ('reduce', ctypes.c_int32),
        ('hump', ctypes.c_int32),
        ('scan', ctypes.c_int32),
        ('start_fire', ctypes.c_int32),
        ('near_ideal', ctypes.c_int32),
        ('canonical_peaks', ctypes.c_int32),
        ('max_same', ctypes.c_int32),
        ('max_cascade', ctypes.c_int32),
        ('max_events', ctypes.c_int32),
        ('max_events_period', ctypes.c_int32),
        ('rec_steps_max', ctypes.c_int32),
        ('piece_steps_full', ctypes.c_int32),
        ('loop_jump_rtol', ctypes.c_double),
        ('bisect_rtol', ctypes.c_double),
        ('search_mode', ctypes.c_int32),
    ]


class PwlPeriodicOptions(ctypes.Structure):
    _fields_ = [
        ('tol', ctypes.c_double),
        ('max_iter', ctypes.c_int32),
        ('n_init', ctypes.c_int32),
        ('nsamp', ctypes.c_int32),
        ('record', ctypes.c_int32),
        ('lazy_recording', ctypes.c_int32),
        ('jacobian_exact', ctypes.c_int32),
        ('max_transient', ctypes.c_int32),
        ('nper', ctypes.c_int32),
        ('symmetry_mode', ctypes.c_int32),
        ('origin_mode', ctypes.c_int32),
        ('origin_s', ctypes.c_double),
        ('shooting_mode', ctypes.c_int32),
        ('diagnose_subharmonics', ctypes.c_int32),
        ('t_max', ctypes.c_double),
        ('has_x0', ctypes.c_int32),
        ('x0', c_dptr),
        ('has_key0', ctypes.c_int32),
        ('key0', c_i32p),
        ('key0_len', ctypes.c_int32),
        ('has_gv0', ctypes.c_int32),
        ('gv0', c_i32p),
        ('num_pending0', ctypes.c_int32),
        ('pend0_t', c_dptr),
        ('pend0_gate', c_i32p),
        ('pend0_val', c_i32p),
        ('num_suppress0', ctypes.c_int32),
        ('supp0_trig_idx', c_i32p),
        ('start_settled', ctypes.c_int32),     # Simulator.steady_start == 'settled'
        ('n_settle', ctypes.c_int32),          # Simulator.n_settle
        ('orbit_any', ctypes.c_int32),         # steady_state(orbit='any')
        ('route_evolve', ctypes.c_int32),      # steady_state(route='evolve')
    ]


def push_core_tunables(lib):
    """(compatibility) the C++ core's runtime module settings (constants.CORE_TUNABLES) from the values in force in the
    package now; raises when the core refuses them (not finite or negative)"""
    from . import constants as _k
    vals = np.array([float(getattr(_k, name)) for name in _k.CORE_TUNABLES], dtype=np.float64)
    rc = lib.pwl_set_tunables(vals.ctypes.data_as(c_dptr), int(vals.size))
    if rc != 0:
        raise ValueError('pwlsim: module settings not accepted by the C++ core (finite, >= 0 required): %s'
                         % dict(zip(_k.CORE_TUNABLES, vals.tolist())))


def core_tunables():
    """{name: value} the C++ core holds now (test hook)"""
    from . import constants as _k
    lib = get_lib()
    out = np.zeros(len(_k.CORE_TUNABLES))
    rc = lib.pwl_get_tunables(out.ctypes.data_as(c_dptr), int(out.size))
    if rc != 0:
        raise RuntimeError('pwl_get_tunables failed')
    return dict(zip(_k.CORE_TUNABLES, out.tolist()))


_LIB_LOCK = threading.Lock()
_LIB = None
_LOAD_ERROR = None


def _loaded_openblas_linux():
    """OpenBLAS objects already mapped into this process (numpy's first), from /proc/self/maps."""
    found = []
    try:
        with open('/proc/self/maps', encoding='utf-8', errors='replace') as f:
            for line in f:
                path = line.rstrip('\n').split(None, 5)[-1] if len(line.split()) >= 6 else ''
                base = os.path.basename(path).lower()
                if 'openblas' in base and '.so' in base and path not in found and os.path.isfile(path):
                    found.append(path)
    except OSError:
        pass
    found.sort(key=lambda p: (0 if 'numpy' in p else 1, p))
    return found


def _find_openblas_dll() -> str:
    """The OpenBLAS that NumPy loaded (BLAS + LAPACK, ILP64 '64_' symbols for the numpy 1.26 wheels): the core
    binds the same library, so there is one BLAS in the process (single thread through OPENBLAS_NUM_THREADS).
    PWLSIM_BLAS_LIB overrides the choice.  Windows: numpy.libs/*.dll; Linux: numpy.libs/*.so*, then any
    OpenBLAS already mapped into the process (a NumPy built against a system OpenBLAS), then scipy.libs."""
    override = os.environ.get('PWLSIM_BLAS_LIB')
    if override:
        return override
    np_dir = os.path.dirname(np.__file__)
    parent = os.path.dirname(np_dir)
    if os.name == 'nt':
        pats = (os.path.join(parent, 'numpy.libs', '*openblas*.dll'),
                os.path.join(np_dir, '**', '*openblas*.dll'),
                os.path.join(parent, 'scipy.libs', '*openblas*.dll'))
    else:
        pats = (os.path.join(parent, 'numpy.libs', '*openblas*.so*'),
                os.path.join(np_dir, '**', '*openblas*.so*'))
    for pat in pats:
        hits = sorted(glob.glob(pat, recursive=True))
        if hits:
            return hits[0]
    if os.name != 'nt':
        loaded = _loaded_openblas_linux()
        if loaded:
            return loaded[0]
        hits = sorted(glob.glob(os.path.join(parent, 'scipy.libs', '*openblas*.so*')))
        if hits:
            return hits[0]
    raise RuntimeError(f'Could not locate NumPy OpenBLAS library near {np_dir}')


def _dll_path() -> str:
    """pwlsim/_native/pwlsim_core.dll (Windows) or libpwlsim_core.so (Linux; pwlsim_core.so also accepted).
    PWLSIM_CORE_LIB overrides the location."""
    override = os.environ.get('PWLSIM_CORE_LIB')
    if override:
        return override
    native = os.path.join(os.path.dirname(__file__), '_native')
    if os.name == 'nt':
        return os.path.join(native, 'pwlsim_core.dll')
    for name in ('libpwlsim_core.so', 'pwlsim_core.so'):
        p = os.path.join(native, name)
        if os.path.isfile(p):
            return p
    return os.path.join(native, 'libpwlsim_core.so')


def cpp_available() -> bool:
    try:
        get_lib()
        return True
    except Exception:
        return False


_CORE_IDENTITY = {}


def core_identity() -> dict:
    """Identity of the loaded C++ core for provenance stamps: image file name, sha256 of the file (exact for any
    build, also from a dirty tree) and the build info the binary carries (pwl_build_info: compiler, options, hash of
    the compiled sources, arch); None entries when the library cannot be loaded."""
    try:
        lib = get_lib()
    except Exception:  # noqa: BLE001
        return {'image': None, 'sha256': None, 'build': None}
    path = lib._name
    st = os.stat(path)
    key = (path, st.st_size, st.st_mtime_ns)
    if key not in _CORE_IDENTITY:
        import hashlib
        import json
        with open(path, 'rb') as f:
            digest = hashlib.sha256(f.read()).hexdigest()
        build = None
        fn = getattr(lib, 'pwl_build_info', None)
        if fn is not None:
            fn.restype = ctypes.c_char_p
            build = json.loads(fn().decode('utf-8'))
        _CORE_IDENTITY[key] = {'image': os.path.basename(path), 'sha256': digest, 'build': build}
    return dict(_CORE_IDENTITY[key])


def get_lib():
    global _LIB, _LOAD_ERROR
    if _LIB is not None:
        return _LIB
    with _LIB_LOCK:
        if _LIB is not None:
            return _LIB
        path = _dll_path()
        if not os.path.isfile(path):
            raise FileNotFoundError(f'C++ core library not found: {path}')
        lib = ctypes.CDLL(path)
        # the version first: a library of another interface may lack functions the binding names
        lib.pwl_abi_version.restype = ctypes.c_int32
        if lib.pwl_abi_version() != _ABI:
            raise RuntimeError('C++ core library %s has interface version %d, this binding needs %d: rebuild it '
                               '(build.ps1 / build.sh)' % (path, lib.pwl_abi_version(), _ABI))
        for symbol in ('pwl_engine_create_with_conductance_tail', 'pwl_result_precise_durations',
                       'pwl_result_precise_start'):
            if not hasattr(lib, symbol):
                raise RuntimeError(f'C++ core library {path} lacks {symbol}: rebuild it (build.ps1 / build.sh)')
        _bind_signatures(lib)
        blas_path = _find_openblas_dll()
        rc = lib.pwl_init_blas(blas_path.encode('utf-8'))
        if rc != 0:
            msg = lib.pwl_last_error_message().decode('utf-8', errors='replace')
            raise RuntimeError(f'pwl_init_blas failed ({rc}): {msg}')
        _LIB = lib
        return _LIB


def _bind_signatures(lib) -> None:
    lib.pwl_abi_version.restype = ctypes.c_int32
    lib.pwl_last_error_message.restype = ctypes.c_char_p
    lib.pwl_init_blas.argtypes = [ctypes.c_char_p]
    lib.pwl_init_blas.restype = ctypes.c_int32
    lib.pwl_blas_is_ilp64.restype = ctypes.c_int32
    lib.pwl_blas_loaded_path.restype = ctypes.c_char_p
    lib.pwl_timers_enable.argtypes = [ctypes.c_int32]
    lib.pwl_timers_enable.restype = None
    lib.pwl_timers_reset.argtypes = []
    lib.pwl_timers_reset.restype = None
    lib.pwl_timers_json.argtypes = []
    lib.pwl_timers_json.restype = ctypes.c_char_p

    lib.pwl_engine_create.argtypes = [ctypes.POINTER(PwlNetDesc), c_voidp]
    lib.pwl_engine_create.restype = c_voidp
    lib.pwl_engine_create_with_conductance_tail.argtypes = [ctypes.POINTER(PwlNetDesc), c_voidp, c_dptr]
    lib.pwl_engine_create_with_conductance_tail.restype = c_voidp
    lib.pwl_engine_clone_shared.argtypes = [c_voidp]
    lib.pwl_engine_clone_shared.restype = c_voidp
    lib.pwl_engine_destroy.argtypes = [c_voidp]
    lib.pwl_engine_destroy.restype = None
    lib.pwl_engine_last_error.argtypes = [c_voidp]
    lib.pwl_engine_last_error.restype = ctypes.c_char_p
    lib.pwl_engine_last_status.argtypes = [c_voidp]
    lib.pwl_engine_last_status.restype = ctypes.c_int32
    lib.pwl_engine_g_fingerprint.argtypes = [c_voidp]
    lib.pwl_engine_g_fingerprint.restype = ctypes.c_uint64
    lib.pwl_engine_cache_stats.argtypes = [c_voidp, c_i64p, c_i64p, c_i64p, c_i64p, c_i64p]
    lib.pwl_engine_cache_stats.restype = ctypes.c_int32
    lib.pwl_engine_error_details_json.argtypes = [c_voidp]
    lib.pwl_engine_error_details_json.restype = ctypes.c_char_p
    lib.pwl_engine_clear_cache.argtypes = [c_voidp]
    lib.pwl_engine_clear_cache.restype = ctypes.c_int32
    lib.pwl_engine_trim_cache.argtypes = [c_voidp]
    lib.pwl_engine_trim_cache.restype = ctypes.c_int32
    lib.pwl_engine_cache_stats_json.argtypes = [c_voidp, ctypes.POINTER(ctypes.c_char_p)]
    lib.pwl_engine_cache_stats_json.restype = ctypes.c_int32
    lib.pwl_engine_update_cache_options.argtypes = [
        c_voidp, ctypes.c_int32, ctypes.c_double, ctypes.c_double,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_double, ctypes.c_double, ctypes.c_int32, ctypes.c_int32,
    ]
    lib.pwl_engine_update_cache_options.restype = ctypes.c_int32
    lib.pwl_engine_get_stats.argtypes = [c_voidp, c_i64p, c_dptr]
    lib.pwl_engine_get_stats.restype = ctypes.c_int32
    if hasattr(lib, 'pwl_engine_get_lcp_stats'):
        lib.pwl_engine_get_lcp_stats.argtypes = [c_voidp, c_i64p]
        lib.pwl_engine_get_lcp_stats.restype = ctypes.c_int32
        lib.pwl_engine_set_active_elements.argtypes = [c_voidp, ctypes.c_int32]
        lib.pwl_engine_set_active_elements.restype = ctypes.c_int32
    lib.pwl_engine_get_scales.argtypes = [c_voidp, c_dptr, c_dptr, c_dptr, c_i32p, c_i32p]
    lib.pwl_engine_get_scales.restype = ctypes.c_int32

    lib.pwl_test_lookup_config.argtypes = [
        c_voidp, c_i32p, ctypes.c_int32,
        c_i32p, c_dptr,
        c_dptr, c_dptr,
        c_i32p, c_dptr, c_dptr, c_dptr,
        c_i32p, c_dptr,
        c_dptr, c_i32p, c_dptr,
        c_dptr, c_dptr,
    ]
    lib.pwl_test_lookup_config.restype = ctypes.c_int32

    lib.pwl_engine_set_sources.argtypes = [c_voidp, c_dptr, ctypes.c_int32]
    lib.pwl_engine_set_sources.restype = ctypes.c_int32
    if hasattr(lib, 'pwl_engine_set_generators'):
        lib.pwl_engine_set_generators.argtypes = [
            c_voidp, ctypes.c_int32,
            c_i32p, c_i32p, c_i32p,
            c_dptr, c_dptr, c_dptr,
            c_i32p, c_i32p,
            c_i32p, c_i32p, c_i32p, c_dptr, c_dptr,
            c_i32p, c_dptr, c_i32p,
            c_dptr, c_dptr]
        lib.pwl_engine_set_generators.restype = ctypes.c_int32
    i32 = ctypes.c_int32
    lib.pwl_engine_set_conservation_graph.argtypes = [
        c_voidp, i32, ctypes.c_char_p,
        i32, c_i32p, c_i32p, c_i32p, c_i32p,
        i32, c_i32p, c_i32p, c_i32p, c_dptr,
        i32, c_i32p, c_i32p, c_i32p, c_i32p, c_i32p, c_i32p, c_dptr, ctypes.c_char_p]
    lib.pwl_engine_set_conservation_graph.restype = ctypes.c_int32
    lib.pwl_engine_set_held_registers.argtypes = [c_voidp, i32, c_i32p, ctypes.c_char_p]
    lib.pwl_engine_set_held_registers.restype = ctypes.c_int32
    if hasattr(lib, 'pwl_engine_set_mode_blocks'):
        lib.pwl_engine_set_mode_blocks.argtypes = [c_voidp, i32, c_i32p, c_dptr, ctypes.c_char_p]
        lib.pwl_engine_set_mode_blocks.restype = ctypes.c_int32
    if hasattr(lib, 'pwl_engine_set_discrete'):
        lib.pwl_engine_set_discrete.argtypes = [c_voidp, c_i32p, ctypes.c_int32, c_dptr, ctypes.c_int32]
        lib.pwl_engine_set_discrete.restype = ctypes.c_int32
    lib.pwl_engine_set_timing.argtypes = [
        c_voidp, ctypes.c_double, ctypes.c_double,
        c_i32p, ctypes.c_int32,
        c_dptr, c_i32p, c_i32p, ctypes.c_int32,
    ]
    lib.pwl_engine_set_timing.restype = ctypes.c_int32
    lib.pwl_engine_set_triggers.argtypes = [
        c_voidp, ctypes.c_int32,
        c_dptr, c_dptr, c_i32p, c_i32p, c_i32p, c_dptr, ctypes.c_char_p,
    ]
    lib.pwl_engine_set_triggers.restype = ctypes.c_int32
    lib.pwl_engine_set_run_options.argtypes = [c_voidp, ctypes.POINTER(PwlRunOptions)]
    lib.pwl_engine_set_run_options.restype = ctypes.c_int32
    lib.pwl_engine_run_raw.argtypes = [
        c_voidp, c_dptr, ctypes.c_double, ctypes.c_double,
        c_i32p, ctypes.c_int32, c_i32p, ctypes.c_int32,
        c_dptr, c_dptr, c_i32p, c_i32p,
        c_dptr, c_i64p, c_dptr, c_dptr, c_i32p, c_i32p,
    ]
    lib.pwl_engine_run_raw.restype = ctypes.c_int32

    c_voidpp = ctypes.POINTER(c_voidp)
    c_charpp = ctypes.POINTER(ctypes.c_char_p)
    lib.pwl_engine_run_raw_ex.argtypes = [
        c_voidp, c_dptr, ctypes.c_double, ctypes.c_double,
        c_i32p, ctypes.c_int32, c_i32p, ctypes.c_int32,
        c_dptr, c_i32p, c_i32p, ctypes.c_int32,
        c_i32p, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32,
        c_dptr, c_dptr, c_dptr,
        c_i32p, c_i32p,
        c_i32p, c_i32p,
        c_dptr, c_i64p, c_dptr,
        c_dptr, c_i32p,
        c_i32p, c_i32p,
        c_charpp,
    ]
    lib.pwl_engine_run_raw_ex.restype = ctypes.c_int32

    # Layer 4 Recorded Transient & SimResult API
    lib.pwl_engine_run_recorded.argtypes = [
        c_voidp, c_dptr, ctypes.c_double, ctypes.c_double,
        c_i32p, ctypes.c_int32, c_i32p, c_i32p, ctypes.c_int32,
        c_dptr, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_char_p, c_voidpp, c_i64p, c_dptr, c_charpp,
    ]
    lib.pwl_engine_run_recorded.restype = ctypes.c_int32
    lib.pwl_engine_run_recorded_ex.argtypes = [
        c_voidp, c_dptr, ctypes.c_double, ctypes.c_double,
        c_i32p, ctypes.c_int32, c_i32p, c_i32p, ctypes.c_int32,
        c_dptr, c_i32p, c_i32p, ctypes.c_int32,
        c_i32p, ctypes.c_int32,
        c_dptr, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_char_p, c_voidpp, c_i64p, c_dptr, c_charpp,
    ]
    lib.pwl_engine_run_recorded_ex.restype = ctypes.c_int32

    lib.pwl_result_destroy.argtypes = [c_voidp]
    lib.pwl_result_destroy.restype = None
    lib.pwl_result_last_error.argtypes = [c_voidp]
    lib.pwl_result_last_error.restype = ctypes.c_char_p

    lib.pwl_result_meta.argtypes = [
        c_voidp, c_dptr, c_dptr, c_dptr, c_dptr, c_i32p, c_i32p, c_i32p, c_i32p,
    ]
    lib.pwl_result_meta.restype = ctypes.c_int32

    lib.pwl_result_states.argtypes = [
        c_voidp, c_dptr, c_dptr, c_dptr, c_i32p, c_i32p, c_i32p, c_i32p,
    ]
    lib.pwl_result_states.restype = ctypes.c_int32

    for fn_name in (
        'pwl_result_integral', 'pwl_result_avg', 'pwl_result_integral_sq',
        'pwl_result_mean_square', 'pwl_result_rms',
    ):
        fn = getattr(lib, fn_name)
        fn.argtypes = [c_voidp, c_dptr, ctypes.c_double, c_dptr]
        fn.restype = ctypes.c_int32

    lib.pwl_result_integral_prod.argtypes = [
        c_voidp, c_dptr, ctypes.c_double, c_dptr, ctypes.c_double, c_dptr,
    ]
    lib.pwl_result_integral_prod.restype = ctypes.c_int32

    lib.pwl_result_energy_element.argtypes = [c_voidp, ctypes.c_char_p, c_dptr]
    lib.pwl_result_energy_element.restype = ctypes.c_int32
    lib.pwl_result_power_element.argtypes = [c_voidp, ctypes.c_char_p, c_dptr]
    lib.pwl_result_power_element.restype = ctypes.c_int32
    lib.pwl_result_stored_energy.argtypes = [c_voidp, c_dptr, ctypes.c_int32, c_dptr]
    lib.pwl_result_stored_energy.restype = ctypes.c_int32

    lib.pwl_result_totals.argtypes = [c_voidp, c_dptr, c_dptr, c_dptr]
    lib.pwl_result_totals.restype = ctypes.c_int32
    lib.pwl_result_losses.argtypes = [c_voidp, c_dptr]
    lib.pwl_result_losses.restype = ctypes.c_int32
    lib.pwl_result_balance.argtypes = [c_voidp, c_dptr]
    lib.pwl_result_balance.restype = ctypes.c_int32

    lib.pwl_result_wave_len.argtypes = [c_voidp, ctypes.c_int32, c_i32p]
    lib.pwl_result_wave_len.restype = ctypes.c_int32
    lib.pwl_result_wave.argtypes = [c_voidp, c_dptr, ctypes.c_double, ctypes.c_int32, c_dptr, c_dptr, c_i32p]
    lib.pwl_result_wave.restype = ctypes.c_int32
    lib.pwl_result_integral_wave.argtypes = [c_voidp, c_dptr, ctypes.c_double, c_dptr, c_dptr, c_i32p]
    lib.pwl_result_integral_wave.restype = ctypes.c_int32
    lib.pwl_result_value.argtypes = [c_voidp, c_dptr, ctypes.c_double, ctypes.c_double, c_dptr]
    lib.pwl_result_value.restype = ctypes.c_int32

    lib.pwl_result_peak.argtypes = [
        c_voidp, c_dptr, ctypes.c_double,
        c_dptr, c_dptr, c_i32p, c_dptr, c_i32p, c_dptr,
    ]
    lib.pwl_result_peak.restype = ctypes.c_int32
    lib.pwl_result_peak_ex.argtypes = [
        c_voidp, c_dptr, ctypes.c_double, ctypes.c_int32, ctypes.c_int32,
        c_dptr, c_dptr, c_i32p, c_dptr, c_i32p, c_dptr,
    ]
    lib.pwl_result_peak_ex.restype = ctypes.c_int32
    lib.pwl_result_get_extras.argtypes = [c_voidp]
    lib.pwl_result_get_extras.restype = ctypes.c_int32
    lib.pwl_engine_set_extras.argtypes = [c_voidp, ctypes.c_int32]
    lib.pwl_engine_set_extras.restype = ctypes.c_int32
    lib.pwl_set_tunables.argtypes = [c_dptr, ctypes.c_int32]
    lib.pwl_set_tunables.restype = ctypes.c_int32
    lib.pwl_get_tunables.argtypes = [c_dptr, ctypes.c_int32]
    lib.pwl_get_tunables.restype = ctypes.c_int32

    lib.pwl_result_fourier.argtypes = [
        c_voidp, c_dptr, ctypes.c_double, ctypes.c_int32, ctypes.c_double, ctypes.c_int32,
        c_dptr, c_i32p, c_i32p, c_i32p, c_dptr, c_dptr, c_i32p, c_dptr,
    ]
    lib.pwl_result_fourier.restype = ctypes.c_int32

    lib.pwl_result_audit.argtypes = [
        c_voidp, ctypes.c_double, c_i32p, c_dptr,
        c_dptr, c_i32p, c_i32p, c_dptr,
        c_dptr, c_i32p, c_i32p, c_dptr,
        c_dptr, c_i32p,
    ]
    lib.pwl_result_audit.restype = ctypes.c_int32

    lib.pwl_result_split.argtypes = [c_voidp, ctypes.c_char_p, c_dptr, c_dptr]
    lib.pwl_result_split.restype = ctypes.c_int32

    lib.pwl_result_sample_grid.argtypes = [c_voidp, c_dptr, c_dptr]
    lib.pwl_result_sample_grid.restype = ctypes.c_int32
    lib.pwl_result_precise_start.argtypes = [c_voidp, ctypes.c_int32, c_dptr, c_i32p]
    lib.pwl_result_precise_start.restype = ctypes.c_int32
    lib.pwl_result_precise_durations.argtypes = [c_voidp, c_dptr]
    lib.pwl_result_precise_durations.restype = ctypes.c_int32
    lib.pwl_result_pieces_meta.argtypes = [c_voidp, c_i32p, c_dptr, c_dptr, c_dptr, c_dptr]
    lib.pwl_result_pieces_meta.restype = ctypes.c_int32
    lib.pwl_result_piece_states.argtypes = [c_voidp, ctypes.c_int32, ctypes.c_int32, c_dptr, c_dptr, c_i32p]
    lib.pwl_result_piece_states.restype = ctypes.c_int32
    lib.pwl_result_piece_keys.argtypes = [c_voidp, c_i32p]
    lib.pwl_result_piece_keys.restype = ctypes.c_int32
    lib.pwl_result_sample_meta.argtypes = [c_voidp, c_i32p, c_i32p, c_i32p, c_i32p]
    lib.pwl_result_sample_meta.restype = ctypes.c_int32
    lib.pwl_result_sample_grid_ex.argtypes = [c_voidp, c_dptr, c_dptr, c_dptr]
    lib.pwl_result_sample_grid_ex.restype = ctypes.c_int32
    lib.pwl_result_events_data.argtypes = [
        c_voidp, c_dptr, c_i32p, c_i32p, c_dptr, c_dptr, c_dptr, c_dptr, c_dptr, c_dptr, c_charpp,
    ]
    lib.pwl_result_events_data.restype = ctypes.c_int32

    # Layer 5 Periodic Shooting & Symmetry API
    lib.pwl_engine_set_symmetry.argtypes = [
        c_voidp, c_dptr, c_i32p, c_i32p, c_i32p, c_i32p, c_i32p,
    ]
    lib.pwl_engine_set_symmetry.restype = ctypes.c_int32
    lib.pwl_engine_set_symmetry_flips.argtypes = [c_voidp, c_i32p]
    lib.pwl_engine_set_symmetry_flips.restype = ctypes.c_int32
    lib.pwl_engine_clear_symmetry.argtypes = [c_voidp]
    lib.pwl_engine_clear_symmetry.restype = ctypes.c_int32
    lib.pwl_engine_check_symmetry_trajectory.argtypes = [
        c_voidp, c_dptr, ctypes.c_int32, c_dptr, c_charpp,
    ]
    lib.pwl_engine_check_symmetry_trajectory.restype = ctypes.c_int32
    lib.pwl_engine_period_map.argtypes = [
        c_voidp, c_dptr, c_i32p, ctypes.c_int32, ctypes.c_int32,
        c_dptr, c_dptr, c_i32p, c_i32p, c_i32p, c_dptr, c_i64p, c_dptr, c_i32p, c_charpp,
    ]
    lib.pwl_engine_period_map.restype = ctypes.c_int32
    lib.pwl_engine_steady_state.argtypes = [
        c_voidp, ctypes.POINTER(PwlPeriodicOptions), c_voidpp, c_dptr, c_i32p, c_charpp,
    ]
    lib.pwl_engine_steady_state.restype = ctypes.c_int32
    lib.pwl_engine_steady_state_autonomous.argtypes = [
        c_voidp, ctypes.c_int32, ctypes.c_char_p, ctypes.POINTER(PwlPeriodicOptions),
        c_voidpp, c_dptr, c_i32p, c_dptr, c_charpp,
    ]
    lib.pwl_engine_steady_state_autonomous.restype = ctypes.c_int32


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
    if rc != 0:
        raise RuntimeError('pwl_engine_set_conservation_graph failed (%d)' % rc)
    regs = g['registers']
    rc = lib.pwl_engine_set_held_registers(handle, len(regs), i32([x for _, x in regs]),
                                           ctypes.c_char_p(_pack_zstrings([lab for lab, _ in regs])))
    if rc != 0:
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
    if rc != 0:
        _raise_cpp_error(lib, handle, rc)


def pack_net_desc(net, triggers=(), *, reduce=True, h_base=1e-6, n_osc=16.0,
                  levels=4, chunk=64, chunk_max=512, cache_mb=256.0,
                  alg_mb=128.0, use_blocks=True, lazy_powers=False):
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
    desc.u_names_z = zbuf(net.u_names)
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
    desc.use_blocks = 1 if use_blocks else 0
    desc.lazy_powers = 1 if lazy_powers else 0

    return desc, keep


# ============================================================================
# Global Backend Selector & Error Translator
# ============================================================================
_BACKEND = None


def cpp_timers(enable=None, reset=False):
    """Section timers of the C++ core: {name: (calls, seconds)}.  enable=True/False switches them (also
    PWLSIM_CPP_TIMERS=1 in the environment before the library loads); reset=True zeroes them first."""
    import json
    lib = get_lib()
    if enable is not None:
        lib.pwl_timers_enable(1 if enable else 0)
    if reset:
        lib.pwl_timers_reset()
    d = json.loads(lib.pwl_timers_json().decode('utf-8'))
    return {k: (int(v[0]), v[1] * 1e-9) for k, v in d['sections'].items()}


def get_backend() -> str:
    """Return active global backend preference ('auto', 'cpp', or 'python'): set_backend(), else PWLSIM_BACKEND,
    else PWLX_NATIVE=1 as the documented alias of the C++ backend (the compiled path), else 'auto'."""
    if _BACKEND is not None:
        return _BACKEND
    env = (os.environ.get('PWLSIM_BACKEND') or '').strip().lower()
    if not env:
        env = 'cpp' if (os.environ.get('PWLX_NATIVE') or '').strip() == '1' else "auto"
    return env if env in ('auto', 'cpp', 'python') else 'auto'


def set_backend(name: str) -> str:
    """Set global backend preference ('auto', 'cpp', or 'python') for subsequent/active calls."""
    global _BACKEND
    nm = str(name).strip().lower()
    if nm not in ('auto', 'cpp', 'python'):
        raise ValueError(f"Unknown pwlsim backend {name!r}; expected 'auto', 'cpp', or 'python'")
    _BACKEND = nm
    return _BACKEND


def resolve_backend(backend: str | None = None) -> str:
    """Resolve effective backend name ('cpp' or 'python')."""
    mode = get_backend() if backend is None else str(backend).strip().lower()
    if mode not in ('auto', 'cpp', 'python'):
        raise ValueError(f"Unknown pwlsim backend {mode!r}; expected 'auto', 'cpp', or 'python'")
    if mode == 'python':
        return 'python'
    if mode == 'cpp':
        if not cpp_available():
            raise RuntimeError('pwlsim C++ backend requested, but pwlsim_core failed to load')
        return 'cpp'
    return 'cpp' if cpp_available() else 'python'


def _unpickle_none():
    return None


def _decode_structures(raw_list):
    out = []
    for item in raw_list:
        pend = tuple((str(g), int(v)) for g, v in item.get('pending', ()))
        supp = tuple(str(s) for s in item.get('suppress', ()))
        gates = {str(k): int(v) for k, v in item.get('gates', {}).items()}
        out.append(dict(gates=gates, pending=pend, suppress=supp))
    return out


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
    import json
    from .errors import (
        ChatteringError, ConsistencyError, ConvergenceError, EventDensityError,
        InputError, PWLError, SingularConfigError, StructureError, SymmetryError,
    )

    raw_json = lib.pwl_engine_error_details_json(eng)
    data = {}
    if raw_json:
        try:
            data = json.loads(raw_json.decode('utf-8', errors='replace'))
        except Exception:
            data = {}
    msg = data.get('message') or lib.pwl_engine_last_error(eng).decode('utf-8', errors='replace')
    status = int(data.get('status', rc))

    if status == 2:
        raise SingularConfigError(msg)
    if status == 3:
        raise ChatteringError(msg)
    if status == 4:
        err = EventDensityError(msg)
        top = [((str(t[0]), str(t[1])), int(t[2])) for t in data.get('top', ())]
        err.record_counts(int(data.get('ev_count', 0)),
                          float(data.get('periods', 0.0)),
                          int(data.get('ev_limit', 0)),
                          top)
        raise err
    if status == 5:
        raise InputError(msg)
    if status == 6:
        unstable = data.get('unstable')
        if unstable is not None:
            from .errors import UnstableOrbitError
            err = UnstableOrbitError(msg)
            for u in unstable:
                u['x0'] = np.asarray(u['x0'], dtype=np.float64)
            err.unstable = list(unstable)
            err.periods = int(data.get('periods', 0))
            err.attractor = data.get('attractor')
        else:
            err = ConvergenceError(msg)
        err.engine_errors = int(data.get('engine_errors', 0))
        err.last_engine_error = data.get('last_engine_error')
        err.subharmonic = data.get('subharmonic')
        retry_err = data.get('n_init_retry_error')
        if retry_err:
            err.n_init_retry_error = str(retry_err)
        raise err
    if status == 7:
        structs = _decode_structures(data.get('structures', ()))
        err = StructureError(msg, structs, data.get('cycle'))
        err.subharmonic = data.get('subharmonic')
        raise err
    if status == 8:
        raise SymmetryError(msg)
    if status == 11:
        from .errors import NonUniqueConfigError
        key = data.get('key')
        raise NonUniqueConfigError(msg, data.get('diodes', ()), tuple(int(v) for v in key) if key else None,
                                   data.get('idx', ()))
    if status == 9:
        key = data.get('key')
        raise ConsistencyError(msg,
                               data.get('diodes', ()),
                               tuple(int(v) for v in key) if key else None,
                               data.get('idx', ()))
    raise PWLError(msg)


def _restore_pickled_result(state_dict, observations, replay, diode_audit):
    from .result import Result
    obj = Result.__new__(Result)
    obj.observations = observations
    obj.replay = replay
    obj.diode_audit = diode_audit
    obj.__dict__.update(state_dict)
    return obj


# ============================================================================
# Lazy High-Speed CppResult Subclass of Result
# ============================================================================
def _make_cpp_result_cls():
    import json
    import weakref
    from .errors import PWLError
    from .kernels import balanced_flow
    from .record import RecordedCircuit, _FactoredPiece, _RecordedPeriod
    from .result import _ENGINE_FOURIER_SOLVE, Result

    _REAL_DICT = Result.__dict__['__dict__']      # the instance-dict slot descriptor of Result

    class _CppSlidingPiece(_FactoredPiece):
        """a sliding segment of a C++ record: its states come from the segment's flow in the C++ record (the
        configuration entry is the segment's first configuration, for the piece's metadata only)"""
        sliding = True

        def bind(self, result, index):
            self._res = weakref.ref(result)
            self._index = int(index)

        def state(self, tau):
            res = self._res()
            N = len(self.za)
            out = np.empty(N, dtype=np.float64)
            taus = np.array([float(tau)], dtype=np.float64)
            rc = res._lib.pwl_result_piece_states(res._handle, self._index, 1, taus.ctypes.data_as(c_dptr),
                                                  out.ctypes.data_as(c_dptr), c_i32p())
            if rc != 0:
                res._raise_res(rc)
            return out

    class CppResult(Result):
        """High-speed C++-backed Result preserving full API and lazy Python fallback compatibility.

        Bridge state lives in slots, so vars(result) holds the same public record as the Python Result
        (harness snapshots and other code that walks the instance dict see no ctypes objects)."""

        __slots__ = ('_lib', '_handle', '_finalizer', '_n_pieces', '_n_samples', '_n_events',
                     '_total_sample_rows', '_gv_end_raw', '_el_set', '_loss_names', '_coef_cache',
                     '_py_cache')
        _stamp_backend = 'cpp'

        def __init__(self, sim, lib, handle, kind='transient', info=None, lazy=False):
            self.sim = sim
            # the Python configuration-cache generation of the recorded circuit: pieces / configurations
            # materialized later (r.pieces, r._algs) must describe the circuit as recorded, not the simulator
            # after later parameter edits (the Python Result captures them at record time)
            self._py_cache = sim._cache
            self._lib = lib
            self._handle = handle
            self._finalizer = weakref.finalize(self, lib.pwl_result_destroy, handle)
            self.net = sim.net
            self.observations = sim.compiled.observations
            self.kind = kind
            self.info = info or {}
            self.diode_audit = sim.recorded_audit_settings()

            t0 = ctypes.c_double()
            t1 = ctypes.c_double()
            sp = ctypes.c_double()
            T = ctypes.c_double()
            np_c = ctypes.c_int32()
            nsm_c = ctypes.c_int32()
            nev_c = ctypes.c_int32()
            nsr_c = ctypes.c_int32()
            rc = lib.pwl_result_meta(
                handle, ctypes.byref(t0), ctypes.byref(t1), ctypes.byref(sp), ctypes.byref(T),
                ctypes.byref(np_c), ctypes.byref(nsm_c), ctypes.byref(nev_c), ctypes.byref(nsr_c),
            )
            if rc != 0:
                raise PWLError(lib.pwl_result_last_error(handle).decode('utf-8', errors='replace'))

            self.t0 = float(t0.value)
            self.t1 = float(t1.value)
            self.span = float(sp.value)
            self.T = float(T.value)
            self._n_pieces = int(np_c.value)
            self._n_samples = int(nsm_c.value)
            self._n_events = int(nev_c.value)
            self._total_sample_rows = int(nsr_c.value)

            n = sim.net.n
            m = sim.net.m
            klen = sim.net.nkey
            ngates = len(sim.net.gate_names)

            x0_arr = np.empty(n, dtype=np.float64)
            x1_arr = np.empty(n, dtype=np.float64)
            u_arr = np.empty(m, dtype=np.float64)
            k0_arr = np.empty(klen, dtype=np.int32)
            k1_arr = np.empty(klen, dtype=np.int32)
            gv0_arr = np.empty(ngates, dtype=np.int32)
            gve_arr = np.empty(ngates, dtype=np.int32)
            rc = lib.pwl_result_states(
                handle,
                x0_arr.ctypes.data_as(c_dptr) if n else c_dptr(),
                x1_arr.ctypes.data_as(c_dptr) if n else c_dptr(),
                u_arr.ctypes.data_as(c_dptr) if m else c_dptr(),
                k0_arr.ctypes.data_as(c_i32p) if klen else c_i32p(),
                k1_arr.ctypes.data_as(c_i32p) if klen else c_i32p(),
                gv0_arr.ctypes.data_as(c_i32p) if ngates else c_i32p(),
                gve_arr.ctypes.data_as(c_i32p) if ngates else c_i32p(),
            )
            if rc != 0:
                raise PWLError(lib.pwl_result_last_error(handle).decode('utf-8', errors='replace'))

            self.x0 = x0_arr
            self.x1 = x1_arr
            self.u = u_arr
            self.key0 = tuple(int(v) for v in k0_arr)
            self.key1 = tuple(int(v) for v in k1_arr)
            if kind != 'transient':
                # periodic results carry key_start / final_key (periodic.py); a transient gets final_key
                # from CppEngine.transient, as the Python transient does
                self.key_start = self.key0
                self.final_key = self.key1
            self.gv0 = gv0_arr.astype(np.int8, copy=False)
            self._gv_end_raw = gve_arr.astype(np.int8, copy=False)
            self.el_names = [e.name for e in sim.ckt.elements if e.kind != 'K']
            self._el_set = frozenset(self.el_names)
            self._loss_names = [e.name for e in sim.ckt.elements if e.kind in ('R', 'SW', 'D')]
            self._coef_cache = {}
            fl = int(lib.pwl_result_get_extras(handle))
            if fl != 7:
                self.extras = {'exact_peaks': bool(fl & 1), 'refine_moments': bool(fl & 2),
                               'refine_samples': bool(fl & 4)}

        @property
        def __dict__(self):
            """The instance dict, completed by the output totals (_I1, _I2, _vi) on access.  The Python Result
            computes them when it is built; here they are computed only on request (the C++ queries compute the
            rows they need), so code that walks vars(result) -- snapshots, harnesses -- still sees the same record.
            Attribute access does not go through this property."""
            d = _REAL_DICT.__get__(self)
            if not ('_I1' in d and '_I2' in d and '_vi' in d):
                self._ensure_totals()
            return d

        def _raise_res(self, rc: int) -> None:
            msg = self._lib.pwl_result_last_error(self._handle).decode('utf-8', errors='replace')
            raise PWLError(msg)

        def _coef_arr(self, expr):
            if isinstance(expr, str):
                hit = self._coef_cache.get(expr)
                if hit is not None:
                    return hit
                c, c0 = self._coef(expr)
                ca = np.ascontiguousarray(c, dtype=np.float64)
                pair = (ca, float(c0))
                self._coef_cache[expr] = pair
                return pair
            c, c0 = self._coef(expr)
            return np.ascontiguousarray(c, dtype=np.float64), float(c0)

        def _scalar_query(self, fn, expr) -> float:
            ca, c0 = self._coef_arr(expr)
            val = ctypes.c_double()
            rc = fn(self._handle, ca.ctypes.data_as(c_dptr) if ca.size else c_dptr(), c0, ctypes.byref(val))
            if rc != 0:
                self._raise_res(rc)
            return float(val.value)

        def integral(self, expr):
            return self._scalar_query(self._lib.pwl_result_integral, expr)

        def avg(self, expr):
            return self._scalar_query(self._lib.pwl_result_avg, expr)

        def integral_sq(self, expr):
            return self._scalar_query(self._lib.pwl_result_integral_sq, expr)

        def mean_square(self, expr):
            return self._scalar_query(self._lib.pwl_result_mean_square, expr)

        def rms(self, expr):
            return self._scalar_query(self._lib.pwl_result_rms, expr)

        def integral_prod(self, ea, eb):
            ca, a0 = self._coef_arr(ea)
            cb, b0 = self._coef_arr(eb)
            val = ctypes.c_double()
            rc = self._lib.pwl_result_integral_prod(
                self._handle,
                ca.ctypes.data_as(c_dptr) if ca.size else c_dptr(), a0,
                cb.ctypes.data_as(c_dptr) if cb.size else c_dptr(), b0,
                ctypes.byref(val),
            )
            if rc != 0:
                self._raise_res(rc)
            return float(val.value)

        def energy(self, name):
            if name not in self._el_set:
                raise KeyError(name)
            val = ctypes.c_double()
            rc = self._lib.pwl_result_energy_element(self._handle, name.encode('utf-8'), ctypes.byref(val))
            if rc != 0:
                self._raise_res(rc)
            return float(val.value)

        def power(self, name):
            if name not in self._el_set:
                raise KeyError(name)
            val = ctypes.c_double()
            rc = self._lib.pwl_result_power_element(self._handle, name.encode('utf-8'), ctypes.byref(val))
            if rc != 0:
                self._raise_res(rc)
            return float(val.value)

        def stored_energy(self, z=None, which='end'):
            val = ctypes.c_double()
            if z is None:
                zptr = c_dptr()
            else:
                zarr = np.ascontiguousarray(z, dtype=np.float64)
                zptr = zarr.ctypes.data_as(c_dptr) if zarr.size else c_dptr()
            rc = self._lib.pwl_result_stored_energy(
                self._handle, zptr, 1 if which == 'end' else 0, ctypes.byref(val),
            )
            if rc != 0:
                self._raise_res(rc)
            return float(val.value)

        def losses(self):
            nl = len(self._loss_names)
            if nl == 0:
                return {}
            arr = np.empty(nl, dtype=np.float64)
            rc = self._lib.pwl_result_losses(self._handle, arr.ctypes.data_as(c_dptr))
            if rc != 0:
                self._raise_res(rc)
            return dict(zip(self._loss_names, arr.tolist()))

        def balance(self):
            b9 = np.empty(9, dtype=np.float64)
            rc = self._lib.pwl_result_balance(self._handle, b9.ctypes.data_as(c_dptr))
            if rc != 0:
                self._raise_res(rc)
            return dict(
                P_in=float(b9[0]),
                P_sink=float(b9[1]),
                P_diss=float(b9[2]),
                P_store=float(b9[3]),
                P_store_elements=float(b9[4]),
                residual=float(b9[5]),
                rel=float(b9[6]),
                tellegen=float(b9[7]),
                storage_check=float(b9[8]),
            )

        def wave(self, expr, events=True):
            ca, c0 = self._coef_arr(expr)
            wlen = ctypes.c_int32()
            rc = self._lib.pwl_result_wave_len(self._handle, 1 if events else 0, ctypes.byref(wlen))
            if rc != 0:
                self._raise_res(rc)
            npts = int(wlen.value)
            if npts == 0:
                return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
            t_out = np.empty(npts, dtype=np.float64)
            y_out = np.empty(npts, dtype=np.float64)
            olen = ctypes.c_int32()
            rc = self._lib.pwl_result_wave(
                self._handle, ca.ctypes.data_as(c_dptr) if ca.size else c_dptr(), c0,
                1 if events else 0,
                t_out.ctypes.data_as(c_dptr), y_out.ctypes.data_as(c_dptr), ctypes.byref(olen),
            )
            if rc != 0:
                self._raise_res(rc)
            k = int(olen.value)
            return t_out[:k], y_out[:k]

        def integral_wave(self, expr):
            ca, c0 = self._coef_arr(expr)
            wlen = ctypes.c_int32()
            rc = self._lib.pwl_result_wave_len(self._handle, 0, ctypes.byref(wlen))
            if rc != 0:
                self._raise_res(rc)
            npts = int(wlen.value)
            if npts == 0:
                return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
            t_out = np.empty(npts, dtype=np.float64)
            y_out = np.empty(npts, dtype=np.float64)
            olen = ctypes.c_int32()
            rc = self._lib.pwl_result_integral_wave(
                self._handle, ca.ctypes.data_as(c_dptr) if ca.size else c_dptr(), c0,
                t_out.ctypes.data_as(c_dptr), y_out.ctypes.data_as(c_dptr), ctypes.byref(olen),
            )
            if rc != 0:
                self._raise_res(rc)
            k = int(olen.value)
            return t_out[:k], y_out[:k]

        def value(self, expr, which='start'):
            if which not in ('start', 'end'):
                from . import validate as _V
                _V.refuse('Result.value', 'which', which, "must be 'start' or 'end'")
            ca, c0 = self._coef_arr(expr)
            val = ctypes.c_double()
            tq = self.t0 if which == 'start' else self.t1
            rc = self._lib.pwl_result_value(
                self._handle, ca.ctypes.data_as(c_dptr) if ca.size else c_dptr(), c0, float(tq),
                ctypes.byref(val),
            )
            if rc != 0:
                self._raise_res(rc)
            return float(val.value)

        def peak(self, expr, ncand=3, exact=None):
            ca, c0 = self._coef_arr(expr)
            mn, mx = ctypes.c_double(), ctypes.c_double()
            hmn, hmx = ctypes.c_int32(), ctypes.c_int32()
            tmn, tmx = ctypes.c_double(), ctypes.c_double()
            rc = self._lib.pwl_result_peak_ex(
                self._handle, ca.ctypes.data_as(c_dptr) if ca.size else c_dptr(), c0,
                -1 if exact is None else (1 if exact else 0), int(ncand),
                ctypes.byref(mn), ctypes.byref(mx),
                ctypes.byref(hmn), ctypes.byref(tmn),
                ctypes.byref(hmx), ctypes.byref(tmx),
            )
            if rc != 0:
                self._raise_res(rc)
            return {
                'min': float(mn.value),
                'max': float(mx.value),
                't_min': float(tmn.value) if hmn.value else None,
                't_max': float(tmx.value) if hmx.value else None,
            }

        def fourier(self, expr, nmax, T=None, method='auto', info=False):
            # Result._fourier_solve unwraps the staticmethod: the identity test of the class-dict entry (the
            # descriptor) never matched the function, so every fourier() ran the Python fallback
            if Result._fourier_solve is not _ENGINE_FOURIER_SOLVE:
                return super().fourier(expr, nmax, T=T, method=method, info=info)
            if method not in ('auto', 'resolvent', 'eform'):
                raise PWLError("fourier: method must be 'auto', 'resolvent' or 'eform'")
            mcode = 0 if method == 'auto' else (1 if method == 'resolvent' else 2)
            ca, c0 = self._coef_arr(expr)
            nmax_i = int(nmax)
            T_ov = 0.0 if T is None else float(T)
            fbuf = np.empty((nmax_i + 1, 2), dtype=np.float64)
            ef, evc, heb, hpars = ctypes.c_int32(), ctypes.c_int32(), ctypes.c_int32(), ctypes.c_int32()
            eb, fsc, prs = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
            rc = self._lib.pwl_result_fourier(
                self._handle, ca.ctypes.data_as(c_dptr) if ca.size else c_dptr(), c0,
                nmax_i, T_ov, mcode,
                fbuf.ctypes.data_as(c_dptr),
                ctypes.byref(ef), ctypes.byref(evc),
                ctypes.byref(heb), ctypes.byref(eb),
                ctypes.byref(fsc), ctypes.byref(hpars), ctypes.byref(prs),
            )
            if rc != 0:
                self._raise_res(rc)
            out = fbuf[:, 0] + 1j * fbuf[:, 1]
            if not info:
                return out
            inf = dict(
                eform=int(ef.value),
                evaluations=int(evc.value),
                error_bound=float(eb.value) if heb.value else None,
                scale=float(fsc.value),
                parseval=float(prs.value) if hpars.value else None,
            )
            return out, inf

        def audit(self, rtol=1e-6):
            aok, vdi, hvt, idi, hit, rdi = (ctypes.c_int32() for _ in range(6))
            aw, avex, avt, ain, ait, arq = (ctypes.c_double() for _ in range(6))
            rc = self._lib.pwl_result_audit(
                self._handle, float(rtol),
                ctypes.byref(aok), ctypes.byref(aw),
                ctypes.byref(avex), ctypes.byref(vdi), ctypes.byref(hvt), ctypes.byref(avt),
                ctypes.byref(ain), ctypes.byref(idi), ctypes.byref(hit), ctypes.byref(ait),
                ctypes.byref(arq), ctypes.byref(rdi),
            )
            if rc != 0:
                self._raise_res(rc)
            dnames = [e.name for e in self.observations.diodes]
            return dict(
                ok=bool(aok.value),
                worst=float(aw.value),
                v_excess=float(avex.value),
                v_diode=dnames[vdi.value] if 0 <= vdi.value < len(dnames) else None,
                v_t=float(avt.value) if hvt.value else None,
                i_negative=float(ain.value),
                i_diode=dnames[idi.value] if 0 <= idi.value < len(dnames) else None,
                i_t=float(ait.value) if hit.value else None,
                reverse_charge=float(arq.value),
                reverse_diode=dnames[rdi.value] if 0 <= rdi.value < len(dnames) else None,
            )

        def split(self, name):
            on4 = np.empty(4, dtype=np.float64)
            off4 = np.empty(4, dtype=np.float64)
            rc = self._lib.pwl_result_split(
                self._handle, name.encode('utf-8'),
                on4.ctypes.data_as(c_dptr), off4.ctypes.data_as(c_dptr),
            )
            if rc != 0:
                self._raise_res(rc)
            return {
                'on': dict(t=float(on4[0]), int_i=float(on4[1]), int_i2=float(on4[2]), int_vi=float(on4[3])),
                'off': dict(t=float(off4[0]), int_i=float(off4[1]), int_i2=float(off4[2]), int_vi=float(off4[3])),
            }

        def summary(self, exprs=()):
            lines = ['%s result: span %.6g s, %d pieces, %d events' % (
                self.kind, self.span, self._n_pieces, self._n_events)]
            for k, v in self.info.items():
                lines.append('  %s: %s' % (k, v))
            b = self.balance()
            lines.append('  P_in %.6g W, P_sink %.6g W, P_diss %.6g W, dE/T %.3g W, rel. residual %.2e'
                         % (b['P_in'], b['P_sink'], b['P_diss'], b['P_store'], b['rel']))
            for ex in exprs:
                lines.append('  %-16s avg %.6g  rms %.6g' % (ex, self.avg(ex), self.rms(ex)))
            return '\n'.join(lines)

        def _ensure_totals(self):
            d0 = _REAL_DICT.__get__(self)
            if '_I1' in d0 and '_I2' in d0 and '_vi' in d0:
                return
            no = self.observations.output_count
            ne = len(self.el_names)
            I1 = np.empty(no, dtype=np.float64)
            I2 = np.empty(no, dtype=np.float64)
            vi_arr = np.empty(ne, dtype=np.float64)
            rc = self._lib.pwl_result_totals(
                self._handle,
                I1.ctypes.data_as(c_dptr) if no else c_dptr(),
                I2.ctypes.data_as(c_dptr) if no else c_dptr(),
                vi_arr.ctypes.data_as(c_dptr) if ne else c_dptr(),
            )
            if rc != 0:
                self._raise_res(rc)
            self._I1 = I1
            self._I2 = I2
            self._vi = dict(zip(self.el_names, vi_arr.tolist()))

        def _ensure_events(self):
            if 'events' in _REAL_DICT.__get__(self):
                return
            nev = self._n_events
            ns = self.observations.switch_count + self.observations.diode_count
            if nev == 0:
                self.events = []
                return
            et = np.empty(nev, dtype=np.float64)
            eg = np.empty(nev, dtype=np.int32)
            ep = np.empty(nev, dtype=np.int32)
            vb = np.empty((nev, ns), dtype=np.float64) if ns else np.empty((nev, 0), dtype=np.float64)
            ib = np.empty((nev, ns), dtype=np.float64) if ns else np.empty((nev, 0), dtype=np.float64)
            va = np.empty((nev, ns), dtype=np.float64) if ns else np.empty((nev, 0), dtype=np.float64)
            ia = np.empty((nev, ns), dtype=np.float64) if ns else np.empty((nev, 0), dtype=np.float64)
            didt = np.empty((nev, ns), dtype=np.float64) if ns else np.empty((nev, 0), dtype=np.float64)
            dvdt = np.empty((nev, ns), dtype=np.float64) if ns else np.empty((nev, 0), dtype=np.float64)
            evj = ctypes.c_char_p()
            rc = self._lib.pwl_result_events_data(
                self._handle,
                et.ctypes.data_as(c_dptr), eg.ctypes.data_as(c_i32p), ep.ctypes.data_as(c_i32p),
                vb.ctypes.data_as(c_dptr) if ns else c_dptr(),
                ib.ctypes.data_as(c_dptr) if ns else c_dptr(),
                va.ctypes.data_as(c_dptr) if ns else c_dptr(),
                ia.ctypes.data_as(c_dptr) if ns else c_dptr(),
                didt.ctypes.data_as(c_dptr) if ns else c_dptr(),
                dvdt.ctypes.data_as(c_dptr) if ns else c_dptr(),
                ctypes.byref(evj),
            )
            if rc != 0:
                self._raise_res(rc)
            parsed = json.loads(evj.value.decode('utf-8'))
            ev_list = []
            for i in range(nev):
                p = parsed[i]
                ent = dict(
                    t=float(et[i]),
                    kind='gate' if eg[i] else 'state',
                    piece=int(ep[i]),
                    changes=[(str(nm), int(old), int(new)) for nm, old, new in p['c']],
                    triggered=[(str(kd), str(el)) for kd, el in p['tr']],
                    v_before=vb[i],
                    i_before=ib[i],
                    v_after=va[i],
                    i_after=ia[i],
                    didt_before=didt[i],
                    dvdt_before=dvdt[i],
                )
                if p.get('qrr'):
                    ent['qrr'] = {str(dn): dict(Qrr=float(q['Qrr']), t_rr=float(q['t_rr']))
                                  for dn, q in p['qrr'].items()}
                if p.get('k') == 'sliding':
                    # a sliding segment (python record.RecordingSession.sliding): its span, surfaces and range of
                    # every lam, no port values
                    ent = dict(t=float(et[i]), kind='sliding', piece=int(ep[i]), changes=[], triggered=[],
                               t_end=float(p['te']), surfaces=[tuple(str(x) for x in s_) for s_ in p['sf']],
                               lam_min=[float(x) for x in p['lmin']], lam_max=[float(x) for x in p['lmax']],
                               numeric=bool(p['num']))
                ev_list.append(ent)
            self.events = ev_list

        def _ensure_pieces_and_samples(self):
            d0 = _REAL_DICT.__get__(self)
            if 'pieces' in d0 and '_algs' in d0 and 'samples_raw' in d0:
                return
            npieces = self._n_pieces
            N = self.observations.dimension
            klen = self.net.nkey

            aids_c = np.empty(npieces, dtype=np.int32)
            tas = np.empty(npieces, dtype=np.float64)
            tbs = np.empty(npieces, dtype=np.float64)
            zas = np.empty((npieces, N), dtype=np.float64)
            zbs = np.empty((npieces, N), dtype=np.float64)
            keys_flat = np.empty((npieces, klen), dtype=np.int32) if (npieces and klen) else np.empty((npieces, 0), dtype=np.int32)

            durations = np.empty(npieces, dtype=np.float64)
            if npieces > 0:
                rc = self._lib.pwl_result_precise_durations(self._handle, durations.ctypes.data_as(c_dptr))
                if rc != 0:
                    self._raise_res(rc)
                rc = self._lib.pwl_result_pieces_meta(
                    self._handle,
                    aids_c.ctypes.data_as(c_i32p),
                    tas.ctypes.data_as(c_dptr),
                    tbs.ctypes.data_as(c_dptr),
                    zas.ctypes.data_as(c_dptr),
                    zbs.ctypes.data_as(c_dptr),
                )
                if rc != 0:
                    self._raise_res(rc)
                if klen > 0:
                    rc = self._lib.pwl_result_piece_keys(self._handle, keys_flat.ctypes.data_as(c_i32p))
                    if rc != 0:
                        self._raise_res(rc)

            cache = self._py_cache
            algs = []
            cpp_to_local_aid = {}
            layout = self.observations
            storage_cache = {}
            bal_cache = {}
            precise_cache = {}
            pieces = _RecordedPeriod()
            sliding_pieces = set(e['piece'] for e in self.events if e.get('kind') == 'sliding') if npieces else set()

            for i in range(npieces):
                caid = int(aids_c[i])
                laid = cpp_to_local_aid.get(caid)
                if laid is None:
                    key_t = tuple(int(v) for v in keys_flat[i]) if klen else ()
                    a = cache.lookup(key_t)
                    laid = len(algs)
                    algs.append(a)
                    cpp_to_local_aid[caid] = laid
                    rows = {}
                    if a.cons_x is None:
                        for index, element in enumerate(layout.state_elements):
                            if element.kind == 'C':
                                out_sfx = '.i'
                            elif element.kind == 'L' and element.name not in layout.coupled_inductors:
                                out_sfx = '.v'
                            else:
                                continue
                            rows[index] = (a.Y[layout.outputs[element.name + out_sfx]].copy(),
                                           float(layout.energy_weights[index]))
                    storage_cache[laid] = rows
                    bal_cache[laid] = balanced_flow(a.M)
                a = algs[laid]
                # the piece only carries the standard step h; the level / power tables of the
                # configuration are built on demand (RecordedCircuit.rebuild) by the few Python paths that
                # compose states.  Building them here for every configuration of the record put a second
                # copy of the C++ propagators (322-379 MB on a hard-switched converter ladder) into the Python
                # cache at the first res.pieces access (a turn-on energy evaluated from the pieces).
                h_piece = cache.base_step(a) if hasattr(cache, 'base_step') else cache.propagate(a).h
                cls = _CppSlidingPiece if i in sliding_pieces else _FactoredPiece
                pieces.append(cls(
                    laid, a.M, float(tas[i]), float(tbs[i]), zas[i], zbs[i],
                    float(h_piece), storage_cache[laid], bal_cache[laid],
                ))
                if durations[i] >= 0:
                    if laid not in precise_cache:
                        from .precise import PreciseFlow
                        norm = np.linalg.norm(a.M, ord=1) * h_piece
                        depth = max(0, int(np.ceil(np.log2(max(1.0, 4.0 * norm)))))
                        precise_cache[laid] = PreciseFlow(self.net, a, depth)
                    precise = precise_cache[laid]
                    pieces[-1]._precise_matrix, pieces[-1]._precise_outputs = precise.M, precise.Y
                    pieces[-1]._local_duration = durations[i]
                    words = np.empty((N, 3), dtype=np.float64)
                    exponents = np.empty(N, dtype=np.int32)
                    rc = self._lib.pwl_result_precise_start(self._handle, i, words.ctypes.data_as(c_dptr),
                                                            exponents.ctypes.data_as(c_i32p))
                    if rc != 0:
                        self._raise_res(rc)
                    from decimal import Decimal, localcontext
                    with localcontext() as context:
                        context.prec = max(40, precise.precision)
                        pieces[-1]._precise_start = np.array([
                            sum(map(Decimal.from_float, row)) * (Decimal(2) ** int(exponent))
                            for row, exponent in zip(words, exponents)], dtype=object)
                if cls is _CppSlidingPiece:
                    pieces[-1].bind(self, i)

            dau = self.diode_audit
            if dau is not None:
                pieces.seal(dau[0], dau[1])
            circuit = RecordedCircuit(
                self.net, self.T, self.net.ckt.elements, algs, cache.propagate,
                self.observations, self.net.event_log_inputs(),
            )
            pieces.circuit = circuit

            nsamp = self._n_samples
            nrows = self._total_sample_rows
            samples_raw = []
            if nsamp > 0 and nrows > 0:
                s_aid = np.empty(nsamp, dtype=np.int32)
                s_ip = np.empty(nsamp, dtype=np.int32)
                s_cnt = np.empty(nsamp, dtype=np.int32)
                s_hic = np.empty(nsamp, dtype=np.int32)
                rc = self._lib.pwl_result_sample_meta(
                    self._handle,
                    s_aid.ctypes.data_as(c_i32p), s_ip.ctypes.data_as(c_i32p),
                    s_cnt.ctypes.data_as(c_i32p), s_hic.ctypes.data_as(c_i32p),
                )
                if rc != 0:
                    self._raise_res(rc)
                has_any_ic = bool(np.any(s_hic))
                t_all = np.empty(nrows, dtype=np.float64)
                Z_all = np.empty((nrows, N), dtype=np.float64)
                Ic_all = np.empty((nrows, N), dtype=np.float64) if has_any_ic else None
                rc = self._lib.pwl_result_sample_grid_ex(
                    self._handle,
                    t_all.ctypes.data_as(c_dptr),
                    Z_all.ctypes.data_as(c_dptr),
                    Ic_all.ctypes.data_as(c_dptr) if Ic_all is not None else c_dptr(),
                )
                if rc != 0:
                    self._raise_res(rc)
                off = 0
                for j in range(nsamp):
                    c_ = int(s_cnt[j])
                    ip_ = int(s_ip[j])
                    laid = cpp_to_local_aid.get(int(s_aid[j]), pieces[ip_].aid if ip_ < npieces else 0)
                    tt = t_all[off:off + c_]
                    Zs = Z_all[off:off + c_]
                    Ic = Ic_all[off:off + c_] if (Ic_all is not None and s_hic[j]) else None
                    samples_raw.append((laid, tt, Zs, Ic, ip_))
                    off += c_

            self._algs = algs
            self.pieces = pieces
            self.samples_raw = samples_raw
            self.replay = circuit

        def __getattr__(self, name):
            if name in ('_I1', '_I2', '_vi'):
                self._ensure_totals()
                return _REAL_DICT.__get__(self)[name]
            if name == 'events':
                self._ensure_events()
                return _REAL_DICT.__get__(self)['events']
            if name in ('pieces', '_algs', 'samples_raw', 'replay'):
                self._ensure_pieces_and_samples()
                if name == 'replay':
                    return self.replay
                return _REAL_DICT.__get__(self)[name]
            raise AttributeError(name)

        def __reduce_ex__(self, protocol):
            self._ensure_totals()
            self._ensure_events()
            self._ensure_pieces_and_samples()
            d = {}
            for k, v in _REAL_DICT.__get__(self).items():
                if k in ('_lib', '_handle', '_finalizer', '_coef_cache'):
                    continue
                d[k] = v
            return (_restore_pickled_result, (d, self.observations, self.replay, self.diode_audit))

    return CppResult


_CPP_RESULT_CLS = None


def _get_cpp_result_cls():
    global _CPP_RESULT_CLS
    if _CPP_RESULT_CLS is None:
        _CPP_RESULT_CLS = _make_cpp_result_cls()
    return _CPP_RESULT_CLS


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
        self._timing_fast = None
        self._trig_sig = None
        self._trig_fast = None
        self._run_opts_sig = None
        self._cache_opts_sig = None
        self._sym_sig = None
        self._desc_keep = None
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
                self._timing_fast = root_engine._timing_fast
                self._trig_sig = root_engine._trig_sig
                self._trig_fast = root_engine._trig_fast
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
            float(min(sim.cache_mb, getattr(sim, 'cpp_cache_mb', sim.cache_mb))),
            float(sim.alg_mb),
            1 if sim.block_dynamics else 0,
            1 if sim.lazy_powers else 0,
        )

    def _run_opts_tuple(self, sim):
        sm = 1 if sim.event_search == 'interpolation' else 0
        cp = 1 if sim.canonical_peaks else 0
        return (
            1 if sim.reduce else 0,
            1 if sim.hump else 0,
            1 if sim.scan else 0,
            1 if sim.start_fire else 0,
            1 if sim.near_ideal else 0,
            cp,
            int(sim.max_same),
            int(sim.max_cascade),
            int(sim.max_events),
            int(sim.max_events_period),
            int(sim.rec_steps_max),
            int(sim.piece_steps_full),
            float(sim.loop_jump_rtol),
            float(sim.bisect_rtol),
            sm,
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
                use_blocks=bool(co[8]), lazy_powers=bool(co[9]),
            )
            donor = None
            if self.handle is not None:
                donor = self.handle
            elif self.factor_donor is not None and self.factor_donor.handle is not None:
                donor = self.factor_donor.handle
            tail_ptr = None
            if net.G0_tail is not None:
                tail = np.ascontiguousarray(net.G0_tail, dtype=np.float64)
                if tail.shape != (net.dim, net.dim):
                    raise ValueError('G0_tail must have the same shape as G0')
                if tail.size:
                    tail_ptr = tail.ctypes.data_as(c_dptr)
            new_h = lib.pwl_engine_create_with_conductance_tail(ctypes.byref(desc), donor, tail_ptr)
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
                self._disc_keep = (ints, reals)
                rc = lib.pwl_engine_set_discrete(new_h, ints.ctypes.data_as(c_i32p), int(ints.size),
                                                 reals.ctypes.data_as(c_dptr) if reals.size else c_dptr(),
                                                 int(reals.size))
                if rc != 0:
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
            if rc != 0:
                _raise_cpp_error(lib, self.handle, rc)
            self._u_bytes = u_b

        # 2b. generators of the time-varying sources (laws, holds): re-uploaded when their group changes
        grp = sim._source_group()
        g_sig = (self._net_version, id(grp))
        if g_sig != getattr(self, '_gen_sig', None):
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
            if rc != 0:
                _raise_cpp_error(lib, self.handle, rc)
            self._trig_sig = trig_sig

        # 4. Cache options
        co = self._cache_opts_tuple(sim)
        if co != self._cache_opts_sig:
            rc = lib.pwl_engine_update_cache_options(
                self.handle, co[0], co[1], co[2], co[3], co[4], co[5], co[6], co[7], co[8], co[9],
            )
            if rc != 0:
                _raise_cpp_error(lib, self.handle, rc)
            self._cache_opts_sig = co

        # 5. Run options
        ro_t = self._run_opts_tuple(sim)
        if ro_t != self._run_opts_sig:
            ro = PwlRunOptions(*ro_t)
            rc = lib.pwl_engine_set_run_options(self.handle, ctypes.byref(ro))
            if rc != 0:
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
            if rc != 0:
                _raise_cpp_error(lib, self.handle, rc)
            self._timing_sig = t_sig

        # 7. Output extras (options.py switches -> bit flags)
        ex = sim.options.extras()
        fl = (1 if ex['exact_peaks'] else 0) | (2 if ex['refine_moments'] else 0) | (4 if ex['refine_samples'] else 0)
        if fl != getattr(self, '_extras_sig', None):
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
                if rc == 0 and flip.any():
                    rc = lib.pwl_engine_set_symmetry_flips(self.handle, flip.ctypes.data_as(c_i32p))
            if rc != 0:
                _raise_cpp_error(lib, self.handle, rc)
            self._sym_sig = s_sig

    _STAT_COUNTS = ('n_alg', 'n_dyn', 'n_events', 'n_runs', 'start_jumps', 'near_ideal')
    _STAT_SUMS = ('t_alg', 't_dyn', 't_simulated')

    def _read_stats(self):
        i9 = np.zeros(9, dtype=np.int64)
        f5 = np.zeros(5, dtype=np.float64)
        if not self.handle or self.lib.pwl_engine_get_stats(
                self.handle, i9.ctypes.data_as(c_i64p), f5.ctypes.data_as(c_dptr)) != 0:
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
        last = getattr(self, '_stats_last', None)
        i9, f5 = cur
        li, lf = last if last is not None else (np.zeros(9, dtype=np.int64), np.zeros(5, dtype=np.float64))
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
        ll = getattr(self, '_lcp_last', None)
        ll = np.zeros(9, dtype=np.int64) if ll is None else ll
        lcp = st.get('lcp')
        if not isinstance(lcp, InstantStats):
            lcp = st['lcp'] = InstantStats()
        for j, k in enumerate(InstantStats.FIELDS):
            if k == 'max_level':
                lcp[k] = max(int(lcp[k]), int(l8[j]))
            else:
                lcp[k] = int(lcp[k]) + int(l8[j] - ll[j])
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
        if rc == 0:
            if hmx.value:
                sim.scales.maximum = mx
                # the signal scale is the running maximum of the block states (as the core computes it)
                bm = np.array([k in ('B', 'H') for k in sim.net.x_kind], dtype=bool)
                if bm.any():
                    sim.scales.signal = float(mx[bm].max())
            if hviq.value:
                sim.scales.viq = tuple(float(v) for v in viq)
            sim.scales.energy = float(en.value)

    def trim_cache(self):
        if self.handle:
            rc = self.lib.pwl_engine_trim_cache(self.handle)
            if rc != 0:
                _raise_cpp_error(self.lib, self.handle, rc)

    def clear_cache(self):
        if self.handle:
            rc = self.lib.pwl_engine_clear_cache(self.handle)
            if rc != 0:
                _raise_cpp_error(self.lib, self.handle, rc)

    def clear_symmetry(self):
        if self.handle:
            self._sym_sig = None
            self.lib.pwl_engine_clear_symmetry(self.handle)

    def configuration_count(self) -> int:
        if not self.handle:
            return 0
        c = ctypes.c_int64()
        if self.lib.pwl_engine_cache_stats(self.handle, ctypes.byref(c), c_i64p(), c_i64p(), c_i64p(), c_i64p()) == 0:
            return int(c.value)
        return 0

    def cache_stats(self):
        import json
        if not self.handle:
            return {}
        jp = ctypes.c_char_p()
        if self.lib.pwl_engine_cache_stats_json(self.handle, ctypes.byref(jp)) == 0 and jp.value:
            return json.loads(jp.value.decode('utf-8'))
        return {}

    def _pack_pend_supp(self, sim, pending0, suppress0, offset=0.0):
        pt, pg, pv = [], [], []
        if pending0:
            for item in sim._pend_list(pending0):
                pt.append(offset + float(item[0]))
                pg.append(int(item[1]))
                pv.append(int(item[2]))
        npd = len(pt)
        if npd:
            pt_a = np.asarray(pt, dtype=np.float64)
            pg_a = np.asarray(pg, dtype=np.int32)
            pv_a = np.asarray(pv, dtype=np.int32)
        else:
            pt_a = np.empty(0, dtype=np.float64)
            pg_a = pv_a = np.empty(0, dtype=np.int32)
        supp_set = sim._supp_ids(suppress0)
        supp_idx = sorted(set(int(f[1]) for f in supp_set)) if supp_set else []
        nsup = len(supp_idx)
        sup_a = np.asarray(supp_idx, dtype=np.int32) if nsup else np.empty(0, dtype=np.int32)
        return npd, pt_a, pg_a, pv_a, nsup, sup_a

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
        if rc != 0:
            _raise_cpp_error(self.lib, self.handle, rc)
        return float(err.value), (worst.value.decode('utf-8') if worst.value else '')

    def run_raw(self, sim, x0, t0, t1, key0=None, jac=False, gv0=None,
                pending0=None, suppress0=None, section=None, nsec=1, apply_end_edges=False):
        import json
        from .constants import EV_TRIG
        self.sync(sim)
        net = sim.net
        n = net.n
        N = net.N
        klen = net.nkey
        ngates = len(net.gate_names)

        x_arr = np.ascontiguousarray(x0, dtype=np.float64)
        k0_arr = np.ascontiguousarray(key0, dtype=np.int32) if key0 is not None else np.empty(0, dtype=np.int32)
        gv_arr = np.ascontiguousarray(sim._gv_vec(gv0), dtype=np.int32) if gv0 is not None else np.empty(0, dtype=np.int32)
        npd, pt_a, pg_a, pv_a, nsup, sup_a = self._pack_pend_supp(sim, pending0, suppress0, offset=0.0)
        sec_idx = -1
        if section is not None:
            if isinstance(section, (int, np.integer)):
                sec_idx = int(section)
            else:
                names = [tr.name for tr in sim.triggers]
                if section not in names:
                    from .errors import InputError
                    raise InputError('unknown trigger %r' % (section,))
                sec_idx = names.index(section)

        out_x = np.empty(n, dtype=np.float64)
        out_xs = np.empty(n, dtype=np.float64)
        out_dx = np.empty(n, dtype=np.float64)
        out_k = np.empty(klen, dtype=np.int32)
        out_ks = np.empty(klen, dtype=np.int32)
        out_gvn = np.empty(ngates, dtype=np.int32)
        out_gve = np.empty(ngates, dtype=np.int32)
        out_t = ctypes.c_double()
        out_nev = ctypes.c_int64()
        out_stiff = ctypes.c_double()
        jcols_c = ctypes.c_int32()
        max_jcols = n + npd
        out_Jz = np.empty((N, max_jcols), dtype=np.float64) if jac else np.empty((0, 0), dtype=np.float64)
        out_jb = ctypes.c_int32()
        out_jns = ctypes.c_int32()
        extra_p = ctypes.c_char_p()

        rc = self.lib.pwl_engine_run_raw_ex(
            self.handle,
            x_arr.ctypes.data_as(c_dptr) if n else c_dptr(),
            float(t0), float(t1),
            k0_arr.ctypes.data_as(c_i32p) if k0_arr.size else c_i32p(), int(k0_arr.size),
            gv_arr.ctypes.data_as(c_i32p) if gv_arr.size else c_i32p(),
            1 if jac else 0,
            pt_a.ctypes.data_as(c_dptr) if npd else c_dptr(),
            pg_a.ctypes.data_as(c_i32p) if npd else c_i32p(),
            pv_a.ctypes.data_as(c_i32p) if npd else c_i32p(),
            npd,
            sup_a.ctypes.data_as(c_i32p) if nsup else c_i32p(),
            nsup,
            sec_idx, int(nsec),
            out_x.ctypes.data_as(c_dptr) if n else c_dptr(),
            out_xs.ctypes.data_as(c_dptr) if n else c_dptr(),
            out_dx.ctypes.data_as(c_dptr) if n else c_dptr(),
            out_k.ctypes.data_as(c_i32p) if klen else c_i32p(),
            out_ks.ctypes.data_as(c_i32p) if klen else c_i32p(),
            out_gvn.ctypes.data_as(c_i32p) if ngates else c_i32p(),
            out_gve.ctypes.data_as(c_i32p) if ngates else c_i32p(),
            ctypes.byref(out_t), ctypes.byref(out_nev), ctypes.byref(out_stiff),
            out_Jz.ctypes.data_as(c_dptr) if out_Jz.size else c_dptr(),
            ctypes.byref(jcols_c), ctypes.byref(out_jb), ctypes.byref(out_jns),
            ctypes.byref(extra_p),
        )
        self.sync_stats(sim)
        if rc != 0:
            _raise_cpp_error(self.lib, self.handle, rc)

        ex = json.loads(extra_p.value.decode('utf-8')) if extra_p.value else {}
        u_arr = np.asarray(sim._u(), dtype=np.float64)
        z_out = np.concatenate([out_x, u_arr])
        pend = [(float(p[0]), int(p[1]), int(p[2]),
                 None if p[3] is None else np.asarray(p[3], dtype=np.float64))
                for p in ex.get('pending', ())]
        supp = frozenset((int(s[0]), int(s[1]), int(s[2])) for s in ex.get('suppress', ()))
        sh = ex.get('sec_hit')
        Jz_res = out_Jz[:, :int(jcols_c.value)] if jac else None
        gv_end = out_gve.astype(np.int8, copy=False)
        gv_next = out_gvn.astype(np.int8, copy=False)
        return dict(
            z=z_out,
            x=out_x,
            key=tuple(int(v) for v in out_k),
            key_start=tuple(int(v) for v in out_ks),
            gv=gv_next if apply_end_edges else gv_end,
            gv_next=gv_next,
            gv_end=gv_end,
            Jz=Jz_res,
            t=float(out_t.value),
            n_ev=int(out_nev.value),
            pending=pend,
            section_hit=tuple(sh) if sh is not None else None,
            x_start=out_xs,
            dx=out_dx,
            jac_bad=bool(out_jb.value),
            jac_nonsmooth=bool(out_jns.value),
            suppress=supp,
            delayed=[tuple(d_) for d_ in ex.get('delayed', ())],
            start_jumps=[(str(a_), float(b_)) for a_, b_ in ex.get('start_jumps', ())],
            start_jump_energy=[tuple(je) for je in ex.get('start_jump_energy', ())],
            stiffness=float(out_stiff.value),
            source_jumps=[(float(a_), float(b_)) for a_, b_ in ex.get('source_jumps', ())],
        )

    def transient(self, sim, t_end, x0=None, t0=0.0, key0=None, record=True, nsamp=200,
                  gv0=None, pending0=None, suppress0=None):
        import json
        import time
        from .integrate import warn_stiff

        self.sync(sim)
        x_init = np.ascontiguousarray(sim._x_from(x0), dtype=np.float64)
        if not record:
            raw = self.run_raw(sim, x_init, t0, t_end, key0=key0, jac=False, gv0=gv0,
                               pending0=[(t0 + p[0], p[1], p[2]) for p in sim._pend_list(pending0)] if pending0 else None,
                               suppress0=suppress0, apply_end_edges=True)
            if raw['start_jumps']:
                self._emit_start_jump_warning(raw['start_jump_energy'])
            return raw

        t_start = time.perf_counter()
        net = sim.net
        n = net.n
        ts = np.ascontiguousarray(sim._sample_times(t0, t_end, nsamp), dtype=np.float64)
        k0_arr = np.ascontiguousarray(key0, dtype=np.int32) if key0 is not None else np.empty(0, dtype=np.int32)
        gv_arr = np.ascontiguousarray(sim._gv_vec(gv0), dtype=np.int32) if gv0 is not None else np.empty(0, dtype=np.int32)
        npd, pt_a, pg_a, pv_a, nsup, sup_a = self._pack_pend_supp(sim, pending0, suppress0, offset=float(t0))

        lazy_only = 1 if (sim.lazy_recording or record == 'lazy') else 0
        res_h = c_voidp()
        n_ev = ctypes.c_int64()
        stiff = ctypes.c_double()
        meta_json = ctypes.c_char_p()

        rc = self.lib.pwl_engine_run_recorded_ex(
            self.handle,
            x_init.ctypes.data_as(c_dptr) if n else c_dptr(),
            float(t0), float(t_end),
            k0_arr.ctypes.data_as(c_i32p) if k0_arr.size else c_i32p(), int(k0_arr.size),
            gv_arr.ctypes.data_as(c_i32p) if gv_arr.size else c_i32p(),
            c_i32p(), 0,
            pt_a.ctypes.data_as(c_dptr) if npd else c_dptr(),
            pg_a.ctypes.data_as(c_i32p) if npd else c_i32p(),
            pv_a.ctypes.data_as(c_i32p) if npd else c_i32p(),
            npd,
            sup_a.ctypes.data_as(c_i32p) if nsup else c_i32p(),
            nsup,
            ts.ctypes.data_as(c_dptr) if ts.size else c_dptr(),
            int(ts.size),
            lazy_only, 1, b'transient',
            ctypes.byref(res_h), ctypes.byref(n_ev), ctypes.byref(stiff), ctypes.byref(meta_json),
        )
        self.sync_stats(sim)
        if rc != 0:
            _raise_cpp_error(self.lib, self.handle, rc)

        meta = json.loads(meta_json.value.decode('utf-8')) if meta_json.value else {}
        sj = [(str(a_), float(b_)) for a_, b_ in meta.get('start_jumps', ())]
        sje = [(str(e[0]), float(e[1]), float(e[2]), float(e[3])) for e in meta.get('start_jump_energy', ())]
        if sj:
            self._emit_start_jump_warning(sje)
        warn_stiff('transient', float(stiff.value))

        info = dict(
            cpu_s=time.perf_counter() - t_start,
            events=int(n_ev.value),
            start_jumps=sj,
            start_jump_energy=sje,
            stiffness=float(stiff.value),
            source_jumps=[(float(a_), float(b_)) for a_, b_ in meta.get('source_jumps', ())],
        )
        res_cls = _get_cpp_result_cls()
        res = res_cls(sim, self.lib, res_h.value, kind='transient', info=info, lazy=bool(lazy_only))
        fk = meta.get('final_key')
        if fk is not None:
            res.final_key = tuple(int(v) for v in fk)
        fgv = meta.get('final_gv')
        res.final_gv = np.asarray(fgv, dtype=np.int8) if fgv is not None else np.zeros(0, dtype=np.int8)
        res.final_pending = [(float(p[0]), str(p[1]), int(p[2])) for p in meta.get('final_pending', ())]
        res.final_suppress = list(meta.get('final_suppress', ()))
        return res

    def period_map(self, sim, x0, key0=None, jac=True):
        import json
        self.sync(sim)
        net = sim.net
        n = net.n
        klen = net.nkey
        ngates = len(net.gate_names)

        x_in = np.ascontiguousarray(sim._x_from(x0), dtype=np.float64)
        k0_arr = np.ascontiguousarray(key0, dtype=np.int32) if key0 is not None else np.empty(0, dtype=np.int32)
        out_x = np.empty(n, dtype=np.float64)
        out_J = np.empty((n, n), dtype=np.float64) if jac else np.empty((0, 0), dtype=np.float64)
        out_k = np.empty(klen, dtype=np.int32)
        out_ks = np.empty(klen, dtype=np.int32)
        out_gv = np.empty(ngates, dtype=np.int32)
        out_dx = np.empty(n, dtype=np.float64)
        nev = ctypes.c_int64()
        stiff = ctypes.c_double()
        jb = ctypes.c_int32()
        rj = ctypes.c_char_p()

        rc = self.lib.pwl_engine_period_map(
            self.handle,
            x_in.ctypes.data_as(c_dptr) if n else c_dptr(),
            k0_arr.ctypes.data_as(c_i32p) if k0_arr.size else c_i32p(), int(k0_arr.size),
            1 if jac else 0,
            out_x.ctypes.data_as(c_dptr) if n else c_dptr(),
            out_J.ctypes.data_as(c_dptr) if out_J.size else c_dptr(),
            out_k.ctypes.data_as(c_i32p) if klen else c_i32p(),
            out_ks.ctypes.data_as(c_i32p) if klen else c_i32p(),
            out_gv.ctypes.data_as(c_i32p) if ngates else c_i32p(),
            out_dx.ctypes.data_as(c_dptr) if n else c_dptr(),
            ctypes.byref(nev), ctypes.byref(stiff), ctypes.byref(jb), ctypes.byref(rj),
        )
        self.sync_stats(sim)
        if rc != 0:
            _raise_cpp_error(self.lib, self.handle, rc)

        ex = json.loads(rj.value.decode('utf-8')) if rj.value else {}
        u_arr = np.asarray(sim._u(), dtype=np.float64)
        pend = [(float(p[0]), int(p[1]), int(p[2]),
                 None if p[3] is None else np.asarray(p[3], dtype=np.float64))
                for p in ex.get('pending', ())]
        supp = frozenset((int(s[0]), int(s[1]), int(s[2])) for s in ex.get('suppress', ()))
        raw = dict(
            z=np.concatenate([out_x, u_arr]),
            x=out_x,
            key=tuple(int(v) for v in out_k),
            key_start=tuple(int(v) for v in out_ks),
            gv=out_gv.astype(np.int8, copy=False),
            # the Python raw dict carries the propagation Jacobian of the augmented state z = [x; u]
            # (N x n); the input rows stay zero (u is constant over the period)
            Jz=(np.vstack([out_J, np.zeros((u_arr.size, n))]) if jac else None),
            t=float(ex.get('t', sim.T)),
            n_ev=int(nev.value),
            pending=pend,
            section_hit=None,
            x_start=np.asarray(ex.get('x_start', ()), dtype=np.float64),
            dx=out_dx,
            jac_bad=bool(jb.value),
            jac_nonsmooth=bool(ex.get('jac_nonsmooth', False)),
            suppress=supp,
            delayed=[tuple(d_) for d_ in ex.get('delayed', ())],
            start_jumps=[(str(a_), float(b_)) for a_, b_ in ex.get('start_jumps', ())],
            start_jump_energy=[tuple(je) for je in ex.get('start_jump_energy', ())],
            stiffness=float(stiff.value),
        )
        return out_x, (out_J if jac else None), raw

    def _build_popts(self, sim, *, tol=1e-9, max_iter=300, n_init=3, nsamp=1000, record=True,
                     jacobian='exact', max_transient=3000, nper=1, symmetry=False,
                     origin='auto', x0=None, key0=None, gv0=None, pending0=None, suppress0=None,
                     t_max=None, orbit='stable', route='newton'):
        from .errors import InputError
        keep = []

        sym_mode = 0
        if symmetry:
            sym_mode = 2 if (isinstance(symmetry, str) and symmetry == 'fallback') else 1

        if origin == 'auto':
            org_mode, org_s = 0, 0.0
        elif isinstance(origin, (tuple, list)) and len(origin) == 2 and origin[0] == 'auto':
            org_mode, org_s = 2, float(origin[1])
        else:
            org_mode, org_s = 1, float(origin)

        sm = getattr(sim.options, 'shooting_mode', 'newton')
        sm_code = {'ptc': 1, 'picard': 2, 'transient': 3}.get(sm, 0)

        has_x0 = 0
        x0_ptr = c_dptr()
        if x0 is not None:
            xa = np.ascontiguousarray(sim._x_from(x0), dtype=np.float64)
            keep.append(xa)
            has_x0 = 1
            x0_ptr = xa.ctypes.data_as(c_dptr) if xa.size else c_dptr()

        has_k0 = 0
        k0_ptr = c_i32p()
        k0_len = 0
        if key0 is not None:
            ka = np.ascontiguousarray(key0, dtype=np.int32)
            keep.append(ka)
            has_k0 = 1
            k0_len = int(ka.size)
            k0_ptr = ka.ctypes.data_as(c_i32p) if ka.size else c_i32p()

        has_gv0 = 0
        gv0_ptr = c_i32p()
        if gv0 is not None:
            ga = np.ascontiguousarray(sim._gv_vec(gv0), dtype=np.int32)
            keep.append(ga)
            has_gv0 = 1
            gv0_ptr = ga.ctypes.data_as(c_i32p) if ga.size else c_i32p()

        npd, pt_a, pg_a, pv_a, nsup, sup_a = self._pack_pend_supp(sim, pending0, suppress0, offset=0.0)
        keep.extend([pt_a, pg_a, pv_a, sup_a])

        popts = PwlPeriodicOptions(
            tol=float(tol),
            max_iter=int(max_iter),
            n_init=int(n_init),
            nsamp=int(nsamp),
            record=1 if record else 0,
            lazy_recording=1 if (sim.lazy_recording or record == 'lazy') else 0,
            jacobian_exact=0 if jacobian == 'fd' else 1,
            max_transient=int(max_transient),
            nper=int(nper),
            symmetry_mode=sym_mode,
            origin_mode=org_mode,
            origin_s=org_s,
            shooting_mode=sm_code,
            diagnose_subharmonics=1 if getattr(sim.options, 'diagnose_subharmonics', True) else 0,
            t_max=0.0 if t_max is None else float(t_max),
            has_x0=has_x0,
            x0=x0_ptr,
            has_key0=has_k0,
            key0=k0_ptr,
            key0_len=k0_len,
            has_gv0=has_gv0,
            gv0=gv0_ptr,
            num_pending0=npd,
            pend0_t=pt_a.ctypes.data_as(c_dptr) if npd else c_dptr(),
            pend0_gate=pg_a.ctypes.data_as(c_i32p) if npd else c_i32p(),
            pend0_val=pv_a.ctypes.data_as(c_i32p) if npd else c_i32p(),
            num_suppress0=nsup,
            supp0_trig_idx=sup_a.ctypes.data_as(c_i32p) if nsup else c_i32p(),
            start_settled=1 if getattr(sim.options, 'steady_start', 'direct') == 'settled' else 0,
            n_settle=int(getattr(sim.options, 'n_settle', 25)),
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
                     origin='auto', suppress0=None, nper=1, orbit='stable', route='newton'):
        import json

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
            orbit=orbit, route=route,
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
        if rc != 0:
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

        res_cls = _get_cpp_result_cls()
        res = res_cls(sim, self.lib, res_h.value, kind='steady_state', info=info,
                      lazy=bool(sim.lazy_recording or record == 'lazy'))
        # periodic.py: res.key_start = the configuration at the start of the shooting interval before the
        # edges at the origin (key returned by the solver); key0 of the record is the key after them
        res.key_start = tuple(int(v) for v in key_out)
        return res

    def steady_state_autonomous(self, sim, section, x0=None, gv0=None, t_max=None, tol=1e-9,
                                max_iter=40, n_init=5, nsamp=1000, record=True, verbose=False,
                                pending0=None, key0=None, suppress0=None, max_transient=3000, nper=1,
                                orbit='stable'):
        import json
        from .errors import InputError

        self.sync(sim)
        net = sim.net
        n = net.n
        klen = net.nkey

        names = [tr.name for tr in sim.triggers]
        if section not in names:
            raise InputError('unknown trigger %r' % (section,))
        sec_idx = names.index(section)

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
        if rc != 0:
            _raise_cpp_error(self.lib, self.handle, rc)

        info = json.loads(info_json.value.decode('utf-8')) if info_json.value else {}
        if 'conserved' in info:
            info['conserved'] = [(str(k), float(v)) for k, v in info['conserved']]
        _floquet_sides(info)
        warns = self._postprocess_info(info)
        self._emit_warnings(warns)

        if verbose:
            for it_i, (r_, e_) in enumerate(zip(info.get('history', ()), info.get('error_history', ()))):
                print('  newton %2d residual %.3e  error %.3e  T = %.9g' % (it_i, r_, e_, float(Tp_out.value)))

        if not record:
            return x0_out, float(Tp_out.value), info

        res_cls = _get_cpp_result_cls()
        res = res_cls(sim, self.lib, res_h.value, kind='autonomous', info=info,
                      lazy=bool(sim.lazy_recording or record == 'lazy'))
        # periodic.py: res.key_start = the configuration at the start of the shooting interval before the
        # edges at the origin (key returned by the solver); key0 of the record is the key after them
        res.key_start = tuple(int(v) for v in key_out)
        return res

