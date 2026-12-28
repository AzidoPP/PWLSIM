"""C ABI declarations, library loading, backend selection and core identity."""
from __future__ import annotations

import ctypes
import enum
import glob
import math
import os
import threading

import numpy as np

from .errors import (
    ChatteringError, ConsistencyError, ConvergenceError, EventDensityError, InputError, NonUniqueConfigError, PWLError,
    SingularConfigError, StructureError, SymmetryError, UnstableOrbitError,
)

_ABI = 13                                # the core interface this binding is written for (pwl_abi_version)

c_dptr = ctypes.POINTER(ctypes.c_double)
c_i32p = ctypes.POINTER(ctypes.c_int32)
c_i64p = ctypes.POINTER(ctypes.c_int64)
c_u8p = ctypes.POINTER(ctypes.c_uint8)
c_voidp = ctypes.c_void_p


class Status(enum.IntEnum):
    """what a call of the core returns: PWL_STATUS_<name> of cpp/include/pwlsim/c_api.h"""
    OK = 0
    ERR_PWL = 1
    ERR_SINGULAR = 2
    ERR_CHATTERING = 3
    ERR_EV_DENSITY = 4
    ERR_INPUT = 5
    ERR_CONVERGE = 6
    ERR_STRUCTURE = 7
    ERR_SYMMETRY = 8
    ERR_CONSIST = 9
    ERR_INTERNAL = 10
    ERR_NONUNIQUE = 11


def decode_structures(raw_list):
    out = []
    for item in raw_list:
        pend = tuple((str(g), int(v)) for g, v in item.get('pending', ()))
        supp = tuple(str(s) for s in item.get('suppress', ()))
        gates = {str(k): int(v) for k, v in item.get('gates', {}).items()}
        out.append(dict(gates=gates, pending=pend, suppress=supp))
    return out


def raise_status(status, msg, data):
    """the engine error of a status number of the core, with the details of its record (a dict)"""
    if status == Status.ERR_SINGULAR:
        raise SingularConfigError(msg)
    if status == Status.ERR_CHATTERING:
        raise ChatteringError(msg)
    if status == Status.ERR_EV_DENSITY:
        err = EventDensityError(msg)
        top = [((str(t[0]), str(t[1])), int(t[2])) for t in data.get('top', ())]
        err.record_counts(int(data.get('ev_count', 0)),
                          float(data.get('periods', 0.0)),
                          int(data.get('ev_limit', 0)),
                          top)
        raise err
    if status == Status.ERR_INPUT:
        raise InputError(msg)
    if status == Status.ERR_CONVERGE:
        unstable = data.get('unstable')
        if unstable is not None:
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
    if status == Status.ERR_STRUCTURE:
        structs = decode_structures(data.get('structures', ()))
        err = StructureError(msg, structs, data.get('cycle'))
        err.subharmonic = data.get('subharmonic')
        raise err
    if status == Status.ERR_SYMMETRY:
        raise SymmetryError(msg)
    if status == Status.ERR_NONUNIQUE:
        key = data.get('key')
        raise NonUniqueConfigError(msg, data.get('diodes', ()), tuple(int(v) for v in key) if key else None,
                                   data.get('idx', ()))
    if status == Status.ERR_CONSIST:
        key = data.get('key')
        raise ConsistencyError(msg,
                               data.get('diodes', ()),
                               tuple(int(v) for v in key) if key else None,
                               data.get('idx', ()))
    raise PWLError(msg)


def pointer(a):
    """the C pointer to a float64 / int32 array, null for None and an empty one"""
    if a is None or not a.size:
        return None
    return a.ctypes.data_as(c_dptr if a.dtype == np.float64 else c_i32p)


def number(value):
    """a number of the core's JSON text, where null stands for nan"""
    return math.nan if value is None else float(value)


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
        ('G0_tail', c_dptr),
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
    ]


class PwlRunOptions(ctypes.Structure):
    _fields_ = [
        ('reduce', ctypes.c_int32),
        ('hump', ctypes.c_int32),
        ('scan', ctypes.c_int32),
        ('start_fire', ctypes.c_int32),
        ('near_ideal', ctypes.c_int32),
        ('max_same', ctypes.c_int32),
        ('max_cascade', ctypes.c_int32),
        ('max_events', ctypes.c_int32),
        ('max_events_period', ctypes.c_int32),
        ('rec_steps_max', ctypes.c_int32),
        ('loop_jump_rtol', ctypes.c_double),
        ('bisect_rtol', ctypes.c_double),
        ('precision', ctypes.c_int32),        # options.precision_code: 1 required, 2 fast, 3 full; 0 refused
    ]


class PwlRunStart(ctypes.Structure):
    """the start of a run or of a periodic solve; a null pointer or a zero count: not given"""
    _fields_ = [
        ('x0', c_dptr),
        ('key0', c_i32p),
        ('key0_len', ctypes.c_int32),
        ('gv0', c_i32p),
        ('num_pending0', ctypes.c_int32),
        ('pend0_t', c_dptr),
        ('pend0_gate', c_i32p),
        ('pend0_val', c_i32p),
        ('gates_left', ctypes.c_int32),        # gv0 holds the gates before the changes at the start
        ('num_fired', ctypes.c_int32),
        ('fired', c_i32p),                     # (kind, element, sign) of each
        ('num_armed', ctypes.c_int32),         # -1: not a state that a run reached
        ('armed', c_i32p),
        ('num_crossing', ctypes.c_int32),
        ('crossing', c_i32p),
        ('x_low', c_dptr),
    ]


class PwlRunOutput(ctypes.Structure):
    """what a run returns: arrays of the caller, numbers and the metadata text"""
    _fields_ = [
        ('x', c_dptr),
        ('x_start', c_dptr),
        ('dx', c_dptr),
        ('key', c_i32p),
        ('key_start', c_i32p),
        ('gv_end', c_i32p),
        ('gv_next', c_i32p),
        ('Jz', c_dptr),
        ('t_end', ctypes.c_double),
        ('n_ev', ctypes.c_int64),
        ('stiffness', ctypes.c_double),
        ('jcols', ctypes.c_int32),
        ('jac_bad', ctypes.c_int32),
        ('jac_nonsmooth', ctypes.c_int32),
        ('meta_json', ctypes.c_char_p),
    ]


class PwlPeriodicOptions(ctypes.Structure):
    _fields_ = [
        ('tol', ctypes.c_double),
        ('max_iter', ctypes.c_int32),
        ('n_init', ctypes.c_int32),
        ('nsamp', ctypes.c_int32),
        ('record', ctypes.c_int32),
        ('jacobian_exact', ctypes.c_int32),
        ('max_transient', ctypes.c_int32),
        ('nper', ctypes.c_int32),
        ('symmetry_mode', ctypes.c_int32),
        ('origin_mode', ctypes.c_int32),
        ('origin_s', ctypes.c_double),
        ('diagnose_subharmonics', ctypes.c_int32),
        ('t_max', ctypes.c_double),
        ('start', PwlRunStart),                # pending times relative to the start
        ('start_settled', ctypes.c_int32),     # Simulator.steady_start == 'settled'
        ('n_settle', ctypes.c_int32),          # Simulator.n_settle
        ('orbit_any', ctypes.c_int32),         # steady_state(orbit='any')
        ('route_evolve', ctypes.c_int32),      # steady_state(route='evolve')
    ]


class PwlConfiguration(ctypes.Structure):
    """one configuration: its counts and the arrays of the caller (null: not wanted)"""
    _fields_ = [
        ('n_ev', ctypes.c_int32),
        ('n_cons', ctypes.c_int32),
        ('n_free', ctypes.c_int32),
        ('M', c_dptr),
        ('Y', c_dptr),
        ('Cev', c_dptr),
        ('ev_id', c_i32p),
        ('cons_x', c_dptr),
        ('cons_u', c_dptr),
        ('cons_P', c_dptr),
        ('cons_kind', c_i32p),
        ('free', c_dptr),
    ]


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
        _bind_signatures(lib)
        blas_path = _find_openblas_dll()
        rc = lib.pwl_init_blas(blas_path.encode('utf-8'))
        if rc != Status.OK:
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
    lib.pwl_engine_clone_shared.argtypes = [c_voidp]
    lib.pwl_engine_clone_shared.restype = c_voidp
    lib.pwl_engine_destroy.argtypes = [c_voidp]
    lib.pwl_engine_destroy.restype = None
    lib.pwl_engine_last_error.argtypes = [c_voidp]
    lib.pwl_engine_last_error.restype = ctypes.c_char_p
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
        ctypes.c_double, ctypes.c_double,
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
    c_voidpp = ctypes.POINTER(c_voidp)
    c_charpp = ctypes.POINTER(ctypes.c_char_p)
    lib.pwl_engine_run_raw.argtypes = [
        c_voidp, ctypes.POINTER(PwlRunStart), ctypes.c_double, ctypes.c_double,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.POINTER(PwlRunOutput),
    ]
    lib.pwl_engine_run_raw.restype = ctypes.c_int32

    lib.pwl_engine_configuration.argtypes = [c_voidp, c_i32p, ctypes.c_int32, ctypes.POINTER(PwlConfiguration)]
    lib.pwl_engine_configuration.restype = ctypes.c_int32
    lib.pwl_engine_consistent_key.argtypes = [c_voidp, c_dptr, c_i32p, ctypes.c_int32, c_i32p]
    lib.pwl_engine_consistent_key.restype = ctypes.c_int32
    lib.pwl_engine_start_gates.argtypes = [c_voidp, c_dptr, ctypes.c_double, c_i32p, c_i32p]
    lib.pwl_engine_start_gates.restype = ctypes.c_int32

    # Layer 4 Recorded Transient & SimResult API
    lib.pwl_engine_run_recorded.argtypes = [
        c_voidp, ctypes.POINTER(PwlRunStart), ctypes.c_double, ctypes.c_double, c_dptr, ctypes.c_int32,
        c_voidpp, ctypes.POINTER(PwlRunOutput),
    ]
    lib.pwl_engine_run_recorded.restype = ctypes.c_int32

    lib.pwl_result_destroy.argtypes = [c_voidp]
    lib.pwl_result_destroy.restype = None
    lib.pwl_result_last_error.argtypes = [c_voidp]
    lib.pwl_result_last_error.restype = ctypes.c_char_p

    lib.pwl_result_meta.argtypes = [
        c_voidp, c_dptr, c_dptr, c_dptr, c_dptr, c_i32p, c_i32p, c_i32p, c_i32p,
    ]
    lib.pwl_result_meta.restype = ctypes.c_int32

    lib.pwl_result_states.argtypes = [
        c_voidp, c_dptr, c_dptr, c_dptr, c_i32p, c_i32p, c_i32p,
    ]
    lib.pwl_result_states.restype = ctypes.c_int32

    for fn in (lib.pwl_result_integral, lib.pwl_result_integral_sq):
        fn.argtypes = [c_voidp, c_dptr, ctypes.c_double, c_dptr]
        fn.restype = ctypes.c_int32

    lib.pwl_result_integral_prod.argtypes = [
        c_voidp, c_dptr, ctypes.c_double, c_dptr, ctypes.c_double, c_dptr,
    ]
    lib.pwl_result_integral_prod.restype = ctypes.c_int32

    lib.pwl_result_energy_element.argtypes = [c_voidp, ctypes.c_char_p, c_dptr]
    lib.pwl_result_energy_element.restype = ctypes.c_int32
    lib.pwl_result_energies.argtypes = [c_voidp, c_dptr]
    lib.pwl_result_energies.restype = ctypes.c_int32

    lib.pwl_result_wave.argtypes = [c_voidp, c_dptr, ctypes.c_double, ctypes.c_int32, c_dptr, c_dptr]
    lib.pwl_result_wave.restype = ctypes.c_int32
    lib.pwl_result_integral_wave.argtypes = [c_voidp, c_dptr, ctypes.c_double, c_dptr, c_dptr]
    lib.pwl_result_integral_wave.restype = ctypes.c_int32
    lib.pwl_result_value.argtypes = [c_voidp, c_dptr, ctypes.c_double, ctypes.c_int32, c_dptr]
    lib.pwl_result_value.restype = ctypes.c_int32

    lib.pwl_result_peak.argtypes = [
        c_voidp, c_dptr, ctypes.c_double, ctypes.c_int32, ctypes.c_int32,
        c_dptr, c_dptr, c_dptr, c_dptr, c_i32p, c_i32p,
    ]
    lib.pwl_result_peak.restype = ctypes.c_int32
    lib.pwl_result_get_extras.argtypes = [c_voidp]
    lib.pwl_result_get_extras.restype = ctypes.c_int32
    lib.pwl_result_peak_work.argtypes = [c_voidp, ctypes.POINTER(ctypes.c_int64)]
    lib.pwl_result_peak_work.restype = ctypes.c_int32
    lib.pwl_engine_set_extras.argtypes = [c_voidp, ctypes.c_int32]
    lib.pwl_engine_set_extras.restype = ctypes.c_int32
    lib.pwl_set_tunables.argtypes = [c_dptr, ctypes.c_int32]
    lib.pwl_set_tunables.restype = ctypes.c_int32
    lib.pwl_get_tunables.argtypes = [c_dptr, ctypes.c_int32]
    lib.pwl_get_tunables.restype = ctypes.c_int32

    lib.pwl_result_fourier.argtypes = [
        c_voidp, c_dptr, ctypes.c_double, ctypes.c_int32, ctypes.c_double, ctypes.c_int32,
        c_dptr, c_dptr, c_dptr, c_dptr, c_i32p, c_i32p, c_i32p, c_i32p,
    ]
    lib.pwl_result_fourier.restype = ctypes.c_int32

    lib.pwl_result_audit.argtypes = [
        c_voidp, ctypes.c_double, c_dptr, c_dptr, c_dptr, c_dptr, c_dptr, c_dptr, c_i32p, c_i32p, c_i32p, c_i32p,
    ]
    lib.pwl_result_audit.restype = ctypes.c_int32

    lib.pwl_result_split.argtypes = [c_voidp, ctypes.c_int32, c_dptr]
    lib.pwl_result_split.restype = ctypes.c_int32

    lib.pwl_result_configuration.argtypes = [c_voidp, ctypes.c_int32, ctypes.c_int32, ctypes.POINTER(PwlConfiguration)]
    lib.pwl_result_configuration.restype = ctypes.c_int32
    lib.pwl_result_piece_states.argtypes = [c_voidp, ctypes.c_int32, c_dptr, ctypes.c_int32, c_dptr]
    lib.pwl_result_piece_states.restype = ctypes.c_int32
    lib.pwl_result_piece_values.argtypes = [
        c_voidp, ctypes.c_int32, c_dptr, ctypes.c_double, c_dptr, c_dptr, ctypes.c_int32, c_dptr,
    ]
    lib.pwl_result_piece_values.restype = ctypes.c_int32
    lib.pwl_result_save.argtypes = [c_voidp, ctypes.c_char_p, c_i64p]
    lib.pwl_result_save.restype = ctypes.c_int32
    lib.pwl_result_load.argtypes = [ctypes.c_char_p, ctypes.c_int64, c_voidpp]
    lib.pwl_result_load.restype = ctypes.c_int32
    lib.pwl_result_precise_ends.argtypes = [c_voidp, ctypes.c_int32, c_dptr, c_dptr, c_i32p]
    lib.pwl_result_precise_ends.restype = ctypes.c_int32
    lib.pwl_result_sliding_mode.argtypes = [c_voidp, ctypes.c_int32, c_i32p, c_i32p, c_dptr, c_dptr, c_dptr]
    lib.pwl_result_sliding_mode.restype = ctypes.c_int32
    lib.pwl_result_pieces_meta.argtypes = [c_voidp, c_i32p, c_dptr, c_dptr, c_dptr, c_dptr, c_dptr]
    lib.pwl_result_pieces_meta.restype = ctypes.c_int32
    lib.pwl_result_piece_keys.argtypes = [c_voidp, c_i32p]
    lib.pwl_result_piece_keys.restype = ctypes.c_int32
    lib.pwl_result_sample_meta.argtypes = [c_voidp, c_i32p, c_i32p]
    lib.pwl_result_sample_meta.restype = ctypes.c_int32
    lib.pwl_result_sample_grid.argtypes = [c_voidp, c_dptr, c_dptr]
    lib.pwl_result_sample_grid.restype = ctypes.c_int32
    lib.pwl_result_events_data.argtypes = [
        c_voidp, c_dptr, c_i32p, c_dptr, c_dptr, c_dptr, c_dptr, c_dptr, c_dptr, c_charpp,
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
    lib.pwl_engine_steady_state.argtypes = [
        c_voidp, ctypes.POINTER(PwlPeriodicOptions), c_voidpp, c_dptr, c_i32p, c_charpp,
    ]
    lib.pwl_engine_steady_state.restype = ctypes.c_int32
    lib.pwl_engine_steady_state_autonomous.argtypes = [
        c_voidp, ctypes.c_int32, ctypes.c_char_p, ctypes.POINTER(PwlPeriodicOptions),
        c_voidpp, c_dptr, c_i32p, c_dptr, c_charpp,
    ]
    lib.pwl_engine_steady_state_autonomous.restype = ctypes.c_int32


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
