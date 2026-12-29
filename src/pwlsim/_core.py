"""C ABI declarations, library loading and core identity."""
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

_ABI = 17                                # the core interface this binding is written for (pwl_abi_version)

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
    ]


class PwlCacheSettings(ctypes.Structure):
    """the settings of the scope 'cache' and the triggers"""
    _fields_ = [
        ('precision', ctypes.c_int32),
        ('reduce', ctypes.c_int32),
        ('h_base', ctypes.c_double),
        ('n_osc', ctypes.c_double),
        ('levels', ctypes.c_int32),
        ('chunk', ctypes.c_int32),
        ('cache_mb', ctypes.c_double),
        ('alg_mb', ctypes.c_double),
        ('num_triggers', ctypes.c_int32),
        ('trig_coefs', c_dptr),
        ('trig_consts', c_dptr),
        ('trig_dirs', c_i32p),
        ('trig_gates', c_i32p),
        ('trig_values', c_i32p),
        ('trig_delays', c_dptr),
        ('trig_names_z', ctypes.c_char_p),
    ]


class PwlRunOptions(ctypes.Structure):
    _fields_ = [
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
    ]


class PwlStats(ctypes.Structure):
    """the counters of an engine; from solves on those of the instantaneous solver"""
    _fields_ = [
        *((name, ctypes.c_int64) for name in ('n_alg', 'n_dyn', 'n_events', 'n_runs', 'start_jumps', 'near_ideal', 'configs')),
        *((name, ctypes.c_double) for name in ('t_alg', 't_dyn', 't_simulated', 'drift_max')),
        *((name, ctypes.c_int64) for name in ('solves', 'pivots', 'exchanges', 'exact', 'window',
                                              'max_level', 'jumps', 'checks', 'searched')),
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
        ('steady_start', ctypes.c_int32),     # Simulator.steady_start == 'settled'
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
        build = json.loads(lib.pwl_build_info().decode('utf-8'))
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
            raise FileNotFoundError('pwlsim: the C++ core %s is not there: build it with build.ps1 (Windows) or '
                                    'build.sh (Linux) in the source tree' % path)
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


# The functions of cpp/include/pwlsim/c_api.h: their argument types, and the return type of those that return no status
_i, _f, _S, _P = ctypes.c_int32, ctypes.c_double, ctypes.c_char_p, ctypes.POINTER
_H, _D, _I, _L = c_voidp, c_dptr, c_i32p, c_i64p
_HH, _SS = _P(c_voidp), _P(ctypes.c_char_p)
SIGNATURES = dict(
    pwl_build_info=[],
    pwl_abi_version=[],
    pwl_last_error_message=[],
    pwl_init_blas=[_S],
    pwl_blas_is_ilp64=[],
    pwl_blas_loaded_path=[],
    pwl_timers_enable=[_i],
    pwl_timers_reset=[],
    pwl_timers_json=[],
    pwl_engine_create=[_P(PwlNetDesc), _P(PwlCacheSettings), _H],
    pwl_engine_set_cache=[_H, _P(PwlCacheSettings)],
    pwl_engine_share_cache=[_H, _H],
    pwl_engine_destroy=[_H],
    pwl_engine_last_error=[_H],
    pwl_engine_error_details_json=[_H],
    pwl_engine_clear_cache=[_H],
    pwl_engine_trim_cache=[_H],
    pwl_engine_cache_stats_json=[_H, _SS],
    pwl_engine_get_stats=[_H, _P(PwlStats)],
    pwl_engine_set_active_elements=[_H, _i],
    pwl_engine_get_scales=[_H, _D, _D, _D, _I, _I],
    pwl_engine_set_sources=[_H, _D, _i],
    pwl_engine_set_generators=[_H, _i, _I, _I, _I, _D, _D, _D, _I, _I, _I, _I, _I, _D, _D, _I, _D, _I, _D, _D],
    pwl_engine_set_conservation_graph=[_H, _i, _S, _i, _I, _I, _I, _I, _i, _I, _I, _I, _D, _i, _I, _I, _I, _I, _I, _I, _D,
                                       _S],
    pwl_engine_set_held_registers=[_H, _i, _I, _S],
    pwl_engine_set_mode_blocks=[_H, _i, _I, _D, _S],
    pwl_engine_set_discrete=[_H, _I, _i, _D, _i],
    pwl_engine_set_timing=[_H, _f, _f, _I, _i, _D, _I, _I, _i],
    pwl_engine_set_run_options=[_H, _P(PwlRunOptions)],
    pwl_engine_run_raw=[_H, _P(PwlRunStart), _f, _f, _i, _i, _i, _P(PwlRunOutput)],
    pwl_engine_configuration=[_H, _I, _i, _P(PwlConfiguration)],
    pwl_engine_consistent_key=[_H, _D, _I, _i, _I],
    pwl_engine_start_gates=[_H, _D, _f, _I, _I],
    pwl_engine_run_recorded=[_H, _P(PwlRunStart), _f, _f, _D, _i, _HH, _P(PwlRunOutput)],
    pwl_result_destroy=[_H],
    pwl_result_last_error=[_H],
    pwl_result_meta=[_H, _D, _D, _D, _D, _I, _I, _I, _I],
    pwl_result_states=[_H, _D, _D, _D, _I, _I, _I],
    pwl_result_integral=[_H, _D, _f, _D],
    pwl_result_integral_sq=[_H, _D, _f, _D],
    pwl_result_integral_prod=[_H, _D, _f, _D, _f, _D],
    pwl_result_energy_element=[_H, _S, _D],
    pwl_result_energies=[_H, _D],
    pwl_result_wave=[_H, _D, _f, _i, _D, _D],
    pwl_result_integral_wave=[_H, _D, _f, _D, _D],
    pwl_result_value=[_H, _D, _f, _i, _D],
    pwl_result_peak=[_H, _D, _f, _i, _i, _D, _D, _D, _D, _I, _I],
    pwl_result_get_extras=[_H],
    pwl_result_peak_work=[_H, _L],
    pwl_engine_set_extras=[_H, _i],
    pwl_set_tunables=[_D, _i],
    pwl_get_tunables=[_D, _i],
    pwl_result_fourier=[_H, _D, _f, _i, _f, _i, _D, _D, _D, _D, _I, _I, _I, _I],
    pwl_result_audit=[_H, _f, _D, _D, _D, _D, _D, _D, _I, _I, _I, _I],
    pwl_result_split=[_H, _i, _D],
    pwl_result_configuration=[_H, _i, _i, _P(PwlConfiguration)],
    pwl_result_piece_states=[_H, _i, _D, _i, _D],
    pwl_result_piece_values=[_H, _i, _D, _f, _D, _D, _i, _D],
    pwl_result_save=[_H, _S, _L],
    pwl_result_load=[_S, ctypes.c_int64, _HH],
    pwl_result_sliding_keys=[_H, _i, _I, _I],
    pwl_result_pieces_meta=[_H, _I, _D, _D, _D, _D, _D],
    pwl_result_piece_keys=[_H, _I],
    pwl_result_sample_meta=[_H, _I, _I],
    pwl_result_sample_grid=[_H, _D, _D],
    pwl_result_events_data=[_H, _D, _I, _D, _D, _D, _D, _D, _D, _SS],
    pwl_engine_set_symmetry=[_H, _D, _I, _I, _I, _I, _I, _I],
    pwl_engine_clear_symmetry=[_H],
    pwl_engine_check_symmetry_trajectory=[_H, _D, _i, _D, _SS],
    pwl_engine_steady_state=[_H, _P(PwlPeriodicOptions), _HH, _D, _I, _SS],
    pwl_engine_steady_state_autonomous=[_H, _i, _S, _P(PwlPeriodicOptions), _HH, _D, _I, _D, _SS],
)
RETURNS = dict(pwl_build_info=_S,
               pwl_last_error_message=_S, pwl_blas_loaded_path=_S, pwl_timers_enable=None, pwl_timers_reset=None,
               pwl_timers_json=_S, pwl_engine_create=_H, pwl_engine_destroy=None, pwl_engine_last_error=_S,
               pwl_engine_error_details_json=_S, pwl_result_destroy=None, pwl_result_last_error=_S)


def _bind_signatures(lib) -> None:
    for name, arguments in SIGNATURES.items():
        function = getattr(lib, name)
        function.argtypes, function.restype = arguments, RETURNS.get(name, _i)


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
