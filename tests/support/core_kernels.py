"""The C++ core's test kernels (`pwl_test_*` of c_api.h) with their signatures, and what a test asks the core about
one configuration.  The library is the one `pwlsim` runs."""
import contextlib
import ctypes

import numpy as np

from pwlsim import _core, engine

_D, _I, _H = _core.c_dptr, _core.c_i32p, _core.c_voidp
_i, _f = ctypes.c_int32, ctypes.c_double

# pwl_test_<name>: argument types (every one returns a status, 0 = success)
SIGNATURES = dict(
    expm_e=[_D, _i, _i, _f, _i, _D],
    expm_e_complex=[_D, _i, _f, _D],
    balanced_flow=[_D, _i, _I, _I, _D, _D],
    increment_flow=[_D, _i, _D, _i, _D, _I],
    increment_moments=[_D, _i, _f, _i, _D, _D],
    refined_increment_mean=[_D, _i, _f, _D],
    lu_solve=[_D, _i, _D, _i, _D, _D, _I],
    pivots_tiesafe=[_D, _i, _i, _f, _I, _I],
    qr_pivoted=[_D, _i, _i, _D, _D, _I],
    eigvals=[_D, _i, _D],
    sym_eigh=[_D, _i, _D, _D],
    balance_scale=[_D, _i, _D, _D],
    lstsq=[_D, _i, _i, _D, _i, _D],
    zlu_solve=[_D, _i, _D, _i, _i, _D, _I],
    lookup_config=[_H, _I, _i, _I, _D, _D, _D, _I, _D, _D, _D, _I, _D, _D, _I, _D, _D],
    pair_kernel=[_i, _I, _D, _D],
    certified_solve=[_H, _I, _i, _D, _D, _i, _D, _D, _I],
)


def declare(lib):
    """the signatures of the test kernels on a loaded core library"""
    for name, argtypes in SIGNATURES.items():
        kernel = getattr(lib, 'pwl_test_' + name)
        kernel.argtypes, kernel.restype = argtypes, ctypes.c_int32
    return lib


def library():
    return declare(_core.get_lib())


def exponential(matrix, width, levels=None):
    """e^(M width) - 1 by the core's kernel, real or complex; with levels the list for width, width / 2, .. width / 2^levels"""
    lib, n = library(), len(matrix)
    if np.iscomplexobj(matrix):
        parts, out = np.ascontiguousarray(matrix, dtype=complex).view(float), np.empty((n, 2 * n))
        assert lib.pwl_test_expm_e_complex(_core.pointer(parts), n, width, _core.pointer(out)) == 0, lib.pwl_last_error_message()
        return out.view(complex)
    out = np.empty(((levels or 0) + 1, n, n))
    assert lib.pwl_test_expm_e(_core.pointer(np.ascontiguousarray(matrix, dtype=float)), n, n, width, levels or 0,
                               _core.pointer(out)) == 0, lib.pwl_last_error_message()
    return out[0] if levels is None else out


def engine_handle(sim):
    """the handle of the simulator's own C++ engine, brought up to date with its circuit and settings"""
    sim._check()
    return sim._synced_engine().handle


def run_options(sim):
    """the run options the simulator states on its engine"""
    return _core.PwlRunOptions(*engine.Engine.run_options(sim))


@contextlib.contextmanager
def bare_engine(sim):
    """the handle of an engine that holds the network of `sim` and nothing else: no run options, no precision"""
    lib = library()
    description, keep = engine.pack_net_desc(sim.net)
    handle = lib.pwl_engine_create(ctypes.byref(description), None)
    assert handle, lib.pwl_last_error_message()
    try:
        yield handle
    finally:
        lib.pwl_engine_destroy(handle)


def lookup_configuration(handle, key, net):
    """(status, message, configuration) of a configuration key on an engine of the network `net`: the matrices,
    constraint rows and projector, base step, level count and the first level table (top rows)"""
    lib = library()
    n, N = net.n, net.N
    k = np.asarray(key, dtype=np.int32)
    ints = {name: ctypes.c_int32(0) for name in ('alg_id', 'n_cons', 'n_ev', 'L')}
    reals = {name: ctypes.c_double(0.0) for name in ('rcond', 'h', 'rho')}
    M, E0 = np.empty((n, N)), np.empty((n, N))
    Y = np.empty((net.n_out, N))
    cons_x, cons_P = np.empty((n, n)), np.empty((n, n))
    cons_u = np.empty((n, max(1, N - n)))
    Cev = np.empty((len(key) * 2 + 16, N))

    def ptr(a):
        return a.ctypes.data_as(_D if a.dtype == np.float64 else _I) if a.size else None

    rc = lib.pwl_test_lookup_config(
        handle, ptr(k), len(k), ctypes.byref(ints['alg_id']), ctypes.byref(reals['rcond']), ptr(M), ptr(Y),
        ctypes.byref(ints['n_cons']), ptr(cons_x), ptr(cons_u), ptr(cons_P), ctypes.byref(ints['n_ev']), ptr(Cev),
        ctypes.byref(reals['h']), ctypes.byref(ints['L']), ctypes.byref(reals['rho']), ptr(E0))
    if rc != 0:
        return rc, lib.pwl_engine_last_error(handle).decode('utf-8', errors='replace'), None
    r = ints['n_cons'].value
    return 0, '', dict(
        n_cons=r, h=reals['h'].value, L=ints['L'].value, M=M, Y=Y, E0=E0,
        cons_x=cons_x.ravel()[:r * n].reshape(r, n), cons_u=cons_u.ravel()[:r * (N - n)].reshape(r, N - n),
        cons_P=cons_P.ravel()[:n * r].reshape(n, r), Cev=Cev.ravel()[:ints['n_ev'].value * N].reshape(-1, N))
