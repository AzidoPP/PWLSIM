"""The C++ core's test kernels (`pwl_test_*` of c_api.h) with their signatures, and what a test asks the core about
one configuration.  The library is the one `pwlsim` runs."""
import contextlib
import ctypes

import numpy as np

from pwlsim import _cpp_backend as cb

_D, _I, _H = cb.c_dptr, cb.c_i32p, cb.c_voidp
_i, _f = ctypes.c_int32, ctypes.c_double

# pwl_test_<name>: argument types (every one returns a status, 0 = success)
SIGNATURES = dict(
    expm_e=[_D, _i, _i, _f, _i, _i, _D],
    psi1_taylor_top=[_D, _i, _i, _f, _D],
    build_first_integrals_top=[_D, _i, _i, _f, _i, _D],
    expm_e_complex=[_D, _i, _f, _D],
    balanced_flow=[_D, _i, _I, _I, _D, _D],
    increment_flow=[_D, _i, _D, _i, _D, _I],
    increment_moments=[_D, _i, _f, _i, _D, _D],
    refined_increment_mean=[_D, _i, _f, _D],
    lu_solve=[_D, _i, _D, _i, _D, _D, _I],
    null_left=[_D, _i, _i, _f, _D, _I],
    null_right=[_D, _i, _i, _f, _D, _I],
    pivots_tiesafe=[_D, _i, _i, _f, _I, _I],
    qr_pivoted=[_D, _i, _i, _D, _D, _I],
    eigvals=[_D, _i, _D],
    sym_eigh=[_D, _i, _D, _D],
    balance_scale=[_D, _i, _D, _D],
    lstsq=[_D, _i, _i, _D, _i, _D],
    zlu_solve=[_D, _i, _D, _i, _i, _D, _I],
    lookup_config=[_H, _I, _i, _I, _D, _D, _D, _I, _D, _D, _D, _I, _D, _D, _I, _D, _D, _D],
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
    return declare(cb.get_lib())


def engine_handle(sim):
    """the handle of the simulator's own C++ engine, brought up to date with its circuit and settings"""
    sim._check()
    return sim._get_cpp().handle


def run_options(sim):
    """the run options the simulator states on its engine"""
    return cb.PwlRunOptions(*sim._get_cpp()._run_opts_tuple(sim))


@contextlib.contextmanager
def bare_engine(sim):
    """the handle of an engine that holds the network of `sim` and nothing else: no run options, no precision"""
    lib = library()
    description, keep = cb.pack_net_desc(sim.net)
    handle = lib.pwl_engine_create(ctypes.byref(description), None)
    assert handle, lib.pwl_last_error_message()
    try:
        yield handle
    finally:
        lib.pwl_engine_destroy(handle)


def result_value(result, expr, t):
    """output expression of a C++ result at a time inside its record (pwl_result_value)"""
    c, c0 = result._coef_arr(expr)
    value = ctypes.c_double()
    rc = result._lib.pwl_result_value(result._handle, c.ctypes.data_as(_D), c0, float(t), ctypes.byref(value))
    assert rc == 0, rc
    return value.value


def lookup_configuration(handle, key, net):
    """(status, message, configuration) of a configuration key on an engine of the network `net`: the matrices,
    constraint rows and projector, base step, level count and the first level table and first integral (top rows)"""
    lib = library()
    n, N = net.n, net.N
    k = np.asarray(key, dtype=np.int32)
    ints = {name: ctypes.c_int32(0) for name in ('alg_id', 'n_cons', 'n_ev', 'L')}
    reals = {name: ctypes.c_double(0.0) for name in ('rcond', 'h', 'rho')}
    M, E0, psi = (np.empty((n, N)) for _ in range(3))
    Y = np.empty((net.n_out, N))
    cons_x, cons_P = np.empty((n, n)), np.empty((n, n))
    cons_u = np.empty((n, max(1, N - n)))
    Cev = np.empty((len(key) * 2 + 16, N))

    def ptr(a):
        return a.ctypes.data_as(_D if a.dtype == np.float64 else _I) if a.size else None

    rc = lib.pwl_test_lookup_config(
        handle, ptr(k), len(k), ctypes.byref(ints['alg_id']), ctypes.byref(reals['rcond']), ptr(M), ptr(Y),
        ctypes.byref(ints['n_cons']), ptr(cons_x), ptr(cons_u), ptr(cons_P), ctypes.byref(ints['n_ev']), ptr(Cev),
        ctypes.byref(reals['h']), ctypes.byref(ints['L']), ctypes.byref(reals['rho']), ptr(E0), ptr(psi))
    if rc != 0:
        return rc, lib.pwl_engine_last_error(handle).decode('utf-8', errors='replace'), None
    r = ints['n_cons'].value
    return 0, '', dict(
        n_cons=r, h=reals['h'].value, L=ints['L'].value, M=M, Y=Y, E0=E0, psi1=psi,
        cons_x=cons_x.ravel()[:r * n].reshape(r, n), cons_u=cons_u.ravel()[:r * (N - n)].reshape(r, N - n),
        cons_P=cons_P.ravel()[:n * r].reshape(n, r), Cev=Cev.ravel()[:ints['n_ev'].value * N].reshape(-1, N))
