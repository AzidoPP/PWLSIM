from .netlist import gate_snapshot
import math
import numpy as np
import time
from .errors import PWLError


# =============================================================================================
# parallel sweeps: process pool with one Simulator (configuration cache) per worker
# =============================================================================================
class SweepFailure(object):
    """placeholder result of a sweep point whose solve raised: index, point, error (exception type
    name), message, traceback (tail).  bool(SweepFailure) is False."""

    def __init__(self, index, point, error, message, traceback=''):
        self.index = index
        self.point = point
        self.error = error
        self.message = message
        self.traceback = traceback

    def __bool__(self):
        return False

    def __repr__(self):
        return 'SweepFailure(%r, %s: %s)' % (self.index, self.error, str(self.message)[:160])


def _sweep_resolve(spec):
    """a callable from a callable, (path, name) or 'path/to/file.py:name' (imported by path, so that
    worker processes can load functions of scripts that are not importable by module name)"""
    if spec is None or callable(spec):
        return spec
    import os
    import sys
    if isinstance(spec, (tuple, list)) and len(spec) == 2:
        path, name = spec
    else:
        path, sep, name = str(spec).rpartition(':')
        if not sep or not path or not name:
            raise PWLError("sweep: functions are given as callables, (path, name) or 'path.py:name', "
                           "not %r" % (spec,))
    import hashlib
    import importlib.util
    path = os.path.abspath(path)
    if not os.path.isfile(path):
        raise PWLError('sweep: no file %r' % path)
    mod_name = '_pwlsim_sweep_%s_%s' % (hashlib.md5(path.encode('utf-8')).hexdigest()[:8],
                                        os.path.splitext(os.path.basename(path))[0])
    mod = sys.modules.get(mod_name)
    if mod is None:
        _SiblingFinder.add(os.path.dirname(path))   # sibling imports of that module
        sp_ = importlib.util.spec_from_file_location(mod_name, path)
        mod = importlib.util.module_from_spec(sp_)
        sys.modules[mod_name] = mod
        try:
            sp_.loader.exec_module(mod)
        except BaseException:
            del sys.modules[mod_name]
            raise
    if not hasattr(mod, name):
        raise PWLError('sweep: %s has no attribute %r' % (path, name))
    return getattr(mod, name)


class _SiblingFinder:
    """Import finder of the folders of functions loaded by path (_sweep_resolve): a top-level import inside such a
    module finds the modules next to it ahead of the import path (built-in and frozen modules stay first; of two
    folders the one added later is searched first)."""
    folders = []

    @classmethod
    def add(cls, folder):
        import importlib.machinery
        import sys
        if folder not in cls.folders:
            cls.folders.insert(0, folder)
        if cls not in sys.meta_path:
            finders = sys.meta_path
            at = finders.index(importlib.machinery.PathFinder) if importlib.machinery.PathFinder in finders else 0
            finders.insert(at, cls)

    @classmethod
    def find_spec(cls, name, path=None, target=None):
        if path is not None or not cls.folders:
            return None
        import importlib.machinery
        return importlib.machinery.PathFinder.find_spec(name, list(cls.folders))

    @classmethod
    def invalidate_caches(cls):
        return None


def _sweep_sim(ctx):
    """the Simulator of a sweep context: ctx itself, ctx[0] of a tuple / list or ctx['sim']"""
    if isinstance(ctx, Simulator):
        return ctx
    if isinstance(ctx, (tuple, list)) and ctx and isinstance(ctx[0], Simulator):
        return ctx[0]
    if isinstance(ctx, dict) and isinstance(ctx.get('sim'), Simulator):
        return ctx['sim']
    return None


def _sweep_setup(W, build, solve, measure):
    """build the context once (worker initializer / in-process pool); errors are kept and reported
    per point instead of breaking the pool"""
    import os
    W.clear()
    W['pid'] = os.getpid()
    t0 = time.perf_counter()
    try:
        W['solve'] = _sweep_resolve(solve)
        W['measure'] = _sweep_resolve(measure)
        W['ctx'] = _sweep_resolve(build)()
    except Exception as err:                        # noqa: BLE001 - reported with every point
        import traceback
        W['error'] = '%s: %s' % (type(err).__name__, err)
        W['traceback'] = traceback.format_exc()[-1500:]
    W['t_build'] = time.perf_counter() - t0
    W['warm'] = None
    W['points'] = 0


def _sweep_init(build, solve, measure):
    _sweep_setup(_SWEEP_W, build, solve, measure)


def _sweep_copy(v):
    """independent copy of an element value / parameter (arrays, lists of tuples, numbers)"""
    if isinstance(v, np.ndarray):
        return v.copy()
    if isinstance(v, list):
        return [tuple(x) if isinstance(x, tuple) else x for x in v]
    return v


def _sweep_same(a, b):
    try:
        if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            return np.array_equal(np.asarray(a), np.asarray(b))
        return a == b
    except Exception:                                # noqa: BLE001 - incomparable: treat as changed
        return False


def exact_sweep_value(a, b):
    try:
        if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            x, y = np.asarray(a), np.asarray(b)
            if x.dtype.kind in 'fc' or y.dtype.kind in 'fc':
                return x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes()
            return np.array_equal(x, y)
        if isinstance(a, (float, np.floating)) or isinstance(b, (float, np.floating)):
            return np.float64(a).tobytes() == np.float64(b).tobytes()
        if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
            return len(a) == len(b) and all(exact_sweep_value(x, y) for x, y in zip(a, b))
        return a == b
    except Exception:                                # noqa: BLE001 - incomparable: treat as changed
        return False


class SweepState:
    """Absolute build-point values retained across a worker's successive maps."""
    def __init__(self, baseline):
        self.baseline = baseline


def _sweep_apply(sim, p, T, gates):
    """set the values of a sweep point on the worker's circuit.  A point is absolute: every element
    value / parameter and the timing that an earlier point of this worker changed but this point
    does not list is first restored to its build() value (recorded before the first change), so
    the result of a point does not depend on which points the worker solved before it."""
    ckt = sim.ckt
    same_value = exact_sweep_value if sim.track_gate_edits else _sweep_same
    base = None if sim.sweep_state is None else sim.sweep_state.baseline
    if base is None:
        if sim.track_gate_edits:
            schedule = getattr(sim.timing, 'compiled_inputs', None)
            if schedule is None:
                schedule = gate_snapshot(sim.gates, sim.net.gate_names)
                sim.timing.compiled_inputs = schedule
            initial = gate_snapshot(sim.gates, sim.gates or {}) if sim.gates is not None else None
            if initial is not None:
                initial.update(schedule)
            base = dict(el={}, T=sim.T, gates=initial)
        else:
            base = dict(el={}, T=sim.T, gates=sim.gates)
        sim.sweep_state = SweepState(base)
    listed = set()
    for name, val in p.items():
        if name not in ckt:
            raise PWLError('sweep point: unknown element %r' % name)
        if isinstance(val, dict):
            listed.update((name, k) for k in val)
        else:
            listed.add((name, None))
    for (name, k), orig in list(base['el'].items()):
        if (name, k) in listed:
            continue
        el = ckt[name]
        if k is None:
            if not same_value(el.val, orig):
                ckt.set(name, _sweep_copy(orig))
        elif not same_value(el.p.get(k), orig):
            ckt.set(name, **{k: _sweep_copy(orig)})
    for name, val in p.items():
        el = ckt[name]
        if isinstance(val, dict):
            for k in val:
                if k not in el.p:
                    raise PWLError('%s has no parameter %r (parameters: %s)' % (name, k, sorted(el.p)))
                base['el'].setdefault((name, k), _sweep_copy(el.p[k]))
            ckt.set(name, **val)
        else:
            base['el'].setdefault((name, None), _sweep_copy(el.val))
            ckt.set(name, val)
    T_ = base['T'] if T is None else float(T)
    g_ = gates(T_) if callable(gates) else (gates if gates is not None else base['gates'])
    if not sim.track_gate_edits:
        if T_ != sim.T or g_ is not sim.gates:
            sim.set_timing(T_, g_)
        return
    wanted = gate_snapshot(g_, sim.net.gate_names)
    compiled_gates = getattr(sim.timing, 'compiled_inputs', None)
    if gates is None:
        if T_ == sim.T and wanted == compiled_gates == gate_snapshot(sim.gates, sim.net.gate_names):
            return
        g_ = dict(g_) if g_ is not None else None
        sim.set_timing(T_, g_)
    elif T_ != sim.T or g_ is not sim.gates or compiled_gates != wanted:
        sim.set_timing(T_, g_)


def _sweep_default_solve(ctx, point, warm, measure):
    """default solve: a point is a dict {element: value (ckt.set) or {param: value} (ckt.set(name,
    **params)), 'T': period, 'gates': schedule or callable(T) -> schedule, 'kw': steady_state
    keyword arguments}, absolute with respect to the build() circuit (values changed by earlier
    points and not listed are restored first); warm start from the previous point of the chain"""
    sim = _sweep_sim(ctx)
    if sim is None:
        raise PWLError('sweep: the default solve needs build() to return a Simulator, (Simulator, ...) '
                       "or {'sim': Simulator, ...}; pass solve= otherwise")
    if not isinstance(point, dict):
        raise PWLError("sweep: with the default solve a point is a dict {element: value, 'T': ..., "
                       "'gates': ..., 'kw': {...}}, not %r" % (point,))
    p = dict(point)
    kw = dict(p.pop('kw', None) or {})
    T = p.pop('T', None)
    gates = p.pop('gates', None)
    _sweep_apply(sim, p, T, gates)
    if warm:
        for k_, v_ in warm.items():
            kw.setdefault(k_, v_)
    res = sim.steady_state(**kw)
    rec = kw.get('record', True)
    if rec:
        x0, k0, info = res.x0, res.key_start, res.info
    else:
        x0, k0, info = res
    warm_new = dict(x0=np.array(x0, float), key0=tuple(k0))
    if sim.triggers:
        if info.get('gv0') is not None:
            warm_new['gv0'] = info['gv0']
        if info.get('pending'):
            warm_new['pending0'] = info['pending']
        if info.get('suppress'):
            warm_new['suppress0'] = info['suppress']
    if measure is not None:
        out = measure(res, point)
    else:
        out = dict(x0=np.array(x0, float), key0=tuple(int(v) for v in k0))
        for k_ in ('iterations', 'residual', 'error_estimate', 'events_per_period', 'cpu_total_s',
                   'period'):
            if k_ in info:
                out[k_] = info[k_]
        if rec:
            out['losses'] = res.losses()
            out['balance'] = res.balance()
    return out, warm_new


def _sweep_chain(W, items, warm_mode):
    """solve the points of one chain in order (warm start from the previous point of the chain, or
    with warm_mode 'carry' also from the last point this worker solved); -> [(index, result, info)]"""
    out = []
    if 'error' in W:
        for (i, p) in items:
            out.append((i, SweepFailure(i, p, 'BuildError', W['error'], W.get('traceback', '')),
                        dict(pid=W['pid'], cpu_s=0.0, configs_built=None, cache=None,
                             t_build=W['t_build'])))
        return out
    ctx, solve, measure = W['ctx'], W['solve'], W['measure']
    sim = _sweep_sim(ctx)
    warm = W.get('warm') if warm_mode == 'carry' else None
    for (i, p) in items:
        t0 = time.perf_counter()
        n0 = sim.stats['n_alg'] if sim is not None else 0
        try:
            if solve is not None:
                res, warm_new = solve(ctx, p, warm)
            else:
                res, warm_new = _sweep_default_solve(ctx, p, warm, measure)
            warm = warm_new if warm_mode else None
        except Exception as err:                    # noqa: BLE001 - one failed point
            import traceback
            res = SweepFailure(i, p, type(err).__name__, str(err), traceback.format_exc()[-1500:])
            warm = None
        W['points'] += 1
        out.append((i, res, dict(pid=W['pid'], cpu_s=time.perf_counter() - t0,
                                 configs_built=(sim.stats['n_alg'] - n0) if sim is not None else None,
                                 cache=sim.configuration_count() if sim is not None else None,
                                 t_build=W['t_build'], worker_points=W['points'])))
    W['warm'] = warm
    return out


def _sweep_task(task):
    return _sweep_chain(_SWEEP_W, task[0], task[1])


def _sweep_thread_task(worker_queue, task):
    import threading
    w = worker_queue.get()
    try:
        rows = _sweep_chain(w, task[0], task[1])
        tid = threading.get_ident()
        for (_i, _r, d) in rows:
            d['tid'] = tid
        return rows
    finally:
        worker_queue.put(w)


class SweepPool(object):
    """worker pool for sweeps of one circuit that keeps ONE Simulator per worker: the
    circuit is built once per worker (build()), and that Simulator -- with its caches of
    configurations (MNA solve, index reduction, exponentials) -- serves every point the worker solves.
    Points are solved in chains (default: contiguous blocks, about two per worker) with warm starts
    (continuation) from the previous point of the chain.

    mode:
      'process' (default): independent worker processes (spawn).
      'thread' : shared-cache C++ thread pool (zero spawn overhead; threads share one
                 thread-safe C++ ConfigurationCache and FactorCache while keeping independent
                 Python Circuit/Simulator instances).
      'auto'   : 'thread' when workers > 1 and C++ backend is active, else 'process'."""

    def __init__(self, build, workers=2, solve=None, measure=None, start_method='spawn', mode='process'):
        self.workers = max(1, int(workers))
        self._ex = None
        self._local = None
        self._thread_queue = None
        self._root_sim = None
        if self.workers == 1:
            self.mode = 'local'
            self._local = {}
            _sweep_setup(self._local, build, solve, measure)
            return
        resolved_mode = str(mode).strip().lower()
        if resolved_mode == 'auto':
            from ._cpp_backend import resolve_backend
            resolved_mode = 'thread' if resolve_backend() == 'cpp' else 'process'
        if resolved_mode not in ('process', 'thread'):
            raise PWLError("SweepPool: mode must be 'process', 'thread', or 'auto', not %r" % (mode,))
        self.mode = resolved_mode
        import os
        for k_ in ('MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS'):
            os.environ.setdefault(k_, '1')
        if resolved_mode == 'thread':
            import queue
            from concurrent.futures import ThreadPoolExecutor
            from .instrument import blas_check
            blas_check(fix=True)
            q = queue.Queue()
            w0 = {}
            _sweep_setup(w0, build, solve, measure)
            root_cpp = None
            sim0 = _sweep_sim(w0.get('ctx'))
            if sim0 is not None and sim0._use_cpp():
                root_cpp = sim0._get_cpp()
                self._root_sim = sim0
            q.put(w0)
            for _ in range(self.workers - 1):
                wk = {}
                _sweep_setup(wk, build, solve, measure)
                simk = _sweep_sim(wk.get('ctx'))
                if root_cpp is not None and simk is not None and simk._use_cpp():
                    simk._attach_shared_cpp(root_cpp)
                q.put(wk)
            self._thread_queue = q
            self._ex = ThreadPoolExecutor(max_workers=self.workers)
            return
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        self._ex = ProcessPoolExecutor(max_workers=self.workers, mp_context=mp.get_context(start_method),
                                       initializer=_sweep_init, initargs=(build, solve, measure))

    def map(self, points, groups=None, warm=True, chunk=None, info=False):
        """solve the points.  groups: list of chains (lists of point indices, each index once) solved
        in order within one worker; default: contiguous blocks of `chunk` points (default
        ceil(n / (2 workers))).  warm: True (warm start within a chain), 'carry' (also from the
        worker's previous chain), False (cold starts; the caches are still used).  Returns the
        results in the order of the points; with info=True also per-point dicts (pid, cpu_s,
        configs_built, cache, t_build, worker_points)."""
        pts = list(points)
        n = len(pts)
        if groups is None:
            size = int(chunk) if chunk else max(1, int(math.ceil(n / (2.0 * self.workers))))
            groups = [list(range(i, min(i + size, n))) for i in range(0, n, size)]
        else:
            groups = [list(g) for g in groups]
            flat = sorted(i for g in groups for i in g)
            if flat != list(range(n)):
                raise PWLError('SweepPool.map: groups must contain every point index exactly once')
        tasks = [([(i, pts[i]) for i in g], warm) for g in groups if g]
        res = [None] * n
        inf = [None] * n
        if self._local is not None:
            for t in tasks:
                for (i, r, d) in _sweep_chain(self._local, t[0], t[1]):
                    res[i], inf[i] = r, d
        else:
            if self._ex is None:
                raise PWLError('SweepPool is closed')
            from concurrent.futures import as_completed
            if self._thread_queue is not None:
                futs = [self._ex.submit(_sweep_thread_task, self._thread_queue, t) for t in tasks]
            else:
                futs = [self._ex.submit(_sweep_task, t) for t in tasks]
            for fu in as_completed(futs):
                for (i, r, d) in fu.result():
                    res[i], inf[i] = r, d
        return (res, inf) if info else res

    def close(self, cancel=False):
        if self._ex is not None:
            if cancel:
                self._ex.shutdown(wait=False, cancel_futures=True)
            else:
                self._ex.shutdown(wait=True)
            self._ex = None
        self._thread_queue = None
        self._root_sim = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close(cancel=exc_type is not None)
        return False


def sweep(build, points, workers=2, solve=None, measure=None, groups=None, warm=True, chunk=None,
          info=False, start_method='spawn', mode='process'):
    """one-shot SweepPool(build, workers, solve, measure, mode=...).map(points, groups, warm, chunk, info)"""
    with SweepPool(build, workers=workers, solve=solve, measure=measure,
                   start_method=start_method, mode=mode) as pool:
        return pool.map(points, groups=groups, warm=warm, chunk=chunk, info=info)
