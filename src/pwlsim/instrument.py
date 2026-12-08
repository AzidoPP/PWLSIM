import collections
import functools
import math
import os
import sys
import time
import itertools
from .provenance import execution_stamp
import warnings

# single-threaded BLAS: OpenBLAS commits ~2.4 GB of private memory at the first numpy import
# when the thread variables are unset (20 threads x 128 MB buffers on this machine); setting them later does not
# release it.  setdefault here covers scripts that import pwlsim before numpy; a script that imports numpy first
# must set them itself (blas_check() reports it).
_NUMPY_PRELOADED = 'numpy' in sys.modules
for _k in ('MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_k, '1')

import numpy as np


class _LazyLapack:
    """scipy.linalg.lapack, imported on first use (scipy.linalg costs ~0.18 s of import time; the thread variables
    above are set before it loads its OpenBLAS)"""
    def __getattr__(self, name):
        from scipy.linalg import lapack
        return getattr(lapack, name)


_lapack = _LazyLapack()

__all__ = ['Circuit', 'Simulator', 'Result', 'PWLError', 'SingularConfigError', 'ChatteringError',
           'EventDensityError',
           'ConvergenceError', 'StructureError', 'SymmetryError', 'ConsistencyError', 'InputError',
           'fullbridge',
           'halfbridge',
           'pushpull', 'pwm', 'qv_from_cv',
           'expm_e', 'TOL_EVENT_ABS', 'TOL_EVENT_REL', 'INF', 'ac_analysis', 'ACResult',
           'cq_capacitance', 'continuation', 'fha_initial_state', 'SweepPool', 'sweep',
           'SweepFailure', 'blas_check', 'BLAS_INFO', 'set_phase_hook', 'register_stamp_switch',
           'cpp_available', 'get_backend', 'set_backend']


def blas_check(fix=True):
    """BLAS thread state of this process .  Returns dict(lib, threads, numpy_preloaded, env, ok).  When
    OpenBLAS runs more than one thread (numpy was imported before the thread variables were set), fix=True sets it
    to one thread for the rest of the process (CPU oversubscription; the ~2.4 GB of buffers committed at import
    are NOT released) and a warning is issued once."""
    info = dict(lib=None, threads=None, numpy_preloaded=_NUMPY_PRELOADED,
                env={k: os.environ.get(k) for k in ('MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS')})
    try:
        import ctypes
        dirs = [os.path.dirname(sys.executable), os.path.join(os.path.dirname(sys.executable), 'Library', 'bin'),
                os.path.join(os.path.dirname(np.__file__), '.libs'),
                os.path.join(os.path.dirname(os.path.dirname(np.__file__)), 'numpy.libs')]
        cands = []
        for d_ in dirs:
            if os.path.isdir(d_):
                cands += [os.path.join(d_, f_) for f_ in sorted(os.listdir(d_))
                          if f_.lower().endswith('.dll') and 'openblas' in f_.lower()]
        for c_ in cands:
            try:
                lib = ctypes.CDLL(c_)
                symbol = next((name for name in
                                ('openblas_get_num_threads64_', 'openblas_get_num_threads_',
                                 'openblas_get_num_threads') if hasattr(lib, name)), None)
                if symbol is not None:
                    getter = getattr(lib, symbol)
                    info['lib'] = c_
                    info['thread_symbol'] = symbol          # the symbol actually called (ILP64 builds: ...64_)
                    info['threads'] = int(getter())
                    setter = next((getattr(lib, name) for name in
                                   ('openblas_set_num_threads64_', 'openblas_set_num_threads_',
                                    'openblas_set_num_threads') if hasattr(lib, name)), None)
                    if fix and setter is not None and info['threads'] > 1:
                        setter(1)
                        info['threads_after_fix'] = int(getter())
                    break
            except OSError:
                continue
    except Exception:  # noqa: BLE001  (diagnostic only)
        pass
    info['ok'] = info['threads'] is None or info['threads'] <= 1
    return info


BLAS_INFO = blas_check()
if not BLAS_INFO['ok']:
    warnings.warn('pwlsim: OpenBLAS was started with %s threads (numpy imported before MKL/OPENBLAS/'
                  'OMP_NUM_THREADS=1 were set): ~2.4 GB of private memory are committed for its buffers and stay '
                  'committed; set the three variables in the first lines of the script, before any import that '
                  'loads numpy. Threads now limited to 1.' % BLAS_INFO['threads'])


# phase hook: a caller registers one function with set_phase_hook(hook); hook(name) makes `name` the current phase of
# its own clock and returns the phase it replaces.  The outermost Simulator.steady_state call reports 'warm' (x0 given)
# or 'cold', continuation() reports 'homotopy' (its inner solves report nothing); the previous phase is restored on
# return.  Without a registered hook nothing happens; a hook that raises is ignored.  No number is touched.
class PhaseClock:
    """Run-clock hooks and environment-backed continuation observations for one engine."""
    def __init__(self):
        self.depth = [0]
        self.no_token = ()
        self.hook = None

    @staticmethod
    def now():
        return time.perf_counter()

    @staticmethod
    def creep_tag():
        return os.environ.get('PWLSIM_CREEP_TAG', '')

    def enter(self, name, force=False):
        self.depth[0] += 1
        if self.depth[0] > 1 and not force:
            return self.no_token
        f = self.hook
        if f is None:
            return self.no_token
        try:
            return (f(name),)
        except Exception:  # noqa: BLE001  (diagnostic only)
            return self.no_token

    def leave(self, tok):
        self.depth[0] = max(0, self.depth[0] - 1)
        if not tok:
            return
        f = self.hook
        if f is not None:
            try:
                f(tok[0])
            except Exception:  # noqa: BLE001
                pass

    @staticmethod
    def creep_settings():
        """OPT-IN creep stop of continuation(), read from the environment at every call:
          PWLSIM_CREEP        off (default: no effect) | observe (decisions logged, never acted on)
                              | stop (the march fails with a 'creep stop' ConvergenceError naming the criterion)
          PWLSIM_CREEP_CAP_S  wall-clock cap of the caller's solve [s] (the driver's watchdog, e.g. 480 / 900); 0: the
                              projection criterion is off
          PWLSIM_CREEP_K      projection factor (default 20 = the S5 value): stop when the time the march needs to reach
                              the target at the progress rate of its last two successful steps exceeds K x the cap time left
          PWLSIM_CREEP_NTARGET  stop after this many failed attempts AT the target value (default 5 = the S5 value; 0 = off)
          PWLSIM_CREEP_LOG    JSON-lines file: one line per march (path, decisions, outcome) in observe and stop mode
          PWLSIM_CREEP_TAG    free text copied into every log line (the driver's '<job id>|<point key>')"""
        mode = (os.environ.get('PWLSIM_CREEP') or 'off').strip().lower()
        if mode not in ('observe', 'stop'):
            return None
        return dict(mode=mode, cap_s=float(os.environ.get('PWLSIM_CREEP_CAP_S') or 0.0),
                    k=float(os.environ.get('PWLSIM_CREEP_K') or 20.0),
                    n_target=int(os.environ.get('PWLSIM_CREEP_NTARGET') or 5),
                    log=os.environ.get('PWLSIM_CREEP_LOG') or None)

# A driver can nest a solve on a second simulator inside one phase.
process_clock = PhaseClock()
_PH_DEPTH = process_clock.depth
_PH_NONE = process_clock.no_token


def set_phase_hook(hook):
    """Register the phase hook of this process (None removes it) and return the hook it replaces.  hook(name) is
    called with 'cold' / 'warm' when the outermost steady-state solve starts, 'homotopy' when continuation() starts,
    and with the phase it returned when that call ends; it returns the phase it replaces.  The hook is timing
    bookkeeping of the caller: it receives names only and its result or errors never reach a solve."""
    previous = process_clock.hook
    process_clock.hook = hook
    return previous


def _phase_in(name, force=False):
    return process_clock.enter(name, force)


def _phase_out(tok):
    return process_clock.leave(tok)


def _creep_settings():
    return process_clock.creep_settings()


class Instrumentation:
    """Clock, diagnostics and optional observations for one simulator."""
    clock = process_clock

    def __init__(self, clock=None):
        if clock is not None:
            self.clock = clock
        self.stats = dict(n_alg=0, n_dyn=0, t_alg=0.0, t_dyn=0.0, n_events=0, n_runs=0,
                          t_simulated=0.0, start_jumps=0, drift_max=0.0, near_ideal=0)
        self.backend_counts = {}   # backend decisions: 'cpp' / 'python:<reason>' -> count (Simulator.backend_stats)

    def now(self):
        return self.clock.now()

    def counter_values(self):
        return self.stats

    def cache_statistics(self, cache):
        return cache.statistics()

    def run_public(self, state, trim, method, instance, args, kw):
        if state.busy:
            return method(instance, *args, **kw)
        trim()
        state.busy = True
        state.density_abort = None
        try:
            return method(instance, *args, **kw)
        except Exception as err:
            abort = state.density_abort
            if abort is not None and abort is not err:
                raise abort from err
            raise
        finally:
            state.busy = False
            state.density_abort = None


def guarded(method):
    """Hold cache generations and sticky density diagnostics across nested public calls."""
    @functools.wraps(method)
    def run(instance, *args, **kw):
        return instance.instrument.run_public(instance.run_state, instance.prepare_public_call, method, instance, args, kw)
    return run


def with_continuation_clock(solve):
    """Supply the default clock and keep the continuation entry on the clock's module."""
    @functools.wraps(solve)
    def run(*args, _instrument_clock=None, **kwargs):
        clock = process_clock if _instrument_clock is None else _instrument_clock
        return solve(*args, _instrument_clock=clock, **kwargs)
    return run


class ContinuationMonitor:
    """Progress observations and optional stop decision for one continuation march."""
    def __init__(self, clock, parameter, target, started, path, infinity):
        self.clock = clock
        self.settings = clock.creep_settings()
        self.parameter = parameter
        self.target = target
        self.started = started
        self.path = path
        self.infinity = infinity
        self.progress = dict(succ=[], n_tf=0, march0=None, trig={}, use_log=None, u0=None, u1=None)

    def begin(self, use_log, u0, u1):
        if self.settings is not None:
            self.progress.update(use_log=use_log, u0=u0, u1=u1, march0=len(self.path))
            self.success(u0)

    def success(self, coordinate):
        if self.settings is not None:
            self.progress['succ'].append((self.clock.now() - self.started, coordinate))

    def rejected(self, last, u, u1, use_log):
        if self.settings is None:
            return None
        clock, t_all, path = self.clock, self.started, self.path
        creep, cst = self.settings, self.progress
        t_now = clock.now() - t_all
        sc_ = cst['succ']
        n_att = len(path) - cst['march0']
        if last:
            cst['n_tf'] += 1
        why = None
        if creep['cap_s'] > 0.0 and len(sc_) >= 3:
            ta, ua = sc_[-3]
            ub = sc_[-1][1]
            rate = abs(ub - ua) / max(t_now - ta, 1e-9)
            r_left = abs(u1 - ub)
            t_left = creep['cap_s'] - t_now
            t_proj = r_left / rate if rate > 0.0 else self.infinity
            ratio = t_proj / t_left if t_left > 0.0 else self.infinity
            if ratio > creep['k'] and 'P' not in cst['trig']:
                cst['trig']['P'] = dict(att=n_att, t=round(t_now, 3), t_proj=t_proj, t_left=t_left,
                                        ratio=ratio, at=math.exp(ub) if use_log else ub)
                why = ('projection: %.3g s to the target at the rate of the last two steps > %g x %.3g s '
                       'left of the %g s cap' % (t_proj, creep['k'], t_left, creep['cap_s']))
        if creep['n_target'] > 0 and cst['n_tf'] >= creep['n_target'] and 'T' not in cst['trig']:
            cst['trig']['T'] = dict(att=n_att, t=round(t_now, 3), n_tf=cst['n_tf'])
            why = why or ('the step to the target failed %d times' % cst['n_tf'])
        if why is not None and creep['mode'] == 'observe':
            self.log('trigger', why)        # a watchdog may end the process before the march ends
        if why is not None and creep['mode'] == 'stop':
            return ('creep stop (%s; PWLSIM_CREEP) at %g after %d steps, %.1f s'
                    % (why, math.exp(u) if use_log else u, n_att, t_now))
        return None

    def log(self, outcome, msg=''):
        creep, cst = self.settings, self.progress
        clock, t_all, pname, target, path = self.clock, self.started, self.parameter, self.target, self.path
        if creep is None or not creep['log']:
            return
        try:
            import json as _json
            rec = dict(param=str(pname), target=float(target), start=None if cst['u0'] is None else
                       (math.exp(cst['u0']) if cst['use_log'] else cst['u0']), use_log=cst['use_log'],
                       mode=creep['mode'], cap_s=creep['cap_s'], k=creep['k'], n_target=creep['n_target'],
                       march0=cst['march0'], outcome=outcome, msg=str(msg)[:300],
                       t_total=clock.now() - t_all, trig=cst['trig'], pid=os.getpid(),
                       tag=clock.creep_tag(),
                       path=[[float(p['value']), bool(p['ok']), round(float(p['cpu']), 4),
                              p.get('iterations')] for p in path])
            with open(creep['log'], 'a') as fh:
                fh.write(_json.dumps(rec) + '\n')
        except Exception:  # noqa: BLE001  (diagnostic only)
            pass
