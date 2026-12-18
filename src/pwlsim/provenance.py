"""Stable release identity for one pwlsim execution context.

The stamp excludes paths, process IDs, host names and clocks.  It states the backend that computed, the hashes of the
Python layers and (C++ backend) of the core image with the build info that image carries, the output extras and the
BLAS thread request.  It does not state a git commit: a hash of what ran is
also right for an uncommitted tree.
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from .constants import PACKAGE_VERSION


def _value(simulator, options, name, environment, default):
    if options is not None and hasattr(options, name):
        return getattr(options, name)
    if simulator is not None and hasattr(simulator, name):
        return getattr(simulator, name)
    return os.environ.get(environment, default)


_LAYERS = {}


def python_layers_digest():
    """sha256 over the pwlsim package's Python sources (relative path and content hash, sorted): identifies the
    Python layers that ran, also for a modified (uncommitted) tree."""
    package = Path(__file__).resolve().parent
    files = sorted(package.rglob('*.py'), key=lambda f: f.relative_to(package).as_posix())
    key = tuple((f.as_posix(), f.stat().st_size, f.stat().st_mtime_ns) for f in files)
    if key not in _LAYERS:
        digest = hashlib.sha256()
        for f in files:
            digest.update(f.relative_to(package).as_posix().encode('utf-8') + bytes([0]))
            digest.update(hashlib.sha256(f.read_bytes()).digest())
        _LAYERS.clear()
        _LAYERS[key] = digest.hexdigest()[:16]
    return _LAYERS[key]


# option switches stated in every stamp: (stamp name, environment variable, default); the engine's own below, a user
# library adds its switches with register_stamp_switch
_SWITCHES = [
    ('precision', 'PWLSIM_PRECISION', None),     # no default: a stamp without a simulator or statement shows null
    ('max_events_period', 'PWLSIM_MAX_EVENTS_PERIOD', 20000),
    ('rec_steps_max', 'PWLSIM_REC_STEPS_MAX', 20000),
    ('piece_steps_full', 'PWLSIM_PIECE_STEPS_FULL', 2048),
    ('creep', 'PWLSIM_CREEP', 'off'),
    ('creep_cap_s', 'PWLSIM_CREEP_CAP_S', '0'),
    ('creep_k', 'PWLSIM_CREEP_K', '20'),
    ('creep_ntarget', 'PWLSIM_CREEP_NTARGET', '5'),
    ('check_d1c', 'PWLSIM_CHECK_D1C', '0'),
    ('lazy_powers', 'PWLSIM_STORAGE', 'off'),
    ('canonical_peaks', 'PWLSIM_CANONICAL_PEAKS', 'off'),
    ('event_search', 'PWLSIM_EVENT_SEARCH', 'bisection'),
    ('block_dynamics', 'PWLSIM_BLOCKS', 'off'),
    ('lazy_recording', 'PWLSIM_LAZY_RECORD', 'off'),
    ('track_gate_edits', 'PWLSIM_TRACK_GATE_EDITS', 'off'),
]


def register_stamp_switch(name, environment, default='off'):
    """State a switch of a user library in every execution stamp: options[name] is the simulator / options attribute
    `name` when it has one, else the environment variable `environment` (True -> 'on', False / None -> the default).
    Registering the same (name, environment, default) again changes nothing; another definition under a registered
    name (the engine's included) raises ValueError."""
    entry = (str(name), str(environment), str(default))
    for known in _SWITCHES:
        if known[0] == entry[0]:
            if known != entry:
                raise ValueError('stamp switch %r is already defined as %r' % (entry[0], known))
            return
    _SWITCHES.append(entry)


def stamp_switches():
    """the switches every execution stamp states: tuple of (name, environment variable, default)"""
    return tuple(_SWITCHES)


def _backend_of(simulator):
    from . import _core
    if simulator is not None and hasattr(simulator, '_python_reason'):
        return 'cpp' if simulator._python_reason() is None else 'python'
    return _core.resolve_backend(None)


def _extras_of(simulator):
    from .options import EXTRA_PROFILES, extras_from_environment
    if simulator is not None and hasattr(simulator, 'extras'):
        return dict(simulator.extras())
    return dict(EXTRA_PROFILES['full'], **extras_from_environment())


def execution_stamp(simulator=None, options=None, backend=None, extras=None):
    """Return a deterministic identity of what computed a result: package version and a hash of its Python layers,
    the backend ('cpp' / 'python'; of the simulator, or given by the result), for the C++ backend the core image's
    sha256 and the build info it carries (compiler, options, hash of the compiled sources), the output extras, the
    option switches (the engine's and those registered with register_stamp_switch) and the BLAS thread request."""
    if simulator is not None:
        options = getattr(simulator, 'options', options)
    if backend is None:
        backend = _backend_of(simulator)
    if extras is None:
        extras = _extras_of(simulator)
    values = {}
    for name, environment, default in _SWITCHES:
        value = _value(simulator, options, name, environment, default)
        if environment == 'PWLSIM_STORAGE':
            value = bool(value is True or value == 'lazy-powers')
        elif value is True:
            value = 'on'
        elif value is False or value is None:
            value = 'off' if default == 'off' else default
        values[name] = value
    payload = {
        'package': 'pwlsim',
        'version': PACKAGE_VERSION,
        'python_layers': python_layers_digest(),
        'backend': backend,
        'extras': {k: bool(v) for k, v in sorted(extras.items())},
        'options': values,
        'blas': {
            'numpy': np.__version__,
            'dispatch': os.environ.get('OPENBLAS_CORETYPE', 'default'),
            'requested_threads': os.environ.get('OPENBLAS_NUM_THREADS', 'unset'),
        },
    }
    # (compatibility) the event tolerance and the module settings of the simulator's last solve
    timing = getattr(simulator, 'timing', None) if simulator is not None else None
    if getattr(timing, 'tolerance', None) is not None:
        payload['tol_event'] = float(timing.tolerance)
    used = getattr(simulator, '_tunables_used', None) if simulator is not None else None
    if used:
        payload['settings'] = {k: float(v) for k, v in sorted(used.items())}
    if backend == 'cpp':
        from . import _core
        payload['core'] = _core.core_identity()
    encoded = json.dumps(payload, sort_keys=True, separators=(',', ':'))
    return 'pwlsim-exec:' + hashlib.sha256(encoded.encode('utf-8')).hexdigest()[:24] + ':' + encoded
