"""Stable release identity for one pwlsim execution context.

The stamp excludes paths, process IDs, host names and clocks.  It states the hashes of the Python layers and of the core
image with the build info that image carries, the settings in force that options.py marks as stamped, the output extras and
the BLAS thread request.  It does not state a git commit: a hash of what ran is also right for an uncommitted tree.
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from ._core import core_identity
from .constants import PACKAGE_VERSION
from .options import OPTIONS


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


_STAMPED = [option for option in OPTIONS if option.stamped]
_REGISTERED = []        # the switches of user libraries: (stamp name, environment variable, default)


def register_stamp_switch(name, environment, default='off'):
    """State a switch of a user library in every execution stamp: options[name] is the simulator / options attribute
    `name` when it has one, else the environment variable `environment` (True -> 'on', False / None -> the default).
    Registering the same (name, environment, default) again changes nothing; another definition under a registered
    name (the engine's included) raises ValueError."""
    entry = (str(name), str(environment), str(default))
    for known in stamp_switches():
        if known[0] == entry[0]:
            if known != entry:
                raise ValueError('stamp switch %r is already defined as %r' % (entry[0], known))
            return
    _REGISTERED.append(entry)


def stamp_switches():
    """the switches every execution stamp states: tuple of (name, environment variable, default)"""
    return (*((option.name, *option.environment, option.default) for option in _STAMPED), *_REGISTERED)


def execution_stamp(simulator=None, options=None, extras=None):
    """Return a deterministic identity of what computed a result: package version and a hash of its Python layers,
    the core image's sha256 and the build info it carries (compiler, options, hash of the compiled sources), the output extras,
    the stamped settings, the switches registered with register_stamp_switch and the BLAS thread request.  The settings are
    those of the simulator, else of `options`, an object with some of them as attributes; one that neither has is that of a
    simulator built now."""
    source = options if simulator is None else simulator

    def in_force(option):
        return getattr(source, option.name) if hasattr(source, option.name) else option.__get__(None)
    if extras is None:
        extras = {option.name: in_force(option) for option in OPTIONS if option.scope == 'extras'}
    values = {option.name: in_force(option) for option in _STAMPED}
    for name, environment, default in _REGISTERED:
        value = getattr(source, name, os.environ.get(environment, default))
        values[name] = default if value is None or value is False else value
    values = {name: {True: 'on', False: 'off'}[value] if isinstance(value, bool) else value for name, value in values.items()}
    payload = {
        'package': 'pwlsim',
        'version': PACKAGE_VERSION,
        'python_layers': python_layers_digest(),
        'core': core_identity(),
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
    if simulator is not None and simulator._tunables_used:
        payload['settings'] = {k: float(v) for k, v in sorted(simulator._tunables_used.items())}
    encoded = json.dumps(payload, sort_keys=True, separators=(',', ':'))
    return 'pwlsim-exec:' + hashlib.sha256(encoded.encode('utf-8')).hexdigest()[:24] + ':' + encoded
