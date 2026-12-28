"""The table of settings (pwlsim.options.OPTIONS): what states a setting and which statement wins, for every one of them; the
documents and the execution stamp against the table.

    python -B -m tests.core.test_settings"""
import contextlib
import json
import os
import re
from types import SimpleNamespace

import pwlsim as P
from pwlsim import _core
from pwlsim.options import EXTRA_SWITCHES, OPTIONS
from pwlsim.provenance import execution_stamp
from tests.support.paths import REPO

# another admitted value of every setting than its default, as a value and as a text
OTHER = dict(precision=('full', 'full'), track_gate_edits=(True, '1'), creep=('observe', 'observe'), creep_log=('a', 'a'),
             creep_tag=('a', 'a'), steady_start=('settled', None))
# read elsewhere: the libraries when they are loaded, the timers of the core, the tools
OUTSIDE = {'PWLSIM_BLAS_LIB', 'PWLSIM_CORE_LIB', 'PWLSIM_TOOLS_CONFIG', 'PWLSIM_VERSION'}
ARGUMENT = dict(h_base='h')


def other(option):
    if option.name in OTHER:
        return OTHER[option.name]
    if isinstance(option.default, bool):
        return not option.default, str(int(not option.default))
    value = 1e-7 if option.default is None else 2 * option.default or 1.0
    return value, repr(value)


@contextlib.contextmanager
def environment(**changes):
    old = {name: os.environ.get(name) for name in changes}
    os.environ.update(changes)
    try:
        yield
    finally:
        for name, value in old.items():
            if value is None:
                del os.environ[name]
            else:
                os.environ[name] = value


def build(**arguments):
    c = P.Circuit()
    c.V('v', 'a', 0, 1.0)
    c.R('r', 'a', 'b', 1e3)
    c.C('c', 'b', 0, 1e-6)
    return P.Simulator(c, 1e-3, **dict(dict(precision='required'), **arguments))


def restore(option):
    setattr(P.Simulator, option.name, option if option.environment else option.default)


def refused(call, *words):
    try:
        call()
    except P.InputError as error:
        assert all(w in str(error) for w in words), (words, str(error))
    else:
        raise AssertionError('not refused: %s' % (words,))


def test_statements():
    """argument over class attribute over environment over default"""
    names = P.Simulator.__init__.__code__.co_varnames[:P.Simulator.__init__.__code__.co_argcount]
    plain, arguments, variables = build(), 0, 0
    for option in OPTIONS:
        name, (value, text) = option.name, other(option)
        if name not in ('h_base', 'precision'):
            assert getattr(plain, name) == getattr(P.Simulator, name) == option.default, name
        for variable in option.environment:
            with environment(**{variable: 'search' if variable == 'PWLSIM_EXTRAS' else text}):
                stated = build(**({} if name != 'precision' else {'precision': None}))
                setattr(P.Simulator, name, option.default)
                try:
                    assigned = build()
                finally:
                    restore(option)
            assert getattr(stated, name) == value, (variable, getattr(stated, name))
            assert name == 'precision' or getattr(assigned, name) == option.default, (variable, getattr(assigned, name))
            variables += 1
        setattr(P.Simulator, name, value)
        try:
            assert getattr(build(**({} if name != 'precision' else {'precision': None})), name) == value, name
            argument = ARGUMENT.get(name, name)
            if argument in names:
                given = option.default if option.default is not None else 'fast' if name == 'precision' else 3e-7
                assert getattr(build(**{argument: given}), name) == given, name
                arguments += 1
        finally:
            restore(option)
        assert getattr(plain, name) != value, (name, 'an existing simulator changed')
    print('[PASS] %d settings: argument (%d) over class attribute over environment (%d) over default'
          % (len(OPTIONS), arguments, variables))


def test_unreadable_values():
    """a text no setting has, and a value of another kind: refused by name, an assigned one at the next use"""
    for option in OPTIONS:
        if option.name in ('creep_log', 'creep_tag'):
            continue                                                    # any text
        for variable in option.environment:
            with environment(**{variable: 'changed'}):
                refused(lambda: build(precision=None), variable, 'changed')
        setattr(P.Simulator, option.name, 'changed')
        try:
            refused(lambda: build(**({} if option.name != 'precision' else {'precision': None})), option.name, 'changed')
        finally:
            restore(option)
        if option.scope in ('cache', 'run', 'periodic', 'extras'):
            sim = build()
            setattr(sim, option.name, 'changed')
            refused(lambda: sim.steady_state(), option.name, 'changed')
    print('[PASS] unreadable values are refused: variables, class attributes and assigned attributes')


def test_documents():
    """the variables that README.md and docs/start.md list are those of the table, and no document names another one"""
    known = {variable for option in OPTIONS for variable in option.environment}
    found = {}
    for path in (REPO / 'README.md', *sorted((REPO / 'docs').glob('*.md'))):
        name = path.relative_to(REPO).as_posix()
        found[name] = set(re.findall(r'PWLSIM_[A-Z_]*[A-Z]', path.read_text(encoding='utf-8')))
        assert found[name] <= known | OUTSIDE, (name, found[name] - known - OUTSIDE)
    for name in ('README.md', 'docs/start.md'):
        assert known <= found[name], (name, known - found[name])
    print('[PASS] README.md and docs/start.md list the %d variables of the settings' % len(known))


def test_fields_of_the_core():
    """every setting of a scope that the core has a struct for is a field of it"""
    structs = dict(cache=_core.PwlCacheSettings, run=_core.PwlRunOptions, periodic=_core.PwlPeriodicOptions)
    for scope, struct in structs.items():
        fields = {name for name, *_ in struct._fields_}
        names = {option.name for option in OPTIONS if option.scope == scope}
        assert names <= fields, (scope, names - fields)
    print('[PASS] the settings of the cache, a run and a periodic solve are fields of the structs of the core')


def test_stamp():
    """the stamp states the settings in force: of a simulator its own, whatever the environment says since; without one those
    of a simulator built now"""
    def stated(*arguments, **more):
        stamp = json.loads(execution_stamp(*arguments, **more).split(':', 2)[2])
        return dict(stamp['options'], **stamp['extras'])
    text = {True: 'on', False: 'off'}
    stamped = [option for option in OPTIONS if option.stamped or option.name in EXTRA_SWITCHES]
    sim = build()
    before = stated(sim)
    for option in stamped:
        value, words = other(option)
        shown = value if option.name in EXTRA_SWITCHES else text.get(value, value) if isinstance(value, bool) else value
        with environment(**{next(iter(option.environment)): words}):
            built = build(precision=None)
            assert stated(sim) == before, option.name
            assert stated()[option.name] == shown, option.name
        assert stated(built)[option.name] == shown, option.name
        assert stated(options=SimpleNamespace(**{option.name: value}))[option.name] == shown, option.name
        setattr(sim, option.name, value)
        assert stated(sim)[option.name] == shown, option.name
        before = stated(sim)
    print('[PASS] the stamp states the %d stamped settings in force' % len(stamped))


if __name__ == '__main__':
    test_statements()
    test_unreadable_values()
    test_documents()
    test_fields_of_the_core()
    test_stamp()
