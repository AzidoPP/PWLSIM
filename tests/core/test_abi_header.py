"""The C interface of the core, cpp/include/pwlsim/c_api.h read as text, against its ctypes declarations.

Compared: every exported function (argument count and types, return type), every struct (fields, their order, types
and array lengths) and every status number (its name and value in pwlsim._core.Status, and the exception class the
backend raises for it).  The declarations are collected by running the binding code of pwlsim._core, and of
tests/support/core_kernels.py for the kernels only tests call, on an object that records what is set; the library is not
loaded.  Every difference is printed."""
from __future__ import annotations

import ctypes
import json
import re
import types
from unittest import mock

from pwlsim import _core, _cpp_backend, errors
from tests.support import core_kernels
from tests.support.paths import REPO

HEADER = REPO / 'cpp' / 'include' / 'pwlsim' / 'c_api.h'
BASE = {'void': None, 'char': ctypes.c_char, 'uint8_t': ctypes.c_uint8, 'int32_t': ctypes.c_int32,
        'int64_t': ctypes.c_int64, 'uint64_t': ctypes.c_uint64, 'double': ctypes.c_double}
UNSET = 'not declared'

# the exception of every status that is not 0; one without a class of its own is the base class
STATUS_ERRORS = dict(ERR_PWL='PWLError', ERR_SINGULAR='SingularConfigError', ERR_CHATTERING='ChatteringError',
                     ERR_EV_DENSITY='EventDensityError', ERR_INPUT='InputError', ERR_CONVERGE='ConvergenceError',
                     ERR_STRUCTURE='StructureError', ERR_SYMMETRY='SymmetryError', ERR_CONSIST='ConsistencyError',
                     ERR_INTERNAL='PWLError', ERR_NONUNIQUE='NonUniqueConfigError')


# ------------------------------------------------------------------------------------------------------- the header
def ctype_of(text, structs):
    """the ctypes type of a C type: a struct of the interface by its class, a handle and void* as void*, char* as a C
    string"""
    base, stars = re.fullmatch(r'(\w+)\s*(\**)', re.sub(r'\bconst\b|\s+(?=\*)', ' ', text).strip().replace(' *', '*')
                               ).groups()
    depth = len(stars)
    if base in structs:
        t = structs[base]
    elif base.endswith('Handle') or (base == 'void' and depth):
        t, depth = ctypes.c_void_p, depth - 1
    elif base == 'char' and depth:
        t, depth = ctypes.c_char_p, depth - 1
    else:
        t = BASE[base]
    for _ in range(depth):
        t = ctypes.POINTER(t)
    return t


def declaration(text, structs, argument):
    """(name, type) of a field or an argument; an array is ctype * length as a field, a pointer as an argument"""
    name, length = re.search(r'(\w+)\s*(?:\[\s*(\w*)\s*\])?$', text.strip()).groups()
    t = ctype_of(re.sub(r'\w+\s*(\[\s*\w*\s*\])?$', '', text.strip()), structs)
    if length is not None:
        t = ctypes.POINTER(t) if argument else t * int(length)
    return name, t


def parse_header(text, structs):
    """({function: (return type, [argument types])}, {struct: [(field, type)]}, {status name: number})"""
    text = re.sub(r'/\*.*?\*/', ' ', text, flags=re.S)
    text = re.sub(r'//[^\n]*', '', text)
    status = {name: int(number) for name, number in re.findall(r'#define\s+PWL_STATUS_(\w+)\s+(\d+)', text)}
    text = re.sub(r'(?m)^\s*#.*$', '', text)
    functions = {}
    for returned, name, args in re.findall(r'PWL_API\s+([\w\s*]+?)\s*\b(\w+)\s*\(([^)]*)\)\s*;', text):
        args = [a for a in args.split(',') if a.strip() not in ('', 'void')]
        functions[name] = (ctype_of(returned, structs), [declaration(a, structs, True)[1] for a in args])
    assert len(functions) == text.count('PWL_API'), 'a declaration of the header is not understood'
    fields = {name: [declaration(f, structs, False) for f in body.split(';') if f.strip()]
              for body, name in re.findall(r'typedef\s+struct\s+\w+\s*\{(.*?)\}\s*(\w+)\s*;', text, flags=re.S)}
    return functions, fields, status


# -------------------------------------------------------------------------------------------------- the declarations
class Recorded:
    """stands for the loaded library: every function it is asked for is an object that keeps what is set on it"""
    _name = str(HEADER)

    def __getattr__(self, name):
        if name.startswith('__'):
            raise AttributeError(name)
        fn = mock.Mock(return_value=b'{}')
        fn.argtypes = fn.restype = UNSET
        setattr(self, name, fn)
        return fn


def bound():
    """{function: [(return type, argument types), ...]} of the package and of the test kernels"""
    package, kernels = Recorded(), Recorded()
    _core._bind_signatures(package)
    with mock.patch.object(_core, 'get_lib', return_value=package), mock.patch.object(_core, '_CORE_IDENTITY', {}):
        _core.core_identity()
    core_kernels.declare(kernels)
    out = {}
    for lib in (package, kernels):
        for name, fn in vars(lib).items():
            out.setdefault(name, []).append((fn.restype, fn.argtypes))
    return out


def raised(number):
    """the class of the exception the backend raises for a status number"""
    lib = types.SimpleNamespace(pwl_engine_error_details_json=lambda eng: json.dumps(
        dict(status=number, message='text')).encode())
    try:
        _cpp_backend._raise_cpp_error(lib, None, number)
    except errors.PWLError as error:
        return type(error).__name__


# ------------------------------------------------------------------------------------------------------ comparison
def show(t):
    if t is None or isinstance(t, str):
        return t or 'void'
    return re.sub(r'LP_', 'pointer to ', t.__name__)


def compare_functions(functions, declared):
    out = ['%s: declared, not in the header' % name for name in declared if name not in functions]
    for name, (returned, args) in functions.items():
        if name not in declared:
            out.append('%s: in the header, not declared' % name)
        for restype, argtypes in declared.get(name, ()):
            if restype != returned:
                out.append('%s: returns %s, declared %s' % (name, show(returned), show(restype)))
            if argtypes is UNSET:
                if args:
                    out.append('%s: %d arguments, none declared' % (name, len(args)))
                continue
            if len(argtypes) != len(args):
                out.append('%s: %d arguments, declared %d' % (name, len(args), len(argtypes)))
            out += ['%s: argument %d is %s, declared %s' % (name, k, show(a), show(b))
                    for k, (a, b) in enumerate(zip(args, argtypes)) if a != b]
    return out


def compare_structs(fields, structs):
    out = ['%s: struct of one side only' % name for name in set(fields) ^ set(structs)]
    for name in set(fields) & set(structs):
        ours = structs[name]._fields_
        if len(ours) != len(fields[name]):
            out.append('%s: %d fields, declared %d' % (name, len(fields[name]), len(ours)))
        out += ['%s: field %d is %s %s, declared %s %s' % (name, k, show(a[1]), a[0], show(b[1]), b[0])
                for k, (a, b) in enumerate(zip(fields[name], ours)) if a != tuple(b)]
    return out


def compare_status(status):
    out = ['status %s = %d: not known to this test' % item for item in status.items()
           if item[0] not in STATUS_ERRORS and item != ('OK', 0)]
    if sorted(status.values()) != list(range(len(status))):
        out.append('the status numbers are not 0 ... %d' % (len(status) - 1))
    for name, error in STATUS_ERRORS.items():
        if name not in status:
            out.append('status %s: not in the header' % name)
        elif raised(status[name]) != error:
            out.append('status %s = %d: raises %s, not %s' % (name, status[name], raised(status[name]), error))
    return out


def compare_status_names(status):
    """the names and values of the header against pwlsim._core.Status, aliases included"""
    ours = {name: int(member) for name, member in _core.Status.__members__.items()}
    return ['status %s: %s in the header, %s in _core.Status' % (name, status.get(name), ours.get(name))
            for name in sorted(set(status) | set(ours)) if status.get(name) != ours.get(name)]


def test_header():
    structs = {name: t for name, t in vars(_core).items()
               if isinstance(t, type) and issubclass(t, ctypes.Structure) and t is not ctypes.Structure}
    functions, fields, status = parse_header(HEADER.read_text(encoding='utf-8'), structs)
    declared = bound()
    differences = (compare_functions(functions, declared) + compare_structs(fields, structs) + compare_status(status)
                   + compare_status_names(status))
    for line in differences:
        print('DIFFERS ' + line)
    assert not differences, '%d differences between c_api.h and the ctypes declarations' % len(differences)
    print('PASS %d functions, %d structs with %d fields, %d status numbers' % (
        len(functions), len(fields), sum(map(len, fields.values())), len(status)))


def test_differences_are_seen():
    """a changed argument, return type, field, array length and status number are each named"""
    class Pair(ctypes.Structure):
        _fields_ = [('a', ctypes.c_int32), ('b', ctypes.c_double * 3)]
    text = '''typedef struct Pair { int32_t a; /* ; */ double b[3]; } Pair;   // PWL_API
        #define PWL_STATUS_OK 0
        PWL_API int32_t f(const Pair* p, PwlEngineHandle** e, const char* s, double out[2]);
        PWL_API void g(void);'''
    good = {'f': [(ctypes.c_int32, [ctypes.POINTER(Pair), ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p,
                                    ctypes.POINTER(ctypes.c_double)])], 'g': [(None, UNSET)]}

    def differences(text):
        functions, fields, status = parse_header(text, {'Pair': Pair})
        assert status == {'OK': 0}
        return compare_functions(functions, good) + compare_structs(fields, {'Pair': Pair})
    assert differences(text) == []
    for old, new, named in (('const char* s', 'const int32_t* s', 'f: argument 2'), ('void g', 'int32_t g', 'g: returns'),
                            ('g(void)', 'g(int32_t on)', 'g: 1 arguments'), ('b[3]', 'b[4]', 'Pair: field 1'),
                            ('int32_t a;', 'int32_t c;', 'Pair: field 0'), ('double out[2]', 'double a, double b', 'f: 5'),
                            (' g(', ' h(', 'g: declared')):
        got = differences(text.replace(old, new))
        assert got and any(line.startswith(named) for line in got), (new, got)
    assert any('ERR_INPUT' in line for line in compare_status(dict(OK=0, ERR_INPUT=4)))
    exact = {name: int(member) for name, member in _core.Status.__members__.items()}
    assert compare_status_names(exact) == []
    for changed in (dict(exact, ERR_INPUT=4), dict(exact, ERR_NEW=12),
                    {k: v for k, v in exact.items() if k != 'ERR_INPUT'}):
        assert len(compare_status_names(changed)) == 1, changed
    print('PASS changed arguments, return types, fields, array lengths and status numbers are named')


if __name__ == '__main__':
    test_header()
    test_differences_are_seen()
