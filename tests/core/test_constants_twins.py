"""The numerical constants of the C++ core, read as text from cpp/, against the Python constants of the same name.

A Python name is compared without its leading underscore.  Compared: every constexpr number, every runtime setting of
types.hpp and every event kind.  A constant of the headers without a Python twin, and one of constants.py without a C++
twin, stands in ONE_SIDED with its reason.  Every difference is printed."""
from __future__ import annotations

import ast
import importlib
import math
import re

from pwlsim import constants
from tests.support.paths import REPO

NUMBER = re.compile(r'[-+]?(?:0x[0-9a-fA-F.]+p[-+]?\d+|\d+\.?\d*(?:[eE][-+]?\d+)?|\.\d+(?:[eE][-+]?\d+)?)')
LIMITS = {'std::numeric_limits<double>::infinity()': math.inf, 'std::numeric_limits<double>::epsilon()': 2.0 ** -52}
ONE_SIDED = {
    'PRECISION_UNSET': 'code of a setting that Python names by a string (options.PRECISION_SETTINGS)',
    'PRECISION_REQUIRED': 'as PRECISION_UNSET',
    'PRECISION_FAST': 'as PRECISION_UNSET',
    'PRECISION_FULL': 'as PRECISION_UNSET',
    'JET_MIN_NN': 'no Python constant of this name',
    'MODE_CLAMP': 'block code; no Python constant of this name',
    'MODE_RATE': 'as MODE_CLAMP',
    'SLIDING_PANEL_STEPS': 'no Python constant of this name',
    'TOL_EVENT_ABS': 'reaches the core inside the timing tolerance',
    'TOL_EVENT_REL': 'as TOL_EVENT_ABS',
}


def value_of(text):
    text = text.strip()
    if text in LIMITS:
        return LIMITS[text]
    if not NUMBER.fullmatch(text):
        return None
    return float.fromhex(text) if text.lower().startswith('0x') else float(text)


def cpp_constants():
    """[(name, value, file name)] of the numbers defined in cpp/"""
    out = []
    for path in sorted((REPO / 'cpp').rglob('*.[hc]pp')):
        text = re.sub(r'//[^\n]*|/\*.*?\*/', '', path.read_text(encoding='utf-8'), flags=re.S)
        lists = re.findall(r'\bconstexpr\s+(?:double|int|size_t|int32_t|int64_t)\s+([A-Z][^;{\[]*);', text)
        lists += re.findall(r'^inline double\s+([A-Z][A-Z0-9_]*\s*=[^;]*);', text, flags=re.M)
        lists += re.findall(r'enum EventKind[^{]*\{([^}]*)\}', text)
        for item in ','.join(lists).split(','):
            name, _, value = item.partition('=')
            value = value_of(value)
            if re.fullmatch(r'[A-Z][A-Z0-9_]*', name.strip()) and value is not None:
                out.append((name.strip(), value, path.name))
    return out


def python_constants():
    """{name without leading underscore: [(value, module)]} of the numbers assigned in capitals in src/pwlsim"""
    out = {}
    for path in sorted((REPO / 'src' / 'pwlsim').glob('*.py')):
        names = set()
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
            if isinstance(node, ast.Assign) and node.col_offset == 0:
                names |= {n.id for t in node.targets for n in ast.walk(t) if isinstance(n, ast.Name)}
        names = {n for n in names if re.fullmatch(r'_?[A-Z][A-Z0-9_]*', n)}
        if not names or path.stem == '__init__':
            continue
        module = importlib.import_module('pwlsim.' + path.stem)
        for name in names:
            value = getattr(module, name, None)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                out.setdefault(name.lstrip('_'), []).append((value, path.name))
    return out


def differences(cpp, python):
    return [f'{name}: {value!r} in {where}, {v!r} in {module}' for name, value, where in cpp
            for v, module in python.get(name, ()) if v != value]


def test_same_values():
    cpp, python = cpp_constants(), python_constants()
    shared = {name for name, _, _ in cpp} & set(python)
    assert len(shared) >= 40, f'only {len(shared)} shared constants were read'
    found = differences(cpp, python)
    assert not found, '\n'.join(found)
    name, value, where = next(c for c in cpp if c[0] == 'PIVOT_TIE_TOLERANCE')
    assert differences([(name, 2 * value, where)], python), 'a changed value is not reported'
    print(f'{len(shared)} shared constants have equal values')


def test_one_sided_names():
    cpp, python = cpp_constants(), python_constants()
    everywhere = {name for name, _, _ in cpp}
    single = {name for name, _, where in cpp if where.endswith('.hpp')} - set(python)
    tree = ast.parse((REPO / 'src' / 'pwlsim' / 'constants.py').read_text(encoding='utf-8'))
    alias = {n.value.id for n in tree.body if isinstance(n, ast.Assign) and isinstance(n.value, ast.Name)}
    single |= {name for name, places in python.items() if any(m == 'constants.py' for _, m in places)
               and name not in everywhere and not (hasattr(constants, '_' + name) and '_' + name in alias)}
    assert single == set(ONE_SIDED), (f'without a twin and not listed: {sorted(single - set(ONE_SIDED))}; '
                                      f'listed but not one-sided: {sorted(set(ONE_SIDED) - single)}')


if __name__ == '__main__':
    test_same_values()
    test_one_sided_names()
    print('ok')
