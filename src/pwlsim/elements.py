"""Element records, node names and linear control expressions shared by circuit builders."""
import numpy as np

from . import validate as V
from .errors import InputError


class _El(object):
    __slots__ = ('kind', 'name', 'n1', 'n2', 'val', 'p')

    def __init__(self, kind, name, n1, n2, val, **p):
        self.kind, self.name, self.n1, self.n2, self.val, self.p = kind, name, n1, n2, val, p

    def __repr__(self):
        return '%s(%s %s %s %r)' % (self.kind, self.name, self.n1, self.n2, self.val)


def node_name(n):
    """the node name (ground '0' / 'gnd' / the integer 0 -> '0'); a node that is not a non-empty string stays as
    it is and is refused by _add"""
    if isinstance(n, str) and n.lower() in ('gnd', '0'):
        return '0'
    if isinstance(n, (int, np.integer)) and not isinstance(n, bool) and n == 0:
        return '0'
    return n


def control_terms(name, control):
    """(terms, constant) of a control / input expression: terms = [(output name, coef)] without the constant.
    Forms: expression string, {output: coef}, [(output, coef)] ('1' = constant), or the classic SPICE triple
    (cp, cn, gain) = gain * (v(cp) - v(cn)).  Output names are checked when the network is compiled."""
    if isinstance(control, (tuple, list)) and len(control) == 3 and isinstance(control[0], str) and \
            isinstance(control[1], str) and isinstance(control[2], (int, float, np.integer, np.floating)):
        cp, cn = node_name(control[0]), node_name(control[1])
        g = V.real(name, 'gain', control[2])
        items = [('v(%s)' % cp, g), ('v(%s)' % cn, -g)]
    elif isinstance(control, dict):
        items = list(control.items())
    elif isinstance(control, (list, tuple)):
        items = [(str(a), b) for a, b in control]
    elif isinstance(control, str):
        items = _parse_linear(control)
    else:
        raise InputError('%s: control must be an expression, a dict / list of (output, coef) or (cp, cn, gain)'
                       % name)
    terms, const = [], 0.0
    for nm_, c in items:
        c = V.real(name, 'coefficient of %r' % (nm_,), c)
        if nm_ == '1':
            const += c
        elif nm_ in ('v(0)', 'v(gnd)'):
            continue                                       # ground potential
        else:
            terms.append((nm_, c))
    return terms, const


def _parse_linear(s):
    """'a.i - 2*v(x) + 0.5*b.v + 3' -> [(name, coef), ...] ('1' for constants)."""
    s = s.replace(' ', '')
    if not s:
        return []
    terms = []
    depth = 0
    cur = ''
    for i, ch in enumerate(s):
        if ch == '(':
            depth += 1
        elif ch == ')':
            depth -= 1
        last = cur.replace('/', '*').split('*')[-1]        # current factor (exponent signs)
        if ch in '+-' and depth == 0 and cur and cur[-1] not in '*/' and \
                not (last[-1:] in ('e', 'E') and _isnum(last[:-1])):
            terms.append(cur)
            cur = ch
        else:
            cur += ch
    terms.append(cur)
    out = []
    for t in terms:
        sign = 1.0
        while t and t[0] in '+-':
            if t[0] == '-':
                sign = -sign
            t = t[1:]
        parts = _split_mul(t)
        c = sign
        name = None
        for op, p in parts:
            if not p:
                raise InputError('malformed term %r in expression %r' % (t, s))
            if _isnum(p):
                c = c * float(p) if op == '*' else c / float(p)
            elif op == '/':
                raise InputError('nonlinear term %r in expression %r (division by an output; only '
                               'constant factors and divisors are supported)' % (t, s))
            elif name is None:
                name = p
            else:
                raise InputError('nonlinear term %r in expression %r (product of outputs)' % (t, s))
        out.append((name if name is not None else '1', c))
    return out


def _split_mul(t):
    """'2*a.i/4' -> [('*', '2'), ('*', 'a.i'), ('/', '4')] (operators outside parentheses)"""
    parts, depth, cur, op = [], 0, '', '*'
    for ch in t:
        if ch == '(':
            depth += 1
        elif ch == ')':
            depth -= 1
        if ch in '*/' and depth == 0:
            parts.append((op, cur))
            cur = ''
            op = ch
        else:
            cur += ch
    parts.append((op, cur))
    return parts


def _isnum(p):
    try:
        float(p)
        return True
    except ValueError:
        return False
