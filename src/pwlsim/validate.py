"""The value rules of the engine's inputs: every element, card, device parameter and run argument is checked by these
functions where it enters its layer (Circuit element methods and Circuit._add for names and nodes, Simulator
construction and the public run calls, pwlx.devices Device.resolve, the pwlx.netlist elaborator), so that the same input
is refused the same way wherever it enters.

A refusal is an InputError (a PWLError and a ValueError) whose message names the owner (element, device instance,
card or call), the parameter and the value: '<owner>: <parameter> = <value> <reason>'.  The netlist elaborator adds the
card's file:line:column.

Functions (owner: the name the message starts with):
    real(owner, param, value, lo=None, hi=None, lo_open=False, hi_open=False, infinite=False) -> float
        a real number (not a bool, not a string), not NaN, finite unless infinite=True, inside [lo, hi] (open ends
        with lo_open / hi_open)
    integer(owner, param, value, lo=None, hi=None) -> int
        an integral number (int or an integral float), inside [lo, hi]
    sample_count(owner, param, value, width) -> int
        a number of output samples: integer in [1, 2^31 - 1] whose value x width sample table can be allocated
    array(owner, param, value, shape=None, ndim=None) -> float ndarray
        real entries, finite, of the given shape (None entries free) or number of dimensions
    name(value, what='element') -> str          a non-empty string
    node(owner, param, value) -> str              a non-empty string
    bit(owner, param, value) -> str               a non-empty string naming a bit
    ordered(owner, low_param, low, high_param, high, strict=True)
        low < high (low <= high with strict=False)
    limits(owner, lower, upper) -> (lower, upper)
        the limits of a clamp: real numbers, not NaN, lower < upper; lower may be -inf (no lower limit) but not
        +inf, upper may be +inf (no upper limit) but not -inf
    refuse(owner, param, value, reason)           raise the InputError of these rules
Element rules (the network elements of pwlsim.Circuit, also used by the netlist's model cards):
    element_value(kind, owner, value)    R >= 0 (inf allowed), C > 0, L > 0 finite, any other value finite
    switch_parameters(owner, p)          ron >= 0, roff >= 0 (inf allowed; ron > roff is a switch that conducts
                                         with its gate low), gate a bit
    diode_parameters(owner, p)           ron >= 0 finite, roff > ron (inf allowed: a monotone characteristic),
                                         vf finite, tau None or > 0, q0 finite
    sensing_parameters(owner, p)         a sensed switch's threshold vt / it finite, hysteresis vh / ih >= 0
                                         finite, init 0 or 1
    charge_curve(owner, value)           q(v) breakpoints [(v, q), ...]: at least two, finite, strictly increasing
                                         in both, through the origin (sorted by v)
    windings_turns(owner, turns)         transformer turns: at least two, finite, nonzero
    transfer_function(owner, num, den)   (num, den) with leading zeros removed: finite, den not zero, proper
                                         (deg num <= deg den)
    phasor(owner, magnitude, phase)      an AC phasor: magnitude >= 0, both finite
Every layer that takes one of these inputs (Circuit methods, device macros, netlist cards) calls the same rule; the
netlist keeps only rules of its card grammar (PWL times strictly increasing, the repeat point R one of the table's
time points, SPICE source argument ranges).
"""
import math
import numbers

import numpy as np

from .errors import InputError


def refuse(owner, param, value, reason):
    raise InputError('%s: %s = %s %s' % (owner, param, _show(value), reason))


def _show(value):
    if isinstance(value, float):
        return repr(value)
    text = repr(value)
    return text if len(text) <= 60 else text[:57] + '...'


def _is_real(value):
    return type(value) in (float, int) or isinstance(value, (numbers.Real, np.floating, np.integer)) and not isinstance(value, (bool, np.bool_))


def real(owner, param, value, lo=None, hi=None, lo_open=False, hi_open=False, infinite=False):
    if not _is_real(value):
        refuse(owner, param, value, 'must be a real number')
    x = float(value)
    if math.isnan(x):
        refuse(owner, param, value, 'must be a real number (not NaN)')
    if math.isinf(x) and not infinite:
        refuse(owner, param, value, 'must be finite')
    if lo is not None and (x < lo or (lo_open and x == lo)):
        refuse(owner, param, value, 'must be %s %r' % ('>' if lo_open else '>=', lo))
    if hi is not None and (x > hi or (hi_open and x == hi)):
        refuse(owner, param, value, 'must be %s %r' % ('<' if hi_open else '<=', hi))
    return x


def integer(owner, param, value, lo=None, hi=None):
    if not _is_real(value) or not math.isfinite(float(value)) or float(value) != math.floor(float(value)):
        refuse(owner, param, value, 'must be an integer')
    k = int(value)
    if lo is not None and k < lo:
        refuse(owner, param, value, 'must be >= %d' % lo)
    if hi is not None and k > hi:
        refuse(owner, param, value, 'must be <= %d' % hi)
    return k


SAMPLE_COUNT_MAX = 2 ** 31 - 1      # sample counts cross the C ABI as int32


def sample_count(owner, param, value, width):
    """a number of output samples: an integer in [1, SAMPLE_COUNT_MAX] whose sample table (value x width float64)
    can be allocated in this process (else refused with the memory it needs, not a MemoryError later)"""
    k = integer(owner, param, value, lo=1, hi=SAMPLE_COUNT_MAX)
    try:
        np.empty((k, max(1, int(width))), dtype=np.float64)
    except MemoryError:
        refuse(owner, param, value, 'needs %.3g GB for its sample table (%d columns), more than this process can '
               'allocate' % (k * max(1, int(width)) * 8.0 / 1e9, max(1, int(width))))
    return k


def array(owner, param, value, shape=None, ndim=None):
    try:
        a = np.array(value, dtype=float)
    except (TypeError, ValueError):
        refuse(owner, param, value, 'must be an array of real numbers')
    if ndim is not None and a.ndim != ndim:
        refuse(owner, param, value, 'must have %d dimension(s), has %d' % (ndim, a.ndim))
    if shape is not None:
        if a.ndim != len(shape) or any(s is not None and s != d for s, d in zip(shape, a.shape)):
            refuse(owner, param, value, 'has shape %s, expected %s'
                   % (tuple(a.shape), tuple('*' if s is None else s for s in shape)))
    if not np.isfinite(a).all():
        refuse(owner, param, value, 'must have finite entries')
    return a


def name(value, what='element'):
    if not isinstance(value, str) or not value:
        raise InputError('%s name %s must be a non-empty string' % (what, _show(value)))
    return value


def node(owner, param, value):
    if not isinstance(value, str) or not value:
        refuse(owner, param, value, 'must be a non-empty string (a node name)')
    return value


def bit(owner, param, value):
    if not isinstance(value, str) or not value:
        refuse(owner, param, value, 'must be a non-empty string (a gate, clock, comparator or logic output)')
    return value


def ordered(owner, low_param, low, high_param, high, strict=True):
    if low > high or (strict and low == high):
        raise InputError('%s: %s = %s must be %s %s = %s' % (owner, low_param, _show(low), '<' if strict else '<=',
                                                            high_param, _show(high)))


def limits(owner, lower, upper):
    lower = real(owner, 'lower', lower, infinite=True)
    upper = real(owner, 'upper', upper, infinite=True)
    if lower == math.inf:
        refuse(owner, 'lower', lower, 'must be < inf (a lower limit; -inf for none)')
    if upper == -math.inf:
        refuse(owner, 'upper', upper, 'must be > -inf (an upper limit; inf for none)')
    ordered(owner, 'lower', lower, 'upper', upper)
    return lower, upper


def element_value(kind, owner, value):
    if kind == 'R':
        return real(owner, 'R', value, lo=0.0, infinite=True)
    if kind in ('C', 'L'):
        return real(owner, kind, value, lo=0.0, lo_open=True)
    return real(owner, 'value', value)


def switch_parameters(owner, p):
    out = dict(ron=real(owner, 'ron', p['ron'], lo=0.0, infinite=True),
               roff=real(owner, 'roff', p['roff'], lo=0.0, infinite=True))
    if 'gate' in p:
        out['gate'] = bit(owner, 'gate', p['gate'])
    return out


def sensing_parameters(owner, p):
    out = {}
    for k in ('vt', 'it'):
        if k in p:
            out[k] = real(owner, k, p[k])
    for k in ('vh', 'ih'):
        if k in p:
            out[k] = real(owner, k, p[k], lo=0.0)
    if 'init' in p:
        if p['init'] not in (0, 1):
            refuse(owner, 'init', p['init'], 'must be 0 or 1')
        out['init'] = int(p['init'])
    return out


def charge_curve(owner, value):
    table = array(owner, 'qv', value)
    if table.ndim != 2 or table.shape[1] != 2 or table.shape[0] < 2:
        refuse(owner, 'qv', value, 'must be a list of at least two (v, q) pairs')
    table = table[np.argsort(table[:, 0])]
    if np.any(np.diff(table, axis=0) <= 0):
        refuse(owner, 'qv', value, 'must increase strictly in v and q')
    q0 = np.interp(0.0, table[:, 0], table[:, 1])
    if not table[0, 0] <= 0.0 <= table[-1, 0] or abs(q0) > 1e-12 * np.abs(table[:, 1]).max():
        refuse(owner, 'qv', value, 'must pass through the origin')
    return table


def windings_turns(owner, turns):
    out = [real(owner, 'N', N) for N in turns]
    if len(out) < 2 or any(N == 0 for N in out):
        refuse(owner, 'windings', list(turns), 'must be >= 2 windings with N != 0')
    return out


def transfer_function(owner, num, den):
    num = np.atleast_1d(array(owner, 'num', num))
    den = np.atleast_1d(array(owner, 'den', den))
    num = np.trim_zeros(num, 'f') if np.any(num) else np.zeros(1)
    den = np.trim_zeros(den, 'f')
    if den.size == 0:
        refuse(owner, 'den', list(den), 'must not be zero')
    if num.size > den.size:
        refuse(owner, 'num', list(num), 'makes the transfer function improper (deg num %d > deg den %d)'
               % (num.size - 1, den.size - 1))
    return num, den


def phasor(owner, magnitude, phase=0.0):
    return real(owner, 'AC magnitude', magnitude, lo=0.0), real(owner, 'AC phase', phase)


def diode_parameters(owner, p):
    out = dict(ron=real(owner, 'ron', p['ron'], lo=0.0), roff=real(owner, 'roff', p['roff'], lo=0.0, infinite=True))
    ordered(owner, 'ron', out['ron'], 'roff', out['roff'], strict=True)
    out['vf'] = real(owner, 'vf', p['vf'])
    out['tau'] = None if p.get('tau') is None else real(owner, 'tau', p['tau'], lo=0.0, lo_open=True)
    out['q0'] = real(owner, 'q0', p.get('q0', 0.0))
    return out
