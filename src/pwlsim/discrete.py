"""Clocks, sampled-data blocks with held registers and the logic network of the exact engine.

Bits.  Every discrete signal is a bit of the gate vector gv: switch gates (schedule- or trigger-driven), clock bits,
comparator outputs and the outputs of logic nodes.  A switch reads its gate bit; a LogicSource (a voltage source of
level vol / voh behind rout) reads its bit; registers and sequential nodes act on bit edges.  The gate vector is part
of the discrete signature of a periodic orbit: it must repeat (StructureError otherwise).

Clocks.  Circuit.Clock(name, period, offset, duty) is a bit high on [offset + k P, offset + k P + duty P); its edges
are scheduled events merged with the gate schedule (edges within 1e-12 T of a schedule edge are one instant), its
period enters the orbit of a periodic steady state like a source period (ratio p / q to T, orbit nper = lcm(p)).

Resets.  Circuit.Reset writes a value into a state of a continuous block at the edges of a bit (the same write,
without a register of its own).

Held registers.  A sampled block owns registers: states of kind 'H' (derivative 0, appended after the block states,
Newton unknowns of a periodic orbit, never moved by a constraint projection).  At an active edge of its clock bit the
block computes all new register values from the left limit z- (synchronous: every block clocked at the instant reads
the state before any write) and its inputs u = c^T (Y z-) + c0 in the configuration of that instant:
    linear     r+ = F [r-; u] + f0                       (DiscreteLTI / DiscreteTF / ZOH / UnitDelay / FIR)
    quantizer  y+ = offset + step k, k = clip(round((u - offset) / step), kmin, kmax)   (or the code k)
    PID        integrator I, previous error, output; output limits with clamping or tracking anti-windup
A register write is a jump of z at the instant: the constraints of the configuration are projected, the
configuration is re-resolved (impulsive input, as at a source step) and an armed trigger whose guard jumped across
zero fires.  Jacobian: Jz+ = R Jz- on the register rows (R = d r+ / d [r-; u] composed with d u / d z); a sampling
instant with a time gradient g (a crossing, a delayed bit) adds (R f- - f+) g, the saltation of a reset map.  A
register holds its value at t0- in x0; a run applies the clock edges at its start t0 (start-inclusive), so that a
periodic orbit closes on the left limits.

One instant.  The scheduled changes of an instant are applied together: source events (generator states at their
right limits), clock and schedule edges, delayed actions due, and the register writes of the blocks those edges clock
(read from z after the source events, before any write).  Then once: the configuration is resolved, every armed
guard is judged from the left limit of the instant to its right limit (a comparator flips only when its input
crossed its threshold across the instant's net change; a guard that reaches zero exactly at such an instant is judged
with it, not as a crossing before it), and the logic network acts on all bit changes of the instant at once.  What
the logic network then causes is a later round of the same instant: writes of blocks clocked by logic outputs, the
comparators judged across each such write, the logic again (a trip comparator that clears its own pulse within one
instant is such a causal round).  PLECS applies sample hits and source steps of one major step before its
comparators in the same way.

Logic nodes (evaluated at every instant where a bit changes, in topological order):
    combinational  buf not and or nand nor xor xnor mux lut, delay 0 (written at the instant) or > 0: transport
                   (every change of the function is reproduced after the delay) or inertial (a change that reverts
                   before it is due is cancelled)
    sequential     D / JK / T / SR flip-flops on a clock edge (data read at the left limit, asynchronous set / reset
                   levels dominate), SR latch (levels, dominant input), counter (bits LSB first), one-shot (pulse of
                   a given width, a pending action)
A zero-delay loop through combinational nodes, latches or the clock / set / reset inputs of sequential nodes is
refused when the network is compiled (LogicLoopError naming the nodes): the engine never iterates a logic loop.
The state of a sequential node is its output bit (with a delay: the value it will have after its pending writes).
Delayed outputs are pending actions with the time gradient of their instant (Newton unknowns of a periodic orbit).
"""
import math
import numpy as np

from .constants import MACHINE_EPSILON
from .errors import InputError, PWLError
from . import validate as V

EDGES = {'rise': 1, 'fall': 2, 'both': 3}
COMB_OPS = {'buf': 0, 'not': 1, 'and': 2, 'or': 3, 'nand': 4, 'nor': 5, 'xor': 6, 'xnor': 7, 'mux': 8, 'lut': 9}
OP_DFF, OP_JK, OP_T, OP_SRFF, OP_LATCH, OP_COUNTER, OP_ONESHOT = 20, 21, 22, 23, 30, 40, 50
FF_KINDS = {'d': OP_DFF, 'jk': OP_JK, 't': OP_T, 'sr': OP_SRFF}
BLK_LINEAR, BLK_QUANT, BLK_PID = 0, 1, 2
AW_MODES = {'none': 0, 'clamp': 1, 'track': 2}
INTEGRATOR_FORMS = {'backward': 0, 'forward': 1, 'tustin': 2}


class LogicLoopError(InputError):
    """a zero-delay loop in the logic network (combinational nodes, latches, clock / set / reset inputs): the
    engine does not iterate logic loops.  Attribute: nodes (names on the loop).  Break it with a delay, a
    flip-flop data input or the Latch primitive."""

    def __init__(self, msg='', nodes=()):
        InputError.__init__(self, msg)
        self.nodes = list(nodes)


def edge_active(code, old, new):
    """whether a bit change old -> new is an active edge of edge code 1 rise / 2 fall / 3 both"""
    if old == new:
        return False
    return bool((code & 1 and new) or (code & 2 and not new))


def comb_value(op, vals, table=None):
    """value of a combinational operator on the input bits vals"""
    if op == 0:
        return int(vals[0])
    if op == 1:
        return 1 - int(vals[0])
    if op in (2, 4):
        v = int(all(vals))
        return v if op == 2 else 1 - v
    if op in (3, 5):
        v = int(any(vals))
        return v if op == 3 else 1 - v
    if op in (6, 7):
        v = int(sum(int(x) for x in vals) & 1)
        return v if op == 6 else 1 - v
    if op == 8:
        return int(vals[1 + int(vals[0])])
    idx = 0
    for k, x in enumerate(vals):
        idx |= int(x) << k
    return int(table[idx])


def quantize(p, u):
    """(y, k) of a quantizer with p = (step, offset, kmin, kmax, floor, code)"""
    step, off, kmin, kmax, flo, code = p
    x = (u - off) / step
    k = math.floor(x) if flo else math.floor(x + 0.5)
    k = min(max(k, kmin), kmax)
    return (float(k) if code else off + step * k), k


def pid_step(p, r, e):
    """(r+, Fr, Fu) of the discrete PID with registers r = [I, e_prev, y] and error input e.
    p = (kp, ki, kd, ts, lower, upper, antiwindup, kt, integrator)."""
    kp, ki, kd, ts, lo, hi, aw, kt, form = p
    I, ep = r[0], r[1]
    if form == 0:
        inc, inc_e, inc_ep = ki * ts * e, ki * ts, 0.0
    elif form == 1:
        inc, inc_e, inc_ep = ki * ts * ep, 0.0, ki * ts
    else:
        inc, inc_e, inc_ep = 0.5 * ki * ts * (e + ep), 0.5 * ki * ts, 0.5 * ki * ts
    D = kd * (e - ep) / ts
    v = kp * e + I + inc + D
    # d v / d [I, ep, y] and d v / d e
    v_r = np.array([1.0, inc_ep - kd / ts, 0.0])
    v_e = kp + inc_e + kd / ts
    if v > hi:
        y, y_r, y_e, sat = hi, np.zeros(3), 0.0, 1
    elif v < lo:
        y, y_r, y_e, sat = lo, np.zeros(3), 0.0, -1
    else:
        y, y_r, y_e, sat = v, v_r, v_e, 0
    if aw == 1 and sat and sat * inc > 0.0:
        In, I_r, I_e = I, np.array([1.0, 0.0, 0.0]), 0.0          # clamping: no integration into the limit
    elif aw == 2 and sat:
        # tracking (back-calculation): I+ = I + inc + kt ts (y - v)
        g = kt * ts
        In = I + inc + g * (y - v)
        I_r = np.array([1.0, inc_ep, 0.0]) + g * (y_r - v_r)
        I_e = inc_e + g * (y_e - v_e)
    else:
        In, I_r, I_e = I + inc, np.array([1.0, inc_ep, 0.0]), inc_e
    rn = np.array([In, e, y])
    Fr = np.vstack([I_r, np.zeros(3), y_r])
    Fu = np.array([[I_e], [1.0], [y_e]])
    return rn, Fr, Fu


# =============================================================================================
# declarations (methods of pwlsim.Circuit)
# =============================================================================================
def _finite(name, what, x):
    return V.real(name, what, x)


def _edge_code(name, edge):
    if edge not in EDGES:
        V.refuse(name, 'edge', edge, 'must be one of %s' % sorted(EDGES))
    return EDGES[edge]


def _bit(name, b):
    return V.bit(name, 'bit', b)


def _shaped(name, what, x, rows, cols):
    """x as a rows x cols matrix (any input with rows x cols real entries, pwlsim.validate)"""
    a = V.array(name, what, x)
    if a.size != rows * cols:
        V.refuse(name, what, x, 'has %d entries, expected %d x %d' % (a.size, rows, cols))
    return a.reshape(rows, cols)


def ztf_realisation(num, den):
    """(Ad, Bd, Cd, Dd) of H(z) = num(z) / den(z) (descending powers of z, proper): controllable canonical form
    x0+ = -sum a_j x_j + u (den monic), y = (b - b0 a) x + b0 u with x_k the delayed copies of the state"""
    num = np.atleast_1d(np.array(num, float))
    den = np.atleast_1d(np.array(den, float))
    den = np.trim_zeros(den, 'f')
    num = np.trim_zeros(num, 'f') if np.any(num) else np.zeros(1)
    if den.size == 0:
        raise InputError('denominator is zero')
    n = den.size - 1
    if num.size - 1 > n:
        raise InputError('improper discrete transfer function (deg num %d > deg den %d)' % (num.size - 1, n))
    a = den / den[0]
    b = np.concatenate([np.zeros(n + 1 - num.size), num / den[0]])
    D = np.array([[b[0]]])
    if n == 0:
        return np.zeros((0, 0)), np.zeros((0, 1)), np.zeros((1, 0)), D
    A = np.zeros((n, n))
    A[0, :] = -a[1:]
    A[1:, :-1] = np.eye(n - 1)
    B = np.zeros((n, 1))
    B[0, 0] = 1.0
    C = (b[1:] - b[0] * a[1:]).reshape(1, n)
    return A, B, C, D


def zinv_to_z(b, a):
    """num, den in descending powers of z from b / a coefficients of z^-1 (H = sum b_k z^-k / sum a_k z^-k)"""
    b = np.atleast_1d(np.array(b, float))
    a = np.atleast_1d(np.array(a, float))
    m = max(b.size, a.size)
    return np.concatenate([b, np.zeros(m - b.size)]), np.concatenate([a, np.zeros(m - a.size)])


def integrator_tf(form, ts, gain=1.0):
    """(num, den) in z of the discrete integrator gain / s: 'forward' ts z^-1 / (1 - z^-1), 'backward'
    ts / (1 - z^-1), 'tustin' ts / 2 (1 + z^-1) / (1 - z^-1)"""
    k = float(gain) * float(ts)
    if form == 'forward':
        return [k], [1.0, -1.0]
    if form == 'backward':
        return [k, 0.0], [1.0, -1.0]
    if form == 'tustin':
        return [0.5 * k, 0.5 * k], [1.0, -1.0]
    raise InputError("integrator form must be 'forward', 'backward' or 'tustin'")


def differentiator_tf(form, ts, gain=1.0):
    """(num, den) in z of the discrete differentiator gain s: 'backward' (1 - z^-1) / ts, 'forward'
    (z - 1) / ts delayed by one sample ((1 - z^-1) z^-1 / ts), 'tustin' 2 / ts (1 - z^-1) / (1 + z^-1)"""
    k = float(gain) / float(ts)
    if form == 'backward':
        return [k, -k], [1.0, 0.0]
    if form == 'forward':
        return [k, -k], [1.0, 0.0, 0.0]
    if form == 'tustin':
        return [2.0 * k, -2.0 * k], [1.0, 1.0]
    raise InputError("differentiator form must be 'forward', 'backward' or 'tustin'")


class DiscreteElements(object):
    """Declarations of clocks, sampled blocks and logic nodes (methods of pwlsim.Circuit).  Every element has a
    unique name; bits are named by strings (gates, clocks, comparators, logic outputs)."""

    def _add_discrete(self, el):
        self._add(el)
        self._els.remove(el)                  # no terminals: not a network element
        self._discrete.append(el)
        return el.name

    @property
    def discrete(self):
        """clocks, sampled blocks, logic nodes and comparators in declaration order"""
        return list(self._discrete)

    # ------------------------------------------------------------------ clocks
    def Clock(self, name, period, offset=0.0, duty=0.5):
        """clock bit 'name': high on [offset + k period, offset + k period + duty period); its rising edges
        are the sampling instants of the blocks clocked by it (edge='rise')"""
        from .elements import _El
        period = V.real(name, 'period', period, lo=0.0, lo_open=True)
        duty = V.real(name, 'duty', duty, lo=0.0, hi=1.0, lo_open=True, hi_open=True)
        return self._add_discrete(_El('CLK', name, None, None, None, period=period,
                                      offset=_finite(name, 'offset', offset), high=duty * period))

    # ------------------------------------------------------------------ sampled blocks
    def _sampled(self, name, btype, inputs, clock, edge, F, f0, r0, regs, outputs, params=(), delay=0.0,
                 origin=None):
        from .elements import _El, control_terms
        delay = V.real(name, 'delay', delay, lo=0.0)
        if delay > 0:
            # the computed outputs are written 'delay' after the sampling instant: the block runs under an
            # internal name, and the sample of edge k reaches the visible outputs at edge k + delay.  On a Clock of
            # period P, delay = m P + r (0 < r <= P): m pipeline stages on the block's own clock carry the samples
            # in flight ('<name>~p<j>'), the output stage on the clock offset by r holds the visible outputs.  With
            # both edges of the Clock the samples in flight follow the two spacings of its edges: the stages stand on
            # clocks offset by equal parts of the delay, none longer than the smaller spacing, and each hands on the
            # sample of the one before while it is still held.  On
            # another bit the output stage is clocked by the bit delayed by 'delay' (transport): a sample reaches
            # the outputs only if the bit has no further active edge within the delay.
            core = name + '~c'
            self._sampled(core, btype, inputs, clock, edge, F, f0, r0, regs, outputs, params, 0.0, origin)
            ck = self._byname.get(clock)
            dclk = name + '~d'
            ny = len(outputs)
            y0 = [r0[k] for k in outputs]
            Fh = np.hstack([np.zeros((ny, ny)), np.eye(ny)])
            ins = ['%s.%s' % (core, regs[k]) for k in outputs]
            if ck is not None and ck.kind == 'CLK':
                period = ck.p['period']
                # m = ceil(delay / P) - 1, a delay within the clock-edge simultaneity (1e-12 P) of a multiple of P
                # taken as that multiple (its output edges are the clock's own edges)
                both = _edge_code(name, edge) == _edge_code(name, 'both')
                spacing = min(ck.p['high'], period - ck.p['high']) if both else period
                stages = max(int(math.ceil(delay / spacing - 1e-12)) - 1, 0)
                duty, last = ck.p['high'] / period, delay if both else delay - stages * period
                for j in range(stages):
                    stage = '%s~p%d' % (name, j)
                    if both:
                        clock = '%s~d%d' % (name, j)
                        self.Clock(clock, period, ck.p['offset'] + delay * (j + 1) / (stages + 1), duty)
                    self._sampled(stage, BLK_LINEAR, ins, clock, edge, Fh, np.zeros(ny), y0,
                                  ['y%d' % k for k in range(ny)], list(range(ny)), origin=('pipeline', core))
                    ins = ['%s.y%d' % (stage, k) for k in range(ny)]
                self.Clock(dclk, period, ck.p['offset'] + last, duty)
            else:
                self.Logic(dclk, 'buf', [clock], delay=delay)
            return self._sampled(name, BLK_LINEAR, ins, dclk, edge, Fh,
                                 np.zeros(ny), y0, ['y%d' % k for k in range(ny)], list(range(ny)),
                                 origin=('delayed', core, delay))
        if isinstance(inputs, (str, dict)):
            inputs = [inputs]
        ins = [control_terms('%s input %d' % (name, j), u) for j, u in enumerate(inputs)]
        nreg = len(regs)
        F = _shaped(name, 'register map', F, nreg, nreg + len(ins)) if btype == BLK_LINEAR else \
            np.zeros((nreg, nreg + len(ins)))
        f0 = _shaped(name, 'offset', f0, 1, nreg).ravel()
        r0 = _shaped(name, 'initial value', r0, 1, nreg).ravel()
        return self._add_discrete(_El('SMP', name, None, None, None, btype=btype, inputs=ins, clock=_bit(name, clock),
                                      edge=_edge_code(name, edge), F=F, f0=f0,
                                      r0=r0, regs=list(regs), outputs=list(outputs),
                                      params=tuple(params), origin=origin or (btype,)))

    def DiscreteLTI(self, name, inputs, Ad, Bd, Cd, Dd=None, clock=None, edge='rise', x0=None, y0=None, delay=0.0):
        """sampled linear block: at each active edge of the bit 'clock', from the left limit,
        y+ = Cd x- + Dd u,  x+ = Ad x- + Bd u  (u = the input expressions sampled at the instant).
        Registers '<name>.x<k>' (state) and '<name>.y<k>' (outputs, read by any expression), kind 'H'.
        delay > 0: the outputs are written delay after the sampling instant, also beyond one clock period (pipeline
        stages hold the samples in flight, an output stage on the delayed clock; computation delay of a digital
        controller, SIMPLIS T_ACQ)."""
        if clock is None:
            V.refuse(name, 'clock', clock, 'must name the bit that clocks the block')
        if isinstance(inputs, (str, dict)):
            inputs = [inputs]
        m = len(inputs)
        Ad = V.array(name, 'Ad', Ad) if np.size(Ad) else np.zeros((0, 0))
        nx = int(round(math.sqrt(Ad.size)))
        Ad = _shaped(name, 'Ad', Ad, nx, nx)
        Bd = _shaped(name, 'Bd', Bd, nx, m) if nx else np.zeros((0, m))
        if not nx and Dd is None:
            V.refuse(name, 'Dd', Dd, 'is needed by a block without states')
        if nx:
            Cd = V.array(name, 'Cd', Cd)
            ny = Cd.size // nx
            Cd = _shaped(name, 'Cd', Cd, ny, nx)
        else:
            ny = V.array(name, 'Dd', Dd).size // max(m, 1)
            Cd = np.zeros((ny, 0))
        Dd = np.zeros((ny, m)) if Dd is None else _shaped(name, 'Dd', Dd, ny, m)
        if ny == 0:
            V.refuse(name, 'Cd', Cd, 'must give at least one output')
        x0 = np.zeros(nx) if x0 is None else _shaped(name, 'x0', x0, 1, nx).ravel()
        y0 = np.zeros(ny) if y0 is None else _shaped(name, 'y0', y0, 1, ny).ravel()
        F = np.zeros((nx + ny, nx + ny + m))
        F[:nx, :nx] = Ad
        F[:nx, nx + ny:] = Bd
        F[nx:, :nx] = Cd
        F[nx:, nx + ny:] = Dd
        regs = ['x%d' % k for k in range(nx)] + ['y%d' % k for k in range(ny)]
        return self._sampled(name, BLK_LINEAR, inputs, clock, edge, F, np.zeros(nx + ny),
                             np.concatenate([x0, y0]), regs, list(range(nx, nx + ny)), delay=delay,
                             origin=('DiscreteLTI',))

    def DiscreteTF(self, name, input, num, den, clock, edge='rise', x0=None, y0=0.0, variable='z', delay=0.0):
        """sampled transfer function H = num / den of one input; variable 'z': coefficients in descending powers
        of z (PLECS Discrete Transfer Function); 'z^-1': b / a coefficients of z^-1 (H = sum b_k z^-k /
        sum a_k z^-k, the difference equation sum a_k y[n-k] = sum b_k u[n-k]).  Realised in controllable
        canonical form (states '<name>.x<k>', output '<name>.y0').  y0: the output held before the first sample."""
        if variable == 'z^-1':
            num, den = zinv_to_z(num, den)
        elif variable != 'z':
            raise InputError("%s: variable must be 'z' or 'z^-1'" % name)
        try:
            A, B, C, D = ztf_realisation(num, den)
        except PWLError as err:
            raise InputError('%s: %s' % (name, err)) from None
        r = self.DiscreteLTI(name, [input], A, B, C, D, clock=clock, edge=edge, x0=x0, y0=[y0], delay=delay)
        self._byname[name].p['origin'] = ('DiscreteTF', tuple(np.atleast_1d(np.array(num, float))),
                                          tuple(np.atleast_1d(np.array(den, float))))
        return r

    def ZOH(self, name, input, clock, edge='rise', y0=0.0, delay=0.0):
        """sample and hold: y+ = u at each active clock edge (output '<name>.y0')"""
        r = self._sampled(name, BLK_LINEAR, [input], clock, edge, [[0.0, 1.0]], [0.0], [y0], ['y0'], [0],
                          delay=delay, origin=('ZOH',))
        return r

    def UnitDelay(self, name, input, clock, k=1, edge='rise', y0=0.0):
        """z^-k: after the clock edge n the output '<name>.y0' holds the input sampled at edge n - k (registers
        '<name>.x0' .. '<name>.x<k-1>' hold the samples in flight)"""
        k = V.integer(name, 'k', k, lo=1)
        F = np.zeros((k + 1, k + 2))
        F[0, k + 1] = 1.0
        for j in range(1, k + 1):
            F[j, j - 1] = 1.0
        regs = ['x%d' % j for j in range(k)] + ['y0']
        return self._sampled(name, BLK_LINEAR, [input], clock, edge, F, np.zeros(k + 1), np.full(k + 1, float(y0)),
                             regs, [k], origin=('UnitDelay', k))

    def FIR(self, name, input, clock, taps, edge='rise', delay=0.0):
        """finite impulse response y[n] = sum_k taps[k] u[n-k] (output '<name>.y0')"""
        taps = np.atleast_1d(V.array(name, 'taps', taps))
        if taps.ndim != 1 or taps.size == 0:
            V.refuse(name, 'taps', taps, 'must be a non-empty list of numbers')
        return self.DiscreteTF(name, input, taps, np.concatenate([[1.0], np.zeros(taps.size - 1)]), clock,
                               edge=edge, variable='z^-1', delay=delay)

    def MovingAverage(self, name, input, clock, n, edge='rise', delay=0.0):
        """mean of the last n samples (FIR with n equal taps)"""
        n = V.integer(name, 'n', n, lo=1)
        return self.FIR(name, input, clock, np.full(n, 1.0 / n), edge=edge, delay=delay)

    def Quantizer(self, name, input, clock, step, lower=-math.inf, upper=math.inf, offset=0.0, rounding='round',
                  output='value', edge='rise', y0=0.0, delay=0.0):
        """sampling quantizer / ideal ADC: k = round((u - offset) / step) (rounding 'round': half up, 'floor':
        truncation), clipped to the levels inside [lower, upper]; output '<name>.y0' = offset + step k
        (output='value') or the code k (output='code').  Its Jacobian is 0 (locally constant)."""
        step = V.real(name, 'step', step, lo=0.0, lo_open=True)
        offset = V.real(name, 'offset', offset)
        lower = V.real(name, 'lower', lower, infinite=True)
        upper = V.real(name, 'upper', upper, infinite=True)
        kmin = -2.0 ** 62 if lower == -math.inf else float(math.ceil((lower - offset) / step - 1e-12))
        kmax = 2.0 ** 62 if upper == math.inf else float(math.floor((upper - offset) / step + 1e-12))
        if kmin > kmax:
            raise InputError('%s: no quantization level inside [lower, upper]' % name)
        if rounding not in ('round', 'floor') or output not in ('value', 'code'):
            raise InputError("%s: rounding 'round' / 'floor', output 'value' / 'code'" % name)
        return self._sampled(name, BLK_QUANT, [input], clock, edge, None, [0.0], [y0], ['y0'], [0],
                             (step, offset, kmin, kmax, 1 if rounding == 'floor' else 0, 1 if output == 'code' else 0),
                             delay=delay, origin=('Quantizer',))

    def ADC(self, name, input, clock, bits, lower, upper, output='code', edge='rise', delay=0.0, y0=0.0):
        """ideal n-bit ADC over [lower, upper): code k = floor((u - lower) / q), q = (upper - lower) / 2^bits,
        k in 0 .. 2^bits - 1 (a Quantizer with rounding 'floor'); output 'code' or 'value' (= lower + q k)"""
        bits = V.integer(name, 'bits', bits, lo=1, hi=62)
        lower, upper = V.real(name, 'lower', lower), V.real(name, 'upper', upper)
        V.ordered(name, 'lower', lower, 'upper', upper)
        q = (upper - lower) / 2.0 ** bits
        return self.Quantizer(name, input, clock, q, lower=lower, upper=upper - q, offset=lower,
                              rounding='floor', output=output, edge=edge, y0=y0, delay=delay)

    def Reset(self, name, block, clock, value=0.0, state=0, edge='rise'):
        """sets state 'state' of the continuous block 'block' (LTI / TF / Integrator / RateLimiter; a clamped
        integrator's value inside its limits) to 'value' at each active edge
        of the bit 'clock': a register write onto a block state, with the exact Jacobian (that row becomes 0) and the
        saltation of an event-driven edge (an integrator reset by a comparator on its own output: a phase
        accumulator, a carrier restarted by a clock).  Owns no register; the block keeps its declared x0."""
        from .elements import _El
        value = _finite(name, 'value', value)
        return self._add_discrete(_El('SMP', name, None, None, None, btype=BLK_LINEAR, inputs=[], clock=_bit(name, clock),
                                      edge=_edge_code(name, edge), F=np.zeros((1, 1)), f0=np.array([value]),
                                      r0=np.array([value]), regs=['reset'], outputs=[], params=(),
                                      origin=('Reset',), target=(V.name(block, 'block'),
                                                                 V.integer(name, 'state', state, lo=0))))

    def DiscretePID(self, name, input, clock, ts, kp, ki=0.0, kd=0.0, lower=-math.inf, upper=math.inf,
                    antiwindup='clamp', kt=None, integrator='backward', edge='rise', i0=0.0, y0=0.0, delay=0.0):
        """discrete PID on the error input e (an expression), sample time ts:
        v = kp e + I+ + kd (e - e_prev) / ts with I+ = I + ki ts e (backward), ki ts e_prev (forward),
        ki ts (e + e_prev) / 2 (tustin); output y = clip(v, lower, upper).  antiwindup 'clamp': the integrator
        holds while the output is limited and the increment points further into the limit; 'track': I+ += kt ts
        (y - v) while limited (kt default 1 / ts: the integrator is set so that the unlimited output equals the
        limited one); 'none'.  Registers '<name>.x0' (I), '<name>.x1' (e_prev), output '<name>.y0'."""
        p = [V.real(name, 'ts', ts, lo=0.0, lo_open=True)] + [V.real(name, k, v) for k, v in
                                                               (('kp', kp), ('ki', ki), ('kd', kd))]
        if antiwindup not in AW_MODES or integrator not in INTEGRATOR_FORMS:
            raise InputError('%s: antiwindup %s, integrator %s' % (name, sorted(AW_MODES), sorted(INTEGRATOR_FORMS)))
        lower = V.real(name, 'lower', lower, infinite=True)
        upper = V.real(name, 'upper', upper, infinite=True)
        V.ordered(name, 'lower', lower, 'upper', upper)
        kt = 1.0 / p[0] if kt is None else _finite(name, 'kt', kt)
        params = (p[1], p[2], p[3], p[0], lower, upper, AW_MODES[antiwindup], kt,
                  INTEGRATOR_FORMS[integrator])
        return self._sampled(name, BLK_PID, [input], clock, edge, None, np.zeros(3), [i0, 0.0, y0],
                             ['x0', 'x1', 'y0'], [2], params, delay=delay, origin=('DiscretePID',))

    # ------------------------------------------------------------------ logic
    def _logic(self, name, op, ins, outs, delay=0.0, inertial=False, **p):
        from .elements import _El
        delay = V.real(name, 'delay', delay, lo=0.0)
        if inertial and delay <= 0:
            raise InputError('%s: an inertial delay must be > 0' % name)
        return self._add_discrete(_El('LOG', name, None, None, None, op=op, ins=[_bit(name, b) for b in ins],
                                      outs=list(outs), delay=delay, inertial=bool(inertial), **p))

    def Logic(self, name, op, inputs, delay=0.0, inertial=False, table=None):
        """logic gate with output bit 'name': op in buf, not, and, or, nand, nor, xor, xnor, mux (inputs
        [select, in0, in1]), lut (table[sum in_k 2^k], at most 6 inputs).  delay: transport delay of the output
        (every change is reproduced), inertial=True: an output change that reverts before it is due is cancelled
        (pulses shorter than the delay are absorbed)."""
        if op not in COMB_OPS:
            raise InputError('%s: op must be one of %s' % (name, sorted(COMB_OPS)))
        if isinstance(inputs, str):
            inputs = [inputs]
        k = len(inputs)
        need = {'buf': 1, 'not': 1, 'mux': 3}.get(op)
        if (need is not None and k != need) or k < 1:
            raise InputError('%s: %s takes %s input(s)' % (name, op, need or '>= 1'))
        tab = None
        if op == 'lut':
            if k > 6 or table is None or len(table) != 2 ** k:
                raise InputError('%s: a lut has at most 6 inputs and a table of 2^k bits' % name)
            tab = [1 if v else 0 for v in table]
        return self._logic(name, COMB_OPS[op], inputs, [name], delay, inertial, table=tab)

    def FlipFlop(self, name, kind, clock, d=None, j=None, k=None, t=None, s=None, r=None, set=None, reset=None,
                 edge='rise', init=0, delay=0.0):
        """edge-triggered flip-flop with output bit 'name': kind 'd' (Q+ = D), 'jk', 't' (toggle when T), 'sr'
        (S sets, R resets, both: hold) on the active edge of 'clock'; the data inputs are read at the left limit
        of the edge.  set / reset: asynchronous active-high levels (reset dominates)."""
        if kind not in FF_KINDS:
            raise InputError('%s: kind must be one of %s' % (name, sorted(FF_KINDS)))
        data = {'d': [d], 'jk': [j, k], 't': [t], 'sr': [s, r]}[kind]
        if any(x is None for x in data):
            raise InputError('%s: a %s flip-flop needs inputs %s' % (name, kind, {'d': 'd', 'jk': 'j, k', 't': 't',
                                                                           'sr': 's, r'}[kind]))
        return self._logic(name, FF_KINDS[kind], [clock] + data, [name], delay, False, edge=_edge_code(name, edge),
                           set=set, reset=reset, init=1 if init else 0)

    def Latch(self, name, set, reset, dominant='reset', init=0, delay=0.0):
        """SR latch with output bit 'name' (levels): set high -> 1, reset high -> 0, both -> the dominant
        input, neither -> hold"""
        if dominant not in ('set', 'reset'):
            raise InputError("%s: dominant must be 'set' or 'reset'" % name)
        return self._logic(name, OP_LATCH, [set, reset], [name], delay, False, dominant=1 if dominant == 'set' else 0,
                           init=1 if init else 0)

    def Counter(self, name, clock, bits, modulus=None, down=False, reset=None, edge='rise', init=0):
        """binary counter: output bits '<name>.b0' (LSB) .. '<name>.b<bits-1>', counts the active edges of
        'clock' modulo 'modulus' (default 2^bits), down=True counts down; reset: asynchronous level"""
        bits = V.integer(name, 'bits', bits, lo=1, hi=30)
        modulus = 2 ** bits if modulus is None else V.integer(name, 'modulus', modulus, lo=1, hi=2 ** bits)
        init = V.integer(name, 'init', init, lo=0, hi=modulus - 1)
        return self._logic(name, OP_COUNTER, [clock], ['%s.b%d' % (name, k) for k in range(bits)], 0.0, False,
                           edge=_edge_code(name, edge), modulus=modulus, down=bool(down), reset=reset,
                           init=int(init))

    def OneShot(self, name, trigger, width, edge='rise', retrigger=False):
        """monostable: output bit 'name' goes high at an active edge of 'trigger' for 'width' seconds (an edge
        during the pulse restarts it with retrigger=True, is ignored otherwise)"""
        width = V.real(name, 'width', width, lo=0.0, lo_open=True)
        return self._logic(name, OP_ONESHOT, [trigger], [name], 0.0, False, edge=_edge_code(name, edge),
                           width=width, retrigger=bool(retrigger), init=0)

    def DeadTime(self, name, input, delay):
        """complementary outputs with dead time: '<name>.hi' rises 'delay' after 'input' rises and falls with
        it, '<name>.lo' rises 'delay' after 'input' falls and falls with it (two inertial delays and two AND
        gates: an input change that reverts within the delay never turns the other side on, and the side it
        turned off returns at once)"""
        self.Logic(name + '.dh', 'buf', [input], delay=delay, inertial=True)
        self.Logic(name + '.n', 'not', [input])
        self.Logic(name + '.dl', 'buf', [name + '.n'], delay=delay, inertial=True)
        self.Logic(name + '.hi', 'and', [input, name + '.dh'])
        return self.Logic(name + '.lo', 'and', [name + '.n', name + '.dl'])

    def Comparator(self, name, plus, minus=None, hysteresis=0.0, init=0, delay=0.0):
        """comparator with logic output bit 'name': 1 when (plus - minus) rises through +hysteresis / 2, 0 when
        it falls through -hysteresis / 2 (two triggers on the exact trajectory; plus, minus: expressions over
        outputs or numbers); delay: propagation delay of both transitions; init: the bit at a fresh start inside the
        hysteresis band (a fresh start reads the input)"""
        from .elements import _El, control_terms

        def side(x):
            return ([], V.real(name, 'level', x)) if isinstance(x, (int, float, np.integer, np.floating)) else \
                control_terms(name, x)
        tp, cp = side(plus)
        terms, const = list(tp), cp
        if minus is not None:
            tm, cm = side(minus)
            terms += [(nm, -c) for nm, c in tm]
            const -= cm
        h = V.real(name, 'hysteresis', hysteresis, lo=0.0)
        delay = V.real(name, 'delay', delay, lo=0.0)
        return self._add_discrete(_El('CMP', name, None, None, None, terms=terms, const=const, hysteresis=h,
                                      init=1 if init else 0, delay=delay))

    def LogicSource(self, name, np_, nm, bit, vol, voh, rout=0.0):
        """voltage source driven by a bit: v(np_) - v(nm) = voh (bit 1) or vol (bit 0) behind rout (>= 0; the
        SIMPLIS comparator / digital output stage).  A switch-type element: its level is part of the
        configuration, a bit change rebuilds nothing."""
        from .elements import _El
        rout = V.real(name, 'rout', rout, lo=0.0)
        return self._add(_El('SW', name, self._n(np_), self._n(nm), None, ron=rout, roff=rout, gate=_bit(name, bit),
                             logic=(_finite(name, 'vol', vol), _finite(name, 'voh', voh))))


# =============================================================================================
# compiled network
# =============================================================================================
class _Node(object):
    __slots__ = ('name', 'op', 'ins', 'outs', 'delay', 'inertial', 'edge', 'set', 'reset', 'init', 'table',
                 'modulus', 'down', 'width', 'retrigger', 'dominant')


class _Block(object):
    __slots__ = ('name', 'btype', 'clock', 'edge', 'off', 'nreg', 'nin', 'coef', 'const', 'F', 'f0', 'params',
                 'rows_cache', 'target', 'regs')


class DiscreteNet(object):
    """the compiled discrete layer of a network: clock streams, logic nodes in evaluation order, sampled blocks
    with their register offsets and input rows (immutable; the run owns its pending actions and the list of
    blocks clocked at the current instant)"""

    def __init__(self):
        self.clocks = []            # [(bit, period, offset, high)]
        self.nodes = []             # evaluation order
        self.blocks = []
        self.init = {}              # bit -> value at a fresh start
        self.reg_index = np.zeros(0, dtype=int)
        self.driven = set()         # bits written by the discrete layer (clocks, logic outputs, comparators)
        self.comparators = []       # comparator bits; comparator k owns the triggers 2k (on) and 2k + 1 (off)

    # ------------------------------------------------------------------ bits
    def settle(self, t, prev, gv, pending, dlog, grad, deferred, withdrawn):
        """evaluate the logic network at an instant where bits changed from prev (left limit) to gv (written
        in place): zero-delay outputs are written, delayed ones become pending actions (grad: their time
        gradient), inertial ones cancel a reverted change.  Appends the sampled blocks clocked at this instant to
        deferred.  withdrawn (owned by the run): the pending actions an inertial node cancelled, with the instant;
        an input that reverts within the same instant (a change and its reversal at one time, from the rounds of
        an instant: source step, gate edges, register writes) reinstates the cancelled action unchanged."""
        changed = False
        for nd in self.nodes:
            op = nd.op
            if op < 20:
                vn = comb_value(op, [gv[i] for i in nd.ins], nd.table)
                out = nd.outs[0]
                if nd.delay == 0.0:
                    gv[out] = vn
                    continue
                if nd.inertial:
                    if vn == comb_value(op, [prev[i] for i in nd.ins], nd.table):
                        continue
                    if _reinstate(pending, withdrawn, t, out, vn):
                        changed = True
                        continue
                    _withdraw(pending, withdrawn, t, out)
                    if vn != gv[out]:
                        _schedule(pending, dlog, t, nd.delay, out, vn, grad)
                        changed = True
                elif vn != _future(pending, gv, out):
                    # transport: the line reproduces the function after the delay; a change is scheduled when the
                    # function differs from the value the line's pending writes leave (also at a start whose left
                    # limit is not a fixed point of the node, e.g. a delayed inverter on its own output)
                    _schedule(pending, dlog, t, nd.delay, out, vn, grad)
                    changed = True
                continue
            if op in (OP_DFF, OP_JK, OP_T, OP_SRFF):
                out = nd.outs[0]
                q = _future(pending, gv, out)
                clk = nd.ins[0]
                if nd.reset >= 0 and gv[nd.reset]:
                    qn = 0
                elif nd.set >= 0 and gv[nd.set]:
                    qn = 1
                elif edge_active(nd.edge, prev[clk], gv[clk]):
                    a = prev[nd.ins[1]]
                    if op == OP_DFF:
                        qn = int(a)
                    elif op == OP_JK:
                        b = prev[nd.ins[2]]
                        qn = int((a and not q) or (not b and q))
                    elif op == OP_T:
                        qn = q ^ int(a)
                    else:
                        b = prev[nd.ins[2]]
                        qn = 1 if (a and not b) else (0 if (b and not a) else q)
                else:
                    continue
                changed |= _write(nd, pending, dlog, gv, t, out, qn, q, grad)
                continue
            if op == OP_LATCH:
                out = nd.outs[0]
                q = _future(pending, gv, out)
                s, r = gv[nd.ins[0]], gv[nd.ins[1]]
                qn = nd.dominant if (s and r) else (1 if s else (0 if r else q))
                changed |= _write(nd, pending, dlog, gv, t, out, qn, q, grad)
                continue
            if op == OP_COUNTER:
                c = 0
                for k, b in enumerate(nd.outs):
                    c |= int(gv[b]) << k
                cn = c
                if nd.reset >= 0 and gv[nd.reset]:
                    cn = 0
                elif edge_active(nd.edge, prev[nd.ins[0]], gv[nd.ins[0]]):
                    cn = (c - 1) % nd.modulus if nd.down else (c + 1) % nd.modulus
                for k, b in enumerate(nd.outs):
                    gv[b] = (cn >> k) & 1
                continue
            if op == OP_ONESHOT:
                out = nd.outs[0]
                if not edge_active(nd.edge, prev[nd.ins[0]], gv[nd.ins[0]]):
                    continue
                active = gv[out] == 1 or any(p_[1] == out for p_ in pending)
                if active and not nd.retrigger:
                    continue
                _cancel(pending, out)
                gv[out] = 1
                _schedule(pending, dlog, t, nd.width, out, 0, grad)
                changed = True
        if changed:
            pending.sort(key=lambda p_: p_[0])
        deferred.extend(self.clocked(prev, gv))

    def clocked(self, prev, gv):
        """the sampled blocks with an active edge of their clock bit from prev to gv"""
        return [bi for bi, b in enumerate(self.blocks) if edge_active(b.edge, prev[b.clock], gv[b.clock])]

    def comparator_levels(self, triggers, a, z, gv, tol=None):
        """a fresh start: every comparator bit from the sign of its input in configuration a at z (1 above
        +hysteresis / 2, 0 below -hysteresis / 2, its init inside the band); returns whether a bit changed.
        tol(i): a margin for trigger i (a continued run: only a bit its input contradicts by more than the guard's
        event tolerance changes; a comparator that has just fired stays)"""
        if not self.comparators:
            return False
        Yz = a.Y @ z
        changed = False
        for k, bit in enumerate(self.comparators):
            on, off = triggers[2 * k], triggers[2 * k + 1]
            m_on, m_off = (0.0, 0.0) if tol is None else (tol(2 * k), tol(2 * k + 1))
            v = 1 if on.coef @ Yz + on.const > m_on else (0 if off.coef @ Yz + off.const < -m_off else gv[bit])
            if v != gv[bit]:
                gv[bit] = v
                changed = True
        return changed

    def fresh_start(self, gv):
        """bits at a fresh start: every combinational output consistent with its inputs, delays ignored
        (evaluation order)"""
        for nd in self.nodes:
            if nd.op < 20:
                gv[nd.outs[0]] = comb_value(nd.op, [gv[i] for i in nd.ins], nd.table)

    # ------------------------------------------------------------------ registers
    def input_rows(self, b, a):
        """rows c (nin x N) with u = c z of block b in configuration a (output map a.Y, constant on the '1'
        column)"""
        cache = b.rows_cache
        if cache is not None and cache[0] is a:
            return cache[1]
        rows = b.coef @ a.Y
        rows[:, self.ic_col] += b.const
        b.rows_cache = (a, rows)
        return rows

    def circulating(self):
        """[(label, state index)] of the circulating registers: in a block whose update reads no input, the registers
        each copied from one register of the block (row of F with a single 1, no constant) that lie on a cycle of
        these copies (a code word rotating in a register ring, a constant held by r+ = r).  Every value of them is
        periodic under the register map (multiplier-1 directions for every value), so a periodic steady state holds
        them at the declared value, as a conserved quantity; registers computed from them (an output register) are
        not held"""
        out = []
        for b in self.blocks:
            if b.target or b.btype != BLK_LINEAR:
                continue
            if np.any(b.F[:, b.nreg:]) and (np.any(b.coef) or np.any(b.const)):
                continue
            Fr = b.F[:, :b.nreg]
            src = {}
            for i in range(b.nreg):
                nz = np.flatnonzero(Fr[i])
                if b.f0[i] == 0.0 and len(nz) == 1 and Fr[i, nz[0]] == 1.0:
                    src[i] = int(nz[0])
            for i in sorted(src):
                j, seen = src[i], {i}
                while j in src and j not in seen:
                    seen.add(j)
                    j = src[j]
                if j == i:
                    out.append(('%s.%s' % (b.name, b.regs[i]), b.off + i))
        return out

    def write(self, blocks, a, z, Jz, vecs=(), rounding=None):
        """the register writes of the blocks clocked at an instant (configuration a, left limit z): all blocks
        read z before any write.  Returns (z+, Jz+, mapped vecs) with Jz+ rows of the registers
        Fr Jz[r] + Fu c Jz and the vectors mapped the same way (R v).  rounding (a vector over the states, or None):
        raised to the arithmetic rounding bound of each register written, (terms + 2) eps (|Fr| |r| + |Fu| |c| |z| +
        |f0|): a register is exact to that bound after its map (periodic.register_residual)"""
        seen = []
        for bi in blocks:
            if bi not in seen:
                seen.append(bi)
        ups = []
        for bi in seen:
            b = self.blocks[bi]
            C = self.input_rows(b, a)
            u = C @ z
            r = z[b.off:b.off + b.nreg]
            rn, Fr, Fu = block_step(b, r, u)
            ups.append((b, rn, Fr, Fu, C))
            if rounding is not None and b.nreg:
                f0 = np.abs(b.f0) if b.btype == BLK_LINEAR else 0.0
                rho = (b.nreg + b.nin + 2) * MACHINE_EPSILON * (np.abs(Fr) @ np.abs(r)
                                                                + np.abs(Fu) @ (np.abs(C) @ np.abs(z)) + f0)
                np.maximum(rounding[b.off:b.off + b.nreg], rho, out=rounding[b.off:b.off + b.nreg])
        zn = z.copy()
        for b, rn, Fr, Fu, C in ups:
            zn[b.off:b.off + b.nreg] = rn
        Jn = None
        if Jz is not None:
            Jn = Jz.copy()
            for b, rn, Fr, Fu, C in ups:
                Jn[b.off:b.off + b.nreg] = Fr @ Jz[b.off:b.off + b.nreg] + Fu @ (C @ Jz)
        out = []
        for v in vecs:
            w = v.copy()
            for b, rn, Fr, Fu, C in ups:
                w[b.off:b.off + b.nreg] = Fr @ v[b.off:b.off + b.nreg] + Fu @ (C @ v)
            out.append(w)
        return zn, Jn, out

    # ------------------------------------------------------------------ C++ upload
    def pack(self):
        """(int32 array, float64 array) in the layout of pwl_engine_set_discrete (cpp/src/discrete.cpp)"""
        I, R = [len(self.clocks), len(self.nodes), len(self.blocks), self.ic_col], []
        for (bit, P, off, high) in self.clocks:
            I.append(bit)
            R += [P, off, high]
        for nd in self.nodes:
            I += [nd.op, len(nd.ins), len(nd.outs), nd.edge, nd.set, nd.reset, int(nd.inertial), nd.modulus,
                  int(nd.down), int(nd.retrigger), nd.dominant, len(nd.table or ())]
            I += list(nd.ins) + list(nd.outs) + list(nd.table or ())
            R += [nd.delay, nd.width]
        for b in self.blocks:
            I += [b.btype, b.clock, b.edge, b.off, b.nreg, b.nin, b.coef.shape[1], len(b.params)]
            R += list(b.coef.ravel()) + list(b.const) + list(b.F.ravel()) + list(b.f0) + [float(x) for x in b.params]
        I += [len(self.comparators)] + list(self.comparators)
        I += [len(self.init)]
        for bit, v in sorted(self.init.items()):
            I += [bit, int(v)]
        return np.array(I, dtype=np.int32), np.array(R, dtype=np.float64)


def block_step(b, r, u):
    """(r+, Fr, Fu) of block b from registers r and inputs u"""
    if b.btype == BLK_LINEAR:
        v = b.F @ np.concatenate([r, u]) + b.f0
        return v, b.F[:, :b.nreg], b.F[:, b.nreg:]
    if b.btype == BLK_QUANT:
        y, _ = quantize(b.params, float(u[0]))
        return np.array([y]), np.zeros((1, 1)), np.zeros((1, 1))
    return pid_step(b.params, r, float(u[0]))


def _future(pending, gv, bit):
    for p_ in reversed(pending):
        if p_[1] == bit:
            return p_[2]
    return int(gv[bit])


def _cancel(pending, bit):
    pending[:] = [p_ for p_ in pending if p_[1] != bit]


def _withdraw(pending, withdrawn, t, bit):
    """cancel the pending actions of bit, kept in withdrawn with the instant t (entries of earlier instants are
    dropped)"""
    withdrawn[:] = [w_ for w_ in withdrawn if w_[0] == t]
    withdrawn.extend((t, p_) for p_ in pending if p_[1] == bit)
    _cancel(pending, bit)


def _reinstate(pending, withdrawn, t, bit, value):
    """put back an action of bit writing value that was withdrawn at this instant t; whether one was found"""
    for k, (tw, p_) in enumerate(withdrawn):
        if tw == t and p_[1] == bit and p_[2] == value:
            del withdrawn[k]
            pending.append(p_)
            return True
    return False


def _schedule(pending, dlog, t, delay, bit, value, grad):
    pending.append((t + delay, bit, int(value), None if grad is None else grad.copy()))
    dlog.append((t, t + delay))


def _write(nd, pending, dlog, gv, t, out, qn, q, grad):
    """output write of a sequential node: at once, or after its delay when the value changes"""
    if nd.delay == 0.0:
        gv[out] = qn
        return False
    if qn == q:
        return False
    _schedule(pending, dlog, t, nd.delay, out, qn, grad)
    return True


def discrete_bits(decls):
    """the bits the discrete declarations define (clocks, logic outputs, comparators) followed by the bits they
    only read (logic inputs, clocks of sampled blocks: gates of the schedule or of triggers), in order"""
    bits, reads = [], []
    for e in decls:
        if e.kind == 'CLK' or e.kind == 'CMP':
            bits.append(e.name)
        elif e.kind == 'LOG':
            bits += e.p['outs']
            reads += e.p['ins'] + [b for b in (e.p.get('set'), e.p.get('reset')) if b is not None]
        elif e.kind == 'SMP':
            reads.append(e.p['clock'])
    return bits + [b for b in reads if b not in bits]


def allocate_registers(net, decls):
    """register states (kind 'H') of the sampled blocks, appended to net.x_names / x_kind / x_el"""
    net.smp_x = {}
    for e in decls:
        if e.kind != 'SMP' or 'target' in e.p:
            continue
        net.smp_x[e.name] = len(net.x_names)
        for rn in e.p['regs']:
            net.x_names.append('%s.%s' % (e.name, rn))
            net.x_kind.append('H')
            net.x_el.append(e)


def compile_discrete(net, decls):
    """DiscreteNet of the compiled network net (bits in net.gate_names, outputs in net.out_index)"""
    disc = DiscreteNet()
    gidx = {g: i for i, g in enumerate(net.gate_names)}
    disc.ic_col = net.n + net.ic

    disc.read = {}             # bits the layer reads and does not write -> a reader (the schedule or a trigger drives them)

    def bit(owner, b):
        if b not in gidx:
            raise InputError('%s: unknown bit %r (bits: %s)' % (owner, b, net.gate_names))
        disc.read.setdefault(gidx[b], owner)
        return gidx[b]

    writer = {}
    for e in decls:
        if e.kind == 'CLK':
            disc.clocks.append((gidx[e.name], e.p['period'], e.p['offset'], e.p['high']))
            writer[e.name] = e.name
        elif e.kind == 'CMP':
            writer[e.name] = e.name
            disc.init[gidx[e.name]] = e.p['init']
            disc.comparators.append(gidx[e.name])
        elif e.kind == 'LOG':
            for o in e.p['outs']:
                if o in writer:
                    raise InputError('%s: bit %r is already written by %s' % (e.name, o, writer[o]))
                writer[o] = e.name
    disc.driven = set(gidx[b] for b in writer)
    nodes = []
    for e in decls:
        if e.kind != 'LOG':
            continue
        p = e.p
        nd = _Node()
        nd.name, nd.op = e.name, p['op']
        nd.ins = [bit(e.name, b) for b in p['ins']]
        nd.outs = [gidx[b] for b in p['outs']]
        nd.delay, nd.inertial = p['delay'], p['inertial']
        nd.edge = p.get('edge', 0)
        nd.set = -1 if p.get('set') is None else bit(e.name, p['set'])
        nd.reset = -1 if p.get('reset') is None else bit(e.name, p['reset'])
        nd.table = p.get('table')
        nd.modulus = int(p.get('modulus', 0))
        nd.down = bool(p.get('down', False))
        nd.width = float(p.get('width', 0.0))
        nd.retrigger = bool(p.get('retrigger', False))
        nd.dominant = int(p.get('dominant', 0))
        nd.init = int(p.get('init', 0))
        if nd.op == OP_COUNTER:
            for k, o in enumerate(nd.outs):
                disc.init[o] = (nd.init >> k) & 1
        elif nd.op >= 20:
            disc.init[nd.outs[0]] = nd.init
        nodes.append(nd)
    disc.nodes = _evaluation_order(nodes)
    for e in decls:
        if e.kind != 'SMP':
            continue
        p = e.p
        b = _Block()
        b.name, b.btype = e.name, p['btype']
        b.target = 'target' in p
        b.regs = list(p['regs'])
        b.clock = bit(e.name, p['clock'])
        b.edge = p['edge']
        if 'target' in p:
            block, k = p['target']
            if block not in net.blk_x or not 0 <= k < _block_states(net, block):
                raise InputError('%s: no state %d of a block %r (blocks: %s)' % (e.name, k, block, sorted(net.blk_x)))
            b.off = net.blk_x[block] + k
            seg = net.x_el[b.off].p.get('segment')
            if seg is not None and seg[0] == 'clamp' and not seg[2] <= p['f0'][0] <= seg[3]:
                V.refuse(e.name, 'value', float(p['f0'][0]), 'must lie in the limits [%r, %r] of the clamped integrator '
                         '%s' % (seg[2], seg[3], block))
        else:
            b.off = net.smp_x[e.name]
        b.nreg = len(p['regs'])
        b.nin = len(p['inputs'])
        b.coef = np.zeros((b.nin, net.n_out))
        b.const = np.zeros(b.nin)
        for j, (terms, c0) in enumerate(p['inputs']):
            for nm_, c in terms:
                if nm_ not in net.out_index:
                    raise InputError('%s: unknown output %r in input %d (e.g. %s ...)'
                                   % (e.name, nm_, j, ', '.join(net.out_names[:6])))
                b.coef[j, net.out_index[nm_]] += c
            b.const[j] = c0
        b.F = p['F'] if p['btype'] == BLK_LINEAR else np.zeros((b.nreg, b.nreg + b.nin))
        b.f0 = p['f0']
        b.params = p['params']
        b.rows_cache = None
        disc.blocks.append(b)
    # every state a block writes: its registers, for a reset the block state it sets
    written = set(i for i, k in enumerate(net.x_kind) if k == 'H')
    for b in disc.blocks:
        written.update(range(b.off, b.off + b.nreg))
    disc.reg_index = np.array(sorted(written), dtype=int)
    return disc


def _block_states(net, block):
    """the number of states of the continuous block 'block'"""
    return sum(1 for nm in net.x_names if nm.startswith(block + '.x') and nm[len(block) + 2:].isdigit())


def _evaluation_order(nodes):
    """topological order over the zero-delay dependences (LogicLoopError on a loop)"""
    by_out = {}
    for k, nd in enumerate(nodes):
        for o in nd.outs:
            by_out[o] = k
    deps = []
    for nd in nodes:
        if nd.op < 20 or nd.op == OP_LATCH:
            reads = list(nd.ins)
        elif nd.op in (OP_DFF, OP_JK, OP_T, OP_SRFF):
            reads = [nd.ins[0]] + [b for b in (nd.set, nd.reset) if b >= 0]
        elif nd.op == OP_COUNTER:
            reads = [nd.ins[0]] + ([nd.reset] if nd.reset >= 0 else [])
        else:
            reads = [nd.ins[0]]
        # a dependence on a node whose output is delayed is not an instantaneous one
        deps.append(sorted(set(by_out[b] for b in reads if b in by_out and nodes[by_out[b]].delay == 0.0)))
    order, state = [], [0] * len(nodes)

    def visit(k, path):
        if state[k] == 2:
            return
        if state[k] == 1:
            cyc = path[path.index(k):] + [k]
            names = [nodes[i].name for i in cyc]
            raise LogicLoopError('zero-delay logic loop %s: the engine does not iterate logic loops; break it with '
                                 'a delay, a flip-flop or the Latch primitive' % ' -> '.join(names), names)
        state[k] = 1
        for j in deps[k]:
            visit(j, path + [k])
        state[k] = 2
        order.append(nodes[k])

    for k in range(len(nodes)):
        visit(k, [])
    return order


def circuit_triggers(decls):
    """[(name, terms, const, direction, bit, value, delay)] of the comparators: rising crossing of
    (plus - minus) - h / 2 writes 1, falling crossing of (plus - minus) + h / 2 writes 0"""
    out = []
    for e in decls:
        if e.kind != 'CMP':
            continue
        h = 0.5 * e.p['hysteresis']
        out.append((e.name + '.on', e.p['terms'], e.p['const'] - h, 1, e.name, 1, e.p['delay']))
        out.append((e.name + '.off', e.p['terms'], e.p['const'] + h, -1, e.name, 0, e.p['delay']))
    return out


# =============================================================================================
# clock edges (schedule merge)
# =============================================================================================
def clock_level(c, t, eps):
    """level of clock (bit, P, off, high) right after time t (edges within eps of t count as reached)"""
    _, P, off, high = c
    ph = (t - off) - math.floor((t - off) / P) * P
    if ph >= P - eps:
        ph = 0.0
    return 1 if ph < high - eps else 0


def clock_edges(c, t0, t1, eps, inclusive=False):
    """edges (t, bit, value) of clock c strictly inside (t0, t1) (inclusive: [t0, t1)) in time order"""
    bit, P, off, high = c
    out = []
    k = math.floor((t0 - off) / P) - 1
    while True:
        base = off + k * P
        if base >= t1 + eps:
            break
        for te, v in ((base, 1), (base + high, 0)):
            lo_ok = (te >= t0 - eps) if inclusive else (te > t0 + eps)
            if lo_ok and te < t1 - eps:
                out.append((te, bit, v))
        k += 1
    return out
