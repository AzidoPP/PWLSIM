"""Time-varying independent sources as exact generator states .

A source value is V(t) = d + sum_g c_g . w_g(t): d is the constant offset (the source's own input column u, changed by
Circuit.set without a rebuild), every w_g is a generator: states of kind 'G' inside the state vector x with
w_g' = S_g w_g (S_g block diagonal, configuration-independent).  The trajectory of the whole circuit therefore stays an
exponential polynomial z(t) = e^{M t} z0 between events and the exact propagation, event search, extrema, integrals and
saltation Jacobians apply unchanged.

S blocks: ('J', lam, L) a Jordan chain of length L with eigenvalue lam (w = [y, y', ..., y^(L-1)] for lam = 0:
polynomials of degree L-1; lam < 0: exponentials), ('R', alpha, omega) a damped rotation of two states
(w = A e^{-alpha t} [sin(omega t + phi), cos(omega t + phi)]).

Schedule of a generator: the generator is re-anchored (its states set from the closed form) at its knots.  Mode 'O'
(one-shot): absolute knot times; mode 'P' (periodic, period P given as a double): knots in [0, P), knot 0 at 0,
repeated every P after the delay td; mode 'F' (periodic by frequency f given as a double): one knot at 0 per period
1 / f (local time from the exact product f (t - td) in double-double arithmetic, so that the phase after 1e6 periods is
as accurate as after one).  Before the first knot (or the delay) the states hold 'before', an equilibrium of S.  Every
knot carries a flag 'jump': the anchored vector differs from the left limit of the previous piece (a value step or a
derivative corner); knots without it (the period anchors of a sine) are pure re-anchors that only remove rounding.

The C++ core implements the same anchor / next-event algorithm (cpp/src/generators.cpp) from the same uploaded
schedule; both evaluate the closed forms, never a stored trajectory."""
import math
import numpy as np

from .errors import InputError, PWLError

JUMP_RTOL = 1e-13          # (tol) a knot vector equal to the left limit to this relative size is a pure re-anchor


# =============================================================================================
# double-double helpers (local time of a periodic schedule without rounding growth in t)
# =============================================================================================
def _two_sum(a, b):
    s = a + b
    bb = s - a
    return s, (a - (s - bb)) + (b - bb)


def _split(a):
    c = 134217729.0 * a
    hi = c - (c - a)
    return hi, a - hi


def _two_prod(a, b):
    p = a * b
    ah, al = _split(a)
    bh, bl = _split(b)
    return p, ((ah * bh - p) + ah * bl + al * bh) + al * bl


def local_time_period(t, td, P):
    """(j, r): t - td = j P + r with 0 <= r < P, r rounded from the exact remainder (may round to P)"""
    dh, dl = _two_sum(t, -td)
    j = math.floor(dh / P)
    for _ in range(3):
        ph, pl = _two_prod(float(j), P)
        r = (dh - ph) + (dl - pl)
        # If the subtraction is just below a period boundary, adding P
        # can round back to P. Return the quotient and its own remainder
        # together, even when the upper end rounds to exactly P.
        if -P <= r < 0.0:
            return j - 1, P + r
        if r < 0.0:
            j -= 1
        elif r >= P:
            j += 1
        else:
            return j, r
    ph, pl = _two_prod(float(j), P)
    return j, (dh - ph) + (dl - pl)


def local_time_freq(t, td, f):
    """(j, r): f (t - td) = j + c with 0 <= c < 1 from the exact product, r = c / f"""
    dh, dl = _two_sum(t, -td)
    ch, cl = _two_prod(f, dh)
    cl += f * dl
    j = math.floor(ch)
    for _ in range(3):
        c = (ch - j) + cl
        if -1.0 <= c < 0.0:
            return j - 1, (1.0 + c) / f
        if c < 0.0:
            j -= 1
        elif c >= 1.0:
            j += 1
        else:
            return j, c / f
    return j, min(max((ch - j) + cl, 0.0), 1.0) / f


# =============================================================================================
# one generator
# =============================================================================================
def _block_dim(b):
    return 2 if b[0] == 'R' else int(b[2])


def block_matrix(blocks):
    d = sum(_block_dim(b) for b in blocks)
    S = np.zeros((d, d))
    o = 0
    for b in blocks:
        if b[0] == 'J':
            lam, L = float(b[1]), int(b[2])
            for i in range(L):
                S[o + i, o + i] = lam
                if i + 1 < L:
                    S[o + i, o + i + 1] = 1.0
            o += L
        else:
            al, om = float(b[1]), float(b[2])
            S[o:o + 2, o:o + 2] = [[-al, om], [-om, -al]]
            o += 2
    return S


def propagate_blocks(blocks, v, h):
    """closed form e^{S h} v"""
    w = np.empty(len(v))
    o = 0
    for b in blocks:
        if b[0] == 'J':
            lam, L = float(b[1]), int(b[2])
            e = math.exp(lam * h) if lam != 0.0 else 1.0
            for i in range(L):
                acc = 0.0
                fac = 1.0
                for jj in range(L - i):
                    if jj:
                        fac *= h / jj
                    acc += v[o + i + jj] * fac
                w[o + i] = e * acc
            o += L
        else:
            al, om = float(b[1]), float(b[2])
            e = math.exp(-al * h) if al != 0.0 else 1.0
            cs, sn = math.cos(om * h), math.sin(om * h)
            s0, c0 = v[o], v[o + 1]
            w[o] = e * (cs * s0 + sn * c0)
            w[o + 1] = e * (-sn * s0 + cs * c0)
            o += 2
    return w


class GenSpec(object):
    """one generator group of a source law (internal; see the module docstring).  Public constructors of user laws:
    Generator(S, c, w0, ...) and ExpPoly(blocks, c, w0, ...)."""
    __slots__ = ('blocks', 'c', 'mode', 'td', 'P', 'f', 'knots', 'vecs', 'jump', 'before', 'act_jump')

    def __init__(self, blocks, c, mode, td, P, f, knots, vecs, before):
        self.blocks = tuple(tuple(b) for b in blocks)
        self.c = np.asarray(c, float).copy()
        self.mode = mode
        self.td = float(td)
        self.P = float(P)
        self.f = float(f)
        self.knots = np.asarray(knots, float).copy()
        d = self.dim
        self.vecs = np.asarray(vecs, float).reshape(len(self.knots), d).copy()
        self.before = np.asarray(before, float).reshape(d).copy()
        if self.c.shape != (d,):
            raise PWLError('generator: output row c must have %d entries' % d)
        for X in (self.c, self.knots, self.vecs, self.before):
            if not np.isfinite(X).all():
                raise InputError('source law: non-finite parameter')
        if mode in ('P', 'F'):
            if not (self.P > 0.0 and math.isfinite(self.P)):
                raise InputError('source law: period must be > 0')
            if len(self.knots) == 0 or self.knots[0] != 0.0 or np.any(self.knots >= self.P) or \
                    np.any(np.diff(self.knots) <= 0.0):
                raise InputError('source law: periodic knots must start at 0, increase and lie in [0, period)')
            if mode == 'F' and len(self.knots) != 1:
                raise PWLError('generator: frequency mode has one knot')
        elif np.any(np.diff(self.knots) <= 0.0):
            raise InputError('source law: knot times must increase')
        S = self.S()
        if np.any(np.abs(S @ self.before) > 1e-13 * (np.abs(S).max() + 1.0) * (np.abs(self.before).max() + 1e-300)):
            raise PWLError('generator: the value before the first knot must be an equilibrium of S')
        self._flags()

    # ------------------------------------------------------------------ structure
    @property
    def dim(self):
        return sum(_block_dim(b) for b in self.blocks)

    def S(self):
        return block_matrix(self.blocks)

    def structure(self):
        return (self.blocks, tuple(float(x) for x in self.c))

    @property
    def periodic(self):
        return self.mode in ('P', 'F')

    @property
    def period(self):
        return self.P if self.periodic else None

    def _flags(self):
        K = len(self.knots)
        scale = max(float(np.abs(self.vecs).max()) if self.vecs.size else 0.0, float(np.abs(self.before).max()), 1e-300)
        jump = np.zeros(K, dtype=bool)
        for k in range(K):
            if k == 0:
                if not self.periodic:
                    continue
                left = propagate_blocks(self.blocks, self.vecs[K - 1], self.P - self.knots[K - 1])
            else:
                left = propagate_blocks(self.blocks, self.vecs[k - 1], self.knots[k] - self.knots[k - 1])
            jump[k] = bool(np.any(np.abs(left - self.vecs[k]) > JUMP_RTOL * scale))
        self.jump = jump
        act = bool(np.any(np.abs(self.before - self.vecs[0]) > JUMP_RTOL * scale)) if K else False
        if not self.periodic and K:
            jump[0] = act
        self.act_jump = act

    # ------------------------------------------------------------------ closed form
    def _local(self, t):
        if self.mode == 'F':
            return local_time_freq(t, self.td, self.f)
        return local_time_period(t, self.td, self.P)

    def anchor(self, t, tol=0.0):
        """right limit of the closed form at t (a knot within tol after t counts as reached)"""
        K = len(self.knots)
        if K == 0:
            return self.before.copy()
        if not self.periodic:
            k = int(np.searchsorted(self.knots, t + tol, side='right')) - 1
            if k < 0:
                return self.before.copy()
            return propagate_blocks(self.blocks, self.vecs[k], t - self.knots[k])
        if t + tol < self.td:
            return self.before.copy()
        j, r = self._local(t)
        if r + tol >= self.P:
            r -= self.P
            k = 0
        else:
            k = int(np.searchsorted(self.knots, r + tol, side='right')) - 1
            k = max(k, 0)
        return propagate_blocks(self.blocks, self.vecs[k], r - self.knots[k])

    def left(self, t, tol=0.0, width=0.0):
        """left limit of the closed form at t: the piece before a knot in [t - width, t + tol] (a knot before t - width
        belongs to the run that ended at t: its law holds).  A periodic law holds its value before the delay up to a
        positive delay; one that starts at t = 0 or earlier has no such part and continues periodically (the value a
        periodic orbit closes on)"""
        K = len(self.knots)
        if K == 0:
            return self.before.copy()
        if not self.periodic:
            k = int(np.searchsorted(self.knots, t - width, side='left')) - 1
            if k < 0:
                return self.before.copy()
            return propagate_blocks(self.blocks, self.vecs[k], t - self.knots[k])
        if self.td > 0.0 and t - width <= self.td:
            return self.before.copy()
        if self.mode == 'F' or t + tol < self.td:
            return self.anchor(t, tol)
        j, r = self._local(t)
        k = int(np.searchsorted(self.knots, r - tol, side='left')) - 1
        while k + 1 < K and self.knots[k + 1] <= r and self.td + j * self.P + float(self.knots[k + 1]) < t - width:
            k += 1
        if k < 0:
            return propagate_blocks(self.blocks, self.vecs[K - 1], self.P - self.knots[K - 1] + r)
        return propagate_blocks(self.blocks, self.vecs[k], r - self.knots[k])

    def value(self, t, tol=0.0):
        return float(self.c @ self.anchor(t, tol))

    def next_event(self, t, tol=0.0):
        """(t_e, jump): the first knot instant t_e > t + tol (inf if none) and its jump flag"""
        K = len(self.knots)
        if K == 0:
            return math.inf, False
        if not self.periodic:
            k = int(np.searchsorted(self.knots, t + tol, side='right'))
            if k >= K:
                return math.inf, False
            return float(self.knots[k]), bool(self.jump[k])
        if t + tol < self.td:
            return self.td, self.act_jump
        j, r = self._local(t)
        k = int(np.searchsorted(self.knots, r + tol, side='right'))
        for _ in range(4):
            if k >= K:
                j += 1
                k = 0
            te = self.td + j * self.P + float(self.knots[k]) if self.mode == 'P' else self.td + j / self.f
            if te > t + tol:
                return te, bool(self.jump[k]) if (j > 0 or k > 0) else self.act_jump
            k += 1
        return te, bool(self.jump[k % K])

    # ------------------------------------------------------------------ edits
    def scaled(self, a):
        g = object.__new__(GenSpec)
        for s in GenSpec.__slots__:
            setattr(g, s, getattr(self, s))
        g.vecs = self.vecs * a
        g.before = self.before * a
        return g

    def phased(self):
        """the established repeating law: a periodic generator whose delay is positive with the equivalent
        non-positive delay of the same phase (no 'before the delay' part); others unchanged"""
        if not self.periodic or self.td <= 0.0:
            return self
        return GenSpec(self.blocks, self.c, self.mode, math.fmod(self.td, self.P) - self.P, self.P, self.f,
                       self.knots, self.vecs, self.before)

    def with_period(self, P):
        """the same law on another period (snapping): mode 'P' scales the knot times and slopes, mode 'F' changes the
        frequency (a structural change: the rotation omega)"""
        if not self.periodic:
            raise PWLError('generator: an aperiodic law has no period')
        k = self.P / float(P)
        if self.mode == 'F':
            blocks = [('R', b[1], b[2] * k) if b[0] == 'R' else b for b in self.blocks]
            return GenSpec(blocks, self.c, 'F', self.td, P, 1.0 / P, self.knots, self.vecs, self.before)
        # polynomial pieces: derivative j scales with k^j
        vecs = self.vecs.copy()
        o = 0
        for b in self.blocks:
            L = _block_dim(b)
            if b[0] == 'J':
                if b[1] != 0.0:
                    raise PWLError('generator: cannot rescale an exponential piece')
                for jj in range(L):
                    vecs[:, o + jj] *= k ** jj
            o += L
        return GenSpec(self.blocks, self.c, 'P', self.td, P, 0.0, self.knots / k, vecs, self.before)


def _custom(bl, c, w0, delay, period, label, idle):
    w0 = np.asarray(w0, float).ravel()
    d = sum(_block_dim(b) for b in bl)
    if w0.shape != (d,):
        raise InputError('generator: w0 must have %d entries' % d)
    if period is None:
        g = GenSpec(bl, c, 'O', 0.0, 0.0, 0.0, [float(delay)], [w0], np.zeros(d))
    else:
        P = float(period)
        wP = propagate_blocks(bl, w0, P)
        if np.any(np.abs(wP - w0) > 1e-12 * max(np.abs(w0).max(), 1e-300)):
            raise InputError('generator: e^{S period} w0 != w0 (not periodic with period %g)' % P)
        g = GenSpec(bl, c, 'P', delay, P, 0.0, [0.0], [w0], np.zeros(d))
    return Waveform([g], 0.0, label, idle)


def ExpPoly(blocks, c, w0, delay=0.0, period=None, idle_in_steady_state=False):
    """a user exponential polynomial in block form: blocks [('poly', lam, order) | ('osc', alpha, omega)] (a Jordan
    chain w = [y, y', ..., y^(order)] of e^{lam t} t^k terms, or a damped rotation [s, c] with s' = -alpha s + omega c,
    c' = -omega s - alpha c); value c . w, w(delay) = w0, value 0 before the delay.  period: declared period P
    (e^{S P} w0 = w0 checked to 1e-12): the generator is then re-anchored every period, else once at the delay."""
    bl = []
    for b in blocks:
        if b[0] == 'poly':
            bl.append(('J', float(b[1]), int(b[2]) + 1))
        elif b[0] == 'osc':
            bl.append(('R', float(b[1]), float(b[2])))
        else:
            raise InputError("ExpPoly block %r: use ('poly', lam, order) or ('osc', alpha, omega)" % (b,))
    return _custom(bl, c, w0, delay, period, 'ExpPoly(%d blocks)' % len(bl), idle_in_steady_state)


def Generator(S, c, w0, delay=0.0, period=None, idle_in_steady_state=False):
    """a general exponential-polynomial source w' = S w, value c . w, w(delay) = w0 (0 before the delay), for a
    diagonalisable real S: brought to real block form S = Q B Q^-1 (real eigenvalues -> e^{lam t} states, complex
    pairs -alpha +- j omega -> damped rotations), then exact like the built-in laws.  A defective S (repeated
    eigenvalue without a full eigenbasis) is refused: give its Jordan structure with ExpPoly.  period: as ExpPoly."""
    S = np.atleast_2d(np.array(S, float))
    d = S.shape[0]
    c = np.asarray(c, float).ravel()
    w0 = np.asarray(w0, float).ravel()
    if S.shape != (d, d) or c.shape != (d,) or w0.shape != (d,) or not np.isfinite(S).all():
        raise InputError('Generator: S square n x n, c and w0 of length n, finite')
    lam, V = np.linalg.eig(S)
    scale = max(float(np.abs(lam).max()), 1e-300)
    cols, bl = [], []
    for k in np.argsort(-lam.imag, kind='stable'):
        if abs(lam[k].imag) <= 1e-12 * scale:
            cols.append(V[:, k].real / np.abs(V[:, k].real).max())
            bl.append(('J', float(lam[k].real), 1))
        elif lam[k].imag > 0:
            v = V[:, k] / np.abs(V[:, k]).max()
            cols += [v.real, v.imag]
            bl.append(('R', float(-lam[k].real), float(lam[k].imag)))
    Q = np.array(cols).T if cols else np.zeros((d, 0))
    if Q.shape != (d, d) or np.linalg.cond(Q) > 1e10:
        raise InputError('Generator: S is defective or ill-conditioned (no well-conditioned eigenbasis): give its '
                         'Jordan structure with ExpPoly')
    B = np.linalg.solve(Q, S @ Q)
    if np.max(np.abs(B - block_matrix(bl))) > 1e-10 * max(np.abs(S).max(), 1e-300):
        raise InputError('Generator: S could not be brought to real block form to 1e-10')
    return _custom(bl, c @ Q, np.linalg.solve(Q, w0), delay, period, 'Generator(%dx%d)' % (d, d),
                   idle_in_steady_state)


# =============================================================================================
# waveforms (public source laws)
# =============================================================================================
class Waveform(object):
    """value(t) = offset + sum of its generators.  Combine with +, - and scalar *.  idle_in_steady_state: held at its
    t = 0 value in a periodic steady state (SIMPLIS IDLE_IN_POP)."""

    def __init__(self, gens=(), offset=0.0, label='', idle_in_steady_state=False, info=None):
        self.gens = list(gens)
        self.offset = float(offset)
        self.label = label
        self.idle_in_steady_state = bool(idle_in_steady_state)
        self.info = dict(info or {})
        if not math.isfinite(self.offset):
            raise InputError('source law: offset must be finite')

    def __repr__(self):
        return self.label or 'Waveform(%d generators, offset %g)' % (len(self.gens), self.offset)

    def value(self, t):
        """exact value at t (right limit at a knot)"""
        return self.offset + sum(g.value(t) for g in self.gens)

    def __call__(self, t):
        if np.ndim(t):
            return np.array([self.value(float(x)) for x in np.ravel(t)]).reshape(np.shape(t))
        return self.value(float(t))

    @property
    def is_dc(self):
        return not self.gens

    def structure(self):
        return tuple(g.structure() for g in self.gens)

    def periods(self):
        return [g.period for g in self.gens if g.periodic]

    def _combine(self, other, sign):
        if isinstance(other, Waveform):
            gens = self.gens + [g.scaled(sign) for g in other.gens]
            return Waveform(gens, self.offset + sign * other.offset, '(%r %s %r)' % (self, '+-'[sign < 0], other),
                            self.idle_in_steady_state or other.idle_in_steady_state, {**self.info, **other.info})
        if isinstance(other, (int, float, np.integer, np.floating)):
            return Waveform(self.gens, self.offset + sign * float(other), '(%r %s %g)' % (self, '+-'[sign < 0], other),
                            self.idle_in_steady_state, self.info)
        return NotImplemented

    def __add__(self, other):
        return self._combine(other, 1.0)

    def __radd__(self, other):
        return self._combine(other, 1.0)

    def __sub__(self, other):
        return self._combine(other, -1.0)

    def __rsub__(self, other):
        return (-self)._combine(other, 1.0)

    def __neg__(self):
        return self * -1.0

    def __mul__(self, a):
        if not isinstance(a, (int, float, np.integer, np.floating)):
            return NotImplemented
        a = float(a)
        return Waveform([g.scaled(a) for g in self.gens], self.offset * a, '%g*%r' % (a, self),
                        self.idle_in_steady_state, self.info)

    __rmul__ = __mul__

    def idle(self, flag=True):
        """the same law with idle_in_steady_state set"""
        w = Waveform(self.gens, self.offset, self.label, flag, self.info)
        return w

    def with_periods(self, mapping):
        """a copy with the periods of its periodic generators replaced: mapping {old period: new period}"""
        gens = [g.with_period(mapping[g.period]) if g.periodic and g.period in mapping else g for g in self.gens]
        return Waveform(gens, self.offset, self.label, self.idle_in_steady_state, self.info)

    def phased(self):
        """a copy whose periodic generators are their established repeating laws (GenSpec.phased)"""
        return Waveform([g.phased() for g in self.gens], self.offset, self.label, self.idle_in_steady_state,
                        self.info)


def _num(x, name):
    x = float(x)
    if not math.isfinite(x):
        raise InputError('%s must be finite' % name)
    return x


def DC(value):
    return Waveform((), _num(value, 'DC value'), 'DC(%g)' % float(value))


def Sine(amplitude, freq, offset=0.0, phase=0.0, delay=0.0, damping=0.0, idle_in_steady_state=False,
         before='offset'):
    """offset + amplitude e^{-damping (t - delay)} sin(2 pi freq (t - delay) + phase) for t >= delay (ngspice
    SIN(VO VA FREQ TD THETA PHASE); phase in degrees).  Before the delay: the offset (before='offset', ngspice) or the
    initial phase value offset + amplitude sin(phase) (before='phase', the pwlx netlist / SIMPLIS convention: an extra
    level state that the delay sets to 0).  Exact: a rotation generator re-anchored at every period (undamped) from
    the exact phase f (t - delay)."""
    A, f, off = _num(amplitude, 'amplitude'), _num(freq, 'frequency'), _num(offset, 'offset')
    ph, td, th = math.radians(_num(phase, 'phase')), _num(delay, 'delay'), _num(damping, 'damping')
    lab = 'Sine(%g, %g, offset=%g, phase=%g, delay=%g, damping=%g)' % (A, f, off, float(phase), td, th)
    card = None
    if f >= 0. and td >= 0. and th >= 0. and (td == 0. or before == 'phase' or ph == 0.):
        card = ('sin', (off, A, f, td, th, float(phase)), ())
    if f < 0.0:
        f, ph = -f, math.pi - ph
    if A == 0.0:
        return Waveform((), off, lab, idle_in_steady_state)
    if f == 0.0:
        g = GenSpec([('J', -th, 1)], [1.0], 'O', 0.0, 0.0, 0.0, [td], [[A * math.sin(ph)]],
                    [A * math.sin(ph) if (before == 'phase' and th == 0.0) else 0.0])
        wave = Waveform([g], off, lab, idle_in_steady_state)
        wave.source_card = card
        return wave
    if before not in ('offset', 'phase'):
        raise InputError("Sine: before must be 'offset' or 'phase'")
    v0 = [A * math.sin(ph), A * math.cos(ph)]
    blocks = [('R', th, 2.0 * math.pi * f)]
    c, b0 = [1.0, 0.0], [0.0, 0.0]
    if before == 'phase' and td > 0.0:
        blocks.append(('J', 0.0, 1))
        c, v0, b0 = c + [1.0], v0 + [0.0], b0 + [A * math.sin(ph)]
    if th == 0.0:
        g = GenSpec(blocks, c, 'F', td, 1.0 / f, f, [0.0], [v0], b0)
    else:
        g = GenSpec(blocks, c, 'O', 0.0, 0.0, 0.0, [td], [v0], b0)
    wave = Waveform([g], off, lab, idle_in_steady_state)
    wave.source_card = card
    return wave


def Cosine(amplitude, freq, offset=0.0, phase=0.0, delay=0.0, damping=0.0, idle_in_steady_state=False):
    """Sine with phase + 90 degrees"""
    w = Sine(amplitude, freq, offset, float(phase) + 90.0, delay, damping, idle_in_steady_state)
    w.label = w.label.replace('Sine', 'Cosine', 1)
    return w


def _poly_law(times, rows, order, period, delay, before_value, label, idle=False):
    """piecewise polynomial: rows[k] = [y, y', ...] at times[k] (right limits); periodic: times in [0, period)"""
    L = order + 1
    vecs = np.zeros((len(times), L))
    for k, r in enumerate(rows):
        r = list(r)[:L]
        vecs[k, :len(r)] = r
    before = np.zeros(L)
    before[0] = before_value
    if period is None:
        g = GenSpec([('J', 0.0, L)], np.eye(L)[0], 'O', 0.0, 0.0, 0.0, np.asarray(times, float) + delay, vecs, before)
    else:
        g = GenSpec([('J', 0.0, L)], np.eye(L)[0], 'P', delay, period, 0.0, times, vecs, before)
    return Waveform([g], 0.0, label, idle)


def PWL(times, values, period=None, delay=0.0, idle_in_steady_state=False):
    """piecewise linear in time (exact: a [y, y'] generator re-anchored at every corner).  Ends held (SPICE PWL).
    Repeated times give a step (the later value is the right limit).  period: the list repeats with this period
    (times[0] = 0, times[-1] <= period; after times[-1] the last value holds until the period end).  delay shifts the
    whole law; before it the first value holds."""
    t = np.asarray(times, float).ravel()
    v = np.asarray(values, float).ravel()
    lab = 'PWL(%d points%s)' % (len(t), '' if period is None else ', period=%g' % period)
    if t.size != v.size or t.size == 0:
        raise InputError('PWL: times and values must have the same nonzero length')
    if not (np.isfinite(t).all() and np.isfinite(v).all()):
        raise InputError('PWL: times and values must be finite')
    if np.any(np.diff(t) < 0.0):
        raise InputError('PWL: times must not decrease')
    if period is not None:
        P = float(period)
        if t[0] != 0.0 or t[-1] > P:
            raise InputError('PWL with a period: times must start at 0 and end at or before the period')
    knots, rows = [], []
    n = t.size
    i = 0
    while i < n:
        j = i
        while j + 1 < n and t[j + 1] == t[i]:
            j += 1
        if period is not None and t[i] == float(period):
            break                                   # a point at the period end: the left limit there
        y = v[j]
        slope = 0.0
        if j + 1 < n:
            slope = (v[j + 1] - y) / (t[j + 1] - t[i])
        knots.append(t[i])
        rows.append([y, slope])
        i = j + 1
    wave = _poly_law(knots, rows, 1, None if period is None else float(period), float(delay), v[0], lab,
                     idle_in_steady_state)
    fields = list(zip(t.tolist(), v.tolist()))
    params = [('td', float(delay))] if delay else []
    if period is not None:
        if t[-1] < period:
            fields.append((float(period), float(v[-1])))
        params.append(('r', 0.))
    wave.source_card = ('pwl', tuple(x for p in fields for x in p), tuple(params))
    return wave


def Table(times, values, period=None, delay=0.0, idle_in_steady_state=False):
    """a table source: linear interpolation of (times, values), exact (= PWL)"""
    w = PWL(times, values, period, delay, idle_in_steady_state)
    w.label = w.label.replace('PWL', 'Table', 1)
    return w


def Pulse(v1, v2, delay=0.0, rise=0.0, fall=0.0, width=None, period=None, idle_in_steady_state=False):
    """SPICE PULSE(V1 V2 TD TR TF PW PER): v1, ramp to v2 in rise, v2 for width, ramp to v1 in fall, v1 to the period
    end; rise / fall = 0 are steps (exact).  width None: no fall (a single step / ramp); period None: one pulse."""
    v1, v2 = _num(v1, 'v1'), _num(v2, 'v2')
    tr, tf = _num(rise, 'rise'), _num(fall, 'fall')
    td = _num(delay, 'delay')
    if tr < 0 or tf < 0:
        raise InputError('Pulse: rise and fall must be >= 0')
    lab = 'Pulse(%g, %g, delay=%g, rise=%g, fall=%g, width=%s, period=%s)' % (v1, v2, td, tr, tf, width, period)
    knots, rows = [0.0], [[v1, (v2 - v1) / tr] if tr > 0 else [v2, 0.0]]
    if tr > 0:
        knots.append(tr)
        rows.append([v2, 0.0])
    if width is not None:
        pw = _num(width, 'width')
        if pw < 0:
            raise InputError('Pulse: width must be >= 0')
        tb = tr + pw
        if tb > knots[-1]:
            knots.append(tb)
            rows.append([v2, (v1 - v2) / tf] if tf > 0 else [v1, 0.0])
        else:
            rows[-1] = [v2, (v1 - v2) / tf] if tf > 0 else [v1, 0.0]
        if tf > 0:
            knots.append(tb + tf)
            rows.append([v1, 0.0])
    if period is not None:
        P = _num(period, 'period')
        if knots[-1] > P * (1 + 1e-15):
            raise InputError('Pulse: rise + width + fall must not exceed the period')
        keep = [k for k, tk in enumerate(knots) if tk < P]
        knots = [knots[k] for k in keep]
        rows = [rows[k] for k in keep]
        wave = _poly_law(knots, rows, 1, P, td, v1, lab, idle_in_steady_state)
        if width is not None:
            wave.source_card = ('pulse', (v1, v2, td, tr, tf, pw, P), ())
        return wave
    return _poly_law(knots, rows, 1, None, td, v1, lab, idle_in_steady_state)


def Square(low, high, period, duty=0.5, delay=0.0, idle_in_steady_state=False):
    """high for duty * period from each period start (after the delay), low otherwise; steps exact"""
    P = _num(period, 'period')
    w = Pulse(low, high, delay, 0.0, 0.0, float(duty) * P, P, idle_in_steady_state)
    w.label = 'Square(%g, %g, %g, duty=%g, delay=%g)' % (low, high, P, duty, delay)
    return w


def Sawtooth(low, high, period, delay=0.0, idle_in_steady_state=False):
    """rising ramp from low to high over each period, step back to low at the period end"""
    P = _num(period, 'period')
    lo, hi = _num(low, 'low'), _num(high, 'high')
    return _poly_law([0.0], [[lo, (hi - lo) / P]], 1, P, _num(delay, 'delay'), lo,
                     'Sawtooth(%g, %g, %g, delay=%g)' % (lo, hi, P, delay), idle_in_steady_state)


def Triangle(low, high, period, duty=0.5, delay=0.0, idle_in_steady_state=False):
    """valley (low) at each period start, peak (high) at duty * period, back to low at the period end"""
    P = _num(period, 'period')
    lo, hi, D = _num(low, 'low'), _num(high, 'high'), _num(duty, 'duty')
    if not 0.0 < D < 1.0:
        raise InputError('Triangle: duty must be in (0, 1)')
    return _poly_law([0.0, D * P], [[lo, (hi - lo) / (D * P)], [hi, (lo - hi) / ((1 - D) * P)]], 1, P,
                     _num(delay, 'delay'), lo, 'Triangle(%g, %g, %g, duty=%g, delay=%g)' % (lo, hi, P, D, delay),
                     idle_in_steady_state)


def Steps(times, values, initial=0.0, period=None, delay=0.0, idle_in_steady_state=False):
    """piecewise constant: 'initial' before times[0], values[k] from times[k] (scheduled source events).  period: the
    list repeats (times in [0, period)); local times before times[0] then hold values[-1]."""
    t = np.asarray(times, float).ravel()
    v = np.asarray(values, float).ravel()
    if t.size != v.size or t.size == 0 or np.any(np.diff(t) <= 0.0):
        raise InputError('Steps: times must increase and match the values')
    ini = _num(initial, 'initial')
    lab = 'Steps(%d)' % t.size
    if period is not None:
        P = float(period)
        if t[0] < 0.0 or t[-1] >= P:
            raise InputError('Steps with a period: times in [0, period)')
        if t[0] > 0.0:
            t = np.concatenate([[0.0], t])
            v = np.concatenate([[v[-1]], v])
        return _poly_law(t, v[:, None], 0, P, float(delay), ini, lab, idle_in_steady_state)
    return _poly_law(t, v[:, None], 0, None, float(delay), ini, lab, idle_in_steady_state)


def PiecewisePoly(times, coeffs, period=None, delay=0.0, idle_in_steady_state=False):
    """piecewise polynomial of order <= 3: coeffs[k] = [y, y', y'', y'''] (Taylor coefficients as derivatives at
    times[k]); segment k lasts until times[k+1] (the last one forever, one-shot).  Before times[0]: coeffs[0][0]."""
    t = np.asarray(times, float).ravel()
    rows = [list(map(float, r)) for r in coeffs]
    if t.size != len(rows) or t.size == 0 or np.any(np.diff(t) <= 0.0):
        raise InputError('PiecewisePoly: times must increase and match the coefficient rows')
    order = max(len(r) for r in rows) - 1
    if order > 3 or order < 0:
        raise InputError('PiecewisePoly: order 0..3')
    if period is not None and (t[0] != 0.0 or t[-1] >= float(period)):
        raise InputError('PiecewisePoly with a period: times start at 0 and lie in [0, period)')
    return _poly_law(t, rows, order, None if period is None else float(period), float(delay), rows[0][0],
                     'PiecewisePoly(%d, order %d)' % (t.size, order), idle_in_steady_state)


def Exp(v1, v2, td1=0.0, tau1=1.0, td2=None, tau2=None, idle_in_steady_state=False):
    """SPICE EXP(V1 V2 TD1 TAU1 TD2 TAU2): v1 until td1, v1 + (v2 - v1)(1 - e^{-(t-td1)/tau1}) until td2, then plus
    (v1 - v2)(1 - e^{-(t-td2)/tau2}).  Exact: a level and two exponential states."""
    v1, v2, td1, tau1 = _num(v1, 'v1'), _num(v2, 'v2'), _num(td1, 'td1'), _num(tau1, 'tau1')
    td2 = math.inf if td2 is None else _num(td2, 'td2')
    tau2 = tau1 if tau2 is None else _num(tau2, 'tau2')
    if not (tau1 > 0 and tau2 > 0) or td2 < td1:
        raise InputError('Exp: tau1, tau2 > 0 and td2 >= td1')
    blocks = [('J', 0.0, 1), ('J', -1.0 / tau1, 1), ('J', -1.0 / tau2, 1)]
    knots = [td1]
    vecs = [[v2, v1 - v2, 0.0]]
    if math.isfinite(td2):
        if td2 == td1:
            vecs = [[v1, v1 - v2, v2 - v1]]
        else:
            knots.append(td2)
            vecs.append([v1, (v1 - v2) * math.exp(-(td2 - td1) / tau1), v2 - v1])
    g = GenSpec(blocks, [1.0, 1.0, 1.0], 'O', 0.0, 0.0, 0.0, knots, vecs, [v1, 0.0, 0.0])
    values = (v1, v2, td1, tau1, td2, tau2)
    wave = Waveform([g], 0.0, 'Exp(%g, %g, %g, %g, %g, %g)' % values, idle_in_steady_state)
    if math.isfinite(td2):
        wave.source_card = ('exp', values, ())
    return wave


def AM(offset, carrier_amp, mod_amp, fm, fc, delay=0.0, phase_m=0.0, phase_c=0.0, idle_in_steady_state=False):
    """ngspice AM(VO VMO VMA FM FC TD PHASEM PHASEC): VO + (VMO + VMA sin(2 pi FM t' + PHASEM)) sin(2 pi FC t' +
    PHASEC), t' = t - TD (offset VO before TD).  Exact: the product of two sines is three sines (carrier and the two
    side bands), each its own generator."""
    a = Sine(carrier_amp, fc, 0.0, phase_c, delay)
    b = Sine(0.5 * float(mod_amp), float(fc) - float(fm), 0.0, float(phase_c) - float(phase_m) + 90.0, delay)
    c = Sine(0.5 * float(mod_amp), float(fc) + float(fm), 0.0, float(phase_c) + float(phase_m) - 90.0, delay)
    w = a + b + c + float(offset)
    w.label = 'AM(%g, %g, %g, %g, %g, delay=%g)' % (offset, carrier_amp, mod_amp, fm, fc, delay)
    w.idle_in_steady_state = bool(idle_in_steady_state)
    w.source_card = ('am', (offset, carrier_amp, mod_amp, fm, fc, delay, phase_m, phase_c), ())
    return w


def _gauss4():
    x, wq = np.polynomial.legendre.leggauss(4)
    return 0.5 * (x + 1.0)


def Tabulated(f, t0=0.0, t1=None, rtol=1e-6, atol=0.0, order=1, period=None, df=None, d2_bound=None,
              d4_bound=None, delay=0.0, max_segments=200000, idle_in_steady_state=False):
    """a user function f(t) tabulated at compile time with a STATED error control, then exact as PWL (order 1) or cubic
    Hermite (order 3) pieces.  Span: one period [0, period) (f must be period-periodic; repeated, shifted by delay) or
    [t0, t1] (one-shot: f(t0) before t0, f(t1) after t1).  Start: 16 segments; every segment is checked at the 4
    Gauss-Legendre points and bisected until max |f - interpolant| <= atol + rtol max|f| there.  With a bound of
    |f''| (order 1, d2_bound) or |f''''| (order 3, d4_bound) every segment is also bisected until its guaranteed
    interpolation error h^2/8 |f''| or h^4/384 |f''''| meets the same tolerance.  The derivatives of order 3 come from df
    (if given) or from central differences with step (eps)^(1/3) of the span.  info['tabulation_error']: largest
    sampled deviation, segment count, order, largest segment h_max and, with a bound, 'guaranteed_bound' (the largest
    h^2/8 |f''| or h^4/384 |f''''| over the segments).  The sampled deviation alone is an estimate, NOT a guarantee: a
    feature narrower than a segment between the sample points can be missed; give the bound for a guarantee."""
    if order not in (1, 3):
        raise InputError('Tabulated: order 1 or 3')
    if period is not None:
        a, b = 0.0, float(period)
    else:
        if t1 is None:
            raise InputError('Tabulated: give the span (t0, t1) or a period')
        a, b = float(t0), float(t1)
    if not b > a:
        raise InputError('Tabulated: empty span')
    span = b - a
    hd = span * np.finfo(float).eps ** (1.0 / 3.0)

    def fv(x):
        return float(f(x))

    def dfv(x):
        if df is not None:
            return float(df(x))
        return (fv(x + hd) - fv(x - hd)) / (2.0 * hd)

    pts = list(np.linspace(a, b, 17))
    vals = {x: fv(x) for x in pts}
    ders = {x: dfv(x) for x in pts} if order == 3 else None
    gq = _gauss4()
    fmax = max(abs(v) for v in vals.values())

    def interp(x0, x1, y0, y1, d0, d1, x):
        h = x1 - x0
        s = (x - x0) / h
        if order == 1:
            return y0 + (y1 - y0) * s
        h00 = 2 * s ** 3 - 3 * s ** 2 + 1
        h10 = s ** 3 - 2 * s ** 2 + s
        h01 = -2 * s ** 3 + 3 * s ** 2
        h11 = s ** 3 - s ** 2
        return h00 * y0 + h10 * h * d0 + h01 * y1 + h11 * h * d1

    worst = 0.0

    def gbound(h):
        if order == 1 and d2_bound is not None:
            return h ** 2 / 8.0 * float(d2_bound)
        if order == 3 and d4_bound is not None:
            return h ** 4 / 384.0 * float(d4_bound)
        return 0.0

    while True:
        new = []
        worst = 0.0
        for x0, x1 in zip(pts[:-1], pts[1:]):
            y0, y1 = vals[x0], vals[x1]
            d0 = ders[x0] if ders else 0.0
            d1 = ders[x1] if ders else 0.0
            e = 0.0
            for s in gq:
                x = x0 + s * (x1 - x0)
                fx = fv(x)
                fmax = max(fmax, abs(fx))
                e = max(e, abs(fx - interp(x0, x1, y0, y1, d0, d1, x)))
            worst = max(worst, e)
            new.append((x0, x1, e))
        bad = [(x0, x1) for x0, x1, e in new if e > atol + rtol * fmax or gbound(x1 - x0) > atol + rtol * fmax]
        if not bad:
            break
        if len(pts) + len(bad) > max_segments:
            raise InputError('Tabulated: more than %d segments needed for rtol=%g atol=%g' % (max_segments, rtol, atol))
        for x0, x1 in bad:
            xm = 0.5 * (x0 + x1)
            vals[xm] = fv(xm)
            if ders is not None:
                ders[xm] = dfv(xm)
        pts = sorted(vals)
    hmax = float(np.max(np.diff(pts)))
    info = dict(max_sampled_error=worst, segments=len(pts) - 1, order=order, h_max=hmax,
                note='sampled deviation at 4 Gauss points per segment: an estimate, not a guarantee')
    if (order == 1 and d2_bound is not None) or (order == 3 and d4_bound is not None):
        info['guaranteed_bound'] = gbound(hmax)
    lab = 'Tabulated(%d segments, order %d)' % (len(pts) - 1, order)
    if order == 1:
        xs = np.array(pts)
        ys = np.array([vals[x] for x in pts])
        if period is not None:
            w = PWL(xs, ys, period=float(period), delay=delay, idle_in_steady_state=idle_in_steady_state)
        else:
            w = PWL(xs, ys, delay=delay, idle_in_steady_state=idle_in_steady_state)
    else:
        rows = []
        for x0, x1 in zip(pts[:-1], pts[1:]):
            h = x1 - x0
            y0, y1, d0, d1 = vals[x0], vals[x1], ders[x0], ders[x1]
            # cubic Hermite as Taylor coefficients at x0: y0, d0, y'', y'''
            c2 = (3 * (y1 - y0) / h - 2 * d0 - d1) / h
            c3 = (2 * (y0 - y1) / h + d0 + d1) / h ** 2
            rows.append([y0, d0, 2 * c2, 6 * c3])
        xs = list(pts[:-1])
        if period is None:
            xs.append(pts[-1])
            rows.append([vals[pts[-1]], 0.0, 0.0, 0.0])
            w = PiecewisePoly(np.array(xs) - 0.0, rows, delay=delay, idle_in_steady_state=idle_in_steady_state)
        else:
            w = PiecewisePoly(np.array(xs), rows, period=float(period), delay=delay,
                              idle_in_steady_state=idle_in_steady_state)
    w.label = lab
    w.info['tabulation_error'] = info
    return w


def FM(offset, amplitude, fc, fm, index, delay=0.0, phase_m=0.0, phase_c=0.0, rtol=1e-6, atol=0.0, order=3,
       span=None, idle_in_steady_state=False):
    """ngspice SFFM: offset + amplitude sin(2 pi fc t' + index sin(2 pi fm t' + phase_m) + phase_c), t' = t - delay.
    NOT an exponential polynomial (its spectrum is an infinite Bessel series): it is TABULATED with the stated error
    control of Tabulated (rtol / atol, order).  Periodic with period q / fm when fc / fm = p / q (q <= 1e4, 1e-12);
    otherwise give span=(t0, t1) for a one-shot table."""
    fc, fm = float(fc), float(fm)
    pm, pc = math.radians(phase_m), math.radians(phase_c)

    def fun(t):
        return amplitude * math.sin(2 * math.pi * fc * t + index * math.sin(2 * math.pi * fm * t + pm) + pc)

    def dfun(t):
        arg = 2 * math.pi * fc * t + index * math.sin(2 * math.pi * fm * t + pm) + pc
        return amplitude * math.cos(arg) * (2 * math.pi * fc + index * 2 * math.pi * fm *
                                            math.cos(2 * math.pi * fm * t + pm))

    pq = rational_approx(fc / fm, 1e-12, 10000)
    if span is None:
        if pq is None:
            raise InputError('FM: fc / fm is not a ratio p / q with q <= 1e4; give span=(t0, t1)')
        w = Tabulated(fun, rtol=rtol, atol=atol, order=order, period=pq[1] / fm, df=dfun, delay=delay,
                      idle_in_steady_state=idle_in_steady_state)
    else:
        w = Tabulated(lambda t: fun(t - delay), span[0], span[1], rtol=rtol, atol=atol, order=order,
                      df=lambda t: dfun(t - delay), idle_in_steady_state=idle_in_steady_state)
    w = w + float(offset)
    w.label = 'FM(%g, %g, fc=%g, fm=%g, index=%g) tabulated' % (offset, amplitude, fc, fm, index)
    return w


def as_waveform(value, name):
    """a float or a Waveform -> (offset, law or None)"""
    if isinstance(value, Waveform):
        if value.is_dc:
            return value.offset, None
        return value.offset, value
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise TypeError('%s: value must be a number or a waveform (pwlsim.Sine, Pulse, PWL, ...), not %s'
                        % (name, type(value).__name__))
    return v, None


# =============================================================================================
# commensurability (periodic steady state with sources)
# =============================================================================================
COMMENSURATE_RTOL = 1e-12      # (tol) relative tolerance of a period ratio p / q
COMMENSURATE_QMAX = 10000      # (param) largest denominator q


def rational_approx(r, rtol=COMMENSURATE_RTOL, qmax=COMMENSURATE_QMAX):
    """the convergent p / q of r with the smallest q such that |r - p/q| <= rtol r and q <= qmax (None if none)"""
    if not (r > 0 and math.isfinite(r)):
        return None
    h0, h1 = 0, 1
    k0, k1 = 1, 0
    x = r
    for _ in range(64):
        a = math.floor(x)
        h0, h1 = h1, a * h1 + h0
        k0, k1 = k1, a * k1 + k0
        if k1 > qmax:
            return None
        if abs(r - h1 / k1) <= rtol * r:
            return int(h1), int(k1)
        frac = x - a
        if frac <= 0:
            return None
        x = 1.0 / frac
    return None


def best_rational(r, qmax):
    """best rational approximation p / q with q <= qmax (for the incommensurate message / snapping)"""
    from fractions import Fraction
    fr = Fraction(r).limit_denominator(int(qmax))
    return fr.numerator, fr.denominator


def _settled(g, t):
    """a one-shot generator that is constant from t on (all knots <= t, last piece an equilibrium of S)"""
    if g.periodic or len(g.knots) == 0:
        return not g.periodic
    if g.knots[-1] > t:
        return False
    return bool(np.all(np.abs(g.S() @ g.vecs[-1]) <= 1e-13 * (np.abs(g.vecs[-1]).max() + 1e-300)))


def orbit_plan(gen_list, T, nper=None, aperiodic='refuse', snap=None, t_hold=0.0, autonomous=False, clocks=()):
    """the orbit of a periodic steady state with time-varying sources.
    gen_list: the compiled network's [(element, generator index, offset, generator)] (laws read live from the element).
    Returns (nper, hold {generator number: hold time}, snaps [(element, new law)], info); snaps: the laws the solve uses
    in place of the element's own (snapped periods, and every periodic law with a positive delay as its established
    repeating waveform: the delay only fixes its phase).
      periodic generators: period ratio r = P / T approximated by p / q (rtol 1e-12, q <= 1e4); the orbit is
        nper = lcm(p) periods T; an explicit nper must be a multiple.  No ratio within tolerance: QuasiPeriodicError,
        unless snap = True or {'rtol': r (default 1e-3), 'q_max': q (default 1e4)}: the period becomes the nearest
        T p / q (best approximation with q <= q_max, relative change <= rtol) and is reported.
      aperiodic generators (one-shot laws that are not constant from t_hold on): 'refuse' (InputError) or 'hold'
        (held at their value at t_hold, the SIMPLIS POP semantics).
      idle_in_steady_state laws are held at their t = 0 value.
      autonomous: every periodic generator is refused (a time-varying source fixes the time base).
      clocks: [(name, period)] of the clock streams: their ratios to T join the orbit like source periods (never
        snapped: an incommensurate clock is a QuasiPeriodicError)."""
    from .errors import QuasiPeriodicError
    if aperiodic not in ('refuse', 'hold'):
        raise InputError("aperiodic must be 'refuse' or 'hold'")
    hold, held, ratios, bad, pqs = {}, [], [], [], []
    snaps, snapped, by_el = [], [], {}
    for k, (e, gi, off, _g) in enumerate(gen_list):
        law = e.p['law']
        g = law.gens[gi]
        if law.idle_in_steady_state:
            hold[k] = 0.0
            held.append((e.name, 'idle_in_steady_state', 0.0))
            continue
        if not g.periodic:
            if _settled(g, t_hold):
                # constant from the orbit start on: exactly a held source over the orbit (and defined the same way at
                # every t, also where the solver transfers the orbit to another origin)
                hold[k] = float(t_hold)
                held.append((e.name, 'settled', float(t_hold)))
                continue
            if aperiodic == 'hold':
                hold[k] = float(t_hold)
                held.append((e.name, 'aperiodic', float(t_hold)))
                continue
            raise InputError('%s: an aperiodic source law (%r) in a periodic steady state: steady_state(aperiodic='
                             "'hold') holds it at its value at the orbit start (SIMPLIS POP), or use a transient"
                             % (e.name, law))
        if autonomous:
            raise InputError('%s: a time-varying source fixes the time base; use steady_state with nper=None (the '
                             'common period of the sources and the schedule), not an autonomous orbit' % e.name)
        if g.td > 0.0:
            # in a steady state a periodic law is its established repeating waveform: the delay only fixes its
            # phase (no 'before the delay' part inside the orbit)
            by_el.setdefault(id(e), (e, {}))
        r = g.period / T
        pq = rational_approx(r)
        if pq is None:
            bad.append((k, e, g, r))
            continue
        pqs.append(pq)
        ratios.append((e.name, g.period, '%d/%d' % pq, abs(r - pq[0] / pq[1]) / r))
    for name, P in clocks:
        if autonomous:
            raise InputError('clock %s: a clock fixes the time base; use steady_state, not an autonomous orbit' % name)
        r = P / T
        pq = rational_approx(r)
        if pq is None:
            p, q = best_rational(r, COMMENSURATE_QMAX)
            err = QuasiPeriodicError('clock %s: period %.15g and the schedule period T = %g s have no common multiple '
                                     '(best %d/%d, relative error %.2e): the steady state is quasi-periodic'
                                     % (name, P, T, p, q, abs(r - p / q) / r))
            err.ratios = [(name, P, '%d/%d' % (p, q), abs(r - p / q) / r)]
            raise err
        pqs.append(pq)
        ratios.append((name, P, '%d/%d' % pq, abs(r - pq[0] / pq[1]) / r))
    if bad:
        if snap is None or snap is False:
            rows = []
            for k, e, g, r in bad:
                p, q = best_rational(r, COMMENSURATE_QMAX)
                rows.append((e.name, g.period, '%d/%d' % (p, q), abs(r - p / q) / r))
            err = QuasiPeriodicError(
                'the source period(s) and the schedule period T = %g s have no common multiple (ratio p / q within '
                '%g with q <= %d): %s -- the steady state is quasi-periodic.  Use a transient (with '
                'pwlx.analysis.quasiperiodic for the beat) or steady_state(snap={"rtol": ..., "q_max": ...}) to move '
                'the source frequency to the nearest commensurate one (reported)' % (
                    T, COMMENSURATE_RTOL, COMMENSURATE_QMAX,
                    '; '.join('%s: period %.15g, best %s, frequency error %.2e' % row for row in rows)))
            err.ratios = rows
            raise err
        opt = {} if snap is True else dict(snap)
        srtol = float(opt.get('rtol', 1e-3))
        sq = int(opt.get('q_max', COMMENSURATE_QMAX))
        for k, e, g, r in bad:
            p, q = best_rational(r, sq)
            rel = abs(r - p / q) / r
            if p == 0 or rel > srtol:
                raise QuasiPeriodicError('%s: no ratio p / q with q <= %d within snap rtol %g of %.15g'
                                         % (e.name, sq, srtol, r))
            newP = T * p / q
            by_el.setdefault(id(e), (e, {}))[1][g.period] = newP
            pqs.append((p, q))
            snapped.append((e.name, g.period, newP, rel))
            ratios.append((e.name, newP, '%d/%d' % (p, q), 0.0))
    for e, mapping in by_el.values():
        law = e.p['law']
        snaps.append((e, (law.with_periods(mapping) if mapping else law).phased()))
    lcm = 1
    for p, q in pqs:
        lcm = lcm * p // math.gcd(lcm, p)
    if nper is None or nper == 'auto':
        nper_eff = lcm
    else:
        nper_eff = int(nper)
        if nper_eff < 1 or nper_eff % lcm:
            raise InputError('nper=%d is not a multiple of %d, the number of periods T after which the time-varying '
                             'sources repeat (source_ratios %s)' % (nper_eff, lcm, ratios))
    info = dict(orbit_period=nper_eff * T, nper_auto=lcm, source_ratios=ratios, held_sources=held)
    if snapped:
        info['snapped_sources'] = snapped
    return nper_eff, hold, snaps, info


class SourceGroup(object):
    """runtime of the generators of a compiled network: closed-form anchors and the merged event stream.  held: set of
    generator indices that are held (zero states, no events; their value is in the source's u column)."""

    def __init__(self, entries, held=()):
        self.entries = entries          # [(offset, Generator)]
        self.held = frozenset(held)
        self.active = [k for k in range(len(entries)) if k not in self.held]

    def anchor_into(self, z, t, tol):
        for k, (off, g) in enumerate(self.entries):
            if k in self.held:
                z[off:off + g.dim] = 0.0
            else:
                z[off:off + g.dim] = g.anchor(t, tol)

    def left_into(self, z, t, tol, width):
        """the generator states of z at their left limits at t (GenSpec.left; held: 0)"""
        for k, (off, g) in enumerate(self.entries):
            z[off:off + g.dim] = 0.0 if k in self.held else g.left(t, tol, width)

    def cursor(self, t, tol):
        return _SourceCursor(self, t, tol)


class _SourceCursor(object):
    """next event per generator of one run"""

    def __init__(self, group, t, tol):
        self.group = group
        self.tol = tol
        self.next = {}
        for k in group.active:
            self.next[k] = group.entries[k][1].next_event(t, tol)

    def reopen(self, t, width, left, right):
        """the knots at the start t of the run, up to width before it (GenSpec.left), are ahead too: those of the generators whose
        states differ between the left and the right limit there"""
        for k in self.next:
            off, g = self.group.entries[k]
            if not np.array_equal(left[off:off + g.dim], right[off:off + g.dim]):
                self.next[k] = min(g.next_event(t - width - self.tol, self.tol)[0], t + self.tol), True

    @property
    def next_time(self):
        return min((te for te, _ in self.next.values()), default=math.inf)

    def jump_due(self, t, since=-math.inf):
        """whether an event due at t (within tol), not before `since`, is a jump (a value step or a corner), not a pure
        re-anchor"""
        return any(jp for te, jp in self.next.values() if since <= te <= t + self.tol)

    def apply(self, t, z):
        """anchor every generator whose event is due at t (within tol) into z; returns whether any is a jump"""
        jump = False
        for k, (te, jp) in list(self.next.items()):
            if te <= t + self.tol:
                off, g = self.group.entries[k]
                z[off:off + g.dim] = g.anchor(t, self.tol)
                jump |= jp
                self.next[k] = g.next_event(t, self.tol)
        return jump
