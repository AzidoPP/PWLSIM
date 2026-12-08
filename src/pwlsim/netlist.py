from types import MappingProxyType
import math
import numpy as np
import warnings
from .constants import TOL_EVENT_ABS, TOL_EVENT_REL
from .errors import InputError, PWLError
from .discrete import DiscreteElements, clock_edges, clock_level
from .segments import SegmentElements
from . import validate as V


# =============================================================================================
# netlist
# =============================================================================================
class _El(object):
    __slots__ = ('kind', 'name', 'n1', 'n2', 'val', 'p')

    def __init__(self, kind, name, n1, n2, val, **p):
        self.kind, self.name, self.n1, self.n2, self.val, self.p = kind, name, n1, n2, val, p

    def __repr__(self):
        return '%s(%s %s %s %r)' % (self.kind, self.name, self.n1, self.n2, self.val)


def qv_from_cv(v, c):
    """PWL charge-voltage breakpoints [(v_k, q_k)] from a capacitance curve C(v) given at
    voltages v >= 0 (e.g. digitized MOSFET C_oss); q(0) = 0, charge by trapezoidal integration
    (charge-exact at the breakpoints; incremental capacitance of each segment = dq/dv)."""
    v = np.asarray(v, float)
    c = np.asarray(c, float)
    o = np.argsort(v)
    v, c = v[o], c[o]
    if v[0] > 0:
        v = np.concatenate([[0.0], v])
        c = np.concatenate([[c[0]], c])
    q = np.concatenate([[0.0], np.cumsum(0.5 * (c[1:] + c[:-1]) * np.diff(v))])
    q -= np.interp(0.0, v, q)
    return list(zip(v.tolist(), q.tolist()))


def control_terms(name, control):
    """(terms, constant) of a control / input expression: terms = [(output name, coef)] without the constant.
    Forms: expression string, {output: coef}, [(output, coef)] ('1' = constant), or the classic SPICE triple
    (cp, cn, gain) = gain * (v(cp) - v(cn)).  Output names are checked when the network is compiled."""
    if isinstance(control, (tuple, list)) and len(control) == 3 and isinstance(control[0], str) and \
            isinstance(control[1], str) and isinstance(control[2], (int, float, np.integer, np.floating)):
        cp, cn = Circuit._n(control[0]), Circuit._n(control[1])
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


def tf_realisation(num, den):
    """(A, B, C, D, w_ref) of the proper rational num(s) / den(s) (descending powers, den[0] != 0): controllable
    canonical form of H(w_ref sigma) in sigma, then A = w_ref A_s, B = w_ref B_s, C = C_s, D = D_s (H(s) =
    C_s (s / w_ref - A_s)^-1 B_s + D_s).  w_ref = the largest |root| of den, else of num, else 1: the scaled
    coefficients alpha_k = a_k w_ref^(k-n) / a_n are O(1) (a type-III compensator has unscaled coefficients up to
    w^3 ~ 1e18 against 1)."""
    n = den.size - 1
    numf = np.concatenate([np.zeros(n + 1 - num.size), num])
    w = 0.0
    for poly in (den, num):
        if poly.size > 1:
            r = np.roots(poly)
            r = np.abs(r[np.abs(r) > 0])
            if r.size:
                w = float(r.max())
                break
    if not w > 0 or not math.isfinite(w):
        w = 1.0
    # ascending coefficients: den(s) = sum d_k s^k
    d = den[::-1]
    b = numf[::-1]
    k = np.arange(n + 1)
    scale = w ** (k - n) / d[n]
    alpha = d * scale                                # alpha_n = 1
    beta = b * scale
    A = np.zeros((n, n))
    if n:
        A[:-1, 1:] = np.eye(n - 1)
        A[-1, :] = -alpha[:n]
    B = np.zeros((n, 1))
    if n:
        B[-1, 0] = 1.0
    C = (beta[:n] - beta[n] * alpha[:n]).reshape(1, n)
    D = np.array([[beta[n]]])
    return w * A, w * B, C, D, w


def _windings(name, windings):
    """[(n1, n2, N)] of a transformer: at least two windings, finite turns N != 0, node names (pwlsim.validate)"""
    try:
        w = [(Circuit._n(a), Circuit._n(b), N) for (a, b, N) in windings]
    except (TypeError, ValueError) as err:
        if isinstance(err, InputError):
            raise
        V.refuse(name, 'windings', windings, 'must be a list of (n1, n2, N)')
    w = [(a, b, N) for (a, b, _), N in zip(w, V.windings_turns(name, [N for (_, _, N) in w]))]
    for a, b, _ in w:
        V.node(name, 'winding node', a)
        V.node(name, 'winding node', b)
    return w


_TERMINAL_KINDS = ('R', 'C', 'L', 'CQ', 'V', 'I', 'E', 'G', 'SW', 'D')     # elements with two terminals

def verify_inductance_matrix(name, matrix, count):
    if matrix.shape != (count, count):
        raise InputError('%s: Lmatrix shape mismatch' % name)
    if not np.isfinite(matrix).all() or not np.allclose(matrix, matrix.T, rtol=1e-12, atol=0):
        raise InputError('%s: inductance matrix must be finite and symmetric' % name)
    try:
        np.linalg.cholesky(matrix)
    except np.linalg.LinAlgError as error:
        raise InputError('%s: inductance matrix must be positive definite' % name) from error


class Circuit(DiscreteElements, SegmentElements):
    """netlist container.  Element values of V and I sources may be changed with set() between
    runs without any rebuild; other changes invalidate the simulator caches automatically.  Clocks, sampled
    blocks, logic nodes and comparators: discrete.DiscreteElements."""

    def __init__(self, title=''):
        self.title = title
        self._els = []
        self._byname = {}
        self.version = 0          # structural version (bumped by any non-source change)
        self.src_version = 0

    # ------------------------------------------------------------------ helpers
    def _add(self, el):
        """the one entry of every element (network elements, blocks, carriers, discrete declarations): its name is a
        non-empty string not used before, its terminals non-empty strings (pwlsim.validate)"""
        V.name(el.name)
        if el.kind in _TERMINAL_KINDS:
            V.node(el.name, 'n1', el.n1)
            V.node(el.name, 'n2', el.n2)
        if el.name in self._byname:
            raise InputError('duplicate element name %r' % el.name)
        self._els.append(el)
        self._byname[el.name] = el
        self.version += 1
        return el.name

    @staticmethod
    def _n(n):
        """the node name (ground '0' / 'gnd' / the integer 0 -> '0'); a node that is not a non-empty string stays as
        it is and is refused by _add"""
        if isinstance(n, str) and n.lower() in ('gnd', '0'):
            return '0'
        if isinstance(n, (int, np.integer)) and not isinstance(n, bool) and n == 0:
            return '0'
        return n

    def __getitem__(self, name):
        return self._byname[name]

    def __contains__(self, name):
        return name in self._byname

    @property
    def elements(self):
        return list(self._els)

    @property
    def blocks(self):
        """signal-domain blocks (LTI / TF / Integrator / RateLimiter) in the order they were added"""
        return list(getattr(self, '_blocks', ()))

    def set(self, name, value=None, **params):
        """change an element value (and optional parameters, e.g. ron=..).  Switches and diodes
        have no positional value: their parameters are keywords (ron, roff, vf, tau, gate).
        Controlled sources (E / G / F / H): the positional value is the source offset (no rebuild, like
        V / I); control=... replaces the control (a rebuild).  Blocks are not edited: add a new one."""
        if name not in self._byname:
            raise InputError('unknown element %r' % name)
        el = self._byname[name]
        if el.kind in ('LTI', 'SMP', 'LOG', 'CLK', 'CMP'):
            raise InputError('%s: a block is not edited by set(); build the circuit with the new block' % name)
        if el.kind in ('V', 'I', 'CAR') and not params:
            self._set_law(el, value)
            return
        if el.kind in ('E', 'G') and not params:
            el.val = V.real(name, 'offset', value)
            self.src_version += 1
            return
        if el.kind in ('E', 'G'):
            unknown = set(params) - {'control'}
            if unknown:
                raise InputError('%s has no parameter %s (parameters: control)' % (name, sorted(unknown)))
            if value is not None:
                el.val = V.real(name, 'offset', value)
                self.src_version += 1
            if 'control' in params:
                terms, const = control_terms(name, params['control'])
                el.p['control'] = terms
                el.p['form'] = ('expr',)
                if value is None:
                    el.val = const
                    self.src_version += 1
                self.version += 1
            return
        for k in params:
            if k not in el.p:
                raise InputError('%s has no parameter %r (parameters: %s)' % (name, k, sorted(el.p)))
        candidate = el.val
        if value is not None:
            if el.kind in ('SW', 'D'):
                raise InputError('%s (%s) has no positional value; pass its parameters as keywords, '
                               'e.g. set(%r, %s)' % (name, el.kind, name,
                                                     'vf=..., ron=..., roff=...' if el.kind == 'D'
                                                     else 'ron=..., roff=...'))
            if el.kind == 'CQ':
                candidate = V.charge_curve(name, value)
            elif el.kind == 'XF':
                candidate = _windings(name, value)
            elif el.kind == 'K':
                candidate = V.array(name, 'Lmatrix', value, ndim=2)
            else:
                candidate = V.element_value(el.kind, name, value)
        if el.kind in ('SW', 'D'):
            checked = (V.switch_parameters if el.kind == 'SW' else V.diode_parameters)(name, dict(el.p, **params))
            params = {k: checked.get(k, v) for k, v in params.items()}
        else:
            params = {k: (V.real(name, k, v) if k in ('v0', 'i0', 'q0') else v) for k, v in params.items()}
        if el.kind == 'K':
            names = list(params.get('lnames', el.p['lnames']))
            verify_inductance_matrix(name, candidate, len(names))
            if 'lnames' in params:
                params['lnames'] = names
        el.val = candidate
        el.p.update(params)
        self.version += 1

    # ------------------------------------------------------------------ elements
    def R(self, name, n1, n2, R):
        return self._add(_El('R', name, self._n(n1), self._n(n2), V.element_value('R', name, R)))

    def C(self, name, n1, n2, C, v0=0.0):
        return self._add(_El('C', name, self._n(n1), self._n(n2), V.element_value('C', name, C),
                             v0=V.real(name, 'v0', v0)))

    def CQ(self, name, n1, n2, qv, v0=0.0):
        """nonlinear capacitor with PWL q(v): qv = [(v_k, q_k), ...] strictly increasing in both,
        through the origin.  Segments beyond the end points continue with the end slopes."""
        return self._add(_El('CQ', name, self._n(n1), self._n(n2), V.charge_curve(name, qv),
                             v0=V.real(name, 'v0', v0)))

    def L(self, name, n1, n2, L, i0=0.0):
        return self._add(_El('L', name, self._n(n1), self._n(n2), V.element_value('L', name, L),
                             i0=V.real(name, 'i0', i0)))

    def K(self, name, lnames, Lmatrix):
        """coupled-inductor group: the full inductance matrix replaces the L values."""
        lnames = [V.name(nm, 'inductor') for nm in lnames]
        Lm = V.array(name, 'Lmatrix', Lmatrix, shape=(len(lnames), len(lnames)))
        # admissibility (symmetric, positive definite) is checked when the network is compiled; an
        # edit of an existing group by set() is checked before it is committed
        return self._add(_El('K', name, None, None, Lm, lnames=lnames))

    def XF(self, name, windings):
        """ideal multi-winding transformer: v_k/N_k equal, sum N_k i_k = 0 (i_k into n1_k)."""
        return self._add(_El('XF', name, None, None, _windings(name, windings)))

    def V(self, name, np_, nm, value):
        """voltage source v(np_) - v(nm) = value: a number, or a time-varying law (pwlsim.Sine, Cosine, Pulse, Square,
        Sawtooth, Triangle, Exp, PWL, Table, Steps, PiecewisePoly, Tabulated, AM, FM, Generator, ExpPoly, sums of
        them).  A law
        is exact inside the engine (generator states of kind 'G', design D3); its offset is the source's input column
        (set() of a law with the same structure changes no propagator)."""
        from .waveforms import as_waveform
        off, law = as_waveform(value, name)
        return self._add(_El('V', name, self._n(np_), self._n(nm), V.real(name, 'value', off),
                             **({'law': law} if law else {})))

    def I(self, name, np_, nm, value):
        """current source: 'value' flows from n+ through the source to n- (SPICE convention); value a number or a
        time-varying law (as V)."""
        from .waveforms import as_waveform
        off, law = as_waveform(value, name)
        return self._add(_El('I', name, self._n(np_), self._n(nm), V.real(name, 'value', off),
                             **({'law': law} if law else {})))

    def Carrier(self, name, waveform):
        """a time-varying signal without terminals: output '<name>' = waveform(t) (exact generator),
        readable in triggers, controlled sources and block inputs (e.g. a PWM comparator 'v(ctl) - car')."""
        from .waveforms import Waveform, as_waveform
        if not isinstance(waveform, Waveform):
            raise InputError('%s: a carrier needs a waveform (pwlsim.Triangle, Sawtooth, ...)' % name)
        off, law = as_waveform(waveform, name)
        if not hasattr(self, '_carriers'):
            self._carriers = []
        el = _El('CAR', name, None, None, off, **({'law': law} if law else {}))
        self._add(el)
        self._els.remove(el)                  # not a network element (no terminals)
        self._carriers.append(el)
        return name

    @property
    def carriers(self):
        return list(getattr(self, '_carriers', ()))

    def _set_law(self, el, value):
        """a new value or law of a V / I source or carrier: no rebuild when the generator structure is unchanged"""
        from .waveforms import as_waveform
        off, law = as_waveform(value, el.name)
        off = V.real(el.name, 'value', off)
        old = el.p.get('law')
        same = (old is None and law is None) or (old is not None and law is not None and
                                                 old.structure() == law.structure())
        el.val = off
        if law is None:
            el.p.pop('law', None)
        else:
            el.p['law'] = law
        self.src_version += 1
        if not same:
            self.version += 1

    # ------------------------------------------------------------------ controlled sources 
    def E(self, name, np_, nm, control):
        """voltage source controlled by a linear expression over outputs: v(np_) - v(nm) = control.
        control: an expression string ('2*v(a) - 3*R1.i + 0.5'), a {output: coef} dict or [(output, coef)]
        list ('1' = constant), or the classic SPICE form (cp, cn, gain) = gain * (v(cp) - v(cn)).  Outputs of
        every kind can be read (node voltages, element voltages / currents, charges, block outputs
        '<blk>.y<k>' and states '<blk>.x<k>'); a loop of direct dependences (algebraic loop) is solved with the
        rest of the network.  The constant term is the source offset (set(name, value) changes it without a
        rebuild).  Outputs '<name>.v', '<name>.i' (current from np_ through the source to nm)."""
        terms, const = control_terms(name, control)
        return self._add(_El('E', name, self._n(np_), self._n(nm), const, control=terms, form=('expr',)))

    def G(self, name, np_, nm, control):
        """current source controlled by a linear expression over outputs: the current flows from np_ through
        the element to nm (SPICE) and equals control (forms as in E; classic (cp, cn, gm))."""
        terms, const = control_terms(name, control)
        return self._add(_El('G', name, self._n(np_), self._n(nm), const, control=terms, form=('expr',)))

    def H(self, name, np_, nm, sensor, gain):
        """current-controlled voltage source: v(np_) - v(nm) = gain * i(sensor) (sensor: any element with a
        current output '<sensor>.i', not only branch elements)"""
        gain = V.real(name, 'gain', gain)
        terms, const = control_terms(name, [(V.name(sensor, 'sensor') + '.i', gain)])
        return self._add(_El('E', name, self._n(np_), self._n(nm), const, control=terms,
                             form=('H', sensor, gain)))

    def F(self, name, np_, nm, sensor, gain):
        """current-controlled current source: gain * i(sensor), from np_ through the element to nm"""
        gain = V.real(name, 'gain', gain)
        terms, const = control_terms(name, [(V.name(sensor, 'sensor') + '.i', gain)])
        return self._add(_El('G', name, self._n(np_), self._n(nm), const, control=terms,
                             form=('F', sensor, gain)))

    # ------------------------------------------------------------------ blocks 
    def _add_block(self, el):
        if not hasattr(self, '_blocks'):
            self._blocks = []
        self._add(el)
        self._els.remove(el)                  # blocks are not network elements (no terminals)
        self._blocks.append(el)
        return el.name

    def LTI(self, name, inputs, A, B, C, D=None, x0=None):
        """continuous linear block x' = A x + B u, y = C x + D u inside the exact engine (states of kind 'B',
        appended after the physical states; outputs '<name>.y<k>' (signals), '<name>.x<k>' (states)).
        inputs: list of expressions over outputs (forms as in E, constants allowed); A n x n, B n x m, C p x n,
        D p x m (default 0).  n = 0 is a static gain y = D u.  x0: initial state (default 0)."""
        if isinstance(inputs, (str, dict)):
            inputs = [inputs]
        ins = [control_terms('%s input %d' % (name, j), u) for j, u in enumerate(inputs)]
        m = len(ins)
        if m == 0:
            raise InputError('%s: a block needs at least one input' % name)
        from .discrete import _shaped
        A = V.array(name, 'A', A) if np.size(A) else np.zeros((0, 0))
        nx = int(round(math.sqrt(A.size)))
        A = np.atleast_2d(A)
        if A.shape != (nx, nx):
            V.refuse(name, 'A', A, 'must be square')
        B = _shaped(name, 'B', B, nx, m) if nx else np.zeros((0, m))
        if nx:
            C = V.array(name, 'C', C)
            ny = C.size // nx
            C = _shaped(name, 'C', C, ny, nx)
        else:
            ny = V.array(name, 'D', D).size // m if D is not None else 0
            C = np.zeros((ny, 0))
        if ny == 0:
            raise InputError('%s: a block needs at least one output (C or D)' % name)
        D = np.zeros((ny, m)) if D is None else _shaped(name, 'D', D, ny, m)
        x0 = np.zeros(nx) if x0 is None else _shaped(name, 'x0', x0, 1, nx).ravel()
        return self._add_block(_El('LTI', name, None, None, None, inputs=ins, A=A, B=B, C=C, D=D, x0=x0,
                                   origin=('LTI',)))

    def TF(self, name, input, num, den, x0=None):
        """rational transfer function H(s) = num(s) / den(s) (coefficients in descending powers of s, proper:
        deg num <= deg den) of one input expression; output '<name>.y0'.  Realised in controllable canonical
        form after the frequency scaling s -> s / w_ref, w_ref = the largest |root| of den (of num if den has
        only roots at 0, else 1): the states are xi_k = w_ref^(n-k) x_k (k = 0..n-1) of the unscaled controllable
        canonical form x (x_0' = x_1, ..., x_(n-1)' = -sum a_j x_j + u with den monic), whose initial value x0 is
        given (as PLECS gives it).  den of degree 0 is a static gain."""
        num, den = V.transfer_function(name, num, den)
        n = den.size - 1
        A, B, C, D, w = tf_realisation(num, den)
        if x0 is not None:
            x0 = np.array(x0, float).reshape(n)
            x0 = x0 * w ** (n - np.arange(n))           # unscaled CCF -> scaled states
        r = self.LTI(name, [input], A, B, C, D, x0)
        self._byname[name].p['origin'] = ('TF', tuple(num), tuple(den), w)
        return r

    def Integrator(self, name, input, gain=1.0, x0=0.0, lower=-math.inf, upper=math.inf):
        """y = x, x' = gain * input; output '<name>.y0', block state '<name>.x0'.  With a finite lower and / or upper
        limit (pwlsim.validate.limits: lower < upper, x0 inside): the clamped integrator of pwlsim.segments, a mode
        block (x stops at a limit while the input pushes into it and leaves it when the input reverses, no windup)"""
        gain, x0 = V.real(name, 'gain', gain), V.real(name, 'x0', x0)
        lower, upper = V.limits(name, lower, upper)
        if math.isfinite(lower) or math.isfinite(upper):
            return self._clamped_integrator(name, input, gain, x0, lower, upper)
        r = self.LTI(name, [input], [[0.0]], [[gain]], [[1.0]], [[0.0]], [x0])
        self._byname[name].p['origin'] = ('Integrator', gain)
        return r

    def SW(self, name, n1, n2, ron, roff, gate=None):
        """ideal switch: resistance ron (gate high) / roff (gate low); ron=0 and roff=inf allowed.
        ron and roff are required (no default parasitics)."""
        if gate is None:
            gate = name
        return self._add(_El('SW', name, self._n(n1), self._n(n2), None,
                             **V.switch_parameters(name, dict(ron=ron, roff=roff, gate=gate))))

    def D(self, name, a, k, vf, ron, roff, tau=None, q0=0.0):
        """PWL diode: off -> roff; on -> vf + ron*i.  With tau, charge-controlled reverse
        recovery: dq/dt = i - q/tau while on, turn-off when q reaches 0 (reverse current flows
        meanwhile); tau=None is the model without recovery.  Junction capacitance is a separate
        C / CQ element.  vf, ron, roff are required (no default parasitics)."""
        return self._add(_El('D', name, self._n(a), self._n(k), None,
                             **V.diode_parameters(name, dict(vf=vf, ron=ron, roff=roff, tau=tau, q0=q0))))

    def mosfet(self, name, d, s, gate, ron, coss, body, roff):
        """MOSFET = switch name (d-s) + body diode name+'.bd' (anode s) + output capacitance
        name+'.coss' (float -> linear C; list of (v,q) -> CQ; dict(v=..., c=...) -> CQ from the
        C(V) curve; None -> no C_oss element).  body: dict(vf, ron, roff[, tau]) or None (no body
        diode).  coss, body and roff are required arguments and the body dict must give vf, ron and roff
        (no default parasitics)."""
        out = {'sw': self.SW(name, d, s, ron, roff, gate)}
        if body is not None:
            miss = [k for k in ('vf', 'ron', 'roff') if k not in body]
            if miss:
                raise InputError('%s: body diode needs %s' % (name, ', '.join(miss)))
            b = dict(tau=None)
            b.update(body)
            out['bd'] = self.D(name + '.bd', s, d, **b)
        if coss is not None:
            if isinstance(coss, dict):
                coss = qv_from_cv(coss['v'], coss['c'])
            if np.isscalar(coss):
                out['coss'] = self.C(name + '.coss', d, s, coss)
            else:
                out['coss'] = self.CQ(name + '.coss', d, s, coss)
        return out

    def summary(self):
        lines = []
        for e in self._els + self.blocks + self.carriers + self.discrete:
            lines.append(repr(e))
        return '\n'.join(lines)

    def compilation_inputs(self):
        """Version and ordered elements for a compiler, with a read-only name index."""
        return self.version, self.elements, MappingProxyType(self._byname)


# =============================================================================================
# gate schedules: {gate_name: [(t_on, t_off), ...]} -- the gate is high for t_on <= t < t_off,
# read modulo the period T (t_off may exceed T: wrap-around), or {gate_name: 0/1} (constant)
# =============================================================================================
def pwm(T, duty, dead=0.0, phase=0.0, hi='g1', lo='g2'):
    """one half-bridge leg: switching node high for duty*T starting at 'phase'; the dead time
    is inserted at the beginning of each gate's on-interval:
    hi on [phase+dead, phase+duty*T), lo on [phase+duty*T+dead, phase+T)."""
    out = {}
    ph = float(phase)
    if hi is not None:
        out[hi] = [(ph + dead, ph + duty * T)] if duty * T - dead > 0 else 0
    if lo is not None:
        out[lo] = [(ph + duty * T + dead, ph + T)] if (1.0 - duty) * T - dead > 0 else 0
    return out


def halfbridge(T, duty=0.5, dead=0.0, phase=0.0, names=('g1', 'g2')):
    return pwm(T, duty, dead, phase, names[0], names[1])


def fullbridge(T, duty=0.5, dead=0.0, shift=0.0, names=('g1', 'g2', 'g3', 'g4')):
    """full bridge, leg A = (names[0] high, names[1] low) at phase 0, leg B = (names[2] high,
    names[3] low) at phase T/2 - shift.  shift = 0 -> v_ab = +-V square wave (Q1,Q4 then Q2,Q3);
    shift > 0 -> phase-shift modulation with zero-vector intervals of length 'shift' per half
    period."""
    g = pwm(T, duty, dead, 0.0, names[0], names[1])
    g.update(pwm(T, duty, dead, T / 2.0 - shift, names[2], names[3]))
    return g


def pushpull(T, duty=0.5, dead=0.0, names=('g1', 'g2')):
    """push-pull: names[0] on [dead, duty*T), names[1] on [T/2+dead, T/2+duty*T); duty <= 0.5"""
    if duty > 0.5 + 1e-15:
        raise InputError('push-pull duty must be <= 0.5')
    return {names[0]: [(dead, duty * T)], names[1]: [(T / 2.0 + dead, T / 2.0 + duty * T)]}


def _gate_snapshot(gates, gate_names):
    """Value of the reusable timing inputs, independent of mutable interval lists."""
    values = {}
    for name in gate_names:
        if gates is None or name not in gates:
            continue
        schedule = gates[name]
        if np.isscalar(schedule):
            values[name] = schedule
        elif isinstance(schedule, (list, tuple, np.ndarray)) and all(
                isinstance(pair, (list, tuple, np.ndarray)) for pair in schedule):
            values[name] = tuple(tuple(pair) for pair in schedule)
        else:
            # Non-replayable iterables are consumed only by the compiler.
            values[name] = schedule
    return values


def _compile_gates(gates, T, gate_names):
    """-> (g0, edges): g0 = gate vector at t = 0+ (after the edges at t = 0), edges = sorted list
    of (t in (0,T), gate index, value).  Interval ends are reduced modulo T independently (an
    interval may start beyond T or wrap past it), an interval of length >= T keeps the gate on for
    the whole period, and edge times that agree to 1e-12 T are snapped together (simultaneous
    complementary edges stay simultaneous).  A schedule for a gate the circuit does not have is
    refused."""
    idx = {g: i for i, g in enumerate(gate_names)}
    g0 = np.zeros(len(gate_names), dtype=np.int8)
    unknown = set((gates or {}).keys()) - set(gate_names)
    if unknown:
        V.refuse('gate schedule', 'gates', sorted(unknown), 'are not gates of the circuit (gates: %s)'
                 % list(gate_names))
    eps = 1e-12 * T

    def red(t):
        r = t - math.floor(t / T) * T
        if r >= T - eps or r <= eps:
            r = 0.0
        return r

    raw = []          # (time, gate, value)
    for g, sch in (gates or {}).items():
        owner = 'gate schedule %r' % (g,)
        if isinstance(sch, (bool, np.bool_)):
            sch = int(sch)
        if np.isscalar(sch):
            if V.integer(owner, 'level', sch) not in (0, 1):
                V.refuse(owner, 'level', sch, 'must be 0 or 1 (or a list of (t_on, t_off) intervals)')
        else:
            try:
                sch = [tuple(iv) for iv in sch]
            except TypeError:
                V.refuse(owner, 'intervals', sch, 'must be 0 / 1 or a list of (t_on, t_off) intervals')
            for iv in sch:
                if len(iv) != 2:
                    V.refuse(owner, 'interval', iv, 'must be a pair (t_on, t_off)')
                V.ordered(owner, 't_on', V.real(owner, 't_on', iv[0]), 't_off', V.real(owner, 't_off', iv[1]),
                          strict=False)
        if g not in idx:
            continue
        i = idx[g]
        if np.isscalar(sch):
            g0[i] = int(sch)
            continue
        on = []
        full = False
        for (a, b) in sch:
            if b - a <= eps:
                continue
            if b - a >= T - eps:
                full = True
                break
            am, bm = red(a), red(b)
            if bm > am:
                on.append((am, bm))
            else:
                on.append((am, T))
                if bm > 0:
                    on.append((0.0, bm))
        if full:
            g0[i] = 1
            continue
        if not on:
            continue
        on.sort()
        merged = [list(on[0])]
        for a, b in on[1:]:
            if a <= merged[-1][1] + eps:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        if merged[-1][1] >= T - eps and merged[0][0] <= eps and len(merged) > 1:
            merged[0][0] = merged[-1][0] - T          # wrap-around interval
            merged.pop()
        if len(merged) == 1 and merged[0][1] - merged[0][0] >= T - eps:
            g0[i] = 1
            continue
        g0[i] = 1 if any(a <= 0.0 < b or (a < 0 and b > 0) for a, b in merged) else 0
        for a, b in merged:
            a = red(a)
            if a > 0.0:
                raw.append((a, i, 1))
            if b < T - eps:
                raw.append((b, i, 0))
    # snap nearly simultaneous edges
    raw.sort(key=lambda e: e[0])
    edges = []
    tref = None
    for (t, i, v) in raw:
        if tref is not None and t - tref <= eps:
            t = tref
        else:
            tref = t
        edges.append((t, i, v))
    edges.sort(key=lambda e: (e[0], e[2]))
    return g0, edges


class _Trigger(object):
    __slots__ = ('name', 'coef', 'const', 'direction', 'gate', 'value', 'delay', 'expr',
                 'const_user', 'gate_name', 'circuit')


# =============================================================================================
# results
# =============================================================================================
def linear_coefficients(n_out, out_index, out_names, expr):
    coef = np.zeros(n_out)
    const = 0.0
    if isinstance(expr, dict):
        items = list(expr.items())
    elif isinstance(expr, (list, tuple)):
        items = list(expr)
    else:
        items = _parse_linear(str(expr))
    for name, c in items:
        if name == '1':
            const += c
            continue
        if name not in out_index:
            if name.startswith('v(') and name.endswith(')') and \
                    name[2:-1].strip().lower() in ('0', 'gnd'):
                continue                                   # ground potential
            raise InputError('unknown output %r (outputs are <element>.v / <element>.i, '
                           '<xf>.w<k>.v / .i, <element>.q, v(<node>); e.g. %s ...)'
                           % (name, ', '.join(out_names[:6])))
        coef[out_index[name]] += c
    return coef, const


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


class GateTiming:
    """One period, ordered edge schedule, the clock streams and the discrete layer of the network, and the
    schedule's consistency-check state."""
    __slots__ = ('period', 'gates', 'initial', 'edges', 'tolerance', 'checked', 'compiled_inputs', 'sources',
                 'clocks', 'discrete')


    def configure(self, T, gates, gate_names, tol_event, track_edits, discrete=None):
        """new period and/or gate schedule (caches are kept).  discrete: the network's DiscreteNet (clock
        streams, initial bits of the sequential nodes and comparators; its bits are not scheduled)."""
        self.period = float(T)
        self.gates = gates
        self.discrete = discrete
        self.clocks = tuple(discrete.clocks) if discrete is not None else ()
        if discrete is not None:
            own = [gate_names[i] for i in sorted(discrete.driven) if gate_names[i] in (gates or {})]
            if own:
                raise InputError('gate schedule for bits written by the discrete layer: %s' % own)
        self.initial, self.edges = _compile_gates(gates, self.period, gate_names)
        if discrete is not None:
            for bit, value in discrete.init.items():
                self.initial[bit] = value
            for (bit, P, off, high) in self.clocks:
                self.initial[bit] = clock_level((bit, P, off, high), 0.0, 1e-12 * self.period)
        if track_edits:
            self.compiled_inputs = _gate_snapshot(gates, gate_names)
        self.refresh_tolerance(tol_event)
        self.checked = False

    def refresh_tolerance(self, tol_event):
        """the event-location tolerance: tol_event of the Simulator, else min(TOL_EVENT_ABS, TOL_EVENT_REL T) with the
        module values in force now -- called at every public call (Simulator.prepare_public_call), so that
        pwlsim.TOL_EVENT_ABS / TOL_EVENT_REL = ... takes effect at the next solve, on both
        backends (the C++ core receives it with the timing, _cpp_backend sync)"""
        self.tolerance = tol_event if tol_event is not None else min(TOL_EVENT_ABS, TOL_EVENT_REL * self.period)

    def check_driven(self, gate_names, switches, triggers):
        """refuse a bit that the discrete layer reads (a clock, a data or logic input) and that neither the discrete
        layer, the schedule nor a trigger drives (InputError naming the reader); warn (once per schedule) about switch
        gates that nothing drives: those switches are permanently off"""
        if getattr(self, 'checked', False):
            return
        sched = set((self.gates or {}).keys())
        trig = set(gate_names[tr.gate] for tr in triggers)
        if self.discrete is not None:
            trig |= set(gate_names[i] for i in self.discrete.driven)
            for i, owner in sorted(self.discrete.read.items()):
                g = gate_names[i]
                if g not in sched and g not in trig:
                    # a bit the discrete layer reads must be driven: a constant 0 would clock / feed nothing
                    raise InputError('%s: bit %r is read but nothing writes it (no clock, comparator or logic output, '
                                     'not in the gate schedule, no trigger)' % (owner, g))
        self.checked = True
        miss = [g for g in gate_names if g not in sched and g not in trig]
        if miss:
            sw = [e.name for e in switches if e.p['gate'] in miss]
            warnings.warn('gate(s) %s not in the gate schedule and not driven by a trigger: '
                          'switch(es) %s are permanently off (give 0 in the schedule to silence)'
                          % (miss, sw))


class TriggerRegistry:
    """Registered state triggers, in the order used by pending-action indices."""
    def __init__(self):
        self.items = []


    def add(self, parse, gate_names, name, expr, gate, value, direction, delay, const):
        """state-triggered gating: when expr (+const) crosses 0 in 'direction' (+1 rising,
        -1 falling, 0 both), set gate := value after 'delay'."""
        tr = _Trigger()
        tr.name = name
        tr.expr = expr
        coef, c0 = parse(expr)
        tr.coef = coef
        tr.const = c0 + const
        tr.const_user = float(const)
        tr.direction = direction
        if gate not in gate_names:
            raise InputError('trigger %r: unknown gate %r (gates: %s)' % (name, gate,
                                                                       gate_names))
        tr.gate = gate_names.index(gate)
        tr.gate_name = gate
        tr.value = int(value)
        tr.delay = float(delay)
        tr.circuit = False
        self.items.append(tr)
        return tr

    def set_circuit(self, parse, gate_names, specs):
        """the triggers of the circuit's comparators (name, terms, const, direction, bit, value, delay) ahead of
        the triggers added by the simulator's add_trigger"""
        user = [tr for tr in self.items if not getattr(tr, 'circuit', False)]
        if not specs and len(user) == len(self.items):
            return
        self.items = []
        for (name, terms, const, direction, bit, value, delay) in specs:
            self.add(parse, gate_names, name, list(terms), bit, value, direction, delay, const).circuit = True
        self.items += user

    def rebind(self, parse, gate_names):
        for tr in self.items:
            coef, c0 = parse(tr.expr)
            tr.coef = coef
            tr.const = c0 + tr.const_user
            if tr.gate_name not in gate_names:
                raise InputError('trigger %r: gate %r no longer exists' % (tr.name, tr.gate_name))
            tr.gate = gate_names.index(tr.gate_name)

    def configuration_inputs(self):
        return self.items

def gates_at(T, initial, edges, t, clocks=()):
    ph = t - math.floor(t / T) * T
    gv = initial.copy()
    for (te, gi, v) in edges:
        if te <= ph:
            gv[gi] = v
        else:
            break
    for c in clocks:
        gv[c[0]] = clock_level(c, t, 1e-12 * T)
    return gv


def edges_at(T, initial, edges, tm, clocks=()):
    """scheduled gate changes at time tm (mod T): [(gate index, value), ...]; clock edges within 1e-12 T of tm
    included"""
    ph = tm - math.floor(tm / T) * T
    eps = 1e-12 * T
    if ph <= eps or ph >= T - eps:
        gend = initial.copy()
        for (te, gi, v) in edges:
            gend[gi] = v
        out = [(gi, int(initial[gi])) for gi in range(len(initial)) if gend[gi] != initial[gi]]
    else:
        out = [(gi, v) for (te, gi, v) in edges if abs(te - ph) <= eps]
    for c in clocks:
        out += [(gi, v) for (te, gi, v) in clock_edges(c, tm - eps, tm + eps, 0.0, inclusive=True)]
    return out


def interior_edges(T, initial, edges, t0, t1, clocks=()):
    """grouped gate edges strictly inside (t0, t1): [(t, [(gate, value), ...]), ...]; clock edges join the group
    of a schedule edge within 1e-12 T"""
    out = _schedule_edges(T, initial, edges, t0, t1)
    if not clocks:
        return out
    eps = 1e-12 * T
    extra = sorted((ce for c in clocks for ce in clock_edges(c, t0, t1, eps)), key=lambda e: e[0])
    merged = list(out)
    for (te, gi, v) in extra:
        k = next((j for j, (tg, _) in enumerate(merged) if abs(tg - te) <= eps), None)
        if k is None:
            merged.append((te, [(gi, v)]))
            merged.sort(key=lambda g: g[0])
        else:
            merged[k] = (merged[k][0], merged[k][1] + [(gi, v)])
    return merged


def _schedule_edges(T, initial, edges, t0, t1):
    gend = initial.copy()
    for (te, gi, v) in edges:
        gend[gi] = v
    zero = [(gi, int(initial[gi])) for gi in range(len(initial)) if gend[gi] != initial[gi]]
    groups = []
    for (te, gi, v) in edges:
        if groups and groups[-1][0] == te:
            groups[-1][1].append((gi, v))
        else:
            groups.append((te, [(gi, v)]))
    out = []
    k = math.floor(t0 / T)
    while k * T < t1:
        base = k * T
        if zero and t0 < base < t1:
            out.append((base, zero))
        for te, lst in groups:
            ta = base + te
            if t0 < ta < t1:
                out.append((ta, lst))
        k += 1
    return out


def gate_vector(initial, gate_names, gv0):
    """gate vector from None (schedule value at t = 0+), {gate: 0/1} or an array"""
    if gv0 is None:
        return initial.copy()
    if isinstance(gv0, dict):
        g = initial.copy()
        for k, v in gv0.items():
            if k not in gate_names:
                raise InputError('unknown gate %r (gates: %s)' % (k, gate_names))
            g[gate_names.index(k)] = 1 if v else 0
        return g
    g = np.array(gv0, dtype=np.int8).ravel()
    if len(g) != len(gate_names):
        raise InputError('gv0 must have %d entries %s' % (len(gate_names), gate_names))
    return g


def pending_gates(gate_names, pending0):
    """[(t, gate name or index, value), ...] -> sorted [(t, gate index, value)]"""
    out = []
    for item in (pending0 or []):
        t_, g_, v_ = item[0], item[1], item[2]
        if isinstance(g_, str):
            if g_ not in gate_names:
                raise InputError('unknown gate %r in pending0 (gates: %s)' % (g_, gate_names))
            g_ = gate_names.index(g_)
        out.append((float(t_), int(g_), int(v_)))
    out.sort(key=lambda p: p[0])
    return out


def pending_names(gate_names, taus, pss):
    return [(float(t_), gate_names[gi], int(v)) for t_, (gi, v) in zip(taus, pss)]


gate_snapshot = _gate_snapshot
parse_linear_terms = _parse_linear
